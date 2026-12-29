"""Development-only repeated fits. Never train on the saved final test partition."""

import hashlib
from decimal import ROUND_CEILING, Decimal
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import Field, FiniteFloat, model_validator
from sklearn.base import clone
from sklearn.model_selection import (
    GroupKFold,
    KFold,
    StratifiedKFold,
    TimeSeriesSplit,
    train_test_split,
)

from .contracts import Contract, Fraction
from .fairness import wilson


class Study(Contract):
    independent_rows: bool = False
    task: Literal["classification", "regression"]
    design: Literal["random", "group", "time"]
    folds: int = Field(default=3, ge=2, le=8)
    seeds: list[int] = Field(
        default_factory=lambda: [42, 73], min_length=1, max_length=5
    )
    split_seed: int = Field(default=42, ge=0, lt=2**32)
    alpha: Fraction = 0.1

    @model_validator(mode="after")
    def valid(self):
        if self.independent_rows and self.design != "random":
            raise ValueError("Row intervals are disabled for time and grouped splits")
        if (
            len(set(self.seeds)) != len(self.seeds)
            or any(not 0 <= s < 2**32 for s in self.seeds)
            or not 0 < self.alpha < 1
        ):
            raise ValueError(
                "Use distinct seeds and an error rate strictly between zero and one"
            )
        return self


class FoldCheck(Contract):
    interval95: tuple[FiniteFloat, FiniteFloat] | None = None
    fold: int
    seed: int
    fitted: int
    calibration: int
    evaluated: int
    split_sha256: str
    value: FiniteFloat
    radius: FiniteFloat | None = None
    covered: int | None = None
    outside_training_range: int


class Reliability(Contract):
    estimator: str
    data_digest: str
    settings: Study
    metric: Literal["accuracy", "mae"]
    runs: list[FoldCheck]

    def summary(self):
        values = [r.value for r in self.runs]
        gaps = []
        for fold in range(self.settings.folds):
            scores = [r.value for r in self.runs if r.fold == fold]
            gaps.append(max(scores) - min(scores))
        return (
            f"Development data only. {self.settings.design} splits, {len(values)} fits. "
            f"Observed {self.metric} ranged from {min(values):.5g} to {max(values):.5g}. "
            f"Largest spread across training seeds within a fold {max(gaps):.5g}. "
            "The range describes these runs. It is not a confidence interval or a guarantee for new users."
        )


def splits(X, y, s, key=None):
    if not X.index.is_unique or not X.index.equals(y.index) or y.isna().any():
        raise ValueError("Use aligned unique rows and known outcomes")
    if s.design == "random":
        if key is not None:
            raise ValueError("Declare the intended split design")
        if s.task == "classification" and y.value_counts().min() < s.folds:
            raise ValueError("Too few examples per class for stratification")
        splitter = StratifiedKFold if s.task == "classification" else KFold
        yield from splitter(s.folds, shuffle=True, random_state=s.split_seed).split(
            X, y
        )
        return
    if (
        not isinstance(key, pd.Series)
        or not key.index.equals(X.index)
        or key.isna().any()
    ):
        raise ValueError("Supply the aligned group or time series separately")
    if s.design == "group":
        yield from GroupKFold(s.folds).split(X, y, key)
        return
    if not (
        pd.api.types.is_datetime64_any_dtype(key.dtype)
        or pd.api.types.is_numeric_dtype(key.dtype)
    ):
        raise ValueError("Use parsed times or numerical chronological order")
    if (
        pd.api.types.is_numeric_dtype(key.dtype)
        and not np.isfinite(key.to_numpy(dtype=float)).all()
    ):
        raise ValueError("Invalid chronology")
    ordered = np.sort(key.unique())
    for past, future in TimeSeriesSplit(s.folds).split(ordered):
        yield (
            np.flatnonzero(key.isin(ordered[past])),
            np.flatnonzero(key.isin(ordered[future])),
        )


def radius(errors, alpha):
    values = np.asarray(errors, dtype=float)
    if (
        values.ndim != 1
        or not np.all(np.isfinite(values))
        or np.any(values < 0)
        or not 0 < alpha < 1
    ):
        raise ValueError("Use finite absolute errors and a valid error rate")
    rank = int(
        ((len(values) + 1) * (1 - Decimal(str(alpha)))).to_integral_value(
            rounding=ROUND_CEILING
        )
    )
    if rank > len(values):
        return None
    return float(np.partition(values, rank - 1)[rank - 1])


def score_interval(losses, seed):
    """Percentile MAE interval, bounded by a fixed draw budget."""
    if len(losses) < 30 or len(losses) > 10000 or np.ptp(losses) == 0:
        return None
    rng = np.random.default_rng(seed)
    draws = np.concatenate(
        [rng.choice(losses, (20, len(losses))).mean(axis=1) for _ in range(50)]
    )
    return tuple(np.quantile(draws, [0.025, 0.975]))


def study(X, y, estimator, settings, *, key=None):
    """Supply development rows and a cloneable pipeline including all learned transforms."""
    if len(X) > 100000 or X.size > 5000000:
        raise ValueError("Study exceeds the development data budget")
    rows = []
    source = hashlib.sha256()
    source.update(repr(list(zip(X.columns, X.dtypes, strict=True))).encode())
    for data in (X, y, key):
        if data is not None:
            source.update(
                pd.util.hash_pandas_object(data, index=True)
                .to_numpy(dtype="<u8")
                .tobytes()
            )
    classification = settings.task == "classification"
    for fold, (fit, test) in enumerate(splits(X, y, settings, key)):
        calibration = np.array([], dtype=int)
        if not classification and settings.design == "random" and len(fit) >= 50:
            fit, calibration = train_test_split(
                fit, test_size=0.2, random_state=settings.split_seed
            )
        digest = hashlib.sha256()
        for positions in (fit, calibration, test):
            digest.update(
                np.asarray([len(positions), *positions], dtype="<i8").tobytes()
            )
        xtrain, xtest = X.iloc[fit], X.iloc[test]
        numeric = xtrain.select_dtypes(include="number")
        outside = 0
        if numeric.shape[1]:
            observed = xtest[numeric.columns]
            outside = int(
                ((observed < numeric.min()) | (observed > numeric.max()))
                .any(axis=1)
                .sum()
            )
        if classification and y.iloc[fit].nunique() < 2:
            raise ValueError("Training fold contains only one class")
        for seed in settings.seeds:
            m = clone(estimator)
            params = {
                k: seed
                for k in m.get_params(deep=True)
                if k.split("__")[-1] in {"random_state", "random_seed"}
            }
            if not params and len(settings.seeds) > 1:
                raise ValueError("No controllable training seed")
            m.set_params(**params)
            m.fit(xtrain, y.iloc[fit])

            def predict(data, model=m):
                raw = model.predict(data)
                if isinstance(raw, (pd.DataFrame, pd.Series)) and not raw.index.equals(
                    data.index
                ):
                    raise ValueError("Prediction order differs")
                values = np.asarray(raw).reshape(-1)
                if len(values) != len(data) or pd.isna(values).any():
                    raise ValueError("Missing or misaligned predictions")
                return values

            prediction = predict(xtest)
            observed_y = y.iloc[test].to_numpy()
            width = covered = None
            interval = None
            if classification:
                score = float(np.mean(observed_y == prediction))
                if settings.independent_rows:
                    interval = wilson(int(np.sum(observed_y == prediction)), len(test))
            else:
                errors = np.abs(observed_y.astype(float) - prediction.astype(float))
                score = float(errors.mean())
                if settings.independent_rows:
                    interval = score_interval(errors, settings.split_seed + fold)
                if len(calibration):
                    residuals = np.abs(
                        y.iloc[calibration].to_numpy(dtype=float)
                        - predict(X.iloc[calibration]).astype(float)
                    )
                    width = radius(residuals, settings.alpha)
                    if width is not None:
                        covered = int((errors <= width).sum())
            rows.append(
                FoldCheck(
                    interval95=interval,
                    fold=fold,
                    seed=seed,
                    fitted=len(fit),
                    calibration=len(calibration),
                    evaluated=len(test),
                    split_sha256=digest.hexdigest(),
                    value=score,
                    radius=width,
                    covered=covered,
                    outside_training_range=outside,
                )
            )
    return Reliability(
        estimator=type(estimator).__module__ + "." + type(estimator).__qualname__,
        data_digest=source.hexdigest(),
        settings=settings,
        metric="accuracy" if classification else "mae",
        runs=rows,
    )
