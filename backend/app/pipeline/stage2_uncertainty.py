"""Portable, prefit Stage 2 inference. No model is fitted during routing."""

import hashlib
import importlib.metadata
import inspect
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    ValidationError,
    model_validator,
)

from backend.app.pipeline import tfm_path
from backend.app.pipeline.portfolio_router import FEATURE_NAMES, portfolio_features

FEATURES = (*FEATURE_NAMES, "classes_categorical", "classes_linear", "width_weak")
Task = Literal["classification", "regression"]
Stratum = Literal["binary", "multiclass", "regression"]


def expand_features(features) -> tuple[float, ...]:
    return (
        *features,
        features[10] * features[2],
        features[10] * features[4],
        features[1] * features[12],
    )


def training_features(X: pd.DataFrame, y: pd.Series, task: Task) -> tuple[float, ...]:
    return expand_features(portfolio_features(X, y, task))


def stratum(features, task: Task) -> Stratum:
    if task == "regression":
        return "regression"
    return "multiclass" if features[10] > math.log2(3) + 1e-8 else "binary"


def adapter_signature() -> str:
    descriptor = {
        "packages": {p: importlib.metadata.version(p) for p in ("tabpfn", "tabicl")},
        "factory": hashlib.sha256(
            inspect.getsource(tfm_path._create_tfm).encode()
        ).hexdigest(),
        "classifier": tfm_path.TABICL_CLASSIFICATION_SHA256,
        "regressor": tfm_path.TABICL_REGRESSION_SHA256,
    }
    return hashlib.sha256(json.dumps(descriptor, sort_keys=True).encode()).hexdigest()


class FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class SupportGroup(FrozenModel):
    dataset_id: str = Field(min_length=1, max_length=128)
    features: tuple[FiniteFloat, ...]
    split_variance: FiniteFloat = Field(ge=0)
    splits: int = Field(ge=1)


class Calibration(FrozenModel):
    overprediction: FiniteFloat = Field(ge=0)
    underprediction: FiniteFloat = Field(ge=0)
    dataset_ids: tuple[str, ...] = Field(min_length=4)


class UncertainTask(FrozenModel):
    kind: Literal["prior", "ridge"]
    enabled: bool
    quantile: Literal[0.5, 0.75, 0.9]
    min_gain: FiniteFloat = Field(ge=0, le=1)
    center: tuple[FiniteFloat, ...]
    scale: tuple[FiniteFloat, ...]
    coefficients: tuple[tuple[FiniteFloat, ...], ...] = Field(
        min_length=16, max_length=128
    )
    groups: tuple[SupportGroup, ...] = Field(min_length=8)
    calibration: dict[Stratum, Calibration]

    @model_validator(mode="after")
    def dimensions(self):
        ids = {g.dataset_id for g in self.groups}
        if (
            len(ids) != len(self.groups)
            or len(self.center) != len(FEATURES)
            or len(self.scale) != len(FEATURES)
            or any(s <= 0 for s in self.scale)
            or any(len(g.features) != len(FEATURES) for g in self.groups)
            or any(len(c) != len(FEATURES) + 1 for c in self.coefficients)
            or any(
                len(c.dataset_ids) != len(set(c.dataset_ids))
                or not set(c.dataset_ids) <= ids
                for c in self.calibration.values()
            )
        ):
            raise ValueError("Invalid coefficient, support or calibration dimensions.")
        return self


class UncertaintyArtifact(FrozenModel):
    version: Literal["cpu_tfm_uncertainty_v1"]
    model_id: str = Field(min_length=1, max_length=128)
    adapter_signature: str = Field(pattern=r"^[a-f0-9]{64}$")
    test_size: FiniteFloat = Field(gt=0, lt=0.5)
    models: dict[Task, UncertainTask]


@dataclass(frozen=True)
class UncertaintyPrediction:
    engine: Literal["tabpfn", "tabicl"] | None
    mean_delta: float | None
    lower_delta: float | None
    upper_delta: float | None
    standard_deviation: float | None
    matched_datasets: tuple[str, ...]
    rationale: str


def distribution(model: UncertainTask, features, task: Task):
    """Bootstrap variation plus locally estimated repeated-split variation."""
    query = np.asarray(features, dtype=float)
    z = np.r_[1.0, (query - np.asarray(model.center)) / np.asarray(model.scale)]
    predictions = np.asarray(model.coefficients) @ z
    same = [
        g
        for g in model.groups
        if stratum(g.features, task) == stratum(features, task)
        and abs(g.features[0] - query[0]) <= 2
        and abs(g.features[1] - query[1]) <= 2
    ]
    if not same:
        return float(predictions.mean()), float(predictions.std(ddof=1)), (), False
    distances = np.asarray(
        [
            np.sqrt(
                np.mean(
                    np.square(
                        (np.asarray(g.features) - query) / np.asarray(model.scale)
                    )
                )
            )
            for g in same
        ]
    )
    indices = np.argsort(distances, kind="stable")[:5]
    local_variance = np.average(
        [same[i].split_variance for i in indices],
        weights=1 / (0.25 + distances[indices] ** 2),
    )
    sigma = math.sqrt(max(float(predictions.var(ddof=1) + local_variance), 1e-8))
    supported = len(distances) >= 2 and np.partition(distances, 1)[1] <= 2.5
    return (
        float(predictions.mean()),
        sigma,
        tuple(same[i].dataset_id for i in indices),
        bool(supported),
    )


def evaluate_task(model: UncertainTask, features, task: Task) -> UncertaintyPrediction:
    """Inspect a frozen candidate; callers must separately enforce enabled status."""
    empty = (None, None, None, None, None, ())
    if len(features) != len(FEATURES) or not np.isfinite(features).all():
        return UncertaintyPrediction(
            *empty, "Invalid training profile; use size fallback."
        )
    mean, sigma, groups, covered = distribution(model, features, task)
    calibration = model.calibration.get(stratum(features, task))
    if not covered or calibration is None:
        return UncertaintyPrediction(
            None,
            mean,
            None,
            None,
            sigma,
            groups,
            "Insufficient independent profile/calibration coverage; use size fallback.",
        )
    lower = mean - calibration.overprediction * sigma
    upper = mean + calibration.underprediction * sigma
    engine = (
        "tabicl"
        if lower > model.min_gain
        else "tabpfn"
        if upper < -model.min_gain
        else None
    )
    unit = "accuracy fraction" if task == "classification" else "log RMSE ratio"
    message = (
        f"Frozen Stage 2 {model.kind}: estimated TabICL advantage {mean:.5g}, "
        f"empirical range [{lower:.5g}, {upper:.5g}] ({unit}); "
        f"group-calibrated quantile {model.quantile:g}, switch margin {model.min_gain:g}. "
        + (f"Selected {engine}." if engine else "Uncertain; use size fallback.")
    )
    return UncertaintyPrediction(engine, mean, lower, upper, sigma, groups, message)


def uncertainty_choice(
    path: Path, features, task: Task, device: str, metric: str, test_size: float
):
    fallback = (
        None,
        (),
        "No compatible uncertainty-aware Stage 2 decision; use size fallback.",
    )
    expected = "accuracy" if task == "classification" else "root_mean_squared_error"
    if device != "cpu" or metric != expected:
        return fallback
    try:
        artifact = UncertaintyArtifact.model_validate_json(path.read_bytes())
        if (
            artifact.test_size != test_size
            or artifact.adapter_signature != adapter_signature()
        ):
            return fallback
    except (OSError, ValidationError, importlib.metadata.PackageNotFoundError):
        return fallback
    model = artifact.models.get(task)
    if model is None or not model.enabled:
        return (
            None,
            (),
            "Dataset-excluded validation did not approve this Stage 2 task; use size fallback.",
        )
    prediction = evaluate_task(model, features, task)
    return (
        prediction.engine,
        prediction.matched_datasets,
        f"{artifact.model_id}: {prediction.rationale}",
    )
