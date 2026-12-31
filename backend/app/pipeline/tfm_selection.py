"""Historical paired TFM selection used for offline benchmarks."""

import logging
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from sklearn.model_selection import train_test_split

from backend.app.pipeline import tfm_path
from backend.app.pipeline.evaluation import validation_metric
from backend.app.pipeline.gbdt_path import (
    DEFAULT_METRIC,
    SUPPORTED_METRICS,
    TaskType,
    TrainingError,
)
from backend.app.pipeline.router import TABICL_MIN_ROWS
from backend.app.pipeline.tfm_evidence import (
    _winner,
    offline_tfm_choice,
    training_profile,
)
from backend.app.schemas.routing import TFMProfile
from backend.app.schemas.training import EvaluationMetric

Engine = Literal["tabpfn", "tabicl"]
logger = logging.getLogger(__name__)
Device = Literal["cpu", "cuda"]
ENGINES: tuple[Engine, ...] = ("tabpfn", "tabicl")

# Conservative policy parameters, not claims about either model's accuracy.
MIN_VALIDATION_ROWS = 20
VALIDATION_FRACTION = 0.20


@dataclass(frozen=True)
class TFMTrial:
    metric: EvaluationMetric
    random_state: int
    training_rows: int
    validation_rows: int
    scores: dict[str, float]
    failures: dict[str, str]


@dataclass(frozen=True)
class TFMDecision:
    engine: str
    basis: str
    rationale: str
    pending: bool = False
    profile: TFMProfile | None = None
    matched_datasets: tuple[str, ...] = ()
    trial: TFMTrial | None = None

    def as_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["matched_datasets"] = list(self.matched_datasets)
        if self.profile is not None:
            result["profile"] = self.profile.model_dump(mode="json")
        return result


def _trial_score(
    engine: Engine,
    device: Device,
    task_type: TaskType,
    seed: int,
    metric: EvaluationMetric,
    X_fit: pd.DataFrame,
    y_fit: pd.Series,
    X_valid: pd.DataFrame,
    y_valid: pd.Series,
) -> float:
    model = tfm_path._create_tfm(
        engine=engine,
        device=device,
        task_type=task_type,
        random_state=seed,
    )
    model.fit(X_fit.copy(), y_fit.copy())
    predictions = model.predict(X_valid.copy())
    probabilities = (
        model.predict_proba(X_valid.copy())
        if metric in {"log_loss", "roc_auc"}
        else None
    )
    score = validation_metric(
        metric=metric,
        y_fit=y_fit,
        y_valid=y_valid,
        predictions=predictions,
        probabilities=probabilities,
        probability_classes=getattr(model, "classes_", None),
    )
    assert score.value is not None
    return score.value


def resolve_tfm(
    *,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    task_type: TaskType,
    evaluation_metric: EvaluationMetric | None,
    random_state: int,
    device: Device,
    fallback: Engine,
    evidence_path: Path | None,
) -> TFMDecision:
    """Called after eligibility checks and the outer split, before the final fit."""
    if not X_train.index.equals(y_train.index) or X_train.empty:
        raise TrainingError("Invalid training partition for TFM selection.")
    metric = evaluation_metric or DEFAULT_METRIC[task_type]
    profile = training_profile(X_train, y_train, task_type)
    problem = (
        "regression"
        if task_type == "regression"
        else ("binary" if profile.class_count == 2 else "multiclass")
    )
    if metric not in SUPPORTED_METRICS[problem]:
        raise TrainingError(f"Metric {metric!r} is not supported for {problem}.")
    choice, ids, reason = offline_tfm_choice(evidence_path, profile, device, metric)
    if choice:
        return TFMDecision(
            choice, "matched_profiles", reason, profile=profile, matched_datasets=ids
        )

    def skip(why: str) -> TFMDecision:
        return TFMDecision(
            fallback,
            "validation_unavailable",
            f"{reason} Trial skipped because {why}. Keeping {fallback}.",
            profile=profile,
            matched_datasets=ids,
        )

    n = len(y_train)
    size = min(math.ceil(n * VALIDATION_FRACTION), n - TABICL_MIN_ROWS)
    classes = profile.class_count or 0
    if size < max(MIN_VALIDATION_ROWS, classes) or n - size < classes:
        return skip(
            f"a shared split requires at least {TABICL_MIN_ROWS} fit rows "
            f"and {max(MIN_VALIDATION_ROWS, classes)} validation rows"
        )
    if classes and y_train.value_counts().min() < 2:
        return skip("a class has fewer than two training examples")
    seed = (random_state + 10_000) % (2**32)
    X_fit, X_valid, y_fit, y_valid = train_test_split(
        X_train,
        y_train,
        test_size=size,
        random_state=seed,
        stratify=y_train if classes else None,
    )
    if classes and (y_fit.nunique() != classes or y_valid.nunique() != classes):
        return skip("the stratified split would omit a class")
    if y_fit.nunique() < 2 or (metric == "r2" and y_valid.nunique() < 2):
        return skip("the split lacks the target variation required for this metric")
    useful = X_fit.columns[X_fit.nunique(dropna=True) > 1]
    if not len(useful):
        return skip("no feature varies within the trial fit rows")

    scores: dict[str, float] = {}
    failures: dict[str, str] = {}
    for engine in ENGINES:
        try:
            scores[engine] = _trial_score(
                engine,
                device,
                task_type,
                random_state,
                metric,
                X_fit[useful],
                y_fit,
                X_valid[useful],
                y_valid,
            )
        except Exception as exc:  # noqa: BLE001 - isolate third-party estimator failures
            # Model libraries can include data or credentials in exception messages.
            failures[engine] = type(exc).__name__
            logger.warning(
                "TFM validation failed for %s (%s)", engine, type(exc).__name__
            )
    trial = TFMTrial(metric, seed, len(y_fit), len(y_valid), scores, failures)
    if not scores:
        basis, choice, outcome = (
            "validation_failed",
            fallback,
            "Both TFM trials failed.",
        )
    elif failures:
        choice = next(e for e in ENGINES if e in scores)
        basis = "validation_single_success"
        outcome = f"Only {choice} completed validation. The other trial failed."
    else:
        winner = _winner(metric, scores["tabpfn"], scores["tabicl"])
        choice = winner or fallback
        basis = "validation_winner" if winner else "validation_tie"
        outcome = (
            f"{choice} won on {metric}."
            if winner
            else f"Tied on {metric}. Keeping {fallback}."
        )
    return TFMDecision(
        choice,
        basis,
        f"{reason} {len(y_valid)} training rows held out for validation. {outcome}",
        profile=profile,
        matched_datasets=ids,
        trial=trial,
    )
