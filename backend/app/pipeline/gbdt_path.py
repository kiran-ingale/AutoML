import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from autogluon.tabular import TabularPredictor

from backend.app.pipeline.evaluation import (
    EvaluationError,
    evaluate_models,
    signed_score,
)
from backend.app.pipeline.preprocessing import PreparedDataset
from backend.app.schemas.evaluation import EvaluationResult
from backend.app.schemas.training import EvaluationMetric

logger = logging.getLogger(__name__)

TaskType = Literal["classification", "regression"]
AutoGluonProblemType = Literal["binary", "multiclass", "regression"]

SUPPORTED_METRICS: dict[AutoGluonProblemType, set[str]] = {
    "binary": {"accuracy", "f1", "roc_auc", "log_loss"},
    "multiclass": {"accuracy", "log_loss"},
    "regression": {
        "root_mean_squared_error",
        "mean_absolute_error",
        "r2",
    },
}
DEFAULT_METRIC: dict[TaskType, EvaluationMetric] = {
    "classification": "accuracy",
    "regression": "root_mean_squared_error",
}


class TrainingError(RuntimeError):
    """Raised when an AutoGluon training run cannot be completed."""


@dataclass(frozen=True)
class TrainingResult:
    model_path: Path
    leaderboard_path: Path
    leaderboard: list[dict[str, Any]]
    evaluation: EvaluationResult

    @property
    def best_model(self) -> str:
        return self.evaluation.selected_model

    @property
    def evaluation_metric(self) -> EvaluationMetric:
        return self.evaluation.primary_metric


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if pd.isna(value):
        return None
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def save_training_result(
    output_directory: Path,
    evaluation: EvaluationResult,
    validation_leaderboard: pd.DataFrame | None = None,
) -> TrainingResult:
    """Preserve native validation metadata and signed scores for existing clients."""
    metadata = {}
    if validation_leaderboard is not None:
        metadata = {
            row["model"]: _json_safe(row)
            for row in validation_leaderboard.to_dict(orient="records")
        }
    metric = evaluation.primary_metric
    leaderboard = [
        {
            **metadata.get(entry.model, {}),
            "model": entry.model,
            "score_test": signed_score(entry.metrics[metric]),
            "eval_metric": metric,
            "selected": entry.selected,
            "test_rank": entry.rank,
        }
        for entry in evaluation.leaderboard
    ]
    leaderboard_path = output_directory / "leaderboard.csv"
    pd.DataFrame(leaderboard).to_csv(leaderboard_path, index=False)
    return TrainingResult(
        model_path=output_directory / "model",
        leaderboard_path=leaderboard_path,
        leaderboard=leaderboard,
        evaluation=evaluation,
    )


def train_autogluon(
    *,
    prepared: PreparedDataset,
    target_column: str,
    task_type: TaskType,
    output_directory: Path,
    time_limit_seconds: int,
    evaluation_metric: EvaluationMetric | None = None,
    before_evaluation: Callable[[], None] | None = None,
) -> TrainingResult:
    metric = evaluation_metric or DEFAULT_METRIC[task_type]
    if task_type == "classification":
        class_count = prepared.y_train.nunique(dropna=True)
        problem_type: AutoGluonProblemType = (
            "binary" if class_count == 2 else "multiclass"
        )
    else:
        problem_type = "regression"
    if metric not in SUPPORTED_METRICS[problem_type]:
        raise TrainingError(
            f"Metric {metric!r} is not supported for {problem_type} classification."
            if problem_type != "regression"
            else f"Metric {metric!r} is not supported for regression."
        )

    model_path = output_directory / "model"
    output_directory.mkdir(parents=True, exist_ok=True)
    train_data = prepared.X_train_raw.copy()
    train_data[target_column] = prepared.y_train
    positive_class = (
        sorted(prepared.y_train.unique().tolist())[1]
        if problem_type == "binary"
        else None
    )

    try:
        predictor = TabularPredictor(
            label=target_column,
            problem_type=problem_type,
            eval_metric=metric,
            positive_class=positive_class,
            path=str(model_path),
            verbosity=2,
        )
        predictor.fit(
            train_data=train_data,
            time_limit=time_limit_seconds,
            presets="good_quality",
            num_gpus=0,
            dynamic_stacking=False,
            use_bag_holdout=True,
            fit_weighted_ensemble=False,
        )
        # AutoGluon selects and optionally refits using only the inner training data.
        selected = predictor.model_best
        validation_board = predictor.leaderboard(silent=True)
    except Exception as exc:
        logger.exception("AutoGluon training failed")
        raise TrainingError(
            f"AutoGluon training failed ({type(exc).__name__})."
        ) from exc

    if before_evaluation is not None:
        before_evaluation()
    try:
        # The outer split is never supplied to fit, calibration, or model selection.
        test_features = prepared.X_validation_raw
        predictions = predictor.predict_multi(test_features)
        probabilities = None
        if task_type == "classification" and predictor.can_predict_proba:
            probabilities = predictor.predict_proba_multi(test_features)
        evaluation = evaluate_models(
            prepared,
            selected_model=selected,
            primary_metric=metric,
            predictions=predictions,
            probabilities=probabilities,
        )
        return save_training_result(output_directory, evaluation, validation_board)
    except EvaluationError:
        raise
    except Exception as exc:
        raise EvaluationError(
            f"AutoGluon evaluation failed ({type(exc).__name__})."
        ) from exc
