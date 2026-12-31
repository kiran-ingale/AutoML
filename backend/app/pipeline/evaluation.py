"""Evaluate already-chosen models on one untouched outer split."""

import hashlib
from typing import Any

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.metrics import (
    accuracy_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_fscore_support,
    r2_score,
    roc_auc_score,
)
from sklearn.preprocessing import LabelEncoder

from backend.app.pipeline.preprocessing import PreparedDataset
from backend.app.schemas.evaluation import (
    EvaluationResult,
    EvaluationSplit,
    LeaderboardEntry,
    Metric,
    MetricName,
    ModelScores,
)
from backend.app.schemas.training import EvaluationMetric


class EvaluationError(ValueError):
    """The final predictions cannot be associated with a valid evaluation."""


def signed_score(metric: Metric) -> float | None:
    """Keep the existing higher-is-better score_test convention for the run API."""
    if metric.value is None:
        return None
    return -metric.value if metric.direction == "lower" else metric.value


def _metric(name: MetricName, value: float | None) -> Metric:
    if name in {"root_mean_squared_error", "mean_absolute_error"}:
        return Metric(value=value, direction="lower", unit="target_units")
    if name == "log_loss":
        return Metric(value=value, direction="lower", unit="nats")
    if name == "r2":
        return Metric(value=value, direction="higher", unit="dimensionless")
    return Metric(value=value, direction="higher", unit="fraction")


def _regression_scores(
    model: str, y: pd.Series, predictions: np.ndarray
) -> ModelScores:
    warnings = []
    r2 = None
    if len(y) < 2 or y.nunique() < 2:
        warnings.append("R-squared requires at least two distinct test targets.")
    else:
        r2 = float(r2_score(y, predictions))
    rmse = float(np.sqrt(mean_squared_error(y, predictions)))
    mae = float(mean_absolute_error(y, predictions))
    return ModelScores(
        model=model,
        metrics={
            "root_mean_squared_error": _metric("root_mean_squared_error", rmse),
            "mean_absolute_error": _metric("mean_absolute_error", mae),
            "r2": _metric("r2", r2),
        },
        warnings=warnings,
    )


def _aligned_probabilities(
    probabilities: Any, classes: Any, labels: np.ndarray, index: pd.Index
) -> np.ndarray | None:
    if probabilities is None:
        return None
    if isinstance(probabilities, pd.DataFrame):
        if not probabilities.index.equals(index):
            return None
        classes = probabilities.columns
    if classes is None:
        return None
    columns = pd.Index(classes)
    if not columns.is_unique or len(columns) != len(labels):
        return None
    order = columns.get_indexer(labels)
    try:
        values = np.asarray(probabilities, dtype=float)
    except (TypeError, ValueError):
        return None
    if (
        values.shape != (len(index), len(labels))
        or (order < 0).any()
        or not np.isfinite(values).all()
        or (values < 0).any()
        or (values > 1).any()
        or not np.allclose(values.sum(axis=1), 1, atol=1e-6)
    ):
        return None
    aligned = values[:, order]
    return aligned / aligned.sum(axis=1, keepdims=True)


def _classification_scores(
    model: str,
    y: pd.Series,
    predictions: np.ndarray,
    encoder: LabelEncoder,
    probabilities: Any,
    classes: Any,
) -> ModelScores:
    warnings = []
    labels = encoder.classes_
    binary = len(labels) == 2
    try:
        actual = encoder.transform(y)
        predicted = encoder.transform(predictions)
    except (ValueError, TypeError) as exc:
        raise EvaluationError(
            "Test or predicted labels differ from training classes."
        ) from exc
    # Work with indices so string/boolean labels and reversed probability columns
    # use the same positive class for F1, log loss, and ROC AUC.
    indices = np.arange(len(labels))
    precision, recall, f1, support = precision_recall_fscore_support(
        actual, predicted, labels=indices, zero_division=0
    )
    predicted_counts = np.bincount(predicted, minlength=len(labels))
    if binary:
        p = float(precision[1]) if predicted_counts[1] else None
        r = float(recall[1]) if support[1] else None
        f = float(f1[1]) if predicted_counts[1] + support[1] else None
        if p is None:
            warnings.append("Precision is undefined without positive predictions.")
        if r is None:
            warnings.append("Recall is undefined without positive test examples.")
        if f is None:
            warnings.append("F1 is undefined without positive predictions or examples.")
    else:
        p, r, f = (float(np.mean(v)) for v in (precision, recall, f1))
        if (predicted_counts == 0).any() or (support == 0).any():
            warnings.append(
                "Undefined per-class scores contribute zero to macro averages."
            )

    proba = _aligned_probabilities(probabilities, classes, labels, y.index)
    auc = loss = None
    if proba is None:
        warnings.append(
            "ROC AUC and log loss require valid, class-aligned probabilities."
        )
    else:
        loss = float(log_loss(actual, proba, labels=indices))
        if (support == 0).any():
            warnings.append("ROC AUC requires every training class in the test split.")
        elif binary:
            auc = float(roc_auc_score(actual, proba[:, 1]))
        else:
            auc = float(
                roc_auc_score(actual, proba, multi_class="ovr", average="macro")
            )

    return ModelScores(
        model=model,
        metrics={
            "accuracy": _metric("accuracy", float(accuracy_score(actual, predicted))),
            "precision": _metric("precision", p),
            "recall": _metric("recall", r),
            "f1": _metric("f1", f),
            "roc_auc": _metric("roc_auc", auc),
            "log_loss": _metric("log_loss", loss),
        },
        warnings=warnings,
    )


def validation_metric(
    *,
    metric: EvaluationMetric,
    y_fit: pd.Series,
    y_valid: pd.Series,
    predictions: Any,
    probabilities: Any = None,
    probability_classes: Any = None,
) -> Metric:
    """Reuse the product's metric definitions without creating a final-test result."""
    if y_fit.index.intersection(y_valid.index).size:
        raise EvaluationError("Inner fit and validation rows overlap.")
    if isinstance(predictions, pd.Series) and not predictions.index.equals(
        y_valid.index
    ):
        raise EvaluationError("Validation prediction order differs from the labels.")
    values = np.asarray(predictions)
    if values.shape != (len(y_valid),):
        raise EvaluationError("Expected one prediction per validation row.")
    if metric in {"root_mean_squared_error", "mean_absolute_error", "r2"}:
        scores = _regression_scores("trial", y_valid, values)
    else:
        scores = _classification_scores(
            "trial",
            y_valid,
            values,
            LabelEncoder().fit(y_fit),
            probabilities,
            probability_classes,
        )
    result = scores.metrics[metric]
    if result.value is None:
        raise EvaluationError(f"Validation metric {metric} is undefined.")
    return result


def _rank(entries: list[LeaderboardEntry], metric: EvaluationMetric) -> None:
    scores = {entry.model: signed_score(entry.metrics[metric]) for entry in entries}

    def sort_key(entry: LeaderboardEntry) -> tuple[float, str]:
        value = scores[entry.model]
        return (float("inf") if value is None else -value, entry.model)

    entries.sort(key=sort_key)
    previous = rank = None
    for position, entry in enumerate(entries, start=1):
        score = scores[entry.model]
        if score is None:
            continue
        if score != previous:
            rank = position
        entry.rank = rank
        previous = score


def evaluate_models(
    prepared: PreparedDataset,
    *,
    selected_model: str,
    primary_metric: EvaluationMetric,
    predictions: dict[str, Any],
    probabilities: dict[str, Any] | None = None,
    probability_classes: Any = None,
) -> EvaluationResult:
    """Score one attempt. Ranking never changes the preselected model."""
    if selected_model not in predictions:
        raise EvaluationError("Missing predictions for the selected model.")
    train, test = prepared.y_train, prepared.y_validation
    if prepared.summary.holdout_role != "final_test":
        raise EvaluationError("A tuning split cannot be reported as a final test.")
    if train.index.intersection(test.index).size:
        raise EvaluationError("Training and test rows overlap.")
    if not train.index.equals(prepared.X_train_raw.index) or not test.index.equals(
        prepared.X_validation_raw.index
    ):
        raise EvaluationError("Feature and target row order differ.")
    summary = prepared.summary
    # The CSV is scoped to the run. Hash both ordered row lists without exporting rows.
    digest = hashlib.sha256()
    for series in (train, test):
        digest.update(len(series).to_bytes(8, "little"))
        digest.update(np.asarray(series.index, dtype="<i8").tobytes())
    split = EvaluationSplit(
        method=summary.split_method,
        random_state=summary.random_state,
        test_size=summary.test_size,
        training_rows=len(train),
        test_rows=len(test),
        row_indices_sha256=digest.hexdigest(),
    )
    encoder = None
    labels = None
    if summary.task_type == "classification":
        encoder = LabelEncoder().fit(train)
        labels = encoder.classes_.tolist()
        baseline = DummyClassifier(strategy="prior").fit(prepared.X_train_raw, train)
        baseline_scores = _classification_scores(
            "class_prior",
            test,
            baseline.predict(prepared.X_validation_raw),
            encoder,
            baseline.predict_proba(prepared.X_validation_raw),
            baseline.classes_,
        )
    else:
        mean = DummyRegressor(strategy="mean").fit(prepared.X_train_raw, train)
        baseline_scores = _regression_scores(
            "training_mean", test, mean.predict(prepared.X_validation_raw)
        )

    entries = []
    for model, raw in predictions.items():
        if isinstance(raw, pd.Series) and not raw.index.equals(test.index):
            raise EvaluationError("Prediction row order differs from the test split.")
        values = np.asarray(raw)
        if values.shape != (len(test),):
            raise EvaluationError("Expected one prediction per test row.")
        if encoder is not None:
            scores = _classification_scores(
                model,
                test,
                values,
                encoder,
                (probabilities or {}).get(model),
                probability_classes,
            )
        else:
            scores = _regression_scores(model, test, values)
        if primary_metric not in scores.metrics:
            raise EvaluationError("Primary metric is incompatible with the task.")
        entries.append(
            LeaderboardEntry(**scores.model_dump(), selected=model == selected_model)
        )
    _rank(entries, primary_metric)
    return EvaluationResult(
        task_type=summary.task_type,
        target_column=summary.target_column,
        split=split,
        primary_metric=primary_metric,
        selected_model=selected_model,
        class_labels=labels,
        positive_class=labels[1] if labels and len(labels) == 2 else None,
        averaging=("binary" if len(labels) == 2 else "macro") if labels else None,
        leaderboard=entries,
        baseline=baseline_scores,
    )
