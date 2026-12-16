from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from backend.app.pipeline.evaluation import EvaluationError, evaluate_models
from backend.app.pipeline.preprocessing import prepare_dataset


def classification(labels=("no", "yes")):
    return prepare_dataset(
        pd.DataFrame({"x": range(10 * len(labels)), "target": list(labels) * 10}),
        target_column="target",
        task_type="classification",
    )


def regression():
    return prepare_dataset(
        pd.DataFrame({"x": range(20), "target": range(20)}),
        target_column="target",
        task_type="regression",
    )


def test_binary_scores_align_probability_columns_and_use_positive_label():
    data = classification()
    y = pd.Series(["no", "no", "yes", "yes"], index=data.y_validation.index)
    scores = evaluate_models(
        replace(data, y_validation=y),
        selected_model="classifier",
        primary_metric="f1",
        predictions={"classifier": ["no", "yes", "yes", "yes"]},
        probabilities={"classifier": [[0.1, 0.9], [0.7, 0.3], [0.8, 0.2], [0.9, 0.1]]},
        probability_classes=["yes", "no"],
    )
    metrics = scores.leaderboard[0].metrics
    assert scores.positive_class == "yes"
    assert scores.averaging == "binary"
    assert metrics["accuracy"].value == 0.75
    assert metrics["precision"].value == pytest.approx(2 / 3)
    assert metrics["recall"].value == 1
    assert metrics["f1"].value == pytest.approx(0.8)
    assert metrics["roc_auc"].value == 1
    assert metrics["log_loss"].value == pytest.approx(
        -np.log([0.9, 0.3, 0.8, 0.9]).mean()
    )
    assert metrics["log_loss"].direction == "lower"
    assert scores.baseline.metrics["accuracy"].value == 0.5
    assert scores.baseline.metrics["log_loss"].value == pytest.approx(np.log(2))


def test_multiclass_averaging_and_labeled_probabilities():
    data = classification(("red", "green", "blue"))
    y = data.y_validation
    probabilities = pd.get_dummies(y, dtype=float)[["red", "green", "blue"]]
    predictions = y.copy()
    predictions.loc[y == "green"] = "red"
    scores = evaluate_models(
        data,
        selected_model="a",
        primary_metric="accuracy",
        predictions={"a": predictions},
        probabilities={"a": probabilities},
    )
    assert scores.positive_class is None
    assert scores.averaging == "macro"
    metrics = scores.leaderboard[0].metrics
    assert metrics["recall"].value == pytest.approx(2 / 3)
    assert metrics["precision"].value == pytest.approx(0.5)
    assert metrics["f1"].value == pytest.approx(5 / 9)
    assert metrics["roc_auc"].value == 1
    assert metrics["log_loss"].value == pytest.approx(0)
    assert scores.leaderboard[0].warnings


@pytest.mark.parametrize("proba", [None, [[0.7, 0.7]] * 4, [[np.nan, 0.4]] * 4])
def test_unavailable_probabilities_and_undefined_precision_are_explicit(proba):
    scores = evaluate_models(
        classification(),
        selected_model="a",
        primary_metric="roc_auc",
        predictions={"a": ["no"] * 4},
        probabilities={"a": proba},
        probability_classes=["no", "yes"],
    )
    row = scores.leaderboard[0]
    assert row.rank is None
    assert row.metrics["accuracy"].value == 0.5
    assert row.metrics["precision"].value is None
    assert row.metrics["f1"].value == 0
    assert row.metrics["roc_auc"].value is None
    assert row.metrics["log_loss"].value is None
    assert any("probabilities" in warning for warning in row.warnings)
    assert any("Precision" in warning for warning in row.warnings)


def test_regression_metrics_rank_by_error_and_keep_original_selection():
    data = regression()
    y = pd.Series([1, 2, 3, 4], index=data.y_validation.index)
    scores = evaluate_models(
        replace(data, y_validation=y),
        selected_model="selected",
        primary_metric="root_mean_squared_error",
        predictions={"selected": [1, 2, 2, 6], "second": y, "first": y},
    )
    assert [(r.model, r.rank) for r in scores.leaderboard] == [
        ("first", 1),
        ("second", 1),
        ("selected", 3),
    ]
    row = scores.leaderboard[-1]
    assert row.selected and scores.selected_model == "selected"
    assert row.metrics["root_mean_squared_error"].value == pytest.approx(np.sqrt(1.25))
    assert row.metrics["mean_absolute_error"].value == pytest.approx(0.75)
    assert row.metrics["r2"].value == pytest.approx(0)
    assert row.metrics["r2"].direction == "higher"
    assert row.metrics["mean_absolute_error"].unit == "target_units"
    expected_baseline = (y - data.y_train.mean()).abs().mean()
    assert scores.baseline.metrics["mean_absolute_error"].value == pytest.approx(
        expected_baseline
    )


def test_constant_targets_leave_r2_unranked_without_losing_other_scores():
    data = regression()
    y = pd.Series([5] * 4, index=data.y_validation.index)
    scores = evaluate_models(
        replace(data, y_validation=y),
        selected_model="mean",
        primary_metric="r2",
        predictions={"mean": [4] * 4},
    )
    row = scores.leaderboard[0]
    assert row.rank is None and row.metrics["r2"].value is None
    assert row.metrics["mean_absolute_error"].value == 1
    assert row.warnings


def test_rejects_misaligned_prediction_rows_and_overlapping_partitions():
    data = regression()
    with pytest.raises(EvaluationError, match="tuning split"):
        evaluate_models(
            replace(
                data,
                summary=data.summary.model_copy(update={"holdout_role": "validation"}),
            ),
            selected_model="a",
            primary_metric="r2",
            predictions={"a": [1] * 4},
        )
    with pytest.raises(EvaluationError, match="row order"):
        evaluate_models(
            data,
            selected_model="a",
            primary_metric="r2",
            predictions={"a": data.y_validation.iloc[::-1]},
        )
    with pytest.raises(EvaluationError, match="overlap"):
        evaluate_models(
            replace(data, y_validation=data.y_train.iloc[:4]),
            selected_model="a",
            primary_metric="r2",
            predictions={"a": [1] * 4},
        )
