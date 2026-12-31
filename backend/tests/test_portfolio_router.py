import numpy as np
import pytest
from pydantic import ValidationError
from sklearn.ensemble import ExtraTreesRegressor

from backend.app.pipeline.portfolio_router import (
    FEATURE_NAMES,
    PortfolioNode,
    PortfolioTree,
    predict_losses,
)
from backend.app.pipeline.portfolio_training import (
    fit_task,
    predict_index,
    validate_task,
)


def test_exported_forest_preserves_offline_regressor_predictions():
    rng = np.random.default_rng(951)
    features = rng.normal(size=(12, len(FEATURE_NAMES)))
    losses = rng.uniform(size=(12, 3))
    rows = [
        {"dataset": f"group-{i}", "features": x.tolist(), "losses": y.tolist()}
        for i, (x, y) in enumerate(zip(features, losses, strict=True))
    ]
    model = fit_task("forest3", rows)
    expected = ExtraTreesRegressor(
        n_estimators=48,
        max_depth=3,
        min_samples_leaf=2,
        max_features=0.75,
        random_state=29183,
        n_jobs=1,
    ).fit(features, losses)
    query = rng.normal(size=(5, len(FEATURE_NAMES)))
    np.testing.assert_allclose(
        [predict_losses(model, row) for row in query],
        expected.predict(query),
    )


def test_serialized_tree_rejects_a_cycle():
    with pytest.raises(ValidationError):
        PortfolioTree(
            nodes=(
                PortfolioNode(
                    feature=0, threshold=0.0, left=0, right=0, losses=(0.0, 0.0, 0.0)
                ),
            )
        )


def test_offline_validation_keeps_production_coverage_and_switch_margin():
    features = [9.0, 3.0, *([0.0] * (len(FEATURE_NAMES) - 2))]
    rows = [
        {"dataset": f"group-{i}", "features": features, "losses": [0.0, 0.1, 0.2]}
        for i in range(8)
    ]
    model = fit_task("prior", rows)
    query = {"input_features": 8, "features": features}
    assert predict_index(model, query) == 0
    outside = {**query, "features": [13.0, *features[1:]]}
    assert predict_index(model, outside) == 1
    near_tie = fit_task("prior", [{**r, "losses": [0.0, 0.005, 0.2]} for r in rows])
    assert predict_index(near_tie, query) == 1


def test_classification_prior_can_capture_consistent_subpercentage_gains():
    features = [9.0, 3.0, *([0.0] * (len(FEATURE_NAMES) - 2))]
    rows = [
        {
            "dataset": f"group-{i}",
            "features": features,
            "losses": [0.02, 0.008, 0.002],
            "input_features": 8,
            "task": "classification",
        }
        for i in range(8)
    ]
    model, validation = validate_task(rows, "classification")
    assert model.kind == "prior" and model.min_improvement == 0
    assert predict_index(model, rows[0]) == 2
    assert validation["nested_mean_regret"] < validation["baseline_mean_regret"]
