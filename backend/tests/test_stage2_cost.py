import copy

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from backend.app.pipeline import stage2_cost as selector
from backend.app.pipeline.stage2_cost_training import costs, fit_cost, folds
from backend.app.pipeline.stage2_rich_features import RICH_NAMES, rich_features


def constant_model(features, values=(0.05, 0.0)):
    width = len(RICH_NAMES)
    return selector.CostTask(
        enabled=True,
        feature_set="rich",
        kind="prior",
        center=tuple(features),
        scale=(1.0,) * width,
        coefficients=tuple((v, *([0.0] * width)) for v in values),
        trees=(),
        dataset_ids=tuple(f"group{i}" for i in range(16)),
        profiles=tuple(tuple(features) for _ in range(16)),
        switch_penalty=1.25,
        margin=0.005,
    )


def test_profiles_are_finite_and_describe_tail_redundancy_and_categories():
    X = pd.DataFrame(
        {
            "a": np.arange(400, dtype=float),
            "copy": np.arange(400, dtype=float),
            "missing": np.nan,
            "cat": ["a", "b"] * 200,
        }
    )
    y = pd.Series([0.0] * 399 + [1e200])
    features = rich_features(X, y, "regression")
    assert len(features) == len(RICH_NAMES) and np.isfinite(features).all()
    named = dict(zip(RICH_NAMES, features, strict=True))
    assert named["correlation_p90"] == pytest.approx(1)
    assert named["target_tail"] > 0 and named["target_skew"] > 0
    assert named["missing_columns"] == 0.25
    assert named["constant_fraction"] == 0.25
    assert rich_features(X.copy(), y.copy(), "regression") == features


def test_invalid_artifacts_and_incompatible_runtime_fall_back(tmp_path, monkeypatch):
    features = (9.0, 3.0, *([0.0] * 30))
    model = constant_model(features)
    artifact = selector.CostArtifact(
        version="cpu_stage2_cost_v1",
        model_id="fixture",
        adapter_signature="a" * 64,
        test_size=0.2,
        feature_names=RICH_NAMES,
        models={"regression": model},
    )
    monkeypatch.setattr(selector, "adapter_signature", lambda: "a" * 64)
    path = tmp_path / "model.json"
    path.write_text(artifact.model_dump_json())
    assert (
        selector.cost_choice(
            path, features, "regression", "cpu", "root_mean_squared_error", 0.2
        )[0]
        == "tabicl"
    )
    for device, metric, test_size in [
        ("cuda", "root_mean_squared_error", 0.2),
        ("cpu", "mean_absolute_error", 0.2),
        ("cpu", "root_mean_squared_error", 0.3),
    ]:
        assert (
            selector.cost_choice(
                path, features, "regression", device, metric, test_size
            )[0]
            is None
        )
    for update in (
        {"adapter_signature": "b" * 64},
        {"models": {"regression": model.model_copy(update={"enabled": False})}},
    ):
        path.write_text(artifact.model_copy(update=update).model_dump_json())
        assert (
            selector.cost_choice(
                path, features, "regression", "cpu", "root_mean_squared_error", 0.2
            )[0]
            is None
        )
    raw = model.model_dump()
    with pytest.raises(ValidationError):
        selector.CostTask.model_validate({**raw, "scale": (0.0,) * 32})
    with pytest.raises(ValidationError):
        selector.CostTask.model_validate({**raw, "profiles": raw["profiles"][:2]})
    path.write_text('{"bad":true}')
    assert (
        selector.cost_choice(
            path, features, "regression", "cpu", "root_mean_squared_error", 0.2
        )[0]
        is None
    )


def test_matching_requires_two_groups_and_penalizes_harmful_switch():
    features = (9.0, 3.0, *([0.0] * 30))
    assert (
        selector.evaluate_cost(constant_model(features, (0.02, 0.015)), features)[0]
        == "tabpfn"
    )
    assert (
        selector.evaluate_cost(constant_model(features, (0.04, 0.01)), features)[0]
        == "tabicl"
    )
    distant = (15.0, 3.0, *([0.0] * 30))
    model = constant_model(features).model_copy(
        update={"profiles": (features,) + (distant,) * 15}
    )
    assert selector.evaluate_cost(model, features)[0] is None
    assert selector.evaluate_cost(model, (*features[:-1], float("nan")))[0] is None


def observations():
    return [
        {
            "dataset": f"group{i}",
            "seed": s,
            "task": "regression",
            "features": [9.0, 3.0, *([i / 20] * 30)],
            "scores": {"tabpfn": 1.0 + i / 20, "tabicl": 1.4 - i / 100},
        }
        for i in range(20)
        for s in (1, 2)
    ]


def test_group_folds_never_split_repeats_and_training_weight_is_group_equal():
    rows = observations()
    seen = []
    for train, valid in folds(rows):
        train_ids = {r["dataset"] for r in train}
        held_ids = {r["dataset"] for r in valid}
        assert train_ids.isdisjoint(held_ids)
        seen.extend(held_ids)
    assert len(seen) == len(set(seen)) == 20
    first = fit_cost(rows, "ridge10", "rich")
    # Repeating identical observations within one group does not increase its influence.
    second = fit_cost(
        rows + [copy.deepcopy(rows[0]), copy.deepcopy(rows[1])], "ridge10", "rich"
    )
    np.testing.assert_allclose(first.coefficients, second.coefficients, atol=1e-12)
    changed = [
        {**r, "scores": {"tabpfn": 99.0, "tabicl": 1.0}}
        if r["dataset"] == "group0"
        else r
        for r in rows
    ]
    train = [r for r in rows if r["dataset"] != "group0"]
    changed_train = [r for r in changed if r["dataset"] != "group0"]
    assert fit_cost(train, "forest2", "rich") == fit_cost(
        changed_train, "forest2", "rich"
    )
    assert costs(rows[0]).min() == 0
    np.testing.assert_array_equal(
        costs({"task": "regression", "scores": {"tabpfn": 0.0, "tabicl": 0.0}}),
        [0.0, 0.0],
    )


def test_forest_export_matches_training_predictor(monkeypatch):
    import backend.app.pipeline.stage2_cost_training as training

    original = training.ExtraTreesRegressor
    fitted = []

    def capture(**kwargs):
        estimator = original(**kwargs)
        fitted.append(estimator)
        return estimator

    monkeypatch.setattr(training, "ExtraTreesRegressor", capture)
    rows = observations()
    model = fit_cost(rows, "forest3", "rich")
    for row in rows:
        expected = np.maximum(fitted[0].predict([row["features"]])[0], 0)
        engine = "tabicl" if expected[0] - 1.25 * expected[1] > 0.005 else "tabpfn"
        assert selector.evaluate_cost(model, row["features"])[0] == engine
    raw = model.model_dump()
    bad = list(raw["trees"][0])
    bad[0] = {**bad[0], "left": 0}
    with pytest.raises(ValidationError):
        selector.CostTask.model_validate(
            {**raw, "trees": (tuple(bad), *raw["trees"][1:])}
        )
