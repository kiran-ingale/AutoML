"""Independent small-tree Shapley reference and Phase 1 regression checks."""

import json
import math
from dataclasses import replace
from itertools import combinations

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb
from pydantic import ValidationError

from backend.app.pipeline.preprocessing import prepare_dataset
from backend.app.pipeline.xai.contracts import Audit, Options
from backend.app.pipeline.xai.runner import AlignmentError, aligned_values, run_audit
from backend.tests.test_xai import dataset, read, save


def path_value(node, x, known):
    """Follow known splits. Average unknown branches by fitted child cover."""
    if "leaf" in node:
        return node["leaf"]
    name = node["split"]
    if name in known:
        if np.isnan(x[name]):
            child_id = node["missing"]
        else:
            child_id = node[
                "yes" if x[name] < np.float32(node["split_condition"]) else "no"
            ]
        child = next(c for c in node["children"] if c["nodeid"] == child_id)
        return path_value(child, x, known)
    return (
        sum(c["cover"] * path_value(c, x, known) for c in node["children"])
        / node["cover"]
    )


def reference(trees, x):
    """Enumerate every coalition, independently of the native contribution API."""
    features = list(x.index)
    d = len(features)
    values = {}
    for size in range(d + 1):
        for group in combinations(features, size):
            known = frozenset(group)
            values[known] = sum(path_value(t, x, known) for t in trees)
    contributions = {}
    for name in features:
        contributions[name] = math.fsum(
            (values[group | {name}] - value) / (d * math.comb(d - 1, len(group)))
            for group, value in values.items()
            if name not in group
        )
    return values[frozenset()], contributions


@pytest.mark.parametrize("width", [3, 4, 5])
def test_exact_path_shapley(tmp_path, width):
    rng = np.random.default_rng(47 + width)
    df = pd.DataFrame(rng.normal(size=(500, width)), columns=list("abcde")[:width])
    df["target"] = df.a * df.b + df.c + 0.4 * df.a
    df.loc[::7, "a"] = np.nan
    p = prepare_dataset(df, target_column="target", task_type="regression")
    model = xgb.XGBRegressor(n_jobs=1, n_estimators=8, max_depth=3, base_score=0.0)
    model.fit(p.X_train_raw, p.y_train)
    path = save(tmp_path, p, model, "xgboost")
    audit = read(run_audit(path, p, model=model, options=Options(local=100)))
    trees = [
        json.loads(t)
        for t in model.get_booster().get_dump(dump_format="json", with_stats=True)
    ]
    assert audit.status == "completed", audit.reason
    out = audit.outputs[0]
    assert len(out.examples) == 100
    independent = []
    for row in out.examples:
        x = p.X_validation_raw.loc[row.row_index].astype("float32")
        baseline, values = reference(trees, x)
        assert row.baseline == pytest.approx(baseline, abs=1e-5)
        assert row.contributions == pytest.approx(values, abs=1e-5)
        independent.append(values)
    expected = pd.DataFrame(independent).abs().mean().to_dict()
    assert out.importance == pytest.approx(expected, abs=1e-5)


@pytest.mark.parametrize(
    "config,reason",
    [
        ({"booster": "gblinear"}, "gblinear"),
        ({"objective": "count:poisson"}, "count:poisson"),
    ],
)
def test_unsupported_fitted_learner(tmp_path, config, reason):
    p = dataset(0)
    p = replace(p, y_train=p.y_train.abs(), y_validation=p.y_validation.abs())
    model = xgb.XGBRegressor(n_jobs=1, n_estimators=5, **config).fit(
        p.X_train_raw, p.y_train
    )
    path = save(tmp_path, p, model, "xgboost")
    before = path.read_bytes()
    result = read(run_audit(path, p, model=model))
    assert result.status == "unsupported" and reason in result.reason
    assert not result.outputs and path.read_bytes() == before


def test_nonstandard_lightgbm_link(tmp_path):
    from lightgbm import LGBMClassifier

    p = dataset(2)
    model = LGBMClassifier(n_jobs=1, n_estimators=4, verbosity=-1, sigmoid=2)
    model.fit(p.X_train_raw, p.y_train)
    path = save(tmp_path, p, model, "lightgbm")
    result = read(run_audit(path, p, model=model))
    assert result.status == "unsupported" and "sigmoid" in result.reason


@pytest.mark.parametrize(
    "bad",
    [
        pd.Series([1, 2], index=[1, 0]),
        pd.Series([1, 2], index=[0, 0]),
        pd.Series([1, 2], index=[0, 2]),
        np.array([[1, 2]]),
        np.array([1]),
        np.ones((2, 1, 1)),
    ],
)
def test_prediction_alignment(bad):
    with pytest.raises(AlignmentError):
        aligned_values(bad, pd.RangeIndex(2))


@pytest.mark.parametrize(
    "bad",
    [
        pd.DataFrame([[0, 1], [1, 0]], columns=["yes", "no"]),
        pd.DataFrame([[0, 1], [1, 0]], columns=["no", "yes"], index=[1, 0]),
        [[1, 0]],
        [[0.1, 0.3], [1, 0]],
        [[-1, 2], [1, 0]],
        [[np.nan, 1], [1, 0]],
    ],
)
def test_probability_alignment(bad):
    with pytest.raises(AlignmentError):
        aligned_values(bad, pd.RangeIndex(2), ["no", "yes"])


def test_reject_fractional_indices_before_conversion(tmp_path):
    p = dataset(0)
    model = xgb.XGBRegressor(n_jobs=1, n_estimators=3).fit(p.X_train_raw, p.y_train)
    path = save(tmp_path, p, model, "xgboost")
    idx = p.y_validation.index + 0.25
    p = replace(
        p,
        X_validation_raw=p.X_validation_raw.set_axis(idx),
        y_validation=p.y_validation.set_axis(idx),
    )
    result = read(run_audit(path, p, model=model))
    assert result.status == "unsupported" and "Row IDs" in result.reason
    assert not result.explained_indices


@pytest.fixture(scope="module")
def completed(tmp_path_factory):
    p = dataset(2)
    model = xgb.XGBClassifier(n_jobs=1, n_estimators=3).fit(p.X_train_raw, p.y_train)
    path = save(tmp_path_factory.mktemp("contracts"), p, model, "xgboost")
    return read(run_audit(path, p, model=model))


@pytest.mark.parametrize(
    "change",
    [
        {"method": "none"},
        {"outputs": []},
        {"status": "failed"},
        {"status": "unsupported", "outputs": []},
        {"status": "unavailable", "outputs": []},
        {"class_labels": ["1", "0"]},
        {"mapping_source": None},
        {"tree_spec": None},
        {"explained_indices": [1, 1]},
        {"reason": "oops"},
    ],
)
def test_inconsistent_results(completed, change):
    with pytest.raises(ValidationError):
        Audit.model_validate(completed.model_dump() | change)


def test_audit_labels_must_match_evaluation(completed):
    completed.check_evaluation_labels([0, 1])
    with pytest.raises(ValueError, match="classes"):
        completed.check_evaluation_labels([1, 0])


@pytest.mark.parametrize("change", [{"positive_class": 0}, {"averaging": "macro"}])
def test_reject_wrong_class_metadata(tmp_path, change):
    p = dataset(2)
    model = xgb.XGBClassifier(n_jobs=1, n_estimators=3).fit(p.X_train_raw, p.y_train)
    path = save(tmp_path, p, model, "xgboost")
    ev = json.loads(path.read_bytes())
    ev["result"].update(change)
    path.write_text(json.dumps(ev), encoding="utf-8")
    before = path.read_bytes()
    audit = read(run_audit(path, p, model=model))
    assert audit.status == "failed" and not audit.outputs
    assert "positive class" in audit.reason
    assert path.read_bytes() == before


def test_misordered_prediction_series_fails_before_scoring(tmp_path, monkeypatch):
    p = dataset(0)
    model = xgb.XGBRegressor(n_jobs=1, n_estimators=3).fit(p.X_train_raw, p.y_train)
    path = save(tmp_path, p, model, "xgboost")
    values = model.predict(p.X_validation_raw)
    monkeypatch.setattr(
        model, "predict", lambda x: pd.Series(values, index=x.index[::-1])
    )
    result = read(run_audit(path, p, model=model))
    assert result.status == "failed" and "row IDs" in result.reason
    assert not result.outputs


def test_version_one_audit_remains_readable(completed):
    legacy = completed.model_dump(
        exclude={"tree_spec", "class_labels", "mapping_source"}
    )
    legacy["schema_version"] = 1
    legacy["options"]["feature_map"] = {}
    result = Audit.model_validate(legacy)
    assert result.tree_spec is None and result.mapping_source is None
    result.check_evaluation_labels([0, 1])


@pytest.mark.parametrize(
    "problem", ["row", "missing", "negative", "nan", "residual", "sum", "overlap"]
)
def test_inconsistent_values(completed, problem):
    data = completed.model_dump()
    output = data["outputs"][0]
    local = output["examples"][0]
    if problem == "row":
        local["row_index"] = 12345
    elif problem == "missing":
        local["contributions"].pop("a")
    elif problem == "negative":
        output["importance"]["a"] = -1
    elif problem == "nan":
        output["importance"]["a"] = np.nan
    elif problem == "residual":
        output["max_residual"] = -0.5
    elif problem == "sum":
        local["baseline"] += 5
    else:
        data["training_reference_indices"] = [local["row_index"]]
    with pytest.raises(ValidationError):
        Audit.model_validate(data)
