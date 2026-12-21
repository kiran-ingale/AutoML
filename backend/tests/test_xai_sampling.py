"""Independent checks on design, coverage, population weights and targeted slices."""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb
from pydantic import ValidationError

from backend.app.pipeline.preprocessing import prepare_dataset
from backend.app.pipeline.xai.capabilities import Unsupported
from backend.app.pipeline.xai.contracts import Audit, Options
from backend.app.pipeline.xai.runner import run_audit
from backend.app.pipeline.xai.sampling import allocate, select_rows
from backend.app.pipeline.xai.verification import verify_bundle
from backend.tests.test_xai import read, save


def draw(
    y, *, labels=None, pred=None, prob=None, groups=None, seed=8, size=4, **kwargs
):
    frame = pd.DataFrame({"group": groups if groups is not None else np.arange(len(y))})
    opts = Options(sample=size, **kwargs)
    positions, design = select_rows(opts, seed, frame, pd.Series(y), pred, prob, labels)
    design.check_design(opts, labels, len(positions))
    assert len(set(positions)) == len(positions)
    return positions.tolist(), design


def test_allocate_nonempty_without_overdrawing():
    for counts in (np.array([1, 0, 1, 37]), np.array([3, 2, 6]), np.array([4, 4, 4])):
        for size in range(np.count_nonzero(counts), counts.sum() + 1):
            quota = allocate(counts, size)
            assert np.all(quota <= counts)
            assert quota.sum() == size
            assert np.array_equal(quota > 0, counts > 0)


@pytest.mark.parametrize("sampling", ["auto", "uniform", "quantile"])
def test_reproducible_regression(sampling):
    y = np.arange(101)
    first = draw(y, sampling=sampling, size=20)
    assert first == draw(y, sampling=sampling, size=20)
    assert first[0] != draw(y, sampling=sampling, size=20, seed=43)[0]
    if sampling != "uniform":
        assert first[1].selected == [2] * 10
        assert sum(first[1].weights) == pytest.approx(101)


def test_small_full_and_refuse_truncated_full():
    ids, s = draw([2, 1, 4])
    assert sorted(ids) == [0, 1, 2] and s.strategy == "full"
    with pytest.raises(Unsupported, match="Full coverage"):
        draw(range(10), sampling="full")


def test_class_coverage_and_fallback_are_explicit():
    y = ["z"] * 100 + ["a"] * 2 + ["b"]
    kwargs = {"labels": ["a", "b", "z", "absent"]}
    ids, s = draw(y, **kwargs)
    assert s.counts == [2, 1, 100, 0]
    assert s.selected == [1, 1, 2, 0]
    for i, weight in zip(ids, s.weights, strict=True):
        assert weight == {"a": 2, "b": 1, "z": 50}[y[i]]
    _, fallback = draw(y, size=2, **kwargs)
    assert fallback.strategy == "uniform" and "Too few" in fallback.note
    with pytest.raises(Unsupported, match="every nonempty"):
        draw(y, size=2, sampling="stratified", **kwargs)


def test_group_sampling_needs_approval_and_preserves_missing_group():
    with pytest.raises(ValidationError):
        Options(sampling="group", sampling_group="group")
    kwargs = {"sampling": "group", "sampling_group": "group", "segments": ["group"]}
    ids, s = draw(range(9), groups=["A"] * 7 + [None, "private"], **kwargs)
    assert {7, 8}.issubset(ids) and s.selected == [2, 1, 1]
    assert "private" not in s.model_dump_json()
    with pytest.raises(Unsupported, match="30"):
        draw(range(31), **kwargs)
    with pytest.raises(Unsupported, match="absent"):
        draw(
            range(9), sampling="group", sampling_group="missing", protected=["missing"]
        )


def test_tied_quantiles_and_tiny_sample():
    _, s = draw([3] * 40)
    assert s.counts == [40] and s.selected == [4] and s.note
    _, s = draw([1] * 5 + [2] * 5)
    assert s.counts == [5, 5] and s.selected == [2, 2]
    ids, s = draw([0] * 99 + [1])
    assert s.counts == [99, 1] and 99 in ids
    _, s = draw(range(5), size=1)
    assert s.strategy == "uniform" and s.note


def test_error_and_boundary_sampling():
    y = np.array([0, 1, 0, 1, 1, 0])
    pred = np.array([0, 1, 1, 1, 0, 0])
    ids, d = draw(y, labels=[0, 1], pred=pred, sampling="error")
    assert set(ids) == {2, 4} and d.scope == "targeted" and d.weights is None
    with pytest.raises(Unsupported, match="No classification mistakes"):
        draw(y, labels=[0, 1], pred=y, sampling="error")
    ids, _ = draw(
        np.zeros(5), pred=np.array([-10, 3, -5, 6, 7]), sampling="error", size=2
    )
    assert ids == [0, 4]
    p = np.array([0.1, 0.45, 0.3, 0.9, 0.7, 0.69])
    prob = np.column_stack([1 - p, p])
    ids, _ = draw(
        y, labels=[0, 1], prob=prob, sampling="boundary", decision_threshold=0.7, size=2
    )
    assert ids == [4, 5]
    prob = np.array([[0.3, 0.2, 0.5], [0.48, 0.04, 0.48], [0.3, 0.1, 0.6]])
    ids, _ = draw([1, 1, 0], labels=[0, 1, 2], prob=prob, sampling="boundary", size=1)
    assert ids == [1]


@pytest.mark.parametrize(
    "strategy,labels,threshold",
    [
        ("boundary", None, None),
        ("boundary", [0, 1], None),
        ("boundary", [0, 1, 2], 0.4),
        ("stratified", None, None),
        ("quantile", [0, 1], None),
    ],
)
def test_reject_incompatible_strategies(strategy, labels, threshold):
    with pytest.raises(Unsupported):
        draw([0, 1] * 5, labels=labels, sampling=strategy, decision_threshold=threshold)


@pytest.fixture(scope="module")
def rare(tmp_path_factory):
    rng = np.random.default_rng(7)
    frame = pd.DataFrame(
        {"signal": rng.standard_normal(3000), "noise": rng.standard_normal(3000)}
    )
    frame["y"] = (frame.signal > 2).astype(int)
    p = prepare_dataset(frame, target_column="y", task_type="classification")
    model = xgb.XGBClassifier(n_jobs=1, n_estimators=8).fit(p.X_train_raw, p.y_train)
    path = save(tmp_path_factory.mktemp("rare"), p, model, "xgboost")
    return p, model, path


def test_real_weighted_mean_matches_independent_class_calculation(rare):
    p, model, path = rare
    folder = run_audit(path, p, model=model, options=Options(sample=3, local=3))
    a = read(folder)
    assert a.status == "completed", a.reason
    assert a.sampling.strategy == "stratified" and a.sampling.selected == [2, 1]
    frame = p.X_validation_raw.loc[a.explained_indices]
    y = p.y_validation.loc[frame.index].to_numpy()
    values = model.get_booster().predict(xgb.DMatrix(frame), pred_contribs=True)
    absolute = np.abs(values[:, :-1])
    prevalence = p.y_validation.mean()
    expected = (1 - prevalence) * absolute[y == 0].mean(axis=0) + prevalence * absolute[
        y == 1
    ].mean(axis=0)
    assert not np.allclose(absolute.mean(axis=0), expected)
    for j, name in enumerate(frame.columns):
        assert a.outputs[0].importance[name] == pytest.approx(expected[j], abs=1e-6)
        assert [
            row.contributions[name] for row in a.outputs[0].examples
        ] == pytest.approx(values[:, j])
    assert verify_bundle(folder)["reports_reproduced"]
    for report in ["audit.md", "audit.html", "audit-print.html"]:
        text = (folder / report).read_text(encoding="utf-8")
        assert "3 of 600" in text and "Class 1" in text and "in proportion" in text
    for field, bad in [
        ("weights", [1, 1, 1]),
        ("scope", "targeted"),
        ("counts", [2, 1]),
        ("selected", [1, 2]),
        ("stratum_ids", [-1, 0, 1]),
        ("strategy", "error"),
    ]:
        data = a.model_dump()
        data["sampling"][field] = bad
        with pytest.raises(ValidationError):
            Audit.model_validate(data)


def test_real_targeted_reports(rare):
    p, model, path = rare
    opts = Options(sample=7, sampling="boundary", decision_threshold=0.5)
    folder = run_audit(path, p, model=model, options=opts, plots=True)
    a = read(folder)
    assert a.status == "completed" and a.sampling.scope == "targeted"
    assert verify_bundle(folder)["reports_reproduced"]
    for report in ["audit.md", "audit.html", "audit-print.html"]:
        text = (folder / report).read_text(encoding="utf-8")
        assert "selected cases only" in text and "cutoff of 0.5" in text
    file = folder / "feature_importance.csv"
    original = file.read_bytes()
    assert b"_boundary_cases_only" in original
    file.write_bytes(original.replace(b"_boundary_cases_only", b""))
    path = folder / "manifest.json"
    manifest = json.loads(path.read_bytes())
    manifest[file.name] = hashlib.sha256(file.read_bytes()).hexdigest()
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Importance CSV"):
        verify_bundle(folder)
