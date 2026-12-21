"""Independent fixed-model bootstrap, persistence and failure checks."""

import hashlib
import json

import numpy as np
import pytest
import xgboost as xgb
from pydantic import ValidationError
from scipy.stats import spearmanr

from backend.app.pipeline.xai.contracts import Audit, Options, Output, Sampling
from backend.app.pipeline.xai.report_language import warnings
from backend.app.pipeline.xai.runner import run_audit
from backend.app.pipeline.xai.stability import (
    bootstrap_weights,
    compare_ranks,
    summarize,
    top_membership,
)
from backend.app.pipeline.xai.verification import verify_bundle
from backend.app.schemas.evaluation import EvaluationArtifact
from backend.tests.test_xai import dataset, read, save


def test_rank_math_including_ties_and_reversal():
    reference = np.array([4, 3, 2, 1])
    draws = np.array([[4, 3, 2, 1], [1, 2, 3, 4], [4, 2, 2, 1], [1, 1, 1, 1]])
    rho, overlap, membership = compare_ranks(reference, draws, 2)
    expected = [spearmanr(reference, row).statistic for row in draws[:3]]
    assert rho[:3] == pytest.approx(expected)
    assert overlap[:3] == pytest.approx([1, 0, 0.75])
    assert np.isnan(rho[3]) and np.isnan(overlap[3])
    assert membership[2] == pytest.approx([1, 0.5, 0.5, 0])
    assert membership[3] == pytest.approx([0.5] * 4)


def test_tied_cutoff_independent_of_column_order():
    scores = np.array([[3.0, 3.0, 3.0, 2.0, 0.0]])
    cols = [4, 0, 3, 2, 1]
    shares = top_membership(scores, 2)
    np.testing.assert_allclose(shares, [[2 / 3, 2 / 3, 2 / 3, 0, 0]])
    np.testing.assert_allclose(top_membership(scores[:, cols], 2), shares[:, cols])


def test_resampling_keeps_original_group_shares():
    design = Sampling(
        strategy="group",
        scope="final_test",
        population=100,
        breakdown="group",
        counts=[90, 10],
        selected=[2, 2],
        stratum_ids=[1, 0, 0, 1],
        weights=[5, 45, 45, 5],
    )
    draws = bootstrap_weights(design, 44, 100)
    np.testing.assert_array_equal(draws, bootstrap_weights(design, 44, 100))
    assert not np.array_equal(draws, bootstrap_weights(design, 45, 100))
    np.testing.assert_allclose(draws.sum(axis=1), 1)
    np.testing.assert_allclose(draws[:, [0, 3]].sum(axis=1), 0.1)
    np.testing.assert_allclose(draws[:, [1, 2]].sum(axis=1), 0.9)
    # Every rare row contributes 10. Its population-weighted mean stays at 1.
    np.testing.assert_allclose(draws @ [10, 0, 0, 10], 1)


def test_uniform_design_uses_whole_sample_even_with_class_breakdown():
    s = Sampling(
        strategy="uniform",
        scope="final_test",
        population=20,
        breakdown="class",
        counts=[10, 10],
        selected=[2, 2],
        stratum_ids=[1, 0, 0, 1],
    )
    draws = bootstrap_weights(s, 5, 100)
    assert np.std(draws[:, [0, 3]].sum(axis=1)) > 0
    np.testing.assert_allclose(draws.sum(axis=1), 1)


def test_hand_computed_range_and_unstable_ranking():
    output = Output(
        label="test", importance={"a": 3.0, "b": 2.0}, examples=[], max_residual=0
    )
    groups = {"a": np.array([-6, 0]), "b": np.array([0, -4])}
    # Three possible averages from two rows, including resampling the same row twice.
    weights = np.array([[1, 0], [0.5, 0.5], [0, 1]])
    result = summarize(output, groups, weights, 1)
    assert result.features["a"].p05 == pytest.approx(0.3)
    assert result.features["a"].p95 == pytest.approx(5.7)
    assert result.features["a"].top_k_frequency == pytest.approx(2 / 3)
    assert result.mean_spearman == pytest.approx(1 / 3)
    assert result.mean_overlap == pytest.approx(2 / 3)


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    p = dataset(0)
    model = xgb.XGBRegressor(n_jobs=1, n_estimators=8).fit(p.X_train_raw, p.y_train)
    path = save(tmp_path_factory.mktemp("stability"), p, model, "xgboost")
    return path, p, model


def test_local_limit_does_not_change_bootstrap(trained):
    path, p, model = trained
    results = [
        read(run_audit(path, p, model=model, options=Options(local=local)))
        for local in [0, 1, 48]
    ]
    assert [len(a.outputs[0].examples) for a in results] == [0, 1, 48]
    a = results[0]
    assert a.stability == results[1].stability == results[2].stability
    assert a.stability.status == "completed" and a.stability.top_k == 2
    assert a.stability.method == "bootstrap"
    # Independent calculation from all native contributions and explicit row repeats.
    X = p.X_validation_raw.loc[a.explained_indices]
    raw = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)
    counts = np.random.default_rng(a.seed).multinomial(
        len(X), np.full(len(X), 1 / len(X)), size=100
    )
    values = [
        np.abs(np.repeat(raw[:, :-1].astype(float), row, axis=0)).mean(axis=0)
        for row in counts
    ]
    lower, upper = np.percentile(values, [5, 95], axis=0)
    for j, col in enumerate(X):
        feature = a.stability.rankings[0].features[col]
        assert feature.p05 == pytest.approx(lower[j])
        assert feature.p95 == pytest.approx(upper[j])


@pytest.mark.parametrize("classes", [0, 2, 3])
def test_real_weighted_reports(tmp_path, classes):
    p = dataset(classes)
    model = (xgb.XGBClassifier if classes else xgb.XGBRegressor)(
        n_jobs=1, n_estimators=4
    ).fit(p.X_train_raw, p.y_train)
    path = save(tmp_path, p, model, "xgboost")
    before = path.read_bytes()
    options = Options(sample=30, local=0, stability_repeats=40, stability_top_k=1)
    folder = run_audit(path, p, model=model, options=options)
    audit = read(folder)
    assert audit.status == "completed"
    check = audit.stability
    assert check.status == "completed" and check.method == "stratified_bootstrap"
    assert check.repeats == 40 and check.top_k == 1
    assert [r.label for r in check.rankings] == [o.label for o in audit.outputs]
    assert len(check.rankings) == (3 if classes == 3 else 1)
    for name in ["audit.html", "audit-print.html", "audit.md"]:
        text = (folder / name).read_text(encoding="utf-8")
        assert "How much does the ranking change?" in text
        assert "40 new samples" in text and "middle 90%" in text
        assert "Resampled range" in text
    assert verify_bundle(folder)["reports_reproduced"] and path.read_bytes() == before


@pytest.mark.parametrize(
    "opts,why",
    [
        ({"stability_repeats": 0}, "turned off"),
        ({"sample": 9}, "Fewer than"),
        ({"max_stability_values": 1}, "work limit"),
        ({"sampling": "error"}, "Selected mistakes"),
        ({"sample": 10, "quantile_bins": 10}, "one row"),
    ],
)
def test_skips_preserve_explanation(trained, opts, why):
    path, p, model = trained
    folder = run_audit(path, p, model=model, options=Options(**opts))
    a = read(folder)
    assert a.status == "completed" and a.outputs
    assert a.stability.status == "skipped" and why in a.stability.reason
    assert not a.stability.rankings and verify_bundle(folder)["evaluation_verified"]


@pytest.mark.parametrize(
    "opts",
    [
        {"stability_repeats": -1},
        {"stability_repeats": 19},
        {"stability_repeats": 501},
        {"stability_top_k": 0},
        {"max_stability_values": 0},
    ],
)
def test_invalid_options(opts):
    with pytest.raises(ValidationError):
        Options(**opts)


def test_optional_failure_does_not_discard_explanations(monkeypatch, trained):
    path, p, model = trained
    before = path.read_bytes()

    def broken(*args):
        raise RuntimeError("private input")

    monkeypatch.setattr("backend.app.pipeline.xai.stability.bootstrap_weights", broken)
    folder = run_audit(path, p, model=model)
    audit = read(folder)
    assert audit.status == "completed" and audit.outputs
    assert audit.stability.status == "failed" and not audit.stability.rankings
    assert "private input" not in (folder / "explanation.json").read_text()
    assert (
        "Ranking stability could not be checked" in (folder / "audit.html").read_text()
    )
    assert verify_bundle(folder)["reports_reproduced"] and path.read_bytes() == before


def test_invalid_stability_metadata_and_warning(trained):
    path, p, model = trained
    audit = read(run_audit(path, p, model=model))
    for field, value in [
        ("seed", -1),
        ("repeats", 12),
        ("top_k", 4),
        ("rankings", []),
        ("status", "skipped"),
    ]:
        data = audit.model_dump()
        data["stability"][field] = value
        with pytest.raises(ValidationError):
            Audit.model_validate(data)
    for field, value in [
        ("features", {}),
        ("label", "wrong"),
        ("mean_overlap", 1.1),
        ("defined_correlations", 101),
        ("mean_spearman", None),
    ]:
        data = audit.model_dump()
        data["stability"]["rankings"][0][field] = value
        with pytest.raises(ValidationError):
            Audit.model_validate(data)
    audit.stability.rankings[0].mean_overlap = 0.4
    alerts = warnings(
        audit, EvaluationArtifact.model_validate_json(path.read_bytes()).result
    )
    assert any(
        "leading factors changed" in title and actions for title, _, actions in alerts
    )


def test_changed_range_in_print_report_fails_even_with_refreshed_hash(trained):
    path, p, model = trained
    folder = run_audit(path, p, model=model)
    file = folder / "audit-print.html"
    file.write_bytes(
        file.read_bytes().replace(b"Resampled range", b"Guaranteed range", 1)
    )
    manifest = folder / "manifest.json"
    data = json.loads(manifest.read_bytes())
    data[file.name] = hashlib.sha256(file.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Report content"):
        verify_bundle(folder)
