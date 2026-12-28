"""Reference cases for statistical comparisons and leakage screens."""

import numpy as np
import pytest
from scipy.stats import ttest_ind
from xgboost import XGBClassifier

from backend.app.pipeline.xai.contracts import Options
from backend.app.pipeline.xai.fairness import (
    holm_adjust,
    mae_difference,
    rate_difference,
)
from backend.app.pipeline.xai.runner import run_audit
from backend.app.pipeline.xai.verification import verify_bundle
from backend.tests.test_xai import dataset, read, save
from backend.tests.test_xai_diagnostics import findings, split


def test_fisher_known_table_and_reverse():
    # [[1,9],[11,3]] has a known two-sided hypergeometric probability.
    a = rate_difference(1, 10, 11, 14)
    b = rate_difference(11, 14, 1, 10)
    assert a["p_value"] == pytest.approx(0.00275945618522)
    assert a["gap_low"] == pytest.approx(-b["gap_high"])
    assert a["gap_high"] < 0
    assert b["gap_low"] > 0


@pytest.mark.parametrize("hits", [0, 10])
def test_equal_extreme_rates(hits):
    result = rate_difference(hits, 10, hits, 10)
    assert result["p_value"] == 1
    assert result["gap_low"] < 0 < result["gap_high"]


def test_holm_controls_family_and_restores_order():
    assert holm_adjust([0.04, 0.001, 0.03, 0.009]) == pytest.approx(
        [0.06, 0.004, 0.06, 0.027]
    )
    assert holm_adjust([0.01, 0.01, 0.9]) == pytest.approx([0.03, 0.03, 0.9])
    assert holm_adjust([]) == []
    with pytest.raises(ValueError):
        holm_adjust([np.nan])


def test_regression_difference_matches_scipy():
    a = np.array([1.0, 2.0, 2.0, 3.0, 5.0])
    b = np.array([0.0, 1.0, 0.5, 1.0])
    result = mae_difference(a, b)
    expected = ttest_ind(a, b, equal_var=False)
    interval = expected.confidence_interval()
    assert result["p_value"] == pytest.approx(expected.pvalue)
    assert result["gap_low"] == pytest.approx(interval.low)
    assert result["gap_high"] == pytest.approx(interval.high)
    assert mae_difference(np.ones(10), np.zeros(10)) == {}


def test_selection_precision_and_adjustment():
    p, pred = split()
    a = findings(p, pred, [0, 1], protected=["group"], minimum_group=5)
    metrics = [f for f in a.findings if f.kind == "fairness"]
    assert len(metrics) == 10
    assert all(
        f.measures["comparisons"] == 10
        and f.measures["holm_p"] >= f.measures["p_value"]
        for f in metrics
    )
    selection = next(f for f in metrics if "selection rate" in f.detail)
    precision = next(f for f in metrics if "precision" in f.detail)
    assert selection.rows == 24 and selection.measures["group_rate"] == 9 / 24
    assert precision.rows == 9 and precision.measures["group_rate"] == 6 / 9
    assert precision.measures["other_rate"] == 1


def test_multiclass_is_one_vs_rest():
    p = dataset(3)
    p.X_validation_raw["group"] = [0] * 24 + [1] * 24
    p.y_validation.iloc[:] = np.tile([0, 1, 2], 16)
    pred = p.y_validation.to_numpy().copy()
    pred[0] = 1
    a = findings(p, pred, [0, 1, 2], protected=["group"], minimum_group=5)
    rates = [f for f in a.findings if "group_rate" in f.measures]
    assert len(rates) == 24
    recall = next(f for f in rates if "true positive rate for class 0" in f.detail)
    assert recall.rows == 8 and recall.measures["group_rate"] == 7 / 8
    assert not any("incomplete" in s for s in a.limitations)


@pytest.mark.parametrize("kind", ["entity", "time"])
def test_partition_checks_explicit_and_private(kind):
    p = dataset(0)
    if kind == "entity":
        p.X_train_raw["a"] = ["secret-id"] * len(p.y_train)
        p.X_validation_raw["a"] = ["secret-id"] * 3 + ["new-id"] * 45
    else:
        p.X_train_raw["a"] = "2020-01-02"
        p.X_validation_raw["a"] = ["2020-01-02"] * 3 + ["2021-01-01"] * 45
    assert not any("flagged_rows" in f.measures for f in findings(p, None).findings)
    a = findings(p, None, **{kind + "_column": "a"})
    flag = next(f for f in a.findings if "flagged_rows" in f.measures)
    assert flag.measures["flagged_rows"] == 3
    assert "secret-id" not in str(a.findings) + str(a.limitations)
    assert not any("incomplete" in note for note in a.limitations)


def test_chronological_partition_and_invalid_time():
    p = dataset(0)
    p.X_train_raw["a"] = np.arange(len(p.y_train))
    p.X_validation_raw["a"] = np.arange(len(p.y_validation)) + 1000
    a = findings(p, None, time_column="a")
    assert not any("flagged_rows" in f.measures for f in a.findings)
    p.X_train_raw["a"] = "not-a-date"
    p.X_validation_raw["a"] = "2020-01-01"
    a = findings(p, None, time_column="a", entity_column="unknown")
    assert any("Time check unavailable" in x for x in a.limitations)
    assert any("Requested entity" in x for x in a.limitations)


@pytest.mark.parametrize("missing", [True, False])
def test_near_copy_uses_only_training_rows(missing):
    p = dataset(2)
    values = p.y_train.astype(float).copy()
    values.iloc[0] = 1 - values.iloc[0]
    p.X_train_raw["a"] = p.X_train_raw.a.mask(values == 1) if missing else values

    def scores():
        a = findings(p, None, [0, 1])
        return [
            f.measures["balanced_accuracy"]
            for f in a.findings
            if "balanced_accuracy" in f.measures
        ]

    initial = scores()
    assert len(initial) == 1 and 0.95 <= initial[0] < 1
    p.y_validation.iloc[:] = 1 - p.y_validation
    assert scores() == initial


def test_unique_ids_and_majority_class_do_not_trigger_proxy():
    p = dataset(2)
    p.X_train_raw["a"] = np.arange(len(p.y_train), dtype=float)
    p.y_train.iloc[:] = 0
    p.y_train.iloc[:6] = 1
    a = findings(p, None, [0, 1])
    assert not any("balanced_accuracy" in f.measures for f in a.findings)


def test_full_report_and_evaluation_survive_optional_failure(tmp_path, monkeypatch):
    p = dataset(2)
    model = XGBClassifier(n_jobs=1, n_estimators=5).fit(p.X_train_raw, p.y_train)
    path = save(tmp_path, p, model, "xgboost")
    original = path.read_bytes()

    def broken(*args):
        raise RuntimeError("SENSITIVE_PROXY_ERROR_871")

    monkeypatch.setattr("backend.app.pipeline.xai.diagnostics.check_proxies", broken)
    folder = run_audit(
        path, p, model=model, options=Options(protected=["group"], minimum_group=5)
    )
    a = read(folder)
    assert a.status == "completed" and verify_bundle(folder)["reports_reproduced"]
    assert path.read_bytes() == original
    for name in ["audit.html", "audit-print.html", "audit.md"]:
        body = (folder / name).read_text(encoding="utf-8")
        assert "Adjusted p-value" in body and "selection rate" in body
        assert "Diagnostics incomplete for class proxies" in body
        assert "RuntimeError" in body and "SENSITIVE_PROXY_ERROR_871" not in body
