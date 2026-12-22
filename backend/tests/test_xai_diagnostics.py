"""Independent reference cases for exploratory findings."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from backend.app.pipeline.xai.contracts import Options
from backend.app.pipeline.xai.diagnostics import diagnose, wilson
from backend.app.pipeline.xai.report_language import risk_summary, warnings
from backend.tests.test_xai import dataset


def findings(p, pred, labels=None, **opts):
    a = SimpleNamespace(
        options=Options(**opts),
        findings=[],
        limitations=[],
        schema_version=5,
        stability=None,
        sampling=None,
        status="completed",
        provenance=SimpleNamespace(source_status="unverified"),
    )
    diagnose(a, p, p.X_train_raw.iloc[:2], pred, labels)
    return a


def split():
    p = dataset(2)
    test = p.X_validation_raw.copy()
    test["group"] = [0] * 24 + [1] * 24
    y = pd.Series([0] * 12 + [1] * 12 + [0] * 12 + [1] * 12, index=test.index)
    pred = y.to_numpy().copy()
    pred[0:3] = 1
    pred[12:18] = 0
    train_y = pd.Series([0] * 180 + [1] * 12, index=p.y_train.index)
    return replace(p, X_validation_raw=test, y_validation=y, y_train=train_y), pred


@pytest.mark.parametrize(
    "hits,expected",
    [(0, (0, 0.2775328)), (5, (0.2365931, 0.7634069)), (10, (0.7224672, 1))],
)
def test_wilson_known_endpoints(hits, expected):
    assert wilson(hits, 10) == pytest.approx(expected, abs=1e-6)


def test_class_metrics_and_imbalance_warning():
    p, pred = split()
    a = findings(p, pred, [0, 1])
    dist, major, minor = [f for f in a.findings if f.kind == "imbalance"]
    assert dist.measures["largest_to_smallest"] == 15
    assert "most common" in major.detail and "least common" in minor.detail
    assert minor.measures["recall"] == 18 / 24
    assert minor.measures["precision"] == 18 / 21
    assert minor.measures["f1"] == pytest.approx(36 / 45)
    alerts = warnings(
        a, SimpleNamespace(baseline=SimpleNamespace(warnings=[]), leaderboard=[])
    )
    assert any("uneven" in title for title, _, _ in alerts)
    assert any("18 of 24" in text for text in risk_summary(a))


def test_absent_prediction_not_zero_precision():
    p, _ = split()
    a = findings(p, np.zeros(48), [0, 1])
    minority = [f for f in a.findings if f.kind == "imbalance"][-1]
    assert minority.measures["recall"] == 0 and "precision" not in minority.measures
    assert any("precision cannot" in text for text in risk_summary(a))


def test_disjoint_groups_and_conditioned_rates():
    p, pred = split()
    a = findings(
        p, pred, [0, 1], segments=["group"], protected=["group"], minimum_group=10
    )
    segment = [f for f in a.findings if f.kind == "segment"]
    assert segment[0].measures["gap"] == 9 / 24
    assert segment[0].measures["overall_loss"] == 9 / 48
    assert segment[1].measures["gap"] == -9 / 24
    rates = [
        f
        for f in a.findings
        if "group_rate" in f.measures and "positive rate" in f.detail
    ]
    assert len(rates) == 4
    assert all(f.rows == 12 and f.measures["other_rows"] == 12 for f in rates)
    assert (
        rates[0].measures["group_rate"] == 0.5
        and rates[1].measures["group_rate"] == 0.25
    )
    assert rates[0].measures["other_rate"] == 1
    assert not any("Diagnostics incomplete" in x for x in a.limitations)


def test_small_denominators_suppressed_even_when_group_is_large():
    p, pred = split()
    a = findings(p, pred, [0, 1], protected=["group"], minimum_group=20)
    assert sum(f.kind == "fairness" for f in a.findings) == 4
    assert all(
        "group_rate" not in f.measures or "selection rate" in f.detail
        for f in a.findings
    )
    assert any("positive rate suppressed" in f.detail for f in a.findings)


def test_small_complement_suppressed():
    p, pred = split()
    p.X_validation_raw["group"] = ["big"] * 46 + ["private"] * 2
    a = findings(p, pred, [0, 1], protected=["group"])
    assert not any(f.kind == "fairness" or "private" in f.detail for f in a.findings)
    assert any(f.kind == "limitation" and f.rows == 46 for f in a.findings)


def test_regression_mae_and_standard_error():
    p = dataset(0)
    p.X_validation_raw["group"] = [0] * 24 + [1] * 24
    errors = np.array([1.0, 3.0] * 12 + [0.0] * 24)
    a = findings(p, p.y_validation.to_numpy() + errors, segments=["group"])
    group = next(f for f in a.findings if f.kind == "segment")
    assert group.measures["gap"] == pytest.approx(2)
    assert group.measures["mae_standard_error"] == pytest.approx(np.sqrt(1 / 23))
    assert "error_low" not in group.measures


def test_detect_target_proxies_and_perfect_score():
    p = dataset(2)
    p.X_train_raw["a"] = p.y_train
    p.X_train_raw["b"] = p.y_train.map({0: "left", 1: "right"})
    p.X_validation_raw["a"] = p.y_validation
    p.X_validation_raw["b"] = p.y_validation.map({0: "left", 1: "right"})
    p.X_train_raw["c"] = -p.y_train + np.linspace(0, 0.001, len(p.y_train))
    a = findings(p, p.y_validation.to_numpy(), [0, 1])
    notes = " ".join(f.detail for f in a.findings if f.kind == "leakage")
    for term in [
        "training target",
        "encoded target",
        "closely tracks",
        "Unusually high",
    ]:
        assert term in notes


def test_repeats_counted_once_even_with_multiple_training_copies():
    p = dataset(0)
    p.X_train_raw.iloc[-3:] = p.X_train_raw.iloc[-4].values
    p.X_validation_raw.iloc[:2] = p.X_train_raw.iloc[-4].values
    p.X_validation_raw.iloc[5:8] = p.X_validation_raw.iloc[4].values
    a = findings(p, None)
    match = next(f for f in a.findings if "matches" in f.measures)
    assert match.measures["matches"] == 2 and match.measures["distinct_patterns"] == 1
    assert match.measures["training_rows_checked"] == len(p.X_train_raw)


def test_leakage_failure_keeps_class_and_group_diagnostics(monkeypatch):
    def broken(*args):
        raise ValueError("private")

    monkeypatch.setattr("backend.app.pipeline.xai.diagnostics.leakage_checks", broken)
    p, pred = split()
    a = findings(p, pred, [0, 1], protected=["group"])
    assert {"imbalance", "fairness"} <= {f.kind for f in a.findings}
    assert any("Diagnostics incomplete for leakage" in x for x in a.limitations)
    assert "private" not in str(a.limitations)


def test_duplicate_failure_keeps_independent_target_checks(monkeypatch):
    p = dataset(2)
    p.X_train_raw["a"] = p.y_train

    def broken(*args):
        raise ValueError("private")

    monkeypatch.setattr("backend.app.pipeline.xai.diagnostics.duplicate_checks", broken)
    a = findings(p, p.y_validation.to_numpy(), [0, 1])
    assert any(
        "Diagnostics incomplete for duplicate screening" in x for x in a.limitations
    )
    assert any("matches the training target" in f.detail for f in a.findings)
    assert any("Unusually high" in f.detail for f in a.findings)
