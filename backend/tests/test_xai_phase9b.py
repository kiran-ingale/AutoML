"""Fairness checks with known counts, missing labels and overlapping populations."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from xgboost import XGBRegressor

from backend.app.pipeline.xai.contracts import Finding, Options
from backend.app.pipeline.xai.diagnostics import group_checks
from backend.app.pipeline.xai.fairness import adjust_findings
from backend.app.pipeline.xai.runner import run_audit
from backend.app.pipeline.xai.verification import verify_bundle
from backend.tests.test_xai import dataset, read, save


def grid():
    return pd.DataFrame(
        {
            "first": np.repeat(["A", "B"], 120),
            "second": np.tile(np.repeat(["X", "Y"], 60), 2),
        }
    )


def compare(frame, y, pred, labels, **overrides):
    kwargs = {"protected": ["first", "second"], "intersections": [("first", "second")]}
    opts = Options(**(kwargs | overrides))
    a = SimpleNamespace(options=opts, limitations=[])
    result = []

    def add(kind, detail, n, **values):
        result.append(Finding(kind=kind, detail=detail, rows=n, measures=values))

    group_checks(add, a, frame, y, pred, labels)
    adjust_findings(result)
    return result


@pytest.mark.parametrize(
    "pairs",
    [
        [("first", "first")],
        [("first", "unknown")],
        [("first", "second"), ("second", "first")],
        [("first", "second", "third")],
    ],
)
def test_only_approved_unique_pairs(pairs):
    with pytest.raises(ValidationError):
        Options(protected=["first", "second"], intersections=pairs)


@pytest.mark.parametrize(
    "options",
    [
        {"fairness_rate_gap": 1.1},
        {"fairness_mae_gap": 0},
        {"fairness_mae_gap": float("inf")},
        {
            "intersections": [("a", str(i)) for i in range(6)],
            "protected": ["a", *map(str, range(6))],
        },
    ],
)
def test_invalid_limits(options):
    with pytest.raises(ValidationError):
        Options(**options)


def test_hidden_difference_and_joint_correction():
    x = grid()
    y = np.tile([0, 1], 120)
    pred = y.copy()
    pred[:60] = 1 - y[:60]
    pred[-60:] = 1 - y[-60:]
    results = compare(x, y, pred, [0, 1], fairness_rate_gap=0.50)
    assert len(results) == 40
    for f in results:
        m = f.measures
        assert m["comparisons"] == 40 and m["holm_p"] >= m["p_value"]
        assert m["threshold"] == 0.5
        if " and " not in f.detail:
            assert m["gap"] == 0
    hit = next(f for f in results if f.detail.startswith("first=A and second=X, error"))
    assert hit.rows == 60 and hit.measures["other_rows"] == 180
    assert hit.measures["gap"] == pytest.approx(2 / 3)
    assert hit.measures["holm_p"] < 0.05
    single = compare(x, y, pred, [0, 1], intersections=[])
    assert len(single) == 20 and all(" and " not in f.detail for f in single)


def test_missing_and_blank_excluded_on_both_sides():
    x = grid()
    x.loc[:9, "second"] = None
    x.loc[10:19, "second"] = "  "
    x.index = np.arange(2000, 2240)
    y = np.tile([0, 1], 120)
    pred = y.copy()
    pred[:20] = 1 - y[:20]
    results = compare(x, y, pred, [0, 1])
    combined = [f for f in results if " and second=" in f.detail]
    assert combined
    assert all(f.measures["gap"] == 0 for f in combined)
    assert all(
        f.rows + f.measures["other_rows"] == 220
        for f in combined
        if "group_loss" in f.measures
    )
    assert sum(f.measures.get("missing_group_rows") == 20 for f in results) == 2
    assert any(
        f.detail.startswith("first=A, error") and f.measures["gap"] > 0 for f in results
    )


def test_small_combination_and_rate_budget():
    x = grid()
    x.loc[:54, "second"] = "Y"
    y = np.tile([0, 1], 120)
    rows = compare(x, y, y, [0, 1], max_class_rate_checks=16)
    assert all("first=A and second=X" not in f.detail for f in rows)
    assert any(f.rows == 5 and "suppressed" in f.detail for f in rows)
    assert sum("group_rate" in f.measures for f in rows) == 16
    assert any("work limit" in f.detail for f in rows)
    assert any("first=B and second=Y" in f.detail for f in rows)


def test_too_many_combinations_and_absent_columns():
    frame = pd.DataFrame(
        {"first": np.repeat(np.arange(6), 120), "second": np.tile(np.arange(6), 120)}
    )
    y = np.zeros(len(frame))
    rows = compare(frame, y, y, None)
    assert sum(f.kind == "fairness" for f in rows) == 12
    assert any("more than 30" in f.detail for f in rows)
    rows = compare(frame.drop(columns="second"), y, y, None)
    assert any("first and second unavailable" in f.detail for f in rows)
    assert sum(f.kind == "fairness" for f in rows) == 6


def test_multiclass_each_denominator_is_checked():
    y = np.tile([0, 1, 2], 80)
    pred = y.copy()
    pred[0] = 2
    rows = compare(grid(), y, pred, [0, 1, 2])
    subset = [f for f in rows if f.detail.startswith("first=A and second=X")]
    recall = next(f for f in subset if "true positive rate for class 0" in f.detail)
    assert recall.rows == 20 and recall.measures["group_rate"] == 0.95
    assert not any("precision for class 0" in f.detail for f in subset)
    assert any("precision suppressed" in f.detail and f.rows == 19 for f in rows)


def test_regression_equal_size_opposite_direction():
    y = np.zeros(240)
    pred = np.repeat([3.0, -3.0], 120)
    rows = compare(grid(), y, pred, None, fairness_mae_gap=2.5)
    first = next(f for f in rows if f.detail.startswith("first=A,"))
    m = first.measures
    assert m["group_signed_error"] == 3 and m["other_signed_error"] == -3
    assert m["gap"] == 0 and m["threshold"] == 2.5
    assert "p_value" not in m and "within threshold" in first.detail


def test_no_eligible_pair_and_single_column_still_available():
    x = grid()
    x["second"] = pd.NA
    y = np.zeros(len(x))
    rows = compare(x, y, y, None)
    assert sum(f.kind == "fairness" for f in rows) == 2
    assert sum(f.measures.get("missing_group_rows") == 240 for f in rows) == 2
    assert all(f.rows == 0 for f in rows if f.kind == "limitation")


def test_missing_labels_in_report(tmp_path):
    p = dataset(0)
    p.X_validation_raw["group"] = np.nan
    model = XGBRegressor(n_estimators=5, n_jobs=1).fit(p.X_train_raw, p.y_train)
    path = save(tmp_path, p, model, "xgboost")
    folder = run_audit(path, p, model=model, options=Options(protected=["group"]))
    assert verify_bundle(folder)["reports_reproduced"]
    text = (folder / "audit.html").read_text(encoding="utf8")
    assert "Some group labels are missing" in text
    assert "No reliable group comparison was available" in text
    assert "Excluded 48 rows" in text


@pytest.mark.parametrize("level", ["summary", "standard", "detailed"])
def test_report_and_evaluation(tmp_path, level):
    p = dataset(0)
    for frame in [p.X_train_raw, p.X_validation_raw]:
        frame["c"] = (frame["c"] > 0).astype(int)
    model = XGBRegressor(n_estimators=5, n_jobs=1).fit(p.X_train_raw, p.y_train)
    path = save(tmp_path, p, model, "xgboost")
    original = path.read_bytes()
    options = Options(
        protected=["group", "c"],
        intersections=[("group", "c")],
        minimum_group=5,
        fairness_mae_gap=0.04,
        report_level=level,
    )
    folder = run_audit(path, p, model=model, options=options)
    audit = read(folder)
    assert audit.status == "completed" and audit.schema_version >= 10
    assert verify_bundle(folder)["reports_reproduced"]
    assert path.read_bytes() == original
    for filename in ["audit.md", "audit.html", "audit-print.html"]:
        body = (folder / filename).read_text(encoding="utf8")
        assert "Requested combinations" in body and "0.04 target units" in body
        assert "Positive signed errors" in body
        if level != "summary":
            assert "Mean signed error" in body and " and c=" in body
