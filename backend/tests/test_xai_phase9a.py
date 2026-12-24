"""Checks for declared late inputs and exact training-only target sums."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from xgboost import XGBRegressor

from backend.app.pipeline.xai.contracts import InputCheck, Options
from backend.app.pipeline.xai.leakage import check_pair_sums
from backend.app.pipeline.xai.runner import run_audit
from backend.app.pipeline.xai.verification import verify_bundle
from backend.tests.test_xai import dataset, read, save
from backend.tests.test_xai_diagnostics import findings


@pytest.mark.parametrize("names", [[""], ["  "], ["a", "a"], [3]])
def test_invalid_declaration(names):
    with pytest.raises(ValidationError):
        Options(unavailable_at_prediction=names)


def test_explicit_availability_only():
    p = dataset(2)
    for declaration, status, hits in [
        (None, "skipped", 0),
        ([], "completed", 0),
        (["A"], "partial", 0),
        (["a", "missing"], "partial", 1),
        (["a", "b"], "completed", 2),
    ]:
        audit = findings(p, None, [0, 1], unavailable_at_prediction=declaration)
        check = audit.input_checks["availability"]
        assert (check.status, check.matches) == (status, hits)
        flags = [f for f in audit.findings if "late_inputs" in f.measures]
        assert len(flags) == int(hits > 0)
        if flags:
            assert flags[0].rows == len(p.y_train)
            assert flags[0].measures["late_inputs"] == hits


def scan(frame, target, limit=10_000_000):
    hits = []
    prepared = SimpleNamespace(X_train_raw=frame, y_train=target)
    result = check_pair_sums(
        lambda *a, **kw: hits.append((a, kw)),
        SimpleNamespace(options=Options(max_pair_cells=limit)),
        prepared,
    )
    assert bool(hits) == bool(result.matches)
    return result


def inputs(n=30):
    x = pd.DataFrame({"casual": np.arange(n), "registered": np.arange(n) ** 2})
    return x, x.casual + x.registered


def test_one_bad_row_disqualifies_pair():
    x, y = inputs()
    assert scan(x, y).matches == 1
    y.iloc[-1] += 1
    assert scan(x, y).matches == 0
    assert scan(x, y.iloc[::-1]).status == "skipped"


def test_unseen_test_answers_cannot_affect_scan():
    p = dataset(0)
    first = findings(p, None).input_checks["pair_sum"]
    p.y_validation.iloc[:] = 100
    assert first.matches == 1 and first == findings(p, None).input_checks["pair_sum"]


def test_boundaries_and_invalid_targets():
    x, y = inputs(20)
    assert scan(x, y, 20).matches == 1
    assert scan(x, y, 19).status == "skipped"
    assert scan(x, y, 0).status == "skipped"
    assert scan(x.iloc[:-1], y.iloc[:-1]).status == "skipped"
    assert scan(x, y.astype(str)).status == "skipped"
    assert scan(x, y * 0).status == "skipped"
    assert scan(x, y.mask(y == 0)).status == "skipped"
    assert scan(x, y + 2**54).status == "skipped"
    assert scan(pd.DataFrame(np.ones((20, 33))), y).status == "skipped"
    with pytest.raises(ValidationError):
        Options(max_pair_cells=10_000_001)
    with pytest.raises(ValidationError):
        InputCheck(status="skipped", detail="invalid", matches=1)


def test_missing_columns_and_constants():
    x, y = inputs()
    x["empty"] = pd.Series([pd.NA] * len(y), dtype="Int64")
    x["other"] = np.inf
    x["constant"] = 0
    x["text"] = "secret"
    result = scan(x, y)
    assert (result.status, result.checked, result.matches) == ("partial", 1, 1)
    assert "secret" not in result.detail
    assert scan(x.drop(columns="casual"), y).status == "skipped"


@pytest.mark.parametrize("level", ["summary", "standard", "detailed"])
def test_both_warnings_in_all_outputs(tmp_path, level):
    p = dataset(0)
    model = XGBRegressor(n_jobs=1, n_estimators=5).fit(p.X_train_raw, p.y_train)
    file = save(tmp_path, p, model, "xgboost")
    original = file.read_bytes()
    folder = run_audit(
        file,
        p,
        model=model,
        options=Options(report_level=level, unavailable_at_prediction=["c"]),
    )
    audit = read(folder)
    assert audit.status == "completed" and audit.schema_version == 9
    assert verify_bundle(folder)["reports_reproduced"]
    assert file.read_bytes() == original
    for name in ["audit.md", "audit.html", "audit-print.html"]:
        text = (folder / name).read_text(encoding="utf8")
        for phrase in [
            "Inputs may give away the answer",
            "a + b",
            "An input arrives too late",
            "retrain",
        ]:
            assert phrase in text


def test_independent_failure_preserves_scores(tmp_path, monkeypatch):
    def broken(*args):
        raise RuntimeError("private input")

    monkeypatch.setattr("backend.app.pipeline.xai.diagnostics.check_pair_sums", broken)
    p = dataset(0)
    model = XGBRegressor(n_estimators=5, n_jobs=1).fit(p.X_train_raw, p.y_train)
    file = save(tmp_path, p, model, "xgboost")
    original = file.read_bytes()
    folder = run_audit(
        file, p, model=model, options=Options(unavailable_at_prediction=["c"])
    )
    audit = read(folder)
    assert audit.status == "completed"
    assert audit.input_checks["pair_sum"].status == "failed"
    assert audit.input_checks["availability"].matches == 1
    assert file.read_bytes() == original and verify_bundle(folder)["reports_reproduced"]
    assert "private input" not in audit.model_dump_json()
    assert "Two-input sums" in (folder / "audit.html").read_text(encoding="utf8")
