"""Offline checks for unfamiliar files, damaged schemas and distribution warnings."""

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from xgboost import XGBRegressor

from backend.app.pipeline.preprocessing import prepare_dataset
from backend.app.pipeline.xai.contracts import Options
from backend.app.pipeline.xai.input_validation import (
    AlignmentError,
    _kind,
    check_names,
    read_csv_checked,
)
from backend.app.pipeline.xai.integration import CsvFormat, audit_csv
from backend.app.pipeline.xai.runner import capture_reference, run_audit
from backend.app.pipeline.xai.verification import verify_bundle
from backend.app.schemas.evaluation import EvaluationArtifact
from backend.tests.test_xai import dataset, read, save


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    p = dataset(0)
    model = XGBRegressor(n_jobs=1, n_estimators=3).fit(p.X_train_raw, p.y_train)
    path = save(tmp_path_factory.mktemp("csv-format"), p, model, "xgboost")
    return p, model, path


@pytest.mark.parametrize(
    "names",
    [
        ["a", " a "],
        ["income  per month", "income per month"],
        ["café", "cafe\u0301"],
        ["\u200b"],
        ["price\nage"],
        ["id\u202emoney"],
    ],
)
def test_display_collisions(names):
    with pytest.raises(AlignmentError):
        check_names(names)
    check_names(["नाम", "地区", "F23", "f23", "Price €"])


@pytest.mark.parametrize(
    "s",
    [
        pd.Series([1.0, np.inf], dtype=object),
        pd.Series([1.0, -np.inf], dtype="category"),
        pd.Series(["text\x00other", "category"]),
    ],
)
def test_object_infinity_and_nulls(s):
    with pytest.raises(AlignmentError):
        _kind(s)


@pytest.mark.parametrize("separator", [",", ";", "\t", "|"])
def test_csv_preserves_codes_missing_tokens_and_decimals(tmp_path, fitted, separator):
    _, _, path = fitted
    result = EvaluationArtifact.model_validate_json(path.read_bytes()).result
    data = pd.DataFrame(
        {
            "code": ["0012", "0000"] * 120,
            "country": ["NA", "日本"] * 120,
            "target": [0.1, 1.2345678901234567] * 120,
        }
    )
    decimal = "." if separator == "," else ","
    csv = tmp_path / "input.csv"
    data.to_csv(csv, sep=separator, decimal=decimal, index=False, encoding="utf-8-sig")
    before = csv.read_bytes()
    restored = read_csv_checked(
        csv,
        result,
        Options(),
        CsvFormat(
            delimiter=separator,
            decimal=decimal,
            round_trip=True,
            text_columns=["code", "country"],
            keep_default_na=False,
        ),
    )
    pd.testing.assert_frame_equal(data, restored, check_exact=True)
    assert csv.read_bytes() == before


@pytest.mark.parametrize("value", ["-1", "256", "2.5", "", "18446744073709551616"])
def test_reject_integer_wraparound(tmp_path, fitted, value):
    _, m, path = fitted
    csv = tmp_path / "invalid.csv"
    csv.write_text("code,target\n" + "3,4\n" * 239 + value + ",1\n")
    before = path.read_bytes()
    folder = audit_csv(
        path, csv, model=m, csv_format={"integer_types": {"code": "uint8"}}
    )
    a = read(folder)
    assert a.status == "failed" and "integer column" in a.reason
    assert path.read_bytes() == before and verify_bundle(folder)["evaluation_verified"]


@pytest.mark.parametrize(
    "settings",
    [
        {"delimiter": "::"},
        {"text_columns": ["private"]},
        {"integer_types": {"a": "float32"}},
        {"text_columns": ["a"], "integer_types": {"a": "int32"}},
    ],
)
def test_invalid_format_keeps_evaluation(tmp_path, fitted, settings):
    _, m, path = fitted
    csv = tmp_path / "input.csv"
    csv.write_text("a,target\n" + "3,4\n" * 240)
    folder = audit_csv(path, csv, model=m, csv_format=settings)
    a = read(folder)
    assert a.status == "failed" and "private" not in a.reason
    assert verify_bundle(folder)["reports_reproduced"]


@pytest.mark.parametrize("level", ["summary", "standard", "detailed"])
def test_test_only_shift_and_blank_column(tmp_path, level):
    d = pd.DataFrame(
        {
            "a": np.arange(160, dtype=float),
            "b": np.arange(160, dtype=float) ** 2,
            "target": np.sin(np.arange(160)),
        }
    )
    p = prepare_dataset(d, target_column="target", task_type="regression")
    p.X_validation_raw["a"] = np.nan
    p.X_validation_raw["b"] += 1e6
    model = XGBRegressor(n_estimators=3, n_jobs=1).fit(p.X_train_raw, p.y_train)
    path = save(tmp_path, p, model, "xgboost")
    folder = run_audit(path, p, model=model, options=Options(report_level=level))
    a = read(folder)
    assert a.status == "completed"
    assert any("outside the training range" in s for s in a.limitations)
    assert any("no observed test values" in s for s in a.limitations)
    assert verify_bundle(folder)["reports_reproduced"]
    for name in ["audit.html", "audit-print.html", "audit.md"]:
        assert "Test inputs differ from training" in (folder / name).read_text(
            encoding="utf-8"
        )


def test_source_width_before_dropping_constants(tmp_path):
    d = pd.DataFrame({"a": range(240), "fixed": 1, "target": np.arange(240) ** 2})
    p = prepare_dataset(d, target_column="target", task_type="regression")
    m = XGBRegressor(n_estimators=3, n_jobs=1).fit(p.X_train_raw, p.y_train)
    path = save(tmp_path, p, m, "xgboost")
    for opts in [Options(max_source_cells=719), Options(max_features=1)]:
        a = read(run_audit(path, p, model=m, options=opts))
        assert a.status == "unsupported"
    assert (
        read(run_audit(path, p, model=m, options=Options(max_source_cells=720))).status
        == "completed"
    )


def test_stale_summary_is_rejected_before_prediction(fitted, monkeypatch):
    p, m, path = fitted
    changed = replace(p, summary=p.summary.model_copy(update={"original_rows": 999}))
    monkeypatch.setattr(
        m, "predict", lambda *_: pytest.fail("Prediction before validation")
    )
    a = read(run_audit(path, changed, model=m))
    assert a.status == "failed" and "summary" in a.reason


def test_signed_integer_csv_roundtrip_and_mismatch(tmp_path):
    d = pd.DataFrame(
        {
            "unknown": np.arange(240, dtype="int32"),
            "target": np.arange(240, dtype="int32") ** 2,
        }
    )
    p = prepare_dataset(d, target_column="target", task_type="regression")
    m = XGBRegressor(n_jobs=1, n_estimators=3).fit(p.X_train_raw, p.y_train)
    path = save(tmp_path, p, m, "xgboost")
    artifact = tmp_path / "tree.ubj"
    m.save_model(artifact)
    ref = capture_reference(path, p, model=m, model_artifact=artifact)
    csv = tmp_path / "source.csv"
    d.to_csv(csv, index=False, sep=";")
    args = {
        "model": m,
        "model_artifact": artifact,
        "source_reference": ref,
        "options": Options(verification_mode="verified"),
    }
    bad = read(audit_csv(path, csv, **args, csv_format={"delimiter": ";"}))
    assert bad.status == "failed" and bad.provenance.source_status == "mismatch"
    fmt = CsvFormat(
        delimiter=";", integer_types={"unknown": "int32", "target": "int32"}
    )
    folder = audit_csv(path, csv, **args, csv_format=fmt)
    assert verify_bundle(folder, trusted_reference=ref)["reports_reproduced"]
    assert (
        json.loads((folder / "report-context.json").read_bytes())["profile"][
            "csv_format"
        ]
        == fmt.model_dump()
    )


def test_literal_markdown_in_feature_name(tmp_path):
    from catboost import CatBoostRegressor

    d = pd.DataFrame({"![value](foo)": range(120), "target": np.arange(120) ** 2})
    p = prepare_dataset(d, target_column="target", task_type="regression")
    m = CatBoostRegressor(
        iterations=4, allow_writing_files=False, verbose=False, thread_count=1
    ).fit(p.X_train_raw, p.y_train)
    path = save(tmp_path, p, m, "catboost")
    folder = run_audit(path, p, model=m)
    assert (
        read(folder).status == "completed"
        and verify_bundle(folder)["reports_reproduced"]
    )
