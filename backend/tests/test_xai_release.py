"""End-to-end safety checks for non-MATLAB release reports and budgets."""

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from xgboost import XGBClassifier

from backend.app.pipeline.xai.contracts import Audit, Options
from backend.app.pipeline.xai.integration import audit_csv
from backend.app.pipeline.xai.report_contracts import csv_label
from backend.app.pipeline.xai.runner import capture_reference, run_audit
from backend.app.pipeline.xai.sharing import aggregate_report, export_summary
from backend.app.pipeline.xai.verification import verify_bundle
from backend.tests.test_xai import dataset, read, save
from backend.tests.test_xai_artifact_integrity import refresh


@pytest.fixture
def case(tmp_path):
    prepared = dataset(2)
    model = XGBClassifier(n_jobs=1, n_estimators=5, random_state=42).fit(
        prepared.X_train_raw, prepared.y_train
    )
    path = save(tmp_path, prepared, model, "xgboost")
    return path, prepared, model


@pytest.mark.parametrize(
    "budget",
    [{"max_csv_bytes": 50}, {"max_source_cells": 719}, {"max_source_cells": 720}],
)
def test_csv_budget_before_allocation(case, tmp_path, budget, monkeypatch):
    path, _, model = case
    original = path.read_bytes()
    csv = tmp_path / "unseen.csv"
    csv.write_text("a,b,target\n" + "1,2,0\n" * 240 + "3,2,\n")
    monkeypatch.setattr(
        pd, "read_csv", lambda *a, **kw: pytest.fail("Unexpected table allocation")
    )
    folder = audit_csv(
        path, csv, model=model, options=Options(individual_examples="exclude", **budget)
    )
    assert path.read_bytes() == original and read(folder).status == "unsupported"
    assert verify_bundle(folder)["reports_reproduced"]


def test_prepared_table_budget_and_unsupported_summary(case):
    path, p, m = case
    folder = run_audit(path, p, model=m, options=Options(max_source_cells=1199))
    assert read(folder).status == "unsupported"
    assert "Explanation unavailable" in aggregate_report(folder)
    assert (
        read(run_audit(path, p, model=m, options=Options(max_source_cells=1200))).status
        == "completed"
    )


def test_unfamiliar_nullable_inputs(case):
    path, p, m = case
    train = p.X_train_raw.copy()
    train["a"] = train.a.astype("Float64")
    train.loc[train.index[0], "a"] = pd.NA
    result = read(run_audit(path, replace(p, X_train_raw=train), model=m))
    assert result.status == "completed"
    assert any("missing values" in line for line in result.limitations)


def test_exclusion_has_no_local_records_or_individual_charts(case):
    path, p, m = case
    opts = Options(individual_examples="exclude", local=12)
    folder = run_audit(path, p, model=m, options=opts, plots=True)
    audit = read(folder)
    assert audit.status == "completed" and opts.local == 12
    assert audit.options.local == 0 and audit.predicted_labels == []
    assert all(not o.examples for o in audit.outputs)
    assert {f.stem for f in (folder / "plots").iterdir()} == {
        "importance_0",
        "class_distribution",
    }
    assert verify_bundle(folder)["reports_reproduced"]
    data = audit.model_dump()
    data["options"]["local"] = 1
    with pytest.raises(ValidationError, match="Excluded"):
        Audit.model_validate(data)


@pytest.mark.parametrize("prefix", ["=", "+", "-", "@", "  =", "\t+", "'"])
def test_csv_formula_safety_and_legacy(prefix):
    label = prefix + "private"
    assert csv_label(label, 12) == "'" + label
    assert csv_label(label, 11) == label
    assert csv_label("ordinary", 12) == "ordinary"


def test_limited_export_reproducible_and_no_private_text(case, tmp_path):
    path, p, m = case
    original = path.read_bytes()
    artifact = tmp_path / "learner.ubj"
    m.save_model(str(artifact))
    ref = capture_reference(path, p, model=m, model_artifact=artifact)
    results = []
    for _ in range(2):
        folder = run_audit(
            path,
            p,
            model=m,
            profile={"purpose": "PRIVATE purpose"},
            route={"rationale": "PRIVATE decision"},
            options=Options(
                individual_examples="include",
                protected=["group"],
                verification_mode="verified",
            ),
            model_artifact=artifact,
            source_reference=ref,
        )
        assert verify_bundle(folder, trusted_reference=ref)["reports_reproduced"]
        a = read(folder)
        summary = aggregate_report(folder)
        assert a.outputs[0].examples and "PRIVATE" in (folder / "audit.html").read_text(
            encoding="utf8"
        )
        assert "Accuracy" in summary
        for secret in (
            "PRIVATE",
            str(a.run_id),
            str(a.attempt_id),
            a.model,
            "group=",
            "href=",
            "src=",
        ):
            assert secret not in summary
        results.append((a.explained_indices, a.outputs, a.stability, summary))
    assert results[0] == results[1] and path.read_bytes() == original
    dest = tmp_path / "share.html"
    export_summary(folder, dest)
    assert dest.read_text(encoding="utf8") == summary
    with pytest.raises(FileExistsError):
        export_summary(folder, dest)
    with pytest.raises(ValueError, match="outside"):
        export_summary(folder, folder / "share.html")


def test_withhold_small_scores(tmp_path):
    from backend.app.pipeline.preprocessing import prepare_dataset

    data = pd.DataFrame({"input": np.arange(60), "target": np.arange(60) % 2})
    p = prepare_dataset(data, target_column="target", task_type="classification")
    m = XGBClassifier(n_jobs=1, n_estimators=2).fit(p.X_train_raw, p.y_train)
    path = save(tmp_path, p, m, "xgboost")
    assert aggregate_report(run_audit(path, p, model=m)).count("Withheld") == 2


def test_extra_file_and_refreshed_manifest_rejected(case, tmp_path):
    path, p, m = case
    folder = run_audit(path, p, model=m)
    stray = folder / "private.csv"
    stray.write_text("example")
    refresh(folder, stray)
    with pytest.raises(ValueError, match="Unexpected file"):
        export_summary(folder, tmp_path / "share.html")
    assert not (tmp_path / "share.html").exists()


def test_no_export_after_evaluation_changes(case, tmp_path):
    path, p, m = case
    folder = run_audit(path, p, model=m)
    data = json.loads(path.read_bytes())
    path.write_text(json.dumps(data, indent=3))
    with pytest.raises(ValueError, match="checksum"):
        export_summary(folder, tmp_path / "share.html")
    assert not (tmp_path / "share.html").exists()
