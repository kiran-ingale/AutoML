"""Regression tests for audit contracts, provenance and unfamiliar CSV inputs."""

import hashlib
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from xgboost import XGBRegressor

from backend.app.pipeline.preprocessing import prepare_dataset
from backend.app.pipeline.xai.contracts import Options, SourceReference
from backend.app.pipeline.xai.provenance import artifact_fingerprint, data_fingerprint
from backend.app.pipeline.xai.runner import run_audit
from backend.app.pipeline.xai.verification import verify_bundle
from backend.tests.test_xai import dataset, read, save


@pytest.fixture
def fitted(tmp_path):
    prepared = dataset(0)
    model = XGBRegressor(n_estimators=4, n_jobs=1).fit(
        prepared.X_train_raw, prepared.y_train
    )
    path = save(tmp_path, prepared, model, "xgboost")
    return prepared, model, path


@pytest.mark.parametrize(
    "change", ["empty", "missing_core", "unlisted_file", "missing_image"]
)
def test_manifest_requires_complete_bundle(fitted, change):
    p, m, path = fitted
    folder = run_audit(path, p, model=m)
    manifest = json.loads((folder / "manifest.json").read_text())
    if change == "empty":
        manifest = {}
    elif change == "missing_core":
        manifest.pop("audit.md")
    elif change == "unlisted_file":
        (folder / "extra.txt").write_text("additional artifact")
    else:
        report = folder / "audit.html"
        report.write_text(report.read_text() + '<img src="plots/missing.png">')
        manifest["audit.html"] = hashlib.sha256(report.read_bytes()).hexdigest()
    (folder / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        verify_bundle(folder)


@pytest.mark.parametrize(
    "exception, status, reason",
    [
        ("unsupported", "unsupported", "Class order differs from evaluation"),
        ("import", "unavailable", "Missing optional prediction dependency."),
        ("value", "failed", "Prediction verification failed (ValueError)."),
    ],
)
def test_prediction_failures_keep_specific_state(
    fitted, monkeypatch, exception, status, reason
):
    from backend.app.pipeline.xai.trees import Unsupported

    p, m, path = fitted
    original = path.read_bytes()

    def fail(*args):
        raise {
            "unsupported": Unsupported("Class order differs from evaluation"),
            "import": ModuleNotFoundError("optional"),
            "value": ValueError("bad model"),
        }[exception]

    monkeypatch.setattr("backend.app.pipeline.xai.runner.predictions", fail)
    result = read(run_audit(path, p, model=m))
    assert result.status == status and result.reason == reason
    assert not result.outputs
    assert path.read_bytes() == original


def test_provenance_reference_and_mismatch(fitted, tmp_path):
    from backend.app.schemas.evaluation import EvaluationArtifact

    p, m, path = fitted
    artifact = tmp_path / "model.ubj"
    m.save_model(artifact)
    ev = EvaluationArtifact.model_validate_json(path.read_bytes())
    ref = SourceReference(
        run_id=ev.run_id,
        attempt_id=ev.attempt_id,
        data_sha256=data_fingerprint(p),
        model_sha256=artifact_fingerprint(artifact),
    )
    result = read(
        run_audit(path, p, model=m, model_artifact=artifact, source_reference=ref)
    )
    assert result.provenance.source_status == "artifacts_verified"
    assert result.provenance.predictor_identity == "unverified"
    assert result.status == "completed"
    changed = p.X_validation_raw.copy()
    changed.iloc[0, 0] += 0.01
    other = replace(p, X_validation_raw=changed)
    assert data_fingerprint(other) != data_fingerprint(p)
    result = read(
        run_audit(path, other, model=m, model_artifact=artifact, source_reference=ref)
    )
    assert result.status == "failed" and result.provenance.source_status == "mismatch"


def test_model_artifact_changes_are_detected(fitted, tmp_path):
    from backend.app.schemas.evaluation import EvaluationArtifact

    p, m, path = fitted
    artifact = tmp_path / "model.ubj"
    m.save_model(artifact)
    ev = EvaluationArtifact.model_validate_json(path.read_bytes())
    reference = SourceReference(
        run_id=ev.run_id,
        attempt_id=ev.attempt_id,
        data_sha256=data_fingerprint(p),
        model_sha256=artifact_fingerprint(artifact),
    )
    artifact.write_bytes(b"changed artifact")
    result = read(
        run_audit(path, p, model=m, model_artifact=artifact, source_reference=reference)
    )
    assert result.status == "failed" and result.provenance.source_status == "mismatch"


@pytest.mark.parametrize(
    "options",
    [
        {"max_evaluation_rows": 1},
        {"max_source_rows": 1},
        {"max_features": 1},
        {"max_contribution_values": 1},
    ],
)
def test_limits_preserve_evaluation(fitted, options):
    p, m, path = fitted
    original = path.read_bytes()
    audit = read(run_audit(path, p, model=m, options=Options(**options)))
    assert audit.status == "unsupported" and not audit.outputs
    assert path.read_bytes() == original


def test_local_report_is_bounded(fitted):
    p, m, path = fitted
    folder = run_audit(
        path,
        p,
        model=m,
        options=Options(local=15, report_examples=2, individual_examples="include"),
    )
    a = read(folder)
    assert len(a.outputs[0].examples) == 15
    assert "Showing 2 local examples" in (folder / "audit.html").read_text()
    assert a.provenance.source_status == "unverified"
    verify_bundle(folder)


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_unfamiliar_mixed_csv(tmp_path, task):
    from catboost import CatBoostClassifier, CatBoostRegressor

    rng = np.random.default_rng(91)
    size = 250
    frame = pd.DataFrame(
        {
            "amount €": rng.normal(size=size),
            "customer city": rng.choice(["Pune", "東京", "Unknown"], size),
            "identifier": np.arange(size).astype(str),
            "constant": 1,
        }
    )
    frame["outcome"] = (
        np.where(np.arange(size) % 5 == 0, "minority", "majority")
        if task == "classification"
        else rng.normal(size=size)
    )
    frame.loc[::9, "amount €"] = np.nan
    frame.loc[0, "outcome"] = None
    csv = tmp_path / "unseen.csv"
    frame.to_csv(csv, index=False)
    p = prepare_dataset(pd.read_csv(csv), target_column="outcome", task_type=task)
    model = (CatBoostClassifier if task == "classification" else CatBoostRegressor)(
        iterations=5, thread_count=1, verbose=False, allow_writing_files=False
    )
    model.fit(p.X_train_raw, p.y_train, cat_features=["customer city"])
    path = save(tmp_path, p, model, "catboost")
    folder = run_audit(
        path,
        p,
        model=model,
        options=Options(protected=["not_present"], minimum_group=100),
    )
    audit = read(folder)
    assert audit.status == "completed", audit
    assert "constant" not in audit.feature_map
    assert any(f.kind == "limitation" for f in audit.findings)
    verify_bundle(folder)


def test_unseen_categories_and_missing_categorical_values(tmp_path):
    from catboost import CatBoostClassifier

    frame = pd.DataFrame(
        {
            "category": ["A", "B", None, "C"] * 60,
            "number": np.arange(240),
            "target": [0, 1, 0, 1] * 60,
        }
    )
    p = prepare_dataset(frame, target_column="target", task_type="classification")
    # CatBoost requires explicit categorical missing-value preparation by caller.
    train = p.X_train_raw.copy()
    test = p.X_validation_raw.copy()
    train["category"] = train["category"].fillna("__missing__")
    test["category"] = test["category"].fillna("__missing__")
    test.iloc[0, test.columns.get_loc("category")] = "unseen"
    p = replace(p, X_train_raw=train, X_validation_raw=test)
    model = CatBoostClassifier(
        iterations=5, thread_count=1, verbose=False, allow_writing_files=False
    )
    model.fit(train, p.y_train, cat_features=["category"])
    path = save(tmp_path, p, model, "catboost")
    assert read(run_audit(path, p, model=model)).status == "completed"


def test_matlab_readiness_does_not_start_runtime_by_default(monkeypatch):
    from backend.app.pipeline.xai.matlab_readiness import check

    def unexpected(*args):
        raise AssertionError("Runtime must not be imported by default")

    monkeypatch.setattr(
        "backend.app.pipeline.xai.matlab_readiness.importlib.import_module", unexpected
    )
    result = check()
    assert result["status"] == "unverified"
    assert result["tfm_explanations"] == "not implemented"


def test_matlab_readiness_missing_engine(monkeypatch):
    from backend.app.pipeline.xai.matlab_readiness import check

    def missing(*args):
        raise ModuleNotFoundError()

    monkeypatch.setattr(
        "backend.app.pipeline.xai.matlab_readiness.importlib.import_module", missing
    )
    assert check(True)["status"] == "unavailable"


def test_matlab_readiness_closes_mock_runtime(monkeypatch):
    from types import SimpleNamespace

    from backend.app.pipeline.xai.matlab_readiness import check

    closed = []
    runtime = SimpleNamespace(
        version=lambda: "mock release",
        license=lambda *args: 1,
        sqrt=lambda x: 9.0,
        plus=lambda *args: [[2.0, 3.0], [4.0, 5.0]],
        eval=lambda *args: "mock products",
        quit=lambda: closed.append(True),
    )
    modules = {
        "matlab": SimpleNamespace(double=lambda x: x),
        "matlab.engine": SimpleNamespace(start_matlab=lambda: runtime),
    }
    monkeypatch.setattr(
        "backend.app.pipeline.xai.matlab_readiness.importlib.import_module",
        lambda name: modules[name],
    )
    result = check(True)
    assert result["status"] == "completed" and closed == [True]


def test_low_support_groups_are_visible(fitted):
    p, m, path = fitted
    audit = read(
        run_audit(
            path, p, model=m, options=Options(protected=["group"], minimum_group=100)
        )
    )
    assert any("low support" in f.detail for f in audit.findings)
    assert not any(f.kind == "fairness" for f in audit.findings)


def test_unknown_engine_is_unsupported(fitted):
    p, _, path = fitted
    ev = json.loads(path.read_text())
    ev["engine"] = "unknown"
    path.write_text(json.dumps(ev))
    original = path.read_bytes()
    result = read(run_audit(path, p))
    assert result.status == "unsupported" and not result.outputs
    assert path.read_bytes() == original


def test_reference_is_bound_to_attempt(fitted, tmp_path):
    from uuid import uuid4

    from backend.app.schemas.evaluation import EvaluationArtifact

    p, m, path = fitted
    artifact = tmp_path / "model.ubj"
    m.save_model(artifact)
    ev = EvaluationArtifact.model_validate_json(path.read_bytes())
    ref = SourceReference(
        run_id=ev.run_id,
        attempt_id=uuid4(),
        data_sha256=data_fingerprint(p),
        model_sha256=artifact_fingerprint(artifact),
    )
    a = read(run_audit(path, p, model=m, model_artifact=artifact, source_reference=ref))
    assert a.provenance.source_status == "mismatch" and a.status == "failed"


def test_csv_integration_recreates_recorded_partition(fitted, tmp_path):
    from backend.app.pipeline.xai.integration import audit_csv

    p, m, path = fitted
    train = p.X_train_raw.assign(target=p.y_train)
    test = p.X_validation_raw.assign(target=p.y_validation)
    csv = tmp_path / "integration.csv"
    pd.concat([train, test]).sort_index().to_csv(csv, index=False)
    result = read(audit_csv(path, csv, model=m))
    assert result.status == "completed", result
    assert (
        result.split_hash
        == json.loads(path.read_text())["result"]["split"]["row_indices_sha256"]
    )


def test_class_output_budget(tmp_path):
    from xgboost import XGBClassifier

    p = dataset(2)
    model = XGBClassifier(n_estimators=3, n_jobs=1).fit(p.X_train_raw, p.y_train)
    path = save(tmp_path, p, model, "xgboost")
    result = read(run_audit(path, p, model=model, options=Options(max_outputs=1)))
    assert result.status == "unsupported" and "max_outputs" in result.reason


@pytest.mark.parametrize(
    "options", [{"sample": 2001}, {"local": 501}, {"report_examples": 21}]
)
def test_invalid_options_rejected(options):
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        Options(**options)


def test_fingerprint_records_categorical_schema(fitted):
    p, _, _ = fitted
    frame = p.X_train_raw.copy()
    frame["category"] = pd.Categorical(
        ["A" if i % 2 else "B" for i in range(len(frame))]
    )
    first = replace(p, X_train_raw=frame)
    other = frame.copy()
    other["category"] = other["category"].cat.reorder_categories(["B", "A"])
    assert data_fingerprint(first) != data_fingerprint(replace(p, X_train_raw=other))
