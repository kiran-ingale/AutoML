"""Phase 2 checks against original evaluation evidence."""

import json
import pickle
from dataclasses import replace

import pytest
from xgboost import XGBClassifier, XGBRegressor

from backend.app.pipeline.xai.contracts import Options, SourceReference
from backend.app.pipeline.xai.runner import capture_reference, run_audit
from backend.app.pipeline.xai.verification import verify_bundle
from backend.tests.test_xai import dataset, read, save


@pytest.mark.parametrize("library", ["lightgbm", "catboost"])
def test_verified_classification_reload(tmp_path, library):
    p = dataset(2)
    artifact = tmp_path / "model.bin"
    if library == "catboost":
        from catboost import CatBoostClassifier

        model = CatBoostClassifier(
            iterations=4, verbose=False, thread_count=1, allow_writing_files=False
        )
        model.fit(p.X_train_raw, p.y_train)
        model.save_model(str(artifact))
        restored = CatBoostClassifier().load_model(str(artifact))
    else:
        from lightgbm import LGBMClassifier

        model = LGBMClassifier(n_estimators=4, n_jobs=1, verbosity=-1)
        model.fit(p.X_train_raw, p.y_train)
        # Round-trip only our own in-memory test object.
        payload = pickle.dumps(model)
        artifact.write_bytes(payload)
        restored = pickle.loads(payload)
    path = save(tmp_path, p, model, library)
    ref = capture_reference(path, p, model=model, model_artifact=artifact)
    folder = run_audit(
        path,
        p,
        model=restored,
        model_artifact=artifact,
        source_reference=ref,
        options=Options(verification_mode="verified"),
    )
    a = read(folder)
    assert a.status == "completed", a.reason
    assert verify_bundle(folder, trusted_reference=ref)["reports_reproduced"]


@pytest.fixture
def original(tmp_path):
    p = dataset(0)
    model = XGBRegressor(n_estimators=5, n_jobs=1).fit(p.X_train_raw, p.y_train)
    path = save(tmp_path, p, model, "xgboost")
    artifact = tmp_path / "model.ubj"
    model.save_model(artifact)
    ref = capture_reference(path, p, model=model, model_artifact=artifact)
    return (
        p,
        path,
        {
            "model": model,
            "model_artifact": artifact,
            "source_reference": ref,
            "options": Options(verification_mode="verified"),
        },
    )


def test_reload_and_match(original):
    p, path, kwargs = original
    reloaded = XGBRegressor(n_jobs=1)
    reloaded.load_model(kwargs["model_artifact"])
    kwargs["model"] = reloaded
    folder = run_audit(path, p, **kwargs)
    audit = read(folder)
    assert audit.status == "completed", audit.reason
    assert audit.provenance.metrics_reproduced
    assert audit.provenance.model_parameters["boosting_rounds"] == 5
    ref = SourceReference.model_validate_json(
        kwargs["source_reference"].model_dump_json()
    )
    assert verify_bundle(folder, trusted_reference=ref)["trusted_reference_checked"]
    with pytest.raises(ValueError, match="trusted"):
        verify_bundle(
            folder, trusted_reference=ref.model_copy(update={"model_sha256": "0" * 64})
        )


@pytest.mark.parametrize(
    "change",
    [
        "permutation",
        "targets",
        "preprocessing",
        "model_file",
        "predictor",
        "evaluation",
        "learner",
        "predictions",
        "legacy",
        "missing",
        "missing_model",
    ],
)
def test_verified_failure_preserves_evaluation(original, change):
    p, path, kwargs = original
    ref = kwargs["source_reference"]
    if change == "permutation":
        p = replace(
            p,
            X_validation_raw=p.X_validation_raw.iloc[::-1].set_axis(
                p.y_validation.index
            ),
            y_validation=p.y_validation.iloc[::-1].set_axis(p.y_validation.index),
        )
    elif change == "targets":
        p = replace(p, y_train=p.y_train + 1000)
    elif change == "preprocessing":
        p = replace(p, summary=p.summary.model_copy(update={"warnings": ["changed"]}))
    elif change == "model_file":
        kwargs["model_artifact"].write_bytes(b"different")
    elif change == "predictor":
        kwargs["model"] = XGBRegressor(n_estimators=1, n_jobs=1).fit(
            p.X_train_raw, p.y_train
        )
    elif change == "evaluation":
        ev = json.loads(path.read_bytes())
        ev["result"]["primary_metric"] = "mean_absolute_error"
        path.write_text(json.dumps(ev), encoding="utf-8")
    elif change in {"learner", "predictions"}:
        kwargs["source_reference"] = ref.model_copy(
            update={change + "_sha256": "0" * 64}
        )
    elif change == "legacy":
        kwargs["source_reference"] = ref.model_copy(update={"predictions_sha256": None})
    elif change == "missing":
        kwargs["source_reference"] = None
    else:
        kwargs["model_artifact"] = None
    source = path.read_bytes()
    folder = run_audit(path, p, **kwargs)
    audit = read(folder)
    assert audit.status == "failed" and not audit.outputs
    if change in {"missing", "missing_model", "legacy"}:
        assert "requires" in audit.reason
    else:
        assert audit.provenance.source_status == "mismatch"
    assert verify_bundle(folder)["reports_reproduced"]
    assert source == path.read_bytes()


def test_changed_training_mean_fails_without_reference(original):
    p, path, kwargs = original
    p = replace(p, y_train=p.y_train + 1000)
    a = read(run_audit(path, p, model=kwargs["model"]))
    assert a.status == "failed" and "Baseline" in a.reason


@pytest.mark.parametrize(
    "field,value", [("unit", "fraction"), ("direction", "higher"), ("value", 9.0)]
)
def test_baseline_metadata(original, field, value):
    p, path, kwargs = original
    ev = json.loads(path.read_bytes())
    ev["result"]["baseline"]["metrics"]["mean_absolute_error"][field] = value
    path.write_text(json.dumps(ev), encoding="utf-8")
    a = read(run_audit(path, p, model=kwargs["model"]))
    assert a.status == "failed" and "Baseline" in a.reason


def test_probabilities_bound_to_rows(tmp_path, monkeypatch):
    p = dataset(2)
    m = XGBClassifier(n_estimators=5, n_jobs=1).fit(p.X_train_raw, p.y_train)
    path = save(tmp_path, p, m, "xgboost")
    artifact = tmp_path / "model.ubj"
    m.save_model(artifact)
    ref = capture_reference(path, p, model=m, model_artifact=artifact)
    original = m.predict_proba(p.X_validation_raw)
    monkeypatch.setattr(m, "predict_proba", lambda X: original[::-1])
    a = read(
        run_audit(
            path,
            p,
            model=m,
            model_artifact=artifact,
            source_reference=ref,
            options=Options(verification_mode="verified"),
        )
    )
    assert a.status == "failed" and "probabilities" in a.reason
