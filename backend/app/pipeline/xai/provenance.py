"""Functional fingerprints for trusted, local run artifacts."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd


class EvidenceError(ValueError):
    """A source discrepancy safe to describe in the audit."""


def preprocessing_fingerprint(summary):
    encoded = json.dumps(summary, sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def prediction_fingerprint(index, labels, predictions, probabilities):
    """Bind each ordered prediction to its row, class order and probability vector."""
    digest = hashlib.sha256(json.dumps(labels, allow_nan=False).encode())
    digest.update(np.asarray(index, dtype="<i8").tobytes())
    digest.update(json.dumps(predictions.tolist(), allow_nan=False).encode())
    if probabilities is not None:
        digest.update(np.asarray(probabilities, dtype="<f8").tobytes())
    return digest.hexdigest()


def learner_evidence(tree, library):
    """Fingerprint a fitted native learner without loading executable model files."""
    if library == "xgboost":
        native = tree.get_booster() if hasattr(tree, "get_booster") else tree
        payload = native.save_raw(raw_format="ubj")
        params = tree.get_params() if hasattr(tree, "get_params") else {}
        params["boosting_rounds"] = native.num_boosted_rounds()
        # The booster alone does not record the sklearn input missing marker.
        # Keep default-NaN fingerprints compatible with existing references.
        marker = getattr(tree, "missing", None)
        if marker is not None and not np.isnan(marker):
            if not np.isfinite(marker):
                raise EvidenceError("Unsupported nonfinite XGBoost missing marker.")
            params["missing"] = float(marker)
            payload = bytes(payload) + b"\0missing=" + float(marker).hex().encode()
        else:
            params.pop("missing", None)
    elif library == "lightgbm":
        native = getattr(tree, "booster_", tree)
        payload = native.model_to_string(num_iteration=-1).encode()
        params = dict(native.params, boosting_rounds=native.current_iteration())
    elif library == "catboost":
        # CBM reserialization changes parameter metadata after a reload. Compare
        # the exported fitted trees, feature info, class metadata and scale.
        # The independent disk fingerprint still checks every original byte.
        with TemporaryDirectory(prefix="xai-cat-") as tmp:
            path = Path(tmp) / "model.json"
            tree.save_model(str(path), format="json")
            state = json.loads(path.read_bytes())
        params = dict(tree.get_all_params(), boosting_rounds=tree.tree_count_)
        state["model_info"].pop("params", None)
        state["objective"] = params["loss_function"]
        payload = json.dumps(state, sort_keys=True).encode()
    else:
        raise EvidenceError("No learner fingerprint available for this model.")
    keys = (
        "boosting_rounds",
        "missing",
        "learning_rate",
        "depth",
        "max_depth",
        "num_leaves",
        "random_seed",
        "random_state",
        "seed",
        "iterations",
        "n_estimators",
    )
    safe = {
        k: params[k] for k in keys if isinstance(params.get(k), (int, float, str, bool))
    }
    return hashlib.sha256(payload).hexdigest(), safe


def check_learner(audit, evidence):
    p = audit.provenance
    ref = p.reference
    p.learner_sha256, p.model_parameters = evidence
    if ref and ref.learner_sha256 and ref.learner_sha256 != p.learner_sha256:
        p.source_status = "mismatch"
        p.detail = "The fitted learner differs from the original training reference."
        raise EvidenceError(p.detail)
    if ref and ref == audit.current_reference():
        p.predictor_identity = "learner_and_predictions_matched"
        p.detail = "The data, processing summary, saved model, fitted learner, evaluation and ordered test predictions match the supplied reference."


def data_fingerprint(prepared):
    """Hash ordered raw partitions, targets, indices and their schemas."""
    digest = hashlib.sha256()
    for obj in [
        prepared.X_train_raw,
        prepared.y_train,
        prepared.X_validation_raw,
        prepared.y_validation,
    ]:
        frame = obj.to_frame() if isinstance(obj, pd.Series) else obj
        schema = {
            "columns": [str(c) for c in frame.columns],
            "dtypes": [str(t) for t in frame.dtypes],
            "index_dtype": str(frame.index.dtype),
            "rows": len(frame),
        }
        schema["categoricals"] = {
            str(c): {
                "categories": [repr(v) for v in frame[c].cat.categories],
                "ordered": frame[c].cat.ordered,
            }
            for c in frame.columns
            if isinstance(frame[c].dtype, pd.CategoricalDtype)
        }
        encoded = json.dumps(schema, sort_keys=True).encode()
        digest.update(len(encoded).to_bytes(8, "little"))
        digest.update(encoded)
        digest.update(
            pd.util.hash_pandas_object(frame, index=True)
            .to_numpy(dtype="<u8")
            .tobytes()
        )
    return digest.hexdigest()


def artifact_fingerprint(path):
    """Hash file bytes or an ordered directory tree. Never deserialize models."""
    path = Path(path)
    if not path.exists() or path.is_symlink():
        raise ValueError("Model artifact missing or symbolic link")
    digest = hashlib.sha256()
    files = [path] if path.is_file() else sorted(path.rglob("*"))
    count = 0
    for file in files:
        if file.is_symlink():
            raise ValueError("Symbolic links are not supported in model artifacts")
        if not file.is_file():
            continue
        name = file.name if path.is_file() else file.relative_to(path).as_posix()
        encoded = name.encode()
        digest.update(len(encoded).to_bytes(8, "little"))
        digest.update(encoded)
        digest.update(file.stat().st_size.to_bytes(8, "little"))
        with file.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        count += 1
    if not count:
        raise ValueError("Empty model artifact directory")
    return digest.hexdigest()


def record(audit, prepared, artifact=None, expected=None):
    p = audit.provenance
    p.reference = expected
    p.preprocessing_sha256 = preprocessing_fingerprint(
        prepared.summary.model_dump(mode="json")
    )
    p.data_sha256 = data_fingerprint(prepared)
    if artifact is not None:
        try:
            p.model_artifact_sha256 = artifact_fingerprint(artifact)
        except (OSError, ValueError) as exc:
            p.detail = "The supplied model artifact could not be verified."
            raise EvidenceError(p.detail) from exc
    if audit.options.verification_mode == "verified" and (
        artifact is None or expected is None or not all(expected.model_dump().values())
    ):
        p.detail = "Verified mode requires the saved model and a complete original training reference."
        raise EvidenceError(p.detail)
    if expected is not None:
        if (
            (expected.run_id, expected.attempt_id) != (audit.run_id, audit.attempt_id)
            or expected.data_sha256 != p.data_sha256
            or expected.model_sha256 != p.model_artifact_sha256
            or expected.evaluation_sha256 not in (None, audit.evaluation_sha256)
            or expected.preprocessing_sha256 not in (None, p.preprocessing_sha256)
        ):
            p.source_status = "mismatch"
            p.detail = "Trusted source fingerprints or run identity do not match."
            raise EvidenceError(p.detail)
        p.source_status = "artifacts_verified"
        p.detail = "Dataset and disk artifact match supplied training fingerprints."
    audit.limitations.append(
        "Fingerprints depend on compatible library versions. A match covers the recorded "
        "inputs and test predictions only. The training owner must supply a trusted reference."
    )
