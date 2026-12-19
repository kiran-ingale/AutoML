"""Functional fingerprints for trusted, local run artifacts."""

import hashlib
import json
from pathlib import Path

import pandas as pd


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
    p.data_sha256 = data_fingerprint(prepared)
    if artifact is not None:
        p.model_artifact_sha256 = artifact_fingerprint(artifact)
    if expected is not None:
        if (
            (expected.run_id, expected.attempt_id) != (audit.run_id, audit.attempt_id)
            or expected.data_sha256 != p.data_sha256
            or expected.model_sha256 != p.model_artifact_sha256
        ):
            p.source_status = "mismatch"
            p.detail = "Trusted source fingerprints or run identity do not match."
            raise ValueError(p.detail)
        p.source_status = "artifacts_verified"
        p.detail = "Dataset and disk artifact match supplied training fingerprints."
    audit.limitations.append(
        "In-memory predictor identity is unverified. The caller must load the same trusted artifact. "
        "Fingerprint comparison verifies supplied sources, not model object identity. "
        "Fingerprint compatibility requires matching pandas versions."
    )
