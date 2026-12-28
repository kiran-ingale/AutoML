"""Offline CSV acceptance matrix. Pass the Phase 8A cache directory as an argument."""

import gc
import hashlib
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from backend.app.pipeline.xai.contracts import Options
from backend.app.pipeline.xai.integration import CsvFormat, audit_csv
from backend.app.pipeline.xai.research_study import (
    ENGINES,
    learner_for,
    load_data,
    named_pipeline,
    prepare,
)
from backend.app.pipeline.xai.runner import capture_reference
from backend.app.pipeline.xai.verification import verify_bundle
from backend.tests.test_xai import read, save


def digest(path):
    check = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            check.update(block)
    return check.hexdigest()


def check_model(out, p, csv, fmt, engine):
    classification = p.summary.task_type == "classification"
    learner = learner_for(engine, classification, 42)
    model = named_pipeline(learner, p).fit(p.X_train_raw, p.y_train)
    path = save(out, p, model, engine)
    original = path.read_bytes()
    artifact = (
        out
        / {"xgboost": "tree.ubj", "lightgbm": "tree.txt", "catboost": "tree.cbm"}[
            engine
        ]
    )
    (learner.booster_ if engine == "lightgbm" else learner).save_model(str(artifact))
    ref = capture_reference(path, p, model=model, model_artifact=artifact)
    folder = audit_csv(
        path,
        csv,
        model=model,
        model_artifact=artifact,
        source_reference=ref,
        options=Options(
            verification_mode="verified",
            sample=128,
            individual_examples="exclude",
            max_evaluation_rows=120000,
        ),
        csv_format=fmt,
    )
    audit = read(folder)
    assert audit.status == "completed", audit.reason
    assert not any("incomplete" in n.lower() for n in audit.limitations), (
        audit.limitations
    )
    assert len(audit.explained_indices) == 128
    assert verify_bundle(folder, trusted_reference=ref)["reports_reproduced"]
    assert path.read_bytes() == original
    return max(output.max_residual for output in audit.outputs)


def check_dataset(root, name, delimiter, decimal):
    frame, info = load_data(root, name)
    if name == "har":
        frame = frame.rename(columns=lambda c: c.replace(",", "_"))
    p, _ = prepare(frame, info)
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        csv = path / "source.csv"
        frame.iloc[: info.get("training_prefix", len(frame))].to_csv(
            csv, index=False, encoding="utf-8-sig", sep=delimiter, decimal=decimal
        )
        integer_types = {
            name: str(dtype)
            for name, dtype in frame.dtypes.items()
            if dtype.kind in "iu"
        }
        del frame
        original = digest(csv)
        fmt = CsvFormat(
            delimiter=delimiter,
            decimal=decimal,
            round_trip=True,
            integer_types=integer_types,
        )
        failures = []
        for engine in ENGINES:
            out = path / engine
            out.mkdir()
            try:
                worst = check_model(out, p, csv, fmt, engine)
                print(
                    name, engine, p.summary.original_rows, "verified", worst, flush=True
                )
            except Exception as exc:  # noqa: BLE001 - run every combination, then fail the matrix
                failures.append((name, engine, type(exc).__name__, str(exc)[:260]))
                print(failures[-1], flush=True)
            gc.collect()
        assert original == digest(csv)
        return failures


if __name__ == "__main__":
    cache = Path(sys.argv[1])
    formats = {
        "concrete": (";", ","),
        "bike": ("\t", "."),
        "bank": (";", "."),
        "adult": ("|", "."),
        "har": (",", "."),
        "cover": (",", "."),
    }
    errors = []
    for dataset in sys.argv[2:] or formats:
        errors.extend(check_dataset(cache, dataset, *formats[dataset]))
    if errors:
        raise SystemExit(errors)
