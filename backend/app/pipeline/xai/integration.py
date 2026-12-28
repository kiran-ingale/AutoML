"""Offline integration helper. No HTTP or database orchestration."""

import csv
from pathlib import Path

from pydantic import ValidationError

from backend.app.pipeline.preprocessing import prepare_dataset
from backend.app.schemas.evaluation import EvaluationArtifact

from .capabilities import Unsupported
from .contracts import Options, SourceReference
from .input_validation import AlignmentError, CsvFormat, read_csv_checked
from .report import persist
from .runner import _new_audit, run_audit


def audit_csv(
    evaluation_path,
    csv_path,
    *,
    model,
    options=None,
    plots=False,
    model_artifact=None,
    source_reference=None,
    route=None,
    csv_format: CsvFormat | dict | None = None,
):
    """Rebuild the recorded split using the project's preprocessing implementation."""
    path = Path(evaluation_path)
    source = path.read_bytes()
    ev = EvaluationArtifact.model_validate_json(source)
    result = ev.result
    opts = options or Options()
    try:
        try:
            fmt = CsvFormat.model_validate({} if csv_format is None else csv_format)
        except ValidationError:
            raise AlignmentError(
                "Invalid CSV format. Use the same separator, decimal mark and text columns as training."
            ) from None
        frame = read_csv_checked(csv_path, result, opts, fmt)
        prepared = prepare_dataset(
            frame,
            target_column=result.target_column,
            task_type=result.task_type,
            test_size=result.split.test_size,
            random_state=result.split.random_state,
        )
    except Exception as exc:  # noqa: BLE001 - preserve evaluation on optional CSV failures
        audit = _new_audit(ev, source, opts)
        audit.status = "unsupported" if isinstance(exc, Unsupported) else "failed"
        if isinstance(exc, (Unsupported, AlignmentError)):
            audit.reason = str(exc)
        elif isinstance(exc, UnicodeDecodeError):
            audit.reason = (
                "The CSV could not be read as UTF-8. Check the original file encoding."
            )
        elif isinstance(exc, csv.Error):
            audit.reason = (
                "CSV parsing failed. Check quoting, field lengths and separators."
            )
        elif isinstance(exc, OSError):
            audit.reason = "The CSV could not be opened or read. Check the file location and access."
        else:
            audit.reason = f"CSV preparation failed ({type(exc).__name__}). Check the original UTF-8 file, targets and training schema."
        return persist(path.parent, audit, ev, None, None, route)
    return run_audit(
        path,
        prepared,
        model=model,
        options=opts,
        plots=plots,
        model_artifact=Path(model_artifact) if model_artifact is not None else None,
        source_reference=source_reference,
        profile={
            "rows": len(frame),
            "features": len(frame.columns) - 1,
            "csv_format": fmt.model_dump(mode="json"),
            "source": "Caller-supplied CSV; target and split read from evaluation",
        },
        route=route,
    )


__all__ = ["CsvFormat", "Options", "SourceReference", "audit_csv"]
