"""Offline integration helper. No HTTP or database orchestration."""

from pathlib import Path

import pandas as pd

from backend.app.pipeline.preprocessing import prepare_dataset
from backend.app.schemas.evaluation import EvaluationArtifact

from .contracts import Options, SourceReference
from .runner import run_audit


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
):
    """Rebuild the recorded split using the project's preprocessing implementation."""
    path = Path(evaluation_path)
    ev = EvaluationArtifact.model_validate_json(path.read_bytes())
    result = ev.result
    frame = pd.read_csv(csv_path, low_memory=False)
    prepared = prepare_dataset(
        frame,
        target_column=result.target_column,
        task_type=result.task_type,
        test_size=result.split.test_size,
        random_state=result.split.random_state,
    )
    return run_audit(
        path,
        prepared,
        model=model,
        options=options or Options(),
        plots=plots,
        model_artifact=Path(model_artifact) if model_artifact is not None else None,
        source_reference=source_reference,
        profile={
            "rows": len(frame),
            "features": len(frame.columns) - 1,
            "source": "Caller-supplied CSV; target and split read from evaluation",
        },
        route=route,
    )


__all__ = ["Options", "SourceReference", "audit_csv"]
