"""Store and retrieve evaluation data for the current training attempt."""

from pathlib import Path
from uuid import UUID

from backend.app.core.config import get_settings
from backend.app.models import Artifact, Run
from backend.app.schemas.evaluation import EvaluationArtifact, EvaluationRead


def attempt_directory(run_id: UUID, attempt_id: UUID) -> Path:
    return Path("runs") / str(run_id) / "attempts" / str(attempt_id)


def save_evaluation(artifact: EvaluationArtifact) -> Artifact:
    relative = (
        attempt_directory(artifact.run_id, artifact.attempt_id) / "evaluation.json"
    )
    path = get_settings().storage_dir.resolve() / relative
    path.write_text(artifact.model_dump_json(indent=2), encoding="utf-8")
    return Artifact(
        run_id=artifact.run_id, type="evaluation", storage_path=relative.as_posix()
    )


def read_evaluation(run: Run) -> EvaluationRead:
    config = run.training_config or {}
    if not config.get("attempt_id"):
        return EvaluationRead(
            run_id=run.id,
            status="unavailable",
            detail="No training attempt is recorded.",
        )
    try:
        attempt_id = UUID(str(config["attempt_id"]))
    except ValueError:
        return EvaluationRead(
            run_id=run.id, status="unavailable", detail="Invalid training attempt ID."
        )
    response = EvaluationRead(
        run_id=run.id, attempt_id=attempt_id, status="unavailable"
    )
    if run.status == "cancelled":
        response.status = "cancelled"
        response.detail = "Training was cancelled."
        return response
    if run.status in {"queued", "running", "cancelling"}:
        response.status = "pending"
        response.detail = (
            "Cancellation requested."
            if run.status == "cancelling"
            else "Training or evaluation is in progress."
        )
        return response
    if run.status == "failed":
        response.status = "failed"
        response.detail = run.error_message or "The training attempt failed."
        return response

    relative = attempt_directory(run.id, attempt_id) / "evaluation.json"
    if not any(
        item.type == "evaluation" and item.storage_path == relative.as_posix()
        for item in run.artifacts
    ):
        response.detail = "This attempt has no saved evaluation."
        return response
    root = get_settings().storage_dir.resolve()
    try:
        path = (root / relative).resolve()
        if path != root / relative:
            raise ValueError("Unexpected evaluation path.")
        artifact = EvaluationArtifact.model_validate_json(path.read_bytes())
        if (
            artifact.run_id != run.id
            or artifact.attempt_id != attempt_id
            or artifact.engine != config.get("engine")
            or artifact.result.task_type != config.get("task_type")
            or artifact.result.target_column != config.get("target_column")
            or artifact.result.split.random_state != config.get("random_state")
            or artifact.result.split.test_size != config.get("test_size")
            or artifact.result.primary_metric
            != (run.route or {}).get("evaluation_metric")
            or artifact.result.selected_model != (run.route or {}).get("best_model")
        ):
            raise ValueError("Evaluation belongs to another attempt or model.")
    except (OSError, ValueError):
        response.detail = "The saved evaluation is missing or invalid."
        return response
    response.status = "completed"
    response.evaluation = artifact
    return response
