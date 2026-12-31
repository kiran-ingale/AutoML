import asyncio
import logging
from collections.abc import AsyncIterator
from typing import Annotated
from uuid import UUID

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    Header,
    HTTPException,
    Query,
    UploadFile,
    status,
)
from fastapi.responses import StreamingResponse
from pydantic import ValidationError
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from backend.app.core.config import get_settings
from backend.app.core.db import get_db, get_session_factory
from backend.app.pipeline.profiling import DatasetValidationError
from backend.app.pipeline.router import RouteDecision
from backend.app.repositories import get_run, list_run_artifacts
from backend.app.schemas.evaluation import EvaluationRead
from backend.app.schemas.experiment import ExperimentEventRead, ExperimentRead
from backend.app.schemas.run import RunRead
from backend.app.schemas.run_artifact import RunArtifactRead
from backend.app.schemas.training import TrainingRequest
from backend.app.services import experiments
from backend.app.services.datasets import create_dataset_run
from backend.app.services.evaluation import read_evaluation
from backend.app.services.training import (
    TrainingAlreadyStartedError,
    TrainingDataError,
    TrainingRunNotFoundError,
    preview_route,
    queue_training,
    train_run_background,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/runs", tags=["runs"])


@router.post("", response_model=RunRead, status_code=status.HTTP_201_CREATED)
async def create_run_from_upload(
    file: Annotated[UploadFile, File()],
    description: Annotated[str, Form(min_length=1, max_length=10_000)],
    session: Annotated[Session, Depends(get_db)],
) -> RunRead:
    try:
        description = description.strip()
        if not description:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Description cannot be blank.",
            )

        if not file.filename or not file.filename.lower().endswith(".csv"):
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail="Upload a file with a .csv extension.",
            )

        maximum_bytes = get_settings().max_upload_bytes
        contents = await file.read(maximum_bytes + 1)
        if len(contents) > maximum_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=f"CSV exceeds the maximum upload size of {maximum_bytes} bytes.",
            )

        try:
            run = create_dataset_run(
                session,
                contents=contents,
                raw_requirements_text=description,
            )
        except DatasetValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc
        except OSError as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Dataset could not be stored.",
            ) from exc
        except SQLAlchemyError as exc:
            logger.exception("Failed to create dataset run")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Dataset run could not be created.",
            ) from exc

        return RunRead.model_validate(run)
    except ValidationError as exc:
        logger.exception("Generated dataset profile failed response validation")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Dataset profile could not be returned.",
        ) from exc
    finally:
        await file.close()


@router.get("/{run_id}", response_model=RunRead)
def read_run(
    run_id: UUID,
    session: Annotated[Session, Depends(get_db)],
) -> RunRead:
    run = get_run(session, run_id)
    if run is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Run was not found.",
        )
    return RunRead.model_validate(run)


@router.get("/{run_id}/evaluation", response_model=EvaluationRead)
def read_run_evaluation(
    run_id: UUID,
    session: Annotated[Session, Depends(get_db)],
) -> EvaluationRead:
    """Return the latest attempt's final-test results or its evaluation state."""
    run = get_run(session, run_id)
    if run is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Run was not found.",
        )
    return read_evaluation(run)


@router.get("/{run_id}/artifacts", response_model=list[RunArtifactRead])
def read_run_artifacts(
    run_id: UUID,
    session: Annotated[Session, Depends(get_db)],
) -> list[RunArtifactRead]:
    if get_run(session, run_id) is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Run was not found.",
        )
    return [
        RunArtifactRead.model_validate(artifact)
        for artifact in list_run_artifacts(session, run_id)
    ]


@router.post("/{run_id}/route", response_model=RouteDecision)
def preview_training_route(
    run_id: UUID,
    request: TrainingRequest,
    session: Annotated[Session, Depends(get_db)],
) -> RouteDecision:
    """Preview the current family and conditional TFM choice without starting a job."""
    try:
        return preview_route(session, run_id=run_id, request=request)
    except TrainingRunNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Run was not found.") from exc
    except TrainingDataError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post(
    "/{run_id}/train",
    response_model=RunRead,
    status_code=status.HTTP_202_ACCEPTED,
)
def start_training(
    run_id: UUID,
    request: TrainingRequest,
    background_tasks: BackgroundTasks,
    session: Annotated[Session, Depends(get_db)],
) -> RunRead:
    try:
        run = queue_training(
            session,
            run_id=run_id,
            request=request,
        )
    except TrainingRunNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Run was not found.",
        ) from exc
    except TrainingDataError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except TrainingAlreadyStartedError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc

    if run.training_config is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Training configuration could not be retrieved.",
        )
    if get_settings().training_runner == "local":
        background_tasks.add_task(
            train_run_background,
            get_session_factory(),
            run_id=run_id,
            config=run.training_config,
        )
    return RunRead.model_validate(run)


@router.post("/{run_id}/cancel", response_model=RunRead)
def cancel_training(
    run_id: UUID,
    session: Annotated[Session, Depends(get_db)],
    attempt_id: UUID | None = None,
) -> RunRead:
    """Cancel the current attempt. Supply attempt_id to guard against a retry."""
    try:
        return RunRead.model_validate(
            experiments.request_cancel(session, run_id, attempt_id)
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except experiments.AttemptConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/{run_id}/experiments", response_model=list[ExperimentRead])
def training_history(
    run_id: UUID, session: Annotated[Session, Depends(get_db)]
) -> list[ExperimentRead]:
    """Return all training attempts, oldest first, with their ordered history."""
    if get_run(session, run_id) is None:
        raise HTTPException(status_code=404, detail="Run was not found.")
    return [
        ExperimentRead.model_validate(item)
        for item in experiments.history(session, run_id)
    ]


async def _event_stream(
    factory: sessionmaker[Session], run_id: UUID, after: int, limit: int
) -> AsyncIterator[str]:
    def read_page(cursor: int) -> tuple[bool, list[ExperimentEventRead]]:
        with factory() as db:
            run = get_run(db, run_id)
            done = (
                run is None
                or run.training_attempt_id is None
                or run.status in experiments.TERMINAL
            )
            return done, [
                ExperimentEventRead.model_validate(item)
                for item in experiments.events(db, run_id, cursor, limit)
            ]

    idle = 0
    while True:
        done, page = await asyncio.to_thread(read_page, after)
        for event in page:
            after = event.id
            yield f"id: {after}\ndata: {event.model_dump_json()}\n\n"
        if len(page) == limit:
            continue
        if done:
            return
        idle = 0 if page else idle + 1
        if idle % 15 == 1:
            yield ": waiting\n\n"
        await asyncio.sleep(1)


@router.get(
    "/{run_id}/events",
    response_model=list[ExperimentEventRead],
    responses={200: {"content": {"text/event-stream": {"schema": {"type": "string"}}}}},
)
def training_events(
    run_id: UUID,
    session: Annotated[Session, Depends(get_db)],
    after: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    accept: Annotated[str, Header()] = "application/json",
    last_event_id: Annotated[int, Header(ge=0)] = 0,
) -> list[ExperimentEventRead] | StreamingResponse:
    """Read progress as JSON or request text/event-stream for live updates."""
    if get_run(session, run_id) is None:
        raise HTTPException(status_code=404, detail="Run was not found.")
    if "text/event-stream" in accept.lower():
        factory = sessionmaker(bind=session.get_bind())
        session.rollback()  # Do not hold a connection while waiting for progress.
        return StreamingResponse(
            _event_stream(factory, run_id, max(after, last_event_id), limit),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
    return [
        ExperimentEventRead.model_validate(item)
        for item in experiments.events(session, run_id, after, limit)
    ]
