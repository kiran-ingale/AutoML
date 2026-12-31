"""Database-backed training queue. Every transition locks the run before the job."""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from threading import Event, Thread
from typing import Any
from uuid import UUID

from sqlalchemy import select, update
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, selectinload, sessionmaker

from backend.app.models import Experiment, ExperimentEvent, Run

logger = logging.getLogger(__name__)
HEARTBEAT_SECONDS = 15
STALE_AFTER = timedelta(minutes=5)
TERMINAL = {"failed", "succeeded", "cancelled"}


class AttemptConflict(RuntimeError):
    """A newer attempt or another worker won the transition."""


class AttemptStopped(RuntimeError):
    """An attempt was cancelled, expired or superseded."""


def now() -> datetime:
    return datetime.now(timezone.utc)


def lock_run(session: Session, run_id: UUID) -> Run | None:
    # SQLite ignores SELECT FOR UPDATE. A conditional write also obtains
    # its writer lock, so two callers cannot both claim a queued job.
    stmt = update(Run).where(Run.id == run_id).values(status=Run.status).returning(Run)
    return session.scalar(
        stmt.execution_options(populate_existing=True, synchronize_session=False)
    )


def current(
    session: Session, run_id: UUID, attempt_id: UUID
) -> tuple[Run, Experiment] | None:
    run = lock_run(session, run_id)
    if run is None or run.training_attempt_id != attempt_id:
        return None
    job = session.scalar(
        select(Experiment)
        .where(Experiment.id == attempt_id, Experiment.run_id == run_id)
        .with_for_update()
        .execution_options(populate_existing=True)
    )
    if job is None or job.status != run.status:
        return None
    return run, job


def transition(
    session: Session,
    run: Run,
    job: Experiment,
    status: str,
    stage: str,
    message: str | None = None,
) -> None:
    stamp = now()
    run.status = job.status = status
    job.stage = stage
    if status == "running":
        job.started_at = job.started_at or stamp
        job.heartbeat_at = stamp
    if status in TERMINAL:
        job.finished_at = stamp
    run.error_stage = stage if status == "failed" else None
    job.error_message = run.error_message = message if status == "failed" else None
    session.add(
        ExperimentEvent(
            experiment_id=job.id,
            status=status,
            stage=stage,
            message=message,
            created_at=stamp,
        )
    )


def enqueue(
    session: Session,
    run_id: UUID,
    expected: UUID | None,
    config: dict[str, Any],
    route: dict[str, Any],
) -> Run:
    run = lock_run(session, run_id)
    if (
        run is None
        or run.training_attempt_id != expected
        or not (
            run.status in {"failed", "cancelled"}
            or (
                run.status == "queued"
                and run.training_config is None
                and expected is None
            )
        )
    ):
        session.rollback()
        raise AttemptConflict("Another training request has already changed this run.")
    key = UUID(config["attempt_id"])
    run.training_attempt_id = key
    run.training_config = config
    run.route = route
    run.leaderboard = None
    run.preprocessing = None
    job = Experiment(
        id=key,
        run_id=run_id,
        config=config,
        route=route,
        status="queued",
        stage="queued",
        created_at=now(),
    )
    session.add(job)
    transition(session, run, job, "queued", "queued")
    session.commit()
    session.refresh(run)
    return run


def claim(factory: sessionmaker[Session], run_id: UUID, config: dict[str, Any]) -> bool:
    with factory() as session:
        state = current(session, run_id, UUID(config["attempt_id"]))
        if state is None:
            return False
        run, job = state
        if (
            job.status != "queued"
            or job.config != config
            or run.training_config != config
        ):
            return False
        route = dict(run.route or {})
        legacy = route.get("stage_2") or {}
        if legacy.get("pending"):
            route.update(
                stage_2=None,
                tfm_engine_basis=legacy["basis"],
                rationale=route["rationale"].split(" This pick is provisional", 1)[0],
            )
            run.route = job.route = route
        transition(session, run, job, "running", "preprocessing")
        session.commit()
        return True


def active(session: Session, run_id: UUID, attempt_id: UUID) -> tuple[Run, Experiment]:
    state = current(session, run_id, attempt_id)
    if state is not None:
        run, job = state
        if job.status == "cancelling":
            transition(session, run, job, "cancelled", job.stage)
            session.commit()
        elif job.status == "running":
            return run, job
    raise AttemptStopped


def request_cancel(session: Session, run_id: UUID, attempt_id: UUID | None) -> Run:
    run = lock_run(session, run_id)
    if run is None:
        raise LookupError("Run was not found.")
    if run.training_attempt_id is None or (
        attempt_id is not None and run.training_attempt_id != attempt_id
    ):
        raise AttemptConflict("No matching current training attempt.")
    job = session.get(Experiment, run.training_attempt_id)
    if job is None or job.run_id != run_id or job.status != run.status:
        raise AttemptConflict("No matching current training attempt.")
    if job.status in ("cancelled", "cancelling"):
        return run
    if job.status not in ("queued", "running"):
        raise AttemptConflict("Training has already finished.")
    status = "cancelled" if job.status == "queued" else "cancelling"
    transition(session, run, job, status, job.stage)
    session.commit()
    session.refresh(run)
    return run


def history(session: Session, run_id: UUID) -> list[Experiment]:
    query = (
        select(Experiment)
        .where(Experiment.run_id == run_id)
        .options(selectinload(Experiment.events))
        .order_by(Experiment.created_at, Experiment.id)
    )
    return list(session.scalars(query))


def events(
    session: Session, run_id: UUID, after: int, limit: int
) -> list[ExperimentEvent]:
    query = (
        select(ExperimentEvent)
        .join(Experiment)
        .where(Experiment.run_id == run_id, ExperimentEvent.id > after)
        .order_by(ExperimentEvent.id)
        .limit(limit)
    )
    return list(session.scalars(query))


@contextmanager
def heartbeat(factory: sessionmaker[Session], attempt_id: UUID) -> Iterator[None]:
    stop = Event()

    def pulse() -> None:
        while not stop.wait(HEARTBEAT_SECONDS):
            try:
                with factory.begin() as session:
                    session.execute(
                        update(Experiment)
                        .where(
                            Experiment.id == attempt_id,
                            Experiment.status.in_(["running", "cancelling"]),
                        )
                        .values(heartbeat_at=now())
                    )
            except SQLAlchemyError:
                logger.exception(
                    "Could not refresh training heartbeat for %s", attempt_id
                )

    thread = Thread(target=pulse, daemon=True, name="training-heartbeat")
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=5)


def recover_stale(factory: sessionmaker[Session]) -> int:
    # Never automatically fit a second time after an interrupted call.
    cutoff = now() - STALE_AFTER
    with factory() as session:
        stale = session.execute(
            select(Experiment.run_id, Experiment.id).where(
                Experiment.status.in_(["running", "cancelling"]),
                Experiment.heartbeat_at < cutoff,
            )
        ).all()
    count = 0
    for run_id, key in stale:
        with factory.begin() as session:
            state = current(session, run_id, key)
            if state is None:
                continue
            run, job = state
            if job.status not in ("running", "cancelling") or job.heartbeat_at is None:
                continue
            stamp = job.heartbeat_at
            if stamp.tzinfo is None:
                stamp = stamp.replace(tzinfo=timezone.utc)
            if stamp >= cutoff:
                continue
            if job.status == "cancelling":
                transition(session, run, job, "cancelled", job.stage)
            else:
                transition(
                    session,
                    run,
                    job,
                    "failed",
                    job.stage,
                    "Training worker stopped responding. Retry as a new attempt.",
                )
            count += 1
    return count
