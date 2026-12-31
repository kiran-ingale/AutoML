"""Serial SQL-backed training worker. Run with python -m backend.app.worker."""

import argparse
import asyncio
import logging
import time
from datetime import datetime, timedelta

from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from backend.app.core.config import load_tfm_environment
from backend.app.core.db import get_session_factory
from backend.app.models import Experiment, Run
from backend.app.services.experiments import now, recover_stale
from backend.app.services.training import train_run_background

logger = logging.getLogger(__name__)


def work_once(
    factory: sessionmaker[Session], *, queued_before: datetime | None = None
) -> bool:
    """Recover interrupted jobs and dispatch at most one pending attempt."""
    recover_stale(factory)
    with factory() as session:
        query = (
            select(Experiment)
            .join(Run, Run.id == Experiment.run_id)
            .where(
                Experiment.status == "queued",
                Run.status == "queued",
                Run.training_attempt_id == Experiment.id,
            )
            .order_by(Experiment.created_at, Experiment.id)
            .limit(1)
        )
        if queued_before is not None:
            query = query.where(Experiment.created_at <= queued_before)
        job = session.scalar(query)
        if job is None:
            return False
        run_id, config = job.run_id, dict(job.config)
    # The atomic claim is shared with the local runner. A competing worker
    # or a cancellation can safely win after the query above.
    train_run_background(factory, run_id=run_id, config=config)
    return True


async def recover_local_jobs(
    factory: sessionmaker[Session], stop: asyncio.Event
) -> None:
    """Pick up missed local deliveries while leaving new jobs to BackgroundTasks."""
    while not stop.is_set():
        try:
            if await asyncio.to_thread(
                work_once, factory, queued_before=now() - timedelta(seconds=30)
            ):
                continue
        except SQLAlchemyError:
            logger.exception("Local queue recovery could not access the database.")
        try:
            await asyncio.wait_for(stop.wait(), timeout=30)
        except asyncio.TimeoutError:
            continue


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--once", action="store_true", help="Check the queue once and exit."
    )
    mode.add_argument(
        "--drain", action="store_true", help="Process queued jobs until idle."
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    load_tfm_environment()
    factory = get_session_factory()
    while True:
        try:
            found = work_once(factory)
        except SQLAlchemyError:
            if args.once or args.drain:
                raise
            logger.exception("Training database unavailable. Retrying in five seconds.")
            time.sleep(5)
            continue
        if args.once or (args.drain and not found):
            return
        if not found:
            time.sleep(2)


if __name__ == "__main__":
    main()
