"""Check the upgrade, including real 0004 runs and existing artifacts."""

from uuid import uuid4

import sqlalchemy as sa
from alembic import command
from alembic.config import Config

from backend.app.core.config import get_settings
from backend.app.models import Experiment, ExperimentEvent, Run


def check_upgrade(connection):
    cfg = Config()
    cfg.set_main_option("script_location", "backend/alembic")
    cfg.attributes["connection"] = connection
    command.upgrade(cfg, "0004_training_state")
    existing = sa.table(
        "runs",
        sa.column("id", sa.Uuid()),
        sa.column("status", sa.String()),
        sa.column("training_config", sa.JSON()),
        sa.column("route", sa.JSON()),
    )
    uploaded, trained, queued, attempt, pending = [uuid4() for _ in range(5)]
    connection.execute(existing.insert().values(id=uploaded))
    for key, state, token in [
        (trained, "succeeded", attempt),
        (queued, "queued", pending),
    ]:
        connection.execute(
            existing.insert().values(
                id=key,
                status=state,
                training_config={"attempt_id": str(token), "engine": "tabpfn"},
                route={"engine": "tabpfn"},
            )
        )
    artifacts = sa.table(
        "artifacts",
        sa.column("id", sa.Uuid()),
        sa.column("run_id", sa.Uuid()),
        sa.column("type", sa.String()),
        sa.column("storage_path", sa.String()),
    )
    connection.execute(
        artifacts.insert().values(
            id=uuid4(), run_id=trained, type="model", storage_path="original/model"
        )
    )
    command.upgrade(cfg, "head")
    assert connection.scalar(sa.select(sa.func.count()).select_from(Experiment)) == 2
    assert (
        connection.scalar(sa.select(sa.func.count()).select_from(ExperimentEvent)) == 2
    )
    assert (
        connection.scalar(sa.select(Run.training_attempt_id).where(Run.id == uploaded))
        is None
    )
    assert (
        connection.scalar(sa.select(Run.training_attempt_id).where(Run.id == trained))
        == attempt
    )
    assert (
        connection.scalar(sa.select(Experiment.status).where(Experiment.id == pending))
        == "queued"
    )
    assert connection.scalar(sa.select(artifacts.c.storage_path)) == "original/model"
    connection.execute(
        sa.update(Run).where(Run.id == queued).values(status="cancelled")
    )
    command.downgrade(cfg, "0004_training_state")
    assert (
        connection.scalar(sa.select(existing.c.status).where(existing.c.id == queued))
        == "failed"
    )
    assert connection.scalar(sa.select(artifacts.c.storage_path)) == "original/model"
    assert not sa.inspect(connection).has_table("experiments")


def test_upgrade_from_training_state(tmp_path, monkeypatch):
    url = "sqlite:///" + (tmp_path / "upgrade.db").as_posix()
    monkeypatch.setattr(get_settings(), "database_url", url)
    engine = sa.create_engine(url)
    try:
        with engine.begin() as connection:
            check_upgrade(connection)
    finally:
        engine.dispose()
