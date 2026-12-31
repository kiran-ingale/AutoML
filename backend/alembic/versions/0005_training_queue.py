"""Durable training attempts and stage history."""

from collections.abc import Sequence
from uuid import UUID

import sqlalchemy as sa
from alembic import op

revision: str = "0005_training_queue"
down_revision: str = "0004_training_state"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

OLD = "'queued', 'running', 'succeeded', 'failed'"
NEW = OLD + ", 'cancelling', 'cancelled'"


def upgrade() -> None:
    with op.batch_alter_table("runs") as batch:
        batch.add_column(sa.Column("training_attempt_id", sa.Uuid()))
        batch.drop_constraint(op.f("ck_runs_status_valid"), type_="check")
        batch.create_check_constraint(
            op.f("ck_runs_status_valid"), f"status IN ({NEW})"
        )

    attempts = op.create_table(
        "experiments",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column(
            "run_id",
            sa.Uuid(),
            sa.ForeignKey("runs.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("config", sa.JSON(), nullable=False),
        sa.Column("route", sa.JSON(), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("stage", sa.String(64), nullable=False),
        sa.Column("error_message", sa.String()),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column("started_at", sa.DateTime(timezone=True)),
        sa.Column("heartbeat_at", sa.DateTime(timezone=True)),
        sa.Column("finished_at", sa.DateTime(timezone=True)),
        sa.CheckConstraint(
            f"status IN ({NEW})", name=op.f("ck_experiments_status_valid")
        ),
    )
    op.create_index("ix_experiments_run_id", "experiments", ["run_id"])
    op.create_index("ix_experiments_queue", "experiments", ["status", "created_at"])
    events = op.create_table(
        "experiment_events",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column(
            "experiment_id",
            sa.Uuid(),
            sa.ForeignKey("experiments.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("stage", sa.String(64), nullable=False),
        sa.Column("message", sa.String()),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
    )
    op.create_index(
        "ix_experiment_events_experiment_id", "experiment_events", ["experiment_id"]
    )
    # Legacy uploads without a training request are never jobs. Only the latest
    # snapshot is known, so do not invent earlier transitions or timestamps.
    db = op.get_bind()
    runs = sa.table(
        "runs",
        sa.column("id", sa.Uuid()),
        sa.column("training_attempt_id", sa.Uuid()),
        sa.column("status", sa.String()),
        sa.column("route", sa.JSON()),
        sa.column("training_config", sa.JSON()),
        sa.column("error_stage", sa.String()),
        sa.column("error_message", sa.String()),
    )
    for row in db.execute(sa.select(runs)).mappings():
        config = row["training_config"]
        if not isinstance(config, dict) or not config.get("attempt_id"):
            continue
        key = UUID(str(config["attempt_id"]))
        stage = row["error_stage"] or "legacy"
        db.execute(
            runs.update().where(runs.c.id == row["id"]).values(training_attempt_id=key)
        )
        db.execute(
            attempts.insert().values(
                id=key,
                run_id=row["id"],
                config=config,
                route=row["route"] or {},
                status=row["status"],
                stage=stage,
                error_message=row["error_message"],
                heartbeat_at=sa.func.now() if row["status"] == "running" else None,
            )
        )
        db.execute(
            events.insert().values(
                experiment_id=key,
                status=row["status"],
                stage=stage,
                message="Imported the current attempt from the previous schema.",
            )
        )


def downgrade() -> None:
    db = op.get_bind()
    runs = sa.table(
        "runs",
        sa.column("status"),
        sa.column("error_stage"),
        sa.column("error_message"),
    )
    db.execute(
        runs.update()
        .where(runs.c.status.in_(["cancelling", "cancelled"]))
        .values(
            status="failed",
            error_stage="cancellation",
            error_message="Training was cancelled.",
        )
    )
    op.drop_table("experiment_events")
    op.drop_table("experiments")
    with op.batch_alter_table("runs") as batch:
        batch.drop_column("training_attempt_id")
        batch.drop_constraint(op.f("ck_runs_status_valid"), type_="check")
        batch.create_check_constraint(
            op.f("ck_runs_status_valid"), f"status IN ({OLD})"
        )
