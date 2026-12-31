from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict

ExperimentStatus = Literal[
    "queued", "running", "cancelling", "cancelled", "failed", "succeeded"
]


class ExperimentEventRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    experiment_id: UUID
    status: ExperimentStatus
    stage: str
    message: str | None
    created_at: datetime


class ExperimentRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    run_id: UUID
    status: ExperimentStatus
    stage: str
    config: dict[str, Any]
    route: dict[str, Any]
    error_message: str | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    heartbeat_at: datetime | None
    events: list[ExperimentEventRead]
