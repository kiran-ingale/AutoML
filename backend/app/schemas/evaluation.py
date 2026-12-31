"""Public results contract and the on-disk format of evaluation.json."""

from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

from backend.app.schemas.training import EvaluationMetric

MetricName = EvaluationMetric | Literal["precision", "recall"]
ClassLabel = str | bool | int | FiniteFloat


class Metric(BaseModel):
    value: FiniteFloat | None
    direction: Literal["higher", "lower"]
    unit: Literal["fraction", "target_units", "nats", "dimensionless"]


class ModelScores(BaseModel):
    model: str
    metrics: dict[MetricName, Metric]
    warnings: list[str] = Field(default_factory=list)


class LeaderboardEntry(ModelScores):
    rank: int | None = Field(default=None, ge=1)
    selected: bool


class EvaluationSplit(BaseModel):
    partition: Literal["final_test"] = "final_test"
    method: Literal["random", "stratified"]
    random_state: int
    test_size: float = Field(gt=0, lt=1)
    training_rows: int = Field(gt=0)
    test_rows: int = Field(gt=0)
    row_indices_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")


class EvaluationResult(BaseModel):
    task_type: Literal["classification", "regression"]
    target_column: str
    split: EvaluationSplit
    primary_metric: EvaluationMetric
    selected_model: str
    class_labels: list[ClassLabel] | None = None
    positive_class: ClassLabel | None = None
    averaging: Literal["binary", "macro"] | None = None
    leaderboard: list[LeaderboardEntry] = Field(min_length=1)
    baseline: ModelScores

    @model_validator(mode="after")
    def check_comparison(self) -> "EvaluationResult":
        selected = [entry.model for entry in self.leaderboard if entry.selected]
        if selected != [self.selected_model]:
            raise ValueError("The leaderboard must identify the selected model once.")
        if len({entry.model for entry in self.leaderboard}) != len(self.leaderboard):
            raise ValueError("Duplicate model in evaluation.")
        if self.primary_metric not in self.baseline.metrics or any(
            entry.metrics.keys() != self.baseline.metrics.keys()
            for entry in self.leaderboard
        ):
            raise ValueError("Models and baseline must report the same metrics.")
        return self


class EvaluationArtifact(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    run_id: UUID
    attempt_id: UUID
    engine: str
    result: EvaluationResult


class EvaluationRead(BaseModel):
    run_id: UUID
    attempt_id: UUID | None = None
    status: Literal["pending", "completed", "failed", "cancelled", "unavailable"]
    detail: str | None = None
    evaluation: EvaluationArtifact | None = None
