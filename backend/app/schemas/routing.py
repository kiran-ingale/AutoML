"""Deployment-supplied measurements. These fields are never training-request inputs."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

from backend.app.schemas.training import (
    CLASSIFICATION_METRICS,
    LOWER_IS_BETTER,
    EvaluationMetric,
)


class TFMProfile(BaseModel):
    """Statistics computed only on the usable outer training partition."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    training_rows: int = Field(gt=0)
    feature_count: int = Field(gt=0)
    categorical_fraction: float = Field(ge=0, le=1)
    high_cardinality_fraction: float = Field(ge=0, le=1)
    missing_fraction: float = Field(ge=0, le=1)
    class_count: int | None = Field(ge=2)
    class_balance: float | None = Field(gt=0, le=1)


class FamilySignals(BaseModel):
    """Bounded association scores derived from the outer training rows."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    numeric_nonlinear_gain: FiniteFloat = Field(ge=0, le=1)
    numeric_linear_signal: FiniteFloat = Field(ge=0, le=1)
    categorical_signal: FiniteFloat = Field(ge=0, le=1)
    categorical_fraction: FiniteFloat = Field(ge=0, le=1)


class SelectorTargetShape(BaseModel):
    """Distribution summary computed from the routing training partition."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    upper_tail_share: FiniteFloat = Field(ge=0, le=1)
    modal_fraction: FiniteFloat = Field(gt=0, le=1)


class TFMComparison(BaseModel):
    """One reviewed, paired development result per independent dataset."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    version: Literal["tabpfn3_tabiclv2_v1"]
    dataset_id: str = Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_.-]+$")
    validated: bool
    hardware: Literal["cpu", "cuda"]
    metric: EvaluationMetric
    profile: TFMProfile
    tabpfn_value: FiniteFloat
    tabicl_value: FiniteFloat
    tie_tolerance: FiniteFloat = Field(ge=0)
    signals: FamilySignals | None = None
    target_shape: SelectorTargetShape | None = None

    @model_validator(mode="after")
    def check_pair(self) -> "TFMComparison":
        classification = self.metric in CLASSIFICATION_METRICS
        if (
            classification != (self.profile.class_count is not None)
            or classification != (self.profile.class_balance is not None)
            or (self.metric in {"f1", "roc_auc"} and self.profile.class_count != 2)
        ):
            raise ValueError("TFM profile and evaluation metric disagree.")
        for value in (self.tabpfn_value, self.tabicl_value):
            if self.metric in {"accuracy", "f1", "roc_auc"}:
                valid = 0 <= value <= 1
            elif self.metric == "r2":
                valid = value <= 1
            else:
                valid = value >= 0
            if not valid:
                raise ValueError("TFM comparison is outside its metric scale.")
        return self


class RoutingEvidence(BaseModel):
    """Paired values on the original metric scale, or end-to-end p95 seconds."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    evidence_id: str = Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_.-]+$")
    validated: bool
    objective: Literal["predictive_quality", "end_to_end_latency"]
    task_type: Literal["classification", "regression"]
    metric: EvaluationMetric
    hardware: Literal["cpu", "cuda"]
    time_limit_seconds: int = Field(ge=1, le=7200)
    test_size: float = Field(gt=0, lt=0.5)
    training_rows_min: int = Field(ge=0)
    training_rows_max: int = Field(gt=0)
    feature_count_min: int = Field(ge=0)
    feature_count_max: int = Field(gt=0)
    class_count: int | None = Field(default=None, ge=2)
    tfm_engine: Literal["tabpfn", "tabicl"]
    gbdt_value: FiniteFloat
    tfm_value: FiniteFloat

    @model_validator(mode="after")
    def validate_comparison(self) -> "RoutingEvidence":
        if (
            self.training_rows_min > self.training_rows_max
            or self.feature_count_min > self.feature_count_max
        ):
            raise ValueError("Invalid profile range.")
        classification = self.task_type == "classification"
        if classification != (
            self.metric in CLASSIFICATION_METRICS
        ) or classification != (self.class_count is not None):
            raise ValueError("Metric and class count must match the task.")
        for value in (self.gbdt_value, self.tfm_value):
            if self.objective == "end_to_end_latency":
                valid = value > 0
            elif self.metric in {"accuracy", "f1", "roc_auc"}:
                valid = 0 <= value <= 1
            elif self.metric == "r2":
                valid = value <= 1
            else:
                valid = value >= 0
            if not valid:
                raise ValueError("Value outside the measurement scale.")
        return self

    @property
    def prefer_tfm(self) -> bool:
        if self.objective == "end_to_end_latency" or self.metric in LOWER_IS_BETTER:
            return self.tfm_value < self.gbdt_value
        return self.tfm_value > self.gbdt_value


class ProfiledRoutingEvidence(RoutingEvidence):
    """One offline pair for a named development dataset group."""

    profile_version: Literal["training_signals_v1"]
    dataset_group: str = Field(
        min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_.-]+$"
    )
    objective: Literal["predictive_quality"]
    signals: FamilySignals
