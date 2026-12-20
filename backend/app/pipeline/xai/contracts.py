from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Options(Contract):
    background: int = Field(default=100, gt=0, le=2000)
    sample: int = Field(default=500, gt=0, le=2000)
    local: int = Field(default=10, ge=0, le=500)
    max_evaluation_rows: int = Field(default=100000, gt=0)
    max_source_rows: int = Field(default=1000000, gt=0)
    max_features: int = Field(default=2000, gt=0)
    max_contribution_values: int = Field(default=2000000, gt=0)
    max_outputs: int = Field(default=20, gt=0)
    plot_outputs: int = Field(default=3, ge=0, le=20)
    report_examples: int = Field(default=3, ge=0, le=20)
    individual_examples: Literal["ask", "include", "exclude"] = "ask"
    segments: list[str] = Field(default_factory=list, max_length=20)
    protected: list[str] = Field(default_factory=list, max_length=20)
    minimum_group: int = Field(default=20, ge=2)
    gap: float = Field(default=0.1, gt=0, le=1)
    # Explicit transformed column -> raw feature, in model input order.
    feature_map: dict[str, str] = {}


class Local(Contract):
    row_index: int
    baseline: FiniteFloat
    output: FiniteFloat
    contributions: dict[str, FiniteFloat]


class Output(Contract):
    label: str
    importance: dict[str, FiniteFloat]
    examples: list[Local]
    max_residual: FiniteFloat


class Finding(Contract):
    kind: Literal["imbalance", "segment", "fairness", "leakage", "limitation"]
    detail: str
    rows: int = Field(ge=0)
    measures: dict[str, FiniteFloat] = {}


class SourceReference(Contract):
    """Trusted fingerprints supplied by the training owner, never inferred."""

    run_id: UUID
    attempt_id: UUID
    data_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    model_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")


class Provenance(Contract):
    data_sha256: str | None = None
    model_artifact_sha256: str | None = None
    source_status: Literal["unverified", "artifacts_verified", "mismatch"] = (
        "unverified"
    )
    predictor_identity: Literal["unverified"] = "unverified"
    detail: str = "No trusted training fingerprints supplied."


class Audit(Contract):
    schema_version: Literal[1] = 1
    run_id: UUID
    attempt_id: UUID
    model: str
    engine: str
    method: Literal["TreeSHAP", "MATLAB", "none"]
    status: Literal["completed", "unsupported", "unavailable", "failed"] = "unavailable"
    reason: str = ""
    created_utc: str
    versions: dict[str, str]
    partition: Literal["final_test"] = "final_test"
    split_hash: str
    evaluation_sha256: str
    options: Options
    seed: int
    training_reference_indices: list[int] = []
    explained_indices: list[int] = []
    feature_map: dict[str, str] = {}
    implementation: str = ""
    scale: str = ""
    outputs: list[Output] = []
    findings: list[Finding] = []
    limitations: list[str] = []
    provenance: Provenance = Field(default_factory=Provenance)
