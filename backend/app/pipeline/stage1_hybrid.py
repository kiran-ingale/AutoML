"""Stage 1 only. Score an offline regression model without loading either engine."""

import importlib.metadata
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

from backend.app.pipeline.portfolio_router import FEATURE_NAMES

Task = Literal["classification", "regression"]
Family = Literal["gbdt", "tfm"]
METRICS = {"classification": "accuracy", "regression": "root_mean_squared_error"}
MARGINS = {"classification": 0.01, "regression": math.log(1.02)}
PACKAGES = {"autogluon.tabular", "tabpfn"}
VERSION: Final = "stage1_hybrid_cpu_v1"


class RegressionHead(BaseModel):
    """Standardized ridge coefficients and source-held-out error allowances."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    sources: int = Field(ge=10)
    center: tuple[FiniteFloat, ...]
    scale: tuple[FiniteFloat, ...]
    coefficients: tuple[FiniteFloat, ...]
    intercept: FiniteFloat
    overprediction: FiniteFloat = Field(ge=0)
    underprediction: FiniteFloat = Field(ge=0)
    # log2(rows), log2(width), log2(class count + 1) in the training archive
    shape_min: tuple[FiniteFloat, FiniteFloat, FiniteFloat]
    shape_max: tuple[FiniteFloat, FiniteFloat, FiniteFloat]

    @model_validator(mode="after")
    def check_dimensions(self):
        if (
            any(
                len(x) != len(FEATURE_NAMES)
                for x in (self.center, self.scale, self.coefficients)
            )
            or min(self.scale) <= 0
            or any(a > b for a, b in zip(self.shape_min, self.shape_max, strict=True))
        ):
            raise ValueError("Invalid Stage 1 model dimensions or support.")
        return self


class HybridScope(BaseModel):
    """Contract shared by the offline evidence and the resulting model."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    feature_names: tuple[str, ...]
    package_versions: dict[str, str]
    hardware: Literal["cpu"]
    tfm_engine: Literal["tabpfn"]
    search_seconds: Literal[60]
    test_size: FiniteFloat = Field(ge=0.2, le=0.2)

    @model_validator(mode="after")
    def check_contract(self):
        if (
            self.feature_names != FEATURE_NAMES
            or set(self.package_versions) != PACKAGES
            or not all(self.package_versions.values())
        ):
            raise ValueError("Incompatible Stage 1 feature or engine contract.")
        return self


class HybridArtifact(HybridScope):
    version: Literal["stage1_hybrid_cpu_v1"]
    model_id: str = Field(min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9_.-]+$")
    models: dict[Task, RegressionHead] = Field(min_length=1)

    @model_validator(mode="after")
    def check_tasks(self):
        for task, head in self.models.items():
            if task == "classification" and head.shape_min[2] < math.log2(3):
                raise ValueError("Classification requires at least two classes.")
            if task == "regression" and (
                head.shape_min[2] != 0 or head.shape_max[2] != 0
            ):
                raise ValueError("Regression cannot have a class count.")
        return self


@dataclass(frozen=True)
class HybridDecision:
    """Positive estimates favor AutoGluon. A null recommendation retains the rules."""

    rule_path: Family
    recommendation: Family | None
    rationale: str
    model_id: str | None = None
    units: Literal["accuracy_fraction", "log_tfm_over_ag_rmse"] | None = None
    estimate: float | None = None
    lower: float | None = None
    upper: float | None = None
    margin: float | None = None


def score_family(
    artifact: HybridArtifact, task: Task, features: Sequence[float], rule_path: Family
) -> HybridDecision:
    """The bounds are empirical error allowances, not guaranteed confidence levels."""
    head = artifact.models.get(task)
    if (
        head is None
        or len(features) != len(FEATURE_NAMES)
        or not all(map(math.isfinite, features))
    ):
        return HybridDecision(
            rule_path,
            None,
            "No compatible Stage 1 training profile.",
            artifact.model_id,
        )
    shape = (features[0], features[1], features[10])
    z = tuple(
        (x - m) / s for x, m, s in zip(features, head.center, head.scale, strict=True)
    )
    if any(
        x < low or x > high
        for x, low, high in zip(shape, head.shape_min, head.shape_max, strict=True)
    ) or any(abs(x) > 4 for x in z):
        return HybridDecision(
            rule_path,
            None,
            "Training profile outside Stage 1 model support.",
            artifact.model_id,
        )
    estimate = head.intercept + sum(
        a * b for a, b in zip(z, head.coefficients, strict=True)
    )
    low, high = estimate - head.overprediction, estimate + head.underprediction
    if not all(map(math.isfinite, (estimate, low, high))) or (
        task == "classification" and abs(estimate) > 1
    ):
        return HybridDecision(
            rule_path, None, "Invalid Stage 1 estimate.", artifact.model_id
        )
    margin = MARGINS[task]
    choice: Family | None = None
    if low > margin + 1e-12:
        choice = "gbdt"
    elif high < -margin - 1e-12:
        choice = "tfm"
    if choice is not None:
        winner = "AutoGluon" if choice == "gbdt" else "TFM"
        reason = (
            f"Stage 1 selected {winner} because its predicted advantage exceeds "
            "the practical margin after accounting for offline prediction error."
        )
    else:
        reason = "The estimated gain is too uncertain to replace the accuracy rule."
    return HybridDecision(
        rule_path,
        choice,
        reason,
        artifact.model_id,
        "accuracy_fraction" if task == "classification" else "log_tfm_over_ag_rmse",
        estimate,
        low,
        high,
        margin,
    )


def choose_hybrid(
    path: Path,
    task: Task,
    rule_path: Family,
    load_features: Callable[[], Sequence[float]],
) -> HybridDecision:
    """A deployment file or unsupported profile must never force an engine trial."""
    try:
        with path.open("rb") as stream:
            data = stream.read(1_000_001)
        if len(data) > 1_000_000:
            raise ValueError("Stage 1 artifact exceeds size limit.")
        artifact = HybridArtifact.model_validate_json(data)
        if any(
            importlib.metadata.version(name) != version
            for name, version in artifact.package_versions.items()
        ):
            return HybridDecision(
                rule_path,
                None,
                "Stage 1 engine versions differ from training.",
                artifact.model_id,
            )
    except (OSError, ValueError, importlib.metadata.PackageNotFoundError):
        return HybridDecision(
            rule_path, None, "Stage 1 model unavailable or incompatible."
        )
    if task not in artifact.models:
        return HybridDecision(
            rule_path, None, "No Stage 1 model for this task.", artifact.model_id
        )
    try:
        return score_family(artifact, task, load_features(), rule_path)
    except (ValueError, TypeError, ArithmeticError, OSError):
        return HybridDecision(
            rule_path,
            None,
            "Stage 1 training summaries unavailable.",
            artifact.model_id,
        )
