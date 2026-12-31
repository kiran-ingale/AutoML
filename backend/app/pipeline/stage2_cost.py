"""Read-only inference for an offline cost-sensitive Stage 2 selector."""

import importlib.metadata
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    ValidationError,
    model_validator,
)

from backend.app.pipeline.portfolio_router import FEATURE_NAMES
from backend.app.pipeline.stage2_rich_features import RICH_NAMES
from backend.app.pipeline.stage2_uncertainty import adapter_signature


class Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class Node(Frozen):
    feature: int
    threshold: FiniteFloat
    left: int
    right: int
    costs: tuple[FiniteFloat, FiniteFloat]


class CostTask(Frozen):
    enabled: bool
    feature_set: Literal["base", "rich"]
    kind: Literal["size", "prior", "ridge10", "ridge100", "forest2", "forest3"]
    center: tuple[FiniteFloat, ...]
    scale: tuple[FiniteFloat, ...]
    coefficients: tuple[tuple[FiniteFloat, ...], ...]
    trees: tuple[tuple[Node, ...], ...]
    dataset_ids: tuple[str, ...] = Field(min_length=8)
    profiles: tuple[tuple[FiniteFloat, ...], ...]
    switch_penalty: FiniteFloat = Field(ge=1, le=3)
    margin: FiniteFloat = Field(ge=0, le=0.1)

    @model_validator(mode="after")
    def dimensions(self):
        width = len(RICH_NAMES if self.feature_set == "rich" else FEATURE_NAMES)
        if (
            len(self.center) != width
            or len(self.scale) != width
            or any(s <= 0 for s in self.scale)
            or len(self.coefficients) != 2
            or any(len(c) != width + 1 for c in self.coefficients)
            or len(self.profiles) != len(self.dataset_ids)
            or len(set(self.dataset_ids)) != len(self.dataset_ids)
            or any(len(p) != width for p in self.profiles)
        ):
            raise ValueError("Invalid cost selector dimensions or group IDs.")
        for tree in self.trees:
            if not tree or len(tree) > 31:
                raise ValueError("Invalid tree size.")
            for i, node in enumerate(tree):
                if node.feature != -2 and not (
                    0 <= node.feature < width
                    and i < node.left < len(tree)
                    and i < node.right < len(tree)
                ):
                    raise ValueError("Invalid tree feature or non-forward child.")
        if self.kind.startswith("forest") != bool(self.trees):
            raise ValueError("Forest nodes do not match model kind.")
        return self


class CostArtifact(Frozen):
    version: Literal["cpu_stage2_cost_v1"]
    model_id: str = Field(min_length=1, max_length=128)
    adapter_signature: str = Field(pattern=r"^[a-f0-9]{64}$")
    test_size: FiniteFloat = Field(gt=0, lt=0.5)
    feature_names: tuple[str, ...]
    models: dict[Literal["classification", "regression"], CostTask]

    @model_validator(mode="after")
    def feature_schema(self):
        if self.feature_names != RICH_NAMES:
            raise ValueError("Unrecognized descriptive feature schema.")
        return self


def evaluate_cost(model: CostTask, rich_profile):
    """Shadow evaluation; enabled status is enforced separately by cost_choice."""
    width = len(model.center)
    query = np.asarray(rich_profile[:width], dtype=float)
    if query.shape != (width,) or not np.isfinite(query).all() or model.kind == "size":
        return None, (), "Use size fallback."
    profiles = np.asarray(model.profiles)
    # Matching requirements are fixed offline, with no target/test lookup.
    mask = (np.abs(profiles[:, 0] - query[0]) <= 2) & (
        np.abs(profiles[:, 1] - query[1]) <= 2
    )
    distances = np.sqrt(
        np.mean(((profiles - query) / np.asarray(model.scale)) ** 2, axis=1)
    )
    matches = np.flatnonzero(mask & (distances <= 3))
    if len(matches) < 2:
        return None, (), "Insufficient independent profile coverage; use size."
    nearest = sorted(matches, key=lambda i: distances[i])[:5]
    if model.trees:
        predictions = []
        for tree in model.trees:
            index = 0
            while tree[index].feature != -2:
                node = tree[index]
                index = (
                    node.left if query[node.feature] <= node.threshold else node.right
                )
            predictions.append(tree[index].costs)
        costs = np.mean(predictions, axis=0)
    else:
        costs = (
            np.asarray(model.coefficients)
            @ np.r_[1.0, (query - model.center) / model.scale]
        )
    costs = np.maximum(costs, 0.0)
    engine = (
        "tabicl"
        if costs[0] - model.switch_penalty * costs[1] > model.margin
        else "tabpfn"
    )
    return (
        engine,
        tuple(model.dataset_ids[i] for i in nearest),
        (
            f"Offline expected regrets PFN={costs[0]:.5g}, ICL={costs[1]:.5g}; "
            f"switch penalty {model.switch_penalty:g}, margin {model.margin:g}; selected {engine}."
        ),
    )


def cost_choice(
    path: Path, features, task: str, device: str, metric: str, test_size: float
):
    fallback = (
        None,
        (),
        "No approved compatible cost-sensitive Stage 2 decision; use size.",
    )
    if device != "cpu" or metric != (
        "accuracy" if task == "classification" else "root_mean_squared_error"
    ):
        return fallback
    try:
        artifact = CostArtifact.model_validate_json(path.read_bytes())
        model = artifact.models.get(task)
        if (
            artifact.adapter_signature != adapter_signature()
            or artifact.test_size != test_size
            or model is None
            or not model.enabled
        ):
            return fallback
        engine, groups, message = evaluate_cost(model, features)
        return engine, groups, f"{artifact.model_id}: {message}"
    except (OSError, ValidationError, importlib.metadata.PackageNotFoundError):
        return fallback
