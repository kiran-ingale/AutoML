"""Predict three-engine regret from a frozen offline portfolio artifact."""

import importlib.metadata
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    ValidationError,
    model_validator,
)

from backend.app.pipeline.family_profile import family_signals
from backend.app.pipeline.tfm_selector import target_shape

ENGINES = ("autogluon.tabular", "tabpfn", "tabicl")
FEATURE_NAMES = (
    "log_rows",
    "log_features",
    "categorical_fraction",
    "missing_fraction",
    "numeric_linear_signal",
    "numeric_nonlinear_gain",
    "categorical_signal",
    "upper_tail_share",
    "modal_fraction",
    "class_balance",
    "log_classes",
    "mean_numeric_association",
    "weak_numeric_fraction",
    "numeric_correlation",
)
MIN_EXPECTED_IMPROVEMENT = 0.01


def select_engine(
    estimates: Sequence[float],
    features: Sequence[float],
    eligible: Sequence[str],
    min_improvement: float = MIN_EXPECTED_IMPROVEMENT,
) -> str:
    candidates = {
        e: float(estimates[i]) for i, e in enumerate(ENGINES) if e in eligible
    }
    size_default = (
        "autogluon.tabular"
        if features[1] > math.log2(100) and "autogluon.tabular" in candidates
        else "tabpfn"
        if "tabpfn" in candidates
        else "tabicl"
    )
    best = min(candidates, key=candidates.__getitem__)
    if size_default in candidates:
        gain = candidates[size_default] - candidates[best]
        if gain <= 0 or gain < min_improvement:
            return size_default
    return best


def portfolio_features(X: pd.DataFrame, y: pd.Series, task: str) -> tuple[float, ...]:
    """Bounded training-only summaries with no candidate or proxy model fit."""
    signals = family_signals(X, y, classification=task == "classification")
    if signals is None:
        raise ValueError(
            "At least 32 training rows are required for portfolio routing."
        )
    sample = X.iloc[:1024]
    labels = y.iloc[:1024]
    if task == "classification":
        encoded = pd.get_dummies(labels).to_numpy(dtype=float)
        counts = y.value_counts()
        balance, classes = float(counts.min() / counts.max()), len(counts)
        upper_tail, modal = 0.0, float(counts.max() / len(y))
    else:
        values = labels.to_numpy(dtype=float)
        scale = np.max(np.abs(values))
        encoded = (values / scale if scale else values)[:, None]
        shape = target_shape(y)
        upper_tail, modal = shape.upper_tail_share, shape.modal_fraction
        balance, classes = 1.0, 0
    centered_y = encoded - encoded.mean(axis=0)
    y_norm = np.sqrt(np.square(centered_y).sum(axis=0))
    numeric = sample.select_dtypes(include="number").iloc[:, :128]
    associations, standardized = [], []
    for name in numeric:
        values = numeric[name].to_numpy(dtype=float, na_value=np.nan)
        finite = np.isfinite(values)
        median = float(np.median(values[finite])) if finite.any() else 0.0
        values = np.where(finite, values, median)
        scale = np.max(np.abs(values))
        values = values / scale if scale else values
        values -= values.mean()
        norm = float(np.linalg.norm(values))
        correlation = np.divide(
            values @ centered_y,
            norm * y_norm,
            out=np.zeros_like(y_norm),
            where=(norm * y_norm) > 0,
        )
        associations.append(float(np.max(np.square(correlation))))
        if norm and len(standardized) < 32:
            standardized.append(values / norm)
    corr = 0.0
    if len(standardized) > 1:
        matrix = np.asarray(standardized)
        pairs = np.abs(matrix @ matrix.T)
        corr = float(pairs[np.triu_indices(len(matrix), 1)].mean())
    return (
        math.log2(len(X)),
        math.log2(X.shape[1]),
        signals.categorical_fraction,
        float(sample.isna().to_numpy().mean()),
        signals.numeric_linear_signal,
        signals.numeric_nonlinear_gain,
        signals.categorical_signal,
        upper_tail,
        modal,
        balance,
        math.log2(classes + 1),
        float(np.mean(associations)) if associations else 0.0,
        float(np.mean(np.asarray(associations) < 0.01)) if associations else 1.0,
        corr,
    )


class PortfolioNode(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    feature: int = Field(ge=-2, lt=len(FEATURE_NAMES))
    threshold: FiniteFloat
    left: int
    right: int
    losses: tuple[FiniteFloat, FiniteFloat, FiniteFloat]


class PortfolioTree(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    nodes: tuple[PortfolioNode, ...] = Field(min_length=1, max_length=63)

    @model_validator(mode="after")
    def valid_links(self) -> "PortfolioTree":
        for index, node in enumerate(self.nodes):
            if node.feature >= 0 and not (
                index < node.left < len(self.nodes)
                and index < node.right < len(self.nodes)
            ):
                raise ValueError("Tree children must point forward to valid nodes.")
        return self


class TaskPortfolio(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    kind: Literal["size", "prior", "neighbors3", "neighbors5", "forest2", "forest3"]
    dataset_ids: tuple[str, ...] = Field(min_length=6)
    features: tuple[tuple[FiniteFloat, ...], ...]
    losses: tuple[tuple[FiniteFloat, FiniteFloat, FiniteFloat], ...]
    trees: tuple[PortfolioTree, ...] = ()
    min_improvement: FiniteFloat = Field(default=0.01, ge=0, le=1)

    @model_validator(mode="after")
    def valid_dimensions(self) -> "TaskPortfolio":
        if (
            len(self.dataset_ids) != len(set(self.dataset_ids))
            or len(self.features) != len(self.dataset_ids)
            or len(self.losses) != len(self.features)
            or any(len(row) != len(FEATURE_NAMES) for row in self.features)
            or (self.kind.startswith("forest") and not self.trees)
        ):
            raise ValueError("Portfolio dimensions or dataset groups are invalid.")
        return self


class PortfolioArtifact(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    version: Literal["joint_cpu_v1", "joint_cpu_v2"]
    model_id: str = Field(min_length=1, max_length=128)
    test_size: float = Field(gt=0, lt=0.5)
    autogluon_seconds: int = Field(ge=1)
    models: dict[Literal["classification", "regression"], TaskPortfolio]
    package_versions: dict[str, str]

    @model_validator(mode="after")
    def validate_packages(self) -> "PortfolioArtifact":
        if set(self.package_versions) != {"autogluon.tabular", "tabpfn", "tabicl"}:
            raise ValueError(
                "Portfolio must identify all three engine package versions."
            )
        return self


@dataclass(frozen=True)
class PortfolioChoice:
    engine: str
    expected_regrets: dict[str, float]
    dataset_ids: tuple[str, ...]
    model_id: str
    rationale: str


def predict_losses(model: TaskPortfolio, features: Sequence[float]) -> np.ndarray:
    train = np.asarray(model.features)
    losses = np.asarray(model.losses)
    if model.kind == "prior":
        return losses.mean(axis=0)
    if model.kind.startswith("neighbors"):
        scale = train.std(axis=0)
        scale = np.where(scale > 1e-8, scale, 1.0)
        distances = np.mean(np.square((train - np.asarray(features)) / scale), axis=1)
        k = min(int(model.kind[-1]), len(train))
        indices = np.argsort(distances, kind="stable")[:k]
        weights = 1.0 / (0.25 + distances[indices])
        return 0.75 * np.average(
            losses[indices], weights=weights, axis=0
        ) + 0.25 * losses.mean(axis=0)
    if model.kind.startswith("forest"):
        predictions = []
        for tree in model.trees:
            node = tree.nodes[0]
            while node.feature >= 0:
                node = tree.nodes[
                    node.left
                    if features[node.feature] <= node.threshold
                    else node.right
                ]
            predictions.append(node.losses)
        return np.asarray(predictions).mean(axis=0)
    raise ValueError("The size fallback does not predict losses.")


def profile_supported(model: TaskPortfolio, features: Sequence[float]) -> bool:
    """Apply the same development coverage check offline and in production."""
    train = np.asarray(model.features)
    size_matches = (np.abs(train[:, 0] - features[0]) <= 1.0) & (
        np.abs(train[:, 1] - features[1]) <= 1.0
    )
    if np.count_nonzero(size_matches) < 2:
        return False
    scale = np.where(train.std(axis=0) > 1e-8, train.std(axis=0), 1.0)
    distances = np.sqrt(
        np.mean(np.square((train - np.asarray(features)) / scale), axis=1)
    )
    return bool(np.partition(distances, 1)[1] <= 3.0)


def choose_portfolio(
    path: Path,
    features: Sequence[float],
    task: str,
    eligible: Sequence[str],
    test_size: float,
    budget: int,
    device: str,
) -> PortfolioChoice | None:
    if len(features) != len(FEATURE_NAMES) or not np.isfinite(features).all():
        return None
    try:
        artifact = PortfolioArtifact.model_validate_json(path.read_bytes())
    except (OSError, ValidationError):
        return None
    if (
        device != "cpu"
        or artifact.test_size != test_size
        or artifact.autogluon_seconds != budget
        or task not in artifact.models
    ):
        return None
    try:
        if any(
            importlib.metadata.version(package) != version
            for package, version in artifact.package_versions.items()
        ):
            return None
    except importlib.metadata.PackageNotFoundError:
        return None
    model = artifact.models[task]
    if model.kind == "size" or not profile_supported(model, features):
        return None
    estimates = predict_losses(model, features)
    if not np.isfinite(estimates).all():
        return None
    estimates = np.maximum(estimates, 0.0)
    candidates = {
        engine: max(0.0, float(estimates[i]))
        for i, engine in enumerate(ENGINES)
        if engine in eligible
    }
    if not candidates or not all(math.isfinite(value) for value in candidates.values()):
        return None
    engine = select_engine(estimates, features, eligible, model.min_improvement)
    return PortfolioChoice(
        engine,
        candidates,
        model.dataset_ids,
        artifact.model_id,
        f"Offline portfolio {artifact.model_id} selected {engine} using expected regret "
        f"and a {100 * model.min_improvement:g}% minimum improvement over the size fallback.",
    )
