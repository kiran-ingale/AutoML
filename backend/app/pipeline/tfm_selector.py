"""Inference for a prefit Stage 2 selector. Never fits a model."""

import math
from collections.abc import Callable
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

from backend.app.pipeline.tfm_evidence import Device, Engine, _similar, _similar_signals
from backend.app.schemas.routing import FamilySignals, SelectorTargetShape, TFMProfile
from backend.app.schemas.training import EvaluationMetric

MIN_GROUPS = 6
MIN_NEIGHBORS = 2
MIN_GAIN = 0.01
MAX_FEATURES = 20
SelectorVersion = Literal["cpu_rmse_ridge_v1", "cpu_rmse_ridge_v2"]


class SelectorGroup(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    dataset_id: str = Field(min_length=1, max_length=128)
    profile: TFMProfile
    signals: FamilySignals


class LearnedTFMSelector(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    version: SelectorVersion
    intercept: FiniteFloat
    coefficients: tuple[FiniteFloat, ...]
    overprediction_allowance: FiniteFloat = Field(ge=0)
    groups: tuple[SelectorGroup, ...] = Field(min_length=MIN_GROUPS)

    @model_validator(mode="after")
    def validate_groups(self) -> "LearnedTFMSelector":
        if len(self.coefficients) != (4 if self.version == "cpu_rmse_ridge_v1" else 6):
            raise ValueError("Coefficient count must match the selector version.")
        if len({g.dataset_id for g in self.groups}) != len(self.groups) or any(
            g.profile.class_count is not None or g.profile.feature_count > MAX_FEATURES
            for g in self.groups
        ):
            raise ValueError("Expected distinct narrow regression development groups.")
        return self


def target_shape(y: pd.Series) -> SelectorTargetShape:
    values = y.to_numpy(dtype=float)
    scale = float(np.abs(values).max())
    low, upper, high = np.quantile(
        values / scale if scale else values, (0.05, 0.75, 0.95)
    )
    return SelectorTargetShape(
        upper_tail_share=float((high - upper) / (high - low)) if high > low else 0.0,
        modal_fraction=float(y.value_counts().iloc[0] / len(y)),
    )


def selector_features(
    profile: TFMProfile,
    signals: FamilySignals,
    shape: SelectorTargetShape | None = None,
) -> tuple[float, ...]:
    base = (
        signals.numeric_linear_signal,
        signals.numeric_nonlinear_gain,
        signals.categorical_signal,
        math.log2(profile.feature_count),
    )
    return (*base, shape.upper_tail_share, shape.modal_fraction) if shape else base


def learned_tfm_choice(
    path: Path,
    profile: TFMProfile,
    device: Device,
    metric: EvaluationMetric,
    load_signals: Callable[[], FamilySignals | None],
    load_target_shape: Callable[[], SelectorTargetShape] | None = None,
) -> tuple[Engine | None, tuple[str, ...], str]:
    if (
        device != "cpu"
        or metric != "root_mean_squared_error"
        or profile.class_count is not None
        or profile.feature_count > MAX_FEATURES
    ):
        return None, (), "Learned TFM selector covers narrow CPU regression with RMSE."
    try:
        selector = LearnedTFMSelector.model_validate_json(path.read_bytes())
    except (OSError, ValidationError):
        return None, (), "Learned TFM selector artifact was unreadable or invalid."
    signals = load_signals()
    if signals is None:
        return None, (), "Training signals were unavailable for learned TFM selection."
    neighbors = tuple(
        sorted(
            g.dataset_id
            for g in selector.groups
            if _similar(profile, g.profile) and _similar_signals(signals, g.signals)
        )
    )
    if len(neighbors) < MIN_NEIGHBORS:
        return (
            None,
            neighbors,
            "Learned TFM selector lacks nearby development datasets.",
        )
    shape = None
    if selector.version == "cpu_rmse_ridge_v2":
        if load_target_shape is None:
            return (
                None,
                neighbors,
                "Training target shape was unavailable for learned TFM selection.",
            )
        shape = load_target_shape()
    features = selector_features(profile, signals, shape)
    gain = selector.intercept + sum(
        coef * value
        for coef, value in zip(selector.coefficients, features, strict=True)
    )
    adjusted = gain - selector.overprediction_allowance
    if not math.isfinite(adjusted):
        return None, neighbors, "Learned TFM selector produced an invalid estimate."
    reason = (
        f"Learned TabICL RMSE gain {gain:.1%}; "
        f"after the offline error allowance, {adjusted:.1%}."
    )
    if adjusted >= MIN_GAIN:
        return "tabicl", neighbors, reason
    return None, neighbors, reason
