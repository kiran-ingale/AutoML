"""Offline TabPFN and TabICL comparison matching. This module never fits models."""

import logging
import math
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import pandas as pd
from pydantic import TypeAdapter, ValidationError

from backend.app.schemas.routing import FamilySignals, TFMComparison, TFMProfile
from backend.app.schemas.training import LOWER_IS_BETTER, EvaluationMetric

logger = logging.getLogger(__name__)
_records = TypeAdapter(tuple[TFMComparison, ...])
Engine = Literal["tabpfn", "tabicl"]
Device = Literal["cpu", "cuda"]
MIN_SUPPORT = 3
MIN_WEIGHTED_ADVANTAGE = 0.35


def training_profile(
    X: pd.DataFrame, y: pd.Series, task_type: Literal["classification", "regression"]
) -> TFMProfile:
    """Use the confirmed target. Upload-time label guesses may refer to a different column."""
    categorical = [
        c
        for c in X
        if not pd.api.types.is_numeric_dtype(X[c]) or pd.api.types.is_bool_dtype(X[c])
    ]
    counts = y.value_counts() if task_type == "classification" else None
    return TFMProfile(
        training_rows=len(X),
        feature_count=len(X.columns),
        categorical_fraction=len(categorical) / len(X.columns),
        high_cardinality_fraction=(
            sum(X[c].nunique() > 20 for c in categorical) / len(categorical)
            if categorical
            else 0.0
        ),
        missing_fraction=float(X.isna().to_numpy().mean()),
        class_count=len(counts) if counts is not None else None,
        class_balance=float(counts.min() / counts.max())
        if counts is not None
        else None,
    )


def _similar(a: TFMProfile, b: TFMProfile) -> bool:
    return (
        a.class_count == b.class_count
        and 0.5 <= a.training_rows / b.training_rows <= 2
        and 0.5 <= a.feature_count / b.feature_count <= 2
        and abs(a.categorical_fraction - b.categorical_fraction) <= 0.15
        and abs(a.high_cardinality_fraction - b.high_cardinality_fraction) <= 0.15
        and abs(a.missing_fraction - b.missing_fraction) <= 0.05
        and abs((a.class_balance or 0) - (b.class_balance or 0)) <= 0.15
    )


def _winner(
    metric: EvaluationMetric, pfn: float, icl: float, tolerance: float = 0
) -> Engine | None:
    if math.isclose(pfn, icl, rel_tol=1e-12, abs_tol=tolerance):
        return None
    prefer_pfn = pfn < icl if metric in LOWER_IS_BETTER else pfn > icl
    return "tabpfn" if prefer_pfn else "tabicl"


def offline_tfm_choice(
    path: Path | None,
    profile: TFMProfile,
    device: Device,
    metric: EvaluationMetric,
    *,
    signals: FamilySignals | Callable[[], FamilySignals | None] | None = None,
) -> tuple[Engine | None, tuple[str, ...], str]:
    if not path:
        return None, (), "No head-to-head evidence configured."
    try:
        records = _records.validate_json(path.read_bytes())
    except (OSError, ValidationError):
        logger.warning("Ignoring invalid or unreadable TFM comparison records")
        return None, (), "Head-to-head evidence was unreadable or invalid."
    matches = [
        r
        for r in records
        if r.validated
        and r.hardware == device
        and r.metric == metric
        and _similar(profile, r.profile)
    ]
    # Once a scenario has enriched evidence, require comparable target signals
    # rather than letting shape-only records vote in that scenario.
    signal_matching = any(
        r.validated
        and r.hardware == device
        and r.metric == metric
        and r.profile.class_count == profile.class_count
        and r.signals is not None
        for r in records
    )
    observed = None
    if signal_matching:
        observed = signals() if callable(signals) else signals
        if observed is None:
            return None, (), "Training signals were unavailable for TFM evidence."
        matches = [
            r
            for r in matches
            if r.signals is not None and _similar_signals(observed, r.signals)
        ]
    ids = tuple(sorted({r.dataset_id for r in matches}))
    if len(matches) != len(ids):
        return None, ids, "Repeated dataset IDs make the comparisons ambiguous."
    if len(ids) < MIN_SUPPORT:
        return (
            None,
            ids,
            (
                f"Only {len(ids)} of {MIN_SUPPORT} required similar datasets matched"
                f"{' on training signals' if signal_matching else ''}."
            ),
        )
    if observed is not None:
        winner, advantage = _weighted_choice(matches, observed)
        if winner is not None:
            return (
                winner,
                ids,
                (
                    f"Similarity-weighted evidence from {len(ids)} datasets favors "
                    f"{winner} on {metric} (net support {advantage:.1%})."
                ),
            )
        return (
            None,
            ids,
            (
                f"Similarity-weighted evidence from {len(ids)} datasets was inconclusive "
                f"(net support {advantage:.1%})."
            ),
        )
    votes = {
        _winner(metric, r.tabpfn_value, r.tabicl_value, r.tie_tolerance)
        for r in matches
    }
    if len(votes) == 1 and None not in votes:
        winner = votes.pop()
        return (
            winner,
            ids,
            f"All {len(ids)} similar datasets favor {winner} on {metric}.",
        )
    return None, ids, "Comparable datasets disagree or include a tie."


def _similar_signals(a: FamilySignals, b: FamilySignals) -> bool:
    return max(_signal_distances(a, b)) <= 1.0


def _signal_distances(a: FamilySignals, b: FamilySignals) -> tuple[float, float, float]:
    return (
        abs(a.numeric_nonlinear_gain - b.numeric_nonlinear_gain) / 0.10,
        abs(a.numeric_linear_signal - b.numeric_linear_signal) / 0.20,
        abs(a.categorical_signal - b.categorical_signal) / 0.15,
    )


def _weighted_choice(
    matches: list[TFMComparison],
    observed: FamilySignals,
) -> tuple[Engine | None, float]:
    """Treat near-ties as neutral weight and count each matched dataset once."""
    weights: dict[Engine | None, float] = {"tabpfn": 0.0, "tabicl": 0.0, None: 0.0}
    for record in matches:
        # Signal matching already excluded records without signals.
        assert record.signals is not None
        distance = sum(
            delta**2 for delta in _signal_distances(observed, record.signals)
        )
        vote = _winner(
            record.metric,
            record.tabpfn_value,
            record.tabicl_value,
            record.tie_tolerance,
        )
        weights[vote] += math.exp(-2 * distance)
    difference = (weights["tabicl"] - weights["tabpfn"]) / sum(weights.values())
    if abs(difference) < MIN_WEIGHTED_ADVANTAGE:
        return None, abs(difference)
    return ("tabicl" if difference > 0 else "tabpfn"), abs(difference)
