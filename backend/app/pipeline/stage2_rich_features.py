"""Bounded descriptive statistics for Stage 2; never fits a predictor."""

import numpy as np
import pandas as pd

from backend.app.pipeline.portfolio_router import FEATURE_NAMES, portfolio_features

RICH_NAMES = (
    *FEATURE_NAMES,
    "numeric_skew",
    "numeric_tail",
    "numeric_discrete",
    "constant_fraction",
    "missing_columns",
    "correlation_p90",
    "effective_rank",
    "category_cardinality",
    "category_singletons",
    "target_skew",
    "target_tail",
    "target_repeated",
    "target_entropy",
    "association_max",
    "association_p90",
    "association_spread",
    "rank_association",
    "binned_target_signal",
)


def _shape(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return 0.0, 0.0
    maximum = np.max(np.abs(values))
    values = values / maximum if maximum else values
    standard = values.std()
    skew = abs(np.mean(((values - values.mean()) / standard) ** 3)) if standard else 0.0
    q1, median, q3 = np.quantile(values, [0.25, 0.5, 0.75])
    tail = np.mean(np.abs(values - median) > 3 * max(q3 - q1, 1e-12))
    return float(min(skew, 20) / 20), float(tail)


def rich_features(X: pd.DataFrame, y: pd.Series, task: str) -> tuple[float, ...]:
    """Only the supplied training partition is inspected, up to1024x128 cells."""
    base = portfolio_features(X, y, task)
    indices = np.linspace(0, len(X) - 1, min(len(X), 1024), dtype=int)
    frame, labels = X.iloc[indices, :128], y.iloc[indices]
    if task == "classification":
        target = pd.get_dummies(labels).to_numpy(dtype=float)
        target_skew, target_tail = 0.0, 0.0
        entropy = labels.value_counts(normalize=True).to_numpy()
        target_entropy = float(
            -(entropy * np.log(entropy)).sum() / max(np.log(len(entropy)), 1)
        )
    else:
        raw = labels.to_numpy(dtype=float)
        target_skew, target_tail = _shape(raw)
        maximum = np.max(np.abs(raw))
        target = (raw / maximum if maximum else raw)[:, None]
        target_entropy = 0.0
    target -= target.mean(axis=0)
    norm_y = np.linalg.norm(target, axis=0)
    skew, tail, discrete, vectors, associations, rank_associations, bin_signals = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for col in frame.select_dtypes(include="number"):
        raw = frame[col].to_numpy(dtype=float, na_value=np.nan)
        finite = np.isfinite(raw)
        values = np.where(finite, raw, np.median(raw[finite]) if finite.any() else 0.0)
        sk, ta = _shape(values)
        skew.append(sk)
        tail.append(ta)
        discrete.append(float(pd.Series(values).nunique() <= 20))
        maximum = np.max(np.abs(values))
        values = values / maximum if maximum else values
        centered = values - values.mean()
        norm = np.linalg.norm(centered)
        vector = centered / norm if norm else centered
        if norm:
            vectors.append(vector)
        association = np.divide(
            vector @ target, norm_y, out=np.zeros_like(norm_y), where=norm_y > 0
        )
        associations.append(float(np.max(association**2)))
        ranks = pd.Series(values).rank().to_numpy()
        ranks -= ranks.mean()
        denominator = np.linalg.norm(ranks) * norm_y
        rank_cor = np.divide(
            ranks @ target,
            denominator,
            out=np.zeros_like(norm_y),
            where=denominator > 0,
        )
        rank_associations.append(float(np.max(rank_cor**2)))
        bins = np.searchsorted(
            np.unique(np.quantile(values, [0.2, 0.4, 0.6, 0.8])), values
        )
        between = sum(
            np.square(target[bins == b].mean(axis=0)).sum() * (bins == b).sum()
            for b in np.unique(bins)
        )
        # A descriptive between-bin variance ratio, with small-sample bias removed.
        total = np.square(target).sum()
        ratio = between / total if total else 0.0
        bin_signals.append(
            max(0.0, float(ratio) - (len(np.unique(bins)) - 1) / max(len(frame) - 1, 1))
        )
    correlations, effective = 0.0, 0.0
    if vectors:
        matrix = np.asarray(vectors)
        gram = matrix @ matrix.T
        if len(vectors) > 1:
            correlations = float(
                np.quantile(np.abs(gram[np.triu_indices(len(vectors), 1)]), 0.9)
            )
        # Participation ratio avoids an expensive SVD and is bounded [0,1].
        effective = float(
            np.trace(gram) ** 2 / max(np.square(gram).sum(), 1e-12) / len(vectors)
        )
    cardinality, singletons = [], []
    for col in frame.select_dtypes(exclude="number"):
        counts = frame[col].value_counts(dropna=False)
        cardinality.append(float(np.log1p(len(counts)) / np.log1p(len(frame))))
        singletons.append(float((counts == 1).sum() / len(frame)))
    mean = lambda values: float(np.mean(values)) if len(values) else 0.0
    extra = (
        mean(skew),
        mean(tail),
        mean(discrete),
        mean([frame[c].nunique(dropna=False) <= 1 for c in frame]),
        mean(frame.isna().any().to_numpy()),
        correlations,
        effective,
        mean(cardinality),
        mean(singletons),
        target_skew,
        target_tail,
        1 - labels.nunique() / len(labels),
        target_entropy,
        max(associations, default=0.0),
        float(np.quantile(associations, 0.9)) if associations else 0.0,
        float(np.std(associations)) if associations else 0.0,
        mean(rank_associations),
        mean(bin_signals),
    )
    result = tuple(float(v) for v in (*base, *extra))
    if len(result) != len(RICH_NAMES) or not np.isfinite(result).all():
        raise ValueError("Invalid Stage 2 descriptive profile.")
    return result
