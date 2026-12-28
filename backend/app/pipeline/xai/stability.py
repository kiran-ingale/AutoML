"""Sensitivity of fixed-model importance to resampling the explained rows."""

import numpy as np
from scipy.stats import rankdata

from .contracts import (
    FeatureStability,
    RankEvidence,
    RankingStability,
    Stability,
    ranking_scope,
)


def top_membership(values, k):
    """Split the remaining places equally among features tied at the cutoff."""
    cutoff = np.partition(values, -k, axis=-1)[..., -k, None]
    above = values > cutoff
    tied = values == cutoff
    remaining = k - above.sum(axis=-1, keepdims=True)
    return above + tied * (remaining / tied.sum(axis=-1, keepdims=True))


def compare_ranks(reference, draws, k, *, positive_only=False):
    """Compare each row to the reference, leaving undefined correlations missing."""
    joined = np.vstack([reference, draws])
    ranks = rankdata(joined, method="average", axis=1)
    centered = ranks - ranks.mean(axis=1, keepdims=True)
    lengths = np.linalg.norm(centered, axis=1)
    valid = (lengths[0] > 0) & (lengths[1:] > 0)
    rho = np.full(len(draws), np.nan)
    overlap = np.full(len(draws), np.nan)
    membership = top_membership(joined, k)
    if positive_only:
        membership[joined <= 0] = 0
        membership[1:][~valid] = 0
    if valid.any():
        numerator = (centered[1:][valid] * centered[0]).sum(axis=1)
        rho[valid] = np.clip(numerator / (lengths[1:][valid] * lengths[0]), -1, 1)
        common = np.minimum(membership[1:][valid], membership[0])
        overlap[valid] = np.clip(common.sum(axis=1) / k, 0, 1)
    return rho, overlap, membership[1:]


def bootstrap_weights(design, seed, repeats):
    """Resample within the actual sampling strata, preserving each stratum's mass."""
    rng = np.random.default_rng(seed)
    n = sum(design.selected)
    weights = np.empty((repeats, n), dtype=float)
    if design.weights is None:
        groups = [(np.arange(n), 1.0)]
    else:
        ids = np.asarray(design.stratum_ids)
        groups = [
            (np.flatnonzero(ids == i), design.counts[i] / design.population)
            for i, count in enumerate(design.selected)
            if count
        ]
    for positions, share in groups:
        size = len(positions)
        # Counts avoid allocating a repeats x rows x features tensor.
        counts = rng.multinomial(size, np.full(size, 1 / size), size=repeats)
        weights[:, positions] = counts * (share / size)
    return weights


def rank_evidence(output, reference, draws, k):
    """Compare the observed leader with its strongest rival in each paired draw."""
    places, leader = ranking_scope(output.importance, k)
    scores = np.vstack([reference, draws])
    peak = scores.max(axis=1, keepdims=True)
    scores[scores <= peak * 1e-12] = 0
    # Differences at floating-point rounding precision must not break first-place ties.
    scores = np.where(np.isclose(scores, peak, rtol=1e-12, atol=0), peak, scores)
    rho, overlap, membership = compare_ranks(
        scores[0], scores[1:], max(1, places), positive_only=True
    )
    valid = np.isfinite(rho)
    lower, upper = (
        np.quantile(overlap[valid], [0.05, 0.95]) if valid.any() else (None, None)
    )
    first = tied = lo = hi = None
    if leader is not None:
        pos = list(output.importance).index(leader)
        margin = scores[1:, pos] - np.delete(scores[1:], pos, axis=1).max(axis=1)
        first = int((margin > 0).sum())
        tied = int(((margin == 0) & (peak[1:, 0] > 0)).sum())
        lo, hi = np.quantile(margin, [0.05, 0.95])
    evidence = RankEvidence(
        places=places,
        filled_places=round(float(membership.sum())),
        overlap_p05=lower,
        overlap_p95=upper,
        leader=leader,
        outright_first=first,
        tied_first=tied,
        margin_p05=lo,
        margin_p95=hi,
    )
    return rho, overlap, membership, evidence


def effective_rows(design):
    """Kish weight concentration diagnostic, not an independent sample count."""
    if design.weights is None:
        return float(sum(design.selected))
    weights = np.asarray(design.weights, dtype=float)
    return float(weights.sum() ** 2 / (weights @ weights))


def summarize(output, grouped, weights, k, *, legacy=False):
    names = list(output.importance)

    reference = np.array([output.importance[name] for name in names])
    # Bound the temporary absolute-value matrix for wide models.
    draws = np.empty((len(weights), len(names)))
    for start in range(0, len(names), 64):
        block = names[start : start + 64]
        values = np.column_stack([grouped[name] for name in block])
        np.abs(values, out=values)
        draws[:, start : start + len(block)] = weights @ values
    if not np.isfinite(draws).all():
        raise ValueError("Non-finite bootstrap result")
    if legacy:
        rho, overlap, membership = compare_ranks(reference, draws, k)
        evidence = None
    else:
        rho, overlap, membership, evidence = rank_evidence(output, reference, draws, k)
    valid = np.isfinite(rho)
    lower, upper = np.quantile(draws, [0.05, 0.95], axis=0)
    frequency = membership.mean(axis=0)
    return RankingStability(
        label=output.label,
        evidence=evidence,
        features={
            name: FeatureStability(
                p05=lower[i], p95=upper[i], top_k_frequency=frequency[i]
            )
            for i, name in enumerate(names)
        },
        defined_correlations=int(valid.sum()),
        mean_spearman=float(rho[valid].mean()) if valid.any() else None,
        mean_overlap=float(overlap[valid].mean()) if valid.any() else None,
    )


def assess(audit, contributions, test=None):
    """No retraining, repeated model calls or dependence on saved local examples."""
    opts, design = audit.options, audit.sampling
    n = len(audit.explained_indices)
    width = len(audit.outputs[0].importance)
    repeats = opts.stability_repeats

    def skip(reason):
        return Stability(status="skipped", seed=audit.seed, reason=reason)

    if not repeats:
        return skip("Resampling was turned off for this run.")
    if design.scope == "targeted":
        return skip(
            "Selected mistakes or close decisions cannot represent general ranking stability."
        )
    if n < 10:
        return skip(
            "Fewer than 10 rows were explained. Review more rows before comparing rankings."
        )
    if width < 2:
        return skip("Only one feature is available. There is no ranking to compare.")
    if design.weights is not None and 1 in design.selected:
        return skip(
            "At least one sampled group has just one row. More examples are needed to check variation within that group."
        )
    if audit.schema_version >= 15:
        if opts.time_column:
            return skip(
                "A time column was requested. Resampling individual rows can break time patterns. Review stability across separate time windows."
            )
        if opts.entity_column:
            if test is None or opts.entity_column not in test:
                return skip(
                    "The requested entity column is unavailable. Independent observations could not be checked."
                )
            ids = test[opts.entity_column]
            if (
                ids.isna().any()
                or not ids.is_unique
                or ids.astype("string").str.strip().eq("").any()
            ):
                return skip(
                    "Repeated or missing entity IDs can make row-level resampling misleading. Review independent entities together."
                )
        if effective_rows(design) < 10 - 1e-10:
            return skip(
                "Unequal sampling weights leave fewer than 10 effective rows. Increase the representative sample."
            )
    if n * width * len(audit.outputs) * repeats > opts.max_stability_values:
        return skip(
            "The resampling work limit was reached. Reduce stability_repeats or review max_stability_values."
        )
    k = min(opts.stability_top_k, width // 2)
    weights = bootstrap_weights(design, audit.seed, repeats)
    return Stability(
        status="completed",
        seed=audit.seed,
        method="stratified_bootstrap" if design.weights is not None else "bootstrap",
        repeats=repeats,
        top_k=k,
        rankings=[
            summarize(output, grouped, weights, k, legacy=audit.schema_version < 15)
            for output, grouped in zip(audit.outputs, contributions, strict=True)
        ],
    )


def check_stability(audit, contributions, test=None):
    """An optional diagnostic must never invalidate verified TreeSHAP outputs."""
    try:
        result = assess(audit, contributions, test)
        result.check_against(audit)
        return result
    except Exception as exc:  # noqa: BLE001 - isolate optional statistics and omit private inputs
        return Stability(
            status="failed",
            seed=audit.seed,
            reason=f"Stability could not be calculated ({type(exc).__name__}). The original explanations are available.",
        )
