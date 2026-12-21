"""Reproducible, without-replacement designs for verified final-test rows."""

import numpy as np
import pandas as pd

from .capabilities import Unsupported
from .contracts import Sampling


def allocate(counts, size):
    """Reserve one row per nonempty stratum, then apportion remaining capacity."""
    quota = (counts > 0).astype(int)
    remaining = size - quota.sum()
    if remaining < 0:
        raise Unsupported(
            "Increase sample to cover every nonempty stratum or choose uniform sampling."
        )
    if remaining:
        capacity = counts - quota
        extra, remainder = np.divmod(capacity * remaining, capacity.sum())
        quota += extra
        order = np.argsort(-remainder, kind="stable")
        quota[order[: size - quota.sum()]] += 1
    return quota


def targeted_positions(strategy, rng, size, y, pred, prob, labels, threshold):
    if strategy == "error":
        if labels:
            errors = np.flatnonzero(pred != y.to_numpy())
            if not len(errors):
                raise Unsupported(
                    "No classification mistakes to explain. Choose auto sampling."
                )
            return rng.choice(errors, min(size, len(errors)), replace=False)
        distance = -np.abs(y.to_numpy(dtype=float) - pred)
    elif not labels:
        raise Unsupported("Boundary sampling requires classification probabilities.")
    elif len(labels) == 2:
        if threshold is None:
            raise Unsupported(
                "Supply the binary decision_threshold for the second class."
            )
        distance = np.abs(prob[:, 1] - threshold)
    else:
        if threshold is not None:
            raise Unsupported(
                "Multiclass boundaries use the two highest probabilities. Remove decision_threshold."
            )
        ordered = np.sort(prob, axis=1)
        distance = ordered[:, -1] - ordered[:, -2]
    # Break ties with seeded randomness, independent of the original row order.
    order = rng.permutation(len(y))
    return order[np.argsort(distance[order], kind="stable")[:size]]


def select_rows(opts, seed, X, y, pred, prob, labels):
    """Return positional indices and evidence. Inputs have already passed alignment checks."""
    rng = np.random.default_rng(seed)
    n = len(X)
    size = min(n, opts.sample)
    strategy = opts.sampling
    note = ""
    if strategy == "auto":
        strategy = "full" if n == size else ("stratified" if labels else "quantile")
    if strategy == "full" and n > size:
        raise Unsupported(
            "Full coverage exceeds sample. Increase sample or choose auto sampling."
        )
    if strategy == "stratified" and not labels:
        raise Unsupported(
            "Class sampling requires classification. Choose quantile for regression."
        )
    codes = np.zeros(n, dtype=int)
    breakdown = "all"
    bins = 1
    if strategy == "group":
        if opts.sampling_group not in X:
            raise Unsupported(
                "Approved sampling group absent from final-test features."
            )
        codes, groups = pd.factorize(X[opts.sampling_group], use_na_sentinel=False)
        if len(groups) > 30:
            raise Unsupported(
                "Choose an approved discrete column with at most 30 groups."
            )
        breakdown = "group"
        bins = len(groups)
    elif labels:
        if strategy == "quantile":
            raise Unsupported(
                "Quantile sampling requires regression. Choose stratified for classification."
            )
        codes = pd.Index(labels).get_indexer(y)
        if (codes < 0).any():
            raise Unsupported("A test class is absent from evaluation labels.")
        breakdown = "class"
        bins = len(labels)
    elif strategy == "quantile":
        if size == 1 and opts.sampling == "auto":
            strategy = "uniform"
            note = "One row cannot cover multiple target ranges. A random row was selected."
        else:
            q = min(opts.quantile_bins, size if opts.sampling == "auto" else n)
            # Identical values must stay together, including a constant test target.
            distinct = y.nunique()
            if distinct <= q:
                # Repeated targets can collapse all qcut edges into one interval.
                # Preserve each distinct outcome when it fits in the range budget.
                codes, _ = pd.factorize(y, sort=True)
            else:
                raw = pd.qcut(y, q, labels=False, duplicates="drop")
                codes, _ = pd.factorize(raw, sort=True)
            breakdown = "quantile"
            bins = int(codes.max()) + 1
            if bins < opts.quantile_bins:
                note = f"The row limit or tied target values reduced the number of target ranges to {bins}."
    counts = np.bincount(codes, minlength=bins)
    if (
        strategy == "stratified"
        and size < np.count_nonzero(counts)
        and opts.sampling == "auto"
    ):
        strategy = "uniform"
        note = "Too few rows to cover every class. Random sampling was used. Increase sample to cover all classes."

    weights = None
    targeted = strategy in ("error", "boundary")
    if targeted:
        positions = targeted_positions(
            strategy, rng, size, y, pred, prob, labels, opts.decision_threshold
        )
    elif strategy in ("full", "uniform"):
        positions = rng.choice(n, size, replace=False)
    else:
        quota = allocate(counts, size)
        positions = np.concatenate(
            [
                rng.choice(np.flatnonzero(codes == i), take, replace=False)
                for i, take in enumerate(quota)
                if take
            ]
        )
        rng.shuffle(positions)
        ids = codes[positions]
        weights = (counts[ids] / quota[ids]).tolist()
    ids = codes[positions]
    return positions, Sampling(
        strategy=strategy,
        scope="targeted" if targeted else "final_test",
        population=n,
        breakdown=breakdown,
        counts=counts.tolist(),
        selected=np.bincount(ids, minlength=bins).tolist(),
        stratum_ids=ids.tolist(),
        weights=weights,
        note=note,
    )
