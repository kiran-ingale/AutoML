"""Exploratory comparisons of disjoint test samples."""

import math

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, t


def exceeds(value, threshold, *, legacy=False):
    """Use a strict boundary, allowing rounding in differences of two means."""
    return value > threshold and (
        legacy or not math.isclose(value, threshold, rel_tol=1e-12)
    )


def wilson(successes, n):
    """Two-sided 95% Wilson interval for one proportion, including 0 and 1."""
    z = 1.959963984540054
    p = successes / n
    scale = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / scale
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / scale
    return max(0.0, centre - half), min(1.0, centre + half)


def rate_difference(hits, n, other_hits, rest):
    """Newcombe's unpaired score interval and two-sided Fisher exact test."""
    p, q = hits / n, other_hits / rest
    lo, hi = wilson(hits, n)
    other_lo, other_hi = wilson(other_hits, rest)
    table = [[hits, n - hits], [other_hits, rest - other_hits]]
    return {
        "events": hits,
        "other_events": other_hits,
        "gap_low": p - q - math.hypot(p - lo, other_hi - q),
        "gap_high": p - q + math.hypot(hi - p, q - other_lo),
        "p_value": float(fisher_exact(table, alternative="two-sided").pvalue),
    }


def mae_difference(values, others):
    """Welch comparison of mean absolute errors with unequal sample variances."""
    a = values.var(ddof=1) / len(values)
    b = others.var(ddof=1) / len(others)
    se = math.sqrt(a + b)
    if se == 0 or not math.isfinite(se):
        return {}
    df = 1 / (
        (a / (a + b)) ** 2 / (len(values) - 1) + (b / (a + b)) ** 2 / (len(others) - 1)
    )
    gap = values.mean() - others.mean()
    radius = t.ppf(0.975, df) * se
    return {
        "gap_low": gap - radius,
        "gap_high": gap + radius,
        "p_value": 2 * t.sf(abs(gap) / se, df),
    }


def holm_adjust(p_values):
    """Adjust a single family of tests, retaining original finding order."""
    adjusted = [0.0] * len(p_values)
    previous = 0.0
    for rank, index in enumerate(
        sorted(range(len(p_values)), key=p_values.__getitem__)
    ):
        p = p_values[index]
        if not 0 <= p <= 1:
            raise ValueError("Invalid comparison probability")
        previous = max(previous, min(1.0, (len(p_values) - rank) * p))
        adjusted[index] = previous
    return adjusted


def adjust_findings(findings):
    family = [
        f.measures
        for f in findings
        if f.kind in {"segment", "fairness"} and "p_value" in f.measures
    ]
    adjusted = holm_adjust([m["p_value"] for m in family])
    for m, p in zip(family, adjusted, strict=True):
        m.update(holm_p=p, comparisons=len(family))


def eligible_groups(add, test, columns, protected):
    """Return positional indices within a common eligible sample for one comparison."""
    label = " and ".join(columns)
    if not all(c in test for c in columns):
        add(
            "limitation",
            f"{label} unavailable. Check the approved column names.",
            len(test),
        )
        return None
    frame = test.loc[:, list(columns)]
    keep = np.ones(len(test), dtype=bool)
    if protected:
        for column in columns:
            values = frame[column]
            keep &= values.notna().to_numpy()
            if not pd.api.types.is_numeric_dtype(values):
                keep &= ~values.astype("string").str.strip().eq("").fillna(
                    False
                ).to_numpy(dtype=bool)
        missing = len(test) - int(keep.sum())
        if missing:
            add(
                "limitation",
                f"{label} has missing group information. Excluded {missing} rows from both sides of this comparison.",
                int(keep.sum()),
                missing_group_rows=missing,
            )
        if not keep.any():
            return None
        frame = frame.iloc[keep]
    if len(frame.drop_duplicates()) > 30:
        add(
            "limitation",
            f"{label} has more than 30 observed groups. Supply approved discrete groups.",
            len(frame),
        )
        return None
    keys = columns[0] if len(columns) == 1 else list(columns)
    groups = frame.groupby(keys, observed=True, dropna=False, sort=False).indices
    return keep, groups


def group_name(columns, group):
    values = (group,) if len(columns) == 1 else group
    return " and ".join(
        f"{column}={'(missing)' if pd.isna(value) else value}"
        for column, value in zip(columns, values, strict=True)
    )


def class_rates(add, opts, column, name, other, y, pred, labels):
    """Use the recorded positive class for binary output and each class for multiclass."""
    for label in labels[1:] if len(labels) == 2 else labels:
        actual = y == label
        chosen = pred == label
        for rate, eligible, event in [
            ("true positive rate", actual, chosen),
            ("false positive rate", ~actual, chosen),
            ("selection rate", np.ones(len(y), dtype=bool), chosen),
            ("precision", chosen, actual),
        ]:
            local = eligible & ~other
            comparison = eligible & other
            size, rest = int(local.sum()), int(comparison.sum())
            if min(size, rest) < opts.minimum_group:
                add(
                    "limitation",
                    f"{column} {rate} suppressed for low support for class {label}.",
                    size,
                    other_rows=rest,
                    minimum=opts.minimum_group,
                )
                continue
            hits = int(event[local].sum())
            other_hits = int(event[comparison].sum())
            low, high = wilson(hits, size)
            add(
                "fairness",
                f"{name}, {rate} for class {label} versus remaining eligible rows",
                size,
                group_rate=hits / size,
                other_rate=other_hits / rest,
                other_rows=rest,
                rate_low=low,
                rate_high=high,
                gap=hits / size - other_hits / rest,
                threshold=opts.fairness_rate_gap or opts.gap,
                **rate_difference(hits, size, other_hits, rest),
            )
