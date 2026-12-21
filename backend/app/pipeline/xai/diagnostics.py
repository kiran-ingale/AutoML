"""Exploratory diagnostics. Use verified predictions on the complete final test."""

import numpy as np
import pandas as pd

from .contracts import Finding


def wilson(successes, n):
    """Two-sided 95% Wilson interval for one proportion, including 0 and 1."""
    z = 1.959963984540054
    p = successes / n
    scale = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / scale
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / scale
    return max(0.0, centre - half), min(1.0, centre + half)


def class_checks(add, prepared, pred, labels):
    counts = prepared.y_train.value_counts().reindex(labels, fill_value=0)
    total = len(prepared.y_train)
    y = prepared.y_validation.to_numpy()
    ratio = {"largest_to_smallest": counts.max() / counts.min()} if counts.min() else {}
    add("imbalance", "Training class distribution", total, **ratio)
    for label in labels:
        mask = y == label
        support = int(mask.sum())
        count = counts[label]
        role = "equal share"
        if counts.min() != counts.max():
            role = (
                "least common"
                if count == counts.min()
                else "most common"
                if count == counts.max()
                else "intermediate"
            )
        stats = {"training_count": count, "training_share": count / total}
        if pred is not None:
            predicted = pred == label
            tp = int((predicted & mask).sum())
            positives = int(predicted.sum())
            stats.update(correct=tp, missed=support - tp, predicted=positives)
            if support:
                low, high = wilson(tp, support)
                stats.update(recall=tp / support, recall_low=low, recall_high=high)
            if positives:
                stats["precision"] = tp / positives
            if positives + support:
                stats["f1"] = 2 * tp / (positives + support)
        add(
            "imbalance",
            f"Class {label} on final test ({role} in training)",
            support,
            **stats,
        )


def duplicate_checks(add, a, prepared, reference):
    train, test = prepared.X_train_raw, prepared.X_validation_raw
    # Full row comparison is bounded. Keep the original sampled reference for wide data.
    full = train.size + test.size <= 2_000_000
    source = train if full else reference
    scope = "all training rows" if full else "the sampled training reference"
    a.limitations.append(
        f"Duplicate screening compared raw feature values against {scope}. Identical inputs can be legitimate. Matching missing values count as equal."
    )
    # Joining to distinct training patterns counts each matching test row once.
    # Limit the working set for wide tables, including when every row repeats.
    unique = source.drop_duplicates().reset_index(drop=True)
    row_key = "__xai_pattern_id"
    while row_key in test:
        row_key += "_"
    unique[row_key] = unique.index
    batch = max(1, 2_000_000 // test.shape[1])
    matches = 0
    patterns = set()
    for start in range(0, len(test), batch):
        match = test.iloc[start : start + batch].merge(
            unique, on=list(test), how="inner", validate="many_to_one"
        )
        matches += len(match)
        patterns.update(match[row_key])
    if matches:
        add(
            "leakage",
            f"Repeated feature rows across partitions using {scope}.",
            len(test),
            matches=matches,
            distinct_patterns=len(patterns),
            training_rows_checked=len(source),
        )


def leakage_checks(add, a, prepared, pred, labels):
    train, test = prepared.X_train_raw, prepared.X_validation_raw
    target = prepared.y_train
    for column in train:
        s = train[column]
        distinct = s.nunique()
        if distinct <= 1:
            continue
        if s.astype(str).equals(target.astype(str)):
            add(
                "leakage",
                f"{column} matches the training target. Check when it becomes available.",
                len(train),
            )
            continue
        if s.count() < a.options.minimum_group:
            continue
        if labels and distinct <= 30 and not s.isna().any():
            groups = target.groupby(s, observed=True)
            if groups.size().min() >= 5 and groups.nunique().max() == 1:
                add(
                    "leakage",
                    f"Each repeated value of {column} identifies a single training class. Check for an encoded target.",
                    len(train),
                    categories=distinct,
                )
                continue
        if (
            (not labels or len(labels) == 2)
            and pd.api.types.is_numeric_dtype(s)
            and pd.api.types.is_numeric_dtype(target)
        ):
            corr = s.corr(target)
            if abs(corr) >= 0.98:
                add(
                    "leakage",
                    f"{column} closely tracks the training target. Check feature timing.",
                    s.count(),
                    correlation=corr,
                )
    if pred is not None and len(test) >= a.options.minimum_group:
        y = prepared.y_validation.to_numpy()
        if labels:
            accuracy = float(np.mean(pred == y))
            if accuracy >= 0.99 and accuracy > np.mean(y == target.mode().iloc[0]):
                add(
                    "leakage",
                    "Unusually high test accuracy. Review feature timing and split independence.",
                    len(test),
                    accuracy=accuracy,
                )
        elif np.array_equal(y, pred):
            add(
                "leakage",
                "Every test prediction equals its target. Check the split and feature construction.",
                len(test),
            )
    declared = set(
        prepared.summary.numeric_columns + prepared.summary.categorical_columns
    )
    if declared != set(train.columns) or set(
        prepared.summary.dropped_constant_columns
    ).intersection(train.columns):
        add(
            "leakage",
            "Prepared columns differ from the recorded preprocessing summary. Review feature selection.",
            len(train),
        )
    a.limitations.append(
        "These checks cannot establish when a feature became available or whether earlier feature selection used test data."
    )


def group_checks(add, a, test, y, pred, labels):
    opts = a.options
    loss = (pred != y).astype(float) if labels else np.abs(pred - y.astype(float))
    metric = "error rate" if labels else "mean absolute error"
    overall = float(loss.mean())
    for kind, columns in [("segment", opts.segments), ("fairness", opts.protected)]:
        if not columns:
            a.limitations.append(f"No {kind} columns supplied. No assessment.")
        for column in dict.fromkeys(columns):
            if column not in test or test[column].nunique(dropna=False) > 30:
                add(
                    "limitation",
                    f"{column} absent or more than 30 groups. Supply approved discrete groups.",
                    len(test),
                )
                continue
            for group, idx in test.groupby(
                column, observed=True, dropna=False
            ).indices.items():
                n = len(idx)
                rest = len(test) - n
                if n < opts.minimum_group or rest < opts.minimum_group:
                    add(
                        "limitation",
                        f"{column} {kind} comparison suppressed for low support in the group or remaining rows.",
                        n,
                        other_rows=rest,
                        minimum=opts.minimum_group,
                    )
                    continue
                values = loss[idx]
                other = np.ones(len(test), dtype=bool)
                other[idx] = False
                other_loss = loss[other].mean()
                gap = values.mean() - other_loss
                threshold = opts.gap if labels else opts.gap * overall
                flag = gap > threshold if kind == "segment" else abs(gap) > threshold
                stats = {
                    "group_loss": values.mean(),
                    "overall_loss": overall,
                    "other_loss": other_loss,
                    "other_rows": rest,
                    "gap": gap,
                    "threshold": threshold,
                }
                if labels:
                    low, high = wilson(values.sum(), n)
                    stats.update(error_low=low, error_high=high)
                else:
                    stats["mae_standard_error"] = values.std(ddof=1) / np.sqrt(n)
                display = "(missing)" if pd.isna(group) else str(group)
                name = f"{column}={display}"
                add(
                    kind,
                    f"{name}, {metric} versus remaining rows, {'review' if flag else 'within threshold'}",
                    n,
                    **stats,
                )
                if kind == "fairness" and labels and len(labels) == 2:
                    # Do not report rates based on a tiny denominator.
                    positive = labels[1]
                    for rate, mask in [
                        ("true positive rate", y == positive),
                        ("false positive rate", y != positive),
                    ]:
                        local = mask.copy()
                        local[other] = False
                        comparison = mask & other
                        size = int(local.sum())
                        if min(size, comparison.sum()) < opts.minimum_group:
                            add(
                                "limitation",
                                f"{column} {rate} suppressed for low support.",
                                size,
                                minimum=opts.minimum_group,
                            )
                            continue
                        hits = int((pred[local] == positive).sum())
                        low, high = wilson(hits, size)
                        baseline = np.mean(pred[comparison] == positive)
                        add(
                            kind,
                            f"{name}, {rate} for class {positive} versus remaining eligible rows",
                            size,
                            group_rate=hits / size,
                            other_rate=baseline,
                            other_rows=comparison.sum(),
                            rate_low=low,
                            rate_high=high,
                            gap=hits / size - baseline,
                            threshold=opts.gap,
                        )


def diagnose(a, prepared, reference, pred, labels):
    def add(kind, detail, n, **values):
        a.findings.append(Finding(kind=kind, detail=detail, rows=n, measures=values))

    def run(name, fn, *args):
        try:
            fn(add, *args)
        except Exception as exc:  # noqa: BLE001 - preserve other independent checks
            a.limitations.append(
                f"Diagnostics incomplete for {name} ({type(exc).__name__})."
            )

    if labels:
        run("class performance", class_checks, prepared, pred, labels)
    run("duplicate screening", duplicate_checks, a, prepared, reference)
    run("leakage", leakage_checks, a, prepared, pred, labels)
    if pred is None:
        a.limitations.append(
            "No verified row predictions. Group performance unavailable."
        )
        return
    run(
        "group performance",
        group_checks,
        a,
        prepared.X_validation_raw,
        prepared.y_validation.to_numpy(),
        pred,
        labels,
    )
    if a.options.segments or a.options.protected:
        a.limitations.append(
            "Groups are compared with all remaining eligible test rows. Review thresholds are descriptive. Multiple comparisons can generate chance flags. Rate intervals use the 95% Wilson method. Regression reports the standard error of the group mean absolute error. Both assume independent rows."
        )
