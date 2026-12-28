"""Exploratory diagnostics. Use verified predictions on the complete final test."""

import numpy as np
import pandas as pd

from .contracts import Finding, InputCheck
from .fairness import (
    adjust_findings,
    class_rates,
    eligible_groups,
    exceeds,
    group_name,
    mae_difference,
    rate_difference,
    wilson,
)
from .leakage import (
    check_availability,
    check_pair_sums,
    check_partitions,
    check_proxies,
)
from .performance import AnalysisTimeout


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
    # Assign an exact integer ID to each distinct prefix of a row. Factoring
    # one column at a time avoids a wide many-column merge. Missing = code 0.
    total = len(source) + len(test)
    ids = np.zeros(total, dtype=np.int64)
    for col in test:
        column = pd.concat([source[col], test[col]], ignore_index=True)
        codes, _ = pd.factorize(column)
        ids, _ = pd.factorize(ids * (total + 1) + (codes + 1))
        # A unique prefix cannot become a duplicate by adding more columns.
        if ids.max() == total - 1:
            return
    left, right = ids[: len(source)], ids[len(source) :]
    matched = right[np.isin(right, left)]
    matches = len(matched)
    patterns = np.unique(matched)
    if matches:
        add(
            "leakage",
            f"Repeated feature rows across partitions using {scope}.",
            len(test),
            matches=matches,
            distinct_patterns=len(patterns),
            training_rows_checked=len(source),
        )


def leakage_checks(add, a, prepared, pred, labels, timer=None):
    train, test = prepared.X_train_raw, prepared.X_validation_raw
    target = prepared.y_train
    numeric_target = pd.api.types.is_numeric_dtype(target)
    target_text = None
    target_varies = target.nunique() > 1
    for i, column in enumerate(train):
        if timer is not None and i % 32 == 0:
            timer.check()
        s = train[column]
        distinct = s.nunique()
        if distinct <= 1:
            continue
        numeric_pair = numeric_target and pd.api.types.is_numeric_dtype(s)
        if numeric_pair:
            # A nullable input with missing values cannot be an exact copy.
            copied = not s.hasnans and s.eq(target).all()
        else:
            if target_text is None:
                target_text = target.astype(str)
            copied = s.astype(str).equals(target_text)
        if copied:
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
            and numeric_pair
            and (target[s.notna()].nunique() > 1 if s.hasnans else target_varies)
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
    metric = "error rate" if labels else "mean absolute error"
    rate_budget = opts.max_class_rate_checks
    skipped_groups = 0
    for kind, columns in [("segment", opts.segments), ("fairness", opts.protected)]:
        if not columns:
            a.limitations.append(f"No {kind} columns supplied. No assessment.")
        specs = [(c,) for c in dict.fromkeys(columns)]
        if kind == "fairness":
            specs.extend(opts.intersections)
        for spec in specs:
            column = " and ".join(spec)
            selection = eligible_groups(add, test, spec, kind == "fairness")
            if selection is None:
                continue
            keep, groups = selection
            actual, predicted = y[keep], pred[keep]
            if labels:
                loss = (predicted != actual).astype(float)
            else:
                residual = predicted - actual.astype(float)
                loss = np.abs(residual)
            overall = float(loss.mean())
            threshold = opts.gap if labels else opts.gap * overall
            if kind == "fairness":
                override = opts.fairness_rate_gap if labels else opts.fairness_mae_gap
                threshold = override or threshold
            for group, idx in groups.items():
                n = len(idx)
                rest = len(loss) - n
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
                other = np.ones(len(loss), dtype=bool)
                other[idx] = False
                other_loss = loss[other].mean()
                gap = values.mean() - other_loss
                flag = exceeds(gap if kind == "segment" else abs(gap), threshold)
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
                    stats.update(
                        error_low=low,
                        error_high=high,
                        **rate_difference(
                            int(values.sum()), n, int(loss[other].sum()), rest
                        ),
                    )
                else:
                    stats["mae_standard_error"] = values.std(ddof=1) / np.sqrt(n)
                    stats.update(mae_difference(values, loss[other]))
                    if kind == "fairness":
                        stats.update(
                            group_signed_error=residual[idx].mean(),
                            other_signed_error=residual[other].mean(),
                        )
                name = group_name(spec, group)
                add(
                    kind,
                    f"{name}, {metric} versus remaining rows, {'review' if flag else 'within threshold'}",
                    n,
                    **stats,
                )
                if kind == "fairness" and labels:
                    cost = 4 if len(labels) == 2 else 4 * len(labels)
                    if cost > rate_budget:
                        skipped_groups += 1
                        continue
                    rate_budget -= cost
                    class_rates(
                        add, opts, column, name, other, actual, predicted, labels
                    )
    if skipped_groups:
        add(
            "limitation",
            f"Class-specific checks reached the work limit. {skipped_groups} groups only received overall comparisons.",
            len(test),
        )


def diagnose(a, prepared, reference, pred, labels, *, timer=None):
    def add(kind, detail, n, **values):
        a.findings.append(Finding(kind=kind, detail=detail, rows=n, measures=values))

    def run(name, fn, *args):
        if timer is not None:
            timer.check()
        try:
            return fn(add, *args)
        except AnalysisTimeout:
            raise
        except Exception as exc:  # noqa: BLE001 - preserve other independent checks
            a.limitations.append(
                f"Diagnostics incomplete for {name} ({type(exc).__name__})."
            )
            return None

    a.input_checks = {}
    for key, name, fn in (
        ("availability", "input availability", check_availability),
        ("pair_sum", "target sums", check_pair_sums),
    ):
        a.input_checks[key] = run(name, fn, a, prepared) or InputCheck(
            status="failed", detail=f"Could not finish the check for {name}."
        )
    if labels:
        run("class performance", class_checks, prepared, pred, labels)
    run("duplicate screening", duplicate_checks, a, prepared, reference)
    run("leakage", leakage_checks, a, prepared, pred, labels, timer)
    run("partition overlap", check_partitions, a, prepared)
    if labels:
        run("class proxies", check_proxies, a, prepared)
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
    entity = a.options.entity_column
    if (
        entity
        and entity in prepared.X_validation_raw
        and prepared.X_validation_raw[entity].dropna().duplicated().any()
    ):
        a.limitations.append(
            "Repeated test entities. Rates describe rows. Independent-row intervals and significance tests were withheld."
        )
        for finding in a.findings:
            if finding.kind in {"imbalance", "fairness", "segment"}:
                for key in (
                    "p_value",
                    "gap_low",
                    "gap_high",
                    "recall_low",
                    "recall_high",
                    "error_low",
                    "error_high",
                    "rate_low",
                    "rate_high",
                    "mae_standard_error",
                ):
                    finding.measures.pop(key, None)
                finding.measures["dependent_rows"] = 1
        return
    run("multiple comparisons", lambda _: adjust_findings(a.findings))
    if a.options.segments or a.options.protected:
        a.limitations.append(
            "Groups are compared with all remaining eligible test rows. Review thresholds are descriptive. Rate gaps use 95% Newcombe intervals and two-sided Fisher tests. Mean absolute error gaps use approximate Welch intervals and tests when variance permits. Intervals are per comparison. Holm adjustment covers all available group tests together. These checks assume independent rows."
        )
