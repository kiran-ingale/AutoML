import numpy as np
import pandas as pd

from .contracts import Finding


def diagnose(a, prepared, reference, pred, labels):
    train, test = prepared.X_train_raw, prepared.X_validation_raw
    y = prepared.y_validation
    opts = a.options

    def add(kind, detail, n, **values):
        a.findings.append(Finding(kind=kind, detail=detail, rows=n, measures=values))

    duplicates = pd.util.hash_pandas_object(test, index=False).isin(
        pd.util.hash_pandas_object(reference, index=False)
    )
    if duplicates.any():
        add(
            "leakage",
            "Exact feature matches against training reference; repeats can be legitimate.",
            len(test),
            matches=int(duplicates.sum()),
        )
    for column in train:
        s = train[column]
        if s.nunique() > 1 and s.astype(str).equals(prepared.y_train.astype(str)):
            add(
                "leakage",
                f"{column} matches training target; inspect availability at prediction time.",
                len(train),
            )
        elif (
            pd.api.types.is_numeric_dtype(s)
            and pd.api.types.is_numeric_dtype(prepared.y_train)
            and s.count() >= opts.minimum_group
        ):
            corr = s.corr(prepared.y_train)
            if abs(corr) >= 0.98:
                add(
                    "leakage",
                    f"{column} has high training target correlation; investigate.",
                    s.count(),
                    correlation=corr,
                )
    if labels is not None:
        counts = prepared.y_train.value_counts()
        add(
            "imbalance",
            "Training class distribution",
            len(train),
            largest_to_smallest=counts.max() / counts.min(),
        )
        for label in labels:
            mask = y.eq(label)
            stats = {"training_count": counts.get(label, 0)}
            if mask.any() and pred is not None:
                stats["recall"] = np.mean(pred[mask] == label)
            add("imbalance", f"Class {label} on final test", mask.sum(), **stats)
    if pred is None:
        a.limitations.append(
            "No verified row predictions; group performance unavailable."
        )
        return
    if labels is not None:
        loss = (pred != y.to_numpy()).astype(float)
        metric = "error rate"
    else:
        loss = np.abs(pred - y.to_numpy(dtype=float))
        metric = "MAE"
    for kind, columns in [("segment", opts.segments), ("fairness", opts.protected)]:
        if not columns:
            a.limitations.append(f"No {kind} columns supplied; no assessment.")
        for column in columns:
            if column not in test or test[column].nunique(dropna=False) > 30:
                add(
                    "limitation",
                    f"{column} absent or more than 30 groups; supply approved discrete groups.",
                    len(test),
                )
                continue
            for group, idx in test.groupby(
                column, observed=True, dropna=False
            ).indices.items():
                if len(idx) < opts.minimum_group:
                    add(
                        "limitation",
                        f"{column} group suppressed for low support.",
                        len(idx),
                    )
                    continue
                gap = loss[idx].mean() - loss.mean()
                threshold = opts.gap if labels is not None else opts.gap * loss.mean()
                flag = gap > threshold if kind == "segment" else abs(gap) > threshold
                add(
                    kind,
                    f"{column}={group}, {metric}, {'review' if flag else 'within threshold'}",
                    len(idx),
                    group_loss=loss[idx].mean(),
                    overall_loss=loss.mean(),
                    gap=gap,
                    threshold=threshold,
                )
