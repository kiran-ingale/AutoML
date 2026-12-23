"""Explicit split checks and a training-only screen for near copies of a class."""

import numpy as np
import pandas as pd


def check_partitions(add, audit, prepared):
    train, test = prepared.X_train_raw, prepared.X_validation_raw
    for kind, column in [
        ("entity", audit.options.entity_column),
        ("time", audit.options.time_column),
    ]:
        if column is None:
            audit.limitations.append(
                f"No {kind} column supplied. The {kind} split check was skipped."
            )
            continue
        if column not in train or column not in test:
            audit.limitations.append(
                f"Requested {kind} column {column} unavailable. Check the original feature schema."
            )
            continue
        left, right = train[column].dropna(), test[column].dropna()
        if not len(left) or not len(right):
            audit.limitations.append(
                f"Insufficient nonmissing values for the {kind} split check."
            )
            continue
        missing = len(train) + len(test) - len(left) - len(right)
        if kind == "entity":
            overlap = right.isin(left)
            count = int(overlap.sum())
            issue = "Repeated entities across training and test rows. Check whether predictions must cover new entities."
        else:
            # Numeric time uses the caller's ordering. Parse text only as ISO dates.
            numeric = [
                pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
                for s in (left, right)
            ]
            if not any(numeric):
                left, right = (
                    pd.to_datetime(
                        s.astype(str), format="ISO8601", errors="coerce", utc=True
                    )
                    for s in (left, right)
                )
            if numeric[0] != numeric[1] or left.isna().any() or right.isna().any():
                audit.limitations.append(
                    "Time check unavailable. Supply consistent numeric times or ISO dates."
                )
                continue
            count = int((right <= left.max()).sum())
            issue = "Some test observations occur at or before the latest training observation. Check whether forecasting requires a later test window."
        audit.limitations.append(
            f"The {kind} check compared {len(right)} test rows with {len(left)} training rows and skipped {missing} missing values. Flagged test rows {count}."
        )
        if count:
            add(
                "leakage",
                issue,
                len(right),
                flagged_rows=count,
                training_rows_checked=len(left),
                missing=missing,
            )


def proxy_score(codes, targets, classes):
    """Score out-of-fold class lookups. Unseen or sparse categories count as misses."""
    sizes = np.bincount(targets, minlength=classes)
    if sizes.min() < 5:
        return None
    # Each row is scored only from the opposite half of training.
    hits = np.zeros(classes, dtype=int)
    for offset in (0, 1):
        fit = slice(offset, None, 2)
        check = slice(1 - offset, None, 2)
        table = np.zeros((int(codes.max()) + 1, classes), dtype=int)
        np.add.at(table, (codes[fit], targets[fit]), 1)
        learned = table.argmax(axis=1)
        learned[table.sum(axis=1) < 3] = -1
        actual = targets[check]
        correct = learned[codes[check]] == actual
        hits += np.bincount(actual[correct], minlength=classes)
    return float(np.mean(hits / sizes))


def check_proxies(add, audit, prepared):
    train = prepared.X_train_raw
    targets, labels = pd.factorize(prepared.y_train)
    if (
        len(labels) < 2
        or len(train) < audit.options.minimum_group
        or np.bincount(targets).min() < 5
    ):
        audit.limitations.append(
            "Too few training examples to screen for near copies of the class label."
        )
        return
    # Bound the extra work on wide inputs. Do not use test labels to build a lookup.
    limit = audit.options.max_proxy_cells // len(train)
    if not limit:
        audit.limitations.append(
            "Proxy screening reached the work limit before the first feature."
        )
        return
    order = np.random.default_rng(prepared.summary.random_state).permutation(len(train))
    targets = targets[order]
    checked = 0
    for column in train.columns[:limit]:
        s = train[column]
        distinct = s.nunique(dropna=False)
        if distinct <= 1:
            continue
        candidates = []
        if s.hasnans:
            candidates.append(("missing-value pattern", s.isna().to_numpy(dtype=int)))
        if distinct <= 100:
            codes, _ = pd.factorize(s, use_na_sentinel=False)
            candidates.append(("category values", codes))
        for description, codes in candidates:
            checked += 1
            score = proxy_score(codes[order], targets, len(labels))
            if score is not None and score >= 0.95:
                add(
                    "leakage",
                    f"The {description} of {column} predicted training classes with {score:.1%} average recall across classes on held-out training rows. Check whether the input was recorded after the outcome.",
                    len(train),
                    balanced_accuracy=score,
                    folds=2,
                    classes=len(labels),
                )
                break
    audit.limitations.append(
        f"Screened {checked} category or missingness patterns using two training folds. Continuous values and categories above 100 distinct values were excluded from category lookup."
    )
    if limit < len(train.columns):
        audit.limitations.append(
            f"Proxy screening reached the work limit after {limit} of {len(train.columns)} features."
        )
