"""Bounded leakage screens using training inputs and explicit split metadata."""

from itertools import combinations

import numpy as np
import pandas as pd

from .contracts import InputCheck


def check_availability(add, audit, prepared):
    names = audit.options.unavailable_at_prediction
    if names is None:
        return InputCheck(
            status="skipped",
            detail="No information was supplied about which inputs arrive too late.",
        )
    train = prepared.X_train_raw
    present = [name for name in names if name in train]
    missing = len(names) - len(present)
    if present:
        add(
            "leakage",
            "The following training inputs were declared unavailable at prediction time: "
            + ", ".join(present)
            + ".",
            len(train),
            late_inputs=len(present),
        )
    return InputCheck(
        status="partial" if missing else "completed",
        checked=len(names),
        matches=len(present),
        detail=f"Compared {len(names)} declared late inputs with the training columns. "
        f"{len(present)} present. {missing} absent. Only supplied names were checked."
        + (" Check spelling and removed columns." if missing else ""),
    )


def _real(series):
    return series.dtype.kind in "iuf"


def _values(series):
    # Allow exact float64 conversion and addition of two safe integer operands.
    values = series.to_numpy(dtype=np.float64, na_value=np.nan)
    if not np.isfinite(values).all() or np.abs(values).max() > 2**52:
        return None
    return values


def check_pair_sums(add, audit, prepared):
    """Test all eligible pairs or skip the scan. Never accept a sampled match."""
    train, target = prepared.X_train_raw, prepared.y_train
    n = len(train)

    def skip(reason):
        return InputCheck(status="skipped", detail=reason)

    if (
        not train.index.equals(target.index)
        or not train.index.is_unique
        or not train.columns.is_unique
    ):
        return skip(
            "Training inputs and answers need unique, aligned rows and unique column names."
        )
    if n < 20 or not _real(target):
        return skip("This check needs at least 20 training rows and a numeric target.")
    numeric = [c for c in train if _real(train[c])]
    width = len(numeric)
    if width < 2 or width > 32:
        return skip(f"Found {width} numeric inputs. This check supports 2 to 32.")
    work = n * width * (width - 1) // 2
    if work > audit.options.max_pair_cells:
        return skip(
            f"Checking every numeric pair would require {work:,} row comparisons, above the configured limit."
        )
    y = _values(target)
    if y is None or y.min() == y.max():
        return skip(
            "The training target is constant, missing, nonfinite or outside the supported numeric range."
        )
    columns = {}
    excluded = 0
    for name in numeric:
        values = _values(train[name])
        if values is None:
            excluded += 1
        elif values.min() != values.max():
            columns[name] = values
    if len(columns) < 2:
        return skip(
            "Fewer than two varying numeric inputs have complete values in the supported range."
        )
    hits = []
    rounded = []

    # Keep integer comparisons exact. For decimal data allow only the
    # rounding error of the stored operands, target and float64 addition.
    def uncertainty(values, series):
        if series.dtype.kind != "f":
            return 0.0
        dtype = getattr(series.dtype, "numpy_dtype", series.dtype)
        return np.abs(values) * (np.finfo(dtype).eps / 2)

    errors = {
        name: uncertainty(values, train[name]) for name, values in columns.items()
    }
    target_error = uncertainty(y, target)
    for left, right in combinations(columns, 2):
        total = columns[left] + columns[right]
        if np.array_equal(total, y):
            hits.append((left, right))
        elif any(s.dtype.kind == "f" for s in (train[left], train[right], target)):
            mismatch = total != y
            if not np.all(
                (
                    np.abs(total - y)
                    <= errors[left]
                    + errors[right]
                    + target_error
                    + np.abs(total) * (np.finfo(float).eps / 2)
                )
                | ~mismatch
            ):
                continue
            # A one-unit discrepancy between large whole numbers is real.
            if np.any(
                mismatch
                & (columns[left] == np.trunc(columns[left]))
                & (columns[right] == np.trunc(columns[right]))
                & (y == np.trunc(y))
            ):
                continue
            rounded.append((left, right))
    checked = len(columns) * (len(columns) - 1) // 2
    if hits:
        examples = ", ".join(f"{a} + {b}" for a, b in hits[:3])
        add(
            "leakage",
            f"Two inputs add up to the target on all {n:,} training rows. "
            f"Matching pairs ({len(hits)} total, up to three shown): {examples}.",
            n,
            exact_sum_pairs=len(hits),
            pairs_checked=checked,
        )
    if rounded:
        examples = ", ".join(f"{a} + {b}" for a, b in rounded[:3])
        add(
            "leakage",
            f"Two inputs add up to the target within numeric rounding on all {n:,} training rows. Check the original decimal values. Examples include {examples}.",
            n,
            rounded_sum_pairs=len(rounded),
            pairs_checked=checked,
        )
    return InputCheck(
        status="partial" if excluded else "completed",
        checked=checked,
        matches=len(hits) + len(rounded),
        detail=f"Checked {checked} pairs of varying numeric inputs on {n:,} training rows. "
        f"Exact sums found: {len(hits)}. Additional matches within rounding: {len(rounded)}."
        + (
            f" Omitted {excluded} inputs with missing, nonfinite or out-of-range values."
            if excluded
            else ""
        ),
    )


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
