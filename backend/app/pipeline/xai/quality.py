"""Bounded per-input checks. Never persist observed cell contents."""

import math
import re

import pandas as pd

from .contracts import ColumnCheck
from .input_validation import _kind

SENSITIVE = re.compile(
    r"(?:^|[^a-z0-9])(?:ssn|email|e.mail|phone|passport|aadhaar|address|dob|gender|religion|race|ethnicity|sex|password|token)(?:$|[^a-z0-9])",
    re.IGNORECASE,
)
ID = re.compile(r"(?:^|[^a-z0-9])(?:id|uuid|identifier|key)(?:$|[^a-z0-9])", re.IGNORECASE)


def inspect_column(name, left, right):
    a, b = left.dropna(), right.dropna()
    kind = _kind(left)
    if kind in {"string", "unicode"}:
        kind = "categorical"
    if kind in {"integer", "floating"}:
        kind = "numeric"
    notes = []
    unique = a.nunique()
    if SENSITIVE.search(name):
        notes.append(
            "Name suggests potentially sensitive information. Confirm permission with the data owner."
        )
    if ID.search(name) or (
        kind == "categorical" and len(a) >= 20 and unique >= len(a) * 0.95
    ):
        notes.append(
            "Possible identifier. Check whether new cases can be recognized unfairly."
        )
    if not len(a):
        notes.append("No training values available.")
    elif unique == 1 or (len(a) >= 100 and a.value_counts().max() >= 0.99 * len(a)):
        notes.append(
            "At least 99% of observed training values are the same. Check usefulness."
        )
    if right.isna().mean() - left.isna().mean() >= 0.10 - 1e-12 and len(right) >= 20:
        notes.append(
            "Missing share rose by at least ten percentage points. Review how values were collected."
        )
    unusual = unseen = None
    if kind == "numeric" and len(a) >= 20 and len(b):
        q1, q3 = a.quantile([0.25, 0.75])
        width = float(q3) - float(q1)
        low, high = float(q1) - 1.5 * width, float(q3) + 1.5 * width
        if width > 0 and math.isfinite(low) and math.isfinite(high):
            unusual = int(((b < low) | (b > high)).sum())
            if unusual:
                notes.append(
                    "Check extreme test values and units before deciding whether they are errors."
                )
    elif kind == "categorical":
        unseen = int((~b.isin(a)).sum())
        if unseen:
            notes.append(
                "New categories. Check how the fitted model handles unknown values."
            )
        if unique > 100:
            notes.append("Over 100 categories. Review free text and encoding.")
        if len(a) >= 20 and pd.to_numeric(a, errors="coerce").notna().mean() >= 0.95:
            notes.append(
                "Mostly numeric text. Confirm whether codes or measured quantities are intended."
            )
    return ColumnCheck(
        name=name,
        kind=kind,
        train_missing=len(left) - len(a),
        test_missing=len(right) - len(b),
        distinct=unique,
        unusual=unusual,
        unseen=unseen,
        notes=notes,
    )


def inspect_inputs(a, p, timer):
    train, test = p.X_train_raw, p.X_validation_raw
    limit = min(a.options.column_limit, 2_000_000 // (len(train) + len(test)))
    for name in train.columns[:limit]:
        timer.check()
        a.columns_reviewed.append(inspect_column(name, train[name], test[name]))
    if len(train.columns) > limit:
        a.limitations.append(
            f"Column review covers the first {limit} of {len(train.columns)} retained inputs due to configured column or cell limits."
        )


def describe_columns(a, r):
    yield f"Reviewed {len(a.columns_reviewed)} retained inputs. Missing counts use {r.split.training_rows} training rows and {r.split.test_rows} test rows. Distinct counts exclude missing values."
    yield "Extreme values lie beyond 1.5 times the middle-half spread outside the training quartiles. Requires 20 training observations and a positive spread. Omitted counts are unavailable or inapplicable."
    yield "Flags are screening rules. Confirm meanings and units. These checks cannot establish that the data represents future users or identify all sensitive content."
    for c in a.columns_reviewed:
        counts = f"{c.name} ({c.kind}). Missing in training {c.train_missing}, in test {c.test_missing}. Distinct in training {c.distinct}."
        if c.unusual is not None:
            counts += f" Extreme test values {c.unusual}."
        if c.unseen is not None:
            counts += f" Test cells with new categories {c.unseen}."
        yield " ".join([counts, *c.notes])
