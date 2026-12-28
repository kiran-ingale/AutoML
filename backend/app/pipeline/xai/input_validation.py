"""Check tabular inputs without fitting, renaming, dropping or filling features."""

import csv
import os

import numpy as np
import pandas as pd
from pandas.api import types

from .capabilities import Unsupported
from .performance import sample_limit


class AlignmentError(ValueError):
    """An input mismatch with a safe, user-facing description."""


def check_limits(opts, result, rows, width):
    outputs = len(result.class_labels or [])
    if outputs > opts.max_outputs:
        raise Unsupported(
            "Class count exceeds max_outputs. Increase the limit explicitly."
        )
    if rows > opts.max_source_rows:
        raise Unsupported("Source row limit exceeded. Check max_source_rows.")
    if result.split.test_rows > opts.max_evaluation_rows:
        raise Unsupported("Final-test row limit exceeded. Check max_evaluation_rows.")
    if width > opts.max_features:
        raise Unsupported("Feature limit exceeded. Check max_features.")
    if rows * (width + 1) > opts.max_source_cells:
        raise Unsupported("Table exceeds max_source_cells including the target.")
    # Includes the native bias column. Binary estimates are conservative.
    limit = sample_limit(opts, width, result.class_labels, result.split.test_rows)
    values = min(limit, result.split.test_rows) * (width + 1) * max(1, outputs)
    if values > opts.max_contribution_values:
        raise Unsupported(
            "Contribution budget exceeded. Reduce sample size or review max_contribution_values."
        )


def check_names(columns):
    if not len(columns) or any(
        not isinstance(c, str) or not c.strip() or "\x00" in c for c in columns
    ):
        raise AlignmentError(
            "Supply nonempty text column names without null characters."
        )
    if len(set(columns)) != len(columns):
        raise AlignmentError(
            "Duplicate column names. Supply the original training schema."
        )


def read_csv_checked(path, result, opts):
    """Check raw headers before pandas can silently rename columns or infer an index."""
    with open(path, encoding="utf-8-sig", newline="") as stream:
        if os.fstat(stream.fileno()).st_size > opts.max_csv_bytes:
            raise Unsupported(
                "CSV exceeds max_csv_bytes. Review the input size before loading."
            )
        reader = csv.reader(stream, strict=True)
        header = next(reader, [])
        check_names(header)
        if result.target_column not in header or len(header) < 2:
            raise AlignmentError(
                "CSV needs the recorded target and at least one feature."
            )
        check_limits(
            opts,
            result,
            result.split.training_rows + result.split.test_rows,
            len(header) - 1,
        )
        rows = 0
        for record in reader:
            if not record:
                continue
            rows += 1
            if rows * len(header) > opts.max_source_cells:
                raise Unsupported(
                    "CSV exceeds max_source_cells before target filtering."
                )
            if rows > opts.max_source_rows:
                raise Unsupported(
                    "CSV exceeds max_source_rows before target filtering."
                )
            if len(record) != len(header) or any("\x00" in cell for cell in record):
                raise AlignmentError(
                    "Check CSV row widths and null characters against the header."
                )
        if rows < result.split.training_rows + result.split.test_rows:
            raise AlignmentError("CSV has fewer rows than the recorded split.")
        stream.seek(0)
        frame = pd.read_csv(stream, low_memory=False, nrows=opts.max_source_rows + 1)
    if list(frame.columns) != header or len(frame) != rows:
        raise AlignmentError(
            "CSV parser results differ from the original header or row count."
        )
    return frame


def _kind(series):
    if types.is_complex_dtype(series):
        raise Unsupported(
            "Complex data requires a recorded real-valued transformation."
        )
    if types.is_bool_dtype(series):
        return "boolean"
    if types.is_numeric_dtype(series):
        if np.isinf(series.to_numpy(dtype=float, na_value=np.nan)).any():
            raise AlignmentError(
                "Infinite values remain. Check the original preprocessing."
            )
        return "numeric"
    # Explicitly accept scalar strings as categories, without inferring semantics.
    kind = types.infer_dtype(series.dropna().to_numpy(), skipna=True)
    if kind in {
        "datetime",
        "datetime64",
        "date",
        "time",
        "timedelta",
        "timedelta64",
        "period",
    }:
        raise Unsupported(
            "Date or time data requires a verified fitted transformation."
        )
    if kind not in {"string", "unicode", "integer", "boolean", "floating", "empty"}:
        raise Unsupported(
            "Use scalar tabular values. Mixed objects, nested data and embeddings are unsupported."
        )
    return kind


def check_prepared(p, result):
    train, test = p.X_train_raw, p.X_validation_raw
    check_names(train.columns)
    for y in (p.y_train, p.y_validation):
        if not isinstance(y, pd.Series):
            raise Unsupported("Only a single target series is supported.")
        if y.isna().any():
            raise AlignmentError(
                "Missing prepared targets. Reuse the recorded target filtering."
            )
        kind = _kind(y)
        if result.task_type == "regression" and kind != "numeric":
            raise AlignmentError("Regression requires numeric targets.")
        if result.class_labels and not y.isin(result.class_labels).all():
            raise AlignmentError("Unexpected class in prepared targets.")
    unseen = high = missing = constant = 0
    for column in train:
        left, right = train[column], test[column]
        first, second = _kind(left), _kind(right)
        if first != second and "empty" not in (first, second):
            raise AlignmentError(
                "Training and test feature types differ. Check the recorded schema."
            )
        missing += int(left.isna().sum() + right.isna().sum())
        if first != "numeric":
            categories = left.dropna().unique()
            high += int(len(categories) > 100)
            unseen += int((right.notna() & ~right.isin(categories)).sum())
        if left.nunique(dropna=False) <= 1:
            constant += 1
    notes = []
    if missing:
        notes.append(
            f"Raw features have {missing} missing values. Handling depends on the fitted predictor."
        )
    if high:
        notes.append(
            f"{high} categorical columns have over 100 training values. Check for identifiers or free text."
        )
    if unseen:
        notes.append(
            f"{unseen} test cells contain categories unseen in training. Check the fitted encoder's behavior."
        )
    if constant:
        notes.append(
            f"{constant} constant training columns remain. Check the original preprocessing."
        )
    if p.summary.rows_without_target:
        notes.append(
            f"Preprocessing excluded {p.summary.rows_without_target} rows without targets."
        )
    return notes
