"""Check tabular inputs without fitting, renaming, dropping or filling features."""

import csv
import os
import unicodedata
from typing import Literal

import numpy as np
import pandas as pd
from pandas.api import types
from pydantic import Field, model_validator

from .capabilities import Unsupported
from .contracts import Contract
from .performance import sample_limit


class AlignmentError(ValueError):
    """An input mismatch with a safe, user-facing description."""


class CsvFormat(Contract):
    """Explicit training-time CSV conventions. Never guess from the test rows."""

    delimiter: Literal[",", ";", "\t", "|"] = ","
    decimal: Literal[".", ","] = "."
    text_columns: list[str] = Field(default_factory=list)
    integer_types: dict[
        str,
        Literal[
            "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"
        ],
    ] = Field(default_factory=dict)
    keep_default_na: bool = Field(default=True, strict=True)
    round_trip: bool = Field(default=False, strict=True)

    @model_validator(mode="after")
    def valid_format(self):
        if self.text_columns or self.integer_types:
            check_names([*self.text_columns, *self.integer_types])
        return self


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
    if any(
        unicodedata.category(ch) in {"Cc", "Cs", "Zl", "Zp"}
        or ch in "\u200b\ufeff\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069"
        for name in columns
        for ch in name
    ):
        raise AlignmentError(
            "Column names contain control or hidden formatting characters. Review the training schema."
        )
    # Compare display names only. Keep the original strings for model input.
    display = {" ".join(unicodedata.normalize("NFC", c).split()) for c in columns}
    if len(display) != len(columns):
        raise AlignmentError(
            "Duplicate or visually ambiguous column names. Check spacing and Unicode in the original training schema."
        )


def read_csv_checked(path, result, opts, csv_format=None):
    """Check raw headers before pandas can silently rename columns or infer an index."""
    fmt = CsvFormat.model_validate({} if csv_format is None else csv_format)
    with open(path, encoding="utf-8-sig", newline="") as stream:
        if os.fstat(stream.fileno()).st_size > opts.max_csv_bytes:
            raise Unsupported(
                "CSV exceeds max_csv_bytes. Review the input size before loading."
            )
        reader = csv.reader(stream, delimiter=fmt.delimiter, strict=True)
        header = next(reader, [])
        check_names(header)
        if result.target_column not in header or len(header) < 2:
            raise AlignmentError(
                "CSV needs the recorded target and at least one feature. Check the header and separator used at training."
            )
        if not {*fmt.text_columns, *fmt.integer_types}.issubset(header):
            raise AlignmentError("A declared column is missing from the CSV header.")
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
        frame = pd.read_csv(
            stream,
            sep=fmt.delimiter,
            decimal=fmt.decimal,
            dtype=dict.fromkeys(fmt.text_columns, str),
            keep_default_na=fmt.keep_default_na,
            float_precision="round_trip" if fmt.round_trip else None,
            low_memory=False,
            nrows=opts.max_source_rows + 1,
        )
    if list(frame.columns) != header or len(frame) != rows:
        raise AlignmentError(
            "CSV parser results differ from the original header or row count."
        )
    # pandas can silently wrap integers if a narrow dtype is supplied to its
    # CSV reader. Inspect inferred values before restoring the training width.
    for name, dtype in fmt.integer_types.items():
        col = frame[name]
        bounds = np.iinfo(dtype)
        if (
            not types.is_integer_dtype(col)
            or col.empty
            or int(col.min()) < bounds.min
            or int(col.max()) > bounds.max
        ):
            raise AlignmentError(
                "A declared integer column has missing, fractional or out-of-range values. Check the training schema."
            )
        frame[name] = col.astype(dtype)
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
    if kind == "floating" and np.isinf(series.dropna().to_numpy(dtype=float)).any():
        raise AlignmentError(
            "Infinite values remain. Check the original preprocessing."
        )
    if (
        kind in {"string", "unicode"}
        and series.dropna().astype("string").str.contains("\x00", regex=False).any()
    ):
        raise AlignmentError(
            "Null characters in text values. Check the original data export."
        )
    return kind


def check_prepared(p, result):
    train, test = p.X_train_raw, p.X_validation_raw
    summary = p.summary
    check_names(
        [*train.columns, *summary.dropped_constant_columns, result.target_column]
    )
    declared = summary.numeric_columns + summary.categorical_columns
    if (
        len(declared) != len(train.columns)
        or set(declared) != set(train.columns)
        or summary.input_feature_count
        != len(train.columns) + len(summary.dropped_constant_columns)
        or summary.training_rows != len(train)
        or summary.validation_rows != len(test)
        or summary.original_rows != len(train) + len(test) + summary.rows_without_target
    ):
        raise AlignmentError(
            "Prepared rows or features disagree with the recorded preprocessing summary."
        )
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
    empty_test = range_shift = 0
    for column in train:
        left, right = train[column], test[column]
        first, second = _kind(left), _kind(right)
        if first != second and "empty" not in (first, second):
            raise AlignmentError(
                "Training and test feature types differ. Check the recorded schema."
            )
        missing += int(left.isna().sum() + right.isna().sum())
        if right.isna().all() and left.notna().any():
            empty_test += 1
        elif first == second == "numeric" and len(test) >= 20:
            observed = right.dropna()
            if len(observed) >= 20 and left.notna().any():
                outside = (observed < left.min()) | (observed > left.max())
                range_shift += int(outside.mean() >= 0.5)
        if first != "numeric":
            categories = left.dropna().unique()
            high += int(len(categories) > 100)
            unseen += int((right.notna() & ~right.isin(categories)).sum())
        if left.nunique(dropna=False) <= 1:
            constant += 1
    notes = []
    if empty_test:
        notes.append(
            f"{empty_test} inputs have no observed test values despite having training data."
        )
    if range_shift:
        notes.append(
            f"{range_shift} numeric inputs have at least half their observed test values outside the training range (minimum 20 observed test values per input)."
        )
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
