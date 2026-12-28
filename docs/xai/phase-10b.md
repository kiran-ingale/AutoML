# Phase 10B — Unfamiliar tables

Use the original prepared data when available. When recreating the split from a CSV, match the training import exactly. The XAI code never chooses a delimiter, date interpretation, protected group or target by guessing from the test rows.

## CSV import

The default reader still uses UTF-8 with optional BOM, comma separators, decimal points and pandas missing-value conventions. A column such as 0012 may be read as a number, and a region code such as NA may be interpreted as missing. If training preserved these strings, pass the same convention explicitly.

```python
from backend.app.pipeline.xai.integration import CsvFormat, Options, audit_csv

fmt = CsvFormat(
    delimiter=";",
    decimal=",",
    text_columns=["postal_code", "region"],
    keep_default_na=False,
    integer_types={"units": "int32"},
    round_trip=True,
)
folder = audit_csv(
    evaluation_path, original_csv, model=loaded_predictor,
    model_artifact=saved_model_path, source_reference=reference,
    options=Options(verification_mode="verified", individual_examples="exclude"),
    csv_format=fmt,
)
```

The example assumes the training import kept all default missing tokens as literal strings, including empty fields. Only use those choices when they match the original run. Text columns alone do not disable missing-value recognition. The optional round_trip setting selects pandas' round-trip float parser. Use it for matching exports of floating-point values. It cannot restore precision lost before export.

The reader supports comma, semicolon, tab and pipe separators. Declared integer columns must parse as whole numbers and fit the requested signed or unsigned 8, 16, 32 or 64-bit range. No conversion through a floating-point type is accepted for those columns. The successful run stores the parser settings in the private report context. Verify against an independently held training reference before relying on the result. A matching metric alone cannot establish original input identity.

## Rejection and warning rules

- Ambiguous column names include duplicates after Unicode NFC normalization and whitespace folding. Hidden direction changes, line breaks and control characters are rejected. Original model feature names remain unchanged.
- Inconsistent partition counts, retained feature names or original width stop explanation generation. Source limits include constant columns that preparation removed. The prepared-data checks occur after preparation has already used memory.
- Nonfinite infinities in numeric and object or categorical float columns and embedded null characters in text require review. The shared training preprocessor can already replace raw numeric infinities with missing values before the prepared checks.
- Reports flag previously observed features with no values in the test set. A separate descriptive warning applies when at least half of 20 or more observed test values in a numeric feature fall outside the training minimum and maximum. Check the units and collection process. This rule is a screening heuristic, with no claim of statistical significance.
- New categorical values prompt a review of the fitted encoder. The audit does not retrain or modify it. Unknown data meanings still require context from the data owner.
- An unsupported file or a failed validation preserves the original valid evaluation and records the explanation status separately.

## Measured results

All 551 backend tests passed, including 29 new robustness tests. All 147 earlier report bundles reproduced. Four exploratory bundles lacked independent training references.

All 18 combinations of XGBoost, LightGBM and CatBoost with the tables below passed source and report verification. Each drew 128 rows from the internal test partition. The six tables contributed 2,304 explained row selections across the three libraries, with repeated rows across models.

| Dataset | Source rows used | CSV convention |
|---|---:|---|
| Concrete | 1,030 | Semicolon and decimal comma |
| Bike Sharing | 8,645 | Tab |
| Bank Marketing | 45,211 | Semicolon |
| Adult Income | 32,561 | Pipe |
| Smartphone activity | 7,352 | Comma |
| Covertype | 581,012 | Comma and explicit int32 types |

The initial Covertype run failed verification for all three models because CSV inference widened the original int32 columns. Recording the original types and checking the values before conversion resolved the mismatch without weakening the fingerprint check.

## Repeat the checks

From the repository root with the project environment configured, run the tests and then the offline study. The latter requires the local [Phase 8A cache](phase-8a.md). Replace the example directory with that cache.

    .venv/Scripts/python.exe -m pytest -q backend/tests/test_xai_phase10b.py
    .venv/Scripts/python.exe -m backend.tests.test_xai_csv_matrix C:\datasets\phase8a

[The matrix](../../backend/tests/test_xai_csv_matrix.py) trains from each prepared UCI frame first. It then exports a CSV and runs the independent import path using the original split settings and saved reference. It checks 128 explanations per run, the report and original evaluation bytes, and the CSV checksum. The test uses temporary directories. Large inputs require enough memory for training and CSV reconstruction. The Covertype test explicitly increases max_evaluation_rows to 120000 for its 116203 test rows. Production defaults remain unchanged.

The study uses the [previous dataset exclusions and publisher cutoffs](phase-8b.md). It checks CSV recovery on the selected partitions. It does not assess prediction generalization to the withheld publisher or future rows.
