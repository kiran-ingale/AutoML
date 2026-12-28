# Supported inputs and limits

The module explains fitted models using the exact raw features and partition from the recorded evaluation. It does not train or select models and does not replace the existing preprocessing implementation.

| Input or model | Current behavior |
|---|---|
| Numerical missing values | Accepted when the fitted model handles them, tested with CatBoost |
| String labels and imbalanced classes | Tested on unfamiliar classification CSV data |
| Unicode, spaces and high-cardinality features | Tested with CatBoost; model-specific naming restrictions still apply |
| Missing target rows and constant columns | Existing preprocessing filters/removes them; verified in CSV tests |
| Categorical missing values | Must use exactly the preparation used for training. CatBoost requires categorical values to be prepared explicitly |
| Unseen categories | Tested with CatBoost on the same named input schema |
| Duplicate columns, absent target, nonfinite regression target | Existing preprocessing rejects invalid datasets |
| Missing protected columns or small groups | Diagnostic limitations are recorded; attributes are never inferred |
| XGBoost, LightGBM, CatBoost | Native contribution adapters, subject to names, prediction and additivity checks |
| LightGBM whitespace names | Its internal renaming can make raw mapping unverifiable; normalize and record names during training |
| AutoGluon single LightGBM and CatBoost wrappers | Tested on the installed version |
| AutoGluon XGBoost wrapper | Named columns or verified sparse encoder order, including supported one-hot inputs |
| AutoGluon regression bags and weighted models | [Phase 9C](phase-9c.md) requires known fitted components, common ordered feature mapping and matching predictions |
| Stacked feature learners, weighted classifiers and multi-child classification bags | Unsupported |
| TabPFN and TabICL | MATLAB explanations unavailable pending real verification |
| Nested objects, images, text embeddings, multioutput targets | Outside the current tabular contract |
| Timestamps, dates, durations and complex numbers | Raw typed features require a verified transformation. Date-like strings are left as strings |
| Unfamiliar CSVs | The offline helper checks UTF-8 headers, ambiguous names, record widths and limits. Use the [original CSV conventions](phase-10b.md) for separators, decimal marks, text labels and integer widths. A valid saved evaluation remains available if preparation fails |
| Arbitrary external indices | Must conform to Module 08 integer row-index contract |

## Configurable budgets

See [Phase 3](phase-3.md) for automatic and focused sampling. CSV checks count the raw rows and features before preprocessing. The prepared-data checks also use the original source row count. The contribution budget includes the bias column.

Options rejects background/sample values above 2000 and stored local examples above 500. Default limits are 100000 final-test rows, 1000000 total raw rows, 2000 features, 20 class outputs and 2000000 contribution values. Budgets are checked on raw and transformed feature sizes before TreeSHAP. Counts are conservative for binary classifiers.

Default source limits also include 50 million cells counting the target and 512 MiB for CSV files. See [stress results](phase-9d.md).

With individual examples enabled, reports display up to three per output by default, with up to 20 configurable. See [storage preferences](phase-9e.md). Plots cover the first three outputs by default and group charts show the first 30 supported findings. CSV includes importance for all outputs. Plot titles and limitations identify truncation.

These are input and output budgets, not hard process memory or execution-time limits. A large source DataFrame is already in memory before the runner checks it. API workers should have their own memory and timeout limits, controlled by the backend owner.

The system handles unfamiliar datasets by validating contracts and surfacing explicit unsupported, unavailable or failed states. It does not guarantee explanations for every dataset or estimator.
