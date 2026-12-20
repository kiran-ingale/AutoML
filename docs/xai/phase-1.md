# Phase 1 walkthrough — Can we trust the feature names and the calculation?

Read the steps below alongside the files in [the XAI folder](../../backend/app/pipeline/xai/). Each step answers a different question. A correct sum alone cannot tell you whether the right feature received credit.

## 1. What counts as a valid result?

Open [contracts.py](../../backend/app/pipeline/xai/contracts.py). `Local` represents one row and one model score. `Output` describes a regression output or a class score. `Audit` holds the complete result. A completed explanation needs outputs, consistent feature names and distinct row IDs. An incomplete result needs a reason and empty outputs. Local examples are optional when `local=0`.

New results use schema version 2. Look for `tree_spec`, `mapping_source`, `class_labels` and `feature_map` in explanation.json. A version 1 result can still be read without those new fields. It has no evidence of the new checks.

## 2. Which prediction belongs to which row?

In [runner.py](../../backend/app/pipeline/xai/runner.py), `verify` checks integer row IDs before conversion. A fractional ID such as 86.25 would lose information if converted to 86. `aligned_values` checks pandas row order and probability column order before conversion to NumPy. Unlabeled arrays provide only positions. Their shape can be checked, but their original row identities cannot be established from the array alone.

The saved evaluation supplies the task, class order and selected model. A binary classifier must identify the same positive class that the evaluation uses. Each row needs one prediction, and its probabilities must be finite, between zero and one, and add up to one within numerical tolerance.

## 3. Is this a supported tree?

In [capabilities.py](../../backend/app/pipeline/xai/capabilities.py), `inspect_tree` reads fitted library settings. An XGBoost linear booster is rejected even if it can provide additive numbers. Direct native Booster objects, unknown objectives and unsupported probability conversions require separate prediction adapters. The implementation checks a conservative set of supported configurations. Recheck after upgrading the model libraries.

## 4. Which original feature owns each contribution?

Read [feature_mapping.py](../../backend/app/pipeline/xai/feature_mapping.py). Direct estimators keep the original column names. AutoGluon needs fitted links from each transformed column to exactly one raw column. The supported scikit-learn path uses a fitted two-step Pipeline with a OneHotEncoder or ColumnTransformer followed by a supported tree. The transformer must output named pandas columns. Use named column lists in ColumnTransformer. The test [test_derived_mapping_and_grouped_predictions](../../backend/tests/test_xai_feature_mapping.py) shows a full example.

Leave `Options.feature_map` unset to derive the mapping. Passing a dictionary requests an exact check against the fitted order and ownership. Even an empty dictionary is treated as an explicit claim.

Suppose a fitted encoder splits City into three columns. On a particular row their contributions are +0.40, -0.15 and +0.05. Add them to obtain +0.30 for City. For global importance, take the absolute value of each row's grouped contribution, then average across the explained rows. This is a summary of encoded contributions. Treating the entire group as one player in a new Shapley calculation can give different values.

## 5. Does the arithmetic work?

In [trees.py](../../backend/app/pipeline/xai/trees.py), `explain` checks the raw output before and after grouping. The allowed reconstruction error is 0.0001 plus 0.00001 times the absolute raw score. Small rounding differences are expected. The independent tests use a tighter absolute tolerance of 0.00001 on controlled examples.

In a synthetic regression example, the target is three times a signal. A second feature contains random noise. For test row 86 the model produced the following rounded amounts.

| Item | Value |
|---|---:|
| Starting score | 0.204199 |
| Signal contribution | -3.914922 |
| Noise contribution | -0.004824 |
| Reconstructed prediction | -3.715547 |

Swapping the two names leaves the sum unchanged. The fitted mapping check rejects the swap and the report still contains the original evaluation.

For binary logistic classification, convert the raw score z to a probability with 1 / (1 + exp(-z)). For multiclass softmax, all class scores enter the conversion together. A signed contribution to a raw score is different from a percentage-point probability change.

## 6. How do we check the code independently?

Open [test_xai_mathematics.py](../../backend/tests/test_xai_mathematics.py). The reference calculation uses the fitted XGBoost regression trees with a zero starting intercept. It enumerates every possible subset of known features for three, four and five features. At a known split it follows the row, including the model's missing-value branch. At an unknown split it averages child predictions using fitted cover weights. It then averages each feature's marginal change with Shapley weights. It never asks the library for contribution values to compute the reference.

For each model, 100 rows are checked. Together these give 100 × (3 + 4 + 5) = 1,200 individual feature comparisons. This experiment tests small XGBoost regressors under the fitted path assumptions. It does not establish the behavior of all models or prove real-world causation.

Run the focused checks from the repository root in PowerShell.

```powershell
$env:DATABASE_URL = 'sqlite+pysqlite:///:memory:'
$temp = Join-Path $env:TEMP ('xai-phase1-' + [guid]::NewGuid().ToString('N'))
.\.venv\Scripts\python.exe -m pytest backend/tests/test_xai_mathematics.py backend/tests/test_xai_feature_mapping.py -q --basetemp $temp
```

## 7. What remains outside Phase 1?

[report.py](../../backend/app/pipeline/xai/report.py) validates the assembled contract before writing. [verification.py](../../backend/app/pipeline/xai/verification.py) also compares output labels with the saved evaluation when reading a bundle. Full source identity and checking each displayed metric against its exact model and label belong to Phase 2. Keep the original evaluation and training evidence available.
