# Phase 9C | Explaining AutoGluon predictions

An AutoGluon predictor may select a single tree model or combine several fitted models. The audit first reproduces the recorded evaluation. It then checks the selected model, feature lineage and the predictions for each explained row. Unsupported configurations keep their saved evaluation and provide a reason without returning partial explanations.

## 1. Follow the input columns

AutoGluon can turn a single categorical input into several indicator columns. Its XGBoost wrapper can also return a sparse matrix with no column labels. The [adapter](../../backend/app/pipeline/xai/autogluon_adapter.py) reads the fitted encoder's categorical and other input lists, the fitted category order and the feature generator's ownership links. It cross-checks the encoder's ordered feature map, the matrix dimensions and the fitted booster width. The sparse matrix stays sparse, preserving the model's original treatment of absent entries.

A transformed column needs exactly one original owner. For example, multiple indicators derived from one color column all contribute to color. We sum their signed contributions per row before measuring the magnitude. Never infer ownership by splitting names at underscores. Missing lineage, conflicting names and unsupported merged or dropped category layouts can prevent an explanation.

## 2. Combine regression models

For member i, the native TreeSHAP baseline plus the signed feature contributions equals its raw prediction. For the supported regression objectives, this is already in target units. A bag gives each child equal weight. A weighted ensemble uses AutoGluon's fitted weights. In a weighted bag, the base model's weight is divided among its children.

For a feature j and a row x, the calculation is

- Ensemble baseline = sum of each baseline multiplied by its member weight.
- Ensemble contribution for j = sum of each member's signed contribution for j multiplied by its weight.
- Prediction = ensemble baseline + sum of the ensemble contributions.
- Global importance for j = sample-weighted mean of the absolute ensemble contributions across explained rows.

Suppose a feature adds 3 units in a model with 25% weight and subtracts 1 unit in another with 75% weight. Its final contribution is 0.25 × 3 + 0.75 × (−1) = 0. Taking magnitudes first would incorrectly report 1.5 units.

The audit verifies each component's native output against its wrapper and checks the combined contribution sum against the selected predictor on every explained row. It uses absolute and relative tolerances of 0.00001 for the predictor comparison. Component path baselines can differ. This is a linear combination of native path-based explanations, with no common background distribution assumed. It describes the fitted prediction, without implying causation.

## 3. Understand the boundaries

| AutoGluon configuration | Behavior |
|---|---|
| Single supported LightGBM, CatBoost or XGBoost tree model | Explain when feature lineage, output link and prediction checks pass |
| Regression bag with known children | Average signed contributions and baselines |
| Linear weighted regression ensemble | Use recorded positive weights summing to one and require the same ordered mapping across members |
| Multi-child classification bag or weighted classifier | Unsupported because the predictor combines probabilities and TreeSHAP explains raw margins |
| Stacked features, nested weighted models, conflicting mappings or unsupported components | Withhold the entire explanation |

For binary classification, the logistic function converts raw scores to probabilities. Applying it after averaging raw scores generally gives a different result from averaging the probabilities. A successful regression check cannot justify using the same calculation for classifiers.

We limit the explanation to 16 native members and keep fitted members and their transformed inputs in memory. This cap is a local engineering choice. Existing array estimates do not include the memory occupied by all model objects or preprocessing. AutoGluon's trainer and encoder internals are version dependent. Recheck after upgrades. Only load trusted model directories.

## 4. Read the saved evidence

In schema 11, an ensemble's tree_spec records the aggregation method and each component's name, weight, fitted tree specification and learner fingerprint. The combined fingerprint binds the ordered members and weights. Model directory, dataset, evaluation and ordered prediction checks remain separate. HTML, print HTML and Markdown show the member weights. Read the full-precision weights in explanation.json.

For new runs, use [capture_reference](../../backend/app/pipeline/xai/runner.py) at training time with the original model directory. Then pass that reference and directory to run_audit in verified mode as described in [Phase 2](phase-2.md). A reference created later can check consistency with a saved model but cannot independently establish its original training history.

## 5. Results on Concrete

The [original study](phase-8b-results.md) rejected the unnamed XGBoost input matrix and the two-fold LightGBM bag. We reloaded the original four AutoGluon 1.6.4 predictors and trained two additional weighted predictors on the same UCI Concrete split. For each we regenerated the evaluation and captured a reference from the saved predictor. Each run explained all 206 internal test rows in batches of up to 53, retained three local examples and reproduced its report with the reference. The evaluation bytes stayed unchanged during auditing.

| Selected configuration | Maximum absolute reconstruction error in MPa |
|---|---:|
| LightGBM | 2.13 × 10⁻¹⁴ |
| CatBoost | 7.11 × 10⁻¹⁵ |
| Sparse XGBoost | 9.93 × 10⁻⁶ |
| Two LightGBM children, 50% each | 3.50 × 10⁻⁶ |
| Weighted LightGBM 94.12% and CatBoost 5.88% | 4.79 × 10⁻⁶ |
| Weighted predictor retaining only XGBoost | 1.67 × 10⁻⁵ |

These numbers measure reconstruction, not prediction accuracy. The last value can exceed the absolute tolerance because the comparison also allows a relative tolerance. For the two genuine multi-model cases we independently combined native library outputs and compared global importance values and each of the three saved local baselines and feature vectors. All matched. The earlier schema 10 Adult report also reproduced.

## 6. Repeat the checks

Run from the repository root with the existing project environment.

```powershell
.venv/Scripts/python.exe -m pytest -q backend/tests/test_xai.py backend/tests/test_xai_phase9c.py
```

The [new tests](../../backend/tests/test_xai_phase9c.py) include a real regression bag, a categorical sparse XGBoost model, a rejected classification bag, invalid weights, altered evidence and a signed-cancellation example.

For the four original configurations, repeat the [Phase 8B adapter command](phase-8b.md) in a new output directory. That pilot uses exploratory mode. For the weighted experiments, use the prepared Concrete split from research_study.prepare, label target, regression, one CPU, no GPU and automatic weighted ensembling. The two-family fit used GBM num_boost_round 120 and CAT iterations 120. The three-family fit used 40 rounds each for GBM, CAT and XGB (n_estimators). Inspect model_best and the fitted weights each time. Another fit may select different members.
