# Demonstration guide

## What to say first

I built a Python XAI module that explains supported tree models and combines explanations, evaluation metrics and risk diagnostics in traceable reports.

## Show the evaluation

The following results use the same held-out splits. Models have fixed settings and were not tuned on these final-test results.

| Dataset | Library | Metric | Value |
|---|---|---|---|
| breast_cancer | xgboost | accuracy | 0.94737 |
| iris | xgboost | accuracy | 0.93333 |
| diabetes | xgboost | root_mean_squared_error | 56.72277 |
| breast_cancer | lightgbm | accuracy | 0.94737 |
| iris | lightgbm | accuracy | 0.90000 |
| diabetes | lightgbm | root_mean_squared_error | 51.79993 |
| breast_cancer | catboost | accuracy | 0.94737 |
| iris | catboost | accuracy | 0.90000 |
| diabetes | catboost | root_mean_squared_error | 53.70541 |

## Show one classification prediction

### breast_cancer_xgboost

Row 24 has baseline 0.607925, total contributions -8.391861, and final output -7.783937.

Adding the baseline and all contributions reconstructs the model output within numerical tolerance.

### diabetes_xgboost

Row 22 has baseline 153.670456, total contributions -85.501911, and final output 68.168510.

Adding the baseline and all contributions reconstructs the model output within numerical tolerance.

Classification outputs use raw margins before probability conversion. Diabetes outputs use target units.

## Explain the charts

The importance chart summarizes average absolute contributions across the sample. The distribution chart shows variation across rows. The waterfall reconstructs one output from the baseline. The dependence chart compares observed feature values with contributions.

## Explain risk findings

Read class support and recall together. Group error differences are descriptive findings with configurable thresholds and minimum group sizes. Missing group data means no group fairness conclusion can be drawn. Potential leakage signals require further investigation.

## Show traceability

Show the run and attempt IDs, source evaluation checksum, sampled indices, library versions and manifest. Nine bundles passed artifact, metric, image-integrity and local reconstruction checks in this review.

## State what remains

MATLAB-backed TFM explanations, complex ensemble support and production integration remain pending. AutoGluon LightGBM and CatBoost single wrappers passed. AutoGluon XGBoost is explicitly unsupported for the tested wrapper because named internal features are unavailable.

The browser security policy blocked local file URLs. HTML image references and source values were checked, but browser rendering is still pending. Open audit.html manually to check the final visual layout.

## Questions to practise

1. What does each contribution measure?
2. How does a raw classification margin become a probability?
3. Why can high accuracy conceal a weak class?
4. What is the difference between association and causation?
5. What happens if MATLAB or a chart dependency is unavailable?