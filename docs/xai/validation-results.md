# XAI validation comparison

Fixed 40-tree models. Different libraries have different defaults; these are compatibility experiments, not a ranking of algorithms.

| Dataset | Engine | Metric | Value | Maximum persisted residual |
|---|---|---|---|---|
| breast_cancer | xgboost | accuracy | 0.94737 | 1.69e-06 |
| iris | xgboost | accuracy | 0.93333 | 6.63e-07 |
| diabetes | xgboost | root_mean_squared_error | 56.72277 | 8.24e-05 |
| breast_cancer | lightgbm | accuracy | 0.94737 | 2.22e-15 |
| iris | lightgbm | accuracy | 0.90000 | 3.55e-15 |
| diabetes | lightgbm | root_mean_squared_error | 51.79993 | 1.78e-13 |
| breast_cancer | catboost | accuracy | 0.94737 | 3.55e-15 |
| iris | catboost | accuracy | 0.90000 | 2.22e-15 |
| diabetes | catboost | root_mean_squared_error | 53.70541 | 5.68e-14 |