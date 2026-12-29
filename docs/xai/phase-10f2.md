# Phase 10F — Test errors and calibration

Use `Options(error_charts=True, report_level="standard")` or detailed mode. Schema 19 stores aggregate counts and means from the entire reproduced test split. This option is independent of the contribution explorer, individual examples and static Matplotlib charts. The private report can contain small groups.

- For at most 12 classes, the confusion matrix uses actual rows and predicted columns in evaluation class order. Shading uses within-row shares. The calibration plot groups the probability assigned to the predicted label into ten equal bands, including 1 in the last. Vertical values are the observed proportions correct. Empty bands are omitted. This measures predicted-class reliability and cannot establish calibration for every class.
- For regression, compare mean prediction with mean actual value within up to ten quantile groups of at least ten cases. Equal predictions stay together. The signed gap is actual minus predicted. Error cancellation can hide large individual errors. No per-person uncertainty interval is implied.
- Group values accompany each plot for Markdown and print. The verification step checks dimensions, totals and classification accuracy when present. Reproducing all chart values independently requires the model and evaluation inputs.

Run `python -m pytest backend/tests/test_xai_error_charts.py` for binary, multiclass, regression and chart failure checks.
