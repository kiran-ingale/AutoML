# Phase 10D — From data to prediction

Schema 16 adds a numbered journey to standard and detailed HTML, print and Markdown reports. Summary keeps the short overview. Read the question, missing answers and constant columns, test split, preparation, supplied routing reason, selection, test score, explanation coverage and review guidance in order.

The journey uses the saved evaluation and preparation summary. It does not infer duplicate removal, failed training attempts or reasons from scores. The number of prepared columns may differ from the model input count. A missing router reason is explicitly unavailable. An inconsistency between original rows minus missing answers and the split totals prompts review.

Run `python -m pytest backend/tests/test_xai_phase10d.py`. We also trained the existing research pipelines on UCI Concrete Strength (XGBoost), Bike Sharing (LightGBM) and Adult (CatBoost), explained 64 rows each and checked all three report formats with bundle replay. Raw Adult categories include missing values and require the training pipeline. These fixed-model checks did not exercise the router.
