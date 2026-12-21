# Real dataset validation

For the current experiments see [Phase 4](phase-4.md) and the [updated results](phase-4-results.md). The default offline run now includes Wine and two controlled simulations alongside the original three datasets. Supplying the optional trusted data directory adds Titanic and California Housing. The notes below describe the original benchmark and its historical measurements.

Run from the repository root with the existing project virtual environment.

    .\.venv\Scripts\python.exe -m backend.app.pipeline.xai.validation --output xai-validation

Each invocation creates a unique subdirectory, preventing earlier results from being overwritten. Use an output directory outside the repository if results should stay out of Git. No internet download is required by the dataset loaders.

## Files to read

- validation.py loads the bundled Breast Cancer Wisconsin, Iris and Diabetes datasets, fits fixed XGBoost, LightGBM and CatBoost models on training data and scores final-test data through the existing evaluation code.
- visualizations.py produces static PNG files from validated contributions.
- runner.py accepts plots=True for optional chart generation.
- report.py links images in Markdown and HTML and records recursive checksums.
- test_xai_validation.py checks a real Iris run, plot integrity, report image references and source checksums.

## Outputs

summary.json and results.md summarize the three tasks. Each dataset has evaluation.json, validation_checks.json and an xai report bundle. The bundle has explanation.json, feature_importance.csv, audit.md, audit.html, manifest.json and a plots directory.

Global importance uses all explained rows. The validation workflow stores local contributions for all final-test rows to support distribution and dependence charts. Each output gets an importance plot, a distribution plot with deterministic vertical jitter, up to three waterfall plots and a dependence plot for its most important feature. Distribution plots are simple beeswarm-style scatter plots, without density packing or feature-value coloring. Dependence shows an observed association between feature values and contributions, not an intervention.

Waterfalls retain all features. Red increases the raw output and blue decreases it. The dashed line is the baseline. The solid line is the reconstructed output. Binary contributions are on a raw margin scale and multiclass outputs have separate margins. Regression contributions use target units.

Classification gets a training class-distribution chart. Diabetes gets a group MAE comparison using its recorded sex column with minimum group size 20. Values retain their source encoding. These are descriptive group diagnostics without causal or clinical conclusions. Breast Cancer and Iris have no protected groups supplied. Adult Income is not included in this workflow.

## Numerical checks and measurements

Native and persisted contributions must reconstruct the raw model output within numerical tolerance. The explanation adapter also verifies that raw-score conversion matches predictor outputs. This is a reconstruction check. It does not establish causal fidelity.

The separate validation check uses three seeds to select half of the final-test rows, capped at 500, while keeping the model fixed. Spearman correlations compare feature importance rankings. Top-feature overlap compares up to five features and at most half of the original features. Iris uses two leading features. Constant rankings yield missing correlations and overlaps. The audit's bootstrap is a separate calculation.

Runtime includes prediction verification, diagnostics, explanations, reporting and plots. It excludes training. Check runtime is measured separately. All timing is specific to the computer and package versions.

## Limitations and reproducibility

These small bundled datasets demonstrate behavior and are insufficient for production validation. Medical datasets here are educational benchmarks. The Diabetes loader supplies already scaled features. Dataset sources and semantics are documented at https://scikit-learn.org/stable/datasets/toy_dataset.html .

Training and split seeds are fixed at 42. Model versions, ordered split hashes, dataset hashes, run IDs and evaluation checksums are persisted. Identical seeds need not reproduce byte-identical artifacts across software versions. Do not tune using final-test outcomes.

MATLAB remains unavailable until verified on the other laptop. Frontend and backend API work are outside this change. A report with incomplete chart generation retains its evaluation and records the chart failure in limitations.

## Test command

    $env:DATABASE_URL = 'sqlite+pysqlite:///:memory:'
    .\.venv\Scripts\python.exe -m pytest backend/tests --basetemp "$env:TEMP\xai-validation-tests" -q

Pytest clears the specified basetemp directory. Use a fresh dedicated directory with no personal files.


## Expanded compatibility review

The earlier comparison covered nine combinations of the three datasets and three libraries. Benchmark columns replace spaces with underscores before model fitting. The dataset profile records original_feature_names. This avoids LightGBM's internal whitespace renaming and keeps all three benchmark inputs identical. Earlier results are in validation-results.md.

verification.py verifies report manifest checksums, original evaluation checksum, run/attempt/model identity and the presence of original evaluation values in both report formats. It does not prove that a supplied model is the original model. Corrupted report files cause verification to fail.

AutoGluon 1.6.4 tests passed for single LightGBM and CatBoost wrappers on synthetic classification data. Its XGBoost wrapper currently yields an array without verifiable named columns and is explicitly unsupported. Multi-child bags and stacked or weighted ensembles remain unsupported. Do not interpret a passing rejection test as successful ensemble explanation.

Install XAI dependencies with uv pip install --python .venv/Scripts/python.exe -r requirements-xai.txt. environment-freeze.txt records the full tested Windows Python 3.12 environment. It is a snapshot, not a portable lockfile. On the MATLAB laptop first check Python compatibility with that MATLAB release. Do not blindly copy this environment.

Representative importance, distribution, waterfall and group performance PNG files were visually inspected. Checksums and report metric values were verified across all nine bundles. Full HTML rendering in a browser has not yet been reviewed.
