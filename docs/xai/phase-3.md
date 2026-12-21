# Phase 3 · Choosing which predictions to explain

Start with the question you want answered. To understand a model's usual behavior, use automatic sampling. To study a problem, you can ask for just its mistakes. Those two questions can lead to very different feature rankings.

## 1. Check the data

[Integration](../../backend/app/pipeline/xai/integration.py) reads the original CSV and reuses the project's preprocessing with the evaluation's recorded target and split. [Input checks](../../backend/app/pipeline/xai/input_validation.py) inspect the UTF-8 CSV before pandas can rename duplicate headers. An extra streaming pass checks names, row widths, null characters and row limits. The CSV feature limit counts columns before dropping constants. The source row limit includes rows with missing targets. A large record can still require significant memory. The Python CSV parser also has a field size limit.

The preparation step already removes missing targets and training constants. The audit checks the prepared features and target without modifying them. Missing raw feature values and unseen categories are reported. Their handling belongs to the original fitted predictor. High-cardinality categories with more than 100 distinct training values prompt a check for IDs or text. This is a review threshold, not a test of what a column means. Strings are treated as categorical inputs where the model supports them. Date-like strings are never silently converted. Native timestamps, durations, complex numbers, nested objects, vectors and multioutput targets need a separately verified transformation or adapter.

The runner checks feature order, integer row identities, disjoint partitions, the split fingerprint, class order, predictions and evaluation scores. Wrong or unsupported input stops the explanation. With a readable evaluation and writable output folder, you still get the original scores and a reason. Use the Phase 2 trusted reference when the exact data and model identity matter. Matching scores alone cannot prove identity.

## 2. Choose the question

Use these [options](../../backend/app/pipeline/xai/contracts.py) with the same fitted model, prepared data and evaluation you already have.

    from backend.app.pipeline.xai.contracts import Options, Audit
    from backend.app.pipeline.xai.runner import run_audit
    from backend.app.pipeline.xai.verification import verify_bundle

    folder = run_audit(
        evaluation_path, prepared, model=predictor,
        options=Options(sample=50, local=5, individual_examples="include"),
        plots=True,
    )
    audit = Audit.model_validate_json((folder / "explanation.json").read_bytes())
    print(audit.status, audit.reason)
    print(audit.sampling)
    print(verify_bundle(folder))
    print(folder / "audit.html")

The example uses exploratory verification. Keep the Phase 2 model artifact, trusted reference and verified mode for a verified run.

| Value of sampling | Which rows get explained? |
|---|---|
| auto (default) | All test rows up to the sample limit. Otherwise each observed class for classification or ranges of actual target values for regression. |
| full | Every test row. An explicit request that exceeds the sample limit stops with a reason. |
| uniform | A random sample without replacement. Rare classes may be missed. |
| stratified | Random rows within each observed true class. |
| quantile | Regression rows within ordered target ranges. Set quantile_bins to change the default of 10. Ties can reduce the number of ranges. |
| group | Rows within an approved column, with missing values treated as a group. At most 30 groups. Supply sampling_group and explicitly list that column in segments or protected. |
| error | A random sample of actual classification mistakes, up to the available count. If there are none the report says so. For regression, rows with the largest absolute errors. |
| boundary | For binary classification supply decision_threshold, for example 0.5, for the second class in evaluation order. For multiclass the closest two leading probabilities are selected. |

For example, use `Options(sampling="group", sampling_group="shift", segments=["shift"], sample=30)` only if shift is approved. No sensitive feature is guessed. The sampling summary omits group names. Diagnostics can still name groups with enough support. Keep all bundles private, including the row IDs and group membership codes in JSON.

Explicit stratified, quantile and group requests require enough rows for every nonempty group. Automatic mode reduces the number of regression ranges to fit. If one row is requested for regression or the class budget is too small, it records a random fallback. A single example cannot establish that a class is well explained.

## 3. Understand the calculation

[Sampling](../../backend/app/pipeline/xai/sampling.py) reserves one place for each nonempty group, then divides the remaining places in proportion to the remaining available rows. Groups with the largest fractional remainders receive the last places. It draws without replacement and shuffles using the evaluation split seed. For tied errors or probabilities, the same seed breaks ties. Reproduction requires the same data order, model, options and library versions.

Suppose the test set has 90 ordinary cases and 10 rare ones. We select two ordinary cases and one rare case. Each ordinary case represents 90 / 2 = 45 rows. The rare one represents 10 / 1 = 10 rows. If the three absolute feature contributions are 2, 4 and 8, the estimate is

    (45 × 2 + 45 × 4 + 10 × 8) / (45 + 45 + 10) = 3.5

A simple average would give 4.67 and overstate the rare case's influence. [TreeSHAP](../../backend/app/pipeline/xai/trees.py) uses the weighted mean of the absolute contributions after combining columns that represent the same input. Weighting corrects unequal selection probabilities. Sampling uncertainty remains. The local explanation still adds the original signed numbers to the fitted tree baseline.

## 4. Read the results

Open **Which rows did we explain?** in audit.html, audit-print.html or audit.md. Compare selected and available row counts. A warning identifies targeted results. Error and boundary averages describe only those selected predictions. Their CSV column and explanation charts are labeled accordingly when plots are generated. Model scores and group diagnostics still use the full final test. Never use this holdout to tune the model or choose a cutoff.

- **Training reference** uses up to background rows to screen for exact repeats. From [Phase 4](phase-4.md) the check uses all training rows when the table fits the duplicate screening budget. A match alone cannot prove leakage.
- **TreeSHAP baseline** comes from fitted tree path statistics.
- **Explanation sample** uses up to sample test rows, default 500 and maximum 2000.
- **Local examples** are the first local rows from that selection. For ranked selections, the most extreme cases appear first. The individual_examples preference controls display. Set local=0 to store no example contributions.

Schema 4 saves the requested options, seed, actual strategy, scope, counts and selected totals. Class counts follow evaluation class order. Group codes follow first appearance and target ranges run from low to high. Each stratum_ids entry and optional weight aligns with the same position in explained_indices. Old schema 3 reports still use the previous rendering for verification. The verifier checks internal consistency and report reproduction. It cannot independently repeat row selection without the original inputs.

## 5. Run the focused checks

From the repository root in PowerShell, run

    $env:DATABASE_URL = 'sqlite+pysqlite:///:memory:'
    .\.venv\Scripts\python.exe -m pytest -q backend/tests/test_xai_sampling.py backend/tests/test_xai_unfamiliar_datasets.py

The first file checks coverage, impossible requests, targeted samples and the weighted result against native XGBoost. The second checks CSV errors, unsupported inputs, early exits, repeated features, immutable evaluations and an unfamiliar multilingual dataset with CatBoost.
