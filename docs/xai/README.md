# XAI on the xai branch

See [Phase 10C](phase-10c.md) for ranking stability, uncertain first-place explanations and real-data checks.

See [Phase 10B](phase-10b.md) for unfamiliar tables, CSV conventions, validation warnings and real-data checks.

See [Phase 10A](phase-10a.md) for mathematical checks, rerun guidance for custom XGBoost missing values and model-backed explanation verification.

For current usage see [team handover](team-handover.md), [model and input compatibility](supported-inputs.md), [research summary](research-summary.md) and [final validation](final-validation.md). Earlier walkthroughs describe the versions tested at each phase.

Start with [Phase 1 walkthrough](phase-1.md) for feature ownership, model checks, an example calculation and the focused tests.

Read [Phase 2 walkthrough](phase-2.md) to capture trusted training evidence, choose a verification mode and check the saved reports. Bundles from schema 3 onward include report-context.json and require both HTML reports.

Follow [Phase 3 walkthrough](phase-3.md) for unfamiliar datasets, sample selection and weighting. Schema 4 records the actual sample design and coverage.

Read the [Phase 4 guide](phase-4.md) for ranking stability, diagnostic warnings and reproducible experiments. Schema 5 adds resampling evidence and preserves earlier report verification. See the [24 experiment results](phase-4-results.md).

Read the [Phase 5 guide](phase-5.md) for report options and the [Phase 6 guide](phase-6.md) for group differences, uncertainty and leakage checks.

Read the [Phase 7 guide](phase-7.md) for sampling budgets, batched TreeSHAP, timing and [benchmark results](phase-7-results.md).

See [Phase 8A](phase-8a.md) for six UCI development pilots, [source checks](dataset-sources.md) and [measured results](phase-8a-results.md).

Read the [Phase 8B study guide](phase-8b.md) and [measured results](phase-8b-results.md) for the three-model comparison, feature shuffling, group diagnostics and leakage controls.

Use [Phase 8C](phase-8c.md) to build and read the four-page research comparison from the saved Phase 8B runs.

Read [Phase 9A](phase-9a.md) for late inputs, exact target sums, scan limits and the real Bank and Bike validation results.

See [Phase 9B](phase-9b.md) for combined groups, missing labels, fairness thresholds and regression error direction.

See [Phase 9C](phase-9c.md) for AutoGluon sparse XGBoost inputs, regression bags, weighted models and verification limits.

See [Phase 9D](phase-9d.md) for large-table measurements and [Phase 9E](phase-9e.md) for private reports and limited sharing.

## Run a first example

See the [Phase 5 guide](phase-5.md) for summary, standard and detailed reports, model comparisons, warning priorities and individual prediction explanations.
From the repository root in PowerShell, with the project dependencies installed, run

    .\.venv\Scripts\python.exe -m backend.app.pipeline.xai.demo

Open the printed audit.html path. The demo trains a small XGBoost classifier on synthetic data, scores it through the existing evaluation function and writes an evaluation plus a separate report bundle in the Windows temporary directory. It does not call the router, API or a database. The temp directory may be cleared by Windows.

## How to read an explanation

1. Check the selected model, attempt, primary metric, warnings and baseline. A baseline classifier is a separate comparison model. It is different from the TreeSHAP baseline.
2. For each class margin or regression output, add the row's signed contributions to its TreeSHAP baseline. The result should equal the raw output. For example, a baseline of 0.2 plus contributions of 0.5 and -0.1 gives 0.6. For a binary logistic model, probability = 1 / (1 + exp(-0.6)), about 0.646. Contributions are in margin units, not percentage points. For multiclass, apply softmax to all reconstructed margins together.
3. Global importance averages absolute contributions, weighting sampled groups by their share of the test set. Error and boundary results describe selected cases only. When several columns represent one original feature, sum their signed contributions for each row before taking absolute values. Large importance alone does not establish causality.
4. Read group loss as error rate for classification or mean absolute error for regression. Compare each group with the remaining eligible test rows. The default review threshold is ten percentage points or 10% of overall MAE. Weak segments flag higher loss. Fairness screening flags gaps in either direction and includes binary true and false positive rates when supported. These thresholds are descriptive. Use approved categories only. No protected attribute is inferred.
5. The class report compares training counts with test support, recall, precision and F1. Duplicate screening compares test rows against all training rows up to two million raw feature cells, then uses a sampled training reference for larger tables. Target matches and high numeric correlations are prompts for review. The final test should never be reused for tuning.

## Call from Python after evaluation has been saved

    from backend.app.pipeline.xai.runner import run_audit
    from backend.app.pipeline.xai.contracts import Options

    folder = run_audit(
        evaluation_path, prepared, model=predictor,
        profile=profile_dict, route=route_dict,
        options=Options(sample=500, background=100, local=10,
                        segments=["region"], protected=[], minimum_group=20),
    )

Supply the original PreparedDataset, current attempt's evaluation.json, and a trusted fitted predictor from that same attempt. Use JSON-compatible summaries stripped of secrets for profile and route, including rationale and exclusions. Omit optional fields if unavailable. The runner checks the split hash, class order and selected metrics. These checks cannot prove dataset contents or model identity by themselves. Never load unknown pickle files. Call separately after training commits. A malformed evaluation file or filesystem failure can raise an exception to the caller. Keep this separate from the run status transaction.

The runner writes xai/<unique id>/ beside evaluation.json. Read explanation.json with Audit.model_validate_json. The status describes the explanation only. Review limitations for missing diagnostics. The reports are audit.md, audit.html and audit-print.html. manifest.json contains checksums for the saved files. Reports include row indices, feature names, group labels and supplied context. Keep them private. API registration and access control belong to the backend owner.

TreeSHAP uses the fitted library's native contribution API. Reference rows are used only for duplicate checks. Fitted tree path statistics determine the explanation baseline. Automatic sampling explains every test row within budget, otherwise sampling by class or target range without replacement when feasible. The seed comes from Module 08. Direct estimators must use original named DataFrame inputs and their class name as selected_model. AutoGluon uses its own transformation and wrapper preprocessing. Leave Options.feature_map unset for automatic mapping. An explicit map must match the fitted lineage exactly, including order. Verified regression bags and linear weighted ensembles can combine compatible trees. Unknown feature orders, stacked feature learners and multi-model classification ensembles remain unsupported. The AutoGluon trainer interface is version sensitive. Recheck after upgrades.

## Reproduce the tests
In a fresh PowerShell terminal from the repository root

    $env:DATABASE_URL = 'sqlite+pysqlite:///:memory:'
    .\.venv\Scripts\python.exe -m pytest backend/tests -q

This uses a process-local database setting. Close the terminal after testing. Real model tests use small synthetic data. MATLAB unavailable-state tests are simulations only.

## Handoff to the MATLAB laptop
Use a trusted checkout containing the XAI files and create a new Python environment there. Do not copy .venv, private datasets, credentials, license files or model weights. Start with synthetic data. Confirm permission to use the installation and any required model licenses.

1. In MATLAB record the release with version, check installed products with ver and verify license availability with license('test','MATLAB'). Confirm actual startup and permitted use. Do not share license numbers.
2. Check the release's supported Python versions before creating the environment. Install project requirements and the matching MATLAB Engine on that computer. Confirm the same interpreter imports tabpfn, tabicl and matlab.engine.
3. From that interpreter start the engine with eng = matlab.engine.start_matlab(), check eng.sqrt(81.0) returns 9.0 and record eng.version(). Always call eng.quit() in a finally block. Test a small matrix round trip.
4. Verify accessible model weights, reload both fitted models and compare predictions against their original outputs. Agree the MATLAB explanation method before implementation. A candidate is MATLAB-controlled permutation loss for global importance and local feature sensitivity. These are separate quantities from additive TreeSHAP values.
5. Implement and test the MATLAB adapter only after these gates. Record engine and MATLAB versions, method, sample identities, class order, runtime and limitations. Test unavailable licenses and engine shutdown. Until then both TFM engines explicitly return unavailable, even if MATLAB is installed. Python SHAP is never used for TFM explanations.

## Plain English and printable reports

New bundles also contain audit-print.html. The screen report links to it. Read readable-reports.md for warning presentation, user preferences and printing instructions.

Options(individual_examples="ask") hides row examples but can retain contributions in the private JSON. With schema 12, choose exclude before generation to prevent saving individual contributions. Use include only with permission. Keep the entire bundle restricted.

The report uses optional profile["purpose"] and profile["class_names"] descriptions. Without them, it states what information is missing. It does not infer dataset meaning or approve model suitability.
