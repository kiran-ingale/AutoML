# Phase 8A | Six real-world pilot runs

The goal is to find problems in data loading, model explanations and reporting before the larger study. For a first walkthrough, open the Bank Marketing report and compare the overall score with the number of actual subscribers found. See [pilot results](phase-8a-results.md) and [dataset sources](dataset-sources.md).

## Step 1. Prepare the environment

From the repository root use the configured backend virtual environment with XAI dependencies. The original Concrete spreadsheet requires the optional xlrd reader. The following PowerShell commands install it inside the project environment and choose a separate folder for research data. Use a new folder or an existing cache containing the pinned archives.

```powershell
uv pip install --python .venv/Scripts/python.exe xlrd==2.0.2
$root = Join-Path $HOME "AutoML-research/phase8a"
$env:OMP_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
```

## Step 2. Acquire and check the datasets

```powershell
.venv/Scripts/python.exe -m backend.app.pipeline.xai.research_benchmarks $root --download --plots
```

The CLI refuses an output root inside the project. With --download it fetches missing archives only. Without this flag it requires cached data. A checksum mismatch stops that dataset. Other datasets can proceed, and the command returns a failure code if any fail or report incomplete checks. Add --dataset bank for a single pilot. Repeat --dataset to select several.

Read [research_datasets.py](../../backend/app/pipeline/xai/research_datasets.py) to see the expected dimensions, labels, checks and per-dataset transformations. Each archive has a known fingerprint. Every pilot writes a full source profile before fitting. Larger inputs such as Covertype still need memory to read and profile the full table.

## Step 3. Understand the split

[research_benchmarks.py](../../backend/app/pipeline/xai/research_benchmarks.py) uses the original training rows for Adult and activity recognition. It uses 2011 rows for bike rentals. For the other datasets, seed 42 selects an 80% development pool. Keep the remaining 20% separate for later work. Sampling preserves relative class frequencies in classification.

The pilot uses at most 6,000 development rows. The shared preprocessing pipeline splits those rows again into roughly 80% training and 20% test. For 6,000 rows this gives 4,800 training and 1,200 test rows. The audit calls this internal test partition the final test. In this research phase it is a pilot test only. The pilots cannot establish how the models generalize across different people, time periods or locations.

## Step 4. Follow the model and explanation

- Fit one XGBoost model with 16 boosting rounds, depth 3, one training thread and seed 42. The existing named pipeline fits imputers and one-hot encoders on training data where needed. Model routing is outside this experiment.
- Evaluate every pilot test row through the existing evaluation module. Compare against its saved baseline. Classifiers use accuracy as the primary score and regressors use root mean squared error.
- Capture fingerprints at evaluation time. Run TreeSHAP in verified mode on 128 test examples in four batches of 32. Repeat the ranking stability calculation using 40 bootstrap resamples. This tests variation in the selected data while keeping the fitted model fixed.
- The Adult pilot explicitly requests comparisons using the dataset's sex and race columns. Groups with too little support are suppressed. These historical comparisons cannot establish causes or prove discrimination.
- Individual examples are excluded and local=0. Row indices and group summaries can remain in artifacts. Keep the entire output directory local.

## Step 5. Inspect and repeat

Every invocation creates a new directory under pilots. Open results.json for the report locations. Each dataset has profile.json, evaluation.json, model.ubj, reference.json and an xai report directory. In that directory, open audit.html, audit-print.html, audit.md or explanation.json. Plots appear when requested.

The model file stores the fitted XGBoost learner only. Categorical encoder state stays in the fitted in-memory pipeline. Reproduce the run with the same archives and environment to rebuild those encoders. The recorded reference is captured by the pilot itself. Verification checks consistency with that reference and reproduces the reports. It does not independently certify training or establish suitability for deployment.

```powershell
.venv/Scripts/python.exe -m backend.app.pipeline.xai.research_benchmarks $root
.venv/Scripts/python.exe -m pytest -q backend/tests/test_xai_phase8.py
```

The tests use small generated fixtures, with no network requirement. Compare scores, selected indices, rankings and findings across runs. Run IDs, elapsed times and output paths will change. The three-model, multiple-seed experiments and controlled leakage comparisons belong to Phase 8B.
