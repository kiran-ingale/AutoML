# Phase 7 | Measuring and controlling explanation work

## 1. Read the report

Look for **How much work did this analysis need?** in the standard or detailed report. The summary gives the number of rows and batches for a successful explanation. The original evaluation still describes the full test partition.

Imagine 5,000 source rows, 1,000 test rows and 10 input features. The example below asks for 500 explanations and lets XAI reduce the sample. The calculation reserves two outputs for a binary classifier during planning, including the bias term for each output. The contribution limit permits 7,040 / (11 × 2) = 320 rows. The stratified sampler takes those 320 rows and processes five batches of 64. A single margin binary model actually returns one output per row.

## 2. Configure an audit

Use the evaluation file, prepared dataset and fitted model from the same run.

```python
from backend.app.pipeline.xai.contracts import Options
from backend.app.pipeline.xai.runner import run_audit

options = Options(
    sample=500,
    batch_size=64,
    adaptive_sample=True,
    max_contribution_values=7040,
    report_level="standard",
)
folder = run_audit(evaluation_path, prepared, model=fitted_model, options=options)
```

- The default batch limit is 256 rows. Smaller batches can lower temporary memory use and increase model calls.
- Automatic sample reduction defaults to off. With adaptive_sample enabled, the planner uses the requested sample, contribution limit, optional array budget, class count and feature width. It inspects one transformed row for expansion. Explicit full coverage stays strict. The existing strategy, seed, minimum coverage checks and weighting rules still apply. Recheck class and group coverage after a reduction.
- Set max_array_bytes to a positive integer to limit estimated contribution buffers. The planner first allows the smallest batch, then uses the remaining allowance for larger batches. An overly tight budget may lead to one-row batches. Automatic planning can be conservative for binary outputs and expanded columns.
- Set max_analysis_seconds for a cooperative deadline. Checks occur between analysis stages and native TreeSHAP batches. Each running operation may finish after the deadline. Plotting and report writing are outside the deadline. An interrupted explanation publishes no partial importance values.
- Lower max_class_rate_checks (default 500) or max_proxy_cells (default 10 million) to reduce optional diagnostic work. Zero disables the corresponding class-specific comparisons or training proxy scan. Review limitations before drawing conclusions. Existing stability_repeats, max_stability_values, plot_outputs, report_examples and local settings control other optional work.

## 3. Understand the memory estimate

Let N be the selected row count, G the number of grouped input fields, D the model feature count after transformation, K the native output count and B the largest batch. The estimate in bytes is

```text
8 × K × (N × G + B × (2 × (D + 1) + 1))
```

The first term retains grouped contributions for weighted global summaries and ranking stability. The second reserves two floating-point contribution buffers and a raw score per output. The model, full evaluation predictions, data transformations, optional diagnostics, libraries, Python objects and report files require additional memory. The estimate cannot enforce a process RAM or CPU ceiling. A system-level process termination cannot be handled by Python.

## 4. Follow the code

1. contracts.py stores options and validates schema 8 performance evidence, including batch counts and calculated bytes. Older saved reports keep their original rendering.
2. input_validation.py checks sizes before expensive analysis. performance.py plans the sample and batches and measures elapsed time. runner.py coordinates analysis and preserves the evaluation when a check fails.
3. trees.py checks every batch against the selected predictor. Baseline plus feature contributions must reconstruct each raw model output. Local examples keep their original row IDs. Global importance uses the weighted mean of absolute grouped contributions over all selected rows. A small final batch gets only its share of the weight.
4. stability.py multiplies bootstrap weights by blocks of up to 64 features. diagnostics.py assigns integer codes to matching prefixes of rows, checking successive columns until all prefixes differ or all columns have been compared. leakage.py caps the optional proxy scan.
5. decision_support.py and report.py explain reductions, coverage and measured seconds. The stored timings reproduce when the saved report is rendered again. Fresh runs naturally take different times.

## 5. Verify locally

Use the configured project environment. The benchmark alone uses psutil for sampled resident memory. Run each case in a fresh process. Large cases can take several minutes. The CLI generates synthetic data and writes to a temporary folder.

```powershell
$env:OMP_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
python -m pytest -q backend/tests/test_xai_phase7.py
python -m backend.app.pipeline.xai.benchmarks --rows 10000 --width 450 --batch 2000
python -m backend.app.pipeline.xai.benchmarks --rows 10000 --width 450 --batch 256
```

See [measured results and limitations](phase-7-results.md).
