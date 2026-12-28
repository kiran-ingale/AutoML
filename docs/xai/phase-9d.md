# Phase 9D — How large a table did we test?

A long table puts pressure on checks that compare every row. A wide table makes each explanation expensive because every feature needs a contribution. We measured both on Windows with Python 3.12.13 and XGBoost 3.4.1.

| Source rows × features | Rows explained | Audit seconds before → after | Sampled peak MiB | Increase over start MiB | Largest reconstruction error |
|---|---:|---:|---:|---:|---:|
| 64 × 4 | 13 | 0.711 → 0.634 | 168.55 | 2.50 | 5.51e-7 |
| 3,000 × 2,000 | 499 | 16.549 → 6.596 | 287.34 | 29.27 | 1.09e-6 |
| 500,000 × 8 | 2,000 | 7.098 → 2.916 | 270.69 | 26.89 | 1.19e-6 |

Each comparison used one run per version with the same synthetic data. The leading three features, sample counts and maximum reconstruction errors agreed. The error is the absolute difference between the raw prediction and the baseline plus signed feature contributions. It measures numerical consistency. It cannot show that the model learned a useful relationship.

## What changed

[Diagnostics](../../backend/app/pipeline/xai/diagnostics.py) reuse the target variation check and compare numeric data without repeatedly converting columns to text. Time spent in diagnostics fell from 11.231 to 2.814 seconds on the wide case and from 5.949 to 0.991 on the long case. Time checks run between optional tasks and periodically during feature scans. An active native call can still overrun the budget.

The wide case had 600 test rows. Reserving space for two outputs and the bias term gives floor(2,000,000 / (2 × 2,001)) = 499. The requested 100 resamples exceeded the stability budget. Treat these rankings as untested for stability. The long case sampled 2,000 of 100,000 test rows.

## Repeat the measurements

From the repository root with the project environment configured, run each command in PowerShell.

    $env:OMP_NUM_THREADS='1'
    $env:OPENBLAS_NUM_THREADS='1'
    $env:MKL_NUM_THREADS='1'
    .venv/Scripts/python.exe -m backend.app.pipeline.xai.benchmarks --stress --rows 64 --width 4 --batch 64
    .venv/Scripts/python.exe -m backend.app.pipeline.xai.benchmarks --stress --rows 3000 --width 2000 --batch 64
    .venv/Scripts/python.exe -m backend.app.pipeline.xai.benchmarks --stress --rows 500000 --width 8 --batch 64

[The benchmark](../../backend/app/pipeline/xai/benchmarks.py) uses float32 inputs, seed 42 and a single-threaded 12-round depth-three classifier. Its generator caps the table at ten million cells including the target. See [audit limits](supported-inputs.md) for the separate production checks.

Time covers the audit through persistence, excluding preparation, training and subsequent verification. A sampler checks process resident memory every 5 ms. Short peaks can escape detection. The total includes the loaded model and data. System load can affect every timing. Use repeated isolated runs and representative data before setting capacity targets.
