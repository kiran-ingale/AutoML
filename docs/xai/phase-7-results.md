# Phase 7 benchmark results

## What the measurements show

On one synthetic 10,000-row, 450-feature classification problem the original audit took 50.209 seconds. Two runs of the updated audit with 256-row batches took 16.965 and 24.921 seconds. Both had substantially lower sampled process memory. The changes include duplicate screening and batching, so these results cannot attribute the entire improvement to TreeSHAP batching.

| Version | Source rows | Features | Explained rows | Largest batch | Audit seconds | Sampled peak MiB | Increase from start MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original 9640425 | 10,000 | 450 | 2,000 | 2,000 | 50.209 | 597.54 | 372.61 |
| Phase 7 first run | 10,000 | 450 | 2,000 | 256 | 16.965 | 241.23 | 17.70 |
| Phase 7 | 1,000 | 10 | 200 | 200 | 0.561 | 169.15 | 1.76 |
| Phase 7 | 10,000 | 450 | 2,000 | 2,000 | 17.235 | 252.41 | 26.38 |
| Phase 7 repeat | 10,000 | 450 | 2,000 | 256 | 24.921 | 240.89 | 15.63 |
| Phase 7 | 100,000 | 12 | 2,000 | 256 | 4.911 | 201.20 | 9.20 |
| Phase 7 | 500,000 | 5 | 2,000 | 256 | 11.749 | 287.86 | 60.55 |

On the wide case, the leading features remained x1, x0 and x373. The maximum absolute raw-score reconstruction error was 0.00000165112 in all four wide runs. The ranking stability calculation exceeds the default resampling work budget on this wide problem and is skipped. Separate tests exercise completed stability calculations.

The updated single-batch case spent 0.368 seconds on explanations versus 1.732 seconds for the 256-row repeat. The smaller batches reduced sampled memory growth. Diagnostics also varied from 14.975 to 20.997 seconds and accounted for most elapsed time. Consider larger batches when memory permits. On the 500,000-row case diagnostics took 9.511 seconds, while explanations took 0.218 seconds. That dataset had 100,000 final-test rows and a 2,000-row explanation sample. Only five features were tested at this size.

## How to interpret the experiment

- Synthetic independent normal features, seed 42, positive label when x0 + x1 exceeds 1.8. The preprocessing pipeline selected the train and final-test rows. A fitted XGBoost classifier used 12 trees, depth 3 and one training thread.
- Each benchmark used a new Python process. Timing covers run_audit including report persistence with plots off. Dataset creation, training, evaluation and subsequent bundle verification are outside the timer. All benchmark bundles passed reproduction checks.
- psutil sampled process resident memory about every 5 ms when scheduled. MiB means 1,048,576 bytes. Growth is the difference between the sampled peak and the reading before the audit. Allocator reuse, concurrent tests, machine load and missed short peaks affect these observations. These are individual runs on one laptop. They do not establish a general speedup or a memory ceiling.
- Windows, Python 3.12.13, XGBoost 3.4.1, pandas 2.3.3, NumPy 2.5.5 and psutil 7.2.2. OMP_NUM_THREADS and OPENBLAS_NUM_THREADS were set to 1 for the benchmark processes.
- See [the walkthrough](phase-7.md) for the command. Set --rows, --width and --batch from the table. The original was measured before editing the audit code with the same data generator and sampling settings. That version lacks batch options and stage timings. A large batch on the new code still uses the updated duplicate screening algorithm.
- The separate report example requests 500 rows and allows 320. All three report levels reproduced, including HTML, print HTML and Markdown. It uses a simulated model without a trusted external training reference.

## Correctness checks

The test suite compares real XGBoost, LightGBM and CatBoost regression, binary and three-class models. Each case compares a single 17-row call against batches of 4, 4, 4, 4 and 1. It checks row identities, sampling weights, output labels, individual contributions, baselines, model outputs, global importance and ranking stability. The numerical comparisons use an absolute tolerance of 0.000001. Additional tests inject a failed second batch and an expired time budget, check small budgets and explicit full coverage, and verify that the evaluation remains readable.
