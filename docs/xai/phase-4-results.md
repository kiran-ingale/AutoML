# Phase 4 experiment results

These measurements come from 24 local runs using the [Phase 4 walkthrough](phase-4.md). The models used 40 estimators or iterations, depth 3, seed 42 and library-specific defaults. Each dataset used the same training and test split for all three libraries. Every run produced a verified set of report files and a completed stability check. Training references were not supplied for the benchmarks. File verification checks consistency with the saved evaluation. It does not establish independent training provenance.

## Scores on all final-test rows

I repeated the 24 experiments with plots disabled and compared each pair of runs. The scores, explained row IDs, feature contributions, risk findings, bootstrap statistics and three-seed comparisons matched. All 243 PNG files from the run with plots passed file integrity checks. The comparison excludes generated IDs, timestamps, runtime and chart pixels.

For classification the score is accuracy. Higher is better. The second number in the rows column is the number of predictions explained.

| Classification | Test / explained | XGBoost | LightGBM | CatBoost |
|---|---:|---:|---:|---:|
| Breast Cancer Wisconsin | 114 / 114 | 94.74% | 94.74% | 94.74% |
| Iris | 30 / 30 | 93.33% | 90.00% | 90.00% |
| Wine | 36 / 36 | 100.00% | 100.00% | 100.00% |
| Simulated rare class | 360 / 360 | 94.17% | 93.89% | 94.17% |
| Titanic | 179 / 179 | 63.13% | 64.80% | 68.72% |

Regression uses root mean squared error in each dataset's target units. Lower is better. Compare values within a row.

| Regression | Test / explained | XGBoost | LightGBM | CatBoost |
|---|---:|---:|---:|---:|
| Diabetes | 89 / 89 | 56.72277 | 51.79993 | 53.70541 |
| Simulated numeric outcome | 640 / 500 | 1.63901 | 1.61774 | 1.64128 |
| California Housing | 4,128 / 500 | 0.53324 | 0.60063 | 0.53904 |

## How often did the leading factors stay near the top?

Each number is the mean fractional overlap with the original top features across 100 resamples. For multiclass models the table shows the lowest mean across outputs. The number of leading places depends on the number of features. A match of 100% can still include changes in order.

| Dataset | Leading places | XGBoost | LightGBM | CatBoost |
|---|---:|---:|---:|---:|
| Breast Cancer Wisconsin | 5 | 99.8% | 100% | 100% |
| Iris | 2 | 100% | 100% | 100% |
| Wine | 5 | 92.6% | 96.8% | 90.4% |
| Diabetes | 5 | 92.2% | 100% | 91.4% |
| Simulated rare class | 2 | 100% | 100% | 100% |
| Simulated numeric outcome | 2 | 100% | 100% | 100% |
| Titanic | 3 | 100% | 96.3% | 88.3% |
| California Housing | 4 | 100% | 100% | 100% |

## Three observations to investigate

1. XGBoost correctly identified 26 of 40 rare cases despite 94.17% overall accuracy. The approximate 95% Wilson interval for rare-case recall was 49.5% to 77.9%. Investigate the missed cases before relying on aggregate accuracy.
2. In the regression simulation, XGBoost's mean absolute error was 2.32 on 194 segment B rows versus 0.359 on 446 segment A rows. The simulation deliberately added more random variation to B. A performance difference by itself cannot determine its cause.
3. In the classification simulation CatBoost ranked segment first. XGBoost and LightGBM ranked signal first. The segment controls outcome noise in this experiment. A stable top set for one fitted model need not reproduce the exact order for another.

The maximum observed reconstruction error across saved local examples was approximately 0.0000824. This checks the addition of contributions to the baseline. It does not establish causal explanations. The Wine models had perfect accuracy on just 36 test rows. Treat the high-score warning as a reason to review the data and split.

These are educational examples on one split. The experiments do not validate use in medical, housing or other real decisions. They do not verify MATLAB, deployed models, AutoGluon ensembles, clustering in the data or stability across model retraining.
