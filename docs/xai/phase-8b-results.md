# Phase 8B | Measured results

**The bank models missed most subscribers.** Across three seeds, mean accuracy reached 89.41% to 89.45%, while mean subscriber recall was only 16.07% to 16.35%. Use the intended cost of missed customers to interpret these results. No model was selected for deployment.

## Primary study

All 54 runs used the [fixed experiment design](phase-8b.md) and [pinned inputs](dataset-sources.md). Each line averages three independent fits on the same split. Internal scores are accuracy for classification (higher is better) or RMSE for Concrete in MPa and Bike Sharing in hourly rentals (lower is better). External scores use separate publisher test rows or 2012 bike observations. A dash means there was no separate external score. The last column is the average fraction of matching top-five features across the three training-seed pairs.

| Dataset | Learner | Internal test rows | Baseline | Internal | External | Seed overlap |
|---|---|---:|---:|---:|---:|---:|
| Adult Income | XGBoost | 6,513 | 75.93% | 86.09% | 85.83% | 100.0% |
| Adult Income | LightGBM | 6,513 | 75.93% | 86.09% | 85.83% | 86.7% |
| Adult Income | CatBoost | 6,513 | 75.93% | 85.87% | 85.57% | 100.0% |
| Bank Marketing | XGBoost | 9,043 | 88.30% | 89.41% | - | 86.7% |
| Bank Marketing | LightGBM | 9,043 | 88.30% | 89.43% | - | 100.0% |
| Bank Marketing | CatBoost | 9,043 | 88.30% | 89.45% | - | 86.7% |
| Concrete | XGBoost | 206 | 16.05 | 6.67 | - | 100.0% |
| Concrete | LightGBM | 206 | 16.05 | 6.79 | - | 100.0% |
| Concrete | CatBoost | 206 | 16.05 | 7.14 | - | 100.0% |
| Bike Sharing | XGBoost | 1,729 | 136.21 | 67.88 | 157.62 | 80.0% |
| Bike Sharing | LightGBM | 1,729 | 136.21 | 65.65 | 156.34 | 86.7% |
| Bike Sharing | CatBoost | 1,729 | 136.21 | 76.33 | 165.80 | 100.0% |
| Activity | XGBoost | 1,471 | 19.17% | 96.56% | 91.20% | 100.0% |
| Activity | LightGBM | 1,471 | 19.17% | 98.35% | 93.39% | 86.7% |
| Activity | CatBoost | 1,471 | 19.17% | 93.50% | 86.21% | 13.3% |
| Covertype | XGBoost | 116,203 | 48.76% | 72.62% | - | 100.0% |
| Covertype | LightGBM | 116,203 | 48.76% | 73.36% | - | 60.0% |
| Covertype | CatBoost | 116,203 | 48.76% | 69.04% | - | 86.7% |

- Adult and activity external samples contained 16,281 rows and 2,947 rows respectively. The activity test participants were absent from training. All 1,471 internal activity test windows came from people also present in training. The random-split scores overstate performance on the official test participants in these runs.
- On the 8,734 later bike observations, all three models had substantially larger errors. All 1,729 random test observations occurred at or before the latest training time. None of the later observations did. The year change can also reflect changes in demand. The difference cannot isolate the effect of timing alone.
- CatBoost activity predictions showed a small spread in accuracy, but the three pairs shared only two top-five places out of 15 possible matches. Treat the exact ordering of those sensor signals with caution.
- For Concrete, an additional grouped XGBoost fit scored 5.75 MPa on 205 test rows versus 6.76 MPa for seed 42 on 206 ordinary test rows. The sets differ. The comparison does not establish that duplicates caused an optimistic score.

## Feature shuffling

Across 54 runs, the highest-ranked group produced a larger mean prediction change than the bottom group in 54 runs and a larger change than random groups in 54 runs. This supports global sensitivity on the chosen rows. Many lower-ranked inputs had zero contribution and some random sets had no effect, particularly among 561 sensor fields. Correlation can make these changes unrealistic. No causal conclusion follows.

Each shift averages five shuffles for each of three fits. Classification values are probability distances between zero and one. Regression values use the target's units. The final two columns show average top-five overlap after resampling 64 or 128 rows, compared with the original 128 explanations for each fitted model.

| Dataset | Learner | Top shift | Bottom shift | Random shift | 64 rows | 128 rows |
|---|---|---:|---:|---:|---:|---:|
| Adult Income | XGBoost | 0.2037 | 0.0000 | 0.0330 | 100.0% | 100.0% |
| Adult Income | LightGBM | 0.1899 | 0.0000 | 0.0349 | 100.0% | 100.0% |
| Adult Income | CatBoost | 0.1928 | 0.0000 | 0.0400 | 100.0% | 100.0% |
| Bank Marketing | XGBoost | 0.0498 | 0.0012 | 0.0153 | 93.3% | 93.3% |
| Bank Marketing | LightGBM | 0.0494 | 0.0010 | 0.0146 | 80.0% | 80.0% |
| Bank Marketing | CatBoost | 0.0452 | 0.0010 | 0.0103 | 100.0% | 93.3% |
| Concrete | XGBoost | 11.8519 | 1.8218 | 8.2487 | 100.0% | 100.0% |
| Concrete | LightGBM | 12.3584 | 1.5827 | 8.3528 | 100.0% | 100.0% |
| Concrete | CatBoost | 11.8491 | 0.7765 | 8.2084 | 100.0% | 100.0% |
| Bike Sharing | XGBoost | 101.1870 | 0.2677 | 16.4797 | 93.3% | 93.3% |
| Bike Sharing | LightGBM | 100.4758 | 1.3982 | 15.6473 | 100.0% | 100.0% |
| Bike Sharing | CatBoost | 96.2430 | 0.0000 | 14.5562 | 100.0% | 100.0% |
| Activity | XGBoost | 0.1988 | 0.0000 | 0.0006 | 100.0% | 100.0% |
| Activity | LightGBM | 0.2843 | 0.0000 | 0.0004 | 100.0% | 93.3% |
| Activity | CatBoost | 0.1787 | 0.0000 | 0.0000 | 100.0% | 93.3% |
| Covertype | XGBoost | 0.3431 | 0.0000 | 0.0129 | 100.0% | 100.0% |
| Covertype | LightGBM | 0.2772 | 0.0000 | 0.0086 | 80.0% | 86.7% |
| Covertype | CatBoost | 0.3584 | 0.0000 | 0.0016 | 93.3% | 100.0% |

## Adult group comparisons

Among 2,158 test rows coded Female and 4,355 coded Male, the share predicted above the income threshold was 15.33 to 16.41 percentage points lower for the female group across the nine fits. Historical population composition, the inclusion of demographic attributes in the model and differences in underlying outcomes all require review. These observations do not prove discrimination. The fairness CSV contains 279 eligible comparisons including both directions for binary groups. There were 36 low-support notices across the fits. Repeated model fits reuse the same people.

A controlled comparison found 30 of 50 positive cases in one group versus 50 of 50 in the other. The recovered gap was -40 percentage points. The equal case returned zero, and the eight-row group was suppressed.

## Leakage checks

| Experiment | Observation |
|---|---|
| Clean synthetic sample | No leakage findings in this one sample |
| Repeated record | The planted test match was found |
| Exact copy and noisy proxy | Both detected. The noisy proxy reached 98.06% training-fold balanced accuracy |
| Bank duration restored | XGBoost seed 42 ROC-AUC rose from 0.7879 to 0.9098. Duration ranked first. The standard screen missed this timing issue. The research check found it when given the pre-call restriction. |
| Bike rental components restored | Internal XGBoost RMSE fell from 69.71 to 10.16. Registered and casual counts ranked first and second. The standard screen missed the sum. A separate training-only check found the exact sum across all 6,916 training rows. |

Both contaminated models used the same row IDs as their seed 42 references. Neither follow-up check flagged its corresponding cleaned table. The extra research checks are separate from the main audit. Do not use either contaminated model for performance claims.

## Verification and scope

All 54 primary reports and the two compromised model reports reproduced with matching training references. The maximum absolute raw-score reconstruction difference across primary runs was 9.1972295e-05. All 54 bootstrap calculations completed. The three training seeds do not measure uncertainty over new datasets. No individual examples were retained. Per-run times are in trial.json. This phase did not measure peak memory in isolation.

Four additional exploratory AutoGluon reports on Concrete reproduced with their original evaluations. LightGBM and CatBoost explanations completed. The XGBoost wrapper lacked verified feature order and the two-child LightGBM ensemble lacked verified aggregation. Both showed unsupported states and retained their evaluations. These supplementary reports do not have independent training references.
