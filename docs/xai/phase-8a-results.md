# Phase 8A | Results from six UCI pilot datasets

Start with Bank Marketing. The classifier got 1,066 of 1,200 rows right, yet caught only 21 of 140 subscribers. The baseline got 1,060 rows right by always predicting the majority class. The six extra correct predictions conceal 119 missed subscribers. For a task that prioritizes finding subscribers, review recall, precision and error costs before deciding whether a model helps.

## Classification

Accuracy is the percentage of all test rows classified correctly. A higher value is better. The baseline predicts the most common training class.

| Dataset | Pilot train / test | Baseline | XGBoost | What to investigate |
|---|---:|---:|---:|---|
| Adult | 4,800 / 1,200 | 75.92% | 86.50% | Detected 165 of 289 higher-income cases. The predicted higher-income rate was 14.65 percentage points lower for the female group than the male group. Review representation and historical context. This difference alone cannot establish discrimination. |
| Bank Marketing | 4,800 / 1,200 | 88.33% | 88.83% | Subscriber recall was 15%. Precision was 21 out of 36, or 58.33%. Check which inputs would be available before calling. |
| Smartphone activity | 4,800 / 1,200 | 19.17% | 97.00% | The split can share participants and overlapping sensor windows. Test on unseen people using the reserved official partition. |
| Covertype | 4,800 / 1,200 | 48.75% | 72.75% | Correctly identified 2 of 20 aspen cases. Keep class counts visible. A random split cannot measure performance in new locations. |

## Regression

Root mean squared error (RMSE) is the square root of the average squared prediction error. Lower is better. Compare each model with its own baseline in the same units.

| Dataset | Pilot train / test | Baseline RMSE | XGBoost RMSE | What to investigate |
|---|---:|---:|---:|---|
| Concrete | 659 / 165 | 16.84 MPa | 5.73 MPa | Five test rows matched four distinct training input patterns. Compare results when identical mixtures are grouped during splitting. |
| Bike Sharing | 4,800 / 1,200 | 132.42 rentals | 66.60 rentals | A random split within 2011 measures estimation with observed conditions. Test chronological performance separately and review weather availability. |

## Explanation and report evidence

For every dataset, the pilot scored the complete internal test partition and explained 128 rows using four batches. Forty bootstrap resamples completed for each pilot. The leading features by mean absolute contribution were marital status for Adult, contact type for Bank Marketing, age in days for Concrete, hour for Bike Sharing and elevation for all seven forest outputs. The leading activity feature varied by class. An important input can reflect an association without causing the outcome.

The fitted pipelines mapped 104 transformed Adult columns and 50 Bank columns back to their original inputs. The shared preprocessor dropped constant yr in the 2011-only Bike sample and soil_15 in the forest pilot. The activity model retained 561 columns. These checks help distinguish source feature counts from the number of model inputs.

| Dataset | Maximum absolute raw-score reconstruction error |
|---|---:|
| Adult | 0.0000007351 |
| Bank Marketing | 0.0000004855 |
| Concrete | 0.00001743 |
| Bike Sharing | 0.00006101 |
| Smartphone activity | 0.0000006880 |
| Covertype | 0.0000009583 |

Each result passed the existing additivity checks. Classification errors here use raw margins and regression errors use target units. These values measure how closely the explanations reconstruct model outputs. They do not measure predictive accuracy.

## Repeatability

The six XGBoost pilots were run twice with seed 42, first with charts and then without. The pairs matched on evaluation scores, split hashes, model fingerprints, prediction fingerprints, selected row IDs, weights, feature maps, global contributions, bootstrap results and diagnostic findings. All 12 bundles passed reference checks and report reproduction. All 15 PNG files from the first run passed image integrity checks. Run IDs, timestamps, durations and chart bytes were outside the comparison.

This is a pipeline check with one model family and one seed. Local examples were disabled. Full-data comparisons, independent training seeds, grouped and chronological evaluation, faithfulness tests and controlled leakage experiments remain for the larger study. Review the [method and commands](phase-8a.md) and [dataset sources](dataset-sources.md) before interpreting the scores.
