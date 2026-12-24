# Phase 8B | What do the explanations tell us?

Start with the [measured results](phase-8b-results.md). The study asks three different questions.

1. Does the model perform well on test rows, including rare outcomes and unfamiliar people?
2. Do the features that TreeSHAP ranks highly also affect what the model predicts?
3. Can an audit detect deliberately planted problems, including a large group difference or an input that gives away the answer?

## Step 1. Keep the comparisons fair

[research_study.py](../../backend/app/pipeline/xai/research_study.py) consumes the [six pinned datasets](dataset-sources.md). Each of six datasets has three learners and three training seeds, for 54 primary runs. Split seed 42 stays fixed. Model seeds 42, 73 and 101 vary training. Each learner uses 24 rounds, depth 3, learning rate 0.15, one training thread and feature subsampling 0.85. Libraries have different algorithms and defaults. This is a comparison of fixed configurations without tuning or routing.

| Dataset | Internal comparison | Separate check |
|---|---|---|
| Adult | Original training file | Official test file |
| Bank Marketing | All 45,211 rows, duration excluded | Restore duration in a deliberately compromised model |
| Concrete | All 1,030 rows | Retrain after keeping identical input mixtures together |
| Bike Sharing | 2011 only, component counts excluded | Score the same models on 2012 and train a separate component leakage control |
| Smartphone activity | Official training participants | Score the same models on unseen participants |
| Forest CoverType | All 581,012 rows | Inspect class-level results and explanation stability |

The existing pipeline uses an internal 80/20 split, stratified by class for classification. The internal score and the audit always refer to that split. Only the benchmark raises the evaluation-row cap from 100,000 to 120,000 to accommodate 116,203 forest test rows. The shared defaults stay unchanged. The previous pilot used only development rows. The random splits here use the full source for Bank, Concrete and Forest, with the same seed as the pilot development selection.

The existing evaluation contract supports random and stratified splits. The study separately records official and later-period results under external in trial.json. These rows never train the model. The model is not retrained on the full development pool before external scoring. The bike model uses observed weather, so this is a test of transfer across years with observed inputs. It cannot establish future demand forecasting accuracy. Activity sensor names replace commas with underscores for LightGBM while retaining unique feature IDs. Person IDs stay outside model inputs.

## Step 2. Check prediction and explanation quality

The study uses accuracy for classification and root mean squared error (RMSE) for regression. Higher accuracy and lower RMSE are better. The evaluation also stores additional metrics. For example, recall tells us how many actual positive cases the model found. Accuracy can be high even when recall is low.

Each model is fitted once. For mixed data, imputers and one-hot encoders learn only from training inputs. TreeSHAP checks the reconstructed raw prediction for each explained row. Each audit explains a stratified or quantile sample of 128 test rows in batches of 64 and requests 32 bootstrap draws. Individual examples are disabled. Grouped global importance is the weighted mean absolute contribution. The study averages these values equally across output margins. A high score means a feature contributed strongly to the fitted predictions. It does not tell us what caused the real outcome.

## Step 3. Test faithfulness by shuffling inputs

[faithfulness.py](../../backend/app/pipeline/xai/faithfulness.py) selects up to 256 other test rows using seed 191. The 128 ranking rows are excluded, leaving 78 comparison rows on Concrete. The study jointly permutes the three highest-ranked columns, three lowest-ranked columns and three uniformly selected columns. Random sets can overlap either extreme. The same row permutation applies to all three groups in a repeat. Five repeats use generator seed 814. Shuffling raw fields together preserves their combinations within the selected set.

- Regression shift is the mean absolute change in predictions in the target units.
- Classification shift is the mean of half the sum of absolute changes in class probabilities. For a binary prediction changing from 0.8 to 0.5, the shift is 0.3.
- The study also records the change in classification error or mean absolute error. A large shift can occur without a worse score.
- Count a win only if the top group's mean shift strictly exceeds the comparison group's mean shift. Compare within a run. Shifts across different target units cannot be pooled directly.

Shuffling may create unlikely combinations of correlated features. This checks global sensitivity, without proving causation, local faithfulness, or the uniqueness of a ranking.

## Step 4. Separate training variation from sample variation

For the same fitted model we recompute the ranking on 64 and 128 rows using sampling seed 194 and compare each with the original 128-row ranking. Samples can overlap. Across the three trained models we average the three pairwise comparisons on the original explanation sample.

- Top-five overlap counts how many features appear in both leading fives and divides by five. Four matches mean 80%. Ties are resolved alphabetically.
- Spearman correlation compares all rank positions and handles tied ranks. A constant ranking has no defined correlation. Wide models can have hundreds of unused features tied at zero.
- The three training seeds reuse the same rows. Seed ranges are descriptive, not population confidence intervals. The bootstrap measures variation with a fixed model.

## Step 5. Check group comparisons and leakage

[research_controls.py](../../backend/app/pipeline/xai/research_controls.py) checks known recall gaps, suppression for small groups, clean data, duplicate records, target copies, a noisy proxy, participant overlap and time overlap. It also trains two compromised XGBoost models using the same split and seed 42 as their clean counterparts. The Concrete grouping check uses a separate XGBoost model and a different test set.

Adult comparisons request the recorded sex and race columns explicitly. The audit compares each group with remaining eligible rows and suppresses rates when either side has fewer than 20 eligible rows. The adjustment for multiple checks applies within one audit. No adjustment across the 54 runs is claimed. Historical group differences require context.

Two extra research checks run outside the ordinary audit. A caller can declare fields unavailable at decision time. A training-only screen looks for two varying numerical inputs whose sum exactly matches the target on every row. It skips tables with more than 32 numerical features and requires 20 aligned rows. This narrow check can miss rounding, missing entries, more complex relationships or other leakage. See review.json separately from the automatic findings.

## Step 6. Reproduce the study

Use the [Phase 8A environment and cache](phase-8a.md). Use a fresh output directory outside the repository. From the repository root in PowerShell run

```powershell
$source = Join-Path $HOME "AutoML-research/phase8a"
$out = Join-Path $HOME ("AutoML-research/study-" + [guid]::NewGuid())
$env:OMP_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
.venv/Scripts/python.exe -m backend.app.pipeline.xai.research_study $source $out
.venv/Scripts/python.exe -m backend.app.pipeline.xai.research_controls $source "$out/controls"
.venv/Scripts/python.exe -m backend.app.pipeline.xai.research_autogluon $source "$out/adapters"
.venv/Scripts/python.exe -m backend.app.pipeline.xai.research_metrics $out
.venv/Scripts/python.exe -m pytest -q backend/tests/test_xai_phase8b.py
```

For a quick run add --dataset concrete --engine xgboost --seed 42 to the first command. The aggregate checker expects all 54 primary runs and both restored-input controls. Run complementary subsets in the same root only if their trial directories do not overlap.

Every primary directory is organized by dataset, engine and training seed. Start with trial.json for the path to audit.html and its printable companion. The native tree, training reference, evaluation and report manifest stay together. Preprocessing is rebuilt from the source at rerun time. Native tree files alone cannot reconstruct the complete categorical pipeline. The same process captures the training reference. This validates internal consistency, without independent certification.

[research_metrics.py](../../backend/app/pipeline/xai/research_metrics.py) checks the model fingerprint and reproduced audit, scores, training seed, split and sample agreement, probe separation and permutation summaries. Supplemental research results such as external scores are outside the standard report manifest. Recompute them from source for independent validation. Elapsed time includes fitting, evaluation, explanation, report verification and sensitivity tests. It excludes initial loading and preprocessing. These concurrent research runs are unsuitable for controlled speed comparisons.

## Supplemental compatibility check

[research_autogluon.py](../../backend/app/pipeline/xai/research_autogluon.py) fits single-family LightGBM, CatBoost and XGBoost configurations and a two-fold LightGBM bag on Concrete. This is exploratory adapter verification. These models have separate evaluations and no external reference. They are excluded from all 54-run aggregates. Read adapters.json for status and report locations.

The study ran on Windows with Python 3.12.13, pandas 2.3.3, NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.9.1, XGBoost 3.4.1, LightGBM 4.7.0, CatBoost 1.2.10 and AutoGluon Tabular 1.6.4. The two study processes split the work by dataset, with Forest in its own process. The results reflect these versions and these pinned inputs.
