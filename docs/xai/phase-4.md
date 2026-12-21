# Phase 4 · Can we trust the explanation?

This walkthrough covers ranking stability, diagnostic warnings and experiments on different datasets. All models in the experiments are fitted for testing the XAI code. They do not represent the production router's choice.

## 1. Open a report

Start with the synthetic classification example in the [experiment results](phase-4-results.md). Read the overall accuracy, then **Where did the model make mistakes?** In the XGBoost run 313 out of 320 common cases were identified and 26 out of 40 rare cases were identified.

- Overall accuracy is (313 + 26) / 360 = 94.2%.
- Recall for the common class is 313 / 320 = 97.8%.
- Recall for the rare class is 26 / 40 = 65%. That leaves 14 missed rare cases.

Whether those misses matter depends on the user's purpose. A high accuracy alone cannot answer that question. The warning tells the reader what to investigate.

## 2. Check whether the leading factors change

[trees.py](../../backend/app/pipeline/xai/trees.py) already checks that the contributions add up to the model's raw score. It now passes the grouped contributions for **every explained row** to [stability.py](../../backend/app/pipeline/xai/stability.py) in memory. Even with local=0, the calculation uses the same rows. The report saves summaries. Additional individual explanations are not saved by this check.

Imagine three rows with absolute contributions of 2, 4 and 9 for temperature. Their average is 5. We draw three rows at random with replacement. Picking the first row twice and the second once gives (2 + 2 + 4) / 3 = 2.67. Another draw could produce a higher average. This is called a bootstrap. The fitted model stays fixed.

The code creates 100 resamples by default with the evaluation seed. Each draw uses the same rows for all features and outputs. For a stratified sample, a draw repeats the original number of observations within each class, target range or approved group. Its contribution to the final mean is weighted by the group's share of the original test population. A uniform sample or a complete test set uses ordinary resampling. All calculations use absolute values after combining signed contributions for each original feature.

For a feature j and a resample b, the estimated influence is

    I(b,j) = sum over groups h of (N_h / N) × mean of |contribution(i,j)| in draw b of group h

N is the number of test rows and N_h is the number in group h. In ordinary resampling there is one group. Counts of repeated draws replace repeated copies of the feature matrix.

### How to read the numbers

- **Resampled range** gives the 5th and 95th percentiles of these averages. This describes the middle 90% of the draws. It is not a prediction interval or a guarantee for new data.
- **Leading places** use k = min(requested k, floor(number of features / 2)). Four features give two places by default. Comparing four out of four would always give a perfect match.
- **Share of a leading place** is the average membership in that top list. If two factors tie for one remaining place each receives 0.5. Column order cannot decide that tie.
- **Overlap** sums the smaller of the original and resampled memberships for each feature, then divides by k. Two lists with one common factor out of two have 50% overlap without ties. The reported average compares each usable draw with the original ranking.
- **Spearman correlation** is the correlation of the two sets of ranks. Ties receive their average rank. A value near 1 means similar order. A value near −1 means reversed order. With all scores equal the comparison is undefined. The report shows the number of usable comparisons.

Below 70% mean overlap the report flags the ordering for review. This is a review guideline chosen for this project. It has no universal scientific cutoff. Small changes in nearly tied scores can change an ordering. A stable ranking does not establish that a feature caused an outcome or that the model is accurate. Resampling observes only the explained cases and cannot recover unseen groups. The simple bootstrap assumes exchangeable rows within each sampling group. It does not handle repeated patients, time series or geographic clusters as independent units of analysis.

## 3. Read the risk checks

[diagnostics.py](../../backend/app/pipeline/xai/diagnostics.py) uses full verified final-test predictions even when only a small sample is explained. When predictions cannot be checked, it still attempts input-only checks. Each family of checks records a limitation if it encounters an error.

| Question | Calculation | What to do |
|---|---|---|
| Is a class rare? | Compare training counts. At least 5 to 1 triggers a review flag. Equal counts have no minority label. | Inspect the number of test cases in each class. |
| Are important cases missed? | Recall = correct cases in the class / actual cases in that class. Precision = correct cases / predicted cases. F1 = twice the correct cases divided by actual plus predicted cases. Zero denominators give no value. | Compare classes. A recall gap above the configured gap triggers review. |
| Is a segment weaker? | Subtract the loss on all other test rows from the group's loss. Use classification error rate or regression mean absolute error. | Check sample support. Investigate a positive gap over the threshold. |
| Are errors different across an approved protected column? | Compare both directions of the gap. For binary classification also compare true positive and false positive rates for the evaluation's second class among actual positives and negatives respectively. | Review data collection and error costs. These differences cannot establish bias or fairness. |
| Could the model have seen the answer? | Screen for repeated inputs, target matches, deterministic class encodings, high correlation, suspiciously strong scores and inconsistencies with the preprocessing summary. | Investigate feature availability at prediction time and review the training process. A flag alone cannot prove leakage. |

For classification the default gap of 0.1 means ten percentage points. For regression it means 10% of the overall mean absolute error. These thresholds are screening choices. The overall average remains in the saved evidence. The comparison now uses the remaining rows so the group does not appear on both sides. A segment warning concerns higher loss. A fairness comparison can flag either direction. Listing a column for both purposes can produce two findings.

By default both sides need at least 20 eligible observations. A group of 50 with only 3 actual positive cases has insufficient support to report its true positive rate. Small group labels are omitted from these findings. The module never infers a protected attribute. Use only approved columns and keep the bundle private. Multiclass group comparisons cover total error rates. Class-specific precision, recall and F1 are reported for the whole test set.

### How uncertain are the results?

A proportion estimated from 10 cases is less precise than one from 1,000. For each class recall and supported group rate, the 95% Wilson interval uses the observed proportion p, denominator n and z about 1.96.

    centre = (p + z² / (2n)) / (1 + z² / n)
    half width = z × sqrt(p × (1 − p) / n + z² / (4n²)) / (1 + z² / n)

The endpoints are the centre minus and plus that half width. For 5 successes in 10 observations, this gives about 23.7% to 76.3%. For regression the standard error is the sample standard deviation of the group's absolute errors divided by the square root of its size. These estimates assume independent observations. They do not test the gap between groups. Looking at many groups can produce chance flags.

### Leakage screening limits

- Up to 2,000,000 raw feature cells, compare against all training inputs. Above that use the seeded training reference. Count matching test rows once even if the training pattern appears many times. Matching missing values count as equal. Repeated inputs can occur naturally.
- Check exact training target copies and repeated categories that map to a single class each. The category screen requires at most 30 categories, at least five rows per category, no missing category values and minimum training support.
- Absolute correlation of at least 0.98 triggers review for numeric regression or binary targets. Multiclass label numbers have no meaningful order for this check.
- With enough test rows, flag classification accuracy at least 99% when it beats always choosing the most common training class. Regression screens for exact agreement on all rows.
- Check selected columns against the saved preprocessing summary. Only the training owner can confirm when features were created or whether selection used the holdout.

## 4. Try the options on an existing run

    from backend.app.pipeline.xai.contracts import Options
    from backend.app.pipeline.xai.runner import run_audit
    from backend.app.pipeline.xai.verification import verify_bundle

    opts = Options(sample=500, local=0, stability_repeats=100, stability_top_k=5)
    folder = run_audit(evaluation_path, prepared, model=predictor, options=opts)
    print(verify_bundle(folder))
    print(folder / "audit.html")

This example uses exploratory verification. Keep the Phase 2 trusted model and reference arguments when using verified mode. For group analysis add approved column names to segments or protected. The example requests neither. For a complete code path with actual data see [validation.py](../../backend/app/pipeline/xai/validation.py).

[contracts.py](../../backend/app/pipeline/xai/contracts.py) records the method, seed, counts, output names, ranges, ranks and statuses inside schema 5 explanation.json. [runner.py](../../backend/app/pipeline/xai/runner.py) keeps the original evaluation independent. [report.py](../../backend/app/pipeline/xai/report.py) and [report_language.py](../../backend/app/pipeline/xai/report_language.py) use the same evidence for HTML, print and Markdown.

Use 20–500 repeats or 0 to disable. The check skips targeted cases, fewer than ten explained rows, a single feature, a singleton sampled stratum or work above max_stability_values. The default budget is 25 million row × feature × output × repeat combinations. These are practical safeguards. A skipped or failed stability check has a reason and does not discard valid explanations. The normal evaluation and model provenance checks still apply.

## 5. Reproduce the experiments

[experiments.py](../../backend/app/pipeline/xai/experiments.py) prepares four [bundled scikit-learn datasets](https://scikit-learn.org/stable/datasets/toy_dataset.html) and two deterministic simulations. The simulations include a direct signal, a correlated feature, independent noise and a segment with larger random outcome noise. The two optional external datasets use the [Seaborn Titanic snapshot](https://github.com/mwaskom/seaborn-data/blob/master/titanic.csv) and [California Housing](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html). The target-copy column alive is excluded from Titanic. Its passenger class is an explicitly chosen segment. Imputation and named one-hot encoding are fitted on the training rows only. Original names are retained in the profile.

Each dataset uses one reproducible split, three fixed models, at most 500 explained rows and a separate three-seed check on uniform subsets of up to 500 rows. This separate check compares seed 0 against seeds 1 and 2. It recomputes TreeSHAP on each subset. The bootstrap instead reuses the previously checked contributions. No score is used to tune a model. The experiments compare compatibility and behavior under one split. They do not select a winner.

Run the offline comparison from PowerShell in the repository root.

    $env:DATABASE_URL = 'sqlite+pysqlite:///:memory:'
    $out = Join-Path $env:TEMP 'automl-xai-comparisons'
    .\.venv\Scripts\python.exe -m backend.app.pipeline.xai.validation --output $out

For all eight datasets, use a trusted directory you create for these public files. These optional setup commands need internet access. The validation command itself only reads the prepared files. Do not load an untrusted serialized scikit-learn cache.

    $data = Join-Path $env:TEMP ('automl-data-' + [guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path $data
    Invoke-WebRequest -Uri 'https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv' -OutFile (Join-Path $data 'titanic.csv')
    .\.venv\Scripts\python.exe -c "import sys; from sklearn.datasets import fetch_california_housing; fetch_california_housing(data_home=sys.argv[1])" $data
    .\.venv\Scripts\python.exe -m backend.app.pipeline.xai.validation --output $out --data-dir $data

The Titanic snapshot must match the digest in experiments.py. If the source changes, review the new data before changing the digest. Add --no-plots for a faster comparison. Inspect results.md, summary.json and each validation_checks.json. A failed case is recorded and the remaining cases continue. The command exits with an error if any case fails.

Run the focused checks with

    .\.venv\Scripts\python.exe -m pytest -q backend/tests/test_xai_stability.py backend/tests/test_xai_diagnostics.py backend/tests/test_xai_experiments.py
