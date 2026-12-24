# Phase 8C | Reading the research comparison

This offline report brings together the [Phase 8B experiments](phase-8b.md). It answers four questions using the existing six-dataset study. It is separate from the single-model audit and runs without a web server. It does not fit models or select a winner.

## Step 1. Read the summary

Start with the Bank Marketing example. Imagine 100 customers who actually subscribed. The models found about 16 of them. Why did accuracy still reach about 89%? Most customers did not subscribe, and accuracy counts correct predictions for both outcomes. Recall counts how many real subscribers were found, divided by the total number of real subscribers.

## Step 2. Compare like with like

On page 2, compare models within one task. A baseline is a simple prediction made without using input features. For classification, higher accuracy is better. For regression, square each error, average the squares, then take the square root. This is RMSE. A large miss contributes more than a small one.

The internal mean averages three fits. The range shows their lowest and highest scores. All three fits reuse the same split, so this range cannot tell us how performance varies across new samples. The separate scores ask a different question. For example, how well does the activity model recognize people it never saw in training?

## Step 3. Check explanation reliability

Page 3 compares the effect of shuffling high-ranked, random and low-ranked inputs. Each of the two summary counts compares the mean change over five shuffles within one fit, then counts strict wins across 54 fits. Ties contribute zero. A larger movement can occur even when accuracy barely changes.

The overlap bar counts shared inputs among the top five, divided by five, then averages over three pairs of training seeds. Rank order within the five does not affect this measure. The 64 and 128 columns instead vary the rows used to explain one fitted model. A model can be stable under one check and unstable under the other.

## Step 4. Investigate warnings

Page 4 subtracts the Male selection rate from the Female selection rate for the Adult income label above $50,000. A rate of 6% versus 22% gives a gap of −16 percentage points. Demographic labels come from this historical dataset. Repeated fits reuse the same people. The comparison is descriptive and cannot establish unfair treatment. See fairness.csv in the original study directory for the other comparisons and statistical intervals.

The restored-input experiments deliberately gave the model access to information it should not have. A zero under Auto flags means the standard screen found nothing. The two Check columns show whether separate research checks found the planted problem. The timing check requires someone to declare when duration becomes available. The pair check searches for an exact sum within its scan limits. Neither guarantees that a dataset is safe.

## Rebuild the report

Use the project environment from [Phase 8B](phase-8b.md). The study directory must include all 54 primary trials, the controls with review.json and the four AutoGluon checks with their saved audit bundles. A quick single-model pilot is insufficient. From the repository root in PowerShell, set $study to your own saved study directory.

```powershell
$study = Join-Path $HOME "phase8b"
$output = Join-Path $HOME "phase8c"
.venv/Scripts/python.exe -m backend.app.pipeline.xai.research_report $study $output
.venv/Scripts/python.exe -m pytest -q backend/tests/test_xai_phase8b.py backend/tests/test_xai_phase8c.py
```

Choose a fresh output directory outside both the repository and the study. The command writes three standalone files.

- Open index.html to read the report with navigation.
- Open print.html and press Ctrl+P. Select A4, 100% scale, turn off browser headers and footers and save as PDF. Check page breaks if your browser uses different fonts.
- Open evidence.json for the aggregate values, per-fit Adult rates and SHA-256 fingerprints of the 56 trial records and three supplemental JSON files. The report omits individual prediction examples.

[research_metrics.py](../../backend/app/pipeline/xai/research_metrics.py) rechecks run identities, stored model fingerprints, matched rows, scores and audit bundles. [research_evidence.py](../../backend/app/pipeline/xai/research_evidence.py) checks the study design, group comparisons, paired controls and AutoGluon statuses. [research_report.py](../../backend/app/pipeline/xai/research_report.py) creates both layouts from the same evidence. A missing required file or a failed check stops generation before writing the report. The source runs and evaluation files stay available.

Fingerprints identify which records were read. They cannot authenticate their origin. Supplemental scores and planted controls are recorded observations outside the standard audit manifest. Independent replication requires rerunning the study from the pinned datasets. The interpretation and group definitions are specific to this experiment. Review them again if the experiment changes.
