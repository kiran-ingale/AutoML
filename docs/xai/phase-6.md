# Phase 6 | Reading group differences and leakage warnings

Start with the standard report. Open **Where did the model make mistakes?** and read the row counts before the percentages. The detailed report and explanation.json carry the evidence. The summary highlights warnings.

## 1. Choose what the audit can check

Pass options to the existing run_audit function in runner.py. Substitute approved, discrete column names that exist in both raw partitions. Omit any option that does not apply.

```python
from backend.app.pipeline.xai.contracts import Options
from backend.app.pipeline.xai.runner import run_audit

options = Options(
    protected=["approved_group"],
    segments=["product_type"],
    entity_column="customer_id",
    time_column="event_date",
    minimum_group=20,
    gap=0.10,
    report_level="standard",
)
folder = run_audit(evaluation_path, prepared, model=fitted_model, options=options)
```

Use a trusted evaluation file, its prepared split and the matching fitted model. Group checks require verified row predictions. Selecting a column here does not change the model or its features. Never add an identifier to model inputs just to run a check. A missing column limits coverage. XAI does not infer protected traits or choose ID and date fields from their names. Reported group labels may be sensitive. Review artifacts before sharing.

## 2. Count the right rows

The example in test_xai_phase6.py has 24 rows in one group, 12 real positives, 9 predicted positives and 6 correct positive predictions. It uses a smaller minimum for teaching.

| Question | Calculation | Result |
|---|---|---|
| How often did the model predict positive? | Selection rate = 9 / 24 | 37.5% |
| How many of those predictions were right? | Precision = 6 / 9 | 66.7% |
| How many real positives did it catch? | True positive rate = 6 / 12 | 50% |
| How often did it incorrectly flag a negative? | False positive rate = 3 / 12 | 25% |

Binary comparisons use the second recorded class. Check its meaning before interpreting results. Multiclass checks treat each class in turn as positive. Regression uses mean absolute error, the average distance from the true value in target units.

Each group is compared with all remaining eligible test rows. In the example the other group caught 12 of 12 positives. The gap is 50% minus 100%, or **−50 percentage points**. Half the actual positives in the first group were missed. Review examples with the data owner and repeat on an independent sample.

## 3. Separate the size of the gap from uncertainty

- The default review threshold is strictly above 10 percentage points for rates, or 10% of the overall mean absolute error for regression. Segment checks highlight higher error. Protected group checks use either direction.
- The 95% range describes uncertainty in one difference. A range crossing zero allows differences in either direction. Wilson intervals describe individual rates. Newcombe combines two Wilson intervals for the difference. Fisher's exact test compares the two event counts and their non-event counts.
- Welch's test allows unequal error variances. For zero estimated standard error only the observed regression gap is available.
- Checking many groups increases the chance of a false alarm. Holm adjustment orders p-values from smallest to largest, multiplies each by the remaining test count, keeps the running maximum and caps at one. For 0.01 and 0.04 the adjusted values are 0.02 and 0.04. The family includes all computed segment and fairness tests, even complementary groups. This can be conservative. The intervals remain individual.
- An adjusted p-value at or below 0.05 warrants follow-up. A larger value leaves uncertainty. Neither outcome proves fairness or bias. These tests assume independent observations. Repeated people, time dependence or choosing groups after seeing results can undermine interpretation.

By default each side needs 20 eligible rows for each metric. A group may qualify for selection rate and lack enough predicted positives for precision. Columns above 30 groups are skipped. The audit budgets 500 class-specific rate attempts across groups and records skipped comparisons.

## 4. Investigate leakage

Leakage means that information unavailable at prediction time may have helped the model. Existing checks include duplicate rows, target copies and unusually high scores.

- For new customers, check how many nonmissing test IDs also occur in training. Repeated customers may be appropriate for a different prediction task.
- For forecasting, check test times at or before the latest training time. Use consistent numeric units or ISO dates interpreted in UTC. Confirm that a strictly later test window is required. Split checks report counts and omit raw IDs and timestamps.
- For classification, leakage.py shuffles training rows with the recorded split seed. Each half predicts the other half using category majorities or missing-value patterns. Unseen values and categories with fewer than three fitting examples count as misses. Average recall gives each class equal weight. A score of at least 95% prompts a timing review. A legitimate predictor can also score highly.
- The screen needs at least five training rows per class and the configured minimum total. Category lookup covers at most 100 distinct values per feature. The column budget is approximately ten million training cells with a minimum of one column. Continuous relationships and combinations of inputs can escape detection.

If a signal appears, check when the value was recorded, review the split and ask the training owner to rerun evaluation with a corrected split or without suspect inputs. Missing checks and errors appear as limitations. The audit leaves the source evaluation intact.

## 5. Reproduce the checks

From the repository root in the configured Python environment run

```powershell
python -m pytest -q backend/tests/test_xai_phase6.py backend/tests/test_xai_diagnostics.py
```

Start with fairness.py for the math, leakage.py for split and training checks, then diagnostics.py for coordination. Schema 7 records the optional column choices. report_language.py, report.py and decision_support.py turn the results into text, actions and cautions. Earlier bundles keep their original rendering rules.
