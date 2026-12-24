# Phase 9B | Do differences appear when we combine groups?

The [Phase 6 checks](phase-6.md) compare one group with the remaining eligible test rows. Schema 10 adds optional pairs of approved columns, missing-label coverage, separate fairness thresholds and signed errors for regression. The training model and saved evaluation stay unchanged.

## 1. A difference hidden by the averages

Imagine two approved columns, each with two categories. The controlled test has 60 rows per combination.

| First | Second | Errors | Error rate |
|---|---|---:|---:|
| A | X | 60 | 100% |
| A | Y | 0 | 0% |
| B | X | 0 | 0% |
| B | Y | 60 | 100% |

A and B each have 60 errors out of 120. X and Y also have 60 errors out of 120. Each individual column shows zero gap. But A together with X has 60 errors in 60 rows. The other three combinations together have 60 in 180. The gap is 100% minus 33.33%, or **+66.67 percentage points**. The comparison uses all other eligible combinations, including those that share one attribute.

## 2. Request only approved comparisons

Use original column names already present in the prepared test inputs. Decide which groups and thresholds matter before looking at the results. This example uses the public UCI Adult research dataset.

```python
from backend.app.pipeline.xai.contracts import Options
from backend.app.pipeline.xai.runner import run_audit

options = Options(
    protected=["sex", "race"],
    intersections=[("sex", "race")],
    minimum_group=20,
    fairness_rate_gap=0.10,
    local=0,
    report_level="standard",
)
folder = run_audit(evaluation_path, prepared, model=fitted_model, options=options)
```

Both columns must appear in protected. Listing them alone runs individual comparisons. Explicitly request each pair, up to five distinct pairs. Reversed duplicates are rejected. No traits are inferred. Avoid adding sensitive information to the model just to run a check. Group labels in supported findings can be sensitive. Review files before sharing. Small-group suppression does not guarantee anonymity.

## 3. Check coverage before interpreting gaps

- For each protected comparison, exclude nulls and blank strings from both sides. A pair requires both labels. A missing second label does not affect a comparison using only the first label. Normalize dataset-specific missing codes such as question marks during authorized preprocessing. The audit cannot guess what these codes mean.
- A missing column or more than 30 observed groups skips that grouping. One skipped check does not invalidate the other groups.
- Each side needs at least minimum_group eligible examples per measure. A group with enough test rows can still have too few actual positives for recall. Withheld comparisons omit group values from the suppression notice. Counts remain available.
- Binary checks use the second recorded class. Multiclass checks examine each class against all other classes. The shared limit of 500 class-specific rate attempts covers individual columns first, then requested pairs in order. Once this budget is insufficient, overall error comparisons continue.
- If no protected columns are supplied, the report states that fairness was not assessed. If predictions are missing or no group qualifies, a zero comparison count gives no assurance of fairness.

## 4. Interpret the numbers

For classification, fairness_rate_gap overrides the general gap for fairness error rates, selection rates, true and false positive rates and precision. A value of 0.10 means ten percentage points. A warning requires an absolute difference strictly above the threshold.

For regression, fairness_mae_gap sets an absolute threshold in target units. For example, use 2.5 to review differences above 2.5 units of mean absolute error. Without this override, the threshold is gap times mean absolute error across eligible rows. Segment thresholds are unchanged.

Mean signed error is the average prediction minus actual value. A prediction of 103 for an actual value of 100 gives +3. A prediction of 97 gives −3. Both absolute errors are 3. Signed errors describe direction and can cancel. Only the absolute error comparison drives regression fairness warnings and statistical tests.

All available segment and fairness tests share one Holm adjustment, including combined groups and complementary comparisons. The 95% ranges describe single comparisons. The tests assume independent observations. Repeated people and post-hoc selection of groups can undermine interpretation. A threshold crossing prompts review of representation, labels and error costs. It cannot prove discrimination. A small gap cannot certify fairness.

## 5. Real-data check

A new XGBoost fit used training seed 42, the [Phase 8B design](phase-8b.md) and 6,513 internal test rows from UCI Adult. The two individual columns and one requested pair produced 66 supported comparisons, including 35 for combined groups. Fifteen comparisons were withheld for low support. These counts cover several measures on the same rows.

Nine combined groups qualified for selection rates. We recalculated all nine gaps directly from predictions. For example, 106 out of 1,726 rows coded Female and White were predicted above $50,000, versus 970 out of 4,787 remaining rows. The difference was 6.14% minus 20.26%, or −14.12 percentage points. These are historical dataset categories and model predictions. Investigate differences in data collection, actual outcomes and false positive and missed case rates before drawing conclusions.

The audit reproduced against its saved training reference and the evaluation bytes stayed unchanged. Four prior Phase 9A bundles also reproduced. This is one split and one model. It does not validate fairness on a new population.

## 6. Run the controlled tests

From the repository root in the configured Python environment, run

```powershell
.venv/Scripts/python.exe -m pytest -q backend/tests/test_xai_phase9b.py
```

See [fairness.py](../../backend/app/pipeline/xai/fairness.py) for eligible rows and rates, [diagnostics.py](../../backend/app/pipeline/xai/diagnostics.py) for error comparisons and [the tests](../../backend/tests/test_xai_phase9b.py) for known answers. Read the standard report for full warnings and the detailed report or explanation.json for individual suppression records.
