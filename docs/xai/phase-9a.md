# Phase 9A | Could the inputs reveal the answer?

A model can get a good score by using information that will only exist later. Before trusting a score, write down the moment when the prediction must be made. Ask which fields are available at that moment.

## 1. Tell the audit about late inputs

For a bank choosing whom to call, the duration of the upcoming call is unknown. After the call, the same column may be legitimate. The audit cannot infer this from the column name.

```python
from backend.app.pipeline.xai.contracts import Options
from backend.app.pipeline.xai.runner import run_audit

options = Options(unavailable_at_prediction=["duration"], local=0)
folder = run_audit(evaluation_path, prepared, model=fitted_model, options=options)
```

Use the original, case-sensitive training column names. Only supply names, never customer values or credentials. Names are saved in the audit.

- Omitting the list means timing information is unknown. The check is skipped.
- An empty list records an explicit declaration of no known late inputs.
- A matching name produces a warning, even if other names are absent. An absent name can mean the column was removed or spelled differently. The audit marks coverage as partial.

Review the inputs with the data owner, remove unavailable columns before fitting, then retrain and evaluate on independent data. The audit itself leaves the model, inputs and evaluation unchanged.

## 2. Check the arithmetic

For hourly bike rentals, 7 casual rentals plus 13 registered rentals give 20 total rentals. If the target is the total and both counts come from the same hour, the answer can be calculated from the inputs.

[leakage.py](../../backend/app/pipeline/xai/leakage.py) tests each eligible pair on every training row. It uses exact equality after conversion to float64. One mismatch disqualifies the pair. No test labels or model predictions enter the sum check. A match is a reason to investigate. It cannot prove the fields were unavailable.

For n rows and p numeric inputs, the upper bound is n × p × (p − 1) / 2 row comparisons. With 13 numeric inputs and 6,916 rows this is 539,448 comparisons. The audit checks the budget before scanning. It never accepts a match on a sample.

- At least 20 aligned training rows, a varying numeric target and 2 to 32 numeric inputs are required. Boolean and text columns are excluded.
- The default maximum is 10 million row comparisons. Lower max_pair_cells to reduce work or set it to zero to skip the scan.
- Constant columns do not participate. Missing, infinite or very large values (absolute value above 2 to the power 52) exclude an input and limit coverage. An invalid target prevents the check.
- Rounding, approximate sums, differences, ratios, text-encoded numbers and combinations of three or more inputs are outside this check. The report shows at most three matching pairs and the total count.

## 3. Read the evidence

Schema 9 adds input_checks to explanation.json. The availability and pair_sum records contain status, detail, checked and matches. Counts refer to supplied names or eligible pairs respectively. An empty record set means the audit did not reach these diagnostics. Existing reports keep their original schema and findings.

| Status | Meaning |
|---|---|
| completed | The check ran within the stated scope. Look at matches for the result. |
| partial | Some inputs could not be assessed. Review the coverage note. |
| skipped | Requirements were unmet or the work limit was exceeded. |
| failed | The check encountered an error. Other checks can still run. |

The screen, print and Markdown reports show the coverage and provide actions for findings. A short summary limits the number of warnings. Use the standard or detailed report for the full list. Zero matches cannot rule out leakage.

## 4. Real-data validation

We trained four XGBoost models using the [Phase 8B design](phase-8b.md), training seed 42 and the pinned [Phase 8A sources](dataset-sources.md). Each pair used the same internal split. We declared duration unavailable in both Bank runs and supplied no timing list for Bikes.

| Training inputs | Training rows | Standard audit result | Internal score |
|---|---:|---|---:|
| Bank without duration | 36,168 | No late input present. Declared name absent. | ROC-AUC 0.7879 |
| Bank with duration | 36,168 | Flagged duration | ROC-AUC 0.9098 |
| Bikes without components | 6,916 | No matches among 55 pairs | RMSE 69.71 |
| Bikes with both components | 6,916 | Found casual + registered among 78 pairs | RMSE 10.16 |

The restored scores are deliberately contaminated. Exclude them from model selection. The Bank run without duration separately flagged five test rows with training feature matches. These matches warrant review even though the timing problem was removed.

For each new audit we verified its bundle against the training reference, compared the evaluation bytes before and after, and checked the expected warning in all three report formats. Four corresponding older Phase 8B bundles also reproduced. The [historical comparison](phase-8b-results.md) describes the earlier screen. Rebuilding those experiments with the new code can produce different diagnostic flags.

## 5. Repeat the checks

From the repository root, run the offline synthetic tests in the configured project environment.

```powershell
.venv/Scripts/python.exe -m pytest -q backend/tests/test_xai_phase9a.py
```

To repeat the four diagnostic comparisons without fitting models, use the original Phase 8A archive directory in Python.

```python
from pathlib import Path
from backend.app.pipeline.xai.research_controls import restored_inputs, screen
from backend.app.pipeline.xai.research_study import prepare

source = Path.home() / "AutoML-research" / "phase8a"
for name in ("bank", "bike"):
    clean, restored, info, _ = restored_inputs(source, name)
    bank = name == "bank"
    key = "late_inputs" if bank else "exact_sum_pairs"
    for expected, frame in enumerate((clean, restored)):
        prepared, _ = prepare(frame, info)
        flags = screen(
            prepared,
            [0, 1] if bank else None,
            unavailable_at_prediction=["duration"] if bank else None,
        )
        assert sum(f["measures"].get(key, 0) for f in flags) == expected
```
