# Phase 10A — Mathematical reliability

Schema 13 applies to new audits. Use the [team handover](team-handover.md) for trusted inputs. Old report reproduction uses the original presentation rules. It does not correct historical explanations.

## When to rerun a report

Regenerate any previous XGBoost audit that used a custom missing marker such as -999 or zero. Confirm the original configuration with the training owner. A saved booster can lose the wrapper's missing marker. Restore it before predicting or capturing evidence. Training evidence from a previous version may need to be captured again from the original trusted run. Never replace a reference just to force a match.

[The adapter](../../backend/app/pipeline/xai/trees.py) now passes the marker into the contribution calculation. The learner fingerprint binds a custom marker even where all predictions stay unchanged. Without independent source evidence the software cannot recover an unknown training setting.

## What the checks mean

- The strict review rule flags differences above a threshold. Relative rounding differences within 1e-12 of the threshold are treated as equal. Repeated nonmissing IDs in a supplied test entity column cause independent-row group tests and intervals to be withheld. Without suitable IDs, independence remains an assumption. Summary rates describe rows.
- Training sums are screened on every eligible row. A second finding distinguishes sums within a floating-point rounding allowance from exact equality. It accounts for the stored input and target precisions and the addition. Differences between whole numbers are never accepted as rounding. A match prompts a timing review. It does not prove leakage.
- Leading-factor prose omits values at or below one trillionth of the largest importance. A tie at the display cutoff is disclosed. The full numeric values remain available in the original evidence.
- Ranking comparisons split tied places, avoid selecting the entire list and return unavailable for constant rankings. The fixed five-feature study requires five meaningful places in lists longer than five.
- The optional blocks argument to [perturb](../../backend/app/pipeline/xai/faithfulness.py) restricts shuffling to comparable observations. Supply an aligned pandas Series of approved groups with at least two rows each. Select groups before interpreting the results. A blocked comparison preserves only the specified constraint. Classification loss uses the predictor's actual decision.

## Recalculate saved explanations

Use this with a trusted model loaded by its owner, the original prepared partitions, the saved artifact path and the independent reference from training.

```python
from backend.app.pipeline.xai.verification import reproduce_explanations

checks = reproduce_explanations(
    folder, prepared, model=loaded_predictor,
    model_artifact=saved_model_path, trusted_reference=reference,
)
assert checks["explanations_reproduced"]
```

This first verifies the bundle and reference, then recomputes sampling, mappings, prediction labels, global values, retained local contributions and stability. It compares saved values strictly. Even small runtime differences can require investigation. No new report is written. Run times are excluded. This repeats the implementation and cannot by itself prove the underlying formula. The separate [mathematical tests](../../backend/tests/test_xai_phase10a.py) check known answers and enumerate feature combinations on small trees.

## Local validation results

The full backend suite passed 522 tests. Two warnings covered the deprecated XGBoost linear booster in an unsupported-model test. All 80 prior report bundles reproduced, with stored references available for 76.

The custom-marker tests compared all 60 rows for each of two markers with independent feature enumeration. The original -999 example went from 11 mismatches to zero. Separate balanced, single-signal binary and three-class checks passed on all three libraries. Two fresh AutoGluon fits on Concrete matched the independently combined native contribution arrays on all 206 test rows each. One fit weighted two learners and the other assigned all weight to XGBoost.

All 54 primary study fits matched the earlier split, probe IDs, scores and feature rankings. Shuffling leading inputs caused a greater mean prediction change than shuffling bottom or random inputs in 54 of 54 runs. On Concrete, all nine additional model and split combinations reproduced from trusted inputs. Leading inputs also exceeded both comparison groups in all nine age-blocked checks. These observations concern the tested inputs and do not establish cause or deployment suitability.

## Recheck

    .venv/Scripts/python.exe -m pytest -q backend/tests/test_xai_phase10a.py backend/tests/test_xai_mathematics.py backend/tests/test_xai_phase9c.py

Use the [research study](phase-8b.md) with a fresh directory for the six-dataset comparison. Preserve the earlier runs. The original split remains fixed within that comparison. For the additional Concrete sensitivity check, use split seeds 42, 73 and 101, learner seed 42, 128 explained rows and the 78 remaining test rows for perturbations. Compare unrestricted shuffling against blocks defined by pandas.qcut on age_days with three quantiles and duplicate boundaries dropped. Use five repeats and seed 814.
