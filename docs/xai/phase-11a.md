# Phase 11A — Private what-if checks

Use a verified tree bundle with individual examples included in the standard or detailed report. Keep the training owner's reference separately. Never load an untrusted model. A scenario does not change a model, report, data file or evaluation.

```python
from backend.app.pipeline.xai.scenarios import Search, simulate

request = Search(case=0, choices={"age_days":[7,28,90]},
                 immutable=["cement"], target_min=35)
result = simulate(folder, prepared, model=fitted,
                  model_artifact=artifact, trusted_reference=reference,
                  request=request, feasible=lambda row: 1 <= row["age_days"] <= 365)
print(result.explain())
```

The example assumes those input names, units and an appropriate rule. Confirm them for your own dataset. Use target_class for a class, or inclusive target_min or target_max bounds for regression. Case zero is the first displayed example. Only declared inputs can change. The module rejects requested protected, unavailable, time, entity and immutable inputs. Declare every restriction explicitly. Training ranges and known category checks cannot capture domain constraints, so supply a trusted function that returns True only for permitted combinations.

The function verifies the saved explanation with the model, then tests up to 256 combinations including the original. The closest result minimizes the number of changed inputs on that grid. It does not minimize effort or cost. Tests of a single input appear in the tested list. Ties follow enumeration order. No match is limited to those combinations. Neither causation nor a real-world benefit follows.

Treat the result as private, including choices and example position. The structured object can be serialized using model_dump_json. Preserve your constraint policy separately. This helper does not publish or append files to the audited bundle. Run `python -m pytest backend/tests/test_xai_phase11a.py` to check model replay, constraints and direct predictions.
