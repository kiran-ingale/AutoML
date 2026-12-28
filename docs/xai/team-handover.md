# XAI team handover

## 1. Prepare the environment

Use a separate environment. Install [requirements-xai.txt](../../requirements-xai.txt), which includes the project requirements. Follow the existing project configuration for imports. See [tested package versions](environment-freeze.txt). The offline runner needs no database connection. Keep models, credentials, raw data and generated reports outside version control.

Run the [first example](README.md#run-a-first-example) before working with real data. Read [model and input compatibility](supported-inputs.md) before promising an explanation.

## 2. Keep the original training evidence

The training owner saves the model and the evaluation owner saves evaluation.json. Keep the original prepared split, feature order, preprocessing record and model. Do not split the dataset a second time. Follow the [capture_reference instructions](phase-2.md) while the original evidence is available. Keep the reference outside the model directory in a separate trusted location.

## 3. Generate an audit

This example assumes the caller has the original paths, prepared data and a trusted reloaded model. Pass only approved group columns and any verified purpose, route rationale and exclusions. Never infer a protected attribute.

```python
from backend.app.pipeline.xai.contracts import Audit, Options, SourceReference
from backend.app.pipeline.xai.runner import run_audit
from backend.app.pipeline.xai.verification import verify_bundle

reference = SourceReference.model_validate_json(reference_path.read_bytes())
folder = run_audit(
    evaluation_path, prepared, model=loaded_predictor,
    model_artifact=saved_model_path, source_reference=reference,
    options=Options(verification_mode="verified", individual_examples="exclude",
                    report_level="standard"),
    plots=True,
)
audit = Audit.model_validate_json((folder / "explanation.json").read_bytes())
checks = verify_bundle(folder, trusted_reference=reference)
print(audit.status, audit.reason, audit.limitations, checks)
```

## 4. Decide what can be used

- Keep evaluation.json available independently. If the call raises, handle the audit error separately. Check file permissions and input validity before retrying. Never overwrite the evaluation to make verification pass.
- If the explanation is unsupported, check the model family, ensemble members and feature mapping. If unavailable, check dependencies and source evidence. If failed, investigate prediction and identity mismatches first.
- For a completed explanation, check reports_reproduced and trusted_reference_checked, the selected split, warnings, sample coverage and residuals. A matching report can still describe an unsuccessful explanation.
- Read audit.html for review, audit-print.html for printing and audit.md for plain text. Keep the original folder intact. Use the [limited export](phase-9e.md) for a separate review copy.
- The calling team owns authorization, infrastructure timeouts, storage policy and delivery. This offline workflow makes no API, database or frontend changes.
