# Phase 2 walkthrough — Does the explanation belong to this run?

Two models can both score 90% on 100 examples while getting different rows wrong. Checking accuracy alone cannot tell them apart. We also need a record of the original inputs and predictions. This record is called a reference. A fingerprint is a short value calculated from a particular set of data. We compare fingerprints so the reference does not need to contain the original rows.

## 1. Choose a mode in contracts.py

| Mode | When to use it | Missing original reference |
|---|---|---|
| exploratory | Learning or reviewing an older run | An explanation can complete with a warning |
| verified | The original training evidence is available | The explanation fails and the evaluation remains available |

Both modes reject conflicting supplied evidence. The mode records what was requested. Always read the actual explanation status and the verification findings.

## 2. Capture evidence once at training time

The training owner calls [capture_reference](../../backend/app/pipeline/xai/runner.py) after saving the fitted model and evaluation.json. This helper is available to the training owner. Automatic registration in the training workflow is outside this XAI change.

The following snippets use the original prepared dataset, the selected model, its saved path, and an independent trusted location for the reference. Store the reference outside the model folder to keep the directory fingerprint stable.

```python
from backend.app.pipeline.xai.runner import capture_reference

reference = capture_reference(
    evaluation_path, prepared, model=fitted_predictor, model_artifact=saved_model_path
)
with reference_path.open("x", encoding="utf-8") as stream:
    stream.write(reference.model_dump_json(indent=2))
```

[provenance.py](../../backend/app/pipeline/xai/provenance.py) captures the ordered training and test partitions, targets, column types, category metadata, processing summary, evaluation file, model artifact, native learner and ordered predictions. Classification includes probabilities and class order. The reference also identifies the run and attempt. A reference created later from unknown inputs cannot establish their original identity.

## 3. Reproduce the scores and check the model

The caller loads a trusted predictor. XAI reads the reference independently.

```python
from backend.app.pipeline.xai.contracts import Audit, Options, SourceReference
from backend.app.pipeline.xai.runner import run_audit

reference = SourceReference.model_validate_json(reference_path.read_bytes())
folder = run_audit(
    evaluation_path, prepared, model=loaded_predictor,
    model_artifact=saved_model_path, source_reference=reference,
    options=Options(verification_mode="verified"),
)
audit = Audit.model_validate_json((folder / "explanation.json").read_bytes())
print(audit.status, audit.reason, audit.provenance.predictor_identity)
```

The runner recalculates the selected model's scores and the baseline scores through the existing evaluation code. A regression baseline predicts the average training target. Adding 1,000 to every training target changes that comparison even if the selected model still gives the same predictions. Each metric must have the same name, direction, unit, and defined or undefined state. Numeric comparisons allow an absolute difference of 0.0000001 plus 0.00001 times the magnitude of the original value.

The ordered prediction fingerprint is exact. Changes to versions, hardware or floating point results can require investigation. CatBoost can change its serialized parameter metadata after a reload. We compare its exported tree structure and other fitted state with that parameter block removed, include the objective, and separately check the full original file. A temporary export is removed after fingerprinting. Only selected model settings are displayed.

## 4. Inspect and verify the reports

Open audit.html first. Check the requested mode and the verification message. Then read the warnings. The printable view is audit-print.html. The technical details include the actual source status and learner comparison.

```python
from backend.app.pipeline.xai.verification import verify_bundle

checks = verify_bundle(folder)
if audit.status == "completed":
    checks = verify_bundle(folder, trusted_reference=reference)
print(checks)
```

For schema 3, [report_contracts.py](../../backend/app/pipeline/xai/report_contracts.py) records the baseline, selected model and candidate scores in report-context.json along with the rendering inputs. [verification.py](../../backend/app/pipeline/xai/verification.py) compares these scores against evaluation.json and rebuilds the HTML, printable HTML and Markdown from the evidence. A changed score, warning or displayed example causes a failure even if someone has updated the report checksum. The verifier also checks the importance CSV when generated and verifies chart names, references and checksums. It does not recalculate plot pixels. Older bundles use legacy checks and report reports_reproduced as false.

A failed explanation can still have a correctly rendered report. evaluation_verified means the saved evaluation matches the bundle and its identity checks. metrics_reproduced records the separate scoring check. trusted_reference_checked indicates an independent reference was supplied to the verifier.

## 5. Understand the limits

These checks rely on a trusted original reference. Bundle checksums alone cannot authenticate authorship. A match covers the native learner and the recorded test behavior. It cannot prove how an arbitrary wrapper behaves on unseen rows. The preprocessing fingerprint covers the recorded summary. Supplied profile and route descriptions are reproduced as provided. Keep those inputs free of secrets.

Review [the source tests](../../backend/tests/test_xai_provenance.py) and [the report tests](../../backend/tests/test_xai_artifact_integrity.py) for working examples of successful reloads, changed evidence and edited reports.
