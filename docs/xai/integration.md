# Integration with the training and backend owners

Call the XAI module after evaluation.json has been persisted and the training transaction has completed. Keep artifact registration outside the training/evaluation status transaction. The module returns a fresh directory containing reports and JSON. It does not create API routes or alter database run state.

    from backend.app.pipeline.xai.runner import run_audit
    from backend.app.pipeline.xai.contracts import Options

    folder = run_audit(
        evaluation_path, prepared, model=fitted_predictor,
        options=Options(sample=200, local=10),
        model_artifact=saved_model_path,
        plots=True,
    )

For a new CSV, the integration.py helper reads the recorded target, task, seed and split size, then calls the existing preprocessing code.

    from backend.app.pipeline.xai.integration import audit_csv
    folder = audit_csv(evaluation_path, csv_path, model=fitted_predictor)

Use the exact data types and categorical preparation used for training. If CSV reconstruction changes the data schema, do not change fingerprints to force a match. Resolve the preprocessing difference. The caller supplies a fitted predictor loaded from its trusted model artifact. This helper never loads pickles or downloads weights.

## Stronger source identity

For verified mode the training owner should capture a full reference once the original model and evaluation are saved. Use a separate trusted location outside the model directory. See the [walkthrough](phase-2.md).

    from backend.app.pipeline.xai.runner import capture_reference

    reference = capture_reference(
        evaluation_path, prepared, model=fitted_predictor,
        model_artifact=saved_model_path,
    )

Persist that reference alongside the training attempt before XAI. Later pass it as source_reference=reference to run_audit or audit_csv. Reference values computed retrospectively from supplied inputs cannot establish their original training identity.

Fingerprints include ordered features, data types, row indices, targets and partition values, plus model artifact names and bytes. Directory artifacts are streamed in deterministic path order. Symlinks and empty directories are rejected. These are functional fingerprints, not signed authenticity proofs. Keep library versions fixed for reproducibility.

The result separately reports source_status and predictor_identity. artifacts_verified means the dataset and disk model artifact match the supplied references. learner_and_predictions_matched also requires matching fitted learner state, processing summary, evaluation bytes and ordered predictions. Older two-fingerprint references work in exploratory mode only. The caller is responsible for loading the trusted artifact.

## Failure behavior

unsupported identifies an unsupported estimator, class alignment or input budget. unavailable identifies missing optional dependencies. failed identifies invalid provenance or execution failures. MATLAB remains unavailable regardless of prediction success until its actual adapter is implemented and tested.

Malformed evaluation JSON and filesystem failures may raise exceptions instead of producing a report. The caller must catch these at the independent XAI task boundary and retain the original evaluation. Chart failures preserve explanation status and append a chart limitation.

Register the returned directory as the explanation/report artifact through the teammate's existing artifact interface. Apply the same access rules as source data because reports include row indices and user-selected group values. Do not expose arbitrary local filesystem paths in public routes.
