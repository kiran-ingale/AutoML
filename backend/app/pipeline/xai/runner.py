"""Offline entry point. Never update training state or write to evaluation.json."""

import hashlib
import platform
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd

from backend.app.pipeline.evaluation import evaluate_models
from backend.app.pipeline.preprocessing import PreparedDataset
from backend.app.schemas.evaluation import EvaluationArtifact

from .autogluon_adapter import AutoPlan
from .capabilities import Unsupported, inspect_tree
from .contracts import Audit, Options, Performance, SourceReference
from .diagnostics import diagnose
from .input_validation import AlignmentError, check_limits, check_prepared
from .performance import AnalysisTimeout, Timer, sample_limit
from .provenance import EvidenceError, learner_evidence, prediction_fingerprint, record
from .report import persist
from .sampling import select_rows
from .stability import check_stability
from .trees import explain, resolve


def versions():
    result = {"python": platform.python_version()}
    for package in [
        "numpy",
        "scipy",
        "pandas",
        "scikit-learn",
        "autogluon.tabular",
        "lightgbm",
        "catboost",
        "xgboost",
        "tabpfn",
        "tabicl",
        "shap",
        "matplotlib",
        "pillow",
    ]:
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            pass
    return result


def verify(a, p, r):
    train, test = p.X_train_raw, p.X_validation_raw
    digest = hashlib.sha256()
    for X, y in [(train, p.y_train), (test, p.y_validation)]:
        for index in (X.index, y.index):
            if (
                not pd.api.types.is_integer_dtype(index.dtype)
                or index.hasnans
                or (len(index) and int(index.max()) >= 2**63)
            ):
                raise Unsupported("Row IDs must be signed 64-bit compatible integers")
        if not X.index.equals(y.index) or not X.index.is_unique:
            raise AlignmentError("Missing, repeated or misaligned row IDs")
        digest.update(len(y).to_bytes(8, "little"))
        digest.update(np.asarray(y.index, dtype="<i8").tobytes())
    if (
        digest.hexdigest() != a.split_hash
        or train.index.intersection(test.index).size
        or len(train) != r.split.training_rows
        or len(test) != r.split.test_rows
        or p.summary.holdout_role != "final_test"
        or p.summary.target_column != r.target_column
        or p.summary.task_type != r.task_type
        or p.summary.random_state != r.split.random_state
        or p.summary.split_method != r.split.method
        or p.summary.test_size != r.split.test_size
        or r.target_column in train
        or not train.columns.equals(test.columns)
        or not train.columns.is_unique
    ):
        raise AlignmentError("Partition or feature mismatch")
    if r.task_type == "classification":
        labels = r.class_labels
        if not labels or len(labels) < 2 or len(set(labels)) != len(labels):
            raise AlignmentError("Missing or repeated evaluation classes")
        if r.positive_class != (
            labels[1] if len(labels) == 2 else None
        ) or r.averaging != ("binary" if len(labels) == 2 else "macro"):
            raise AlignmentError("Inconsistent positive class or averaging method")
    elif any(v is not None for v in (r.class_labels, r.averaging, r.positive_class)):
        raise AlignmentError("Regression evaluation includes classification metadata")


def aligned_values(values, index, labels=None):
    """Preserve pandas labels until row and class order have been checked."""
    if isinstance(values, (pd.Series, pd.DataFrame)) and (
        not values.index.equals(index) or values.index.dtype != index.dtype
    ):
        raise AlignmentError("Prediction row IDs or order differ from the test data")
    data = np.asarray(values)
    n = len(index)
    if labels is None:
        if data.shape not in {(n,), (n, 1)}:
            raise AlignmentError("Expected one prediction per test row")
        return data.reshape(n)
    if isinstance(values, pd.DataFrame) and list(values.columns) != labels:
        raise AlignmentError(
            "Probability columns differ from the evaluation class order"
        )
    if data.shape != (n, len(labels)):
        raise AlignmentError("Expected a probability for each test row and class")
    data = data.astype(float)
    if (
        not np.isfinite(data).all()
        or (data < 0).any()
        or (data > 1).any()
        or not np.allclose(data.sum(axis=1), 1, atol=1e-6, rtol=1e-5)
    ):
        raise AlignmentError("Invalid probability values or row totals")
    return data


def predictions(a, p, r, model):
    X = p.X_validation_raw
    auto = a.engine == "autogluon.tabular"
    if auto and model.model_best != a.model:
        raise ValueError("Unexpected model")
    if not auto and type(model).__name__ != a.model:
        raise ValueError("Unexpected model")
    if not auto and a.method == "TreeSHAP" and type(model).__name__ == "Booster":
        raise Unsupported(
            "Direct native Booster requires a verified prediction adapter"
        )
    pred = aligned_values(model.predict(X), X.index)
    prob = None
    if r.class_labels is not None:
        classes = list(model.class_labels if auto else model.classes_)
        if classes != r.class_labels:
            raise Unsupported("Class order differs from evaluation")
        prob = aligned_values(model.predict_proba(X), X.index, r.class_labels)
    provenance = a.provenance
    provenance.predictions_sha256 = prediction_fingerprint(
        X.index, r.class_labels, pred, prob
    )
    if provenance.reference and provenance.reference.predictions_sha256 not in (
        None,
        provenance.predictions_sha256,
    ):
        provenance.source_status = "mismatch"
        provenance.detail = (
            "Ordered predictions or probabilities differ from the training reference."
        )
        raise EvidenceError(provenance.detail)
    check = evaluate_models(
        p,
        selected_model=a.model,
        primary_metric=r.primary_metric,
        predictions={a.model: pred},
        probabilities=None if prob is None else {a.model: prob},
        probability_classes=r.class_labels,
    )
    if check.class_labels != r.class_labels:
        raise AlignmentError("Training labels differ from evaluation")
    original = next(entry for entry in r.leaderboard if entry.selected)
    compare_scores(original, check.leaderboard[0], "Selected model")
    compare_scores(r.baseline, check.baseline, "Baseline")
    provenance.metrics_reproduced = True
    return pred, prob


def compare_scores(original, reproduced, role):
    if (
        original.model != reproduced.model
        or original.metrics.keys() != reproduced.metrics.keys()
        or original.warnings != reproduced.warnings
    ):
        raise AlignmentError(f"{role} name, metrics or warnings differ from evaluation")
    for key, metric in original.metrics.items():
        current = reproduced.metrics[key]
        if (metric.unit, metric.direction) != (current.unit, current.direction):
            raise AlignmentError(
                f"{role} {key} unit or direction differs from evaluation"
            )
        v = current.value
        if v != metric.value and (
            v is None
            or metric.value is None
            or not np.isclose(v, metric.value, rtol=1e-5, atol=1e-7)
        ):
            raise AlignmentError(f"{role} {key} differs from evaluation")


def capture_reference(
    evaluation_path, prepared, *, model, model_artifact
) -> SourceReference:
    """Called by the training owner with the original inputs at evaluation time."""
    source = Path(evaluation_path).read_bytes()
    ev = EvaluationArtifact.model_validate_json(source)
    audit = _new_audit(ev, source, Options())
    if audit.method != "TreeSHAP":
        raise Unsupported("Training references currently support the tree path only")
    verify(audit, prepared, ev.result)
    record(audit, prepared, model_artifact)
    predictions(audit, prepared, ev.result, model)
    tree, _ = resolve(
        model,
        prepared.X_validation_raw.iloc[:1],
        audit.engine,
        audit.model,
        ev.result.class_labels,
    )
    if isinstance(tree, AutoPlan):
        audit.provenance.learner_sha256, _ = tree.evidence()
    else:
        spec = inspect_tree(tree, audit.engine, ev.result.class_labels)
        audit.provenance.learner_sha256, _ = learner_evidence(tree, spec.library)
    return audit.current_reference()


def _new_audit(ev, source, opts):
    if opts.individual_examples == "exclude":
        opts = opts.model_copy(update={"local": 0})
    r = ev.result
    tfm = ev.engine in {"tabpfn", "tabicl"}
    method = (
        "MATLAB"
        if tfm
        else "TreeSHAP"
        if ev.engine in {"autogluon.tabular", "xgboost", "lightgbm", "catboost"}
        else "none"
    )
    return Audit(
        run_id=ev.run_id,
        attempt_id=ev.attempt_id,
        model=r.selected_model,
        engine=ev.engine,
        method=method,
        reason="Explanation pending.",
        versions=versions(),
        seed=r.split.random_state,
        options=opts,
        created_utc=datetime.now(timezone.utc).isoformat(),
        split_hash=r.split.row_indices_sha256,
        evaluation_sha256=hashlib.sha256(source).hexdigest(),
    )


def run_audit(
    evaluation_path: Path,
    prepared: PreparedDataset,
    *,
    model=None,
    options: Options | None = None,
    plots: bool = False,
    profile: dict | None = None,
    route: dict | None = None,
    model_artifact: Path | None = None,
    source_reference: SourceReference | None = None,
) -> Path:
    """Use the exact run's prepared data and trusted fitted predictor. Return a fresh report directory."""
    path = Path(evaluation_path)
    a, ev, summary = _calculate(
        path, prepared, model, options, profile, route, model_artifact, source_reference
    )
    return persist(
        path.parent,
        a,
        ev,
        summary,
        profile,
        route,
        features=prepared.X_validation_raw if summary else None,
        target=prepared.y_train
        if summary and ev.result.class_labels is not None
        else None,
        plots=plots,
    )


def _calculate(
    evaluation_path,
    prepared,
    model,
    options,
    profile,
    route,
    model_artifact,
    source_reference,
    *,
    legacy_stability=False,
):
    path = Path(evaluation_path)
    source = path.read_bytes()
    ev = EvaluationArtifact.model_validate_json(source)
    opts = options or Options()
    a = _new_audit(ev, source, opts)
    if legacy_stability:
        a.schema_version = 14
    opts = a.options
    a.performance = Performance(sample_limit=opts.sample)
    timer = Timer(a.performance, opts.max_analysis_seconds)
    r, method = ev.result, a.method
    tfm = method == "MATLAB"
    a.limitations.append(
        "Exploratory signals only. Group differences and correlations do not establish bias, causation or leakage."
    )
    if not profile or not route:
        a.limitations.append(
            "Missing profile or route context is shown as unavailable."
        )
    summary = None
    try:
        with timer.stage("validation"):
            train, test = prepared.X_train_raw, prepared.X_validation_raw
            check_limits(
                opts,
                r,
                max(prepared.summary.original_rows, len(train) + len(test)),
                max(
                    prepared.summary.input_feature_count, train.shape[1], test.shape[1]
                ),
            )
            if path.parent.parent.name == "attempts" and (
                path.parent.name != str(ev.attempt_id)
                or path.parents[2].name != str(ev.run_id)
            ):
                raise ValueError("Identity mismatch")
            verify(a, prepared, r)
            a.limitations.extend(check_prepared(prepared, r))
            record(a, prepared, model_artifact, source_reference)
            summary = prepared.summary.model_dump(mode="json")
            reference = train.sample(
                n=min(opts.background, len(train)), random_state=a.seed
            )
            a.training_reference_indices = reference.index.tolist()
        pred = prob = None
        timer.check()
        if model is not None:
            try:
                with timer.stage("prediction"):
                    pred, prob = predictions(a, prepared, r, model)
            except AnalysisTimeout:
                raise
            except Unsupported as exc:
                a.status = "unsupported"
                a.reason = str(exc)
            except (AlignmentError, EvidenceError) as exc:
                a.status = "failed"
                a.reason = str(exc)
            except ImportError:
                a.status = "unavailable"
                a.reason = "Missing optional prediction dependency."
            except Exception as exc:  # noqa: BLE001 - isolate optional diagnostics and predictor failures
                a.status = "failed"
                a.reason = f"Prediction verification failed ({type(exc).__name__})."
                a.limitations.append(
                    f"Predictor or evaluation match not verified ({type(exc).__name__})."
                )
        timer.check()
        try:
            with timer.stage("diagnostics"):
                diagnose(a, prepared, reference, pred, r.class_labels, timer=timer)
        except AnalysisTimeout:
            raise
        except Exception as exc:  # noqa: BLE001 - isolate optional diagnostics and predictor failures
            a.limitations.append(f"Diagnostics incomplete ({type(exc).__name__}).")
        if opts.calibration_by_group and not tfm:
            try:
                from .calibration import calculate

                calculate(
                    a, test, prepared.y_validation, pred, prob, r.class_labels, timer
                )
            except AnalysisTimeout:
                raise
            except Exception as exc:  # noqa: BLE001 - optional comparison
                a.limitations.append(
                    f"Group calibration unavailable ({type(exc).__name__})."
                )
        if opts.column_limit:
            try:
                from .quality import inspect_inputs

                inspect_inputs(a, prepared, timer)
            except AnalysisTimeout:
                raise
            except Exception as exc:  # noqa: BLE001 - optional dictionary
                a.limitations.append(
                    f"Column review incomplete ({type(exc).__name__})."
                )
        if pred is not None and opts.error_charts and not tfm:
            try:
                from .error_charts import collect

                chart = collect(r, prepared.y_validation, pred, prob)
                chart.validate_against(r)
                a.error_chart = chart
            except Exception as exc:  # noqa: BLE001 - optional charts must not invalidate verified predictions
                a.limitations.append(
                    f"Error chart unavailable ({type(exc).__name__}). Check test size, class count and probability support."
                )
        if tfm:
            a.reason = "MATLAB adapter pending licensed runtime and Engine verification. No fallback used."
        elif method == "none":
            raise Unsupported("Unsupported engine")
        elif model is None:
            a.reason = "No fitted predictor supplied."
        elif pred is None:
            if not a.reason:
                a.status = "failed"
                a.reason = "Predictor verification failed."
        else:
            timer.check()
            with timer.stage("sampling"):
                width = test.shape[1]
                if (
                    opts.adaptive_sample
                    and opts.sampling != "full"
                    and method == "TreeSHAP"
                ):
                    _, transformed = resolve(
                        model, test.iloc[:1], a.engine, a.model, r.class_labels
                    )
                    width = max(width, transformed.shape[1])
                limit = sample_limit(opts, width, r.class_labels, len(test))
                a.performance.sample_limit = limit
                if limit < opts.sample:
                    a.limitations.append(
                        f"Resource limits reduced the sample request from {opts.sample} to {limit} rows. Review coverage before relying on rankings."
                    )
                positions, a.sampling = select_rows(
                    opts.model_copy(update={"sample": limit}),
                    a.seed,
                    test,
                    prepared.y_validation,
                    pred,
                    prob,
                    r.class_labels,
                )
                X = test.iloc[positions]
            with timer.stage("explanation"):
                contributions = explain(
                    a,
                    model,
                    X,
                    (prob if prob is not None else pred)[positions],
                    r.class_labels,
                    a.sampling.weights,
                    timer,
                )
            with timer.stage("stability"):
                a.stability = check_stability(a, contributions, test)
            if r.class_labels:
                names = {label: str(label) for label in r.class_labels}
                a.predicted_labels = [
                    names[value] for value in pred[positions[: opts.local]].tolist()
                ]
            if opts.include_outcomes:
                from .cases import outcomes

                a.local_outcomes = outcomes(a, prepared, r)
            del contributions
            a.limitations.append(
                "Native TreeSHAP uses fitted tree path counts. Training reference rows are for duplicate screening only."
            )
            # Recheck the assembled result while failures can still be isolated.
            a = Audit.model_validate(a.model_dump())
            a.check_evaluation_labels(r.class_labels)
    except AnalysisTimeout as exc:
        a.status = "unavailable"
        a.reason = str(exc)
    except Unsupported as exc:
        a.status = "unsupported"
        a.reason = str(exc)
    except ImportError:
        a.reason = "Missing optional model dependency."
    except (AlignmentError, EvidenceError) as exc:
        a.status = "failed"
        a.reason = str(exc)
    except Exception as exc:  # noqa: BLE001 - isolate optional diagnostics and predictor failures
        a.status = "failed"
        a.reason = f"Input verification or explanation failed ({type(exc).__name__})."
    if a.status != "completed":
        a.outputs = []
        a.explained_indices = []
        a.sampling = None
        a.stability = None
        a.predicted_labels = []
        a.local_outcomes = []
    return a, ev, summary
