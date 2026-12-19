"""Offline entry point. Never update training state or write to evaluation.json."""

import hashlib
import platform
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

from backend.app.pipeline.evaluation import evaluate_models
from backend.app.pipeline.preprocessing import PreparedDataset
from backend.app.schemas.evaluation import EvaluationArtifact

from .contracts import Audit, Options, SourceReference
from .diagnostics import diagnose
from .provenance import record
from .report import persist
from .trees import Unsupported, explain


def versions():
    result = {"python": platform.python_version()}
    for package in [
        "numpy",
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
        if not X.index.equals(y.index) or not X.index.is_unique:
            raise ValueError("Unaligned rows")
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
        or r.target_column in train
        or not train.columns.equals(test.columns)
        or not train.columns.is_unique
    ):
        raise ValueError("Partition or feature mismatch")


def predictions(a, p, r, model):
    X = p.X_validation_raw
    auto = a.engine == "autogluon.tabular"
    if auto and model.model_best != a.model:
        raise ValueError("Unexpected model")
    if not auto and type(model).__name__ != a.model:
        raise ValueError("Unexpected model")
    pred = np.asarray(model.predict(X)).reshape(-1)
    prob = None
    if r.class_labels is not None:
        classes = list(model.class_labels if auto else model.classes_)
        if classes != r.class_labels:
            raise Unsupported("Class order differs from evaluation")
        prob = np.asarray(model.predict_proba(X))
    check = evaluate_models(
        p,
        selected_model=a.model,
        primary_metric=r.primary_metric,
        predictions={a.model: pred},
        probabilities=None if prob is None else {a.model: prob},
        probability_classes=r.class_labels,
    )
    original = next(entry for entry in r.leaderboard if entry.selected)
    for key, metric in original.metrics.items():
        v = check.leaderboard[0].metrics[key].value
        if v != metric.value and (
            v is None
            or metric.value is None
            or not np.isclose(v, metric.value, rtol=1e-5, atol=1e-7)
        ):
            raise ValueError("Prediction metrics differ")
    return pred, prob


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
    source = path.read_bytes()
    ev = EvaluationArtifact.model_validate_json(source)
    r = ev.result
    opts = options or Options()
    tfm = ev.engine in {"tabpfn", "tabicl"}
    method = (
        "MATLAB"
        if tfm
        else "TreeSHAP"
        if ev.engine in {"autogluon.tabular", "xgboost", "lightgbm", "catboost"}
        else "none"
    )
    a = Audit(
        run_id=ev.run_id,
        attempt_id=ev.attempt_id,
        model=r.selected_model,
        engine=ev.engine,
        method=method,
        versions=versions(),
        seed=r.split.random_state,
        options=opts,
        created_utc=datetime.now(timezone.utc).isoformat(),
        split_hash=r.split.row_indices_sha256,
        evaluation_sha256=hashlib.sha256(source).hexdigest(),
    )
    a.limitations.append(
        "Exploratory signals only. Group differences and correlations do not establish bias, causation or leakage."
    )
    if not profile or not route:
        a.limitations.append(
            "Missing profile or route context is shown as unavailable."
        )
    summary = None
    try:
        if len(r.class_labels or []) > opts.max_outputs:
            raise Unsupported(
                "Class count exceeds max_outputs; increase the limit explicitly."
            )
        if (
            len(prepared.X_train_raw) + len(prepared.X_validation_raw)
            > opts.max_source_rows
        ):
            raise Unsupported(
                "Source row limit exceeded; increase max_source_rows explicitly."
            )
        if len(prepared.X_validation_raw) > opts.max_evaluation_rows:
            raise Unsupported(
                "Final-test row limit exceeded; increase max_evaluation_rows explicitly."
            )
        if prepared.X_train_raw.shape[1] > opts.max_features:
            raise Unsupported(
                "Feature limit exceeded; increase max_features explicitly."
            )
        values = (
            min(opts.sample, len(prepared.X_validation_raw))
            * prepared.X_train_raw.shape[1]
            * max(1, len(r.class_labels or []))
        )
        if values > opts.max_contribution_values:
            raise Unsupported(
                "Contribution budget exceeded; reduce sample size or raise the budget explicitly."
            )
        if path.parent.parent.name == "attempts" and (
            path.parent.name != str(ev.attempt_id)
            or path.parents[2].name != str(ev.run_id)
        ):
            raise ValueError("Identity mismatch")
        verify(a, prepared, r)
        record(a, prepared, model_artifact, source_reference)
        summary = prepared.summary.model_dump(mode="json")
        train, test = prepared.X_train_raw, prepared.X_validation_raw
        reference = train.sample(
            n=min(opts.background, len(train)), random_state=a.seed
        )
        a.training_reference_indices = reference.index.tolist()
        pred = prob = None
        if model is not None:
            try:
                pred, prob = predictions(a, prepared, r, model)
            except Unsupported as exc:
                a.status = "unsupported"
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
        try:
            diagnose(a, prepared, reference, pred, r.class_labels)
        except Exception as exc:  # noqa: BLE001 - isolate optional diagnostics and predictor failures
            a.limitations.append(f"Diagnostics incomplete ({type(exc).__name__}).")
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
            positions = np.random.default_rng(a.seed).choice(
                len(test), min(opts.sample, len(test)), replace=False
            )
            X = test.iloc[positions]
            a.explained_indices = X.index.tolist()
            a.limitations.append(
                "Native TreeSHAP uses fitted tree path counts. Training reference rows are for duplicate screening only. Uniform samples can miss rare groups."
            )
            explain(
                a,
                model,
                X,
                (prob if prob is not None else pred)[positions],
                r.class_labels,
            )
    except Unsupported as exc:
        a.status = "unsupported"
        a.reason = str(exc)
    except ImportError:
        a.reason = "Missing optional model dependency."
    except Exception as exc:  # noqa: BLE001 - isolate optional diagnostics and predictor failures
        a.status = "failed"
        a.reason = f"Input verification or explanation failed ({type(exc).__name__})."
    return persist(
        path.parent,
        a,
        ev,
        summary,
        profile,
        route,
        features=prepared.X_validation_raw if summary else None,
        target=prepared.y_train if summary and r.class_labels is not None else None,
        plots=plots,
    )
