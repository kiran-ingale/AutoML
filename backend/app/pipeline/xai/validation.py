"""Reproducible small dataset experiments. Run as a module."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
from xgboost import XGBClassifier, XGBRegressor

from backend.app.pipeline.evaluation import evaluate_models
from backend.app.pipeline.preprocessing import prepare_dataset
from backend.app.schemas.evaluation import EvaluationArtifact

from .contracts import Audit, Options
from .experiments import BUILTIN, EXTERNAL, SYNTHETIC, experiment, named_pipeline
from .runner import run_audit
from .stability import compare_ranks
from .trees import explain
from .verification import verify_bundle


def stability(audit, model, X, labels, repeats=3):
    """Vary explanation samples only. Keep fitted model and train/test split fixed."""
    results = []
    n = min(audit.options.sample, max(2, len(X) // 2))
    for seed in range(repeats):
        frame = X.sample(n=min(n, len(X)), random_state=seed)
        predictions = np.asarray(
            model.predict_proba(frame) if labels else model.predict(frame)
        )
        current = audit.model_copy(deep=True)
        current.sampling = None
        current.stability = None
        current.options.local = 0
        explain(current, model, frame, predictions, labels)
        results.append(current)
    comparisons = []
    for output_index, output in enumerate(audit.outputs):
        names = list(output.importance)
        for i in range(1, repeats):
            a = np.array(
                [results[0].outputs[output_index].importance[c] for c in names]
            )
            b = np.array(
                [results[i].outputs[output_index].importance[c] for c in names]
            )
            k = min(audit.options.stability_top_k, len(a) // 2)
            corr = overlap = None
            if k:
                rho, shared, _ = compare_ranks(a, b[None, :], k)
                if np.isfinite(rho[0]):
                    corr, overlap = float(rho[0]), float(shared[0])
            comparisons.append(
                {
                    "output": output.label,
                    "seeds": [0, i],
                    "spearman": corr,
                    "top_k": k,
                    "top_features_overlap": overlap,
                }
            )
    return {
        "sample_rows": min(n, len(X)),
        "repeats": repeats,
        "comparisons": comparisons,
        "limitation": "Sampling sensitivity only; no model retraining or uncertainty guarantee. Null correlations indicate constant ranks.",
    }


def validate_dataset(root, name, engine="xgboost", data_dir=None, plots=True):
    df, target, labels, source = experiment(name, data_dir)
    original_names = {c.replace(" ", "_"): c for c in df.columns}
    df.columns = list(original_names)
    df["target"] = target
    classification = labels is not None
    p = prepare_dataset(
        df,
        target_column="target",
        task_type="classification" if classification else "regression",
    )
    if engine == "xgboost":
        model = (XGBClassifier if classification else XGBRegressor)(
            n_estimators=40, max_depth=3, n_jobs=1, random_state=42
        )
    elif engine == "lightgbm":
        from lightgbm import LGBMClassifier, LGBMRegressor

        model = (LGBMClassifier if classification else LGBMRegressor)(
            n_estimators=40, max_depth=3, n_jobs=1, random_state=42, verbosity=-1
        )
    elif engine == "catboost":
        from catboost import CatBoostClassifier, CatBoostRegressor

        model = (CatBoostClassifier if classification else CatBoostRegressor)(
            iterations=40,
            depth=3,
            thread_count=1,
            random_seed=42,
            verbose=False,
            allow_writing_files=False,
        )
    else:
        raise ValueError("Unknown validation engine")
    model = named_pipeline(model, p)
    model.fit(p.X_train_raw, p.y_train)
    X = p.X_validation_raw
    selected = type(model).__name__
    result = evaluate_models(
        p,
        selected_model=selected,
        primary_metric="accuracy" if classification else "root_mean_squared_error",
        predictions={selected: np.asarray(model.predict(X)).reshape(-1)},
        probabilities={selected: model.predict_proba(X)} if classification else None,
        probability_classes=model.classes_ if classification else None,
    )
    folder = root / f"{name}_{engine}"
    folder.mkdir()
    ev = EvaluationArtifact(
        run_id=uuid4(), attempt_id=uuid4(), engine=engine, result=result
    )
    path = folder / "evaluation.json"
    path.write_text(ev.model_dump_json(indent=2), encoding="utf-8")
    groups = ["sex"] if name == "diabetes" else []
    segments = (
        ["segment"]
        if name in SYNTHETIC
        else ["pclass"]
        if name == "titanic"
        else groups
    )
    start = perf_counter()
    bundle = run_audit(
        path,
        p,
        model=model,
        plots=plots,
        options=Options(
            individual_examples="include",
            sample=min(500, len(X)),
            local=min(500, len(X)),
            segments=segments,
            protected=groups,
            minimum_group=20,
        ),
        profile={
            "dataset": name,
            "source": source,
            "original_feature_names": original_names,
            "rows": len(df),
            "data_sha256": hashlib.sha256(df.to_csv(index=True).encode()).hexdigest(),
            "class_names": labels,
            "limitation": "Educational benchmark. No clinical use. Diabetes sex values retain dataset encoding; no category identity inferred.",
        },
        route={
            "rationale": f"Fixed standalone {engine} benchmark; router not invoked",
            "exclusions": "Model search not performed",
        },
    )
    elapsed = perf_counter() - start
    audit = Audit.model_validate_json((bundle / "explanation.json").read_bytes())
    if audit.status != "completed":
        raise RuntimeError(f"{name}: {audit.status} {audit.reason}")
    start = perf_counter()
    residuals = []
    for output in audit.outputs:
        residuals.extend(
            abs(row.output - row.baseline - sum(row.contributions.values()))
            for row in output.examples
        )
    check = {
        "verification": verify_bundle(bundle),
        "test_rows": len(X),
        "sampling": audit.sampling.strategy,
        "resampling_status": audit.stability.status,
        "mean_overlap": [r.mean_overlap for r in audit.stability.rankings],
        "mean_spearman": [r.mean_spearman for r in audit.stability.rankings],
        "leading_features": [
            max(o.importance, key=o.importance.get) for o in audit.outputs
        ],
        "status": audit.status,
        "max_native_residual": max(o.max_residual for o in audit.outputs),
        "max_persisted_residual": max(residuals),
        "audit_and_plots_seconds": elapsed,
        "rows_explained": len(audit.explained_indices),
        "stability": stability(audit, model, X, result.class_labels),
        "report": str(bundle.relative_to(root) / "audit.html"),
    }
    check["checks_seconds"] = perf_counter() - start
    (folder / "validation_checks.json").write_text(
        json.dumps(check, indent=2, allow_nan=False)
    )
    metric = next(e for e in result.leaderboard if e.selected).metrics[
        result.primary_metric
    ]
    return {
        "dataset": name,
        "engine": engine,
        "primary_metric": result.primary_metric,
        "value": metric.value,
        **check,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("xai-validation"))
    parser.add_argument(
        "--data-dir",
        type=Path,
        help="Trusted local cache containing Titanic and California Housing",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Generate audit reports without PNG charts",
    )
    args = parser.parse_args()
    root = args.output / uuid4().hex
    root.mkdir(parents=True)
    datasets = [*BUILTIN, *SYNTHETIC]
    if args.data_dir:
        datasets.extend(EXTERNAL)
    results = []
    for engine in ["xgboost", "lightgbm", "catboost"]:
        for name in datasets:
            try:
                result = validate_dataset(
                    root, name, engine, args.data_dir, not args.no_plots
                )
            except Exception as exc:  # noqa: BLE001 - preserve other experiment results
                result = {
                    "dataset": name,
                    "engine": engine,
                    "status": "failed",
                    "error": type(exc).__name__,
                }
            results.append(result)
            print(name, engine, result["status"], flush=True)
    (root / "summary.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    text = [
        "# XAI validation",
        "Small bundled datasets; fixed tree models. No model tuning on final test.",
        "Reconstruction checks do not demonstrate causality. Group error gaps do not prove fairness or bias.",
    ]
    for result in results:
        if result["status"] != "completed":
            text.append(
                f"- {result['dataset']} / {result['engine']} failed ({result['error']})"
            )
            continue
        text.append(
            f"- [{result['dataset']} / {result['engine']}]({result['report']}) — {result['primary_metric']} = {result['value']:.5f}, residual = {result['max_persisted_residual']:.3g}, leading factors = {', '.join(result['leading_features'])}, average overlap by output = {result['mean_overlap']}"
        )
    (root / "results.md").write_text("\n\n".join(text), encoding="utf-8")
    print(root.resolve())
    if any(r["status"] != "completed" for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
