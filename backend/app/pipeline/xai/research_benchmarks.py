"""Run bounded development pilots. Keep original UCI archives and outputs outside Git."""

import argparse
import json
from pathlib import Path
from uuid import uuid4

import numpy as np
from sklearn.model_selection import train_test_split

from backend.app.pipeline.evaluation import evaluate_models
from backend.app.pipeline.preprocessing import prepare_dataset
from backend.app.schemas.evaluation import EvaluationArtifact

from .contracts import Audit, Options
from .experiments import named_pipeline
from .research_datasets import SOURCES, load_data
from .runner import capture_reference, run_audit
from .verification import verify_bundle

CAVEATS = {
    "adult": "Income classification on the original training file only. Historical group differences require context.",
    "bank": "Subscription classification without call duration. Other contact fields may still depend on timing.",
    "bike": "Hourly rental estimation on 2011 rows only. Random split and observed weather cannot establish future forecast accuracy.",
    "har": "Activity classification on the original training participants only. The random split can share participants and overlapping sensor windows.",
    "concrete": "Strength estimation in MPa. Repeated mixtures can make random splits optimistic.",
    "cover": "Forest classification on a small sample. A random split does not test transfer to new geographic areas.",
}


def development_rows(frame, info, seed=42):
    """Preserve publisher holdouts where available. Reserve one fifth otherwise."""
    classification = info["class_names"] is not None

    def choose(data, count):
        return train_test_split(
            data,
            train_size=count,
            random_state=seed,
            stratify=data.target if classification else None,
        )[0]

    if "training_prefix" in info:
        pool = frame.iloc[: info["training_prefix"]]
    else:
        pool = choose(frame, 0.8)
    return choose(pool, 6000) if len(pool) > 6000 else pool.copy()


def pilot(source, output, name, *, download=False, plots=False):
    from xgboost import XGBClassifier, XGBRegressor

    frame, info = load_data(source, name, download=download)
    df = development_rows(frame, info)
    del frame
    classification = info["class_names"] is not None
    info.update(pilot_rows=len(df), purpose="Development pilot only. " + CAVEATS[name])
    folder = Path(output) / name
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "profile.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    p = prepare_dataset(
        df,
        target_column="target",
        task_type="classification" if classification else "regression",
        random_state=42,
    )
    learner = (XGBClassifier if classification else XGBRegressor)(
        n_estimators=16, max_depth=3, n_jobs=1, random_state=42
    )
    model = named_pipeline(learner, p).fit(p.X_train_raw, p.y_train)
    artifact = folder / "model.ubj"
    learner.save_model(artifact)
    test = p.X_validation_raw
    selected = type(model).__name__
    metric = "accuracy" if classification else "root_mean_squared_error"
    result = evaluate_models(
        p,
        selected_model=selected,
        primary_metric=metric,
        predictions={selected: np.asarray(model.predict(test)).reshape(-1)},
        probabilities={selected: model.predict_proba(test)} if classification else None,
        probability_classes=model.classes_ if classification else None,
    )
    ev = EvaluationArtifact(
        run_id=uuid4(), attempt_id=uuid4(), engine="xgboost", result=result
    )
    path = folder / "evaluation.json"
    path.write_text(ev.model_dump_json(indent=2), encoding="utf-8")
    ref = capture_reference(path, p, model=model, model_artifact=artifact)
    (folder / "reference.json").write_text(
        ref.model_dump_json(indent=2), encoding="utf-8"
    )
    opts = Options(
        sample=128,
        batch_size=32,
        local=0,
        report_level="standard",
        individual_examples="exclude",
        verification_mode="verified",
        stability_repeats=40,
        protected=["sex", "race"] if name == "adult" else [],
    )
    bundle = run_audit(
        path,
        p,
        model=model,
        options=opts,
        plots=plots,
        profile=info,
        route={
            "path": "gbdt",
            "rationale": "XGBoost was fixed for a pilot. The router was not run.",
        },
        source_reference=ref,
        model_artifact=artifact,
    )
    a = Audit.model_validate_json((bundle / "explanation.json").read_bytes())
    if a.status != "completed":
        raise RuntimeError(f"{name}: {a.status} {a.reason}")
    verified = verify_bundle(bundle, trusted_reference=ref)
    if not verified["reports_reproduced"] or not verified["trusted_reference_checked"]:
        raise RuntimeError("Verification incomplete")
    score = (
        next(entry for entry in result.leaderboard if entry.selected)
        .metrics[metric]
        .value
    )
    return {
        "name": name,
        "source_rows": info["rows"],
        "pilot_rows": len(df),
        "test_rows": len(test),
        "explained": len(a.explained_indices),
        "metric": metric,
        "score": score,
        "baseline": result.baseline.metrics[metric].value,
        "max_residual": max(o.max_residual for o in a.outputs),
        "stability": a.stability.status,
        "top": [max(o.importance, key=o.importance.get) for o in a.outputs],
        "findings": len(a.findings),
        "leakage": [f.detail for f in a.findings if f.kind == "leakage"],
        "issues": [x for x in a.limitations if "incomplete" in x.lower()],
        "verification": verified,
        "report": str((bundle / "audit.html").relative_to(output)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root",
        type=Path,
        help="Directory outside the project for archives and pilot outputs",
    )
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--plots", action="store_true")
    parser.add_argument("--dataset", choices=SOURCES, action="append")
    args = parser.parse_args()
    root = args.root.resolve()
    if root.is_relative_to(Path(__file__).resolve().parents[4]):
        parser.error("Choose a directory outside this repository")
    output = root / "pilots" / uuid4().hex
    output.mkdir(parents=True)
    print(output.as_posix(), flush=True)
    results = []
    failed = False
    for name in dict.fromkeys(args.dataset or SOURCES):
        try:
            result = pilot(root, output, name, download=args.download, plots=args.plots)
            if result["issues"]:
                failed = True
        except Exception as exc:  # noqa: BLE001 - record a failed pilot and continue the other datasets
            failed = True
            result = {
                "name": name,
                "error": type(exc).__name__,
                "reason": str(exc)[:240],
            }
        results.append(result)
        (output / "results.json").write_text(
            json.dumps(results, indent=2), encoding="utf-8"
        )
        print(json.dumps(result), flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
