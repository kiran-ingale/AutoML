"""Phase 8B fixed-split comparison. Run from the project root with a UCI cache."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
from sklearn.metrics import accuracy_score, mean_squared_error

from backend.app.pipeline.evaluation import evaluate_models
from backend.app.pipeline.preprocessing import prepare_dataset
from backend.app.schemas.evaluation import EvaluationArtifact

from .contracts import Audit, Options
from .experiments import named_pipeline
from .faithfulness import agreement, perturb, ranking
from .research_datasets import SOURCES, load_data
from .runner import capture_reference, run_audit
from .sampling import select_rows
from .trees import explain
from .verification import verify_bundle

ENGINES = ("xgboost", "lightgbm", "catboost")
SEEDS = (42, 73, 101)


def learner_for(engine, classification, seed):
    if engine == "xgboost":
        from xgboost import XGBClassifier, XGBRegressor

        cls = XGBClassifier if classification else XGBRegressor
        return cls(
            n_estimators=24,
            max_depth=3,
            learning_rate=0.15,
            colsample_bytree=0.85,
            n_jobs=1,
            random_state=seed,
        )
    if engine == "lightgbm":
        from lightgbm import LGBMClassifier, LGBMRegressor

        cls = LGBMClassifier if classification else LGBMRegressor
        return cls(
            n_estimators=24,
            max_depth=3,
            num_leaves=8,
            learning_rate=0.15,
            colsample_bytree=0.85,
            n_jobs=1,
            random_state=seed,
            verbosity=-1,
        )
    if engine != "catboost":
        raise ValueError("Unexpected model family")
    from catboost import CatBoostClassifier, CatBoostRegressor

    cls = CatBoostClassifier if classification else CatBoostRegressor
    return cls(
        iterations=24,
        depth=3,
        learning_rate=0.15,
        rsm=0.85,
        thread_count=1,
        random_seed=seed,
        allow_writing_files=False,
        verbose=False,
    )


def prepare(frame, info):
    """Keep the publisher or time holdout separate from Module 08's random split."""
    if info["dataset"] == "har":
        # LightGBM rejects commas. Preserve the unique numbered feature prefix.
        frame = frame.rename(columns=lambda c: c.replace(",", "_"))
    cut = info.get("training_prefix", len(frame))
    p = prepare_dataset(
        frame.iloc[:cut],
        target_column="target",
        task_type="classification" if info["class_names"] else "regression",
        random_state=42,
    )
    return p, frame.iloc[cut:]


def external_score(model, frame, columns, classification):
    if frame.empty:
        return None
    pred = np.asarray(model.predict(frame.loc[:, list(columns)])).reshape(-1)
    score = (
        accuracy_score(frame.target, pred)
        if classification
        else np.sqrt(mean_squared_error(frame.target, pred))
    )
    return {"rows": len(frame), "score": float(score)}


def sensitivity(a, model, p, pred, prob, labels, main):
    result = {}
    for n in [64, 128]:
        opts = a.options.model_copy(update={"sample": n})
        pos, design = select_rows(
            opts, 194, p.X_validation_raw, p.y_validation, pred, prob, labels
        )
        copy = a.model_copy(deep=True)
        copy.options = opts
        copy.performance.batches = 0
        explain(
            copy,
            model,
            p.X_validation_raw.iloc[pos],
            (prob if prob is not None else pred)[pos],
            labels,
            design.weights,
        )
        result[str(n)] = agreement(main, ranking(copy.outputs))
    return result


def trial(p, external, info, engine, seed, folder):
    start = perf_counter()
    folder.mkdir(parents=True)
    name = info["dataset"]
    classification = bool(info["class_names"])
    learner = learner_for(engine, classification, seed)
    model = named_pipeline(learner, p).fit(p.X_train_raw, p.y_train)
    artifact = (
        folder
        / {"xgboost": "tree.ubj", "lightgbm": "tree.txt", "catboost": "tree.cbm"}[
            engine
        ]
    )
    if engine == "lightgbm":
        learner.booster_.save_model(str(artifact))
    else:
        learner.save_model(str(artifact))
    test = p.X_validation_raw
    selected = type(model).__name__
    metric = "accuracy" if classification else "root_mean_squared_error"
    pred = np.asarray(model.predict(test)).reshape(-1)
    prob = model.predict_proba(test) if classification else None
    result = evaluate_models(
        p,
        selected_model=selected,
        primary_metric=metric,
        predictions={selected: pred},
        probabilities={selected: prob} if classification else None,
        probability_classes=model.classes_ if classification else None,
    )
    ev = EvaluationArtifact(
        run_id=uuid4(), attempt_id=uuid4(), engine=engine, result=result
    )
    path = folder / "evaluation.json"
    path.write_text(ev.model_dump_json(indent=2), encoding="utf-8")
    ref = capture_reference(path, p, model=model, model_artifact=artifact)
    (folder / "reference.json").write_text(
        ref.model_dump_json(indent=2), encoding="utf-8"
    )
    opts = Options(
        sample=128,
        batch_size=64,
        local=0,
        report_level="standard",
        max_evaluation_rows=120000,
        individual_examples="exclude",
        verification_mode="verified",
        stability_repeats=32,
        protected=["sex", "race"] if name == "adult" else [],
    )
    profile = dict(
        info,
        training_seed=seed,
        purpose=f"Research only. {name} internal random split. Separate holdout scores, where available, are recorded in the study results.",
    )
    bundle = run_audit(
        path,
        p,
        model=model,
        options=opts,
        profile=profile,
        route={
            "path": "gbdt",
            "rationale": f"Fixed {engine} benchmark. No router selection.",
        },
        source_reference=ref,
        model_artifact=artifact,
    )
    audit = Audit.model_validate_json((bundle / "explanation.json").read_bytes())
    if audit.status != "completed":
        raise RuntimeError(audit.reason)
    checks = verify_bundle(bundle, trusted_reference=ref)
    if not all(checks.values()) or any(
        "incomplete" in x.lower() for x in audit.limitations
    ):
        raise RuntimeError("Incomplete checks")
    scores = next(entry for entry in result.leaderboard if entry.selected).metrics
    main = ranking(audit.outputs)
    unused = test.drop(index=audit.explained_indices)
    probe = unused.sample(n=min(256, len(unused)), random_state=191)
    faith = perturb(model, probe, p.y_validation.loc[probe.index], main, classification)
    return {
        "dataset": name,
        "engine": engine,
        "training_seed": seed,
        "split": audit.split_hash,
        "train": len(p.y_train),
        "test": len(test),
        "explained": len(audit.explained_indices),
        "metrics": {key: item.value for key, item in scores.items()},
        "primary": metric,
        "baseline": result.baseline.metrics[metric].value,
        "external": external_score(model, external, test.columns, classification),
        "ranking": main,
        "faithfulness": faith,
        "probe_ids": probe.index.tolist(),
        "sensitivity": sensitivity(
            audit, model, p, pred, prob, result.class_labels, main
        ),
        "stability": audit.stability.status,
        "checks": checks,
        "seconds": perf_counter() - start,
        "max_residual": max(o.max_residual for o in audit.outputs),
        "report": (bundle / "audit.html").relative_to(folder).as_posix(),
    }


def study(source, output, names, engines=ENGINES, seeds=SEEDS):
    failed = False
    for name in names:
        frame, info = load_data(source, name)
        p, external = prepare(frame, info)
        del frame
        for seed in seeds:
            for engine in engines:
                folder = output / name / engine / str(seed)
                dest = folder / "trial.json"
                if dest.exists():
                    raise FileExistsError(dest)
                try:
                    row = trial(p, external, info, engine, seed, folder)
                    dest.write_text(
                        json.dumps(row, indent=2, allow_nan=False), encoding="utf-8"
                    )
                    print(
                        name,
                        engine,
                        seed,
                        row["metrics"][row["primary"]],
                        round(row["seconds"], 2),
                        flush=True,
                    )
                except Exception as exc:  # noqa: BLE001 - retain independent experiment outcomes
                    failed = True
                    print(
                        name,
                        engine,
                        seed,
                        type(exc).__name__,
                        str(exc)[:250],
                        flush=True,
                    )
        del p, external
    return failed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dataset", action="append", choices=SOURCES)
    parser.add_argument("--engine", action="append", choices=ENGINES)
    parser.add_argument("--seed", action="append", type=int, choices=SEEDS)
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(Path(__file__).resolve().parents[4]):
        parser.error("Use an output directory outside the repository")
    raise SystemExit(
        int(
            study(
                args.source,
                args.output,
                args.dataset or SOURCES,
                args.engine or ENGINES,
                args.seed or SEEDS,
            )
        )
    )
