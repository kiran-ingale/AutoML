"""Offline grouped validation and serialization for joint engine selection."""

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from backend.app.pipeline.portfolio_router import (
    ENGINES,
    FEATURE_NAMES,
    PortfolioArtifact,
    PortfolioNode,
    PortfolioTree,
    TaskPortfolio,
    predict_losses,
    profile_supported,
    select_engine,
)

KINDS = ("size", "prior", "neighbors3", "neighbors5", "forest2", "forest3")


def fit_task(
    kind: str, rows: list[dict], *, min_improvement: float = 0.01
) -> TaskPortfolio:
    features = np.asarray([r["features"] for r in rows])
    losses = np.asarray([r["losses"] for r in rows])
    trees = []
    if kind.startswith("forest"):
        regressor = ExtraTreesRegressor(
            n_estimators=48,
            max_depth=int(kind[-1]),
            min_samples_leaf=2,
            max_features=0.75,
            random_state=29183,
            n_jobs=1,
        ).fit(features, losses)
        for estimator in regressor.estimators_:
            tree = estimator.tree_
            trees.append(
                PortfolioTree(
                    nodes=tuple(
                        PortfolioNode(
                            feature=int(tree.feature[i]),
                            threshold=float(tree.threshold[i]),
                            left=int(tree.children_left[i]),
                            right=int(tree.children_right[i]),
                            losses=tuple(float(v) for v in tree.value[i, :, 0]),
                        )
                        for i in range(tree.node_count)
                    )
                )
            )
    return TaskPortfolio(
        kind=kind,
        dataset_ids=tuple(r["dataset"] for r in rows),
        features=tuple(tuple(float(v) for v in r["features"]) for r in rows),
        losses=tuple(tuple(float(v) for v in r["losses"]) for r in rows),
        trees=tuple(trees),
        min_improvement=min_improvement,
    )


def baseline_index(row: dict) -> int:
    return 0 if row["input_features"] > 100 else 1


def predict_index(model: TaskPortfolio, row: dict) -> int:
    if model.kind == "size" or not profile_supported(model, row["features"]):
        return baseline_index(row)
    estimates = np.maximum(predict_losses(model, row["features"]), 0.0)
    return ENGINES.index(
        select_engine(estimates, row["features"], ENGINES, model.min_improvement)
    )


def select_kind(
    rows: list[dict], *, kinds: tuple[str, ...] = KINDS, min_improvement: float = 0.01
) -> tuple[str, dict]:
    """Choose on development groups only, with a prespecified improvement margin."""
    results = {}
    for kind in kinds:
        regret = []
        predictions = []
        for i, query in enumerate(rows):
            train = rows[:i] + rows[i + 1 :]
            if kind == "size":
                selected = baseline_index(query)
            else:
                model = fit_task(kind, train, min_improvement=min_improvement)
                selected = predict_index(model, query)
            regret.append(query["losses"][selected])
            predictions.append(ENGINES[selected])
        results[kind] = {
            "mean_regret": float(np.mean(regret)),
            "predictions": predictions,
        }
    best = min(kinds, key=lambda k: results[k]["mean_regret"])
    baseline = results["size"]["mean_regret"]
    # A candidate must improve mean grouped regret by at least five percent.
    selected = best if results[best]["mean_regret"] < 0.95 * baseline else "size"
    return selected, results


def validate_task(subset: list[dict], task: str) -> tuple[TaskPortfolio, dict]:
    """Keep classification capacity low; validate every decision on excluded groups."""
    if len(subset) < 8:
        raise ValueError(f"Need at least eight independent {task} groups.")
    kinds = ("size", "prior") if task == "classification" else KINDS
    margin = 0.0 if task == "classification" else 0.01
    nested_regret, baseline_regret, nested_picks = [], [], []
    for i, query in enumerate(subset):
        train = subset[:i] + subset[i + 1 :]
        chosen, _ = select_kind(train, kinds=kinds, min_improvement=margin)
        selected = predict_index(fit_task(chosen, train, min_improvement=margin), query)
        nested_regret.append(query["losses"][selected])
        baseline_regret.append(query["losses"][baseline_index(query)])
        nested_picks.append(ENGINES[selected])
    kind, result = select_kind(subset, kinds=kinds, min_improvement=margin)
    if np.mean(nested_regret) >= np.mean(baseline_regret) or np.quantile(
        nested_regret, 0.9
    ) > np.quantile(baseline_regret, 0.9):
        kind = "size"
    return fit_task(kind, subset, min_improvement=margin), {
        "selected": kind,
        "min_improvement": margin,
        "dataset_ids": [r["dataset"] for r in subset],
        "candidates": result,
        "nested_mean_regret": float(np.mean(nested_regret)),
        "baseline_mean_regret": float(np.mean(baseline_regret)),
        "nested_predictions": nested_picks,
        "nested_tail_regret": float(np.quantile(nested_regret, 0.9)),
        "baseline_tail_regret": float(np.quantile(baseline_regret, 0.9)),
    }


def build_portfolio(source: Path) -> tuple[PortfolioArtifact, dict]:
    rows = json.loads(source.read_text(encoding="utf-8"))
    if (
        len({r["dataset"] for r in rows}) != len(rows)
        or any(len(r["features"]) != len(FEATURE_NAMES) for r in rows)
        or any(
            not np.isfinite(r["features"]).all() or not np.isfinite(r["losses"]).all()
            for r in rows
        )
    ):
        raise ValueError(
            "Expected unique dataset groups and finite feature and loss arrays."
        )
    models, validation = {}, {}
    for task in ("classification", "regression"):
        subset = [r for r in rows if r["task"] == task]
        models[task], validation[task] = validate_task(subset, task)
    return PortfolioArtifact(
        version="joint_cpu_v2",
        model_id="joint-v2-" + hashlib.sha256(source.read_bytes()).hexdigest()[:16],
        test_size=0.2,
        autogluon_seconds=60,
        models=models,
        package_versions={
            package: importlib.metadata.version(package)
            for package in (
                "autogluon.tabular",
                "tabpfn",
                "tabicl",
            )
        },
    ), validation


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("validation", type=Path)
    args = parser.parse_args()
    artifact, validation = build_portfolio(args.source)
    args.model.write_text(artifact.model_dump_json(indent=2), encoding="utf-8")
    args.validation.write_text(json.dumps(validation, indent=2), encoding="utf-8")
