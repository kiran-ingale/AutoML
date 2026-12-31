"""Offline group-excluded cost prediction and portable model export."""

import hashlib
import json

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from backend.app.pipeline.stage2_cost import CostArtifact, CostTask, Node, evaluate_cost
from backend.app.pipeline.stage2_rich_features import RICH_NAMES
from backend.app.pipeline.stage2_uncertainty import adapter_signature

KINDS = ("size", "prior", "ridge10", "ridge100", "forest2", "forest3")


def costs(row, *, capped=False):
    values = np.asarray([row["scores"][e] for e in ("tabpfn", "tabicl")], dtype=float)
    result = (
        max(values) - values
        if row["task"] == "classification"
        else np.maximum(values / max(min(values), 1e-12) - 1, 0)
    )
    return np.minimum(result, 1) if capped else result


def folds(rows):
    ids = sorted({r["dataset"] for r in rows})
    rng = np.random.default_rng(20270201)
    rng.shuffle(ids)
    for i in range(min(5, len(ids))):
        held = set(ids[i::5])
        yield (
            [r for r in rows if r["dataset"] not in held],
            [r for r in rows if r["dataset"] in held],
        )


def fit_cost(rows, kind, feature_set):
    width = len(RICH_NAMES) if feature_set == "rich" else 14
    ids = sorted({r["dataset"] for r in rows})
    profiles = np.asarray(
        [
            np.mean([r["features"][:width] for r in rows if r["dataset"] == n], axis=0)
            for n in ids
        ]
    )
    center = profiles.mean(axis=0)
    scale = np.maximum(profiles.std(axis=0), 0.05)
    X = np.asarray([r["features"][:width] for r in rows])
    Y = np.asarray([costs(r, capped=True) for r in rows])
    counts = {n: sum(r["dataset"] == n for r in rows) for n in ids}
    weights = np.asarray([1 / counts[r["dataset"]] for r in rows])
    coefficients = np.zeros((2, width + 1))
    trees = []
    if kind in ("size", "prior"):
        coefficients[:, 0] = np.average(Y, axis=0, weights=weights)
    elif kind.startswith("ridge"):
        Z = np.column_stack([np.ones(len(X)), (X - center) / scale])
        penalty = np.eye(width + 1) * float(kind[5:])
        penalty[0, 0] = 0
        coefficients = np.linalg.solve(
            (Z.T * weights) @ Z + penalty, (Z.T * weights) @ Y
        ).T
    else:
        regressor = ExtraTreesRegressor(
            n_estimators=32,
            max_depth=int(kind[-1]),
            min_samples_leaf=3,
            max_features=0.75,
            random_state=20270201,
            n_jobs=1,
        )
        regressor.fit(X, Y, sample_weight=weights)
        for estimator in regressor.estimators_:
            tree = estimator.tree_
            trees.append(
                tuple(
                    Node(
                        feature=int(tree.feature[i]),
                        threshold=float(tree.threshold[i]),
                        left=int(tree.children_left[i]),
                        right=int(tree.children_right[i]),
                        costs=tuple(float(v) for v in tree.value[i, :, 0]),
                    )
                    for i in range(tree.node_count)
                )
            )
    return CostTask(
        enabled=False,
        feature_set=feature_set,
        kind=kind,
        center=tuple(center),
        scale=tuple(scale),
        coefficients=tuple(tuple(c) for c in coefficients),
        trees=tuple(trees),
        dataset_ids=tuple(ids),
        profiles=tuple(tuple(p) for p in profiles),
        switch_penalty=1.25,
        margin=0.005,
    )


def summarize(records):
    groups = {}
    for name, value in records:
        groups.setdefault(name, []).append(value)
    values = np.asarray([np.mean(v) for v in groups.values()])
    mean = float(values.mean())
    tail = float(np.quantile(values, 0.9))
    return {
        "mean_regret": mean,
        "p90_regret": tail,
        "objective": mean + 0.25 * tail,
        "groups": len(groups),
    }


def predict(model, row):
    return 1 if evaluate_cost(model, row["features"])[0] == "tabicl" else 0


def select(rows, feature_set):
    results = {}
    for kind in KINDS:
        predictions = []
        for train, valid in folds(rows):
            model = fit_cost(train, kind, feature_set)
            for row in valid:
                predictions.append(
                    (row["dataset"], float(costs(row)[predict(model, row)]))
                )
        results[kind] = summarize(predictions)
    chosen = min(KINDS, key=lambda k: results[k]["objective"])
    return chosen, results


def validate(rows, feature_set):
    if len({r["dataset"] for r in rows}) < 16:
        raise ValueError("Need16 independent groups for nested cost selection.")
    predictions = []
    audit = []
    heldout_predictions = []
    for train, valid in folds(rows):
        kind, _ = select(train, feature_set)
        model = fit_cost(train, kind, feature_set)
        audit.append(
            {
                "train_ids": sorted({r["dataset"] for r in train}),
                "held_ids": sorted({r["dataset"] for r in valid}),
                "selected": kind,
            }
        )
        for row in valid:
            selected = predict(model, row)
            loss = float(costs(row)[selected])
            predictions.append((row["dataset"], loss))
            heldout_predictions.append(
                {
                    "dataset": row["dataset"],
                    "seed": row["seed"],
                    "selected": ("tabpfn", "tabicl")[selected],
                    "regret": loss,
                }
            )
    chosen, candidates = select(rows, feature_set)
    nested = summarize(predictions)
    baselines = {
        engine: summarize([(r["dataset"], float(costs(r)[i])) for r in rows])
        for i, engine in enumerate(("size", "always_tabicl"))
    }
    enabled = (
        chosen != "size"
        and nested["mean_regret"] < 0.95 * baselines["size"]["mean_regret"]
        and nested["mean_regret"] <= min(b["mean_regret"] for b in baselines.values())
        and nested["p90_regret"] <= baselines["size"]["p90_regret"]
    )
    model = fit_cost(rows, chosen, feature_set).model_copy(
        update={"enabled": bool(enabled)}
    )
    return model, {
        "selected": chosen,
        "enabled": bool(enabled),
        "nested": nested,
        "baselines": baselines,
        "candidates": candidates,
        "fold_audit": audit,
        "heldout_predictions": heldout_predictions,
        "independent_groups": len(model.dataset_ids),
    }


def build(rows, feature_set, tag):
    if len({(r["dataset"], r["seed"]) for r in rows}) != len(rows):
        raise ValueError("Duplicate dataset/split observation.")
    models, validation = {}, {}
    for task in ("classification", "regression"):
        models[task], validation[task] = validate(
            [r for r in rows if r["task"] == task], feature_set
        )
    descriptor = json.dumps(
        {
            "rows": rows,
            "feature_set": feature_set,
            "models": {t: m.model_dump() for t, m in models.items()},
        },
        sort_keys=True,
    )
    artifact = CostArtifact(
        version="cpu_stage2_cost_v1",
        model_id=tag + "-" + hashlib.sha256(descriptor.encode()).hexdigest()[:16],
        adapter_signature=adapter_signature(),
        test_size=0.2,
        feature_names=RICH_NAMES,
        models=models,
    )
    return artifact, validation
