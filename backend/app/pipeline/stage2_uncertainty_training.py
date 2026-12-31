"""Offline grouped-bootstrap training and nested calibration for Stage 2."""

import argparse
import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

from backend.app.pipeline.stage2_uncertainty import (
    Calibration,
    SupportGroup,
    UncertainTask,
    UncertaintyArtifact,
    adapter_signature,
    distribution,
    expand_features,
    stratum,
)

KINDS = ("prior", "ridge")
QUANTILES = (0.5, 0.75, 0.9)
MARGINS = (0.0, 0.005, 0.01)
DRAW_COUNT = 32
RIDGE_ALPHA = 10.0


def observed_delta(row):
    pfn, icl = row["scores"]["tabpfn"], row["scores"]["tabicl"]
    return (
        icl - pfn
        if row["task"] == "classification"
        else math.log(max(pfn, 1e-12) / max(icl, 1e-12))
    )


def regret(delta, engine, task):
    wrong = max(-delta if engine == "tabicl" else delta, 0.0)
    return wrong if task == "classification" else min(math.expm1(min(wrong, 50)), 1.0)


def summary(losses):
    values = np.asarray(losses, dtype=float)
    mean, tail = float(values.mean()), float(np.quantile(values, 0.9))
    return {"mean_regret": mean, "tail_regret": tail, "objective": mean + 0.25 * tail}


class Trainer:
    def __init__(self, rows, task):
        self.task = task
        self.rows = {}
        for row in rows:
            features = expand_features(row["features"])
            if not np.isfinite(features).all() or not np.isfinite(observed_delta(row)):
                raise ValueError("Expected finite matched features and scores.")
            if len(row["features"]) != 14:
                raise ValueError("Expected the versioned 14 base features.")
            self.rows.setdefault(row["dataset"], []).append(
                {**row, "expanded": features, "delta": observed_delta(row)}
            )
        if len(self.rows) < 14:
            raise ValueError("At least 14 independent groups are required per task.")
        for group in self.rows.values():
            if len({r["seed"] for r in group}) != len(group):
                raise ValueError(
                    "Duplicate split observations must not receive extra weight."
                )
        self.fit = lru_cache(maxsize=2048)(self._fit)
        self.calibration_scores = lru_cache(maxsize=512)(self._calibration_scores)
        self.query = lru_cache(maxsize=1024)(self._query)

    def _fit(self, ids, kind):
        groups = [self.rows[i] for i in ids]
        group_x = np.asarray(
            [np.mean([r["expanded"] for r in g], axis=0) for g in groups]
        )
        center = group_x.mean(axis=0)
        scale = np.where(group_x.std(axis=0) > 1e-8, group_x.std(axis=0), 1.0)
        rng = np.random.default_rng(30571)
        coefficients = []
        for _ in range(DRAW_COUNT):
            sampled = [
                groups[j][rng.integers(len(groups[j]))]
                for j in rng.integers(len(groups), size=len(groups))
            ]
            y = np.asarray([r["delta"] for r in sampled])
            if self.task == "regression":
                y = np.clip(y, -math.log(2), math.log(2))
            if kind == "prior":
                coefficients.append(np.r_[y.mean(), np.zeros(len(center))])
            else:
                X = np.asarray([r["expanded"] for r in sampled])
                design = np.column_stack([np.ones(len(X)), (X - center) / scale])
                penalty = np.diag([0.0, *([RIDGE_ALPHA] * len(center))])
                coefficients.append(
                    np.linalg.solve(design.T @ design + penalty, design.T @ y)
                )
        raw_variances = [
            float(np.var([r["delta"] for r in g], ddof=1)) if len(g) > 1 else None
            for g in groups
        ]
        observed = [v for v in raw_variances if v is not None]
        global_variance = float(np.median(observed)) if observed else 0.0
        support = []
        for i, g in enumerate(groups):
            mode = stratum(group_x[i], self.task)
            local = [
                v
                for j, v in enumerate(raw_variances)
                if v is not None and stratum(group_x[j], self.task) == mode
            ]
            prior = float(np.median(local)) if len(local) >= 3 else global_variance
            strength = (len(g) - 1) / (len(g) + 2)
            variance = strength * (raw_variances[i] or 0.0) + (1 - strength) * prior
            support.append(
                SupportGroup(
                    dataset_id=ids[i],
                    features=tuple(group_x[i]),
                    split_variance=max(variance, 0.0),
                    splits=len(g),
                )
            )
        return UncertainTask(
            kind=kind,
            enabled=False,
            quantile=0.5,
            min_gain=0.0,
            center=tuple(center),
            scale=tuple(scale),
            coefficients=tuple(tuple(c) for c in coefficients),
            groups=tuple(support),
            calibration={},
        )

    def _calibration_scores(self, ids, kind):
        result = {}
        for name in ids:
            train = tuple(i for i in ids if i != name)
            model = self.fit(train, kind)
            by_mode = {}
            for row in self.rows[name]:
                mean, sigma, _, covered = distribution(model, row["expanded"], self.task)
                if not covered:
                    continue
                mode = stratum(row["expanded"], self.task)
                pair = by_mode.setdefault(mode, [[], []])
                pair[0].append((mean - row["delta"]) / max(sigma, 1e-4))
                pair[1].append((row["delta"] - mean) / max(sigma, 1e-4))
            for mode, (over, under) in by_mode.items():
                result.setdefault(mode, []).append((name, max(over), max(under)))
        return result

    def model(self, ids, kind, quantile, margin):
        calibrated = {}
        for mode, scores in self.calibration_scores(ids, kind).items():
            if len(scores) < 4:
                continue
            radius = max(
                0.0, float(np.quantile([max(s[1], s[2]) for s in scores], quantile))
            )
            calibrated[mode] = Calibration(
                overprediction=radius,
                underprediction=radius,
                dataset_ids=tuple(s[0] for s in scores),
            )
        return self.fit(ids, kind).model_copy(
            update={"quantile": quantile, "min_gain": margin, "calibration": calibrated}
        )

    def _query(self, train, heldout, kind):
        model = self.fit(train, kind)
        return {
            name: [
                distribution(model, r["expanded"], self.task) for r in self.rows[name]
            ]
            for name in heldout
        }

    def losses(self, train, heldout, params):
        if params is None:
            return {
                n: [
                    {
                        "engine": "tabpfn",
                        "abstained": True,
                        "regret": regret(r["delta"], "tabpfn", self.task),
                    }
                    for r in self.rows[n]
                ]
                for n in heldout
            }
        kind, q, margin = params
        model = self.model(train, kind, q, margin)
        predicted = self.query(train, heldout, kind)
        output = {}
        for name in heldout:
            records = []
            for row, (mean, sigma, matched, covered) in zip(
                self.rows[name], predicted[name], strict=True
            ):
                calibration = model.calibration.get(stratum(row["expanded"], self.task))
                lower = (
                    mean - calibration.overprediction * sigma if calibration else None
                )
                upper = (
                    mean + calibration.underprediction * sigma if calibration else None
                )
                eligible = covered and calibration is not None
                confident_icl = eligible and lower > margin
                confident_pfn = eligible and upper < -margin
                engine = "tabicl" if confident_icl else "tabpfn"
                records.append(
                    {
                        "seed": row["seed"],
                        "engine": engine,
                        "abstained": not (confident_icl or confident_pfn),
                        "mean_delta": mean,
                        "lower_delta": lower,
                        "upper_delta": upper,
                        "covered": eligible,
                        "regret": regret(row["delta"], engine, self.task),
                    }
                )
            output[name] = records
        return output

    def choose(self, ids):
        # Entire dataset groups are held out; calibration is fitted only within
        # the training part of each inner fold. No calibration-label shortcut.
        shuffled = np.random.default_rng(50772).permutation(len(ids))
        folds = [tuple(ids[int(i)] for i in shuffled[k::4]) for k in range(4)]
        grid = [(k, q, m) for k in KINDS for q in QUANTILES for m in MARGINS]
        table = {}
        for params in [None, *grid]:
            values = []
            for heldout in folds:
                train = tuple(i for i in ids if i not in heldout)
                predictions = self.losses(train, heldout, params)
                values.extend(
                    float(np.mean([r["regret"] for r in predictions[n]]))
                    for n in heldout
                )
            table[params] = summary(values)
        # Prefer stronger calibration and a larger margin on exact objective ties.
        best = min(
            grid, key=lambda p: (table[p]["objective"], -p[1], -p[2], p[0] != "prior")
        )
        chosen = (
            best if table[best]["objective"] < 0.95 * table[None]["objective"] else None
        )
        return (
            chosen,
            best,
            {"size" if p is None else str(p): v for p, v in table.items()},
        )

    def validate(self):
        ids = tuple(sorted(self.rows))
        nested, baseline, details = [], [], []
        for name in ids:
            train = tuple(i for i in ids if i != name)
            selected, _, _ = self.choose(train)
            predictions = self.losses(train, (name,), selected)[name]
            base = self.losses(train, (name,), None)[name]
            nested.append(float(np.mean([r["regret"] for r in predictions])))
            baseline.append(float(np.mean([r["regret"] for r in base])))
            details.append(
                {
                    "dataset": name,
                    "selected": selected,
                    "predictions": predictions,
                    "mean_regret": nested[-1],
                    "baseline_mean_regret": baseline[-1],
                }
            )
        chosen, shadow, candidates = self.choose(ids)
        params = chosen or shadow
        model = self.model(ids, *params)
        new, old = summary(nested), summary(baseline)
        repeated = sum(len(g) >= 2 for g in self.rows.values())
        enabled = bool(
            chosen is not None
            and repeated >= 4
            and new["mean_regret"] < 0.95 * old["mean_regret"]
            and new["tail_regret"] <= old["tail_regret"]
        )
        improvement = np.asarray(baseline) - np.asarray(nested)
        draws = np.random.default_rng(44173).choice(improvement, size=(2000, len(ids)))
        interval = np.quantile(draws.mean(axis=1), (0.05, 0.95)).tolist()
        return model.model_copy(update={"enabled": enabled}), {
            "enabled": enabled,
            "selected": chosen,
            "shadow": shadow,
            "independent_groups": len(ids),
            "repeated_groups": repeated,
            "observations": sum(len(g) for g in self.rows.values()),
            "nested": new,
            "baseline": old,
            "descriptive_group_bootstrap_improvement_90pct": interval,
            "candidates": candidates,
            "heldout_predictions": details,
        }


def build(source: Path):
    rows = json.loads(source.read_text())
    models, validation = {}, {}
    for task in ("classification", "regression"):
        trainer = Trainer([r for r in rows if r["task"] == task], task)
        models[task], validation[task] = trainer.validate()
        trainer.fit.cache_clear()
        trainer.calibration_scores.cache_clear()
        trainer.query.cache_clear()
    signature = adapter_signature()
    identity = json.dumps(
        {
            "corpus_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "signature": signature,
            "draws": DRAW_COUNT,
            "ridge_alpha": RIDGE_ALPHA,
            "models": {t: m.model_dump(mode="json") for t, m in models.items()},
        },
        sort_keys=True,
    )
    artifact = UncertaintyArtifact(
        version="cpu_tfm_uncertainty_v1",
        model_id="stage2-uncertain-"
        + hashlib.sha256(identity.encode()).hexdigest()[:16],
        adapter_signature=signature,
        test_size=0.2,
        models=models,
    )
    return artifact, validation


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("validation", type=Path)
    args = parser.parse_args()
    model, report = build(args.source)
    args.artifact.write_text(model.model_dump_json(indent=2))
    args.validation.write_text(json.dumps(report, indent=2))
