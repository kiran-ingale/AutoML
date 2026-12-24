"""Known-outcome controls for the offline study, never supplied to production models."""

import argparse
import io
import json
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from .contracts import Options
from .diagnostics import diagnose, group_checks
from .fairness import adjust_findings
from .leakage import check_partitions
from .research_datasets import archive, load_data
from .research_study import learner_for, prepare, trial


def screen(p, labels=None, **options):
    audit = SimpleNamespace(options=Options(**options), findings=[], limitations=[])
    diagnose(audit, p, p.X_train_raw.iloc[:100], None, labels)
    if any("incomplete" in msg.lower() for msg in audit.limitations):
        raise ValueError(audit.limitations)
    return [f.model_dump() for f in audit.findings if f.kind == "leakage"]


def split_matches(train, test, kind):
    a = SimpleNamespace(options=Options(**{kind + "_column": "key"}), limitations=[])
    data = SimpleNamespace(
        X_train_raw=pd.DataFrame({"key": train}),
        X_validation_raw=pd.DataFrame({"key": test}),
    )
    hits = []
    check_partitions(lambda *args, **kw: hits.append(kw["flagged_rows"]), a, data)
    if not any("Flagged test rows" in msg for msg in a.limitations):
        raise ValueError("Split comparison skipped")
    return sum(hits)


def synthetic_controls():
    rng = np.random.default_rng(808)
    frame = pd.DataFrame(rng.normal(size=(2000, 3)), columns=list("abc"))
    frame["target"] = np.arange(len(frame)) % 2
    info = {"dataset": "control", "class_names": ["negative", "positive"]}
    p, _ = prepare(frame, info)
    clean = screen(p, [0, 1])
    p.X_train_raw.iloc[0] = p.X_validation_raw.iloc[0]
    duplicate = screen(p, [0, 1])
    p, _ = prepare(frame.assign(copy=frame.target), info)
    copy = screen(p, [0, 1])
    proxy = frame.target.copy()
    proxy.iloc[::49] = 1 - proxy.iloc[::49]
    p, _ = prepare(frame.assign(proxy=proxy), info)
    noisy = screen(p, [0, 1])
    if (
        clean
        or not any("matches" in f["measures"] for f in duplicate)
        or not any("matches the training target" in f["detail"] for f in copy)
        or not any("balanced_accuracy" in f["measures"] for f in noisy)
    ):
        raise ValueError("Unexpected synthetic control result")
    return {
        "clean": clean,
        "duplicate": duplicate,
        "direct_copy": copy,
        "noisy_proxy": noisy,
    }


def fairness_controls():
    from .contracts import Finding

    results = {}
    for case in ["equal", "gap", "small"]:
        size = 8 if case == "small" else 100
        y = np.tile([0, 1], 100)
        pred = y.copy()
        if case == "gap":
            pred[1:41:2] = 0
        test = pd.DataFrame({"group": ["A"] * size + ["B"] * (200 - size)})
        a = SimpleNamespace(options=Options(protected=["group"]), limitations=[])
        findings = []

        def add(kind, detail, n, found=findings, **kw):
            found.append(Finding(kind=kind, detail=detail, rows=n, measures=kw))

        group_checks(add, a, test, y, pred, [0, 1])
        adjust_findings(findings)
        if case == "small":
            if not findings or any(f.kind != "limitation" for f in findings):
                raise ValueError("Small group was exposed")
            results[case] = {"suppressed": True}
        else:
            f = next(f for f in findings if "group=A, true positive" in f.detail)
            if not np.isclose(f.measures["gap"], -0.4 if case == "gap" else 0):
                raise ValueError("Incorrect recall comparison")
            results[case] = f.model_dump()
    return results


def real_splits(source):
    with (
        ZipFile(archive(source, "har")) as z,
        ZipFile(io.BytesIO(z.read("UCI HAR Dataset.zip"))) as nested,
    ):
        subjects = [
            np.loadtxt(
                io.BytesIO(nested.read(f"UCI HAR Dataset/{part}/subject_{part}.txt"))
            )
            for part in ("train", "test")
        ]
    har, info = load_data(source, "har")
    p, _ = prepare(har, info)
    people = subjects[0]
    observed = {
        "har_official": split_matches(*subjects, "entity"),
        "har_random": split_matches(
            people[p.y_train.index], people[p.y_validation.index], "entity"
        ),
        "har_test_rows": len(p.y_validation),
    }
    concrete, info = load_data(source, "concrete")
    groups = concrete.groupby(list(concrete.columns[:-1]), dropna=False).ngroup()
    train, test = next(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(
            concrete, groups=groups
        )
    )
    if set(groups.iloc[train]) & set(groups.iloc[test]):
        raise ValueError("Group overlap")
    x = concrete.drop(columns="target")
    pred = (
        learner_for("xgboost", False, 42)
        .fit(x.iloc[train], concrete.target.iloc[train])
        .predict(x.iloc[test])
    )
    observed.update(
        concrete_grouped_rmse=float(
            np.sqrt(np.mean((pred - concrete.target.iloc[test]) ** 2))
        ),
        concrete_test_rows=len(test),
    )
    return observed


def review_inputs(train, target, unavailable=()):
    """Research-only screening for declared timing conflicts and exact numeric sums."""
    if not train.index.equals(target.index) or len(train) < 20 or target.nunique() < 2:
        raise ValueError("Insufficient aligned training data")
    numeric = train.select_dtypes(include="number")
    pairs = []
    if numeric.shape[1] <= 32:
        for a, b in combinations(numeric, 2):
            if numeric[a].nunique() < 2 or numeric[b].nunique() < 2:
                continue
            values = numeric[a].to_numpy(dtype=float) + numeric[b].to_numpy(dtype=float)
            if np.isfinite(values).all() and np.array_equal(
                values, target.to_numpy(dtype=float)
            ):
                pairs.append([a, b])
    return {
        "training_rows": len(train),
        "declared_late": sorted(set(unavailable) & set(train)),
        "pair_scan": "completed" if numeric.shape[1] <= 32 else "skipped",
        "exact_sums": pairs,
    }


def restored_inputs(source, name):
    frame, info = load_data(source, name)
    with ZipFile(archive(source, name)) as z:
        if name == "bank":
            with ZipFile(io.BytesIO(z.read("bank.zip"))) as nested:
                raw = pd.read_csv(nested.open("bank-full.csv"), sep=";")
            if not np.array_equal(raw.y.eq("yes").astype(int), frame.target):
                raise ValueError("Bank row order differs")
            injected = frame.assign(duration=raw.duration)
            restored = ["duration"]
        elif name == "bike":
            raw = pd.read_csv(z.open("hour.csv"))
            if not raw.cnt.equals(frame.target):
                raise ValueError("Bike row order differs")
            injected = frame.assign(casual=raw.casual, registered=raw.registered)
            restored = ["casual", "registered"]
        else:
            raise ValueError(name)
    info.update(
        excluded=[c for c in info["excluded"] if c not in restored],
        deliberately_restored=restored,
    )
    return frame, injected, info, raw


def follow_up(source):
    checks = {}
    for name in ("bank", "bike"):
        original, injected, info, _ = restored_inputs(source, name)
        declared = ["duration"] if name == "bank" else []
        for arm, data in [("original", original), ("restored", injected)]:
            p, _ = prepare(data, info)
            checks[name + "_" + arm] = review_inputs(p.X_train_raw, p.y_train, declared)
    return checks


def controlled_inputs(source, output, name):
    _, injected, info, raw = restored_inputs(source, name)
    p, external = prepare(injected, info)
    info["dataset"] = name + " intentional leakage control"
    folder = output / name
    result = trial(p, external, info, "xgboost", 42, folder)
    findings = screen(p, [0, 1] if name == "bank" else None)
    result["automatic_leakage_findings"] = findings
    if name == "bike":
        times = pd.to_datetime(raw.dteday) + pd.to_timedelta(raw.hr, unit="h")
        n = info["training_prefix"]
        result.update(
            combined_copy=bool((raw.casual + raw.registered == raw.cnt).all()),
            random_time_hits=split_matches(
                times.loc[p.y_train.index], times.loc[p.y_validation.index], "time"
            ),
            chronological_hits=split_matches(times.iloc[:n], times.iloc[n:], "time"),
        )
    (folder / "trial.json").write_text(
        json.dumps(result, indent=2, allow_nan=False), encoding="utf-8"
    )
    return result


def controls(source, output):
    output.mkdir(parents=True)
    results = {
        "synthetic": synthetic_controls(),
        "fairness": fairness_controls(),
        "splits": real_splits(source),
    }
    for name in ("bike", "bank"):
        experiment = controlled_inputs(source, output, name)
        results[name] = {
            k: v
            for k, v in experiment.items()
            if k
            in (
                "metrics",
                "external",
                "split",
                "automatic_leakage_findings",
                "combined_copy",
                "random_time_hits",
                "chronological_hits",
            )
        }
    (output / "controls.json").write_text(
        json.dumps(results, indent=2, allow_nan=False), encoding="utf-8"
    )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--review-only", action="store_true")
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(Path(__file__).resolve().parents[4]):
        parser.error("Use an output directory outside the repository")
    if not args.review_only:
        print(json.dumps(controls(args.source, args.output)))
    reviewed = follow_up(args.source)
    with (args.output / "review.json").open("x", encoding="utf-8") as file:
        json.dump(reviewed, file, indent=2)
    print(json.dumps(reviewed))
