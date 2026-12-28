"""Recheck the complete 8B matrix before aggregating seed-level results."""

import argparse
import json
import math
from itertools import combinations
from pathlib import Path
from statistics import mean

import pandas as pd

from backend.app.schemas.evaluation import EvaluationArtifact

from .contracts import Audit, SourceReference
from .faithfulness import agreement, ranking
from .provenance import artifact_fingerprint
from .research_datasets import SOURCES
from .research_study import ENGINES, SEEDS
from .verification import verify_bundle


def check_perturbation(row):
    evidence = row["faithfulness"]
    columns = sorted(row["ranking"], key=lambda c: (-row["ranking"][c], c))
    k = min(3, len(columns) // 2)
    for arm in ("top", "bottom", "random"):
        trials = evidence["trials"][arm]
        if len(trials) != 5 or not math.isclose(
            mean(t["shift"] for t in trials), evidence["mean_shift"][arm], abs_tol=1e-12
        ):
            raise ValueError("Inconsistent permutation summary")
        for t in trials:
            subset = t["columns"]
            if (
                len(subset) != k
                or len(set(subset)) != k
                or not set(subset) <= set(columns)
                or (arm == "top" and subset != columns[:k])
                or (arm == "bottom" and subset != columns[-k:])
                or not math.isfinite(t["loss_change"])
                or not math.isfinite(t["shift"])
                or t["shift"] < 0
            ):
                raise ValueError("Inconsistent permutation trial")


def checked_trial(folder, *, control=False):
    row = json.loads((folder / "trial.json").read_bytes())
    identity = (
        (folder.name + " intentional leakage control", "xgboost", "42")
        if control
        else tuple(folder.parts[-3:])
    )
    if (row["dataset"], row["engine"], str(row["training_seed"])) != identity:
        raise ValueError("Mismatched study identity")
    report = (folder / row["report"]).resolve()
    if not report.is_relative_to(folder.resolve()) or report.name != "audit.html":
        raise ValueError("Unexpected report path")
    ref = SourceReference.model_validate_json((folder / "reference.json").read_bytes())
    (artifact,) = folder.glob("tree.*")
    if (
        artifact_fingerprint(artifact) != ref.model_sha256
        or verify_bundle(report.parent, trusted_reference=ref) != row["checks"]
    ):
        raise ValueError("Unverified study bundle")
    audit = Audit.model_validate_json(report.with_name("explanation.json").read_bytes())
    result = EvaluationArtifact.model_validate_json(
        (folder / "evaluation.json").read_bytes()
    ).result
    params = audit.provenance.model_parameters
    seed = params.get("random_seed", params.get("random_state"))
    profile = json.loads(report.with_name("report-context.json").read_bytes())[
        "profile"
    ]
    if (
        row["training_seed"] != seed
        or profile["training_seed"] != seed
        or profile["dataset"] != row["dataset"]
        or row["test"] != result.split.test_rows
        or row["train"] != result.split.training_rows
        or row["explained"] != len(audit.explained_indices)
        or row["baseline"] != result.baseline.metrics[result.primary_metric].value
        or row["stability"] != audit.stability.status
        or row["max_residual"] != max(o.max_residual for o in audit.outputs)
    ):
        raise ValueError("Inconsistent trial metadata")
    check_perturbation(row)
    metrics = next(x.metrics for x in result.leaderboard if x.selected)
    if (
        audit.engine != row["engine"]
        or audit.split_hash != row["split"]
        or ranking(audit.outputs) != row["ranking"]
        or result.primary_metric != row["primary"]
        or {k: m.value for k, m in metrics.items()} != row["metrics"]
    ):
        raise ValueError("Inconsistent audit or scores")
    if (
        set(row["probe_ids"]) & set(audit.explained_indices)
        or len(row["probe_ids"]) != min(256, row["test"] - row["explained"])
        or len(set(row["probe_ids"])) != len(row["probe_ids"])
        or len(row["probe_ids"]) != row["faithfulness"]["rows"]
    ):
        raise ValueError("Overlapping or duplicated perturbation rows")
    row["fairness"] = [f.model_dump() for f in audit.findings if f.kind == "fairness"]
    row["suppressed"] = sum(
        f.kind == "limitation" and "low support" in f.detail for f in audit.findings
    )
    row["sample"] = audit.explained_indices
    return row


def aggregate(rows):
    if len(rows) != len(SEEDS) or {r["training_seed"] for r in rows} != set(SEEDS):
        raise ValueError("Incomplete seed series")
    first = rows[0]
    if any(
        (r["dataset"], r["engine"], r["split"], r["sample"], r["probe_ids"])
        != (
            first["dataset"],
            first["engine"],
            first["split"],
            first["sample"],
            first["probe_ids"],
        )
        for r in rows
    ):
        raise ValueError("Inconsistent comparisons")
    pairwise = [agreement(a["ranking"], b["ranking"]) for a, b in combinations(rows, 2)]
    comparisons = pairwise + [
        r["sensitivity"][size] for r in rows for size in ("64", "128")
    ]
    if any(c["k"] != 5 or c["overlap"] is None for c in comparisons):
        raise ValueError("Top-five comparison unavailable for tied or short rankings")
    scores = [r["metrics"][r["primary"]] for r in rows]
    shifts = [r["faithfulness"]["mean_shift"] for r in rows]
    values = [p["spearman"] for p in pairwise if p["spearman"] is not None]
    return {
        "dataset": first["dataset"],
        "engine": first["engine"],
        "metric": first["primary"],
        "test": first["test"],
        "baseline": first["baseline"],
        "mean_seconds": mean(r["seconds"] for r in rows),
        "max_residual": max(r["max_residual"] for r in rows),
        "suppressed": sum(r["suppressed"] for r in rows),
        **{
            f"mean_{key}": mean(r["metrics"][key] for r in rows)
            for key in first["metrics"]
            if all(r["metrics"][key] is not None for r in rows)
        },
        "mean": mean(scores),
        "min": min(scores),
        "max": max(scores),
        "external": mean(r["external"]["score"] for r in rows)
        if first["external"]
        else None,
        "seed_spearman": mean(values) if values else None,
        "seed_top5": mean(p["overlap"] for p in pairwise),
        "sample64_top5": mean(r["sensitivity"]["64"]["overlap"] for r in rows),
        "sample128_top5": mean(r["sensitivity"]["128"]["overlap"] for r in rows),
        "probe_n": first["faithfulness"]["rows"],
        **{arm: mean(s[arm] for s in shifts) for arm in ("top", "bottom", "random")},
        "beats_bottom": sum(s["top"] > s["bottom"] for s in shifts),
        "beats_random": sum(s["top"] > s["random"] for s in shifts),
        "bootstrap_completed": sum(r["stability"] == "completed" for r in rows),
    }


def checked_series(root):
    """Read matched model runs without writing or trusting a summary CSV."""
    for name in SOURCES:
        shared = None
        for engine in ENGINES:
            rows = [checked_trial(root / name / engine / str(seed)) for seed in SEEDS]
            config = aggregate(rows)
            fingerprint = (rows[0]["split"], rows[0]["sample"], rows[0]["probe_ids"])
            if shared is not None and shared != fingerprint:
                raise ValueError("Engine comparison has mismatched rows")
            shared = fingerprint
            yield config, rows


def summarize(root):
    configs = []
    fairness = []
    for config, rows in checked_series(root):
        configs.append(config)
        for row in rows:
            for finding in row["fairness"]:
                fairness.append(
                    {
                        "dataset": config["dataset"],
                        "engine": config["engine"],
                        "seed": row["training_seed"],
                        "detail": finding["detail"],
                        "rows": finding["rows"],
                        **finding["measures"],
                    }
                )
    for name in ["bank", "bike"]:
        control = checked_trial(root / "controls" / name, control=True)
        reference = json.loads(
            (root / name / "xgboost" / "42" / "trial.json").read_bytes()
        )
        if control["split"] != reference["split"]:
            raise ValueError("Unpaired leakage control")
    table = pd.DataFrame(configs)
    table.to_csv(root / "comparisons.csv", index=False)
    pd.DataFrame(fairness).to_csv(root / "fairness.csv", index=False)
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    if args.root.resolve().is_relative_to(Path(__file__).resolve().parents[4]):
        parser.error("Use an output directory outside the repository")
    print(summarize(args.root).round(5).to_string(index=False))
