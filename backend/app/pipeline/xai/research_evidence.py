"""Read the fixed Phase 8B study into a portable, aggregate-only snapshot."""

import json
import math
from hashlib import sha256

from .contracts import Audit
from .research_metrics import checked_series, checked_trial
from .verification import verify_bundle

HOLDOUT = {"adult": 16281, "har": 2947, "bike": 8734}
RMSE = "root_mean_squared_error"


def check_series(rows):
    first = rows[0]
    name = first["dataset"]
    metric = RMSE if name in ("bike", "concrete") else "accuracy"
    for row in rows:
        if (
            row["primary"] != metric
            or row["test"] != first["test"]
            or row["baseline"] != first["baseline"]
            or row["explained"] != 128
        ):
            raise ValueError("Unexpected study design")
        external = row["external"]
        if name in HOLDOUT:
            if not external or external["rows"] != HOLDOUT[name]:
                raise ValueError("Missing or mismatched holdout")
            scores = [external["score"]]
        elif external is not None:
            raise ValueError("Unexpected holdout")
        else:
            scores = []
        for score in [*scores, row["metrics"][metric], row["baseline"]]:
            if (
                not math.isfinite(score)
                or score < 0
                or (metric == "accuracy" and score > 1)
            ):
                raise ValueError("Invalid performance score")
        for size in ("64", "128"):
            sample = row["sensitivity"][size]
            if (
                sample["k"] != 5
                or sample["overlap"] is None
                or not 0 <= sample["overlap"] <= 1
            ):
                raise ValueError("Invalid resampling result")


def selection(row):
    """Keep one direction of the binary comparison, never pool repeated people."""
    matches = [
        f
        for f in row["fairness"]
        if f["detail"].split(", review")[0]
        == "sex=Female, selection rate for class 1 versus remaining eligible rows"
    ]
    if len(matches) != 1:
        raise ValueError("Expected one Adult selection comparison per run")
    finding = matches[0]
    m = finding["measures"]
    if (
        (finding["rows"], m["other_rows"]) != (2158, 4355)
        or not 0 <= m["group_rate"] <= 1
        or not 0 <= m["other_rate"] <= 1
        or not math.isclose(m["gap"], m["group_rate"] - m["other_rate"], abs_tol=1e-12)
    ):
        raise ValueError("Inconsistent Adult group comparison")
    return {
        "engine": row["engine"],
        "seed": row["training_seed"],
        "female": m["group_rate"],
        "male": m["other_rate"],
        "gap": m["gap"],
    }


def wrappers(folder):
    data = json.loads((folder / "adapters.json").read_bytes())
    result = []
    for key in ("GBM", "CAT", "XGB", "bag"):
        item = data[key]
        report = (folder / item["report"]).resolve()
        if (
            not report.is_relative_to((folder / key).resolve())
            or report.name != "audit.html"
        ):
            raise ValueError("Unexpected adapter path")
        if verify_bundle(report.parent) != item["verification"]:
            raise ValueError("Adapter verification mismatch")
        audit = Audit.model_validate_json(
            report.with_name("explanation.json").read_bytes()
        )
        if (audit.status, audit.reason, audit.model) != (
            item["status"],
            item["reason"],
            item["selected"],
        ):
            raise ValueError("Adapter status mismatch")
        result.append([item["selected"], audit.status, audit.reason])
    return result


def collect(root):
    configs, groups, references, hashes = [], [], {}, {}

    def read(path):
        content = (root / path).read_bytes()
        hashes[path] = sha256(content).hexdigest()
        return json.loads(content)

    for config, rows in checked_series(root):
        check_series(rows)
        name = config["dataset"]
        for row in rows:
            source = read(f"{name}/{row['engine']}/{row['training_seed']}/trial.json")
            if any(row[k] != v for k, v in source.items()):
                raise ValueError("Trial changed during verification")
            if name == "adult":
                groups.append(selection(row))
            if row["engine"] == "xgboost" and row["training_seed"] == 42:
                references[name] = row
        configs.append(config)

    controls = read("controls/controls.json")
    review = read("controls/review.json")
    pairs = []
    for name, metric in (("bank", "roc_auc"), ("bike", RMSE)):
        clean = references[name]
        restored = checked_trial(root / "controls" / name, control=True)
        saved = read(f"controls/{name}/trial.json")
        if clean["split"] != restored["split"] or any(
            restored[k] != controls[name][k] or saved[k] != restored[k]
            for k in ("split", "metrics", "automatic_leakage_findings")
        ):
            raise ValueError("Unpaired leakage evidence")
        key, expected = (
            ("declared_late", "duration")
            if name == "bank"
            else ("exact_sums", ["casual", "registered"])
        )
        for arm in ("original", "restored"):
            item = review[f"{name}_{arm}"]
            if (
                item["training_rows"] != clean["train"]
                or item["pair_scan"] != "completed"
            ):
                raise ValueError("Incomplete input review")
        pairs.append(
            {
                "dataset": name,
                "clean": clean["metrics"][metric],
                "restored": restored["metrics"][metric],
                "flags": len(restored["automatic_leakage_findings"]),
                "original_hit": expected in review[name + "_original"][key],
                "restored_hit": expected in review[name + "_restored"][key],
            }
        )
    read("adapters/adapters.json")
    fair = controls["fairness"]
    return {
        "configs": configs,
        "groups": groups,
        "pairs": pairs,
        "planted_gap": fair["gap"]["measures"]["gap"],
        "equal_gap": fair["equal"]["measures"]["gap"],
        "small_suppressed": fair["small"]["suppressed"],
        "synthetic": {k: len(v) for k, v in controls["synthetic"].items()},
        "adapters": wrappers(root / "adapters"),
        "inputs": hashes,
    }
