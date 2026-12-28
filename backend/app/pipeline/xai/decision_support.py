"""Evidence-based review guidance for offline reports."""

import math

from .report_contracts import Decision, Notice
from .report_language import warnings

PRIORITY = ("Critical", "Warning", "Caution", "Information")
REVIEW_FLAGS = {
    "An input arrives too late",
    "Inputs may give away the answer",
    "The leading factors changed across samples",
    "First place is uncertain",
    "Some samples had different leading factors",
    "Training classes are uneven",
    "Possible data leakage needs review",
    "Performance differs for a group",
    "One class was identified less successfully",
}


def compare(primary, selected, reference):
    """Return direction-adjusted improvement, or None for incomparable evidence."""
    if (
        selected.value is None
        or reference.value is None
        or (selected.direction, selected.unit) != (reference.direction, reference.unit)
    ):
        return (
            None,
            f"{primary} cannot be compared because values, units or directions are missing or inconsistent.",
        )
    gain = selected.value - reference.value
    if selected.direction == "lower":
        gain = -gain
    if not math.isfinite(gain):
        return None, "The score difference exceeds the numeric range."
    if math.isclose(selected.value, reference.value, abs_tol=1e-12):
        return 0, f"Both scores are equal within rounding ({reference.value:.6g})."
    direction = "better" if gain > 0 else "worse"
    if selected.unit == "fraction":
        delta = f"{abs(gain) * 100:.4g} percentage points"
    else:
        units = {
            "target_units": "target units",
            "nats": "nats",
            "dimensionless": "score units",
        }
        delta = f"{abs(gain):.4g} {units[selected.unit]}"
    return gain, f"The selected model scored {delta} {direction} on this test."


def display_score(metric):
    if metric.value is None:
        return "unavailable"
    if metric.unit == "fraction":
        return f"{metric.value:.2%}"
    return f"{metric.value:.6g}"


def assess(audit, result, route):
    notices = []

    def add(level, title, explanation, *actions):
        notices.append(
            Notice(
                severity=level,
                title=title,
                explanation=explanation,
                actions=list(actions),
            )
        )

    for title, explanation, actions in warnings(audit, result):
        level = "Warning" if title in REVIEW_FLAGS else "Caution"
        if title == "Test inputs differ from training":
            level = "Warning"
        if (
            audit.schema_version >= 10
            and title == "Prediction rates differ for a group"
        ):
            level = "Warning"
        if title == "The supplied evidence does not match this run":
            level = "Critical"
        add(level, title, explanation, *actions)
    if audit.schema_version >= 9:
        for key, check in audit.input_checks.items():
            if check.status in {"partial", "skipped"}:
                add(
                    "Caution",
                    "Leakage screening was limited",
                    check.detail,
                    "Confirm which original inputs are unavailable at prediction time."
                    if key == "availability"
                    else "Review how the target was calculated and check the omitted inputs separately.",
                )
    if (
        audit.schema_version >= 8
        and audit.performance
        and audit.performance.sample_limit < audit.options.sample
    ):
        add(
            "Caution",
            "Explanation sample reduced",
            "The requested sample exceeded a resource limit. Small groups may have fewer examples.",
            "Check coverage and rerun with a higher budget if needed.",
        )
    if audit.schema_version >= 7:
        for note in audit.limitations:
            if note.startswith(
                (
                    "Requested entity",
                    "Requested time",
                    "Time check unavailable",
                    "Insufficient nonmissing",
                    "Proxy screening reached",
                    "Too few training examples",
                )
            ):
                add(
                    "Caution",
                    "Leakage screening was limited",
                    note,
                    "Review column names, data types and sample coverage with the data owner.",
                )

    key = result.primary_metric
    metric = next(row for row in result.leaderboard if row.selected).metrics[key]
    name = key.replace("_", " ")
    value = display_score(metric)
    comparisons = [
        f"{result.selected_model} scored {value} for {name}. A {metric.direction} value is better."
    ]
    baseline_gain = None
    candidates = [row for row in result.leaderboard if not row.selected]
    for row in [result.baseline, *candidates]:
        baseline = row is result.baseline
        other = row.metrics[key]
        gain, text = compare(name, metric, other)
        role = "Baseline" if baseline else "Candidate"
        score = display_score(other)
        comparisons.append(f"{role} {row.model} scored {score} for {name}. {text}")
        if baseline:
            baseline_gain = gain
        if gain is None:
            add(
                "Caution",
                "Comparison unavailable",
                f"{row.model}. {text}",
                "Check the original evaluation and metric definition.",
            )
        elif (baseline and gain <= 0) or gain < 0:
            add(
                "Warning",
                "Review the selected model",
                comparisons[-1],
                "Review the original selection criteria and validate on independent data before changing the model.",
            )
    if not candidates:
        comparisons.append(
            "The evaluation lists no other trained candidate for comparison."
        )
    route = route or {}
    path = route.get("path")
    if path in ("gbdt", "tfm"):
        comparisons.append(
            f"The supplied routing record names the {path.upper()} path."
        )
    reason = route.get("rationale") or route.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        comparisons.append(
            "Selection reason unavailable. The scores alone do not explain the choice."
        )
        add(
            "Caution",
            "Selection reason unavailable",
            "The evaluation records scores but gives no routing rationale.",
            "Request the routing record for this attempt.",
        )
    else:
        comparisons.append(f"Supplied selection reason — {reason}")
    exclusions = route.get("exclusions")
    if isinstance(exclusions, str):
        exclusions = [exclusions]
    reasons = (
        [x for x in exclusions if isinstance(x, str) and x.strip()]
        if isinstance(exclusions, list)
        else []
    )
    comparisons.extend(f"Route exclusion — {x}" for x in reasons)
    if not reasons:
        comparisons.append("No exclusion reasons were supplied.")
    if audit.stability and audit.stability.status == "skipped":
        add(
            "Caution",
            "Ranking stability unavailable",
            audit.stability.reason,
            "Review the sample size and sampling method before relying on the ordering.",
        )
    if audit.provenance.metrics_reproduced:
        add(
            "Information",
            "Scores reproduced",
            "The model and baseline scores were reproduced on the recorded test rows.",
            "Compare the observed errors with the needs of your use case.",
        )
    notices.sort(key=lambda item: PRIORITY.index(item.severity))
    if audit.provenance.source_status == "mismatch":
        assessment = "Investigate high-risk findings"
    elif (
        baseline_gain is None
        or audit.status != "completed"
        or not audit.provenance.metrics_reproduced
    ):
        assessment = "Insufficient evidence"
    elif any(item.severity != "Information" for item in notices):
        assessment = "Requires additional validation"
    else:
        assessment = "Suitable for further experimentation"
    return Decision(assessment=assessment, comparison=comparisons, notices=notices)
