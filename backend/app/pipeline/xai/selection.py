"""Explain eligibility policy separately from measured final-test comparisons."""

import math

from .decision_support import compare, display_score


def explain_route(r, route, engine):
    info = route or {}
    if info.get("performance_evidence_used") is False:
        yield "The router did not use measured performance to choose this path. Final test scores describe the result after training."
    elif info.get("performance_evidence_used") is True:
        yield "The supplied routing record says it used performance evidence. Check which validation data supported this choice."
    else:
        yield "Whether performance informed the route is unknown."
    for key, label in (
        ("priority", "Requested priority"),
        ("hardware_constraint", "Hardware constraint"),
        ("device", "Planned device"),
        ("override", "Requested override"),
        ("selection_basis", "Policy"),
        ("engine", "Planned engine"),
    ):
        value = info.get(key)
        if isinstance(value, str) and value.strip():
            yield f"{label} — {value}"
    for key, label in (
        ("training_rows", "Training rows"),
        ("feature_count", "Inputs"),
        ("target_class_count", "Classes"),
    ):
        value = info.get(key)
        if type(value) is int and value >= 0:
            yield f"{label} considered by router — {value}"
    if info.get("engine") and info.get("engine") != engine:
        yield f"Check the handoff. Planned and evaluated engines differ. The evaluation records {engine}. A fallback cannot be assumed."
    if (
        type(info.get("training_rows")) is int
        and info["training_rows"] != r.split.training_rows
    ):
        yield "The routing row count differs from the final training count. Review filtering and the saved split."
    yield "An exclusion records why an option was left out. It does not establish that the model failed during training."


def tradeoffs(r, route):
    key = r.primary_metric
    selected = next(e for e in r.leaderboard if e.selected)
    alternatives = []
    for row in r.leaderboard:
        if row.selected:
            continue
        gain, _ = compare(key, selected.metrics[key], row.metrics[key])
        if gain is not None:
            alternatives.append((gain, row.model))
    if alternatives:
        _, name = min(alternatives, key=lambda pair: abs(pair[0]))
        yield f"Closest comparable alternative — {name}. A single test difference cannot establish a dependable advantage. Keep the final test separate from tuning."
    else:
        yield "No other trained candidate has a comparable score. The baseline serves as a separate reference."
    evidence = (route or {}).get("training_seconds")
    timings = {}
    if isinstance(evidence, dict):
        for row in r.leaderboard:
            value = evidence.get(row.model)
            if (
                type(value) in {int, float}
                and 0 <= value <= 1e12
                and math.isfinite(value)
            ):
                timings[row.model] = value
                yield f"Supplied training time for {row.model} — {value:.5g} seconds."
    if len(timings) < len(r.leaderboard) or len(timings) < 2:
        yield "There is insufficient timing evidence for a full speed comparison."
    else:
        yield "Compare training times only under matching hardware and workloads. They do not measure prediction speed."


def score_table(r):
    from html import escape

    metric = r.primary_metric
    rows = []
    for row in [r.baseline, *r.leaderboard]:
        score = row.metrics[metric]
        role = (
            "Baseline"
            if row is r.baseline
            else "Selected"
            if row.selected
            else "Alternative"
        )
        rows.append(
            f'<tr><td>{role}</td><th scope="row">{escape(row.model)}</th><td>{escape(display_score(score))}</td><td>{score.unit}</td><td>{score.direction}</td></tr>'
        )
    return f"<table><caption>Final test · {escape(metric)}</caption><thead><tr><th>Role</th><th>Model</th><th>Score</th><th>Unit</th><th>Better</th></tr></thead><tbody>{''.join(rows)}</tbody></table>"
