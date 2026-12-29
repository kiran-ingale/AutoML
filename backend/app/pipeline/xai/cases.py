"""Private, explicitly requested examples from the recorded test split."""

import math

from .report_language import class_name, prediction_text


def outcomes(a, prepared, result):
    if (
        a.options.report_level == "summary"
        or not a.options.include_outcomes
        or not a.outputs
    ):
        return []
    names = {label: str(label) for label in result.class_labels or []}
    rows = a.outputs[0].examples[: a.options.report_examples]
    return [
        names[value] if names else float(value)
        for value in prepared.y_validation.loc[[row.row_index for row in rows]].tolist()
    ]


def compare_cases(a, r, profile):
    if a.options.individual_examples != "include" or not a.outputs:
        return
    examples = a.outputs[0].examples[: a.options.report_examples]
    for i, row in enumerate(examples):
        yield f"Case {i + 1}. " + prediction_text(a, r, profile, i)
        if a.local_outcomes:
            actual = a.local_outcomes[i]
            if r.class_labels:
                assessment = (
                    "Correct" if actual == a.predicted_labels[i] else "Incorrect"
                )
                yield f"{assessment}. The recorded answer was {class_name(actual, r, profile)}."
            else:
                diff = row.output - actual
                direction = "above" if diff > 0 else "below"
                if math.isfinite(diff):
                    yield (
                        f"Recorded value {actual:.6g}. The prediction was {abs(diff):.6g} {direction} that value."
                        if diff
                        else "The prediction matched the recorded value exactly."
                    )
    if len(examples) < 2:
        return
    yield "Compare cases 1 and 2 on the same output scale. Positive differences raise the second score relative to the first. These are observed examples, not proposed changes."
    for output in a.outputs[: a.options.plot_outputs]:
        first, second = output.examples[:2]
        changes = {
            name: second.contributions[name] - value
            for name, value in first.contributions.items()
        }
        shift = second.output - first.output
        baseline = second.baseline - first.baseline
        if not all(map(math.isfinite, [shift, baseline, *changes.values()])):
            yield "Difference too large to display safely."
            continue
        yield f"Output {output.label} ({a.scale}). Score change {shift:+.6g}, including a starting value change of {baseline:+.6g}."
        ordered = sorted(changes, key=lambda k: abs(changes[k]), reverse=True)
        for name in ordered[:3]:
            yield f"Change in contribution from {name} {changes[name]:+.6g}."
        if len(ordered) > 3:
            try:
                rest = math.fsum(changes[k] for k in ordered[3:])
                yield f"Other contribution changes combined {rest:+.6g}."
            except OverflowError:
                yield "Remaining contribution sum exceeds the display range."
