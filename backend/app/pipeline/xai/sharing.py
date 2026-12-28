"""Export a limited, aggregate-only review without copying private audit files."""

import argparse
from html import escape
from pathlib import Path

from backend.app.schemas.evaluation import EvaluationArtifact

from .contracts import Audit
from .decision_support import display_score
from .report_contracts import ReportContext
from .verification import verify_bundle


def aggregate_report(folder):
    """Use only closed vocabulary, aggregate counts and rounded scores."""
    folder = Path(folder)
    if not verify_bundle(folder)["reports_reproduced"]:
        raise ValueError("A reproducible report is required")
    audit = Audit.model_validate_json((folder / "explanation.json").read_bytes())
    context = ReportContext.model_validate_json(
        (folder / "report-context.json").read_bytes()
    )
    result = EvaluationArtifact.model_validate_json(
        (folder.parent.parent / "evaluation.json").read_bytes()
    ).result
    if context.decision is None:
        raise ValueError("Missing review guidance")
    name = result.primary_metric
    selected = next(row for row in result.leaderboard if row.selected)
    metric = selected.metrics[name]
    baseline = result.baseline.metrics.get(name)
    direction = metric.direction.capitalize()
    small = result.split.test_rows < 20
    score = "Withheld" if small else display_score(metric)
    reference = (
        "Withheld" if small else display_score(baseline) if baseline else "Unavailable"
    )
    counts = {
        level: sum(n.severity == level for n in context.decision.notices)
        for level in ("Critical", "Warning", "Caution")
    }
    lines = [
        (
            "Evaluation",
            f"{name.replace('_', ' ').capitalize()} · {direction} is better.",
        ),
        ("Selected model", score),
        ("Simple baseline", reference),
        ("Explanation", audit.status.capitalize()),
        ("Review", context.decision.assessment),
    ]
    if small:
        lines.append(
            (
                "Small test set",
                "Scores withheld because the test set has fewer than 20 rows.",
            )
        )
    if audit.status != "completed":
        lines.append(
            (
                "Explanation unavailable",
                "Use the evaluation independently. Ask the model owner to check the explanation status.",
            )
        )
    if any(f.kind == "leakage" for f in audit.findings):
        lines.append(
            (
                "Possible leakage",
                "Check whether the inputs were available when each prediction was made.",
            )
        )
    if not any(f.kind == "fairness" for f in audit.findings):
        lines.append(
            ("Group comparisons unavailable", "Avoid conclusions about fairness.")
        )
    if any(counts.values()):
        lines.append(
            (
                "Review required",
                " · ".join(f"{n} {level.lower()}" for level, n in counts.items())
                + ". Ask the model owner to review the private findings before relying on these scores.",
            )
        )
    rows = "".join(
        f"<dt>{escape(label)}</dt><dd>{escape(value)}</dd>" for label, value in lines
    )
    return (
        """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Model review | Aggregate summary</title>
<style>body{max-width:42rem;margin:3rem auto;padding:0 1.4rem;color:#19384c;font:17px/1.5 system-ui}
h1{border-top:5px solid #086b65;padding-top:.5em;line-height:1.15}dt{font-weight:700;color:#065f59}
dd{margin:0 0 .65em}dt:last-of-type{color:#962236}footer{border-top:1px solid #abc;padding-top:1em;font-size:.87em}
@page{size:A4;margin:18mm}@media print{body{margin:0;font-size:11pt}}</style>
<h1>Model review</h1><p>Aggregate results on the recorded test set.</p><dl>"""
        + rows
        + """</dl>
<footer>Individual examples, names and detailed findings are omitted. This summary cannot establish fairness or suitability. Check whether these totals can be shared.</footer></html>"""
    )


def export_summary(folder, destination):
    folder, destination = Path(folder).resolve(), Path(destination)
    if (
        destination.resolve().is_relative_to(folder)
        or destination.suffix.lower() != ".html"
    ):
        raise ValueError("Choose a new HTML file outside the audit bundle")
    body = aggregate_report(folder)
    with destination.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(body)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(export_summary(args.bundle, args.output))
