"""Human-readable audit reports with matching screen and print content."""

import hashlib
import json
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

from .contracts import Audit
from .decision_support import assess
from .report_contracts import ReportContext, score_rows
from .report_language import (
    class_name,
    individual_explanation,
    leader_text,
    overview,
    prediction_text,
    ranking_summary,
    risk_summary,
    sampling_summary,
    stability_summary,
    warnings,
)

STYLE = """
body{max-width:960px;margin:2em auto;padding:0 1em;font:16px/1.6 system-ui;color:#16354b;overflow-wrap:anywhere}
h2{border-top:1px solid #b9ccd6;padding-top:1em}
pre{white-space:pre-wrap;background:#eff5f7;padding:1em;font-size:.85em}
meter{width:45%}img{max-width:100%;height:auto}
.warning{border-left:4px solid #b00020;padding:.7em 1em;margin:1em 0}
.warning-title{color:#b00020;font-weight:700;margin:0}
.warning p{margin:.4em 0}summary{cursor:pointer;font-weight:700}
figure{margin:1.5em 0}figcaption{font-size:.95em}
.toolbar{padding:1em;background:#eff5f7}
@page{size:A4;margin:16mm}
@media print{
body{max-width:none;margin:0;padding:0;font-size:10pt;color:#111}
.toolbar{display:none}
.warning-title{color:#b00020!important;-webkit-print-color-adjust:exact;print-color-adjust:exact}
.warning,figure{break-inside:avoid}
h2,h3{break-after:avoid}pre{background:white;border:1px solid #ccc}
details>summary{list-style:none}
img{max-height:220mm;object-fit:contain}
}
"""


REVIEW_STYLE = """
.assessment{padding:1em;background:#eaf2f8;font-weight:700}
.warning[data-level="Warning"]{border-color:#bd5300}
.warning[data-level="Caution"]{border-color:#c18b00}
.warning[data-level="Information"]{border-color:#16754a}
.warning[data-level="Information"] .warning-title{color:#16603f!important}
@media print{.brief{font-size:9.5pt;line-height:1.25}.brief h2{margin:.6em 0;padding-top:.35em}.brief p{margin:.35em 0}.brief .warning{padding:.4em;margin:.5em 0}.brief ul{margin:.2em}}
"""


RELEASE_STYLE = """
*{box-sizing:border-box}
body{font-family:"Segoe UI",system-ui,sans-serif;color:#18354b}
h1{border-top:5px solid #096960;padding-top:.4em;letter-spacing:-.025em}
h2{color:#105550;line-height:1.24}
.assessment{color:#07564f;background:#e7f6f1;font-weight:650}
pre{overflow-wrap:anywhere;word-break:break-word}
.toolbar a{color:#07564f;font-weight:650}
@media screen and (max-width:600px){
 body{margin:0 auto;padding:0 14px;font-size:15px}
 h1{font-size:1.7em}h2{font-size:1.25em}
 .toolbar{margin-top:12px;padding:.8em}
}
@media print{
 body{font-size:10pt;line-height:1.32}
 h1{margin:0 0 .45em;font-size:1.85em}
 h2{font-size:1.26em;margin:.8em 0 .35em;padding-top:.55em}
 p{margin:.5em 0;orphans:3;widows:3}
 pre{font-size:8.7pt;line-height:1.19;orphans:6;widows:6}
 figure{margin:1em 0}figure img{max-height:95mm}
 .warning{margin:.65em 0;padding:.55em .9em}
 .warning ul{margin:.35em 0}
 meter{break-before:avoid}
 details{break-before:page}
}
"""


def persist(
    parent, a, ev, summary, profile, route, features=None, target=None, plots=False
):
    # Revalidate even if a caller modified the contract after construction.
    a = Audit.model_validate(a.model_dump())
    a.check_evaluation_labels(ev.result.class_labels)
    root = parent / "xai"
    root.mkdir(exist_ok=True)
    dest = root / uuid4().hex
    with TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp) / "bundle"
        folder.mkdir()

        def write(name, content):
            (folder / name).write_text(content, encoding="utf-8", newline="\n")

        started = perf_counter()
        images = []
        if plots and a.outputs:
            if len(a.outputs) > a.options.plot_outputs:
                a.limitations.append(
                    "Plots are limited by plot_outputs. Complete importance values remain in JSON and CSV."
                )
            try:
                from .visualizations import render

                # Only publish a complete set. A failed renderer may leave partial files.
                staging = Path(tmp) / "charts"
                staging.mkdir()
                images = render(staging / "plots", a, features, target)
                for item in staging.iterdir():
                    item.rename(folder / item.name)
            except Exception as exc:  # noqa: BLE001 - optional charts preserve evaluation
                a.limitations.append(f"Charts incomplete ({type(exc).__name__}).")
        if a.performance is not None:
            a.performance.seconds["charts"] = perf_counter() - started
        write("explanation.json", a.model_dump_json(indent=2))
        context = ReportContext(
            renderer_version=3
            if a.schema_version >= 12
            else 2
            if a.schema_version >= 6
            else 1,
            decision=assess(a, ev.result, route) if a.schema_version >= 6 else None,
            summary=summary,
            profile=profile,
            route=route,
            images=images,
            scores=score_rows(ev.result),
            importance_csv=(folder / "feature_importance.csv").is_file(),
        )
        write("report-context.json", context.model_dump_json(indent=2))
        for name, content in render_reports(a, ev, context).items():
            write(name, content)
        write(
            "manifest.json",
            json.dumps(
                {
                    file.relative_to(folder).as_posix(): hashlib.sha256(
                        file.read_bytes()
                    ).hexdigest()
                    for file in folder.rglob("*")
                    if file.is_file()
                },
                indent=2,
            ),
        )
        folder.rename(dest)
    return dest


def leading_summary(importance, *, brief=False, targeted=False):
    ordered = sorted(importance.items(), key=lambda item: -item[1])
    maximum = ordered[0][1]
    if maximum == 0:
        return "No feature had a measurable contribution on these rows."
    if len(ordered) > 1 and maximum == ordered[-1][1]:
        return "All factors have the same average influence. No factor ranks above another."
    positive = [(name, value) for name, value in ordered if value > maximum * 1e-12]
    names = [name for name, _ in positive[:3]]
    suffix = ""
    if len(positive) > 3 and positive[2][1] == positive[3][1]:
        suffix = " Other factors tied for the last place shown."
    if len(names) == 1:
        return f"The only factor with a measurable average contribution on these rows was {names[0]}."
    prefix = (
        "Largest average contributions by magnitude — "
        if brief
        else (
            "For these selected cases, the most influential factors were "
            if targeted
            else "The most influential factors were "
        )
    )
    return prefix + ", ".join(names) + "." + suffix


def render_reports(a, ev, context):
    """Pure renderer shared by the writer and the offline consistency check."""
    summary, profile, route, images = (
        context.summary,
        context.profile,
        context.route,
        context.images,
    )
    decision = context.decision
    brief = bool(decision and a.options.report_level == "summary")
    detailed = not decision or a.options.report_level == "detailed"

    md, html = ["# Model audit"], ["<h1>Model audit</h1>"]

    def section(title):
        safe_title = title.replace("\r", " ").replace("\n", " ")
        for character in ["\\", "[", "]", "*", "_", "`", "<", ">"]:
            safe_title = safe_title.replace(character, "\\" + character)
        md.append("## " + safe_title)
        html.append("<h2>" + escape(title) + "</h2>")

    def line(text):
        text = str(text)
        md.append("    " + text.replace("\n", "\n    ").replace("\r", " "))
        html.append("<p>" + escape(text) + "</p>")

    def block(obj):
        text = (
            json.dumps(obj, indent=2, ensure_ascii=False, default=str)
            if obj
            else "Unavailable"
        )
        md.append("    " + text.replace("\n", "\n    "))
        html.append("<pre>" + escape(text) + "</pre>")

    r = ev.result
    section("Your results in simple English")
    if decision:
        html.append('<p class="assessment">' + escape(decision.assessment) + "</p>")
        md.append("**" + decision.assessment + "**")
        line(
            f"The model predicts '{r.target_column}' using {r.task_type}. Training used {r.split.training_rows} rows and testing used {r.split.test_rows} rows."
        )
        if summary:
            line(
                f"The original table had {summary.get('original_rows', 'unknown')} rows and {summary.get('input_feature_count', 'unknown')} input features."
            )
    intro = overview(a, r, summary, profile, route)
    for text in intro[:2] if brief else intro:
        line(text)
    if a.schema_version >= 17:
        from .audience import FORMULAS, guide

        for explanation in guide(a, r, profile, brief):
            line(explanation)
        if not brief and r.primary_metric in FORMULAS:
            if a.schema_version >= 20 and not detailed:
                html.append(
                    '<details class="formula"><summary>How the main score is calculated</summary>'
                )
            else:
                html.append(
                    "<details><summary>How the main score is calculated</summary>"
                )
            md.append("### How the main score is calculated")
            line(f"{r.primary_metric} — {FORMULAS[r.primary_metric]}")
            html.append("</details>")
    if decision and a.implementation:
        line(f"Model {a.model} ({a.implementation}). Explanation status {a.status}.")
    else:
        line(f"Model {a.model}. Explanation status {a.status}.")
    if a.status == "completed" and a.tree_spec and a.tree_spec.library == "autogluon":
        section("How the ensemble prediction was explained")
        line(
            "Each fitted tree model contributed its baseline and signed feature effects in target units. We combined these with the prediction weights before measuring importance."
        )
        for member in a.tree_spec.members:
            line(f"{member.name} ({member.spec.library}) weight {member.weight:.6%}")
    if decision:
        recalls = [
            f
            for f in a.findings
            if f.kind == "imbalance" and {"recall", "correct"} <= f.measures.keys()
        ]
        if len(recalls) > 1:
            weakest = min(recalls, key=lambda f: f.measures["recall"])
            if weakest.measures["recall"] < max(f.measures["recall"] for f in recalls):
                line(
                    f"Lowest detection rate — {weakest.detail}. The model identified {int(weakest.measures['correct'])} of {weakest.rows} cases ({weakest.measures['recall']:.1%})."
                )
    if decision:
        section("Why this model and how did it compare?")
        if a.schema_version >= 20:
            from .selection import explain_route, score_table, tradeoffs

            for text in explain_route(r, route, ev.engine):
                if not brief or text.startswith(
                    ("Check the handoff", "The routing row count", "The router did not")
                ):
                    line(text)
            if not brief:
                html.append(score_table(r))
                for text in tradeoffs(r, route):
                    line(text)
        for text in decision.comparison:
            if not brief or text.startswith(
                (
                    "Baseline ",
                    "Supplied selection reason",
                    "Selection reason unavailable",
                )
            ):
                line(text)
        if brief and a.status != "completed":
            line(a.reason)
    line(
        f"Requested verification mode {a.options.verification_mode}. {a.provenance.detail}"
    )
    if a.provenance.metrics_reproduced and not decision:
        line("We reproduced the selected model and baseline scores on the test rows.")
    if a.schema_version >= 8 and a.performance:
        perf = a.performance
        if not brief:
            section("How much work did this analysis need?")
        if a.status == "completed":
            line(
                f"Explained {len(a.explained_indices)} of {a.sampling.population} test rows in {perf.batches} batches of up to {perf.batch_rows} rows."
            )
            if perf.sample_limit < a.options.sample:
                line(
                    f"Resource limits reduced the requested sample from {a.options.sample} to {perf.sample_limit}. Review coverage or increase the budget."
                )
            if not brief:
                line(
                    f"Estimated contribution arrays used {perf.array_bytes:,} bytes. This estimate excludes the model, data preparation and other process memory."
                )
        if not brief:
            line(
                "Measured seconds by step (excluding report writing). "
                + ", ".join(f"{k} {v:.4f}" for k, v in perf.seconds.items())
            )
    if a.schema_version >= 9 and a.input_checks:
        section("Could the inputs reveal the answer?")
        for key, check in a.input_checks.items():
            label = "Input availability" if key == "availability" else "Two-input sums"
            line(f"{label} — {check.status}. {check.detail}")
    if a.schema_version >= 10:
        section("Which groups could we compare?")
        if not a.options.protected:
            line(
                "Fairness was not assessed. No approved group columns were supplied. The audit does not guess personal attributes."
            )
        else:
            fair = [f for f in a.findings if f.kind == "fairness"]
            line(
                f"Reported {len(fair)} fairness comparisons. Each side needs at least {a.options.minimum_group} eligible rows for each measure. Missing group labels are excluded for that comparison."
            )
            if a.options.intersections:
                line(
                    "Requested combinations — "
                    + ", ".join(" and ".join(pair) for pair in a.options.intersections)
                    + ". Each observed combination is compared with all other rows with both labels."
                )
            if not fair:
                line(
                    "No reliable group comparison was available. Check group labels, sample sizes and prediction availability."
                )
            else:
                line(
                    "These differences alone cannot establish bias. Repeated comparisons can involve the same people."
                )
                if r.class_labels:
                    line(
                        f"Review differences above {100 * (a.options.fairness_rate_gap or a.options.gap):.4g} percentage points in either direction."
                    )
                else:
                    line(
                        "Positive signed errors mean predictions ran high on average. Negative values mean they ran low. Review thresholds apply to differences in mean absolute error."
                    )
                    if a.options.fairness_mae_gap is not None:
                        line(
                            f"Review differences above {a.options.fairness_mae_gap:.4g} target units in either direction."
                        )
                    else:
                        line(
                            f"Review differences above {a.options.gap:.1%} of the average absolute error on eligible rows."
                        )
    if a.schema_version >= 23 and a.options.calibration_by_group and not brief:
        from .calibration import explain

        section("Do predicted probabilities match results across groups?")
        for message in explain(a):
            line(message)
    if a.schema_version >= 22 and a.options.column_limit and not brief:
        from .quality import describe_columns

        section("Input dictionary and quality checks")
        for message in describe_columns(a, r):
            line(message)
    if a.schema_version >= 16 and not brief:
        from .journey import journey

        section("How your data became a prediction")
        for number, (stage, detail) in enumerate(journey(a, r, context), 1):
            line(f"{number}. {stage} — {detail}")
    section("Warnings and suggested actions")
    if decision:
        alerts = [
            (item.severity, item.title, item.explanation, item.actions)
            for item in decision.notices
        ]
    else:
        alerts = [("Warning", *item) for item in warnings(a, r)]
    if not alerts:
        line(
            "No review flags were generated by the checks that ran. This does not establish that the model is suitable or free from risk."
        )
    shown_count = (
        max(2, sum(item[0] == "Critical" for item in alerts)) if brief else len(alerts)
    )
    for severity, title, explanation, actions in alerts[:shown_count]:
        level = f' data-level="{severity}"' if decision else ""
        html.append(
            f'<aside class="warning"{level} role="note"><p class="warning-title">{severity} — '
            + escape(title)
            + "</p><p>"
            + escape(explanation)
            + "</p><p><strong>Suggested actions</strong></p><ul>"
        )
        md.append("### " + severity + " — " + title)
        md.append("    " + explanation.replace("\r", " ").replace("\n", "\n    "))
        md.append("Suggested actions")
        for action in actions[:1] if brief else actions:
            html.append("<li>" + escape(action) + "</li>")
            md.append("- " + action)
        html.append("</ul></aside>")

    if brief:
        if len(alerts) > shown_count:
            line(
                f"{len(alerts) - shown_count} additional notices are in report-context.json. Choose detailed for the full review."
            )
        if a.outputs:
            output = a.outputs[0]
            scope = (
                "selected cases only"
                if a.sampling.scope == "targeted"
                else "explained rows"
            )
            section("Leading factors")
            label = (
                class_name(output.label, r, profile)
                if r.class_labels
                else r.target_column
            )
            line(
                f"Based on {len(a.explained_indices)} {scope} out of {r.split.test_rows} test rows for {label}."
            )
            names = sorted(output.importance, key=output.importance.get, reverse=True)
            if a.schema_version >= 13:
                line(leading_summary(output.importance, brief=True))
            elif len(set(output.importance.values())) == 1 and len(names) > 1:
                line("All factors have the same average influence.")
            else:
                line(
                    "Largest average contributions by magnitude — "
                    + ", ".join(names[:3])
                    + "."
                )
            if a.schema_version >= 15 and a.stability:
                if a.stability.status == "completed":
                    line(leader_text(a.stability.rankings[0], a.stability.repeats))
                else:
                    line("Ranking stability was not measured. " + a.stability.reason)
            if len(a.outputs) > 1:
                line(
                    "This summary covers the first class output. Choose standard or detailed for all classes."
                )
            if (
                a.options.individual_examples == "include"
                and output.examples
                and a.options.report_examples
            ):
                line(prediction_text(a, r, profile, 0))
                for text in individual_explanation(
                    output.examples[0], output, r, profile
                ):
                    line(text)
        if a.options.individual_examples == "ask":
            line("Preference not supplied. Individual prediction examples are omitted.")
        line("Review errors against your intended use before deployment.")
        line(f"Run {a.run_id} / attempt {a.attempt_id}")
        return finish_reports(md, html, context, brief=True)

    if a.schema_version >= 5 and a.findings:
        summary_lines = list(risk_summary(a))
        if summary_lines:
            section("Where did the model make mistakes?")
            if a.schema_version >= 7 and any(f.kind == "fairness" for f in a.findings):
                line(
                    "Selection rate means how often the model predicts a class. Precision measures how often those predictions are correct. True positive rate measures how many actual cases it finds. False positive rate measures how often it assigns that class to other cases."
                )
            if a.schema_version >= 7 and any(
                "holm_p" in f.measures for f in a.findings
            ):
                line(
                    "We compare each group with the remaining eligible rows. A positive difference means a higher value in the group. The review threshold flags the size of a difference. An adjusted p-value of 0.05 or less flags statistical evidence after allowing for multiple checks. The ranges describe individual comparisons."
                )
            line(
                "These checks use eligible test rows. Small groups can give uncertain estimates. A difference alone cannot establish unfairness."
                if a.schema_version >= 10
                else "These checks use the full test set. Small groups can give uncertain estimates. A difference alone cannot establish unfairness."
            )
            for text in summary_lines:
                line(text)
    if a.sampling:
        section("Which rows did we explain?")
        for text in sampling_summary(a, r):
            line(text)
    if a.stability:
        section("How much does the ranking change?")
        for text in stability_summary(a.stability, a.sampling):
            line(text)
    targeted = a.sampling and a.sampling.scope == "targeted"
    section(
        "Which factors influenced these selected cases?"
        if targeted
        else "Which factors influenced the model?"
    )
    line(
        "Longer importance bars show factors with larger average influence on the explained predictions. They do not show whether the factor increases or decreases every prediction, and they do not establish cause and effect."
    )
    if not a.outputs:
        line("Feature explanations are not available for this run. " + a.reason)
    include = a.options.individual_examples == "include"
    section("Your choice about individual examples")
    if a.options.individual_examples == "ask":
        line(
            "Preference not supplied. Ask the reader whether individual prediction examples should be included, then regenerate the report with their choice. Individual examples are omitted from this report."
        )
    elif not include:
        line(
            "You chose to exclude individual prediction examples. They are omitted from this report and its printable version."
        )
    else:
        line("You chose to include individual prediction examples.")
    if a.schema_version >= 12:
        if a.options.local and a.outputs:
            line(
                "The private explanation.json retains individual contributions. Choose exclude or local=0 before generating an audit to prevent this."
            )
        else:
            line(
                "No individual contributions were saved. Keep the audit folder private because it can contain row IDs, group names and supplied context."
            )
    else:
        line(
            "This preference controls human-readable reports and waterfall charts. Machine-readable explanation.json retains the examples requested by the local option. Set local=0 as well if these should not be saved."
        )

    for index, output in enumerate(a.outputs):
        label = (
            "Predicted value"
            if r.class_labels is None
            else class_name(output.label, r, profile)
        )
        section("Factors for " + label)
        ordered = sorted(output.importance.items(), key=lambda item: -item[1])
        ranking = None
        if a.stability and a.stability.status == "completed":
            ranking = a.stability.rankings[index]
            for text in ranking_summary(ranking, a.stability.repeats):
                line(text)
        if a.schema_version >= 13:
            line(leading_summary(output.importance, targeted=targeted))
        elif (
            a.schema_version >= 5
            and len(ordered) > 1
            and ordered[0][1] == ordered[-1][1]
        ):
            line(
                "All factors have the same average influence. No factor ranks above another."
            )
        else:
            line(
                (
                    "For these selected cases, the most influential factors were "
                    if targeted
                    else "The most influential factors were "
                )
                + ", ".join(name for name, _ in ordered[:3])
                + "."
            )
        maximum = max(output.importance.values()) or 1
        if not detailed and len(ordered) > 10:
            line("Showing the ten leading factors. All values are in explanation.json.")
            ordered = ordered[:10]
        for name, value in ordered:
            line(f"{name}  {value:.6g}")
            html.append(f'<meter min="0" max="{maximum}" value="{value}"></meter>')
            if ranking:
                feature = ranking.features[name]
                if ranking.evidence is not None:
                    line(
                        f"Resampled range {feature.p05:.4g} to {feature.p95:.4g}. "
                        + (
                            f"Share of a top {ranking.evidence.places} place across all resamples {feature.top_k_frequency:.1%}."
                            if ranking.defined_correlations
                            else "Ranking unavailable."
                        )
                    )
                else:
                    line(
                        f"Resampled range {feature.p05:.4g} to {feature.p95:.4g}. Share of a top {a.stability.top_k} place across samples {feature.top_k_frequency:.1%}."
                    )
        if include:
            shown = output.examples[: a.options.report_examples]
            line(
                f"Showing {len(shown)} local examples. All saved examples are in explanation.json."
            )
            for example_index, example in enumerate(shown):
                if decision:
                    line(prediction_text(a, r, profile, example_index))
                for text in individual_explanation(example, output, r, profile):
                    line(text)
                if detailed:
                    block(example.model_dump())

    if (
        a.schema_version >= 21
        and include
        and a.outputs
        and a.outputs[0].examples
        and a.options.report_examples
    ):
        from .cases import compare_cases

        section("Reading individual predictions")
        for message in compare_cases(a, r, profile):
            line(message)
    captions = {
        "missing": "Missing values in the raw test inputs. Darker cells mean more missing values. At most 12 of the first 100 inputs are shown.",
        "correlation": "Pearson correlation in the test inputs. Blue and red indicate opposite and same-direction linear patterns. The count is the number of finite pairs. A dash means fewer than ten pairs or undefined correlation. Association cannot establish cause.",
        "stability": "Membership in the leading list across repeated samples. Ties share places. Frequent membership alone cannot identify a consistent winner.",
        "importance": "Feature importance. Longer bars mean greater average influence.",
        "beeswarm": "Contribution distribution. Each dot shows one contribution; the horizontal position gives its direction and size.",
        "waterfall": "One prediction. Red contributions increase the explained score and blue contributions decrease it. The lines show the starting and final scores.",
        "dependence": "Observed feature values and their contributions. This relationship does not establish causation.",
        "class": "Training class counts. Unequal counts can make overall accuracy harder to interpret.",
        "group": "Group errors and sample counts. Differences are diagnostic findings requiring review.",
    }
    if a.schema_version >= 19 and a.options.error_charts:
        section("Where predictions and outcomes differ")
        if a.error_chart is None:
            line(
                "Chart unavailable. Requires verified test predictions and supported group sizes."
            )
        else:
            from .error_charts import describe, matrix_table, plot

            for text in describe(a.error_chart, r):
                line(text)
            if a.error_chart.matrix:
                html.append(matrix_table(a.error_chart, r))
            html.append(plot(a.error_chart))
    section("Charts explained")
    views = None
    if (
        a.schema_version >= 18
        and a.options.contribution_explorer
        and a.outputs
        and a.options.plot_outputs
    ):
        from .explorer import explorer

        views = tuple("<h2>Contribution explorer</h2>" + body for body in explorer(a))
        line("See the contribution explorer at the end of the HTML report.")
    for image in images:
        # Defensive filter also protects report preferences if a chart renderer is replaced.
        if image.startswith("waterfall") and not include:
            continue
        caption = captions.get(image.split("_")[0], "Supporting model chart.")
        html.append(
            f'<figure><img src="plots/{image}" alt="{escape(caption, quote=True)}"><figcaption>{escape(caption)}</figcaption></figure>'
        )
        md.append(f"![{caption}](plots/{image})")

    section("Limits on what you can conclude")
    for note in a.limitations:
        line(note)
    line(
        "The report does not approve the model for a particular purpose. The user and model owner must define acceptable errors and review the consequences of wrong predictions."
    )

    if not detailed:
        line(f"Run {a.run_id} / attempt {a.attempt_id}")
        return finish_reports(md, html, context, explorer_views=views)
    html.append("<details><summary>Technical details and source evidence</summary>")
    section("Final test evaluation")
    if r.class_labels is not None:
        line(
            "Class labels "
            + ", ".join(class_name(label, r, profile) for label in r.class_labels)
        )
    line(
        f"{r.task_type} | target {r.target_column} | {r.split.test_rows} test rows | primary metric {r.primary_metric}"
    )
    for entry in context.scores:
        line(entry.line())
        for note in entry.warnings:
            line(note)
    for title, data in [
        ("Dataset profile", profile),
        ("Preprocessing", summary),
        ("Route rationale and exclusions", route),
    ]:
        section(title)
        block(data)
    section("Risk and fairness diagnostics")
    for finding in a.findings:
        line(
            f"{finding.kind} | {finding.detail} | n={finding.rows} | "
            + ", ".join(f"{key}={value:.5g}" for key, value in finding.measures.items())
        )
    section("Provenance")
    line(f"Run {a.run_id} / attempt {a.attempt_id}")
    line(
        f"Source verification {a.provenance.source_status}. Predictor identity {a.provenance.predictor_identity}."
    )
    evidence = a.model_dump(
        mode="json",
        exclude={
            "findings",
            "outputs",
            "limitations",
            "training_reference_indices",
            "explained_indices",
            "sampling",
            "stability",
            "predicted_labels",
            "local_outcomes",
            "columns_reviewed",
            "calibration",
        },
    )
    if a.schema_version < 23:
        evidence["options"].pop("calibration_by_group")
    if a.schema_version < 22:
        evidence["options"].pop("column_limit")
    if a.schema_version < 21:
        evidence["options"].pop("include_outcomes")
    if a.schema_version < 19:
        evidence.pop("error_chart")
        evidence["options"].pop("error_charts")
    if a.schema_version < 18:
        evidence["options"].pop("contribution_explorer")
    if a.schema_version < 17:
        evidence["options"].pop("audience")
    if a.schema_version < 12:
        for key in ("max_source_cells", "max_csv_bytes"):
            evidence["options"].pop(key)
    if a.schema_version < 10:
        for key in ("intersections", "fairness_rate_gap", "fairness_mae_gap"):
            evidence["options"].pop(key)
    if a.schema_version < 9:
        evidence.pop("input_checks", None)
        evidence["options"].pop("unavailable_at_prediction")
        evidence["options"].pop("max_pair_cells")
    if a.schema_version < 8:
        evidence.pop("performance", None)
        for key in (
            "max_class_rate_checks",
            "max_proxy_cells",
            "batch_size",
            "adaptive_sample",
            "max_array_bytes",
            "max_analysis_seconds",
        ):
            evidence["options"].pop(key)
    if a.schema_version < 7:
        evidence["options"].pop("entity_column")
        evidence["options"].pop("time_column")
    if a.schema_version < 6:
        evidence["options"].pop("report_level")
    if a.schema_version < 5:
        for key in ("stability_repeats", "stability_top_k", "max_stability_values"):
            evidence["options"].pop(key)
    elif a.stability:
        evidence["stability"] = a.stability.model_dump(exclude={"rankings"})
    if a.schema_version < 4:
        # Version 3 reports must still reproduce byte for byte.
        for key in (
            "sampling",
            "sampling_group",
            "quantile_bins",
            "decision_threshold",
        ):
            evidence["options"].pop(key)
    elif a.sampling:
        hidden = {"stratum_ids", "weights"}
        if a.sampling.breakdown == "group":
            hidden.update({"counts", "selected"})
        evidence["sampling"] = a.sampling.model_dump(exclude=hidden)
    block(evidence)
    html.append("</details>")
    return finish_reports(md, html, context, explorer_views=views)


def finish_reports(md, html, context, brief=False, explorer_views=None):
    reports = {}

    def write(name, content):
        reports[name] = content

    content = "\n".join(html)
    screen, paper = explorer_views or ("", "")
    header = (
        '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Model audit</title><style>'
        + STYLE
        + (REVIEW_STYLE if context.renderer_version >= 2 else "")
        + (RELEASE_STYLE if context.renderer_version >= 3 else "")
        + "</style></head><body>"
    )
    if brief:
        header = header.replace("<body>", '<body class="brief">')
    toolbar = '<nav class="toolbar"><a href="audit-print.html">Open printable report</a><p>Use your browser Print command to print or save as PDF. Review warnings before using these results.</p></nav>'
    write("audit.html", header + toolbar + content + screen + "</body></html>")
    print_content = content.replace("<details>", "<details open>")
    print_content = (
        print_content.replace(
            '<details class="formula"><summary>How the main score is calculated</summary>',
            '<div class="formula"><strong>How the main score is calculated</strong>',
        ).replace("</details>", "</div>", 1)
        if '<details class="formula">' in content
        else print_content
    )
    print_note = " Technical details are expanded." if "<details>" in content else ""
    write(
        "audit-print.html",
        header
        + '<nav class="toolbar"><a href="audit.html">Back to screen report</a><p>Printable report. Use Print or Save as PDF in your browser.'
        + print_note
        + "</p></nav>"
        + print_content
        + paper
        + "</body></html>",
    )
    write("audit.md", "\n\n".join(md))
    return reports
