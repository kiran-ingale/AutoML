import hashlib
import json
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4


def persist(
    parent, a, ev, summary, profile, route, features=None, target=None, plots=False
):
    root = parent / "xai"
    root.mkdir(exist_ok=True)
    dest = root / uuid4().hex
    with TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp) / "bundle"
        folder.mkdir()

        def write(name, content):
            (folder / name).write_text(content, encoding="utf-8")

        images = []
        if plots and a.outputs:
            if len(a.outputs) > a.options.plot_outputs:
                a.limitations.append(
                    "Plots are limited by plot_outputs. Complete importance values remain in JSON and CSV."
                )
            try:
                from .visualizations import render

                images = render(folder / "plots", a, features, target)
            except Exception as exc:  # noqa: BLE001 - optional charts preserve evaluation
                a.limitations.append(f"Charts incomplete ({type(exc).__name__}).")
        write("explanation.json", a.model_dump_json(indent=2))
        md = ["# Model audit"]
        html = [
            '<!doctype html><html lang="en"><meta charset="utf-8"><title>Model audit</title><style>body{max-width:960px;margin:3em auto;padding:0 1em;font:16px/1.55 system-ui;color:#16354b;overflow-wrap:anywhere}h2{border-top:1px solid #b9ccd6;padding-top:1em}pre{white-space:pre-wrap;background:#eff5f7;padding:1em}meter{width:45%}</style><h1>Model audit</h1>'
        ]

        def section(title):
            md.append("## " + title)
            html.append("<h2>" + title + "</h2>")

        def line(s):
            html.append("<p>" + escape(s) + "</p>")
            md.append("    " + s.replace("\n", "\n    ").replace("\r", " "))

        def block(obj):
            s = (
                json.dumps(obj, indent=2, ensure_ascii=False, default=str)
                if obj
                else "Unavailable"
            )
            md.append("    " + s.replace("\n", "\n    "))
            html.append("<pre>" + escape(s) + "</pre>")

        line(f"{a.model} | {a.engine} | {a.method} | {a.status} {a.reason}")
        line(f"Run {a.run_id} / attempt {a.attempt_id}")
        line(
            f"Source verification {a.provenance.source_status}. Predictor identity {a.provenance.predictor_identity}."
        )
        section("Final test evaluation")
        r = ev.result
        names = (profile or {}).get("class_names")
        if r.class_labels is not None:
            if isinstance(names, list) and len(names) == len(r.class_labels):
                line(
                    "Class labels "
                    + ", ".join(
                        f"{label} = {name}"
                        for label, name in zip(r.class_labels, names, strict=True)
                    )
                )
            else:
                line(
                    "Class labels "
                    + ", ".join(str(label) for label in r.class_labels)
                    + ". Descriptive names were not supplied."
                )
        line(
            f"{r.task_type} | target {r.target_column} | {r.split.test_rows} test rows | primary metric {r.primary_metric}"
        )
        for entry in [r.baseline, *r.leaderboard]:
            role = (
                "Baseline"
                if entry is r.baseline
                else "Selected"
                if entry.selected
                else "Candidate"
            )
            line(
                f"{role} {entry.model} | "
                + " | ".join(
                    f"{k} {v.value if v.value is not None else 'undefined'} ({v.unit}, {v.direction} is better)"
                    for k, v in entry.metrics.items()
                )
            )
            for warning in entry.warnings:
                line(warning)
        for title, data in [
            ("Dataset profile", profile),
            ("Preprocessing", summary),
            ("Route rationale and exclusions", route),
        ]:
            section(title)
            block(data)
        section("Global and local explanations")
        if not a.outputs:
            line(a.reason)
        for output in a.outputs:
            line(
                f"{output.label} | mean absolute contribution | {a.scale} | n={len(a.explained_indices)}"
            )
            peak = max(output.importance.values()) or 1
            for name, value in sorted(
                output.importance.items(), key=lambda item: -item[1]
            ):
                line(f"{name}  {value:.6g}")
                html.append(f'<meter min="0" max="{peak}" value="{value}"></meter>')
            line(
                "Local contributions add to the baseline to reconstruct the raw output."
            )
            line(
                f"Showing {min(len(output.examples), a.options.report_examples)} local examples. All saved examples are in explanation.json."
            )
            for example in output.examples[: a.options.report_examples]:
                block(example.model_dump())
        for image in images:
            html.append(
                f'<figure><img style="max-width:100%" src="plots/{image}" alt="{image}"></figure>'
            )
            md.append(f"![{image}](plots/{image})")
        section("Risk and fairness diagnostics")
        for f in a.findings:
            line(
                f"{f.kind} | {f.detail} | n={f.rows} | "
                + ", ".join(f"{k}={v:.5g}" for k, v in f.measures.items())
            )
        section("Limitations")
        for note in a.limitations:
            line(note)
        section("Provenance")
        line(
            "See explanation.json for sampled row indices and manifest.json for file hashes."
        )
        block(
            a.model_dump(
                mode="json",
                exclude={
                    "findings",
                    "outputs",
                    "limitations",
                    "training_reference_indices",
                    "explained_indices",
                },
            )
        )
        write("audit.md", "\n\n".join(md))
        write("audit.html", "\n".join(html) + "</html>")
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
