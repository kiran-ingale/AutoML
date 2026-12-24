"""Build a standalone comparison from a complete, local Phase 8B directory."""

import argparse
import json
from html import escape
from pathlib import Path
from statistics import mean

from .research_evidence import HOLDOUT, collect

DATA = {
    "adult": "Adult income",
    "bank": "Bank marketing",
    "concrete": "Concrete · MPa",
    "bike": "Bikes · rentals/h",
    "har": "Activity",
    "cover": "Forest cover",
}
MODELS = {"xgboost": "XGBoost", "lightgbm": "LightGBM", "catboost": "CatBoost"}

CSS = """
*{box-sizing:border-box}
body{margin:0;background:#edf2f5;color:#162e42;font:16px/1.48 "Segoe UI",Arial,sans-serif}
nav,section{max-width:1050px;margin:18px auto;padding:32px 5%;background:white}
nav{display:flex;gap:22px;flex-wrap:wrap;background:#15354a;padding-block:16px}
a{color:white}header{color:#006b63;font-weight:bold;letter-spacing:.12em;font-size:.82em;
text-transform:uppercase;border-top:4px solid;padding-top:10px}
h1,h2{font-size:2em;line-height:1.12;letter-spacing:-.03em;margin:.6em 0 .3em}
h3{margin:1em 0 .25em}p{margin:.45em 0 1em}
aside{border-left:4px solid #b42834;background:#fff5f4;padding:.7em 1em;margin:.9em 0}
aside strong{color:#ad1727;display:block}aside p{margin:.15em 0}
.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin:1em 0}
.grid div{background:#e8f6f2;padding:1em;color:#075752}.grid b{display:block;font-size:1.6em}
.scroll{overflow:auto}table{width:100%;border-collapse:collapse;font-size:.87em;white-space:nowrap}
th,td{text-align:right;padding:.42em;border-bottom:1px solid #d6e2e5;font-variant-numeric:tabular-nums}
th:first-child,td:first-child,tbody th{text-align:left}
thead{background:#15354a;color:white}tbody tr:nth-child(even){background:#f4f8fa}
i{display:inline-block;width:5em;background:#dfebee;margin-right:.6em}
i b{display:block;border-top:.65em solid #007970}
small{display:block;margin:.7em 0;color:#465d6b}
@media screen and (max-width:680px){.grid{grid-template-columns:1fr}nav{gap:10px}body{font-size:15px}}
@page{size:A4;margin:15mm}
@media print{body{background:white;font-size:10.5pt;-webkit-print-color-adjust:exact;print-color-adjust:exact}
th,td{padding:.29em}#p2 th,#p2 td{padding:.19em}#p2{line-height:1.35}nav{display:none}section{padding:0;margin:0;break-before:page}section:first-of-type{break-before:auto}
.scroll{overflow:visible}table{font-size:9pt}tr,aside{break-inside:avoid}thead{color:#15354a;background:#e6eff4}}
"""


def warning(title, text, action):
    return f"<aside><strong>Warning · {escape(title)}</strong><p>{escape(text)}</p><b>Next step</b> — {escape(action)}</aside>"


def bar(value):
    if not 0 <= value <= 1:
        raise ValueError("Fraction outside chart scale")
    return f'<i aria-hidden="true"><b style="width:{value:.3%}"></b></i>{value:.1%}'


def table(headers, rows, chart=None):
    head = "".join(f'<th scope="col">{escape(h)}</th>' for h in headers)
    body = ""
    for row in rows:
        cells = "".join(
            "<td>" + (bar(x) if j == chart else escape(str(x))) + "</td>"
            for j, x in enumerate(row[1:], 1)
        )
        body += f'<tr><th scope="row">{escape(row[0])}</th>{cells}</tr>'
    return f'<div class="scroll" tabindex="0"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def overview(configs):
    bank = [r for r in configs if r["dataset"] == "bank"]

    def span(key):
        v = [r[key] for r in bank]
        return f"{min(v):.2%}–{max(v):.2%}"

    weakest = min(configs, key=lambda r: r["seed_top5"])
    bottom = sum(r["beats_bottom"] for r in configs)
    random = sum(r["beats_random"] for r in configs)
    return f"""<h1>Can we trust the predictions?</h1>
    <p>Three tree models tackled six tasks. We trained each model three times on the same split.
    In bank marketing, high accuracy went hand in hand with missing most subscribers.</p>
    <div class="grid"><div><b>54</b>primary runs</div><div><b>{bottom}/54</b>top inputs moved predictions more than bottom inputs</div>
    <div><b>{random}/54</b>top inputs moved predictions more than random inputs</div></div>
    <h3>Bank marketing · finding likely subscribers</h3>
    {table(["Model", "Accuracy", "Actual subscribers found"], [[MODELS[r["engine"]], r["mean"], format(r["mean_recall"], ".2%")] for r in bank], chart=1)}
    {warning("Accuracy can hide missed customers", f"Accuracy was {span('mean')}. The models identified {span('mean_recall')} of actual subscribers. Most customers did not subscribe, so getting those cases right can hide the misses.", "Decide the cost of missing a subscriber and of making an unnecessary call. Compare thresholds on validation data.")}
    {warning("Check which inputs you can rely on", f"The lowest average top-five overlap was {weakest['seed_top5']:.1%} for {MODELS[weakest['engine']]} on {DATA[weakest['dataset']]}. Training again can change which inputs look important.", "Check related features together and repeat the experiment on another split before using the ranking.")}
    <h3>How to read this study</h3><p>Page 2 compares predictions with a simple baseline. Page 3 checks what moves the predictions. Page 4 covers group differences and inputs that give away the answer.</p>
    <small>Research only · Fixed settings, no automatic model selection. A large prediction change shows sensitivity. It cannot establish cause or guarantee a correct explanation for an individual.</small>"""


def performance(configs):
    def row(r):
        def fmt(v):
            if v is None:
                return "—"
            return f"{v:.2%}" if r["metric"] == "accuracy" else f"{v:.2f}"

        return [
            DATA[r["dataset"]],
            MODELS[r["engine"]],
            f"{r['test']:,}",
            fmt(r["baseline"]),
            fmt(r["mean"]),
            fmt(r["min"]) + " – " + fmt(r["max"]),
            fmt(r["external"]),
        ]

    def scores(metric):
        return table(
            [
                "Task",
                "Model",
                "Test rows",
                "Baseline",
                "Mean",
                "Seed range",
                "Separate",
            ],
            [row(r) for r in configs if r["metric"] == metric],
        )

    return f"""<h2>How well did the models predict?</h2>
    <p>Compare models within one task. Each mean and range uses three training seeds on the same internal test rows. The range shows how much the score changed across fits.</p>
    <h3>Classification · higher accuracy is better</h3>{scores("accuracy")}
    <h3>Regression · lower error is better</h3>{scores("root_mean_squared_error")}
    <small>Root mean squared error gives extra weight to large mistakes. MPa measures concrete strength. Bike errors use rentals per hour. The baseline always predicts the most common class or the training mean.</small>
    <h3>What does “Separate” mean?</h3>
    <p>These averages use the same trained models on {HOLDOUT["adult"]:,} official Adult test rows, {HOLDOUT["har"]:,} activity windows from new people or {HOLDOUT["bike"]:,} bike observations from 2012. A dash means no separate test.</p>
    {warning("Check new people and future dates", "Random test rows can resemble training rows. Activity windows can share a participant and bike observations can share a season.", "Use people or dates outside training to estimate performance in a new setting. The bike study used observed weather.")}"""


def explanations(configs):
    rows = [
        [
            DATA[r["dataset"]],
            MODELS[r["engine"]],
            r["probe_n"],
            *(f"{r[k]:.4f}" for k in ("top", "random", "bottom")),
            r["seed_top5"],
            f"{r['sample64_top5']:.0%}",
            f"{r['sample128_top5']:.0%}",
        ]
        for r in configs
    ]
    return f"""<h2>Do important inputs move predictions?</h2>
    <p>TreeSHAP ranked the inputs using 128 test rows per fit. On different rows we shuffled three inputs together five times. The numbers show average prediction changes for high-ranked, random and low-ranked inputs.</p>
    {table(["Task", "Model", "Rows", "Top", "Random", "Bottom", "Top 5 shared", "64", "128"], rows, 6)}
    <small>Rows shows how many examples we shuffled. Classification uses probability distance from 0 to 1. Regression uses the task units. Values rounded to zero can hide small effects.</small>
    <h3>Would the same five inputs come back?</h3>
    <p>The bar shows average overlap across the three pairs of training seeds. Four shared inputs out of five means 80%. The last columns compare new samples of 64 and 128 rows with the original ranking for the same fitted model.</p>
    <p>Related inputs can stand in for each other. Shuffling can also create unlikely combinations. Repeat the check with realistic combinations before relying on a feature.</p>
    <small>Split seed 42 · 80% training and 20% internal test · Training seeds 42, 73 and 101 · 24 rounds · Depth 3 · Learning rate 0.15 · These repeated fits cannot estimate uncertainty on new populations.</small>"""


def risk(d):
    groups = d["groups"]
    gaps = [g["gap"] * 100 for g in groups]
    rates = []
    for engine, label in MODELS.items():
        runs = [r for r in groups if r["engine"] == engine]
        rates.append(
            [
                label,
                *(f"{mean(r[k] for r in runs):.2%}" for k in ("female", "male")),
                f"{100 * mean(r['gap'] for r in runs):+.2f} pp",
            ]
        )
    pairs = [
        [
            DATA[r["dataset"]],
            f"{r['clean']:.4f}",
            f"{r['restored']:.4f}",
            r["flags"],
            "Yes" if r["original_hit"] else "No",
            "Yes" if r["restored_hit"] else "No",
        ]
        for r in d["pairs"]
    ]
    return f"""<h2>Where could the audit miss a risk?</h2>
    <h3>Adult income · predicted above $50,000</h3>
    {table(["Model", "Female (2,158)", "Male (4,355)", "Female minus male"], rates)}
    {warning("Review the difference between groups", f"Across nine fits the gap ranged from {min(gaps):+.2f} to {max(gaps):+.2f} percentage points (pp). We reused the same people. These differences alone cannot prove discrimination.", "Check false alarms, missed cases and how the historical labels were collected.")}
    <small>Across the study, {sum(c["suppressed"] for c in d["configs"])} low-support notices indicated limited evidence. In synthetic tests the equal-case gap was {100 * d["equal_gap"]:.1f} pp and the planted gap measured {100 * d["planted_gap"]:.1f} pp. Small group excluded from comparison, {"yes" if d["small_suppressed"] else "no"}.</small>
    <h3>Leakage · giving the model a clue from the future</h3>
    <p>We deliberately restored unsafe fields for XGBoost seed 42 on the same split. Bank uses ROC-AUC, a ranking score where higher is better. Bikes use prediction error where lower is better.</p>
    {table(["Task", "Clean", "Restored", "Auto flags", "Check · clean", "Check · restored"], pairs)}
    <small>Auto flags count standard leakage warnings on restored data. The last columns show whether separate research checks found the specific issue.</small>
    {warning("Exclude restored scores from model selection", "Call duration is unknown before a call. Casual and registered rentals add up to the answer.", "Record when each field becomes available. Remove late fields and target components before training.")}
    <h3>AutoGluon · separate Concrete checks</h3>
    {table(["Wrapper", "Explanation", "Reason"], d["adapters"])}
    <small>Evaluation is retained for unsupported explanations. These four checks lack independent training references. Separate scores and research controls rely on saved study records outside the standard audit manifest.</small>"""


def render(data, printable=False):
    sections = [
        ("Summary", overview(data["configs"])),
        ("Performance", performance(data["configs"])),
        ("Explanations", explanations(data["configs"])),
        ("Risks", risk(data)),
    ]
    nav = (
        ""
        if printable
        else "<nav>"
        + "".join(
            f'<a href="#p{i}">{name}</a>' for i, (name, _) in enumerate(sections, 1)
        )
        + "</nav>"
    )
    pages = "".join(
        f'<section id="p{i}"><header>Adaptive AutoML / XAI study &nbsp; · &nbsp; 0{i} / {name}</header>{body}</section>'
        for i, (name, body) in enumerate(sections, 1)
    )
    return f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Adaptive AutoML | XAI research comparison</title><style>{CSS}</style><body>{nav}<main>{pages}</main></body></html>'


def build(root, output):
    if output.resolve().is_relative_to(
        Path(__file__).resolve().parents[4]
    ) or output.resolve().is_relative_to(root.resolve()):
        raise ValueError("Choose a new folder outside the repository and study")
    if output.exists():
        raise FileExistsError(output)
    data = collect(root)
    files = {
        "evidence.json": json.dumps(data, allow_nan=False, indent=2, sort_keys=True),
        "index.html": render(data),
        "print.html": render(data, True),
    }
    output.mkdir(parents=True)
    for name, content in files.items():
        (output / name).write_text(content, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.study, args.output)
