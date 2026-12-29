import csv
import hashlib
import json
import re
from html.parser import HTMLParser
from pathlib import Path

from .decision_support import assess
from .provenance import preprocessing_fingerprint
from .report import render_reports
from .report_contracts import ReportContext, csv_label, score_rows


def reproduce_explanations(
    folder, prepared, *, model, model_artifact, trusted_reference
):
    """Strictly replay saved numerical evidence using the owner's trusted model."""
    from .contracts import Audit
    from .runner import _calculate

    folder = Path(folder)
    if trusted_reference is None or not all(trusted_reference.model_dump().values()):
        raise ValueError("Replay requires a complete trusted reference")
    checks = verify_bundle(folder, trusted_reference=trusted_reference)
    saved = Audit.model_validate_json((folder / "explanation.json").read_bytes())
    context = ReportContext.model_validate_json(
        (folder / "report-context.json").read_bytes()
    )
    replay, _, _ = _calculate(
        folder.parent.parent / "evaluation.json",
        prepared,
        model,
        saved.options.model_copy(update={"verification_mode": "verified"}),
        context.profile,
        context.route,
        model_artifact,
        trusted_reference,
        legacy_stability=saved.schema_version < 15,
    )
    if replay.status != "completed":
        raise ValueError(f"Replay did not complete. {replay.reason}")
    for key in (
        "training_reference_indices",
        "explained_indices",
        "sampling",
        "predicted_labels",
        "local_outcomes",
        "columns_reviewed",
        "calibration",
        "feature_map",
        "tree_spec",
        "class_labels",
        "outputs",
        "stability",
        "error_chart",
    ):
        if getattr(replay, key) != getattr(saved, key):
            raise ValueError(f"Replayed {key} differs from saved evidence")
    return {**checks, "explanations_reproduced": True}


class ImageReferences(HTMLParser):
    def __init__(self):
        super().__init__()
        self.paths = []

    def handle_starttag(self, tag, attrs):
        if tag == "img":
            self.paths.append(dict(attrs).get("src", ""))


def verify_bundle(folder, *, trusted_reference=None):
    """Verify persisted files and report values without loading any model."""
    from backend.app.schemas.evaluation import EvaluationArtifact

    from .contracts import Audit

    folder = Path(folder)
    if (folder / "manifest.json").is_symlink():
        raise ValueError("Invalid manifest path")
    manifest = json.loads((folder / "manifest.json").read_text())
    required = {"explanation.json", "audit.md", "audit.html"}
    if not isinstance(manifest, dict) or not required <= manifest.keys():
        raise ValueError("Incomplete manifest: required report files missing")
    actual = {
        file.relative_to(folder).as_posix()
        for file in folder.rglob("*")
        if file.is_file() and file != folder / "manifest.json"
    }
    if set(manifest) != actual:
        raise ValueError("Manifest does not cover exactly the persisted files")
    for name, expected in manifest.items():
        if not isinstance(expected, str) or not re.fullmatch(r"[a-f0-9]{64}", expected):
            raise ValueError("Invalid manifest checksum")
        file = (folder / name).resolve()
        if (
            Path(name).as_posix() != name
            or ".." in Path(name).parts
            or Path(name).is_absolute()
            or not file.is_relative_to(folder.resolve())
            or not file.is_file()
            or (folder / name).is_symlink()
        ):
            raise ValueError("Invalid artifact path")
        if hashlib.sha256(file.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Artifact checksum mismatch: {name}")
    audit = Audit.model_validate_json((folder / "explanation.json").read_bytes())
    if audit.schema_version >= 12:
        allowed = required | {
            "report-context.json",
            "audit-print.html",
            "feature_importance.csv",
        }
        if audit.schema_version >= 19 and audit.options.error_charts and audit.outputs:
            allowed.update({"plots/missing_test.png", "plots/correlation_test.png"})
            if audit.stability and audit.stability.status == "completed":
                allowed.update(
                    f"plots/stability_{i}.png"
                    for i in range(
                        min(len(audit.stability.rankings), audit.options.plot_outputs)
                    )
                )
        for name in manifest.keys() - allowed:
            if not re.fullmatch(
                r"plots/((importance|dependence|beeswarm)_\d+|waterfall_\d+_\d+|group_performance|class_distribution)\.png",
                name,
            ):
                raise ValueError("Unexpected file in audit bundle")
            if audit.options.individual_examples != "include" and name.startswith(
                ("plots/waterfall_", "plots/dependence_", "plots/beeswarm_")
            ):
                raise ValueError("Individual charts conflict with report preference")
    images = ImageReferences()
    images.feed((folder / "audit.html").read_text(encoding="utf-8"))
    markdown = (folder / "audit.md").read_text(encoding="utf-8")
    # Indented audit values are literal Markdown code, including feature
    # names that happen to look like image references.
    references = images.paths + re.findall(
        r"^!\[[^\]]*\]\(([^)]+)\)", markdown, re.MULTILINE
    )
    if (folder / "audit-print.html").exists():
        printed = ImageReferences()
        printed.feed((folder / "audit-print.html").read_text(encoding="utf-8"))
        references.extend(printed.paths)
    if any(name not in manifest for name in references):
        raise ValueError("Report references an unlisted or missing image")
    evaluation = folder.parent.parent / "evaluation.json"
    source = evaluation.read_bytes()
    if hashlib.sha256(source).hexdigest() != audit.evaluation_sha256:
        raise ValueError("Evaluation checksum mismatch")
    ev = EvaluationArtifact.model_validate_json(source)
    audit.check_evaluation_labels(ev.result.class_labels)
    if audit.calibration and (
        not ev.result.class_labels
        or any(c.n + c.other > ev.result.split.test_rows for c in audit.calibration)
    ):
        raise ValueError("Group calibration differs from evaluation scope")
    for c in audit.columns_reviewed:
        if (
            c.train_missing + c.distinct > ev.result.split.training_rows
            or c.test_missing + max(c.unseen or 0, c.unusual or 0)
            > ev.result.split.test_rows
        ):
            raise ValueError("Column review exceeds split counts")
    if audit.error_chart is not None:
        audit.error_chart.validate_against(ev.result)
    if audit.sampling and audit.sampling.population != ev.result.split.test_rows:
        raise ValueError("Sampling population differs from evaluation")
    if (
        ev.run_id,
        ev.attempt_id,
        ev.result.selected_model,
        ev.engine,
        ev.result.split.row_indices_sha256,
        ev.result.split.random_state,
    ) != (
        audit.run_id,
        audit.attempt_id,
        audit.model,
        audit.engine,
        audit.split_hash,
        audit.seed,
    ):
        raise ValueError("Report identity mismatch")
    if trusted_reference is not None and (
        audit.schema_version < 3
        or audit.status != "completed"
        or audit.provenance.predictor_identity != "learner_and_predictions_matched"
        or audit.provenance.reference != trusted_reference
    ):
        raise ValueError("No matching trusted training reference")
    if audit.schema_version >= 3:
        verify_rendering(folder, manifest, audit, ev)
        return {
            "files_verified": len(manifest),
            "evaluation_verified": True,
            "reports_reproduced": True,
            "trusted_reference_checked": trusted_reference is not None,
        }
    if "report-context.json" in manifest:
        raise ValueError("Unexpected report context on legacy audit")
    reports = ["audit.md", "audit.html"]
    if (folder / "audit-print.html").exists():
        reports.append("audit-print.html")
    for name in reports:
        body = (folder / name).read_text(encoding="utf-8")
        if str(audit.attempt_id) not in body:
            raise ValueError("Report missing attempt identity")
        for entry in [ev.result.baseline, *ev.result.leaderboard]:
            for metric in entry.metrics.values():
                if metric.value is not None and str(metric.value) not in body:
                    raise ValueError("Report metric missing")
    return {
        "files_verified": len(manifest),
        "evaluation_verified": True,
        "reports_reproduced": False,
        "trusted_reference_checked": False,
    }


def verify_rendering(folder, manifest, audit, ev):
    if not {"audit-print.html", "report-context.json"} <= manifest.keys():
        raise ValueError("Missing printable report or report context")
    context = ReportContext.model_validate_json(
        (folder / "report-context.json").read_bytes()
    )
    if context.scores != score_rows(ev.result):
        raise ValueError("Model scores differ from the original evaluation")
    if audit.schema_version >= 6:
        if context.renderer_version != (
            3 if audit.schema_version >= 12 else 2
        ) or context.decision != assess(audit, ev.result, context.route):
            raise ValueError("Decision guidance differs from the audit evidence")
    elif context.renderer_version != 1 or context.decision is not None:
        raise ValueError("Unexpected guidance on legacy report")
    if (
        context.summary is not None
        and preprocessing_fingerprint(context.summary)
        != audit.provenance.preprocessing_sha256
    ):
        raise ValueError("Preprocessing summary differs from audit")
    if audit.status == "completed" and context.summary is None:
        raise ValueError("Missing preprocessing summary")
    if {f"plots/{image}" for image in context.images} != {
        name for name in manifest if name.startswith("plots/")
    }:
        raise ValueError("Chart inventory differs from report context")
    if context.importance_csv != ("feature_importance.csv" in manifest):
        raise ValueError("Importance CSV inventory differs from report context")
    if context.importance_csv:
        with (folder / "feature_importance.csv").open(
            encoding="utf-8", newline=""
        ) as stream:
            saved = list(csv.reader(stream))
        column = (
            audit.sampling.importance_column
            if audit.sampling
            else "mean_absolute_contribution"
        )
        expected = [["output", "feature", column]]
        for out in audit.outputs:
            for feature, value in sorted(
                out.importance.items(), key=lambda pair: -pair[1]
            ):
                expected.append(
                    [
                        csv_label(out.label, audit.schema_version),
                        csv_label(feature, audit.schema_version),
                        str(value),
                    ]
                )
        if saved != expected:
            raise ValueError("Importance CSV differs from explanation")
    for name, expected_text in render_reports(audit, ev, context).items():
        actual = (folder / name).read_text(encoding="utf-8")
        if actual != expected_text.replace("\r\n", "\n").replace("\r", "\n"):
            raise ValueError(f"Report content differs from the evidence: {name}")
