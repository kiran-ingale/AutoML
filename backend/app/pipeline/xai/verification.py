import hashlib
import json
import re
from html.parser import HTMLParser
from pathlib import Path


class ImageReferences(HTMLParser):
    def __init__(self):
        super().__init__()
        self.paths = []

    def handle_starttag(self, tag, attrs):
        if tag == "img":
            self.paths.append(dict(attrs).get("src", ""))


def verify_bundle(folder):
    """Verify persisted files and report values without loading any model."""
    from backend.app.schemas.evaluation import EvaluationArtifact

    from .contracts import Audit

    folder = Path(folder)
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
    images = ImageReferences()
    images.feed((folder / "audit.html").read_text(encoding="utf-8"))
    markdown = (folder / "audit.md").read_text(encoding="utf-8")
    references = images.paths + re.findall(r"!\[[^\]]*\]\(([^)]+)\)", markdown)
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
    if (ev.run_id, ev.attempt_id, ev.result.selected_model) != (
        audit.run_id,
        audit.attempt_id,
        audit.model,
    ):
        raise ValueError("Report identity mismatch")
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
    return {"files_verified": len(manifest), "evaluation_verified": True}
