"""Reader preferences and consistent explanations across HTML and print."""

import json

import pytest
from xgboost import XGBRegressor

from backend.app.pipeline.xai.contracts import Finding, Options
from backend.app.pipeline.xai.report import persist
from backend.app.pipeline.xai.report_language import warnings
from backend.app.pipeline.xai.runner import run_audit
from backend.app.pipeline.xai.verification import verify_bundle
from backend.app.schemas.evaluation import EvaluationArtifact
from backend.tests.test_xai import dataset, read, save


@pytest.fixture
def fitted(tmp_path):
    prepared = dataset(0)
    model = XGBRegressor(n_estimators=4, n_jobs=1).fit(
        prepared.X_train_raw, prepared.y_train
    )
    path = save(tmp_path, prepared, model, "xgboost")
    return prepared, model, path


@pytest.mark.parametrize("preference", ["ask", "include", "exclude"])
def test_example_preference_applies_to_screen_print_and_markdown(fitted, preference):
    p, m, path = fitted
    folder = run_audit(
        path,
        p,
        model=m,
        plots=True,
        options=Options(individual_examples=preference, local=3),
    )
    audit = read(folder)
    assert len(audit.outputs[0].examples) == (0 if preference == "exclude" else 3)
    for kind in ["beeswarm", "dependence"]:
        assert bool(list((folder / "plots").glob(f"{kind}_*.png"))) == (
            preference == "include"
        )
    for name in ["audit.html", "audit-print.html", "audit.md"]:
        body = (folder / name).read_text(encoding="utf-8")
        assert "Your results in simple English" in body
        assert ("Example from row" in body) == (preference == "include")
        assert ("waterfall_" in body) == (preference == "include")
        assert ("Preference not supplied" in body) == (preference == "ask")
    plots = list((folder / "plots").glob("waterfall_*.png"))
    assert bool(plots) == (preference == "include")
    verify_bundle(folder)


def test_red_warning_actions_print_styles_and_escaping(fitted):
    p, m, path = fitted
    folder = run_audit(
        path, p, model=m, profile={"purpose": "<script>alert('x')</script>"}
    )
    for name in ["audit.html", "audit-print.html"]:
        body = (folder / name).read_text(encoding="utf-8")
        assert 'class="warning-title"' in body
        assert "color:#b00020" in body
        assert "Suggested actions" in body
        assert "@media print" in body
        assert "<script>" not in body
        assert "&lt;script&gt;" in body
    assert "<details open>" in (folder / "audit-print.html").read_text()
    assert 'href="audit-print.html"' in (folder / "audit.html").read_text()
    assert (
        "suitability for your use has not been established"
        in (folder / "audit.html").read_text().lower()
    )


def test_warnings_are_based_on_flags_not_all_group_results(fitted):
    p, m, path = fitted
    folder = run_audit(path, p, model=m)
    audit = read(folder)
    ev = EvaluationArtifact.model_validate_json(path.read_bytes())
    audit.findings = [
        Finding(
            kind="segment",
            detail="group A",
            rows=30,
            measures={"gap": 0.05, "threshold": 0.1},
        ),
        Finding(
            kind="fairness",
            detail="group B",
            rows=30,
            measures={"gap": -0.2, "threshold": 0.1},
        ),
        Finding(kind="leakage", detail="Potential target match", rows=100),
    ]
    flags = warnings(audit, ev.result)
    assert sum(title == "Performance differs for a group" for title, _, _ in flags) == 1
    assert any("not proof" in explanation for _, explanation, _ in flags)
    assert all(actions for _, _, actions in flags)
    report = persist(path.parent, audit, ev, None, None, None)
    for name in ["audit.html", "audit-print.html"]:
        text = (report / name).read_text()
        assert "group B" in text and "Suggested actions" in text


def test_print_report_metrics_and_identity_match_source(fitted):
    p, m, path = fitted
    folder = run_audit(path, p, model=m)
    report = (folder / "audit-print.html").read_text()
    ev = json.loads(path.read_text())
    assert ev["attempt_id"] in report
    for entry in [ev["result"]["baseline"], *ev["result"]["leaderboard"]]:
        for metric in entry["metrics"].values():
            if metric["value"] is not None:
                assert str(metric["value"]) in report
    manifest = json.loads((folder / "manifest.json").read_text())
    assert "audit-print.html" in manifest
    verify_bundle(folder)
