import json

import pytest
from xgboost import XGBClassifier, XGBRegressor

from backend.app.pipeline.xai.contracts import Options
from backend.app.pipeline.xai.decision_support import assess, compare
from backend.app.pipeline.xai.runner import run_audit
from backend.app.pipeline.xai.verification import verify_bundle
from backend.app.schemas.evaluation import EvaluationArtifact, Metric
from backend.tests.test_xai import dataset, read, save
from backend.tests.test_xai_artifact_integrity import refresh


@pytest.fixture(scope="module", params=[0, 2, 3])
def case(request, tmp_path_factory):
    classes = request.param
    p = dataset(classes)
    m = (XGBClassifier if classes else XGBRegressor)(n_jobs=1, n_estimators=8).fit(
        p.X_train_raw, p.y_train
    )
    path = save(tmp_path_factory.mktemp("review"), p, m, "xgboost")
    return path, p, m, classes


@pytest.mark.parametrize("level", ["summary", "standard", "detailed"])
@pytest.mark.parametrize("preference", ["include", "exclude", "ask"])
def test_levels_and_predictor_outputs(case, level, preference):
    path, p, m, classes = case
    original = path.read_bytes()
    opts = Options(
        report_level=level, individual_examples=preference, report_examples=1
    )
    folder = run_audit(
        path,
        p,
        model=m,
        options=opts,
        route={
            "path": "gbdt",
            "rationale": "Training owner <reason>",
            "exclusions": ["Excluded by user"],
        },
    )
    a = read(folder)
    assert a.status == "completed", a.reason
    assert verify_bundle(folder)["reports_reproduced"]
    assert path.read_bytes() == original
    frame = p.X_validation_raw.loc[a.explained_indices[:1]]
    prediction = m.predict(frame)[0]
    if classes:
        prob = m.predict_proba(frame)[0, list(m.classes_).index(prediction)]
        expected = f"probability of {float(prob):.2%}"
        if preference == "exclude":
            assert not a.predicted_labels
        else:
            assert a.predicted_labels[0] == str(prediction)
    else:
        expected = f"was {prediction:.5g} target units"
    for name in ["audit.md", "audit.html", "audit-print.html"]:
        text = (folder / name).read_text(encoding="utf-8")
        assert "Requires additional validation" in text
        assert ("Example from row" in text) == (preference == "include")
        assert (expected in text) == (preference == "include")
        assert ("Route exclusion" in text) == (level != "summary")
        assert ("Final test evaluation" in text) == (level == "detailed")
        assert "Baseline " in text
        if name.endswith("html"):
            assert "&lt;reason&gt;" in text and "<reason>" not in text
            assert ("<details open>" in text) == (
                name == "audit-print.html" and level == "detailed"
            )


@pytest.mark.parametrize(
    "direction,a,b,unit,word",
    [
        ("higher", 0.85, 0.75, "fraction", "10 percentage points better"),
        ("lower", 5, 2, "target_units", "3 target units worse"),
        ("lower", 0.25, 0.35, "nats", "0.1 nats better"),
        ("higher", 0.6, 0.6, "dimensionless", "equal"),
        ("higher", None, 0.1, "fraction", "cannot be compared"),
    ],
)
def test_metric_direction(direction, a, b, unit, word):
    metric = Metric(direction=direction, value=a, unit=unit)
    assert word in compare("score", metric, metric.model_copy(update={"value": b}))[1]
    assert (
        compare(
            "score",
            metric,
            metric.model_copy(
                update={"direction": "higher" if direction == "lower" else "lower"}
            ),
        )[0]
        is None
    )


def test_no_model_and_edited_assessment(case):
    path, p, _, _ = case
    folder = run_audit(path, p, options=Options(report_level="summary"))
    text = (folder / "audit.md").read_text(encoding="utf-8")
    assert "Insufficient evidence" in text and "No fitted predictor" in text
    assert "Selection reason unavailable" in text
    file = folder / "report-context.json"
    context = json.loads(file.read_bytes())
    context["decision"]["assessment"] = "Suitable for further experimentation"
    file.write_text(json.dumps(context))
    refresh(folder, file)
    with pytest.raises(ValueError, match="Decision guidance"):
        verify_bundle(folder)


def test_critical_precedence_and_candidate(case):
    path, p, m, _ = case
    a = read(run_audit(path, p, model=m))
    result = EvaluationArtifact.model_validate_json(path.read_bytes()).result
    entry = result.leaderboard[0].model_copy(deep=True)
    entry.selected = False
    entry.model = "challenger"
    score = entry.metrics[result.primary_metric]
    score.value = 0 if score.direction == "lower" else 1
    result.leaderboard.append(entry)
    a.provenance.source_status = "mismatch"
    report = assess(a, result, None)
    assert report.assessment == "Investigate high-risk findings"
    assert report.notices[0].severity == "Critical"
    assert any("Candidate challenger" in line for line in report.comparison)
    assert all(n.actions for n in report.notices)
