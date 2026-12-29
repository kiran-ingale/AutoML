import pytest
from pydantic import ValidationError
from xgboost import XGBClassifier

from backend.app.pipeline.xai.audience import GLOSSARY, guide
from backend.app.pipeline.xai.contracts import Options
from backend.app.pipeline.xai.runner import run_audit
from backend.app.pipeline.xai.verification import verify_bundle
from backend.app.schemas.evaluation import EvaluationArtifact
from backend.tests.test_xai import dataset, read, save


@pytest.mark.parametrize(
    ("audience", "expected"),
    [
        ("beginner", "per 100 test cases"),
        ("business", "false alarm"),
        ("technical", "Check additivity"),
    ],
)
@pytest.mark.parametrize("level", ["summary", "standard", "detailed"])
def test_reader(tmp_path, audience, expected, level):
    p = dataset(2)
    model = XGBClassifier(n_estimators=3, n_jobs=1).fit(p.X_train_raw, p.y_train)
    path = save(tmp_path, p, model, "xgboost")
    folder = run_audit(
        path,
        p,
        model=model,
        options=Options(report_level=level, audience=audience),
        profile={
            "feature_descriptions": {
                "a": "<script>bad()</script>",
                "unknown": "never-display",
            }
        },
    )
    audit = read(folder)
    assert audit.status == "completed"
    assert verify_bundle(folder)["reports_reproduced"]
    for name in ["audit.md", "audit.html", "audit-print.html"]:
        text = (folder / name).read_text(encoding="utf8")
        assert ("How the main score is calculated" in text) == (level != "summary")
        if name == "audit-print.html" and level == "standard":
            assert '<div class="formula"><strong>How the main score' in text
            assert "<details" not in text
        if name == "audit-print.html" and level == "detailed":
            assert "<details open><summary>How the main score" in text
        assert expected in text and ("Supplied definition of a" in text) == (
            level != "summary"
        )
        if name.endswith("html"):
            assert "<script>bad()" not in text
    r = EvaluationArtifact.model_validate_json(path.read_bytes()).result
    next(e for e in r.leaderboard if e.selected).metrics["accuracy"].value = None
    message = " ".join(guide(audit, r, None, False))
    assert "score is unavailable" in message and "per 100" not in message
    assert "definition of unknown" not in message


def test_supported_terms():
    with pytest.raises(ValidationError):
        Options(audience="invalid")
    assert set(GLOSSARY) == {
        "accuracy",
        "recall",
        "precision",
        "f1",
        "roc_auc",
        "log_loss",
        "mean_absolute_error",
        "root_mean_squared_error",
        "r2",
    }
