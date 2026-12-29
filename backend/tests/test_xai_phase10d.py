from types import SimpleNamespace

import pytest
from xgboost import XGBRegressor

from backend.app.pipeline.xai.contracts import Options
from backend.app.pipeline.xai.journey import journey
from backend.app.pipeline.xai.runner import run_audit
from backend.app.pipeline.xai.verification import verify_bundle
from backend.app.schemas.evaluation import EvaluationArtifact
from backend.tests.test_xai import dataset, read, save


@pytest.mark.parametrize("level", ["summary", "standard", "detailed"])
def test_journey(tmp_path, level):
    p = dataset(0)
    model = XGBRegressor(n_estimators=3, n_jobs=1).fit(p.X_train_raw, p.y_train)
    path = save(tmp_path, p, model, "xgboost")
    folder = run_audit(
        path,
        p,
        model=model,
        options=Options(report_level=level),
        route={"reason": "<script>bad()</script>"},
    )
    audit = read(folder)
    assert audit.status == "completed"
    assert verify_bundle(folder)["reports_reproduced"]
    for name in ["audit.md", "audit.html", "audit-print.html"]:
        text = (folder / name).read_text(encoding="utf8")
        assert ("How your data became a prediction" in text) == (level != "summary")
        if name.endswith("html"):
            assert "<script>bad()" not in text
        if level != "summary":
            assert (
                "240 original rows" in text and "192 rows for training and 48" in text
            )
    r = EvaluationArtifact.model_validate_json(path.read_bytes()).result
    stages = dict(
        journey(
            audit.model_copy(
                update={"status": "failed", "reason": "Missing dependency"}
            ),
            r,
            SimpleNamespace(
                summary={"original_rows": 241, "rows_without_target": 0}, route=None
            ),
        )
    )
    assert "Check the counts" in stages and "unavailable" in stages["Choose a route"]
    assert "unknown" in stages["Prepare inputs"]
    assert "Missing dependency" in stages["Explain predictions"]
