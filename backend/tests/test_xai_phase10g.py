from xgboost import XGBRegressor

from backend.app.pipeline.xai.runner import run_audit
from backend.app.pipeline.xai.selection import explain_route, tradeoffs
from backend.app.pipeline.xai.verification import verify_bundle
from backend.app.schemas.evaluation import EvaluationArtifact
from backend.tests.test_xai import dataset, save


def test_supplied_evidence(tmp_path):
    p = dataset(0)
    m = XGBRegressor(n_estimators=4, n_jobs=1).fit(p.X_train_raw, p.y_train)
    path = save(tmp_path, p, m, "xgboost")
    route = {
        "priority": "speed",
        "performance_evidence_used": False,
        "engine": "different",
        "training_rows": 10,
        "feature_count": 4,
        "exclusions": ["missing checkpoint"],
        "override": "gbdt",
        "training_seconds": {"XGBRegressor": 4.5},
    }
    folder = run_audit(path, p, model=m, route=route)
    assert verify_bundle(folder)["reports_reproduced"]
    for name in ["audit.md", "audit.html", "audit-print.html"]:
        text = (folder / name).read_text(encoding="utf8")
        assert "did not use measured performance" in text
        assert "engines differ" in text and "routing row count differs" in text
        assert "No other trained candidate" in text and "4.5 seconds" in text
        assert "insufficient timing" in text
    r = EvaluationArtifact.model_validate_json(path.read_bytes()).result
    assert "unknown" in next(explain_route(r, None, "xgboost"))
    for label, delta in [("far", 1.0), ("near", 0.01)]:
        e = r.leaderboard[0].model_copy(
            deep=True, update={"selected": False, "model": label}
        )
        e.metrics[r.primary_metric].value += delta
        r.leaderboard.append(e)
    assert "near" in next(tradeoffs(r, route))
    r.leaderboard[-1].metrics[r.primary_metric].value = None
    assert "far" in next(tradeoffs(r, route))
    route["training_seconds"] = {"far": -1, "near": True}
    assert not any("Supplied training time" in s for s in tradeoffs(r, route))
