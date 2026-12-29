import numpy as np
import pytest
from xgboost import XGBClassifier, XGBRegressor

from backend.app.pipeline.xai.contracts import Options
from backend.app.pipeline.xai.error_charts import collect, plot
from backend.app.pipeline.xai.runner import run_audit
from backend.app.pipeline.xai.verification import verify_bundle
from backend.app.schemas.evaluation import EvaluationArtifact
from backend.tests.test_xai import dataset, read, save


@pytest.mark.parametrize("classes", [0, 2, 3])
def test_chart(tmp_path, classes):
    p = dataset(classes)
    m = (XGBClassifier if classes else XGBRegressor)(n_estimators=8, n_jobs=1).fit(
        p.X_train_raw, p.y_train
    )
    path = save(tmp_path, p, m, "xgboost")
    r = EvaluationArtifact.model_validate_json(path.read_bytes()).result
    dest = run_audit(
        path,
        p,
        model=m,
        options=Options(error_charts=True, individual_examples="exclude"),
    )
    a = read(dest)
    assert a.status == "completed"
    chart = a.error_chart
    chart.validate_against(r)
    assert verify_bundle(dest)["reports_reproduced"]
    assert "Where predictions and outcomes differ" in (
        dest / "audit-print.html"
    ).read_text(encoding="utf8")
    pred = m.predict(p.X_validation_raw)
    truth = p.y_validation.to_numpy()
    if classes:
        assert "Test confusion matrix" in (dest / "audit.html").read_text(
            encoding="utf8"
        )
        from sklearn.metrics import confusion_matrix

        np.testing.assert_array_equal(
            chart.matrix, confusion_matrix(truth, pred, labels=r.class_labels)
        )
        assert sum(b.n * b.estimate for b in chart.bins) == pytest.approx(
            m.predict_proba(p.X_validation_raw).max(axis=1).sum()
        )
        chart.matrix[0][0] += 1
        with pytest.raises(ValueError):
            chart.validate_against(r)
        with pytest.raises(ValueError):
            collect(r, truth, pred, np.zeros((len(truth), classes)))
    else:
        assert sum(b.n * b.observed for b in chart.bins) == pytest.approx(truth.sum())
        assert sum(b.n * b.estimate for b in chart.bins) == pytest.approx(
            pred.sum(), abs=1e-5
        )
        for x in [np.ones(len(pred)), np.arange(len(pred)) % 2]:
            check = collect(r, x, x, None)
            check.validate_against(r)
            if x.min() == x.max():
                assert "No usable variation" in plot(check)


def test_optional_failure(tmp_path, monkeypatch):
    p = dataset(0)
    m = XGBRegressor(n_estimators=4, n_jobs=1).fit(p.X_train_raw, p.y_train)
    path = save(tmp_path, p, m, "xgboost")
    original = path.read_bytes()

    def fail(*args):
        raise RuntimeError("private input")

    monkeypatch.setattr("backend.app.pipeline.xai.error_charts.collect", fail)
    folder = run_audit(path, p, model=m, options=Options(error_charts=True))
    a = read(folder)
    assert a.status == "completed" and a.error_chart is None
    assert "private input" not in a.model_dump_json()
    assert verify_bundle(folder)["reports_reproduced"] and path.read_bytes() == original
