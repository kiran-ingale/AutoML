import pandas as pd
from xgboost import XGBRegressor

from backend.app.pipeline.xai.contracts import Options
from backend.app.pipeline.xai.quality import inspect_column
from backend.app.pipeline.xai.runner import run_audit
from backend.app.pipeline.xai.verification import verify_bundle
from backend.tests.test_xai import dataset, read, save


def test_extreme():
    c = inspect_column(
        "value", pd.Series(range(21)), pd.Series([-11, -10, 30, 31, None])
    )
    assert c.unusual == 2 and c.test_missing == 1
    assert inspect_column("x", pd.Series([5] * 20), pd.Series([500])).unusual is None


def test_categorical():
    c = inspect_column(
        "customer_email",
        pd.Series([str(i) for i in range(20)]),
        pd.Series(["1", "private", "private", None]),
    )
    assert c.kind == "categorical" and c.unseen == 2
    assert "private" not in c.model_dump_json()
    for text in ("sensitive", "identifier", "numeric text"):
        assert any(text in note for note in c.notes)


def test_bound(tmp_path):
    p = dataset(0)
    m = XGBRegressor(n_estimators=4, n_jobs=1).fit(p.X_train_raw, p.y_train)
    path = save(tmp_path, p, m, "xgboost")
    folder = run_audit(path, p, model=m, options=Options(column_limit=2))
    a = read(folder)
    assert [c.name for c in a.columns_reviewed] == ["a", "b"]
    assert any("first 2 of 4" in n for n in a.limitations)
    assert verify_bundle(folder)["reports_reproduced"]
    assert "Input dictionary" in (folder / "audit.html").read_text(encoding="utf8")
