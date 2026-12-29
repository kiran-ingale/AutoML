import pytest
from xgboost import XGBRegressor

from backend.app.pipeline.xai.contracts import Options
from backend.app.pipeline.xai.runner import run_audit
from backend.app.pipeline.xai.verification import verify_bundle
from backend.tests.test_xai import dataset, save


@pytest.mark.parametrize(
    ("choice", "level", "limit", "enabled"),
    [
        ("ask", "standard", 4, True),
        ("exclude", "detailed", 4, True),
        ("include", "summary", 3, True),
        ("include", "standard", 2, True),
        ("include", "detailed", 3, True),
        ("include", "standard", 4, True),
        ("include", "standard", 4, False),
    ],
)
def test_scope(tmp_path, choice, level, limit, enabled):
    p = dataset(0)
    m = XGBRegressor(n_estimators=5, n_jobs=1).fit(p.X_train_raw, p.y_train)
    path = save(tmp_path, p, m, "xgboost")
    folder = run_audit(
        path,
        p,
        model=m,
        options=Options(
            contribution_explorer=enabled,
            individual_examples=choice,
            report_level=level,
            report_examples=limit,
        ),
    )
    assert verify_bundle(folder)["reports_reproduced"]
    html, printed = [
        (folder / f).read_text(encoding="utf-8")
        for f in ["audit.html", "audit-print.html"]
    ]
    eligible = enabled and level != "summary"
    local = eligible and choice == "include" and limit >= 3
    assert ("<h2>Contribution explorer</h2>" in html) == eligible
    assert ("<script>" in html) == local
    assert ("First two inputs" in printed) == local
    assert ("Both axes cross at zero" in printed) == local
    assert "<script>" not in printed
    assert "innerHTML" not in html
    if local:
        assert html.count('<tr><th scope="row">') == 4 + limit
