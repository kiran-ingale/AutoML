import pytest
from pydantic import ValidationError
from xgboost import XGBClassifier, XGBRegressor

from backend.app.pipeline.xai.contracts import Audit, Options
from backend.app.pipeline.xai.runner import run_audit
from backend.app.pipeline.xai.verification import verify_bundle
from backend.tests.test_xai import dataset, read, save


@pytest.mark.parametrize("classes", [0, 2, 3])
@pytest.mark.parametrize("consent", [False, True])
def test_local(tmp_path, classes, consent):
    p = dataset(classes)
    m = (XGBClassifier if classes else XGBRegressor)(n_estimators=5, n_jobs=1).fit(
        p.X_train_raw, p.y_train
    )
    path = save(tmp_path, p, m, "xgboost")
    dest = run_audit(
        path,
        p,
        model=m,
        options=Options(
            individual_examples="include",
            include_outcomes=consent,
            local=8,
            report_examples=3,
            sampling="error",
        ),
    )
    audit = read(dest)
    assert audit.status == "completed"
    assert verify_bundle(dest)["reports_reproduced"]
    expected = p.y_validation.loc[
        [r.row_index for r in audit.outputs[0].examples[:3]]
    ].tolist()
    if classes:
        expected = list(map(str, expected))
    assert audit.local_outcomes == (expected if consent else [])
    for f in ["audit.html", "audit-print.html", "audit.md"]:
        text = (dest / f).read_text(encoding="utf8")
        assert "Compare cases 1 and 2" in text
        if classes:
            assert ("recorded answer was" in text) == consent
        else:
            assert ("Recorded value" in text) == consent
    data = audit.model_dump()
    data["local_outcomes"] = [0.0]
    with pytest.raises(ValidationError):
        Audit.model_validate(data)


def test_consent():
    for preference in ["ask", "exclude"]:
        with pytest.raises(ValidationError):
            Options(individual_examples=preference, include_outcomes=True)


def test_legacy_render_omits_future_fields(tmp_path):
    from backend.app.pipeline.xai.report import render_reports
    from backend.app.pipeline.xai.report_contracts import ReportContext
    from backend.app.schemas.evaluation import EvaluationArtifact

    p = dataset(0)
    m = XGBRegressor(n_estimators=4, n_jobs=1).fit(p.X_train_raw, p.y_train)
    path = save(tmp_path, p, m, "xgboost")
    folder = run_audit(path, p, model=m)
    ctx = ReportContext.model_validate_json(
        (folder / "report-context.json").read_bytes()
    )
    result = EvaluationArtifact.model_validate_json(path.read_bytes())
    audit = read(folder)
    for version in range(13, 21):
        body = render_reports(
            audit.model_copy(update={"schema_version": version}), result, ctx
        )["audit.md"]
        for name, since in [
            ("audience", 17),
            ("contribution_explorer", 18),
            ("error_charts", 19),
            ("include_outcomes", 21),
        ]:
            assert (f'"{name}"' in body) == (version >= since)
        assert '"local_outcomes"' not in body
