import pandas as pd
import pytest
from pydantic import ValidationError
from xgboost import XGBClassifier, XGBRegressor

from backend.app.pipeline.xai.contracts import Options
from backend.app.pipeline.xai.runner import capture_reference, run_audit
from backend.app.pipeline.xai.scenarios import Search, candidates, simulate
from backend.tests.test_xai import dataset, read, save


def test_rules():
    train = pd.DataFrame({"age": [1, 4], "city": ["a", "b"]})
    row = train.iloc[[0]]
    with pytest.raises(ValidationError):
        Search(case=0, choices={"age": [3]}, immutable=["age"], target_class="yes")
    with pytest.raises(ValidationError):
        Search(
            case=0, choices={"age": list(range(257))}, immutable=[], target_class="yes"
        )
    for changes in [{"age": [5]}, {"age": [2.5]}, {"city": ["c"]}]:
        with pytest.raises(ValueError):
            candidates(
                train,
                row,
                Search(case=0, choices=changes, immutable=[], target_class="yes"),
                lambda r: True,
            )
    options, skips = candidates(
        train,
        row,
        Search(
            case=0,
            choices={"age": [2, 2, 3], "city": ["b"]},
            immutable=[],
            target_class="yes",
        ),
        lambda r: r["age"] != 2,
    )
    assert (len(options), skips) == (3, 2)
    assert row.equals(train.iloc[[0]])


@pytest.mark.parametrize("classes", [0, 2])
def test_real_scenario(tmp_path, classes):
    p = dataset(classes)
    m = (XGBClassifier if classes else XGBRegressor)(n_estimators=10, n_jobs=1).fit(
        p.X_train_raw, p.y_train
    )
    path = save(tmp_path, p, m, "xgboost")
    artifact = tmp_path / "model.ubj"
    m.save_model(artifact)
    ref = capture_reference(path, p, model=m, model_artifact=artifact)
    folder = run_audit(
        path,
        p,
        model=m,
        model_artifact=artifact,
        source_reference=ref,
        options=Options(
            individual_examples="include",
            protected=["group"],
            verification_mode="verified",
        ),
    )
    audit = read(folder)
    row = p.X_validation_raw.loc[[audit.outputs[0].examples[0].row_index]]
    target = (
        {"target_class": 1 - int(m.predict(row)[0])}
        if classes
        else {"target_min": float(m.predict(row)[0]) + 0.001}
    )
    req = Search(
        case=0,
        choices={"a": [-1.0, 1.0], "b": [-1.0, 1.0]},
        immutable=["group"],
        **target,
    )
    kwargs = {
        "model": m,
        "model_artifact": artifact,
        "trusted_reference": ref,
        "feasible": lambda r: True,
    }
    result = simulate(folder, p, request=req, **kwargs)
    assert "Original prediction" in result.explain()
    assert result.request == req
    rejected = simulate(
        folder, p, request=req, **{**kwargs, "feasible": lambda r: False}
    )
    assert rejected.status == "no_match" and rejected.rejected == 8
    assert "No tested alternative" in rejected.explain()
    original = (
        {"target_class": result.original}
        if classes
        else {"target_min": result.original}
    )
    again = simulate(
        folder,
        p,
        request=Search(
            case=0, choices=req.choices, immutable=req.immutable, **original
        ),
        **kwargs,
    )
    assert again.status == "already_met" and again.closest is None
    assert "already meets" in again.explain()
    assert len(result.tested) == 8
    for item in result.tested:
        assert item.prediction == pytest.approx(
            m.predict(row.assign(**item.changes))[0]
        )
    matches = [len(x.changes) for x in result.tested if x.target_met]
    if matches:
        assert len(result.closest.changes) == min(matches)
    else:
        assert result.status == "no_match"
    with pytest.raises(ValueError):
        simulate(
            folder,
            p,
            request=Search(case=0, choices={"group": [1]}, immutable=[], **target),
            **kwargs,
        )
