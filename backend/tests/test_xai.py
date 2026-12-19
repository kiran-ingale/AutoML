import hashlib
import json
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest

from backend.app.pipeline.evaluation import evaluate_models
from backend.app.pipeline.preprocessing import prepare_dataset
from backend.app.pipeline.xai.contracts import Audit, Options
from backend.app.pipeline.xai.runner import run_audit
from backend.app.schemas.evaluation import EvaluationArtifact


def dataset(classes):
    rng = np.random.default_rng(19)
    df = pd.DataFrame(rng.normal(size=(240, 3)), columns=["a", "b", "c"])
    df["group"] = np.arange(len(df)) % 2
    df["target"] = (
        pd.qcut(df.a + df.b, classes, labels=False) if classes else df.a + df.b
    )
    return prepare_dataset(
        df,
        target_column="target",
        task_type="classification" if classes else "regression",
    )


def save(tmp, p, model, engine):
    X = p.X_validation_raw
    name = model.model_best if engine == "autogluon.tabular" else type(model).__name__
    classification = p.summary.task_type == "classification"
    r = evaluate_models(
        p,
        selected_model=name,
        primary_metric="accuracy" if classification else "root_mean_squared_error",
        predictions={name: np.asarray(model.predict(X)).reshape(-1)},
        probability_classes=getattr(model, "classes_", None),
        probabilities={name: model.predict_proba(X)} if classification else None,
    )
    ev = EvaluationArtifact(run_id=uuid4(), attempt_id=uuid4(), engine=engine, result=r)
    file = tmp / "evaluation.json"
    file.write_text(ev.model_dump_json(), encoding="utf-8")
    return file


def read(folder):
    for file, digest in json.loads((folder / "manifest.json").read_text()).items():
        assert hashlib.sha256((folder / file).read_bytes()).hexdigest() == digest
    return Audit.model_validate_json((folder / "explanation.json").read_bytes())


@pytest.mark.parametrize("classes", [0, 2, 3])
@pytest.mark.parametrize("engine", ["xgboost", "lightgbm", "catboost"])
def test_real(tmp_path, engine, classes):
    if engine == "xgboost":
        from xgboost import XGBClassifier, XGBRegressor

        model = (XGBClassifier if classes else XGBRegressor)(n_estimators=6, n_jobs=1)
    elif engine == "catboost":
        from catboost import CatBoostClassifier, CatBoostRegressor

        model = (CatBoostClassifier if classes else CatBoostRegressor)(
            iterations=6, allow_writing_files=False, verbose=False, thread_count=1
        )
    else:
        from lightgbm import LGBMClassifier, LGBMRegressor

        model = (LGBMClassifier if classes else LGBMRegressor)(
            n_estimators=6, verbosity=-1, n_jobs=1
        )
    p = dataset(classes)
    model.fit(p.X_train_raw, p.y_train)
    file = save(tmp_path, p, model, engine)
    opts = Options(
        protected=["group"], segments=["group"], minimum_group=5, sample=15, local=2
    )
    folder = run_audit(file, p, model=model, options=opts, profile={"name": "<script>"})
    a = read(folder)
    assert a.status == "completed", a
    assert len(a.outputs) == (3 if classes == 3 else 1)
    assert {"segment", "fairness"} <= {f.kind for f in a.findings}
    assert not set(a.training_reference_indices).intersection(a.explained_indices)
    assert "<script>" not in (folder / "audit.html").read_text()
    for out in a.outputs:
        assert len(out.examples) == 2
        assert out.max_residual < 1e-4
        for row in out.examples:
            assert row.output == pytest.approx(
                row.baseline + sum(row.contributions.values()), abs=1e-4
            )


def test_fallbacks(tmp_path, monkeypatch):
    from xgboost import XGBRegressor

    p = dataset(0)
    m = XGBRegressor(n_estimators=4, n_jobs=1).fit(p.X_train_raw, p.y_train)
    file = save(tmp_path, p, m, "xgboost")
    original = file.read_bytes()
    assert read(run_audit(file, p)).status == "unavailable"
    assert (
        read(
            run_audit(file, p, model=m, options=Options(feature_map={"bad": "a"}))
        ).status
        == "unsupported"
    )

    def missing(*args):
        raise ModuleNotFoundError()

    monkeypatch.setattr("backend.app.pipeline.xai.runner.explain", missing)
    assert read(run_audit(file, p, model=m)).status == "unavailable"
    assert file.read_bytes() == original
    ev = EvaluationArtifact.model_validate_json(original)
    for engine in ["tabpfn", "tabicl"]:
        ev.engine = engine
        file.write_text(ev.model_dump_json())
        folder = run_audit(file, p)
        a = read(folder)
        assert a.status == "unavailable" and a.method == "MATLAB" and not a.outputs
        assert "root_mean_squared_error" in (folder / "audit.md").read_text()
    ev.result.split.row_indices_sha256 = "0" * 64
    file.write_text(ev.model_dump_json())
    assert read(run_audit(file, p)).status == "failed"


@pytest.mark.parametrize("family", ["GBM", "CAT", "XGB"])
def test_autogluon(tmp_path, family):
    from autogluon.tabular import TabularPredictor

    p = dataset(2)
    model = TabularPredictor(
        label="target", path=str(tmp_path / "model"), verbosity=0
    ).fit(
        p.X_train_raw.assign(target=p.y_train),
        hyperparameters={
            family: {"num_boost_round": 10}
            if family == "GBM"
            else {"iterations": 10}
            if family == "CAT"
            else {"n_estimators": 10}
        },
        fit_weighted_ensemble=False,
        num_cpus=1,
        num_gpus=0,
    )
    file = save(tmp_path, p, model, "autogluon.tabular")
    a = read(run_audit(file, p, model=model))
    if family == "XGB":
        assert a.status == "unsupported"
        assert a.reason == "Internal model feature order unavailable"
        assert not a.outputs
    else:
        assert a.status == "completed", a


@pytest.mark.parametrize(
    "attrs", [{"models": ["fold1", "fold2"]}, {"base_model_names": ["tree", "other"]}]
)
def test_ensemble_rejection(attrs):
    from types import SimpleNamespace

    from backend.app.pipeline.xai.trees import Unsupported, resolve

    predictor = SimpleNamespace(
        model_best="winner",
        _trainer=SimpleNamespace(load_model=lambda name: SimpleNamespace(**attrs)),
    )
    with pytest.raises(Unsupported, match="ensemble"):
        resolve(predictor, None, "autogluon.tabular", "winner")


def test_grouping_and_report(tmp_path):
    from xgboost import XGBRegressor

    p = dataset(0)
    model = XGBRegressor(n_estimators=6, n_jobs=1).fit(p.X_train_raw, p.y_train)
    file = save(tmp_path, p, model, "xgboost")
    original = read(run_audit(file, p, model=model))
    opts = Options(feature_map={"a": "a", "b": "a", "c": "c", "group": "group"})
    folder = run_audit(file, p, model=model, options=opts)
    grouped = read(folder)
    assert grouped.explained_indices == original.explained_indices
    assert grouped.evaluation_sha256 == hashlib.sha256(file.read_bytes()).hexdigest()
    for before, after in zip(
        original.outputs[0].examples, grouped.outputs[0].examples, strict=True
    ):
        assert after.contributions["a"] == pytest.approx(
            before.contributions["a"] + before.contributions["b"], abs=1e-6
        )
    ev = EvaluationArtifact.model_validate_json(file.read_bytes())
    for name in ["audit.md", "audit.html"]:
        body = (folder / name).read_text(encoding="utf-8")
        assert str(ev.attempt_id) in body
        assert (
            str(ev.result.leaderboard[0].metrics["root_mean_squared_error"].value)
            in body
        )


@pytest.mark.parametrize("kind", ["reordered", "different_model", "different_data"])
def test_inconsistent_model_or_data(tmp_path, kind):
    from xgboost import XGBRegressor

    p = dataset(0)
    model = XGBRegressor(n_estimators=4, n_jobs=1).fit(p.X_train_raw, p.y_train)
    source = save(tmp_path, p, model, "xgboost")
    original = source.read_bytes()
    if kind == "reordered":
        from dataclasses import replace

        p = replace(
            p, X_validation_raw=p.X_validation_raw[p.X_validation_raw.columns[::-1]]
        )
    elif kind == "different_model":
        model = XGBRegressor(n_estimators=1, n_jobs=1).fit(p.X_train_raw, p.y_train)
    else:
        p.X_validation_raw.iloc[:, 0] = p.X_validation_raw.iloc[:, 0] + 1000
    result = read(run_audit(source, p, model=model))
    assert result.status in {"failed", "unsupported"}
    assert not result.outputs
    assert source.read_bytes() == original
