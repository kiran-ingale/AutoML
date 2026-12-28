"""Real AutoGluon adapters and failure paths. No network or remote datasets."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from backend.app.pipeline.xai.autogluon_adapter import (
    _components,
    _sparse_mapping,
    explain_batch,
    prepare_auto,
)
from backend.app.pipeline.xai.capabilities import Unsupported
from backend.app.pipeline.xai.contracts import Audit, EnsembleSpec, Options
from backend.app.pipeline.xai.runner import capture_reference, run_audit
from backend.app.pipeline.xai.trees import _native
from backend.app.pipeline.xai.verification import reproduce_explanations, verify_bundle
from backend.tests.test_xai import dataset, read, save


def fit(tmp, p, params, folds=0):
    from autogluon.tabular import TabularPredictor

    return TabularPredictor(
        label="target",
        problem_type=p.summary.task_type
        if p.summary.task_type == "regression"
        else "binary",
        path=str(tmp / "model"),
        verbosity=0,
    ).fit(
        p.X_train_raw.assign(target=p.y_train),
        hyperparameters=params,
        num_bag_folds=folds,
        fit_weighted_ensemble=False,
        num_cpus=1,
        num_gpus=0,
    )


def test_bag_reconstructs_every_feature_and_rejects_tampering(tmp_path):
    p = dataset(0)
    model = fit(tmp_path, p, {"GBM": {"num_boost_round": 8}}, 2)
    path = save(tmp_path, p, model, "autogluon.tabular")
    original = path.read_bytes()
    artifact = tmp_path / "model"
    ref = capture_reference(path, p, model=model, model_artifact=artifact)
    folder = run_audit(
        path,
        p,
        model=model,
        model_artifact=artifact,
        source_reference=ref,
        options=Options(
            sampling="full", batch_size=7, local=48, verification_mode="verified"
        ),
    )
    a = read(folder)
    assert a.status == "completed", a.reason
    assert verify_bundle(folder, trusted_reference=ref)["reports_reproduced"]
    assert reproduce_explanations(
        folder, p, model=model, model_artifact=artifact, trusted_reference=ref
    )["explanations_reproduced"]
    assert path.read_bytes() == original
    assert isinstance(a.tree_spec, EnsembleSpec)
    assert [c.weight for c in a.tree_spec.members] == [0.5, 0.5]
    x = p.X_validation_raw.loc[a.explained_indices]
    frame = model.transform_features(x)
    bag = model._trainer.load_model(model.model_best)
    raw = []
    for child in bag.models:
        member = bag.load_child(child)
        raw.append(
            member.model.predict(member.preprocess(frame.copy()), pred_contrib=True)
        )
    expected = np.mean(raw, axis=0)
    out = a.outputs[0]
    np.testing.assert_allclose(
        expected.sum(axis=1), model.predict(x), rtol=1e-5, atol=1e-5
    )
    for row, e in zip(expected, out.examples, strict=True):
        np.testing.assert_allclose(
            row, [e.contributions[c] for c in x.columns] + [e.baseline], atol=1e-10
        )
    np.testing.assert_allclose(
        np.abs(expected[:, :-1]).mean(axis=0),
        [out.importance[c] for c in x.columns],
        atol=1e-10,
    )
    for filename in ("audit.md", "audit.html", "audit-print.html"):
        assert "50.000000%" in (folder / filename).read_text(encoding="utf8")
    data = a.model_dump()
    data["tree_spec"]["members"][0]["name"] = "changed"
    with pytest.raises(ValidationError, match="ensemble evidence"):
        Audit.model_validate(data)
    plan = prepare_auto(model, x, model.model_best, None)
    with pytest.raises(Unsupported, match="Weighted TreeSHAP"):
        explain_batch(
            plan, slice(None), model.predict(x).to_numpy() + 1, None, _native, None
        )


def test_sparse_xgb_lineage_and_conflicts(tmp_path):
    p = dataset(0)
    for frame in (p.X_train_raw, p.X_validation_raw):
        frame["group"] = pd.cut(
            frame.a, [-np.inf, -0.5, 0.5, np.inf], labels=["x_1", "x_2", "x_3"]
        ).astype(str)
    model = fit(tmp_path, p, {"XGB": {"n_estimators": 10}})
    path = save(tmp_path, p, model, "autogluon.tabular")
    a = read(
        run_audit(
            path, p, model=model, options=Options(batch_size=7, adaptive_sample=True)
        )
    )
    assert a.status == "completed", a.reason
    assert list(a.feature_map.values()).count("group") == 3
    assert set(a.outputs[0].importance) == set(p.X_train_raw)
    raw = p.X_validation_raw
    wrapper = model._trainer.load_model(model.model_best)
    frame = model.transform_features(raw)
    data = wrapper.preprocess(frame)
    booster = wrapper.model.get_booster()
    wrapper._ohe_generator.other_cols.reverse()
    with pytest.raises(Unsupported, match="order"):
        _sparse_mapping(model, wrapper, raw, frame, data, booster)
    rejected = read(
        run_audit(path, p, model=model, options=Options(feature_map={"bad": "bad"}))
    )
    assert rejected.status == "unsupported" and not rejected.outputs


def test_probability_bag_is_not_an_average_margin(tmp_path):
    p = dataset(2)
    model = fit(tmp_path, p, {"GBM": {"num_boost_round": 6}}, 2)
    path = save(tmp_path, p, model, "autogluon.tabular")
    original = path.read_bytes()
    folder = run_audit(path, p, model=model)
    a = read(folder)
    assert a.status == "unsupported" and "probabilities" in a.reason
    assert not a.outputs and path.read_bytes() == original
    assert verify_bundle(folder)["reports_reproduced"]


@pytest.mark.parametrize(
    "weights",
    [
        {"a": 0.1, "b": 0.2},
        {"a": 1.1, "b": -0.1},
        {"a": float("nan"), "b": 0.6},
        {"a": 1},
    ],
)
def test_invalid_weights_are_never_renormalized(weights):
    from autogluon.core.models.ensemble.weighted_ensemble_model import (
        WeightedEnsembleModel,
    )

    wrapper = object.__new__(WeightedEnsembleModel)
    wrapper.base_model_names = ["a", "b"]
    wrapper._get_model_weights = lambda: weights
    with pytest.raises(Unsupported, match="weights"):
        list(_components(None, wrapper, "blend", None))
    with pytest.raises(Unsupported, match="classification"):
        list(_components(None, wrapper, "blend", [0, 1]))


def test_unequal_weights_and_cancellation():
    from autogluon.core.models.ensemble.weighted_ensemble_model import (
        WeightedEnsembleModel,
    )

    wrapper = object.__new__(WeightedEnsembleModel)
    wrapper.base_model_names = ["a", "b"]
    wrapper._get_model_weights = lambda: {"a": 0.25, "b": 0.75}
    trainer = SimpleNamespace(load_model=lambda name: SimpleNamespace(model=name))
    members = []
    for name, weight, child in _components(trainer, wrapper, "blend", None):
        child.predict_proba = lambda x: np.array([4.0])
        members.append(
            SimpleNamespace(
                wrapper=child,
                booster=None,
                data=np.zeros((1, 1)),
                evidence=SimpleNamespace(weight=weight, spec=None),
            )
        )
    plan = SimpleNamespace(
        spec=EnsembleSpec.model_construct(),
        inputs=pd.DataFrame({"a": [0]}),
        members=members,
    )

    def native(tree, *args):
        row = [3.0, 1.0] if tree == "a" else [-1.0, 5.0]
        return np.array([[4.0]]), np.array([[row]]), ["prediction"]

    _, values, _ = explain_batch(plan, slice(None), np.array([4.0]), None, native, None)
    np.testing.assert_array_equal(values, [[[0.0, 4.0]]])
