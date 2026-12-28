"""Reproduce numerical failures with real fits, unrelated controls and saved bundles."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from xgboost import XGBRegressor

from backend.app.pipeline.preprocessing import prepare_dataset
from backend.app.pipeline.xai.capabilities import inspect_tree
from backend.app.pipeline.xai.contracts import Options
from backend.app.pipeline.xai.diagnostics import group_checks
from backend.app.pipeline.xai.fairness import exceeds
from backend.app.pipeline.xai.faithfulness import agreement, perturb
from backend.app.pipeline.xai.report import leading_summary
from backend.app.pipeline.xai.runner import capture_reference, run_audit
from backend.app.pipeline.xai.trees import _native
from backend.app.pipeline.xai.verification import reproduce_explanations, verify_bundle
from backend.tests.test_xai import dataset, read, save
from backend.tests.test_xai_mathematics import reference
from backend.tests.test_xai_phase9a import scan


@pytest.mark.parametrize("marker", [-999, 0])
def test_masked_missing_split(tmp_path, marker):
    d = pd.DataFrame(
        {"a": [1, 1, 2, 2, marker, marker] * 50, "b": [0, 1, 0, 1, 0, 1] * 50}
    )
    d["target"] = ((d.a != 1) & (d.b == 0)).astype(float)

    def prepare():
        return prepare_dataset(d, target_column="target", task_type="regression")

    idx = prepare().X_validation_raw.index
    # Every test sentinel is on the branch where both interpretations predict 0.
    d.loc[(d.a == marker) & (d.b == 0) & d.index.isin(idx), "a"] = 2
    if marker == 0:
        # XGBoost treats a zero in ANY column as missing in this configuration.
        d["b"] += 1
    else:
        d.loc[d.a != marker, "a"] -= 1
    p = prepare()
    m = XGBRegressor(
        missing=marker,
        n_estimators=1,
        max_depth=2,
        learning_rate=1,
        reg_lambda=0,
        base_score=0,
        n_jobs=1,
    ).fit(p.X_train_raw, p.y_train)
    artifact = tmp_path / "tree.ubj"
    m.save_model(artifact)
    path = save(tmp_path, p, m, "xgboost")
    source = path.read_bytes()
    ref = capture_reference(path, p, model=m, model_artifact=artifact)
    opts = Options(local=60, batch_size=7, verification_mode="verified")
    folder = run_audit(
        path, p, model=m, model_artifact=artifact, source_reference=ref, options=opts
    )
    a = read(folder)
    assert a.status == "completed", a.reason
    out = a.outputs[0]
    assert len(out.examples) == 60
    assert (p.X_validation_raw.a == marker).sum() == 11
    trees = [
        json.loads(t)
        for t in m.get_booster().get_dump(dump_format="json", with_stats=True)
    ]
    values = []
    for row in out.examples:
        x = p.X_validation_raw.loc[row.row_index].astype("float32")
        x = x.mask(x == marker)
        baseline, expected = reference(trees, x)
        assert row.baseline == pytest.approx(baseline, abs=1e-6)
        assert row.contributions == pytest.approx(expected, abs=1e-6)
        values.append(expected)
    assert out.importance == pytest.approx(
        pd.DataFrame(values).abs().mean().to_dict(), abs=1e-6
    )
    restored = XGBRegressor(missing=marker, n_jobs=1)
    restored.load_model(artifact)
    assert reproduce_explanations(
        folder, p, model=restored, model_artifact=artifact, trusted_reference=ref
    )["explanations_reproduced"]
    restored.set_params(missing=np.nan)
    np.testing.assert_array_equal(
        restored.predict(p.X_validation_raw), m.predict(p.X_validation_raw)
    )
    with pytest.raises(ValueError, match="learner"):
        reproduce_explanations(
            folder, p, model=restored, model_artifact=artifact, trusted_reference=ref
        )
    assert path.read_bytes() == source


@pytest.mark.parametrize("lib", ["xgboost", "lightgbm", "catboost"])
def test_known_tree_values(lib):
    from catboost import CatBoostRegressor
    from lightgbm import LGBMRegressor

    x = pd.DataFrame(
        {"signal": [0.0, 1.0, 0.0, 1.0] * 30, "noise": [0.0, 0.0, 1.0, 1.0] * 30}
    )
    y = 6 * x.signal.to_numpy() + 2
    m = {
        "xgboost": XGBRegressor(
            n_estimators=1, max_depth=1, learning_rate=1, reg_lambda=0, n_jobs=1
        ),
        "lightgbm": LGBMRegressor(
            n_estimators=1, max_depth=1, learning_rate=1, n_jobs=1, verbosity=-1
        ),
        "catboost": CatBoostRegressor(
            iterations=1,
            learning_rate=1,
            depth=1,
            l2_leaf_reg=0,
            bootstrap_type="No",
            random_strength=0,
            allow_writing_files=False,
            verbose=False,
            thread_count=1,
        ),
    }[lib].fit(x, y)
    booster = m.get_booster() if lib == "xgboost" else getattr(m, "booster_", None)
    _, values, _ = _native(
        m, booster, x, inspect_tree(m, lib, None), None, m.predict(x)
    )
    np.testing.assert_allclose(
        values[:, 0, :],
        np.column_stack([y - 5, np.zeros(120), np.full(120, 5)]),
        atol=1e-7,
    )


@pytest.mark.parametrize(
    "a,b,flag", [(8, 6, False), (10, 8, False), (11, 8, True), (9, 8, False)]
)
def test_thresholds(a, b, flag):
    results = []
    audit = SimpleNamespace(
        options=Options(segments=["g"], protected=["g"]), limitations=[]
    )
    group_checks(
        lambda kind, detail, n, **m: results.append((detail, m)),
        audit,
        pd.DataFrame({"g": ["A"] * 20 + ["B"] * 20}),
        np.zeros(40),
        np.r_[np.ones(a), np.zeros(20 - a), np.ones(b), np.zeros(20 - b)],
        [0, 1],
    )
    first = [d for d, m in results if d.startswith("g=A, error rate")]
    assert len(first) == 2 and all(d.endswith("review") == flag for d in first)
    assert exceeds(a / 20 - b / 20, 0.1) == flag


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_decimal_sums(dtype):
    x = pd.DataFrame({"a": [0.1, 0.2] * 10, "b": [0.2, 0.3] * 10}, dtype=dtype)
    y = pd.Series([0.3, 0.5] * 10, dtype=dtype)
    assert scan(x, y).matches == 1
    y.iloc[-1] += 0.0001
    assert scan(x, y).matches == 0
    x = pd.DataFrame({"a": np.arange(20) + 2.0**50, "b": np.arange(20)})
    assert scan(x, x.a + x.b + 1).matches == 0


def test_tied_and_sparse():
    assert (
        agreement(dict.fromkeys("abcdef", 0), dict.fromkeys("abcdef", 0))["overlap"]
        is None
    )
    a = {"a": 3, "b": 2, "c": 2, "d": 1}
    b = {"a": 3, "b": 2, "c": 1, "d": 1}
    assert agreement(a, b, 2)["overlap"] == 0.75
    assert agreement(a, b)["k"] < 4
    assert "Noise" not in leading_summary({"Signal": 1.0, "Noise": 0.0})
    assert "No feature" in leading_summary({"Signal": 0.0, "Noise": 0.0})
    assert "tied" in leading_summary(
        {"one": 1.0, "two": 0.2, "three": 0.2, "four": 0.2}
    )


def test_actual_classifier_decision():
    class Threshold:
        classes_ = np.array([0, 1])

        def predict_proba(self, x):
            return np.tile([0.4, 0.6], (len(x), 1))

        def predict(self, x):
            return np.zeros(len(x))

    x = pd.DataFrame({"signal": range(40), "noise": range(40)})
    result = perturb(
        Threshold(), x, pd.Series(np.zeros(40)), {"signal": 1, "noise": 0}, True
    )
    assert result["loss"] == 0


def test_blocked_permutations_keep_categories_and_related_inputs():
    class Check:
        def predict(self, frame):
            assert isinstance(frame.band.dtype, pd.CategoricalDtype)
            assert (frame.band.astype(int) == frame.age // 10).all()
            return frame.age

    x = pd.DataFrame(
        {"age": [21, 25, 32, 36], "band": pd.Categorical([2, 2, 3, 3])},
        index=[6, 3, 8, 4],
    )
    result = perturb(Check(), x, x.age, {"age": 2, "band": 1}, False, blocks=x.band)
    assert result["block_count"] == 2 and result["mean_shift"]["top"] > 0
    with pytest.raises(ValueError, match="aligned"):
        perturb(
            Check(), x, x.age, {"age": 2, "band": 1}, False, blocks=x.band.iloc[::-1]
        )


def test_entity_intervals_withheld(tmp_path):
    from xgboost import XGBClassifier

    p = dataset(2)
    m = XGBClassifier(n_estimators=4, n_jobs=1).fit(p.X_train_raw, p.y_train)
    path = save(tmp_path, p, m, "xgboost")
    folder = run_audit(
        path,
        p,
        model=m,
        options=Options(entity_column="group", protected=["group"], minimum_group=3),
    )
    a = read(folder)
    assert a.status == "completed" and verify_bundle(folder)["reports_reproduced"]
    assert any(f.kind == "fairness" for f in a.findings)
    assert not any(
        {"holm_p", "p_value", "recall_low", "gap_low"} & f.measures.keys()
        for f in a.findings
    )
    assert "Repeated observations affect uncertainty" in (
        folder / "audit.md"
    ).read_text(encoding="utf8")
