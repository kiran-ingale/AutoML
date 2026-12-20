"""Check column ownership using real fitted encoders and rejected mappings."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler

from backend.app.pipeline.preprocessing import prepare_dataset
from backend.app.pipeline.xai.capabilities import Unsupported
from backend.app.pipeline.xai.contracts import Options
from backend.app.pipeline.xai.feature_mapping import sklearn_mapping, verified_mapping
from backend.app.pipeline.xai.runner import run_audit
from backend.tests.test_xai import read, save


@pytest.mark.parametrize(
    "claimed",
    [
        {},
        {"a": "a"},
        {"b": "b"},
        {"a": "b", "b": "a"},
        {"a": "a", "b": "a"},
        {"b": "b", "a": "a"},
        {"a": "a", "b": "missing"},
        {"a": "a", "b": "b", "c": "c"},
        {"a": "a", "c": "b"},
        {"a": "a", "b": ""},
    ],
)
def test_reject_raw_claims(claimed):
    data = pd.DataFrame({"a": [1], "b": [2]})
    with pytest.raises(Unsupported, match="mapping"):
        verified_mapping(None, "xgboost", data, data, ["a", "b"], claimed)


@pytest.mark.parametrize(
    "fitted", [None, [], ["b", "a"], ["a", "a"], ["a"], ["a", "c"]]
)
def test_check_estimator_names(fitted):
    raw = pd.DataFrame({"a": [1], "b": [2]})
    with pytest.raises(Unsupported):
        verified_mapping(None, "lightgbm", raw, raw, fitted, None)


@pytest.mark.parametrize("drop", [None, "first", "if_binary"])
@pytest.mark.parametrize("freq", [None, 2, 3])
@pytest.mark.parametrize("reverse", [True, False])
def test_fitted_encoder_ownership(drop, freq, reverse):
    # Similar names and underscores make string-prefix guesses unsafe.
    raw = pd.DataFrame(
        {"a": ["b_x"] * 4 + ["y"] * 2 + ["z"], "a_b": ["w"] * 4 + ["x"] * 3}
    )
    if reverse:
        raw = raw[["a_b", "a"]]
    enc = OneHotEncoder(
        drop=drop,
        min_frequency=freq,
        sparse_output=False,
        feature_name_combiner=lambda name, category: f"{len(name)}_{category}",
    )
    enc.set_output(transform="pandas")
    frame = enc.fit_transform(raw)
    pipeline = make_pipeline(enc, xgb.XGBRegressor())
    mapping, source = verified_mapping(
        pipeline, "xgboost", raw, frame, list(frame), None
    )
    assert source == "sklearn"
    assert list(mapping) == list(frame)
    assert list(mapping.values()) == [
        "a_b" if c.startswith("3_") else "a" for c in frame
    ]


def test_ambiguous_one_hot_names():
    raw = pd.DataFrame({"a": ["b_x", "y"], "a_b": ["x", "w"]})
    enc = OneHotEncoder().fit(raw)
    with pytest.raises(Unsupported, match="Ambiguous"):
        sklearn_mapping(enc, list(raw))


def test_unsupported_interactions():
    raw = pd.DataFrame({"a": [2, 3], "b": [4, 5]})
    transform = ColumnTransformer([("mix", PolynomialFeatures(), ["a", "b"])]).fit(raw)
    with pytest.raises(Unsupported, match="lineage"):
        sklearn_mapping(transform, list(raw))


@pytest.mark.parametrize(
    "links", [{"a": ["x"], "b": ["x"]}, {"a": []}, {"other": ["x"]}]
)
def test_ambiguous_autogluon_features(links):
    model = SimpleNamespace(
        _learner=SimpleNamespace(
            feature_generator=SimpleNamespace(get_feature_links=lambda: links)
        )
    )
    raw = pd.DataFrame({"a": [1], "b": [2]})
    with pytest.raises(Unsupported):
        verified_mapping(
            model, "autogluon.tabular", raw, pd.DataFrame({"x": [1]}), ["x"], None
        )


def test_derived_mapping_and_grouped_predictions(tmp_path):
    rng = np.random.default_rng(28)
    data = pd.DataFrame(
        {
            "city": rng.choice(["Pune", "Delhi", "Mumbai"], 300),
            "age": rng.integers(18, 75, 300),
            "visits": rng.integers(0, 5, 300),
        }
    )
    data["target"] = 8 * (data.city == "Pune") + data.age / 10 + data.visits
    p = prepare_dataset(data, target_column="target", task_type="regression")
    transform = ColumnTransformer(
        [
            ("city", OneHotEncoder(sparse_output=False), ["city"]),
            ("numeric", StandardScaler(), ["age"]),
        ],
        remainder="passthrough",
    ).set_output(transform="pandas")
    tree = xgb.XGBRegressor(n_jobs=1, n_estimators=15, max_depth=3)
    model = make_pipeline(transform, tree).fit(p.X_train_raw, p.y_train)
    path = save(tmp_path, p, model, "xgboost")
    before = path.read_bytes()
    a = read(run_audit(path, p, model=model, options=Options(local=60)))
    assert a.status == "completed", a.reason
    assert a.mapping_source == "sklearn"
    assert list(a.feature_map.values()) == ["city"] * 3 + ["age", "visits"]
    rows = p.X_validation_raw.loc[a.explained_indices]
    values = tree.get_booster().predict(
        xgb.DMatrix(transform.transform(rows)), pred_contribs=True
    )
    expected = values[:, :3].sum(axis=1)
    out = a.outputs[0]
    assert out.importance["city"] == pytest.approx(np.mean(np.abs(expected)))
    for row, city, pred in zip(
        out.examples, expected, model.predict(rows), strict=True
    ):
        assert row.contributions["city"] == pytest.approx(city, abs=1e-6)
        assert row.baseline + sum(row.contributions.values()) == pytest.approx(
            pred, abs=1e-5
        )
    wrong = dict(a.feature_map)
    wrong[next(iter(wrong))] = "age"
    b = read(run_audit(path, p, model=model, options=Options(feature_map=wrong)))
    assert b.status == "unsupported" and not b.outputs
    assert path.read_bytes() == before
