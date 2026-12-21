"""Unfamiliar inputs, early exits and preservation of recorded evaluations."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from xgboost import XGBRegressor

from backend.app.pipeline.preprocessing import prepare_dataset
from backend.app.pipeline.xai.contracts import Options
from backend.app.pipeline.xai.integration import audit_csv
from backend.app.pipeline.xai.runner import run_audit
from backend.app.pipeline.xai.verification import verify_bundle
from backend.tests.test_xai import dataset, read, save


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    p = dataset(0)
    model = XGBRegressor(n_estimators=4, n_jobs=1).fit(p.X_train_raw, p.y_train)
    path = save(tmp_path_factory.mktemp("unknown"), p, model, "xgboost")
    return p, model, path


@pytest.mark.parametrize(
    "csv",
    [
        b"",
        b"a,a,target\n",
        b"a,  ,target\n",
        b"a,b,wrong\n",
        b"target\n",
        b"a,b,target\n1,2,3,4\n",
        b"a,b,target\n1,2\n",
        b"a,b,target\n1,2,3\n",
        b"a,b,target\n1,2,\xff\n",
        b'a,b,target\n"unfinished',
        b"a,b,target\n1,\x00,3\n",
        b"a,target\n" + b"1,\n" * 240,
        b"a,target\n" + b"1,3\n" * 240,
        b"a,target\n" + b"1,inf\n2,4\n" * 120,
        b"a,target\n" + b"1,dog\n2,cat\n" * 120,
        b"a,target\n" + b"1,3\n1,4\n" * 120,
    ],
)
def test_bad_csv_still_produces_verifiable_report(fitted, tmp_path, csv):
    _, model, path = fitted
    before = path.read_bytes()
    file = tmp_path / "input.csv"
    file.write_bytes(csv)
    folder = audit_csv(path, file, model=model)
    a = read(folder)
    assert a.status == "failed" and a.reason and not a.outputs and a.sampling is None
    assert verify_bundle(folder)["reports_reproduced"]
    assert "root_mean_squared_error" in (folder / "audit-print.html").read_text(
        encoding="utf-8"
    )
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    "limit",
    [
        {"max_source_rows": 240},
        {"max_features": 1},
        {"max_evaluation_rows": 47},
        {"max_contribution_values": 100},
    ],
)
def test_limits_precede_dataframe_allocation(fitted, tmp_path, monkeypatch, limit):
    _, model, path = fitted
    file = tmp_path / "input.csv"
    file.write_text("a,b,target\n" + "1,2,3\n" * 240 + "1,2,\n")
    monkeypatch.setattr(
        pd, "read_csv", lambda *a, **kw: pytest.fail("unexpected allocation")
    )
    a = read(audit_csv(path, file, model=model, options=Options(**limit)))
    assert a.status == "unsupported" and not a.outputs


@pytest.mark.parametrize(
    "case",
    [
        "date",
        "timedelta",
        "object_date",
        "nested",
        "dictionary",
        "vector",
        "mixed",
        "complex",
        "type_change",
        "infinity",
        "missing_target",
        "infinite_target",
        "nonnumeric_target",
        "multioutput",
        "duplicate_ids",
        "string_ids",
        "reordered_target",
        "blank_name",
        "duplicate_name",
        "reordered_columns",
        "target_feature",
    ],
)
def test_reject_unsafe_prepared_inputs_before_predict(fitted, monkeypatch, case):
    p, model, path = fitted
    before = path.read_bytes()
    train, test, y = (
        p.X_train_raw.copy(),
        p.X_validation_raw.copy(),
        p.y_validation.copy(),
    )
    n = len(test)
    if case == "date":
        test["a"] = pd.date_range("2024-01-01", periods=n)
    elif case == "timedelta":
        test["a"] = pd.to_timedelta(np.arange(n), unit="h")
    elif case == "object_date":
        test["a"] = pd.date_range("2024-01-01", periods=n).date
    elif case in {"nested", "dictionary", "vector", "mixed"}:
        test["a"] = test.a.astype(object)
        test.iat[-1, 0] = {
            "nested": [1, 2],
            "dictionary": {"key": "private"},
            "vector": np.array([1]),
            "mixed": "invalid",
        }[case]
    elif case == "complex":
        test["a"] = test.a + 1j
    elif case == "type_change":
        test["a"] = test.a.astype(str)
    elif case == "infinity":
        test.iat[-1, 0] = np.inf
    elif case == "missing_target":
        y.iloc[-1] = np.nan
    elif case == "infinite_target":
        y.iloc[-1] = -np.inf
    elif case == "nonnumeric_target":
        y = y.astype(str)
    elif case == "multioutput":
        y = pd.DataFrame({"one": y, "two": y})
    elif case == "duplicate_ids":
        test.index = y.index = pd.Index([0] * n)
    elif case == "string_ids":
        test.index = y.index = test.index.astype(str)
    elif case == "reordered_target":
        y = y.iloc[::-1]
    elif case in {"blank_name", "duplicate_name", "target_feature"}:
        name = {"blank_name": " ", "duplicate_name": "b", "target_feature": "target"}[
            case
        ]
        test = test.rename(columns={"a": name})
        train = train.rename(columns={"a": name})
    else:
        test = test.iloc[:, ::-1]
    other = replace(p, X_train_raw=train, X_validation_raw=test, y_validation=y)
    monkeypatch.setattr(
        model, "predict", lambda *a, **kw: pytest.fail("unsafe prediction")
    )
    folder = run_audit(path, other, model=model)
    a = read(folder)
    assert (
        a.status in {"unsupported", "failed"} and a.reason and "private" not in a.reason
    )
    assert not a.outputs and not a.explained_indices and a.sampling is None
    assert verify_bundle(folder)["evaluation_verified"]
    assert path.read_bytes() == before


def test_unfamiliar_csv_reuses_preprocessing_and_preserves_input(tmp_path):
    from catboost import CatBoostRegressor

    n = 800
    rng = np.random.default_rng(12)
    source = pd.DataFrame(
        {
            "price €": rng.normal(size=n),
            "地区": [f"東京,{i}" for i in range(n)],
            "constant": 1,
            "empty": np.nan,
            "target": rng.normal(size=n),
        }
    )
    source.loc[::12, "price €"] = np.nan
    source.loc[::37, "target"] = np.nan
    file = tmp_path / "data.csv"
    source.to_csv(file, index=False, encoding="utf-8-sig")
    before = file.read_bytes()
    p = prepare_dataset(
        pd.read_csv(file, low_memory=False),
        target_column="target",
        task_type="regression",
    )
    model = CatBoostRegressor(
        iterations=4, verbose=False, thread_count=1, allow_writing_files=False
    )
    model.fit(p.X_train_raw, p.y_train, cat_features=["地区"])
    path = save(tmp_path, p, model, "catboost")
    folder = audit_csv(path, file, model=model, options=Options(sample=24))
    a = read(folder)
    assert a.status == "completed", a.reason
    assert set(a.feature_map) == {"price €", "地区"}
    assert a.sampling.strategy == "quantile" and all(a.sampling.selected)
    notes = " ".join(a.limitations)
    for part in ["missing values", "unseen", "over 100", "without targets"]:
        assert part in notes
    assert verify_bundle(folder)["reports_reproduced"]
    assert file.read_bytes() == before


def test_repeated_features_are_flagged_without_dropping_rows(tmp_path):
    frame = pd.DataFrame({"a": [1, 2, 3, 4] * 60, "target": np.arange(240)})
    p = prepare_dataset(frame, target_column="target", task_type="regression")
    original = p.X_validation_raw.copy()
    model = XGBRegressor(n_estimators=3, n_jobs=1).fit(p.X_train_raw, p.y_train)
    path = save(tmp_path, p, model, "xgboost")
    a = read(run_audit(path, p, model=model))
    assert a.status == "completed" and len(a.explained_indices) == len(original)
    assert any(f.measures.get("matches") == len(original) for f in a.findings)
    pd.testing.assert_frame_equal(p.X_validation_raw, original)
