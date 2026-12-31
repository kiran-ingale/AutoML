import json

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from backend.app.core.config import get_settings
from backend.app.pipeline import tfm_path, tfm_selection
from backend.app.pipeline.router import RouterCapabilities
from backend.app.pipeline.tfm_selection import resolve_tfm, training_profile
from backend.app.services import training


def inputs(n=400):
    x = pd.DataFrame({"index": range(n), "region": [f"r{i % 30}" for i in range(n)]})
    return x, x["index"] % 2


def choose(x, y, **changes):
    options = {
        "X_train": x,
        "y_train": y,
        "task_type": "classification",
        "evaluation_metric": None,
        "random_state": 42,
        "device": "cpu",
        "fallback": "tabpfn",
        "evidence_path": None,
    }
    return resolve_tfm(**{**options, **changes})


def comparison(i, profile):
    return {
        "dataset_id": f"task-{i}",
        "version": "tabpfn3_tabiclv2_v1",
        "validated": True,
        "hardware": "cpu",
        "metric": "accuracy",
        "profile": profile.model_dump(),
        "tabpfn_value": 0.7,
        "tabicl_value": 0.8,
        "tie_tolerance": 0.01,
    }


def test_matching_independent_profiles_select_without_fitting(tmp_path, monkeypatch):
    x, y = inputs()
    x.loc[:39, "region"] = None
    profile = training_profile(x, y, "classification")
    assert (
        profile.categorical_fraction == 0.5 and profile.high_cardinality_fraction == 1
    )
    assert profile.missing_fraction == 0.05 and profile.class_balance == 1
    records = [comparison(i, profile) for i in range(3)]
    path = tmp_path / "reference.json"
    path.write_text(json.dumps(records))
    monkeypatch.setattr(
        tfm_path, "_create_tfm", lambda **kw: pytest.fail("unexpected fit")
    )
    choice = choose(x, y, evidence_path=path)
    assert choice.basis == "matched_profiles" and choice.engine == "tabicl"
    assert choice.matched_datasets == ("task-0", "task-1", "task-2")
    assert choice.trial is None and not choice.pending
    assert choice.as_dict()["profile"]["training_rows"] == 400


@pytest.mark.parametrize(
    "change",
    [
        {"hardware": "cuda"},
        {"validated": False},
        {"dataset_id": "task-0"},
        {"metric": "log_loss"},
        {"tabpfn_value": 0.9},
        {"tabpfn_value": 0.799},
        {"training_rows": 801},
        {"feature_count": 5},
        {"class_count": 3},
        {"missing_fraction": 0.20},
        {"categorical_fraction": 0.1},
        {"high_cardinality_fraction": 0.2},
        {"class_balance": 0.5},
        {"version": "unsupported"},
        {"tabpfn_value": 1.3},
    ],
)
def test_uncertain_coverage_requires_paired_validation(tmp_path, monkeypatch, change):
    x, y = inputs()
    records = [
        comparison(i, training_profile(x, y, "classification")) for i in range(3)
    ]
    item = records[-1]
    (item["profile"] if next(iter(change)) in item["profile"] else item).update(change)
    path = tmp_path / "evidence.json"
    path.write_text(json.dumps(records))
    monkeypatch.setattr(
        tfm_selection,
        "_trial_score",
        lambda engine, *a: 0.7 if engine == "tabicl" else 0.8,
    )
    decision = choose(x, y, evidence_path=path)
    assert decision.engine == "tabpfn" and decision.basis == "validation_winner"
    assert decision.trial.validation_rows == 80


@pytest.mark.parametrize("n", [300, 319, 320, 374, 375, 400])
def test_inner_fit_preserves_tabicl_minimum(n, monkeypatch):
    x, y = inputs(n)
    monkeypatch.setattr(tfm_selection, "_trial_score", lambda *a: 0.5)
    result = choose(x, y)
    if n < 320:
        assert result.basis == "validation_unavailable" and result.trial is None
    else:
        assert result.trial.training_rows == max(300, n - int(np.ceil(n * 0.2)))
        assert result.trial.training_rows + result.trial.validation_rows == n
        assert result.basis == "validation_tie" and result.engine == "tabpfn"


def test_rare_label_cannot_disappear_from_trial(monkeypatch):
    x, y = inputs()
    y.iloc[0] = 2
    monkeypatch.setattr(
        tfm_path, "_create_tfm", lambda **kw: pytest.fail("unsafe split")
    )
    assert choose(x, y).basis == "validation_unavailable"


@pytest.mark.parametrize(
    "metric", ["root_mean_squared_error", "mean_absolute_error", "r2"]
)
def test_regression_uses_requested_metric_and_correct_direction(monkeypatch, metric):
    x, _ = inputs()
    y = x["index"].astype(float)

    class Regressor:
        def __init__(self, engine):
            self.offset = 0 if engine == "tabicl" else 10

        def fit(self, x, y):
            assert x.index.equals(y.index)

        def predict(self, x):
            return x["index"] + self.offset

    monkeypatch.setattr(tfm_path, "_create_tfm", lambda **kw: Regressor(kw["engine"]))
    result = choose(x, y, task_type="regression", evaluation_metric=metric)
    assert result.engine == "tabicl" and result.trial.metric == metric
    assert result.trial.scores["tabicl"] == (1 if metric == "r2" else 0)
    assert result.profile.class_balance is None


@pytest.mark.parametrize("metric", ["roc_auc", "log_loss"])
def test_probability_metrics_align_reversed_classes(monkeypatch, metric):
    x, y = inputs()

    class Binary:
        classes_ = np.array([1, 0])

        def __init__(self, engine):
            self.engine = engine

        def fit(self, x, y):
            pass

        def predict(self, x):
            return np.zeros(len(x))

        def predict_proba(self, x):
            p = (x["index"] % 2) * 0.8 + 0.1
            if self.engine == "tabpfn":
                p = 1 - p
            return np.column_stack([p, 1 - p])

    monkeypatch.setattr(tfm_path, "_create_tfm", lambda **kw: Binary(kw["engine"]))
    result = choose(x, y, evaluation_metric=metric)
    assert result.engine == "tabicl" and result.trial.metric == metric


@pytest.mark.parametrize("fails", [False, True])
def test_api_trains_only_the_engine_selected_at_preview(
    evaluation_client, monkeypatch, fails
):
    client = evaluation_client
    monkeypatch.setattr(get_settings(), "router_evidence_path", None)
    monkeypatch.setattr(
        training,
        "detect_router_capabilities",
        lambda: RouterCapabilities(True, True, False, None, True, True),
    )
    fits = []
    predictions = []

    class Classifier:
        def __init__(self, engine):
            self.engine = engine

        def fit(self, x, y):
            fits.append((self.engine, set(x.index)))
            if fails:
                raise RuntimeError("sensitive payload")

        def predict(self, x):
            predictions.append((self.engine, set(x.index)))
            return x["index"] % 2 if self.engine == "tabicl" else 1 - x["index"] % 2

        def save_fit_state(self, path):
            path.write_text("fitted")

    monkeypatch.setattr(tfm_path, "_create_tfm", lambda **kw: Classifier(kw["engine"]))
    x, y = inputs(500)
    # Actual target is deliberately not the upload profiler's last-column guess.
    x.insert(0, "target", y)
    upload = client.post(
        "/runs",
        files={"file": ("test.csv", x.to_csv(index=False), "text/csv")},
        data={"description": "Classify"},
    )
    url = "/runs/" + upload.json()["id"]
    request = {"target_column": "target", "task_type": "classification"}
    preview = client.post(url + "/route", json=request).json()
    assert preview["stage_2"] is None and preview["engine"] == "tabpfn" and not fits
    assert preview["tfm_engine_basis"] == "scale_policy"
    queued = client.post(url + "/train", json=request)
    assert queued.status_code == 202 and queued.json()["route"] == preview
    run = client.get(url).json()
    assert "sensitive payload" not in json.dumps(run)
    assert run["route"]["stage_2"] is None
    assert run["route"]["engine"] == run["training_config"]["engine"] == "tabpfn"
    outer_train, outer_test = train_test_split(
        x.index, test_size=0.2, random_state=42, stratify=y
    )
    assert fits == [("tabpfn", set(outer_train))]
    if fails:
        assert run["status"] == "failed" and run["error_stage"] == "training"
        assert client.get(url + "/artifacts").json() == []
        return
    assert run["status"] == "succeeded"
    assert predictions == [("tabpfn", set(outer_test))]
    saved = client.get(url + "/evaluation").json()["evaluation"]
    assert saved["engine"] == "tabpfn" and saved["result"]["split"]["test_rows"] == 100
    assert len(saved["result"]["leaderboard"]) == 1
    assert {r["type"] for r in client.get(url + "/artifacts").json()} == {
        "model",
        "leaderboard",
        "evaluation",
    }
