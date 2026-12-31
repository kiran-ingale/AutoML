"""Opt-in checkpoint tests. Run explicitly with pytest backend/tests/smoke_tfm.py."""

import math

import pandas as pd
import pytest
from sklearn.datasets import make_classification, make_regression

from backend.app.core.config import get_settings


@pytest.mark.parametrize("engine", ["tabpfn", "tabicl", "both"])
@pytest.mark.parametrize("task", ["classification", "regression"])
def test_live_tfm_route(
    engine, task, database_and_storage, evaluation_client, monkeypatch
):
    """Check automatic CPU routing, real inference and the saved final-test result."""
    client = evaluation_client
    _, storage = database_and_storage
    monkeypatch.setattr(get_settings(), "router_evidence_path", None)
    monkeypatch.setenv("TABPFN_NO_BROWSER", "1")
    if engine == "tabpfn":
        monkeypatch.setenv("TABICL_READY", "false")
    elif engine == "tabicl":
        monkeypatch.setenv("TABPFN_LICENSE_ACCEPTED", "false")

    classification = task == "classification"
    generate = make_classification if classification else make_regression
    features, target = generate(n_samples=400, n_features=6, random_state=42)
    frame = pd.DataFrame(features, columns=[f"x{i}" for i in range(6)])
    frame["target"] = target
    uploaded = client.post(
        "/runs",
        files={"file": ("smoke.csv", frame.to_csv(index=False), "text/csv")},
        data={"description": "Predict target on a synthetic dataset."},
    )
    assert uploaded.status_code == 201
    url = f"/runs/{uploaded.json()['id']}"
    request = {
        "target_column": "target",
        "task_type": task,
        "priority": "accuracy",
        "hardware_constraint": "cpu_only",
        "test_size": 0.2,
    }
    control = client.post(url + "/route", json={**request, "priority": "speed"}).json()
    assert control["stage_1"]["path"] == "gbdt" and control["stage_2"] is None

    preview = client.post(url + "/route", json=request).json()
    if engine == "both":
        assert set(preview["eligible_tfms"]) == {"tabpfn", "tabicl"}, preview[
            "exclusions"
        ]
        engine = "tabpfn"
        assert preview["tfm_engine_basis"] == "scale_policy"
    else:
        assert preview["eligible_tfms"] == [engine], preview["exclusions"]
        assert preview["tfm_engine_basis"] == "only_eligible"
    assert preview["engine"] == engine and preview["stage_2"] is None
    assert preview["override"] is None and preview["device"] == "cpu"
    assert preview["stage_1"]["path"] == "tfm"
    print(f"{task}: tfm -> {engine} ({preview['tfm_engine_basis']})", flush=True)

    queued = client.post(url + "/train", json=request)
    assert queued.status_code == 202 and queued.json()["route"] == preview
    run = client.get(url).json()
    assert run["status"] == "succeeded", (run["error_stage"], run["error_message"])
    assert run["route"]["stage_2"] is None
    assert run["route"]["engine"] == engine
    assert run["training_config"]["engine"] == engine
    payload = client.get(url + "/evaluation").json()
    assert payload["status"] == "completed"
    assert payload["evaluation"]["engine"] == engine
    result = payload["evaluation"]["result"]
    model = "TabPFN" if engine == "tabpfn" else "TabICL"
    model += "Classifier" if classification else "Regressor"
    assert result["selected_model"] == model
    assert result["split"]["partition"] == "final_test"
    assert result["split"]["training_rows"] == 320
    assert result["split"]["test_rows"] == 80
    metric = "accuracy" if classification else "root_mean_squared_error"
    value = result["leaderboard"][0]["metrics"][metric]["value"]
    assert math.isfinite(value)
    artifacts = {
        item["type"]: storage / item["storage_path"]
        for item in client.get(url + "/artifacts").json()
    }
    filename = "predictor.tabpfn_fit" if engine == "tabpfn" else "predictor.pkl"
    assert (artifacts["model"] / filename).stat().st_size > 0
    assert artifacts["leaderboard"].is_file() and artifacts["evaluation"].is_file()
    print(f"{model} on 80 test rows: {metric}={value:.6g}", flush=True)
