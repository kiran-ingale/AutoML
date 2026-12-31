"""Opt-in, real single-engine API-to-worker runs with a file-backed test database."""

import math
from pathlib import Path
from uuid import UUID

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.datasets import make_classification, make_regression
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.app.core.config import get_settings
from backend.app.core.db import get_db
from backend.app.main import app
from backend.app.models import Base
from backend.app.worker import work_once


@pytest.mark.parametrize("engine", ["autogluon.tabular", "tabpfn", "tabicl"])
@pytest.mark.parametrize("task", ["classification", "regression"])
def test_live_durable_engine(engine, task, tmp_path: Path, monkeypatch):
    """Upload, enqueue, reconnect, fit once, verify model and final metrics."""
    settings = get_settings()
    monkeypatch.setattr(settings, "training_runner", "worker")
    monkeypatch.setattr(settings, "storage_dir", tmp_path / "artifacts")
    monkeypatch.setenv("TABPFN_NO_BROWSER", "1")
    if engine == "tabpfn":
        monkeypatch.setenv("TABICL_READY", "false")
    elif engine == "tabicl":
        monkeypatch.setenv("TABPFN_LICENSE_ACCEPTED", "false")
    db = create_engine("sqlite:///" + (tmp_path / "worker.db").as_posix())
    Base.metadata.create_all(db)
    factory = sessionmaker(db)

    def isolated():
        with factory() as session:
            yield session

    monkeypatch.setitem(app.dependency_overrides, get_db, isolated)
    generate = make_classification if task == "classification" else make_regression
    x, y = generate(n_samples=400, n_features=6, random_state=12)
    frame = pd.DataFrame(x, columns=[f"x{i}" for i in range(6)])
    frame["target"] = y
    body = {
        "target_column": "target",
        "task_type": task,
        "hardware_constraint": "cpu_only",
        "priority": "speed" if engine == "autogluon.tabular" else "accuracy",
        "time_limit_seconds": 15 if engine == "autogluon.tabular" else 60,
    }
    try:
        with TestClient(app) as client:
            uploaded = client.post(
                "/runs",
                files={"file": ("data.csv", frame.to_csv(index=False), "text/csv")},
                data={
                    "description": "Predict target in an isolated worker smoke test."
                },
            )
            assert uploaded.status_code == 201
            url = "/runs/" + uploaded.json()["id"]
            preview = client.post(url + "/route", json=body).json()
            assert preview["engine"] == engine, preview["exclusions"]
            assert client.get(url + "/experiments").json() == []
            queued = client.post(url + "/train", json=body)
            assert queued.status_code == 202 and queued.json()["route"] == preview
            key = UUID(queued.json()["training_attempt_id"])
            assert client.get(url).json()["status"] == "queued"
        # No API request, connection or in-memory task survives this boundary.
        db.dispose()
        assert work_once(sessionmaker(db))
        assert not work_once(sessionmaker(db))
        with TestClient(app) as client:
            result = client.get(url).json()
            assert result["status"] == "succeeded", (
                result["error_stage"],
                result["error_message"],
            )
            report = client.get(url + "/evaluation").json()
            assert report["status"] == "completed"
            artifact = report["evaluation"]
            assert artifact["engine"] == engine and artifact["attempt_id"] == str(key)
            ev = artifact["result"]
            assert (
                ev["split"]["training_rows"] == 320 and ev["split"]["test_rows"] == 80
            )
            assert ev["split"]["partition"] == "final_test"
            (selected,) = [r for r in ev["leaderboard"] if r["selected"]]
            value = selected["metrics"][ev["primary_metric"]]["value"]
            assert math.isfinite(value)
            saved = {
                r["type"]: settings.storage_dir / r["storage_path"]
                for r in client.get(url + "/artifacts").json()
            }
            assert saved["leaderboard"].is_file() and saved["evaluation"].is_file()
            model_file = {
                "autogluon.tabular": "predictor.pkl",
                "tabicl": "predictor.pkl",
                "tabpfn": "predictor.tabpfn_fit",
            }[engine]
            assert (saved["model"] / model_file).stat().st_size > 0
            (job,) = client.get(url + "/experiments").json()
            assert (
                job["id"] == str(key)
                and job["route"]["best_model"] == ev["selected_model"]
            )
            assert [e["stage"] for e in job["events"]] == [
                "queued",
                "preprocessing",
                "training",
                "evaluation",
                "persistence",
                "completed",
            ]
            print("Verified", task, engine, ev["primary_metric"], value, flush=True)
    finally:
        db.dispose()
