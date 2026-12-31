"""Queue ownership, crash recovery, progress and cancellation."""

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from threading import Barrier, Event
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from backend.app import main
from backend.app.api.runs import _event_stream
from backend.app.core.config import get_settings
from backend.app.models import Base, Experiment, ExperimentEvent, Run
from backend.app.pipeline.gbdt_path import TrainingError
from backend.app.services import experiments
from backend.app.services import training as service
from backend.app.worker import work_once
from backend.tests.test_training import create_run_with_dataset, valid_request


@pytest.fixture
def queued(database_and_storage, evaluation_client, monkeypatch):
    factory, storage = database_and_storage
    monkeypatch.setattr(get_settings(), "training_runner", "worker")
    key = create_run_with_dataset(factory, storage)
    url = f"/runs/{key}"
    body = valid_request().model_dump() | {"path_override": "gbdt"}
    assert not work_once(factory)  # uploaded runs start queued but have no experiment
    assert evaluation_client.get(url + "/experiments").json() == []
    assert evaluation_client.post(url + "/cancel").status_code == 409
    response = evaluation_client.post(url + "/train", json=body)
    assert response.status_code == 202
    config = response.json()["training_config"]
    assert response.json()["training_attempt_id"] == config["attempt_id"]
    return key, url, body, config


def test_queued_cancellation_and_stale_delivery(
    queued, evaluation_client, database_and_storage, monkeypatch
):
    key, url, body, first = queued
    factory, _ = database_and_storage
    client = evaluation_client
    monkeypatch.setattr(
        service, "train_autogluon", lambda **_: pytest.fail("Cancelled job ran")
    )
    assert client.post(url + "/train", json=body).status_code == 409
    assert (
        client.post(url + "/cancel", params={"attempt_id": str(uuid4())}).status_code
        == 409
    )
    for _ in range(2):
        assert client.post(url + "/cancel").json()["status"] == "cancelled"
    assert client.get(url + "/evaluation").json()["status"] == "cancelled"
    assert not work_once(factory)
    retry = client.post(url + "/train", json=body).json()
    assert retry["training_attempt_id"] != first["attempt_id"]
    service.train_run_background(factory, run_id=key, config=first)
    assert (
        client.post(
            url + "/cancel", params={"attempt_id": first["attempt_id"]}
        ).status_code
        == 409
    )
    older, newer = client.get(url + "/experiments").json()
    assert older["status"] == "cancelled" and older["started_at"] is None
    assert older["finished_at"] and newer["status"] == "queued"
    assert older["config"] == first
    assert newer["config"] == retry["training_config"]
    assert [e["status"] for e in older["events"]] == ["queued", "cancelled"]
    assert client.get(url).json()["status"] == "queued"


@pytest.mark.parametrize("phase", ["training", "evaluation"])
def test_cancellation_during_execution(
    phase, queued, evaluation_client, database_and_storage, monkeypatch
):
    _, url, _, config = queued
    factory, _ = database_and_storage
    client = evaluation_client
    paths = []

    def fit(**kw):
        output = kw["output_directory"]
        paths.append(output)
        (output / "model").mkdir(parents=True)
        if phase == "evaluation":
            kw["before_evaluation"]()
        assert client.post(url + "/cancel").json()["status"] == "cancelling"
        assert client.get(url + "/evaluation").json()["status"] == "pending"
        assert (
            client.post(url + "/train", json=valid_request().model_dump()).status_code
            == 409
        )
        if phase == "training":
            kw["before_evaluation"]()
            pytest.fail("Evaluation started after cancellation")
        raise TrainingError("A late adapter error cannot replace cancellation.")

    monkeypatch.setattr(service, "train_autogluon", fit)
    assert work_once(factory)
    assert not work_once(factory)
    assert len(paths) == 1 and not paths[0].exists()
    (job,) = client.get(url + "/experiments").json()
    assert job["status"] == "cancelled" and job["stage"] == phase
    assert (
        job["id"] == config["attempt_id"] and job["started_at"] and job["finished_at"]
    )
    assert [e["status"] for e in job["events"]][-2:] == ["cancelling", "cancelled"]
    assert client.get(url + "/evaluation").json()["status"] == "cancelled"
    assert client.get(url + "/artifacts").json() == []
    assert client.get(url).json()["leaderboard"] is None


def test_events_and_failure_audit_across_retry(
    queued, evaluation_client, database_and_storage, monkeypatch
):
    key, url, body, config = queued
    factory, storage = database_and_storage
    client = evaluation_client
    calls = []

    def fail(**kw):
        calls.append(kw["output_directory"])
        raise TrainingError("Safe failure")

    monkeypatch.setattr(service, "train_autogluon", fail)
    assert work_once(factory)
    assert not work_once(factory)
    assert len(calls) == 1
    assert client.post(url + "/cancel").status_code == 409
    assert client.post(url + "/train", json=body).status_code == 202
    old, new = client.get(url + "/experiments").json()
    assert old["id"] == config["attempt_id"] and old["error_message"] == "Safe failure"
    assert old["route"]["engine"] == "autogluon.tabular"
    assert new["status"] == "queued" and new["error_message"] is None
    all_events = client.get(url + "/events").json()
    assert all_events == old["events"] + new["events"]
    assert [e["status"] for e in all_events] == [
        "queued",
        "running",
        "running",
        "failed",
        "queued",
    ]
    assert client.get(url + "/events", params={"limit": 2}).json() == all_events[:2]
    assert (
        client.get(url + "/events", params={"after": all_events[1]["id"]}).json()
        == all_events[2:]
    )
    assert client.get(url + "/events?limit=0").status_code == 422
    other = create_run_with_dataset(factory, storage)
    assert client.get(f"/runs/{other}/events").json() == []
    assert client.get(f"/runs/{other}/experiments").json() == []
    for endpoint in ("events", "experiments"):
        assert client.get(f"/runs/{uuid4()}/{endpoint}").status_code == 404
    assert client.post(f"/runs/{uuid4()}/cancel").status_code == 404
    with factory.begin() as session:
        session.delete(session.get(Run, key))
    with factory() as session:
        assert not session.scalars(select(ExperimentEvent)).all()
        assert not session.scalars(select(Experiment)).all()


@pytest.mark.parametrize("cancel", [True, False])
def test_stale_worker_never_refits(
    queued, evaluation_client, database_and_storage, monkeypatch, cancel
):
    key, url, body, config = queued
    factory, _ = database_and_storage
    monkeypatch.setattr(
        service, "train_autogluon", lambda **_: pytest.fail("Repeated fit")
    )
    assert experiments.claim(factory, key, config)
    assert not experiments.claim(factory, key, config)
    assert not work_once(factory)
    assert experiments.recover_stale(factory) == 0
    if cancel:
        assert evaluation_client.post(url + "/cancel").status_code == 200
    with factory.begin() as session:
        job = session.get(Experiment, UUID(config["attempt_id"]))
        job.heartbeat_at = experiments.now() - timedelta(hours=1)
    assert experiments.recover_stale(factory) == 1
    assert experiments.recover_stale(factory) == 0
    assert evaluation_client.get(url).json()["status"] == (
        "cancelled" if cancel else "failed"
    )
    assert not work_once(factory)
    assert evaluation_client.post(url + "/train", json=body).status_code == 202
    service._update_run_failure(
        factory, key, UUID(config["attempt_id"]), "training", "Too late"
    )
    assert evaluation_client.get(url).json()["status"] == "queued"


def test_event_stream_progress_and_resume(
    queued, evaluation_client, database_and_storage
):
    key, url, _, _ = queued
    factory, _ = database_and_storage
    client = evaluation_client

    async def follow():
        stream = _event_stream(factory, key, 0, 1)
        first = await anext(stream)
        assert client.post(url + "/cancel").json()["status"] == "cancelled"
        return [first, *[frame async for frame in stream]]

    frames = asyncio.run(follow())
    expected = client.get(url + "/events").json()
    assert [json.loads(f.split("data: ")[1]) for f in frames] == expected
    headers = {"Accept": "text/event-stream", "Last-Event-ID": str(expected[0]["id"])}
    response = client.get(url + "/events?limit=1", headers=headers)
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.text == frames[1]
    assert (
        client.get(
            url + "/events", headers=headers | {"Last-Event-ID": "-1"}
        ).status_code
        == 422
    )


def test_local_restart_recovers_only_missed_jobs(tmp_path, monkeypatch):
    db = create_engine("sqlite:///" + (tmp_path / "recovery.db").as_posix())
    Base.metadata.create_all(db)
    factory = sessionmaker(db)
    monkeypatch.setattr(main.settings, "storage_dir", tmp_path)
    monkeypatch.setattr(main.settings, "database_url", str(db.url))
    monkeypatch.setattr(main.settings, "training_runner", "local")
    monkeypatch.setattr(main, "get_session_factory", lambda: factory)
    key = create_run_with_dataset(factory, tmp_path)
    started = Event()
    calls = []

    def fit(**kw):
        calls.append(kw["output_directory"])
        started.set()
        raise TrainingError("Recovered attempt")

    monkeypatch.setattr(service, "train_autogluon", fit)
    try:
        with factory() as session:
            request = valid_request().model_copy(update={"path_override": "gbdt"})
            run = service.queue_training(session, run_id=key, request=request)
            config = dict(run.training_config)
            job = session.get(Experiment, run.training_attempt_id)
            job.created_at = experiments.now() - timedelta(minutes=1)
            session.commit()
        db.dispose()
        with TestClient(main.app):
            assert started.wait(timeout=10)
        service.train_run_background(factory, run_id=key, config=config)
        assert len(calls) == 1
        with factory() as session:
            assert session.get(Run, key).error_message == "Recovered attempt"
    finally:
        db.dispose()


def test_concurrent_claims_and_submit(tmp_path, monkeypatch):
    engine = create_engine("sqlite:///" + (tmp_path / "races.db").as_posix())
    Base.metadata.create_all(engine)
    factory = sessionmaker(engine)
    monkeypatch.setattr(get_settings(), "storage_dir", tmp_path)
    key = create_run_with_dataset(factory, tmp_path)
    gate = Barrier(2, timeout=10)
    original = service.preview_route

    def preview(*a, **kw):
        r = original(*a, **kw)
        gate.wait()
        return r

    monkeypatch.setattr(service, "preview_route", preview)

    def submit():
        with factory() as session:
            try:
                run = service.queue_training(
                    session, run_id=key, request=valid_request()
                )
                return dict(run.training_config)
            except service.TrainingAlreadyStartedError:
                return None

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(submit) for _ in range(2)]
            configs = [f.result() for f in futures]
            assert configs.count(None) == 1
            config = next(c for c in configs if c)
            claims = [
                pool.submit(experiments.claim, factory, key, config) for _ in range(2)
            ]
            assert sorted(f.result() for f in claims) == [False, True]
        with factory() as session:
            assert len(experiments.history(session, key)) == 1
            assert [e.stage for e in experiments.events(session, key, 0, 20)] == [
                "queued",
                "preprocessing",
            ]
    finally:
        engine.dispose()
