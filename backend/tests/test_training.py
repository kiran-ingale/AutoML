import json
from collections.abc import Generator
from pathlib import Path
from uuid import UUID, uuid4

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from backend.app.api import runs as runs_api
from backend.app.core.config import get_settings
from backend.app.core.db import get_db
from backend.app.main import app
from backend.app.models import Artifact, Base, Run
from backend.app.pipeline.evaluation import EvaluationError, evaluate_models
from backend.app.pipeline.gbdt_path import (
    TrainingError,
    TrainingResult,
    save_training_result,
)
from backend.app.pipeline.router import RouterCapabilities
from backend.app.schemas.training import TrainingRequest
from backend.app.services import training as training_service
from backend.app.services.training import (
    TrainingAlreadyStartedError,
    queue_training,
    train_run_background,
)


@pytest.fixture(autouse=True)
def disable_tfms_for_training_service_tests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        training_service,
        "detect_router_capabilities",
        lambda: RouterCapabilities(
            tabpfn_available=False,
            tabicl_available=False,
            gpu_available=False,
        ),
    )


@pytest.fixture
def database_and_storage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[tuple[sessionmaker[Session], Path], None, None]:
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def enable_foreign_keys(connection, record) -> None:
        del record
        cursor = connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine, expire_on_commit=False)
    storage_dir = tmp_path / "storage"
    monkeypatch.setattr(get_settings(), "storage_dir", storage_dir)
    try:
        yield session_factory, storage_dir
    finally:
        engine.dispose()


def create_run_with_dataset(
    session_factory: sessionmaker[Session],
    storage_dir: Path,
) -> UUID:
    run_id = uuid4()
    relative_pointer = f"runs/{run_id}/dataset.csv"
    dataset_path = storage_dir / relative_pointer
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "number": list(range(20)),
            "category": ["a", "b"] * 10,
            "target": ["yes", "no"] * 10,
        }
    ).to_csv(dataset_path, index=False)
    with session_factory() as session:
        session.add(
            Run(
                id=run_id,
                dataset_pointer=relative_pointer,
                status="queued",
                profile={
                    "rows": 20,
                    "columns_count": 3,
                    "columns": [
                        {
                            "name": "number",
                            "dtype": "int64",
                            "missing_count": 0,
                            "missing_percent": 0,
                            "cardinality": 20,
                        },
                        {
                            "name": "category",
                            "dtype": "object",
                            "missing_count": 0,
                            "missing_percent": 0,
                            "cardinality": 2,
                        },
                        {
                            "name": "target",
                            "dtype": "object",
                            "missing_count": 0,
                            "missing_percent": 0,
                            "cardinality": 2,
                        },
                    ],
                    "duplicate_rows": 0,
                    "target_column_guess": "target",
                    "target_guess_method": "last_column_heuristic_requires_user_confirmation",
                    "class_imbalance_ratio": 1.0,
                    "warnings": [],
                },
            )
        )
        session.commit()
    return run_id


def valid_request() -> TrainingRequest:
    return TrainingRequest(
        target_column="target",
        task_type="classification",
        time_limit_seconds=1,
    )


def test_queue_training_persists_configuration_and_rejects_duplicate(
    database_and_storage: tuple[sessionmaker[Session], Path],
) -> None:
    session_factory, storage_dir = database_and_storage
    run_id = create_run_with_dataset(session_factory, storage_dir)

    with session_factory() as session:
        queued = queue_training(session, run_id=run_id, request=valid_request())
        assert queued.status == "queued"
        assert queued.training_config["engine"] == "autogluon.tabular"
        assert queued.training_config["target_column"] == "target"

        with pytest.raises(TrainingAlreadyStartedError):
            queue_training(session, run_id=run_id, request=valid_request())


def test_background_training_persists_success_and_artifacts(
    database_and_storage: tuple[sessionmaker[Session], Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session_factory, storage_dir = database_and_storage
    run_id = create_run_with_dataset(session_factory, storage_dir)
    with session_factory() as session:
        run = queue_training(session, run_id=run_id, request=valid_request())
        config = dict(run.training_config)

    def fake_train_autogluon(**kwargs) -> TrainingResult:
        model_path = kwargs["output_directory"] / "model"
        model_path.mkdir(parents=True)
        (model_path / "predictor.txt").write_text("mock model", encoding="utf-8")
        prepared = kwargs["prepared"]
        evaluation = evaluate_models(
            prepared,
            selected_model="MockModel",
            primary_metric="accuracy",
            predictions={"MockModel": ["yes"] * len(prepared.y_validation)},
        )
        return save_training_result(kwargs["output_directory"], evaluation)

    monkeypatch.setattr(training_service, "train_autogluon", fake_train_autogluon)
    train_run_background(session_factory, run_id=run_id, config=config)

    with session_factory() as session:
        run = session.get(Run, run_id)
        assert run is not None
        assert run.status == "succeeded"
        assert run.route["path"] == "gbdt"
        assert run.route["engine"] == "autogluon.tabular"
        assert run.route["best_model"] == "MockModel"
        assert run.route["evaluation_metric"] == "accuracy"
        assert "rationale" in run.route
        assert run.leaderboard[0]["model"] == "MockModel"
        assert run.leaderboard[0]["score_test"] == 0.5
        assert run.preprocessing["target_column"] == "target"
        artifacts = session.query(Artifact).filter_by(run_id=run_id).all()
        assert {artifact.type for artifact in artifacts} == {
            "model",
            "leaderboard",
            "evaluation",
        }
        assert all(
            (storage_dir / artifact.storage_path).exists() for artifact in artifacts
        )


def test_selected_tfm_engine_is_dispatched_and_persisted(
    database_and_storage: tuple[sessionmaker[Session], Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session_factory, storage_dir = database_and_storage
    run_id = create_run_with_dataset(session_factory, storage_dir)
    monkeypatch.setattr(
        training_service,
        "detect_router_capabilities",
        lambda: RouterCapabilities(True, True, False, None, True, True),
    )
    with session_factory() as session:
        request = TrainingRequest(
            target_column="target",
            task_type="classification",
            path_override="tfm",
        )
        run = queue_training(session, run_id=run_id, request=request)
        config = dict(run.training_config)

    calls: dict[str, object] = {}

    def fake_train_tfm(**kwargs) -> TrainingResult:
        calls.update(kwargs)
        model_path = kwargs["output_directory"] / "model"
        model_path.mkdir(parents=True)
        (model_path / "predictor.joblib").write_text("mock model", encoding="utf-8")
        prepared = kwargs["prepared"]
        evaluation = evaluate_models(
            prepared,
            selected_model="MockTabPFN",
            primary_metric="accuracy",
            predictions={"MockTabPFN": ["yes"] * len(prepared.y_validation)},
        )
        return save_training_result(kwargs["output_directory"], evaluation)

    monkeypatch.setattr(training_service, "train_tfm", fake_train_tfm)
    train_run_background(session_factory, run_id=run_id, config=config)

    assert calls["engine"] == "tabpfn"
    assert calls["device"] == "cpu"
    with session_factory() as session:
        run = session.get(Run, run_id)
        assert run is not None
        assert run.status == "succeeded"
        assert run.route["path"] == "tfm"
        assert run.route["engine"] == "tabpfn"
        assert run.route["best_model"] == "MockTabPFN"
        artifacts = session.query(Artifact).filter_by(run_id=run_id).all()
        assert {artifact.type for artifact in artifacts} == {
            "model",
            "leaderboard",
            "evaluation",
        }
        assert all(
            (storage_dir / artifact.storage_path).exists() for artifact in artifacts
        )


def test_background_training_failure_is_persisted_and_retryable(
    database_and_storage: tuple[sessionmaker[Session], Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session_factory, storage_dir = database_and_storage
    run_id = create_run_with_dataset(session_factory, storage_dir)
    with session_factory() as session:
        run = queue_training(session, run_id=run_id, request=valid_request())
        config = dict(run.training_config)

    def fail_training(**kwargs) -> TrainingResult:
        del kwargs
        raise TrainingError("Training failed safely.")

    monkeypatch.setattr(training_service, "train_autogluon", fail_training)

    train_run_background(session_factory, run_id=run_id, config=config)

    with session_factory() as session:
        run = session.get(Run, run_id)
        assert run is not None
        assert run.status == "failed"
        assert run.error_stage == "training"
        assert run.error_message == "Training failed safely."
        retried = queue_training(session, run_id=run_id, request=valid_request())
        assert retried.status == "queued"
        assert retried.training_config["attempt_id"] != config["attempt_id"]


def test_training_endpoints_queue_run_and_return_artifacts(
    database_and_storage: tuple[sessionmaker[Session], Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session_factory, storage_dir = database_and_storage
    run_id = create_run_with_dataset(session_factory, storage_dir)

    def override_get_db() -> Generator[Session, None, None]:
        with session_factory() as session:
            yield session

    def skip_background_task(*args, **kwargs) -> None:
        del args, kwargs

    monkeypatch.setattr(runs_api, "get_session_factory", lambda: session_factory)
    monkeypatch.setattr(runs_api, "train_run_background", skip_background_task)
    app.dependency_overrides[get_db] = override_get_db
    try:
        client = TestClient(app)
        response = client.post(
            f"/runs/{run_id}/train",
            json={
                "target_column": "target",
                "task_type": "classification",
                "time_limit_seconds": 1,
            },
        )
        assert response.status_code == 202
        assert response.json()["status"] == "queued"
        assert (
            client.get(f"/runs/{run_id}").json()["training_config"]["target_column"]
            == "target"
        )
        assert client.get(f"/runs/{run_id}/artifacts").json() == []
        assert (
            client.post(
                f"/runs/{run_id}/train",
                json={"target_column": "target", "task_type": "classification"},
            ).status_code
            == 409
        )
    finally:
        app.dependency_overrides.clear()


def test_training_request_rejects_metric_for_wrong_task() -> None:
    response = TestClient(app).post(
        f"/runs/{uuid4()}/train",
        json={
            "target_column": "target",
            "task_type": "classification",
            "evaluation_metric": "root_mean_squared_error",
        },
    )

    assert response.status_code == 422


@pytest.fixture
def evaluation_client(database_and_storage, monkeypatch):
    factory, _ = database_and_storage

    def override_db():
        with factory() as session:
            yield session

    monkeypatch.setitem(app.dependency_overrides, get_db, override_db)
    monkeypatch.setattr(runs_api, "get_session_factory", lambda: factory)
    with TestClient(app) as client:
        yield client


def test_evaluation_api_tracks_attempt_and_rejects_mismatched_artifacts(
    database_and_storage, evaluation_client, monkeypatch
):
    factory, storage = database_and_storage
    client = evaluation_client
    assert client.get(f"/runs/{uuid4()}/evaluation").status_code == 404
    run_id = create_run_with_dataset(factory, storage)
    url = f"/runs/{run_id}"
    assert client.get(url + "/evaluation").json()["status"] == "unavailable"
    with factory() as session:
        run = queue_training(session, run_id=run_id, request=valid_request())
        config = dict(run.training_config)
    pending = client.get(url + "/evaluation").json()
    assert pending["status"] == "pending"
    assert pending["attempt_id"] == config["attempt_id"]

    def fake_train(**kwargs):
        (kwargs["output_directory"] / "model").mkdir(parents=True)
        data = kwargs["prepared"]
        return save_training_result(
            kwargs["output_directory"],
            evaluate_models(
                data,
                selected_model="mock",
                primary_metric="accuracy",
                predictions={"mock": ["yes"] * len(data.y_validation)},
            ),
        )

    monkeypatch.setattr(training_service, "train_autogluon", fake_train)
    train_run_background(factory, run_id=run_id, config=config)
    payload = client.get(url + "/evaluation").json()
    assert payload["status"] == "completed"
    evaluation = payload["evaluation"]
    assert evaluation["run_id"] == str(run_id)
    assert evaluation["attempt_id"] == config["attempt_id"]
    assert evaluation["engine"] == "autogluon.tabular"
    result = evaluation["result"]
    assert result["selected_model"] == "mock"
    assert result["split"]["partition"] == "final_test"
    assert result["split"]["test_rows"] == 4
    assert result["split"]["training_rows"] == 16
    assert result["split"]["random_state"] == 42
    assert result["split"]["method"] == "stratified"
    assert len(result["split"]["row_indices_sha256"]) == 64
    assert result["leaderboard"][0]["metrics"]["accuracy"]["value"] == 0.5
    artifacts = client.get(url + "/artifacts").json()
    path = storage / next(
        a["storage_path"] for a in artifacts if a["type"] == "evaluation"
    )
    assert path.parent.name == config["attempt_id"]
    assert json.loads(path.read_text(encoding="utf-8")) == evaluation
    for field in ("attempt_id", "run_id"):
        path.write_text(
            json.dumps({**evaluation, field: str(uuid4())}), encoding="utf-8"
        )
        rejected = client.get(url + "/evaluation").json()
        assert rejected["status"] == "unavailable" and rejected["evaluation"] is None
    path.write_text("{broken", encoding="utf-8")
    assert client.get(url + "/evaluation").json()["status"] == "unavailable"
    path.unlink()
    assert client.get(url + "/evaluation").json()["status"] == "unavailable"


def test_evaluation_failure_keeps_model_and_retry_has_new_pending_state(
    database_and_storage, evaluation_client, monkeypatch
):
    factory, storage = database_and_storage
    run_id = create_run_with_dataset(factory, storage)
    url = f"/runs/{run_id}"

    def fail_evaluation(**kwargs):
        model = kwargs["output_directory"] / "model"
        model.mkdir(parents=True)
        (model / "model.bin").write_bytes(b"trained")
        raise EvaluationError("No matching predictions.")

    monkeypatch.setattr(training_service, "train_autogluon", fail_evaluation)
    client = evaluation_client
    queued = client.post(url + "/train", json=valid_request().model_dump())
    assert queued.status_code == 202
    response = client.get(url + "/evaluation").json()
    assert response["status"] == "failed"
    assert response["detail"] == "No matching predictions."
    assert client.get(url).json()["error_stage"] == "evaluation"
    artifacts = client.get(url + "/artifacts").json()
    assert [a["type"] for a in artifacts] == ["model"]
    assert (storage / artifacts[0]["storage_path"] / "model.bin").is_file()
    with factory() as session:
        queue_training(session, run_id=run_id, request=valid_request())
    retry = client.get(url + "/evaluation").json()
    assert retry["attempt_id"] != response["attempt_id"]
    assert retry["status"] == "pending"
    assert retry["evaluation"] is None
