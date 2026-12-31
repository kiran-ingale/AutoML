import json
from collections.abc import Generator
from pathlib import Path
from uuid import UUID, uuid4

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from backend.app.api import runs as runs_api
from backend.app.core.config import get_settings
from backend.app.core.db import get_db
from backend.app.main import app
from backend.app.models import Artifact, Run
from backend.app.pipeline.evaluation import EvaluationError, evaluate_models
from backend.app.pipeline.family_profile import family_signals
from backend.app.pipeline.gbdt_path import (
    TrainingError,
    TrainingResult,
    save_training_result,
)
from backend.app.pipeline.preprocessing import split_dataset
from backend.app.pipeline.profiling import profile_csv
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
    monkeypatch.setattr(get_settings(), "router_evidence_path", None)
    monkeypatch.setattr(get_settings(), "stage1_hybrid_path", None)
    monkeypatch.setattr(get_settings(), "tfm_evidence_path", None)
    monkeypatch.setattr(get_settings(), "tfm_selector_path", None)
    monkeypatch.setattr(get_settings(), "tfm_uncertainty_path", None)
    monkeypatch.setattr(get_settings(), "tfm_cost_path", None)
    monkeypatch.setattr(get_settings(), "portfolio_router_path", None)
    monkeypatch.setattr(
        training_service,
        "detect_router_capabilities",
        lambda: RouterCapabilities(
            tabpfn_available=False,
            tabicl_available=False,
            gpu_available=False,
        ),
    )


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


@pytest.mark.parametrize(
    "override,legacy_queued", [(None, False), ("tfm", False), (None, True)]
)
def test_selected_tfm_engine_is_dispatched_and_persisted(
    database_and_storage: tuple[sessionmaker[Session], Path],
    monkeypatch: pytest.MonkeyPatch,
    override,
    legacy_queued: bool,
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
            path_override=override,
        )
        run = queue_training(session, run_id=run_id, request=request)
        config = dict(run.training_config)
        if legacy_queued:
            route = dict(run.route)
            route.pop("tfm_engine_basis")
            run.route = {
                **route,
                "policy_version": "two_stage_v2",
                "eligible_tfms": ["tabpfn", "tabicl"],
                "stage_2": {
                    "engine": "tabpfn",
                    "pending": True,
                    "basis": "scale_policy",
                },
                "rationale": route["rationale"] + " This pick is provisional.",
            }
            session.commit()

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
        assert run.route["stage_1"]["path"] == "tfm"
        assert run.route["stage_2"] is None
        assert run.route["tfm_engine_basis"] == (
            "scale_policy" if legacy_queued else "only_eligible"
        )
        assert "provisional" not in run.route["rationale"]
        assert run.route["override"] == override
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


def test_preview_and_training_use_the_same_server_side_measurements(
    database_and_storage, evaluation_client, monkeypatch, tmp_path
):
    factory, storage = database_and_storage
    run_id = create_run_with_dataset(factory, storage)
    url = f"/runs/{run_id}"
    client = evaluation_client
    request = valid_request().model_dump()
    request["priority"] = "speed"
    path = tmp_path / "measurements.json"
    monkeypatch.setattr(get_settings(), "router_evidence_path", path)
    monkeypatch.setattr(
        training_service,
        "detect_router_capabilities",
        lambda: RouterCapabilities(
            True, True, False, tabpfn_ready=True, tabicl_ready=True
        ),
    )
    record = {
        "evidence_id": "test-latency",
        "validated": True,
        "objective": "end_to_end_latency",
        "metric": "accuracy",
        "hardware": "cpu",
        "task_type": "classification",
        "class_count": 2,
        "time_limit_seconds": 1,
        "test_size": 0.2,
        "training_rows_min": 10,
        "training_rows_max": 100,
        "feature_count_min": 1,
        "feature_count_max": 5,
        "tfm_engine": "tabpfn",
        "gbdt_value": 5.0,
        "tfm_value": 2.5,
    }
    for contents in ["bad JSON", json.dumps([{**record, "tfm_value": -1}])]:
        path.write_text(contents, encoding="utf-8")
        preview = client.post(url + "/route", json=request).json()
        assert preview["path"] == "gbdt"
        assert any("invalid" in x for x in preview["exclusions"])
    path.write_text(json.dumps([record]), encoding="utf-8")
    assert (
        client.post(
            url + "/route", json={**request, "performance_evidence": record}
        ).status_code
        == 422
    )
    preview = client.post(url + "/route", json=request).json()
    assert preview["stage_1"]["evidence_id"] == "test-latency"
    assert preview["measurement"] == record
    assert preview["engine"] == "tabpfn"
    assert preview["performance_evidence_used"] and preview["override"] is None
    untouched = client.get(url).json()
    assert untouched["route"] is None and untouched["training_config"] is None
    monkeypatch.setattr(runs_api, "train_run_background", lambda *args, **kwargs: None)
    queued = client.post(url + "/train", json=request)
    assert queued.status_code == 202
    assert queued.json()["route"] == preview
    path.write_text("[]", encoding="utf-8")
    assert client.get(url).json()["route"] == preview


def test_profiled_route_uses_only_training_rows_and_dispatches_one_family(
    database_and_storage,
    evaluation_client,
    monkeypatch,
    tmp_path,
):
    factory, storage = database_and_storage
    run_id = create_run_with_dataset(factory, storage)
    request = TrainingRequest(
        target_column="target",
        task_type="regression",
        random_state=19,
    )
    frame = pd.DataFrame(
        {
            "number": range(120),
            "target": [0 if i < 65 else 10 for i in range(120)],
        }
    )
    split = split_dataset(
        frame,
        target_column="target",
        task_type="regression",
        random_state=19,
    )
    signals = family_signals(split.X_train, split.y_train, classification=False)
    assert signals is not None
    data = frame.to_csv(index=False).encode()
    with factory() as session:
        run = session.get(Run, run_id)
        run.profile = profile_csv(data)
        dataset_file = storage / run.dataset_pointer
        session.commit()
    dataset_file.write_bytes(data)
    record = {
        "evidence_id": "offline-pair",
        "validated": True,
        "objective": "predictive_quality",
        "task_type": "regression",
        "metric": "root_mean_squared_error",
        "hardware": "cpu",
        "time_limit_seconds": 60,
        "test_size": 0.2,
        "training_rows_min": 60,
        "training_rows_max": 150,
        "feature_count_min": 1,
        "feature_count_max": 2,
        "tfm_engine": "tabpfn",
        "gbdt_value": 1.0,
        "tfm_value": 2.0,
        "profile_version": "training_signals_v1",
        "signals": signals.model_dump(),
    }
    path = tmp_path / "profiled-evidence.json"
    path.write_text(
        json.dumps(
            [
                {
                    **record,
                    "dataset_group": group,
                    "tfm_value": 1.005 if group == "c" else 2.0,
                }
                for group in "abc"
            ]
        )
    )
    monkeypatch.setattr(get_settings(), "router_evidence_path", path)
    monkeypatch.setattr(
        training_service,
        "detect_router_capabilities",
        lambda: RouterCapabilities(
            True, True, False, tabpfn_ready=True, tabicl_ready=True
        ),
    )
    calls = []

    def train_once(**kwargs):
        calls.append(kwargs["prepared"].y_train.tolist())
        raise TrainingError("Stop after checking dispatch")

    monkeypatch.setattr(training_service, "train_autogluon", train_once)
    monkeypatch.setattr(
        training_service, "train_tfm", lambda **_: pytest.fail("TFM ran")
    )
    url = f"/runs/{run_id}"
    body = request.model_dump(mode="json")
    first = evaluation_client.post(url + "/route", json=body)
    assert first.status_code == 200
    decision = first.json()
    assert decision["path"] == "gbdt"
    assert decision["training_signals"] == signals.model_dump()
    assert decision["stage_1"]["evidence_groups"] == ["a", "b"]
    assert not calls

    # Regression splitting is independent of the target values.
    frame.loc[split.y_test.index, "target"] = 999
    frame.to_csv(dataset_file, index=False)
    queued = evaluation_client.post(url + "/train", json=body)
    assert queued.status_code == 202
    assert queued.json()["route"] == decision
    assert calls == [split.y_train.tolist()]


def test_preview_rechecks_readiness_at_training_and_rejects_forced_unready_tfm(
    database_and_storage, evaluation_client, monkeypatch
):
    factory, storage = database_and_storage
    url = f"/runs/{create_run_with_dataset(factory, storage)}"
    client = evaluation_client
    request = valid_request().model_dump()
    assert client.post(f"/runs/{uuid4()}/route", json=request).status_code == 404
    assert (
        client.post(
            url + "/route", json={**request, "path_override": "tfm"}
        ).status_code
        == 422
    )
    monkeypatch.setattr(
        training_service,
        "detect_router_capabilities",
        lambda: RouterCapabilities(True, False, False, tabpfn_ready=True),
    )
    assert client.post(url + "/route", json=request).json()["path"] == "tfm"
    monkeypatch.setattr(
        training_service,
        "detect_router_capabilities",
        lambda: RouterCapabilities(True, False, False),
    )
    monkeypatch.setattr(runs_api, "train_run_background", lambda *args, **kwargs: None)
    queued = client.post(url + "/train", json=request).json()
    assert queued["route"]["stage_1"]["path"] == "gbdt"
    assert queued["route"]["stage_2"] is None
    assert queued["training_config"]["engine"] == "autogluon.tabular"


@pytest.mark.parametrize(
    ("with_signals", "learned"),
    [
        (False, None),
        (True, None),
        (True, "cpu_rmse_ridge_v1"),
        (True, "cpu_rmse_ridge_v2"),
    ],
)
def test_offline_stage2_selects_tabicl_and_fits_only_once(
    database_and_storage,
    evaluation_client,
    monkeypatch,
    tmp_path,
    with_signals,
    learned,
):
    factory, storage = database_and_storage
    run_id = create_run_with_dataset(factory, storage)
    frame = pd.DataFrame({"x": range(500), "target": list(range(500))})
    data = frame.to_csv(index=False).encode()
    with factory() as session:
        run = session.get(Run, run_id)
        run.profile = profile_csv(data)
        (storage / run.dataset_pointer).write_bytes(data)
        session.commit()
    record = {
        "version": "tabpfn3_tabiclv2_v1",
        "validated": True,
        "hardware": "cpu",
        "metric": "root_mean_squared_error",
        "profile": {
            "training_rows": 400,
            "feature_count": 1,
            "categorical_fraction": 0.0,
            "high_cardinality_fraction": 0.0,
            "missing_fraction": 0.0,
            "class_count": None,
            "class_balance": None,
        },
        "tabpfn_value": 2.0,
        "tabicl_value": 1.0,
        "tie_tolerance": 0.01,
    }
    evidence = tmp_path / "offline-engines.json"
    records = [{**record, "dataset_id": name} for name in "abc"]
    if with_signals:
        signals = {
            "numeric_nonlinear_gain": 0.0,
            "numeric_linear_signal": 1.0,
            "categorical_signal": 0.0,
            "categorical_fraction": 0.0,
        }
        for item in records:
            item["signals"] = signals
        records[2].update(
            tabpfn_value=1.0,
            tabicl_value=2.0,
            signals={**signals, "numeric_linear_signal": 0.81},
        )
        records.extend(
            [
                {
                    **record,
                    "dataset_id": "shape_only",
                    "tabpfn_value": 1.0,
                    "tabicl_value": 2.0,
                },
                {
                    **record,
                    "dataset_id": "weak_linear_signal",
                    "tabpfn_value": 1.0,
                    "tabicl_value": 2.0,
                    "signals": {**signals, "numeric_linear_signal": 0.0},
                },
            ]
        )
    evidence.write_text(json.dumps(records))
    monkeypatch.setattr(get_settings(), "tfm_evidence_path", evidence)
    if learned:
        selector_file = tmp_path / "learned-selector.json"
        artifact = {
            "version": learned,
            "intercept": 0.25,
            "coefficients": [0.0] * (6 if learned == "cpu_rmse_ridge_v2" else 4),
            "overprediction_allowance": 0.05,
            "groups": [
                {"dataset_id": name, "profile": record["profile"], "signals": signals}
                for name in "abcdef"
            ],
        }
        selector_file.write_text(json.dumps(artifact))
        monkeypatch.setattr(get_settings(), "tfm_selector_path", selector_file)
    monkeypatch.setattr(
        training_service,
        "detect_router_capabilities",
        lambda: RouterCapabilities(
            True, True, False, tabpfn_ready=True, tabicl_ready=True
        ),
    )
    calls = []

    def train(**kwargs):
        calls.append(kwargs["engine"])
        raise TrainingError("Stop after checking one-fit dispatch")

    monkeypatch.setattr(training_service, "train_tfm", train)
    monkeypatch.setattr(
        training_service, "train_autogluon", lambda **_: pytest.fail("AutoGluon ran")
    )
    url = f"/runs/{run_id}"
    request = {
        "target_column": "target",
        "task_type": "regression",
        "hardware_constraint": "cpu_only",
    }
    if learned:
        selector_file.write_text(json.dumps({**artifact, "intercept": 0.055}))
        uncertain = evaluation_client.post(url + "/route", json=request).json()
        assert uncertain["engine"] == "tabpfn"
        assert uncertain["tfm_engine_basis"] == "scale_policy"
        assert not calls
        selector_file.write_text(json.dumps(artifact))
    elif with_signals:
        evidence.write_text(
            json.dumps(
                records
                + [
                    {
                        **records[0],
                        "dataset_id": f"opposing_{index}",
                        "tabpfn_value": 1.0,
                        "tabicl_value": 2.0,
                    }
                    for index in range(2)
                ]
            )
        )
        conflict = evaluation_client.post(url + "/route", json=request).json()
        assert conflict["engine"] == "tabpfn"
        assert conflict["tfm_engine_basis"] == "scale_policy"
        evidence.write_text(json.dumps(records))
    preview = evaluation_client.post(url + "/route", json=request).json()
    assert preview["stage_2"]["matched_datasets"] == list(
        "abcdef" if learned else "abc"
    )
    assert preview["tfm_engine_basis"] == "offline_tfm_evidence"
    assert preview["engine"] == "tabicl" and not calls
    queued = evaluation_client.post(url + "/train", json=request)
    assert queued.status_code == 202
    assert queued.json()["route"] == preview
    assert calls == ["tabicl"]


@pytest.mark.parametrize(
    ("benefit", "engine", "basis"),
    [
        (0.09, "autogluon.tabular", "hybrid_regression"),
        (-0.09, "tabpfn", "hybrid_regression"),
        (0.01, "tabpfn", "accuracy_profile_rule"),
    ],
)
def test_hybrid_preview_and_single_dispatch(
    database_and_storage,
    evaluation_client,
    monkeypatch,
    tmp_path,
    benefit,
    engine,
    basis,
):
    import importlib.metadata

    from backend.app.pipeline.portfolio_router import FEATURE_NAMES, portfolio_features
    from backend.app.pipeline.stage1_hybrid_training import Corpus, Observation, train

    factory, storage = database_and_storage
    run_id = create_run_with_dataset(factory, storage)
    frame = pd.DataFrame({"number": range(500), "target": [i % 31 for i in range(500)]})
    split = split_dataset(frame, target_column="target", task_type="regression")
    x = portfolio_features(split.X_train, split.y_train, "regression")
    corpus = Corpus(
        feature_names=FEATURE_NAMES,
        hardware="cpu",
        tfm_engine="tabpfn",
        search_seconds=60,
        test_size=0.2,
        package_versions={
            k: importlib.metadata.version(k) for k in ("tabpfn", "autogluon.tabular")
        },
        observations=tuple(
            Observation(
                source=f"fixture-{i}", task="regression", features=x, benefit=benefit
            )
            for i in range(10)
        ),
    )
    artifact = train(corpus)
    path = tmp_path / "hybrid.json"
    path.write_text(artifact.model_dump_json())
    with factory() as session:
        run = session.get(Run, run_id)
        raw = frame.to_csv(index=False).encode()
        run.profile = profile_csv(raw)
        dataset = storage / run.dataset_pointer
        dataset.write_bytes(raw)
        session.commit()

    def training_only(X, y, task):
        pd.testing.assert_frame_equal(X, split.X_train)
        pd.testing.assert_series_equal(y, split.y_train)
        return portfolio_features(X, y, task)

    calls = []

    def fit(**kwargs):
        calls.append(kwargs.get("engine", "autogluon.tabular"))
        raise TrainingError("Stop after the selected adapter")

    monkeypatch.setattr(
        training_service,
        "detect_router_capabilities",
        lambda: RouterCapabilities(
            True, True, False, tabpfn_ready=True, tabicl_ready=True
        ),
    )
    monkeypatch.setattr(training_service, "portfolio_features", training_only)
    monkeypatch.setattr(training_service, "train_autogluon", fit)
    monkeypatch.setattr(training_service, "train_tfm", fit)
    url = f"/runs/{run_id}"
    body = {
        "target_column": "target",
        "task_type": "regression",
        "hardware_constraint": "cpu_only",
    }
    baseline = evaluation_client.post(url + "/route", json=body).json()
    assert baseline["engine"] == "tabpfn" and baseline["hybrid"] is None
    monkeypatch.setattr(get_settings(), "stage1_hybrid_path", path)
    decision = evaluation_client.post(url + "/route", json=body).json()
    assert decision["engine"] == engine and decision["selection_basis"] == basis
    assert decision["hybrid"]["estimate"] == pytest.approx(benefit)
    assert decision["hybrid"]["rule_path"] == "tfm"
    assert decision["hybrid"]["model_id"] == artifact.model_id
    assert decision["performance_evidence_used"] == (basis == "hybrid_regression")
    assert decision["tfm_engine_basis"] == (
        "scale_policy" if engine == "tabpfn" else None
    )
    assert not calls
    frame.loc[split.y_test.index, "target"] = 999999
    frame.to_csv(dataset, index=False)
    queued = evaluation_client.post(url + "/train", json=body)
    assert queued.status_code == 202 and queued.json()["route"] == decision
    assert calls == [engine]


@pytest.mark.parametrize("selected_engine", ["autogluon.tabular", "tabpfn", "tabicl"])
def test_joint_portfolio_uses_training_partition_and_dispatches_one_family(
    database_and_storage,
    evaluation_client,
    monkeypatch,
    tmp_path,
    selected_engine,
):
    import importlib.metadata

    from backend.app.pipeline.portfolio_router import (
        PortfolioArtifact,
        TaskPortfolio,
        portfolio_features,
    )

    factory, storage = database_and_storage
    run_id = create_run_with_dataset(factory, storage)
    frame = pd.DataFrame({"number": range(500), "target": [i % 31 for i in range(500)]})
    raw = frame.to_csv(index=False).encode()
    split = split_dataset(frame, target_column="target", task_type="regression")
    features = portfolio_features(split.X_train, split.y_train, "regression")

    def training_only_features(X, y, task):
        pd.testing.assert_frame_equal(X, split.X_train)
        pd.testing.assert_series_equal(y, split.y_train)
        return portfolio_features(X, y, task)

    monkeypatch.setattr(training_service, "portfolio_features", training_only_features)
    model = TaskPortfolio(
        kind="prior",
        dataset_ids=tuple(f"group-{i}" for i in range(8)),
        features=tuple(features for _ in range(8)),
        losses=tuple(
            tuple(
                0.0 if e == selected_engine else 0.1
                for e in ("autogluon.tabular", "tabpfn", "tabicl")
            )
            for _ in range(8)
        ),
    )
    artifact = PortfolioArtifact(
        version="joint_cpu_v1",
        model_id="fixture-joint",
        test_size=0.2,
        autogluon_seconds=60,
        models={"regression": model},
        package_versions={
            p: importlib.metadata.version(p)
            for p in ("autogluon.tabular", "tabpfn", "tabicl")
        },
    )
    path = tmp_path / "portfolio.json"
    path.write_text(artifact.model_dump_json())
    monkeypatch.setattr(get_settings(), "portfolio_router_path", path)
    monkeypatch.setattr(
        training_service,
        "detect_router_capabilities",
        lambda: RouterCapabilities(
            True, True, False, tabpfn_ready=True, tabicl_ready=True
        ),
    )
    with factory() as session:
        run = session.get(Run, run_id)
        run.profile = profile_csv(raw)
        dataset_file = storage / run.dataset_pointer
        dataset_file.write_bytes(raw)
        session.commit()
    calls = []

    def fit(**kwargs):
        calls.append("autogluon.tabular")
        raise TrainingError("Stop after verifying dispatch")

    def fit_tfm(**kwargs):
        calls.append(kwargs["engine"])
        raise TrainingError("Stop after verifying dispatch")

    monkeypatch.setattr(training_service, "train_autogluon", fit)
    monkeypatch.setattr(training_service, "train_tfm", fit_tfm)
    url = f"/runs/{run_id}"
    body = {
        "target_column": "target",
        "task_type": "regression",
        "hardware_constraint": "cpu_only",
    }
    decision = evaluation_client.post(url + "/route", json=body).json()
    assert decision["engine"] == selected_engine
    assert decision["path"] == (
        "gbdt" if selected_engine == "autogluon.tabular" else "tfm"
    )
    assert decision["portfolio"]["model_id"] == "fixture-joint" and not calls
    forced = evaluation_client.post(
        url + "/route", json={**body, "path_override": "tfm"}
    ).json()
    assert (
        forced["path"] == "tfm"
        and forced["engine"]
        == ("tabpfn" if selected_engine == "autogluon.tabular" else selected_engine)
        and not calls
    )
    # Regression splitting is target-independent. Test-only changes cannot alter routing.
    frame.loc[split.y_test.index, "target"] = 999999
    frame.to_csv(dataset_file, index=False)
    queued = evaluation_client.post(url + "/train", json=body)
    assert queued.status_code == 202 and queued.json()["route"] == decision
    assert calls == [selected_engine]


@pytest.mark.parametrize(
    ("mean", "expected"), [(0.04, "tabicl"), (-0.04, "tabpfn"), (0.0, "tabpfn")]
)
@pytest.mark.parametrize("selector_type", ["uncertainty", "cost"])
def test_uncertain_stage2_profiles_only_training_rows_and_queues_one_fit(
    database_and_storage,
    evaluation_client,
    monkeypatch,
    tmp_path,
    mean,
    expected,
    selector_type,
):
    from backend.app.pipeline import stage2_uncertainty as selector
    from backend.tests.test_stage2_uncertainty import model_fixture

    factory, storage = database_and_storage
    run_id = create_run_with_dataset(factory, storage)
    frame = pd.DataFrame({"number": range(500), "target": [i % 31 for i in range(500)]})
    split = split_dataset(frame, target_column="target", task_type="regression")
    features = selector.training_features(split.X_train, split.y_train, "regression")
    model = model_fixture(features, mean)
    monkeypatch.setattr(selector, "adapter_signature", lambda: "a" * 64)
    artifact = selector.UncertaintyArtifact(
        version="cpu_tfm_uncertainty_v1",
        model_id="stage2-fixture",
        adapter_signature="a" * 64,
        test_size=0.2,
        models={"regression": model},
    )
    path = tmp_path / "uncertainty.json"
    path.write_text(artifact.model_dump_json())
    monkeypatch.setattr(get_settings(), "tfm_uncertainty_path", path)
    if selector_type == "cost":
        from backend.app.pipeline import stage2_cost
        from backend.app.pipeline.stage2_rich_features import RICH_NAMES, rich_features
        from backend.tests.test_stage2_cost import constant_model

        cost_features = rich_features(split.X_train, split.y_train, "regression")
        cost_model = constant_model(cost_features, (max(mean, 0.0), max(-mean, 0.0)))
        cost_artifact = stage2_cost.CostArtifact(
            version="cpu_stage2_cost_v1",
            model_id="stage2-fixture",
            adapter_signature="a" * 64,
            test_size=0.2,
            feature_names=RICH_NAMES,
            models={"regression": cost_model},
        )
        path = tmp_path / "cost.json"
        path.write_text(cost_artifact.model_dump_json())
        monkeypatch.setattr(get_settings(), "tfm_cost_path", path)
        monkeypatch.setattr(stage2_cost, "adapter_signature", lambda: "a" * 64)
    monkeypatch.setattr(
        training_service,
        "detect_router_capabilities",
        lambda: RouterCapabilities(
            True, True, False, tabpfn_ready=True, tabicl_ready=True
        ),
    )

    def training_only(X, y, task):
        pd.testing.assert_frame_equal(X, split.X_train)
        pd.testing.assert_series_equal(y, split.y_train)
        return (
            rich_features(X, y, task)
            if selector_type == "cost"
            else selector.training_features(X, y, task)
        )

    monkeypatch.setattr(training_service, "uncertainty_features", training_only)
    if selector_type == "cost":
        monkeypatch.setattr(training_service, "rich_features", training_only)
    with factory() as session:
        run = session.get(Run, run_id)
        raw = frame.to_csv(index=False).encode()
        run.profile = profile_csv(raw)
        dataset = storage / run.dataset_pointer
        dataset.write_bytes(raw)
        session.commit()
    calls = []

    def fit(**kwargs):
        calls.append(kwargs["engine"])
        raise TrainingError("Stop after verifying one selected engine")

    monkeypatch.setattr(training_service, "train_tfm", fit)
    monkeypatch.setattr(
        training_service,
        "train_autogluon",
        lambda **_: pytest.fail("Unexpected family fit"),
    )
    url = f"/runs/{run_id}"
    body = {
        "target_column": "target",
        "task_type": "regression",
        "hardware_constraint": "cpu_only",
    }
    decision = evaluation_client.post(url + "/route", json=body).json()
    assert decision["engine"] == expected and not calls
    assert "stage2-fixture" in decision["stage_2"]["rationale"]
    assert decision["performance_evidence_used"] == (
        mean != 0 or selector_type == "cost"
    )
    # Metrics outside the new selector's scope retain reviewed legacy evidence.
    with monkeypatch.context() as outside_scope:
        outside_scope.setattr(
            get_settings(), "tfm_evidence_path", tmp_path / "reviewed.json"
        )
        outside_scope.setattr(
            training_service,
            "offline_tfm_choice",
            lambda *_, **__: (
                "tabicl",
                ("reviewed",),
                "Reviewed MAE evidence retained",
            ),
        )
        outside_scope.setattr(
            training_service,
            "uncertainty_features",
            lambda *_: pytest.fail(
                "Uncertainty profile computed outside its metric scope"
            ),
        )
        legacy = evaluation_client.post(
            url + "/route", json={**body, "evaluation_metric": "mean_absolute_error"}
        ).json()
        assert legacy["engine"] == "tabicl" and "Reviewed MAE" in legacy["rationale"]
        assert not calls
    frame.loc[split.y_test.index, "target"] = 999999
    frame.to_csv(dataset, index=False)
    queued = evaluation_client.post(url + "/train", json=body)
    assert queued.status_code == 202 and queued.json()["route"] == decision
    assert calls == [expected]
