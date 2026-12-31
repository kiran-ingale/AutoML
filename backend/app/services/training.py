import logging
import shutil
from functools import lru_cache
from typing import Any
from uuid import UUID, uuid4

from pydantic import TypeAdapter, ValidationError
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from backend.app.core.config import get_settings
from backend.app.models import Artifact, Experiment, Run
from backend.app.pipeline.evaluation import EvaluationError
from backend.app.pipeline.family_profile import family_signals
from backend.app.pipeline.gbdt_path import TrainingError, train_autogluon
from backend.app.pipeline.portfolio_router import choose_portfolio, portfolio_features
from backend.app.pipeline.preprocessing import PreprocessingError, split_dataset
from backend.app.pipeline.router import (
    ModelPath,
    RouteDecision,
    RoutingError,
    detect_router_capabilities,
    route_training,
)
from backend.app.pipeline.stage1_hybrid import HybridDecision, choose_hybrid
from backend.app.pipeline.stage2_cost import cost_choice
from backend.app.pipeline.stage2_rich_features import rich_features
from backend.app.pipeline.stage2_uncertainty import (
    training_features as uncertainty_features,
)
from backend.app.pipeline.stage2_uncertainty import (
    uncertainty_choice,
)
from backend.app.pipeline.tfm_evidence import (
    Device,
    offline_tfm_choice,
    training_profile,
)
from backend.app.pipeline.tfm_path import train_tfm
from backend.app.pipeline.tfm_selector import (
    MAX_FEATURES,
    learned_tfm_choice,
    target_shape,
)
from backend.app.repositories import get_run
from backend.app.schemas.evaluation import EvaluationArtifact
from backend.app.schemas.routing import (
    FamilySignals,
    ProfiledRoutingEvidence,
    RoutingEvidence,
)
from backend.app.schemas.training import EvaluationMetric, TrainingRequest
from backend.app.services import experiments
from backend.app.services.datasets import dataset_path_for_run
from backend.app.services.evaluation import attempt_directory, save_evaluation
from backend.app.services.preprocessing import prepare_run_dataset, read_stored_csv

logger = logging.getLogger(__name__)


class TrainingRunNotFoundError(LookupError):
    """Raised when the requested run does not exist."""


class TrainingAlreadyStartedError(RuntimeError):
    """Raised when a run already has an active or completed training attempt."""


class TrainingDataError(ValueError):
    """Raised when a run does not contain a usable dataset."""


_evidence_records = TypeAdapter(tuple[ProfiledRoutingEvidence | RoutingEvidence, ...])


def preview_route(
    session: Session, *, run_id: UUID, request: TrainingRequest
) -> RouteDecision:
    """Evaluate the current deployment policy without changing the run."""
    run = get_run(session, run_id)
    if run is None:
        raise TrainingRunNotFoundError(f"Run {run_id} was not found.")
    if not run.dataset_pointer:
        raise TrainingDataError("Run has no stored dataset.")
    dataset_path = dataset_path_for_run(run.id, run.dataset_pointer)
    if not dataset_path.is_file():
        raise TrainingDataError("Stored dataset file is missing.")

    records: tuple[ProfiledRoutingEvidence | RoutingEvidence, ...] = ()
    warning = None
    path = get_settings().router_evidence_path
    if path and request.path_override is None and request.priority != "explainability":
        try:
            records = _evidence_records.validate_json(path.read_bytes())
        except (OSError, ValidationError):
            warning = "Configured routing measurements are unreadable or invalid. Using the default policy."
            logger.warning(
                "Could not load valid routing measurements for run %s", run_id
            )

    @lru_cache(maxsize=1)
    def training_split():
        return split_dataset(
            read_stored_csv(dataset_path),
            target_column=request.target_column,
            task_type=request.task_type,
            test_size=request.test_size,
            random_state=request.random_state,
        )

    @lru_cache(maxsize=1)
    def training_signals() -> FamilySignals | None:
        split = training_split()
        return family_signals(
            split.X_train,
            split.y_train,
            classification=request.task_type == "classification",
        )

    tfm_evidence = get_settings().tfm_evidence_path
    tfm_selector = get_settings().tfm_selector_path
    uncertainty_path = get_settings().tfm_uncertainty_path
    cost_path = get_settings().tfm_cost_path
    portfolio_path = get_settings().portfolio_router_path
    hybrid_path = get_settings().stage1_hybrid_path

    def hybrid_features():
        split = training_split()
        return portfolio_features(split.X_train, split.y_train, request.task_type)

    def hybrid_choice(rule_path: ModelPath) -> HybridDecision:
        assert hybrid_path is not None
        return choose_hybrid(hybrid_path, request.task_type, rule_path, hybrid_features)

    def joint_choice(
        engines: tuple[str, ...], device: Device, metric: EvaluationMetric
    ):
        default_metric = (
            "accuracy"
            if request.task_type == "classification"
            else "root_mean_squared_error"
        )
        if portfolio_path is None or metric != default_metric or device != "cpu":
            return None
        split = training_split()
        if len(split.X_train) < 32:
            return None
        features = portfolio_features(split.X_train, split.y_train, request.task_type)
        return choose_portfolio(
            portfolio_path,
            features,
            request.task_type,
            engines,
            request.test_size,
            request.time_limit_seconds,
            device,
        )

    def engine_choice(device: Device, metric: EvaluationMetric):
        default_metric = (
            "accuracy"
            if request.task_type == "classification"
            else "root_mean_squared_error"
        )
        if (
            (cost_path is not None or uncertainty_path is not None)
            and device == "cpu"
            and metric == default_metric
        ):
            split = training_split()
            if len(split.X_train) < 32:
                return None, (), "Too few training rows for uncertainty-aware Stage 2."
            if cost_path is not None:
                return cost_choice(
                    cost_path,
                    rich_features(split.X_train, split.y_train, request.task_type),
                    request.task_type,
                    device,
                    metric,
                    request.test_size,
                )
            assert uncertainty_path is not None
            return uncertainty_choice(
                uncertainty_path,
                uncertainty_features(split.X_train, split.y_train, request.task_type),
                request.task_type,
                device,
                metric,
                request.test_size,
            )
        use_selector = (
            tfm_selector is not None
            and device == "cpu"
            and metric == "root_mean_squared_error"
        )
        if not use_selector and not tfm_evidence:
            return None, (), "No offline TFM evidence for this scenario."
        split = training_split()
        profile = training_profile(split.X_train, split.y_train, request.task_type)
        if (
            tfm_selector is not None
            and use_selector
            and profile.feature_count <= MAX_FEATURES
        ):
            return learned_tfm_choice(
                tfm_selector,
                profile,
                device,
                metric,
                training_signals,
                lambda: target_shape(split.y_train),
            )
        return offline_tfm_choice(
            tfm_evidence,
            profile,
            device,
            metric,
            signals=training_signals,
        )

    try:
        return route_training(
            profile=run.profile or {},
            target_column=request.target_column,
            task_type=request.task_type,
            test_size=request.test_size,
            priority=request.priority,
            hardware_constraint=request.hardware_constraint,
            path_override=request.path_override,
            capabilities=detect_router_capabilities(),
            time_limit_seconds=request.time_limit_seconds,
            evaluation_metric=request.evaluation_metric,
            measurements=tuple(
                r for r in records if not isinstance(r, ProfiledRoutingEvidence)
            ),
            profiled_measurements=tuple(
                r for r in records if isinstance(r, ProfiledRoutingEvidence)
            ),
            load_training_signals=training_signals,
            choose_hybrid_family=hybrid_choice if hybrid_path else None,
            choose_tfm_offline=engine_choice
            if tfm_evidence or tfm_selector or uncertainty_path or cost_path
            else None,
            choose_joint_portfolio=joint_choice if portfolio_path else None,
            measurement_warning=warning,
        )
    except (RoutingError, PreprocessingError, OSError) as exc:
        raise TrainingDataError(str(exc)) from exc


def queue_training(
    session: Session,
    *,
    run_id: UUID,
    request: TrainingRequest,
) -> Run:
    run = get_run(session, run_id)
    if run is None:
        raise TrainingRunNotFoundError(f"Run {run_id} was not found.")
    if (
        run.status in {"queued", "running", "cancelling", "succeeded"}
        and run.training_config
    ):
        raise TrainingAlreadyStartedError(
            f"Run {run_id} already has a queued, active, or completed training attempt."
        )
    if run.status == "running" or run.status == "succeeded":
        raise TrainingAlreadyStartedError(
            f"Run {run_id} cannot be trained while its status is {run.status!r}."
        )
    expected = run.training_attempt_id
    route = preview_route(session, run_id=run_id, request=request)
    config = {
        **request.model_dump(mode="json"),
        "attempt_id": str(uuid4()),
        "path": route.path,
        "engine": route.engine,
        "device": route.device,
        **({"presets": "good_quality"} if route.path == "gbdt" else {}),
    }
    try:
        return experiments.enqueue(session, run_id, expected, config, route.as_dict())
    except experiments.AttemptConflict as exc:
        raise TrainingAlreadyStartedError(str(exc)) from exc


def _update_run_failure(
    factory: sessionmaker[Session],
    run_id: UUID,
    attempt_id: UUID,
    stage: str,
    message: str,
) -> None:
    try:
        with factory() as session:
            run, job = experiments.active(session, run_id, attempt_id)
            if stage == "evaluation":
                relative = attempt_directory(run_id, attempt_id) / "model"
                if (get_settings().storage_dir / relative).is_dir():
                    session.add(
                        Artifact(
                            run_id=run_id,
                            type="model",
                            storage_path=relative.as_posix(),
                        )
                    )
            experiments.transition(session, run, job, "failed", stage, message)
            session.commit()
    except experiments.AttemptStopped:
        logger.info("Failure superseded by cancellation or expiry of %s", attempt_id)
    except SQLAlchemyError:
        logger.exception(
            "Could not persist failure for training attempt %s", attempt_id
        )


def train_run_background(
    session_factory: sessionmaker[Session],
    *,
    run_id: UUID,
    config: dict[str, Any],
) -> None:
    if not experiments.claim(session_factory, run_id, config):
        logger.info("Skipping stale or duplicate job for run %s", run_id)
        return
    attempt_id = UUID(config["attempt_id"])
    with experiments.heartbeat(session_factory, attempt_id):
        _execute(session_factory, run_id, attempt_id, config)


def _execute(
    factory: sessionmaker[Session],
    run_id: UUID,
    attempt_id: UUID,
    config: dict[str, Any],
) -> None:
    relative = attempt_directory(run_id, attempt_id)
    output_directory = get_settings().storage_dir.resolve() / relative
    stage = "preprocessing"

    def advance(next_stage: str, summary: dict[str, Any] | None = None) -> None:
        nonlocal stage
        with factory() as session:
            run, job = experiments.active(session, run_id, attempt_id)
            if summary is not None:
                run.preprocessing = summary
            if stage != next_stage:
                experiments.transition(session, run, job, "running", next_stage)
            session.commit()
        stage = next_stage

    def before_evaluation() -> None:
        advance("evaluation")

    try:
        with factory() as session:
            prepared = prepare_run_dataset(
                session,
                run_id=run_id,
                target_column=str(config["target_column"]),
                task_type=config["task_type"],
                test_size=float(config["test_size"]),
                random_state=int(config["random_state"]),
                persist_summary=False,
            )
        advance("training", prepared.summary.model_dump(mode="json"))
        if config["path"] == "gbdt":
            if config["engine"] != "autogluon.tabular":
                raise TrainingError("Invalid AutoGluon engine configuration.")
            result = train_autogluon(
                prepared=prepared,
                target_column=str(config["target_column"]),
                task_type=config["task_type"],
                output_directory=output_directory,
                time_limit_seconds=int(config["time_limit_seconds"]),
                evaluation_metric=config.get("evaluation_metric"),
                before_evaluation=before_evaluation,
            )
        elif config["path"] == "tfm":
            if config["engine"] not in ("tabpfn", "tabicl") or config["device"] not in (
                "cpu",
                "cuda",
            ):
                raise TrainingError("Invalid TFM engine or device configuration.")
            result = train_tfm(
                engine=config["engine"],
                prepared=prepared,
                task_type=config["task_type"],
                output_directory=output_directory,
                evaluation_metric=config.get("evaluation_metric"),
                random_state=int(config["random_state"]),
                device=config["device"],
                before_evaluation=before_evaluation,
            )
        else:
            raise TrainingError("Unknown model path.")
        # Check cancellation again after scoring, before publishing any result.
        advance("evaluation")
        evaluation_artifact = save_evaluation(
            EvaluationArtifact(
                run_id=run_id,
                attempt_id=attempt_id,
                engine=config["engine"],
                result=result.evaluation,
            )
        )
        advance("persistence")
        with factory() as session:
            run, job = experiments.active(session, run_id, attempt_id)
            run.leaderboard = result.leaderboard
            job.route = run.route = {
                **(run.route or {}),
                "best_model": result.best_model,
                "evaluation_metric": result.evaluation_metric,
            }
            session.add_all(
                [
                    evaluation_artifact,
                    Artifact(
                        run_id=run_id,
                        type="model",
                        storage_path=(relative / "model").as_posix(),
                    ),
                    Artifact(
                        run_id=run_id,
                        type="leaderboard",
                        storage_path=(relative / "leaderboard.csv").as_posix(),
                    ),
                ]
            )
            experiments.transition(session, run, job, "succeeded", "completed")
            session.commit()
        logger.info(
            "Training run %s succeeded with model %s", run_id, result.best_model
        )
        return
    except experiments.AttemptStopped:
        logger.info("Training attempt %s stopped", attempt_id)
    except (
        PreprocessingError,
        FileNotFoundError,
        TrainingError,
        EvaluationError,
    ) as exc:
        if isinstance(exc, EvaluationError):
            stage = "evaluation"
        logger.error("Training run %s failed during %s: %s", run_id, stage, exc)
        _update_run_failure(factory, run_id, attempt_id, stage, str(exc))
    except SQLAlchemyError as exc:
        logger.exception("Database operation failed for %s", attempt_id)
        _update_run_failure(
            factory,
            run_id,
            attempt_id,
            "persistence",
            f"Training result could not be saved ({type(exc).__name__}).",
        )
    except Exception as exc:
        logger.exception("Unexpected training failure for %s", attempt_id)
        _update_run_failure(
            factory,
            run_id,
            attempt_id,
            stage,
            f"Training failed unexpectedly ({type(exc).__name__}).",
        )

    if output_directory.exists():
        # Check this attempt, never a later retry. A committed model from a
        # failed evaluation must remain available to the user.
        with factory() as session:
            saved = session.get(Experiment, attempt_id)
            remove = saved is not None and (
                saved.status == "cancelled"
                or (saved.status == "failed" and saved.stage != "evaluation")
            )
        if remove:
            try:
                shutil.rmtree(output_directory)
            except OSError:
                logger.exception(
                    "Could not remove incomplete output for %s", attempt_id
                )
