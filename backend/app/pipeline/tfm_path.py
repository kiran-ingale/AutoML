import hashlib
import logging
from pathlib import Path
from typing import Any, Literal

from backend.app.pipeline.evaluation import EvaluationError, evaluate_models
from backend.app.pipeline.gbdt_path import (
    DEFAULT_METRIC,
    SUPPORTED_METRICS,
    AutoGluonProblemType,
    TaskType,
    TrainingError,
    TrainingResult,
    save_training_result,
)
from backend.app.pipeline.preprocessing import PreparedDataset
from backend.app.schemas.training import EvaluationMetric

logger = logging.getLogger(__name__)

TABICL_REPO = "jingang/TabICL"
TABICL_REVISION = "4dcd344ece2c00be9e831fdd35bed57b5ad83e19"
TABICL_CLASSIFICATION_CHECKPOINT = "tabicl-classifier-v2-20260212.ckpt"
TABICL_REGRESSION_CHECKPOINT = "tabicl-regressor-v2-20260212.ckpt"
TABICL_CLASSIFICATION_SHA256 = (
    "bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0"
)


def train_tfm(
    *,
    engine: Literal["tabpfn", "tabicl"],
    prepared: PreparedDataset,
    task_type: TaskType,
    output_directory: Path,
    evaluation_metric: EvaluationMetric | None = None,
    random_state: int = 42,
    device: Literal["cpu", "cuda"] = "cpu",
) -> TrainingResult:
    metric = evaluation_metric or DEFAULT_METRIC[task_type]
    if task_type == "classification":
        class_count = prepared.y_train.nunique(dropna=True)
        problem_type: AutoGluonProblemType = (
            "binary" if class_count == 2 else "multiclass"
        )
    else:
        problem_type = "regression"
    if metric not in SUPPORTED_METRICS[problem_type]:
        raise TrainingError(
            f"Metric {metric!r} is not supported for {problem_type} classification."
            if problem_type != "regression"
            else f"Metric {metric!r} is not supported for regression."
        )

    try:
        model = _create_tfm(
            engine=engine,
            task_type=task_type,
            random_state=random_state,
            device=device,
        )
        model.fit(prepared.X_train_raw, prepared.y_train)
        model_path = output_directory / "model"
        model_path.mkdir(parents=True, exist_ok=True)
        if engine == "tabpfn":
            model.save_fit_state(model_path / "predictor.tabpfn_fit")
        else:
            model.save(
                model_path / "predictor.pkl",
                save_model_weights=False,
                save_training_data=True,
            )
    except TrainingError:
        raise
    except Exception as exc:
        logger.exception("%s training failed", engine)
        raise TrainingError(
            f"{engine} training failed ({type(exc).__name__})."
        ) from exc

    try:
        name = type(model).__name__
        predictions = model.predict(prepared.X_validation_raw)
        probabilities = None
        if task_type == "classification" and hasattr(model, "predict_proba"):
            try:
                probabilities = {name: model.predict_proba(prepared.X_validation_raw)}
            except NotImplementedError:
                probabilities = None
        evaluation = evaluate_models(
            prepared,
            selected_model=name,
            primary_metric=metric,
            predictions={name: predictions},
            probabilities=probabilities,
            probability_classes=getattr(model, "classes_", None),
        )
        return save_training_result(output_directory, evaluation)
    except EvaluationError:
        raise
    except Exception as exc:
        raise EvaluationError(
            f"{engine} evaluation failed ({type(exc).__name__})."
        ) from exc


def _create_tfm(
    *,
    engine: Literal["tabpfn", "tabicl"],
    task_type: TaskType,
    random_state: int,
    device: Literal["cpu", "cuda"],
) -> Any:
    try:
        if engine == "tabpfn":
            if task_type == "classification":
                from tabpfn import TabPFNClassifier

                return TabPFNClassifier(device=device, random_state=random_state)
            from tabpfn import TabPFNRegressor

            return TabPFNRegressor(device=device, random_state=random_state)

        checkpoint_path = _download_tabicl_checkpoint(task_type)
        if task_type == "classification":
            from tabicl import TabICLClassifier

            return TabICLClassifier(
                model_path=str(checkpoint_path),
                device=device,
                random_state=random_state,
                n_jobs=1,
            )
        from tabicl import TabICLRegressor

        return TabICLRegressor(
            model_path=str(checkpoint_path),
            device=device,
            random_state=random_state,
            n_jobs=1,
        )
    except ImportError as exc:
        raise TrainingError(
            f"The selected TFM engine {engine!r} is not installed."
        ) from exc


def _download_tabicl_checkpoint(task_type: TaskType) -> Path:
    """Resolve TabICL weights from a fixed Hub commit and check known hash."""
    try:
        from huggingface_hub import hf_hub_download

        filename = (
            TABICL_CLASSIFICATION_CHECKPOINT
            if task_type == "classification"
            else TABICL_REGRESSION_CHECKPOINT
        )
        path = Path(
            hf_hub_download(
                repo_id=TABICL_REPO,
                filename=filename,
                revision=TABICL_REVISION,
            )
        )
        if task_type == "classification":
            checksum = hashlib.sha256()
            with path.open("rb") as checkpoint_file:
                for block in iter(lambda: checkpoint_file.read(1024 * 1024), b""):
                    checksum.update(block)
            digest = checksum.hexdigest()
            if digest.lower() != TABICL_CLASSIFICATION_SHA256:
                raise TrainingError(
                    "The pinned TabICL classifier checkpoint failed its SHA-256 check."
                )
        return path
    except ImportError as exc:
        raise TrainingError(
            "TabICL checkpoint support requires huggingface_hub."
        ) from exc
