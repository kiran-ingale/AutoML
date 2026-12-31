import importlib.util
import math
import os
from collections import defaultdict
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any, Literal

from backend.app.pipeline.portfolio_router import PortfolioChoice
from backend.app.pipeline.stage1_hybrid import METRICS, HybridDecision
from backend.app.pipeline.stage1_hybrid import VERSION as HYBRID_VERSION
from backend.app.pipeline.tfm_evidence import Device, Engine
from backend.app.schemas.routing import (
    FamilySignals,
    ProfiledRoutingEvidence,
    RoutingEvidence,
)
from backend.app.schemas.training import LOWER_IS_BETTER, EvaluationMetric

TaskType = Literal["classification", "regression"]
ModelPath = Literal["gbdt", "tfm"]
Priority = Literal["accuracy", "speed", "explainability"]
HardwareConstraint = Literal["auto", "cpu_only"]

TABPFN_CPU_ROW_LIMIT = 1_000
TABPFN_GPU_ROW_LIMIT = 100_000
TABPFN_RECOMMENDED_FEATURE_LIMIT = 6_000
TABPFN_CLASS_LIMIT = 160
TABICL_GPU_ROW_LIMIT = 100_000
TABICL_FEATURE_LIMIT = 2_000
TABICL_MIN_ROWS = 300
TFM_CPU_ROW_LIMIT = 1_000

# Versioned product defaults for automatic selection. These are deliberately
# narrower than eligibility limits and carry no accuracy or latency guarantee.
POLICY_VERSION = "joint_portfolio_v2"
AUTO_TFM_ROWS = 10_000
AUTO_TFM_FEATURES = 100
AUTO_TFM_CLASSES = 160

# Conservative application policies, not vendor hard limits. Package presence
# is only a coarse capability signal; checkpoint/license readiness is unknown
# until the model is initialized and the fit begins.


class RoutingError(ValueError):
    """Raised when a requested route cannot be selected."""


@dataclass(frozen=True)
class RouterCapabilities:
    tabpfn_available: bool
    tabicl_available: bool
    gpu_available: bool
    gpu_detection_error: str | None = None
    # Set true only when the deployment has explicitly verified access to the
    # required checkpoint and license. False does not reveal secret values.
    tabpfn_ready: bool = False
    tabicl_ready: bool = False


@dataclass(frozen=True)
class FamilyDecision:
    path: ModelPath
    basis: str
    rationale: str
    evidence_id: str | None = None
    evidence_groups: tuple[str, ...] = ()


@dataclass(frozen=True)
class OfflineEngineDecision:
    engine: str
    basis: str
    rationale: str
    matched_datasets: tuple[str, ...]


@dataclass(frozen=True)
class RouteDecision:
    path: ModelPath
    engine: str
    priority: Priority
    hardware_constraint: HardwareConstraint
    device: Literal["cpu", "cuda"]
    training_rows: int
    feature_count: int
    target_class_count: int | None
    rationale: str
    exclusions: list[str]
    override: ModelPath | None
    stage_1: FamilyDecision
    tfm_engine_basis: str | None
    eligible_tfms: list[str]
    selection_basis: str
    measurement: RoutingEvidence | None = None
    policy_version: str = POLICY_VERSION
    performance_evidence_used: bool = False
    stage_2: OfflineEngineDecision | None = None
    training_signals: FamilySignals | None = None
    portfolio: PortfolioChoice | None = None
    hybrid: HybridDecision | None = None

    def as_dict(self) -> dict[str, Any]:
        result = asdict(self)
        if self.measurement is not None:
            result["measurement"] = self.measurement.model_dump(mode="json")
        if self.training_signals is not None:
            result["training_signals"] = self.training_signals.model_dump(mode="json")
        return result


def detect_router_capabilities() -> RouterCapabilities:
    tabpfn_available = importlib.util.find_spec("tabpfn") is not None
    tabicl_available = importlib.util.find_spec("tabicl") is not None
    gpu_available = False
    gpu_detection_error = None
    if importlib.util.find_spec("torch") is not None:
        try:
            import torch

            gpu_available = torch.cuda.is_available()
        except (ImportError, OSError, RuntimeError) as exc:
            gpu_detection_error = type(exc).__name__
    # Only inspect whether the secret is present; never read it into a route,
    # log line, exception, or status payload. License acceptance is an explicit
    # deployment attestation because package APIs do not provide a safe,
    # offline, authoritative check for the user's acceptance state.
    tabpfn_token_configured = bool(os.environ.get("TABPFN_TOKEN", "").strip())
    tabpfn_license_accepted = (
        os.environ.get("TABPFN_LICENSE_ACCEPTED", "").casefold() == "true"
    )
    tabicl_ready = os.environ.get("TABICL_READY", "").casefold() == "true"
    return RouterCapabilities(
        tabpfn_available=tabpfn_available,
        tabicl_available=tabicl_available,
        gpu_available=gpu_available,
        gpu_detection_error=gpu_detection_error,
        # A TabPFN token alone is insufficient: the operator must also attest
        # that the current checkpoint terms were accepted. TabICL readiness is
        # an operator attestation that the pinned checkpoint can be accessed.
        tabpfn_ready=(
            tabpfn_available and tabpfn_token_configured and tabpfn_license_accepted
        ),
        tabicl_ready=tabicl_available and tabicl_ready,
    )


def _profile_values(
    profile: dict[str, Any],
    *,
    target_column: str,
    task_type: TaskType,
    test_size: float,
) -> tuple[int, int, int | None]:
    try:
        rows = int(profile["rows"])
        columns = profile["columns"]
    except (KeyError, TypeError, ValueError) as exc:
        raise RoutingError("Dataset profile is incomplete for model routing.") from exc

    if not isinstance(columns, list):
        raise RoutingError("Dataset profile columns are invalid.")
    target_profile = next(
        (
            column
            for column in columns
            if isinstance(column, dict) and column.get("name") == target_column
        ),
        None,
    )
    if target_profile is None:
        raise RoutingError(
            f"Target column {target_column!r} is missing from the dataset profile."
        )

    feature_columns = [
        column
        for column in columns
        if isinstance(column, dict) and column.get("name") != target_column
    ]
    # Preprocessing drops rows with a missing target before the outer split.
    try:
        missing = int(target_profile.get("missing_count", 0))
    except (TypeError, ValueError) as exc:
        raise RoutingError("Invalid target missing count.") from exc
    if missing < 0 or rows - missing < 2:
        raise RoutingError("At least two rows with a non-missing target are required.")
    usable_rows = rows - missing
    training_rows = usable_rows - math.ceil(usable_rows * test_size)
    class_count = (
        int(target_profile.get("cardinality", 0))
        if task_type == "classification"
        else None
    )
    return training_rows, len(feature_columns), class_count


def _eligible_tfms(
    *,
    capabilities: RouterCapabilities,
    use_gpu: bool,
    training_rows: int,
    feature_count: int,
    class_count: int | None,
    exclusions: list[str],
) -> list[str]:
    eligible: list[str] = []

    if not capabilities.tabpfn_available:
        exclusions.append("TabPFN excluded: the tabpfn package is not installed.")
    elif not capabilities.tabpfn_ready:
        exclusions.append(
            "TabPFN excluded: checkpoint/license readiness has not been verified."
        )
    else:
        row_limit = TABPFN_GPU_ROW_LIMIT if use_gpu else TABPFN_CPU_ROW_LIMIT
        if training_rows > row_limit:
            exclusions.append(
                f"TabPFN excluded: {training_rows:,} training rows exceed the "
                f"{'GPU' if use_gpu else 'conservative CPU'} routing limit of "
                f"{row_limit:,}."
            )
        elif feature_count > TABPFN_RECOMMENDED_FEATURE_LIMIT:
            exclusions.append(
                f"TabPFN excluded: {feature_count:,} features exceed the "
                f"recommended limit of {TABPFN_RECOMMENDED_FEATURE_LIMIT:,}."
            )
        elif class_count is not None and class_count > TABPFN_CLASS_LIMIT:
            exclusions.append(
                f"TabPFN excluded: {class_count:,} target classes exceed its "
                f"{TABPFN_CLASS_LIMIT}-class native limit."
            )
        else:
            eligible.append("tabpfn")

    if not capabilities.tabicl_available:
        exclusions.append("TabICL excluded: the tabicl package is not installed.")
    elif not capabilities.tabicl_ready:
        exclusions.append(
            "TabICL excluded: checkpoint/license readiness has not been verified."
        )
    else:
        row_limit = TABICL_GPU_ROW_LIMIT if use_gpu else TFM_CPU_ROW_LIMIT
        if training_rows < TABICL_MIN_ROWS:
            exclusions.append(
                f"TabICL excluded: {training_rows:,} training rows are below the "
                f"{TABICL_MIN_ROWS}-row range used in its published benchmark guidance."
            )
        elif training_rows > row_limit:
            exclusions.append(
                f"TabICL excluded: {training_rows:,} training rows exceed the "
                f"{'GPU benchmark' if use_gpu else 'conservative CPU'} routing "
                f"limit of {row_limit:,}."
            )
        elif feature_count > TABICL_FEATURE_LIMIT:
            exclusions.append(
                f"TabICL excluded: {feature_count:,} features exceed its "
                f"{TABICL_FEATURE_LIMIT:,}-feature benchmark range."
            )
        else:
            eligible.append("tabicl")
    return eligible


def route_training(
    *,
    profile: dict[str, Any],
    target_column: str,
    task_type: TaskType,
    test_size: float,
    priority: Priority = "accuracy",
    hardware_constraint: HardwareConstraint = "auto",
    path_override: ModelPath | None = None,
    capabilities: RouterCapabilities | None = None,
    performance_evidence: dict[str, Any] | None = None,
    measurements: tuple[RoutingEvidence, ...] = (),
    profiled_measurements: tuple[ProfiledRoutingEvidence, ...] = (),
    load_training_signals: Callable[[], FamilySignals | None] | None = None,
    choose_hybrid_family: Callable[[ModelPath], HybridDecision] | None = None,
    choose_tfm_offline: Callable[
        [Device, EvaluationMetric], tuple[Engine | None, tuple[str, ...], str]
    ]
    | None = None,
    choose_joint_portfolio: Callable[
        [tuple[str, ...], Device, EvaluationMetric], PortfolioChoice | None
    ]
    | None = None,
    measurement_warning: str | None = None,
    evaluation_metric: EvaluationMetric | None = None,
    time_limit_seconds: int = 60,
) -> RouteDecision:
    capabilities = capabilities or detect_router_capabilities()
    training_rows, feature_count, class_count = _profile_values(
        profile,
        target_column=target_column,
        task_type=task_type,
        test_size=test_size,
    )
    if not feature_count:
        raise RoutingError("At least one feature column is required for routing.")
    if task_type == "classification" and (class_count is None or class_count < 2):
        raise RoutingError(
            "Classification routing requires at least two target classes."
        )

    use_gpu = capabilities.gpu_available and hardware_constraint != "cpu_only"
    device: Literal["cpu", "cuda"] = "cuda" if use_gpu else "cpu"
    exclusions: list[str] = []
    eligible = _eligible_tfms(
        capabilities=capabilities,
        use_gpu=use_gpu,
        training_rows=training_rows,
        feature_count=feature_count,
        class_count=class_count,
        exclusions=exclusions,
    )
    eligibility_reasons = " ".join(exclusions)

    if capabilities.gpu_detection_error:
        exclusions.append(
            "GPU capability detection failed "
            f"({capabilities.gpu_detection_error}). CPU-only routing limits were applied."
        )
    elif not capabilities.gpu_available:
        exclusions.append("GPU unavailable. CPU-only routing limits were applied.")
    elif hardware_constraint == "cpu_only":
        exclusions.append("CPU-only execution was requested. GPU was not selected.")

    metric = evaluation_metric or (
        "accuracy" if task_type == "classification" else "root_mean_squared_error"
    )
    matched = None
    signals = None
    profiled_family = None
    profiled_engine = None
    evidence_conflict = False
    if not path_override and priority != "explainability" and eligible:
        if measurement_warning:
            exclusions.append(measurement_warning)

        def applicable(record: RoutingEvidence) -> bool:
            return (
                record.validated
                and record.objective
                == (
                    "end_to_end_latency"
                    if priority == "speed"
                    else "predictive_quality"
                )
                and record.task_type == task_type
                and record.metric == metric
                and record.hardware == device
                and record.time_limit_seconds == time_limit_seconds
                and record.test_size == test_size
                and record.class_count == class_count
                and record.training_rows_min
                <= training_rows
                <= record.training_rows_max
                and record.feature_count_min
                <= feature_count
                <= record.feature_count_max
                and record.tfm_engine in eligible
            )

        matches = [record for record in measurements if applicable(record)]
        if len(matches) == 1:
            matched = matches[0]
        elif len(matches) > 1:
            evidence_conflict = True
            exclusions.append(
                "Overlapping measurements were ignored because the comparison is ambiguous."
            )
        elif measurements:
            exclusions.append(
                "No validated measurement matched this request and eligible TFM set."
            )
        if not matches and priority == "accuracy" and profiled_measurements:
            engine, _, _ = _select_tfm(eligible, training_rows, None)
            comparable = [
                record
                for record in profiled_measurements
                if record.tfm_engine == engine and applicable(record)
            ]
            if comparable and load_training_signals:
                signals = load_training_signals()
            if signals is not None:
                profiled_family = _profiled_family(comparable, signals, exclusions)
                evidence_conflict = profiled_family is None
                if profiled_family is not None:
                    profiled_engine = engine
            elif comparable:
                evidence_conflict = True
                exclusions.append(
                    "Training signals were unavailable for profiled evidence."
                )
            else:
                exclusions.append(
                    "No profiled comparison matched the request and default TFM engine."
                )

    # Direct callers of the original router can still supply a prevalidated
    # latency recommendation. The HTTP service accepts only paired measurements.
    latency = None
    if priority == "speed" and not path_override and not measurements and eligible:
        latency = _legacy_latency(
            performance_evidence, eligible, device, training_rows, feature_count
        )

    portfolio = None
    if (
        priority == "accuracy"
        and eligible
        and matched is None
        and profiled_family is None
        and path_override != "gbdt"
        and choose_joint_portfolio is not None
    ):
        candidates = (
            tuple(eligible)
            if path_override == "tfm"
            else ("autogluon.tabular", *eligible)
        )
        portfolio = choose_joint_portfolio(candidates, device, metric)
        if portfolio is not None and portfolio.engine not in candidates:
            raise RoutingError("The portfolio selected an ineligible engine.")
        if portfolio is None:
            exclusions.append(
                "The joint portfolio provided no applicable learned decision. "
                "Existing routing rules were used."
            )
    portfolio_family = None
    if portfolio is not None and path_override is None:
        portfolio_family = FamilyDecision(
            "gbdt" if portfolio.engine == "autogluon.tabular" else "tfm",
            "offline_joint_portfolio",
            portfolio.rationale,
            evidence_id=portfolio.model_id,
            evidence_groups=portfolio.dataset_ids,
        )
    family = (
        profiled_family
        or portfolio_family
        or _choose_family(
            priority=priority,
            override=path_override,
            eligible=eligible,
            training_rows=training_rows,
            feature_count=feature_count,
            class_count=class_count,
            matched=matched,
            latency=latency,
            exclusions=exclusions,
        )
    )
    # Only the automatic accuracy rule may be superseded. Never run a
    # Stage 2 selector speculatively to obtain a comparison for Stage 1.
    hybrid = None
    if choose_hybrid_family is not None and family.basis == "accuracy_profile_rule":
        if (
            evidence_conflict
            or measurement_warning
            or choose_joint_portfolio is not None
        ):
            reason = "Existing routing evidence or portfolio policy takes precedence."
        elif (
            device != "cpu"
            or metric != METRICS[task_type]
            or test_size != 0.2
            or time_limit_seconds != 60
        ):
            reason = "Request outside the Stage 1 model's CPU, metric, split or budget scope."
        elif "tabpfn" not in eligible or (
            len(eligible) > 1 and choose_tfm_offline is not None
        ):
            reason = "The Stage 1 evidence requires a known TabPFN comparison."
        else:
            reason = None
        hybrid = (
            HybridDecision(family.path, None, reason)
            if reason is not None
            else choose_hybrid_family(family.path)
        )
        if hybrid.recommendation is not None:
            family = FamilyDecision(
                hybrid.recommendation,
                "hybrid_regression",
                hybrid.rationale,
                evidence_id=hybrid.model_id,
            )
        else:
            exclusions.append(hybrid.rationale + " Retained the accuracy rule.")
    tfm_engine = tfm_basis = tfm_rationale = None
    stage_2 = None
    if family.path == "tfm":
        measured_engine = matched.tfm_engine if matched else profiled_engine
        if portfolio is not None:
            measured_engine = portfolio.engine
        if latency:
            measured_engine = latency["engine"]
        tfm_engine, tfm_basis, tfm_rationale = _select_tfm(
            eligible, training_rows, measured_engine
        )
        if portfolio is not None:
            tfm_basis, tfm_rationale = "offline_joint_portfolio", portfolio.rationale
            stage_2 = OfflineEngineDecision(
                tfm_engine,
                tfm_basis,
                tfm_rationale,
                portfolio.dataset_ids,
            )
        if (
            priority == "accuracy"
            and measured_engine is None
            and len(eligible) == 2
            and choose_tfm_offline is not None
        ):
            choice, datasets, explanation = choose_tfm_offline(device, metric)
            if choice is not None:
                tfm_engine, tfm_basis, tfm_rationale = (
                    choice,
                    "offline_tfm_evidence",
                    explanation,
                )
            else:
                tfm_rationale = f"{explanation} {tfm_rationale}"
            stage_2 = OfflineEngineDecision(
                tfm_engine, tfm_basis, tfm_rationale, datasets
            )

    rationale = f"{training_rows:,} training rows and {feature_count:,} input features. {family.rationale}"
    if tfm_rationale:
        rationale += " " + tfm_rationale
    elif not eligible:
        rationale += " " + eligibility_reasons
    return RouteDecision(
        path=family.path,
        engine=tfm_engine or "autogluon.tabular",
        priority=priority,
        hardware_constraint=hardware_constraint,
        device=device if tfm_engine else "cpu",
        training_rows=training_rows,
        feature_count=feature_count,
        target_class_count=class_count,
        rationale=rationale,
        exclusions=exclusions,
        override=path_override,
        stage_1=family,
        tfm_engine_basis=tfm_basis,
        measurement=matched,
        eligible_tfms=eligible,
        selection_basis=family.basis,
        policy_version=HYBRID_VERSION if hybrid is not None else POLICY_VERSION,
        performance_evidence_used=(
            matched is not None
            or latency is not None
            or profiled_family is not None
            or portfolio is not None
            or (hybrid is not None and hybrid.recommendation is not None)
            or (stage_2 is not None and stage_2.basis == "offline_tfm_evidence")
        ),
        training_signals=signals,
        stage_2=stage_2,
        portfolio=portfolio,
        hybrid=hybrid,
    )


def _profiled_family(
    records: list[ProfiledRoutingEvidence],
    signals: FamilySignals,
    exclusions: list[str],
) -> FamilyDecision | None:
    tolerances = {
        "numeric_nonlinear_gain": 0.10,
        "numeric_linear_signal": 0.20,
        "categorical_signal": 0.15,
        "categorical_fraction": 0.15,
    }
    groups: dict[str, list[float]] = defaultdict(list)
    query = signals.model_dump()
    for record in records:
        observed = record.signals.model_dump()
        if any(
            abs(query[k] - observed[k]) > tolerance
            for k, tolerance in tolerances.items()
        ):
            continue
        margin = record.tfm_value - record.gbdt_value
        if record.metric in LOWER_IS_BETTER:
            scale = max(abs(record.tfm_value), abs(record.gbdt_value))
            margin = -margin / scale if scale else 0.0
        groups[record.dataset_group].append(margin)
    if len(groups) < 3:
        exclusions.append(
            f"Training signals matched {len(groups)} independent dataset groups. "
            "Profiled evidence requires at least three."
        )
        return None
    tfm_groups = {
        group for group, margins in groups.items() if any(m >= 0.01 for m in margins)
    }
    gbdt_groups = {
        group for group, margins in groups.items() if any(m <= -0.01 for m in margins)
    }
    if tfm_groups and gbdt_groups:
        exclusions.append(
            "Profiled evidence contained decisive results favoring both families."
        )
        return None
    supporting = tfm_groups or gbdt_groups
    if len(supporting) < 2:
        exclusions.append(
            f"Profiled evidence matched {len(groups)} groups, but only "
            f"{len(supporting)} showed a meaningful advantage. Two are required."
        )
        return None
    path: ModelPath = "tfm" if tfm_groups else "gbdt"
    name = "TFM" if tfm_groups else "AutoGluon"
    return FamilyDecision(
        path,
        "validated_profile_accuracy_evidence",
        f"{len(supporting)} of {len(groups)} comparable dataset groups "
        f"showed a meaningful advantage for {name}, with no decisive result "
        "favoring the other family.",
        evidence_groups=tuple(sorted(supporting)),
    )


def _choose_family(
    *,
    priority: Priority,
    override: ModelPath | None,
    eligible: list[str],
    training_rows: int,
    feature_count: int,
    class_count: int | None,
    matched: RoutingEvidence | None,
    latency: dict[str, Any] | None,
    exclusions: list[str],
) -> FamilyDecision:
    """Stage 1 chooses only a family. Readiness and override checks come first."""
    if override:
        if override == "tfm" and not eligible:
            raise RoutingError(
                "The TFM path was requested, but no ready TFM is eligible: "
                + " ".join(exclusions)
            )
        name = "TFM" if override == "tfm" else "AutoGluon/GBDT"
        return FamilyDecision(
            override,
            "explicit_user_override",
            f"The user explicitly selected the {name} path.",
        )

    fallback = "requirements_and_conservative_fallback"
    if priority == "explainability":
        reason = "Explainability favors AutoGluon because MATLAB readiness for TFMs is unverified."
        exclusions.append(reason)
        return FamilyDecision("gbdt", fallback, reason)
    if not eligible:
        return FamilyDecision(
            "gbdt",
            fallback,
            "AutoGluon was selected because no TFM is eligible and no validated measurement can bypass eligibility.",
        )
    if matched:
        path: ModelPath = "tfm" if matched.prefer_tfm else "gbdt"
        label = "TFM" if matched.prefer_tfm else "AutoGluon"
        measure = "end-to-end p95 seconds" if priority == "speed" else matched.metric
        return FamilyDecision(
            path,
            f"validated_{priority}_evidence",
            f"Validated {measure} comparison {matched.evidence_id} selected {label} "
            f"(AutoGluon {matched.gbdt_value:g}, {matched.tfm_engine} {matched.tfm_value:g}). "
            "Ties favor AutoGluon.",
            matched.evidence_id,
        )
    if latency:
        return FamilyDecision(
            latency["path"],
            "validated_speed_evidence",
            f"Validated end-to-end latency evidence selected {latency['path']} (p95 {latency['p95_seconds']:.3g}s).",
        )
    if priority == "speed":
        reason = "Speed priority lacks matching validated end-to-end latency measurements. AutoGluon is the default."
        exclusions.append(reason)
        return FamilyDecision("gbdt", fallback, reason)

    compact = (
        training_rows <= AUTO_TFM_ROWS
        and feature_count <= AUTO_TFM_FEATURES
        and (class_count is None or class_count <= AUTO_TFM_CLASSES)
    )
    family = "TFM" if compact else "AutoGluon"
    limits = f"{AUTO_TFM_ROWS:,} rows and {AUTO_TFM_FEATURES} features"
    if class_count is not None:
        limits += f", with up to {AUTO_TFM_CLASSES} classes (observed {class_count})"
    return FamilyDecision(
        "tfm" if compact else "gbdt",
        "accuracy_profile_rule",
        f"The accuracy policy selects {family} because the table is "
        f"{'within' if compact else 'outside'} the automatic TFM range of {limits}. "
        "This is a project heuristic without a measured accuracy advantage.",
    )


def _select_tfm(
    eligible: list[str],
    training_rows: int,
    measured_engine: str | None,
) -> tuple[str, str, str]:
    """Pick the engine to run when the family route selects TFM."""
    if measured_engine is not None and measured_engine in eligible:
        return (
            measured_engine,
            "validated_measurement",
            f"{measured_engine} is the eligible TFM covered by the family measurement.",
        )
    if len(eligible) == 1:
        return eligible[0], "only_eligible", f"{eligible[0]} is the only eligible TFM."
    engine = "tabpfn" if training_rows <= TABPFN_CPU_ROW_LIMIT else "tabicl"
    return (
        engine,
        "scale_policy",
        (
            f"Both TFMs are eligible. The scale rule selects {engine} for "
            f"{training_rows:,} training rows (TabPFN through {TABPFN_CPU_ROW_LIMIT:,}, TabICL above)."
        ),
    )


def _legacy_latency(
    evidence: dict[str, Any] | None,
    eligible: list[str],
    device: str,
    training_rows: int,
    feature_count: int,
) -> dict[str, Any] | None:
    if not evidence or evidence.get("validated") is not True:
        return None
    seconds = evidence.get("p95_seconds")
    if (
        evidence.get("objective") != "end_to_end_latency"
        or evidence.get("hardware") != device
        or evidence.get("path") not in ("gbdt", "tfm")
        or (evidence["path"] == "tfm" and evidence.get("engine") not in eligible)
        or isinstance(seconds, bool)
        or not isinstance(seconds, (int, float))
        or not math.isfinite(seconds)
        or seconds <= 0
    ):
        return None
    for key, value in (
        ("training_rows", training_rows),
        ("feature_count", feature_count),
    ):
        low, high = evidence.get(key + "_min", 0), evidence.get(key + "_max")
        if (
            type(low) is not int
            or type(high) is not int
            or not 0 <= low <= value <= high
        ):
            return None
    return evidence
