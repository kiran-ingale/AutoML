import os

import pytest

from backend.app.core.config import load_tfm_environment
from backend.app.pipeline.router import (
    RouterCapabilities,
    RoutingError,
    detect_router_capabilities,
    route_training,
)
from backend.app.schemas.routing import (
    FamilySignals,
    ProfiledRoutingEvidence,
    RoutingEvidence,
)


def test_tfm_dotenv_readiness_respects_process_overrides_and_hides_token(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(os, "environ", {"TABICL_READY": "false"})
    monkeypatch.setattr(
        "importlib.util.find_spec", lambda name: None if name == "torch" else object()
    )
    env_file = tmp_path / ".env"
    env_file.write_text(
        "TABPFN_TOKEN=fixture-secret\nTABPFN_LICENSE_ACCEPTED=true\n"
        "TABICL_READY=true\nHF_HUB_CACHE=local-weights\nUNRELATED_OPTION=ignored\n",
        encoding="utf-8",
    )
    load_tfm_environment(env_file)
    capabilities = detect_router_capabilities()
    assert capabilities.tabpfn_ready and not capabilities.tabicl_ready
    assert os.environ["HF_HUB_CACHE"] == "local-weights"
    assert "UNRELATED_OPTION" not in os.environ
    assert "fixture-secret" not in repr(capabilities)
    assert "fixture-secret" not in repr(
        route(rows=400, capabilities=capabilities).as_dict()
    )

    monkeypatch.setenv("TABPFN_LICENSE_ACCEPTED", "false")
    assert not detect_router_capabilities().tabpfn_ready
    monkeypatch.setenv("TABPFN_LICENSE_ACCEPTED", "true")
    monkeypatch.setenv("TABPFN_TOKEN", " ")
    monkeypatch.setenv("TABICL_READY", "TRUE")
    load_tfm_environment(env_file)
    capabilities = detect_router_capabilities()
    assert not capabilities.tabpfn_ready and capabilities.tabicl_ready


def profile(*, rows: int, feature_count: int = 2, class_count: int = 2):
    columns = [
        {
            "name": f"feature_{index}",
            "dtype": "float64",
            "missing_count": 0,
            "missing_percent": 0,
            "cardinality": rows,
        }
        for index in range(feature_count)
    ]
    columns.append(
        {
            "name": "target",
            "dtype": "object",
            "missing_count": 0,
            "missing_percent": 0,
            "cardinality": class_count,
        }
    )
    return {"rows": rows, "columns": columns, "columns_count": len(columns)}


def route(
    *,
    rows: int,
    capabilities: RouterCapabilities,
    priority: str = "accuracy",
    feature_count: int = 2,
    path_override: str | None = None,
    hardware_constraint: str = "auto",
    performance_evidence: dict | None = None,
):
    return route_training(
        profile=profile(rows=rows, feature_count=feature_count),
        target_column="target",
        task_type="classification",
        test_size=0.2,
        priority=priority,
        hardware_constraint=hardware_constraint,
        path_override=path_override,
        capabilities=capabilities,
        performance_evidence=performance_evidence,
    )


def test_accuracy_defaults_to_gbdt_without_measured_performance_evidence() -> None:
    decision = route(
        rows=1_000,
        capabilities=RouterCapabilities(True, True, False),
        priority="accuracy",
    )

    assert decision.path == "gbdt"
    assert decision.engine == "autogluon.tabular"
    assert decision.device == "cpu"
    assert decision.training_rows == 800
    assert decision.feature_count == 2
    assert "no validated" in decision.rationale
    assert not decision.performance_evidence_used
    assert any("GPU unavailable" in reason for reason in decision.exclusions)


def test_speed_priority_uses_validated_scenario_matched_evidence() -> None:
    evidence = {
        "validated": True,
        "objective": "end_to_end_latency",
        "training_rows_min": 0,
        "training_rows_max": 10_000,
        "feature_count_min": 0,
        "feature_count_max": 10,
        "hardware": "cuda",
        "path": "tfm",
        "engine": "tabpfn",
        "p95_seconds": 2.5,
    }
    decision = route(
        rows=4_000,
        capabilities=RouterCapabilities(True, True, True, None, True, True),
        priority="speed",
        performance_evidence=evidence,
    )
    assert decision.path == "tfm"
    assert decision.engine == "tabpfn"
    assert decision.device == "cuda"
    assert decision.performance_evidence_used


def test_speed_priority_does_not_use_unvalidated_evidence() -> None:
    evidence = {
        "validated": False,
        "objective": "end_to_end_latency",
        "training_rows_min": 0,
        "training_rows_max": 10_000,
        "feature_count_min": 0,
        "feature_count_max": 10,
        "hardware": "cuda",
        "path": "tfm",
        "engine": "tabpfn",
        "p95_seconds": 2.5,
    }
    decision = route(
        rows=4_000,
        capabilities=RouterCapabilities(True, True, True, None, True, True),
        priority="speed",
        performance_evidence=evidence,
    )
    assert decision.path == "gbdt"
    assert not decision.performance_evidence_used
    assert decision.selection_basis == "requirements_and_conservative_fallback"


def test_speed_priority_without_evidence_records_conservative_fallback() -> None:
    decision = route(
        rows=500,
        capabilities=RouterCapabilities(True, True, False, None, True, True),
        priority="speed",
    )

    assert decision.path == "gbdt"
    assert not decision.performance_evidence_used
    assert decision.selection_basis == "requirements_and_conservative_fallback"


def test_cpu_only_constraint_uses_cpu_limits_even_when_gpu_is_available() -> None:
    decision = route(
        rows=2_000,
        capabilities=RouterCapabilities(True, True, True),
        priority="accuracy",
        hardware_constraint="cpu_only",
    )

    assert decision.path == "gbdt"
    assert decision.device == "cpu"
    assert any(
        "CPU-only execution was requested" in item for item in decision.exclusions
    )


def test_large_class_count_excludes_tabpfn_but_keeps_tabicl_candidate() -> None:
    decision = route_training(
        profile=profile(rows=4_000, class_count=161),
        target_column="target",
        task_type="classification",
        test_size=0.2,
        priority="accuracy",
        capabilities=RouterCapabilities(True, True, True, None, True, True),
    )

    assert decision.engine == "autogluon.tabular"
    assert any("TabPFN excluded" in item for item in decision.exclusions)


def test_cpu_dataset_above_conservative_tfm_limit_falls_back_to_autogluon() -> None:
    decision = route(
        rows=2_000,
        capabilities=RouterCapabilities(True, True, False, None, True, True),
        priority="accuracy",
    )

    assert decision.path == "gbdt"
    assert decision.engine == "autogluon.tabular"
    assert any("conservative CPU" in reason for reason in decision.exclusions)
    assert "no validated" in decision.rationale


def test_explainability_priority_selects_gbdt_and_records_tfm_exclusion() -> None:
    decision = route(
        rows=500,
        capabilities=RouterCapabilities(True, True, False, None, True, True),
        priority="explainability",
    )

    assert decision.path == "gbdt"
    assert decision.engine == "autogluon.tabular"
    assert any("MATLAB" in reason for reason in decision.exclusions)


def test_tfm_override_requires_an_eligible_installed_model() -> None:
    with pytest.raises(RoutingError, match="no ready TFM is eligible"):
        route(
            rows=500,
            capabilities=RouterCapabilities(False, False, False),
            path_override="tfm",
        )


def test_tfm_override_cannot_force_a_model_beyond_its_routing_limits() -> None:
    with pytest.raises(RoutingError, match="no ready TFM is eligible"):
        route(
            rows=10_000,
            capabilities=RouterCapabilities(True, True, False, None, True, True),
            path_override="tfm",
        )


def test_gbdt_override_is_persistable_even_when_tfm_is_eligible() -> None:
    decision = route(
        rows=500,
        capabilities=RouterCapabilities(True, True, False, None, True, True),
        path_override="gbdt",
    )

    assert decision.path == "gbdt"
    assert decision.engine == "autogluon.tabular"
    assert decision.override == "gbdt"
    assert "user explicitly selected" in decision.rationale


def test_large_feature_count_falls_back_when_tfms_exceed_supported_ranges() -> None:
    decision = route(
        rows=2_000,
        capabilities=RouterCapabilities(True, True, True, None, True, True),
        feature_count=6_001,
    )

    assert decision.path == "gbdt"
    assert any("features exceed" in reason for reason in decision.exclusions)


def test_package_presence_is_not_checkpoint_readiness() -> None:
    decision = route(
        rows=500,
        capabilities=RouterCapabilities(True, True, False),
    )
    assert decision.path == "gbdt"
    assert any(
        "readiness has not been verified" in reason for reason in decision.exclusions
    )


def test_tfm_override_selects_only_a_ready_eligible_tfm() -> None:
    decision = route(
        rows=500,
        capabilities=RouterCapabilities(True, True, False, None, True, True),
        path_override="tfm",
    )
    assert decision.path == "tfm"
    assert decision.engine == "tabpfn"
    assert decision.selection_basis == "explicit_user_override"


READY_GPU = RouterCapabilities(True, True, True, tabpfn_ready=True, tabicl_ready=True)


@pytest.mark.parametrize(
    ("rows", "features", "expected_path", "expected_engine"),
    [
        (1_250, 100, "tfm", "tabpfn"),
        (1_252, 100, "tfm", "tabicl"),
        (12_500, 100, "tfm", "tabicl"),
        (12_502, 100, "gbdt", "autogluon.tabular"),
        (1_250, 101, "gbdt", "autogluon.tabular"),
    ],
)
def test_automatic_accuracy_selects_family_then_engine(
    rows, features, expected_path, expected_engine
):
    decision = route(rows=rows, feature_count=features, capabilities=READY_GPU)
    assert decision.path == decision.stage_1.path == expected_path
    assert decision.engine == expected_engine
    assert decision.selection_basis == "accuracy_profile_rule"
    assert decision.eligible_tfms == ["tabpfn", "tabicl"]
    assert decision.performance_evidence_used is False
    assert decision.override is None
    assert decision.stage_2 is None
    assert decision.tfm_engine_basis == (
        "scale_policy" if expected_path == "tfm" else None
    )


def test_missing_target_rows_are_excluded_before_applying_cpu_limits():
    dataset = profile(rows=1400)
    dataset["columns"][-1]["missing_count"] = 150
    decision = route_training(
        profile=dataset,
        target_column="target",
        task_type="classification",
        test_size=0.2,
        capabilities=READY_GPU,
        hardware_constraint="cpu_only",
    )
    assert decision.training_rows == 1000
    assert decision.engine == "tabpfn"
    assert decision.device == "cpu"
    assert "1,000 training rows" in decision.rationale


def test_speed_rejects_cuda_measurement_when_cpu_only():
    decision = route(
        rows=500,
        capabilities=READY_GPU,
        priority="speed",
        hardware_constraint="cpu_only",
        performance_evidence={
            "validated": True,
            "objective": "end_to_end_latency",
            "hardware": "cuda",
            "path": "tfm",
            "engine": "tabpfn",
            "p95_seconds": 1.5,
            "training_rows_max": 1000,
            "feature_count_max": 20,
        },
    )
    assert decision.path == "gbdt"
    assert not decision.performance_evidence_used


def measurement(**changes):
    values = {
        "evidence_id": "test-pair",
        "validated": True,
        "objective": "predictive_quality",
        "task_type": "classification",
        "metric": "accuracy",
        "class_count": 2,
        "hardware": "cuda",
        "time_limit_seconds": 60,
        "test_size": 0.2,
        "training_rows_min": 100,
        "training_rows_max": 20000,
        "feature_count_min": 1,
        "feature_count_max": 110,
        "tfm_engine": "tabicl",
        "gbdt_value": 0.9,
        "tfm_value": 0.8,
    }
    return RoutingEvidence.model_validate({**values, **changes})


def measured_route(*records, **changes):
    options = {
        "profile": profile(rows=500),
        "target_column": "target",
        "task_type": "classification",
        "test_size": 0.2,
        "capabilities": READY_GPU,
        "measurements": records,
    }
    return route_training(**{**options, **changes})


def test_measurements_reverse_both_profile_defaults_and_preserve_selected_engine():
    gbdt = measured_route(measurement())
    assert gbdt.path == "gbdt" and gbdt.stage_2 is None
    assert gbdt.stage_1.evidence_id == "test-pair"
    assert gbdt.performance_evidence_used
    tfm = measured_route(
        measurement(tfm_value=0.92),
        profile=profile(rows=500, feature_count=101),
        choose_tfm_offline=lambda *_: pytest.fail("Stage 1 already selected an engine"),
        choose_joint_portfolio=lambda *_: pytest.fail(
            "Stage 1 already selected a family"
        ),
    )
    assert tfm.path == "tfm"
    assert tfm.engine == "tabicl"
    assert tfm.tfm_engine_basis == "validated_measurement"
    assert measured_route(measurement(tfm_value=0.9)).path == "gbdt"


@pytest.mark.parametrize(
    "changes",
    [
        {"validated": False},
        {"hardware": "cpu"},
        {"class_count": 3},
        {"test_size": 0.25},
        {"objective": "end_to_end_latency"},
        {"metric": "log_loss"},
        {"time_limit_seconds": 30},
        {"training_rows_min": 401},
        {"feature_count_min": 3},
        {"task_type": "regression", "class_count": None, "metric": "r2"},
    ],
)
def test_mismatched_evidence_leaves_accuracy_rule_in_control(changes):
    decision = measured_route(measurement(**changes))
    assert not decision.performance_evidence_used
    assert decision.engine == "tabpfn"
    assert decision.stage_1.evidence_id is None


def test_ambiguous_or_ineligible_records_do_not_determine_the_route():
    ambiguous = measured_route(
        measurement(), measurement(evidence_id="other", tfm_value=0.99)
    )
    assert not ambiguous.performance_evidence_used
    assert any("ambiguous" in reason for reason in ambiguous.exclusions)
    decision = measured_route(measurement(tfm_value=0.99), profile=profile(rows=200))
    assert decision.engine == "tabpfn"
    assert decision.tfm_engine_basis == "only_eligible"
    assert not decision.performance_evidence_used


def test_regression_accuracy_compares_error_in_original_units():
    decision = measured_route(
        measurement(
            task_type="regression",
            class_count=None,
            metric="root_mean_squared_error",
            gbdt_value=10,
            tfm_value=8,
        ),
        task_type="regression",
    )
    assert decision.performance_evidence_used and decision.engine == "tabicl"
    assert "root_mean_squared_error" in decision.rationale


def test_overrides_explainability_and_hard_gates_precede_measurements():
    record = measurement(tfm_value=0.99)
    assert measured_route(record, path_override="gbdt").path == "gbdt"
    assert measured_route(measurement(), path_override="tfm").engine == "tabpfn"
    explain = measured_route(
        record,
        priority="explainability",
        choose_joint_portfolio=lambda *_: pytest.fail(
            "Accuracy portfolio used for explainability"
        ),
    )
    assert explain.path == "gbdt" and explain.stage_2 is None
    unavailable = measured_route(
        record, capabilities=RouterCapabilities(True, True, True)
    )
    assert unavailable.path == "gbdt"
    assert not unavailable.performance_evidence_used
    assert not unavailable.eligible_tfms
    speed = measured_route(
        priority="speed",
        choose_joint_portfolio=lambda *_: pytest.fail(
            "Accuracy portfolio used for speed"
        ),
    )
    assert speed.path == "gbdt"


@pytest.mark.parametrize(
    ("comparisons", "support"),
    [
        ([("a", 0.8), ("b", 0.8), ("c", 0.8)], ("a", "b", "c")),
        ([("a", 0.8), ("b", 0.8), ("c", 0.895)], ("a", "b")),
        ([("a", 0.8), ("b", 0.8), ("c", 0.905)], ("a", "b")),
        ([("a", 0.8), ("b", 0.8), ("c", 0.97)], ()),
        ([("a", 0.8), ("a", 0.97), ("b", 0.8), ("c", 0.9)], ()),
        ([("a", 0.8), ("a", 0.8), ("b", 0.9), ("c", 0.9)], ()),
        ([("a", 0.8), ("a", 0.8), ("b", 0.8)], ()),
        ([("a", 0.8), ("b", 0.8), ("c", None)], ()),
    ],
)
def test_profiled_evidence_requires_independent_agreement_for_the_dispatch_engine(
    comparisons, support
):
    signals = FamilySignals(
        numeric_nonlinear_gain=0.35,
        numeric_linear_signal=0.2,
        categorical_signal=0.0,
        categorical_fraction=0.0,
    )
    records = tuple(
        ProfiledRoutingEvidence(
            **measurement(
                tfm_engine="tabicl" if value is None else "tabpfn",
                tfm_value=value if value is not None else 0.8,
            ).model_dump(),
            dataset_group=group,
            profile_version="training_signals_v1",
            signals=signals,
        )
        for group, value in comparisons
    )
    decision = measured_route(
        profiled_measurements=records,
        load_training_signals=lambda: signals,
    )
    assert decision.path == ("gbdt" if support else "tfm")
    assert decision.performance_evidence_used == bool(support)
    assert decision.stage_1.evidence_groups == support


def test_profiled_tfm_win_reverses_wide_fallback_without_a_trial():
    signals = FamilySignals(
        numeric_nonlinear_gain=0.0,
        numeric_linear_signal=0.35,
        categorical_signal=0.0,
        categorical_fraction=0.0,
    )
    records = tuple(
        ProfiledRoutingEvidence(
            **measurement(
                tfm_engine="tabpfn",
                tfm_value=0.9 if group == "c" else 0.95,
            ).model_dump(),
            dataset_group=group,
            profile_version="training_signals_v1",
            signals=signals,
        )
        for group in ("a", "b", "c")
    )
    decision = measured_route(
        profiled_measurements=records,
        load_training_signals=lambda: signals,
        profile=profile(rows=500, feature_count=101),
        choose_tfm_offline=lambda *_: pytest.fail("Stage 1 already selected an engine"),
        choose_joint_portfolio=lambda *_: pytest.fail(
            "Stage 1 already selected a family"
        ),
    )
    assert decision.engine == "tabpfn" and decision.stage_2 is None
    assert decision.stage_1.basis == "validated_profile_accuracy_evidence"
    assert decision.stage_1.evidence_groups == ("a", "b")
    assert decision.as_dict()["training_signals"] == signals.model_dump()
