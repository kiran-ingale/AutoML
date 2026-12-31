import json
import math

import pytest
from pydantic import ValidationError

from backend.app.pipeline.portfolio_router import FEATURE_NAMES
from backend.app.pipeline.router import RouterCapabilities, route_training
from backend.app.pipeline.stage1_hybrid import (
    HybridArtifact,
    HybridDecision,
    choose_hybrid,
    score_family,
)
from backend.app.pipeline.stage1_hybrid_training import (
    Corpus,
    Observation,
    fit_head,
    train,
)
from backend.app.schemas.routing import RoutingEvidence
from backend.app.schemas.training import TrainingRequest

CPU = RouterCapabilities(True, True, False, tabpfn_ready=True, tabicl_ready=True)
ROW = (math.log2(400), 2.0) + (0.0,) * 8 + (math.log2(3), 0.0, 0.0, 0.0)


def observations():
    return tuple(
        Observation(
            source=f"s{i}",
            task="classification",
            features=(*ROW[:2], i / 10, *ROW[3:]),
            benefit=(i - 5) * 0.02,
        )
        for i in range(10)
    )


@pytest.fixture
def model():
    return train(
        Corpus(
            feature_names=FEATURE_NAMES,
            hardware="cpu",
            tfm_engine="tabpfn",
            search_seconds=60,
            test_size=0.2,
            package_versions={"tabpfn": "1", "autogluon.tabular": "1"},
            observations=observations(),
        )
    )


def test_source_weight_and_holdout_errors(model):
    records = observations()
    head = model.models["classification"]
    duplicate = fit_head([*records, *([records[0]] * 8)])
    assert head.sources == duplicate.sources == 10
    assert head.coefficients == pytest.approx(duplicate.coefficients)
    assert head.overprediction == pytest.approx(duplicate.overprediction)
    assert head.underprediction == pytest.approx(duplicate.underprediction)
    assert head.overprediction > 0 and head.underprediction > 0
    assert head.coefficients[2] > 0
    with pytest.raises(ValueError, match="independent"):
        fit_head([records[0]] * 20)
    assert HybridArtifact.model_validate_json(model.model_dump_json()) == model


@pytest.mark.parametrize(
    "gain,expected",
    [(0.06, "gbdt"), (-0.06, "tfm"), (0.03, None), (-0.03, None), (0.0, None)],
)
def test_only_switch_if_entire_range_clears_margin(model, gain, expected):
    head = model.models["classification"]
    fitted = head.model_copy(
        update={"intercept": gain, "overprediction": 0.02, "underprediction": 0.02}
    )
    artifact = model.model_copy(update={"models": {"classification": fitted}})
    outcome = score_family(artifact, "classification", head.center, "tfm")
    assert outcome.recommendation == expected
    assert outcome.estimate == pytest.approx(gain)
    assert outcome.lower == pytest.approx(gain - 0.02)
    assert outcome.upper == pytest.approx(gain + 0.02)
    assert outcome.margin == 0.01


@pytest.mark.parametrize(
    "damage",
    [
        "missing",
        "invalid",
        "feature_order",
        "coefficients",
        "negative_error",
        "nonfinite",
        "packages",
        "budget",
        "tfm",
    ],
)
def test_bad_artifact_never_reads_rows(model, tmp_path, damage, monkeypatch):
    path = tmp_path / "model.json"
    monkeypatch.setattr("importlib.metadata.version", lambda _: "1")
    raw = model.model_dump(mode="json")
    head = raw["models"]["classification"]
    if damage == "invalid":
        path.write_bytes(b"{}[")
    elif damage != "missing":
        if damage == "feature_order":
            raw["feature_names"].reverse()
        if damage == "coefficients":
            head["coefficients"].pop()
        if damage == "negative_error":
            head["overprediction"] = -0.1
        if damage == "nonfinite":
            head["intercept"] = math.nan
        if damage == "packages":
            raw["package_versions"]["tabpfn"] = "2"
        if damage == "budget":
            raw["search_seconds"] = 8
        if damage == "tfm":
            raw["tfm_engine"] = "tabicl"
        path.write_text(json.dumps(raw))
    outcome = choose_hybrid(
        path, "classification", "gbdt", lambda: pytest.fail("unexpected features")
    )
    assert outcome.recommendation is None and outcome.rule_path == "gbdt"
    assert outcome.rationale


def test_out_of_support_and_invalid_inputs(model):
    for features in ((1.0,), (10.5, *ROW[1:]), (*ROW[:-1], math.nan), (*ROW[:-1], 0.9)):
        assert (
            score_family(model, "classification", features, "tfm").recommendation
            is None
        )
    with pytest.raises(ValidationError):
        TrainingRequest(
            target_column="target",
            task_type="classification",
            stage1_hybrid_path="mine",
        )


def route(**kwargs):
    args = {
        "profile": {
            "rows": 500,
            "columns": [{"name": "x"}, {"name": "target", "cardinality": 2}],
        },
        "target_column": "target",
        "task_type": "classification",
        "test_size": 0.2,
        "capabilities": CPU,
        "choose_hybrid_family": lambda _: pytest.fail("Unexpected ML call"),
    }
    return route_training(**{**args, **kwargs})


@pytest.mark.parametrize(
    "option,engine",
    [
        ({"priority": "speed"}, "autogluon.tabular"),
        ({"priority": "explainability"}, "autogluon.tabular"),
        ({"path_override": "gbdt"}, "autogluon.tabular"),
        ({"path_override": "tfm"}, "tabpfn"),
        ({"test_size": 0.25}, "tabpfn"),
        ({"time_limit_seconds": 8}, "tabpfn"),
        ({"evaluation_metric": "f1"}, "tabpfn"),
        (
            {
                "capabilities": RouterCapabilities(
                    True, True, True, tabpfn_ready=True, tabicl_ready=True
                )
            },
            "tabpfn",
        ),
        (
            {"capabilities": RouterCapabilities(True, True, False, tabicl_ready=True)},
            "tabicl",
        ),
        (
            {"capabilities": RouterCapabilities(False, False, False)},
            "autogluon.tabular",
        ),
        ({"measurement_warning": "invalid"}, "tabpfn"),
        ({"choose_joint_portfolio": lambda *args: None}, "tabpfn"),
    ],
)
def test_requirements_and_supported_scope(option, engine):
    assert route(**option).engine == engine


def test_evidence_and_ambiguous_evidence_take_precedence():
    evidence = RoutingEvidence(
        evidence_id="matched",
        validated=True,
        objective="predictive_quality",
        task_type="classification",
        metric="accuracy",
        hardware="cpu",
        time_limit_seconds=60,
        test_size=0.2,
        training_rows_min=350,
        training_rows_max=450,
        feature_count_min=1,
        feature_count_max=5,
        class_count=2,
        tfm_engine="tabicl",
        gbdt_value=0.65,
        tfm_value=0.84,
    )
    decision = route(measurements=(evidence,))
    assert decision.engine == "tabicl" and decision.hybrid is None
    assert route(measurements=(evidence, evidence)).engine == "tabpfn"


def test_no_speculative_stage2_call():
    calls = []

    def engine_choice(*_):
        calls.append("stage2")
        return "tabicl", ("one", "two", "three"), "supported"

    decision = route(choose_tfm_offline=engine_choice)
    assert (
        decision.engine == "tabicl"
        and decision.tfm_engine_basis == "offline_tfm_evidence"
    )
    assert decision.hybrid.recommendation is None
    assert calls == ["stage2"]


def test_single_eligible_tabpfn_can_use_ml():
    decision = route(
        capabilities=RouterCapabilities(True, False, False, tabpfn_ready=True),
        choose_hybrid_family=lambda rule: HybridDecision(
            rule, "gbdt", "Strong.", "synthetic"
        ),
    )
    assert decision.engine == "autogluon.tabular"
    assert decision.stage_2 is None and decision.performance_evidence_used
    assert decision.stage_1.evidence_id == "synthetic"
