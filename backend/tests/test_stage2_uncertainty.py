import copy
import math

import pytest
from pydantic import ValidationError

from backend.app.pipeline import stage2_uncertainty as selector
from backend.app.pipeline.stage2_uncertainty import (
    Calibration,
    SupportGroup,
    UncertainTask,
    UncertaintyArtifact,
    distribution,
    evaluate_task,
    expand_features,
)
from backend.app.pipeline.stage2_uncertainty_training import Trainer


def model_fixture(features, mean=0.04):
    ids = tuple(f"group-{i}" for i in range(16))
    task = "regression" if features[10] == 0 else "classification"
    return UncertainTask(
        kind="prior",
        enabled=True,
        quantile=0.75,
        min_gain=0.005,
        center=tuple(features),
        scale=(1.0,) * len(features),
        coefficients=tuple((mean, *([0.0] * len(features))) for _ in range(32)),
        groups=tuple(
            SupportGroup(
                dataset_id=n, features=tuple(features), split_variance=0.0001, splits=3
            )
            for n in ids
        ),
        calibration={
            selector.stratum(features, task): Calibration(
                overprediction=1.0, underprediction=1.0, dataset_ids=ids
            )
        },
    )


def observations():
    features = [
        9.0,
        3.0,
        0.0,
        0.0,
        0.2,
        0.1,
        0.0,
        0.0,
        0.5,
        1.0,
        math.log2(3),
        0.1,
        0.5,
        0.2,
    ]
    return [
        {
            "dataset": f"group-{i:02}",
            "task": "classification",
            "seed": 0,
            "features": features.copy(),
            "scores": {"tabpfn": 0.8, "tabicl": 0.8 + (i - 8) * 0.001},
        }
        for i in range(16)
    ]


def test_repeated_split_variation_increases_predictive_uncertainty():
    fixed = observations()
    for row in fixed:
        row["scores"]["tabicl"] = 0.8
    noisy = copy.deepcopy(fixed)
    noisy.extend(
        [
            {
                **copy.deepcopy(fixed[0]),
                "seed": i,
                "scores": {"tabpfn": 0.8, "tabicl": v},
            }
            for i, v in ((1, 0.77), (2, 0.83))
        ]
    )
    ids = tuple(sorted({r["dataset"] for r in fixed}))
    first, second = Trainer(fixed, "classification"), Trainer(noisy, "classification")
    query = expand_features(fixed[0]["features"])
    assert (
        distribution(second.fit(ids, "prior"), query, "classification")[1]
        > 5 * distribution(first.fit(ids, "prior"), query, "classification")[1]
    )
    assert len(second.rows) == len(first.rows) == 16


def test_excluded_dataset_cannot_affect_fit_or_uncertainty_calibration():
    rows = observations()
    changed = copy.deepcopy(rows)
    changed[-1]["scores"]["tabicl"] = 0.01
    changed[-1]["features"][4] = 0.999
    original = Trainer(rows, "classification")
    mutated = Trainer(changed, "classification")
    train = tuple(sorted(original.rows))[:-1]
    a = original.model(train, "ridge", 0.75, 0.005)
    b = mutated.model(train, "ridge", 0.75, 0.005)
    assert a.model_dump_json() == b.model_dump_json()


def test_runtime_switch_requires_supported_positive_lower_bound(tmp_path, monkeypatch):
    monkeypatch.setattr(selector, "adapter_signature", lambda: "a" * 64)
    features = expand_features(observations()[0]["features"])
    model = model_fixture(features)
    artifact = UncertaintyArtifact(
        version="cpu_tfm_uncertainty_v1",
        model_id="fixture",
        adapter_signature="a" * 64,
        test_size=0.2,
        models={"classification": model},
    )
    path = tmp_path / "model.json"
    path.write_text(artifact.model_dump_json())
    assert (
        selector.uncertainty_choice(
            path, features, "classification", "cpu", "accuracy", 0.2
        )[0]
        == "tabicl"
    )
    assert evaluate_task(model, [13.0, *features[1:]], "classification").engine is None
    uncertain = model.model_copy(
        update={
            "calibration": {
                "binary": Calibration(
                    overprediction=8.0,
                    underprediction=1.0,
                    dataset_ids=tuple(g.dataset_id for g in model.groups),
                )
            }
        }
    )
    assert evaluate_task(uncertain, features, "classification").engine is None
    for device, metric, test_size in (
        ("cuda", "accuracy", 0.2),
        ("cpu", "roc_auc", 0.2),
        ("cpu", "accuracy", 0.3),
    ):
        assert (
            selector.uncertainty_choice(
                path, features, "classification", device, metric, test_size
            )[0]
            is None
        )
    rejected = artifact.model_copy(
        update={
            "models": {"classification": model.model_copy(update={"enabled": False})}
        }
    )
    path.write_text(rejected.model_dump_json())
    assert (
        selector.uncertainty_choice(
            path, features, "classification", "cpu", "accuracy", 0.2
        )[0]
        is None
    )


def test_artifact_rejects_invalid_scales_and_duplicate_support():
    features = expand_features(observations()[0]["features"])
    raw = model_fixture(features).model_dump()
    with pytest.raises(ValidationError):
        UncertainTask.model_validate({**raw, "scale": (0.0,) * len(features)})
    with pytest.raises(ValidationError):
        UncertainTask.model_validate({**raw, "groups": (raw["groups"][0],) * 16})


def test_coverage_criteria_must_match_the_same_groups():
    features = expand_features(observations()[0]["features"])
    model = model_fixture(features)
    scale = list(model.scale)
    scale[4] = 0.01
    groups = []
    for i, group in enumerate(model.groups):
        profile = list(features)
        if i < 8:
            profile[0] = 15.0  # Close under standardized RMS, outside the size window.
        else:
            profile[4] = 0.9  # Right size, but a distant training-signal profile.
        groups.append(group.model_copy(update={"features": tuple(profile)}))
    model = model.model_copy(update={"groups": tuple(groups), "scale": tuple(scale)})
    assert evaluate_task(model, features, "classification").engine is None


def test_duplicate_split_does_not_create_more_training_evidence():
    rows = observations()
    with pytest.raises(ValueError, match="Duplicate split"):
        Trainer([*rows, copy.deepcopy(rows[0])], "classification")
