"""Independent, network-free checks of the offline 8B study."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from backend.app.pipeline.xai.faithfulness import agreement, perturb, ranking
from backend.app.pipeline.xai.research_controls import (
    fairness_controls,
    review_inputs,
    split_matches,
    synthetic_controls,
)
from backend.app.pipeline.xai.research_metrics import aggregate, checked_trial
from backend.app.pipeline.xai.research_study import ENGINES, prepare, trial


def test_average_raw_output_ranking():
    outputs = [
        SimpleNamespace(importance={"b": 0, "a": 4}),
        SimpleNamespace(importance={"a": 0, "b": 4}),
    ]
    assert list(ranking(outputs).items()) == [("a", 2), ("b", 2)]
    outputs[0].importance.pop("a")
    with pytest.raises(ValueError):
        ranking(outputs)


def test_agreement_by_name():
    a = {"a": 3, "b": 2, "c": 1}
    b = {"c": 3, "a": 1, "b": 2}
    assert agreement(a, b, 2) == {"spearman": -1, "overlap": 0.5, "k": 2}
    assert agreement(a, dict.fromkeys(a, 1))["spearman"] is None
    with pytest.raises(ValueError):
        agreement(a, {"x": 2})


class Signal:
    classes_ = np.array([0, 1])

    def predict(self, x):
        return x.signal.to_numpy()

    def predict_proba(self, x):
        return np.column_stack([1 - x.signal, x.signal])


@pytest.mark.parametrize("classification", [True, False])
def test_perturb_known_shift(classification):
    x = pd.DataFrame({"signal": [0, 1] * 20, "unused": [1, 2] * 20})
    original = x.copy()
    ranks = {"unused": 0, "signal": 1}
    result = perturb(Signal(), x, x.signal, ranks, classification, seed=12)
    assert result == perturb(Signal(), x, x.signal, ranks, classification, seed=12)
    pd.testing.assert_frame_equal(x, original)
    expected = (
        x.signal.to_numpy()[np.random.default_rng(12).permutation(len(x))] != x.signal
    ).mean()
    assert result["trials"]["top"][0]["shift"] == pytest.approx(expected)
    assert result["mean_shift"]["bottom"] == 0
    assert result["mean_shift"]["top"] > 0
    with pytest.raises(ValueError):
        perturb(Signal(), x, x.signal.iloc[::-1], ranks, classification)


def test_copy_control_and_noise():
    out = synthetic_controls()
    assert not out["clean"]
    assert out["duplicate"][0]["measures"]["matches"] == 1
    assert out["noisy_proxy"][0]["measures"]["balanced_accuracy"] > 0.95


def test_known_gap_and_low_support():
    cases = fairness_controls()
    assert cases["equal"]["measures"]["holm_p"] == 1
    assert cases["gap"]["measures"]["gap"] == pytest.approx(-0.4)
    assert cases["gap"]["measures"]["holm_p"] < 0.05
    assert cases["small"]["suppressed"]


@pytest.mark.parametrize(
    "kind,left,right,count",
    [
        ("time", [2, 4], [4, 5], 1),
        ("time", [2, 4], [5, 6], 0),
        ("entity", [2, 4], [2, 2, 3], 2),
        ("entity", [2, 4], [3, 5], 0),
    ],
)
def test_split_controls(kind, left, right, count):
    assert split_matches(left, right, kind) == count


def test_training_only_review():
    x = pd.DataFrame(
        {"a": range(100), "b": np.arange(100) ** 2, "late": ["known"] * 100}
    )
    y = x.a + x.b
    found = review_inputs(x, y, ["late", "absent"])
    assert found["declared_late"] == ["late"]
    assert found["exact_sums"] == [["a", "b"]]
    assert not review_inputs(x, y + 1)["exact_sums"]
    assert review_inputs(pd.DataFrame(np.ones((100, 33))), y)["pair_scan"] == "skipped"
    with pytest.raises(ValueError):
        review_inputs(x, y.iloc[::-1])


@pytest.mark.parametrize("engine", ENGINES)
def test_verified_and_independent(tmp_path, engine):
    rng = np.random.default_rng(13)
    frame = pd.DataFrame(rng.normal(size=(1000, 6)), columns=list("abcdef"))
    frame["target"] = (frame.a > 0).astype(int)
    info = {"dataset": "example", "class_names": ["no", "yes"], "training_prefix": 850}
    p, external = prepare(frame, info)
    assert not set(external.index) & (set(p.y_train.index) | set(p.y_validation.index))
    folder = tmp_path / "example" / engine / "42"
    result = trial(p, external, info, engine, 42, folder)
    assert result["external"]["rows"] == 150
    assert result["faithfulness"]["rows"] == 42
    path = folder / "trial.json"
    path.write_text(json.dumps(result))
    verified = checked_trial(folder)
    assert set(verified["sample"]).isdisjoint(result["probe_ids"])
    with pytest.raises(ValueError, match="Incomplete"):
        aggregate([verified])
    result["probe_ids"][0] = verified["sample"][0]
    path.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="Overlapping"):
        checked_trial(folder)

    result["probe_ids"] = verified["probe_ids"].copy()
    result["probe_ids"][0] = result["probe_ids"][1]
    result["faithfulness"]["rows"] -= 1
    path.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="duplicated"):
        checked_trial(folder)

    result["faithfulness"]["rows"] += 1
    result["probe_ids"] = verified["probe_ids"]
    result["faithfulness"]["mean_shift"]["top"] += 1
    path.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="permutation"):
        checked_trial(folder)
