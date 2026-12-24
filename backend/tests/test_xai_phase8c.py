"""Offline tests for the fixed study comparison."""

import json

import pytest

from backend.app.pipeline.xai import research_report as report
from backend.app.pipeline.xai.research_evidence import check_series, selection, wrappers


@pytest.mark.parametrize("score", [1.1, -1, float("nan"), float("inf")])
def test_invalid_holdout(score):
    row = {
        "dataset": "adult",
        "primary": "accuracy",
        "test": 6513,
        "explained": 128,
        "metrics": {"accuracy": 0.88},
        "baseline": 0.77,
        "external": {"score": score, "rows": 16281},
    }
    with pytest.raises(ValueError, match="performance"):
        check_series([row])
    row["external"] = None
    with pytest.raises(ValueError, match="holdout"):
        check_series([row])


def test_group_direction_and_support():
    measures = {"gap": -0.2, "group_rate": 0.1, "other_rate": 0.3, "other_rows": 4355}
    finding = {
        "rows": 2158,
        "detail": "sex=Female, selection rate for class 1 versus remaining eligible rows",
        "measures": measures,
    }
    row = {"engine": "catboost", "training_seed": 73, "fairness": [finding]}
    assert selection(row)["gap"] == -0.2
    measures["gap"] = 0.2
    with pytest.raises(ValueError, match="Inconsistent"):
        selection(row)
    measures["gap"] = -0.2
    finding["rows"] = 100
    with pytest.raises(ValueError, match="Inconsistent"):
        selection(row)
    row["fairness"].append(finding)
    with pytest.raises(ValueError, match="Expected one"):
        selection(row)


def test_no_report_on_missing_evidence(tmp_path):
    dest = tmp_path / "out"
    with pytest.raises(FileNotFoundError):
        report.build(tmp_path / "study", dest)
    assert not dest.exists()


def test_disallow_adapter_escape(tmp_path):
    (tmp_path / "adapters.json").write_text(
        json.dumps({"GBM": {"report": "GBM/../../audit.html"}})
    )
    with pytest.raises(ValueError, match="path"):
        wrappers(tmp_path)


def test_no_nested_output(tmp_path):
    with pytest.raises(ValueError, match="outside"):
        report.build(tmp_path, tmp_path / "study")


def test_invalid_bar():
    with pytest.raises(ValueError, match="scale"):
        report.bar(-0.1)


def test_matching_print_and_screen(tmp_path, monkeypatch):
    configs = []
    groups = []
    for name in report.DATA:
        for engine in report.MODELS:
            configs.append(
                {
                    "dataset": name,
                    "engine": engine,
                    "beats_bottom": 3,
                    "beats_random": 2,
                    "seed_top5": 0.6,
                    "mean_recall": 0.16,
                    "mean": 0.89,
                    "min": 0.88,
                    "max": 0.9,
                    "test": 200,
                    "external": None,
                    "baseline": 0.75,
                    "metric": "accuracy"
                    if name not in ("bike", "concrete")
                    else "root_mean_squared_error",
                    "probe_n": 72,
                    "top": 0.122,
                    "bottom": 0,
                    "random": 0.08,
                    "sample64_top5": 0.8,
                    "sample128_top5": 1,
                    "suppressed": 1,
                }
            )
            if name == "adult":
                groups.extend(
                    [{"engine": engine, "female": 0.1, "male": 0.3, "gap": -0.2}] * 3
                )
    data = {
        "configs": configs,
        "groups": groups,
        "pairs": [],
        "adapters": [["XGB", "unsupported", "<script>"]],
        "equal_gap": 0,
        "planted_gap": -0.4,
        "small_suppressed": True,
    }
    monkeypatch.setattr(report, "collect", lambda root: data)
    dest = tmp_path / "report"
    report.build(tmp_path / "source", dest)
    html = (dest / "index.html").read_text(encoding="utf8")
    printable = (dest / "print.html").read_text(encoding="utf8")
    assert html.split("<main>")[1] == printable.split("<main>")[1]
    assert "<nav>" in html and "<nav>" not in printable
    assert "<script>" not in html and "&lt;script&gt;" in html
    assert html.count("<section ") == 4
    assert html.count("Next step") == html.count("Warning") == 5
    assert "36/54" in html and "-20.00 pp" in html and "0.1220" in html
    assert json.loads((dest / "evidence.json").read_bytes()) == data
    with pytest.raises(FileExistsError):
        report.build(tmp_path / "source", dest)
