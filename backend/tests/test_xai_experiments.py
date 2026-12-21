from pathlib import Path

import pandas as pd
import pytest

from backend.app.pipeline.xai.contracts import Audit
from backend.app.pipeline.xai.experiments import experiment
from backend.app.pipeline.xai.validation import validate_dataset


@pytest.mark.parametrize("name", ["synthetic_classification", "synthetic_regression"])
def test_simulated_features_and_reproducibility(name):
    x, y, _, _ = experiment(name)
    other, z, _, _ = experiment(name)
    pd.testing.assert_frame_equal(x, other)
    pd.testing.assert_series_equal(y, z)
    assert x.signal.corr(x.correlated) > 0.95
    assert abs(x.noise.corr(y)) < 0.1


@pytest.mark.parametrize(
    "name,outputs,k",
    [("breast_cancer", 1, 5), ("wine", 3, 5), ("synthetic_regression", 1, 2)],
)
def test_benchmark_compares_correct_output_twice(tmp_path, name, outputs, k):
    result = validate_dataset(tmp_path, name, plots=False)
    assert result["verification"]["reports_reproduced"]
    assert result["resampling_status"] == "completed"
    comparisons = result["stability"]["comparisons"]
    assert len(comparisons) == 2 * outputs
    folder = Path(tmp_path / result["report"]).parent
    audit = Audit.model_validate_json((folder / "explanation.json").read_bytes())
    assert all(row["top_k"] == k for row in comparisons)
    assert [row["output"] for row in comparisons] == [
        o.label for o in audit.outputs for _ in range(2)
    ]
    assert not any("Diagnostics incomplete" in line for line in audit.limitations)


def test_bad_external_data_never_silently_substituted(tmp_path):
    with pytest.raises(ValueError, match="trusted local"):
        experiment("california_housing")
    (tmp_path / "titanic.csv").write_text("untrusted")
    with pytest.raises(ValueError, match="pinned"):
        experiment("titanic", tmp_path)
