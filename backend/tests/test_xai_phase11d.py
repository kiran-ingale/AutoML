from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from xgboost import XGBClassifier

from backend.app.pipeline.xai.calibration import calculate
from backend.app.pipeline.xai.contracts import Options
from backend.app.pipeline.xai.runner import run_audit
from backend.app.pipeline.xai.verification import verify_bundle
from backend.tests.test_xai import dataset, read, save


def test_equal_support_and_exclusions():
    frame = pd.DataFrame({"g": ["a", "a", "b", "b", " ", None]})
    a = SimpleNamespace(
        options=Options(protected=["g"], minimum_group=2), limitations=[]
    )
    probs = np.array(
        [[0.1, 0.9], [0.2, 0.8], [0.95, 0.05], [0.85, 0.15], [0, 1], [0, 1]]
    )
    calculate(
        a,
        frame,
        [1, 0, 0, 0, 1, 1],
        probs.argmax(axis=1),
        probs,
        [0, 1],
        SimpleNamespace(check=lambda: None),
    )
    assert len(a.calibration) == 2
    b = a.calibration[0]
    assert (b.band, b.n, b.correct, b.other, b.other_correct) == (4, 2, 1, 2, 2)
    assert b.confidence == pytest.approx(0.85) and b.other_confidence == pytest.approx(
        0.90
    )
    assert "Excluded 2" in a.limitations[0]


@pytest.mark.parametrize("minimum", [2, 60])
def test_recorded_calibration(tmp_path, minimum):
    p = dataset(2)
    m = XGBClassifier(n_estimators=6, n_jobs=1).fit(p.X_train_raw, p.y_train)
    path = save(tmp_path, p, m, "xgboost")
    folder = run_audit(
        path,
        p,
        model=m,
        options=Options(
            protected=["group"], minimum_group=minimum, calibration_by_group=True
        ),
    )
    a = read(folder)
    assert a.status == "completed" and bool(a.calibration) == (minimum == 2)
    assert verify_bundle(folder)["reports_reproduced"]
    assert "probabilities match results" in (folder / "audit-print.html").read_text(
        encoding="utf8"
    )
