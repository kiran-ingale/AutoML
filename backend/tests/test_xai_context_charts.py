from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from backend.app.pipeline.xai import visualizations
from backend.app.pipeline.xai.contracts import Options
from backend.app.pipeline.xai.runner import run_audit
from backend.app.pipeline.xai.verification import verify_bundle
from backend.tests.test_xai import dataset, read, save


def test_matrix():
    x = np.arange(20, dtype=float)
    frame = pd.DataFrame({"a": x, "b": -x, "c": 1, "d": [1] * 9 + [None] * 11})
    charts = {}

    def collect(fig, name):
        charts[name] = fig.axes[0]
        plt.close(fig)

    visualizations.context_charts(frame, SimpleNamespace(stability=None), collect)
    ax = charts["correlation_test.png"]
    values = ax.images[0].get_array()
    assert values[0, 1] == -1 and values.mask[0, 2] and values.mask[0, 3]
    assert ax.texts[3].get_text() == "—\nn=9"
    assert charts["missing_test.png"].images[0].get_array()[0, 0] == 0.55


def test_extra_charts(tmp_path, monkeypatch):
    p = dataset(0)
    m = XGBRegressor(n_estimators=5, n_jobs=1).fit(p.X_train_raw, p.y_train)
    path = save(tmp_path, p, m, "xgboost")
    opts = Options(error_charts=True, individual_examples="exclude")
    folder = run_audit(path, p, model=m, options=opts, plots=True)
    assert verify_bundle(folder)["reports_reproduced"]
    assert all(
        (folder / "plots" / name).is_file()
        for name in ["missing_test.png", "correlation_test.png", "stability_0.png"]
    )

    def fail(*args):
        raise RuntimeError("private")

    monkeypatch.setattr(visualizations, "context_charts", fail)
    fallback = run_audit(path, p, model=m, options=opts, plots=True)
    assert (fallback / "plots" / "importance_0.png").is_file()
    assert any(
        "Additional charts incomplete" in note for note in read(fallback).limitations
    )
    assert verify_bundle(fallback)["reports_reproduced"]
