import numpy as np
import pandas as pd
import pytest
from xgboost import XGBClassifier, XGBRegressor

from backend.app.pipeline.xai.reliability import Study, radius, splits, study
from backend.tests.test_xai import dataset


def test_order_statistic():
    assert radius(range(9), 0.1) == 8
    assert radius(range(8), 0.1) is None
    assert radius(range(99), 0.93) == 6
    with pytest.raises(ValueError):
        radius([float("nan")], 0.1)


@pytest.mark.parametrize("design", ["random", "time", "group"])
@pytest.mark.parametrize("task", ["classification", "regression"])
def test_repeated(design, task):
    c = task == "classification"
    p = dataset(2 if c else 0)
    X, y = p.X_train_raw, p.y_train
    key = (
        pd.Series(np.arange(len(X)) // 4, index=X.index) if design != "random" else None
    )
    settings = Study(task=task, design=design, independent_rows=design == "random")
    for fit, test in splits(X, y, settings, key):
        assert not set(fit) & set(test)
        if key is not None:
            assert not set(key.iloc[fit]) & set(key.iloc[test])
            if design == "time":
                assert key.iloc[fit].max() < key.iloc[test].min()
    m = (XGBClassifier if c else XGBRegressor)(n_estimators=3, n_jobs=1)
    result = study(X, y, m, settings, key=key)
    assert len(result.runs) == 6 and "Development data" in result.summary()
    assert len({r.split_sha256 for r in result.runs}) == 3
    for r in result.runs:
        if design == "random":
            assert r.interval95[0] <= r.value <= r.interval95[1]
        else:
            assert r.interval95 is None
        if not c and design == "random":
            assert 0 <= r.covered <= r.evaluated and r.radius >= 0
            assert r.fitted + r.calibration + r.evaluated == len(y)
        else:
            assert r.radius is None and not r.calibration
    with pytest.raises(ValueError):
        list(splits(X, y.iloc[::-1], settings, key))
