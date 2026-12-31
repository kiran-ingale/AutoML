"""Training-only association summaries. No candidate model is fitted."""

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from backend.app.schemas.routing import FamilySignals


def _association(values, labels, folds, *, linear):
    baseline_error = error = 0.0
    for check in (folds, ~folds):
        fit = ~check
        y_fit, y_check = labels[fit], labels[check]
        mean = y_fit.mean(axis=0)
        baseline_error += float(np.square(y_check - mean).sum())
        if linear:
            center = values[fit].mean()
            centered = values[fit] - center
            variance = float(centered @ centered)
            slope = (
                (centered @ (y_fit - mean)) / variance
                if variance
                else np.zeros_like(mean)
            )
            predicted = mean + np.outer(values[check] - center, slope)
        else:
            size = int(values.max()) + 1
            counts = np.bincount(values[fit], minlength=size)
            totals = np.zeros((size, labels.shape[1]))
            np.add.at(totals, values[fit], y_fit)
            means = np.broadcast_to(mean, totals.shape).copy()
            enough = counts >= 8
            means[enough] = totals[enough] / counts[enough, None]
            predicted = means[values[check]]
        error += float(np.square(y_check - predicted).sum())
    return float(np.clip(1 - error / baseline_error, 0, 1)) if baseline_error else 0.0


def family_signals(
    X: pd.DataFrame, y: pd.Series, *, classification: bool
) -> FamilySignals | None:
    if len(X) < 32 or X.shape[1] == 0:
        return None
    rng = np.random.default_rng(27183)
    rows = rng.permutation(len(X))[:1024]
    columns = sorted(rng.choice(X.shape[1], min(X.shape[1], 128), replace=False))
    X = X.iloc[rows, columns]
    y = y.iloc[rows]
    if classification:
        codes, classes = pd.factorize(y)
        labels = np.eye(len(classes))[codes]
    else:
        values = y.to_numpy(dtype=float)
        scale = np.abs(values).max()
        labels = (values / scale if scale else values)[:, None]
    folds = np.arange(len(X)) % 2 == 0
    numeric_gain = linear_signal = category_signal = 0.0
    categorical_columns = 0
    for name in X.columns:
        column = X[name]
        if is_numeric_dtype(column) and not is_bool_dtype(column):
            x = column.to_numpy(dtype=float, na_value=np.nan)
            valid = np.isfinite(x)
            if min(int((valid & folds).sum()), int((valid & ~folds).sum())) < 8:
                continue
            x = x[valid]
            scale = np.abs(x).max()
            if not scale:
                continue
            x = x / scale
            bounds = np.unique(np.quantile(x, np.arange(1, 8) / 8))
            bins = np.searchsorted(bounds, x)
            linear = _association(x, labels[valid], folds[valid], linear=True)
            grouped = _association(bins, labels[valid], folds[valid], linear=False)
            linear_signal = max(linear_signal, linear)
            numeric_gain = max(numeric_gain, grouped - linear)
        else:
            categorical_columns += 1
            codes, _ = pd.factorize(column, use_na_sentinel=False)
            category_signal = max(
                category_signal, _association(codes, labels, folds, linear=False)
            )
    return FamilySignals(
        numeric_nonlinear_gain=numeric_gain,
        numeric_linear_signal=linear_signal,
        categorical_signal=category_signal,
        categorical_fraction=categorical_columns / X.shape[1],
    )
