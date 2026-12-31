"""Offline CLI for building the Stage 2 selector from frozen paired records."""

import argparse
from pathlib import Path

import numpy as np
from pydantic import TypeAdapter
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from backend.app.pipeline.tfm_selector import (
    MAX_FEATURES,
    MIN_GROUPS,
    LearnedTFMSelector,
    SelectorGroup,
    SelectorVersion,
    selector_features,
)
from backend.app.schemas.routing import TFMComparison


def build_selector(
    source: Path, version: SelectorVersion = "cpu_rmse_ridge_v1"
) -> LearnedTFMSelector:
    records = TypeAdapter(tuple[TFMComparison, ...]).validate_json(source.read_bytes())
    groups = []
    x, y = [], []
    for row in records:
        if (
            not row.validated
            or row.hardware != "cpu"
            or row.metric != "root_mean_squared_error"
            or row.profile.feature_count > MAX_FEATURES
            or row.tabpfn_value <= 0
            or row.signals is None
            or (version == "cpu_rmse_ridge_v2" and row.target_shape is None)
        ):
            continue
        groups.append(
            SelectorGroup(
                dataset_id=row.dataset_id, profile=row.profile, signals=row.signals
            )
        )
        x.append(
            selector_features(
                row.profile,
                row.signals,
                row.target_shape if version == "cpu_rmse_ridge_v2" else None,
            )
        )
        y.append((row.tabpfn_value - row.tabicl_value) / row.tabpfn_value)
    if len(groups) < MIN_GROUPS or len({g.dataset_id for g in groups}) != len(groups):
        raise ValueError("Need at least six distinct eligible offline dataset groups.")

    features, gains = np.asarray(x), np.asarray(y)
    model = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    # One record per group. Each prediction excludes that group from scaling and fitting.
    predictions = cross_val_predict(model, features, gains, cv=LeaveOneOut())
    allowance = max(0.0, float(np.quantile(predictions - gains, 0.8, method="higher")))
    model.fit(features, gains)
    scaler, ridge = model.steps[0][1], model.steps[1][1]
    coefficients = ridge.coef_ / scaler.scale_
    return LearnedTFMSelector(
        version=version,
        coefficients=tuple(float(v) for v in coefficients),
        intercept=float(ridge.intercept_ - coefficients @ scaler.mean_),
        overprediction_allowance=allowance,
        groups=tuple(groups),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparisons", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--target-shape", action="store_true")
    args = parser.parse_args()
    args.output.write_text(
        build_selector(
            args.comparisons,
            "cpu_rmse_ridge_v2" if args.target_shape else "cpu_rmse_ridge_v1",
        ).model_dump_json(indent=2),
        encoding="utf-8",
    )
