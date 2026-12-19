"""Explain only trees whose raw outputs reconstruct the requested predictor."""

import numpy as np
from scipy.special import expit, softmax

from .contracts import Local, Output


class Unsupported(Exception):
    pass


def resolve(model, X, engine, name):
    if engine != "autogluon.tabular":
        return model, X
    if model.model_best != name:
        raise ValueError("Selected AutoGluon model mismatch")
    # The trainer interface is version dependent. Fail closed on unknown wrappers.
    wrapper = model._trainer.load_model(name)
    if getattr(wrapper, "base_model_names", None):
        raise Unsupported("Stacked or weighted ensemble: no verified aggregation")
    if hasattr(wrapper, "models"):
        if len(wrapper.models) != 1:
            raise Unsupported(
                "Bagged ensemble with multiple children: no verified aggregation"
            )
        wrapper = wrapper.load_child(wrapper.models[0])
    frame = model.transform_features(X)
    transformed = wrapper.preprocess(frame)
    if not hasattr(transformed, "columns"):
        raise Unsupported("Internal model feature order unavailable")
    return wrapper.model, transformed


def explain(audit, model, X, predictions, labels):
    tree, frame = resolve(model, X, audit.engine, audit.model)
    package = type(tree).__module__.split(".")[0]
    if package not in {"xgboost", "lightgbm", "catboost"}:
        raise Unsupported(f"Unsupported tree component: {type(tree).__name__}")
    if audit.engine not in {package, "autogluon.tabular"}:
        raise Unsupported("Model and engine do not match")
    audit.implementation = f"{package}.{type(tree).__name__}"
    cols = list(frame.columns)
    if (
        len(cols) > audit.options.max_features
        or len(frame) * (len(cols) + 1) * max(1, len(labels or []))
        > audit.options.max_contribution_values
    ):
        raise Unsupported(
            "Transformed features exceed the configured contribution budget."
        )
    mapping = audit.options.feature_map or {c: c for c in cols}
    if (
        not frame.index.equals(X.index)
        or not cols
        or list(mapping) != cols
        or not set(mapping.values()) <= set(X.columns)
        or len(set(cols)) != len(cols)
    ):
        raise Unsupported("Missing or inconsistent mapping to raw features")
    audit.feature_map = mapping
    if package == "xgboost":
        import xgboost as xgb

        booster = tree.get_booster() if hasattr(tree, "get_booster") else tree
        data = xgb.DMatrix(frame, enable_categorical=True)
        end = getattr(booster, "best_iteration", None)
        kw = {"iteration_range": (0, end + 1)} if end is not None else {}
        raw = booster.predict(data, output_margin=True, **kw)
        values = booster.predict(data, pred_contribs=True, **kw)
        names = booster.feature_names
    elif package == "lightgbm":
        booster = getattr(tree, "booster_", tree)
        raw = booster.predict(frame, raw_score=True)
        values = booster.predict(frame, pred_contrib=True)
        names = booster.feature_name()
    else:
        from catboost import Pool

        data = Pool(frame, cat_features=tree.get_cat_feature_indices())
        raw = tree.predict(data, prediction_type="RawFormulaVal")
        values = tree.get_feature_importance(data, type="ShapValues")
        names = tree.feature_names_
    if not names or list(names) != cols:
        raise Unsupported("Fitted feature names or order differ")
    raw = np.asarray(raw).reshape(len(X), -1)
    values = np.asarray(values).reshape(len(X), raw.shape[1], len(cols) + 1)
    if labels is not None:
        expected = expit(raw[:, 0]) if raw.shape[1] == 1 else softmax(raw, axis=1)
        predictions = predictions[:, 1] if raw.shape[1] == 1 else predictions
        titles = labels[1:] if raw.shape[1] == 1 else labels
        audit.scale = "raw class margin (before probability conversion)"
    else:
        expected = raw[:, 0]
        titles = ["prediction"]
        audit.scale = "target units"
    if (
        len(titles) != raw.shape[1]
        or expected.shape != predictions.shape
        or not np.allclose(expected, predictions, atol=1e-5, rtol=1e-5)
    ):
        raise Unsupported(
            "Tree output differs from selected predictor or link function"
        )
    if not np.allclose(values.sum(axis=2), raw, atol=1e-4, rtol=1e-5):
        raise ValueError("TreeSHAP additivity check failed")
    outputs = []
    for k, title in enumerate(titles):
        grouped = {}
        for j, col in enumerate(cols):
            key = mapping[col]
            grouped[key] = grouped.get(key, 0) + values[:, k, j]
        importance = {c: float(np.abs(v).mean()) for c, v in grouped.items()}
        examples = [
            Local(
                row_index=int(row),
                baseline=values[i, k, -1],
                output=raw[i, k],
                contributions={c: v[i] for c, v in grouped.items()},
            )
            for i, row in enumerate(X.index[: audit.options.local])
        ]
        outputs.append(
            Output(
                label=str(title),
                importance=importance,
                examples=examples,
                max_residual=float(
                    np.max(np.abs(values[:, k].sum(axis=1) - raw[:, k]))
                ),
            )
        )
    audit.outputs = outputs
    audit.status = "completed"
