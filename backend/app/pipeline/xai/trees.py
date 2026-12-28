"""Explain only trees whose raw outputs reconstruct the requested predictor."""

import numpy as np
import pandas as pd
from scipy.special import expit, softmax
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .autogluon_adapter import AutoPlan, explain_batch, prepare_auto
from .capabilities import Unsupported, inspect_tree
from .contracts import ABS_TOL, REL_TOL, Local, Output
from .feature_mapping import verified_mapping
from .performance import batch_plan
from .provenance import check_learner, learner_evidence


def resolve(model, X, engine, name, labels=None):
    if type(model) is Pipeline:
        if len(model.steps) != 2 or type(model.steps[0][1]) not in (
            ColumnTransformer,
            OneHotEncoder,
        ):
            raise Unsupported("Requires a fitted named encoder followed by a tree")
        transformed = model.steps[0][1].transform(X)
        if not isinstance(transformed, pd.DataFrame):
            raise Unsupported(
                "Use named pandas transformer outputs for verified lineage"
            )
        return model.steps[1][1], transformed
    if engine != "autogluon.tabular":
        return model, X
    try:
        plan = prepare_auto(model, X, name, labels)
    except (AttributeError, KeyError, TypeError, IndexError) as exc:
        raise Unsupported("AutoGluon ensemble or fitted metadata unavailable") from exc
    return plan, plan.members[0].data


def explain(audit, model, X, predictions, labels, weights=None, timer=None):
    tree, frame = resolve(model, X, audit.engine, audit.model, labels)
    auto = isinstance(tree, AutoPlan)
    spec = tree.spec if auto else inspect_tree(tree, audit.engine, labels)
    package = spec.library
    check_learner(audit, tree.evidence() if auto else learner_evidence(tree, package))
    if auto:
        audit.implementation = f"{package}." + (
            "AutoGluon regression ensemble"
            if package == "autogluon"
            else type(tree.members[0].wrapper.model).__name__
        )
        mapping, source = tree.mapping, "autogluon"
        if audit.options.feature_map is not None and list(
            audit.options.feature_map.items()
        ) != list(mapping.items()):
            raise Unsupported("Requested feature mapping conflicts with fitted lineage")
        cols = list(mapping)
    else:
        audit.implementation = f"{package}.{type(tree).__name__}"
        cols = list(frame.columns)
    if (
        len(cols) > audit.options.max_features
        or frame.shape[0] * (len(cols) + 1) * max(1, len(labels or []))
        > audit.options.max_contribution_values
    ):
        raise Unsupported(
            "Transformed features exceed the configured contribution budget."
        )
    if not auto:
        booster = None
        if package == "xgboost":
            booster = tree.get_booster() if hasattr(tree, "get_booster") else tree
            names = booster.feature_names
        elif package == "lightgbm":
            booster = getattr(tree, "booster_", tree)
            names = booster.feature_name()
        else:
            names = tree.feature_names_
        mapping, source = verified_mapping(
            model, audit.engine, X, frame, names, audit.options.feature_map
        )
    count = len(labels) if spec.link == "softmax" else 1
    keys = list(dict.fromkeys(mapping[col] for col in cols))
    try:
        batch, size = batch_plan(audit.options, len(X), len(cols), count, len(keys))
    except ValueError as exc:
        raise Unsupported(str(exc)) from exc
    perf = audit.performance
    perf.batch_rows = batch
    perf.array_bytes = size
    audit.scale = (
        "raw class margin (before probability conversion)"
        if labels is not None
        else "target units"
    )
    # Keep one grouped array for stability. Native buffers live for one slice only.
    contributions = [{key: np.empty(len(X)) for key in keys} for _ in range(count)]
    examples = [[] for _ in range(count)]
    residuals = np.zeros(count)
    for offset in range(0, len(X), batch):
        if timer:
            timer.check()
        part = slice(offset, min(offset + batch, len(X)))
        if auto:
            raw, values, titles = explain_batch(
                tree, part, predictions[part], labels, _native, timer
            )
        else:
            raw, values, titles = _native(
                tree, booster, frame.iloc[part], spec, labels, predictions[part]
            )
        for k, grouped in enumerate(contributions):
            for v in grouped.values():
                v[part] = 0
            for j, col in enumerate(cols):
                grouped[mapping[col]][part] += values[:, k, j]
            reconstructed = values[:, k, -1] + sum(v[part] for v in grouped.values())
            if not np.allclose(reconstructed, raw[:, k], atol=ABS_TOL, rtol=REL_TOL):
                raise ValueError(
                    "Grouped contributions do not reconstruct the raw score"
                )
            residuals[k] = max(
                residuals[k], np.max(np.abs(values[:, k].sum(axis=1) - raw[:, k]))
            )
            for i in range(offset, min(part.stop, audit.options.local)):
                examples[k].append(
                    Local(
                        row_index=int(X.index[i]),
                        baseline=values[i - offset, k, -1],
                        output=raw[i - offset, k],
                        contributions={c: v[i] for c, v in grouped.items()},
                    )
                )
        del raw, values
        perf.batches += 1
        if timer:
            timer.check()
    outputs = []
    for k, title in enumerate(titles):
        importance = {
            c: float(np.average(np.abs(v), weights=weights))
            for c, v in contributions[k].items()
        }
        outputs.append(
            Output(
                label=str(title),
                importance=importance,
                examples=examples[k],
                max_residual=residuals[k],
            )
        )
    audit.tree_spec = spec
    audit.class_labels = None if labels is None else list(map(str, labels))
    audit.feature_map = mapping
    audit.mapping_source = source
    audit.explained_indices = X.index.tolist()
    audit.outputs = outputs
    audit.reason = ""
    audit.status = "completed"
    return contributions


def _native(tree, booster, frame, spec, labels, predictions):
    package = spec.library
    if package == "xgboost":
        import xgboost as xgb

        # A different missing marker can change the path of a feature even
        # when another split masks the change in the final prediction.
        data = xgb.DMatrix(
            frame, enable_categorical=True, missing=getattr(tree, "missing", np.nan)
        )
        end = getattr(booster, "best_iteration", None)
        kw = {"iteration_range": (0, end + 1)} if end is not None else {}
        raw = booster.predict(data, output_margin=True, **kw)
        values = booster.predict(data, pred_contribs=True, **kw)
    elif package == "lightgbm":
        raw = booster.predict(frame, raw_score=True)
        values = booster.predict(frame, pred_contrib=True)
    else:
        from catboost import Pool

        data = Pool(frame, cat_features=tree.get_cat_feature_indices())
        raw = tree.predict(data, prediction_type="RawFormulaVal")
        values = tree.get_feature_importance(data, type="ShapValues")
    n, width = frame.shape[0], frame.shape[1] + 1
    outputs_count = len(labels) if spec.link == "softmax" else 1
    raw = np.asarray(raw, dtype=float)
    values = np.asarray(values, dtype=float)
    if raw.shape == (n,) and outputs_count == 1:
        raw = raw[:, None]
    if values.shape == (n, outputs_count * width) and (
        outputs_count == 1 or package == "lightgbm"
    ):
        values = values.reshape(n, outputs_count, width)
    if raw.shape != (n, outputs_count) or values.shape != (n, outputs_count, width):
        raise Unsupported("Unexpected raw score or contribution dimensions")
    if not np.isfinite(raw).all() or not np.isfinite(values).all():
        raise ValueError("Non-finite native tree result")
    if labels is not None:
        if spec.link == "sigmoid":
            p = expit(raw[:, 0])
            expected = np.column_stack([1 - p, p])
            titles = labels[1:]
        else:
            expected = softmax(raw, axis=1)
            titles = labels

    else:
        expected = raw[:, 0]
        titles = ["prediction"]

    if (
        len(titles) != raw.shape[1]
        or expected.shape != predictions.shape
        or not np.allclose(expected, predictions, atol=1e-5, rtol=1e-5)
    ):
        raise Unsupported(
            "Tree output differs from selected predictor or link function"
        )
    if not np.allclose(values.sum(axis=2), raw, atol=ABS_TOL, rtol=REL_TOL):
        raise ValueError("TreeSHAP additivity check failed")
    return raw, values, titles
