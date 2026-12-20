"""Derive column ownership from fitted metadata, never by parsing name prefixes."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .capabilities import Unsupported


def _sources(transformer, inputs):
    """One original name per output, in fitted order."""
    if type(transformer) is Pipeline:
        sources = inputs
        for _, stage in transformer.steps:
            sources = _sources(stage, sources)
        return sources
    if type(transformer) in (SimpleImputer, StandardScaler):
        if list(transformer.get_feature_names_out(inputs)) != inputs:
            raise Unsupported("Preprocessing dropped or added features")
        return inputs
    if type(transformer) is not OneHotEncoder:
        raise Unsupported("No verified lineage for this transformation")
    mapping = []
    infrequent = getattr(transformer, "infrequent_categories_", None)
    for i, name in enumerate(inputs):
        width = len(transformer.categories_[i])
        if infrequent is not None and infrequent[i] is not None:
            width -= len(infrequent[i]) - 1
        if transformer.drop_idx_ is not None and transformer.drop_idx_[i] is not None:
            width -= 1
        mapping.extend([name] * width)
    return mapping


def sklearn_mapping(transformer, columns):
    if list(getattr(transformer, "feature_names_in_", [])) != columns:
        raise Unsupported("Fitted transformer input names or order differ")
    try:
        names = list(transformer.get_feature_names_out())
    except (AttributeError, ValueError) as exc:
        raise Unsupported(
            "Fitted transformation has no unambiguous output names"
        ) from exc
    if type(transformer) is ColumnTransformer:
        sources = [None] * len(names)
        for name, stage, inputs in transformer.transformers_:
            span = transformer.output_indices_[name]
            if span.start == span.stop:
                continue
            if isinstance(inputs, (str, int, slice)) or not all(
                isinstance(c, str) and c in columns for c in inputs
            ):
                raise Unsupported("ColumnTransformer requires named column lists")
            if stage == "passthrough" or (
                type(stage) is FunctionTransformer and stage.func is None
            ):
                owners = list(inputs)
            else:
                owners = _sources(stage, list(inputs))
            if len(owners) != span.stop - span.start:
                raise Unsupported("Inconsistent transformer output width")
            sources[span] = owners
    else:
        sources = _sources(transformer, columns)
    if len(names) != len(sources) or None in sources or len(set(names)) != len(names):
        raise Unsupported("Ambiguous transformed feature names or widths")
    return dict(zip(names, sources, strict=True))


def _autogluon_mapping(model, columns):
    generator = getattr(getattr(model, "_learner", None), "feature_generator", None)
    if not hasattr(generator, "get_feature_links"):
        raise Unsupported("AutoGluon fitted feature lineage unavailable")
    links = generator.get_feature_links()
    owners = {c: [] for c in columns}
    for raw, outputs in links.items():
        for col in outputs:
            if col in owners:
                owners[col].append(raw)
    if any(len(parents) != 1 for parents in owners.values()):
        raise Unsupported("AutoGluon feature lineage is missing or has multiple inputs")
    return {c: parents[0] for c, parents in owners.items()}


def verified_mapping(model, engine, raw, frame, fitted_names, claimed):
    if not isinstance(frame, pd.DataFrame) or not frame.index.identical(raw.index):
        raise Unsupported("Transformed rows or their order cannot be verified")
    columns = list(frame.columns)
    if (
        not columns
        or not frame.columns.is_unique
        or not raw.columns.is_unique
        or not all(isinstance(c, str) and c.strip() for c in columns)
        or fitted_names is None
        or list(fitted_names) != columns
    ):
        raise Unsupported("Missing, duplicate or out-of-order fitted feature names")
    if engine == "autogluon.tabular":
        source = "autogluon"
        mapping = _autogluon_mapping(model, columns)
    elif type(model) is Pipeline:
        source = "sklearn"
        mapping = sklearn_mapping(model.steps[0][1], list(raw.columns))
    else:
        source = "identity"
        mapping = {c: c for c in raw.columns}
    if list(mapping) != columns or not set(mapping.values()) <= set(raw.columns):
        raise Unsupported("Transformed features do not match fitted lineage")
    if claimed is not None and list(claimed.items()) != list(mapping.items()):
        raise Unsupported("Requested feature mapping conflicts with fitted lineage")
    return mapping, source
