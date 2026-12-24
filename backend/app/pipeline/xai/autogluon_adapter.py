"""Resolve trusted fitted AutoGluon wrappers without guessing column order or weights."""

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.sparse import isspmatrix_csr

from .capabilities import Unsupported, inspect_tree
from .contracts import EnsembleSpec, TreeMember, TreeSpec
from .feature_mapping import _autogluon_mapping, verified_mapping
from .provenance import learner_evidence


@dataclass
class Member:
    wrapper: object
    data: object
    booster: object
    evidence: TreeMember


@dataclass
class AutoPlan:
    members: list[Member]
    spec: TreeSpec | EnsembleSpec
    mapping: dict[str, str]
    inputs: pd.DataFrame
    parameters: dict

    def evidence(self):
        if isinstance(self.spec, EnsembleSpec):
            return self.spec.fingerprint(), {"components": len(self.members)}
        return self.members[0].evidence.learner_sha256, self.parameters


def _children(wrapper, name, weight):
    if getattr(wrapper, "base_model_names", None):
        raise Unsupported("Stacked or nested weighted ensemble cannot be reconstructed")
    if not hasattr(wrapper, "models"):
        yield name, weight, wrapper
        return
    from autogluon.core.models.ensemble.bagged_ensemble_model import BaggedEnsembleModel
    from autogluon.core.models.ensemble.stacker_ensemble_model import (
        StackerEnsembleModel,
    )

    if type(wrapper) not in (StackerEnsembleModel, BaggedEnsembleModel):
        raise Unsupported("Unknown bagged ensemble implementation")
    n = len(wrapper.models)
    if not 1 <= n <= 16 or wrapper.n_children != n:
        raise Unsupported("Incomplete bagged ensemble or more than 16 children")
    for entry in wrapper.models:
        child = wrapper.load_child(entry)
        yield f"{name}/{child.name}", weight / n, child


def _components(trainer, wrapper, name, labels):
    if getattr(wrapper, "base_model_names", None):
        from autogluon.core.models.ensemble.weighted_ensemble_model import (
            WeightedEnsembleModel,
        )

        if type(wrapper) is not WeightedEnsembleModel:
            raise Unsupported("Stacked ensemble has no verified linear aggregation")
        if labels is not None:
            raise Unsupported(
                "Weighted classification ensemble averages probabilities, not raw margins"
            )
        weights = wrapper._get_model_weights()
        if (
            not 1 <= len(weights) <= 16
            or set(weights) != set(wrapper.base_model_names)
            or any(not math.isfinite(v) or not 0 < v <= 1 for v in weights.values())
            or not math.isclose(math.fsum(weights.values()), 1, abs_tol=1e-7)
        ):
            raise Unsupported("Unverified ensemble weights or member list")
        for key, weight in weights.items():
            yield from _children(trainer.load_model(key), key, float(weight))
    else:
        if labels is not None and len(getattr(wrapper, "models", [])) > 1:
            raise Unsupported(
                "Bagged classification ensemble averages probabilities, not raw margins"
            )
        yield from _children(wrapper, name, 1.0)


def _sparse_mapping(model, wrapper, raw, frame, data, booster):
    from autogluon.tabular.models.xgboost.xgboost_model import XGBoostModel
    from autogluon.tabular.models.xgboost.xgboost_utils import OheFeatureGenerator

    encoder = getattr(wrapper, "_ohe_generator", None)
    if (
        type(wrapper) is not XGBoostModel
        or type(encoder) is not OheFeatureGenerator
        or not isspmatrix_csr(data)
    ):
        raise Unsupported("Internal model feature order unavailable")
    cats, other = encoder.cat_cols, encoder.other_cols
    inputs = cats + other
    if (
        len(set(inputs)) != len(inputs)
        or set(inputs) != set(wrapper.features)
        or not set(inputs) <= set(frame.columns)
        or list(encoder.labels) != cats
    ):
        raise Unsupported("Unverified AutoGluon encoder inputs")
    links = _autogluon_mapping(model, inputs)
    names = []
    owners = []
    if cats:
        ohe = encoder.ohe_encs
        if (
            ohe.drop is not None
            or any(len(v) for v in ohe.infrequent_indices_)
            or len(ohe.categories_) != len(cats)
        ):
            raise Unsupported("Merged or dropped AutoGluon indicator columns")
        for col, levels in zip(cats, ohe.categories_, strict=True):
            if levels.tolist() != encoder.labels[col]:
                raise Unsupported("Inconsistent fitted AutoGluon categories")
            names.extend(f"{col}_{level}" for level in levels)
            owners.extend([links[col]] * len(levels))
    names.extend(other)
    owners.extend(links[c] for c in other)
    if (
        not names
        or names != encoder.get_feature_names()
        or len(set(names)) != len(names)
        or not set(owners) <= set(raw.columns)
        or data.shape != (len(raw), len(names))
        or booster.num_features() != len(names)
        or booster.feature_names not in (None, names)
    ):
        raise Unsupported("Sparse encoder order or fitted width differs from XGBoost")
    return dict(zip(names, owners, strict=True))


def prepare_auto(model, raw, name, labels):
    if model.model_best != name:
        raise ValueError("Selected AutoGluon model mismatch")
    trainer = model._trainer
    wrapper = trainer.load_model(name)
    components = _components(trainer, wrapper, name, labels)
    members = []
    mapping = {}
    frame = None
    for key, weight, child in components:
        if len(members) >= 16:
            raise Unsupported("More than 16 native ensemble components")
        tree = child.model
        spec = inspect_tree(tree, "autogluon.tabular", labels)
        if frame is None:
            frame = model.transform_features(raw)
            if (
                not isinstance(frame, pd.DataFrame)
                or not frame.index.identical(raw.index)
                or not frame.columns.is_unique
            ):
                raise Unsupported("AutoGluon transformed rows or columns are ambiguous")
        data = child.preprocess(frame.copy())
        booster = None
        if spec.library == "xgboost":
            booster = tree.get_booster() if hasattr(tree, "get_booster") else tree
            names = booster.feature_names
        elif spec.library == "lightgbm":
            booster = getattr(tree, "booster_", tree)
            names = booster.feature_name()
        else:
            names = tree.feature_names_
        if isinstance(data, pd.DataFrame):
            current, _ = verified_mapping(
                model, "autogluon.tabular", raw, data, names, None
            )
        elif spec.library == "xgboost":
            current = _sparse_mapping(model, child, raw, frame, data, booster)
        else:
            raise Unsupported("Internal model feature order unavailable")
        if members and list(mapping.items()) != list(current.items()):
            raise Unsupported(
                "Ensemble components have different feature order or lineage"
            )
        mapping = current
        digest, params = learner_evidence(tree, spec.library)
        evidence = TreeMember(name=key, weight=weight, spec=spec, learner_sha256=digest)
        members.append(Member(child, data, booster, evidence))
    if not members or len({m.evidence.name for m in members}) != len(members):
        raise Unsupported("Empty or duplicate ensemble members")
    if getattr(wrapper, "base_model_names", None) or len(members) > 1:
        spec = EnsembleSpec(
            aggregation="weighted"
            if getattr(wrapper, "base_model_names", None)
            else "bag",
            members=[m.evidence for m in members],
        )
    return AutoPlan(members, spec, mapping, frame, params)


def explain_batch(plan, part, predictions, labels, native, timer):
    ensemble = isinstance(plan.spec, EnsembleSpec)
    combined = None
    for m in plan.members:
        if timer:
            timer.check()
        data = m.data.iloc[part] if isinstance(m.data, pd.DataFrame) else m.data[part]
        expected = (
            np.asarray(m.wrapper.predict_proba(plan.inputs.iloc[part].copy()))
            if ensemble
            else predictions
        )
        raw, values, titles = native(
            m.wrapper.model, m.booster, data, m.evidence.spec, labels, expected
        )
        if not ensemble:
            return raw, values, titles
        values *= m.evidence.weight
        if combined is None:
            combined = values
        else:
            combined += values
        del values
    raw = combined.sum(axis=2)
    if (
        raw.shape != (len(predictions), 1)
        or predictions.ndim != 1
        or not np.allclose(raw[:, 0], predictions, atol=1e-5, rtol=1e-5)
    ):
        raise Unsupported(
            "Weighted TreeSHAP contributions differ from selected AutoGluon predictions"
        )
    return predictions[:, None], combined, ["prediction"]
