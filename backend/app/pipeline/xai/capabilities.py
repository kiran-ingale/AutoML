"""Identify the fitted learner. A library name alone cannot establish TreeSHAP support."""

import json

from .contracts import TreeSpec


class Unsupported(Exception):
    """A known limitation that should be visible in the report."""


# Only objectives whose raw output and conversion we implement.
_LINKS = {
    "xgboost": {
        "reg:squarederror": "identity",
        "reg:absoluteerror": "identity",
        "binary:logistic": "sigmoid",
        "multi:softprob": "softmax",
        "multi:softmax": "softmax",
    },
    "lightgbm": {
        "regression": "identity",
        "regression_l1": "identity",
        "binary": "sigmoid",
        "multiclass": "softmax",
    },
    "catboost": {
        "RMSE": "identity",
        "MAE": "identity",
        "Logloss": "sigmoid",
        "CrossEntropy": "sigmoid",
        "MultiClass": "softmax",
    },
}


def inspect_tree(tree, engine, labels) -> TreeSpec:
    library = type(tree).__module__.split(".")[0]
    if library not in _LINKS:
        raise Unsupported(f"Unsupported tree component: {type(tree).__name__}")
    if engine not in {library, "autogluon.tabular"}:
        raise Unsupported("Model and engine do not match")
    if library == "xgboost":
        import xgboost as xgb

        if type(tree) not in (xgb.XGBRegressor, xgb.XGBClassifier, xgb.Booster):
            raise Unsupported("Unsupported XGBoost estimator")
        if callable(getattr(tree, "objective", None)):
            raise Unsupported("Custom XGBoost objective has no verified output link")
        native = tree if isinstance(tree, xgb.Booster) else tree.get_booster()
        learner = json.loads(native.save_config())["learner"]
        booster = learner["gradient_booster"]["name"]
        if booster not in {"gbtree", "dart"}:
            raise Unsupported(
                f"XGBoost booster {booster} is not a supported tree booster"
            )
        if int(learner["learner_model_param"].get("num_target", 1)) != 1:
            raise Unsupported("Multi-target XGBoost explanations unavailable")
        objective = learner["objective"]["name"]
    elif library == "lightgbm":
        import lightgbm as lgb

        if type(tree) not in (lgb.LGBMRegressor, lgb.LGBMClassifier, lgb.Booster):
            raise Unsupported("Unsupported LightGBM estimator")
        native = getattr(tree, "booster_", tree)
        params = native.params
        booster = params.get("boosting", params.get("boosting_type", "gbdt"))
        if booster not in {"gbdt", "dart", "goss"} or params.get("linear_tree"):
            raise Unsupported(
                "Unsupported LightGBM boosting or linear leaf configuration"
            )
        # A one-iteration dump includes the fitted objective even after reloading.
        desc = native.dump_model(num_iteration=1).get("objective", "").split()
        if not desc or "sqrt" in desc or params.get("reg_sqrt"):
            raise Unsupported("Unsupported LightGBM objective transformation")
        objective = desc[0]
        if objective == "binary" and "sigmoid:1" not in desc:
            raise Unsupported("Unsupported LightGBM sigmoid conversion")
    else:
        import catboost as cb

        if type(tree) not in (cb.CatBoostRegressor, cb.CatBoostClassifier):
            raise Unsupported("Unsupported CatBoost estimator")
        params = tree.get_all_params()
        booster = params["grow_policy"]
        objective = params["loss_function"].split(":")[0]
        if tree.get_text_feature_indices() or tree.get_embedding_feature_indices():
            raise Unsupported("CatBoost text and embedding features are unsupported")

    link = _LINKS[library].get(objective)
    if link is None:
        raise Unsupported(f"Unsupported {library} objective: {objective}")
    if (labels is None) != (link == "identity") or (
        link == "sigmoid" and len(labels) != 2
    ):
        raise Unsupported("Fitted objective and evaluation task differ")
    return TreeSpec(library=library, booster=booster, objective=objective, link=link)
