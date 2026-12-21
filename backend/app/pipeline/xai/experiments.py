"""Fixed educational datasets for the offline XAI benchmark only."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import (
    fetch_california_housing,
    load_breast_cancer,
    load_diabetes,
    load_iris,
    load_wine,
)
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

BUILTIN = {
    "breast_cancer": load_breast_cancer,
    "iris": load_iris,
    "wine": load_wine,
    "diabetes": load_diabetes,
}
SYNTHETIC = ("synthetic_classification", "synthetic_regression")
EXTERNAL = ("titanic", "california_housing")
TITANIC_DIGEST = "81787d320d7f7b03df935e91de8bd19e11d45c5bbcab86ef4d4a76dc91b7d4f2"
TITANIC_SOURCE = (
    "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"
)


def experiment(name, data_dir=None):
    if name in BUILTIN:
        data = BUILTIN[name](as_frame=True)
        labels = None if name == "diabetes" else list(data.target_names)
        return (
            data.data.copy(),
            data.target,
            labels,
            "https://scikit-learn.org/stable/datasets/toy_dataset.html",
        )
    if name in SYNTHETIC:
        rng = np.random.default_rng(42)
        n = 1800 if name == "synthetic_classification" else 3200
        signal = rng.normal(size=n)
        group = rng.choice(["A", "B"], size=n, p=[0.7, 0.3])
        df = pd.DataFrame(
            {
                "signal": signal,
                "correlated": signal + 0.18 * rng.normal(size=n),
                "noise": rng.normal(size=n),
                "segment": group,
            }
        )
        # The second group has greater outcome noise by construction.
        outcome = 3 * signal + rng.normal(size=n) * np.where(group == "B", 3, 0.35)
        target = outcome
        labels = None
        if name == "synthetic_classification":
            target = (outcome > 4).astype(int)
            labels = ["ordinary", "rare"]
        return df, pd.Series(target), labels, "Controlled simulation with seed 42"
    if name not in EXTERNAL:
        raise ValueError("Unknown experiment")
    if data_dir is None:
        raise ValueError(
            "Supply a trusted local dataset directory for external benchmarks"
        )
    if name == "titanic":
        path = Path(data_dir) / "titanic.csv"
        if hashlib.sha256(path.read_bytes()).hexdigest() != TITANIC_DIGEST:
            raise ValueError("Expected the pinned Titanic CSV snapshot")
        df = pd.read_csv(path)
        # Exclude the 'alive' target copy and redundant derived columns.
        return (
            df[["pclass", "age", "sibsp", "parch", "fare", "embarked"]],
            df.survived,
            ["did not survive", "survived"],
            TITANIC_SOURCE,
        )
    data = fetch_california_housing(
        data_home=data_dir, as_frame=True, download_if_missing=False
    )
    return (
        data.data.copy(),
        data.target,
        None,
        "https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html",
    )


def named_pipeline(model, prepared):
    """Fit imputers and named categorical encoders on the training split only."""
    if not prepared.summary.categorical_columns:
        return model
    transformer = ColumnTransformer(
        [
            (
                "numeric",
                SimpleImputer(strategy="median"),
                prepared.summary.numeric_columns,
            ),
            (
                "category",
                make_pipeline(
                    SimpleImputer(strategy="most_frequent"),
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
                prepared.summary.categorical_columns,
            ),
        ]
    ).set_output(transform="pandas")
    return make_pipeline(transformer, model)
