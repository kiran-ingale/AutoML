"""Fit the two Stage 1 quality regressions offline. No engine imports or fits."""

import argparse
import hashlib
import math
from collections import Counter
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator
from sklearn.linear_model import Ridge

from backend.app.pipeline.portfolio_router import FEATURE_NAMES
from backend.app.pipeline.stage1_hybrid import (
    VERSION,
    HybridArtifact,
    HybridScope,
    RegressionHead,
    Task,
)


class Observation(BaseModel):
    """Signed gain is accuracy(AG) - accuracy(TFM) or log(RMSE(TFM)/RMSE(AG))."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    source: str = Field(min_length=1, max_length=128)
    task: Task
    features: tuple[FiniteFloat, ...]
    benefit: FiniteFloat

    @model_validator(mode="after")
    def check_inputs(self):
        if len(self.features) != len(FEATURE_NAMES):
            raise ValueError("Expected the Stage 1 training summary.")
        if self.task == "classification" and abs(self.benefit) > 1:
            raise ValueError("Accuracy difference out of range.")
        return self


class Corpus(HybridScope):
    observations: tuple[Observation, ...] = Field(min_length=10)


def _fit(rows: list[Observation]):
    # Each independent dataset carries total weight one, including repeated splits.
    counts = Counter(r.source for r in rows)
    weights = np.asarray([1 / counts[r.source] for r in rows])
    x = np.asarray([r.features for r in rows])
    center = np.average(x, axis=0, weights=weights)
    variance = np.average((x - center) ** 2, axis=0, weights=weights)
    # Keep rare or nearly constant signals from dominating the standardized fit.
    scale = np.maximum(np.sqrt(variance), 0.05)
    model = Ridge(alpha=10.0, solver="svd").fit(
        (x - center) / scale, [r.benefit for r in rows], sample_weight=weights
    )
    return center, scale, model


def _allowance(errors: list[float]) -> float:
    # One-sided empirical error allowance. No claim of calibrated coverage.
    return max(0.0, sorted(errors)[math.ceil(0.8 * len(errors)) - 1])


def fit_head(rows: list[Observation]) -> RegressionHead:
    sources = sorted({r.source for r in rows})
    if len(sources) < 10 or len({r.task for r in rows}) != 1:
        raise ValueError("Each task needs at least ten independent sources.")
    over, under = [], []
    for source in sources:
        train = [r for r in rows if r.source != source]
        test = [r for r in rows if r.source == source]
        center, scale, model = _fit(train)
        x = np.asarray([r.features for r in test])
        error = model.predict((x - center) / scale) - [r.benefit for r in test]
        # One worst miss in each direction per held-out source.
        over.append(float(max(error)))
        under.append(float(max(-error)))
    center, scale, model = _fit(rows)
    shape = np.asarray([r.features for r in rows])[:, [0, 1, 10]]
    return RegressionHead(
        sources=len(sources),
        center=tuple(center.tolist()),
        scale=tuple(scale.tolist()),
        coefficients=tuple(model.coef_.tolist()),
        intercept=float(model.intercept_),
        overprediction=_allowance(over),
        underprediction=_allowance(under),
        shape_min=tuple(shape.min(axis=0).tolist()),
        shape_max=tuple(shape.max(axis=0).tolist()),
    )


def train(corpus: Corpus) -> HybridArtifact:
    digest = hashlib.sha256(corpus.model_dump_json().encode()).hexdigest()
    return HybridArtifact(
        version=VERSION,
        model_id=f"ridge-v1-{digest[:16]}",
        **corpus.model_dump(exclude={"observations"}),
        models={
            task: fit_head([r for r in corpus.observations if r.task == task])
            for task in sorted({r.task for r in corpus.observations})
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("artifact", type=Path)
    args = parser.parse_args()
    model = train(Corpus.model_validate_json(args.corpus.read_bytes()))
    args.artifact.write_text(model.model_dump_json(indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
