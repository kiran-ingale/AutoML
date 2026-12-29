"""Bounded what-if analysis for a trusted fitted tree pipeline. No refitting."""

from collections.abc import Callable
from itertools import product
from math import prod
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import Field, FiniteFloat, model_validator

from .contracts import Contract, SourceReference
from .verification import reproduce_explanations

Value = str | bool | int | FiniteFloat


class Search(Contract):
    case: int = Field(ge=0, strict=True)
    choices: dict[str, list[Value]] = Field(min_length=1, max_length=6)
    immutable: list[str]
    target_class: Value | None = None
    target_min: FiniteFloat | None = None
    target_max: FiniteFloat | None = None

    @model_validator(mode="after")
    def check_grid(self):
        if (
            self.target_class is None
            and self.target_min is None
            and self.target_max is None
        ):
            raise ValueError("Supply a class or a numeric target interval")
        if self.target_class is not None and (
            self.target_min is not None or self.target_max is not None
        ):
            raise ValueError("Choose exactly one kind of target")
        if (
            self.target_min is not None
            and self.target_max is not None
            and self.target_min > self.target_max
        ):
            raise ValueError("Inverted interval")
        if (
            any(not values for values in self.choices.values())
            or prod(len(values) + 1 for values in self.choices.values()) > 256
        ):
            raise ValueError("Use at most 256 combinations including original values")
        if set(self.choices).intersection(self.immutable):
            raise ValueError("An immutable feature was requested")
        return self


class Alternative(Contract):
    changes: dict[str, Value]
    prediction: Value
    target_met: bool


class Simulation(Contract):
    request: Search
    evaluation_sha256: str
    predictions_sha256: str
    status: Literal["already_met", "found", "no_match"]
    original: Value
    closest: Alternative | None
    tested: list[Alternative]
    rejected: int
    limitation: str = "Fewest changed inputs among tested choices only. Ties follow input order. A change in prediction cannot guarantee a real-world result."

    def explain(self):
        import json

        lines = [
            f"Case {self.request.case + 1}. Original prediction {self.original}.",
            f"Tested {len(self.tested)} alternatives. Feasibility rules rejected {self.rejected}.",
        ]
        if self.status == "already_met":
            lines.append("The original prediction already meets the requested target.")
        elif self.closest:
            lines.append(
                f"One match with the fewest changed inputs gave {self.closest.prediction}. Values used {json.dumps(self.closest.changes, ensure_ascii=False)}."
            )
        else:
            lines.append(
                "No tested alternative met the target. Other possible changes remain unknown."
            )
        lines.append(self.limitation)
        return "\n".join(lines)


def candidates(train, row, request, feasible):
    names = list(request.choices)
    if not set(names + request.immutable) <= set(train.columns):
        raise ValueError("Unrecognized feature")
    axes = []
    for name, values in request.choices.items():
        reference = train[name].dropna()
        current = row[name].iloc[0]
        if pd.isna(current) or reference.empty:
            raise ValueError("Missing reference or current value")
        if pd.api.types.is_bool_dtype(reference):
            valid = all(
                type(v) is bool and v in set(reference.unique()) for v in values
            )
        elif pd.api.types.is_numeric_dtype(reference):
            low, high = reference.min(), reference.max()
            integer = pd.api.types.is_integer_dtype(reference)
            valid = all(
                type(v) in (int, float)
                and low <= v <= high
                and (not integer or type(v) is int)
                for v in values
            )
        else:
            seen = set(reference.unique())
            valid = all(type(v) is str and v in seen for v in values)
        if not valid:
            raise ValueError(
                "Choose feasible types and values inside the training support"
            )
        axes.append([None, *dict.fromkeys(v for v in values if v != current)])
    accepted = []
    rejected = 0
    for point in product(*axes):
        changes = {k: v for k, v in zip(names, point, strict=True) if v is not None}
        if not changes:
            continue
        item = row.copy()
        for k, v in changes.items():
            item.at[item.index[0], k] = v
            if item[k].dtype != row[k].dtype or item[k].iloc[0] != v:
                raise ValueError("Scenario would change data type or lose precision")
        if feasible(item.iloc[0].to_dict()) is True:
            accepted.append((item, changes))
        else:
            rejected += 1
    return accepted, rejected


def simulate(
    folder,
    prepared,
    *,
    model,
    model_artifact,
    trusted_reference: SourceReference,
    request: Search,
    feasible: Callable[[dict], bool],
):
    """Verify the run before exposing private comparisons. Case is a displayed position."""
    from pathlib import Path

    from .contracts import Audit

    folder = Path(folder)
    a = Audit.model_validate_json((folder / "explanation.json").read_bytes())
    if (
        a.options.individual_examples != "include"
        or not a.outputs
        or a.options.report_level == "summary"
    ):
        raise ValueError("Requires a private report with displayed examples")
    examples = a.outputs[0].examples[: a.options.report_examples]
    locked = {
        *a.options.protected,
        *(a.options.unavailable_at_prediction or []),
        a.options.entity_column,
        a.options.time_column,
    }
    if request.case >= len(examples) or locked.intersection(request.choices):
        raise ValueError("Case unavailable or requested input is protected")
    if bool(a.class_labels) != (request.target_class is not None):
        raise ValueError("Target type differs from the fitted model")
    reproduce_explanations(
        folder,
        prepared,
        model=model,
        model_artifact=model_artifact,
        trusted_reference=trusted_reference,
    )
    if a.class_labels and str(request.target_class) not in a.class_labels:
        raise ValueError("Unknown target class")
    row = prepared.X_validation_raw.loc[[examples[request.case].row_index]]
    accepted, rejected = candidates(prepared.X_train_raw, row, request, feasible)
    batch = pd.concat([row, *[x for x, _ in accepted]], ignore_index=True)
    result = np.asarray(model.predict(batch)).reshape(-1).tolist()
    if len(result) != len(batch):
        raise ValueError("Unexpected prediction count")

    def meets(v):
        if a.class_labels:
            return str(v) == str(request.target_class)
        return (request.target_min is None or v >= request.target_min) and (
            request.target_max is None or v <= request.target_max
        )

    tested = [
        Alternative(changes=c, prediction=v, target_met=meets(v))
        for (_, c), v in zip(accepted, result[1:], strict=True)
    ]
    best = min(
        (item for item in tested if item.target_met),
        key=lambda item: len(item.changes),
        default=None,
    )
    already = meets(result[0])
    if a.class_labels:
        if str(result[0]) != a.predicted_labels[request.case]:
            raise ValueError("Prediction changed in scenario batch")
    elif not np.isclose(result[0], examples[request.case].output, rtol=1e-5, atol=1e-4):
        raise ValueError("Prediction changed in scenario batch")
    return Simulation(
        request=request,
        evaluation_sha256=a.evaluation_sha256,
        predictions_sha256=a.provenance.predictions_sha256,
        status="already_met" if already else "found" if best else "no_match",
        original=result[0],
        closest=None if already else best,
        tested=tested,
        rejected=rejected,
    )
