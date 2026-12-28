"""Versioned inputs for reproducible report rendering."""

from typing import Annotated, Literal

from pydantic import Field, JsonValue

from backend.app.schemas.evaluation import Metric

from .contracts import Contract


def csv_label(value, schema_version):
    """Keep spreadsheet formula prefixes inert while retaining raw labels in JSON."""
    if schema_version >= 12 and value.lstrip().startswith(("=", "+", "-", "@", "'")):
        return "'" + value
    return value


class ScoreRow(Contract):
    role: Literal["Baseline", "Selected", "Candidate"]
    model: str
    metrics: dict[str, Metric]
    warnings: list[str]

    def line(self):
        values = " | ".join(
            f"{k} {v.value if v.value is not None else 'undefined'} ({v.unit}, {v.direction} is better)"
            for k, v in self.metrics.items()
        )
        return f"{self.role} {self.model} | {values}"


def score_rows(result):
    rows = [ScoreRow(role="Baseline", **result.baseline.model_dump())]
    for entry in result.leaderboard:
        rows.append(
            ScoreRow(
                role="Selected" if entry.selected else "Candidate",
                model=entry.model,
                metrics=entry.metrics,
                warnings=entry.warnings,
            )
        )
    return rows


class Notice(Contract):
    severity: Literal["Critical", "Warning", "Caution", "Information"]
    title: str
    explanation: str
    actions: list[str] = Field(min_length=1)


class Decision(Contract):
    assessment: Literal[
        "Investigate high-risk findings",
        "Insufficient evidence",
        "Requires additional validation",
        "Suitable for further experimentation",
    ]
    comparison: list[str]
    notices: list[Notice]


class ReportContext(Contract):
    renderer_version: Literal[1, 2, 3] = 1
    decision: Decision | None = None
    summary: dict[str, JsonValue] | None
    profile: dict[str, JsonValue] | None
    route: dict[str, JsonValue] | None
    images: list[Annotated[str, Field(pattern=r"^[a-z0-9_]+\.png$")]]
    scores: list[ScoreRow]
    importance_csv: bool
