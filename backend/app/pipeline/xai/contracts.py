import hashlib
import json
import math
from collections import Counter
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

RowId = Annotated[int, Field(strict=True, ge=-(2**63), lt=2**63)]
Magnitude = Annotated[FiniteFloat, Field(ge=0)]
Fraction = Annotated[FiniteFloat, Field(ge=0, le=1)]
Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
ABS_TOL = 1e-4
REL_TOL = 1e-5
Strategy = Literal[
    "full", "uniform", "stratified", "quantile", "group", "error", "boundary"
]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Options(Contract):
    calibration_by_group: bool = False
    column_limit: int = Field(default=0, ge=0, le=100, strict=True)
    include_outcomes: bool = False

    @model_validator(mode="after")
    def require_permission(self):
        if self.include_outcomes and self.individual_examples != "include":
            raise ValueError(
                "Outcome display requires explicit individual example consent"
            )
        return self

    error_charts: bool = False
    contribution_explorer: bool = False
    audience: Literal["beginner", "business", "technical"] = "beginner"
    report_level: Literal["summary", "standard", "detailed"] = "detailed"
    verification_mode: Literal["exploratory", "verified"] = "exploratory"
    background: int = Field(default=100, gt=0, le=2000)
    sample: int = Field(default=500, gt=0, le=2000)
    sampling: Literal["auto"] | Strategy = "auto"
    sampling_group: str | None = None
    quantile_bins: int = Field(default=10, ge=2, le=50)
    decision_threshold: float | None = Field(default=None, gt=0, lt=1)
    stability_repeats: Literal[0] | Annotated[int, Field(ge=20, le=500)] = 100
    stability_top_k: int = Field(default=5, ge=1, le=50)
    max_stability_values: int = Field(default=25_000_000, gt=0)
    local: int = Field(default=10, ge=0, le=500)
    max_evaluation_rows: int = Field(default=100000, gt=0)
    max_source_rows: int = Field(default=1000000, gt=0)
    max_source_cells: int = Field(default=50_000_000, gt=0, strict=True)
    max_csv_bytes: int = Field(default=512 * 1024**2, gt=0, strict=True)
    max_features: int = Field(default=2000, gt=0)
    max_contribution_values: int = Field(default=2000000, gt=0)
    batch_size: int = Field(default=256, gt=0, le=2000)
    max_class_rate_checks: int = Field(default=500, ge=0, le=500)
    max_proxy_cells: int = Field(default=10_000_000, ge=0, le=10_000_000)
    max_pair_cells: int = Field(default=10_000_000, ge=0, le=10_000_000, strict=True)
    unavailable_at_prediction: list[Annotated[str, Field(min_length=1)]] | None = Field(
        default=None, max_length=2000
    )
    adaptive_sample: bool = False
    max_array_bytes: int | None = Field(default=None, gt=0)
    max_analysis_seconds: FiniteFloat | None = Field(default=None, gt=0)
    max_outputs: int = Field(default=20, gt=0)
    plot_outputs: int = Field(default=3, ge=0, le=20)
    report_examples: int = Field(default=3, ge=0, le=20)
    individual_examples: Literal["ask", "include", "exclude"] = "ask"
    segments: list[str] = Field(default_factory=list, max_length=20)
    protected: list[str] = Field(default_factory=list, max_length=20)
    intersections: list[tuple[str, str]] = Field(default_factory=list, max_length=5)
    fairness_rate_gap: FiniteFloat | None = Field(default=None, gt=0, le=1)
    fairness_mae_gap: FiniteFloat | None = Field(default=None, gt=0)
    entity_column: str | None = Field(default=None, min_length=1)
    time_column: str | None = Field(default=None, min_length=1)
    minimum_group: int = Field(default=20, ge=2)
    gap: float = Field(default=0.1, gt=0, le=1)
    # An optional assertion against the fitted mapping, never a renaming rule.
    feature_map: dict[str, str] | None = None

    @model_validator(mode="after")
    def check_sampling(self):
        seen = set()
        for left, right in self.intersections:
            key = frozenset((left, right))
            if len(key) != 2 or key in seen or not left.strip() or not right.strip():
                raise ValueError("Use unique pairs of distinct, nonblank group columns")
            if not key.issubset(self.protected):
                raise ValueError(
                    "Both intersection columns must be explicitly approved in protected"
                )
            seen.add(key)
        names = self.unavailable_at_prediction or []
        if len(set(names)) != len(names) or any(not name.strip() for name in names):
            raise ValueError("Use unique, nonblank original input names")
        if self.sampling == "group":
            if (
                not self.sampling_group
                or self.sampling_group not in self.segments + self.protected
            ):
                raise ValueError(
                    "Choose an explicitly approved segment or protected column for group sampling"
                )
        elif self.sampling_group is not None:
            raise ValueError("sampling_group requires group sampling")
        if self.decision_threshold is not None and self.sampling != "boundary":
            raise ValueError("decision_threshold requires boundary sampling")
        return self


class Sampling(Contract):
    """The i-th stratum ID and weight refer to the i-th explained row."""

    strategy: Strategy
    scope: Literal["final_test", "targeted"]
    population: int = Field(gt=0)
    breakdown: Literal["class", "quantile", "group", "all"]
    counts: list[Annotated[int, Field(ge=0)]] = Field(min_length=1)
    selected: list[Annotated[int, Field(ge=0)]]
    stratum_ids: list[int]
    weights: list[FiniteFloat] | None = None
    note: str = ""

    @property
    def importance_column(self):
        if self.scope == "targeted":
            return f"mean_absolute_contribution_{self.strategy}_cases_only"
        return "mean_absolute_contribution"

    def check_design(self, opts, labels, n):
        targeted = self.strategy in ("error", "boundary")
        stratified = self.strategy in ("stratified", "quantile", "group")
        if (self.scope == "targeted") != targeted:
            raise ValueError("Incorrect explanation scope")
        if opts.sampling == "auto":
            if self.population <= opts.sample:
                allowed = {"full"}
            elif labels:
                present = sum(total > 0 for total in self.counts)
                allowed = {"uniform" if opts.sample < present else "stratified"}
            else:
                allowed = {"uniform" if opts.sample == 1 else "quantile"}
        else:
            allowed = {opts.sampling}
        if self.strategy not in allowed or (
            self.strategy == "full" and n != self.population
        ):
            raise ValueError("Sampling strategy differs from request")
        if self.strategy == "boundary" and (
            not labels or (len(labels) == 2) != (opts.decision_threshold is not None)
        ):
            raise ValueError("Invalid boundary configuration")
        if self.strategy == "group":
            valid = self.breakdown == "group" and len(self.counts) <= 30
        elif labels:
            valid = (
                self.breakdown == "class"
                and len(self.counts) == len(labels)
                and self.strategy != "quantile"
            )
        elif self.strategy == "quantile":
            valid = (
                self.breakdown == "quantile" and len(self.counts) <= opts.quantile_bins
            )
        else:
            valid = (
                self.strategy != "stratified"
                and self.breakdown == "all"
                and len(self.counts) == 1
            )
        if (
            not valid
            or sum(self.counts) != self.population
            or len(self.counts) != len(self.selected)
        ):
            raise ValueError("Invalid population breakdown")
        if n != min(opts.sample, self.population) and not (
            self.strategy == "error" and labels
        ):
            raise ValueError("Unexpected sample size")
        if len(self.stratum_ids) != n or Counter(self.stratum_ids) != Counter(
            dict(enumerate(self.selected))
        ):
            raise ValueError("Sample counts differ from selected rows")
        for total, drawn in zip(self.counts, self.selected, strict=True):
            if drawn > total or (stratified and total and not drawn):
                raise ValueError("Invalid stratum coverage")
        expected = None
        if stratified:
            expected = [self.counts[i] / self.selected[i] for i in self.stratum_ids]
        if self.weights != expected:
            raise ValueError("Invalid sampling weights")


class Local(Contract):
    row_index: RowId
    baseline: FiniteFloat
    output: FiniteFloat
    contributions: dict[str, FiniteFloat] = Field(min_length=1)

    @model_validator(mode="after")
    def check_sum(self):
        reconstructed = math.fsum([self.baseline, *self.contributions.values()])
        if abs(reconstructed - self.output) > ABS_TOL + REL_TOL * abs(self.output):
            raise ValueError("Local contributions do not reconstruct the raw score")
        return self


class Output(Contract):
    label: str
    importance: dict[str, Magnitude] = Field(min_length=1)
    examples: list[Local]
    max_residual: Magnitude

    @model_validator(mode="after")
    def check_examples(self):
        if any(
            row.contributions.keys() != self.importance.keys() for row in self.examples
        ):
            raise ValueError("Local and global feature names differ")
        return self


class FeatureStability(Contract):
    p05: Magnitude
    p95: Magnitude
    top_k_frequency: Fraction

    @model_validator(mode="after")
    def ordered(self):
        if self.p05 > self.p95:
            raise ValueError("Reversed importance range")
        return self


def ranking_scope(importance, limit):
    """Count meaningful places and identify a unique leader at report precision."""
    peak = max(importance.values())
    active = sum(v > peak * 1e-12 for v in importance.values())
    leaders = [
        key for key, v in importance.items() if math.isclose(v, peak, rel_tol=1e-12)
    ]
    return min(limit, active), leaders[0] if len(leaders) == 1 else None


class RankEvidence(Contract):
    places: int = Field(ge=0)
    filled_places: int = Field(ge=0)
    overlap_p05: Fraction | None
    overlap_p95: Fraction | None
    leader: str | None
    outright_first: int | None = Field(ge=0)
    tied_first: int | None = Field(ge=0)
    margin_p05: FiniteFloat | None
    margin_p95: FiniteFloat | None

    def validate_ranking(self, output, ranking, repeats, limit):
        if ranking_scope(output.importance, limit) != (self.places, self.leader):
            raise ValueError("Ranking does not match observed importance")
        valid = ranking.defined_correlations
        if not (valid <= self.filled_places <= valid * self.places):
            raise ValueError("Inconsistent number of filled ranking places")
        if valid and len(set(output.importance.values())) == 1:
            raise ValueError("Equal reference values cannot define a ranking")
        if valid:
            if (
                self.overlap_p05 is None
                or self.overlap_p95 is None
                or self.overlap_p05 > self.overlap_p95
            ):
                raise ValueError("Invalid overlap range")
        elif self.overlap_p05 is not None or self.overlap_p95 is not None:
            raise ValueError("Overlap unavailable without comparable ranks")
        fields = (
            self.outright_first,
            self.tied_first,
            self.margin_p05,
            self.margin_p95,
        )
        if self.leader is None:
            if any(v is not None for v in fields):
                raise ValueError(
                    "Tied leaders cannot have individual retention evidence"
                )
        elif (
            None in fields
            or self.outright_first + self.tied_first > repeats
            or self.margin_p05 > self.margin_p95
            or self.outright_first > valid
        ):
            raise ValueError("Invalid first-place evidence")


class RankingStability(Contract):
    label: str
    features: dict[str, FeatureStability] = Field(min_length=2)
    mean_spearman: Annotated[FiniteFloat, Field(ge=-1, le=1)] | None
    defined_correlations: int = Field(ge=0)
    mean_overlap: Fraction | None
    evidence: RankEvidence | None = None


class Stability(Contract):
    status: Literal["completed", "skipped", "failed"]
    reason: str = ""
    method: Literal["bootstrap", "stratified_bootstrap"] | None = None
    seed: int
    repeats: int = 0
    top_k: int = 0
    rankings: list[RankingStability] = []

    def check_against(self, audit):
        if self.seed != audit.seed:
            raise ValueError("Stability seed differs from audit")
        if self.status != "completed":
            if (
                self.rankings
                or self.repeats
                or self.top_k
                or self.method
                or not self.reason.strip()
            ):
                raise ValueError(
                    "Incomplete stability checks need a reason and no results"
                )
            return
        opts = audit.options
        design = audit.sampling
        width = len(audit.outputs[0].importance)
        expected_method = (
            "stratified_bootstrap" if design.weights is not None else "bootstrap"
        )
        if (
            self.reason
            or design.scope != "final_test"
            or len(audit.explained_indices) < 10
            or (design.weights is not None and 1 in design.selected)
            or len(audit.explained_indices) * width * len(audit.outputs) * self.repeats
            > opts.max_stability_values
            or self.method != expected_method
            or self.repeats != opts.stability_repeats
            or self.repeats < 20
            or self.top_k != min(opts.stability_top_k, width // 2)
            or len(self.rankings) != len(audit.outputs)
        ):
            raise ValueError("Stability settings differ from sample or request")
        for output, ranking in zip(audit.outputs, self.rankings, strict=True):
            if (
                ranking.label != output.label
                or ranking.features.keys() != output.importance.keys()
            ):
                raise ValueError("Stability output or feature mismatch")
            if (
                ranking.defined_correlations > self.repeats
                or (ranking.mean_spearman is None)
                != (ranking.defined_correlations == 0)
                or (ranking.mean_overlap is None) != (ranking.defined_correlations == 0)
            ):
                raise ValueError("Inconsistent number of rank comparisons")
            expected_places = self.top_k
            if audit.schema_version >= 15:
                if ranking.evidence is None:
                    raise ValueError("Missing ranking uncertainty evidence")
                ranking.evidence.validate_ranking(
                    output, ranking, self.repeats, self.top_k
                )
                expected_places = ranking.evidence.filled_places / self.repeats
                for name, score in output.importance.items():
                    frequency = ranking.features[name].top_k_frequency
                    if (
                        (score == 0 and frequency != 0)
                        or frequency
                        > ranking.defined_correlations / self.repeats + 1e-12
                    ):
                        raise ValueError("Inconsistent feature placement frequency")
            elif ranking.evidence is not None:
                raise ValueError("Unexpected ranking evidence on earlier schema")
            if not math.isclose(
                math.fsum(f.top_k_frequency for f in ranking.features.values()),
                expected_places,
                abs_tol=1e-8,
            ):
                raise ValueError("Top feature frequencies do not sum to k")


class TreeSpec(Contract):
    library: Literal["xgboost", "lightgbm", "catboost"]
    booster: str = Field(min_length=1)
    objective: str = Field(min_length=1)
    link: Literal["identity", "sigmoid", "softmax"]


class TreeMember(Contract):
    name: str = Field(min_length=1)
    weight: FiniteFloat = Field(gt=0, le=1)
    spec: TreeSpec
    learner_sha256: Digest


class EnsembleSpec(Contract):
    library: Literal["autogluon"] = "autogluon"
    link: Literal["identity"] = "identity"
    aggregation: Literal["bag", "weighted"]
    members: list[TreeMember] = Field(min_length=1, max_length=16)

    @model_validator(mode="after")
    def check_members(self):
        n = len(self.members)
        if len({m.name for m in self.members}) != n or any(
            m.spec.link != "identity" for m in self.members
        ):
            raise ValueError("Expected distinct regression components")
        if not math.isclose(math.fsum(m.weight for m in self.members), 1, abs_tol=1e-7):
            raise ValueError("Invalid ensemble weights")
        if self.aggregation == "bag" and any(m.weight != 1 / n for m in self.members):
            raise ValueError("Bag weights must be uniform")
        return self

    def fingerprint(self):
        return hashlib.sha256(
            json.dumps(self.model_dump(), sort_keys=True).encode()
        ).hexdigest()


class Finding(Contract):
    kind: Literal["imbalance", "segment", "fairness", "leakage", "limitation"]
    detail: str
    rows: int = Field(ge=0)
    measures: dict[str, FiniteFloat] = {}


class SourceReference(Contract):
    """Trusted fingerprints supplied by the training owner, never inferred."""

    run_id: UUID
    attempt_id: UUID
    data_sha256: Digest
    model_sha256: Digest
    evaluation_sha256: Digest | None = None
    preprocessing_sha256: Digest | None = None
    predictions_sha256: Digest | None = None
    learner_sha256: Digest | None = None


class Provenance(Contract):
    data_sha256: Digest | None = None
    model_artifact_sha256: Digest | None = None
    preprocessing_sha256: Digest | None = None
    predictions_sha256: Digest | None = None
    learner_sha256: Digest | None = None
    reference: SourceReference | None = None
    model_parameters: dict[str, str | int | float | bool] = {}
    metrics_reproduced: bool = False
    source_status: Literal["unverified", "artifacts_verified", "mismatch"] = (
        "unverified"
    )
    predictor_identity: Literal["unverified", "learner_and_predictions_matched"] = (
        "unverified"
    )
    detail: str = "No trusted training fingerprints supplied."


class Performance(Contract):
    seconds: dict[str, Magnitude] = {}
    sample_limit: int = Field(gt=0, le=2000)
    batch_rows: int = Field(default=0, ge=0)
    batches: int = Field(default=0, ge=0)
    array_bytes: int = Field(default=0, ge=0)


class InputCheck(Contract):
    status: Literal["completed", "partial", "skipped", "failed"]
    detail: str
    checked: int = Field(default=0, ge=0)
    matches: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def check_counts(self):
        if self.matches > self.checked or (
            self.status in {"skipped", "failed"} and self.checked
        ):
            raise ValueError("Invalid input check counts")
        return self


class ErrorBin(Contract):
    n: int = Field(gt=0, strict=True)
    estimate: FiniteFloat
    observed: FiniteFloat


class ErrorChart(Contract):
    matrix: list[list[Annotated[int, Field(ge=0, strict=True)]]] = Field(max_length=12)
    bins: list[ErrorBin] = Field(min_length=1, max_length=10)

    def validate_against(self, result):
        n = result.split.test_rows
        size = len(result.class_labels or [])
        if (
            sum(b.n for b in self.bins) != n
            or len(self.matrix) != size
            or any(len(row) != size for row in self.matrix)
        ):
            raise ValueError("Chart size mismatch")
        if not size:
            if any(b.n < 10 for b in self.bins):
                raise ValueError("Small regression bin")
            return
        if sum(map(sum, self.matrix)) != n or any(
            not (0 <= b.estimate <= 1 and 0 <= b.observed <= 1) for b in self.bins
        ):
            raise ValueError("Invalid chart values")
        total = sum(row[i] for i, row in enumerate(self.matrix))
        score = next(e for e in result.leaderboard if e.selected).metrics.get(
            "accuracy"
        )
        if not math.isclose(
            sum(b.n * b.observed for b in self.bins), total, abs_tol=1e-7
        ) or (
            score
            and score.value is not None
            and not math.isclose(score.value, total / n, rel_tol=1e-5, abs_tol=1e-7)
        ):
            raise ValueError("Chart accuracy mismatch")


class ColumnCheck(Contract):
    name: str
    kind: Literal["numeric", "categorical", "empty", "boolean"]
    train_missing: int = Field(ge=0)
    test_missing: int = Field(ge=0)
    distinct: int = Field(ge=0)
    unusual: int | None = Field(ge=0)
    unseen: int | None = Field(ge=0)
    notes: list[str]


class BandCheck(Contract):
    group: str
    band: int = Field(ge=0, le=4)
    n: int = Field(gt=0)
    other: int = Field(gt=0)
    correct: int = Field(ge=0)
    other_correct: int = Field(ge=0)
    confidence: Fraction
    other_confidence: Fraction

    @model_validator(mode="after")
    def consistent(self):
        if (
            self.correct > self.n
            or self.other_correct > self.other
            or any(
                not self.band / 5 - 1e-9 <= v <= (self.band + 1) / 5 + 1e-9
                for v in (self.confidence, self.other_confidence)
            )
        ):
            raise ValueError("Inconsistent calibration band")
        return self


class Audit(Contract):
    calibration: list[BandCheck] = Field(default_factory=list, max_length=100)
    columns_reviewed: list[ColumnCheck] = Field(default_factory=list, max_length=100)
    local_outcomes: list[str | FiniteFloat] = Field(default_factory=list, max_length=20)
    error_chart: ErrorChart | None = None
    schema_version: Literal[
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
        12,
        13,
        14,
        15,
        16,
        17,
        18,
        19,
        20,
        21,
        22,
        23,
    ] = 23
    input_checks: dict[Literal["availability", "pair_sum"], InputCheck] = Field(
        default_factory=dict
    )
    performance: Performance | None = None
    predicted_labels: list[str] = []
    run_id: UUID
    attempt_id: UUID
    model: str
    engine: str
    method: Literal["TreeSHAP", "MATLAB", "none"]
    status: Literal["completed", "unsupported", "unavailable", "failed"] = "unavailable"
    reason: str = ""
    created_utc: str
    versions: dict[str, str]
    partition: Literal["final_test"] = "final_test"
    split_hash: str
    evaluation_sha256: str
    options: Options
    seed: int
    training_reference_indices: list[RowId] = []
    explained_indices: list[RowId] = []
    sampling: Sampling | None = None
    stability: Stability | None = None
    feature_map: dict[str, str] = {}
    mapping_source: Literal["identity", "autogluon", "sklearn"] | None = None
    tree_spec: TreeSpec | EnsembleSpec | None = None
    class_labels: list[str] | None = None
    implementation: str = ""
    scale: str = ""
    outputs: list[Output] = []
    findings: list[Finding] = []
    limitations: list[str] = []
    provenance: Provenance = Field(default_factory=Provenance)

    def current_reference(self) -> SourceReference:
        p = self.provenance
        if not (
            p.data_sha256
            and p.model_artifact_sha256
            and p.preprocessing_sha256
            and p.predictions_sha256
            and p.learner_sha256
        ):
            raise ValueError("Incomplete audit evidence")
        return SourceReference(
            run_id=self.run_id,
            attempt_id=self.attempt_id,
            data_sha256=p.data_sha256,
            model_sha256=p.model_artifact_sha256,
            evaluation_sha256=self.evaluation_sha256,
            preprocessing_sha256=p.preprocessing_sha256,
            predictions_sha256=p.predictions_sha256,
            learner_sha256=p.learner_sha256,
        )

    def check_evaluation_labels(self, labels):
        """Compare saved output identities to the evaluation's ordered labels."""
        if self.status != "completed":
            if self.predicted_labels:
                raise ValueError("Local predictions require completed explanations")
            return
        expected = None if labels is None else list(map(str, labels))
        if self.schema_version >= 2 and self.class_labels != expected:
            raise ValueError("Explanation classes differ from evaluation")
        titles = [output.label for output in self.outputs]
        if expected is None:
            expected = ["prediction"]
        elif len(expected) == 2 and len(titles) == 1:
            expected = expected[1:]
        if titles != expected:
            raise ValueError("Explanation outputs differ from evaluation")

    @model_validator(mode="after")
    def check_result(self):
        if self.calibration and (
            self.schema_version < 23
            or not self.options.calibration_by_group
            or not self.options.protected
            or not self.provenance.metrics_reproduced
            or any(
                min(c.n, c.other) < self.options.minimum_group for c in self.calibration
            )
        ):
            raise ValueError("Group calibration requires sufficient verified evidence")
        if self.columns_reviewed and (
            self.schema_version < 22
            or len(self.columns_reviewed) > self.options.column_limit
            or len({c.name for c in self.columns_reviewed})
            != len(self.columns_reviewed)
        ):
            raise ValueError("Column review differs from the requested scope")
        expected_cases = (
            len(self.outputs[0].examples[: self.options.report_examples])
            if self.outputs
            and self.status == "completed"
            and self.schema_version >= 21
            and self.options.report_level != "summary"
            and self.options.include_outcomes
            else 0
        )
        if len(self.local_outcomes) != expected_cases or any(
            (v not in self.class_labels if self.class_labels else isinstance(v, str))
            for v in self.local_outcomes
        ):
            raise ValueError("Outcome count or class differs from displayed cases")
        if self.error_chart is not None and (
            self.schema_version < 19
            or not self.options.error_charts
            or not self.provenance.metrics_reproduced
        ):
            raise ValueError("Unverified chart")
        if (
            self.schema_version >= 12
            and self.options.individual_examples == "exclude"
            and (
                self.options.local
                or self.predicted_labels
                or any(o.examples for o in self.outputs)
            )
        ):
            raise ValueError("Excluded individual examples cannot be retained")
        train, test = self.training_reference_indices, self.explained_indices
        if len(train) > self.options.background or len(test) > self.options.sample:
            raise ValueError("Sample exceeds the configured row limit")
        if len(set(train + test)) != len(train) + len(test):
            raise ValueError("Repeated or overlapping row IDs")
        if self.status != "completed":
            if self.stability is not None:
                raise ValueError("Stability requires completed explanations")
            if self.outputs or not self.reason.strip() or self.sampling is not None:
                raise ValueError("Incomplete results need a reason and no outputs")
            return self
        if self.method != "TreeSHAP" or self.reason or not test or not self.outputs:
            raise ValueError("Invalid completed explanation")
        if self.schema_version >= 4:
            if self.schema_version >= 6:
                expected = (
                    min(len(test), self.options.local) if self.class_labels else 0
                )
                if len(self.predicted_labels) != expected or any(
                    label not in (self.class_labels or [])
                    for label in self.predicted_labels
                ):
                    raise ValueError(
                        "Local predictions differ from explanation classes or count"
                    )
            if self.sampling is None:
                raise ValueError("Missing sampling evidence")
            options = self.options
            if self.schema_version >= 8:
                p = self.performance
                if p is None or not 0 < p.sample_limit <= options.sample:
                    raise ValueError("Invalid performance evidence")
                if p.sample_limit != options.sample:
                    if not options.adaptive_sample or options.sampling == "full":
                        raise ValueError("Unauthorized sample reduction")
                    options = options.model_copy(update={"sample": p.sample_limit})
                from .performance import batch_plan

                rows, size = batch_plan(
                    options,
                    len(test),
                    len(self.feature_map),
                    len(self.outputs),
                    len(self.outputs[0].importance),
                )
                if (p.batch_rows, p.batches, p.array_bytes) != (
                    rows,
                    math.ceil(len(test) / rows),
                    size,
                ):
                    raise ValueError("Batch evidence differs from explanation")
            self.sampling.check_design(options, self.class_labels, len(test))
        if self.schema_version >= 5:
            if self.stability is None:
                raise ValueError("Missing stability status")
            self.stability.check_against(self)
        if not self.feature_map or not self.implementation or not self.scale:
            raise ValueError("Missing explanation metadata")
        titles = [output.label for output in self.outputs]
        if len(set(titles)) != len(titles) or len(titles) > self.options.max_outputs:
            raise ValueError("Invalid output labels or count")
        if self.schema_version >= 3:
            p = self.provenance
            if not p.metrics_reproduced or p.source_status == "mismatch":
                raise ValueError("Explanation requires consistent evaluation results")
            require_match = (
                self.options.verification_mode == "verified"
                or p.predictor_identity != "unverified"
            )
            if require_match and (
                p.source_status != "artifacts_verified"
                or p.predictor_identity == "unverified"
                or p.reference != self.current_reference()
            ):
                raise ValueError("Incomplete or inconsistent verified reference")
        if self.schema_version >= 2:
            spec = self.tree_spec
            if not spec or not self.mapping_source:
                raise ValueError("Missing fitted model or mapping information")
            if isinstance(spec, EnsembleSpec) and (
                self.schema_version < 11
                or self.engine != "autogluon.tabular"
                or self.provenance.learner_sha256 != spec.fingerprint()
            ):
                raise ValueError("Inconsistent ensemble evidence")
            if self.engine not in (spec.library, "autogluon.tabular"):
                raise ValueError("Inconsistent model library")
            if (self.engine == "autogluon.tabular") != (
                self.mapping_source == "autogluon"
            ):
                raise ValueError("Mapping source and engine differ")
            if not self.implementation.startswith(spec.library + "."):
                raise ValueError("Tree implementation differs from fitted library")
            labels = self.class_labels
            if spec.link == "identity":
                if labels is not None or titles != ["prediction"]:
                    raise ValueError("Invalid regression outputs")
            elif (
                not labels
                or len(labels) < 2
                or len(set(labels)) != len(labels)
                or len(labels) > self.options.max_outputs
                or (spec.link == "sigmoid" and len(labels) != 2)
                or titles != (labels[1:] if spec.link == "sigmoid" else labels)
            ):
                raise ValueError("Class labels and outputs differ")
            if self.mapping_source == "identity" and any(
                k != v for k, v in self.feature_map.items()
            ):
                raise ValueError("Raw features cannot be reassigned")
            claimed = self.options.feature_map
            if claimed is not None and list(claimed.items()) != list(
                self.feature_map.items()
            ):
                raise ValueError("Fitted mapping differs from requested mapping")
        for output in self.outputs:
            if set(self.feature_map.values()) != output.importance.keys():
                raise ValueError("Mapping and global features differ")
            if [row.row_index for row in output.examples] != test[: self.options.local]:
                raise ValueError("Local rows differ from analyzed sample")
        return self
