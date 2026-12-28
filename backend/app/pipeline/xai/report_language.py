"""Evidence-based wording shared by screen, Markdown and print reports."""

from scipy.special import expit, softmax

from .fairness import exceeds
from .stability import effective_rows


def class_name(label, result, profile):
    names = (profile or {}).get("class_names")
    labels = result.class_labels or []
    if isinstance(names, list) and len(names) == len(labels):
        for value, name in zip(labels, names, strict=True):
            if str(value) == str(label):
                return f"{name} (class {label})"
    return f"class {label}"


def overview(audit, result, summary, profile, route):
    lines = []
    purpose = (profile or {}).get("purpose")
    lines.append(
        purpose
        if isinstance(purpose, str) and purpose.strip()
        else f"The model predicts the column called '{result.target_column}'. Its real-world purpose was not supplied."
    )
    if audit.schema_version < 6:
        lines.append(
            f"It was checked on {result.split.test_rows} test examples kept separate from training."
        )
    selected = next(entry for entry in result.leaderboard if entry.selected)
    accuracy = selected.metrics.get("accuracy")
    error = selected.metrics.get("mean_absolute_error")
    if accuracy is not None and accuracy.value is not None:
        lines.append(
            f"The selected model was correct on {accuracy.value:.1%} of test examples."
        )
        baseline = result.baseline.metrics.get("accuracy")
        if baseline is not None and baseline.value is not None:
            lines.append(
                f"The simple comparison model was correct on {baseline.value:.1%}."
            )
    elif error is not None and error.value is not None:
        lines.append(
            f"The average absolute prediction error was {error.value:.3g} target units. The meaning of those units depends on the dataset."
        )
    else:
        lines.append(
            "Read the recorded metrics below; no simple accuracy or average-error summary is available."
        )
    if audit.schema_version >= 6:
        if summary:
            lines.append(
                f"Preparation removed {len(summary.get('dropped_constant_columns', []))} constant columns and excluded {summary.get('rows_without_target', 0)} rows without a target."
            )
        lines.append(
            "Suitability for your use has not been established. Check the cost of mistakes and define acceptable error rates before deployment."
        )
        return lines
    rationale = (route or {}).get("rationale") or (route or {}).get("reason")
    lines.append(
        f"The supplied reason for choosing this model was {rationale}"
        if isinstance(rationale, str)
        else "No model-selection explanation was supplied. This report cannot establish why the router chose the model."
    )
    if summary:
        lines.append(
            f"Data preparation kept {summary.get('training_rows', 'unknown')} training rows and removed {len(summary.get('dropped_constant_columns', []))} constant feature columns."
        )
        lines.append(
            "A constant column has the same value across training rows. Removing it avoids an input that cannot distinguish those rows."
        )
    lines.append(
        "Suitability for your use has not been established. Compare the errors and limitations with your requirements and the consequences of a wrong prediction."
    )
    return lines


def prediction_text(audit, result, profile, index):
    if result.class_labels is None:
        value = audit.outputs[0].examples[index].output
        return f"The predicted value of {result.target_column} was {value:.5g} target units."
    scores = [o.examples[index].output for o in audit.outputs]
    if audit.tree_spec.link == "sigmoid":
        p = expit(scores[0])
        probabilities = [1 - p, p]
    else:
        probabilities = softmax(scores)
    label = audit.predicted_labels[index]
    probability = probabilities[audit.class_labels.index(label)]
    return (
        f"The model predicted {class_name(label, result, profile)} and assigned it a probability of {probability:.2%}. "
        "This is the model’s estimate. Its accuracy at this probability level requires a separate calibration check."
    )


def individual_explanation(example, output, result, profile):
    target = (
        "the predicted value"
        if result.class_labels is None
        else f"the model score for {class_name(output.label, result, profile)}"
    )
    increases = sorted(
        ((k, v) for k, v in example.contributions.items() if v > 0),
        key=lambda item: -item[1],
    )
    decreases = sorted(
        ((k, v) for k, v in example.contributions.items() if v < 0),
        key=lambda item: item[1],
    )
    lines = [
        f"Example from row {example.row_index}. The model started at {example.baseline:.4g} and reached {example.output:.4g} after adding the feature contributions."
    ]
    for entries, direction in [(increases, "up"), (decreases, "down")]:
        if entries:
            lines.append(
                f"The strongest factors pushing {target} {direction} were "
                + ", ".join(k for k, _ in entries[:3])
                + "."
            )
    if result.class_labels is not None:
        lines.append(
            "These are internal scores before conversion to probabilities. A contribution is not a percentage-point change."
        )
    lines.append(
        "This describes the model's behavior. It does not prove that these factors caused the real-world outcome."
    )
    return lines


def sampling_summary(audit, result):
    s = audit.sampling
    n = len(audit.explained_indices)
    yield f"We explained {n} of {s.population} final test rows ({n / s.population:.1%}). The reported model scores use the full test set."
    if s.strategy == "full":
        yield "Every test row is included."
    elif s.strategy == "uniform":
        yield "We chose rows at random. Small groups can be missed."
    elif s.strategy == "error":
        yield (
            "We selected incorrect predictions."
            if result.class_labels
            else "We selected the largest absolute prediction errors."
        )
    elif s.strategy == "boundary":
        if audit.options.decision_threshold is not None:
            yield f"We selected rows where the probability of class {result.class_labels[1]} was closest to the supplied cutoff of {audit.options.decision_threshold:g}."
        else:
            yield "We selected rows with the smallest gap between the two highest class probabilities."
    elif s.strategy == "group":
        yield f"We sampled each group in the approved column {audit.options.sampling_group}. Group values are omitted from this summary."
    elif s.strategy == "quantile":
        yield "We sampled across ranges of the actual target, from low to high."
    else:
        yield "We sampled each class present in the test set."
    if s.weights is not None:
        yield "Each sampled row counts in proportion to how many test rows it represents. This keeps small groups from having too much influence on the average."
    if s.note:
        yield s.note
    if s.breakdown == "group":
        yield f"Covered {sum(v > 0 for v in s.selected)} of {len(s.counts)} groups."
    elif s.breakdown != "all":
        for i, (drawn, total) in enumerate(zip(s.selected, s.counts, strict=True)):
            name = (
                f"Class {result.class_labels[i]}"
                if s.breakdown == "class"
                else f"Target range {i + 1}"
            )
            yield f"{name} — {drawn} of {total} test rows included."
    if audit.schema_version >= 5:
        yield f"Random seed {audit.seed}. Training rows are used separately for duplicate checks. The starting score comes from the fitted trees."
    else:
        yield f"Random seed {audit.seed}. We used {len(audit.training_reference_indices)} training rows only to check for repeats. The starting score comes from the fitted trees."
    yield "Individual examples and dot charts use selected rows without weighting. They may differ from the overall pattern."


def stability_summary(check, design=None):
    if check.status != "completed":
        yield "Ranking stability was not measured. " + check.reason
        return
    yield (
        f"We drew {check.repeats} new samples from the same explained rows, allowing repeats. "
        "The fitted model stayed the same."
    )
    if check.method == "stratified_bootstrap":
        yield "We drew rows within each sampled group and kept its original share of the test set."
    if check.rankings and check.rankings[0].evidence is not None:
        yield (
            f"We compared up to {check.top_k} leading factors per output. Ties share places. Factors with no measurable contribution receive no place. "
            "The ranges below show the middle 90% of resampled averages."
        )
        if design is not None and design.weights is not None:
            yield (
                f"The weights give an effective sample size of {effective_rows(design):.1f} out of {sum(design.selected)} rows. "
                "This describes how concentrated the weights are. It cannot confirm that the rows are independent."
            )
        yield "These checks concern average feature importance. They do not measure uncertainty in an individual prediction."
    else:
        yield (
            f"We compared the top {check.top_k} against the original ranking. Tied factors share the available places. "
            "The ranges below show the middle 90% of resampled averages."
        )
    yield (
        "This checks sensitivity to the rows we have. It cannot show how the model will behave after retraining or on new data. "
        "The ranges are descriptive and do not measure prediction accuracy."
    )


def leader_text(ranking, repeats):
    e = ranking.evidence
    if not e.places:
        return "No factor had a measurable contribution. There is no leading factor to compare."
    if e.leader is None:
        return "Several factors shared first place. The evidence does not identify a single leader."
    return (
        f"{e.leader} ranked first on its own in {e.outright_first} of {repeats} resamples and shared first place in {e.tied_first}. "
        "The leading factors can stay the same while their order changes."
    )


def ranking_summary(ranking, repeats):
    evidence = ranking.evidence
    if evidence is not None:
        yield leader_text(ranking, repeats)
        if evidence.leader is not None:
            yield (
                f"The middle 90% of differences between its average importance and the strongest competing factor ranged from {evidence.margin_p05:.4g} to {evidence.margin_p95:.4g}. "
                "A negative difference means a competitor ranked higher."
            )
    if ranking.mean_overlap is None:
        yield "There was no usable ranking comparison. Equal scores cannot distinguish factors."
        return
    yield (
        f"On average, {ranking.mean_overlap:.1%} of the leading places matched the original list "
        f"across {ranking.defined_correlations} of {repeats} samples with comparable rankings."
    )
    if evidence is not None:
        yield f"For {evidence.places} leading places, the middle 90% of the overlap results ranged from {evidence.overlap_p05:.1%} to {evidence.overlap_p95:.1%}."
    yield (
        f"The average rank correlation was {ranking.mean_spearman:.3f}. "
        "A value of 1 means the same order, 0 means no consistent rank relationship and -1 means the reverse order."
    )


def gap_summary(measures):
    if "holm_p" not in measures:
        return " The data did not support an adjusted comparison. Review the observed difference directly."
    scale, unit = (
        (100, "percentage points") if "events" in measures else (1, "target units")
    )
    gap = measures["gap"] * scale
    low = measures["gap_low"] * scale
    high = measures["gap_high"] * scale
    evidence = (
        "The difference warrants follow-up after accounting for multiple checks."
        if measures["holm_p"] <= 0.05
        else "The statistical evidence is inconclusive after accounting for multiple checks."
    )
    return (
        f" The difference (group minus remaining rows) is {gap:+.3g} {unit}. "
        f"The 95% range for this difference is {low:.3g} to {high:.3g} {unit}. "
        f"{evidence} Adjusted p-value {measures['holm_p']:.3g} across {int(measures['comparisons'])} checks."
    )


def risk_summary(audit):
    for finding in audit.findings:
        m = finding.measures
        if finding.kind == "imbalance" and "training_share" in m:
            yield f"{finding.detail}. This class accounted for {m['training_share']:.1%} of training rows."
            if "recall" in m:
                yield (
                    f"The model identified {int(m['correct'])} of {finding.rows} actual cases ({m['recall']:.1%}). "
                    + (
                        f"The estimated 95% range for this rate is {m['recall_low']:.1%} to {m['recall_high']:.1%}."
                        if "recall_low" in m
                        else "Repeated observations limit statistical interpretation."
                    )
                )
                if "precision" not in m:
                    yield "The model never predicted this class, so precision cannot be calculated."
            elif not finding.rows:
                yield "No test examples were available for this class."
        if finding.kind in {"segment", "fairness"} and "other_rows" in m:
            if m.get("dependent_rows"):
                if "group_rate" in m:
                    description = (
                        f"{m['group_rate']:.1%} compared with {m['other_rate']:.1%}."
                    )
                elif "events" in m:
                    description = (
                        f"{m['group_loss']:.1%} compared with {m['other_loss']:.1%}."
                    )
                else:
                    description = f"{m['group_loss']:.3g} compared with {m['other_loss']:.3g} target units."
            elif "group_rate" in m:
                description = f"{m['group_rate']:.1%} compared with {m['other_rate']:.1%}. Estimated 95% range for this group {m['rate_low']:.1%} to {m['rate_high']:.1%}."
            elif "error_low" in m:
                description = f"{m['group_loss']:.1%} compared with {m['other_loss']:.1%}. Estimated 95% range for this group {m['error_low']:.1%} to {m['error_high']:.1%}."
            else:
                description = f"{m['group_loss']:.3g} compared with {m['other_loss']:.3g} target units. Standard error for this group {m['mae_standard_error']:.3g}."
            if "group_signed_error" in m:
                description += f" Mean signed error (prediction minus actual) was {m['group_signed_error']:+.3g} versus {m['other_signed_error']:+.3g} target units."
            if audit.schema_version >= 7:
                description += gap_summary(m)
            yield f"{finding.detail}. {finding.rows} versus {int(m['other_rows'])} eligible rows. {description}"


def warnings(audit, result):
    """Return title, explanation and actions only for evidence-supported flags."""
    items = []
    if audit.schema_version >= 14:
        for note in audit.limitations:
            if (
                "inputs have no observed test values" in note
                or "outside the training range" in note
            ):
                items.append(
                    (
                        "Test inputs differ from training",
                        note,
                        [
                            "Check units, missing values and how the data was collected before relying on these predictions."
                        ],
                    )
                )
            elif "test cells contain categories unseen in training" in note:
                items.append(
                    (
                        "New categories appeared in testing",
                        note,
                        [
                            "Check results for new categories separately. The fitted model may treat them as unknown."
                        ],
                    )
                )
    if any(f.measures.get("dependent_rows") for f in audit.findings):
        items.append(
            (
                "Repeated observations affect uncertainty",
                "Some test rows refer to the same person or item. Rates count rows. Independent-row intervals and statistical tests were withheld.",
                [
                    "Review results by independent person or item before drawing conclusions."
                ],
            )
        )
    check = audit.stability
    if check and check.status == "failed":
        items.append(
            (
                "Ranking stability could not be checked",
                check.reason,
                [
                    "Review the calculation with the model owner before relying on the order of the factors."
                ],
            )
        )
    elif check and check.status == "completed":
        for ranking in check.rankings:
            e = ranking.evidence
            if (
                e is not None
                and e.places
                and (e.leader is None or e.outright_first < 0.8 * check.repeats)
            ):
                items.append(
                    (
                        "First place is uncertain",
                        f"For output {ranking.label}. "
                        + leader_text(ranking, check.repeats)
                        + " We flag ties or an outright first-place rate below 80% for review.",
                        [
                            "Review the strongest factors together. Avoid basing decisions on just one factor."
                        ],
                    )
                )
            if (
                e is not None
                and e.overlap_p05 is not None
                and e.overlap_p05 < 0.70 <= ranking.mean_overlap
            ):
                items.append(
                    (
                        "Some samples had different leading factors",
                        f"For output {ranking.label}, average overlap was {ranking.mean_overlap:.1%}, but the lower end of the middle 90% was {e.overlap_p05:.1%}, below the 70% review guideline.",
                        [
                            "Check whether a larger representative sample gives a more consistent list."
                        ],
                    )
                )
            if ranking.defined_correlations < check.repeats:
                items.append(
                    (
                        "Some rankings could not be compared",
                        f"For output {ranking.label}, {check.repeats - ranking.defined_correlations} comparisons had no clear order because all scores in a ranking were equal.",
                        ["Inspect tied scores before interpreting a leading factor."],
                    )
                )
            if ranking.mean_overlap is not None and ranking.mean_overlap < 0.70:
                items.append(
                    (
                        "The leading factors changed across samples",
                        f"For output {ranking.label}, the leading places matched {ranking.mean_overlap:.1%} on average. This is below the 70% review guideline.",
                        [
                            "Compare the ranges for competing factors. Review a larger representative sample if available.",
                            "Treat the exact order as uncertain. This flag alone does not establish a model defect.",
                        ],
                    )
                )
    if audit.sampling and audit.sampling.scope == "targeted":
        items.append(
            (
                "These explanations cover selected cases only",
                "The factors below describe the chosen cases. They can give a misleading picture of typical predictions.",
                ["Run automatic sampling for an overview of the whole test set."],
            )
        )
    elif (
        audit.sampling
        and audit.sampling.breakdown == "class"
        and 0 in audit.sampling.selected
    ):
        items.append(
            (
                "Some classes have no examples in the explanation",
                "Factors for these classes may be hard to interpret without examples of their true outcomes.",
                [
                    "Check the test class counts and use a larger stratified sample where possible."
                ],
            )
        )
    if audit.status != "completed":
        items.append(
            (
                "An explanation is missing",
                "The explanation step did not complete. Recorded evaluation results remain available. "
                + audit.reason,
                [
                    "Check the stated missing dependency or unsupported model with the project owner.",
                    "Use the evaluation results with this explanation limitation clearly stated.",
                ],
            )
        )
    if audit.provenance.source_status == "mismatch":
        items.append(
            (
                "The supplied evidence does not match this run",
                audit.provenance.detail,
                [
                    "Check the run and attempt with the training owner before using this explanation."
                ],
            )
        )
    elif audit.provenance.source_status != "artifacts_verified":
        items.append(
            (
                "Original sources have not been fully verified",
                "We could not confirm that the supplied data and saved model files match the original training records.",
                [
                    "Ask the model owner to verify the original data and saved model files.",
                    "Confirm the predictor was loaded from the same saved model artifact.",
                ],
            )
        )
    elif audit.provenance.predictor_identity == "unverified":
        items.append(
            (
                "The loaded predictor still needs confirmation",
                "The files match the supplied training records, but the loaded copy of the model still needs confirmation.",
                ["Ask the training owner to confirm how the predictor was loaded."],
            )
        )
    for finding in audit.findings:
        if (
            audit.schema_version >= 5
            and finding.measures.get("largest_to_smallest", 0) >= 5
        ):
            items.append(
                (
                    "Training classes are uneven",
                    f"The largest class has {finding.measures['largest_to_smallest']:.1f} times as many examples as the smallest. Overall accuracy can hide missed cases.",
                    [
                        "Check how often the model identified each class and review the cost of missing rare cases."
                    ],
                )
            )
        if finding.kind == "leakage":
            if finding.measures.get("late_inputs"):
                items.append(
                    (
                        "An input arrives too late",
                        finding.detail
                        + " A score using this information may be too optimistic.",
                        [
                            "Confirm the prediction time with the data owner. Remove unavailable inputs, retrain and evaluate again."
                        ],
                    )
                )
                continue
            if finding.measures.get("exact_sum_pairs") or finding.measures.get(
                "rounded_sum_pairs"
            ):
                items.append(
                    (
                        "Inputs may give away the answer",
                        finding.detail + " This pattern alone cannot prove leakage.",
                        [
                            "Check when both inputs are recorded. Remove any parts of the answer that arrive too late, then retrain and evaluate again."
                        ],
                    )
                )
                continue
            items.append(
                (
                    "Possible data leakage needs review",
                    (
                        "This is a signal to investigate, not proof of leakage. "
                        if audit.schema_version >= 5
                        else "Some inputs may repeat training information or closely match the target. This is a signal to investigate, not proof of leakage. "
                    )
                    + finding.detail,
                    [
                        "Check that each input would be available when a real prediction is made.",
                        "Review repeated records and target-like columns with the dataset owner.",
                    ],
                )
            )
        elif finding.kind in {"fairness", "segment"}:
            measures = finding.measures
            gap, threshold = measures.get("gap"), measures.get("threshold")
            flagged = (
                gap is not None
                and threshold is not None
                and exceeds(
                    abs(gap) if finding.kind == "fairness" else gap,
                    threshold,
                    legacy=audit.schema_version < 13,
                )
            )
            if flagged:
                items.append(
                    (
                        "Prediction rates differ for a group"
                        if audit.schema_version >= 7 and "group_rate" in measures
                        else "Performance differs for a group",
                        f"A group crossed the configured review threshold on {finding.rows} test examples. This alone does not establish bias. "
                        + finding.detail
                        + (
                            "." + gap_summary(measures)
                            if audit.schema_version >= 7 and "other_rows" in measures
                            else ""
                        ),
                        [
                            "Check both sample sizes and which rows count toward this rate."
                            if audit.schema_version >= 7 and "group_rate" in measures
                            else "Inspect the group sample size and recorded error difference.",
                            "Ask the model owner to check representative data before relying on this group's predictions.",
                        ],
                    )
                )
        elif finding.kind == "limitation":
            if audit.schema_version >= 10 and "missing_group_rows" in finding.measures:
                items.append(
                    (
                        "Some group labels are missing",
                        f"{finding.detail} {finding.rows} rows have complete labels. Missing labels may affect the comparison.",
                        [
                            "Check how labels were collected and whether missing rows differ. Do not guess sensitive attributes."
                        ],
                    )
                )
                continue
            if audit.schema_version >= 10 and "minimum" in finding.measures:
                continue
            items.append(
                (
                    "A requested group check could not be completed",
                    f"The report could not make a reliable group comparison. {finding.detail} Available rows: {finding.rows}.",
                    [
                        "Check that the requested group column exists.",
                        "Review group sizes and combine groups only when the grouping has a sound meaning.",
                    ],
                )
            )
    if audit.schema_version >= 10:
        suppressed = sum(
            f.kind == "limitation" and "minimum" in f.measures for f in audit.findings
        )
        if suppressed:
            items.append(
                (
                    "Some group comparisons have too few examples",
                    f"Withheld {suppressed} comparisons because at least one side had fewer than {audit.options.minimum_group} eligible rows. This count includes separate measures for the same group.",
                    [
                        "Collect more representative examples before drawing conclusions about these groups."
                    ],
                )
            )
    recalls = [
        f for f in audit.findings if f.kind == "imbalance" and "recall" in f.measures
    ]
    if len(recalls) > 1 and exceeds(
        max(f.measures["recall"] for f in recalls)
        - min(f.measures["recall"] for f in recalls),
        audit.options.gap,
        legacy=audit.schema_version < 13,
    ):
        items.append(
            (
                "One class was identified less successfully",
                "The difference in class recall exceeds the configured review threshold. Overall accuracy can hide this difference.",
                [
                    "Review class counts and the number of missed examples.",
                    "Discuss class-specific error requirements with the model owner.",
                ],
            )
        )
    for entry in [result.baseline, *result.leaderboard]:
        for note in entry.warnings:
            items.append(
                (
                    "An evaluation result has a limitation",
                    f"{entry.model}: {note}",
                    [
                        "Read the metric definition and test sample size before interpreting this result."
                    ],
                )
            )
    for note in audit.limitations:
        if "Charts incomplete" in note or "Diagnostics incomplete" in note:
            items.append(
                (
                    "Part of this report is missing",
                    note,
                    [
                        "Ask the project owner to check the affected reporting dependency or input."
                    ],
                )
            )
    # Keep repeated findings from producing identical warning blocks.
    unique = []
    for item in items:
        if item not in unique:
            unique.append(item)
    return unique
