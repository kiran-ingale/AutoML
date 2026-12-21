"""Evidence-based wording shared by screen, Markdown and print reports."""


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
    yield f"Random seed {audit.seed}. We used {len(audit.training_reference_indices)} training rows only to check for repeats. The starting score comes from the fitted trees."
    yield "Individual examples and dot charts use selected rows without weighting. They may differ from the overall pattern."


def warnings(audit, result):
    """Return title, explanation and actions only for evidence-supported flags."""
    items = []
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
        if finding.kind == "leakage":
            items.append(
                (
                    "Possible data leakage needs review",
                    "Some inputs may repeat training information or closely match the target. This is a signal to investigate, not proof of leakage. "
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
                and (
                    abs(gap) > threshold
                    if finding.kind == "fairness"
                    else gap > threshold
                )
            )
            if flagged:
                items.append(
                    (
                        "Performance differs for a group",
                        f"A group crossed the configured review threshold on {finding.rows} test examples. This alone does not establish bias. "
                        + finding.detail,
                        [
                            "Inspect the group sample size and recorded error difference.",
                            "Ask the model owner to check representative data before relying on this group's predictions.",
                        ],
                    )
                )
        elif finding.kind == "limitation":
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
    recalls = [
        f for f in audit.findings if f.kind == "imbalance" and "recall" in f.measures
    ]
    if (
        len(recalls) > 1
        and max(f.measures["recall"] for f in recalls)
        - min(f.measures["recall"] for f in recalls)
        > audit.options.gap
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
