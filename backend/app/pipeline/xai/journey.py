"""Report only evidence available in the saved run, in pipeline order."""


def count(summary, key):
    value = summary.get(key)
    return value if type(value) is int and value >= 0 else "unknown"


def journey(a, r, context):
    s = context.summary or {}
    route = context.route or {}
    split = r.split
    yield (
        "Question",
        f"Predict '{r.target_column}' as "
        + ("a category." if r.task_type == "classification" else "a number.")
        + f" The preparation record lists {count(s, 'original_rows')} original rows and {count(s, 'input_feature_count')} input columns.",
    )
    removed = count(s, "rows_without_target")
    constants = s.get("dropped_constant_columns")
    yield (
        "Data checks",
        f"Rows without an answer: {removed}. Constant columns dropped: {len(constants) if isinstance(constants, list) else 'unknown'}. Rows without answers cannot teach the model the correct result. A constant column cannot distinguish cases. These checks alone cannot rule out duplicate rows.",
    )
    if (
        type(removed) is int
        and type(count(s, "original_rows")) is int
        and s["original_rows"] - removed != split.training_rows + split.test_rows
    ):
        yield (
            "Check the counts",
            "The recorded split does not account for all rows after missing answers are excluded. Check the preparation record before relying on the totals.",
        )
    method = (
        "A stratified split tries to preserve class proportions."
        if split.method == "stratified"
        else "A random split assigns rows by chance."
    )
    yield (
        "Separate the test",
        f"{method} {split.training_rows} rows for training and {split.test_rows} for the final test. Keep test results out of model tuning.",
    )
    yield (
        "Prepare inputs",
        f"Prepared columns: {count(s, 'output_feature_count')}. Encoding categories can create extra columns. The prepared count may differ from the inputs actually used by a model.",
    )
    reason = next(
        (
            v
            for v in (route.get("rationale"), route.get("reason"))
            if isinstance(v, str) and v.strip()
        ),
        None,
    )
    yield (
        "Choose a route",
        "Supplied reason — " + reason
        if reason
        else "Routing reason unavailable. Scores alone cannot explain the choice.",
    )
    yield (
        "Fit and select",
        f"The evaluation identifies {r.selected_model} as selected. It lists {len(r.leaderboard)} evaluated model(s). Unrecorded attempts and training failures cannot be counted here.",
    )
    metric = next(row for row in r.leaderboard if row.selected).metrics[
        r.primary_metric
    ]
    value = metric.value if metric.value is not None else "unavailable"
    yield (
        "Test predictions",
        f"{r.primary_metric} on the final test: {value} ({metric.unit}, {metric.direction} is better). This measures results on these rows. Future cases may differ.",
    )
    yield (
        "Explain predictions",
        (
            f"The explanation covers {len(a.explained_indices)} rows. Contributions describe model behaviour and cannot establish cause."
            if a.status == "completed"
            else f"Explanation {a.status}. The saved evaluation remains available. {a.reason or ''}"
        ),
    )
    yield (
        "Check risks",
        f"Recorded diagnostic findings: {len(a.findings)}. Review warnings and missing checks before use. An absent warning does not guarantee safety.",
    )
