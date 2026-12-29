"""Reader-specific guidance based only on evaluation fields and optional labels."""

GLOSSARY = {
    "accuracy": "Share of test cases predicted correctly. A common class can hide missed rare cases.",
    "precision": "Of the cases predicted to belong to a class, how many really did?",
    "recall": "Of the cases actually in a class, how many did the model find?",
    "f1": "Combines precision and recall. A low value for either pulls the score down.",
    "roc_auc": "Measures how well scores rank cases across cutoffs. It cannot tell you how many decisions were correct at one cutoff.",
    "log_loss": "Measures probability errors. Confident wrong answers receive a larger penalty.",
    "mean_absolute_error": "Average size of a mistake across all test rows, including correct predictions, in the target's units.",
    "root_mean_squared_error": "A measure of prediction error in the target's units that gives extra weight to large mistakes.",
    "r2": "Compares squared errors with predicting the test mean. A negative score means worse than that reference.",
}


FORMULAS = {
    "accuracy": "Correct predictions divided by all test predictions.",
    "precision": "True positives divided by predicted positives.",
    "recall": "True positives divided by actual positives.",
    "f1": "Twice the true positives divided by twice the true positives plus false positives plus false negatives. For macro F1, average the class scores.",
    "roc_auc": "For a binary comparison, the share of positive and negative pairs ranked correctly, counting ties as half.",
    "log_loss": "Mean negative natural logarithm of the probability assigned to the true class, with numerical clipping.",
    "mean_absolute_error": "Mean of the absolute differences between predictions and actual values.",
    "root_mean_squared_error": "Square each prediction error, average the squares, then take the square root.",
    "r2": "One minus the sum of squared errors divided by the sum of squared deviations from the test mean, for nonconstant targets.",
}


def guide(a, r, profile, brief):
    audience = a.options.audience
    scores = next(e for e in r.leaderboard if e.selected).metrics
    key = r.primary_metric
    metric = scores[key]
    if audience == "beginner":
        yield "Start with the test score. " + GLOSSARY.get(
            key, "Check the definition of this score."
        )
        if key == "accuracy" and metric.value is not None and 0 <= metric.value <= 1:
            yield f"That works out to about {metric.value * 100:.2f} correct predictions per 100 test cases. Your next case could still be wrong."
    elif audience == "business":
        yield "Before using the result, set an acceptable error limit and name who will review exceptions."
        yield (
            "Compare the cost of missing a real case with the cost of a false alarm."
            if r.task_type == "classification"
            else "Decide how large a prediction error you can afford in the original units. Check individual large errors separately."
        )
    else:
        yield f"Evaluation on {r.split.partition} using {r.split.method} splitting with seed {r.split.random_state}. Primary metric {key} ({metric.unit}, {metric.direction} is better)."
        if a.status == "completed":
            yield f"Check additivity on the {a.scale} scale. Baseline plus signed contributions reconstructs each explained output. Global rankings use magnitudes and lose direction."
    if metric.value is None:
        yield "The main score is unavailable. Do not treat it as zero."
    if brief:
        return
    if audience != "beginner":
        yield f"{key} — {GLOSSARY.get(key, 'Definition unavailable.')}"
    for name in scores:
        if name != key and name in GLOSSARY:
            yield f"{name} — {GLOSSARY[name]}"
    if r.averaging == "macro":
        yield "Macro averages give each class equal weight, even if it is rare."
    elif r.averaging == "binary" and r.positive_class is not None:
        yield f"Precision, recall and F1 refer to class {r.positive_class} when reported."
    yield "The comparison model is a simple reference for judging performance. The explanation baseline is the starting value for one model's calculation."
    definitions = (profile or {}).get("feature_descriptions")
    if isinstance(definitions, dict) and a.outputs:
        for name in a.outputs[0].importance:
            label = definitions.get(name)
            if isinstance(label, str) and label.strip():
                yield f"Supplied definition of {name} — {label.strip()}"
