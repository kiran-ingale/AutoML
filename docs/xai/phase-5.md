# Phase 5 · Reading the model audit

Start with the question you need answered. The report uses the saved evaluation for scores, the supplied routing record for selection reasons, and the fitted model for predictions. All three views include a review recommendation. The model owner decides whether the error rates are acceptable for the intended use.

## 1. Choose a report

| report_level | What the reader gets |
|---|---|
| summary | A short overview, primary baseline comparison, selection reason, up to two priority notices plus any remaining critical notices, the first output's leading factors and at most one requested example |
| standard | All comparison results and notices, risk findings, sampling and stability, up to ten factors per output, opted-in examples and available charts |
| detailed | The default view, including all factors, technical data, full evaluation scores, raw example contributions when included and source evidence |

The same level applies to audit.html, audit-print.html and audit.md. The printable version uses A4 styling. A short summary may span multiple pages with long feature names or explanations. The complete structured evidence stays in the private bundle.

    from backend.app.pipeline.xai.contracts import Options
    from backend.app.pipeline.xai.runner import run_audit
    from backend.app.pipeline.xai.verification import verify_bundle

    folder = run_audit(
        evaluation_path, prepared, model=predictor,
        profile=profile_dict, route=route_dict,
        options=Options(report_level="standard", individual_examples="include",
                        report_examples=1, local=5),
        plots=True,
    )
    print(verify_bundle(folder))
    print(folder / "audit.html")

Use the existing run's inputs. Keep the trusted reference and saved model arguments from Phase 2 for verified mode. The example above uses exploratory verification. Supply route.path, route.rationale and route.exclusions from the router when available. A caller-supplied reason is attributed to that record. The score comparison alone cannot explain the selection. Profile purpose and class names are optional. Class names must follow evaluation class order.

## 2. Compare the model with the baseline

The baseline is a simple prediction rule. A candidate is another model in the saved evaluation. [decision_support.py](../../backend/app/pipeline/xai/decision_support.py) compares the primary metric using its direction and units.

- For higher-is-better metrics, improvement equals selected score minus comparison score. Accuracy of 94.17% versus 88.89% gives approximately 5.28 percentage points of improvement.
- For lower-is-better metrics, improvement equals comparison score minus selected score. An average absolute error of 7 versus 10 saves 3 target units per prediction.
- A missing value, incompatible units or inconsistent direction prevents that comparison. A tie with the baseline or a better candidate prompts review. The report never reselects the model on the test set.

In the simulated rare-class experiment, 339 of 360 predictions were correct. The rare class had just 26 correct results out of 40. Whether the 14 missed cases are acceptable depends on the consequences of each mistake. Review the class breakdown and the uncertainty ranges before acting.

## 3. Read the recommendation and notices

| Priority | Example | Suggested response |
|---|---|---|
| Critical | The training reference conflicts with supplied evidence | Confirm run identity and source files |
| Warning | A weak group, unstable ranking, suspected leakage or disappointing baseline comparison | Check the affected cases with the model owner |
| Caution | Missing source verification, selection rationale or incomplete diagnostic | Collect the missing evidence |
| Information | Reproduced model and baseline scores | Compare performance with your requirements |

Assessment rules run in this order.

1. **Investigate high-risk findings** when source verification records a mismatch.
2. **Insufficient evidence** when the primary baseline comparison is unavailable, explanations are incomplete or the evaluation scores could not be reproduced.
3. **Requires additional validation** when a warning or caution remains.
4. **Suitable for further experimentation** when the checks above pass. This permits further study only. Domain-specific review and acceptable error limits are still needed.

The full notice list and actions are in report-context.json. These priorities are project review rules. They do not quantify deployment risk, certify fairness or establish leakage.

## 4. Understand an individual prediction

[runner.py](../../backend/app/pipeline/xai/runner.py) saves the predictor's actual class for each retained example. [report_language.py](../../backend/app/pipeline/xai/report_language.py) converts verified raw scores to model probabilities. Binary logistic models use 1 / (1 + exp(−score)) for the second class and its complement for the first. Multiclass probabilities use softmax across all scores for the same row. Regression uses the predicted value in target units.

Each explanation states which output its contributions describe. A binary tree's single explained score refers to the second class even when the predictor returns the first class. A positive contribution raises that score. A model probability needs a separate calibration check before treating it as a reliable frequency.

By default individual_examples="ask" hides examples. Choose "include" or "exclude" explicitly. Set local=0 to omit individual contributions and predicted labels from the saved JSON as well. Explained row IDs and sampling metadata remain in the bundle. Store it privately.

## 5. Check the files

[contracts.py](../../backend/app/pipeline/xai/contracts.py) defines the new options and schema 6. [report_contracts.py](../../backend/app/pipeline/xai/report_contracts.py) stores structured decisions in renderer version 2. [report.py](../../backend/app/pipeline/xai/report.py) builds all views. [verification.py](../../backend/app/pipeline/xai/verification.py) recalculates the guidance and reproduces each report from saved evidence. It cannot independently authenticate caller-provided route details.

Run the [focused tests](../../backend/tests/test_xai_decision_support.py) from the project root in PowerShell.

    $env:DATABASE_URL = 'sqlite+pysqlite:///:memory:'
    .\.venv\Scripts\python.exe -m pytest -q backend/tests/test_xai_decision_support.py
