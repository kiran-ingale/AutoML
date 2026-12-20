# Reports for mixed audiences

Each new bundle contains audit.html for screen reading, audit-print.html for printing and audit.md for Markdown readers. Both HTML files share the same facts, warnings, actions and example preference. The screen report links to the printable report, which opens technical details. Use the browser Print command to print or save as PDF. An automatic PDF file is not generated.

The first section explains the target, test performance, available comparison model, supplied model-selection rationale and preparation steps. It does not invent dataset meaning or routing reasons. profile may supply a purpose string and a class_names list aligned with the evaluation class_labels. Missing descriptions are stated explicitly. No automatic decision about suitability is made.

Technical metrics and provenance remain accessible in the screen report under Technical details and source evidence. They are expanded in the printable report. Static content requires no JavaScript.

## Warning presentation

Red warning titles begin with Warning. Plain text underneath explains the finding and lists Suggested actions. Text labels preserve meaning in monochrome printing. Source verification gaps, incomplete explanations, supported leakage signals, flagged group differences, insufficient group information, class-recall gaps and missing chart/diagnostic outputs receive suitable actions.

Group differences are flagged using the recorded gap and threshold. Normal group findings are not presented as red warnings. Warning text distinguishes signals from proof of bias, leakage or causation. Actions are suggestions. They never change data, retrain models or approve a use automatically.

## User preference for individual examples

The report option individual_examples accepts ask, include or exclude.

    Options(individual_examples="ask")

This is the default. Human-readable reports ask for a preference and omit individual rows and waterfall charts until the caller regenerates with a choice.

    Options(individual_examples="include", report_examples=3)

This shows up to three saved examples per output and up to three corresponding waterfall charts. Plain English names the factors pushing the explained class score or regression value upward or downward. Classification scores are clearly distinguished from probabilities.

    Options(individual_examples="exclude")

This omits row-specific explanations and waterfall charts from HTML, Markdown and printable outputs. Global charts and aggregate diagnostics remain.

These settings control human-readable presentation, not all data persistence. explanation.json retains the local contributions requested with local. Use Options(local=0, individual_examples="exclude") if those contributions must not be stored. Provenance can still contain analyzed row indices. Follow the same access controls as the original data.

The application owner should ask the user for this preference before generating the report and pass the result through Options. No upload form or backend endpoint was added. Reports cannot modify themselves to include examples that were omitted; regeneration is needed.

## Verification and limits

Manifest hashes include the printable file. verify_bundle checks its values, identity and image references when it is present, while preserving compatibility with older bundles without a printable file. Tests cover all preference modes, escaping, red warning styles, suggested actions and matching recorded metrics.

Printable CSS and image references are tested. Actual browser print preview and physical printing require checking in the supported user browser. Earlier browser automation could not open local file URLs. These checks must not be described as completed.
