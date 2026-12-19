# Reliability improvements

The final full test run passed 113 tests. Lint checks passed. This includes 29 new robustness tests for manifest completeness, exact prediction failure states, trusted source mismatches, categorical-schema fingerprints, resource budgets, unfamiliar CSV inputs, integration and mocked MATLAB readiness.

## What changed

verification.py now requires the three core report files in the manifest, checks exact coverage of saved files and checks that HTML and Markdown images are listed and present.

runner.py preserves unsupported and unavailable prediction states, rejects inputs over configurable budgets and records provenance. contracts.py declares the new options and source reference contracts. provenance.py fingerprints raw data partitions and model artifacts.

report.py displays descriptive class names when supplied, source verification status and a bounded number of local examples. Full requested examples remain in JSON. visualizations.py separates overlapping segment and fairness bars and displays group support.

integration.py provides an offline CSV entry point using the persisted target and split configuration. matlab_readiness.py prepares package and optional Engine checks for the licensed laptop. No MATLAB explanation adapter or real license success is claimed.

See integration.md, supported-inputs.md and matlab-readiness.md for execution and ownership details.

## Honest limits

Matching supplied training fingerprints establishes that supplied source data and disk artifacts match those references. The fitted in-memory predictor remains unverified. Its loader belongs to the training/integration owner.

Input-size and contribution budgets are conservative preflight limits, not operating-system memory or execution-time limits.

Unfamiliar CSV tests include Unicode names, numerical missing values, categorical data, missing target rows, constant columns, high-cardinality data, unseen categories and imbalanced string labels. They do not establish universal dataset support.

Two real reports were regenerated with the updated runner and checked against their evaluation artifacts. The corrected group-performance PNG was visually inspected. Full HTML browser-layout review remains blocked by the local file URL policy. Existing nine-experiment results remain earlier evidence, not freshly rerun nine-experiment outputs.

## Git state

These fixes are working-tree changes beyond the user's previously staged snapshot. The implementation task did not create a commit, push or change main. Review both staged and unstaged diffs before making a checkpoint.
