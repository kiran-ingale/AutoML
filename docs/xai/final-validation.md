# Phase 9F — Release checks for the offline XAI workflow

On Windows with Python 3.12.13, the full backend suite passed 507 tests in 175.81 seconds. Two XGBoost deprecation warnings came from a test of the unsupported linear booster. The pytest-asyncio plugin also warned about the default event loop configuration. The shared project configuration was left unchanged.

## What was checked

- [Release tests](../../backend/tests/test_xai_release.py) cover resource limits, diagnostics, privacy preferences, export and verification. The Phase 6 test now uses a unique simulated error message so the ordinary word “private” can appear in report guidance.
- Verified 80 saved bundles. The set included 60 Phase 8B bundles, four from 9A, one from 9B, twelve from 9C and three new reports. All reproduced. Of these, 76 also matched supplied references. Four exploratory adapters had no independent reference. Matching saved evidence cannot prove how the original training occurred.
- Rebuilt the Phase 8C comparison from 59 saved inputs. The 18 rows and 32 columns matched the stored comparison. This checks reproducibility from saved research outputs without refitting every model.
- Ran [three size checks](phase-9d.md). Audits preserved their evaluation files. See [the research summary](research-summary.md) for interpretation.
- Generated fresh reports with XGBoost on public Concrete data, 824 training rows and 206 test rows. The model had a root mean squared error of about 6.76 MPa compared with 16.05 MPa for the training-mean baseline. Lower is better. The explanation sample contained 128 rows. The model was fixed in advance and no protected groups were supplied.
- Reviewed headless Chrome screenshots and A4 PDF previews. The summary, standard, detailed and aggregate examples occupied 1, 4, 10 and 1 pages respectively. The standard screenshot used a 540-pixel window. Page counts depend on content and printer settings. Physical printing, real mobile devices and other browsers were not tested.
- Ruff lint and changed-file formatting checks passed. The environment dependency check found 113 compatible packages.

## Repeat locally

Run from the project root with the existing test configuration and installed XAI dependencies.

    .venv/Scripts/python.exe -m pytest backend/tests -q --tb=short
    .venv/Scripts/ruff.exe check --target-version py310 backend/app/pipeline/xai (Get-ChildItem backend/tests/test_xai*.py).FullName
    uv pip check --python .venv/Scripts/python.exe --no-cache

For an independent run use the [handover](team-handover.md). Generate each report level, verify the evidence and inspect the charts and page breaks. Use the [sharing checklist](phase-9e.md) before releasing a copy. The datasets, fitted models, local benchmark logs and browser outputs are intentionally outside Git.

## Scope

The offline workflow supports the [documented configurations](supported-inputs.md). Multi-child classification bags, weighted classifiers and stacked feature learners remain unsupported. No licensed MATLAB run or TFM explanation is claimed. API delivery, database storage and frontend integration belong to the calling team.
