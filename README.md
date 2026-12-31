# Adaptive AutoML: An Intelligent Router for TFM and GBDT Routing

Adaptive AutoML: An Intelligent Router for TFM and GBDT Routing is a platform for tabular machine learning that routes tasks between traditional gradient-boosted decision tree (GBDT) pipelines and tabular foundation models (TFMs), based on dataset characteristics and task requirements.

## Overview

This project is structured to provide:

- A FastAPI backend for API-driven ML workflows
- A frontend interface for dataset upload and experiment management
- A PostgreSQL-backed data layer for metadata and persistence
- AutoML model training with frameworks such as AutoGluon, XGBoost, LightGBM, CatBoost, and FLAML
- Explainability through SHAP for GBDT and MATLAB-based explainability for tabular foundation models
- Optional LLM-assisted workflows for analytics and recommendations

## Project Goals

- Simplify AutoML workflow setup for tabular and knowledge-base datasets
- Support experimentation and reproducibility
- Enable model benchmarking and comparison
- Expose APIs for integration with external systems and frontends
- Provide a clean and modular extension point for future ML features

## Tech Stack

### Backend
- Python 3.10+
- FastAPI
- Pydantic
- SQLAlchemy / SQLModel
- Alembic
- PostgreSQL
- Uvicorn

### Data and ML
- pandas
- NumPy
- scikit-learn
- SciPy
- AutoGluon
- FLAML
- XGBoost
- LightGBM
- CatBoost
- TabPFN / TabICLv2-related tooling (where applicable)
- SHAP (GBDT explainability)
- MATLAB-based explainability (TFM explainability)

### Frontend
- React
- Vite
- TypeScript

### Dev and Testing
- pytest
- pytest-asyncio
- httpx
- ruff
- black
- mypy

## Current Repository Structure

```text
.
├── backend/
│   ├── app/
│   │   ├── api/
│   │   ├── core/
│   │   ├── models/
│   │   ├── pipeline/
│   │   ├── schemas/
│   │   └── services/
│   ├── alembic/
│   └── tests/
├── modules/
├── research/                 # Papers, benchmarks, experiments, and figures
├── .env.example
├── alembic.ini
├── requirements.txt
├── README.md
├── architecture.md
├── phases.md
├── prd.md
└── rules.md
```

The frontend is planned but has not been scaffolded yet.

## Environment Setup

### Prerequisites

- Python 3.10+
- PostgreSQL 15+
- Git
- Node.js and npm when starting frontend work
- Docker and Docker Compose for containerized development/deployment

### Python dependencies

Install the required Python packages:

```bash
.\myenv\Scripts\python.exe -m pip install -r requirements.txt
```

### Configuration

Create a local `.env` file based on `.env.example`. Configure:

- `DATABASE_URL`
- `STORAGE_DIR` (defaults to `storage`)
- `MAX_UPLOAD_BYTES` (defaults to 50 MiB)

Keep `.env` and its secrets out of version control.

### TFM readiness configuration

Start the backend from the project root. FastAPI loads the TFM settings below
from the local `.env` at startup. Existing process variables take precedence.
Restart the backend after editing the file. Leave a flag unset or false to
disable that engine.

- **TabPFN** requires a Prior Labs API key in `TABPFN_TOKEN`. Set
  `TABPFN_LICENSE_ACCEPTED=true` only after accepting the matching checkpoint
  license in the [Prior Labs account](https://ux.priorlabs.ai/account/licenses)
  for that key. The installed TabPFN 8.3 SDK defaults to
  [v3 weights](https://huggingface.co/Prior-Labs/tabpfn_3). Check Hugging Face
  access too if the download is gated. The router checks only key presence.
- **TabICL** requires `TABICL_READY=true` after reviewing the
  [pinned weights](https://huggingface.co/jingang/TabICL/tree/4dcd344ece2c00be9e831fdd35bed57b5ad83e19).
  The backend checks the Git LFS SHA-256 for both classifier and regressor
  files before use.
- Optional local cache paths are `HF_HUB_CACHE=storage/hf_cache` and
  `TABPFN_MODEL_CACHE_DIR=storage/tabpfn_cache`. Both are ignored by Git.
  Keep API keys in the local secret store or ignored `.env` only.

### Test routing with real checkpoints

Route preview reads readiness flags without loading weights. To verify actual
model access, run this opt-in test separately from the regular backend suite.
It can download missing weights on first use.

```powershell
.\myenv\Scripts\python.exe -m pytest backend/tests/smoke_tfm.py -q -s
```

Use `-k tabicl` or `-k tabpfn` to test one engine, or `-k both` to exercise
selection with both eligible and a single TabPFN fit. With populated caches,
set `$env:HF_HUB_OFFLINE="1"` before starting pytest to check local reuse.
The test uses an in-memory SQLite database and temporary run storage. For each
engine it uploads a 400-row synthetic classification and regression dataset,
checks the speed fallback to AutoGluon with no benchmark evidence, then uses
accuracy priority to route automatically and train on CPU. It checks the
model file, leaderboard and final evaluation on 80 held-out rows. No model,
checkpoint or capability detector is mocked.

Each single-engine case temporarily disables the other TFM. No smoke test
enables a readiness flag or supplies synthetic performance evidence.

To check the full API-to-worker flow, run the following opt-in tests serially.
Each case closes the API client and database connections after queueing,
then lets a worker load the stored job, fit one engine and save its outputs.
The six cases cover AutoGluon, TabPFN and TabICL on synthetic classification
and regression data using a temporary file-backed database.

```powershell
.\myenv\Scripts\python.exe -m pytest backend/tests/smoke_engine.py -q -s
```

### Run the backend

Apply database migrations, then start FastAPI from the project root:

```powershell
.\myenv\Scripts\python.exe -m alembic upgrade head
.\myenv\Scripts\python.exe -m uvicorn backend.app.main:app --reload
```

Open `http://127.0.0.1:8000/docs` to try the API. `POST /runs` accepts a `.csv` file and a task `description`, then returns the run ID and dataset profile. `/health` checks that the API is responding; `/ready` also checks PostgreSQL connectivity.

### Train an AutoML model

Start training for an uploaded run with `POST /runs/{run_id}/train`:

```json
{
  "target_column": "target",
  "task_type": "classification",
  "time_limit_seconds": 60,
  "test_size": 0.2,
  "random_state": 42,
  "priority": "speed",
  "hardware_constraint": "auto"
}
```

The API returns `202 Accepted` with the saved route and `training_attempt_id`. Uploading or previewing a route does not start training. On `/train`, the API saves the chosen engine and the job together. The runner preprocesses the data, calls that engine's fit once, evaluates on the held-out test rows and saves the model, leaderboard and evaluation. AutoGluon can search multiple candidates internally. Its `time_limit_seconds` controls that search. TFMs have no equivalent hard timeout. An engine failure keeps the original decision and never starts another engine.

### Run and monitor training jobs

Apply the database migrations before starting the API or worker. The default `TRAINING_RUNNER=local` uses a FastAPI background task. The API also checks the SQL queue every 30 seconds for jobs left unclaimed for at least 30 seconds, including after a restart.

For a separate serial worker, set `TRAINING_RUNNER=worker` in the API environment and restart the API. Start the worker from the project root in another terminal with the same database, storage directory, model access and hardware capabilities.

```powershell
.\myenv\Scripts\python.exe -m backend.app.worker
```

The worker polls every two seconds when idle. Use `--once` to check for one job or `--drain` to exit when the queue empties. A database claim prevents duplicate deliveries from fitting an attempt twice. Running jobs refresh their heartbeat every 15 seconds. After five minutes without a heartbeat the next recovery check marks the attempt failed, or cancelled if cancellation was pending. Retrying requires a new request.

| Endpoint under `/runs/{run_id}` | Purpose |
|---|---|
| `GET` | Current status, route, preprocessing, leaderboard and failure details |
| `GET /experiments` | All attempts with settings, decisions, timestamps and ordered stage events |
| `GET /events?after=0&limit=100` | Progress events after a given event ID. Use the last returned ID for the next page. The maximum page size is 500. |
| `POST /cancel?attempt_id={training_attempt_id}` | Cancel the current attempt. The optional ID protects a newer retry from a late request. |
| `GET /artifacts` | Saved model, leaderboard and evaluation references |
| `GET /evaluation` | Final test results or the latest evaluation state |

For live progress, send `Accept: text/event-stream` to `GET /events`. The stream replays saved events, follows new ones and closes after the final event. Reconnect with `Last-Event-ID` to resume. Browser clients should close their EventSource on a terminal event.

Queued attempts cancel immediately. During execution the status becomes `cancelling` until the next stage boundary. An active engine call can finish before cancellation takes effect. The runner discards cancelled results. Call `POST /train` again after `failed` or `cancelled` to start a new attempt with a separate output directory and retained history. Duplicate starts and attempts to retrain a successful run return HTTP 409.

### Preview and understand family routing

Send the same training request to `POST /runs/{run_id}/route` to preview the decision without changing the run or starting training. For automatic routing, omit `path_override`. Training rechecks readiness and measurements when the job is queued. The persisted route records the policy version, eligibility, exclusions, the selected engine and any matched measurement.

The router first checks package and checkpoint readiness, hardware, usable training rows, input feature count and target classes. It excludes missing targets before counting training rows. `hardware_constraint` accepts `auto` or `cpu_only`. Both TFMs are limited to 1,000 training rows on CPU. A `path_override` of `gbdt` or `tfm` takes precedence. Forcing TFM with no eligible engine returns HTTP 422.

**Stage 1** chooses the family. AutoGluon is the fallback whenever no TFM is eligible.

| Priority | With matching measurements | Default with an eligible TFM |
|---|---|---|
| `accuracy` | Choose the better family on the requested metric | Choose TFM for up to 10,000 training rows, 100 input features and 160 classes. Otherwise use AutoGluon. The class limit applies only to classification. |
| `speed` | Choose the lower measured end-to-end p95 latency | Use AutoGluon until matching measurements are available. |
| `explainability` | Ignore performance measurements | Use AutoGluon while TFM explanation readiness is unverified. |

These automatic accuracy thresholds are project heuristics. They do not establish a performance advantage. Hard eligibility checks also apply to measured and explicitly requested routes.

If the route chooses TFM, it dispatches the eligible engine from a matching family measurement or uses the only eligible engine. With both eligible and no matching measurement, it uses TabPFN through 1,000 training rows and TabICL above that. The preview records the engine and `tfm_engine_basis`. Training fits the selected engine once on all training rows and evaluates it on the untouched test set.

The default policy version is `joint_portfolio_v2`. Older completed runs retain their saved routing details.

#### Optional Stage 1 hybrid

Set the server environment variable `STAGE1_HYBRID_PATH` to a trusted
JSON model file before starting the backend to try the hybrid. Leave
it unset to use the default router. Clients cannot supply a model or
change its thresholds. For the local study the file is
`storage/router_stage1_hybrid/selector.json`.

The hybrid chooses a family only when the automatic accuracy rule
would decide. Readiness checks, hardware limits, overrides, speed,
explainability and validated comparisons retain precedence. Ambiguous
evidence keeps the rules. A configured joint portfolio takes precedence.
The current model covers CPU, an 80/20 split, 60 seconds of AutoGluon
search, and accuracy or RMSE. It requires that the existing TFM policy
would run TabPFN. If a configured Stage 2 selector could change that
engine, the hybrid defers. Stage 2 runs only for a TFM route.

The model uses 14 training-only summaries. Separate ridge regressions
estimate AutoGluon's advantage for classification and regression tasks.
Positive values favor AutoGluon. Each side of the estimate is adjusted
by the corresponding 80th percentile of offline prediction errors on
held-out sources. These are empirical error allowances with no coverage
guarantee. AutoGluon needs a lower bound above one accuracy point or
`log(1.02)` on the log RMSE ratio scale. TFM needs an upper bound below
the opposite threshold. Otherwise the existing accuracy rule decides.
Incompatible packages, missing or invalid files and unsupported training
profiles also retain the rule.

In `POST /runs/{run_id}/route` and the persisted training route,
`hybrid` shows the original rule path, model ID, estimate, units, bounds,
margin, recommendation and rationale when evaluated. A null recommendation
means the rule was retained. The policy version is `stage1_hybrid_cpu_v1`
for these decisions. A null `hybrid` means the stage was bypassed.
Routing does no trial fits. Training calls one selected adapter.

Rebuild the model offline from the repository root with
`python -m backend.app.pipeline.stage1_hybrid_training storage/router_stage1_hybrid/corpus.json storage/router_stage1_hybrid/selector.json`.
Use the project virtual environment and configured storage directories.
The corpus has `hardware`, `tfm_engine`, `search_seconds`, `test_size`,
`feature_names`, `package_versions` and `observations`. Each observation
supplies a stable `source`, `task`, the ordered `features` from
`portfolio_features` and `benefit` from a matched validation split.
Use AutoGluon accuracy minus TabPFN accuracy in fractions, or the
natural log of TabPFN RMSE divided by AutoGluon RMSE. Provide at least
ten independent sources per task. Repeated measurements share the same
source ID and total weight. Hold out entire sources during calibration.
Benchmark data and model files are local, under ignored storage.

#### Optional joint portfolio

An optional `PORTFOLIO_ROUTER_PATH` can point to a `joint_cpu_v2` JSON
artifact that predicts regret for AutoGluon, TabPFN and TabICL together.
Existing `joint_cpu_v1` artifacts remain readable with their 1% switch margin.
Build it offline using
`python -m backend.app.pipeline.portfolio_training corpus.json model.json validation.json`.
The corpus contains one record per independent development dataset,
with training-only `portfolio_features` and matched three-engine losses.
The training tool uses nested leave-dataset-out checks. Classification
compares the size fallback with a simple mean-regret prior; regression
also compares neighbor and shallow forest policies. A task model must improve
mean regret and avoid a worse upper-tail regret before it can replace
the size fallback. The exported validation file records those checks.

The runtime picks the eligible engine with the lowest predicted regret
subject to the artifact's task-specific switch margin. V2 classification
uses no additional margin after the grouped acceptance check; regression
retains 1%. Exact predicted ties keep the size choice.
Its family determines Stage 1 and its TFM choice determines Stage 2.
Explicit family overrides still apply, and a prior family measurement
that names an engine retains precedence. A forced TFM route compares
only eligible TFMs. The portfolio covers CPU accuracy routing with the
matching task metric, test fraction, package versions and AutoGluon
budget. Missing, incompatible, distant, or fallback task artifacts use
the existing rules. The route records the model ID, expected regrets,
and development groups. Preview reads portable JSON and computes
statistics, and the queued worker trains the selected engine once.

The December 2026 local validation did not qualify either portfolio
replacement for deployment. In particular, the classification prior's
development improvement failed its blinded external test because a large
loss on Steel outweighed two gains. The optional path remains unset;
the existing fallback is still the deployed policy. Development acceptance
alone is not evidence of reliable winner selection on new datasets.

`TFM_UNCERTAINTY_PATH` optionally enables the dedicated Stage 2 selector
(`cpu_tfm_uncertainty_v1`). It is consulted for CPU accuracy/RMSE only after
Stage 1 chooses TFM, both TFMs are eligible, and no higher-priority family
or portfolio evidence already binds an engine. It reads portable JSON and
computes training-only statistics; it never fits a candidate or proxy.

Build the artifact offline with
`python -m backend.app.pipeline.stage2_uncertainty_training corpus.json selector.json validation.json`.
Each corpus row identifies its dataset group, task, split seed, 14 base
`portfolio_features`, and paired TabPFN/TabICL scores. Repeated splits stay
in one group with equal total group weight. Training requires at least
14 independent groups per task; deployment approval also requires at least
four groups with repeated outcomes per task.

The selector uses grouped bootstrap ridge/prior predictions, local
repeated-split variation, and excluded-dataset calibration. Nested grouped
validation selects the switch margin and calibration quantile by mean
regret plus an upper-tail penalty. These ranges are empirical uncertainty
estimates, not guaranteed coverage. Binary, multiclass and regression
calibration remain separate. Weak coverage or an uncertain result retains
the size choice. A configured uncertainty selector's abstention does not
invoke an older learned selector. Package versions, the estimator factory,
TabICL checkpoint hashes and test fraction must match the artifact.

Development approval is not a deployment claim. Validate a frozen artifact
on independent real groups against size and both constant-engine baselines
before configuring it. The worker persists and fits one chosen engine;
offline repeated comparisons never enter the production training flow.

Set `TFM_EVIDENCE_PATH` to a server-managed JSON array of validated TabPFN v3
versus TabICL v2 comparisons. This is optional and applies to accuracy routes
when both engines are eligible and the family comparison did not already name
an engine. The comparison schema is `TFMComparison`. Use one record per
independent dataset group, with its training-only `TFMProfile`, hardware,
metric, paired scores, and tie tolerance. The matcher checks class count,
within-factor-two row and feature counts, and similarity in data types,
missingness, and class balance.

Records can include `signals`, the `FamilySignals` computed from the same
training partition. When approved signal records exist for the requested
metric, hardware, and class count, only matching signal records can vote.
After the shape check, tolerate differences of 0.10 in numeric nonlinear
gain, 0.20 in numeric linear signal, and 0.15 in categorical signal.
These scores measure how inputs relate to the target on opposite halves
of training data. Shape-only evidence files still work. A sparse signal
match uses the size fallback.

Stage 2 needs at least three comparable, distinct datasets. With signal
evidence, each result votes for the engine that beat its tie tolerance.
Its weight is `exp(-2 × squared normalized signal distance)`, using the
three matching tolerances above to normalize each difference. Near-ties
add weight without voting for either engine. The router switches from the
size rule only if the winning engine's weighted support exceeds the other
engine's by at least 35% of the total weight. Shape-only evidence still
requires agreement. Invalid, ambiguous, insufficient, or inconclusive
evidence keeps the size rule. When the offline lookup
runs, `stage_2` records its outcome, reason, and matched dataset IDs. A
family-evidence decision retains its measured engine. Preview and queueing
use the same training split and perform no model fits. The queued run fits
only the selected engine.

An optional learned selector can be built offline from reviewed, paired
`TFMComparison` records with training signals. Use one record per dataset
group. Run `python -m backend.app.pipeline.tfm_selector_training comparisons.json selector.json`.
Set `TFM_SELECTOR_PATH` to the resulting JSON to enable it for CPU accuracy
routes using RMSE and up to 20 features. Stage 1 evidence keeps precedence
when it names an engine.

The selector estimates the relative RMSE improvement from switching to
TabICL. It needs at least two nearby development groups and at least 1%
predicted gain after an allowance measured by leaving out each development
group in turn. This allowance is an empirical guard, not a confidence
guarantee. Invalid artifacts, inadequate coverage, or weaker predictions
use the size rule for the experiment. Other device and metric scenarios
keep the regular offline matching behavior. Production reads coefficients
from JSON and fits only the queued TFM.

For the target-aware revision, add `target_shape` to each offline record
using the comparison's training targets and build with `--target-shape`.
The two extra inputs measure the upper-tail share of the central target
range and the fraction of rows with the most common target value. The
four-coefficient v1 artifacts remain supported. Inference computes these
two statistics only for a v2 artifact and never trains the selector.

### Optional family measurements

Set `ROUTER_EVIDENCE_PATH` to a trusted, server-managed JSON file containing an array of paired measurements. The file is optional. Only the deployment operator can supply measurements. Use an evidence ID that identifies the reviewed benchmark and environment. The operator attests to validation on comparable data and hardware. The backend checks the record's structure and applicability.

For accuracy, the file can also include profiled comparisons. Each uses the
same fields below, plus `profile_version: "training_signals_v1"`,
`dataset_group` (one stable ID across repeat splits and variants), and a
`signals` object. Use the profile computed by the application's
`family_signals` function on that comparison's training split. Preserve
separate dataset groups for offline development and final evaluation.

If there is no matching ordinary comparison, profiled records can decide the
family. A record must compare the TFM engine the standard size and readiness
rules would dispatch. The four signals and their maximum allowed differences
are `numeric_nonlinear_gain` (0.10), `numeric_linear_signal` (0.20),
`categorical_signal` (0.15), and `categorical_fraction` (0.15).
At least three independent groups must match, and at least two must show a
meaningful advantage for the same family. A result is decisive at a 0.01
margin on higher-is-better metrics or a 1% margin relative to the larger error
on lower-is-better metrics. Below-margin results are neutral. Repeat splits
count once per group. Any decisive result favoring the other family triggers
the existing accuracy fallback, including disagreements within a group.
An overlap between ordinary comparisons retains the existing ambiguity fallback.

Preview and queueing compute these statistics on the same seeded training
partition used by the selected engine. Computing the statistics launches no
candidate fits. The route records its training signals and supporting evidence
groups when applicable. The job dispatches just one family.

| Field | Meaning |
|---|---|
| `evidence_id`, `validated` | Reference ID and boolean approval flag. Only true records qualify. |
| `objective` | `predictive_quality` for accuracy priority or `end_to_end_latency` for speed priority |
| `task_type`, `class_count` | Exact task and number of classes. Use null for regression. |
| `metric`, `time_limit_seconds`, `test_size` | Exact training metric, AutoGluon search budget and holdout fraction. Defaults are accuracy for classification, RMSE (`root_mean_squared_error`) for regression, 60 seconds and 0.2. |
| `hardware`, `tfm_engine` | Effective TFM device (`cpu` or `cuda`) and eligible comparator (`tabpfn` or `tabicl`). AutoGluon runs on CPU. |
| `training_rows_min`, `training_rows_max`, `feature_count_min`, `feature_count_max` | Inclusive bounds on training rows and input features |
| `gbdt_value`, `tfm_value` | Paired raw metric values or positive end-to-end p95 seconds. Use positive error magnitudes for RMSE, MAE and log loss. |

Exactly one validated record must match. Ties favor AutoGluon. Unreadable files, invalid records or ambiguous matches cause a warning and a return to the documented default. The router never reads the current run's final-test scores. Replacing the file affects future decisions only.

### Inspect final evaluation results

Use `GET /runs/{run_id}/evaluation` after starting training. The response describes the current attempt. An unknown run returns HTTP 404.

| Status | Meaning |
|---|---|
| `pending` | An attempt is queued, running or waiting for cancellation. |
| `cancelled` | The attempt stopped without publishing evaluation results. |
| `completed` | Read `evaluation.result` for the leaderboard, baseline, evaluation split, and selected model. |
| `failed` | The attempt failed. See `detail` and the run's `error_stage`. |
| `unavailable` | Training has not started, the run predates evaluation, or its artifact is missing or invalid. |

For new runs, `test_size` reserves an outer test set (default 20%). AutoGluon tunes and selects within the remaining data. The selected model is fixed before any final scores are computed. The preprocessing field `validation_rows` counts the outer holdout for compatibility. Check `holdout_role` to distinguish new final tests from historical validation runs.

- `evaluation.result.split` records the split method, seed, fraction, counts and a SHA-256 fingerprint of the ordered training and test row indices in this run's CSV.
- `leaderboard` ranks models on the same final test rows by `primary_metric`. Equal scores share rank. A missing primary score has a null rank. The selected model is flagged independently of test rank.
- Each metric includes a value, direction, and unit. Errors and log loss are positive magnitudes or zero. The existing run leaderboard and CSV retain higher-is-better signed `score_test` values. AutoGluon `score_val` comes from internal validation.
- Classification reports accuracy, precision, recall, F1, ROC AUC and log loss. Binary metrics use the second sorted training class as positive. Multiclass precision, recall and F1 use macro averages, with undefined per-class values counted as zero and flagged. Multiclass AUC is macro one-vs-rest. The classification baseline predicts the most frequent training class and uses training frequencies for probabilities.
- Regression reports RMSE, MAE and R-squared against a training-mean baseline. Undefined metrics and unavailable probability scores return null with a warning.
- Each completed attempt stores `evaluation.json` alongside its model and leaderboard. Older runs retain their original scores. Start a new run to obtain a final-test evaluation.

## Typical Workflow

1. Set up the environment and dependencies.
2. Configure backend and database settings.
3. Start the backend API service.
4. Install and start the frontend application.
5. Upload a dataset or connect a source.
6. Run automated profiling and feature analysis.
7. Train and compare AutoML models.
8. Review explainability and metrics.
9. Export or deploy the best-performing model.

## Development Notes

This project is intended to evolve through phased implementation as described in the project planning documents. Development should follow the conventions in the rule and architecture documents, with emphasis on clean separation between ML orchestration, backend APIs, database persistence, and frontend presentation.

## Documentation

The project includes core design and planning documents:

- `prd.md` — product requirements
- `architecture.md` — architecture overview
- `rules.md` — coding and build rules
- `phases.md` — phased implementation roadmap
- `IMPLEMENTATION_PLAN.md` — end-to-end implementation plan

## License

This project does not currently declare a license. Add a license file if you plan to distribute or publish the repository.

## Status

The backend supports PostgreSQL persistence, CSV upload and profiling, reproducible preprocessing, rule-based AutoGluon/TabPFN/TabICL routing, durable training jobs and final-test evaluation. Module 06 includes a SQL worker, attempt history, live progress, cancellation and explicit retries. Opt-in CPU tests exercise all three engines. Explainability, the frontend and deployment remain future work.

## Evaluation and remaining modules

- Module 08 is implemented. It covers model evaluation, metrics, leaderboards, and result APIs.
- Module 09: model explainability, risk diagnostics, and audit reporting.
- Module 10: frontend workflow.
- Module 11: testing and hardening.
- Module 12: deployment and release.

Module 08 runs independently of SHAP and MATLAB. Detailed checklists are in `modules/`; the broader roadmap is in `IMPLEMENTATION_PLAN.md`.

## Research and benchmarks

The optional `TFM_COST_PATH` setting supports a frozen `cpu_stage2_cost_v1`
Stage 2 artifact. It predicts the expected loss of each eligible TFM using
32 descriptive training-only statistics (14 legacy summaries plus 18 richer
distribution, redundancy and target-association summaries). Runtime only
reads JSON coefficients or shallow trees; preview fits zero models and a
queued run fits one selected engine. CPU/default accuracy or RMSE and the
artifact's split fraction/adapter signature must match. Invalid, unsupported
or unapproved artifacts retain the size fallback; other metrics retain the
existing reviewed evidence behavior. Stage 1 and hard eligibility still apply.

Offline training is implemented in `stage2_cost_training.py`; all repeats
from a dataset stay in one validation fold and each dataset has equal total
training weight. The fixed feature/evidence ablation and fresh-data protocol,
resumable workers and full results are under
`storage/stage2_rich_validation/`. Development approval alone is insufficient
for deployment. The experimental path is unset by default and the benchmark
does not change production configuration.

Research materials are kept in [`research/`](research/README.md), separately from the application. This includes manuscripts and revisions, figures and rendered reviews, synthetic-router experiments, Kaggle notebooks, benchmark scripts, and saved evidence. Benchmark instructions are in [`research/benchmark/README.md`](research/benchmark/README.md). The application code, implementation modules, configuration, and project plans remain at the repository root.
