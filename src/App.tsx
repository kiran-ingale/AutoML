import { FormEvent, useEffect, useState } from "react";
import {
  Artifact,
  createRun,
  Evaluation,
  EvaluationMetric,
  getArtifacts,
  getEvaluation,
  getRun,
  HardwareConstraint,
  ModelPath,
  Run,
  startTraining,
  TaskType,
  TrainingPriority,
  TrainingRequest,
} from "./api";
import type { ViewId } from "./app/views";
import { ComingSoonPanel } from "./components/common/ComingSoonPanel";
import { DashboardOverview } from "./components/dashboard/DashboardOverview";
import { ColumnProfileTable } from "./components/dataset/ColumnProfileTable";
import { ProfileSummaryCards } from "./components/dataset/ProfileSummaryCards";
import { RequirementsSummary } from "./components/dataset/RequirementsSummary";
import { UploadWorkspace } from "./components/dataset/UploadWorkspace";
import { AppShell } from "./components/layout/AppShell";
import { RouteMetadataPanel } from "./components/routing/RouteMetadataPanel";
import { TwoGateRoutingDiagram } from "./components/routing/TwoGateRoutingDiagram";
import { SettingsView } from "./components/settings/SettingsView";
import { PreprocessingPanel } from "./components/training/PreprocessingPanel";
import { TrainingProgressCard } from "./components/training/TrainingProgressCard";
import { useBackendHealth } from "./hooks/useBackendHealth";
import { useRecentRuns } from "./hooks/useRecentRuns";
import { isRunTraining, useRunPolling } from "./hooks/useRunPolling";
import {
  formatErrorMessage,
  formatLabel,
  formatMetricValue,
} from "./utils/format";
import { formatDirectionArrow, getSupportedMetrics } from "./utils/metrics";

function bestViewForRun(run: Run): ViewId {
  if (!run.training_config) return "experiments";
  if (run.status === "succeeded") return "results";
  if (run.status === "failed") return "experiments";
  return "routing";
}

export default function App() {
  const [activeView, setActiveView] = useState<ViewId>("dashboard");
  const [run, setRun] = useState<Run | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  const health = useBackendHealth();
  const { recentRuns, addRecentRun, removeRecentRun, clearRecentRuns } = useRecentRuns();

  const polling = useRunPolling(run, (next) => {
    const wasSucceeded = run?.status === "succeeded";
    setRun(next);
    setError("");
    addRecentRun(next.id, next.profile ? `${next.profile.rows} rows` : undefined);
    if (!wasSucceeded && next.status === "succeeded") {
      setActiveView("results");
    }
  });

  const training = isRunTraining(run);

  async function act(job: () => Promise<Run>, nextView?: (r: Run) => ViewId) {
    setBusy(true);
    setError("");
    try {
      const next = await job();
      setRun(next);
      location.hash = encodeURIComponent(next.id);
      addRecentRun(next.id, next.profile ? `${next.profile.rows} rows` : undefined);
      setActiveView(nextView ? nextView(next) : bestViewForRun(next));
    } catch (e) {
      setError(formatErrorMessage(e));
    } finally {
      setBusy(false);
    }
  }

  useEffect(() => {
    const raw = location.hash.slice(1);
    if (!raw) return;
    let decoded = raw;
    try {
      decoded = decodeURIComponent(raw);
    } catch {
      decoded = raw;
    }
    if (decoded.trim()) {
      void act(() => getRun(decoded));
    }
  }, []);

  function handleNewRun() {
    setRun(null);
    setError("");
    history.replaceState(null, "", location.pathname);
    setActiveView("datasets");
  }

  const activeError = error || polling.error;

  return (
    <AppShell
      activeView={activeView}
      run={run}
      training={training}
      busy={busy}
      health={health}
      recentRuns={recentRuns}
      onSelectView={(view) => {
        setError("");
        setActiveView(view);
      }}
      onOpenRecent={(id) => void act(() => getRun(id))}
      onNewRun={handleNewRun}
    >
      {activeError && (
        <div className="alert alert-row" role="alert">
          <span>{activeError}</span>
          {(polling.exhausted || polling.isRetrying) && (
            <button type="button" className="quiet small" onClick={polling.retryNow}>
              Retry now
            </button>
          )}
        </div>
      )}

      {activeView === "dashboard" && (
        <DashboardOverview
          run={run}
          health={health}
          recentRuns={recentRuns}
          busy={busy}
          onSelectView={setActiveView}
          onOpenRun={(id) => void act(() => getRun(id))}
          onRemoveRecent={removeRecentRun}
          onClearRecent={clearRecentRuns}
          onNewRun={handleNewRun}
        />
      )}

      {activeView === "datasets" && (
        <>
          {!run ? (
            <UploadWorkspace
              busy={busy}
              recentRuns={recentRuns}
              onSubmit={(data) => void act(() => createRun(data), () => "datasets")}
              onOpen={(id) => void act(() => getRun(id))}
              onRemoveRecent={removeRecentRun}
              onClearRecent={clearRecentRuns}
            />
          ) : (
            <div className="dashboard-grid">
              <RequirementsSummary
                rawText={run.raw_requirements_text}
                parsed={run.parsed_requirements}
              />

              {run.profile ? (
                <>
                  <section className="panel-card">
                    <div className="panel-head">
                      <div>
                        <h2>Dataset Profile</h2>
                        <span className="hint">Figure 3.9 · Dataset Profiler output</span>
                      </div>
                      <div className="hero-actions">
                        <button type="button" onClick={() => setActiveView("experiments")}>
                          Configure &amp; Train
                        </button>
                        <button type="button" className="quiet small" onClick={handleNewRun}>
                          Upload new CSV
                        </button>
                      </div>
                    </div>
                    <ProfileSummaryCards profile={run.profile} />
                  </section>

                  <section className="panel-card">
                    <div className="panel-head">
                      <div>
                        <h2>Column Profile</h2>
                        <span className="hint">
                          Searchable &amp; sortable statistics returned by the backend profiler
                        </span>
                      </div>
                    </div>
                    <ColumnProfileTable
                      columns={run.profile.columns}
                      highlightedColumn={run.profile.target_column_guess}
                      highlightLabel="Target guess"
                    />
                  </section>
                </>
              ) : (
                <section className="panel-card">
                  <h2>Dataset Profile</h2>
                  <p className="hint">No profile metadata is available for this run.</p>
                  <button type="button" className="quiet" onClick={handleNewRun}>
                    Upload another dataset
                  </button>
                </section>
              )}
            </div>
          )}
        </>
      )}

      {activeView === "experiments" && (
        <>
          {!run ? (
            <UploadWorkspace
              busy={busy}
              recentRuns={recentRuns}
              onSubmit={(data) => void act(() => createRun(data), () => "datasets")}
              onOpen={(id) => void act(() => getRun(id))}
              onRemoveRecent={removeRecentRun}
              onClearRecent={clearRecentRuns}
            />
          ) : run.profile && (!run.training_config || run.status === "failed") ? (
            <div className="dashboard-grid">
              {run.status === "failed" && (
                <TrainingProgressCard
                  run={run}
                  training={training}
                  polling={polling}
                  onViewResults={() => setActiveView("results")}
                  onRetryConfig={() => setActiveView("experiments")}
                />
              )}
              <Configure
                key={`${run.id}:${run.training_config?.attempt_id ?? "new"}`}
                run={run}
                busy={busy}
                onTrain={(body) => void act(() => startTraining(run.id, body), () => "routing")}
              />
              <PreprocessingPanel preprocessing={run.preprocessing} />
            </div>
          ) : (
            <div className="dashboard-grid">
              <TrainingProgressCard
                run={run}
                training={training}
                polling={polling}
                onViewResults={() => setActiveView("results")}
                onRetryConfig={() => setActiveView("experiments")}
              />
              <PreprocessingPanel preprocessing={run.preprocessing} />
              <div className="hero-actions">
                <button type="button" onClick={() => setActiveView("routing")}>
                  View Intelligent Routing
                </button>
                {run.status === "succeeded" && (
                  <button type="button" className="quiet" onClick={() => setActiveView("results")}>
                    View Model Results
                  </button>
                )}
              </div>
            </div>
          )}
        </>
      )}

      {activeView === "routing" && (
        <div className="dashboard-grid">
          <TwoGateRoutingDiagram run={run} training={training} />
          <RouteMetadataPanel route={run?.route ?? null} />
          {run?.training_config && (
            <TrainingProgressCard
              run={run}
              training={training}
              polling={polling}
              onViewResults={() => setActiveView("results")}
              onRetryConfig={() => setActiveView("experiments")}
            />
          )}
          {run && <PreprocessingPanel preprocessing={run.preprocessing} />}
          {!run && (
            <section className="panel-card">
              <div className="hero-actions">
                <button type="button" onClick={() => setActiveView("datasets")}>
                  Upload dataset
                </button>
              </div>
            </section>
          )}
        </div>
      )}

      {activeView === "results" && (
        <>
          {run?.status === "succeeded" ? (
            <Results id={run.id} />
          ) : (
            <section>
              <h2>Model Results</h2>
              <p className="hint">
                {!run
                  ? "No active run loaded. Upload a dataset or reopen an existing run ID."
                  : training
                    ? "Training is still in progress. Results will appear here automatically once finished."
                    : run.status === "failed"
                      ? "The latest training attempt failed. Adjust configuration and retry in Experiments."
                      : "Start training to produce a final-test evaluation leaderboard."}
              </p>
              <button
                type="button"
                onClick={() => setActiveView(!run ? "datasets" : training ? "routing" : "experiments")}
              >
                {!run ? "Upload dataset" : training ? "Monitor routing" : "Go to Experiments"}
              </button>
            </section>
          )}
        </>
      )}

      {activeView === "explainability" && (
        <ComingSoonPanel
          title="Explainability (SHAP & Feature Importance)"
          status="api_pending"
          diagramRef="Figure 3.9 · XAI Module / Figure 3.8 · Activity Step 7"
          summary="Global and local explanations using SHAP for GBDT pipelines and feature-importance / MATLAB-based explainability for tabular foundation models."
          requirements={[
            "Backend Module 09 explainability computation & persistence.",
            "API endpoint exposing SHAP values, feature importance rankings, and explanation artifacts per run.",
          ]}
          onNavigate={setActiveView}
        />
      )}

      {activeView === "audit" && (
        <ComingSoonPanel
          title="Audit Reports"
          status="api_pending"
          diagramRef="Figure 3.9 · Audit Report Generator / Storage"
          summary="Structured governance and reproducibility reports bundling dataset profile, preprocessing summary, routing rationale, evaluation metrics, and explainability artifacts."
          requirements={[
            "Backend Module 09 audit report generation endpoint.",
            "Artifact download endpoint for exporting generated reports, models, and leaderboards.",
          ]}
          onNavigate={setActiveView}
        />
      )}

      {activeView === "predictions" && (
        <ComingSoonPanel
          title="Predictions & Inference"
          status="planned"
          diagramRef="Figure 3.8 · Show results, predictions and report"
          summary="Interactive single-row and batch prediction view using the selected trained model artifact."
          requirements={[
            "Backend inference endpoint accepting input features for a completed run ID.",
            "Schema validation returning class probabilities or regression predictions.",
          ]}
          onNavigate={setActiveView}
        />
      )}

      {activeView === "settings" && (
        <SettingsView
          health={health}
          recentRuns={recentRuns}
          onClearRecent={clearRecentRuns}
        />
      )}

      {run && (
        <p className="hint">
          Run ID: <code>{run.id}</code>. Keep it to reopen this run.
        </p>
      )}
    </AppShell>
  );
}

function Configure({
  run,
  busy,
  onTrain,
}: {
  run: Run;
  busy: boolean;
  onTrain: (body: TrainingRequest) => void;
}) {
  const p = run.profile!;
  const prev = run.training_config;

  const initialTarget =
    prev?.target_column && p.columns.some((c) => c.name === prev.target_column)
      ? prev.target_column
      : p.target_column_guess;
  const initialTask: TaskType =
    prev?.task_type ?? (p.class_imbalance_ratio ? "classification" : "regression");

  const [target, setTarget] = useState<string>(initialTarget);
  const [task, setTask] = useState<TaskType>(initialTask);
  const [override, setOverride] = useState<"" | ModelPath>(prev?.path_override ?? "");

  const classes = p.columns.find((c) => c.name === target)?.cardinality ?? 0;
  const metrics = getSupportedMetrics(task, classes);

  const initialMetric: EvaluationMetric =
    prev?.evaluation_metric && metrics.includes(prev.evaluation_metric)
      ? prev.evaluation_metric
      : metrics[0];
  const [metric, setMetric] = useState<EvaluationMetric>(initialMetric);

  useEffect(() => {
    if (!metrics.includes(metric)) {
      setMetric(metrics[0]);
    }
  }, [metrics, metric]);

  const targetChangedFromLast = target !== p.target_column_guess;

  function submit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const form = new FormData(e.currentTarget);
    onTrain({
      target_column: target,
      task_type: task,
      priority: String(form.get("priority")) as TrainingPriority,
      hardware_constraint: String(form.get("hardware")) as HardwareConstraint,
      evaluation_metric: metric,
      path_override: override || null,
      time_limit_seconds: Number(form.get("time")),
      test_size: Number(form.get("test")),
      random_state: Number(form.get("seed")),
    });
  }

  return (
    <section>
      <h2>Check your data</h2>
      <p>
        {p.rows.toLocaleString()} rows, {p.columns_count} columns, {p.duplicate_rows} duplicate rows
        {p.class_imbalance_ratio ? `, imbalance ${p.class_imbalance_ratio}:1 in the last column` : ""}.
      </p>
      {p.warnings.length > 0 && (
        <details>
          <summary>Warnings ({p.warnings.length})</summary>
          <ul>
            {p.warnings.map((w) => (
              <li key={w}>{w}</li>
            ))}
          </ul>
        </details>
      )}
      <div className="scroll">
        <table>
          <thead>
            <tr>
              <th>Column</th>
              <th>Type</th>
              <th>Missing</th>
              <th>Unique values</th>
            </tr>
          </thead>
          <tbody>
            {p.columns.map((c) => (
              <tr key={c.name} className={c.name === target ? "pick" : ""}>
                <td>{c.name}</td>
                <td>{c.dtype}</td>
                <td>{c.missing_percent}%</td>
                <td>{c.cardinality}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <h2>Set up training</h2>
      <form className="grid" onSubmit={submit}>
        <label>
          Target column (guessed, please confirm)
          <select value={target} onChange={(e) => setTarget(e.target.value)}>
            {p.columns.map((c) => (
              <option key={c.name} value={c.name}>
                {c.name}
              </option>
            ))}
          </select>
          {targetChangedFromLast && (
            <span className="field-note">Please confirm the task type for this column.</span>
          )}
        </label>
        <label>
          Task
          <select value={task} onChange={(e) => setTask(e.target.value as TaskType)}>
            <option value="classification">Classification</option>
            <option value="regression">Regression</option>
          </select>
        </label>
        <label>
          Metric
          <select value={metric} onChange={(e) => setMetric(e.target.value as EvaluationMetric)}>
            {metrics.map((m) => (
              <option key={m} value={m}>
                {formatLabel(m)}
              </option>
            ))}
          </select>
        </label>
        <label>
          Priority
          <select name="priority" defaultValue={prev?.priority ?? "accuracy"}>
            <option value="accuracy">Accuracy</option>
            <option value="speed">Speed</option>
            <option value="explainability">Explainability</option>
          </select>
        </label>
        <label>
          Hardware
          <select name="hardware" defaultValue={prev?.hardware_constraint ?? "auto"}>
            <option value="auto">Automatic</option>
            <option value="cpu_only">CPU only</option>
          </select>
        </label>
        <label>
          Route
          <select value={override} onChange={(e) => setOverride(e.target.value as "" | ModelPath)}>
            <option value="">Let the router choose</option>
            <option value="gbdt">Force boosted trees</option>
            <option value="tfm">Force foundation model</option>
          </select>
        </label>
        <label>
          Tree search time (seconds)
          <input
            name="time"
            type="number"
            defaultValue={prev?.time_limit_seconds ?? 60}
            min={1}
            max={7200}
            step={1}
            required
          />
          {override === "tfm" && (
            <span className="field-note">AutoGluon budget; TabPFN/TabICL do not enforce this hard limit.</span>
          )}
        </label>
        <label>
          Test share
          <input
            name="test"
            type="number"
            defaultValue={prev?.test_size ?? 0.2}
            min={0.01}
            max={0.49}
            step={0.01}
            required
          />
        </label>
        <label>
          Random seed
          <input
            name="seed"
            type="number"
            defaultValue={prev?.random_state ?? 42}
            min={0}
            max={4294967295}
            step={1}
            required
          />
        </label>
        <button disabled={busy}>{busy ? "Starting…" : "Start training"}</button>
      </form>
    </section>
  );
}

function Results({ id }: { id: string }) {
  const [data, setData] = useState<Evaluation | null>(null);
  const [files, setFiles] = useState<Artifact[]>([]);
  const [evalError, setEvalError] = useState("");
  const [artifactsError, setArtifactsError] = useState("");
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let active = true;
    const controller = new AbortController();
    setLoading(true);
    setEvalError("");
    setArtifactsError("");

    Promise.allSettled([
      getEvaluation(id, controller.signal),
      getArtifacts(id, controller.signal),
    ]).then(([evalRes, artRes]) => {
      if (!active) return;
      if (evalRes.status === "fulfilled") {
        setData(evalRes.value);
      } else if (!(evalRes.reason instanceof DOMException && evalRes.reason.name === "AbortError")) {
        setEvalError(formatErrorMessage(evalRes.reason));
      }
      if (artRes.status === "fulfilled") {
        setFiles(artRes.value);
      } else if (!(artRes.reason instanceof DOMException && artRes.reason.name === "AbortError")) {
        setArtifactsError(formatErrorMessage(artRes.reason));
      }
      setLoading(false);
    });

    return () => {
      active = false;
      controller.abort();
    };
  }, [id]);

  const result = data?.evaluation?.result;
  if (!result) {
    return (
      <section>
        <h2>Results</h2>
        {evalError ? (
          <p className="alert" role="alert">
            {evalError}
          </p>
        ) : (
          <p>{loading ? "Loading results…" : data?.detail || "Evaluation results are unavailable."}</p>
        )}
        {artifactsError && (
          <p className="alert" role="alert">
            Could not load artifacts: {artifactsError}
          </p>
        )}
      </section>
    );
  }

  const names = Object.keys(result.baseline.metrics);
  const rows = [...result.leaderboard, { ...result.baseline, rank: null, selected: false, model: "Baseline" }];
  const notes = [...new Set(rows.flatMap((r) => r.warnings.map((w) => `${r.model}: ${w}`)))];

  return (
    <section>
      <h2>Leaderboard</h2>
      <p>
        Ranked by {formatLabel(result.primary_metric)} on {result.split.test_rows} test rows, after{" "}
        {result.split.method} split with {result.split.training_rows} training rows.
      </p>
      <div className="scroll">
        <table>
          <thead>
            <tr>
              <th>Rank</th>
              <th>Model</th>
              {names.map((n) => {
                const arrow = formatDirectionArrow(result.baseline.metrics[n]?.direction);
                return (
                  <th key={n}>
                    {formatLabel(n)} {arrow}
                  </th>
                );
              })}
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.model} className={r.selected ? "pick" : ""}>
                <td>{r.rank ?? "–"}</td>
                <td>
                  {r.model}
                  {r.selected && <b className="tag">Selected</b>}
                </td>
                {names.map((n) => (
                  <td key={n}>{formatMetricValue(r.metrics[n]?.value)}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="hint">The selected model was fixed before test scoring, so it may not rank first.</p>
      {notes.length > 0 && (
        <details>
          <summary>Metric notes ({notes.length})</summary>
          <ul>
            {notes.map((n) => (
              <li key={n}>{n}</li>
            ))}
          </ul>
        </details>
      )}
      {files.length > 0 && <p>Saved on the server: {[...new Set(files.map((f) => f.type))].join(", ")}.</p>}
      {artifactsError && (
        <p className="alert" role="alert">
          Could not load artifacts: {artifactsError}
        </p>
      )}
    </section>
  );
}
