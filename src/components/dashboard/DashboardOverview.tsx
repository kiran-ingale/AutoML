import { FormEvent } from "react";
import type { RunRead } from "../../api/types";
import type { ViewId } from "../../app/views";
import type { BackendHealthState } from "../../hooks/useBackendHealth";
import type { RecentRunEntry } from "../../hooks/useRecentRuns";
import { formatRelativeTime, formatShortId } from "../../utils/format";
import { StatusBadge } from "../common/StatusBadge";

const HEALTH_TEXT = {
  checking: "Checking…",
  ready: "Ready",
  degraded: "DB degraded",
  offline: "Offline",
} as const;

type DashboardOverviewProps = {
  run: RunRead | null;
  health: BackendHealthState;
  recentRuns: RecentRunEntry[];
  busy: boolean;
  onSelectView: (view: ViewId) => void;
  onOpenRun: (id: string) => void;
  onRemoveRecent: (id: string) => void;
  onClearRecent: () => void;
  onNewRun: () => void;
};

export function DashboardOverview({
  run,
  health,
  recentRuns,
  busy,
  onSelectView,
  onOpenRun,
  onRemoveRecent,
  onClearRecent,
  onNewRun,
}: DashboardOverviewProps) {
  const activeStage = !run
    ? 0
    : !run.training_config
      ? 1
      : run.status === "succeeded"
        ? 3
        : 2;

  const pipelineSteps: { id: ViewId; label: string; detail: string; done: boolean }[] = [
    {
      id: "datasets",
      label: "1. Upload & Profile",
      detail: run?.profile ? `${run.profile.rows.toLocaleString()} rows × ${run.profile.columns_count} cols` : "CSV + task description",
      done: !!run,
    },
    {
      id: "experiments",
      label: "2. Configure & Train",
      detail: run?.training_config ? "Training configured" : "Target, metric & constraints",
      done: !!run?.training_config,
    },
    {
      id: "routing",
      label: "3. Intelligent Routing",
      detail: run?.route ? `${run.route.engine} (${run.route.path.toUpperCase()})` : "TFM vs. GBDT selection",
      done: !!run?.route,
    },
    {
      id: "results",
      label: "4. Model Results",
      detail: run?.status === "succeeded" ? "Final evaluation ready" : "Leaderboard & artifacts",
      done: run?.status === "succeeded",
    },
  ];

  function handleReopen(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const id = String(new FormData(e.currentTarget).get("id") ?? "").trim();
    if (id) onOpenRun(id);
  }

  return (
    <div className="dashboard-grid">
      <section className="hero-card">
        <div className="hero-content">
          <span className="hero-eyebrow">Adaptive Tabular ML Platform</span>
          <h1>Route every dataset between GBDT and TFM models</h1>
          <p className="hero-lead">
            Upload a tabular CSV, describe your prediction task, and let the deterministic router select between
            gradient-boosted trees (AutoGluon) and tabular foundation models (TabPFN / TabICL).
          </p>
          <div className="hero-actions">
            <button type="button" onClick={onNewRun}>
              Upload dataset
            </button>
            {run && (
              <button
                type="button"
                className="quiet"
                onClick={() => onSelectView(activeStage === 3 ? "results" : activeStage === 2 ? "routing" : "experiments")}
              >
                Resume active run
              </button>
            )}
          </div>
        </div>
      </section>

      <div className="kpi-row">
        <div className="kpi-card">
          <span className="kpi-label">Backend Status</span>
          <strong className="kpi-value">{HEALTH_TEXT[health.status]}</strong>
          <span className="kpi-sub">{health.detail}</span>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">Active Run</span>
          <strong className="kpi-value mono">{run ? formatShortId(run.id, 10) : "None"}</strong>
          <span className="kpi-sub">
            {run ? (
              <StatusBadge
                tone={!run.training_config ? "neutral" : run.status}
                label={!run.training_config ? "Uploaded" : run.status}
              />
            ) : (
              "Upload or reopen a run ID"
            )}
          </span>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">Selected Route</span>
          <strong className="kpi-value">
            {run?.route ? run.route.engine : "Not routed"}
          </strong>
          <span className="kpi-sub">
            {run?.route ? `${run.route.path.toUpperCase()} branch` : "Decided when training starts"}
          </span>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">Local Recent IDs</span>
          <strong className="kpi-value">{recentRuns.length}</strong>
          <span className="kpi-sub">Saved in this browser only</span>
        </div>
      </div>

      <section className="panel-card">
        <div className="panel-head">
          <h2>Workflow Pipeline</h2>
          <span className="hint">Aligned with Platform Activity &amp; Component Diagrams</span>
        </div>
        <div className="pipeline-strip">
          {pipelineSteps.map((step) => (
            <button
              key={step.id}
              type="button"
              className={`pipeline-card ${step.done ? "done" : ""}`}
              onClick={() => onSelectView(step.id)}
            >
              <span className="pipeline-card-title">{step.label}</span>
              <span className="pipeline-card-detail">{step.detail}</span>
            </button>
          ))}
        </div>
      </section>

      <div className="split-row">
        <section className="panel-card">
          <div className="panel-head">
            <h2>Recent Experiments</h2>
            {recentRuns.length > 0 && (
              <button type="button" className="quiet small" onClick={onClearRecent}>
                Clear local IDs
              </button>
            )}
          </div>
          <p className="hint">
            Displays run IDs opened or created in this browser. Server-side experiment history requires a future{" "}
            <code>GET /runs</code> backend endpoint.
          </p>
          {recentRuns.length === 0 ? (
            <div className="empty-inline">
              No local run IDs saved yet. Upload a dataset or reopen an existing ID to populate this list.
            </div>
          ) : (
            <ul className="recent-table-list">
              {recentRuns.map((entry) => (
                <li key={entry.id} className="recent-table-row">
                  <div className="recent-table-main">
                    <code className="recent-table-id">{entry.id}</code>
                    <span className="hint">
                      {entry.label ? `${entry.label} · ` : ""}
                      {formatRelativeTime(entry.openedAt)}
                    </span>
                  </div>
                  <div className="recent-table-actions">
                    <button
                      type="button"
                      className="quiet small"
                      disabled={busy}
                      onClick={() => onOpenRun(entry.id)}
                    >
                      Open
                    </button>
                    <button
                      type="button"
                      className="quiet small"
                      aria-label={`Remove ${entry.id}`}
                      onClick={() => onRemoveRecent(entry.id)}
                    >
                      Remove
                    </button>
                  </div>
                </li>
              ))}
            </ul>
          )}
        </section>

        <section className="panel-card">
          <div className="panel-head">
            <h2>Reopen Run by ID</h2>
          </div>
          <p className="hint">
            Fetch any persisted run directly from the backend using its UUID.
          </p>
          <form onSubmit={handleReopen}>
            <label>
              Run ID
              <input name="id" placeholder="e.g. 550e8400-e29b-41d4-a716-446655440000" required />
            </label>
            <button type="submit" disabled={busy}>
              {busy ? "Loading…" : "Open run"}
            </button>
          </form>
        </section>
      </div>
    </div>
  );
}
