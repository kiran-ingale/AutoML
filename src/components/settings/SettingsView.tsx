import { API_BASE_URL } from "../../api/client";
import type { BackendHealthState } from "../../hooks/useBackendHealth";
import type { RecentRunEntry } from "../../hooks/useRecentRuns";
import { formatRelativeTime } from "../../utils/format";
import { StatusBadge } from "../common/StatusBadge";

type SettingsViewProps = {
  health: BackendHealthState;
  recentRuns: RecentRunEntry[];
  onClearRecent: () => void;
};

export function SettingsView({ health, recentRuns, onClearRecent }: SettingsViewProps) {
  const tone =
    health.status === "ready"
      ? "succeeded"
      : health.status === "degraded"
        ? "queued"
        : health.status === "offline"
          ? "failed"
          : "neutral";

  return (
    <div className="dashboard-grid">
      <section className="panel-card">
        <div className="panel-head">
          <h2>API Connection</h2>
          <button type="button" className="quiet small" onClick={health.refresh}>
            Recheck status
          </button>
        </div>
        <dl className="meta-grid">
          <div>
            <dt>API Base URL</dt>
            <dd>
              <code>{API_BASE_URL}</code>
            </dd>
          </div>
          <div>
            <dt>Health Status</dt>
            <dd>
              <StatusBadge tone={tone} label={health.status} />
            </dd>
          </div>
          <div>
            <dt>Detail</dt>
            <dd>{health.detail}</dd>
          </div>
          <div>
            <dt>Last Checked</dt>
            <dd>{health.checkedAt ? formatRelativeTime(health.checkedAt) : "Never"}</dd>
          </div>
        </dl>
        <p className="hint">
          In development, Vite proxies <code>/api</code> to <code>http://127.0.0.1:8000</code>. Set{" "}
          <code>VITE_API_BASE_URL</code> at build time to target another origin.
        </p>
      </section>

      <section className="panel-card">
        <div className="panel-head">
          <h2>Browser Storage</h2>
          <button
            type="button"
            className="quiet small"
            disabled={recentRuns.length === 0}
            onClick={onClearRecent}
          >
            Clear recent IDs
          </button>
        </div>
        <p className="hint">
          Only run IDs and lightweight labels are stored in <code>localStorage</code> under{" "}
          <code>adaptive_automl.recent_runs.v1</code>. Clearing them does not delete any runs on the server.
        </p>
        <p>
          <strong>{recentRuns.length}</strong> recent run ID{recentRuns.length === 1 ? "" : "s"} currently saved in this
          browser.
        </p>
      </section>
    </div>
  );
}
