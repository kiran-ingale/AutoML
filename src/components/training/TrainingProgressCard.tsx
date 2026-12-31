import type { RunRead } from "../../api/types";
import type { PollingState } from "../../hooks/useRunPolling";
import { formatRelativeTime } from "../../utils/format";
import { StatusBadge } from "../common/StatusBadge";

type TrainingProgressCardProps = {
  run: RunRead;
  training: boolean;
  polling: PollingState;
  onViewResults: () => void;
  onRetryConfig: () => void;
};

const STAGES = ["preprocessing", "training", "evaluation", "persistence"] as const;

export function TrainingProgressCard({
  run,
  training,
  polling,
  onViewResults,
  onRetryConfig,
}: TrainingProgressCardProps) {
  const statusTone = !run.training_config ? "neutral" : run.status;
  const statusLabel = !run.training_config ? "Not started" : run.status;

  const isFailed = run.status === "failed";
  const isSucceeded = run.status === "succeeded";

  return (
    <section className="panel-card">
      <div className="panel-head">
        <div>
          <h2>Training Status &amp; Progress</h2>
          <span className="hint">
            Uses <code>GET /runs/&#123;id&#125;</code> status polling (no percentage progress reported by API)
          </span>
        </div>
        <StatusBadge tone={statusTone} label={statusLabel} />
      </div>

      <dl className="meta-grid">
        <div>
          <dt>Selected Model Family</dt>
          <dd>
            {run.route ? (
              <code>
                {run.route.path.toUpperCase()} · {run.route.engine}
              </code>
            ) : (
              "—"
            )}
          </dd>
        </div>
        <div>
          <dt>Current / Failed Stage</dt>
          <dd>
            {isFailed
              ? run.error_stage ?? "unknown"
              : isSucceeded
                ? "completed"
                : training
                  ? "running (exact sub-stage not streamed)"
                  : "awaiting start"}
          </dd>
        </div>
        <div>
          <dt>Polling Status</dt>
          <dd>
            {polling.isPolling
              ? polling.isRetrying
                ? `Retrying (${polling.retryCount})…`
                : "Active"
              : polling.exhausted
                ? "Paused (error)"
                : "Idle"}
          </dd>
        </div>
        <div>
          <dt>Last Checked</dt>
          <dd>{polling.lastUpdatedAt ? formatRelativeTime(polling.lastUpdatedAt) : "—"}</dd>
        </div>
      </dl>

      {/* Pipeline stage strip (visualizes backend stage names honestly) */}
      <div className="stage-strip" aria-label="Backend training stages">
        {STAGES.map((stage) => {
          const stageFailed = isFailed && run.error_stage === stage;
          const stageDone = isSucceeded;
          return (
            <div
              key={stage}
              className={`stage-step ${stageDone ? "done" : ""} ${stageFailed ? "failed" : ""} ${training ? "active" : ""}`}
            >
              {stage}
            </div>
          );
        })}
      </div>

      {isFailed && (
        <div className="alert" role="alert" style={{ marginTop: "1rem" }}>
          <strong>Failed during {run.error_stage ?? "unknown stage"}:</strong>{" "}
          {run.error_message ?? "No error message provided."}
        </div>
      )}

      {polling.error && (
        <div className="alert alert-row" role="alert" style={{ marginTop: "0.75rem" }}>
          <span>{polling.error}</span>
          <button type="button" className="quiet small" onClick={polling.retryNow}>
            Retry now
          </button>
        </div>
      )}

      <div className="hero-actions" style={{ marginTop: "1rem" }}>
        {isSucceeded && (
          <button type="button" onClick={onViewResults}>
            View Model Results
          </button>
        )}
        {isFailed && (
          <button type="button" onClick={onRetryConfig}>
            Adjust settings &amp; retry
          </button>
        )}
        {training && (
          <button type="button" className="quiet small" onClick={polling.retryNow}>
            Refresh status
          </button>
        )}
      </div>
    </section>
  );
}
