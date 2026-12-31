import type { ViewId } from "../../app/views";
import { StatusBadge } from "../common/StatusBadge";

type ComingSoonPanelProps = {
  title: string;
  status: "api_pending" | "planned";
  diagramRef: string;
  summary: string;
  requirements: string[];
  onNavigate: (view: ViewId) => void;
};

export function ComingSoonPanel({
  title,
  status,
  diagramRef,
  summary,
  requirements,
  onNavigate,
}: ComingSoonPanelProps) {
  return (
    <section className="panel-card coming-soon-card">
      <div className="panel-head">
        <div>
          <span className="coming-soon-ref">{diagramRef}</span>
          <h2>{title}</h2>
        </div>
        <StatusBadge
          tone={status}
          label={status === "api_pending" ? "Backend API Pending" : "Planned"}
        />
      </div>

      <p className="coming-soon-summary">{summary}</p>

      <div className="coming-soon-box">
        <h3>Required backend support</h3>
        <ul>
          {requirements.map((item) => (
            <li key={item}>{item}</li>
          ))}
        </ul>
      </div>

      <p className="hint">
        No mock charts or simulated outputs are shown here. Once the backend exposes the corresponding endpoints, this
        workspace will render live server results.
      </p>

      <div className="hero-actions">
        <button type="button" className="quiet" onClick={() => onNavigate("results")}>
          View Model Results
        </button>
        <button type="button" className="quiet" onClick={() => onNavigate("dashboard")}>
          Back to Dashboard
        </button>
      </div>
    </section>
  );
}
