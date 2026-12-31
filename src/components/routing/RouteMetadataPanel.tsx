import type { RouteDecision } from "../../api/types";
import { formatLabel } from "../../utils/format";

type RouteMetadataPanelProps = {
  route: RouteDecision | null;
};

export function RouteMetadataPanel({ route }: RouteMetadataPanelProps) {
  if (!route) {
    return (
      <section className="panel-card">
        <div className="panel-head">
          <h2>Routing Rationale &amp; Metadata</h2>
        </div>
        <div className="empty-inline">
          No routing metadata available yet. Start training from <strong>Experiments</strong> to invoke the backend
          router and populate decision rationale and exclusions.
        </div>
      </section>
    );
  }

  return (
    <section className="panel-card">
      <div className="panel-head">
        <div>
          <h2>Routing Rationale &amp; Metadata</h2>
          <span className="hint">Exact decision payload returned by the backend router</span>
        </div>
      </div>

      <p className="rationale-box">{route.rationale}</p>

      <dl className="meta-grid">
        <div>
          <dt>Path / Engine</dt>
          <dd>
            <code>
              {route.path} / {route.engine}
            </code>
          </dd>
        </div>
        <div>
          <dt>Device</dt>
          <dd>
            <code>{route.device ?? "not reported"}</code>
          </dd>
        </div>
        <div>
          <dt>Selection Basis</dt>
          <dd>{route.selection_basis ? formatLabel(route.selection_basis) : "not reported"}</dd>
        </div>
        <div>
          <dt>Performance Evidence Used</dt>
          <dd>
            {route.performance_evidence_used === undefined
              ? "not reported"
              : route.performance_evidence_used
                ? "Yes (validated)"
                : "No (policy fallback)"}
          </dd>
        </div>
        <div>
          <dt>User Override</dt>
          <dd>{route.override ? formatLabel(route.override) : "None (automatic)"}</dd>
        </div>
        <div>
          <dt>Primary Metric</dt>
          <dd>{route.evaluation_metric ? formatLabel(route.evaluation_metric) : "—"}</dd>
        </div>
        {route.best_model && (
          <div>
            <dt>Selected Model</dt>
            <dd>
              <code>{route.best_model}</code>
            </dd>
          </div>
        )}
      </dl>

      {route.exclusions.length > 0 && (
        <details className="route-exclusions" open>
          <summary>Exclusions &amp; routing notes ({route.exclusions.length})</summary>
          <ul>
            {route.exclusions.map((note) => (
              <li key={note}>{note}</li>
            ))}
          </ul>
        </details>
      )}
    </section>
  );
}
