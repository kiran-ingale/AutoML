import type { RouteDecision, RunRead } from "../../api/types";
import { formatLabel } from "../../utils/format";
import { StatusBadge } from "../common/StatusBadge";

type TwoGateRoutingDiagramProps = {
  run: RunRead | null;
  training: boolean;
};

type GateVisualState = "pending" | "evaluating" | "passed" | "failed" | "skipped";

function classifyExclusions(exclusions: string[]) {
  const gate1Keywords = ["row", "rows", "feature", "class", "limit", "exceed", "multiclass"];
  const gate2Keywords = ["gpu", "cpu", "cuda", "hardware", "latency", "speed", "explainability", "matlab", "accuracy", "evidence", "license", "checkpoint", "token", "ready"];

  const gate1: string[] = [];
  const gate2: string[] = [];
  for (const item of exclusions) {
    const lower = item.toLowerCase();
    const isGate1 = gate1Keywords.some((k) => lower.includes(k));
    const isGate2 = gate2Keywords.some((k) => lower.includes(k));
    if (isGate1 && !isGate2) {
      gate1.push(item);
    } else if (isGate2) {
      gate2.push(item);
    } else {
      gate1.push(item);
    }
  }
  return { gate1, gate2 };
}

function gateStatusBadge(state: GateVisualState) {
  switch (state) {
    case "passed":
      return <StatusBadge tone="succeeded" label="Passed" />;
    case "failed":
      return <StatusBadge tone="failed" label="Not met" />;
    case "evaluating":
      return <StatusBadge tone="running" label="Evaluating" />;
    case "skipped":
      return <StatusBadge tone="neutral" label="Bypassed" />;
    default:
      return <StatusBadge tone="neutral" label="Pending" />;
  }
}

export function TwoGateRoutingDiagram({ run, training }: TwoGateRoutingDiagramProps) {
  const route: RouteDecision | null = run?.route ?? null;
  const profile = run?.profile ?? null;
  const { gate1: gate1Notes, gate2: gate2Notes } = classifyExclusions(route?.exclusions ?? []);

  // Visual states reflect ONLY backend-supplied route decisions — no frontend ML routing logic.
  let gate1State: GateVisualState = "pending";
  let gate2State: GateVisualState = "pending";

  if (training && !route) {
    gate1State = "evaluating";
    gate2State = "evaluating";
  } else if (route) {
    if (route.path === "tfm") {
      gate1State = "passed";
      gate2State = "passed";
    } else {
      const hasHardSizeFailure = gate1Notes.some((n) => {
        const lower = n.toLowerCase();
        return (
          lower.includes("exceed") ||
          lower.includes("limit") ||
          lower.includes("no tfm") ||
          lower.includes("too many")
        );
      });
      if (hasHardSizeFailure && gate2Notes.length === 0) {
        gate1State = "failed";
        gate2State = "skipped";
      } else {
        gate1State = gate1Notes.length > 0 ? "failed" : "passed";
        gate2State = "failed";
      }
    }
  }

  const gbdtSelected = route?.path === "gbdt";
  const tfmSelected = route?.path === "tfm";
  const runFailed = run?.status === "failed";

  return (
    <section className="panel-card routing-card">
      <div className="panel-head">
        <div>
          <h2>Intelligent Routing Decision Path</h2>
          <span className="hint">
            Figure 3.8 two-gate flow · Displaying backend-provided <code>route</code> decision metadata
          </span>
        </div>
        {route ? (
          <StatusBadge
            tone={route.path}
            label={`Selected: ${route.engine} (${route.path.toUpperCase()})`}
          />
        ) : (
          <StatusBadge tone="neutral" label="Awaiting routing decision" />
        )}
      </div>

      {/* Dataset & routing requirements summary bar */}
      <div className="route-summary-strip">
        <div className="route-summary-item">
          <span className="kpi-label">Dataset Shape</span>
          <strong>
            {route?.training_rows !== undefined && route?.feature_count !== undefined
              ? `${route.training_rows.toLocaleString()} train rows × ${route.feature_count.toLocaleString()} features`
              : profile
                ? `${profile.rows.toLocaleString()} rows × ${profile.columns_count.toLocaleString()} cols`
                : "No dataset"}
          </strong>
        </div>
        <div className="route-summary-item">
          <span className="kpi-label">Target Classes</span>
          <strong>
            {route?.target_class_count !== undefined && route?.target_class_count !== null
              ? route.target_class_count
              : "Not reported"}
          </strong>
        </div>
        <div className="route-summary-item">
          <span className="kpi-label">Priority</span>
          <strong>{route?.priority ? formatLabel(route.priority) : "—"}</strong>
        </div>
        <div className="route-summary-item">
          <span className="kpi-label">Hardware / Device</span>
          <strong>
            {route
              ? `${formatLabel(route.hardware_constraint ?? "auto")} · ${route.device ?? "cpu"}`
              : "—"}
          </strong>
        </div>
      </div>

      {/* Two-gate visual SVG track */}
      <div className="routing-svg-wrap">
        <svg
          viewBox="0 0 820 190"
          role="img"
          aria-label={
            route
              ? `Routed through two gates to ${route.engine} (${route.path})`
              : "Two-gate routing diagram awaiting decision"
          }
          className="routing-svg"
        >
          {/* Main trunk into Gate 1 */}
          <path className={`r-track ${run ? "active" : ""}`} d="M20 95H120" />
          {/* Gate 1 -> Gate 2 (Yes path) */}
          <path
            className={`r-track ${route && gate1State === "passed" ? "active" : ""}`}
            d="M280 95H350"
          />
          {/* Gate 1 -> GBDT bypass (No path) */}
          <path
            className={`r-track gbdt ${gate1State === "failed" && gbdtSelected ? "active" : ""} ${gate1State === "failed" && gbdtSelected && training ? "moving" : ""}`}
            d="M200 130C200 165 480 165 615 140"
          />
          {/* Gate 2 -> TFM (Yes path) */}
          <path
            className={`r-track tfm ${tfmSelected ? "active" : ""} ${tfmSelected && training ? "moving" : ""}`}
            d="M520 80C565 80 570 48 615 48"
          />
          {/* Gate 2 -> GBDT (No path) */}
          <path
            className={`r-track gbdt ${gate2State === "failed" && gbdtSelected ? "active" : ""} ${gate2State === "failed" && gbdtSelected && training ? "moving" : ""}`}
            d="M520 110C565 110 570 140 615 140"
          />

          {/* Input node */}
          <rect x="8" y="75" width="22" height="40" rx="6" fill="var(--ink)" />
          <text x="68" y="78" textAnchor="middle" className="r-label-sm">
            Data
          </text>

          {/* Gate 1 diamond */}
          <polygon
            points="200,52 280,95 200,138 120,95"
            className={`r-gate ${gate1State}`}
          />
          <text x="200" y="91" textAnchor="middle" className="r-gate-title">
            Gate 1
          </text>
          <text x="200" y="106" textAnchor="middle" className="r-gate-sub">
            Size / Features
          </text>

          {/* Gate 2 diamond */}
          <polygon
            points="435,52 520,95 435,138 350,95"
            className={`r-gate ${gate2State}`}
          />
          <text x="435" y="91" textAnchor="middle" className="r-gate-title">
            Gate 2
          </text>
          <text x="435" y="106" textAnchor="middle" className="r-gate-sub">
            HW / Priority
          </text>

          {/* TFM Endpoint */}
          <rect
            x="615"
            y="18"
            width="195"
            height="60"
            rx="8"
            className={`r-node tfm ${tfmSelected ? "selected" : ""}`}
          />
          <text x="712" y="43" textAnchor="middle" className="r-node-title">
            TFM Branch
          </text>
          <text x="712" y="61" textAnchor="middle" className="r-node-sub">
            {tfmSelected ? route.engine : "TabPFN / TabICL"}
          </text>

          {/* GBDT Endpoint */}
          <rect
            x="615"
            y="110"
            width="195"
            height="60"
            rx="8"
            className={`r-node gbdt ${gbdtSelected ? "selected" : ""}`}
          />
          <text x="712" y="135" textAnchor="middle" className="r-node-title">
            GBDT Branch
          </text>
          <text x="712" y="153" textAnchor="middle" className="r-node-sub">
            {gbdtSelected ? route.engine : "AutoGluon / Trees"}
          </text>
        </svg>
      </div>

      {/* Structured Gate 1, Gate 2, and Branch status cards */}
      <div className="gate-cards-grid">
        <div className={`gate-card ${gate1State}`}>
          <div className="gate-card-head">
            <h3>Gate 1: Within TFM size / feature limits?</h3>
            {gateStatusBadge(gate1State)}
          </div>
          <p className="gate-card-desc">
            Evaluates TabPFN/TabICL dataset row, feature, and target-class eligibility reported by the router.
          </p>
          {gate1Notes.length > 0 ? (
            <ul className="gate-notes">
              {gate1Notes.map((note) => (
                <li key={note}>{note}</li>
              ))}
            </ul>
          ) : (
            <p className="hint">
              {route
                ? "No size or feature limit exclusions reported."
                : "Will populate after training starts and the backend router evaluates this dataset."}
            </p>
          )}
        </div>

        <div className={`gate-card ${gate2State}`}>
          <div className="gate-card-head">
            <h3>Gate 2: Hardware, latency &amp; explainability allow TFM?</h3>
            {gateStatusBadge(gate2State)}
          </div>
          <p className="gate-card-desc">
            Checks GPU/CPU constraints, model readiness, latency evidence, explainability priority, and explicit override.
          </p>
          {gate2Notes.length > 0 ? (
            <ul className="gate-notes">
              {gate2Notes.map((note) => (
                <li key={note}>{note}</li>
              ))}
            </ul>
          ) : (
            <p className="hint">
              {route
                ? "No hardware, readiness, or priority exclusions reported."
                : "Will populate after training starts and the backend router evaluates constraints."}
            </p>
          )}
        </div>
      </div>

      <div className="branch-cards-grid">
        <div className={`branch-card tfm ${tfmSelected ? "selected" : route ? "unselected" : ""}`}>
          <div className="gate-card-head">
            <h3>TFM Route (TabPFN / TabICL)</h3>
            {tfmSelected ? (
              <StatusBadge
                tone={runFailed ? "failed" : "tfm"}
                label={runFailed ? "Failed" : "Selected"}
              />
            ) : (
              <StatusBadge tone="neutral" label={route ? "Not selected" : "Pending"} />
            )}
          </div>
          <p className="hint">
            {tfmSelected
              ? `Active engine: ${route.engine} on ${route.device ?? "cpu"}.`
              : "Zero-shot / in-context tabular foundation models when eligible and justified."}
          </p>
        </div>

        <div className={`branch-card gbdt ${gbdtSelected ? "selected" : route ? "unselected" : ""}`}>
          <div className="gate-card-head">
            <h3>GBDT Route (AutoGluon / Trees)</h3>
            {gbdtSelected ? (
              <StatusBadge
                tone={runFailed ? "failed" : "gbdt"}
                label={runFailed ? "Failed" : "Selected"}
              />
            ) : (
              <StatusBadge tone="neutral" label={route ? "Not selected" : "Pending"} />
            )}
          </div>
          <p className="hint">
            {gbdtSelected
              ? `Active engine: ${route.engine} (device: ${route.device ?? "cpu"}).`
              : "Gradient-boosted decision trees baseline (XGBoost, LightGBM, CatBoost, RF via AutoGluon)."}
          </p>
        </div>
      </div>
    </section>
  );
}
