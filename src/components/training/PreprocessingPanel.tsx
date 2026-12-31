import type { PreprocessingSummary } from "../../api/types";
import { formatLabel } from "../../utils/format";
import { StatusBadge } from "../common/StatusBadge";

type PreprocessingPanelProps = {
  preprocessing?: PreprocessingSummary | null;
};

function ColumnChips({ items, emptyText }: { items: string[]; emptyText: string }) {
  if (items.length === 0) {
    return <span className="hint">{emptyText}</span>;
  }
  return (
    <div className="chip-list">
      {items.map((col) => (
        <span key={col} className="col-chip">
          {col}
        </span>
      ))}
    </div>
  );
}

export function PreprocessingPanel({ preprocessing }: PreprocessingPanelProps) {
  if (!preprocessing) {
    return (
      <section className="panel-card">
        <div className="panel-head">
          <div>
            <h2>Data Preparation &amp; Preprocessing</h2>
            <span className="hint">Figure 3.9 · Data Preparation Pipeline</span>
          </div>
          <StatusBadge tone="neutral" label="Pending" />
        </div>
        <div className="empty-inline">
          No preprocessing summary has been returned by the backend yet (<code>preprocessing</code> is{" "}
          <code>null</code>). Preprocessing runs when training begins.
        </div>
      </section>
    );
  }

  return (
    <section className="panel-card">
      <div className="panel-head">
        <div>
          <h2>Data Preparation &amp; Preprocessing</h2>
          <span className="hint">Figure 3.9 · Actual backend <code>PreprocessingSummary</code></span>
        </div>
        <StatusBadge tone="succeeded" label="Completed" />
      </div>

      <div className="prep-kpi-grid">
        <div className="kpi-card">
          <span className="kpi-label">Original → Split Rows</span>
          <strong className="kpi-value">
            {preprocessing.original_rows.toLocaleString()}
          </strong>
          <span className="kpi-sub">
            {preprocessing.rows_without_target.toLocaleString()} dropped (missing target)
          </span>
        </div>

        <div className="kpi-card">
          <span className="kpi-label">Train / Holdout Rows</span>
          <strong className="kpi-value">
            {preprocessing.training_rows.toLocaleString()} / {preprocessing.validation_rows.toLocaleString()}
          </strong>
          <span className="kpi-sub">
            {formatLabel(preprocessing.split_method)} split · role:{" "}
            <code>{preprocessing.holdout_role}</code>
          </span>
        </div>

        <div className="kpi-card">
          <span className="kpi-label">Features (In → Out)</span>
          <strong className="kpi-value">
            {preprocessing.input_feature_count} → {preprocessing.output_feature_count}
          </strong>
          <span className="kpi-sub">
            {preprocessing.dropped_constant_columns.length} constant column
            {preprocessing.dropped_constant_columns.length === 1 ? "" : "s"} dropped
          </span>
        </div>

        <div className="kpi-card">
          <span className="kpi-label">Missing Values (Pre-Impute)</span>
          <strong className="kpi-value">
            {preprocessing.missing_feature_values_before_imputation.toLocaleString()}
          </strong>
          <span className="kpi-sub">
            test_size: {preprocessing.test_size} · seed: {preprocessing.random_state}
          </span>
        </div>
      </div>

      <div className="prep-columns-grid">
        <div className="prep-col-block">
          <h3>Numeric Columns ({preprocessing.numeric_columns.length})</h3>
          <ColumnChips
            items={preprocessing.numeric_columns}
            emptyText="No numeric features reported."
          />
        </div>
        <div className="prep-col-block">
          <h3>Categorical Columns ({preprocessing.categorical_columns.length})</h3>
          <ColumnChips
            items={preprocessing.categorical_columns}
            emptyText="No categorical features reported."
          />
        </div>
        <div className="prep-col-block">
          <h3>Dropped Constant Columns ({preprocessing.dropped_constant_columns.length})</h3>
          <ColumnChips
            items={preprocessing.dropped_constant_columns}
            emptyText="None dropped."
          />
        </div>
      </div>

      {preprocessing.warnings.length > 0 && (
        <details className="profile-warnings" style={{ marginTop: "1rem" }}>
          <summary>Preprocessing warnings ({preprocessing.warnings.length})</summary>
          <ul>
            {preprocessing.warnings.map((w) => (
              <li key={w}>{w}</li>
            ))}
          </ul>
        </details>
      )}

      <p className="hint" style={{ marginTop: "0.9rem", marginBottom: 0 }}>
        Note: Duplicate-row removal, specific encoding transforms, and numerical scaling parameters are not reported
        individually in <code>PreprocessingSummary</code>.
      </p>
    </section>
  );
}
