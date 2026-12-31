import type { DatasetProfile } from "../../api/types";
import { formatLabel } from "../../utils/format";

type ProfileSummaryCardsProps = {
  profile: DatasetProfile;
};

export function ProfileSummaryCards({ profile }: ProfileSummaryCardsProps) {
  return (
    <div className="profile-summary">
      <div className="profile-kpi-grid">
        <div className="kpi-card">
          <span className="kpi-label">Total Rows</span>
          <strong className="kpi-value">{profile.rows.toLocaleString()}</strong>
          <span className="kpi-sub">Observations in CSV</span>
        </div>

        <div className="kpi-card">
          <span className="kpi-label">Total Columns</span>
          <strong className="kpi-value">{profile.columns_count.toLocaleString()}</strong>
          <span className="kpi-sub">Features + target</span>
        </div>

        <div className="kpi-card">
          <span className="kpi-label">Duplicate Rows</span>
          <strong className="kpi-value">{profile.duplicate_rows.toLocaleString()}</strong>
          <span className="kpi-sub">
            {profile.rows > 0
              ? `${((profile.duplicate_rows / profile.rows) * 100).toFixed(2)}% of rows`
              : "—"}
          </span>
        </div>

        <div className="kpi-card">
          <span className="kpi-label">Class Imbalance</span>
          <strong className="kpi-value">
            {profile.class_imbalance_ratio !== null
              ? `${profile.class_imbalance_ratio}:1`
              : "N/A"}
          </strong>
          <span className="kpi-sub">
            {profile.class_imbalance_ratio !== null
              ? "Last-column heuristic"
              : "Not applicable (or >20 classes)"}
          </span>
        </div>

        <div className="kpi-card">
          <span className="kpi-label">Target Guess</span>
          <strong className="kpi-value mono">{profile.target_column_guess}</strong>
          <span className="kpi-sub" title={profile.target_guess_method}>
            {formatLabel(profile.target_guess_method)}
          </span>
        </div>

        <div className="kpi-card">
          <span className="kpi-label">Dataset Warnings</span>
          <strong className={`kpi-value ${profile.warnings.length > 0 ? "text-warn" : "text-ok"}`}>
            {profile.warnings.length}
          </strong>
          <span className="kpi-sub">
            {profile.warnings.length === 0 ? "No profiling warnings" : "Review details below"}
          </span>
        </div>
      </div>

      {profile.warnings.length > 0 && (
        <details className="profile-warnings" open>
          <summary>Dataset warnings ({profile.warnings.length})</summary>
          <ul>
            {profile.warnings.map((warning) => (
              <li key={warning}>{warning}</li>
            ))}
          </ul>
        </details>
      )}
    </div>
  );
}
