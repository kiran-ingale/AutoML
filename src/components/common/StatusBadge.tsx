export type BadgeTone =
  | "queued"
  | "running"
  | "succeeded"
  | "failed"
  | "neutral"
  | "api_pending"
  | "planned"
  | "gbdt"
  | "tfm";

export function StatusBadge({
  tone,
  label,
}: {
  tone: BadgeTone;
  label: string;
}) {
  return (
    <span className={`status-badge tone-${tone}`}>
      <span className="status-badge-dot" aria-hidden="true" />
      {label}
    </span>
  );
}
