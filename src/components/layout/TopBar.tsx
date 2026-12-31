import { useState } from "react";
import type { RunRead } from "../../api/types";
import { getViewDefinition, ViewId } from "../../app/views";
import type { BackendHealthState } from "../../hooks/useBackendHealth";
import { formatShortId } from "../../utils/format";
import { StatusBadge } from "../common/StatusBadge";
import { CopyIcon, MenuIcon, PlusIcon } from "./Icons";

const HEALTH_LABELS = {
  checking: "Checking API…",
  ready: "API ready",
  degraded: "DB not ready",
  offline: "API offline",
} as const;

type TopBarProps = {
  activeView: ViewId;
  run: RunRead | null;
  training: boolean;
  health: BackendHealthState;
  onOpenMobileMenu: () => void;
  onNewRun: () => void;
};

export function TopBar({
  activeView,
  run,
  training,
  health,
  onOpenMobileMenu,
  onNewRun,
}: TopBarProps) {
  const [copied, setCopied] = useState(false);
  const view = getViewDefinition(activeView);

  const runBadgeTone = !run
    ? null
    : training
      ? run.status
      : !run.training_config
        ? "neutral"
        : run.status;

  const runBadgeLabel = !run
    ? ""
    : !run.training_config
      ? "Uploaded"
      : run.status;

  async function handleCopyId() {
    if (!run) return;
    try {
      await navigator.clipboard.writeText(run.id);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1600);
    } catch {
      // Clipboard API unavailable in restricted contexts.
    }
  }

  return (
    <div className="topbar">
      <div className="topbar-left">
        <button
          type="button"
          className="icon-btn mobile-menu-btn"
          aria-label="Open navigation"
          onClick={onOpenMobileMenu}
        >
          <MenuIcon size={20} />
        </button>
        <div className="topbar-title-group">
          <span className="topbar-brand-mobile">Adaptive AutoML</span>
          <span className="topbar-title">{view.label}</span>
        </div>
      </div>

      <div className="topbar-right">
        {run && runBadgeTone && (
          <div className="topbar-run-meta">
            <button
              type="button"
              className="run-id-chip"
              title={`Copy Run ID: ${run.id}`}
              onClick={() => void handleCopyId()}
            >
              <span>{copied ? "Copied" : formatShortId(run.id, 8)}</span>
              <CopyIcon size={13} />
            </button>
            <StatusBadge tone={runBadgeTone} label={runBadgeLabel} />
          </div>
        )}

        <button
          type="button"
          className={`health-pill topbar-health ${health.status}`}
          title={`${health.detail} Click to recheck.`}
          onClick={health.refresh}
        >
          <span className="health-dot" aria-hidden="true" />
          <span className="health-text">{HEALTH_LABELS[health.status]}</span>
        </button>

        <button type="button" className="btn-new-run" onClick={onNewRun}>
          <PlusIcon size={15} />
          <span>New run</span>
        </button>
      </div>
    </div>
  );
}
