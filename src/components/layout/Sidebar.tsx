import { NAV_GROUPS, VIEW_DEFINITIONS, ViewId } from "../../app/views";
import type { RecentRunEntry } from "../../hooks/useRecentRuns";
import { formatRelativeTime, formatShortId } from "../../utils/format";
import { CloseIcon, NavIcon } from "./Icons";

type SidebarProps = {
  activeView: ViewId;
  activeRunId: string | null;
  mobileOpen: boolean;
  recentRuns: RecentRunEntry[];
  busy: boolean;
  onSelectView: (view: ViewId) => void;
  onCloseMobile: () => void;
  onOpenRecent: (id: string) => void;
};

export function Sidebar({
  activeView,
  activeRunId,
  mobileOpen,
  recentRuns,
  busy,
  onSelectView,
  onCloseMobile,
  onOpenRecent,
}: SidebarProps) {
  return (
    <>
      {mobileOpen && (
        <div
          className="sidebar-backdrop"
          aria-hidden="true"
          onClick={onCloseMobile}
        />
      )}
      <aside
        className={`sidebar ${mobileOpen ? "open" : ""}`}
        aria-label="Primary navigation"
      >
        <div className="sidebar-brand">
          <div className="brand-mark" aria-hidden="true">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none">
              <circle cx="5" cy="12" r="2.5" fill="#f2a900" />
              <path
                d="M7.5 12h4c1.6 0 2-6 4-6h3"
                stroke="#2dd4bf"
                strokeWidth="2.2"
                strokeLinecap="round"
              />
              <path
                d="M7.5 12h4c1.6 0 2 6 4 6h3"
                stroke="#a78bfa"
                strokeWidth="2.2"
                strokeLinecap="round"
              />
            </svg>
          </div>
          <div className="brand-text">
            <strong>Adaptive AutoML</strong>
            <span>TFM ↔ GBDT Router</span>
          </div>
          <button
            type="button"
            className="icon-btn sidebar-close"
            aria-label="Close navigation"
            onClick={onCloseMobile}
          >
            <CloseIcon size={18} />
          </button>
        </div>

        <nav className="sidebar-nav">
          {NAV_GROUPS.map((group) => {
            const items = VIEW_DEFINITIONS.filter((v) => v.group === group.id);
            return (
              <div key={group.id} className="nav-group">
                <div className="nav-group-label">{group.label}</div>
                <ul className="nav-list">
                  {items.map((item) => {
                    const isActive = item.id === activeView;
                    return (
                      <li key={item.id}>
                        <button
                          type="button"
                          className={`nav-item ${isActive ? "active" : ""} ${item.status ? "muted" : ""}`}
                          aria-current={isActive ? "page" : undefined}
                          onClick={() => {
                            onSelectView(item.id);
                            onCloseMobile();
                          }}
                        >
                          <NavIcon view={item.id} size={17} className="nav-icon" />
                          <span className="nav-label">{item.label}</span>
                          {item.badgeLabel && (
                            <span className={`nav-pill ${item.status ?? ""}`}>
                              {item.badgeLabel}
                            </span>
                          )}
                        </button>
                      </li>
                    );
                  })}
                </ul>
              </div>
            );
          })}

          {recentRuns.length > 0 && (
            <div className="nav-group">
              <div className="nav-group-label">Recent local IDs</div>
              <ul className="nav-list">
                {recentRuns.slice(0, 4).map((entry) => {
                  const isCurrent = entry.id === activeRunId;
                  return (
                    <li key={entry.id}>
                      <button
                        type="button"
                        className={`nav-recent ${isCurrent ? "active" : ""}`}
                        disabled={busy}
                        title={entry.id}
                        onClick={() => {
                          onOpenRecent(entry.id);
                          onCloseMobile();
                        }}
                      >
                        <span className="nav-recent-id">
                          {formatShortId(entry.id, 10)}
                        </span>
                        <span className="nav-recent-time">
                          {formatRelativeTime(entry.openedAt)}
                        </span>
                      </button>
                    </li>
                  );
                })}
              </ul>
            </div>
          )}
        </nav>

        <div className="sidebar-footer">
          <span>Research Platform UI</span>
          <span className="sidebar-footer-sub">React · Vite · FastAPI contract</span>
        </div>
      </aside>
    </>
  );
}
