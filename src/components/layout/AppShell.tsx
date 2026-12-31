import { ReactNode, useState } from "react";
import type { RunRead } from "../../api/types";
import type { ViewId } from "../../app/views";
import type { BackendHealthState } from "../../hooks/useBackendHealth";
import type { RecentRunEntry } from "../../hooks/useRecentRuns";
import { Sidebar } from "./Sidebar";
import { TopBar } from "./TopBar";

type AppShellProps = {
  activeView: ViewId;
  run: RunRead | null;
  training: boolean;
  busy: boolean;
  health: BackendHealthState;
  recentRuns: RecentRunEntry[];
  onSelectView: (view: ViewId) => void;
  onOpenRecent: (id: string) => void;
  onNewRun: () => void;
  children: ReactNode;
};

export function AppShell({
  activeView,
  run,
  training,
  busy,
  health,
  recentRuns,
  onSelectView,
  onOpenRecent,
  onNewRun,
  children,
}: AppShellProps) {
  const [mobileOpen, setMobileOpen] = useState(false);

  return (
    <div className="app-shell">
      <Sidebar
        activeView={activeView}
        activeRunId={run?.id ?? null}
        mobileOpen={mobileOpen}
        recentRuns={recentRuns}
        busy={busy}
        onSelectView={onSelectView}
        onCloseMobile={() => setMobileOpen(false)}
        onOpenRecent={onOpenRecent}
      />
      <div className="app-main-col">
        <TopBar
          activeView={activeView}
          run={run}
          training={training}
          health={health}
          onOpenMobileMenu={() => setMobileOpen(true)}
          onNewRun={onNewRun}
        />
        <main className="app-content">{children}</main>
      </div>
    </div>
  );
}
