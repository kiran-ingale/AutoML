import { useCallback, useState } from "react";

export type RecentRunEntry = {
  id: string;
  label?: string;
  openedAt: number;
};

const STORAGE_KEY = "adaptive_automl.recent_runs.v1";
const MAX_RECENT_RUNS = 8;

function readStorage(): RecentRunEntry[] {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed
      .filter(
        (item): item is RecentRunEntry =>
          !!item &&
          typeof item === "object" &&
          typeof (item as RecentRunEntry).id === "string" &&
          (item as RecentRunEntry).id.trim().length > 0 &&
          typeof (item as RecentRunEntry).openedAt === "number",
      )
      .slice(0, MAX_RECENT_RUNS);
  } catch {
    return [];
  }
}

function writeStorage(entries: RecentRunEntry[]): void {
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(entries));
  } catch {
    // Ignore storage quota or privacy-mode failures.
  }
}

export function useRecentRuns() {
  const [recentRuns, setRecentRuns] = useState<RecentRunEntry[]>(() => readStorage());

  const addRecentRun = useCallback((id: string, label?: string) => {
    const trimmed = id.trim();
    if (!trimmed) return;
    setRecentRuns((prev) => {
      const next: RecentRunEntry[] = [
        { id: trimmed, label, openedAt: Date.now() },
        ...prev.filter((item) => item.id !== trimmed),
      ].slice(0, MAX_RECENT_RUNS);
      writeStorage(next);
      return next;
    });
  }, []);

  const removeRecentRun = useCallback((id: string) => {
    setRecentRuns((prev) => {
      const next = prev.filter((item) => item.id !== id);
      writeStorage(next);
      return next;
    });
  }, []);

  const clearRecentRuns = useCallback(() => {
    setRecentRuns([]);
    writeStorage([]);
  }, []);

  return { recentRuns, addRecentRun, removeRecentRun, clearRecentRuns };
}
