import { useCallback, useEffect, useState } from "react";
import { getHealth, getReady } from "../api/endpoints";
import { formatErrorMessage } from "../utils/format";

export type BackendHealthStatus = "checking" | "ready" | "degraded" | "offline";

export type BackendHealthState = {
  status: BackendHealthStatus;
  detail: string;
  checkedAt: number | null;
  refresh: () => void;
};

const POLL_INTERVAL_MS = 30_000;

export function useBackendHealth(): BackendHealthState {
  const [status, setStatus] = useState<BackendHealthStatus>("checking");
  const [detail, setDetail] = useState("Checking API status…");
  const [checkedAt, setCheckedAt] = useState<number | null>(null);
  const [tick, setTick] = useState(0);

  const refresh = useCallback(() => {
    setTick((n) => n + 1);
  }, []);

  useEffect(() => {
    let cancelled = false;
    const controller = new AbortController();

    async function probe() {
      try {
        await getHealth(controller.signal);
      } catch (err) {
        if (cancelled || (err instanceof DOMException && err.name === "AbortError")) return;
        setStatus("offline");
        setDetail(formatErrorMessage(err));
        setCheckedAt(Date.now());
        return;
      }

      try {
        await getReady(controller.signal);
        if (cancelled) return;
        setStatus("ready");
        setDetail("API and database are ready.");
        setCheckedAt(Date.now());
      } catch (err) {
        if (cancelled || (err instanceof DOMException && err.name === "AbortError")) return;
        setStatus("degraded");
        setDetail(`API is up, but database is not ready: ${formatErrorMessage(err)}`);
        setCheckedAt(Date.now());
      }
    }

    void probe();
    const timer = window.setInterval(() => {
      void probe();
    }, POLL_INTERVAL_MS);

    return () => {
      cancelled = true;
      window.clearInterval(timer);
      controller.abort();
    };
  }, [tick]);

  return { status, detail, checkedAt, refresh };
}
