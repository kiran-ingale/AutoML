import { useCallback, useEffect, useRef, useState } from "react";
import { ApiError } from "../api/client";
import { getRun } from "../api/endpoints";
import type { RunRead } from "../api/types";
import { formatErrorMessage } from "../utils/format";

export type PollingOptions = {
  baseIntervalMs?: number;
  maxIntervalMs?: number;
  maxRetries?: number;
};

export type PollingState = {
  isPolling: boolean;
  isRetrying: boolean;
  error: string;
  retryCount: number;
  exhausted: boolean;
  lastUpdatedAt: number | null;
  retryNow: () => void;
};

const DEFAULT_BASE_MS = 2500;
const DEFAULT_MAX_MS = 15000;
const DEFAULT_MAX_RETRIES = 5;

/**
 * Checks whether a run is actively queued/running a training job.
 * A freshly uploaded run also has status "queued" but has no training_config.
 */
export function isRunTraining(run: RunRead | null): boolean {
  return !!run?.training_config && (run.status === "queued" || run.status === "running");
}

export function useRunPolling(
  run: RunRead | null,
  onUpdate: (next: RunRead) => void,
  options: PollingOptions = {},
): PollingState {
  const baseIntervalMs = options.baseIntervalMs ?? DEFAULT_BASE_MS;
  const maxIntervalMs = options.maxIntervalMs ?? DEFAULT_MAX_MS;
  const maxRetries = options.maxRetries ?? DEFAULT_MAX_RETRIES;

  const active = isRunTraining(run);
  const runId = run?.id ?? null;

  const [error, setError] = useState("");
  const [retryCount, setRetryCount] = useState(0);
  const [exhausted, setExhausted] = useState(false);
  const [lastUpdatedAt, setLastUpdatedAt] = useState<number | null>(null);
  const [manualTick, setManualTick] = useState(0);

  const onUpdateRef = useRef(onUpdate);
  onUpdateRef.current = onUpdate;

  // Reset transient error state when switching runs or when training ends.
  useEffect(() => {
    setError("");
    setRetryCount(0);
    setExhausted(false);
  }, [runId, active]);

  const retryNow = useCallback(() => {
    setError("");
    setRetryCount(0);
    setExhausted(false);
    setManualTick((t) => t + 1);
  }, []);

  useEffect(() => {
    if (!active || !runId || exhausted) return;

    let cancelled = false;
    const controller = new AbortController();
    const delay =
      manualTick > 0 && retryCount === 0
        ? 0
        : Math.min(baseIntervalMs * Math.pow(2, retryCount), maxIntervalMs);

    const timer = window.setTimeout(async () => {
      try {
        const next = await getRun(runId, controller.signal);
        if (cancelled) return;
        setError("");
        setRetryCount(0);
        setExhausted(false);
        setLastUpdatedAt(Date.now());
        onUpdateRef.current(next);
      } catch (err) {
        if (cancelled) return;
        if (err instanceof DOMException && err.name === "AbortError") return;

        const message = formatErrorMessage(err);
        if (err instanceof ApiError && err.isPermanentForPolling) {
          setError(`${message} Polling stopped.`);
          setExhausted(true);
          return;
        }

        setRetryCount((prev) => {
          const nextCount = prev + 1;
          if (nextCount >= maxRetries) {
            setError(`${message} Polling paused after ${maxRetries} failed attempts.`);
            setExhausted(true);
          } else {
            const nextDelaySec = Math.round(
              Math.min(baseIntervalMs * Math.pow(2, nextCount), maxIntervalMs) / 1000,
            );
            setError(`${message} Retrying in ${nextDelaySec}s (${nextCount}/${maxRetries})…`);
          }
          return nextCount;
        });
      }
    }, delay);

    return () => {
      cancelled = true;
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [active, runId, exhausted, retryCount, lastUpdatedAt, manualTick, baseIntervalMs, maxIntervalMs, maxRetries]);

  return {
    isPolling: active && !exhausted,
    isRetrying: active && retryCount > 0 && !exhausted,
    error,
    retryCount,
    exhausted,
    lastUpdatedAt,
    retryNow,
  };
}
