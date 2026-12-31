import { api } from "./client";
import type {
  EvaluationRead,
  HealthResponse,
  RunArtifactRead,
  RunRead,
  TrainingRequest,
} from "./types";

const encodeRunId = (runId: string) => encodeURIComponent(runId.trim());

export const getHealth = (signal?: AbortSignal) =>
  api<HealthResponse>("/health", { signal });

export const getReady = (signal?: AbortSignal) =>
  api<HealthResponse>("/ready", { signal });

export const createRun = (formData: FormData, signal?: AbortSignal) =>
  api<RunRead>("/runs", { method: "POST", body: formData, signal });

export const getRun = (runId: string, signal?: AbortSignal) =>
  api<RunRead>(`/runs/${encodeRunId(runId)}`, { signal });

export const startTraining = (
  runId: string,
  request: TrainingRequest,
  signal?: AbortSignal,
) =>
  api<RunRead>(`/runs/${encodeRunId(runId)}/train`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(request),
    signal,
  });

export const getEvaluation = (runId: string, signal?: AbortSignal) =>
  api<EvaluationRead>(`/runs/${encodeRunId(runId)}/evaluation`, { signal });

export const getArtifacts = (runId: string, signal?: AbortSignal) =>
  api<RunArtifactRead[]>(`/runs/${encodeRunId(runId)}/artifacts`, { signal });
