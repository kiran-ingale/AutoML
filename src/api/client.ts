const rawBase = (import.meta.env.VITE_API_BASE_URL as string | undefined)?.trim();
export const API_BASE_URL = (rawBase || "/api").replace(/\/+$/, "");

type ValidationErrorItem = {
  loc?: (string | number)[];
  msg?: string;
  type?: string;
};

export class ApiError extends Error {
  readonly status: number;
  readonly detail: unknown;

  constructor(message: string, status: number, detail?: unknown) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }

  get isClientError(): boolean {
    return this.status >= 400 && this.status < 500;
  }

  get isPermanentForPolling(): boolean {
    return this.status === 404 || this.status === 422 || this.status === 400;
  }
}

export function formatErrorDetail(detail: unknown, status: number): string {
  if (typeof detail === "string" && detail.trim().length > 0) {
    return detail;
  }
  if (Array.isArray(detail)) {
    const formatted = detail
      .map((item) => {
        const entry = item as ValidationErrorItem;
        const field = Array.isArray(entry.loc) ? entry.loc.at(-1) : undefined;
        const msg = entry.msg ?? "Invalid value";
        return field !== undefined ? `${String(field)}: ${msg}` : msg;
      })
      .join("; ");
    if (formatted) return formatted;
  }
  if (status === 0) {
    return "Cannot reach the API server. Check that the backend is running.";
  }
  return `Request failed (${status}). Check that the backend is running.`;
}

export async function api<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_BASE_URL}${path}`, init);
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") {
      throw err;
    }
    throw new ApiError(
      "Network error: unable to reach the backend API.",
      0,
      err instanceof Error ? err.message : String(err),
    );
  }

  const body = await res.json().catch(() => null);
  if (!res.ok) {
    const detail = body && typeof body === "object" && "detail" in body
      ? (body as { detail: unknown }).detail
      : undefined;
    throw new ApiError(formatErrorDetail(detail, res.status), res.status, detail);
  }
  return body as T;
}
