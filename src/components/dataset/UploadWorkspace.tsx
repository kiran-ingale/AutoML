import { DragEvent, FormEvent, useRef, useState } from "react";
import type { RecentRunEntry } from "../../hooks/useRecentRuns";
import { formatRelativeTime, formatShortId } from "../../utils/format";

const MAX_DEFAULT_BYTES = 50 * 1024 * 1024; // 50 MiB backend default
const MAX_DESCRIPTION_LENGTH = 10_000;

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

type UploadWorkspaceProps = {
  busy: boolean;
  recentRuns: RecentRunEntry[];
  onSubmit: (data: FormData) => void;
  onOpen: (id: string) => void;
  onRemoveRecent: (id: string) => void;
  onClearRecent: () => void;
};

export function UploadWorkspace({
  busy,
  recentRuns,
  onSubmit,
  onOpen,
  onRemoveRecent,
  onClearRecent,
}: UploadWorkspaceProps) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [description, setDescription] = useState("");
  const [dragActive, setDragActive] = useState(false);
  const [localError, setLocalError] = useState("");
  const [sizeWarning, setSizeWarning] = useState("");

  function acceptFile(file: File | null) {
    setLocalError("");
    setSizeWarning("");
    if (!file) {
      setSelectedFile(null);
      return;
    }
    if (!file.name.toLowerCase().endsWith(".csv")) {
      setSelectedFile(null);
      setLocalError("Please choose a file with a .csv extension.");
      return;
    }
    if (file.size === 0) {
      setSelectedFile(null);
      setLocalError("The selected CSV file is empty.");
      return;
    }
    if (file.size > MAX_DEFAULT_BYTES) {
      setSizeWarning(
        `This file is ${formatBytes(file.size)}, which exceeds the default 50 MB server upload limit unless configured higher.`,
      );
    }
    setSelectedFile(file);
  }

  function handleDrop(e: DragEvent<HTMLDivElement>) {
    e.preventDefault();
    setDragActive(false);
    const file = e.dataTransfer.files?.[0] ?? null;
    acceptFile(file);
  }

  function handleSubmit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    setLocalError("");
    if (!selectedFile) {
      setLocalError("Select a .csv dataset file before uploading.");
      return;
    }
    const trimmed = description.trim();
    if (!trimmed) {
      setLocalError("Describe what the model should predict.");
      return;
    }
    const formData = new FormData();
    formData.append("file", selectedFile);
    formData.append("description", trimmed);
    onSubmit(formData);
  }

  function handleReopen(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const id = String(new FormData(e.currentTarget).get("id") ?? "").trim();
    if (id) onOpen(id);
  }

  const remaining = MAX_DESCRIPTION_LENGTH - description.length;

  return (
    <div className="dashboard-grid">
      <section className="panel-card">
        <div className="panel-head">
          <div>
            <h2>Upload Dataset &amp; Describe Task</h2>
            <p className="hint" style={{ margin: "0.25rem 0 0" }}>
              Figure 3.8 Step 1 · Sends <code>multipart/form-data</code> directly to <code>POST /runs</code>.
            </p>
          </div>
        </div>

        <form onSubmit={handleSubmit} className="upload-form" noValidate>
          <div
            className={`dropzone ${dragActive ? "active" : ""} ${selectedFile ? "has-file" : ""}`}
            onDragOver={(e) => {
              e.preventDefault();
              setDragActive(true);
            }}
            onDragLeave={() => setDragActive(false)}
            onDrop={handleDrop}
            onClick={() => inputRef.current?.click()}
            role="button"
            tabIndex={0}
            aria-label="Upload CSV dataset"
            onKeyDown={(e) => {
              if (e.key === "Enter" || e.key === " ") {
                e.preventDefault();
                inputRef.current?.click();
              }
            }}
          >
            <input
              ref={inputRef}
              name="file"
              type="file"
              accept=".csv"
              className="sr-only"
              onChange={(e) => acceptFile(e.target.files?.[0] ?? null)}
            />
            <svg
              width="32"
              height="32"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.7"
              strokeLinecap="round"
              strokeLinejoin="round"
              aria-hidden="true"
              className="dropzone-icon"
            >
              <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
              <polyline points="17 8 12 3 7 8" />
              <line x1="12" y1="3" x2="12" y2="15" />
            </svg>
            {selectedFile ? (
              <div className="dropzone-file">
                <strong>{selectedFile.name}</strong>
                <span>{formatBytes(selectedFile.size)} · Ready to upload</span>
                <button
                  type="button"
                  className="quiet small"
                  onClick={(e) => {
                    e.stopPropagation();
                    acceptFile(null);
                    if (inputRef.current) inputRef.current.value = "";
                  }}
                >
                  Change file
                </button>
              </div>
            ) : (
              <div className="dropzone-prompt">
                <strong>Drop your UTF-8 CSV here, or click to browse</strong>
                <span>Accepted format: .csv · Default server limit: 50 MB</span>
              </div>
            )}
          </div>

          {localError && (
            <p className="alert" role="alert">
              {localError}
            </p>
          )}
          {sizeWarning && (
            <p className="notice-warn" role="status">
              {sizeWarning}
            </p>
          )}

          <label>
            <div className="label-row">
              <span>What should the model predict?</span>
              <span className={`char-counter ${remaining < 200 ? "low" : ""}`}>
                {description.length.toLocaleString()} / {MAX_DESCRIPTION_LENGTH.toLocaleString()}
              </span>
            </div>
            <textarea
              name="description"
              rows={4}
              maxLength={MAX_DESCRIPTION_LENGTH}
              value={description}
              onChange={(e) => setDescription(e.target.value)}
              placeholder="Example: Predict customer churn (binary classification) from account tenure, monthly charges, and contract type. Prioritize explainability for stakeholders."
              required
            />
          </label>

          <div className="upload-actions">
            <button type="submit" disabled={busy}>
              {busy ? "Uploading & profiling…" : "Upload & profile dataset"}
            </button>
            <span className="hint">
              Profiling runs automatically on upload and computes column statistics and warnings.
            </span>
          </div>
        </form>
      </section>

      <section className="panel-card">
        <div className="panel-head">
          <h2>Reopen an Earlier Run</h2>
          {recentRuns.length > 0 && (
            <button type="button" className="quiet small" onClick={onClearRecent}>
              Clear local IDs
            </button>
          )}
        </div>
        <form onSubmit={handleReopen} className="reopen-inline-form">
          <label>
            Run ID
            <input name="id" placeholder="Enter run UUID" required />
          </label>
          <button type="submit" className="quiet" disabled={busy}>
            Open run
          </button>
        </form>
        {recentRuns.length > 0 && (
          <div className="recent-runs">
            <div className="recent-runs-header">
              <span>Recent IDs saved in this browser</span>
            </div>
            <ul className="recent-list">
              {recentRuns.map((entry) => (
                <li key={entry.id} className="recent-item">
                  <button
                    type="button"
                    className="recent-open"
                    disabled={busy}
                    title={entry.id}
                    onClick={() => onOpen(entry.id)}
                  >
                    {formatShortId(entry.id, 12)}
                  </button>
                  <span className="hint">
                    {entry.label ? `${entry.label} · ` : ""}
                    {formatRelativeTime(entry.openedAt)}
                  </span>
                  <button
                    type="button"
                    className="quiet small"
                    aria-label={`Remove ${entry.id}`}
                    onClick={() => onRemoveRecent(entry.id)}
                  >
                    Remove
                  </button>
                </li>
              ))}
            </ul>
          </div>
        )}
      </section>
    </div>
  );
}
