import { useMemo, useState } from "react";
import type { DatasetColumnProfile } from "../../api/types";

type SortKey = "name" | "dtype" | "missing_percent" | "missing_count" | "cardinality";
type SortDir = "asc" | "desc";

type ColumnProfileTableProps = {
  columns: DatasetColumnProfile[];
  highlightedColumn?: string;
  highlightLabel?: string;
};

export function ColumnProfileTable({
  columns,
  highlightedColumn,
  highlightLabel = "Target guess",
}: ColumnProfileTableProps) {
  const [query, setQuery] = useState("");
  const [sortKey, setSortKey] = useState<SortKey>("name");
  const [sortDir, setSortDir] = useState<SortDir>("asc");

  function toggleSort(key: SortKey) {
    if (sortKey === key) {
      setSortDir((prev) => (prev === "asc" ? "desc" : "asc"));
    } else {
      setSortKey(key);
      setSortDir(key === "name" || key === "dtype" ? "asc" : "desc");
    }
  }

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    const list = q
      ? columns.filter(
          (col) =>
            col.name.toLowerCase().includes(q) || col.dtype.toLowerCase().includes(q),
        )
      : [...columns];

    list.sort((a, b) => {
      const mul = sortDir === "asc" ? 1 : -1;
      if (sortKey === "name" || sortKey === "dtype") {
        return a[sortKey].localeCompare(b[sortKey]) * mul;
      }
      return (a[sortKey] - b[sortKey]) * mul;
    });
    return list;
  }, [columns, query, sortKey, sortDir]);

  const sortArrow = (key: SortKey) => {
    if (sortKey !== key) return "";
    return sortDir === "asc" ? " ↑" : " ↓";
  };

  return (
    <div className="col-profile-wrap">
      <div className="col-toolbar">
        <input
          type="search"
          className="col-search"
          placeholder="Search column name or dtype…"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          aria-label="Search columns"
        />
        <span className="hint">
          Showing {filtered.length} of {columns.length} columns
        </span>
      </div>

      <div className="scroll">
        <table>
          <thead>
            <tr>
              <th>
                <button type="button" className="sort-btn" onClick={() => toggleSort("name")}>
                  Column{sortArrow("name")}
                </button>
              </th>
              <th>
                <button type="button" className="sort-btn" onClick={() => toggleSort("dtype")}>
                  Data type{sortArrow("dtype")}
                </button>
              </th>
              <th>
                <button
                  type="button"
                  className="sort-btn"
                  onClick={() => toggleSort("missing_percent")}
                >
                  Missing %{sortArrow("missing_percent")}
                </button>
              </th>
              <th>
                <button
                  type="button"
                  className="sort-btn"
                  onClick={() => toggleSort("missing_count")}
                >
                  Missing count{sortArrow("missing_count")}
                </button>
              </th>
              <th>
                <button
                  type="button"
                  className="sort-btn"
                  onClick={() => toggleSort("cardinality")}
                >
                  Unique values{sortArrow("cardinality")}
                </button>
              </th>
            </tr>
          </thead>
          <tbody>
            {filtered.length === 0 ? (
              <tr>
                <td colSpan={5} className="empty-cell">
                  No columns match &ldquo;{query}&rdquo;.
                </td>
              </tr>
            ) : (
              filtered.map((col) => {
                const isTarget = col.name === highlightedColumn;
                const barTone =
                  col.missing_percent >= 30
                    ? "high"
                    : col.missing_percent > 0
                      ? "mid"
                      : "none";
                return (
                  <tr key={col.name} className={isTarget ? "pick" : ""}>
                    <td>
                      <span className="col-name">{col.name}</span>
                      {isTarget && <span className="target-chip">{highlightLabel}</span>}
                    </td>
                    <td>
                      <span className="dtype-chip">{col.dtype}</span>
                    </td>
                    <td>
                      <div className="missing-cell">
                        <div className="missing-bar-track" aria-hidden="true">
                          <div
                            className={`missing-bar-fill ${barTone}`}
                            style={{ width: `${Math.min(Math.max(col.missing_percent, 0), 100)}%` }}
                          />
                        </div>
                        <span>{col.missing_percent.toFixed(2)}%</span>
                      </div>
                    </td>
                    <td>{col.missing_count.toLocaleString()}</td>
                    <td>{col.cardinality.toLocaleString()}</td>
                  </tr>
                );
              })
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}
