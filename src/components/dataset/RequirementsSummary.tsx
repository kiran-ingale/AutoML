import { formatLabel } from "../../utils/format";

type RequirementsSummaryProps = {
  rawText?: string | null;
  parsed?: Record<string, unknown> | null;
};

function renderValue(value: unknown): string {
  if (value === null || value === undefined) return "—";
  if (typeof value === "string" || typeof value === "number" || typeof value === "boolean") {
    return String(value);
  }
  return JSON.stringify(value);
}

export function RequirementsSummary({ rawText, parsed }: RequirementsSummaryProps) {
  const hasParsed = !!parsed && Object.keys(parsed).length > 0;

  return (
    <section className="panel-card">
      <div className="panel-head">
        <div>
          <h2>Requirements Summary</h2>
          <span className="hint">Figure 3.9 · NLP Module input &amp; parsed output</span>
        </div>
      </div>

      <div className="req-grid">
        <div className="req-block">
          <h3>Original task description</h3>
          {rawText && rawText.trim().length > 0 ? (
            <p className="req-text">{rawText}</p>
          ) : (
            <p className="hint">No task description was returned for this run.</p>
          )}
        </div>

        <div className="req-block">
          <h3>Parsed requirements</h3>
          {hasParsed ? (
            <dl className="req-dl">
              {Object.entries(parsed).map(([key, value]) => (
                <div key={key}>
                  <dt>{formatLabel(key)}</dt>
                  <dd>{renderValue(value)}</dd>
                </div>
              ))}
            </dl>
          ) : (
            <div className="empty-inline">
              No parsed requirements returned by the backend (<code>parsed_requirements</code> is{" "}
              <code>null</code>). NLP extraction output will appear here once populated server-side.
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
