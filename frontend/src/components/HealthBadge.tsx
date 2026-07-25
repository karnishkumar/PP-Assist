import type { HealthResponse } from "../api/types";

interface Props {
  health: HealthResponse | null;
  error: string | null;
}

/**
 * The running server's privacy-relevant configuration, always on screen.
 *
 * Not decoration. Whether raw text may reach a provider, and how much of a
 * query is written to disk, are the two settings that decide what a session of
 * this tool *means* — and a study should be able to read them off the running
 * process rather than trust a `.env` file nobody re-checked before the session
 * started. `GET /health` reports them for exactly this purpose.
 */
export function HealthBadge({ health, error }: Props): React.JSX.Element {
  if (error !== null) {
    return (
      <div className="health health--down" role="alert">
        <span className="health__dot" aria-hidden="true" />
        <span>API unreachable — {error}</span>
      </div>
    );
  }

  if (health === null) {
    return (
      <div className="health health--unknown">
        <span className="health__dot" aria-hidden="true" />
        <span>Connecting…</span>
      </div>
    );
  }

  const raw = health.allow_raw_query_to_provider;

  return (
    <div className="health">
      <span className="health__dot" aria-hidden="true" />
      <span className="health__item">
        <span className="health__key">backend</span>
        <span className="health__value">
          {health.provider ?? "none"}
          {health.model === null ? "" : ` · ${health.model}`}
        </span>
      </span>
      <span className={`health__item${raw ? " health__item--warn" : ""}`}>
        <span className="health__key">raw text to provider</span>
        <span className="health__value">{raw ? "allowed" : "blocked"}</span>
      </span>
      <span className="health__item">
        <span className="health__key">query logging</span>
        <span className="health__value">{health.log_raw_queries}</span>
      </span>
    </div>
  );
}
