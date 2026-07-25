import type { QueryResponse } from "../api/types";
import { describeEntity } from "../lib/entities";
import { displayScore, presentCategory } from "../lib/risk";
import { strategyLabel } from "../lib/strategies";

interface Props {
  result: QueryResponse | null;
  /**
   * The query as typed.
   *
   * Supplied by the caller rather than read off `result`, because
   * `QueryResponse` does not echo the raw query back and should not: the client
   * typed it and already holds it, and a response body is the last place to
   * duplicate one. Without it this panel could only compare the sanitized query
   * against itself, which would make the transparency claim circular.
   */
  rawQuery: string | null;
  pending: boolean;
  error: string | null;
}

/**
 * The answer, and an expandable account of what was done to get it.
 *
 * Two things here are non-negotiable for a dissertation demo.
 *
 * A **mock run is labelled as one, prominently.** `LLM_PROVIDER=mock` returns
 * canned strings; a screenshot of this panel with a plausible-looking answer
 * and no marking is exactly how a mock number ends up quoted as evidence about
 * a model. The backend marks it four ways over; this is the fifth, and it is
 * placed above the answer rather than beside it.
 *
 * The **raw and the sent query are shown side by side.** The panel's purpose is
 * to let a participant check the tool's claim rather than take it, so the
 * comparison it invites has to be the honest one: what you typed against what
 * actually left the machine.
 */
export function ResponsePanel({ result, rawQuery, pending, error }: Props): React.JSX.Element {
  if (pending) {
    return (
      <section className="response response--pending" aria-busy="true">
        <p>Sending…</p>
      </section>
    );
  }

  if (error !== null) {
    return (
      <section className="response response--error" role="alert">
        <h2 className="response__heading">The request failed</h2>
        <p>{error}</p>
      </section>
    );
  }

  if (result === null) {
    return (
      <section className="response response--idle">
        <p className="response__idle-text">
          Nothing sent yet. Review what is highlighted, choose how each value should be handled,
          then send.
        </p>
      </section>
    );
  }

  const isMock = result.provider === "mock";
  const answer = result.display_response ?? result.llm_response;

  return (
    <section className="response">
      {isMock && (
        <p className="response__mock" role="note">
          <strong>Canned backend.</strong> <code>LLM_PROVIDER=mock</code> is set, so no model was
          called and the text below is a fixed string. It shows the plumbing works. It is not
          evidence about any model&rsquo;s behaviour and must never be reported as such.
        </p>
      )}

      {result.blocked && (
        <p className="response__blocked" role="alert">
          <strong>Not sent.</strong> A detected value still appeared in the sanitized query, so
          PP-Assist declined to send it. This is a refusal, not a failure.
        </p>
      )}

      {result.error !== null && (
        <p className="response__error" role="alert">
          <strong>No answer.</strong> {result.error}
        </p>
      )}

      {answer !== null && (
        <>
          <h2 className="response__heading">Answer</h2>
          <p className="response__text">{answer}</p>
          {result.mapping_size > 0 && answer !== result.llm_response && (
            <p className="response__rehydrated">
              Your own values were put back into this answer on this machine. The provider saw only
              the placeholders.
            </p>
          )}
        </>
      )}

      <details className="protection">
        <summary className="protection__summary">What was protected</summary>

        <div className="protection__grid">
          <section className="protection__block">
            <h3>Risk of what you typed</h3>
            {result.risk === null ? (
              <p>Not scored.</p>
            ) : (
              <p className={`protection__risk protection__risk--${result.risk.category}`}>
                <strong>{displayScore(result.risk.score)}</strong> / 100 ·{" "}
                {presentCategory(result.risk.category).label}
              </p>
            )}
          </section>

          <section className="protection__block">
            <h3>Condition</h3>
            <p>
              {result.privacy_on ? "Protected — sanitized before sending." : "Baseline — sent as typed."}
              {result.semantic_used && " The semantic detection layer read the raw query."}
            </p>
          </section>

          <section className="protection__block protection__block--wide">
            <h3>What you typed, and what was sent</h3>
            <dl className="protection__diff">
              <dt>What you typed</dt>
              <dd>
                <code className="protection__raw">{rawQuery ?? "— unavailable —"}</code>
              </dd>
              <dt>Sanitized query</dt>
              <dd>
                <code>{result.sanitized_query ?? "— not sanitized in this condition —"}</code>
              </dd>
              <dt>Actually sent to {result.provider ?? "nobody"}</dt>
              <dd>
                <code>{result.sent_query ?? "— nothing was sent —"}</code>
              </dd>
            </dl>
            {!result.privacy_on && rawQuery !== null && (
              <p className="protection__baseline-note">
                In the baseline condition these are the same text. That is the point of the
                control arm, not a display error.
              </p>
            )}
          </section>

          <section className="protection__block protection__block--wide">
            <h3>
              Values found <span className="protection__count">{result.spans.length}</span>
            </h3>
            {result.spans.length === 0 ? (
              <p>None.</p>
            ) : (
              <ul className="protection__spans">
                {result.spans.map((span, index) => {
                  const descriptor = describeEntity(span.entity_type);
                  const applied = result.suggestions.find(
                    (s) => s.start === span.start && s.end === span.end,
                  );
                  return (
                    <li key={`${span.start}:${span.end}`}>
                      <span className={`dot dot--${descriptor.family}`} aria-hidden="true" />
                      <span className="protection__span-type">{descriptor.label}</span>
                      <code className="protection__span-text">{span.text}</code>
                      <span className="protection__span-arrow" aria-hidden="true">
                        →
                      </span>
                      <span className="protection__span-strategy">
                        {applied === undefined ? "kept" : strategyLabel(applied.strategy)}
                      </span>
                      {result.risk?.per_span_contributions[String(index)] !== undefined && (
                        <span className="protection__span-score">
                          +{result.risk.per_span_contributions[String(index)]?.toFixed(1)}
                        </span>
                      )}
                    </li>
                  );
                })}
              </ul>
            )}
          </section>

          <section className="protection__block protection__block--wide">
            <h3>Where the time went</h3>
            <ul className="protection__timings">
              {Object.entries(result.timings_ms).map(([stage, ms]) => (
                <li key={stage}>
                  <span>{stage}</span>
                  <span>{ms.toFixed(1)} ms</span>
                </li>
              ))}
            </ul>
            <p className="protection__note">
              Measured in the API process. A stage that did not run is absent rather than zero.
            </p>
          </section>

          <section className="protection__block protection__block--wide">
            <h3>Record</h3>
            <p>
              Logged as interaction <code>#{result.interaction_id}</code> in session{" "}
              <code>{result.session_id}</code>. The placeholder mapping is <strong>not</strong> in
              that record and is not in this response — {result.mapping_size} value
              {result.mapping_size === 1 ? "" : "s"} are held in the server&rsquo;s memory on this
              machine only. Use &ldquo;Erase this session&rdquo; to delete both.
            </p>
          </section>
        </div>
      </details>
    </section>
  );
}
