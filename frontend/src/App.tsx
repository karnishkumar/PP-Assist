import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { analyze, eraseSession, getHealth, recordStudyEvent, reformulate, sendQuery } from "./api/client";
import type { AnalyzeResponse, Policy, QueryResponse, ReformulationStrategy } from "./api/types";
import { ConsentGate } from "./components/ConsentGate";
import { HealthBadge } from "./components/HealthBadge";
import { HighlightedQuery } from "./components/HighlightedQuery";
import { PrivacyToggle } from "./components/PrivacyToggle";
import { ResponsePanel } from "./components/ResponsePanel";
import { RiskGauge } from "./components/RiskGauge";
import { SanitizedPreview } from "./components/SanitizedPreview";
import { SetupPanel } from "./components/SetupPanel";
import { SpanReview } from "./components/SpanReview";
import { ANALYZE_DEBOUNCE_MS, MAX_QUERY_CHARS } from "./config";
import { useDebouncedValue } from "./hooks/useDebouncedValue";
import { useRemote } from "./hooks/useRemote";
import { useStudy } from "./hooks/useStudy";
import { DEFAULT_TASK_ID, STUDY_CONSENT_VERSION, buildTaskEvent } from "./lib/study";

/**
 * One identifier for this tab's conversation.
 *
 * Kept in `sessionStorage` rather than `localStorage` on purpose. The
 * identifier is the handle on somebody's logged queries and on the pseudonym
 * mapping held for them in the server's memory; `sessionStorage` dies with the
 * tab, which is the right lifetime for a handle to personal data, whereas
 * `localStorage` would leave it lying around for whoever opens the browser
 * next.
 */
function useSessionId(): string {
  return useState(() => {
    const existing = window.sessionStorage.getItem("ppassist.session");
    if (existing !== null) return existing;
    const created = `ui-${crypto.randomUUID()}`;
    window.sessionStorage.setItem("ppassist.session", created);
    return created;
  })[0];
}

/** What one analysis produced, paired with the exact text it describes. */
interface Analysis {
  text: string;
  response: AnalyzeResponse;
}

/**
 * A completed send, paired with the query that produced it.
 *
 * `QueryResponse` deliberately does not echo the raw query back -- the client
 * typed it and already has it, and a response body is the last place a raw
 * query should be duplicated. So the raw-versus-sent comparison in the
 * transparency panel is assembled here, from this side of the boundary.
 */
interface Sent {
  rawQuery: string;
  response: QueryResponse;
}

export function App(): React.JSX.Element {
  const sessionId = useSessionId();
  const study = useStudy();

  const [text, setText] = useState("");
  const [privacyOn, setPrivacyOn] = useState(true);
  const [useSemantic, setUseSemantic] = useState(false);
  const [policy, setPolicy] = useState<Policy>({});
  const [selectedIndex, setSelectedIndex] = useState<number | null>(null);
  const [result, setResult] = useState<Sent | null>(null);
  const [sending, setSending] = useState(false);
  const [sendError, setSendError] = useState<string | null>(null);

  // Study telemetry accumulated across a task, in refs so counting a revision
  // does not re-render. See lib/study.ts for how these become an event.
  const editCount = useRef(0);
  const analysisSeen = useRef(false);
  const taskStart = useRef<number>(performance.now());

  // A counter that re-keys the health request. The setup panel bumps it after a
  // provider switch so the badge reflects the new backend without a page reload.
  const [healthEpoch, setHealthEpoch] = useState(0);
  const health = useRemote(`health:${healthEpoch}`, getHealth);

  const debouncedText = useDebouncedValue(text, ANALYZE_DEBOUNCE_MS);
  const trimmed = debouncedText.trim();

  // The analysed text is carried alongside its own result. Span offsets only
  // mean something against the string they were computed from, so pairing them
  // is what lets the highlighter render offsets against the right characters
  // instead of over whatever has been typed since.
  const analysis = useRemote<Analysis>(
    trimmed.length === 0 ? null : `analyze:${debouncedText}`,
    async (signal) => ({
      text: debouncedText,
      response: await analyze({ text: debouncedText }, signal),
    }),
  );

  const analyzedText = analysis.data?.text ?? "";
  const spans = useMemo(() => analysis.data?.response.spans ?? [], [analysis.data]);
  const risk = analysis.data?.response.risk ?? null;

  const policyKey = useMemo(() => JSON.stringify(policy), [policy]);
  const hasPolicy = Object.keys(policy).length > 0;

  // The preview runs only once an analysis has found something to rewrite. Two
  // reasons: `/reformulate` re-runs detection server-side, so gating it on a
  // finished analysis halves the detection work per typing pause; and a preview
  // built from text the highlighter is not showing would be a third version of
  // the query on screen.
  const preview = useRemote(
    privacyOn && spans.length > 0 ? `preview:${analyzedText}:${policyKey}` : null,
    (signal) =>
      reformulate(
        {
          text: analyzedText,
          // No `session_id`. A preview re-runs on every pause, and passing one
          // would mint placeholders into this conversation's mapping for text
          // the user is still editing -- growing an in-memory store of real
          // values and advancing the numbering they will see when they send.
          policy: hasPolicy ? policy : null,
        },
        signal,
      ),
  );

  const analysisStale = analysis.pending || analyzedText !== text;

  // A "revision" is a distinct query the participant got a fresh analysis for.
  // Counting analysed text rather than keystrokes coalesces typing naturally
  // (analysis is debounced) and measures what a usability study cares about:
  // did seeing the risk make them change the query? The first analysis is the
  // baseline, not a revision.
  useEffect(() => {
    if (analyzedText === "") return;
    if (!analysisSeen.current) {
      analysisSeen.current = true;
      return;
    }
    editCount.current += 1;
  }, [analyzedText]);

  // Start the task clock when the participant passes the consent gate, so
  // time-on-task does not include time spent reading the consent screen.
  useEffect(() => {
    if (study.consented) {
      taskStart.current = performance.now();
      editCount.current = 0;
      analysisSeen.current = false;
    }
  }, [study.consented]);

  const chooseStrategy = useCallback((entityType: string, strategy: ReformulationStrategy) => {
    setPolicy((current) => ({ ...current, [entityType]: strategy }));
  }, []);

  const applyAllSafe = useCallback(() => setPolicy({}), []);

  const handleSend = useCallback(async () => {
    if (text.trim().length === 0 || sending) return;
    setSending(true);
    setSendError(null);
    const startedAt = taskStart.current;
    try {
      const response = await sendQuery({
        text,
        privacy_on: privacyOn,
        use_semantic: useSemantic,
        policy: hasPolicy ? policy : null,
        session_id: sessionId,
      });
      setResult({ rawQuery: text, response });

      // Record the task, best-effort. A failed study write must never surface
      // as a failed send -- the telemetry is secondary to the tool working.
      if (study.participantId !== null) {
        try {
          await recordStudyEvent(
            buildTaskEvent({
              participantId: study.participantId,
              sessionId,
              taskId: DEFAULT_TASK_ID,
              privacyOn,
              editCount: editCount.current,
              suggestions: preview.data?.suggestions ?? [],
              policy,
              riskScore: response.risk?.score ?? null,
              timeOnTaskMs: performance.now() - startedAt,
              finalQuery: text,
            }),
          );
        } catch {
          // swallowed on purpose; see above
        }
        editCount.current = 0;
        analysisSeen.current = false;
        taskStart.current = performance.now();
      }
    } catch (cause) {
      setSendError(cause instanceof Error ? cause.message : String(cause));
    } finally {
      setSending(false);
    }
  }, [
    text,
    sending,
    privacyOn,
    useSemantic,
    hasPolicy,
    policy,
    sessionId,
    study.participantId,
    preview.data,
  ]);

  const handleErase = useCallback(async () => {
    const confirmed = window.confirm(
      "Erase this session? This deletes its logged interactions from the database on this " +
        "machine and discards the placeholder mapping held in memory. It cannot be undone.",
    );
    if (!confirmed) return;
    try {
      const response = await eraseSession(sessionId);
      setResult(null);
      setSendError(null);
      window.alert(
        `Erased ${response.deleted_rows} logged interaction(s). ` +
          `${response.mapping_dropped ? "The pseudonym mapping was discarded too." : "No mapping was held."}`,
      );
    } catch (cause) {
      setSendError(cause instanceof Error ? cause.message : String(cause));
    }
  }, [sessionId]);

  const handleWithdraw = useCallback(async () => {
    const confirmed = window.confirm(
      "Withdraw from the study? This erases every record held under your anonymous participant " +
        "code from the database on this machine. It cannot be undone, and it returns you to the " +
        "consent screen.",
    );
    if (!confirmed) return;
    await study.withdraw();
    setResult(null);
    setSendError(null);
  }, [study]);

  const semanticAvailable = health.data?.allow_raw_query_to_provider === true;

  // Every hook above runs unconditionally; the consent gate is the first thing
  // the participant sees and nothing else is rendered, or measured, until they
  // have agreed.
  if (!study.consented) {
    return (
      <ConsentGate
        onConsent={() => void study.consent(privacyOn)}
        busy={study.busy}
        error={study.error}
        consentVersion={STUDY_CONSENT_VERSION}
      />
    );
  }

  return (
    <div className="app">
      <header className="app__header">
        <div className="app__title">
          <h1>PP-Assist</h1>
          <p className="app__tagline">
            See what your query discloses before a language model does.
          </p>
        </div>
        <HealthBadge health={health.data} error={health.error} />
      </header>

      <main className="app__main">
        <div className="app__column app__column--work">
          <section className="composer">
            <label className="composer__label" htmlFor="query">
              Your query
            </label>
            <textarea
              id="query"
              className="composer__input"
              value={text}
              maxLength={MAX_QUERY_CHARS}
              rows={5}
              placeholder="Ask something. Include the details you would normally include — the point is to see what they give away."
              onChange={(event) => {
                setText(event.target.value);
                setSelectedIndex(null);
              }}
              onKeyDown={(event) => {
                if ((event.metaKey || event.ctrlKey) && event.key === "Enter") {
                  event.preventDefault();
                  void handleSend();
                }
              }}
            />
            <div className="composer__footer">
              <span className="composer__count">
                {text.length.toLocaleString()} / {MAX_QUERY_CHARS.toLocaleString()}
              </span>
              {analysis.error !== null && (
                <span className="composer__error" role="alert">
                  {analysis.error}
                </span>
              )}
            </div>
          </section>

          <HighlightedQuery
            analyzedText={analyzedText}
            spans={spans}
            risk={risk}
            selectedIndex={selectedIndex}
            onSelect={setSelectedIndex}
            stale={analysisStale}
          />

          <SpanReview
            spans={spans}
            risk={risk}
            suggestions={preview.data?.suggestions ?? []}
            policy={policy}
            onChoose={chooseStrategy}
            onApplyAllSafe={applyAllSafe}
            selectedIndex={selectedIndex}
            onSelect={setSelectedIndex}
            interactive={privacyOn}
          />
        </div>

        <div className="app__column app__column--side">
          <RiskGauge risk={risk} stale={analysisStale} />

          <PrivacyToggle privacyOn={privacyOn} onChange={setPrivacyOn} disabled={sending} />

          <SanitizedPreview
            sanitized={preview.data?.sanitized_query ?? (spans.length === 0 ? analyzedText : null)}
            mappingSize={preview.data?.mapping_size ?? 0}
            residualLeakCount={preview.data?.residual_leak_count ?? 0}
            pending={preview.pending || analysisStale}
            privacyOn={privacyOn}
            rawQuery={text}
          />

          <div className="actions">
            <button
              type="button"
              className="button button--primary"
              onClick={() => void handleSend()}
              disabled={sending || text.trim().length === 0}
            >
              {sending ? "Sending…" : privacyOn ? "Send sanitized query" : "Send unprotected query"}
            </button>
            <p className="actions__hint">
              {privacyOn
                ? "Only the sanitized text above crosses the network."
                : "Everything you typed crosses the network."}{" "}
              <kbd>⌘</kbd>/<kbd>Ctrl</kbd> + <kbd>Enter</kbd>
            </p>

            {semanticAvailable && (
              <label className="actions__semantic">
                <input
                  type="checkbox"
                  checked={useSemantic}
                  onChange={(event) => setUseSemantic(event.target.checked)}
                />
                <span>
                  Also use the semantic detection layer. It sends your <strong>raw</strong> query to{" "}
                  {health.data?.provider ?? "the provider"} <em>before</em> sanitization, so it is
                  the one control here that discloses more than it protects.
                </span>
              </label>
            )}

            <button type="button" className="button button--danger" onClick={() => void handleErase()}>
              Erase this session
            </button>
            <p className="actions__hint actions__hint--quiet">
              Session <code>{sessionId}</code>
            </p>

            <div className="actions__study">
              <p className="actions__hint actions__hint--quiet">
                Study participant <code>{study.participantId}</code>
              </p>
              <button
                type="button"
                className="button button--ghost"
                onClick={() => void handleWithdraw()}
                disabled={study.busy}
              >
                Withdraw from the study
              </button>
              {study.error !== null && (
                <p className="composer__error" role="alert">
                  {study.error}
                </p>
              )}
            </div>
          </div>

          <SetupPanel onProviderChange={() => setHealthEpoch((epoch) => epoch + 1)} />
        </div>
      </main>

      <div className="app__response">
        <ResponsePanel
          result={result?.response ?? null}
          rawQuery={result?.rawQuery ?? null}
          pending={sending}
          error={sendError}
        />
      </div>

      <footer className="app__footer">
        <p>
          Detection has known gaps and the risk weights are researcher-assigned priors, not measured
          constants. A low score is not a guarantee that a query is safe to send. See the
          project&rsquo;s limitations register.
        </p>
      </footer>
    </div>
  );
}
