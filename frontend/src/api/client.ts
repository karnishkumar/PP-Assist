/**
 * The only module that talks to the network.
 *
 * Everything else in the interface receives already-typed objects, so there is
 * one place to look to answer "what does this UI send, and to whom" -- a
 * question a privacy tool should be able to answer by reading one file.
 *
 * Two rules this module enforces rather than documents:
 *
 * 1. **Nothing reaches a provider from here.** The client calls the local API
 *    only, and `/analyze` and `/reformulate` are the endpoints the typing path
 *    uses; both are specified never to call a model. The interface has no
 *    provider credentials and no way to obtain any.
 * 2. **A response carrying a mapping is refused, not rendered.** See
 *    {@link assertNoMapping}.
 */

import { API_BASE_URL } from "../config";
import type {
  AnalyzeRequest,
  AnalyzeResponse,
  DeleteParticipantResponse,
  DeleteSessionResponse,
  HealthResponse,
  PullProgress,
  QueryRequest,
  QueryResponse,
  ReformulateRequest,
  ReformulateResponse,
  SetupProviderRequest,
  SetupStatusResponse,
  StudyConsentRequest,
  StudyEventRequest,
  StudyEventResponse,
} from "./types";

/** An API call that did not succeed, with enough context to show the user. */
export class ApiError extends Error {
  readonly status: number;
  readonly path: string;

  constructor(message: string, status: number, path: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.path = path;
  }
}

/**
 * A response body that would break the project's headline invariant.
 *
 * Thrown rather than logged. The mapping is the lookup that turns the sanitized
 * query back into the sensitive one, and if a body ever carries one the right
 * behaviour is to stop, not to render the rest and hope nobody notices.
 */
export class MappingLeakError extends Error {
  constructor(path: string) {
    super(
      `the response from ${path} contained a placeholder mapping, which must never ` +
        `leave the machine that made it; refusing to use it`,
    );
    this.name = "MappingLeakError";
  }
}

/**
 * Refuse a body that contains a mapping anywhere inside it.
 *
 * Defence in depth, and knowingly redundant: `backend/schemas.py` writes every
 * response out field by field so that a mapping cannot reach the wire, and the
 * Python suite walks response bodies to prove it. This check exists because
 * that guarantee lives in a different repository half, maintained by different
 * edits, and the failure it guards against is silent and one-directional -- a
 * field added upstream would start disclosing, and nothing in the browser would
 * look different. Cheap insurance against the one bug that matters most.
 *
 * Detects both shapes a mapping could arrive in: a literal `mapping` key, and
 * any object keyed by a placeholder such as `[EMAIL_1]`.
 */
export function assertNoMapping(body: unknown, path: string): void {
  const seen = new Set<unknown>();

  const walk = (node: unknown): void => {
    if (node === null || typeof node !== "object") return;
    if (seen.has(node)) return;
    seen.add(node);

    if (Array.isArray(node)) {
      for (const item of node) walk(item);
      return;
    }
    for (const [key, value] of Object.entries(node)) {
      if (key === "mapping") throw new MappingLeakError(path);
      if (key.startsWith("[") && key.endsWith("]")) throw new MappingLeakError(path);
      walk(value);
    }
  };

  walk(body);
}

async function request<T>(
  path: string,
  init: Omit<RequestInit, "signal">,
  signal?: AbortSignal,
): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      ...init,
      // `null` rather than a missing key: `exactOptionalPropertyTypes` treats an
      // explicit `undefined` as a distinct value from an absent property, and
      // `RequestInit.signal` accepts `null` for "no signal".
      signal: signal ?? null,
      headers: { "Content-Type": "application/json", ...init.headers },
    });
  } catch (cause) {
    // An aborted request is a normal part of debouncing -- the caller replaced
    // it with a newer one -- so it is re-thrown untouched for the caller to
    // recognise, rather than dressed up as a failure the user should see.
    if (cause instanceof DOMException && cause.name === "AbortError") throw cause;
    throw new ApiError(
      `cannot reach the PP-Assist API at ${API_BASE_URL}. Is scripts/run_backend.sh running?`,
      0,
      path,
    );
  }

  if (!response.ok) {
    throw new ApiError(await describeFailure(response), response.status, path);
  }

  const body: unknown = await response.json();
  assertNoMapping(body, path);
  return body as T;
}

/** Turn a failure response into one line, without assuming it is JSON. */
async function describeFailure(response: Response): Promise<string> {
  try {
    const body: unknown = await response.json();
    if (body !== null && typeof body === "object" && "detail" in body) {
      const detail = (body as { detail: unknown }).detail;
      if (typeof detail === "string") return detail;
      return JSON.stringify(detail);
    }
  } catch {
    // Not JSON. The status line is all there is to report.
  }
  return `${response.status} ${response.statusText}`;
}

function post<T>(path: string, payload: unknown, signal?: AbortSignal): Promise<T> {
  return request<T>(path, { method: "POST", body: JSON.stringify(payload) }, signal);
}

/** Liveness, and the settings that decide what a session of this server means. */
export function getHealth(signal?: AbortSignal): Promise<HealthResponse> {
  return request<HealthResponse>("/health", { method: "GET" }, signal);
}

/**
 * Detect and score. Reaches no provider and writes no log row.
 *
 * The call the interface makes while the user is typing.
 */
export function analyze(payload: AnalyzeRequest, signal?: AbortSignal): Promise<AnalyzeResponse> {
  return post<AnalyzeResponse>("/analyze", payload, signal);
}

/**
 * Sanitize and return the rewrites for review. Still reaches no provider.
 *
 * Callers driving a live preview must omit `session_id`. Passing one makes the
 * server mint placeholders in that conversation's mapping, which for a preview
 * that re-runs on every pause would fill it with entries for text the user is
 * still editing -- growing an in-memory store of real personal values, and
 * advancing the placeholder numbering the user will see when they actually
 * send. `usePreview` omits it; `sendQuery` is where the session mapping is
 * meant to grow.
 */
export function reformulate(
  payload: ReformulateRequest,
  signal?: AbortSignal,
): Promise<ReformulateResponse> {
  return post<ReformulateResponse>("/reformulate", payload, signal);
}

/** The whole pipeline. The only call that reaches a provider or logs a row. */
export function sendQuery(payload: QueryRequest, signal?: AbortSignal): Promise<QueryResponse> {
  return post<QueryResponse>("/query", payload, signal);
}

/** Erase a session: its logged rows and its in-memory mapping. */
export function eraseSession(
  sessionId: string,
  signal?: AbortSignal,
): Promise<DeleteSessionResponse> {
  return request<DeleteSessionResponse>(
    `/session/${encodeURIComponent(sessionId)}`,
    { method: "DELETE" },
    signal,
  );
}

/**
 * Record a participant's consent to the usability study.
 *
 * Reaches no provider. It is enrolment: the interface gates everything else
 * behind a successful call, so nothing is analysed or sent for a participant
 * who has not consented.
 */
export function recordConsent(
  payload: StudyConsentRequest,
  signal?: AbortSignal,
): Promise<StudyEventResponse> {
  return post<StudyEventResponse>("/study/consent", payload, signal);
}

/**
 * Record one task's behavioural telemetry.
 *
 * Every field is measured locally; the server records what it is given. Any
 * `final_query` is hashed or dropped server-side per `STUDY_RAW_QUERIES` and is
 * never stored verbatim.
 */
export function recordStudyEvent(
  payload: StudyEventRequest,
  signal?: AbortSignal,
): Promise<StudyEventResponse> {
  return post<StudyEventResponse>("/study/event", payload, signal);
}

/** Withdraw a participant: erase every study row keyed by their id. */
export function eraseParticipant(
  participantId: string,
  signal?: AbortSignal,
): Promise<DeleteParticipantResponse> {
  return request<DeleteParticipantResponse>(
    `/participant/${encodeURIComponent(participantId)}`,
    { method: "DELETE" },
    signal,
  );
}

// ---------------------------------------------------------------------------
// In-app setup
//
// The browser-side of `backend/setup_api.py`, so a beginner can get a local
// model going without a terminal. Every call reaches only the local API; none
// contacts a provider, and none carries a secret.
// ---------------------------------------------------------------------------

/** Current provider and local-Ollama readiness. Safe to poll while a panel is open. */
export function getSetupStatus(signal?: AbortSignal): Promise<SetupStatusResponse> {
  return request<SetupStatusResponse>("/setup/status", { method: "GET" }, signal);
}

/** Start the local Ollama server if it is not already running, and re-report status. */
export function startOllamaServer(signal?: AbortSignal): Promise<SetupStatusResponse> {
  return request<SetupStatusResponse>("/setup/ollama/serve", { method: "POST" }, signal);
}

/** Switch the LLM provider and persist it. `openai` is refused unless a key is in `.env`. */
export function setProvider(
  payload: SetupProviderRequest,
  signal?: AbortSignal,
): Promise<SetupStatusResponse> {
  return post<SetupStatusResponse>("/setup/provider", payload, signal);
}

/**
 * Download the configured model, invoking `onProgress` for each progress line.
 *
 * Kept in this module so the "one place touches the network" rule still holds
 * for the streaming case. The response is a Server-Sent Events stream relaying
 * Ollama's own newline-delimited JSON; this reads the body incrementally and
 * hands each decoded line to the caller, so a slow multi-gigabyte pull renders a
 * live progress bar instead of blocking. Resolves when the stream ends.
 */
export async function pullOllamaModel(
  onProgress: (progress: PullProgress) => void,
  signal?: AbortSignal,
): Promise<void> {
  const path = "/setup/ollama/pull";
  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: signal ?? null,
    });
  } catch (cause) {
    if (cause instanceof DOMException && cause.name === "AbortError") throw cause;
    throw new ApiError(
      `cannot reach the PP-Assist API at ${API_BASE_URL}. Is the backend running?`,
      0,
      path,
    );
  }

  if (!response.ok) {
    throw new ApiError(await describeFailure(response), response.status, path);
  }
  if (response.body === null) return;

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      // SSE frames are separated by a blank line; process each complete one.
      let boundary = buffer.indexOf("\n\n");
      while (boundary !== -1) {
        const frame = buffer.slice(0, boundary);
        buffer = buffer.slice(boundary + 2);
        const progress = parseSseFrame(frame);
        if (progress !== null) onProgress(progress);
        boundary = buffer.indexOf("\n\n");
      }
    }
  } finally {
    reader.releaseLock();
  }
}

/**
 * Decode one SSE frame into a progress object, or `null` for a non-data frame.
 *
 * The server's terminal `done` event carries `data: {}`, which has no `status`
 * and is deliberately dropped here so a caller only ever sees real progress.
 */
function parseSseFrame(frame: string): PullProgress | null {
  const data = frame
    .split("\n")
    .filter((line) => line.startsWith("data:"))
    .map((line) => line.slice("data:".length).trim())
    .join("");
  if (data === "" || data === "{}") return null;
  try {
    const parsed: unknown = JSON.parse(data);
    if (parsed !== null && typeof parsed === "object" && "status" in parsed) {
      return parsed as PullProgress;
    }
  } catch {
    // A partial or malformed frame is skipped rather than thrown; the next
    // read will carry a complete one.
  }
  return null;
}
