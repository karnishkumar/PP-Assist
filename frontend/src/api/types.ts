/**
 * TypeScript mirrors of the backend's response bodies.
 *
 * These are hand-written rather than generated from the OpenAPI schema, and the
 * trade-off is worth stating. Generated types would never drift; hand-written
 * ones can. What hand-writing buys is that the wire format stays a short,
 * readable list a reviewer can hold in their head -- which is the same argument
 * `backend/schemas.py` makes for writing `QueryResponse` out field by field
 * instead of deriving it from `PipelineResult`. A generator would faithfully
 * reproduce a `mapping` field the day one appeared upstream; this file would
 * not, and `src/api/client.test.ts` asserts the client rejects a body carrying
 * one.
 *
 * Drift is caught by `tests/test_wire_contract.py` on the Python side, which
 * reads this file and checks the field names against the pydantic models --
 * including asserting that no interface here declares a `mapping`, because a
 * client type naming one would be evidence somebody meant the server to send
 * it.
 */

/** Entity labels the core models explicitly. Detectors may emit others. */
export const KNOWN_ENTITY_LABELS = [
  "PERSON",
  "EMAIL",
  "PHONE",
  "CREDIT_CARD",
  "UK_NI_NUMBER",
  "IBAN",
  "ADDRESS",
  "DATE_OF_BIRTH",
  "MEDICAL_CONDITION",
  "FINANCIAL_AMOUNT",
  "IP_ADDRESS",
  "PASSPORT",
  "ORG",
  "DATE",
] as const;

export type KnownEntityLabel = (typeof KNOWN_ENTITY_LABELS)[number];

/**
 * An entity label as it arrives on the wire.
 *
 * Deliberately `string` and not `KnownEntityLabel`. `Span.entity_type` is a free
 * string in the core precisely so a Presidio recogniser can contribute `URL` or
 * `CRYPTO` without a code change, and a union type here would make the UI throw
 * away exactly the labels nobody anticipated -- the ones most worth showing.
 */
export type EntityLabel = string;

export type RiskCategory = "low" | "medium" | "high" | "critical";

export type ReformulationStrategy =
  | "redact"
  | "pseudonymize"
  | "generalize"
  | "dp_numeric"
  | "remove"
  | "keep";

/**
 * A flagged stretch of the query.
 *
 * `start` and `end` are half-open offsets into the text exactly as submitted,
 * so `text.slice(start, end) === span.text`. The highlighter relies on that and
 * `buildSegments` verifies it rather than assuming it.
 */
export interface Span {
  text: string;
  start: number;
  end: number;
  entity_type: EntityLabel;
  detector: string;
  confidence: number;
}

export interface RiskScore {
  score: number;
  category: RiskCategory;
  /** Keyed by span index, as a string -- JSON object keys are always strings. */
  per_span_contributions: Record<string, number>;
  factors: Record<string, number>;
}

export interface HealthResponse {
  status: string;
  version: string;
  provider: string | null;
  model: string | null;
  allow_raw_query_to_provider: boolean;
  log_raw_queries: "plain" | "hash" | "omit";
  schema_version: number;
  sessions_held: number;
}

export interface AnalyzeRequest {
  text: string;
}

export interface AnalyzeResponse {
  spans: Span[];
  risk: RiskScore;
  timings_ms: Record<string, number>;
}

export interface Suggestion {
  entity_type: EntityLabel;
  start: number;
  end: number;
  original: string;
  strategy: ReformulationStrategy;
  replacement: string;
}

/** A label-to-strategy policy. Note the key is an entity *type*, not a span. */
export type Policy = Partial<Record<EntityLabel, ReformulationStrategy>>;

export interface ReformulateRequest {
  text: string;
  policy?: Policy | null;
  session_id?: string | null;
}

export interface ReformulateResponse {
  sanitized_query: string;
  suggestions: Suggestion[];
  mapping_token: string | null;
  mapping_size: number;
  residual_leak_count: number;
  risk: RiskScore;
}

export interface QueryRequest {
  text: string;
  privacy_on: boolean;
  use_semantic: boolean;
  policy?: Policy | null;
  session_id?: string | null;
}

export interface QueryResponse {
  session_id: string;
  interaction_id: number;
  privacy_on: boolean;
  semantic_used: boolean;
  spans: Span[];
  risk: RiskScore | null;
  sanitized_query: string | null;
  sent_query: string | null;
  suggestions: Suggestion[];
  mapping_token: string | null;
  mapping_size: number;
  llm_response: string | null;
  display_response: string | null;
  residual_leaks: Span[];
  blocked: boolean;
  error: string | null;
  provider: string | null;
  model: string | null;
  timings_ms: Record<string, number>;
}

export interface DeleteSessionResponse {
  session_id: string;
  deleted_rows: number;
  mapping_dropped: boolean;
}

// ---------------------------------------------------------------------------
// In-app setup
//
// So a beginner can get a real, free, local model running without a terminal.
// These drive the `SetupPanel`: read the readiness, start the Ollama server,
// stream a model download, switch the provider. No secret is ever on the wire
// -- `openai_key_present` is a boolean, and the OpenAI key is set in `.env`,
// never in the browser. See `backend/setup_api.py`.
// ---------------------------------------------------------------------------

/** The LLM backends the interface can switch between. */
export type LlmProvider = "mock" | "ollama" | "openai";

export interface SetupStatusResponse {
  provider: string;
  host_os: string;
  ollama_installed: boolean;
  ollama_server_up: boolean;
  ollama_model: string;
  ollama_model_present: boolean;
  openai_key_present: boolean;
  can_use_local: boolean;
}

export interface SetupProviderRequest {
  provider: LlmProvider;
}

/**
 * One decoded line of Ollama's pull progress.
 *
 * A frontend-only shape: the server relays Ollama's own newline-delimited JSON
 * verbatim, so there is no pydantic model to mirror. `completed`/`total` are byte
 * counts present only on the download lines; `error` is set on a failed pull.
 */
export interface PullProgress {
  status: string;
  completed?: number;
  total?: number;
  error?: string;
}

// ---------------------------------------------------------------------------
// Usability study
//
// The instrumentation for a human evaluation. A `participant_id` is an
// anonymous, interface-minted UUID that maps to no name anywhere. The
// participant's own query, if sent at all, is hashed or dropped by the server
// per `STUDY_RAW_QUERIES` -- `raw_query_mode` on the receipt reports which.
// ---------------------------------------------------------------------------

/** Which arm a task ran under. Mirrors `privacy_on`. */
export type StudyCondition = "protected" | "baseline";

/** What a study row records: enrolment, or one task attempt. */
export type StudyEventType = "consent" | "task";

/** How much of a participant's query the study log keeps. No `plain`, by design. */
export type StudyRawQueryMode = "hash" | "omit";

/** One suggestion a participant kept at its offered strategy. */
export interface AcceptedSuggestion {
  entity_type: EntityLabel;
  strategy: ReformulationStrategy;
}

export interface StudyConsentRequest {
  participant_id: string;
  consent_version: string;
  condition: StudyCondition | null;
}

export interface StudyEventRequest {
  participant_id: string;
  session_id: string;
  task_id: string;
  condition: StudyCondition;
  completed: boolean;
  edit_count: number;
  suggestions_offered: number;
  suggestions_accepted: number;
  accepted: AcceptedSuggestion[];
  risk_before_send: number | null;
  time_on_task_ms: number | null;
  consent_version: string | null;
  final_query: string | null;
}

export interface StudyEventResponse {
  event_id: number;
  participant_id: string;
  event_type: StudyEventType;
  raw_query_mode: StudyRawQueryMode;
  recorded: boolean;
}

export interface DeleteParticipantResponse {
  participant_id: string;
  deleted_rows: number;
}
