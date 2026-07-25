/**
 * The usability study's client-side logic, with no React in it.
 *
 * Everything here is a pure function or a thin wrapper over `localStorage`, so
 * the parts worth getting right -- how a participant is enrolled, how "accepted
 * a suggestion" is defined, what a task event contains -- are testable without
 * rendering anything. The React surface (`hooks/useStudy`, `components/ConsentGate`)
 * is deliberately thin on top of this.
 *
 * Anonymity is a property of this file: a `participant_id` is a random UUID that
 * this project maps to no name, email or account. It is kept in `localStorage`
 * rather than `sessionStorage` -- unlike the conversation's session id -- because
 * a participant works across page reloads and their enrolment must survive one,
 * whereas a session handle to logged queries should die with the tab.
 */

import type {
  AcceptedSuggestion,
  Policy,
  ReformulationStrategy,
  StudyCondition,
  StudyEventRequest,
  Suggestion,
} from "../api/types";

/**
 * Which consent text the participant is agreeing to.
 *
 * Bumped whenever the wording in `ConsentGate` changes in a way that would need
 * fresh consent. A stored enrolment at a different version is treated as not
 * consented, so the gate reappears rather than a participant being held to text
 * they never saw.
 */
export const STUDY_CONSENT_VERSION = "2026-07-22.v1";

/**
 * The task id recorded when the interface is used free-form.
 *
 * A scripted study would assign one id per task; this single default is what a
 * walkthrough or an unstructured session records against. It is a study-design
 * placeholder, not a measured constant.
 */
export const DEFAULT_TASK_ID = "freeform";

/** `localStorage` key holding the enrolment. */
const ENROLMENT_KEY = "ppassist.study.participant";

/** One participant's enrolment, as persisted locally. */
export interface ParticipantEnrolment {
  participantId: string;
  consentVersion: string;
}

/** Mint a fresh anonymous participant id. Maps to no real identity. */
export function newParticipantId(): string {
  return `p-${crypto.randomUUID()}`;
}

/**
 * The study condition implied by the privacy toggle.
 *
 * `protected` is the tool sanitising before sending; `baseline` is the control
 * arm that sends the raw query. This is the one place the toggle's boolean is
 * given the study's vocabulary, so a screen and a logged row cannot disagree.
 */
export function conditionFor(privacyOn: boolean): StudyCondition {
  return privacyOn ? "protected" : "baseline";
}

/** Read the stored enrolment, or `null` if there is none or it is unreadable. */
export function loadEnrolment(storage: Storage = window.localStorage): ParticipantEnrolment | null {
  const raw = storage.getItem(ENROLMENT_KEY);
  if (raw === null) return null;
  try {
    const parsed: unknown = JSON.parse(raw);
    if (parsed === null || typeof parsed !== "object") return null;
    const record = parsed as Record<string, unknown>;
    const { participantId, consentVersion } = record;
    if (typeof participantId === "string" && typeof consentVersion === "string") {
      return { participantId, consentVersion };
    }
  } catch {
    // Corrupt value: treat as no enrolment rather than throwing on start-up.
  }
  return null;
}

/** Persist an enrolment for the next reload. */
export function saveEnrolment(
  enrolment: ParticipantEnrolment,
  storage: Storage = window.localStorage,
): void {
  storage.setItem(ENROLMENT_KEY, JSON.stringify(enrolment));
}

/** Forget the stored enrolment. Called on withdrawal. */
export function clearEnrolment(storage: Storage = window.localStorage): void {
  storage.removeItem(ENROLMENT_KEY);
}

/**
 * The distinct entity types a set of suggestions covers, in first-seen order.
 *
 * A policy is keyed by entity *type*, not by span, so this is the natural unit
 * of "a suggestion offered": choosing a strategy for `PERSON` chooses it for
 * every person's name. Deduplicating here keeps the offered/accepted counts
 * consistent with how the tool actually applies a choice.
 */
export function offeredEntityTypes(suggestions: readonly Suggestion[]): string[] {
  const seen = new Set<string>();
  const order: string[] = [];
  for (const suggestion of suggestions) {
    if (!seen.has(suggestion.entity_type)) {
      seen.add(suggestion.entity_type);
      order.push(suggestion.entity_type);
    }
  }
  return order;
}

/**
 * The suggestions a participant *accepted* -- left at their offered strategy.
 *
 * "Accepted" is passive here and that is deliberate: a suggestion the
 * participant did not override is one they were content to let stand, which is
 * the trust-in-defaults signal a usability study wants. An entity type present
 * in `policy` was actively changed, so it is an override, not an acceptance.
 * The strategy recorded is the one that was applied, i.e. the tool's own
 * suggestion.
 */
export function acceptedSuggestions(
  suggestions: readonly Suggestion[],
  policy: Policy,
): AcceptedSuggestion[] {
  const strategyByType = new Map<string, ReformulationStrategy>();
  for (const suggestion of suggestions) {
    if (!strategyByType.has(suggestion.entity_type)) {
      strategyByType.set(suggestion.entity_type, suggestion.strategy);
    }
  }
  const accepted: AcceptedSuggestion[] = [];
  for (const entityType of offeredEntityTypes(suggestions)) {
    if (policy[entityType] !== undefined) continue; // overridden -> not an acceptance
    const strategy = strategyByType.get(entityType);
    if (strategy === undefined) continue; // unreachable: type came from a suggestion
    accepted.push({ entity_type: entityType, strategy });
  }
  return accepted;
}

/** Everything a task event needs, before it is shaped for the wire. */
export interface TaskEventInputs {
  participantId: string;
  sessionId: string;
  taskId: string;
  privacyOn: boolean;
  editCount: number;
  suggestions: readonly Suggestion[];
  policy: Policy;
  riskScore: number | null;
  timeOnTaskMs: number;
  /** The participant's query. Hashed or dropped server-side; never stored verbatim. */
  finalQuery?: string | null;
}

/**
 * Assemble one task event.
 *
 * Offered and accepted counts are derived from the same suggestion list and
 * policy the interface showed, so an acceptance rate computed later is a
 * property of what the participant actually saw and did.
 */
export function buildTaskEvent(inputs: TaskEventInputs): StudyEventRequest {
  const offered = offeredEntityTypes(inputs.suggestions);
  const accepted = acceptedSuggestions(inputs.suggestions, inputs.policy);
  return {
    participant_id: inputs.participantId,
    session_id: inputs.sessionId,
    task_id: inputs.taskId,
    condition: conditionFor(inputs.privacyOn),
    completed: true,
    edit_count: inputs.editCount,
    suggestions_offered: offered.length,
    suggestions_accepted: accepted.length,
    accepted,
    risk_before_send: inputs.riskScore,
    time_on_task_ms: inputs.timeOnTaskMs,
    consent_version: STUDY_CONSENT_VERSION,
    final_query: inputs.finalQuery ?? null,
  };
}
