import { describe, expect, it } from "vitest";

import type { Policy, Suggestion } from "../api/types";
import {
  STUDY_CONSENT_VERSION,
  acceptedSuggestions,
  buildTaskEvent,
  clearEnrolment,
  conditionFor,
  loadEnrolment,
  newParticipantId,
  offeredEntityTypes,
  saveEnrolment,
} from "./study";

function suggestion(entityType: string, strategy: Suggestion["strategy"]): Suggestion {
  return { entity_type: entityType, start: 0, end: 1, original: "x", strategy, replacement: "y" };
}

describe("newParticipantId", () => {
  it("mints a prefixed, unique id that maps to no name", () => {
    const a = newParticipantId();
    const b = newParticipantId();
    expect(a).toMatch(/^p-[0-9a-f-]{36}$/);
    expect(a).not.toBe(b);
  });
});

describe("conditionFor", () => {
  it("maps the privacy toggle to the study's vocabulary", () => {
    expect(conditionFor(true)).toBe("protected");
    expect(conditionFor(false)).toBe("baseline");
  });
});

describe("offeredEntityTypes", () => {
  it("returns distinct entity types in first-seen order", () => {
    const suggestions = [suggestion("PERSON", "pseudonymize"), suggestion("PERSON", "pseudonymize"), suggestion("EMAIL", "redact")];
    expect(offeredEntityTypes(suggestions)).toEqual(["PERSON", "EMAIL"]);
  });
});

describe("acceptedSuggestions", () => {
  const suggestions = [suggestion("PERSON", "pseudonymize"), suggestion("EMAIL", "redact")];

  it("counts a type left untouched as accepted, at its offered strategy", () => {
    const accepted = acceptedSuggestions(suggestions, {});
    expect(accepted).toEqual([
      { entity_type: "PERSON", strategy: "pseudonymize" },
      { entity_type: "EMAIL", strategy: "redact" },
    ]);
  });

  it("treats a type present in the policy as an override, not an acceptance", () => {
    const policy: Policy = { PERSON: "generalize" };
    const accepted = acceptedSuggestions(suggestions, policy);
    expect(accepted).toEqual([{ entity_type: "EMAIL", strategy: "redact" }]);
  });
});

describe("buildTaskEvent", () => {
  it("assembles offered/accepted counts and the condition from what was shown", () => {
    const event = buildTaskEvent({
      participantId: "p-1",
      sessionId: "ui-1",
      taskId: "freeform",
      privacyOn: true,
      editCount: 4,
      suggestions: [suggestion("PERSON", "pseudonymize"), suggestion("EMAIL", "redact")],
      policy: { PERSON: "generalize" },
      riskScore: 55,
      timeOnTaskMs: 8200,
    });

    expect(event.condition).toBe("protected");
    expect(event.suggestions_offered).toBe(2);
    expect(event.suggestions_accepted).toBe(1);
    expect(event.accepted).toEqual([{ entity_type: "EMAIL", strategy: "redact" }]);
    expect(event.edit_count).toBe(4);
    expect(event.risk_before_send).toBe(55);
    expect(event.consent_version).toBe(STUDY_CONSENT_VERSION);
    expect(event.completed).toBe(true);
  });

  it("defaults a missing final query to null rather than sending undefined", () => {
    const event = buildTaskEvent({
      participantId: "p-1",
      sessionId: "ui-1",
      taskId: "freeform",
      privacyOn: false,
      editCount: 0,
      suggestions: [],
      policy: {},
      riskScore: null,
      timeOnTaskMs: 100,
    });
    expect(event.final_query).toBeNull();
    expect(event.condition).toBe("baseline");
  });
});

/** A minimal in-memory `Storage`, so these tests do not depend on the jsdom build. */
function fakeStorage(): Storage {
  const map = new Map<string, string>();
  return {
    get length() {
      return map.size;
    },
    clear: () => map.clear(),
    getItem: (key: string) => map.get(key) ?? null,
    key: (index: number) => [...map.keys()][index] ?? null,
    removeItem: (key: string) => {
      map.delete(key);
    },
    setItem: (key: string, value: string) => {
      map.set(key, value);
    },
  };
}

describe("enrolment persistence", () => {
  it("round-trips an enrolment through storage", () => {
    const storage = fakeStorage();
    expect(loadEnrolment(storage)).toBeNull();
    saveEnrolment({ participantId: "p-1", consentVersion: STUDY_CONSENT_VERSION }, storage);
    expect(loadEnrolment(storage)).toEqual({
      participantId: "p-1",
      consentVersion: STUDY_CONSENT_VERSION,
    });
  });

  it("clears an enrolment on withdrawal", () => {
    const storage = fakeStorage();
    saveEnrolment({ participantId: "p-1", consentVersion: STUDY_CONSENT_VERSION }, storage);
    clearEnrolment(storage);
    expect(loadEnrolment(storage)).toBeNull();
  });

  it("treats a corrupt stored value as no enrolment rather than throwing", () => {
    const storage = fakeStorage();
    storage.setItem("ppassist.study.participant", "not json");
    expect(loadEnrolment(storage)).toBeNull();
  });
});
