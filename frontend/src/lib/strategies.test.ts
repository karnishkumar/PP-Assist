import { describe, expect, it } from "vitest";

import { STRATEGY_CHOICES, explainFallback, strategyLabel } from "./strategies";

describe("STRATEGY_CHOICES", () => {
  it("offers the three the brief asked for, plus keep", () => {
    expect(STRATEGY_CHOICES.map((choice) => choice.strategy)).toEqual([
      "redact",
      "pseudonymize",
      "generalize",
      "keep",
    ]);
  });

  it("does not offer dp_numeric, which claims no guarantee on free text", () => {
    expect(STRATEGY_CHOICES.some((choice) => choice.strategy === "dp_numeric")).toBe(false);
  });

  it("says plainly that keeping a value sends it", () => {
    const keep = STRATEGY_CHOICES.find((choice) => choice.strategy === "keep");
    expect(keep?.effect).toMatch(/reaches the provider/i);
  });
});

describe("explainFallback", () => {
  it("says nothing when the applied strategy is the requested one", () => {
    expect(explainFallback("PERSON", "generalize", "generalize")).toBeNull();
  });

  it("says nothing when no override was requested", () => {
    expect(explainFallback("PERSON", undefined, "pseudonymize")).toBeNull();
  });

  it("explains why a payment card cannot be given a stand-in", () => {
    const note = explainFallback("CREDIT_CARD", "pseudonymize", "redact");
    expect(note).toMatch(/real one for somebody else/i);
  });

  it("explains why a health condition cannot be given a stand-in", () => {
    const note = explainFallback("MEDICAL_CONDITION", "pseudonymize", "redact");
    expect(note).toMatch(/change what you are asking/i);
  });

  it("still explains a divergence it has no specific wording for", () => {
    // The trigger is observed divergence, not a table in the frontend. If the
    // Python safety rules change, the note becomes less specific rather than
    // disappearing and leaving the wrong chip lit with no explanation.
    const note = explainFallback("SOMETHING_NEW", "redact", "keep");
    expect(note).toMatch(/not available/i);
  });
});

describe("strategyLabel", () => {
  it("names the strategies the interface offers", () => {
    expect(strategyLabel("pseudonymize")).toBe("Pseudonymise");
    expect(strategyLabel("redact")).toBe("Redact");
  });

  it("renders a strategy the interface does not offer rather than blanking it", () => {
    expect(strategyLabel("dp_numeric")).toBe("dp numeric");
  });
});
