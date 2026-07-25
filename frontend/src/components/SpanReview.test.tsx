import { render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import type { Policy, Span, Suggestion } from "../api/types";
import { SpanReview } from "./SpanReview";

const CARD: Span = {
  text: "4111111111111111",
  start: 0,
  end: 16,
  entity_type: "CREDIT_CARD",
  detector: "pattern",
  confidence: 0.97,
};

const PERSON_A: Span = {
  text: "Amy Fletcher",
  start: 20,
  end: 32,
  entity_type: "PERSON",
  detector: "presidio",
  confidence: 0.85,
};

const PERSON_B: Span = {
  text: "Bob Ashby",
  start: 40,
  end: 49,
  entity_type: "PERSON",
  detector: "presidio",
  confidence: 0.85,
};

function suggestion(span: Span, strategy: Suggestion["strategy"], replacement: string): Suggestion {
  return {
    entity_type: span.entity_type,
    start: span.start,
    end: span.end,
    original: span.text,
    strategy,
    replacement,
  };
}

function renderReview(overrides: Partial<Parameters<typeof SpanReview>[0]> = {}) {
  return render(
    <SpanReview
      spans={[CARD, PERSON_A, PERSON_B]}
      risk={null}
      suggestions={[
        suggestion(CARD, "redact", "[CREDIT_CARD_1]"),
        suggestion(PERSON_A, "pseudonymize", "William Jennings"),
        suggestion(PERSON_B, "pseudonymize", "Clara Doyle"),
      ]}
      policy={{}}
      onChoose={vi.fn()}
      onApplyAllSafe={vi.fn()}
      selectedIndex={0}
      onSelect={vi.fn()}
      interactive
      {...overrides}
    />,
  );
}

describe("SpanReview", () => {
  it("lights the chip for the strategy that actually ran, not the one requested", () => {
    // The point of reading the active chip off the server's suggestions: the
    // sanitizer refuses a surrogate for a payment card and redacts instead, so
    // a UI that lit the clicked chip would show a choice that never happened.
    const policy: Policy = { CREDIT_CARD: "pseudonymize" };
    renderReview({ policy });

    const redact = screen.getByRole("button", { name: "Redact" });
    const pseudonymise = screen.getByRole("button", { name: "Pseudonymise" });
    expect(redact.getAttribute("aria-pressed")).toBe("true");
    expect(pseudonymise.getAttribute("aria-pressed")).toBe("false");
  });

  it("explains the refusal rather than silently overruling the user", () => {
    renderReview({ policy: { CREDIT_CARD: "pseudonymize" } });
    expect(screen.getByText(/real one for somebody else/i)).toBeDefined();
  });

  it("says how many values a choice will affect, because policy is per entity type", () => {
    renderReview({ selectedIndex: 1 });
    expect(screen.getByText(/Applies to all 2 person's name values/i)).toBeDefined();
  });

  it("does not claim a scope of more than one when only one value has that type", () => {
    renderReview({ selectedIndex: 0 });
    expect(screen.queryByText(/Applies to all/i)).toBeNull();
  });

  it("shows the replacement that will appear in the sanitized query", () => {
    renderReview({ selectedIndex: 1 });
    expect(screen.getByText("William Jennings")).toBeDefined();
  });

  it("disables apply-all-safe when no override has been chosen", () => {
    renderReview();
    const button = screen.getByRole("button", { name: "Apply all safe" });
    expect(button.hasAttribute("disabled")).toBe(true);
  });

  it("enables apply-all-safe once the user has overridden something", () => {
    renderReview({ policy: { PERSON: "keep" } });
    expect(screen.getByRole("button", { name: "Apply all safe" }).hasAttribute("disabled")).toBe(
      false,
    );
  });

  it("offers no rewrite controls in the baseline condition", () => {
    renderReview({ interactive: false });
    expect(screen.queryByRole("button", { name: "Redact" })).toBeNull();
    expect(screen.getByText(/sent to the provider exactly as written/i)).toBeDefined();
  });

  it("says confidence is not used as a weight, where it shows confidence", () => {
    renderReview();
    expect(screen.getByText(/not calibrated against each other/i)).toBeDefined();
  });
});
