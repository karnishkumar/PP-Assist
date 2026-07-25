import { render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import type { RiskScore, Span } from "../api/types";
import { HighlightedQuery } from "./HighlightedQuery";

const TEXT = "Email ada@example.com about Amy Fletcher.";

const SPANS: Span[] = [
  {
    text: "ada@example.com",
    start: 6,
    end: 21,
    entity_type: "EMAIL",
    detector: "pattern",
    confidence: 0.95,
  },
  {
    text: "Amy Fletcher",
    start: 28,
    end: 40,
    entity_type: "PERSON",
    detector: "presidio",
    confidence: 0.85,
  },
];

const RISK: RiskScore = {
  score: 28.4,
  category: "medium",
  per_span_contributions: { "0": 18.2, "1": 10.2 },
  factors: {},
};

function renderQuery(overrides: Partial<Parameters<typeof HighlightedQuery>[0]> = {}) {
  return render(
    <HighlightedQuery
      analyzedText={TEXT}
      spans={SPANS}
      risk={RISK}
      selectedIndex={null}
      onSelect={vi.fn()}
      stale={false}
      {...overrides}
    />,
  );
}

describe("HighlightedQuery", () => {
  it("renders the query text exactly, with nothing added or lost", () => {
    // Assembled from the rendered query nodes only, skipping tooltip chrome.
    // This is the claim that matters: what the user reads back has to be the
    // sentence they typed, character for character, however it was split up
    // for highlighting.
    const { container } = renderQuery();
    const rendered = [...container.querySelectorAll(".plain, .mark")]
      .map((node) => node.textContent)
      .join("");
    expect(rendered).toBe(TEXT);
  });

  it("makes each flagged value a focusable control", () => {
    renderQuery();
    // Keyboard reachability is the reason these are buttons rather than styled
    // spans with a `title`: a native tooltip cannot be reached by keyboard and
    // cannot hold the explanation that makes the interface educational.
    const marks = screen.getAllByRole("button");
    expect(marks.map((mark) => mark.textContent?.slice(0, 15))).toEqual([
      "ada@example.com",
      "Amy Fletcher",
    ]);
  });

  it("explains why the value is sensitive, in words rather than by colour alone", () => {
    renderQuery();
    expect(screen.getByText(/Reaches the person directly/i)).toBeDefined();
    expect(screen.getByText(/anchor everything else in the query attaches to/i)).toBeDefined();
  });

  it("names the detector and the span's own contribution to the score", () => {
    renderQuery();
    expect(screen.getByText(/detected by pattern · contributes 18.2 to the score/)).toBeDefined();
  });

  it("says a clean query is not a guarantee", () => {
    renderQuery({ spans: [] });
    expect(screen.getByText(/not a guarantee/i)).toBeDefined();
  });

  it("renders nothing to analyse for empty text", () => {
    renderQuery({ analyzedText: "", spans: [] });
    expect(screen.getByText(/Nothing to analyse yet/i)).toBeDefined();
  });

  it("does not highlight a span whose offsets disagree with the text", () => {
    // A mis-sliced offset would highlight the wrong characters, and a user
    // deciding what to disclose would be reading a picture of their query that
    // is not true. Dropping it is the safe failure.
    const lying: Span = { ...SPANS[1]!, text: "Someone Else" };
    renderQuery({ spans: [lying] });
    expect(screen.queryAllByRole("button")).toHaveLength(0);
  });
});
