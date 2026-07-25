import { describe, expect, it } from "vitest";

import type { Span } from "../api/types";
import { buildSegments, countByEntityType } from "./segments";

function span(text: string, start: number, entityType = "PERSON"): Span {
  return {
    text,
    start,
    end: start + text.length,
    entity_type: entityType,
    detector: "test",
    confidence: 0.9,
  };
}

const QUERY = "Email ada@example.com about Amy Fletcher's appointment.";
const EMAIL = span("ada@example.com", 6, "EMAIL");
const PERSON = span("Amy Fletcher", 28);

describe("buildSegments", () => {
  it("reproduces the original text when the segments are concatenated", () => {
    const rebuilt = buildSegments(QUERY, [EMAIL, PERSON])
      .map((segment) => segment.text)
      .join("");
    expect(rebuilt).toBe(QUERY);
  });

  it("slices each flagged segment to exactly the span's own text", () => {
    const flagged = buildSegments(QUERY, [EMAIL, PERSON]).filter((s) => s.span !== null);
    expect(flagged.map((s) => s.text)).toEqual(["ada@example.com", "Amy Fletcher"]);
  });

  it("keeps the index into the original spans array, not into the sorted one", () => {
    // Deliberately out of document order: `per_span_contributions` is keyed by
    // the position in the array as received, so re-sorting must not renumber.
    const flagged = buildSegments(QUERY, [PERSON, EMAIL]).filter((s) => s.span !== null);
    expect(flagged.map((s) => s.index)).toEqual([1, 0]);
    expect(flagged.map((s) => s.span?.entity_type)).toEqual(["EMAIL", "PERSON"]);
  });

  it("emits no empty segments", () => {
    const segments = buildSegments("ada@example.com", [span("ada@example.com", 0, "EMAIL")]);
    expect(segments.every((segment) => segment.text.length > 0)).toBe(true);
  });

  it("drops a span whose offsets do not describe its own text", () => {
    const lying = { ...span("Amy Fletcher", 0), text: "Someone Else" } as Span;
    const segments = buildSegments(QUERY, [lying]);
    expect(segments.filter((s) => s.span !== null)).toHaveLength(0);
    expect(segments.map((s) => s.text).join("")).toBe(QUERY);
  });

  it("drops a span that runs past the end of the text", () => {
    const overrun = { ...span("appointment.", 44), end: 999 } as Span;
    expect(buildSegments(QUERY, [overrun]).filter((s) => s.span !== null)).toHaveLength(0);
  });

  it("keeps the first of two overlapping spans and still reproduces the text", () => {
    const wide = span("Amy Fletcher", 28);
    const inner = span("Fletcher", 32);
    const segments = buildSegments(QUERY, [wide, inner]);
    expect(segments.filter((s) => s.span !== null)).toHaveLength(1);
    expect(segments.map((s) => s.text).join("")).toBe(QUERY);
  });

  it("handles a span at the very start and one at the very end", () => {
    const text = "Amy called 07700 900123";
    const segments = buildSegments(text, [span("Amy", 0), span("07700 900123", 11, "PHONE")]);
    expect(segments.map((s) => s.text)).toEqual(["Amy", " called ", "07700 900123"]);
  });

  it("returns the whole text as one plain segment when nothing was detected", () => {
    expect(buildSegments(QUERY, [])).toEqual([{ text: QUERY, span: null, index: -1 }]);
  });

  it("returns nothing for empty text", () => {
    expect(buildSegments("", [])).toEqual([]);
  });
});

describe("countByEntityType", () => {
  it("counts spans per entity type", () => {
    const counts = countByEntityType([PERSON, EMAIL, span("Bob Smith", 0)]);
    expect(counts.get("PERSON")).toBe(2);
    expect(counts.get("EMAIL")).toBe(1);
  });

  it("is empty for no spans", () => {
    expect(countByEntityType([]).size).toBe(0);
  });
});
