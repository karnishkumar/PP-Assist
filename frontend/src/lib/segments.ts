/**
 * Turn a query and its spans into a flat list of renderable pieces.
 *
 * This is the one piece of real logic in the interface, so it is a pure
 * function with no React in it and it is tested directly. Everything the
 * highlighter does is `segments.map(...)`.
 */

import type { Span } from "../api/types";

export interface Segment {
  /** The characters to render. */
  text: string;
  /** The span covering them, or `null` for the plain text between spans. */
  span: Span | null;
  /**
   * Index of `span` in the *original* `spans` array, or `-1` for plain text.
   *
   * Carried because `RiskScore.per_span_contributions` is keyed by that index.
   * Recomputing it from a filtered or re-sorted list would silently attribute
   * one span's contribution to another, which is the sort of bug that makes an
   * explanation confidently wrong rather than visibly broken.
   */
  index: number;
}

/**
 * Split `text` into alternating plain and flagged segments.
 *
 * The backend's merge stage already returns spans sorted, non-overlapping and
 * consistent with the text, so in normal operation nothing below rejects
 * anything. It is written defensively anyway, because the failure mode of
 * trusting it is bad out of proportion to the cost of checking: mis-sliced
 * offsets would highlight the wrong characters, and a user deciding what to
 * disclose would be reading a picture of their query that is not true. A span
 * that does not describe the text it claims to is dropped rather than rendered
 * wrongly.
 *
 * Concatenating `segment.text` over the result always reproduces `text`
 * exactly, whatever the input spans were. `segments.test.ts` asserts that as a
 * property.
 *
 * @param text - The query, exactly as it was submitted to `/analyze`.
 * @param spans - Spans with offsets into that text.
 * @returns Segments in document order, with no empty ones.
 */
export function buildSegments(text: string, spans: readonly Span[]): Segment[] {
  const usable = spans
    .map((span, index) => ({ span, index }))
    .filter(({ span }) => describesText(text, span))
    .sort((a, b) => a.span.start - b.span.start || a.span.end - b.span.end);

  const segments: Segment[] = [];
  let cursor = 0;

  for (const { span, index } of usable) {
    // Overlaps cannot come from `merge.py`, but a hand-assembled span list in a
    // test or a future detector could produce one. Skipping the later span
    // keeps offsets monotonic, which is what makes the concatenation property
    // hold.
    if (span.start < cursor) continue;
    if (span.start > cursor) {
      segments.push({ text: text.slice(cursor, span.start), span: null, index: -1 });
    }
    segments.push({ text: text.slice(span.start, span.end), span, index });
    cursor = span.end;
  }

  if (cursor < text.length) {
    segments.push({ text: text.slice(cursor), span: null, index: -1 });
  }
  return segments;
}

/** Whether a span's offsets actually describe its own `text` within `text`. */
function describesText(text: string, span: Span): boolean {
  return (
    span.start >= 0 &&
    span.end <= text.length &&
    span.start < span.end &&
    text.slice(span.start, span.end) === span.text
  );
}

/**
 * Count how many spans carry each entity type, in first-appearance order.
 *
 * Used by the suggestion chips, which act on an entity *type* rather than a
 * single span -- see `SuggestionChips.tsx` -- so the interface has to be able
 * to say how many spans a click will affect.
 */
export function countByEntityType(spans: readonly Span[]): Map<string, number> {
  const counts = new Map<string, number>();
  for (const span of spans) {
    counts.set(span.entity_type, (counts.get(span.entity_type) ?? 0) + 1);
  }
  return counts;
}
