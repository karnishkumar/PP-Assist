import type { RiskScore, Span } from "../api/types";
import { describeEntity } from "../lib/entities";
import { buildSegments } from "../lib/segments";

interface Props {
  /**
   * The text the spans were computed against -- **not** what is in the input
   * box right now. Offsets only mean something against the string they came
   * from, so the component is handed that string explicitly rather than
   * reaching for the live one.
   */
  analyzedText: string;
  spans: readonly Span[];
  risk: RiskScore | null;
  /** Index of the span the user is inspecting, or `null`. */
  selectedIndex: number | null;
  onSelect: (index: number | null) => void;
  /** True when the input has moved on and these highlights describe older text. */
  stale: boolean;
}

/**
 * The query with its flagged spans marked inline.
 *
 * Each highlight is a real `<button>`. That is a deliberate choice over a
 * styled `<span>` with a `title`: a native `title` tooltip is unreachable by
 * keyboard, slow to appear, and cannot hold the two lines of explanation that
 * make this interface educational rather than merely decorative. Buttons give
 * focus, `Enter`, and a place to hang an accessible name for free.
 *
 * Colour is never the only carrier of meaning -- each highlight also has a
 * dotted underline and an entry in the list beneath, and its tooltip names the
 * entity type in words.
 */
export function HighlightedQuery({
  analyzedText,
  spans,
  risk,
  selectedIndex,
  onSelect,
  stale,
}: Props): React.JSX.Element {
  const segments = buildSegments(analyzedText, spans);

  if (analyzedText.trim().length === 0) {
    return (
      <div className="highlight highlight--empty">
        <p>Nothing to analyse yet. Start typing and this panel will show what was detected.</p>
      </div>
    );
  }

  return (
    <div className={`highlight${stale ? " is-stale" : ""}`}>
      <p className="highlight__text">
        {segments.map((segment, position) => {
          if (segment.span === null) {
            return (
              <span className="plain" key={position}>
                {segment.text}
              </span>
            );
          }
          const descriptor = describeEntity(segment.span.entity_type);
          const contribution = risk?.per_span_contributions[String(segment.index)];
          const selected = selectedIndex === segment.index;
          const tipId = `tip-${segment.span.start}-${segment.span.end}`;
          return (
            // The tooltip is a sibling of the button, not a child. Inside it,
            // its prose would become part of the button's accessible name, so a
            // screen reader would read three sentences where the control is
            // "Amy Fletcher". `aria-describedby` attaches it as a description
            // instead, which is what it is.
            <span className={`mark-wrap mark-wrap--${descriptor.family}`} key={position}>
              <button
                type="button"
                className={`mark${selected ? " is-selected" : ""}`}
                aria-pressed={selected}
                aria-describedby={tipId}
                onClick={() => onSelect(selected ? null : segment.index)}
              >
                {segment.text}
              </button>
              <span className="mark__tip" role="tooltip" id={tipId}>
                <strong>{descriptor.label}</strong>
                <span className="mark__why">{descriptor.why}</span>
                <span className="mark__meta">
                  detected by {segment.span.detector}
                  {contribution === undefined
                    ? ""
                    : ` · contributes ${contribution.toFixed(1)} to the score`}
                </span>
              </span>
            </span>
          );
        })}
      </p>
      {spans.length === 0 && (
        <p className="highlight__none">
          No sensitive values detected. That is not a guarantee — detection has known gaps, listed
          in the project&rsquo;s limitations register.
        </p>
      )}
    </div>
  );
}
