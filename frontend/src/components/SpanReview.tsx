import type { Policy, ReformulationStrategy, RiskScore, Span, Suggestion } from "../api/types";
import { describeEntity } from "../lib/entities";
import { countByEntityType } from "../lib/segments";
import { STRATEGY_CHOICES, explainFallback, strategyLabel } from "../lib/strategies";

interface Props {
  spans: readonly Span[];
  risk: RiskScore | null;
  /** What the server actually did to each span, from the last `/reformulate`. */
  suggestions: readonly Suggestion[];
  /** Overrides the user has chosen. Absent entries fall to the default policy. */
  policy: Policy;
  onChoose: (entityType: string, strategy: ReformulationStrategy) => void;
  onApplyAllSafe: () => void;
  selectedIndex: number | null;
  onSelect: (index: number | null) => void;
  /** False in baseline mode, where nothing is rewritten and the chips do nothing. */
  interactive: boolean;
}

/**
 * The detected values, what will happen to each, and the controls to change it.
 *
 * The active chip is read from the server's `suggestions`, not from local
 * state. That is the whole reason the panel is trustworthy: the default policy
 * lives in `ppassist/reformulation/strategies.py`, and a UI that highlighted
 * the chip the user *clicked* would show a choice the sanitizer may have
 * overruled for safety. Here the chip that lights up is the strategy that
 * actually ran, and {@link explainFallback} says why when the two differ.
 */
export function SpanReview({
  spans,
  risk,
  suggestions,
  policy,
  onChoose,
  onApplyAllSafe,
  selectedIndex,
  onSelect,
  interactive,
}: Props): React.JSX.Element {
  const counts = countByEntityType(spans);
  const appliedFor = new Map(suggestions.map((s) => [`${s.start}:${s.end}`, s]));
  const overridden = Object.keys(policy).length > 0;

  if (spans.length === 0) {
    return (
      <section className="review">
        <h2 className="review__heading">Detected values</h2>
        <p className="review__empty">Nothing detected in this query yet.</p>
      </section>
    );
  }

  return (
    <section className="review">
      <div className="review__header">
        <h2 className="review__heading">
          Detected values <span className="review__count">{spans.length}</span>
        </h2>
        <button
          type="button"
          className="button button--ghost"
          onClick={onApplyAllSafe}
          disabled={!interactive || !overridden}
          title={
            overridden
              ? "Discard your choices and use the project's default policy for every value."
              : "Already using the default policy for every value."
          }
        >
          Apply all safe
        </button>
      </div>

      <ul className="review__list">
        {spans.map((span, index) => {
          const descriptor = describeEntity(span.entity_type);
          const applied = appliedFor.get(`${span.start}:${span.end}`);
          const requested = policy[span.entity_type];
          const fallback =
            applied === undefined
              ? null
              : explainFallback(span.entity_type, requested, applied.strategy);
          const affects = counts.get(span.entity_type) ?? 1;
          const contribution = risk?.per_span_contributions[String(index)];

          return (
            <li
              key={`${span.start}:${span.end}:${span.entity_type}`}
              className={`review__item${selectedIndex === index ? " is-selected" : ""}`}
            >
              <button
                type="button"
                className="review__summary"
                aria-expanded={selectedIndex === index}
                onClick={() => onSelect(selectedIndex === index ? null : index)}
              >
                <span className={`dot dot--${descriptor.family}`} aria-hidden="true" />
                <span className="review__value">{span.text}</span>
                <span className="review__type">{descriptor.label}</span>
                {contribution !== undefined && (
                  <span className="review__contribution" title="Contribution to the risk score">
                    +{contribution.toFixed(1)}
                  </span>
                )}
              </button>

              {selectedIndex === index && (
                <div className="review__detail">
                  <p className="review__why">{descriptor.why}</p>

                  {interactive ? (
                    <>
                      <div
                        className="chips"
                        role="group"
                        aria-label={`How to handle ${descriptor.label}`}
                      >
                        {STRATEGY_CHOICES.map((choice) => (
                          <button
                            type="button"
                            key={choice.strategy}
                            className={`chip${
                              applied?.strategy === choice.strategy ? " is-active" : ""
                            }${choice.strategy === "keep" ? " chip--warn" : ""}`}
                            aria-pressed={applied?.strategy === choice.strategy}
                            title={choice.effect}
                            onClick={() => onChoose(span.entity_type, choice.strategy)}
                          >
                            {choice.label}
                          </button>
                        ))}
                      </div>

                      {affects > 1 && (
                        <p className="review__scope">
                          Applies to all {affects} {descriptor.label.toLowerCase()} values in this
                          query — the policy is set per category of data, not per highlight.
                        </p>
                      )}
                      {fallback !== null && <p className="review__fallback">{fallback}</p>}
                      {applied !== undefined && (
                        <p className="review__applied">
                          <span className="review__applied-label">
                            {strategyLabel(applied.strategy)}
                          </span>
                          {applied.replacement === "" ? (
                            <span> — removed from the query.</span>
                          ) : (
                            <>
                              <span> → </span>
                              <code>{applied.replacement}</code>
                            </>
                          )}
                        </p>
                      )}
                    </>
                  ) : (
                    <p className="review__baseline">
                      Protection is off, so this value is sent to the provider exactly as written.
                    </p>
                  )}

                  <p className="review__provenance">
                    Found by the <code>{span.detector}</code> layer, confidence{" "}
                    {span.confidence.toFixed(2)}. Confidence is shown for transparency and is
                    deliberately not used as a weight in the risk score — detector confidences are
                    not calibrated against each other.
                  </p>
                </div>
              )}
            </li>
          );
        })}
      </ul>
    </section>
  );
}
