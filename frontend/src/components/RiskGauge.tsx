import type { RiskScore } from "../api/types";
import { displayScore, gaugeFraction, presentCategory, summariseFactors } from "../lib/risk";

interface Props {
  risk: RiskScore | null;
  /** Dim the dial while a newer analysis is in flight. */
  stale: boolean;
}

const RADIUS = 68;
const CIRCUMFERENCE = Math.PI * RADIUS;

/**
 * The 0-100 privacy risk, as a semicircular dial.
 *
 * Exposed as an ARIA `meter` rather than a decorative graphic, so a screen
 * reader announces the same number and band a sighted participant sees. The
 * band's colour comes from the API's own `category`; nothing here re-derives it
 * from the score -- see `lib/risk.ts`.
 */
export function RiskGauge({ risk, stale }: Props): React.JSX.Element {
  const score = risk?.score ?? 0;
  const fraction = gaugeFraction(score);
  const category = risk?.category ?? "low";
  const presentation = presentCategory(category);
  const factors = summariseFactors(risk);

  return (
    <section className={`gauge gauge--${category}${stale ? " is-stale" : ""}`} aria-live="polite">
      <h2 className="gauge__heading">Privacy risk</h2>

      <div
        className="gauge__dial"
        role="meter"
        aria-valuenow={Number(displayScore(score))}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuetext={`${displayScore(score)} out of 100, ${presentation.label} risk`}
      >
        <svg viewBox="0 0 160 92" className="gauge__svg" aria-hidden="true">
          <path
            d={`M 12 80 A ${RADIUS} ${RADIUS} 0 0 1 148 80`}
            className="gauge__track"
            fill="none"
            strokeWidth="14"
            strokeLinecap="round"
          />
          <path
            d={`M 12 80 A ${RADIUS} ${RADIUS} 0 0 1 148 80`}
            className="gauge__fill"
            fill="none"
            strokeWidth="14"
            strokeLinecap="round"
            strokeDasharray={CIRCUMFERENCE}
            strokeDashoffset={CIRCUMFERENCE * (1 - fraction)}
          />
        </svg>
        <div className="gauge__readout">
          <span className="gauge__score">{risk === null ? "--" : displayScore(score)}</span>
          <span className="gauge__band">{risk === null ? "not analysed" : presentation.label}</span>
        </div>
      </div>

      <p className="gauge__advice">
        {risk === null ? "Type a query to see its privacy risk." : presentation.advice}
      </p>

      {factors !== null && (
        <>
          <ul className="gauge__factors">
            {factors.rules.map((rule) => (
              <li key={rule.name}>
                <span className="gauge__factor-name">{rule.name}</span>
                <span className="gauge__factor-value">+{rule.bonus.toFixed(2)}</span>
              </li>
            ))}
            {factors.density !== null && (
              <li>
                <span className="gauge__factor-name">density</span>
                <span className="gauge__factor-value">+{factors.density.toFixed(2)}</span>
              </li>
            )}
            <li className="gauge__factor-total">
              <span className="gauge__factor-name">combined multiplier</span>
              <span className="gauge__factor-value">×{factors.multiplier.toFixed(2)}</span>
            </li>
          </ul>
          <p className="gauge__factor-note">
            Combinations found in this query that raise the risk above the sum of its parts. The
            multiplier is applied to the evidence, not added to the score.
          </p>
        </>
      )}
    </section>
  );
}
