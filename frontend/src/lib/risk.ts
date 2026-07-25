/**
 * Presentation helpers for a risk score.
 *
 * The category always comes from the API. Nothing here re-derives it from the
 * number: the thresholds belong to `ppassist/scoring/weights.py`, and a second
 * copy of them in the browser would be a second thing to keep in step with a
 * configurable value -- `SCORING_CONFIG_PATH` can move them for a run, and a UI
 * that banded the score itself would then disagree with the score's own label.
 */

import type { RiskCategory, RiskScore } from "../api/types";

export interface CategoryPresentation {
  /** Text shown beside the number. */
  label: string;
  /** One line on what the band means for a decision. */
  advice: string;
}

const PRESENTATION: Record<RiskCategory, CategoryPresentation> = {
  low: {
    label: "Low",
    advice: "Little identifying detail found. Sending this as written is unlikely to disclose much.",
  },
  medium: {
    label: "Medium",
    advice: "Some identifying detail. Worth reviewing what is highlighted before sending.",
  },
  high: {
    label: "High",
    advice: "Several details that together could identify a person. Sanitizing is recommended.",
  },
  critical: {
    label: "Critical",
    advice:
      "Strong identifiers, or a combination that pins down an individual. Do not send this unprotected.",
  },
};

export function presentCategory(category: RiskCategory): CategoryPresentation {
  return PRESENTATION[category];
}

/**
 * How much of the dial to fill, in `[0, 1]`.
 *
 * A plain linear reading of the 0-100 score. It is not re-scaled, curved or
 * floored to look more dramatic: the gauge is one of the things a usability
 * study might ask participants to interpret, so it has to be a faithful
 * picture of the number underneath it.
 *
 * The `NaN` guard is defensive rather than reachable -- `RiskScore.score` is
 * validated into `[0, 100]` by pydantic before it reaches the wire. It exists
 * because `Math.min`/`Math.max` propagate `NaN` rather than clamping it, which
 * would put a literal `NaN` into an SVG path attribute and silently blank the
 * dial. Infinity needs no special case: the clamp handles it, and it lands on
 * a full dial rather than an empty one, which is the right direction for a
 * nonsense value in a privacy tool.
 */
export function gaugeFraction(score: number): number {
  if (Number.isNaN(score)) return 0;
  return Math.min(1, Math.max(0, score / 100));
}

/**
 * The score as it is displayed, so the label matches the dial.
 *
 * One decimal place, which is the precision the scorer itself rounds to before
 * it splits the per-span contributions -- so this re-renders a value that is
 * already at this precision rather than rounding one for the first time.
 */
export function displayScore(score: number): string {
  return score.toFixed(1);
}

export interface FactorSummary {
  /** The exponent applied to the aggregated evidence. `1.0` means nothing fired. */
  multiplier: number;
  /** The co-occurrence rules that fired, with the bonus each contributed. */
  rules: Array<{ name: string; bonus: number }>;
  /** The density bonus, when the term is enabled. `null` when it is not. */
  density: number | null;
}

/**
 * Separate the score's `factors` into things that are shown differently.
 *
 * `RiskScore.factors` is a flat map of numbers that do **not** all mean the
 * same thing, and rendering them as one list of `+n` was wrong in two ways at
 * once: `multiplier` is the exponent applied to the aggregated evidence, not a
 * bonus added to anything, and `linkage` is precisely the sum of the `rule.*`
 * entries beside it, so showing both makes one signal look like two.
 *
 * So `linkage` is dropped -- the rules it totals are listed individually, which
 * is strictly more informative -- and `density` is surfaced only when it is
 * non-zero, because the term ships disabled and a permanent `+0.00` row would
 * imply the scorer is weighing something it is not.
 */
export function summariseFactors(risk: RiskScore | null): FactorSummary | null {
  if (risk === null) return null;

  const rules = Object.entries(risk.factors)
    .filter(([name]) => name.startsWith("rule."))
    .map(([name, bonus]) => ({ name: name.slice("rule.".length).replace(/_/g, " "), bonus }))
    .sort((a, b) => b.bonus - a.bonus);

  const density = risk.factors["density"] ?? 0;
  const multiplier = risk.factors["multiplier"] ?? 1;

  if (rules.length === 0 && density === 0) return null;
  return { multiplier, rules, density: density === 0 ? null : density };
}

/**
 * Spans ordered by how much they contributed, largest first.
 *
 * Contributions are an exact split of the score rather than an estimate -- the
 * scorer computes them against the rounded total so the parts add up to the
 * number the user was shown -- which is what makes ordering by them meaningful
 * rather than merely suggestive.
 *
 * @returns `[spanIndex, contribution]` pairs. Spans with no recorded
 *   contribution are omitted rather than shown as zero.
 */
export function rankedContributions(risk: RiskScore | null): Array<[number, number]> {
  if (risk === null) return [];
  return Object.entries(risk.per_span_contributions)
    .map(([index, value]): [number, number] => [Number(index), value])
    .filter(([index]) => Number.isInteger(index))
    .sort((a, b) => b[1] - a[1]);
}
