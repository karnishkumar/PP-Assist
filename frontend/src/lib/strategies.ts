/**
 * The strategy choices offered in the interface, and how to explain a refusal.
 *
 * One thing about the policy is worth stating plainly, because it shapes the
 * whole review panel: **a policy is keyed by entity type, not by span.** That is
 * the core's contract -- `sanitize(text, detection, policy)` takes a
 * label-to-strategy table -- so choosing "generalize" on one person's name
 * chooses it for every name in the query. The interface therefore shows how
 * many values a choice will affect rather than pretending the choice is local.
 * Changing that would mean changing `ppassist/reformulation`, which is a
 * measured module; a UI is the wrong place to introduce a second meaning for a
 * word the benchmarks already use.
 */

import type { EntityLabel, ReformulationStrategy } from "../api/types";

export interface StrategyChoice {
  strategy: ReformulationStrategy;
  label: string;
  /** What the user gets, in one short phrase. */
  effect: string;
}

/**
 * The choices offered, in increasing order of how much detail survives.
 *
 * `keep` is offered although the brief listed only the first three. Without it
 * "Apply all safe" has nothing to undo, and a study that cannot ask a
 * participant to leave a value in place cannot observe the trade-off the tool
 * exists to make visible. It is a real member of the core's strategy enum,
 * recorded so that "no action" is auditable rather than invisible.
 *
 * `dp_numeric` and `remove` are deliberately **not** offered. `dp_numeric`
 * claims no formal guarantee on free text and appears in no default policy --
 * putting it behind a one-click chip would invite exactly the misreading its
 * docstring spends a page avoiding. `remove` deletes the span, which changes
 * the sentence's grammar in ways a participant cannot preview.
 */
export const STRATEGY_CHOICES: readonly StrategyChoice[] = [
  {
    strategy: "redact",
    label: "Redact",
    effect: "Replaced with an opaque placeholder. Nothing of the value survives.",
  },
  {
    strategy: "pseudonymize",
    label: "Pseudonymise",
    effect: "Replaced with a realistic stand-in, so the query still reads naturally.",
  },
  {
    strategy: "generalize",
    label: "Generalise",
    effect: "Replaced with a less specific phrase that is still true.",
  },
  {
    strategy: "keep",
    label: "Keep",
    effect: "Sent unchanged. The value reaches the provider.",
  },
];

/** Display name for a strategy that came back on the wire. */
export function strategyLabel(strategy: ReformulationStrategy): string {
  const choice = STRATEGY_CHOICES.find((candidate) => candidate.strategy === strategy);
  if (choice !== undefined) return choice.label;
  return strategy.replace(/_/g, " ");
}

const NO_SURROGATE_CREDENTIAL = new Set([
  "CREDIT_CARD",
  "UK_NI_NUMBER",
  "IBAN",
  "PASSPORT",
]);

const NO_SURROGATE_ATTRIBUTE = new Set(["MEDICAL_CONDITION", "FINANCIAL_AMOUNT"]);

/**
 * Explain why the strategy that ran is not the one that was asked for.
 *
 * The *trigger* is observed divergence between the requested and the applied
 * strategy, not a table in this file. That ordering matters: if the Python
 * safety rules change and the sets below go stale, a note still appears -- it
 * is merely less specific -- rather than the interface silently showing the
 * wrong active chip with no explanation at all.
 *
 * @returns A sentence to show, or `null` when the applied strategy is the
 *   requested one and there is nothing to explain.
 */
export function explainFallback(
  entityType: EntityLabel,
  requested: ReformulationStrategy | undefined,
  applied: ReformulationStrategy,
): string | null {
  if (requested === undefined || requested === applied) return null;

  if (requested === "pseudonymize" && NO_SURROGATE_CREDENTIAL.has(entityType)) {
    return (
      "Stand-ins are not offered for this kind of identifier: a well-formed fake " +
      `is a real one for somebody else. Redacted instead.`
    );
  }
  if (requested === "pseudonymize" && NO_SURROGATE_ATTRIBUTE.has(entityType)) {
    return (
      "Swapping this for a different value would change what you are asking, and " +
      "the answer would be confidently wrong. Redacted instead."
    );
  }
  if (requested === "generalize") {
    return (
      "There is no category phrase that is guaranteed true of every value of this " +
      "kind, so it was redacted rather than described inaccurately."
    );
  }
  return `That choice is not available for this value, so ${strategyLabel(
    applied,
  ).toLowerCase()} was applied instead.`;
}
