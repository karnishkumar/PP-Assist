/**
 * What each entity label means, why it is risky, and how it is drawn.
 *
 * The explanations are the educational half of the interface: a user study
 * participant should be able to hover a highlight and learn something about
 * *why* the value is sensitive, not just that a tool flagged it.
 *
 * Honesty constraints on this file
 * --------------------------------
 * The prose paraphrases the reasoning recorded at the weight definitions in
 * `ppassist/scoring/weights.py` -- the UK GDPR Article 9 special-category
 * distinction, the classic re-identification triple, the observation that a
 * compromised identifier is hard for a data subject to change. It contains
 * **no statistics and no citations**, because a number in a tooltip is a claim,
 * and this project does not report claims it has not measured. Nor does it
 * quote a weight: the numeric contribution shown next to a span comes from the
 * API's own `per_span_contributions`, which is the actual arithmetic that
 * produced the score rather than a copy of a constant that could drift.
 *
 * The families are a presentational grouping invented here for colour-coding.
 * They mirror the comment structure in `weights.py` but the scorer has no
 * concept of them and no result depends on them.
 */

import type { EntityLabel } from "../api/types";

export type EntityFamily = "identifier" | "special" | "quasi" | "contact" | "weak" | "unknown";

export interface EntityDescriptor {
  /** Human-readable name for the label. */
  label: string;
  family: EntityFamily;
  /** One sentence on what makes this kind of value risky to disclose. */
  why: string;
}

const DESCRIPTORS: Record<string, EntityDescriptor> = {
  UK_NI_NUMBER: {
    label: "National Insurance number",
    family: "identifier",
    why: "A lifelong government identifier that points to exactly one person and cannot be reissued if it is exposed.",
  },
  CREDIT_CARD: {
    label: "Payment card number",
    family: "identifier",
    why: "Directly usable for fraud, and it identifies the account holder as well as the account.",
  },
  PASSPORT: {
    label: "Passport number",
    family: "identifier",
    why: "A state-issued identifier tied to one person's identity documents and to their travel history.",
  },
  IBAN: {
    label: "Bank account (IBAN)",
    family: "identifier",
    why: "Names a specific account and its holder, and is enough to attempt payments against it.",
  },
  MEDICAL_CONDITION: {
    label: "Health information",
    family: "special",
    why: "Special-category data under UK GDPR Article 9. It rarely identifies anyone on its own, but the harm once it is linked to a person is high and permanent.",
  },
  ADDRESS: {
    label: "Postal address",
    family: "quasi",
    why: "Narrows a population to a household. Combined with a date of birth it is one of the strongest re-identification signals there is.",
  },
  DATE_OF_BIRTH: {
    label: "Date of birth",
    family: "quasi",
    why: "Not identifying alone, but it slices a population finely, and it is the other half of the classic address-plus-birth-date pairing.",
  },
  PHONE: {
    label: "Phone number",
    family: "contact",
    why: "Reaches the person directly and is widely reused as an account identifier and a recovery factor.",
  },
  EMAIL: {
    label: "Email address",
    family: "contact",
    why: "Reaches the person directly and is the username on many of their other accounts.",
  },
  IP_ADDRESS: {
    label: "IP address",
    family: "contact",
    why: "Locates a connection, and with records held elsewhere it can be resolved back to a subscriber.",
  },
  PERSON: {
    label: "Person's name",
    family: "weak",
    why: "Weak on its own — many people share a name — but it is the anchor everything else in the query attaches to.",
  },
  FINANCIAL_AMOUNT: {
    label: "Financial amount",
    family: "weak",
    why: "A specific figure can single out a transaction or a salary once it sits next to anything else identifying.",
  },
  DATE: {
    label: "Date",
    family: "weak",
    why: "A date with no evidence that it is a birth date. It pins an event in time, which narrows things when combined with other details.",
  },
  ORG: {
    label: "Organisation",
    family: "weak",
    why: "Names an employer, insurer or provider, which narrows who a query could be about.",
  },
};

const UNKNOWN: EntityDescriptor = {
  label: "Flagged value",
  family: "unknown",
  why: "A detector flagged this, but it is not one of the categories this project models, so it is treated cautiously rather than assumed harmless.",
};

/**
 * Describe an entity label.
 *
 * Falls back to a cautious generic descriptor rather than throwing. Detectors
 * are allowed to emit labels the core does not model -- Presidio contributes
 * `URL`, `NRP` and `CRYPTO` -- and the scorer deliberately gives those a
 * non-zero weight for the same reason this returns a real descriptor: something
 * was found, and an interface that rendered it as nothing would under-report.
 */
export function describeEntity(entityType: EntityLabel): EntityDescriptor {
  return DESCRIPTORS[entityType] ?? { ...UNKNOWN, label: prettifyLabel(entityType) };
}

/** Turn an unmodelled wire label such as `US_DRIVER_LICENSE` into readable text. */
export function prettifyLabel(entityType: EntityLabel): string {
  const words = entityType.replace(/_/g, " ").toLowerCase().trim();
  if (words.length === 0) return "Flagged value";
  return words.charAt(0).toUpperCase() + words.slice(1);
}

/**
 * CSS custom-property suffix for a family, used to colour a highlight.
 *
 * Colour is never the only signal: every highlight also carries a dotted
 * underline, a text label in its tooltip, and an entry in the span list. A
 * participant who cannot distinguish the hues loses a convenience, not the
 * information.
 */
export function familyOf(entityType: EntityLabel): EntityFamily {
  return describeEntity(entityType).family;
}
