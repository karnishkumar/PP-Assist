"""Deterministic ground-truth privacy-risk rubric.

This module defines the **gold** risk score attached to every synthetic example.
It is the reference signal that :mod:`ppassist.scoring` is later measured
against, so it must stay deterministic, explainable and independent of the
scoring implementation. Nothing here may import the scoring module, and the
scoring module must never import this one — otherwise the evaluation would be
comparing a model against itself.

Provenance of the numbers
-------------------------
The weights and multipliers below are **researcher-assigned priors**, not
empirically estimated constants. They encode a defensible ordering — direct
government and financial identifiers outrank contact details, which outrank
organisational context — and are informed by the UK GDPR distinction between
personal data, special-category data (Article 9) and the re-identification
literature on quasi-identifier combinations. They are *not* derived from any
measured dataset, and no claim is made that they are optimal or externally
validated. Any dissertation result computed against this rubric must state
that limitation explicitly.

Aggregation model
-----------------
Scores combine as a **noisy-OR** union rather than a sum::

    u     = 1 - Π (1 - wᵢ)
    score = 100 · (1 - (1 - u) ^ m)

where ``wᵢ`` is a per-span weight in ``[0, 1]`` and ``m ≥ 1`` is the
co-occurrence multiplier. Three properties motivate this choice:

1. **Bounded without clipping.** The result approaches but never exceeds 100,
   so dense examples spread across the top of the range instead of piling up
   at exactly 100. A hard-clipped sum would saturate after three or four
   identifiers and destroy the discrimination the evaluation needs.
2. **Monotone.** Adding an entity can never lower the score.
3. **Diminishing returns.** The tenth identifier moves the score less than the
   first, which matches the intuition that re-identification is already
   near-certain by then.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

__all__ = [
    "BASE_WEIGHTS",
    "CO_OCCURRENCE_FAMILIES",
    "MAX_MULTIPLIER",
    "REPEAT_DECAY",
    "CoOccurrenceRule",
    "EntityType",
    "RiskBreakdown",
    "compute_gold_risk",
    "explain_gold_risk",
]


class EntityType(StrEnum):
    """Closed taxonomy of sensitive entities in the synthetic corpus.

    Deliberately a closed enum, unlike the free-string ``entity_type`` on
    :class:`ppassist.types.Span`. Detector output must stay open so Presidio
    recognisers can contribute new labels, but ground truth must be a fixed set
    or precision and recall are not well defined.
    """

    PERSON = "PERSON"
    EMAIL = "EMAIL"
    PHONE = "PHONE"
    CREDIT_CARD = "CREDIT_CARD"
    UK_NI_NUMBER = "UK_NI_NUMBER"
    IBAN = "IBAN"
    ADDRESS = "ADDRESS"
    DATE_OF_BIRTH = "DATE_OF_BIRTH"
    MEDICAL_CONDITION = "MEDICAL_CONDITION"
    FINANCIAL_AMOUNT = "FINANCIAL_AMOUNT"
    IP_ADDRESS = "IP_ADDRESS"
    PASSPORT = "PASSPORT"
    ORG = "ORG"


BASE_WEIGHTS: dict[EntityType, float] = {
    # Direct government / financial identifiers. Uniquely identifying on their
    # own and the hardest for a data subject to change after disclosure.
    EntityType.UK_NI_NUMBER: 40.0,
    EntityType.CREDIT_CARD: 40.0,
    EntityType.PASSPORT: 38.0,
    EntityType.IBAN: 35.0,
    # Special-category data under UK GDPR Article 9. Not identifying by itself,
    # but high harm once linked to a person.
    EntityType.MEDICAL_CONDITION: 30.0,
    # Strong quasi-identifiers. The classic re-identification triple is
    # {date of birth, postcode/address, sex}.
    EntityType.ADDRESS: 25.0,
    EntityType.DATE_OF_BIRTH: 22.0,
    # Contact details. Directly reach the individual and are widely reused as
    # account identifiers, but are often semi-public.
    EntityType.PHONE: 20.0,
    EntityType.EMAIL: 18.0,
    EntityType.IP_ADDRESS: 15.0,
    # Weak identifiers. Meaningful mainly in combination.
    EntityType.PERSON: 12.0,
    EntityType.FINANCIAL_AMOUNT: 10.0,
    EntityType.ORG: 6.0,
}
"""Standalone risk of each entity type, on the same 0-100 scale as the output."""

REPEAT_DECAY: float = 0.5
"""Weight factor applied per additional occurrence of an already-seen type.

The second phone number in a query adds ``0.5 ×`` its base weight, the third
``0.25 ×``, and so on. Repeats broaden exposure but rarely add a new axis of
re-identification.
"""

MAX_MULTIPLIER: float = 1.8
"""Ceiling on the co-occurrence multiplier, so linkage cannot dominate outright."""


@dataclass(frozen=True)
class CoOccurrenceRule:
    """One identity-linkage pattern that raises risk above its parts.

    Attributes
    ----------
    name
        Stable identifier, surfaced in :class:`RiskBreakdown` for auditability.
    required
        Types that must all be present for the rule to fire.
    any_of
        If non-empty, at least one of these types must also be present.
    bonus
        Amount added to the multiplier when the rule fires.
    rationale
        Why this combination is riskier than its parts. Documentation only.
    """

    name: str
    required: frozenset[EntityType]
    bonus: float
    rationale: str
    any_of: frozenset[EntityType] = field(default_factory=frozenset)

    def matches(self, present: frozenset[EntityType]) -> bool:
        """Return whether this rule fires for the given set of present types."""
        if not self.required <= present:
            return False
        return not self.any_of or bool(self.any_of & present)


_STRONG_IDENTIFIERS = frozenset(
    {
        EntityType.UK_NI_NUMBER,
        EntityType.CREDIT_CARD,
        EntityType.PASSPORT,
        EntityType.IBAN,
    }
)

CO_OCCURRENCE_FAMILIES: tuple[tuple[CoOccurrenceRule, ...], ...] = (
    # Identity-linkage family. Rules are ordered strongest first and only the
    # strongest match in the family contributes, because the triple already
    # subsumes its pairs -- counting all three would double-count one signal.
    (
        CoOccurrenceRule(
            name="identity_triple",
            required=frozenset(
                {EntityType.PERSON, EntityType.DATE_OF_BIRTH, EntityType.ADDRESS}
            ),
            bonus=0.50,
            rationale=(
                "Name, date of birth and address together are the canonical "
                "re-identification triple and typically single out one person."
            ),
        ),
        CoOccurrenceRule(
            name="person_address",
            required=frozenset({EntityType.PERSON, EntityType.ADDRESS}),
            bonus=0.20,
            rationale="A name tied to a home address narrows the population sharply.",
        ),
        CoOccurrenceRule(
            name="person_dob",
            required=frozenset({EntityType.PERSON, EntityType.DATE_OF_BIRTH}),
            bonus=0.15,
            rationale="Name plus date of birth is a common account-recovery pair.",
        ),
    ),
    # Health-linkage family.
    (
        CoOccurrenceRule(
            name="person_medical",
            required=frozenset({EntityType.PERSON, EntityType.MEDICAL_CONDITION}),
            bonus=0.30,
            rationale=(
                "Attaching a named individual to a health condition converts "
                "generic clinical text into special-category personal data."
            ),
        ),
    ),
    # Strong-identifier attribution family.
    (
        CoOccurrenceRule(
            name="person_strong_identifier",
            required=frozenset({EntityType.PERSON}),
            any_of=_STRONG_IDENTIFIERS,
            bonus=0.25,
            rationale=(
                "A government or financial identifier attributed to a named "
                "person enables direct impersonation or account takeover."
            ),
        ),
    ),
    # Contact-pair family.
    (
        CoOccurrenceRule(
            name="contact_pair",
            required=frozenset({EntityType.EMAIL, EntityType.PHONE}),
            bonus=0.10,
            rationale="Two independent contact channels ease cross-referencing.",
        ),
    ),
)
"""Co-occurrence rules grouped into families; one rule per family may fire."""


@dataclass(frozen=True)
class RiskBreakdown:
    """Explainable decomposition of a gold risk score.

    Attributes
    ----------
    score
        Final gold risk in ``[0, 100]``, rounded to one decimal place.
    base_union
        Noisy-OR union of the per-span weights, in ``[0, 1]``, before linkage.
    multiplier
        Co-occurrence multiplier actually applied, in ``[1, MAX_MULTIPLIER]``.
    triggered_rules
        Names of the co-occurrence rules that fired, in family order.
    """

    score: float
    base_union: float
    multiplier: float
    triggered_rules: tuple[str, ...]


def explain_gold_risk(entity_types: list[EntityType]) -> RiskBreakdown:
    """Score a query and explain how the score was reached.

    Parameters
    ----------
    entity_types
        Entity type of every labelled span in the example, in any order.
        Repeats are meaningful and are damped by :data:`REPEAT_DECAY`.

    Returns
    -------
    RiskBreakdown
        The score together with the intermediate terms behind it.

    Examples
    --------
    >>> explain_gold_risk([]).score
    0.0
    >>> explain_gold_risk([EntityType.ORG]).score
    6.0
    """
    if not entity_types:
        return RiskBreakdown(score=0.0, base_union=0.0, multiplier=1.0, triggered_rules=())

    # Noisy-OR union of per-span weights, damping repeats of the same type.
    seen: dict[EntityType, int] = {}
    survival = 1.0
    for entity_type in entity_types:
        occurrence = seen.get(entity_type, 0)
        seen[entity_type] = occurrence + 1
        weight = BASE_WEIGHTS[entity_type] / 100.0 * (REPEAT_DECAY**occurrence)
        survival *= 1.0 - weight
    base_union = 1.0 - survival

    # At most one rule per family contributes, strongest first.
    present = frozenset(seen)
    triggered: list[str] = []
    multiplier = 1.0
    for family in CO_OCCURRENCE_FAMILIES:
        for rule in family:
            if rule.matches(present):
                triggered.append(rule.name)
                multiplier += rule.bonus
                break
    multiplier = min(multiplier, MAX_MULTIPLIER)

    score = 100.0 * (1.0 - survival**multiplier)
    return RiskBreakdown(
        score=round(min(score, 100.0), 1),
        base_union=base_union,
        multiplier=multiplier,
        triggered_rules=tuple(triggered),
    )


def compute_gold_risk(entity_types: list[EntityType]) -> float:
    """Return the gold risk score in ``[0, 100]`` for a set of labelled spans.

    Thin wrapper over :func:`explain_gold_risk` for callers that only need the
    number.

    Parameters
    ----------
    entity_types
        Entity type of every labelled span in the example.

    Returns
    -------
    float
        Gold risk, ``0.0`` for an example with no sensitive spans.
    """
    return explain_gold_risk(entity_types).score
