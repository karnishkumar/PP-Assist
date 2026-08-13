"""Sensitivity weights, linkage rules and category thresholds for risk scoring.

Every number the scorer uses lives here, in one place, and reaches
:mod:`ppassist.scoring.scorer` as a single validated :class:`ScoringConfig`
object. Nothing in the scorer hard-codes a weight, so a run can be reconfigured
from a JSON file without editing code -- and the configuration object can be
recorded alongside the results it produced.

Relationship to the gold rubric
-------------------------------
:mod:`ppassist.data_gen.risk_rubric` defines the **gold** risk attached to each
synthetic example. This module defines the weights the **predicted** score uses.
The two are deliberately separate implementations of the same calibration:
importing the rubric here would make phase 10 compare the scorer against itself,
and the module boundary in ``CHANGELOG.md`` forbids it in both directions.

Separate implementations can silently drift, so the correspondence is pinned by
a test rather than trusted. ``tests/test_scoring.py`` asserts that the shared
entity weights, the repeat decay, the multiplier ceiling and every co-occurrence
rule name and bonus match the rubric's, and -- the stronger claim -- that
scoring a query's *gold* spans reproduces its gold risk to the decimal place.
That identity is what makes the phase 10 error decomposition meaningful: when
the defaults are in force, every point of predicted-vs-gold error comes from
detection, not from the two modules disagreeing about arithmetic.

Provenance of the numbers
-------------------------
As in the rubric, these are **researcher-assigned priors, not empirically
estimated constants**. They encode a defensible ordering informed by the UK GDPR
special-category distinction and the re-identification literature. They are not
measured, validated or optimal, and no result computed with them may describe
them as data-derived. Two members are additions the rubric has no counterpart
for -- :data:`DEFAULT_WEIGHTS` for ``DATE`` and :data:`DEFAULT_UNKNOWN_WEIGHT`
-- and both are documented at their definition.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ppassist.config import get_settings
from ppassist.types import EntityLabel, RiskCategory

__all__ = [
    "DEFAULT_CO_OCCURRENCE_FAMILIES",
    "DEFAULT_MAX_MULTIPLIER",
    "DEFAULT_REPEAT_DECAY",
    "DEFAULT_SCORING_CONFIG",
    "DEFAULT_UNKNOWN_WEIGHT",
    "DEFAULT_WEIGHTS",
    "CategoryThresholds",
    "CoOccurrenceRule",
    "ScoringConfig",
    "load_scoring_config",
]


DEFAULT_WEIGHTS: dict[str, float] = {
    # Direct government / financial identifiers. Uniquely identifying on their
    # own and the hardest for a data subject to change after disclosure.
    EntityLabel.UK_NI_NUMBER.value: 40.0,
    EntityLabel.CREDIT_CARD.value: 40.0,
    EntityLabel.PASSPORT.value: 38.0,
    EntityLabel.IBAN.value: 35.0,
    # Special-category data under UK GDPR Article 9. Not identifying by itself,
    # but high harm once linked to a person.
    EntityLabel.MEDICAL_CONDITION.value: 30.0,
    # Strong quasi-identifiers. The classic re-identification triple is
    # {date of birth, postcode/address, sex}.
    EntityLabel.ADDRESS.value: 25.0,
    EntityLabel.DATE_OF_BIRTH.value: 22.0,
    # Contact details. Directly reach the individual and are widely reused as
    # account identifiers, but are often semi-public.
    EntityLabel.PHONE.value: 20.0,
    EntityLabel.EMAIL.value: 18.0,
    EntityLabel.IP_ADDRESS.value: 15.0,
    # Weak identifiers. Meaningful mainly in combination.
    EntityLabel.PERSON.value: 12.0,
    EntityLabel.FINANCIAL_AMOUNT.value: 10.0,
    EntityLabel.DATE.value: 8.0,
    EntityLabel.ORG.value: 6.0,
}
"""Standalone risk of each entity label, on the same 0-100 scale as the output.

The thirteen labels the gold rubric also knows carry identical weights, pinned
by a test. ``DATE`` is the one addition: it means "a date, with no evidence it
is a birth date", which the corpus never produces but a detector regularly does.
Its weight sits below ``DATE_OF_BIRTH``'s 22.0 because an appointment or
transaction date narrows a population far less than a birth date, and above
``ORG``'s 6.0 because it is still a real attribute of a real event. It is
deliberately *not* accepted in place of ``DATE_OF_BIRTH`` by any linkage rule --
see :data:`DEFAULT_CO_OCCURRENCE_FAMILIES`.
"""

DEFAULT_UNKNOWN_WEIGHT: float = 5.0
"""Weight for a label outside :data:`DEFAULT_WEIGHTS`.

Detectors emit labels this project does not model: Presidio contributes ``URL``,
``NRP`` and ``CRYPTO``, and the merge stage passes them through rather than
dropping them. Scoring them at zero would mean a detector could flag something
real and the score would not move, which under-reports risk -- the wrong
direction of error for a privacy tool. Scoring them at a modelled weight would
claim knowledge we do not have. This value sits just below the lowest modelled
weight (``ORG``, 6.0): enough to register that *something* was found, not enough
to outrank anything we can name.
"""

DEFAULT_REPEAT_DECAY: float = 0.5
"""Weight factor applied per additional occurrence of an already-seen label.

The second phone number in a query contributes ``0.5 x`` its base weight, the
third ``0.25 x``, and so on. Repeats broaden exposure but rarely add a new axis
of re-identification. Matches the rubric's ``REPEAT_DECAY``.
"""

DEFAULT_MAX_MULTIPLIER: float = 1.8
"""Ceiling on the combined linkage and density multiplier.

Shared by both bonuses, so enabling density does not raise the ceiling; it
competes for the same headroom. Matches the rubric's ``MAX_MULTIPLIER``.
"""

DEFAULT_DENSITY_STRENGTH: float = 0.0
"""Strength of the density bonus. **Zero by default, and that is deliberate.**

Density -- what fraction of the query's characters are sensitive -- is a factor
the gold rubric cannot have: :func:`~ppassist.data_gen.risk_rubric.explain_gold_risk`
is a function of entity *types* alone and never sees the text. Turning it on by
default would mean predicted-vs-gold error mixed two unrelated causes: spans the
detector got wrong, and a term the rubric does not model at all. Phase 10 needs
those separable.

So the term is fully implemented and tested, and shipped switched off. Raising
it is a deliberate ablation -- set ``density_strength`` in a scoring config file,
report the score with and without, and state which produced which number.
"""


class CoOccurrenceRule(BaseModel):
    """One identity-linkage pattern that raises risk above the sum of its parts.

    Attributes
    ----------
    name
        Stable identifier, surfaced in the score's factor breakdown so a user
        can see *which* combination raised their score.
    required
        Labels that must all be present for the rule to fire.
    any_of
        If non-empty, at least one of these labels must also be present.
    bonus
        Amount added to the multiplier when the rule fires.
    rationale
        Why this combination is riskier than its parts. Documentation only, but
        carried on the object so a config file that changes a rule has to say
        why.
    """

    model_config = ConfigDict(frozen=True)

    name: str
    required: frozenset[str]
    bonus: float = Field(ge=0.0)
    rationale: str = ""
    any_of: frozenset[str] = Field(default_factory=frozenset)

    def matches(self, present: frozenset[str]) -> bool:
        """Return whether this rule fires for the given set of present labels.

        Parameters
        ----------
        present
            Every distinct entity label found in the query.

        Returns
        -------
        bool
            ``True`` when all of :attr:`required` are present and, if
            :attr:`any_of` is non-empty, at least one of those too.
        """
        if not self.required <= present:
            return False
        return not self.any_of or bool(self.any_of & present)


_STRONG_IDENTIFIERS = frozenset(
    {
        EntityLabel.UK_NI_NUMBER.value,
        EntityLabel.CREDIT_CARD.value,
        EntityLabel.PASSPORT.value,
        EntityLabel.IBAN.value,
    }
)

DEFAULT_CO_OCCURRENCE_FAMILIES: tuple[tuple[CoOccurrenceRule, ...], ...] = (
    # Identity-linkage family. Rules are ordered strongest first and only the
    # strongest match in the family contributes, because the triple already
    # subsumes its pairs -- counting all three would double-count one signal.
    (
        CoOccurrenceRule(
            name="identity_triple",
            required=frozenset(
                {
                    EntityLabel.PERSON.value,
                    EntityLabel.DATE_OF_BIRTH.value,
                    EntityLabel.ADDRESS.value,
                }
            ),
            bonus=0.50,
            rationale=(
                "Name, date of birth and address together are the canonical "
                "re-identification triple and typically single out one person."
            ),
        ),
        CoOccurrenceRule(
            name="person_address",
            required=frozenset({EntityLabel.PERSON.value, EntityLabel.ADDRESS.value}),
            bonus=0.20,
            rationale="A name tied to a home address narrows the population sharply.",
        ),
        CoOccurrenceRule(
            name="person_dob",
            required=frozenset({EntityLabel.PERSON.value, EntityLabel.DATE_OF_BIRTH.value}),
            bonus=0.15,
            rationale="Name plus date of birth is a common account-recovery pair.",
        ),
    ),
    # Health-linkage family.
    (
        CoOccurrenceRule(
            name="person_medical",
            required=frozenset(
                {EntityLabel.PERSON.value, EntityLabel.MEDICAL_CONDITION.value}
            ),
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
            required=frozenset({EntityLabel.PERSON.value}),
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
            required=frozenset({EntityLabel.EMAIL.value, EntityLabel.PHONE.value}),
            bonus=0.10,
            rationale="Two independent contact channels ease cross-referencing.",
        ),
    ),
)
"""Linkage rules grouped into families; at most one rule per family may fire.

Identical in name, membership and bonus to the rubric's
``CO_OCCURRENCE_FAMILIES``, pinned by a test.

Note what is *absent*: no rule accepts :attr:`~ppassist.types.EntityLabel.DATE`
where it asks for ``DATE_OF_BIRTH``. The generic label exists to say the
detector could not tell whether a date was a birth date, and letting it satisfy
a birth-date slot would manufacture the strongest bonus in the table out of an
explicit admission of ignorance -- every invoice date in a query naming a
customer would fire ``person_dob``.
"""


class CategoryThresholds(BaseModel):
    """Lower bounds of each risk category above :attr:`~ppassist.types.RiskCategory.LOW`.

    The bands are half-open and contiguous, so every score in ``[0, 100]``
    falls in exactly one: Low ``[0, medium)``, Medium ``[medium, high)``, High
    ``[high, critical)``, Critical ``[critical, 100]``.

    The defaults quarter the range. They are presentation thresholds, not
    findings -- a "High" badge is this project's chosen wording for a score of
    50, not a measured property of the query.

    Examples
    --------
    >>> CategoryThresholds().category_for(24.9)
    <RiskCategory.LOW: 'low'>
    >>> CategoryThresholds().category_for(25.0)
    <RiskCategory.MEDIUM: 'medium'>
    """

    model_config = ConfigDict(frozen=True)

    medium: float = Field(default=25.0, ge=0.0, le=100.0)
    high: float = Field(default=50.0, ge=0.0, le=100.0)
    critical: float = Field(default=75.0, ge=0.0, le=100.0)

    @model_validator(mode="after")
    def _check_ascending(self) -> CategoryThresholds:
        """Reject thresholds that do not increase, which would hide a category."""
        if not self.medium < self.high < self.critical:
            msg = (
                "category thresholds must strictly increase, got "
                f"medium={self.medium}, high={self.high}, critical={self.critical}"
            )
            raise ValueError(msg)
        return self

    def category_for(self, score: float) -> RiskCategory:
        """Return the category a numeric score falls into.

        Parameters
        ----------
        score
            Risk score in ``[0, 100]``.

        Returns
        -------
        RiskCategory
            The band containing ``score``.
        """
        if score < self.medium:
            return RiskCategory.LOW
        if score < self.high:
            return RiskCategory.MEDIUM
        if score < self.critical:
            return RiskCategory.HIGH
        return RiskCategory.CRITICAL


class ScoringConfig(BaseModel):
    """Everything the scorer needs, in one validated, serialisable object.

    Construct it directly in tests, load it from a file in a run, and persist it
    beside the results so a reported number can be traced to the weights that
    produced it.

    Attributes
    ----------
    weights
        Label to standalone weight on a 0-100 scale.
    unknown_weight
        Weight for labels absent from :attr:`weights`.
    repeat_decay
        Damping applied per extra occurrence of an already-seen label.
    max_multiplier
        Ceiling on the combined linkage and density multiplier.
    density_strength
        Coefficient on the sensitive-character fraction. Zero disables the term.
    co_occurrence_families
        Linkage rule families; at most one rule fires per family.
    thresholds
        Category band boundaries.
    """

    model_config = ConfigDict(frozen=True)

    weights: dict[str, float] = Field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    unknown_weight: float = Field(default=DEFAULT_UNKNOWN_WEIGHT, ge=0.0, le=100.0)
    repeat_decay: float = Field(default=DEFAULT_REPEAT_DECAY, ge=0.0, le=1.0)
    max_multiplier: float = Field(default=DEFAULT_MAX_MULTIPLIER, ge=1.0)
    density_strength: float = Field(default=DEFAULT_DENSITY_STRENGTH, ge=0.0)
    co_occurrence_families: tuple[tuple[CoOccurrenceRule, ...], ...] = Field(
        default=DEFAULT_CO_OCCURRENCE_FAMILIES
    )
    thresholds: CategoryThresholds = Field(default_factory=CategoryThresholds)

    @model_validator(mode="after")
    def _check_weights(self) -> ScoringConfig:
        """Reject weights outside the 0-100 scale the output is defined on."""
        for label, weight in self.weights.items():
            if not 0.0 <= weight <= 100.0:
                msg = f"weight for {label!r} must be in [0, 100], got {weight}"
                raise ValueError(msg)
        return self

    def weight_for(self, entity_type: str) -> tuple[float, bool]:
        """Look up the standalone weight of a label.

        Parameters
        ----------
        entity_type
            Label as stamped on the span by whichever detector produced it.

        Returns
        -------
        tuple[float, bool]
            The weight on the 0-100 scale, and whether the label was unmodelled
            and therefore fell back to :attr:`unknown_weight`. The flag is
            returned rather than inferred by the caller so an unmodelled label
            can be surfaced in the explanation instead of quietly blending in.
        """
        weight = self.weights.get(entity_type)
        if weight is None:
            return self.unknown_weight, True
        return weight, False


DEFAULT_SCORING_CONFIG: ScoringConfig = ScoringConfig()
"""The configuration used when no file is supplied. Built from the defaults above."""


def _merge_overrides(overrides: dict[str, Any]) -> dict[str, Any]:
    """Layer a partial config document over the defaults.

    ``weights`` and ``thresholds`` merge key by key, so a file naming one weight
    changes that weight and leaves the rest alone. Anything else replaces the
    default wholesale.

    Merging matters most for ``weights``: a plain
    ``ScoringConfig(**{"weights": {"EMAIL": 30}})`` would leave a scorer that
    knows one label and falls back to :attr:`ScoringConfig.unknown_weight` for
    every other -- a config file that silently disarms the scorer is exactly the
    failure a privacy tool cannot afford.

    ``co_occurrence_families`` deliberately does *not* merge. It is a list of
    rules with no stable identity across edits, and a half-merged rule set is
    harder to reason about than a replaced one.
    """
    merged: dict[str, Any] = dict(overrides)

    weights = overrides.get("weights")
    if isinstance(weights, dict):
        merged["weights"] = {**DEFAULT_WEIGHTS, **weights}

    thresholds = overrides.get("thresholds")
    if isinstance(thresholds, dict):
        merged["thresholds"] = {**CategoryThresholds().model_dump(), **thresholds}

    return merged


def load_scoring_config(path: Path | None = None) -> ScoringConfig:
    """Load the scoring configuration, from a file when one is configured.

    Parameters
    ----------
    path
        JSON document holding any subset of :class:`ScoringConfig`'s fields.
        When ``None``, ``SCORING_CONFIG_PATH`` from the environment or ``.env``
        is used; when that is unset too, the defaults are returned unchanged.

    Returns
    -------
    ScoringConfig
        A validated configuration.

    Raises
    ------
    FileNotFoundError
        If a path was configured but does not exist. Falling back to the
        defaults would run the whole evaluation under weights nobody chose and
        report the result as though the file had been read.
    ValueError
        If the document is not a JSON object, or fails validation.

    Examples
    --------
    >>> load_scoring_config().weights["EMAIL"]
    18.0
    """
    if path is None:
        path = get_settings().scoring_config_path
    if path is None:
        return DEFAULT_SCORING_CONFIG

    if not path.exists():
        msg = f"scoring config {path} not found"
        raise FileNotFoundError(msg)

    document: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        msg = f"scoring config {path} must contain a JSON object, got {type(document).__name__}"
        raise ValueError(msg)

    return ScoringConfig(**_merge_overrides(document))
