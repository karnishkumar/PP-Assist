"""Turning detected spans into an explainable 0-100 privacy risk score.

The aggregation model
---------------------
Weights combine as a **noisy-OR** union rather than a sum::

    u          = 1 - PROD (1 - w_i)
    multiplier = 1 + linkage bonuses + density bonus      (capped)
    score      = 100 * (1 - (1 - u) ** multiplier)

where each ``w_i`` is a per-span weight in ``[0, 1]``. Three properties motivate
it, and all three matter for a risk meter a user has to trust:

1. **Bounded without clipping.** The result approaches but never reaches 100, so
   heavily-loaded queries spread across the top of the range instead of piling
   up at exactly 100. A clipped sum saturates after three or four identifiers
   and stops discriminating precisely where the stakes are highest.
2. **Monotone.** Detecting one more entity can never lower the score, so a user
   watching the meter while they type never sees it fall as they disclose more.
3. **Diminishing returns.** The tenth identifier moves the score less than the
   first, matching the intuition that re-identification is already near-certain
   by then.

This is the same functional form as
:func:`ppassist.data_gen.risk_rubric.explain_gold_risk`, implemented
independently -- see the module docstring of :mod:`ppassist.scoring.weights` for
why that duplication is deliberate and how it is kept honest.

Two things this stage deliberately does not do
----------------------------------------------
**It does not weight by detector confidence.** Tempting, and wrong here: the
layers' confidences are not calibrated against each other. Phase 2 established
this the hard way -- Presidio scored the tail of a phone number ``DATE_TIME`` at
0.85 against the pattern layer's correct ``PHONE`` at 0.80, which is why
:func:`ppassist.detection.merge._priority` refuses to let confidence decide
between a generic and a specific label. Multiplying weights by numbers that are
not comparable across layers would import that same miscalibration into the
score, and it would do so in the unsafe direction: a real identifier found by a
cautious detector would score lower than a spurious one found by a confident
one. Confidence stays where it is useful -- arbitrating overlaps in
:mod:`ppassist.detection.merge` -- and the score treats a span the engine chose
to report as a span the engine reports.

**It does not re-detect, re-merge or de-duplicate.** It scores exactly the spans
it is handed. Passing overlapping spans is legal and will double-count them;
:func:`ppassist.detection.detect` never produces those, and a caller assembling
spans by hand is responsible for the same guarantee.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from ppassist.scoring.weights import ScoringConfig, load_scoring_config
from ppassist.types import DetectionResult, RiskCategory, RiskScore, Span

__all__ = [
    "RiskScorer",
    "ScoreExplanation",
    "SpanContribution",
    "TriggeredRule",
    "explain_risk",
    "score_detection",
]

MAX_UNIT_WEIGHT: float = 0.99
"""Cap on a single span's normalised weight.

A weight of exactly 1.0 drives the noisy-OR survival term to zero, which makes
the score 100 regardless of anything else and makes the per-span decomposition
undefined (its evidence term is ``-log(0)``). The cap keeps both finite. It only
binds for a configured weight of 100.0, which the defaults never use.
"""


@dataclass(frozen=True)
class SpanContribution:
    """How one span moved the final score.

    Attributes
    ----------
    index
        Position of the span in the scored :class:`~ppassist.types.DetectionResult`,
        so the UI can tie a contribution back to highlighted text.
    span
        The span itself.
    base_weight
        Standalone weight of its label, on the 0-100 scale.
    effective_weight
        Weight actually used, in ``[0, 1]``: ``base_weight / 100`` damped by
        :attr:`~ppassist.scoring.weights.ScoringConfig.repeat_decay` raised to
        :attr:`occurrence`.
    occurrence
        How many spans with this label were already counted. ``0`` for the first
        appearance, which is the one that carries full weight.
    contribution
        Points of the final score attributable to this span. Contributions sum
        to :attr:`ScoreExplanation.score`.
    unmodelled_label
        Whether the label was absent from the weight table and fell back to
        :attr:`~ppassist.scoring.weights.ScoringConfig.unknown_weight`.
    """

    index: int
    span: Span
    base_weight: float
    effective_weight: float
    occurrence: int
    contribution: float
    unmodelled_label: bool


@dataclass(frozen=True)
class TriggeredRule:
    """A co-occurrence rule that fired, with the bonus it contributed.

    Attributes
    ----------
    name
        The rule's stable identifier, e.g. ``identity_triple``.
    bonus
        Amount it added to the multiplier, before the cap. Carried alongside the
        name so the explanation can say how much a combination cost the user,
        not merely that it applied.
    """

    name: str
    bonus: float


@dataclass(frozen=True)
class ScoreExplanation:
    """A risk score together with every intermediate term behind it.

    :class:`~ppassist.types.RiskScore` is the wire format and carries what the
    API returns; this is the full working, for the UI's explanation panel, the
    evaluation harness and anyone auditing a number in the dissertation.

    Attributes
    ----------
    score
        Final risk in ``[0, 100]``, rounded to one decimal place.
    category
        Band the score falls into.
    base_union
        Noisy-OR union of the per-span weights, in ``[0, 1]``, before any
        multiplier.
    multiplier
        Exponent actually applied, in ``[1, max_multiplier]``.
    linkage_bonus
        Total bonus contributed by co-occurrence rules, before the cap.
    density_bonus
        Bonus contributed by sensitive-character density, before the cap. Zero
        unless ``density_strength`` was raised from its default.
    coverage
        Fraction of the query's characters covered by at least one span, in
        ``[0, 1]``. Reported whether or not the density term is active, because
        it is a useful descriptive statistic on its own.
    triggered_rules
        Co-occurrence rules that fired, in family order.
    contributions
        Per-span breakdown, in the order the spans appear in the query.
    """

    score: float
    category: RiskCategory
    base_union: float
    multiplier: float
    linkage_bonus: float
    density_bonus: float
    coverage: float
    triggered_rules: tuple[TriggeredRule, ...]
    contributions: tuple[SpanContribution, ...]

    @property
    def rule_names(self) -> tuple[str, ...]:
        """Names of the fired rules, in family order."""
        return tuple(rule.name for rule in self.triggered_rules)

    def factors(self) -> dict[str, float]:
        """Build the named-factor breakdown carried on :class:`~ppassist.types.RiskScore`.

        Returns
        -------
        dict[str, float]
            ``multiplier`` (the exponent applied), ``linkage`` and ``density``
            (the two bonuses that composed it, before the cap), plus one
            ``rule.<name>`` entry per co-occurrence rule that fired, holding its
            bonus. The per-rule entries are what let the UI say *which*
            combination raised the score rather than only that something did.
        """
        factors: dict[str, float] = {
            "multiplier": self.multiplier,
            "linkage": self.linkage_bonus,
            "density": self.density_bonus,
        }
        for rule in self.triggered_rules:
            factors[f"rule.{rule.name}"] = rule.bonus
        return factors

    def to_risk_score(self) -> RiskScore:
        """Narrow the explanation to the :class:`~ppassist.types.RiskScore` wire model.

        Returns
        -------
        RiskScore
            The same numbers, keyed by span index rather than carrying the span
            objects -- the caller already has those in the
            :class:`~ppassist.types.DetectionResult` it passed in.
        """
        return RiskScore(
            score=self.score,
            category=self.category,
            per_span_contributions={c.index: c.contribution for c in self.contributions},
            factors=self.factors(),
        )


def _covered_characters(spans: Sequence[Span]) -> int:
    """Count characters covered by at least one span, without double-counting.

    Overlapping spans are not expected from
    :func:`ppassist.detection.detect`, which merges them away, but a union is
    the only definition of coverage that cannot exceed the length of the text
    and so cannot push density above 1.
    """
    covered = 0
    cursor = 0
    for start, end in sorted((span.start, span.end) for span in spans):
        if end <= cursor:
            continue
        covered += end - max(start, cursor)
        cursor = end
    return covered


class RiskScorer:
    """Scores a :class:`~ppassist.types.DetectionResult` against a configuration.

    Holds no per-query state, so one instance can serve every request. The
    configuration is injected rather than read at call time, which is what lets
    the evaluation harness score the same corpus under several weightings in one
    process and lets tests supply a two-line config.

    Parameters
    ----------
    config
        Weights, rules and thresholds to use. Defaults to
        :func:`~ppassist.scoring.weights.load_scoring_config`, which honours
        ``SCORING_CONFIG_PATH`` and otherwise uses the documented defaults.

    Examples
    --------
    >>> scorer = RiskScorer()
    >>> scorer.score(DetectionResult(original_text="nothing here", spans=[])).category
    <RiskCategory.LOW: 'low'>
    """

    def __init__(self, config: ScoringConfig | None = None) -> None:
        self._config = config if config is not None else load_scoring_config()

    @property
    def config(self) -> ScoringConfig:
        """The configuration this scorer was built with."""
        return self._config

    def score(self, detection: DetectionResult) -> RiskScore:
        """Score a detection result.

        Parameters
        ----------
        detection
            Spans to score, together with the text they index. The spans are
            taken as given: see the module docstring on what this stage does not
            re-do.

        Returns
        -------
        RiskScore
            Final score, category, per-span contributions keyed by span index,
            and the active factor breakdown.
        """
        return self.explain(detection).to_risk_score()

    def explain(self, detection: DetectionResult) -> ScoreExplanation:
        """Score a detection result and return every term behind the number.

        Parameters
        ----------
        detection
            Spans to score, together with the text they index.

        Returns
        -------
        ScoreExplanation
            The score plus the union, multiplier, fired rules, coverage and
            per-span decomposition.

        Notes
        -----
        Spans are visited in positional order, so which occurrence of a repeated
        label carries the undamped weight is decided by position and not by the
        order the detection layers happened to run. The *score* does not depend
        on that order -- the union is a product over the same multiset either
        way -- but the per-span contributions do, and an explanation that
        reshuffled between runs would be worse than no explanation.
        """
        config = self._config
        ordered = sorted(
            enumerate(detection.spans),
            key=lambda pair: (pair[1].start, pair[1].end, pair[1].entity_type),
        )

        seen: dict[str, int] = {}
        survival = 1.0
        # Evidence is the additive form of the noisy-OR: -log(survival) is the
        # sum of each span's -log(1 - w), which is what makes a principled
        # per-span split of a multiplicative score possible at all.
        evidence: list[float] = []
        details: list[tuple[int, Span, float, float, int, bool]] = []

        for index, span in ordered:
            base_weight, unmodelled = config.weight_for(span.entity_type)
            occurrence = seen.get(span.entity_type, 0)
            seen[span.entity_type] = occurrence + 1

            unit_weight = min(base_weight / 100.0, MAX_UNIT_WEIGHT)
            effective = unit_weight * (config.repeat_decay**occurrence)
            survival *= 1.0 - effective
            evidence.append(-math.log1p(-effective))
            details.append((index, span, base_weight, effective, occurrence, unmodelled))

        base_union = 1.0 - survival

        present = frozenset(seen)
        triggered: list[TriggeredRule] = []
        linkage_bonus = 0.0
        for family in config.co_occurrence_families:
            for rule in family:
                if rule.matches(present):
                    triggered.append(TriggeredRule(name=rule.name, bonus=rule.bonus))
                    linkage_bonus += rule.bonus
                    break

        text_length = len(detection.original_text)
        coverage = _covered_characters(detection.spans) / text_length if text_length else 0.0
        coverage = min(coverage, 1.0)
        density_bonus = config.density_strength * coverage

        multiplier = min(1.0 + linkage_bonus + density_bonus, config.max_multiplier)
        score = round(min(100.0 * (1.0 - survival**multiplier), 100.0), 1)

        # Split the final score across spans in proportion to their evidence, so
        # the parts sum to the whole the user was shown rather than to an
        # unrounded intermediate they never saw.
        total_evidence = sum(evidence)
        contributions = tuple(
            SpanContribution(
                index=index,
                span=span,
                base_weight=base_weight,
                effective_weight=effective,
                occurrence=occurrence,
                contribution=score * share / total_evidence if total_evidence else 0.0,
                unmodelled_label=unmodelled,
            )
            for (index, span, base_weight, effective, occurrence, unmodelled), share in zip(
                details, evidence, strict=True
            )
        )

        return ScoreExplanation(
            score=score,
            category=config.thresholds.category_for(score),
            base_union=base_union,
            multiplier=multiplier,
            linkage_bonus=linkage_bonus,
            density_bonus=density_bonus,
            coverage=coverage,
            triggered_rules=tuple(triggered),
            contributions=contributions,
        )


def score_detection(
    detection: DetectionResult,
    *,
    config: ScoringConfig | None = None,
) -> RiskScore:
    """Score a detection result with a one-off scorer.

    Convenience wrapper for callers that score a single query and do not want to
    hold a :class:`RiskScorer`. Anything scoring a corpus should build one
    scorer and reuse it, so the configuration is read once.

    Parameters
    ----------
    detection
        Spans to score, together with the text they index.
    config
        Optional configuration override.

    Returns
    -------
    RiskScore
        The score, category, per-span contributions and factor breakdown.

    Examples
    --------
    >>> span = Span(text="a@b.com", start=6, end=13, entity_type="EMAIL",
    ...             detector="pattern", confidence=0.95)
    >>> result = score_detection(DetectionResult(original_text="mail: a@b.com", spans=[span]))
    >>> result.score
    18.0
    >>> result.category
    <RiskCategory.LOW: 'low'>
    >>> result.per_span_contributions
    {0: 18.0}
    """
    return RiskScorer(config).score(detection)


def explain_risk(
    detection: DetectionResult,
    *,
    config: ScoringConfig | None = None,
) -> ScoreExplanation:
    """Score a detection result and return the full breakdown.

    Parameters
    ----------
    detection
        Spans to score, together with the text they index.
    config
        Optional configuration override.

    Returns
    -------
    ScoreExplanation
        The score plus every intermediate term.
    """
    return RiskScorer(config).explain(detection)
