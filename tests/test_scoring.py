"""Tests for the privacy-risk scorer.

Four properties carry most of the weight here:

*Agreement with the gold rubric.* :mod:`ppassist.scoring.weights` and
:mod:`ppassist.data_gen.risk_rubric` are separate implementations of the same
calibration, kept separate so phase 10 does not compare the scorer against
itself. Separate implementations drift, so the constants are compared member by
member and -- the stronger claim -- scoring a corpus example's *gold* spans is
asserted to reproduce its gold risk exactly, over both splits. When that holds,
predicted-vs-gold error is attributable to detection alone.

*Ordering.* A weak identifier must score below a strong one, and a linked set
must score above the same entities unlinked. These are the claims the risk meter
makes to a user, and they are the ones a bad weight table would break first.

*Boundedness and monotonicity.* The score stays in ``[0, 100]`` and never falls
when a span is added, over randomly generated label multisets with a fixed seed.

*Configurability.* Weights and thresholds come from a file, a partial file
layers over the defaults rather than replacing them, and a missing file raises
rather than silently reverting to defaults nobody chose.

Everything here runs offline with no model load: the scorer takes spans as data
and never invokes a detector.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import pytest

from ppassist.config import get_settings
from ppassist.data_gen import risk_rubric
from ppassist.scoring import (
    DEFAULT_SCORING_CONFIG,
    DEFAULT_WEIGHTS,
    CategoryThresholds,
    RiskScorer,
    ScoringConfig,
    explain_risk,
    load_scoring_config,
    score_detection,
)
from ppassist.types import DetectionResult, EntityLabel, RiskCategory, Span

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SPAN_LENGTH = 5
SPAN_STRIDE = 6


# --------------------------------------------------------------------------
# Fixtures and helpers
# --------------------------------------------------------------------------


def _detection(*entity_types: str, confidence: float = 0.9, padding: int = 0) -> DetectionResult:
    """Build a detection result of evenly spaced dummy spans, one per label.

    The text is filler of the right length, so offsets are valid and coverage is
    a known quantity: without padding the spans cover ``SPAN_LENGTH /
    SPAN_STRIDE`` of the text.
    """
    spans = [
        Span(
            text="x" * SPAN_LENGTH,
            start=index * SPAN_STRIDE,
            end=index * SPAN_STRIDE + SPAN_LENGTH,
            entity_type=entity_type,
            detector="test",
            confidence=confidence,
        )
        for index, entity_type in enumerate(entity_types)
    ]
    length = len(entity_types) * SPAN_STRIDE + padding
    return DetectionResult(original_text="x" * length, spans=spans)


def _score(*entity_types: str) -> float:
    """Score a detection result built from labels alone."""
    return score_detection(_detection(*entity_types)).score


def _gold_spans(row: dict[str, Any]) -> list[Span]:
    """Convert a corpus row's ground-truth spans into detector-shaped spans.

    Gold spans carry no detector or confidence because they are known rather
    than predicted, so both are filled in with placeholders. Neither affects the
    score -- ``test_confidence_does_not_change_the_score`` pins that.
    """
    return [
        Span(
            text=span["value"],
            start=span["start"],
            end=span["end"],
            entity_type=span["entity_type"],
            detector="gold",
            confidence=1.0,
        )
        for span in row["spans"]
    ]


@pytest.fixture(scope="module")
def corpus_rows() -> list[dict[str, Any]]:
    """Both committed splits, or a skip if they have not been generated."""
    rows: list[dict[str, Any]] = []
    for name in ("synthetic_train.jsonl", "synthetic_test.jsonl"):
        path = DATA_DIR / name
        if not path.exists():
            pytest.skip(f"{path} not generated; run python -m ppassist.data_gen.build_dataset")
        rows.extend(json.loads(line) for line in path.read_text(encoding="utf-8").splitlines())
    return rows


# --------------------------------------------------------------------------
# Agreement with the gold rubric
# --------------------------------------------------------------------------


def test_shared_entity_weights_match_the_gold_rubric() -> None:
    """Every label the rubric knows carries the same weight in the scorer."""
    for entity_type, weight in risk_rubric.BASE_WEIGHTS.items():
        assert DEFAULT_WEIGHTS[entity_type.value] == weight


def test_scorer_weights_cover_the_whole_canonical_vocabulary() -> None:
    """No label a detector can emit is left without a weight of its own."""
    assert set(DEFAULT_WEIGHTS) == {label.value for label in EntityLabel}


def test_date_is_the_only_weight_the_rubric_has_no_counterpart_for() -> None:
    """The scorer's vocabulary extends the rubric's by exactly ``DATE``."""
    extra = set(DEFAULT_WEIGHTS) - {entity.value for entity in risk_rubric.EntityType}
    assert extra == {EntityLabel.DATE.value}


def test_aggregation_constants_match_the_gold_rubric() -> None:
    """Decay and multiplier ceiling agree, so the two curves have the same shape."""
    assert DEFAULT_SCORING_CONFIG.repeat_decay == risk_rubric.REPEAT_DECAY
    assert DEFAULT_SCORING_CONFIG.max_multiplier == risk_rubric.MAX_MULTIPLIER


def test_co_occurrence_rules_match_the_gold_rubric() -> None:
    """Rule families agree in structure, name, membership and bonus."""
    gold_families = risk_rubric.CO_OCCURRENCE_FAMILIES
    families = DEFAULT_SCORING_CONFIG.co_occurrence_families
    assert len(families) == len(gold_families)

    for family, gold_family in zip(families, gold_families, strict=True):
        assert len(family) == len(gold_family)
        for rule, gold_rule in zip(family, gold_family, strict=True):
            assert rule.name == gold_rule.name
            assert rule.bonus == gold_rule.bonus
            assert rule.required == {entity.value for entity in gold_rule.required}
            assert rule.any_of == {entity.value for entity in gold_rule.any_of}


def test_scoring_gold_spans_reproduces_gold_risk(corpus_rows: list[dict[str, Any]]) -> None:
    """The scorer *is* the rubric when it is handed the rubric's own spans.

    This is the load-bearing test of the module. It means any difference between
    a predicted score and a gold score comes from the detector finding different
    spans, not from the two modules computing differently -- which is the whole
    reason the phase 10 error decomposition says anything.
    """
    scorer = RiskScorer()
    for row in corpus_rows:
        detection = DetectionResult(original_text=row["text"], spans=_gold_spans(row))
        assert scorer.score(detection).score == pytest.approx(row["gold_risk"], abs=0.05)


# --------------------------------------------------------------------------
# The claims the risk meter makes
# --------------------------------------------------------------------------


def test_empty_detection_scores_zero_and_low() -> None:
    """No spans means no risk, and no risk means the Low band."""
    result = score_detection(DetectionResult(original_text="what is the weather", spans=[]))
    assert result.score == 0.0
    assert result.category is RiskCategory.LOW
    assert result.per_span_contributions == {}


def test_a_low_sensitivity_entity_scores_below_a_high_sensitivity_one() -> None:
    """An organisation name is not a national insurance number."""
    assert _score(EntityLabel.ORG.value) < _score(EntityLabel.UK_NI_NUMBER.value)


def test_entity_ordering_follows_the_weight_table() -> None:
    """Scoring one entity at a time reproduces the weight table's ordering."""
    labels = sorted(DEFAULT_WEIGHTS, key=lambda label: DEFAULT_WEIGHTS[label])
    scores = [_score(label) for label in labels]
    assert scores == sorted(scores)


def test_co_occurring_identity_combo_beats_the_same_entities_unlinked() -> None:
    """The canonical re-identification triple scores above its parts.

    Two comparisons, because either alone is weak evidence. The triple beats
    each entity on its own -- which the union would give for free -- *and* it
    beats the same three spans scored with linkage switched off, which isolates
    the co-occurrence bonus from the union.
    """
    triple = (
        EntityLabel.PERSON.value,
        EntityLabel.DATE_OF_BIRTH.value,
        EntityLabel.ADDRESS.value,
    )
    linked = _score(*triple)

    for label in triple:
        assert linked > _score(label)

    unlinked_config = ScoringConfig(co_occurrence_families=())
    unlinked = score_detection(_detection(*triple), config=unlinked_config).score
    assert linked > unlinked

    explanation = explain_risk(_detection(*triple))
    assert explanation.rule_names == ("identity_triple",)


def test_only_the_strongest_rule_in_a_family_fires() -> None:
    """The triple subsumes its pairs, so it must not stack with them.

    All three identity rules match a query holding a name, a birth date and an
    address. Counting all three would charge one signal three times: 0.85 rather
    than 0.50.
    """
    explanation = explain_risk(
        _detection(
            EntityLabel.PERSON.value,
            EntityLabel.DATE_OF_BIRTH.value,
            EntityLabel.ADDRESS.value,
        )
    )
    identity_family = DEFAULT_SCORING_CONFIG.co_occurrence_families[0]
    present = frozenset(
        {
            EntityLabel.PERSON.value,
            EntityLabel.DATE_OF_BIRTH.value,
            EntityLabel.ADDRESS.value,
        }
    )
    assert all(rule.matches(present) for rule in identity_family)
    assert explanation.rule_names == ("identity_triple",)
    assert explanation.linkage_bonus == pytest.approx(0.50)


def test_rules_from_different_families_stack() -> None:
    """Linkage families are independent, so more than one may fire at once."""
    explanation = explain_risk(
        _detection(
            EntityLabel.PERSON.value,
            EntityLabel.ADDRESS.value,
            EntityLabel.MEDICAL_CONDITION.value,
            EntityLabel.EMAIL.value,
            EntityLabel.PHONE.value,
        )
    )
    assert set(explanation.rule_names) == {"person_address", "person_medical", "contact_pair"}


def test_a_generic_date_does_not_satisfy_a_date_of_birth_rule() -> None:
    """``DATE`` means "I cannot tell"; it must not buy the birth-date bonus."""
    explanation = explain_risk(_detection(EntityLabel.PERSON.value, EntityLabel.DATE.value))
    assert explanation.rule_names == ()
    assert explanation.linkage_bonus == 0.0


def test_a_generic_date_scores_below_a_date_of_birth() -> None:
    """The weaker claim about the same characters carries the lower weight."""
    assert _score(EntityLabel.DATE.value) < _score(EntityLabel.DATE_OF_BIRTH.value)


def test_repeated_labels_are_damped() -> None:
    """A second phone number adds less than the first."""
    one = _score(EntityLabel.PHONE.value)
    two = _score(EntityLabel.PHONE.value, EntityLabel.PHONE.value)
    three = _score(EntityLabel.PHONE.value, EntityLabel.PHONE.value, EntityLabel.PHONE.value)
    assert one < two < three
    assert (three - two) < (two - one)


def test_first_occurrence_of_a_label_carries_the_undamped_weight() -> None:
    """Damping is positional and starts at the second occurrence, not the first."""
    explanation = explain_risk(_detection(EntityLabel.PHONE.value, EntityLabel.PHONE.value))
    first, second = explanation.contributions
    assert first.occurrence == 0
    assert first.effective_weight == pytest.approx(0.20)
    assert second.occurrence == 1
    assert second.effective_weight == pytest.approx(0.10)


# --------------------------------------------------------------------------
# Boundedness, monotonicity and determinism
# --------------------------------------------------------------------------


def _random_labels(rng: random.Random) -> list[str]:
    """Draw a random multiset of labels, repeats included."""
    vocabulary = [*DEFAULT_WEIGHTS, "URL", "NRP"]
    return [rng.choice(vocabulary) for _ in range(rng.randint(0, 12))]


def test_score_stays_within_zero_and_one_hundred() -> None:
    """Boundedness holds across random label multisets, defaults and extremes."""
    rng = random.Random(42)
    for _ in range(300):
        assert 0.0 <= _score(*_random_labels(rng)) <= 100.0

    saturated = [EntityLabel.UK_NI_NUMBER.value] * 40 + [EntityLabel.CREDIT_CARD.value] * 40
    assert 0.0 <= _score(*saturated) <= 100.0

    ceiling = ScoringConfig(weights=dict.fromkeys(DEFAULT_WEIGHTS, 100.0))
    result = score_detection(_detection(*saturated), config=ceiling)
    assert 0.0 <= result.score <= 100.0


def test_adding_a_span_never_lowers_the_score() -> None:
    """Monotonicity: the meter never falls as the user discloses more."""
    rng = random.Random(42)
    for _ in range(200):
        labels = _random_labels(rng)
        extra = rng.choice(list(DEFAULT_WEIGHTS))
        assert _score(*labels, extra) >= _score(*labels)


def test_score_is_invariant_under_span_order() -> None:
    """Shuffling the spans changes nothing about the number."""
    rng = random.Random(42)
    labels = [
        EntityLabel.PERSON.value,
        EntityLabel.EMAIL.value,
        EntityLabel.PHONE.value,
        EntityLabel.PHONE.value,
        EntityLabel.ADDRESS.value,
    ]
    detection = _detection(*labels)
    expected = score_detection(detection).score

    for _ in range(25):
        shuffled = list(detection.spans)
        rng.shuffle(shuffled)
        reordered = DetectionResult(original_text=detection.original_text, spans=shuffled)
        assert score_detection(reordered).score == expected


def test_contributions_are_positional_and_keyed_by_span_index() -> None:
    """Explanations are ordered by position, and keys index the input list."""
    spans = _detection(EntityLabel.EMAIL.value, EntityLabel.PHONE.value).spans
    reversed_input = DetectionResult(original_text="x" * 12, spans=list(reversed(spans)))
    explanation = explain_risk(reversed_input)

    assert [c.span.start for c in explanation.contributions] == [0, 6]
    assert [c.index for c in explanation.contributions] == [1, 0]
    assert set(explanation.to_risk_score().per_span_contributions) == {0, 1}


def test_contributions_sum_to_the_score() -> None:
    """The parts add up to the whole the user was shown."""
    rng = random.Random(42)
    for _ in range(100):
        labels = _random_labels(rng)
        explanation = explain_risk(_detection(*labels))
        total = sum(c.contribution for c in explanation.contributions)
        assert total == pytest.approx(explanation.score, abs=1e-9)


def test_a_heavier_span_contributes_more_than_a_lighter_one() -> None:
    """Per-span attribution follows the weights, so the breakdown explains."""
    explanation = explain_risk(
        _detection(EntityLabel.ORG.value, EntityLabel.CREDIT_CARD.value)
    )
    organisation, card = explanation.contributions
    assert card.contribution > organisation.contribution


def test_confidence_does_not_change_the_score() -> None:
    """Detector confidence is deliberately not a weight.

    Cross-layer confidences are not calibrated against each other -- the finding
    that forced :func:`ppassist.detection.merge._priority` to rank generic
    labels last regardless of score. Using them as multipliers would let a
    confident wrong guess outweigh a cautious right one. Pinned so that
    introducing confidence weighting has to be a deliberate change.
    """
    labels = (EntityLabel.PERSON.value, EntityLabel.CREDIT_CARD.value)
    assert _score(*labels) == score_detection(_detection(*labels, confidence=0.05)).score


# --------------------------------------------------------------------------
# Unmodelled labels
# --------------------------------------------------------------------------


def test_an_unmodelled_label_scores_at_the_fallback_weight() -> None:
    """A label outside the table registers, below everything that is in it."""
    explanation = explain_risk(_detection("CRYPTO"))
    contribution = explanation.contributions[0]
    assert contribution.unmodelled_label is True
    assert contribution.base_weight == DEFAULT_SCORING_CONFIG.unknown_weight
    assert 0.0 < explanation.score < _score(EntityLabel.ORG.value)


def test_a_modelled_label_is_not_flagged_as_unmodelled() -> None:
    """The flag distinguishes a fallback from a real lookup."""
    explanation = explain_risk(_detection(EntityLabel.EMAIL.value))
    assert explanation.contributions[0].unmodelled_label is False


# --------------------------------------------------------------------------
# Categories
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("score", "expected"),
    [
        (0.0, RiskCategory.LOW),
        (24.9, RiskCategory.LOW),
        (25.0, RiskCategory.MEDIUM),
        (49.9, RiskCategory.MEDIUM),
        (50.0, RiskCategory.HIGH),
        (74.9, RiskCategory.HIGH),
        (75.0, RiskCategory.CRITICAL),
        (100.0, RiskCategory.CRITICAL),
    ],
)
def test_category_bands_are_contiguous_and_half_open(
    score: float, expected: RiskCategory
) -> None:
    assert CategoryThresholds().category_for(score) is expected


def test_thresholds_must_increase() -> None:
    """A non-ascending set of thresholds would make a category unreachable."""
    with pytest.raises(ValueError, match="strictly increase"):
        CategoryThresholds(medium=50.0, high=25.0)


# --------------------------------------------------------------------------
# Density
# --------------------------------------------------------------------------


def test_density_is_inert_by_default() -> None:
    """Shipped off, so predicted-vs-gold error stays attributable to detection."""
    assert DEFAULT_SCORING_CONFIG.density_strength == 0.0
    sparse = explain_risk(_detection(EntityLabel.EMAIL.value, padding=500))
    dense = explain_risk(_detection(EntityLabel.EMAIL.value))
    assert sparse.density_bonus == 0.0
    assert sparse.score == dense.score
    assert sparse.coverage < dense.coverage


def test_density_raises_the_score_when_enabled() -> None:
    """Enabled, a query that is mostly sensitive scores above a mostly-innocuous one."""
    config = ScoringConfig(density_strength=0.5)
    sparse = score_detection(_detection(EntityLabel.EMAIL.value, padding=500), config=config)
    dense = score_detection(_detection(EntityLabel.EMAIL.value), config=config)
    assert dense.score > sparse.score
    assert dense.factors["density"] > sparse.factors["density"]


def test_coverage_counts_overlapping_spans_once() -> None:
    """Union, not sum, so density cannot exceed 1 on overlapping input."""
    overlapping = DetectionResult(
        original_text="x" * 10,
        spans=[
            Span(
                text="x" * 8,
                start=0,
                end=8,
                entity_type=EntityLabel.ADDRESS.value,
                detector="test",
                confidence=0.9,
            ),
            Span(
                text="x" * 8,
                start=2,
                end=10,
                entity_type=EntityLabel.PERSON.value,
                detector="test",
                confidence=0.9,
            ),
        ],
    )
    assert explain_risk(overlapping).coverage == pytest.approx(1.0)


def test_multiplier_is_capped() -> None:
    """Linkage and density share one ceiling, so density cannot lift the cap."""
    config = ScoringConfig(density_strength=5.0)
    explanation = explain_risk(
        _detection(
            EntityLabel.PERSON.value,
            EntityLabel.DATE_OF_BIRTH.value,
            EntityLabel.ADDRESS.value,
        ),
        config=config,
    )
    assert explanation.linkage_bonus + explanation.density_bonus > config.max_multiplier - 1.0
    assert explanation.multiplier == config.max_multiplier


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------


def test_weights_are_tunable_without_a_code_change(tmp_path: Path) -> None:
    """A config file changes the score the module produces."""
    path = tmp_path / "scoring.json"
    path.write_text(json.dumps({"weights": {EntityLabel.ORG.value: 90.0}}), encoding="utf-8")
    config = load_scoring_config(path)

    assert config.weights[EntityLabel.ORG.value] == 90.0
    raised = score_detection(_detection(EntityLabel.ORG.value), config=config).score
    assert raised > _score(EntityLabel.ORG.value)


def test_a_partial_weight_file_layers_over_the_defaults(tmp_path: Path) -> None:
    """Naming one weight must not silently discard the other thirteen.

    A file that replaced the table wholesale would leave every unnamed label
    falling back to ``unknown_weight`` -- a config that quietly disarms the
    scorer, which is the worst kind of configuration bug for a privacy tool.
    """
    path = tmp_path / "scoring.json"
    path.write_text(json.dumps({"weights": {EntityLabel.ORG.value: 90.0}}), encoding="utf-8")
    config = load_scoring_config(path)

    assert set(config.weights) == set(DEFAULT_WEIGHTS)
    assert config.weights[EntityLabel.CREDIT_CARD.value] == DEFAULT_WEIGHTS["CREDIT_CARD"]


def test_a_partial_threshold_file_layers_over_the_defaults(tmp_path: Path) -> None:
    """Thresholds merge key by key too, and change the reported category."""
    path = tmp_path / "scoring.json"
    path.write_text(json.dumps({"thresholds": {"medium": 5.0}}), encoding="utf-8")
    config = load_scoring_config(path)

    assert config.thresholds.medium == 5.0
    assert config.thresholds.high == CategoryThresholds().high
    assert score_detection(_detection(EntityLabel.ORG.value), config=config).category is (
        RiskCategory.MEDIUM
    )
    assert score_detection(_detection(EntityLabel.ORG.value)).category is RiskCategory.LOW


def test_a_missing_config_file_raises(tmp_path: Path) -> None:
    """Silently reverting to defaults would misreport which weights ran."""
    with pytest.raises(FileNotFoundError):
        load_scoring_config(tmp_path / "absent.json")


def test_a_non_object_config_file_raises(tmp_path: Path) -> None:
    path = tmp_path / "scoring.json"
    path.write_text(json.dumps([1, 2, 3]), encoding="utf-8")
    with pytest.raises(ValueError, match="must contain a JSON object"):
        load_scoring_config(path)


def test_an_out_of_range_weight_is_rejected() -> None:
    """Weights live on the same 0-100 scale as the output."""
    with pytest.raises(ValueError, match=r"must be in \[0, 100\]"):
        ScoringConfig(weights={EntityLabel.ORG.value: 140.0})


def test_no_config_path_uses_the_documented_defaults() -> None:
    """The zero-configuration path is the documented one."""
    if get_settings().scoring_config_path is not None:
        pytest.skip("SCORING_CONFIG_PATH is set in this environment")
    assert load_scoring_config() is DEFAULT_SCORING_CONFIG


def test_a_scorer_reuses_its_configuration() -> None:
    """Injected configuration is held, not re-read per query."""
    config = ScoringConfig(weights={EntityLabel.ORG.value: 90.0})
    scorer = RiskScorer(config)
    assert scorer.config is config
    assert scorer.score(_detection(EntityLabel.ORG.value)).score == pytest.approx(
        score_detection(_detection(EntityLabel.ORG.value), config=config).score
    )
