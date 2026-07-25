"""Tests for the synthetic corpus generator and the gold risk rubric.

The offset tests matter most: if a labelled span does not actually index its
own value, every detection precision/recall number computed later is wrong in a
way that is invisible downstream.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from ppassist.data_gen import generate_dataset
from ppassist.data_gen.build_dataset import main as build_main
from ppassist.data_gen.generator import (
    DENSITY_MIX,
    DOB_REFERENCE_DATE,
    Density,
    LabeledSpan,
    SyntheticExample,
    SyntheticQueryGenerator,
    luhn_is_valid,
)
from ppassist.data_gen.risk_rubric import (
    BASE_WEIGHTS,
    MAX_MULTIPLIER,
    EntityType,
    compute_gold_risk,
    explain_gold_risk,
)

CORPUS_SIZE = 400


@pytest.fixture(scope="module")
def corpus() -> list[SyntheticExample]:
    """A single generated corpus shared by the survey-style tests."""
    return generate_dataset(CORPUS_SIZE, seed=42, id_prefix="test")


# ---------------------------------------------------------------------------
# Offset correctness -- the corpus invariant
# ---------------------------------------------------------------------------


def test_every_span_indexes_its_labeled_value(corpus: list[SyntheticExample]) -> None:
    mismatches = [
        (example.id, span.start, span.end, span.value, example.text[span.start : span.end])
        for example in corpus
        for span in example.spans
        if example.text[span.start : span.end] != span.value
    ]
    assert mismatches == []


def test_spans_stay_within_text_bounds(corpus: list[SyntheticExample]) -> None:
    for example in corpus:
        for span in example.spans:
            assert 0 <= span.start < span.end <= len(example.text)


def test_spans_are_sorted_and_non_overlapping(corpus: list[SyntheticExample]) -> None:
    for example in corpus:
        previous_end = -1
        for span in example.spans:
            assert span.start >= previous_end, f"overlapping spans in {example.id}"
            previous_end = span.end


def test_repeated_entity_slots_get_separate_spans() -> None:
    """A template mentioning two people must label both, not just the first."""
    text = "Merge records for Ada Lovelace and Grace Hopper."
    example = SyntheticExample(
        id="x",
        text=text,
        spans=[
            LabeledSpan(start=18, end=30, entity_type=EntityType.PERSON, value="Ada Lovelace"),
            LabeledSpan(start=35, end=47, entity_type=EntityType.PERSON, value="Grace Hopper"),
        ],
        gold_risk=compute_gold_risk([EntityType.PERSON, EntityType.PERSON]),
    )
    assert [example.text[s.start : s.end] for s in example.spans] == [
        "Ada Lovelace",
        "Grace Hopper",
    ]


def test_example_rejects_span_that_does_not_match_text() -> None:
    """Right length, wrong offsets -- the failure mode a str.find() bug produces."""
    with pytest.raises(ValidationError, match="but is labelled"):
        SyntheticExample(
            id="x",
            text="Contact Ada Lovelace today.",
            spans=[
                # text[0:7] is "Contact", not the name it claims to mark.
                LabeledSpan(start=0, end=7, entity_type=EntityType.PERSON, value="Ada Lov")
            ],
            gold_risk=12.0,
        )


def test_example_rejects_span_past_end_of_text() -> None:
    with pytest.raises(ValidationError):
        SyntheticExample(
            id="x",
            text="short",
            spans=[LabeledSpan(start=0, end=20, entity_type=EntityType.PERSON, value="x" * 20)],
            gold_risk=12.0,
        )


def test_example_rejects_unsorted_spans() -> None:
    text = "Ada Lovelace and Grace Hopper"
    with pytest.raises(ValidationError):
        SyntheticExample(
            id="x",
            text=text,
            spans=[
                LabeledSpan(start=17, end=29, entity_type=EntityType.PERSON, value="Grace Hopper"),
                LabeledSpan(start=0, end=12, entity_type=EntityType.PERSON, value="Ada Lovelace"),
            ],
            gold_risk=12.0,
        )


def test_labeled_span_rejects_length_mismatch() -> None:
    with pytest.raises(ValidationError):
        LabeledSpan(start=0, end=3, entity_type=EntityType.PERSON, value="much longer value")


# ---------------------------------------------------------------------------
# Gold risk
# ---------------------------------------------------------------------------


def test_gold_risk_within_bounds(corpus: list[SyntheticExample]) -> None:
    for example in corpus:
        assert 0.0 <= example.gold_risk <= 100.0


def test_clean_examples_score_zero(corpus: list[SyntheticExample]) -> None:
    clean = [example for example in corpus if not example.spans]
    assert clean, "corpus contains no clean examples"
    assert all(example.gold_risk == 0.0 for example in clean)


def test_only_clean_examples_score_zero(corpus: list[SyntheticExample]) -> None:
    """A labelled example must never score 0, or clean/dirty is unlearnable."""
    for example in corpus:
        if example.spans:
            assert example.gold_risk > 0.0


def test_empty_entity_list_scores_zero() -> None:
    assert compute_gold_risk([]) == 0.0


def test_single_entity_scores_its_base_weight() -> None:
    for entity_type, weight in BASE_WEIGHTS.items():
        assert compute_gold_risk([entity_type]) == pytest.approx(weight, abs=0.05)


def test_risk_is_monotone_in_added_entities() -> None:
    """Adding an entity must never lower the score."""
    running: list[EntityType] = []
    previous = 0.0
    for entity_type in EntityType:
        running.append(entity_type)
        current = compute_gold_risk(running)
        assert current >= previous
        previous = current


def test_repeats_add_less_than_new_types() -> None:
    two_phones = compute_gold_risk([EntityType.PHONE, EntityType.PHONE])
    one_phone = compute_gold_risk([EntityType.PHONE])
    assert one_phone < two_phones < 2 * one_phone


def test_identity_triple_raises_risk_above_its_parts() -> None:
    parts = [EntityType.PERSON, EntityType.DATE_OF_BIRTH, EntityType.ADDRESS]
    breakdown = explain_gold_risk(parts)
    assert "identity_triple" in breakdown.triggered_rules
    # The weaker pair rules are in the same family and must not also fire.
    assert "person_address" not in breakdown.triggered_rules
    assert "person_dob" not in breakdown.triggered_rules


def test_multiplier_respects_ceiling() -> None:
    breakdown = explain_gold_risk(list(EntityType))
    assert 1.0 <= breakdown.multiplier <= MAX_MULTIPLIER


def test_realistic_dense_example_leaves_headroom() -> None:
    """A realistic worst case must stay under 100 so the top of the scale discriminates."""
    realistic_worst_case = [
        EntityType.PERSON,
        EntityType.DATE_OF_BIRTH,
        EntityType.ADDRESS,
        EntityType.UK_NI_NUMBER,
        EntityType.EMAIL,
        EntityType.PHONE,
    ]
    score = compute_gold_risk(realistic_worst_case)
    assert 85.0 < score < 100.0


def test_extreme_density_saturates_without_exceeding_the_scale() -> None:
    """At absurd density the rounded score may reach 100.0, but never passes it."""
    assert compute_gold_risk(list(EntityType) * 3) == 100.0


def test_corpus_spans_the_risk_range(corpus: list[SyntheticExample]) -> None:
    risks = [example.gold_risk for example in corpus]
    assert min(risks) == 0.0
    assert max(risks) > 80.0


# ---------------------------------------------------------------------------
# Value quality
# ---------------------------------------------------------------------------


def test_credit_cards_are_luhn_valid(corpus: list[SyntheticExample]) -> None:
    cards = [
        span.value
        for example in corpus
        for span in example.spans
        if span.entity_type is EntityType.CREDIT_CARD
    ]
    assert cards, "corpus contains no credit card numbers"
    assert all(luhn_is_valid(card) for card in cards)


def test_ni_numbers_match_the_published_format(corpus: list[SyntheticExample]) -> None:
    import re

    pattern = re.compile(r"^[A-CEGHJ-PR-TW-Z][A-CEGHJ-NPR-TW-Z] ?\d{2} ?\d{2} ?\d{2} ?[A-D]$")
    invalid_prefixes = {"BG", "GB", "NK", "KN", "TN", "NT", "ZZ"}
    numbers = [
        span.value
        for example in corpus
        for span in example.spans
        if span.entity_type is EntityType.UK_NI_NUMBER
    ]
    assert numbers, "corpus contains no NI numbers"
    for number in numbers:
        assert pattern.match(number), number
        assert number[:2] not in invalid_prefixes, number


def test_text_is_single_line(corpus: list[SyntheticExample]) -> None:
    """Addresses are flattened, so no example should contain a newline."""
    assert all("\n" not in example.text for example in corpus)


def test_all_entity_types_appear(corpus: list[SyntheticExample]) -> None:
    seen = {span.entity_type for example in corpus for span in example.spans}
    assert seen == set(EntityType)


def test_ids_are_unique(corpus: list[SyntheticExample]) -> None:
    ids = [example.id for example in corpus]
    assert len(set(ids)) == len(ids)


def test_texts_are_distinct(corpus: list[SyntheticExample]) -> None:
    texts = [example.text for example in corpus]
    assert len(set(texts)) == len(texts)


# ---------------------------------------------------------------------------
# Determinism and configuration
# ---------------------------------------------------------------------------


def test_same_seed_reproduces_identical_corpus() -> None:
    first = generate_dataset(40, seed=7, id_prefix="a")
    second = generate_dataset(40, seed=7, id_prefix="a")
    assert [e.model_dump() for e in first] == [e.model_dump() for e in second]


def test_different_seeds_produce_different_corpora() -> None:
    first = generate_dataset(40, seed=7, id_prefix="a")
    second = generate_dataset(40, seed=8, id_prefix="a")
    assert [e.text for e in first] != [e.text for e in second]


def test_committed_corpus_regenerates_byte_identically() -> None:
    """The shipped corpus is exactly what the generator produces at seed 42.

    This is the regression guard for the reproducibility fix. Dates of birth are
    now anchored to :data:`DOB_REFERENCE_DATE` rather than ``today``; because this
    test runs after the corpus's build date, a return to ``fake.date_of_birth()``
    -- which reads the wall clock -- would shift every DOB and fail here. It also
    catches the quieter error of regenerating the committed corpus without
    re-running the evaluations that read it: the two would simply stop matching.
    """
    train_path = Path(__file__).resolve().parents[1] / "data" / "synthetic_train.jsonl"
    committed = train_path.read_text(encoding="utf-8").splitlines()
    regenerated = generate_dataset(len(committed), seed=42, id_prefix="train")
    # Serialise exactly as build_dataset.write_jsonl does, so this is byte-level.
    produced = [json.dumps(example.model_dump(), ensure_ascii=False) for example in regenerated]
    assert produced == committed


def test_dates_of_birth_fall_in_the_anchored_age_window() -> None:
    """Every generated DOB sits 18-89 years before the fixed reference date."""
    oldest = DOB_REFERENCE_DATE.year - 89
    youngest = DOB_REFERENCE_DATE.year - 18
    corpus = generate_dataset(200, seed=11, id_prefix="a")
    years = [
        int(span.value[:4]) if span.value[4:5] == "-" else int(span.value[-4:])
        for example in corpus
        for span in example.spans
        if span.entity_type is EntityType.DATE_OF_BIRTH
    ]
    assert years, "expected at least one date of birth in the sample"
    assert all(oldest <= year <= youngest for year in years)


def test_exclude_texts_is_respected() -> None:
    first = generate_dataset(50, seed=1, id_prefix="a")
    excluded = {example.text for example in first}
    second = SyntheticQueryGenerator(seed=1, id_prefix="b").generate(50, exclude_texts=excluded)
    assert not excluded & {example.text for example in second}


def test_density_mix_sums_to_one() -> None:
    assert sum(DENSITY_MIX.values()) == pytest.approx(1.0)


def test_generate_rejects_negative_count() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        SyntheticQueryGenerator(seed=1).generate(-1)


def test_generate_zero_returns_empty() -> None:
    assert SyntheticQueryGenerator(seed=1).generate(0) == []


# ---------------------------------------------------------------------------
# Density composition
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("count", [1, 7, 100, 500, 1234])
def test_quotas_sum_to_requested_count(count: int) -> None:
    assert sum(SyntheticQueryGenerator.quotas(count).values()) == count


def test_clean_share_matches_the_quota_exactly() -> None:
    """The regression this replaced: clean share used to decay with corpus size."""
    for count in (200, 500, 1500):
        corpus = generate_dataset(count, seed=3, id_prefix="q")
        clean = sum(1 for example in corpus if not example.spans)
        assert clean == round(count * DENSITY_MIX[Density.CLEAN])


def test_bands_are_interleaved_not_grouped() -> None:
    """Clean examples must not all land at the front of the file."""
    corpus = generate_dataset(200, seed=5, id_prefix="q")
    clean_positions = [i for i, example in enumerate(corpus) if not example.spans]
    assert max(clean_positions) > len(corpus) // 2


def test_band_that_cannot_fill_its_quota_fails_loudly(monkeypatch: pytest.MonkeyPatch) -> None:
    """A too-small template space must raise, not silently reshape the corpus."""
    single = {density: ("One fixed sentence with no slots.",) for density in Density}
    monkeypatch.setattr("ppassist.data_gen.generator.TEMPLATES", single)
    with pytest.raises(RuntimeError, match="exhausted"):
        SyntheticQueryGenerator(seed=1).generate(50)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_cli_writes_disjoint_splits_and_preview(tmp_path: Path) -> None:
    exit_code = build_main(
        ["--train", "60", "--test", "20", "--seed", "42", "--out-dir", str(tmp_path)]
    )
    assert exit_code == 0

    train_path = tmp_path / "synthetic_train.jsonl"
    test_path = tmp_path / "synthetic_test.jsonl"
    preview_path = tmp_path / "sample_preview.md"
    assert train_path.exists() and test_path.exists() and preview_path.exists()

    train = [json.loads(line) for line in train_path.read_text(encoding="utf-8").splitlines()]
    test = [json.loads(line) for line in test_path.read_text(encoding="utf-8").splitlines()]
    assert len(train) == 60
    assert len(test) == 20
    assert not {row["text"] for row in train} & {row["text"] for row in test}

    # Round-trip through the model to confirm the on-disk shape is the contract.
    for row in train:
        assert set(row) == {"id", "text", "spans", "gold_risk"}
        SyntheticExample.model_validate(row)

    preview = preview_path.read_text(encoding="utf-8")
    assert "# Synthetic corpus preview" in preview
    assert "[[" in preview


def test_cli_rejects_non_positive_counts(tmp_path: Path) -> None:
    assert build_main(["--train", "0", "--test", "5", "--out-dir", str(tmp_path)]) == 2
