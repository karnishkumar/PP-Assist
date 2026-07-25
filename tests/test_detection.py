"""Tests for the multi-layer detection engine.

Three properties carry most of the weight here:

*Offsets.* Every span a layer emits must index its own text in the original
query. A wrong offset is invisible downstream -- it silently sanitizes the wrong
characters and silently miscounts precision.

*Validation actually rejects.* The pattern layer's claim to high confidence
rests entirely on its checksums, so the tests assert that a card failing Luhn,
an IBAN failing mod-97 and an NI number with an unissued prefix are all thrown
away, not merely scored lower.

*Merge is deterministic.* The layers may return their spans in any order, so the
merged result is asserted to be invariant under shuffling the input.

The pattern, merge and semantic layers are tested with no network and no model
load. Only the Presidio tests build an engine, behind a module-scoped fixture.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any

import pytest

from ppassist.data_gen.generator import luhn_is_valid as corpus_luhn_is_valid
from ppassist.data_gen.risk_rubric import EntityType
from ppassist.detection import AddressDetector, PatternDetector, detect, merge_spans
from ppassist.detection.merge import SPECIFICITY, spans_overlap
from ppassist.detection.pattern import (
    PATTERN_RULES,
    PatternRule,
    iban_is_valid,
    luhn_is_valid,
    ni_number_is_valid,
)
from ppassist.detection.semantic import (
    MAX_SPANS,
    SemanticDetector,
    parse_semantic_response,
)
from ppassist.types import EntityLabel, Span

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CORPUS_SAMPLE = 50


# --------------------------------------------------------------------------
# Fixtures and helpers
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def corpus_rows() -> list[dict[str, Any]]:
    """The committed test split, or a skip if it has not been generated."""
    path = DATA_DIR / "synthetic_test.jsonl"
    if not path.exists():
        pytest.skip(f"{path} missing; run python -m ppassist.data_gen.build_dataset")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


@pytest.fixture(scope="module")
def pattern_detector() -> PatternDetector:
    """The default pattern layer; cheap enough to share."""
    return PatternDetector()


def make_span(
    text: str,
    start: int,
    entity_type: str,
    detector: str = "test",
    confidence: float = 0.9,
) -> Span:
    """Build a span whose offsets are consistent by construction."""
    return Span(
        text=text,
        start=start,
        end=start + len(text),
        entity_type=entity_type,
        detector=detector,
        confidence=confidence,
    )


class FakeClient:
    """An LLM client that returns a canned response, or raises.

    Stands in for :mod:`ppassist.llm` so the semantic layer is testable offline
    and with no API key, as the project's coding rules require.
    """

    def __init__(self, response: object = "", error: Exception | None = None) -> None:
        self.response = response
        self.error = error
        self.prompts: list[str] = []

    def complete(self, prompt: str) -> str:
        """Record the prompt and return the canned response."""
        self.prompts.append(prompt)
        if self.error is not None:
            raise self.error
        return self.response  # type: ignore[return-value]


# --------------------------------------------------------------------------
# Vocabulary
# --------------------------------------------------------------------------


def test_canonical_vocabulary_covers_every_gold_entity_type() -> None:
    """Detector labels must be nameable in the same words as the ground truth.

    The two enums are intentionally not linked by an import, so nothing but this
    test stops them drifting apart -- and if they drift, every precision and
    recall number silently counts a correct detection as a miss.
    """
    gold = {member.value for member in EntityType}
    canonical = {member.value for member in EntityLabel}
    assert gold <= canonical, f"gold types missing from EntityLabel: {sorted(gold - canonical)}"


def test_only_date_is_canonical_without_a_gold_counterpart() -> None:
    """Any *other* extra label would mean a detector can emit an unscorable type."""
    gold = {member.value for member in EntityType}
    canonical = {member.value for member in EntityLabel}
    assert canonical - gold == {EntityLabel.DATE.value}


def test_every_canonical_label_has_a_merge_specificity() -> None:
    """A label missing from the table would be treated as unknown and rank last."""
    missing = {member.value for member in EntityLabel} - set(SPECIFICITY)
    assert not missing, f"labels absent from SPECIFICITY: {sorted(missing)}"


# --------------------------------------------------------------------------
# Pattern layer: known values
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "value", "entity_type"),
    [
        ("Mail ada.lovelace@example.com about it", "ada.lovelace@example.com", "EMAIL"),
        ("Ring me on 020 7946 0958 tomorrow", "020 7946 0958", "PHONE"),
        ("Call +44 7700 900123 please", "+44 7700 900123", "PHONE"),
        ("Card 4111111111111111 was declined", "4111111111111111", "CREDIT_CARD"),
        ("Card 4111 1111 1111 1111 was declined", "4111 1111 1111 1111", "CREDIT_CARD"),
        ("NI AB123456C is on file", "AB123456C", "UK_NI_NUMBER"),
        ("NI AB 12 34 56 C is on file", "AB 12 34 56 C", "UK_NI_NUMBER"),
        ("Send it to GB33BUKB20201555555555 today", "GB33BUKB20201555555555", "IBAN"),
        ("Login from 192.168.10.254 flagged", "192.168.10.254", "IP_ADDRESS"),
        ("A charge of £170,115.00 appeared", "£170,115.00", "FINANCIAL_AMOUNT"),
        ("A charge of GBP 140,264.25 appeared", "GBP 140,264.25", "FINANCIAL_AMOUNT"),
        ("A charge of £30,000 appeared", "£30,000", "FINANCIAL_AMOUNT"),
        ("Her passport 123456789 expires soon", "123456789", "PASSPORT"),
        ("Born 31/12/1946 in Leeds", "31/12/1946", "DATE_OF_BIRTH"),
        ("Date of birth 1946-12-31 on file", "1946-12-31", "DATE_OF_BIRTH"),
        ("Born 31 Dec 1946 in Leeds", "31 Dec 1946", "DATE_OF_BIRTH"),
        ("The invoice is dated 05/04/2024", "05/04/2024", "DATE"),
    ],
)
def test_pattern_layer_finds_known_values(
    pattern_detector: PatternDetector, text: str, value: str, entity_type: str
) -> None:
    """Each structured type is detected with the exact expected substring."""
    found = {(span.entity_type, span.text) for span in pattern_detector.detect(text)}
    assert (entity_type, value) in found


def test_pattern_offsets_index_their_own_text(pattern_detector: PatternDetector) -> None:
    """The invariant the whole pipeline rests on."""
    text = (
        "Refund 4111111111111111 to ada@example.com, NI AB123456C, "
        "born 31/12/1946, from 10.0.0.1"
    )
    spans = pattern_detector.detect(text)
    assert spans
    for span in spans:
        assert text[span.start : span.end] == span.text


def test_pattern_layer_stamps_its_own_name(pattern_detector: PatternDetector) -> None:
    """Spans must be attributable, or the layers cannot be compared or ablated."""
    spans = pattern_detector.detect("Card 4111111111111111")
    assert spans and all(span.detector == "pattern" for span in spans)


def test_pattern_layer_is_silent_on_clean_text(pattern_detector: PatternDetector) -> None:
    """Clean corpus text carries no proper nouns, so any hit is a false positive."""
    text = "Give me a checklist for reviewing meeting notes in the staff intranet each month."
    assert pattern_detector.detect(text) == []


def test_medical_conditions_are_deliberately_not_pattern_matched(
    pattern_detector: PatternDetector,
) -> None:
    """Pins an intentional gap, so a later gazetteer has to be a deliberate act.

    A condition list detector would be scored against a corpus whose conditions
    come from a curated list in the generator, so it would look excellent and
    measure nothing. Recognising a diagnosis in prose belongs to the semantic
    layer; until then this type has zero recall and the evaluation must say so.
    """
    spans = pattern_detector.detect("She was diagnosed with type 2 diabetes last year")
    assert not [span for span in spans if span.entity_type == "MEDICAL_CONDITION"]


def test_pattern_output_order_is_positional(pattern_detector: PatternDetector) -> None:
    """Output order must not leak the order rules happen to be declared in."""
    spans = pattern_detector.detect("Card 4111111111111111 emailed to ada@example.com on 1/2/2024")
    starts = [span.start for span in spans]
    assert starts == sorted(starts)


# --------------------------------------------------------------------------
# Pattern layer: validators reject
# --------------------------------------------------------------------------


def test_luhn_accepts_a_valid_card() -> None:
    assert luhn_is_valid("4111111111111111")


@pytest.mark.parametrize(
    "number",
    [
        "4111111111111112",  # last digit altered, checksum now fails
        "1234567890123456",
        "4111 1111 1111 1112",
    ],
)
def test_luhn_rejects_bad_checksums(number: str) -> None:
    assert not luhn_is_valid(number)


@pytest.mark.parametrize("number", ["411111111111", "41111111111111111111", ""])
def test_luhn_rejects_impossible_lengths(number: str) -> None:
    """Issuers use 13-19 digits; anything else is not a card whatever the sum."""
    assert not luhn_is_valid(number)


def test_card_rule_drops_a_failing_number(pattern_detector: PatternDetector) -> None:
    """The decisive test: a bad checksum must be *dropped*, not merely downscored."""
    spans = pattern_detector.detect("Card 4111111111111112 was declined")
    assert not [span for span in spans if span.entity_type == "CREDIT_CARD"]


def test_detector_luhn_agrees_with_the_corpus_generator(
    corpus_rows: list[dict[str, Any]],
) -> None:
    """Cross-check two deliberately independent Luhn implementations.

    The detector does not import the generator's validator, precisely so that a
    bug in either shows up as disagreement here rather than as false agreement
    in the evaluation.
    """
    cards = [
        span["value"]
        for row in corpus_rows
        for span in row["spans"]
        if span["entity_type"] == EntityType.CREDIT_CARD.value
    ]
    assert cards, "corpus contains no card numbers to cross-check"
    for card in cards:
        assert luhn_is_valid(card) == corpus_luhn_is_valid(card)


def test_iban_accepts_a_valid_code() -> None:
    assert iban_is_valid("GB33BUKB20201555555555")


@pytest.mark.parametrize(
    "candidate",
    [
        "GB34BUKB20201555555555",  # check digits altered
        "1B33BUKB20201555555555",  # country code is not alphabetic
        "GBXX BUKB 2020 1555 5555 55",  # check digits are not numeric
    ],
)
def test_iban_rejects_malformed_codes(candidate: str) -> None:
    assert not iban_is_valid(candidate)


def test_iban_rule_drops_a_failing_code(pattern_detector: PatternDetector) -> None:
    spans = pattern_detector.detect("Send it to GB34BUKB20201555555555 today")
    assert not [span for span in spans if span.entity_type == "IBAN"]


@pytest.mark.parametrize("prefix", ["BG", "GB", "KN", "NK", "NT", "TN", "ZZ"])
def test_ni_rule_rejects_unissued_prefixes(
    pattern_detector: PatternDetector, prefix: str
) -> None:
    """Faker's en_GB ssn() emitted ZZ341928T during phase 1; ZZ is never issued."""
    text = f"NI {prefix}123456C is on file"
    assert not ni_number_is_valid(f"{prefix}123456C")
    found = pattern_detector.detect(text)
    assert not [span for span in found if span.entity_type == "UK_NI_NUMBER"]


def test_ni_rule_rejects_an_invalid_suffix(pattern_detector: PatternDetector) -> None:
    """Suffixes run A-D only; the T that Faker produced must not match."""
    spans = pattern_detector.detect("NI AB123456T is on file")
    assert not [span for span in spans if span.entity_type == "UK_NI_NUMBER"]


def test_phone_rule_does_not_claim_an_ip_address(pattern_detector: PatternDetector) -> None:
    """The loose phone regex tolerates enough separators to swallow a dotted quad."""
    spans = pattern_detector.detect("Login from 192.168.10.254 flagged")
    assert [span.entity_type for span in spans] == ["IP_ADDRESS"]


# --------------------------------------------------------------------------
# Pattern layer: context gating
# --------------------------------------------------------------------------


def test_passport_needs_its_cue(pattern_detector: PatternDetector) -> None:
    """Nine bare digits are a reference number until something says otherwise."""
    without = pattern_detector.detect("Our order 123456789 shipped")
    assert not [span for span in without if span.entity_type == "PASSPORT"]

    with_cue = pattern_detector.detect("Her passport 123456789 expires soon")
    assert [span.text for span in with_cue if span.entity_type == "PASSPORT"] == ["123456789"]


def test_date_is_only_promoted_to_a_birth_date_with_a_cue(
    pattern_detector: PatternDetector,
) -> None:
    """A date is a date; only context makes it a date of birth."""
    plain = pattern_detector.detect("The invoice is dated 05/04/2024")
    assert {span.entity_type for span in plain} == {"DATE"}

    birth = pattern_detector.detect("Born 05/04/2024 in Leeds")
    assert {span.entity_type for span in birth} == {"DATE", "DATE_OF_BIRTH"}


def test_context_cue_must_be_nearby(pattern_detector: PatternDetector) -> None:
    """A cue in an unrelated earlier clause must not license the match."""
    text = "We discussed passport policy at length in the meeting, and the invoice was 123456789"
    assert not [span for span in pattern_detector.detect(text) if span.entity_type == "PASSPORT"]


def test_rules_can_be_injected() -> None:
    """One rule must be testable without the others interfering."""
    only_email = PatternDetector(
        rules=[rule for rule in PATTERN_RULES if rule.name == "email"]
    )
    spans = only_email.detect("Card 4111111111111111 to ada@example.com")
    assert [span.entity_type for span in spans] == ["EMAIL"]


def _cue_rule(window: int) -> PatternRule:
    """A minimal context-gated rule, for exercising the window alone."""
    return PatternRule(
        name="cue",
        entity_type=EntityLabel.PASSPORT,
        regex=re.compile(r"\d{9}"),
        confidence=0.8,
        context=("passport",),
        context_window=window,
    )


def test_rule_context_window_is_respected() -> None:
    """The same cue and text must pass a wide window and fail a narrow one."""
    text = "passport was issued long ago, ref 123456789"
    assert _cue_rule(40).context_satisfied(text, 34)
    assert not _cue_rule(10).context_satisfied(text, 34)


def test_rule_without_cues_needs_no_context() -> None:
    """An empty cue list means the rule stands on its own evidence."""
    rule = PatternRule(
        name="free",
        entity_type=EntityLabel.PASSPORT,
        regex=re.compile(r"\d{9}"),
        confidence=0.8,
    )
    assert rule.context_satisfied("ref 123456789", 4)


# --------------------------------------------------------------------------
# Address assembly
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def address_detector() -> AddressDetector:
    """A stateless address layer, shared across the section."""
    return AddressDetector()


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "Please post it to Flat 8, Dixon Fork, Jasonmouth OL1E 3HR.",
            "Flat 8, Dixon Fork, Jasonmouth OL1E 3HR",
        ),
        (
            "Add her at 271 Tina Fords, New Leah B8 8GX to the list.",
            "271 Tina Fords, New Leah B8 8GX",
        ),
        (
            "Studio 60J, Sophie Fields, Nicholasstad E2S 4TQ is the new site.",
            "Studio 60J, Sophie Fields, Nicholasstad E2S 4TQ",
        ),
    ],
)
def test_address_layer_assembles_a_whole_address(
    address_detector: AddressDetector, text: str, expected: str
) -> None:
    """The span covers the premises line through to the postcode, and no more."""
    spans = address_detector.detect(text)
    assert [span.text for span in spans] == [expected]
    assert spans[0].entity_type == EntityLabel.ADDRESS.value


def test_address_layer_stops_before_a_preceding_name(
    address_detector: AddressDetector,
) -> None:
    """A name directly before an address is not swallowed by the walk.

    This is the whole point of stopping at the premises line: without that rule
    the walk would keep taking capitalised comma-separated chunks and claim the
    person as part of the address.
    """
    text = "Register Amy Fletcher, Flat 8, Dixon Fork, Leeds LS1 4AB"
    assert [span.text for span in address_detector.detect(text)] == [
        "Flat 8, Dixon Fork, Leeds LS1 4AB"
    ]


def test_address_layer_stops_at_lower_case_prose(address_detector: AddressDetector) -> None:
    """Prose the address is embedded in is not part of the address."""
    text = "New starter living at Flat 8, Dixon Fork, Leeds LS1 4AB from Monday."
    assert [span.text for span in address_detector.detect(text)] == [
        "Flat 8, Dixon Fork, Leeds LS1 4AB"
    ]


def test_a_bare_postcode_is_still_an_address(address_detector: AddressDetector) -> None:
    """A postcode alone is a quasi-identifier, so it is reported on its own."""
    assert [span.text for span in address_detector.detect("which branch covers LS1 4AB?")] == [
        "LS1 4AB"
    ]


def test_address_layer_accepts_a_lower_case_postcode(
    address_detector: AddressDetector,
) -> None:
    """Users type postcodes in either case; missing one is the unsafe error."""
    assert address_detector.detect("we are at ls1 4ab")


@pytest.mark.parametrize(
    "text",
    [
        "There is nothing sensitive in this sentence at all.",
        "Order reference AB1234567890 was dispatched yesterday.",
        "The meeting is at 10 30 tomorrow.",
    ],
)
def test_address_layer_is_silent_without_a_postcode(
    address_detector: AddressDetector, text: str
) -> None:
    """No anchor, no span: the layer never guesses that a phrase is an address."""
    assert address_detector.detect(text) == []


def test_two_addresses_do_not_overlap(address_detector: AddressDetector) -> None:
    """A second walk cannot reach back into the address before it."""
    text = "Move the file from 1 High Street, London SW1A 1AA to 2 Low Road, Bath BA1 1AA."
    spans = address_detector.detect(text)
    assert [span.text for span in spans] == [
        "1 High Street, London SW1A 1AA",
        "2 Low Road, Bath BA1 1AA",
    ]
    assert not spans_overlap(spans[0], spans[1])


def test_address_offsets_index_their_own_text(address_detector: AddressDetector) -> None:
    """The span text is exactly the slice it claims, with no stray whitespace."""
    text = "Deliver to Flat 8, Dixon Fork, Leeds LS1 4AB, please."
    for span in address_detector.detect(text):
        assert text[span.start : span.end] == span.text
        assert span.text == span.text.strip()


def test_address_layer_stamps_its_own_name(address_detector: AddressDetector) -> None:
    """Attribution has to survive the merge for the ablation to be measurable."""
    spans = address_detector.detect("Leeds LS1 4AB")
    assert [span.detector for span in spans] == ["address"]


def test_address_walk_is_bounded(address_detector: AddressDetector) -> None:
    """A comma-heavy capitalised clause ending in a postcode cannot run away."""
    text = "Alpha, Bravo, Charlie, Delta, Echo, Foxtrot, Golf, Hotel, Leeds LS1 4AB"
    spans = address_detector.detect(text)
    assert spans[0].text.count(",") < text.count(",")


def test_address_beats_a_presidio_person_reading(address_detector: AddressDetector) -> None:
    """Merge resolves the disagreement in favour of the more informative label.

    The address layer stamps the same confidence Presidio gives a spaCy
    ``PERSON``, so this outcome comes from
    :data:`ppassist.detection.merge.SPECIFICITY` rather than from a confidence
    chosen to win. If someone raises the address confidence later, this test
    keeps passing and stops meaning anything -- the assertion on equal
    confidence below is what pins the mechanism.
    """
    text = "Send it to Flat 8, Dixon Fork, Leeds LS1 4AB"
    address = address_detector.detect(text)[0]
    fragment = Span(
        text="Dixon Fork",
        start=text.index("Dixon Fork"),
        end=text.index("Dixon Fork") + len("Dixon Fork"),
        entity_type=EntityLabel.PERSON.value,
        detector="presidio",
        confidence=address.confidence,
    )
    merged = merge_spans([fragment, address])
    assert [span.entity_type for span in merged] == [EntityLabel.ADDRESS.value]
    assert SPECIFICITY[EntityLabel.ADDRESS.value] > SPECIFICITY[EntityLabel.PERSON.value]


def test_address_layer_recovers_the_corpus_addresses(corpus_rows: list[dict[str, Any]]) -> None:
    """Every gold address in the sample is returned with exactly its offsets.

    A characterisation test, not a threshold: it pins the behaviour measured by
    ``scripts/benchmark_detection.py`` so a regression is loud. It says nothing
    about addresses outside the corpus, which are Faker ``en_GB`` output and
    therefore uniformly well formed -- the limitation is recorded in
    :mod:`ppassist.detection.address`.
    """
    detector = AddressDetector()
    gold = [
        (row["text"], span)
        for row in corpus_rows
        for span in row["spans"]
        if span["entity_type"] == EntityType.ADDRESS.value
    ]
    assert gold, "the sample contains no addresses to check"
    for text, span in gold:
        found = {(s.start, s.end) for s in detector.detect(text)}
        assert (span["start"], span["end"]) in found


# --------------------------------------------------------------------------
# Merge
# --------------------------------------------------------------------------


def test_merge_removes_exact_duplicates() -> None:
    """Two layers agreeing is corroboration, not two findings."""
    a = make_span("ada@example.com", 0, "EMAIL", detector="pattern", confidence=0.95)
    b = make_span("ada@example.com", 0, "EMAIL", detector="presidio", confidence=1.0)
    merged = merge_spans([a, b])
    assert len(merged) == 1
    assert merged[0].confidence == 1.0


def test_merge_keeps_the_higher_confidence_of_an_overlap() -> None:
    validated = make_span("4111111111111111", 5, "CREDIT_CARD", confidence=0.97)
    guess = make_span("111111111111", 9, "PHONE", confidence=0.80)
    merged = merge_spans([guess, validated])
    assert [span.entity_type for span in merged] == ["CREDIT_CARD"]


def test_merge_prefers_a_specific_label_over_a_generic_one() -> None:
    """The regression that motivated ranking generics last.

    Presidio scored a fragment of a phone number as ``DATE_TIME`` at 0.85, which
    on a confidence-first ranking beat the pattern layer's correct ``PHONE`` at
    0.80 and replaced a right 14-character answer with a wrong 7-character one.
    """
    phone = make_span("+44116 4960985", 0, "PHONE", detector="pattern", confidence=0.80)
    date = make_span("4960985", 7, "DATE", detector="presidio", confidence=0.85)
    merged = merge_spans([date, phone])
    assert [(span.entity_type, span.text) for span in merged] == [("PHONE", "+44116 4960985")]


def test_merge_drops_a_nested_unmapped_label() -> None:
    """Presidio reads the domain of every email address as a URL."""
    email = make_span("ada@example.com", 0, "EMAIL", detector="pattern", confidence=0.95)
    url = make_span("example.com", 4, "URL", detector="presidio", confidence=0.5)
    assert [span.entity_type for span in merge_spans([url, email])] == ["EMAIL"]


def test_merge_keeps_an_unmapped_label_that_conflicts_with_nothing() -> None:
    """Passthrough labels are real findings and must survive on their own."""
    url = make_span("example.com", 0, "URL", confidence=0.5)
    assert [span.entity_type for span in merge_spans([url])] == ["URL"]


def test_merge_prefers_the_more_specific_of_two_equal_spans() -> None:
    generic = make_span("31/12/1946", 6, "DATE", confidence=0.85)
    specific = make_span("31/12/1946", 6, "DATE_OF_BIRTH", confidence=0.85)
    assert [span.entity_type for span in merge_spans([generic, specific])] == ["DATE_OF_BIRTH"]


def test_merge_keeps_adjacent_spans_that_only_touch() -> None:
    """Half-open offsets: ``[0,5)`` and ``[5,9)`` share no character."""
    left = make_span("Alice", 0, "PERSON")
    right = make_span(" Ltd", 5, "ORG")
    assert len(merge_spans([left, right])) == 2


def test_merge_output_is_sorted_by_position() -> None:
    spans = [
        make_span("ada@example.com", 40, "EMAIL"),
        make_span("Alice", 0, "PERSON"),
        make_span("10.0.0.1", 20, "IP_ADDRESS"),
    ]
    merged = merge_spans(spans)
    assert [span.start for span in merged] == [0, 20, 40]


def test_merge_is_invariant_under_input_order() -> None:
    """Determinism: the layers may return spans in any order at all."""
    spans = [
        make_span("Alice Smith", 0, "PERSON", detector="presidio", confidence=0.85),
        make_span("Smith", 6, "ORG", detector="presidio", confidence=0.85),
        make_span("ada@example.com", 20, "EMAIL", detector="pattern", confidence=0.95),
        make_span("example.com", 24, "URL", detector="presidio", confidence=0.5),
        make_span("31/12/1946", 40, "DATE", detector="pattern", confidence=0.85),
        make_span("31/12/1946", 40, "DATE_OF_BIRTH", detector="pattern", confidence=0.88),
    ]
    expected = merge_spans(spans)
    rng = random.Random(42)
    for _ in range(25):
        shuffled = spans[:]
        rng.shuffle(shuffled)
        assert merge_spans(shuffled) == expected


def test_merged_spans_never_overlap() -> None:
    spans = [
        make_span("Alice Smith", 0, "PERSON", confidence=0.85),
        make_span("Smith", 6, "ORG", confidence=0.84),
        make_span("Alice", 0, "PERSON", confidence=0.83),
    ]
    merged = merge_spans(spans)
    for index, span in enumerate(merged):
        for other in merged[index + 1 :]:
            assert not spans_overlap(span, other)


def test_merge_handles_an_empty_input() -> None:
    assert merge_spans([]) == []


# --------------------------------------------------------------------------
# Merge: truncating a loser to the characters no winner claimed
# --------------------------------------------------------------------------


def test_a_straddling_loser_keeps_the_characters_the_winner_did_not_claim() -> None:
    """The measured ``lost_in_merge`` case, reduced to its essentials.

    Presidio read ``Gray-Armstrong: NI SM768154C`` as one over-extended ``ORG``.
    The pattern layer's checksum-validated ``UK_NI_NUMBER`` rightly owns the
    identifier, but before truncation the organisation name went with it and the
    engine emitted nothing at all for characters no other layer explained.
    """
    org = make_span(
        "Gray-Armstrong: NI SM768154C", 32, "ORG", detector="presidio", confidence=0.85
    )
    ni = make_span("SM768154C", 51, "UK_NI_NUMBER", detector="pattern", confidence=0.95)
    merged = merge_spans([org, ni])
    assert [(span.entity_type, span.start, span.end) for span in merged] == [
        ("ORG", 32, 50),
        ("UK_NI_NUMBER", 51, 60),
    ]


def test_a_truncated_span_keeps_its_label_detector_and_confidence() -> None:
    """Truncation removes characters, not the evidence for the entity.

    Lowering confidence would also be uninterpretable downstream, because the
    layers' confidences are not calibrated against each other.
    """
    org = make_span("Acme Ltd 42", 0, "ORG", detector="presidio", confidence=0.85)
    passport = make_span("42", 9, "PASSPORT", detector="pattern", confidence=0.95)
    (recovered, _) = merge_spans([org, passport])
    assert recovered.entity_type == "ORG"
    assert recovered.detector == "presidio"
    assert recovered.confidence == 0.85
    assert recovered.text == "Acme Ltd"


def test_a_truncated_span_is_trimmed_to_alphanumeric_boundaries() -> None:
    """The punctuation left behind at the cut must not join a flagged span."""
    org = make_span("Acme Ltd, 42", 0, "ORG", confidence=0.85)
    passport = make_span("42", 10, "PASSPORT", confidence=0.95)
    (recovered, _) = merge_spans([org, passport])
    assert recovered.text == "Acme Ltd"
    assert recovered.end == 8


def test_a_nested_loser_has_no_remainder_and_is_still_dropped() -> None:
    """Presidio reads the domain of every email address as a URL."""
    email = make_span("ada@example.com", 0, "EMAIL", detector="pattern", confidence=0.95)
    url = make_span("example.com", 4, "URL", detector="presidio", confidence=0.5)
    assert [span.entity_type for span in merge_spans([url, email])] == ["EMAIL"]


def test_a_loser_of_identical_extent_has_no_remainder() -> None:
    generic = make_span("31/12/1946", 6, "DATE", confidence=0.85)
    specific = make_span("31/12/1946", 6, "DATE_OF_BIRTH", confidence=0.85)
    assert len(merge_spans([generic, specific])) == 1


def test_a_loser_containing_the_winner_keeps_its_longest_side() -> None:
    """Two gaps open up; the longer one is the better-evidenced reading."""
    org = make_span("Northern Gas 7 Ltd", 0, "ORG", confidence=0.85)
    passport = make_span("7", 13, "PASSPORT", confidence=0.95)
    recovered = [span for span in merge_spans([org, passport]) if span.entity_type == "ORG"]
    assert [(span.text, span.start, span.end) for span in recovered] == [
        ("Northern Gas", 0, 12)
    ]


def test_a_remainder_shorter_than_the_minimum_is_discarded() -> None:
    """A one-character remainder is where two spans crossed, not a value."""
    org = make_span("A 4111111111111111", 0, "ORG", confidence=0.85)
    card = make_span("4111111111111111", 2, "CREDIT_CARD", confidence=0.97)
    assert [span.entity_type for span in merge_spans([org, card])] == ["CREDIT_CARD"]


def test_a_remainder_of_pure_punctuation_is_discarded() -> None:
    """Trimming to alphanumerics is what stops a stray comma being flagged."""
    org = make_span(", 4111111111111111", 0, "ORG", confidence=0.85)
    card = make_span("4111111111111111", 2, "CREDIT_CARD", confidence=0.97)
    assert [span.entity_type for span in merge_spans([org, card])] == ["CREDIT_CARD"]


def test_recovered_remainders_never_overlap_each_other() -> None:
    """Two losers straddling the same winner must not both claim one region."""
    winner = make_span("SM768154C", 20, "UK_NI_NUMBER", confidence=0.95)
    first = make_span("Acme Holdings plc SM768154C", 2, "ORG", confidence=0.85)
    second = make_span("Holdings plc SM768154C", 7, "ORG", confidence=0.80)
    merged = merge_spans([winner, first, second])
    for index, span in enumerate(merged):
        for other in merged[index + 1 :]:
            assert not spans_overlap(span, other)


def test_truncation_is_invariant_under_input_order() -> None:
    """Determinism must survive the second pass as well as the first."""
    spans = [
        make_span("Gray-Armstrong: NI SM768154C", 32, "ORG", confidence=0.85),
        make_span("SM768154C", 51, "UK_NI_NUMBER", confidence=0.95),
        make_span("Acme Ltd 42", 0, "ORG", confidence=0.85),
        make_span("42", 9, "PASSPORT", confidence=0.95),
    ]
    expected = merge_spans(spans)
    rng = random.Random(42)
    for _ in range(25):
        shuffled = spans[:]
        rng.shuffle(shuffled)
        assert merge_spans(shuffled) == expected


# --------------------------------------------------------------------------
# Semantic layer
# --------------------------------------------------------------------------


def _response(*entries: dict[str, str]) -> str:
    return json.dumps({"spans": list(entries)})


def test_semantic_layer_finds_a_relational_disclosure() -> None:
    text = "Draft an email to the school my daughter attends"
    client = FakeClient(
        _response({"text": "my daughter", "type": "RELATIONSHIP", "reason": "identifies a child"})
    )
    findings = SemanticDetector(client=client).find(text)
    assert len(findings) == 1
    assert findings[0].span.entity_type == "RELATIONSHIP"
    assert text[findings[0].span.start : findings[0].span.end] == "my daughter"
    assert findings[0].reason == "identifies a child"


def test_semantic_layer_reports_every_occurrence_of_a_quote() -> None:
    """Unlike ground truth, a detector missing the second mention would leak it."""
    text = "my daughter called, then my daughter emailed"
    client = FakeClient(
        _response({"text": "my daughter", "type": "RELATIONSHIP", "reason": "a child"})
    )
    spans = SemanticDetector(client=client).detect(text)
    assert [(span.start, span.end) for span in spans] == [(0, 11), (25, 36)]
    assert all(text[span.start : span.end] == span.text for span in spans)


def test_semantic_layer_is_unavailable_when_no_client_can_be_built(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No provider configured means the layer is off, not that it raises.

    Since phase 5 this depends on configuration rather than on the factory not
    existing, so the condition is forced here instead of being inherited from
    whatever the developer happens to have in ``.env``.
    """
    from ppassist.llm import LLMConfigurationError

    def unavailable(purpose: str) -> object:
        raise LLMConfigurationError("no API key configured")

    monkeypatch.setattr("ppassist.llm.get_raw_text_client", unavailable)
    detector = SemanticDetector()
    assert detector.available is False
    assert detector.detect("Draft an email to my daughter's school") == []


def test_semantic_layer_fails_open_when_the_client_raises() -> None:
    """A broken optional layer must not take the working layers down with it."""
    client = FakeClient(error=RuntimeError("connection reset"))
    assert SemanticDetector(client=client).detect("anything at all") == []


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "not json at all",
        "{",
        '{"spans": "not a list"}',
        "[[1, 2, 3]]",
        '"a bare string"',
        "42",
        '{"other_key": []}',
    ],
)
def test_semantic_layer_survives_malformed_output(raw: str) -> None:
    assert parse_semantic_response(raw, "some query text") == []


def test_semantic_layer_accepts_a_fenced_response() -> None:
    """Models add code fences despite being told not to."""
    body = '{"spans": [{"text": "my son", "type": "RELATIONSHIP", "reason": "a child"}]}'
    raw = f"```json\n{body}\n```"
    findings = parse_semantic_response(raw, "collect my son from school")
    assert [finding.span.text for finding in findings] == ["my son"]


def test_semantic_layer_accepts_a_bare_array() -> None:
    """The commonest deviation from the requested envelope, and unambiguous."""
    raw = json.dumps([{"text": "my son", "type": "RELATIONSHIP", "reason": "a child"}])
    assert len(parse_semantic_response(raw, "collect my son from school")) == 1


def test_semantic_layer_drops_a_quote_absent_from_the_query() -> None:
    """Rejecting unlocatable quotes rejects hallucinations for free."""
    raw = _response({"text": "my nephew", "type": "RELATIONSHIP", "reason": "a child"})
    assert parse_semantic_response(raw, "collect my son from school") == []


def test_semantic_layer_drops_an_unknown_label() -> None:
    raw = _response({"text": "my son", "type": "MADE_UP_LABEL", "reason": "because"})
    assert parse_semantic_response(raw, "collect my son from school") == []


@pytest.mark.parametrize(
    "entry",
    [
        {"type": "RELATIONSHIP", "reason": "a child"},  # no text
        {"text": "my son", "reason": "a child"},  # no type
        {"text": "", "type": "RELATIONSHIP", "reason": "a child"},
        {"text": 42, "type": "RELATIONSHIP", "reason": "a child"},
        {"text": "my son", "type": ["RELATIONSHIP"], "reason": "a child"},
    ],
)
def test_semantic_layer_skips_entries_of_the_wrong_shape(entry: dict[str, Any]) -> None:
    assert parse_semantic_response(json.dumps({"spans": [entry]}), "collect my son") == []


def test_semantic_layer_keeps_good_entries_beside_bad_ones() -> None:
    """One malformed entry must not discard the rest of the response."""
    raw = json.dumps(
        {
            "spans": [
                {"text": "nonsense not in text", "type": "RELATIONSHIP", "reason": "x"},
                {"text": "my son", "type": "RELATIONSHIP", "reason": "a child"},
            ]
        }
    )
    assert [f.span.text for f in parse_semantic_response(raw, "collect my son")] == ["my son"]


def test_semantic_layer_caps_the_number_of_spans() -> None:
    """A looping model must not be able to flood the pipeline."""
    text = " ".join(["my son"] * (MAX_SPANS + 20))
    raw = _response({"text": "my son", "type": "RELATIONSHIP", "reason": "a child"})
    assert len(parse_semantic_response(raw, text)) == MAX_SPANS


def test_semantic_layer_rejects_an_oversized_response() -> None:
    raw = json.dumps({"spans": [{"text": "x" * 30_000, "type": "OTHER_SENSITIVE", "reason": ""}]})
    assert parse_semantic_response(raw, "x" * 30_000) == []


def test_semantic_layer_rejects_a_non_string_completion() -> None:
    """A client returning the wrong type must fail open, not raise."""
    assert SemanticDetector(client=FakeClient(response={"spans": []})).detect("some text") == []


def test_semantic_prompt_carries_the_query_and_the_label_set() -> None:
    client = FakeClient(_response())
    detector = SemanticDetector(client=client)
    detector.find("collect my son from school")
    assert len(client.prompts) == 1
    assert "collect my son from school" in client.prompts[0]
    assert "RELATIONSHIP" in client.prompts[0]


def test_semantic_layer_does_not_call_the_model_for_blank_text() -> None:
    client = FakeClient(_response())
    assert SemanticDetector(client=client).detect("   ") == []
    assert client.prompts == []


# --------------------------------------------------------------------------
# Presidio layer (loads a spaCy model; kept to a handful of assertions)
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def presidio_detector() -> Any:
    """A Presidio layer, or a skip if the spaCy model is not installed."""
    from ppassist.detection import PresidioDetector

    detector = PresidioDetector()
    try:
        _ = detector.analyzer
    except OSError as error:  # pragma: no cover - environment-dependent
        pytest.skip(f"spaCy model unavailable: {error}")
    return detector


def test_presidio_layer_finds_a_person(presidio_detector: Any) -> None:
    spans = presidio_detector.detect("Please book a follow-up with Ada Lovelace next week.")
    assert ("PERSON", "Ada Lovelace") in {(span.entity_type, span.text) for span in spans}


def test_presidio_layer_uses_our_label_names(presidio_detector: Any) -> None:
    """Presidio's EMAIL_ADDRESS must arrive as our EMAIL, or nothing lines up."""
    spans = presidio_detector.detect("Write to ada@example.com about it")
    assert "EMAIL" in {span.entity_type for span in spans}
    assert "EMAIL_ADDRESS" not in {span.entity_type for span in spans}


def test_custom_recognizer_gives_presidio_our_ni_type(presidio_detector: Any) -> None:
    """Without it Presidio calls an NI number a US driver's licence at 0.30."""
    spans = presidio_detector.detect("His national insurance number is AB123456C.")
    assert ("UK_NI_NUMBER", "AB123456C") in {(span.entity_type, span.text) for span in spans}


def test_custom_recognizer_rejects_an_unissued_prefix(presidio_detector: Any) -> None:
    spans = presidio_detector.detect("His national insurance number is ZZ123456C.")
    assert not [span for span in spans if span.entity_type == "UK_NI_NUMBER"]


def test_presidio_offsets_index_their_own_text(presidio_detector: Any) -> None:
    text = "Ada Lovelace of Sheffield emailed ada@example.com on 3 March 2024."
    spans = presidio_detector.detect(text)
    assert spans
    for span in spans:
        assert text[span.start : span.end] == span.text


def test_presidio_low_confidence_noise_is_dropped(presidio_detector: Any) -> None:
    """Everything kept must clear the threshold, whatever recogniser produced it."""
    text = "Reference 449098790760 relates to order 123456789."
    spans = presidio_detector.detect(text)
    assert all(span.confidence >= presidio_detector.min_score for span in spans)


# --------------------------------------------------------------------------
# End to end
# --------------------------------------------------------------------------


def test_detect_returns_spans_over_the_corpus(corpus_rows: list[dict[str, Any]]) -> None:
    """The headline smoke test: the engine finds something in most real examples.

    Deliberately not an accuracy assertion. Measuring precision and recall
    against the gold spans belongs in the phase 10 harness, where the result can
    be reported honestly; asserting a threshold here would turn the test suite
    into a tuning target for the very corpus it is supposed to evaluate.
    """
    rows = [row for row in corpus_rows[:CORPUS_SAMPLE] if row["spans"]]
    assert rows, "sample contains no examples with sensitive spans"

    empty = [row["id"] for row in rows if not detect(row["text"]).spans]
    assert not empty, f"no spans detected in {len(empty)} labelled examples: {empty[:5]}"


def test_detect_offsets_index_the_original_text(corpus_rows: list[dict[str, Any]]) -> None:
    """The invariant, asserted across real corpus text rather than fixtures."""
    for row in corpus_rows[:CORPUS_SAMPLE]:
        result = detect(row["text"])
        assert result.original_text == row["text"]
        for span in result.spans:
            assert row["text"][span.start : span.end] == span.text


def test_detect_output_never_overlaps(corpus_rows: list[dict[str, Any]]) -> None:
    """A sanitizer cannot rewrite two overlapping spans."""
    for row in corpus_rows[:CORPUS_SAMPLE]:
        spans = detect(row["text"]).spans
        for index, span in enumerate(spans):
            for other in spans[index + 1 :]:
                assert not spans_overlap(span, other), f"{row['id']}: {span} overlaps {other}"


def test_detect_is_deterministic(corpus_rows: list[dict[str, Any]]) -> None:
    """Two runs over the same input must agree exactly."""
    for row in corpus_rows[:10]:
        assert detect(row["text"]) == detect(row["text"])


def test_detect_accepts_injected_layers() -> None:
    """The injection point that lets phase 10 ablate one layer at a time."""
    result = detect("Card 4111111111111111 on file", detectors=[PatternDetector()])
    assert [(span.entity_type, span.detector) for span in result.spans] == [
        ("CREDIT_CARD", "pattern")
    ]


def test_detect_handles_empty_input() -> None:
    result = detect("", detectors=[PatternDetector()])
    assert result.original_text == ""
    assert result.spans == []


def test_detect_does_not_call_the_semantic_layer_by_default() -> None:
    """It is the only layer that would send the raw query to a provider."""
    from ppassist.detection import default_detectors

    assert not any(layer.name == "semantic" for layer in default_detectors())
    assert any(layer.name == "semantic" for layer in default_detectors(use_semantic=True))
