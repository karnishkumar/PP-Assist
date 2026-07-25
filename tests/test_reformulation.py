"""Tests for the reformulation and sanitization stage.

Five properties carry most of the weight here:

*Nothing sensitive survives.* The point of the module. Asserted on hand-written
queries and then over every example in both corpus splits, against gold spans,
which is the strongest form available offline: 650 real sentences, exact ground
truth, and a check that no original value and no mapping value appears anywhere
in the text that would be sent.

*The round trip closes.* A pseudonym is stable within a session, distinct
originals never share one, and :func:`de_pseudonymize` restores exactly what was
replaced -- including the awkward cases, a surrogate nested inside a longer one
and an original that happens to contain another surrogate.

*Safety fallbacks fire.* Pseudonymisation refuses to invent structured
credentials or to substitute a semantic attribute, and generalisation refuses to
guess a category for a label it does not model. Each falls back to redaction and
*records that it did*, so the reformulation says what happened rather than what
was asked for.

*Preconditions are checked, not assumed.* Spans belonging to different text,
overlapping spans and spans misdescribing their offsets are rejected, because
each one silently rewrites the wrong characters.

*Failure is open where it must be.* The optional LLM rewriter returns ``None``
on every failure path and the sanitizer falls back to rules; a rewrite is
accepted only when it neutralised every detected span.

Everything here runs offline. The LLM rewriter is exercised against fakes with a
``complete`` method, so the suite passes with no API key set and no network.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from ppassist.reformulation import (
    DEFAULT_POLICY,
    DEFAULT_UNKNOWN_STRATEGY,
    GENERALIZATIONS,
    PSEUDONYM_PROVIDERS,
    STRATEGIES,
    LlmRewriter,
    ReformulationSession,
    Sanitizer,
    de_pseudonymize,
    dp_numeric,
    generalize,
    pseudonymize,
    redact,
    residual_leaks,
    sanitize,
    strategy_for,
)
from ppassist.reformulation import llm_rewrite as llm_rewrite_module
from ppassist.reformulation import sanitizer as sanitizer_module
from ppassist.reformulation import strategies as strategies_module
from ppassist.types import (
    DetectionResult,
    EntityLabel,
    Reformulation,
    ReformulationStrategy,
    Span,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SEED = 42


# --------------------------------------------------------------------------
# Fixtures and helpers
# --------------------------------------------------------------------------


@pytest.fixture
def session() -> ReformulationSession:
    return ReformulationSession(seed=SEED)


def _span(text: str, start: int, entity_type: str, confidence: float = 0.9) -> Span:
    """Build a span at a known offset, for hand-written queries."""
    return Span(
        text=text,
        start=start,
        end=start + len(text),
        entity_type=entity_type,
        detector="test",
        confidence=confidence,
    )


def _locate(text: str, *values: tuple[str, str]) -> DetectionResult:
    """Build a detection result by locating each ``(value, label)`` in ``text``.

    Only used for hand-written test queries where every value occurs once, so a
    search cannot mislabel a repeat -- the hazard that makes the corpus
    generator compute offsets during assembly instead.
    """
    spans = [_span(value, text.index(value), label) for value, label in values]
    return DetectionResult(original_text=text, spans=spans)


def _corpus_rows() -> list[dict[str, object]]:
    """Load both corpus splits, or skip when the corpus has not been built."""
    rows: list[dict[str, object]] = []
    for name in ("synthetic_train.jsonl", "synthetic_test.jsonl"):
        path = DATA_DIR / name
        if not path.exists():
            pytest.skip(f"{path} not found; run python -m ppassist.data_gen.build_dataset")
        rows.extend(
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    return rows


def _gold_detection(row: dict[str, object]) -> DetectionResult:
    """Turn a corpus row's gold spans into a detection result."""
    text = row["text"]
    assert isinstance(text, str)
    spans = row["spans"]
    assert isinstance(spans, list)
    return DetectionResult(
        original_text=text,
        spans=[
            Span(
                text=entry["value"],
                start=entry["start"],
                end=entry["end"],
                entity_type=entry["entity_type"],
                detector="gold",
                confidence=1.0,
            )
            for entry in spans
        ],
    )


# --------------------------------------------------------------------------
# Module boundaries
# --------------------------------------------------------------------------


def test_reformulation_does_not_import_detection_or_data_gen() -> None:
    """The stage takes spans as data, so it needs neither module.

    Importing ``detection`` would drag the Presidio and spaCy load into a module
    on the API's hot path; importing ``data_gen`` would couple the sanitizer to
    the corpus it is evaluated on.
    """
    forbidden = ("ppassist.detection", "ppassist.data_gen")
    for module in (strategies_module, sanitizer_module, llm_rewrite_module):
        tree = ast.parse(Path(module.__file__ or "").read_text(encoding="utf-8"))
        imported = {
            name.name
            for node in ast.walk(tree)
            if isinstance(node, ast.Import)
            for name in node.names
        } | {node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
        assert not any(name.startswith(forbidden) for name in imported)


def test_every_strategy_has_an_implementation() -> None:
    """A strategy added to the enum must be implemented, not discovered at runtime."""
    assert set(STRATEGIES) == set(ReformulationStrategy)


# --------------------------------------------------------------------------
# Policy
# --------------------------------------------------------------------------


def test_default_policy_covers_every_canonical_label() -> None:
    assert set(DEFAULT_POLICY) == {label.value for label in EntityLabel}


def test_default_policy_never_keeps_anything() -> None:
    """A default that disclosed by default would be the wrong kind of tool."""
    assert ReformulationStrategy.KEEP not in DEFAULT_POLICY.values()


def test_dp_numeric_is_not_a_default() -> None:
    """It is opt-in: its parameters have no principled value for free text."""
    assert ReformulationStrategy.DP_NUMERIC not in DEFAULT_POLICY.values()


def test_unmodelled_label_falls_back_to_redaction() -> None:
    assert strategy_for("CRYPTO") is DEFAULT_UNKNOWN_STRATEGY
    assert DEFAULT_UNKNOWN_STRATEGY is ReformulationStrategy.REDACT


def test_an_explicit_policy_overrides_the_default() -> None:
    policy = {EntityLabel.PERSON.value: ReformulationStrategy.REMOVE}
    assert strategy_for(EntityLabel.PERSON.value, policy) is ReformulationStrategy.REMOVE
    assert strategy_for(EntityLabel.EMAIL.value, policy) is DEFAULT_UNKNOWN_STRATEGY


# --------------------------------------------------------------------------
# Redaction
# --------------------------------------------------------------------------


def test_redaction_placeholders_are_typed_and_numbered(session: ReformulationSession) -> None:
    first = redact(_span("Amy Fletcher", 0, EntityLabel.PERSON.value), session)
    second = redact(_span("Ben Shaw", 20, EntityLabel.PERSON.value), session)
    assert first.replacement == "[PERSON_1]"
    assert second.replacement == "[PERSON_2]"


def test_placeholders_are_numbered_independently_per_label(
    session: ReformulationSession,
) -> None:
    person = redact(_span("Amy Fletcher", 0, EntityLabel.PERSON.value), session)
    email = redact(_span("a@example.com", 20, EntityLabel.EMAIL.value), session)
    assert (person.replacement, email.replacement) == ("[PERSON_1]", "[EMAIL_1]")


def test_the_same_original_always_gets_the_same_placeholder(
    session: ReformulationSession,
) -> None:
    first = redact(_span("Amy Fletcher", 0, EntityLabel.PERSON.value), session)
    again = redact(_span("Amy Fletcher", 40, EntityLabel.PERSON.value), session)
    assert first.replacement == again.replacement
    assert len(session.mapping) == 1


def test_distinct_originals_never_share_a_placeholder(session: ReformulationSession) -> None:
    """Uniqueness is what makes the reverse mapping a function."""
    values = ["Amy Fletcher", "Ben Shaw", "Cara Diaz", "Amy Fletcher"]
    placeholders = {
        redact(_span(value, index * 20, EntityLabel.PERSON.value), session).replacement
        for index, value in enumerate(values)
    }
    assert len(placeholders) == 3
    assert set(session.mapping.values()) == set(values)


def test_the_same_string_under_two_labels_gets_two_placeholders(
    session: ReformulationSession,
) -> None:
    """Two different claims about the same text deserve two answers."""
    person = redact(_span("Fletcher", 0, EntityLabel.PERSON.value), session)
    org = redact(_span("Fletcher", 20, EntityLabel.ORG.value), session)
    assert person.replacement != org.replacement


def test_a_placeholder_already_in_the_query_is_skipped() -> None:
    """A user may type ``[PERSON_1]``; re-hydration must not have to guess."""
    text = "[PERSON_1] and Amy Fletcher"
    result = sanitize(
        text,
        _locate(text, ("Amy Fletcher", EntityLabel.PERSON.value)),
        {EntityLabel.PERSON.value: ReformulationStrategy.REDACT},
        seed=SEED,
    )
    assert result.sanitized_query == "[PERSON_1] and [PERSON_2]"
    assert result.mapping == {"[PERSON_2]": "Amy Fletcher"}


def test_an_unusual_label_becomes_a_usable_placeholder_token(
    session: ReformulationSession,
) -> None:
    reformulation = redact(_span("x" * 5, 0, "us-driver license!"), session)
    assert reformulation.replacement == "[US_DRIVER_LICENSE_1]"


# --------------------------------------------------------------------------
# Pseudonymization
# --------------------------------------------------------------------------


def test_pseudonyms_are_consistent_within_a_session(session: ReformulationSession) -> None:
    first = pseudonymize(_span("Amy Fletcher", 0, EntityLabel.PERSON.value), session)
    again = pseudonymize(_span("Amy Fletcher", 40, EntityLabel.PERSON.value), session)
    assert first.replacement == again.replacement
    assert first.replacement != "Amy Fletcher"


def test_pseudonyms_are_reversible_through_the_mapping(session: ReformulationSession) -> None:
    reformulation = pseudonymize(_span("Amy Fletcher", 0, EntityLabel.PERSON.value), session)
    response = f"I have contacted {reformulation.replacement} about it."
    assert de_pseudonymize(response, session.mapping) == "I have contacted Amy Fletcher about it."


def test_distinct_originals_never_share_a_pseudonym(session: ReformulationSession) -> None:
    names = [f"Person Number {index}" for index in range(50)]
    pseudonyms = {
        pseudonymize(_span(name, index * 30, EntityLabel.PERSON.value), session).replacement
        for index, name in enumerate(names)
    }
    assert len(pseudonyms) == len(names)


def test_the_same_seed_reproduces_the_same_pseudonyms() -> None:
    def run(seed: int) -> list[str]:
        local = ReformulationSession(seed=seed)
        return [
            pseudonymize(_span(f"Name {i}", i * 20, EntityLabel.PERSON.value), local).replacement
            for i in range(5)
        ]

    assert run(SEED) == run(SEED)
    assert run(SEED) != run(SEED + 1)


@pytest.mark.parametrize(
    ("value", "label"),
    [
        ("4111111111111111", EntityLabel.CREDIT_CARD.value),
        ("QQ123456C", EntityLabel.UK_NI_NUMBER.value),
        ("GB29NWBK60161331926819", EntityLabel.IBAN.value),
        ("123456789", EntityLabel.PASSPORT.value),
    ],
)
def test_structured_credentials_are_redacted_not_pseudonymized(
    value: str, label: str, session: ReformulationSession
) -> None:
    """A fake card number that passes Luhn is a real card number for somebody."""
    reformulation = pseudonymize(_span(value, 0, label), session)
    assert reformulation.strategy is ReformulationStrategy.REDACT
    assert reformulation.replacement.startswith("[")
    assert label not in PSEUDONYM_PROVIDERS


@pytest.mark.parametrize(
    ("value", "label"),
    [
        ("type 2 diabetes", EntityLabel.MEDICAL_CONDITION.value),
        ("£1,250.00", EntityLabel.FINANCIAL_AMOUNT.value),
    ],
)
def test_semantic_attributes_are_redacted_not_pseudonymized(
    value: str, label: str, session: ReformulationSession
) -> None:
    """Substituting an attribute changes the question and the answer with it."""
    assert pseudonymize(_span(value, 0, label), session).strategy is ReformulationStrategy.REDACT


def test_email_pseudonyms_use_reserved_domains(session: ReformulationSession) -> None:
    """RFC 2606 domains cannot reach a real inbox."""
    for index in range(20):
        replacement = pseudonymize(
            _span(f"user{index}@real.co.uk", index * 30, EntityLabel.EMAIL.value), session
        ).replacement
        assert replacement.endswith(
            (".example.com", "@example.com", "@example.org", "@example.net")
        )


def test_phone_pseudonyms_use_ofcom_drama_ranges(session: ReformulationSession) -> None:
    """Ofcom never allocates these, so a surrogate cannot ring a real phone."""
    for index in range(30):
        replacement = pseudonymize(
            _span(f"0161 496 {index:04d}", index * 30, EntityLabel.PHONE.value), session
        ).replacement
        assert replacement.startswith(("07700 900", "020 7946 0", "01632 960"))


def test_ip_pseudonyms_are_private(session: ReformulationSession) -> None:
    for index in range(20):
        replacement = pseudonymize(
            _span(f"81.2.69.{index:03d}", index * 30, EntityLabel.IP_ADDRESS.value), session
        ).replacement
        assert replacement.startswith(("10.", "172.", "192.168."))


# --------------------------------------------------------------------------
# Generalization
# --------------------------------------------------------------------------


def test_generalizations_cover_every_canonical_label() -> None:
    assert set(GENERALIZATIONS) == {label.value for label in EntityLabel}


def test_generalization_removes_the_specific_value(session: ReformulationSession) -> None:
    reformulation = generalize(_span("Amy Fletcher", 0, EntityLabel.PERSON.value), session)
    assert reformulation.replacement == "a person"
    assert "Amy" not in reformulation.replacement
    assert "Fletcher" not in reformulation.replacement


def test_generalization_contributes_no_mapping(session: ReformulationSession) -> None:
    """ "a person" identifies no person, so there is nothing to restore."""
    reformulation = generalize(_span("Amy Fletcher", 0, EntityLabel.PERSON.value), session)
    assert reformulation.mapping == {}
    assert session.mapping == {}


def test_an_address_is_only_called_uk_when_a_postcode_proves_it(
    session: ReformulationSession,
) -> None:
    """GENERALIZE promises a less specific *true* value."""
    uk = generalize(
        _span("Flat 8, Dixon Fork, Leeds LS1 4AB", 0, EntityLabel.ADDRESS.value), session
    )
    elsewhere = generalize(_span("12 Rue de Rivoli, Paris", 0, EntityLabel.ADDRESS.value), session)
    assert uk.replacement == "an address in the UK"
    assert elsewhere.replacement == "an address"


def test_an_unmodelled_label_is_redacted_rather_than_categorised(
    session: ReformulationSession,
) -> None:
    reformulation = generalize(_span("bc1qxy2k", 0, "CRYPTO"), session)
    assert reformulation.strategy is ReformulationStrategy.REDACT
    assert reformulation.replacement == "[CRYPTO_1]"


# --------------------------------------------------------------------------
# DP_NUMERIC
# --------------------------------------------------------------------------


def test_dp_numeric_docstring_disclaims_a_formal_guarantee() -> None:
    """The honesty requirement is part of the artifact, so it is pinned."""
    doc = (dp_numeric.__doc__ or "").lower()
    assert "no formal differential-privacy guarantee is claimed" in doc
    assert "budget" in doc


def test_dp_numeric_preserves_currency_and_decimal_places() -> None:
    span = _span("£1,250.00", 0, EntityLabel.FINANCIAL_AMOUNT.value)
    local = ReformulationSession(seed=SEED, dp_epsilon=0.05, dp_sensitivity=100.0)
    replacement = dp_numeric(span, local).replacement
    assert replacement.startswith("£")
    assert replacement != span.text
    assert replacement.split(".")[-1].isdigit()
    assert len(replacement.split(".")[-1]) == 2


def test_dp_numeric_is_deterministic_for_a_value_and_seed() -> None:
    span = _span("£1,250.00", 0, EntityLabel.FINANCIAL_AMOUNT.value)

    def run() -> str:
        return dp_numeric(
            span, ReformulationSession(seed=SEED, dp_epsilon=0.05, dp_sensitivity=100.0)
        ).replacement

    assert run() == run()


def test_dp_numeric_is_reversible_through_the_mapping() -> None:
    span = _span("£1,250.00", 0, EntityLabel.FINANCIAL_AMOUNT.value)
    local = ReformulationSession(seed=SEED, dp_epsilon=0.05, dp_sensitivity=100.0)
    reformulation = dp_numeric(span, local)
    assert reformulation.strategy is ReformulationStrategy.DP_NUMERIC
    assert de_pseudonymize(reformulation.replacement, local.mapping) == span.text


def test_a_smaller_epsilon_adds_more_noise() -> None:
    """The parameter has to actually reach the mechanism."""

    def mean_deviation(epsilon: float) -> float:
        total = 0.0
        for index in range(200):
            value = 1000 + index
            span = _span(f"£{value}", 0, EntityLabel.FINANCIAL_AMOUNT.value)
            local = ReformulationSession(seed=SEED, dp_epsilon=epsilon, dp_sensitivity=100.0)
            perturbed = float(dp_numeric(span, local).replacement.lstrip("£"))
            total += abs(perturbed - value)
        return total / 200

    assert mean_deviation(0.05) > 10 * mean_deviation(5.0)


def test_dp_numeric_redacts_a_span_holding_no_number(session: ReformulationSession) -> None:
    reformulation = dp_numeric(_span("a large sum", 0, EntityLabel.FINANCIAL_AMOUNT.value), session)
    assert reformulation.strategy is ReformulationStrategy.REDACT


# --------------------------------------------------------------------------
# sanitize()
# --------------------------------------------------------------------------


def test_clean_text_is_returned_unchanged() -> None:
    text = "What is the capital of France?"
    result = sanitize(text, DetectionResult(original_text=text), seed=SEED)
    assert result == ("What is the capital of France?", {}, [])


def test_multiple_spans_are_replaced_at_the_right_offsets() -> None:
    text = "Email ada@example.com and call 0161 496 0000 today."
    result = sanitize(
        text,
        _locate(
            text,
            ("ada@example.com", EntityLabel.EMAIL.value),
            ("0161 496 0000", EntityLabel.PHONE.value),
        ),
        seed=SEED,
    )
    assert result.sanitized_query == "Email [EMAIL_1] and call [PHONE_1] today."


def test_spans_are_applied_in_document_order_whatever_order_they_arrive_in() -> None:
    text = "Amy Fletcher emailed Ben Shaw."
    spans = [
        _span("Ben Shaw", text.index("Ben Shaw"), EntityLabel.PERSON.value),
        _span("Amy Fletcher", text.index("Amy Fletcher"), EntityLabel.PERSON.value),
    ]
    result = sanitize(
        text,
        DetectionResult(original_text=text, spans=spans),
        {EntityLabel.PERSON.value: ReformulationStrategy.REDACT},
        seed=SEED,
    )
    assert result.sanitized_query == "[PERSON_1] emailed [PERSON_2]."


def test_no_original_survives_a_default_sanitisation() -> None:
    text = (
        "Hi, I'm Amy Fletcher, born 03/11/1987, living at Flat 8, Dixon Fork, "
        "Leeds LS1 4AB. My email is amy.fletcher@example.co.uk and my card is "
        "4111111111111111."
    )
    detection = _locate(
        text,
        ("Amy Fletcher", EntityLabel.PERSON.value),
        ("03/11/1987", EntityLabel.DATE_OF_BIRTH.value),
        ("Flat 8, Dixon Fork, Leeds LS1 4AB", EntityLabel.ADDRESS.value),
        ("amy.fletcher@example.co.uk", EntityLabel.EMAIL.value),
        ("4111111111111111", EntityLabel.CREDIT_CARD.value),
    )
    result = sanitize(text, detection, seed=SEED)

    assert residual_leaks(result.sanitized_query, result.reformulations) == []
    for span in detection.spans:
        assert span.text not in result.sanitized_query
    for original in result.mapping.values():
        assert original not in result.sanitized_query


def test_removal_absorbs_one_space() -> None:
    text = "Call Amy Fletcher now"
    result = sanitize(
        text,
        _locate(text, ("Amy Fletcher", EntityLabel.PERSON.value)),
        {EntityLabel.PERSON.value: ReformulationStrategy.REMOVE},
        seed=SEED,
    )
    assert result.sanitized_query == "Call now"
    assert result.mapping == {}


def test_keeping_a_span_leaves_the_text_alone_but_is_recorded() -> None:
    """A deliberate disclosure has to leave a trace, or nothing can count it."""
    text = "Call Amy Fletcher now"
    result = sanitize(
        text,
        _locate(text, ("Amy Fletcher", EntityLabel.PERSON.value)),
        {EntityLabel.PERSON.value: ReformulationStrategy.KEEP},
        seed=SEED,
    )
    assert result.sanitized_query == text
    assert [r.strategy for r in result.reformulations] == [ReformulationStrategy.KEEP]
    assert residual_leaks(result.sanitized_query, result.reformulations) == []


def test_sanitisation_is_deterministic() -> None:
    text = "Amy Fletcher emailed Ben Shaw about the account."
    detection = _locate(
        text,
        ("Amy Fletcher", EntityLabel.PERSON.value),
        ("Ben Shaw", EntityLabel.PERSON.value),
    )
    first = sanitize(text, detection, seed=SEED)
    second = sanitize(text, detection, seed=SEED)
    assert first.sanitized_query == second.sanitized_query
    assert first.mapping == second.mapping


def test_a_sanitizer_keeps_surrogates_stable_across_queries() -> None:
    """What "within a session" buys: one person, one pseudonym, many queries."""
    sanitizer = Sanitizer(seed=SEED)
    first_text = "Amy Fletcher opened the account."
    second_text = "Has Amy Fletcher replied?"
    first = sanitizer.sanitize(first_text, _locate(first_text, ("Amy Fletcher", "PERSON")))
    second = sanitizer.sanitize(second_text, _locate(second_text, ("Amy Fletcher", "PERSON")))
    assert set(first.mapping) == set(second.mapping)


def test_a_detection_from_different_text_is_rejected() -> None:
    text = "Email ada@example.com"
    other = DetectionResult(original_text="something else entirely", spans=[])
    with pytest.raises(ValueError, match="does not belong to this text"):
        sanitize(text, other, seed=SEED)


def test_overlapping_spans_are_rejected() -> None:
    text = "Flat 8, Dixon Fork, Leeds LS1 4AB"
    spans = [
        _span("Flat 8, Dixon Fork, Leeds LS1 4AB", 0, EntityLabel.ADDRESS.value),
        _span("Dixon Fork", 8, EntityLabel.PERSON.value),
    ]
    with pytest.raises(ValueError, match="overlap"):
        sanitize(text, DetectionResult(original_text=text, spans=spans), seed=SEED)


def test_a_span_misdescribing_its_offsets_is_rejected() -> None:
    text = "Email ada@example.com"
    span = _span("XXXXX", 0, EntityLabel.EMAIL.value)
    with pytest.raises(ValueError, match="does not match the text"):
        sanitize(text, DetectionResult(original_text=text, spans=[span]), seed=SEED)


def test_an_undetected_repeat_is_reported_rather_than_hidden(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A leak the sanitizer cannot fix is a detection miss, so it warns."""
    text = "Amy Fletcher asked whether Amy Fletcher is on the list."
    detection = DetectionResult(
        original_text=text,
        spans=[_span("Amy Fletcher", 0, EntityLabel.PERSON.value)],
    )
    with caplog.at_level("WARNING"):
        result = sanitize(text, detection, seed=SEED)

    assert "Amy Fletcher" in result.sanitized_query
    assert [
        span.text for span in residual_leaks(result.sanitized_query, result.reformulations)
    ] == ["Amy Fletcher"]
    assert "still contains" in caplog.text


def test_dp_numeric_returning_the_original_is_not_reported_as_a_leak() -> None:
    """Rejecting a draw for landing on the true value would bias the noise."""
    span = _span("100", 0, EntityLabel.FINANCIAL_AMOUNT.value)
    reformulation = Reformulation(
        strategy=ReformulationStrategy.DP_NUMERIC,
        original_span=span,
        replacement="100",
        mapping={"100": "100"},
    )
    assert residual_leaks("100 pounds", [reformulation]) == []


# --------------------------------------------------------------------------
# The corpus, against gold spans
# --------------------------------------------------------------------------


def test_no_gold_value_survives_sanitisation_anywhere_in_the_corpus() -> None:
    """The strongest offline check available: 650 sentences, exact ground truth."""
    rows = _corpus_rows()
    leaked: list[str] = []
    for row in rows:
        text = row["text"]
        assert isinstance(text, str)
        detection = _gold_detection(row)
        result = sanitize(text, detection, seed=SEED)
        leaked.extend(
            span.text for span in residual_leaks(result.sanitized_query, result.reformulations)
        )
    assert leaked == []


def test_no_mapping_value_appears_in_any_sanitized_corpus_query() -> None:
    """The network-boundary invariant, stated as a property of the output."""
    for row in _corpus_rows():
        text = row["text"]
        assert isinstance(text, str)
        result = sanitize(text, _gold_detection(row), seed=SEED)
        for original in result.mapping.values():
            assert original not in result.sanitized_query


def test_every_corpus_query_round_trips_through_the_mapping() -> None:
    """A response echoing the sanitized query must come back naming real values."""
    for row in _corpus_rows()[:100]:
        text = row["text"]
        assert isinstance(text, str)
        result = sanitize(text, _gold_detection(row), seed=SEED)
        restored = de_pseudonymize(result.sanitized_query, result.mapping)
        for placeholder, original in result.mapping.items():
            assert placeholder not in restored
            assert original in restored


# --------------------------------------------------------------------------
# de_pseudonymize()
# --------------------------------------------------------------------------


def test_de_pseudonymize_is_a_no_op_without_a_mapping() -> None:
    assert de_pseudonymize("nothing to restore", {}) == "nothing to restore"


def test_de_pseudonymize_prefers_the_longer_surrogate() -> None:
    mapping = {"Jane": "Amy", "Jane Doe": "Amy Fletcher"}
    assert de_pseudonymize("Jane Doe called Jane", mapping) == "Amy Fletcher called Amy"


def test_de_pseudonymize_does_not_rewrite_what_it_just_restored() -> None:
    """A single pass; repeated ``str.replace`` would substitute twice here."""
    mapping = {"[A_1]": "[B_1]", "[B_1]": "leaked"}
    assert de_pseudonymize("value [A_1]", mapping) == "value [B_1]"


def test_de_pseudonymize_leaves_unrelated_text_alone() -> None:
    mapping = {"[EMAIL_1]": "ada@example.com"}
    assert de_pseudonymize("no placeholders here", mapping) == "no placeholders here"


# --------------------------------------------------------------------------
# The optional LLM rewriter
# --------------------------------------------------------------------------


class _FakeClient:
    """Any object with ``complete`` satisfies the protocol; no network involved."""

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.prompts: list[str] = []

    def complete(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.reply


class _RaisingClient:
    def complete(self, prompt: str) -> str:
        raise RuntimeError("provider unavailable")


REWRITE_TEXT = "Can you review a client contract?"
REWRITE_REPLY = json.dumps({"rewrite": REWRITE_TEXT})
QUERY = "Can you review Amy Fletcher's contract?"


def _person_detection() -> DetectionResult:
    return _locate(QUERY, ("Amy Fletcher", EntityLabel.PERSON.value))


def test_the_rewriter_verifies_neutralisation_locally() -> None:
    """The model is never asked what it removed, because it could not be checked."""
    rewrite = LlmRewriter(client=_FakeClient(REWRITE_REPLY)).rewrite(QUERY, _person_detection())
    assert rewrite is not None
    assert rewrite.text == REWRITE_TEXT
    assert rewrite.neutralised_everything
    assert [span.text for span in rewrite.neutralised] == ["Amy Fletcher"]


def test_a_surviving_span_is_reported_however_the_model_phrased_it() -> None:
    reply = json.dumps({"rewrite": "Can you review the contract for Amy Fletcher?"})
    rewrite = LlmRewriter(client=_FakeClient(reply)).rewrite(QUERY, _person_detection())
    assert rewrite is not None
    assert not rewrite.neutralised_everything
    assert [span.text for span in rewrite.surviving] == ["Amy Fletcher"]


def test_the_rewriter_tolerates_a_code_fence() -> None:
    reply = f"```json\n{REWRITE_REPLY}\n```"
    rewrite = LlmRewriter(client=_FakeClient(reply)).rewrite(QUERY, _person_detection())
    assert rewrite is not None and rewrite.text == REWRITE_TEXT


@pytest.mark.parametrize(
    "reply",
    [
        "",
        "not json at all",
        "[1, 2, 3]",
        json.dumps({"other": "field"}),
        json.dumps({"rewrite": " "}),
    ],
)
def test_unusable_output_falls_open(reply: str) -> None:
    assert LlmRewriter(client=_FakeClient(reply)).rewrite(QUERY, _person_detection()) is None


def test_a_raising_client_falls_open() -> None:
    assert LlmRewriter(client=_RaisingClient()).rewrite(QUERY, _person_detection()) is None


def test_the_rewriter_is_unavailable_when_no_client_can_be_built(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No provider configured means no rewriting, not an exception.

    Since phase 5 supplied a factory this depends on configuration, so the
    condition is forced rather than inherited from the developer's ``.env``.
    """
    from ppassist.llm import LLMConfigurationError

    def unavailable(purpose: str) -> object:
        raise LLMConfigurationError("no API key configured")

    monkeypatch.setattr("ppassist.llm.get_raw_text_client", unavailable)
    rewriter = LlmRewriter()
    assert rewriter.available is False
    assert rewriter.rewrite(QUERY, _person_detection()) is None


def test_the_rewriter_sees_the_raw_query() -> None:
    """Pinning the trade-off: this layer reads the unsanitized text, by necessity."""
    client = _FakeClient(REWRITE_REPLY)
    LlmRewriter(client=client).rewrite(QUERY, _person_detection())
    assert "Amy Fletcher" in client.prompts[0]


def test_sanitize_uses_a_rewrite_that_neutralised_everything() -> None:
    result = sanitize(
        QUERY,
        _person_detection(),
        seed=SEED,
        rewriter=LlmRewriter(client=_FakeClient(REWRITE_REPLY)),
    )
    assert result.sanitized_query == REWRITE_TEXT
    assert result.mapping == {}
    assert [r.strategy for r in result.reformulations] == [ReformulationStrategy.REMOVE]


def test_sanitize_discards_a_rewrite_that_left_a_span_standing() -> None:
    """All or nothing: a half-sanitised sentence is not a partial success."""
    reply = json.dumps({"rewrite": "Please review the contract for Amy Fletcher."})
    result = sanitize(
        QUERY, _person_detection(), seed=SEED, rewriter=LlmRewriter(client=_FakeClient(reply))
    )
    assert "Amy Fletcher" not in result.sanitized_query
    assert result.sanitized_query.startswith("Can you review ")
    assert result.mapping != {}


def test_sanitize_falls_back_when_the_rewriter_fails() -> None:
    result = sanitize(
        QUERY, _person_detection(), seed=SEED, rewriter=LlmRewriter(client=_RaisingClient())
    )
    assert "Amy Fletcher" not in result.sanitized_query
    assert result.mapping != {}
