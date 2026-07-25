"""Tests for the end-to-end orchestrator.

Every test injects a :class:`~ppassist.llm.mock.MockClient`, so no provider is
ever called. That is what makes the strongest assertion in this file possible:
the mock records the exact string it was handed, so "the raw query never left the
machine" is checked against the argument itself rather than against the
pipeline's own account of what it sent.

Most tests also inject their detectors, which keeps them fast and, more
importantly, deterministic -- a fixed span list lets a test describe the
situation it is about (a repeated value the detector missed, say) instead of
hoping the real engine produces it. Two tests deliberately run the real stack, to
check that the wiring holds outside a fixture.

Four properties carry the weight:

*Both modes produce a complete record.* Baseline is a control arm, not a bypass:
``privacy_on=False`` still detects and scores, so the two arms are comparable
query by query. A baseline that recorded only the answer would leave phase 10's
comparison with no denominator.

*The boundary holds.* With privacy on, no detected value appears in what the
client received, and no mapping value does either.

*The round trip closes.* Placeholders go out, the response comes back, and
:attr:`~ppassist.types.PipelineResult.display_response` shows the user their own
values again while :attr:`~ppassist.types.PipelineResult.llm_response` keeps what
the provider actually said.

*Failures are handled in the right direction.* A provider being down is caught
and recorded; a detector raising is not, because a swallowed detection error
yields zero spans and would send the raw query onward with privacy still nominally
on.
"""

from __future__ import annotations

import inspect
import json

import pytest

from ppassist.detection import PatternDetector, SemanticDetector, detect
from ppassist.llm import LLMUnavailableError, MockClient
from ppassist.pipeline import DEFAULT_SYSTEM_PROMPT, Pipeline, run_pipeline
from ppassist.reformulation import Sanitizer
from ppassist.types import PipelineResult, ReformulationStrategy, RiskCategory, Span

EMAIL_QUERY = "Email ada@example.com about the invoice."
EMAIL = "ada@example.com"
REPEATED = "Email ada@example.com; ada@example.com is the old address."


class FixedDetector:
    """A layer returning spans a test chose, so the situation under test is exact."""

    def __init__(self, spans: list[Span], name: str = "fixture") -> None:
        self._spans = spans
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def detect(self, text: str) -> list[Span]:
        return list(self._spans)


class BrokenDetector:
    """A layer that fails, standing in for a genuinely broken engine."""

    @property
    def name(self) -> str:
        return "broken"

    def detect(self, text: str) -> list[Span]:
        raise RuntimeError("spaCy model missing")


def email_span(text: str = EMAIL_QUERY, occurrence: int = 0) -> Span:
    start = -1
    for _ in range(occurrence + 1):
        start = text.index(EMAIL, start + 1)
    return Span(
        text=EMAIL,
        start=start,
        end=start + len(EMAIL),
        entity_type="EMAIL",
        detector="fixture",
        confidence=0.95,
    )


def person_span() -> Span:
    text = "Ask Amy Fletcher to call me."
    return Span(
        text="Amy Fletcher",
        start=text.index("Amy Fletcher"),
        end=text.index("Amy Fletcher") + len("Amy Fletcher"),
        entity_type="PERSON",
        detector="fixture",
        confidence=0.85,
    )


def run(
    query: str,
    spans: list[Span],
    *,
    privacy_on: bool = True,
    policy: dict[str, ReformulationStrategy] | None = None,
) -> tuple[PipelineResult, MockClient]:
    client = MockClient()
    result = run_pipeline(
        query,
        privacy_on,
        False,
        policy,
        client=client,
        detectors=[FixedDetector(spans)],
    )
    return result, client


# --------------------------------------------------------------------------
# Both modes return a populated result
# --------------------------------------------------------------------------


def test_protected_mode_populates_every_stage() -> None:
    result, _ = run(EMAIL_QUERY, [email_span()])
    assert result.raw_query == EMAIL_QUERY
    assert result.privacy_on is True
    assert [s.entity_type for s in result.spans] == ["EMAIL"]
    assert result.risk is not None and result.risk.score > 0
    assert result.sanitized_query == "Email [EMAIL_1] about the invoice."
    assert result.mapping == {"[EMAIL_1]": EMAIL}
    assert result.llm_response and result.display_response
    assert result.error is None and result.blocked is False


def test_baseline_mode_populates_every_stage_except_sanitization() -> None:
    result, _ = run(EMAIL_QUERY, [email_span()], privacy_on=False)
    assert result.privacy_on is False
    assert result.sanitized_query is None
    assert result.mapping == {}
    assert result.reformulations == []
    assert result.llm_response and result.display_response


def test_baseline_still_detects_and_scores() -> None:
    # The control arm has to say what *would* have been protected, or the
    # privacy-versus-utility comparison has nothing to divide by.
    protected, _ = run(EMAIL_QUERY, [email_span()])
    baseline, _ = run(EMAIL_QUERY, [email_span()], privacy_on=False)
    assert [s.text for s in baseline.spans] == [EMAIL]
    assert baseline.risk is not None and protected.risk is not None
    assert baseline.risk.score == protected.risk.score


def test_baseline_sends_the_query_as_typed() -> None:
    result, client = run(EMAIL_QUERY, [email_span()], privacy_on=False)
    assert result.sent_query == EMAIL_QUERY
    assert client.calls[0].prompt == EMAIL_QUERY


def test_sent_query_follows_the_mode() -> None:
    protected, _ = run(EMAIL_QUERY, [email_span()])
    assert protected.sent_query == protected.sanitized_query
    baseline, _ = run(EMAIL_QUERY, [email_span()], privacy_on=False)
    assert baseline.sent_query == EMAIL_QUERY


# --------------------------------------------------------------------------
# The boundary
# --------------------------------------------------------------------------


def test_no_detected_value_reaches_the_client_with_privacy_on() -> None:
    _, client = run(EMAIL_QUERY, [email_span()])
    assert EMAIL not in client.calls[0].prompt


def test_the_raw_query_never_reaches_the_client_with_privacy_on() -> None:
    query = "Ask Amy Fletcher to call me."
    _, client = run(query, [person_span()])
    sent = client.calls[0].prompt
    assert query not in sent
    assert "Amy Fletcher" not in sent


def test_the_mapping_is_never_sent() -> None:
    # The mapping holds the real values. It exists so the answer can be
    # re-hydrated locally, and it must not appear in anything crossing the wire.
    result, client = run(EMAIL_QUERY, [email_span()])
    sent = client.calls[0].prompt + (client.calls[0].system or "")
    for original in result.mapping.values():
        assert original not in sent


def test_a_clean_query_is_sent_unchanged() -> None:
    result, client = run("What is the capital of France?", [])
    assert result.sanitized_query == "What is the capital of France?"
    assert client.calls[0].prompt == "What is the capital of France?"
    assert result.mapping == {}
    assert result.risk is not None and result.risk.category is RiskCategory.LOW


def test_the_system_prompt_is_sent_and_explains_the_placeholders() -> None:
    _, client = run(EMAIL_QUERY, [email_span()])
    assert client.calls[0].system == DEFAULT_SYSTEM_PROMPT
    assert "[PERSON_1]" in DEFAULT_SYSTEM_PROMPT


# --------------------------------------------------------------------------
# The round trip
# --------------------------------------------------------------------------


def test_de_pseudonymization_restores_the_original_for_display() -> None:
    result, _ = run(EMAIL_QUERY, [email_span()])
    assert result.llm_response is not None and result.display_response is not None
    assert "[EMAIL_1]" in result.llm_response
    assert EMAIL in result.display_response
    assert "[EMAIL_1]" not in result.display_response


def test_the_provider_response_is_kept_unmodified_beside_the_display_one() -> None:
    # Keeping both is what lets an evaluation ask whether the provider's own
    # words contained a real value.
    result, _ = run(EMAIL_QUERY, [email_span()])
    assert result.llm_response is not None
    assert result.llm_response != result.display_response
    assert EMAIL not in result.llm_response


def test_display_equals_response_when_nothing_is_restorable() -> None:
    # Generalisation contributes no mapping, by design: "an address" cannot be
    # restored to anyone in particular.
    span = person_span()
    policy = {"PERSON": ReformulationStrategy.GENERALIZE}
    result, _ = run("Ask Amy Fletcher to call me.", [span], policy=policy)
    assert result.mapping == {}
    assert result.display_response == result.llm_response


def test_baseline_display_equals_the_response() -> None:
    result, _ = run(EMAIL_QUERY, [email_span()], privacy_on=False)
    assert result.display_response == result.llm_response


# --------------------------------------------------------------------------
# The leak check at the boundary
# --------------------------------------------------------------------------


def test_an_undetected_repeat_blocks_the_call() -> None:
    # One occurrence detected, one missed. The value would cross the boundary
    # despite this system knowing it is sensitive, so the call is declined.
    client = MockClient()
    result = run_pipeline(
        REPEATED,
        client=client,
        use_semantic=False,
        detectors=[FixedDetector([email_span(REPEATED, occurrence=0)])],
    )
    assert result.blocked is True
    assert result.error is not None and "EMAIL" in result.error
    assert result.llm_response is None
    assert client.calls == []


def test_the_block_can_be_turned_off_for_an_ablation() -> None:
    client = MockClient()
    result = run_pipeline(
        REPEATED,
        client=client,
        use_semantic=False,
        detectors=[FixedDetector([email_span(REPEATED, occurrence=0)])],
        block_on_leak=False,
    )
    assert result.blocked is False
    assert result.llm_response is not None
    assert len(client.calls) == 1
    assert EMAIL in client.calls[0].prompt  # the point of measuring it


def test_residual_leaks_are_recorded_either_way() -> None:
    for block in (True, False):
        result = run_pipeline(
            REPEATED,
            client=MockClient(),
            use_semantic=False,
            detectors=[FixedDetector([email_span(REPEATED, occurrence=0)])],
            block_on_leak=block,
        )
        assert [span.entity_type for span in result.residual_leaks] == ["EMAIL"]


def test_a_fully_sanitized_query_records_no_leaks() -> None:
    result, _ = run(EMAIL_QUERY, [email_span()])
    assert result.residual_leaks == []


# --------------------------------------------------------------------------
# Failure handling
# --------------------------------------------------------------------------


def test_a_provider_failure_is_recorded_not_raised() -> None:
    class Failing(MockClient):
        def _generate(self, prompt: str, system: str | None) -> str:
            raise LLMUnavailableError("connection refused")

    result = run_pipeline(
        EMAIL_QUERY,
        client=Failing(),
        use_semantic=False,
        detectors=[FixedDetector([email_span()])],
    )
    assert result.llm_response is None
    assert result.error is not None and "LLMUnavailableError" in result.error
    assert result.sanitized_query is not None  # the analysis is still worth showing
    assert result.risk is not None


def test_a_broken_detector_raises_rather_than_reporting_a_clean_query() -> None:
    # The dangerous alternative: a swallowed exception yields zero spans, and
    # sanitization would faithfully send the raw query with privacy still on.
    with pytest.raises(RuntimeError, match="spaCy model missing"):
        run_pipeline(
            EMAIL_QUERY,
            client=MockClient(),
            use_semantic=False,
            detectors=[BrokenDetector()],
        )


def test_no_client_still_produces_the_analysis() -> None:
    pipeline = Pipeline(detectors=[FixedDetector([email_span()])])
    pipeline._client_resolved = True  # noqa: SLF001 - stand in for an unbuildable client
    pipeline._client = None  # noqa: SLF001
    result = pipeline.run(EMAIL_QUERY, use_semantic=False)
    assert result.llm_response is None
    assert result.error is not None and "no LLM client" in result.error
    assert result.sanitized_query == "Email [EMAIL_1] about the invoice."
    assert result.risk is not None


# --------------------------------------------------------------------------
# Metadata
# --------------------------------------------------------------------------


def test_the_provider_and_model_are_recorded() -> None:
    result, _ = run(EMAIL_QUERY, [email_span()])
    assert result.provider == "mock"
    assert result.model == "canned"


def test_timings_cover_the_stages_that_ran() -> None:
    protected, _ = run(EMAIL_QUERY, [email_span()])
    assert set(protected.timings_ms) == {
        "detect",
        "score",
        "sanitize",
        "llm",
        "rehydrate",
        "total",
    }
    assert all(value >= 0.0 for value in protected.timings_ms.values())


def test_a_stage_that_did_not_run_is_absent_rather_than_zero() -> None:
    # Absent is honest; 0.0 would read as an instantaneous sanitization.
    baseline, _ = run(EMAIL_QUERY, [email_span()], privacy_on=False)
    assert "sanitize" not in baseline.timings_ms


def test_a_blocked_run_records_no_llm_timing() -> None:
    result = run_pipeline(
        REPEATED,
        client=MockClient(),
        use_semantic=False,
        detectors=[FixedDetector([email_span(REPEATED, occurrence=0)])],
    )
    assert "llm" not in result.timings_ms
    assert "total" in result.timings_ms


def test_semantic_used_is_false_when_the_layer_is_off() -> None:
    result, _ = run(EMAIL_QUERY, [email_span()])
    assert result.semantic_used is False


def test_the_semantic_layer_is_off_unless_the_caller_asks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The default this file exists to protect. run_pipeline was first built with
    # use_semantic=True, which meant a plain call on a machine with a hosted
    # provider configured sent the RAW query to it before sanitization ran --
    # the one thing the tool exists to prevent, in its own default path. The
    # flag is recorded here rather than inferred from the result, because a
    # layer with no client produces exactly the same result as one never built.
    asked: list[bool] = []

    def record(use_semantic: bool) -> list[FixedDetector]:
        asked.append(use_semantic)
        return [FixedDetector([email_span()])]

    monkeypatch.setattr("ppassist.pipeline.default_detectors", record)

    run_pipeline(EMAIL_QUERY, client=MockClient())
    assert asked == [False]

    run_pipeline(EMAIL_QUERY, use_semantic=True, client=MockClient())
    assert asked == [False, True]


def test_the_pipeline_default_matches_the_detection_default() -> None:
    # Two entry points disagreeing about one flag is worse than either default
    # on its own: a reader would have to know which they were looking at to know
    # whether their query left the machine.
    assert (
        inspect.signature(run_pipeline).parameters["use_semantic"].default
        is inspect.signature(detect).parameters["use_semantic"].default
        is False
    )


def test_semantic_used_reports_the_layer_actually_running() -> None:
    # Not merely that it was asked for: the layer fails open, so an enabled
    # layer with no client is indistinguishable from one that found nothing --
    # and this flag is how a write-up states whether the raw query was sent.
    semantic_client = MockClient(responses=[json.dumps({"spans": []})])
    live = SemanticDetector(client=semantic_client)
    result = run_pipeline(
        EMAIL_QUERY,
        client=MockClient(),
        detectors=[PatternDetector(), live],
    )
    assert result.semantic_used is True

    # And the cost of that, stated as a test rather than only as prose: the
    # semantic layer sends the RAW query, before sanitization. This is the one
    # place the pipeline's own boundary invariant is knowingly relaxed, and
    # docs/limitations.md §4 says so.
    assert EMAIL in semantic_client.calls[0].prompt


# --------------------------------------------------------------------------
# Determinism, and the real stack
# --------------------------------------------------------------------------


def test_two_runs_of_the_same_query_agree() -> None:
    first, _ = run("Ask Amy Fletcher to call me.", [person_span()])
    second, _ = run("Ask Amy Fletcher to call me.", [person_span()])
    assert first.sanitized_query == second.sanitized_query
    assert first.mapping == second.mapping


def test_the_seed_controls_the_surrogate() -> None:
    query = "Ask Amy Fletcher to call me."
    detectors = [FixedDetector([person_span()])]
    a = run_pipeline(query, client=MockClient(), use_semantic=False, detectors=detectors, seed=1)
    b = run_pipeline(query, client=MockClient(), use_semantic=False, detectors=detectors, seed=2)
    assert a.sanitized_query != b.sanitized_query


def test_the_real_detector_stack_runs_end_to_end() -> None:
    client = MockClient()
    result = run_pipeline(
        "Email ada@example.com about card 4111111111111111.",
        client=client,
        use_semantic=False,
        detectors=[PatternDetector()],
    )
    assert EMAIL not in client.calls[0].prompt
    assert "4111111111111111" not in client.calls[0].prompt
    assert result.display_response is not None
    assert EMAIL in result.display_response


def test_a_pipeline_shares_a_session_only_when_given_one() -> None:
    # Default: each query is sanitized in its own session, so one row of an
    # evaluation cannot influence the next through accumulated placeholder
    # numbering. A conversation asks for the opposite explicitly.
    spans = [email_span()]
    plain = Pipeline(client=MockClient(), detectors=[FixedDetector(spans)])
    assert plain.run(EMAIL_QUERY, use_semantic=False).sanitized_query == (
        plain.run(EMAIL_QUERY, use_semantic=False).sanitized_query
    )

    shared = Pipeline(
        client=MockClient(),
        detectors=[FixedDetector(spans)],
        sanitizer=Sanitizer(),
    )
    first = shared.run(EMAIL_QUERY, use_semantic=False)
    second = shared.run(EMAIL_QUERY, use_semantic=False)
    # The same original keeps the same placeholder across turns, which is the
    # whole point of handing a session in.
    assert first.mapping == second.mapping == {"[EMAIL_1]": EMAIL}
