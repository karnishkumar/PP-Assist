"""Smoke tests for the phase 0 scaffold.

These assert only that the package imports cleanly and that the core data
models validate as specified. They are replaced by real behavioural tests as
each module lands.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

import ppassist
from ppassist.config import LLMProvider, Settings
from ppassist.types import (
    DetectionResult,
    PipelineResult,
    Reformulation,
    ReformulationStrategy,
    RiskCategory,
    RiskScore,
    Span,
)

QUERY = "Email ada@example.com about the report."
EMAIL_START = QUERY.index("ada@example.com")
EMAIL_END = EMAIL_START + len("ada@example.com")


@pytest.fixture
def email_span() -> Span:
    return Span(
        text="ada@example.com",
        start=EMAIL_START,
        end=EMAIL_END,
        entity_type="EMAIL_ADDRESS",
        detector="presidio",
        confidence=0.95,
    )


def test_package_exposes_version_and_core_types() -> None:
    assert ppassist.__version__ == "0.1.0"
    assert ppassist.Span is Span


def test_submodules_import_cleanly() -> None:
    for name in ("detection", "scoring", "reformulation", "llm", "logging_store"):
        __import__(f"ppassist.{name}")


def test_span_offsets_match_original_text(email_span: Span) -> None:
    assert QUERY[email_span.start : email_span.end] == email_span.text


def test_span_rejects_inconsistent_offsets() -> None:
    with pytest.raises(ValidationError):
        Span(
            text="ada@example.com",
            start=0,
            end=3,
            entity_type="EMAIL_ADDRESS",
            detector="presidio",
            confidence=0.9,
        )


def test_span_rejects_out_of_range_confidence() -> None:
    with pytest.raises(ValidationError):
        Span(
            text="ada",
            start=0,
            end=3,
            entity_type="PERSON",
            detector="spacy",
            confidence=1.5,
        )


def test_detection_result_defaults_to_no_spans() -> None:
    assert DetectionResult(original_text=QUERY).spans == []


def test_risk_score_rejects_out_of_range_score() -> None:
    with pytest.raises(ValidationError):
        RiskScore(score=101.0, category=RiskCategory.CRITICAL)


def test_pipeline_result_round_trips(email_span: Span) -> None:
    reformulation = Reformulation(
        strategy=ReformulationStrategy.REDACT,
        original_span=email_span,
        replacement="[EMAIL_1]",
        mapping={"[EMAIL_1]": email_span.text},
    )
    result = PipelineResult(
        raw_query=QUERY,
        spans=[email_span],
        risk=RiskScore(score=60.0, category=RiskCategory.HIGH, per_span_contributions={0: 60.0}),
        sanitized_query=QUERY.replace(email_span.text, reformulation.replacement),
        mapping=reformulation.mapping,
    )

    assert result.llm_response is None
    assert email_span.text not in (result.sanitized_query or "")
    assert PipelineResult.model_validate(result.model_dump()) == result


def test_settings_defaults_are_deterministic() -> None:
    settings = Settings(_env_file=None)
    assert settings.seed == 42
    assert settings.llm_provider is LLMProvider.OPENAI
    # The loopback IP, deliberately, not "localhost": on Windows "localhost"
    # resolves to IPv6 ::1 first and Ollama listens on IPv4 only, so every call
    # pays a ~2.4s failover and the launchers' short readiness probes time out
    # against a server that is running. Pinned so it cannot drift back.
    assert settings.ollama_host == "http://127.0.0.1:11434"
