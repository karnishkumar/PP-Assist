"""Tests for the provider-agnostic LLM clients.

Nothing here touches a network. The OpenAI backend is exercised through an
injected SDK double, the Ollama backend through an ``httpx`` mock transport, and
the mock backend is offline by definition -- so the suite passes with no API key
set, no server running and the ``openai`` package's credentials unconfigured.
That is a requirement rather than a convenience: a test suite that silently
called a paid provider would make its own results unreproducible and would send
whatever text it happened to hold to a third party.

Four properties carry most of the weight:

*The failure taxonomy is a decision, not a description.* Whether an error is
retried follows from its class, so the tests assert the mapping from a provider's
exception to ours, and assert that a configuration error is raised on the first
attempt while a transient one is retried exactly as configured.

*``complete_json`` repairs once.* Not zero times, which would fail on a model
that added a sentence of preamble, and not in a loop, which would spend a budget
on a model that is not converging. The call counts are asserted directly.

*The vendor stays behind the boundary.* No ``openai`` or ``httpx`` exception may
escape a client; callers see :class:`~ppassist.llm.base.LLMError` and nothing
else.

*The wiring into phases 2 and 4 works.* The semantic detector and the LLM
rewriter were built against a factory that did not exist yet. These tests pin
that they now find it, and that they still fail open when it cannot be built.

*A configured provider is not permission to send it raw text.* Those same two
components are the project's documented exceptions to the invariant that only
sanitized text crosses the network, and both fail open -- which means a provider
appearing in ``.env`` would otherwise switch them on with nobody deciding
anything. The gate is asserted here from both sides: shut with everything else
in place, and open only when the operator said so.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import httpx
import pytest

from ppassist.config import LLMProvider, get_settings
from ppassist.detection.semantic import SemanticClient, SemanticDetector
from ppassist.llm import (
    LLMClient,
    LLMConfigurationError,
    LLMError,
    LLMJSONError,
    LLMResponseError,
    LLMUnavailableError,
    MockClient,
    OllamaClient,
    OpenAIClient,
    get_client,
    get_raw_text_client,
    reset_client_cache,
)
from ppassist.llm.base import BaseClient, json_prompt, repair_prompt, strip_code_fence
from ppassist.llm.mock import MOCK_NOTICE, canned_reply
from ppassist.reformulation.llm_rewrite import LlmRewriter, RewriteClient

SCHEMA = '{"answer": "<text>"}'


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


class RecordingClient(BaseClient):
    """A backend whose every call is scripted, for testing BaseClient itself."""

    provider = "recording"

    def __init__(self, outcomes: list[Any], **kwargs: Any) -> None:
        super().__init__(model="test", sleep=self.record_sleep, **kwargs)
        self.outcomes = list(outcomes)
        self.prompts: list[str] = []
        self.sleeps: list[float] = []

    def record_sleep(self, delay: float) -> None:
        self.sleeps.append(delay)

    def _generate(self, prompt: str, system: str | None) -> str:
        self.prompts.append(prompt)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        assert isinstance(outcome, str)
        return outcome


class FakeMessage:
    def __init__(self, content: str | None) -> None:
        self.content = content


class FakeChoice:
    def __init__(self, content: str | None, finish_reason: str = "stop") -> None:
        self.message = FakeMessage(content)
        self.finish_reason = finish_reason


class FakeCompletions:
    def __init__(self, outcome: Any) -> None:
        self.outcome = outcome
        self.kwargs: dict[str, Any] = {}

    def create(self, **kwargs: Any) -> Any:
        self.kwargs = kwargs
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


class FakeOpenAI:
    """Stands in for an ``openai.OpenAI`` instance."""

    def __init__(self, outcome: Any) -> None:
        self.chat = type("Chat", (), {"completions": FakeCompletions(outcome)})()


def openai_client(outcome: Any, **kwargs: Any) -> tuple[OpenAIClient, FakeOpenAI]:
    sdk = FakeOpenAI(outcome)
    return OpenAIClient(client=sdk, **kwargs), sdk


def ollama_client(handler: Any, **kwargs: Any) -> OllamaClient:
    return OllamaClient(transport=httpx.MockTransport(handler), max_retries=0, **kwargs)


@pytest.fixture
def openai_key() -> Iterator[None]:
    """Configure an API key for one test, then restore the real settings."""
    settings = get_settings()
    original = settings.openai_api_key
    object.__setattr__(settings, "openai_api_key", "sk-test")
    reset_client_cache()
    yield
    object.__setattr__(settings, "openai_api_key", original)
    reset_client_cache()


@pytest.fixture
def mock_provider() -> Iterator[None]:
    """Configure LLM_PROVIDER=mock for one test, then restore the real settings."""
    settings = get_settings()
    original = settings.llm_provider
    object.__setattr__(settings, "llm_provider", LLMProvider.MOCK)
    reset_client_cache()
    yield
    object.__setattr__(settings, "llm_provider", original)
    reset_client_cache()


@pytest.fixture
def raw_text_allowed() -> Iterator[None]:
    """Open the raw-text gate against a local provider, then restore settings.

    Ollama rather than OpenAI because that is the configuration the project
    argues for: if raw text has to be shown to a model, the model should be on
    the same machine.
    """
    settings = get_settings()
    original = (settings.llm_provider, settings.allow_raw_query_to_provider)
    object.__setattr__(settings, "llm_provider", LLMProvider.OLLAMA)
    object.__setattr__(settings, "allow_raw_query_to_provider", True)
    reset_client_cache()
    yield
    object.__setattr__(settings, "llm_provider", original[0])
    object.__setattr__(settings, "allow_raw_query_to_provider", original[1])
    reset_client_cache()


@pytest.fixture
def raw_text_refused(openai_key: None) -> Iterator[None]:
    """A fully configured hosted provider with the raw-text gate shut.

    The interesting case: nothing is missing, the key is present and a client
    builds fine. Only the permission is absent.
    """
    settings = get_settings()
    original = (settings.llm_provider, settings.allow_raw_query_to_provider)
    object.__setattr__(settings, "llm_provider", LLMProvider.OPENAI)
    object.__setattr__(settings, "allow_raw_query_to_provider", False)
    reset_client_cache()
    yield
    object.__setattr__(settings, "llm_provider", original[0])
    object.__setattr__(settings, "allow_raw_query_to_provider", original[1])
    reset_client_cache()


# --------------------------------------------------------------------------
# The protocol
# --------------------------------------------------------------------------


def test_every_backend_satisfies_the_client_protocol() -> None:
    clients = [MockClient(), OpenAIClient(api_key="unused"), OllamaClient()]
    for client in clients:
        assert isinstance(client, LLMClient)


def test_every_backend_satisfies_the_two_narrower_protocols() -> None:
    # Phases 2 and 4 declared their own single-method protocols so they would not
    # depend on this package's class hierarchy. That independence is only useful
    # if the real clients still fit through them.
    for client in (MockClient(), OpenAIClient(api_key="unused"), OllamaClient()):
        assert isinstance(client, SemanticClient)
        assert isinstance(client, RewriteClient)


def test_describe_reports_provider_and_model() -> None:
    assert MockClient(model="canned").describe() == {"provider": "mock", "model": "canned"}
    assert OpenAIClient(model="gpt-x", api_key="unused").describe()["provider"] == "openai"
    assert OllamaClient(model="llama3").describe() == {"provider": "ollama", "model": "llama3"}


# --------------------------------------------------------------------------
# Retries
# --------------------------------------------------------------------------


def test_a_transient_failure_is_retried_then_succeeds() -> None:
    client = RecordingClient([LLMUnavailableError("down"), "ok"], max_retries=2)
    assert client.complete("hi") == "ok"
    assert len(client.prompts) == 2


def test_retries_stop_at_the_configured_limit() -> None:
    client = RecordingClient([LLMUnavailableError("down")] * 5, max_retries=2)
    with pytest.raises(LLMUnavailableError):
        client.complete("hi")
    assert len(client.prompts) == 3  # the first attempt plus two retries


def test_backoff_doubles_and_is_not_jittered() -> None:
    client = RecordingClient([LLMUnavailableError("down")] * 5, max_retries=3)
    with pytest.raises(LLMUnavailableError):
        client.complete("hi")
    assert client.sleeps == [0.5, 1.0, 2.0]


def test_a_configuration_error_is_never_retried() -> None:
    # Repetition cannot supply an API key. Retrying one would turn a single
    # clear failure into three, and delay it by the whole backoff schedule.
    client = RecordingClient([LLMConfigurationError("no key"), "ok"], max_retries=3)
    with pytest.raises(LLMConfigurationError):
        client.complete("hi")
    assert len(client.prompts) == 1
    assert client.sleeps == []


def test_a_response_error_is_never_retried() -> None:
    client = RecordingClient([LLMResponseError("empty"), "ok"], max_retries=3)
    with pytest.raises(LLMResponseError):
        client.complete("hi")
    assert len(client.prompts) == 1


def test_retryability_is_carried_by_the_class() -> None:
    assert LLMUnavailableError.retryable is True
    assert LLMConfigurationError.retryable is False
    assert LLMResponseError.retryable is False
    assert LLMJSONError.retryable is False
    for error in (LLMConfigurationError, LLMUnavailableError, LLMResponseError, LLMJSONError):
        assert issubclass(error, LLMError)


# --------------------------------------------------------------------------
# complete_json
# --------------------------------------------------------------------------


def test_complete_json_parses_a_plain_object() -> None:
    client = RecordingClient(['{"answer": "42"}'])
    assert client.complete_json("q", SCHEMA) == {"answer": "42"}
    assert len(client.prompts) == 1


def test_complete_json_tolerates_a_code_fence() -> None:
    client = RecordingClient(['```json\n{"answer": "42"}\n```'])
    assert client.complete_json("q", SCHEMA) == {"answer": "42"}
    assert len(client.prompts) == 1


def test_complete_json_repairs_exactly_once_and_then_succeeds() -> None:
    client = RecordingClient(["sure, here you go!", '{"answer": "42"}'])
    assert client.complete_json("q", SCHEMA) == {"answer": "42"}
    assert len(client.prompts) == 2


def test_complete_json_gives_up_after_one_repair() -> None:
    # Two calls, not a loop: a model that has ignored an explicit example twice
    # is not about to converge, and every further attempt costs money.
    client = RecordingClient(["nope", "still nope", '{"answer": "42"}'])
    with pytest.raises(LLMJSONError):
        client.complete_json("q", SCHEMA)
    assert len(client.prompts) == 2


def test_complete_json_rejects_a_top_level_array() -> None:
    # Wrapping it would hand the caller a shape its own schema_hint never
    # described, under a key this module invented.
    client = RecordingClient(['[{"answer": "42"}]', "[1, 2]"])
    with pytest.raises(LLMJSONError):
        client.complete_json("q", SCHEMA)


def test_the_repair_prompt_shows_the_model_its_own_output_and_the_schema() -> None:
    client = RecordingClient(["not json at all", '{"answer": "42"}'])
    client.complete_json("q", SCHEMA)
    repair = client.prompts[1]
    assert "not json at all" in repair
    assert SCHEMA in repair


def test_an_oversized_reply_is_not_parsed() -> None:
    client = RecordingClient(["x" * 200_000, "y" * 200_000])
    with pytest.raises(LLMJSONError):
        client.complete_json("q", SCHEMA)


def test_json_and_repair_prompts_carry_the_schema() -> None:
    assert SCHEMA in json_prompt("q", SCHEMA)
    assert "q" in json_prompt("q", SCHEMA)
    assert "why" in repair_prompt(SCHEMA, "bad", "why")


def test_strip_code_fence_leaves_unfenced_text_alone() -> None:
    assert strip_code_fence('  {"a": 1}  ') == '{"a": 1}'


# --------------------------------------------------------------------------
# The OpenAI backend
# --------------------------------------------------------------------------


def test_openai_returns_the_message_content() -> None:
    client, _ = openai_client(type("R", (), {"choices": [FakeChoice("hello")]})())
    assert client.complete("hi") == "hello"


def test_openai_sends_the_system_message_first() -> None:
    client, sdk = openai_client(type("R", (), {"choices": [FakeChoice("hello")]})())
    client.complete("hi", "be brief")
    messages = sdk.chat.completions.kwargs["messages"]
    assert messages == [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "hi"},
    ]


def test_openai_omits_an_empty_system_message() -> None:
    client, sdk = openai_client(type("R", (), {"choices": [FakeChoice("hello")]})())
    client.complete("hi")
    assert [m["role"] for m in sdk.chat.completions.kwargs["messages"]] == ["user"]


def test_openai_passes_the_configured_model_and_temperature() -> None:
    client, sdk = openai_client(
        type("R", (), {"choices": [FakeChoice("hello")]})(), model="gpt-x", temperature=0.0
    )
    client.complete("hi")
    assert sdk.chat.completions.kwargs["model"] == "gpt-x"
    assert sdk.chat.completions.kwargs["temperature"] == 0.0


def test_openai_treats_empty_content_as_an_error() -> None:
    # A successful call that returned nothing is a real outcome -- a refusal, or
    # a stop hit at zero tokens. Passing "" on would read downstream as the
    # model having had nothing to say.
    client, _ = openai_client(type("R", (), {"choices": [FakeChoice("   ")]})())
    with pytest.raises(LLMResponseError):
        client.complete("hi")


def test_openai_treats_no_choices_as_an_error() -> None:
    client, _ = openai_client(type("R", (), {"choices": []})())
    with pytest.raises(LLMResponseError):
        client.complete("hi")


def test_openai_without_a_key_raises_at_construction() -> None:
    # Not on first use. A client that constructed happily with no key would make
    # the semantic detector and the rewriter report themselves as available, and
    # PipelineResult.semantic_used would then claim the raw query went to a
    # provider on a machine where it went nowhere.
    with pytest.raises(LLMConfigurationError, match="OPENAI_API_KEY"):
        OpenAIClient(api_key="")


def test_get_client_without_a_key_raises_rather_than_returning_a_dud() -> None:
    reset_client_cache()
    with pytest.raises(LLMConfigurationError):
        get_client(LLMProvider.OPENAI)


@pytest.mark.parametrize(
    ("vendor_error", "expected"),
    [
        ("APITimeoutError", LLMUnavailableError),
        ("APIConnectionError", LLMUnavailableError),
        ("RateLimitError", LLMUnavailableError),
        ("InternalServerError", LLMUnavailableError),
        ("AuthenticationError", LLMConfigurationError),
        ("PermissionDeniedError", LLMConfigurationError),
        ("NotFoundError", LLMConfigurationError),
    ],
)
def test_openai_errors_are_translated(vendor_error: str, expected: type[LLMError]) -> None:
    openai = pytest.importorskip("openai")
    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    response = httpx.Response(500, request=request, json={"error": {"message": "boom"}})
    cls = getattr(openai, vendor_error)
    if vendor_error in {"APITimeoutError", "APIConnectionError"}:
        raised: Exception = cls(request=request)
    else:
        raised = cls("boom", response=response, body=None)

    client, _ = openai_client(raised, max_retries=0)
    with pytest.raises(expected):
        client.complete("hi")


def test_no_openai_exception_escapes_the_client() -> None:
    openai = pytest.importorskip("openai")
    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    response = httpx.Response(418, request=request, json={"error": {"message": "teapot"}})
    client, _ = openai_client(openai.APIStatusError("teapot", response=response, body=None))
    with pytest.raises(LLMError):
        client.complete("hi")


def test_openai_disables_the_sdk_retry_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    # Otherwise one "attempt" here is up to three requests, the two policies
    # multiply, and any latency this project reports is a policy nobody wrote.
    openai = pytest.importorskip("openai")
    captured: dict[str, Any] = {}

    def fake_ctor(**kwargs: Any) -> FakeOpenAI:
        captured.update(kwargs)
        return FakeOpenAI(type("R", (), {"choices": [FakeChoice("hello")]})())

    monkeypatch.setattr(openai, "OpenAI", fake_ctor)
    OpenAIClient(api_key="sk-test", timeout=7.5).complete("hi")
    assert captured["max_retries"] == 0
    assert captured["timeout"] == 7.5


# --------------------------------------------------------------------------
# The Ollama backend
# --------------------------------------------------------------------------


def ok_handler(
    payload: dict[str, Any] | None = None,
) -> tuple[Any, list[httpx.Request]]:
    """Return a 200 handler and the list it records requests into."""
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=payload or {"response": "hello"})

    return handler, requests


def test_ollama_returns_the_response_field() -> None:
    handler, _ = ok_handler()
    assert ollama_client(handler).complete("hi") == "hello"


def test_ollama_payload_carries_the_model_seed_and_temperature() -> None:
    handler, requests = ok_handler()
    client = ollama_client(handler, model="llama3", seed=42, temperature=0.0)
    client.complete("hi", "be brief")
    body = json.loads(requests[0].content)
    assert body["model"] == "llama3"
    assert body["prompt"] == "hi"
    assert body["system"] == "be brief"
    assert body["stream"] is False
    assert body["options"] == {"temperature": 0.0, "seed": 42}


def test_ollama_omits_the_system_field_when_there_is_none() -> None:
    handler, requests = ok_handler()
    ollama_client(handler).complete("hi")
    assert "system" not in json.loads(requests[0].content)


def test_ollama_posts_to_the_configured_host() -> None:
    handler, requests = ok_handler()
    ollama_client(handler, host="http://example.test:9999/").complete("hi")
    assert str(requests[0].url) == "http://example.test:9999/api/generate"


def test_ollama_reports_a_missing_model_as_configuration() -> None:
    # 404 from this endpoint means the model is not pulled: a fact about the
    # machine, which retrying will not change.
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": "model 'llama3' not found"})

    with pytest.raises(LLMConfigurationError, match="ollama pull"):
        ollama_client(handler).complete("hi")


@pytest.mark.parametrize("status", [408, 429, 500, 502, 503, 504])
def test_ollama_retryable_statuses(status: int) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, text="busy")

    with pytest.raises(LLMUnavailableError):
        ollama_client(handler).complete("hi")


def test_ollama_other_error_statuses_are_response_errors() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, text="bad request")

    with pytest.raises(LLMResponseError):
        ollama_client(handler).complete("hi")


def test_ollama_connection_failure_is_unavailable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(LLMUnavailableError, match="could not reach ollama"):
        ollama_client(handler).complete("hi")


def test_ollama_timeout_is_unavailable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(LLMUnavailableError, match="timed out"):
        ollama_client(handler).complete("hi")


def test_ollama_empty_generation_is_an_error() -> None:
    handler, _ = ok_handler({"response": "  "})
    with pytest.raises(LLMResponseError, match="empty response"):
        ollama_client(handler).complete("hi")


def test_ollama_non_json_body_is_an_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>not json</html>")

    with pytest.raises(LLMResponseError, match="non-JSON"):
        ollama_client(handler).complete("hi")


def test_ollama_retries_a_transient_status_then_succeeds() -> None:
    attempts: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(1)
        if len(attempts) == 1:
            return httpx.Response(503, text="warming up")
        return httpx.Response(200, json={"response": "hello"})

    client = OllamaClient(transport=httpx.MockTransport(handler), max_retries=1)
    client._sleep = lambda _: None  # noqa: SLF001 - do not wait through the backoff
    assert client.complete("hi") == "hello"
    assert len(attempts) == 2


# --------------------------------------------------------------------------
# The mock backend
# --------------------------------------------------------------------------


def test_mock_returns_scripted_replies_in_order() -> None:
    client = MockClient(responses=["one", "two"])
    assert [client.complete("a"), client.complete("b")] == ["one", "two"]


def test_mock_raises_rather_than_repeating_itself() -> None:
    # A scripted test that makes an unexpected extra call should fail loudly.
    client = MockClient(responses=["only one"])
    client.complete("a")
    with pytest.raises(LLMResponseError, match="ran out of scripted responses"):
        client.complete("b")


def test_mock_handler_sees_the_prompt_and_system() -> None:
    client = MockClient(handler=lambda prompt, system: f"{system}|{prompt}")
    assert client.complete("q", "sys") == "sys|q"


def test_mock_records_every_call() -> None:
    client = MockClient()
    client.complete("first", "sys")
    client.complete("second")
    assert [call.prompt for call in client.calls] == ["first", "second"]
    assert client.calls[0].system == "sys"
    assert client.calls[1].system is None


def test_a_canned_reply_always_says_no_model_was_called() -> None:
    # Three independent markers -- this string, the provider in describe(), and
    # PipelineResult.provider -- because one marker in one place would not
    # survive a number being copied into a results table.
    assert MOCK_NOTICE in canned_reply("anything")
    assert MockClient().describe()["provider"] == "mock"


def test_a_canned_reply_echoes_placeholders_once_each() -> None:
    reply = canned_reply("Ask [PERSON_1] and [EMAIL_1] and [PERSON_1] again")
    assert "[PERSON_1]" in reply
    assert "[EMAIL_1]" in reply
    assert reply.count("[PERSON_1]") == 1


def test_the_mock_is_deterministic() -> None:
    assert canned_reply("Ask [PERSON_1]") == canned_reply("Ask [PERSON_1]")


# --------------------------------------------------------------------------
# The factory
# --------------------------------------------------------------------------


def test_get_client_builds_the_requested_provider(openai_key: None) -> None:
    assert isinstance(get_client(LLMProvider.MOCK), MockClient)
    assert isinstance(get_client(LLMProvider.OPENAI), OpenAIClient)
    assert isinstance(get_client(LLMProvider.OLLAMA), OllamaClient)


def test_the_real_backends_are_shared_and_the_mock_is_not() -> None:
    # A mock records what it was sent; sharing one would accumulate one caller's
    # prompts into another's assertions.
    assert get_client(LLMProvider.OLLAMA) is get_client(LLMProvider.OLLAMA)
    assert get_client(LLMProvider.MOCK) is not get_client(LLMProvider.MOCK)


def test_resetting_the_cache_builds_a_fresh_client() -> None:
    first = get_client(LLMProvider.OLLAMA)
    reset_client_cache()
    assert get_client(LLMProvider.OLLAMA) is not first


def test_get_client_follows_the_configured_provider(mock_provider: None) -> None:
    assert isinstance(get_client(), MockClient)


def test_construction_validates_configuration_but_not_credentials() -> None:
    # The line between the two: a missing key is free to check and must fail
    # here; whether the key *works* needs a request, and no request is made.
    client = OpenAIClient(api_key="sk-not-a-real-key")
    assert client.describe()["provider"] == "openai"


# --------------------------------------------------------------------------
# The raw-text gate
# --------------------------------------------------------------------------


def test_a_configured_provider_is_not_permission_to_send_raw_text(
    raw_text_refused: None,
) -> None:
    # Nothing is missing here: the key is set and get_client succeeds. What is
    # absent is permission, and that is the whole point of the gate -- before it
    # existed, a provider appearing in .env silently enabled two components that
    # send the unsanitized query.
    assert isinstance(get_client(), OpenAIClient)
    assert get_raw_text_client("a test") is None


def test_an_open_gate_yields_the_configured_client(raw_text_allowed: None) -> None:
    assert isinstance(get_raw_text_client("a test"), OllamaClient)


def test_the_mock_provider_is_exempt_from_the_gate(mock_provider: None) -> None:
    # Nothing leaves the process under the mock, so gating it would cost the
    # offline demo and this suite real coverage and buy no privacy at all.
    settings = get_settings()
    assert settings.allow_raw_query_to_provider is False
    assert isinstance(get_raw_text_client("a test"), MockClient)


def test_the_gate_shuts_both_raw_text_layers_together(raw_text_refused: None) -> None:
    # One setting, both exceptions to the invariant. They fail open, so a
    # half-closed gate would leave one of them quietly live.
    assert SemanticDetector().available is False
    assert LlmRewriter().available is False


def test_a_client_passed_explicitly_bypasses_the_gate(raw_text_refused: None) -> None:
    # Not a hole. The setting governs what the ambient configuration does on a
    # caller's behalf; constructing a client and handing it over is already the
    # explicit act the setting exists to require.
    assert SemanticDetector(client=MockClient()).available is True
    assert LlmRewriter(client=MockClient()).available is True


# --------------------------------------------------------------------------
# Wiring into phases 2 and 4
# --------------------------------------------------------------------------


def test_the_semantic_detector_now_finds_a_client(mock_provider: None) -> None:
    # Phase 2 shipped this layer against a factory that did not exist yet.
    assert SemanticDetector().available is True


def test_the_llm_rewriter_now_finds_a_client(mock_provider: None) -> None:
    assert LlmRewriter().available is True


def test_the_semantic_detector_fails_open_when_no_client_can_be_built(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(purpose: str) -> LLMClient:
        raise LLMConfigurationError("no key")

    monkeypatch.setattr("ppassist.llm.get_raw_text_client", boom)
    detector = SemanticDetector()
    assert detector.available is False
    assert detector.detect("Email ada@example.com") == []


def test_the_rewriter_fails_open_when_no_client_can_be_built(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ppassist.types import DetectionResult

    def boom(purpose: str) -> LLMClient:
        raise LLMConfigurationError("no key")

    monkeypatch.setattr("ppassist.llm.get_raw_text_client", boom)
    rewriter = LlmRewriter()
    assert rewriter.available is False
    assert rewriter.rewrite("hello", DetectionResult(original_text="hello")) is None


def test_the_semantic_layer_uses_the_client_it_was_given() -> None:
    reply = json.dumps(
        {"spans": [{"text": "my daughter", "type": "RELATIONSHIP", "reason": "a child"}]}
    )
    client = MockClient(responses=[reply])
    spans = SemanticDetector(client=client).detect("Email my daughter's school")
    assert [(span.entity_type, span.text) for span in spans] == [("RELATIONSHIP", "my daughter")]
    assert len(client.calls) == 1
