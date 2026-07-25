"""Tests for the HTTP API, driven through FastAPI's httpx-backed test client.

Every application under test is built by :func:`~backend.app.create_app` with
three things injected: a :class:`~ppassist.llm.mock.MockClient`, so no provider
is contacted; a store on ``tmp_path``, so no fixture row lands in a real study's
database; and a :class:`~ppassist.detection.PatternDetector`, so detection is
real but costs no spaCy load and returns the same spans every run.

Four properties carry the weight.

*The mapping is not in any response body.* Checked structurally -- the bodies
are walked for a ``mapping`` key and for any object keyed by a placeholder --
rather than by reading the schema, because the schema is the thing that could
change. The flagged text and the re-hydrated answer *are* returned, and that is
consistent rather than an exception: the client is the user's own browser
showing the user their own sentence. The invariant is about the reusable key.

*The endpoints differ in what they touch, and the differences are asserted.*
``/analyze`` reaches no provider and writes no row -- it runs on every
keystroke, so either would be a worse disclosure than anything the pipeline
does. ``/reformulate`` writes no row either. Only ``/query`` does both.

*A conversation is consistent and reversible across turns.* The same original
keeps the same surrogate in a later turn, and an answer quoting a placeholder
minted two turns ago is still restored -- which is the entire reason mappings
are held server-side.

*Erasure covers both stores.* Deleting a session removes the database rows and
discards the in-memory mapping; leaving either would mean the withdrawal did
not happen.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from backend.app import create_app
from backend.schemas import MAX_QUERY_CHARS
from backend.sessions import SessionStore
from backend.settings import ApiSettings
from ppassist.config import RawQueryMode
from ppassist.llm import MockClient
from ppassist.logging_store import LogStore
from ppassist.types import Span

EMAIL = "ada@example.com"
QUERY = f"Email {EMAIL} about the invoice."
PLACEHOLDER = "[EMAIL_1]"


class BrokenDetector:
    """A layer that fails, so the error path can be exercised deliberately."""

    name = "broken"

    def detect(self, text: str) -> list[Span]:
        msg = f"detector exploded on: {text}"
        raise RuntimeError(msg)


@pytest.fixture
def store(tmp_path: Path) -> LogStore:
    return LogStore(tmp_path / "api.db", RawQueryMode.PLAIN)


@pytest.fixture
def mock() -> MockClient:
    return MockClient()


def build_client(
    store: LogStore,
    mock: MockClient,
    *,
    detectors: list[Any] | None = None,
    sessions: SessionStore | None = None,
    raise_server_exceptions: bool = True,
) -> TestClient:
    """Build a test client over a fully injected application."""
    from ppassist.detection import PatternDetector

    app = create_app(
        store=store,
        client=mock,
        detectors=[PatternDetector()] if detectors is None else detectors,
        sessions=sessions,
        settings=ApiSettings(),
        seed=42,
    )
    return TestClient(app, raise_server_exceptions=raise_server_exceptions)


@pytest.fixture
def client(store: LogStore, mock: MockClient) -> Iterator[TestClient]:
    with build_client(store, mock) as test_client:
        yield test_client


def keys_anywhere(payload: Any) -> set[str]:
    """Every dictionary key appearing anywhere in a decoded JSON body."""
    if isinstance(payload, dict):
        found = set(payload)
        for value in payload.values():
            found |= keys_anywhere(value)
        return found
    if isinstance(payload, list):
        return set().union(*(keys_anywhere(item) for item in payload)) if payload else set()
    return set()


# --------------------------------------------------------------------------
# Health
# --------------------------------------------------------------------------


def test_health_reports_the_settings_that_decide_what_a_run_means(client: TestClient) -> None:
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["allow_raw_query_to_provider"] is False
    assert body["log_raw_queries"] in {mode.value for mode in RawQueryMode}
    assert body["schema_version"] >= 1


def test_health_builds_no_client_and_so_cannot_fail_on_a_dead_provider(
    client: TestClient,
    mock: MockClient,
) -> None:
    assert client.get("/health").status_code == 200
    assert mock.calls == []


def test_the_openapi_document_is_generated(client: TestClient) -> None:
    paths = client.get("/openapi.json").json()["paths"]
    assert {"/health", "/analyze", "/reformulate", "/query"} <= set(paths)


# --------------------------------------------------------------------------
# /analyze
# --------------------------------------------------------------------------


def test_analyze_returns_spans_and_a_risk_score(client: TestClient) -> None:
    body = client.post("/analyze", json={"text": QUERY}).json()
    assert [span["entity_type"] for span in body["spans"]] == ["EMAIL"]
    assert 0.0 <= body["risk"]["score"] <= 100.0
    assert body["risk"]["category"] in {"low", "medium", "high", "critical"}


def test_analyze_offsets_index_the_text_that_was_submitted(client: TestClient) -> None:
    span = client.post("/analyze", json={"text": QUERY}).json()["spans"][0]
    assert QUERY[span["start"] : span["end"]] == span["text"] == EMAIL


def test_analyze_never_calls_the_model(client: TestClient, mock: MockClient) -> None:
    """It runs as the user types; a call here would send the query keystroke by keystroke."""
    for length in range(1, len(QUERY) + 1):
        client.post("/analyze", json={"text": QUERY[:length]})
    assert mock.calls == []


def test_analyze_writes_no_log_row(client: TestClient, store: LogStore) -> None:
    """Logging here would build a character-by-character record of the raw query."""
    for length in range(1, len(QUERY) + 1):
        client.post("/analyze", json={"text": QUERY[:length]})
    assert store.count() == 0


def test_analyze_reports_its_own_timings(client: TestClient) -> None:
    timings = client.post("/analyze", json={"text": QUERY}).json()["timings_ms"]
    assert set(timings) == {"detect", "score"}


def test_a_clean_query_analyses_to_nothing(client: TestClient) -> None:
    body = client.post("/analyze", json={"text": "what is the capital of France?"}).json()
    assert body["spans"] == []
    assert body["risk"]["score"] == 0.0


def test_empty_text_is_rejected(client: TestClient) -> None:
    assert client.post("/analyze", json={"text": ""}).status_code == 422


def test_an_overlong_query_is_rejected(client: TestClient) -> None:
    response = client.post("/analyze", json={"text": "a" * (MAX_QUERY_CHARS + 1)})
    assert response.status_code == 422


# --------------------------------------------------------------------------
# /reformulate
# --------------------------------------------------------------------------


def test_reformulate_removes_the_original_and_explains_what_it_did(client: TestClient) -> None:
    body = client.post("/reformulate", json={"text": QUERY}).json()
    assert EMAIL not in body["sanitized_query"]
    assert body["sanitized_query"] == f"Email {PLACEHOLDER} about the invoice."
    assert body["suggestions"] == [
        {
            "entity_type": "EMAIL",
            "start": 6,
            "end": 6 + len(EMAIL),
            "original": EMAIL,
            "strategy": "redact",
            "replacement": PLACEHOLDER,
        }
    ]


def test_reformulate_reports_the_risk_of_the_original_text(client: TestClient) -> None:
    body = client.post("/reformulate", json={"text": QUERY}).json()
    assert body["risk"]["score"] > 0.0
    assert body["residual_leak_count"] == 0


def test_reformulate_issues_a_token_only_when_there_is_a_session_to_hold(
    client: TestClient,
) -> None:
    with_session = client.post("/reformulate", json={"text": QUERY, "session_id": "s1"}).json()
    without = client.post("/reformulate", json={"text": QUERY}).json()
    assert with_session["mapping_token"] and with_session["mapping_size"] == 1
    assert without["mapping_token"] is None


def test_reformulate_neither_calls_the_model_nor_logs(
    client: TestClient, mock: MockClient, store: LogStore
) -> None:
    """Nothing was sent, so there is no interaction to record and no trace to leave."""
    client.post("/reformulate", json={"text": QUERY, "session_id": "s1"})
    assert mock.calls == []
    assert store.count() == 0


def test_a_policy_override_is_applied(client: TestClient) -> None:
    body = client.post("/reformulate", json={"text": QUERY, "policy": {"EMAIL": "remove"}}).json()
    assert body["suggestions"][0]["strategy"] == "remove"
    assert EMAIL not in body["sanitized_query"]


def test_a_partial_policy_layers_over_the_defaults(client: TestClient) -> None:
    """Overriding one label must not silently redact every other one.

    The core treats a policy table as the *whole* policy -- a label missing from
    it falls to ``DEFAULT_UNKNOWN_STRATEGY``, which is ``REDACT``. Passing a
    caller's partial table straight through therefore meant that asking for one
    label to change turned every other label into a placeholder, with no error
    and a sanitized query that looked deliberate. The request models call this
    field *overrides*; ``_effective_policy`` is what makes that true.

    This failed toward destroying utility rather than privacy, which is why it
    survived phase 8: nothing about the output looked unsafe. It became visible
    the moment an interface offered a per-entity-type control.
    """
    text = f"Email {EMAIL} about the invoice for £4,250.00."
    body = client.post("/reformulate", json={"text": text, "policy": {"EMAIL": "remove"}}).json()

    strategies = {s["entity_type"]: s["strategy"] for s in body["suggestions"]}
    assert strategies["EMAIL"] == "remove"
    # FINANCIAL_AMOUNT was never mentioned by the caller, so it keeps its
    # default of GENERALIZE rather than collapsing to REDACT.
    assert strategies["FINANCIAL_AMOUNT"] == "generalize"


def test_a_partial_policy_layers_over_the_defaults_on_the_query_route(
    client: TestClient,
) -> None:
    """The same rule on the endpoint that actually sends, not only the preview."""
    text = f"Email {EMAIL} about the invoice for £4,250.00."
    body = client.post("/query", json={"text": text, "policy": {"EMAIL": "remove"}}).json()
    strategies = {s["entity_type"]: s["strategy"] for s in body["suggestions"]}
    assert strategies["FINANCIAL_AMOUNT"] == "generalize"


def test_an_unknown_strategy_is_rejected_rather_than_falling_back(client: TestClient) -> None:
    response = client.post("/reformulate", json={"text": QUERY, "policy": {"EMAIL": "shred"}})
    assert response.status_code == 422


def test_a_malformed_session_id_is_rejected(client: TestClient) -> None:
    response = client.post("/reformulate", json={"text": QUERY, "session_id": "../../etc"})
    assert response.status_code == 422


# --------------------------------------------------------------------------
# The mapping never reaches a response body
# --------------------------------------------------------------------------


def test_no_response_body_carries_a_mapping(client: TestClient) -> None:
    bodies = [
        client.post("/reformulate", json={"text": QUERY, "session_id": "s1"}).json(),
        client.post("/query", json={"text": QUERY, "session_id": "s1"}).json(),
        client.get("/session/s1").json(),
    ]
    for body in bodies:
        assert "mapping" not in keys_anywhere(body)


def test_no_response_body_is_keyed_by_a_placeholder(client: TestClient) -> None:
    """A mapping smuggled in under another name would still be keyed like one."""
    body = client.post("/query", json={"text": QUERY, "session_id": "s1"}).json()
    assert not [key for key in keys_anywhere(body) if key.startswith("[") and key.endswith("]")]


def test_the_token_is_a_receipt_and_the_count_is_a_count(client: TestClient) -> None:
    body = client.post("/query", json={"text": QUERY, "session_id": "s1"}).json()
    assert body["mapping_size"] == 1
    assert EMAIL not in body["mapping_token"]
    assert PLACEHOLDER not in body["mapping_token"]


def test_the_sanitized_and_sent_queries_carry_no_original(client: TestClient) -> None:
    body = client.post("/query", json={"text": QUERY}).json()
    assert EMAIL not in body["sanitized_query"]
    assert EMAIL not in body["sent_query"]


# --------------------------------------------------------------------------
# /query
# --------------------------------------------------------------------------


def test_query_runs_every_stage(client: TestClient) -> None:
    body = client.post("/query", json={"text": QUERY}).json()
    assert body["spans"] and body["risk"]["score"] > 0.0
    assert body["sanitized_query"] == f"Email {PLACEHOLDER} about the invoice."
    assert body["provider"] == "mock"
    assert body["blocked"] is False and body["error"] is None
    assert set(body["timings_ms"]) >= {"detect", "score", "sanitize", "llm", "total"}


def test_only_the_sanitized_text_reaches_the_client(client: TestClient, mock: MockClient) -> None:
    client.post("/query", json={"text": QUERY})
    assert len(mock.calls) == 1
    assert EMAIL not in mock.calls[0].prompt
    assert PLACEHOLDER in mock.calls[0].prompt


def test_the_answer_is_rehydrated_for_the_user(client: TestClient) -> None:
    body = client.post("/query", json={"text": QUERY}).json()
    assert PLACEHOLDER in body["llm_response"]
    assert EMAIL in body["display_response"]


def test_a_session_id_is_generated_when_none_is_given(client: TestClient) -> None:
    body = client.post("/query", json={"text": QUERY}).json()
    assert body["session_id"].startswith("anon-")


def test_the_semantic_layer_is_off_unless_asked_for(client: TestClient) -> None:
    assert client.post("/query", json={"text": QUERY}).json()["semantic_used"] is False


def test_baseline_mode_sends_the_query_as_typed_and_still_analyses_it(
    client: TestClient,
    mock: MockClient,
) -> None:
    body = client.post("/query", json={"text": QUERY, "privacy_on": False}).json()
    assert body["privacy_on"] is False
    assert body["sanitized_query"] is None
    assert body["sent_query"] == QUERY
    assert mock.calls[0].prompt == QUERY
    assert body["spans"] and body["risk"]["score"] > 0.0


def test_a_provider_failure_is_reported_rather_than_raised(store: LogStore) -> None:
    """The analysis is still worth showing when the model is not."""
    empty = MockClient(responses=[])
    with build_client(store, empty) as client:
        body = client.post("/query", json={"text": QUERY}).json()
    assert body["error"] is not None
    assert body["display_response"] is None
    assert body["spans"] and body["sanitized_query"] is not None


# --------------------------------------------------------------------------
# Logging
# --------------------------------------------------------------------------


def test_query_logs_exactly_one_row(client: TestClient, store: LogStore) -> None:
    body = client.post("/query", json={"text": QUERY, "session_id": "s1"}).json()
    rows = store.by_session("s1")
    assert len(rows) == 1
    assert rows[0].id == body["interaction_id"]


def test_the_logged_row_records_what_was_sent_and_what_came_back(
    client: TestClient,
    store: LogStore,
) -> None:
    client.post("/query", json={"text": QUERY, "session_id": "s1"})
    row = store.by_session("s1")[0]
    assert row.raw_query == QUERY
    assert row.sanitized_query == f"Email {PLACEHOLDER} about the invoice."
    assert row.provider == "mock"
    assert row.strategies == [{"entity_type": "EMAIL", "strategy": "redact"}]
    assert row.latency_ms is not None


def test_the_logged_row_records_the_policy_that_actually_ran(
    client: TestClient,
    store: LogStore,
) -> None:
    """The effective table, not the caller's delta.

    A row that stored only ``{"EMAIL": "remove"}`` would be unreadable to anyone
    who did not also know what ``DEFAULT_POLICY`` contained on the day it was
    written -- and the default is free to change between runs, which is exactly
    when the delta stops being enough to reconstruct what happened.
    """
    client.post("/query", json={"text": QUERY, "session_id": "s1", "policy": {"EMAIL": "remove"}})
    policy = store.by_session("s1")[0].policy

    assert policy is not None
    assert policy["EMAIL"] == "remove"
    assert policy["PERSON"] == "pseudonymize"
    assert len(policy) > 1


def test_a_run_under_the_defaults_records_no_policy(
    client: TestClient,
    store: LogStore,
) -> None:
    """``None`` still means "the defaults", and is stored as such.

    Not expanded into the default table: a row saying nothing was overridden is
    a different fact from a row listing an explicit policy that happens to match
    the defaults, and phase 10 should be able to tell them apart.
    """
    client.post("/query", json={"text": QUERY, "session_id": "s1"})
    assert store.by_session("s1")[0].policy is None


def test_a_baseline_run_is_logged_as_the_control_arm(client: TestClient, store: LogStore) -> None:
    client.post("/query", json={"text": QUERY, "session_id": "s1", "privacy_on": False})
    row = store.by_session("s1")[0]
    assert row.privacy_on is False
    assert row.spans and row.risk_score is not None


def test_turns_accumulate_in_one_session(client: TestClient, store: LogStore) -> None:
    for _ in range(3):
        client.post("/query", json={"text": QUERY, "session_id": "s1"})
    assert store.count("s1") == 3


# --------------------------------------------------------------------------
# Sessions across turns
# --------------------------------------------------------------------------


def test_the_same_original_keeps_its_surrogate_across_turns(client: TestClient) -> None:
    payload = {"text": QUERY, "session_id": "s1", "policy": {"EMAIL": "pseudonymize"}}
    first = client.post("/query", json=payload).json()
    second = client.post("/query", json=payload).json()
    assert first["sanitized_query"] == second["sanitized_query"]
    assert first["mapping_token"] == second["mapping_token"]


def test_separate_sessions_do_not_share_surrogates(client: TestClient) -> None:
    first = client.post("/query", json={"text": QUERY, "session_id": "s1"}).json()
    second = client.post("/query", json={"text": QUERY, "session_id": "s2"}).json()
    assert first["mapping_token"] != second["mapping_token"]


def test_an_answer_quoting_an_earlier_turns_placeholder_is_still_restored(store: LogStore) -> None:
    """The reason mappings are held per session rather than per request."""
    scripted = MockClient(
        responses=[
            "Noted, I will write to [EMAIL_1].",
            "You should follow up with [EMAIL_1] tomorrow.",
        ]
    )
    with build_client(store, scripted) as client:
        client.post("/query", json={"text": QUERY, "session_id": "s1"})
        second = client.post(
            "/query", json={"text": "Should I follow up?", "session_id": "s1"}
        ).json()

    assert second["spans"] == []
    assert second["llm_response"] == "You should follow up with [EMAIL_1] tomorrow."
    assert second["display_response"] == f"You should follow up with {EMAIL} tomorrow."


def test_an_expired_session_starts_a_new_one_rather_than_resuming(
    store: LogStore,
    mock: MockClient,
) -> None:
    sessions = SessionStore(ttl_seconds=-1.0, max_sessions=10)
    with build_client(store, mock, sessions=sessions) as client:
        first = client.post("/query", json={"text": QUERY, "session_id": "s1"}).json()
        second = client.post("/query", json={"text": QUERY, "session_id": "s1"}).json()
    assert first["mapping_token"] != second["mapping_token"]


# --------------------------------------------------------------------------
# Reading and erasing a session
# --------------------------------------------------------------------------


def test_a_session_reads_back_its_interactions(client: TestClient) -> None:
    client.post("/query", json={"text": QUERY, "session_id": "s1"})
    client.post("/query", json={"text": QUERY, "session_id": "s1"})
    body = client.get("/session/s1").json()
    assert body["count"] == 2
    assert body["mapping_held"] is True
    assert body["interactions"][0]["raw_query"] == QUERY


def test_an_unknown_session_reads_as_empty_rather_than_404(client: TestClient) -> None:
    """A 404 here would be an oracle for which session identifiers exist."""
    response = client.get("/session/never-used")
    assert response.status_code == 200
    assert response.json() == {
        "session_id": "never-used",
        "interactions": [],
        "count": 0,
        "mapping_held": False,
    }


def test_reading_a_session_does_not_keep_its_mapping_alive(
    store: LogStore,
    mock: MockClient,
) -> None:
    sessions = SessionStore(ttl_seconds=3600.0, max_sessions=10)
    with build_client(store, mock, sessions=sessions) as client:
        client.post("/query", json={"text": QUERY, "session_id": "s1"})
        held = sessions.peek("s1")
        assert held is not None
        before = held.last_used
        client.get("/session/s1")
        assert sessions.peek("s1").last_used == before  # type: ignore[union-attr]


def test_deleting_a_session_erases_both_stores(store: LogStore, mock: MockClient) -> None:
    sessions = SessionStore(ttl_seconds=3600.0, max_sessions=10)
    with build_client(store, mock, sessions=sessions) as client:
        client.post("/query", json={"text": QUERY, "session_id": "s1"})
        body = client.delete("/session/s1").json()
        assert body == {"session_id": "s1", "deleted_rows": 1, "mapping_dropped": True}
        assert client.get("/session/s1").json()["count"] == 0
    assert sessions.peek("s1") is None
    assert store.count("s1") == 0


def test_deleting_leaves_other_sessions_alone(client: TestClient, store: LogStore) -> None:
    client.post("/query", json={"text": QUERY, "session_id": "s1"})
    client.post("/query", json={"text": QUERY, "session_id": "s2"})
    client.delete("/session/s1")
    assert store.count("s2") == 1


def test_deleting_an_unknown_session_is_a_no_op(client: TestClient) -> None:
    response = client.delete("/session/never-used")
    assert response.status_code == 200
    assert response.json()["deleted_rows"] == 0


def test_deleting_twice_is_idempotent(client: TestClient) -> None:
    client.post("/query", json={"text": QUERY, "session_id": "s1"})
    assert client.delete("/session/s1").json()["deleted_rows"] == 1
    assert client.delete("/session/s1").json()["deleted_rows"] == 0


def test_a_malformed_session_id_in_the_path_is_rejected(client: TestClient) -> None:
    assert client.get("/session/not a session").status_code == 422


# --------------------------------------------------------------------------
# Failure and CORS
# --------------------------------------------------------------------------


def test_a_broken_detector_returns_500_without_echoing_the_query(
    store: LogStore,
    mock: MockClient,
) -> None:
    """An error body is the last place a raw query could escape a stage meant to stop it."""
    with build_client(
        store, mock, detectors=[BrokenDetector()], raise_server_exceptions=False
    ) as client:
        response = client.post("/analyze", json={"text": QUERY})
    assert response.status_code == 500
    assert EMAIL not in response.text
    assert QUERY not in response.text


def test_the_configured_origin_is_allowed(client: TestClient) -> None:
    response = client.post(
        "/analyze", json={"text": QUERY}, headers={"Origin": "http://localhost:5173"}
    )
    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"


def test_an_unconfigured_origin_is_refused(client: TestClient) -> None:
    """No wildcard, and a forged origin is refused rather than merely unreadable.

    CORS withholds the ``Access-Control-Allow-Origin`` header from an origin not
    on the list, which stops a foreign page reading a response back. The
    cross-origin guard goes further for a state-changing request: it refuses it
    outright, so a body-less cross-origin POST cannot run its side effect before
    CORS hides the result. See :class:`backend.app.CrossOriginGuard`.
    """
    response = client.post(
        "/analyze", json={"text": QUERY}, headers={"Origin": "https://evil.example"}
    )
    assert response.status_code == 403
    assert "access-control-allow-origin" not in response.headers


def test_the_setup_endpoint_refuses_a_forged_origin(client: TestClient) -> None:
    """The real CSRF target: a body-less cross-origin POST must not run its side effect.

    ``/setup/ollama/serve`` takes no body, so without the guard it is a CORS
    "simple request" -- no preflight -- and a page the user has open elsewhere
    could start the local Ollama daemon on their machine. The 403 fires in the
    guard, before the setup handler (or any Ollama probe) is reached.
    """
    response = client.post(
        "/setup/ollama/serve", headers={"Origin": "https://evil.example"}
    )
    assert response.status_code == 403


def test_a_same_origin_state_change_is_allowed(client: TestClient) -> None:
    """The guard must not break same-origin callers -- the ``/docs`` console, say.

    The test client speaks to ``http://testserver``; an ``Origin`` matching the
    request's own scheme and host is same-origin and passes through.
    """
    response = client.post(
        "/analyze", json={"text": QUERY}, headers={"Origin": "http://testserver"}
    )
    assert response.status_code == 200


# --------------------------------------------------------------------------
# The session store itself
# --------------------------------------------------------------------------


def test_sessions_are_evicted_least_recently_used_first() -> None:
    sessions = SessionStore(ttl_seconds=3600.0, max_sessions=2)
    sessions.get_or_create("a")
    sessions.get_or_create("b")
    sessions.get_or_create("a")
    sessions.get_or_create("c")
    assert sessions.peek("b") is None
    assert sessions.peek("a") is not None and sessions.peek("c") is not None


def test_clearing_reports_how_many_mappings_were_dropped() -> None:
    sessions = SessionStore(ttl_seconds=3600.0, max_sessions=10)
    sessions.get_or_create("a")
    sessions.get_or_create("b")
    assert sessions.clear() == 2
    assert len(sessions) == 0


def test_shutdown_discards_every_mapping(store: LogStore, mock: MockClient) -> None:
    """The mapping's lifetime ends with the process, not with whatever cleans up after it."""
    sessions = SessionStore(ttl_seconds=3600.0, max_sessions=10)
    with build_client(store, mock, sessions=sessions) as client:
        client.post("/query", json={"text": QUERY, "session_id": "s1"})
        assert len(sessions) == 1
    assert len(sessions) == 0


def test_cors_origins_parse_from_a_comma_separated_dotenv(tmp_path: Path) -> None:
    """A comma-separated CORS_ORIGINS in .env must parse, not stop the server.

    Regression test. pydantic-settings JSON-decodes a complex field at the
    source stage, so before ``NoDecode`` was added to the field the natural
    ``CORS_ORIGINS=http://a,http://b`` line -- exactly what ``.env.example``
    ships and what ``cp .env.example .env`` (the README's own instruction)
    produces -- raised a ``SettingsError`` and stopped ``create_app`` from
    starting. See backend/settings.py.
    """
    env = tmp_path / ".env"
    env.write_text(
        "CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5173\n",
        encoding="utf-8",
    )
    settings = ApiSettings(_env_file=str(env))
    assert settings.cors_origins == (
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    )


def test_a_single_cors_origin_dotenv_is_a_one_tuple(tmp_path: Path) -> None:
    """A value with no comma yields a one-element tuple, not a per-character split."""
    env = tmp_path / ".env"
    env.write_text("CORS_ORIGINS=http://localhost:5173\n", encoding="utf-8")
    settings = ApiSettings(_env_file=str(env))
    assert settings.cors_origins == ("http://localhost:5173",)
