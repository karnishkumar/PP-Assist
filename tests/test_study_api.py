"""Tests for the study HTTP endpoints: consent, event, export, withdrawal.

Every application under test injects a :class:`~ppassist.logging_store.LogStore`
and a :class:`~ppassist.logging_store.StudyStore` on ``tmp_path``, so no fixture
row lands in a real study's database, and a :class:`~ppassist.llm.mock.MockClient`
so no provider is contacted.

The properties that matter here:

*Consent and task events are recorded, and read back with the right shape.* The
receipt names the row and the redaction mode; the store holds the row.

*Withdrawal erases and is idempotent.* ``DELETE /participant/{id}`` removes every
row for a participant and a second call reports zero rather than a ``404`` -- the
endpoint must not become an oracle for which participants exist.

*No response carries a mapping, and no stored row carries a plaintext query.*
The first is the project's headline invariant, checked structurally; the second
is the study's own stricter posture, checked against the store file the endpoint
wrote to.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from backend.app import create_app
from backend.settings import ApiSettings
from ppassist.config import RawQueryMode, StudyRawQueryMode
from ppassist.detection import PatternDetector
from ppassist.llm import MockClient
from ppassist.logging_store import LogStore, StudyStore

PARTICIPANT = "p-abc123"
SECRET = "diagnosed with type 2 diabetes, card 4111111111111111"


@pytest.fixture
def study(tmp_path: Path) -> StudyStore:
    return StudyStore(tmp_path / "api.db", StudyRawQueryMode.OMIT)


@pytest.fixture
def client(tmp_path: Path, study: StudyStore) -> Iterator[TestClient]:
    app = create_app(
        store=LogStore(tmp_path / "api.db", RawQueryMode.PLAIN),
        study=study,
        client=MockClient(),
        detectors=[PatternDetector()],
        settings=ApiSettings(),
        seed=42,
    )
    with TestClient(app) as test_client:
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


def consent_body(participant_id: str = PARTICIPANT) -> dict[str, Any]:
    return {
        "participant_id": participant_id,
        "consent_version": "2026-07-22.v1",
        "condition": "protected",
    }


def task_body(participant_id: str = PARTICIPANT, **overrides: Any) -> dict[str, Any]:
    body = {
        "participant_id": participant_id,
        "session_id": "ui-1",
        "task_id": "freeform",
        "condition": "protected",
        "completed": True,
        "edit_count": 2,
        "suggestions_offered": 3,
        "suggestions_accepted": 2,
        "accepted": [{"entity_type": "PERSON", "strategy": "pseudonymize"}],
        "risk_before_send": 61.0,
        "time_on_task_ms": 7300.0,
        "consent_version": "2026-07-22.v1",
        "final_query": None,
    }
    body.update(overrides)
    return body


# --------------------------------------------------------------------------
# Consent
# --------------------------------------------------------------------------


def test_consent_records_a_row_and_returns_a_receipt(
    client: TestClient, study: StudyStore
) -> None:
    body = client.post("/study/consent", json=consent_body()).json()
    assert body["participant_id"] == PARTICIPANT
    assert body["event_type"] == "consent"
    assert body["raw_query_mode"] == "omit"
    assert body["recorded"] is True

    rows = study.by_participant(PARTICIPANT)
    assert len(rows) == 1
    assert rows[0].event_type.value == "consent"
    assert rows[0].consent_version == "2026-07-22.v1"


def test_a_bad_participant_id_is_rejected(client: TestClient) -> None:
    body = consent_body(participant_id="has spaces and £")
    assert client.post("/study/consent", json=body).status_code == 422


# --------------------------------------------------------------------------
# Task events
# --------------------------------------------------------------------------


def test_event_records_the_telemetry(client: TestClient, study: StudyStore) -> None:
    body = client.post("/study/event", json=task_body()).json()
    assert body["event_type"] == "task"

    row = study.by_participant(PARTICIPANT)[0]
    assert row.condition is not None and row.condition.value == "protected"
    assert row.edit_count == 2
    assert row.suggestions_offered == 3
    assert row.suggestions_accepted == 2
    assert row.risk_before_send == 61.0
    assert [item.entity_type for item in row.accepted] == ["PERSON"]


def test_a_query_sent_with_an_event_is_never_stored_in_clear_text(
    client: TestClient, study: StudyStore
) -> None:
    client.post("/study/event", json=task_body(final_query=SECRET))
    # Under omit, no digest and -- crucially -- no plaintext anywhere in the file.
    assert study.by_participant(PARTICIPANT)[0].final_query_sha256 is None
    assert SECRET.encode() not in study.path.read_bytes()


# --------------------------------------------------------------------------
# Export
# --------------------------------------------------------------------------


def test_export_returns_a_csv_of_every_row(client: TestClient) -> None:
    client.post("/study/consent", json=consent_body())
    client.post("/study/event", json=task_body())

    response = client.get("/export/study.csv")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/csv")
    lines = response.text.splitlines()
    assert lines[0].startswith("id,participant_id")
    assert len(lines) == 3  # header + two events


def test_export_carries_no_mapping_and_no_plaintext_query(
    client: TestClient,
) -> None:
    client.post("/study/event", json=task_body(final_query=SECRET))
    text = client.get("/export/study.csv").text
    assert "mapping" not in text
    assert SECRET not in text


# --------------------------------------------------------------------------
# Withdrawal
# --------------------------------------------------------------------------


def test_withdrawal_erases_every_row_and_is_idempotent(
    client: TestClient, study: StudyStore
) -> None:
    client.post("/study/consent", json=consent_body())
    client.post("/study/event", json=task_body())
    assert study.count(PARTICIPANT) == 2

    first = client.delete(f"/participant/{PARTICIPANT}").json()
    assert first == {"participant_id": PARTICIPANT, "deleted_rows": 2}
    assert study.count(PARTICIPANT) == 0

    second = client.delete(f"/participant/{PARTICIPANT}").json()
    assert second["deleted_rows"] == 0


def test_withdrawal_leaves_other_participants_untouched(
    client: TestClient, study: StudyStore
) -> None:
    client.post("/study/event", json=task_body("p-keep"))
    client.post("/study/event", json=task_body("p-drop"))
    client.delete("/participant/p-drop")
    assert study.count("p-keep") == 1
    assert study.count("p-drop") == 0


# --------------------------------------------------------------------------
# The invariant, on every study body
# --------------------------------------------------------------------------


def test_no_study_response_body_carries_a_mapping(client: TestClient) -> None:
    bodies = [
        client.post("/study/consent", json=consent_body()).json(),
        client.post("/study/event", json=task_body()).json(),
        client.delete(f"/participant/{PARTICIPANT}").json(),
    ]
    for body in bodies:
        keys = keys_anywhere(body)
        assert "mapping" not in keys
        assert not any(key.startswith("[") and key.endswith("]") for key in keys)
