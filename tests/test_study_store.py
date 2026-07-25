"""Tests for the usability-study store.

Four properties carry the weight, and they mirror the interaction store's tests
one concern at a time.

*A participant's query is never in the file in clear text.* The strongest check
is the same one the interaction store uses for the mapping: write a distinctive
query, read the database back as **raw bytes**, and assert the plaintext is not
there under either study mode -- only its digest, and only under ``hash``.

*The redaction mode does what it says.* ``hash`` keeps a SHA-256 and drops the
text; ``omit`` keeps neither. There is no ``plain`` mode to test because the
enum has none.

*Erasure removes the bytes.* A withdrawal ``DELETE`` that left the row in a free
page would still pass a query-based test, so the erasure test reads the file.

*The export is flat, ordered and complete.* One header, one row per event, in id
order, with the columns the analysis depends on.

Nothing here touches the configured database: every store is built on a
``tmp_path`` file, so a test can never mix a fixture row into a real study's
record.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ppassist.config import StudyRawQueryMode
from ppassist.logging_store import (
    SCHEMA_VERSION,
    AcceptedSuggestion,
    StudyCondition,
    StudyEvent,
    StudyEventType,
    StudyStore,
    migrate,
)

SECRET = "my-diabetes-diagnosis-and-card-4111111111111111"


def consent(participant_id: str = "p-1") -> StudyEvent:
    return StudyEvent(
        participant_id=participant_id,
        event_type=StudyEventType.CONSENT,
        consent_version="v1",
    )


def task(participant_id: str = "p-1", *, final_query: str | None = None) -> StudyEvent:
    return StudyEvent(
        participant_id=participant_id,
        session_id="s1",
        event_type=StudyEventType.TASK,
        consent_version="v1",
        condition=StudyCondition.PROTECTED,
        task_id="freeform",
        completed=True,
        edit_count=3,
        suggestions_offered=2,
        suggestions_accepted=1,
        accepted=[AcceptedSuggestion(entity_type="PERSON", strategy="pseudonymize")],
        risk_before_send=55.0,
        time_on_task_ms=8200.0,
        final_query=final_query,
    )


@pytest.fixture
def store(tmp_path: Path) -> StudyStore:
    return StudyStore(tmp_path / "study.db", StudyRawQueryMode.OMIT)


# --------------------------------------------------------------------------
# Round-trip and reads
# --------------------------------------------------------------------------


def test_record_and_read_back_a_consent_and_a_task(store: StudyStore) -> None:
    store.record(consent())
    store.record(task())
    rows = store.by_participant("p-1")

    assert [row.event_type for row in rows] == [StudyEventType.CONSENT, StudyEventType.TASK]
    assert rows[1].condition is StudyCondition.PROTECTED
    assert rows[1].risk_before_send == 55.0
    assert rows[1].accepted == [AcceptedSuggestion(entity_type="PERSON", strategy="pseudonymize")]


def test_unknown_participant_reads_empty_rather_than_raising(store: StudyStore) -> None:
    assert store.by_participant("nobody") == []


def test_count_totals_and_per_participant(store: StudyStore) -> None:
    store.record(consent("p-1"))
    store.record(task("p-1"))
    store.record(consent("p-2"))
    assert store.count() == 3
    assert store.count("p-1") == 2
    assert store.count("p-2") == 1


# --------------------------------------------------------------------------
# The redaction posture: never a plaintext query
# --------------------------------------------------------------------------


def test_omit_mode_keeps_no_trace_of_the_query(tmp_path: Path) -> None:
    store = StudyStore(tmp_path / "omit.db", StudyRawQueryMode.OMIT)
    store.record(task(final_query=SECRET))

    assert SECRET.encode() not in (tmp_path / "omit.db").read_bytes()
    assert store.by_participant("p-1")[0].final_query_sha256 is None


def test_hash_mode_keeps_a_digest_but_not_the_query(tmp_path: Path) -> None:
    store = StudyStore(tmp_path / "hash.db", StudyRawQueryMode.HASH)
    store.record(task(final_query=SECRET))

    raw = (tmp_path / "hash.db").read_bytes()
    assert SECRET.encode() not in raw
    digest = store.by_participant("p-1")[0].final_query_sha256
    assert digest is not None
    assert len(digest) == 64
    assert digest.encode() in raw


def test_the_study_mode_has_no_plain_option() -> None:
    """The structural guarantee: there is no way to ask for a plaintext query."""
    assert "plain" not in {mode.value for mode in StudyRawQueryMode}
    assert {mode.value for mode in StudyRawQueryMode} == {"hash", "omit"}


def test_the_row_records_the_mode_it_was_written_under(tmp_path: Path) -> None:
    store = StudyStore(tmp_path / "hash.db", StudyRawQueryMode.HASH)
    store.record(consent())
    assert store.by_participant("p-1")[0].raw_query_mode is StudyRawQueryMode.HASH


# --------------------------------------------------------------------------
# Withdrawal
# --------------------------------------------------------------------------


def test_delete_participant_removes_rows_and_bytes(tmp_path: Path) -> None:
    path = tmp_path / "study.db"
    store = StudyStore(path, StudyRawQueryMode.HASH)
    store.record(consent())
    store.record(task(final_query=SECRET))

    digest = store.by_participant("p-1")[1].final_query_sha256 or ""
    assert digest and digest.encode() in path.read_bytes()

    deleted = store.delete_participant("p-1")
    assert deleted == 2
    assert store.count() == 0
    # The vacuum is what makes this a claim about the file, not just the table.
    assert digest.encode() not in path.read_bytes()


def test_delete_unknown_participant_is_a_no_op(store: StudyStore) -> None:
    assert store.delete_participant("nobody") == 0


def test_delete_leaves_other_participants_untouched(store: StudyStore) -> None:
    store.record(task("keep-me"))
    store.record(task("erase-me"))
    store.delete_participant("erase-me")
    assert store.count("keep-me") == 1
    assert store.count("erase-me") == 0


# --------------------------------------------------------------------------
# Export
# --------------------------------------------------------------------------


def test_export_csv_has_a_header_even_when_empty(store: StudyStore) -> None:
    lines = store.export_csv().splitlines()
    assert len(lines) == 1
    assert lines[0].startswith("id,participant_id,session_id,created_at,event_type")


def test_export_csv_is_one_row_per_event_in_id_order(store: StudyStore) -> None:
    store.record(consent("p-2"))
    store.record(task("p-1"))
    lines = store.export_csv().splitlines()
    assert len(lines) == 3  # header + two events
    # Ordered by id, not by participant: the consent row was written first.
    assert lines[1].split(",")[1] == "p-2"
    assert lines[2].split(",")[1] == "p-1"


def test_to_dataframe_carries_the_columns_on_an_empty_store(store: StudyStore) -> None:
    frame = store.to_dataframe()
    assert list(frame.columns)[:5] == [
        "id",
        "participant_id",
        "session_id",
        "created_at",
        "event_type",
    ]
    assert len(frame) == 0


# --------------------------------------------------------------------------
# Schema
# --------------------------------------------------------------------------


def test_a_new_study_store_migrates_the_file_to_the_current_version(tmp_path: Path) -> None:
    import sqlite3

    StudyStore(tmp_path / "study.db")
    with sqlite3.connect(tmp_path / "study.db") as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
        tables = {
            row[0]
            for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
    assert {"interactions", "study_events"} <= tables


def test_migrate_is_idempotent(tmp_path: Path) -> None:
    import sqlite3

    connection = sqlite3.connect(tmp_path / "study.db")
    assert migrate(connection) == SCHEMA_VERSION
    assert migrate(connection) == SCHEMA_VERSION
    connection.close()
