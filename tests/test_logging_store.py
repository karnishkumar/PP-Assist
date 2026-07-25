"""Tests for the SQLite logging store.

Four properties carry the weight here.

*The mapping is not in the file.* Not "is not returned", not "is dropped by
convention" -- the store is handed a whole :class:`PipelineResult`, mapping
included, and the strongest available check is to write one, then read the
database back as **raw bytes** and look for the originals. That test is what
makes the claim about the store rather than about the code path a test happened
to take.

*A redaction mode does what its documentation says, column by column.* The mode
table in ``ppassist/logging_store/store.py`` is the contract, so each row of it
is asserted, including the parts that are kept -- a mode that quietly dropped
the sanitized query would break the evaluation instead of the privacy.

*Span text is masked, not deleted.* A redacted row must still read back as
valid :class:`Span` objects, or detection cannot be analysed on a redacted file
at all.

*Erasure removes the bytes.* A ``DELETE`` that left the row in a free page
would still pass a query-based test, so the erasure test also reads the file.

Nothing here touches the configured database: every store is built on a
``tmp_path`` file. A test that wrote to ``data/ppassist.db`` would mix fixture
rows into a study's real record.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from ppassist.config import RawQueryMode
from ppassist.logging_store import (
    MASK_CHARACTER,
    SCHEMA_VERSION,
    InteractionRecord,
    LogStore,
    migrate,
    run_metadata,
)
from ppassist.types import (
    PipelineResult,
    Reformulation,
    ReformulationStrategy,
    RiskCategory,
    RiskScore,
    Span,
)

EMAIL = "ada@example.com"
RAW = f"Email {EMAIL} about the invoice."
SANITIZED = "Email [EMAIL_1] about the invoice."


def email_span() -> Span:
    return Span(
        text=EMAIL,
        start=6,
        end=6 + len(EMAIL),
        entity_type="EMAIL",
        detector="pattern",
        confidence=0.95,
    )


def a_result(**overrides: object) -> PipelineResult:
    """A complete result, so a test can override the one field it is about."""
    span = email_span()
    defaults: dict[str, object] = {
        "raw_query": RAW,
        "privacy_on": True,
        "spans": [span],
        "risk": RiskScore(
            score=42.0, category=RiskCategory.MEDIUM, per_span_contributions={0: 42.0}
        ),
        "sanitized_query": SANITIZED,
        "mapping": {"[EMAIL_1]": EMAIL},
        "reformulations": [
            Reformulation(
                strategy=ReformulationStrategy.REDACT,
                original_span=span,
                replacement="[EMAIL_1]",
                mapping={"[EMAIL_1]": EMAIL},
            )
        ],
        "llm_response": "I have drafted a note to [EMAIL_1].",
        "display_response": f"I have drafted a note to {EMAIL}.",
        "provider": "mock",
        "model": "canned",
        "timings_ms": {"detect": 5.0, "score": 0.1, "sanitize": 0.4, "total": 6.0},
    }
    defaults.update(overrides)
    return PipelineResult(**defaults)


@pytest.fixture
def store(tmp_path: Path) -> LogStore:
    return LogStore(tmp_path / "log.db", RawQueryMode.PLAIN)


def db_bytes(store: LogStore) -> bytes:
    return store.path.read_bytes()


# --------------------------------------------------------------------------
# Schema and migration
# --------------------------------------------------------------------------


def test_a_new_store_is_at_the_current_schema_version(store: LogStore) -> None:
    with sqlite3.connect(store.path) as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION


def test_migrating_twice_changes_nothing(store: LogStore) -> None:
    store.record(a_result(), session_id="s1")
    with sqlite3.connect(store.path) as connection:
        assert migrate(connection) == SCHEMA_VERSION
    assert store.count() == 1


def test_reopening_an_existing_file_keeps_its_rows(tmp_path: Path) -> None:
    path = tmp_path / "log.db"
    LogStore(path, RawQueryMode.PLAIN).record(a_result(), session_id="s1")
    assert LogStore(path, RawQueryMode.PLAIN).count() == 1


def test_there_is_no_mapping_column(store: LogStore) -> None:
    with sqlite3.connect(store.path) as connection:
        columns = {row[1] for row in connection.execute("PRAGMA table_info(interactions)")}
    assert not {column for column in columns if "mapping" in column}
    assert "display_response" not in columns


# --------------------------------------------------------------------------
# The mapping never reaches the file
# --------------------------------------------------------------------------


def test_the_mapping_is_not_written_to_the_database(tmp_path: Path) -> None:
    """The strong form: read the file back as bytes and look for the originals."""
    store = LogStore(tmp_path / "log.db", RawQueryMode.OMIT)
    store.record(
        a_result(llm_response="I have drafted a note to [EMAIL_1]."),
        session_id="s1",
    )
    assert EMAIL.encode() not in db_bytes(store)
    assert RAW.encode() not in db_bytes(store)


def test_the_rehydrated_response_is_not_written_either(tmp_path: Path) -> None:
    store = LogStore(tmp_path / "log.db", RawQueryMode.OMIT)
    store.record(a_result(), session_id="s1")
    assert f"note to {EMAIL}".encode() not in db_bytes(store)
    assert store.by_session("s1")[0].llm_response == "I have drafted a note to [EMAIL_1]."


def test_reformulations_are_reduced_to_label_and_strategy(store: LogStore) -> None:
    store.record(a_result(), session_id="s1")
    assert store.by_session("s1")[0].strategies == [{"entity_type": "EMAIL", "strategy": "redact"}]


# --------------------------------------------------------------------------
# The redaction modes, column by column
# --------------------------------------------------------------------------


def test_plain_keeps_everything(store: LogStore) -> None:
    store.record(a_result(), session_id="s1")
    row = store.by_session("s1")[0]
    assert row.raw_query == RAW
    assert row.raw_query_sha256 is not None
    assert row.raw_query_chars == len(RAW)
    assert row.spans[0].text == EMAIL


def test_hash_keeps_the_digest_and_drops_the_text(tmp_path: Path) -> None:
    store = LogStore(tmp_path / "log.db", RawQueryMode.HASH)
    store.record(a_result(), session_id="s1")
    row = store.by_session("s1")[0]
    assert row.raw_query is None
    assert row.raw_query_sha256 is not None
    assert row.raw_query_chars == len(RAW)


def test_the_digest_matches_between_two_identical_queries(tmp_path: Path) -> None:
    """The one analysis hashing is offered for: recognising a repeated query."""
    store = LogStore(tmp_path / "log.db", RawQueryMode.HASH)
    store.record(a_result(), session_id="s1")
    store.record(a_result(), session_id="s1")
    store.record(a_result(raw_query="something else entirely"), session_id="s1")
    digests = [row.raw_query_sha256 for row in store.by_session("s1")]
    assert digests[0] == digests[1] != digests[2]


def test_omit_keeps_no_trace_of_the_query(tmp_path: Path) -> None:
    store = LogStore(tmp_path / "log.db", RawQueryMode.OMIT)
    store.record(a_result(), session_id="s1")
    row = store.by_session("s1")[0]
    assert (row.raw_query, row.raw_query_sha256, row.raw_query_chars) == (None, None, None)


@pytest.mark.parametrize("mode", list(RawQueryMode))
def test_every_mode_keeps_the_sanitized_query_and_the_response(
    tmp_path: Path,
    mode: RawQueryMode,
) -> None:
    """Deliberate: they are what the store exists to evidence. See the module docstring."""
    store = LogStore(tmp_path / f"{mode.value}.db", mode)
    store.record(a_result(), session_id="s1")
    row = store.by_session("s1")[0]
    assert row.sanitized_query == SANITIZED
    assert row.llm_response is not None


@pytest.mark.parametrize("mode", list(RawQueryMode))
def test_every_mode_records_which_mode_it_was(tmp_path: Path, mode: RawQueryMode) -> None:
    store = LogStore(tmp_path / f"{mode.value}.db", mode)
    store.record(a_result(), session_id="s1")
    assert store.by_session("s1")[0].raw_query_mode is mode


def test_a_null_raw_query_is_distinguishable_from_an_empty_one(tmp_path: Path) -> None:
    """The reason the mode is on the row and not only in the configuration."""
    omitted = LogStore(tmp_path / "omit.db", RawQueryMode.OMIT)
    omitted.record(a_result(), session_id="s1")
    plain = LogStore(tmp_path / "plain.db", RawQueryMode.PLAIN)
    plain.record(a_result(raw_query=" "), session_id="s1")

    assert omitted.by_session("s1")[0].raw_query is None
    assert plain.by_session("s1")[0].raw_query == " "


# --------------------------------------------------------------------------
# Masking keeps a redacted row analysable
# --------------------------------------------------------------------------


@pytest.mark.parametrize("mode", [RawQueryMode.HASH, RawQueryMode.OMIT])
def test_span_text_is_masked_to_the_same_length(tmp_path: Path, mode: RawQueryMode) -> None:
    store = LogStore(tmp_path / f"{mode.value}.db", mode)
    store.record(a_result(), session_id="s1")
    span = store.by_session("s1")[0].spans[0]
    assert span.text == MASK_CHARACTER * len(EMAIL)
    assert (span.start, span.end) == (6, 6 + len(EMAIL))


@pytest.mark.parametrize("mode", [RawQueryMode.HASH, RawQueryMode.OMIT])
def test_a_masked_span_survives_as_a_valid_span(tmp_path: Path, mode: RawQueryMode) -> None:
    """The point of masking rather than dropping: detection stays analysable."""
    store = LogStore(tmp_path / f"{mode.value}.db", mode)
    store.record(a_result(), session_id="s1")
    span = store.by_session("s1")[0].spans[0]
    assert (span.entity_type, span.detector, span.confidence) == ("EMAIL", "pattern", 0.95)


# --------------------------------------------------------------------------
# Reading back
# --------------------------------------------------------------------------


def test_a_recorded_run_round_trips(store: LogStore) -> None:
    row_id = store.record(a_result(), session_id="s1")
    row = store.get(row_id)
    assert row is not None
    assert row.risk_score == 42.0
    assert row.risk_category is RiskCategory.MEDIUM
    assert row.privacy_on is True
    assert row.provider == "mock"
    assert row.timings_ms["total"] == 6.0
    assert row.latency_ms == 6.0


def test_latency_is_denormalised_from_the_timings(store: LogStore) -> None:
    store.record(a_result(timings_ms={"detect": 1.0, "total": 9.5}), session_id="s1")
    assert store.by_session("s1")[0].latency_ms == 9.5


def test_a_baseline_run_is_recorded_as_such(store: LogStore) -> None:
    store.record(
        a_result(privacy_on=False, sanitized_query=None, reformulations=[]),
        session_id="s1",
    )
    row = store.by_session("s1")[0]
    assert row.privacy_on is False
    assert row.sanitized_query is None
    assert row.spans and row.risk_score is not None


def test_an_unknown_row_id_is_none(store: LogStore) -> None:
    assert store.get(999) is None


def test_sessions_are_isolated(store: LogStore) -> None:
    store.record(a_result(), session_id="s1")
    store.record(a_result(), session_id="s2")
    store.record(a_result(), session_id="s2")
    assert [len(store.by_session(s)) for s in ("s1", "s2", "s3")] == [1, 2, 0]


def test_rows_come_back_oldest_first(store: LogStore) -> None:
    for text in ("first", "second", "third"):
        store.record(a_result(raw_query=text, spans=[], reformulations=[]), session_id="s1")
    assert [row.raw_query for row in store.by_session("s1")] == ["first", "second", "third"]


def test_a_limit_still_returns_the_oldest(store: LogStore) -> None:
    for text in ("first", "second", "third"):
        store.record(a_result(raw_query=text, spans=[], reformulations=[]), session_id="s1")
    assert [row.raw_query for row in store.by_session("s1", limit=2)] == ["first", "second"]


def test_an_unknown_session_reads_as_empty_rather_than_raising(store: LogStore) -> None:
    assert store.by_session("never-used") == []


def test_a_policy_is_recorded_and_none_means_the_default(store: LogStore) -> None:
    store.record(a_result(), session_id="s1", policy={"PERSON": ReformulationStrategy.REMOVE})
    store.record(a_result(), session_id="s2")
    assert store.by_session("s1")[0].policy == {"PERSON": ReformulationStrategy.REMOVE}
    assert store.by_session("s2")[0].policy is None


# --------------------------------------------------------------------------
# Provenance
# --------------------------------------------------------------------------


def test_every_row_carries_the_configuration_it_was_written_under(store: LogStore) -> None:
    store.record(a_result(), session_id="s1")
    run = store.by_session("s1")[0].run
    assert run["schema_version"] == SCHEMA_VERSION
    assert "seed" in run and "ppassist_version" in run
    assert "allow_raw_query_to_provider" in run


def test_the_configured_provider_is_kept_beside_the_one_that_answered(store: LogStore) -> None:
    """They can differ, and a row that hid the difference could not show it."""
    store.record(a_result(provider="mock"), session_id="s1")
    row = store.by_session("s1")[0]
    assert row.provider == "mock"
    assert row.run["configured_provider"] == run_metadata()["configured_provider"]


def test_run_metadata_is_json_serialisable() -> None:
    assert json.loads(json.dumps(run_metadata()))["schema_version"] == SCHEMA_VERSION


# --------------------------------------------------------------------------
# Erasure
# --------------------------------------------------------------------------


def test_deleting_a_session_removes_its_rows_and_leaves_the_others(store: LogStore) -> None:
    store.record(a_result(), session_id="s1")
    store.record(a_result(), session_id="s2")
    assert store.delete_session("s1") == 1
    assert store.by_session("s1") == []
    assert store.count("s2") == 1


def test_deleting_removes_the_bytes_from_the_file(store: LogStore) -> None:
    """A plain DELETE would leave the row in a free page and still pass a query test."""
    store.record(a_result(raw_query="a very distinctive phrase indeed"), session_id="s1")
    assert b"a very distinctive phrase indeed" in db_bytes(store)
    store.delete_session("s1")
    assert b"a very distinctive phrase indeed" not in db_bytes(store)


def test_deleting_an_unknown_session_is_a_no_op(store: LogStore) -> None:
    assert store.delete_session("never-used") == 0


def test_deleting_twice_is_idempotent(store: LogStore) -> None:
    store.record(a_result(), session_id="s1")
    assert (store.delete_session("s1"), store.delete_session("s1")) == (1, 0)


# --------------------------------------------------------------------------
# Export
# --------------------------------------------------------------------------


def test_export_returns_one_row_per_interaction(store: LogStore) -> None:
    store.record(a_result(), session_id="s1")
    store.record(a_result(), session_id="s2")
    frame = store.to_dataframe()
    assert len(frame) == 2
    assert set(frame["session_id"]) == {"s1", "s2"}


def test_export_can_be_restricted_to_one_session(store: LogStore) -> None:
    store.record(a_result(), session_id="s1")
    store.record(a_result(), session_id="s2")
    assert list(store.to_dataframe("s2")["session_id"]) == ["s2"]


def test_an_empty_export_still_has_the_columns(store: LogStore) -> None:
    """So downstream code selecting a column fails the same way on both."""
    frame = store.to_dataframe()
    assert frame.empty
    assert list(frame.columns) == list(InteractionRecord.model_fields)


def test_the_export_carries_the_numbers_an_analysis_needs(store: LogStore) -> None:
    store.record(a_result(), session_id="s1")
    frame = store.to_dataframe()
    assert frame["risk_score"].iloc[0] == 42.0
    assert frame["latency_ms"].iloc[0] == 6.0
    assert frame["residual_leak_count"].iloc[0] == 0
