"""Persistence for the usability study: anonymous, exportable, withdrawable.

The interaction store next door records what the *pipeline* did. This module
records what a *participant* did -- how long a task took, how many suggestions
they accepted, how much they edited, what the risk was when they sent, and under
which condition -- so a human-subjects evaluation has a defensible record. The
two share one SQLite file and one migration mechanism, and nothing else.

Anonymous by construction
-------------------------
A row is keyed by a ``participant_id`` that the interface mints as a random UUID
and that maps to no name, email or account anywhere in this project. There is no
column for a real identity because there is nowhere one is ever collected. The
only free text a study event carries -- the participant's own query -- is
governed by :class:`~ppassist.config.StudyRawQueryMode`, which has no ``plain``
member: under ``hash`` an unsalted SHA-256 is kept in ``final_query_sha256``,
and under the ``omit`` default the query is dropped before it reaches SQL. The
guarantee is therefore the same shape as the interaction store's missing
``mapping`` column: this table *cannot* hold a participant's query in clear
text, rather than being trusted not to.

That is data minimisation, not anonymisation, and the distinction is the same
one :mod:`ppassist.logging_store.store` draws about ``hash``: a SHA-256 of a
short query falls to a dictionary attack, and it is offered only so repeated
queries can be matched across a participant's tasks.

Withdrawable
------------
:meth:`StudyStore.delete_participant` hard-deletes every row for a participant
and vacuums the file, the same erasure the interaction store performs by
session -- and with the same honest caveat that the operating system, the
filesystem and an SSD's wear levelling may retain freed blocks the database no
longer references. Right-to-withdraw is a delete, not a flag.

One connection per operation
----------------------------
As in :mod:`ppassist.logging_store.store`, and for the same reason: the caller
is a threaded web server, so each operation opens and closes its own connection
rather than sharing one behind a lock.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

from pydantic import BaseModel, Field

from ppassist.config import StudyRawQueryMode, get_settings
from ppassist.logging_store.schema import migrate
from ppassist.logging_store.store import run_metadata

if TYPE_CHECKING:  # pragma: no cover - import cost is the reason it is deferred
    import pandas as pd

__all__ = [
    "AcceptedSuggestion",
    "StudyCondition",
    "StudyEvent",
    "StudyEventType",
    "StudyRecord",
    "StudyStore",
]

logger = logging.getLogger(__name__)


class StudyEventType(StrEnum):
    """What a study row records.

    :attr:`CONSENT` is enrolment: the participant read the consent screen and
    agreed. It is the denominator a completion rate is measured against, which
    is why it is a row of its own rather than a flag on the first task -- a
    participant who consents and then does nothing must still be counted, and
    must still be erasable on withdrawal.

    :attr:`TASK` is one attempt at one task, carrying the behavioural
    measurements.
    """

    CONSENT = "consent"
    TASK = "task"


class StudyCondition(StrEnum):
    """The arm a task ran under.

    :attr:`PROTECTED` is the tool doing its job -- detection, scoring and
    sanitisation before anything is sent. :attr:`BASELINE` is the control:
    the raw query goes to the provider while the analysis still runs, so the
    row says what *would* have been protected. This mirrors the
    ``privacy_on`` split the pipeline and the benchmarks already use.
    """

    PROTECTED = "protected"
    BASELINE = "baseline"


class AcceptedSuggestion(BaseModel):
    """One suggestion a participant kept at its offered strategy.

    Attributes
    ----------
    entity_type
        The label the suggestion applied to.
    strategy
        The strategy that was applied to it -- the tool's own suggestion, since
        an *accepted* suggestion is by definition one the participant did not
        override.
    """

    model_config = {"frozen": True}

    entity_type: str
    strategy: str


class StudyEvent(BaseModel):
    """One study event to persist.

    The write model. Carries an optional :attr:`final_query` that the store
    hashes or drops -- it is never written verbatim -- which is why the read
    model :class:`StudyRecord` exposes ``final_query_sha256`` instead. The split
    is the same one :class:`~ppassist.logging_store.store.InteractionRecord`
    makes for the mapping: the sensitive field exists on the way in and has no
    verbatim column on the way out.

    Attributes
    ----------
    participant_id
        Anonymous, interface-minted identifier. Maps to no real identity.
    session_id
        The conversation a task belonged to, or ``None`` for a consent event.
    event_type
        Consent or task.
    consent_version
        Which consent text the participant agreed to. Carried on task events too
        so a row is interpretable without joining back to the consent row.
    condition
        The arm, on a task event.
    task_id
        Which task, on a task event.
    completed
        Whether the task was completed (a query was sent). ``None`` on consent.
    edit_count
        How many times the participant revised the query after seeing an
        analysis. A behavioural measure, defined by the interface.
    suggestions_offered, suggestions_accepted
        How many entity types were offered a suggestion, and how many were left
        at the offered strategy rather than overridden.
    accepted
        The accepted suggestions, so a strategy-level acceptance analysis is
        possible and not only a rate.
    risk_before_send
        The risk score shown to the participant at the moment they sent.
    time_on_task_ms
        Wall-clock time on the task, measured in the browser.
    final_query
        The participant's query. **Never stored verbatim** -- hashed under
        ``STUDY_RAW_QUERIES=hash`` and dropped under ``omit``. Optional, and
        omitting it is the most private choice.
    """

    participant_id: str
    session_id: str | None = None
    event_type: StudyEventType = StudyEventType.TASK
    consent_version: str | None = None
    condition: StudyCondition | None = None
    task_id: str | None = None
    completed: bool | None = None
    edit_count: int = 0
    suggestions_offered: int = 0
    suggestions_accepted: int = 0
    accepted: list[AcceptedSuggestion] = Field(default_factory=list)
    risk_before_send: float | None = None
    time_on_task_ms: float | None = None
    final_query: str | None = None


class StudyRecord(BaseModel):
    """One study event, read back.

    Mirrors :class:`StudyEvent` without :attr:`StudyEvent.final_query`: what a
    row can return is at most the digest in :attr:`final_query_sha256`, plus the
    id, timestamp, redaction mode and provenance the store adds.

    Attributes
    ----------
    id
        SQLite row id.
    created_at
        UTC timestamp, ISO-8601.
    final_query_sha256
        SHA-256 of the query under ``hash`` mode, else ``None``. Never a
        plaintext query -- there is no column for one.
    raw_query_mode
        The study redaction mode this row was written under.
    run
        Configuration and version provenance at write time.
    """

    id: int
    participant_id: str
    session_id: str | None = None
    created_at: str
    event_type: StudyEventType
    consent_version: str | None = None
    condition: StudyCondition | None = None
    task_id: str | None = None
    completed: bool | None = None
    edit_count: int = 0
    suggestions_offered: int = 0
    suggestions_accepted: int = 0
    accepted: list[AcceptedSuggestion] = Field(default_factory=list)
    risk_before_send: float | None = None
    time_on_task_ms: float | None = None
    final_query_sha256: str | None = None
    raw_query_mode: StudyRawQueryMode
    run: dict[str, Any] = Field(default_factory=dict)


#: Flat column order for :meth:`StudyStore.export_csv` and
#: :meth:`StudyStore.to_dataframe`. ``run`` is deliberately excluded from the
#: CSV -- it is provenance, one JSON blob per row, and belongs in the database
#: rather than the analysis table. Everything an analysis needs is a scalar here,
#: except ``accepted`` which is left as a JSON string.
CSV_COLUMNS: tuple[str, ...] = (
    "id",
    "participant_id",
    "session_id",
    "created_at",
    "event_type",
    "consent_version",
    "condition",
    "task_id",
    "completed",
    "edit_count",
    "suggestions_offered",
    "suggestions_accepted",
    "accepted_json",
    "risk_before_send",
    "time_on_task_ms",
    "final_query_sha256",
    "raw_query_mode",
)

_INSERT_COLUMNS: tuple[str, ...] = (
    "participant_id",
    "session_id",
    "created_at",
    "event_type",
    "consent_version",
    "condition",
    "task_id",
    "completed",
    "edit_count",
    "suggestions_offered",
    "suggestions_accepted",
    "accepted_json",
    "risk_before_send",
    "time_on_task_ms",
    "final_query_sha256",
    "raw_query_mode",
    "run_json",
)

_INSERT = (
    f"INSERT INTO study_events ({', '.join(_INSERT_COLUMNS)}) "  # noqa: S608 - fixed literals
    f"VALUES ({', '.join('?' * len(_INSERT_COLUMNS))})"
)


class StudyStore:
    """SQLite persistence for usability-study events.

    Shares the interaction store's file and migration, so opening either brings
    the file to the current schema. Constructing one is cheap and creates the
    parent directory; it opens a connection only to migrate.

    Parameters
    ----------
    path
        Database file. Defaults to the configured ``DB_PATH`` -- the same file
        the interaction store uses. ``":memory:"`` will not work, for the reason
        given in :class:`~ppassist.logging_store.store.LogStore`.
    raw_query_mode
        Study redaction mode, defaulting to the configured ``STUDY_RAW_QUERIES``.
        There is no ``plain`` option; see
        :class:`~ppassist.config.StudyRawQueryMode`.

    Examples
    --------
    >>> import tempfile
    >>> from pathlib import Path
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     store = StudyStore(Path(folder) / "log.db", StudyRawQueryMode.OMIT)
    ...     _ = store.record(StudyEvent(
    ...         participant_id="p-1",
    ...         event_type=StudyEventType.CONSENT,
    ...         consent_version="v1",
    ...     ))
    ...     _ = store.record(StudyEvent(
    ...         participant_id="p-1",
    ...         session_id="s1",
    ...         condition=StudyCondition.PROTECTED,
    ...         task_id="freeform",
    ...         completed=True,
    ...         risk_before_send=42.0,
    ...         final_query="my secret query",
    ...     ))
    ...     rows = store.by_participant("p-1")
    ...     erased = store.delete_participant("p-1")
    >>> len(rows), rows[1].condition, rows[1].final_query_sha256, erased
    (2, <StudyCondition.PROTECTED: 'protected'>, None, 2)
    """

    def __init__(
        self,
        path: Path | str | None = None,
        raw_query_mode: StudyRawQueryMode | None = None,
    ) -> None:
        settings = get_settings()
        self.path = Path(settings.db_path if path is None else path)
        self.raw_query_mode = (
            settings.study_raw_queries if raw_query_mode is None else raw_query_mode
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            migrate(connection)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Open a connection for one operation and close it afterwards."""
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
        finally:
            connection.close()

    def record(self, event: StudyEvent) -> int:
        """Persist one study event and return its row id.

        The one place the redaction mode is applied: :attr:`StudyEvent.final_query`
        is hashed under ``hash`` and dropped under ``omit``, and no branch writes
        it verbatim, because the table has no column that could receive it.

        Parameters
        ----------
        event
            The event to store.

        Returns
        -------
        int
            The new row's id.
        """
        mode = self.raw_query_mode
        digest = (
            _sha256(event.final_query)
            if event.final_query is not None and mode is StudyRawQueryMode.HASH
            else None
        )
        values = (
            event.participant_id,
            event.session_id,
            datetime.now(UTC).isoformat(),
            event.event_type.value,
            event.consent_version,
            None if event.condition is None else event.condition.value,
            event.task_id,
            None if event.completed is None else int(event.completed),
            event.edit_count,
            event.suggestions_offered,
            event.suggestions_accepted,
            json.dumps([item.model_dump() for item in event.accepted]),
            event.risk_before_send,
            event.time_on_task_ms,
            digest,
            mode.value,
            json.dumps(run_metadata()),
        )
        with self._connect() as connection:
            cursor = connection.execute(_INSERT, values)
            connection.commit()
            return int(cursor.lastrowid or 0)

    def by_participant(self, participant_id: str) -> list[StudyRecord]:
        """Return one participant's rows, oldest first.

        An unknown participant returns an empty list rather than raising -- the
        same choice, for the same reason, as
        :meth:`~ppassist.logging_store.store.LogStore.by_session`: a read must
        not become an oracle for which identifiers exist.
        """
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM study_events WHERE participant_id = ? ORDER BY id",
                (participant_id,),
            ).fetchall()
        return [_to_record(row) for row in rows]

    def all(self) -> list[StudyRecord]:
        """Return every study row, oldest first, for export and analysis."""
        with self._connect() as connection:
            rows = connection.execute("SELECT * FROM study_events ORDER BY id").fetchall()
        return [_to_record(row) for row in rows]

    def count(self, participant_id: str | None = None) -> int:
        """Count rows in the study log, or for one participant."""
        with self._connect() as connection:
            if participant_id is None:
                row = connection.execute("SELECT COUNT(*) FROM study_events").fetchone()
            else:
                row = connection.execute(
                    "SELECT COUNT(*) FROM study_events WHERE participant_id = ?",
                    (participant_id,),
                ).fetchone()
        return int(row[0])

    def delete_participant(self, participant_id: str, *, vacuum: bool = True) -> int:
        """Erase one participant's rows and return how many were removed.

        The withdrawal path. Deleting an unknown participant is a no-op returning
        ``0``, so the endpoint above it can be idempotent. Vacuums by default so
        the bytes leave the file and not merely the index, with the same
        not-a-secure-wipe caveat as the interaction store.
        """
        with self._connect() as connection:
            cursor = connection.execute(
                "DELETE FROM study_events WHERE participant_id = ?", (participant_id,)
            )
            deleted = cursor.rowcount
            connection.commit()
            if deleted and vacuum:
                # VACUUM cannot run inside a transaction, hence the commit above.
                connection.execute("VACUUM")
        if deleted:
            logger.info("erased %d study row(s) for participant %r", deleted, participant_id)
        return int(deleted)

    def export_csv(self) -> str:
        """Return every study row as one flat CSV document.

        Deterministic in row order (by id) and column order
        (:data:`CSV_COLUMNS`). Written with the standard-library ``csv`` module
        rather than pandas so the export endpoint carries no dataframe import
        cost and quotes fields the same way on every platform.

        Returns
        -------
        str
            A CSV with a header row, ready to stream. Empty of data rows -- but
            still carrying the header -- when the study log is empty.
        """
        buffer = io.StringIO()
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow(CSV_COLUMNS)
        for record in self.all():
            writer.writerow(_csv_row(record))
        return buffer.getvalue()

    def to_dataframe(self) -> pd.DataFrame:
        """Export study rows as a pandas ``DataFrame`` for analysis.

        Columns are :data:`CSV_COLUMNS`; an empty store still returns the full
        column set, so ``scripts/analyze_study.py`` selects columns the same way
        on an empty and a populated log. pandas is imported lazily, as in the
        interaction store, because this module sits on the API's start-up path
        and nothing there needs a dataframe.
        """
        import pandas as pd

        rows = [_csv_row(record) for record in self.all()]
        if not rows:
            return pd.DataFrame(columns=list(CSV_COLUMNS))
        return pd.DataFrame(rows, columns=list(CSV_COLUMNS))


def _sha256(text: str) -> str:
    """Hex digest of ``text``. Unsalted on purpose -- see the module docstring."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _to_record(row: sqlite3.Row) -> StudyRecord:
    """Turn one database row into a typed record."""
    condition = row["condition"]
    completed = row["completed"]
    return StudyRecord(
        id=row["id"],
        participant_id=row["participant_id"],
        session_id=row["session_id"],
        created_at=row["created_at"],
        event_type=StudyEventType(row["event_type"]),
        consent_version=row["consent_version"],
        condition=None if condition is None else StudyCondition(condition),
        task_id=row["task_id"],
        completed=None if completed is None else bool(completed),
        edit_count=row["edit_count"],
        suggestions_offered=row["suggestions_offered"],
        suggestions_accepted=row["suggestions_accepted"],
        accepted=[AcceptedSuggestion(**item) for item in json.loads(row["accepted_json"])],
        risk_before_send=row["risk_before_send"],
        time_on_task_ms=row["time_on_task_ms"],
        final_query_sha256=row["final_query_sha256"],
        raw_query_mode=StudyRawQueryMode(row["raw_query_mode"]),
        run=json.loads(row["run_json"]),
    )


def _csv_row(record: StudyRecord) -> list[Any]:
    """Flatten one record into :data:`CSV_COLUMNS` order.

    ``accepted`` is serialised to a JSON string under the ``accepted_json``
    column; every other column is already a scalar. Enums are rendered as their
    string value and ``None`` as an empty cell.
    """
    accepted_json = json.dumps([item.model_dump() for item in record.accepted])
    return [
        record.id,
        record.participant_id,
        _blank(record.session_id),
        record.created_at,
        record.event_type.value,
        _blank(record.consent_version),
        "" if record.condition is None else record.condition.value,
        _blank(record.task_id),
        "" if record.completed is None else int(record.completed),
        record.edit_count,
        record.suggestions_offered,
        record.suggestions_accepted,
        accepted_json,
        _blank(record.risk_before_send),
        _blank(record.time_on_task_ms),
        _blank(record.final_query_sha256),
        record.raw_query_mode.value,
    ]


_T = TypeVar("_T")


def _blank(value: _T | None) -> _T | str:
    """Render ``None`` as an empty CSV cell, leaving other values untouched."""
    return "" if value is None else value
