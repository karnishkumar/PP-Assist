"""Writing pipeline runs to SQLite, reading them back, and erasing them.

The store exists so the dissertation's quantitative results can be regenerated
from runs that actually happened rather than re-run from memory, and so a user
study has a record it can be held to. Both purposes pull in the same direction
on one question -- keep enough to be checkable -- and in opposite directions on
another: the most useful thing to keep is the raw query, and the raw query is
the sensitive thing.

Three redaction modes, and what each one costs
----------------------------------------------
``LOG_RAW_QUERIES`` picks one of :class:`~ppassist.config.RawQueryMode`, and the
choice is recorded on every row rather than only in the configuration, so a row
can never be read under the wrong assumption -- and a ``NULL`` raw query can
never be confused with a user who typed nothing.

===========  ============  ==============  ===========  =============  ============
mode         ``raw_query`` ``..._sha256``  span text    ``sanitized``  ``llm_...``
===========  ============  ==============  ===========  =============  ============
``plain``    stored        stored          stored       stored         stored
``hash``     absent        stored          masked       stored         stored
``omit``     absent        absent          masked       stored         stored
===========  ============  ==============  ===========  =============  ============

The right-hand two columns stay under every mode, and that is a deliberate line
rather than an oversight. The sanitized query is the text this system judged
safe enough to hand a third party, and the response is what the third party said
back; a store that could not keep either could not evidence its own central
claim, and keeping a copy of what was already disclosed is a far smaller step
than keeping what was not. It follows that **no mode makes a row anonymous**:
detection has known recall gaps (``docs/limitations.md`` §5), so a sanitized
query may still carry a value nobody flagged. These modes are data
*minimisation*, and the word to use about them in the write-up is
pseudonymisation at best.

Two smaller consequences worth stating rather than discovering. ``hash`` is not
anonymisation either -- an unsalted SHA-256 of a short query falls to a
dictionary attack, and it is offered because equality-matching repeated queries
is a real analysis need, not because it hides anything from a determined reader.
No salt is used because a salt stored in the same file is theatre and a salt in
configuration makes rows incomparable across configurations. And span *text* is
masked to a run of asterisks of the same length rather than dropped, so a
:class:`~ppassist.types.Span` read back is still a valid one; the length was
already implied by the offsets, so the mask discloses nothing the row did not
already carry.

Erasure
-------
:meth:`LogStore.delete_session` hard-deletes and, by default, vacuums the
file afterwards. The vacuum is not housekeeping: a plain ``DELETE`` leaves the row's bytes in
free pages inside the file, so a database that had merely deleted them would
not support the claim being made about it. For the same reason the store does
**not** enable WAL -- write-ahead logging would keep recently deleted rows in a
side file after the delete returned. Neither measure makes this a secure wipe:
the operating system, the filesystem and an SSD's wear levelling may each retain
blocks the database no longer references, and a study's paperwork should say so.

One connection per operation
----------------------------
:mod:`sqlite3` connections have thread affinity, and this store's main caller is
a web server that runs handlers on a thread pool. Rather than share a connection
behind a lock, every operation opens its own -- opening a SQLite file costs
microseconds against the milliseconds detection already spends, and it removes
an entire class of concurrency bug from the layer that is meant to be boring.
"""

from __future__ import annotations

import hashlib
import json
import logging
import platform
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field

from ppassist import __version__
from ppassist.config import RawQueryMode, get_settings
from ppassist.logging_store.schema import SCHEMA_VERSION, migrate
from ppassist.types import PipelineResult, ReformulationStrategy, RiskCategory, Span

if TYPE_CHECKING:  # pragma: no cover - import cost is the reason it is deferred
    import pandas as pd

__all__ = ["MASK_CHARACTER", "InteractionRecord", "LogStore"]

logger = logging.getLogger(__name__)

MASK_CHARACTER = "*"
"""Stands in for one character of redacted span text. See the module docstring."""

_COLUMNS = (
    "id",
    "session_id",
    "created_at",
    "raw_query",
    "raw_query_sha256",
    "raw_query_chars",
    "raw_query_mode",
    "privacy_on",
    "sanitized_query",
    "llm_response",
    "spans_json",
    "span_count",
    "risk_score",
    "risk_category",
    "policy_json",
    "strategies_json",
    "semantic_used",
    "residual_leak_count",
    "blocked",
    "error",
    "provider",
    "model",
    "latency_ms",
    "timings_json",
    "run_json",
)
"""Every column, in the order :meth:`LogStore.record` binds them."""

_INSERT = (
    f"INSERT INTO interactions ({', '.join(_COLUMNS[1:])}) "  # noqa: S608 - fixed literals
    f"VALUES ({', '.join('?' * (len(_COLUMNS) - 1))})"
)
"""Built from :data:`_COLUMNS` so the two cannot drift. ``id`` is assigned by SQLite."""


class InteractionRecord(BaseModel):
    """One logged trip through the pipeline, read back.

    A model rather than a row so a caller gets parsed JSON, real enums and a
    typed ``spans`` list. It mirrors :class:`~ppassist.types.PipelineResult`
    without the two fields that must not be persisted -- the mapping, and the
    re-hydrated ``display_response`` that the mapping produces.

    Attributes
    ----------
    id
        SQLite row id. Stable for the life of the file.
    session_id
        Conversation this belonged to, and the unit of erasure.
    created_at
        UTC timestamp, ISO-8601.
    raw_query
        What the user typed, or ``None`` under a redacting mode. ``None`` is
        never "the user typed nothing" -- read :attr:`raw_query_mode` first.
    raw_query_sha256, raw_query_chars
        Digest and length of the raw query, present per the mode table in the
        module docstring.
    raw_query_mode
        Which mode produced this row. Recorded per row because it may change
        between rows of one file.
    privacy_on
        Whether sanitization ran. ``False`` rows are the baseline control arm.
    sanitized_query
        The text sent when :attr:`privacy_on`; ``None`` in baseline mode, where
        the raw query was sent instead.
    llm_response
        The provider's own words, unmodified. This is the field an evaluation
        searches to ask whether the *model* repeated a real value back.
    spans
        Detected spans. Text is masked under a redacting mode; offsets, labels,
        detectors and confidences survive every mode, so detection can still be
        analysed on a redacted file.
    risk_score, risk_category
        The score assigned to the raw query, before sanitization.
    policy
        Label-to-strategy overrides the caller asked for, or ``None`` meaning
        the default policy was used. ``None`` is "the default", not "no policy".
    strategies
        ``(entity_type, strategy)`` per span in document order -- what a
        strategy-mix table needs, and all of a
        :class:`~ppassist.types.Reformulation` that is safe to keep.
    semantic_used
        Whether the LLM detection layer actually ran, meaning the raw query went
        to a provider before sanitization did anything.
    residual_leak_count
        Detected values still present in the outgoing text. Counted rather than
        listed, so the leak *rate* stays measurable under every redaction mode.
    blocked
        The call was declined because of those leaks. A refusal, not a failure.
    error, provider, model
        Why there is no response; and what answered when there is one.
        ``provider == "mock"`` means no model was involved at all.
    latency_ms
        Total wall clock for the run, denormalised out of :attr:`timings_ms` so
        it can be aggregated in SQL.
    timings_ms
        Per-stage milliseconds. A stage that did not run is absent, not zero.
    run
        Configuration and version provenance captured at write time.
    """

    id: int
    session_id: str
    created_at: str
    raw_query: str | None = None
    raw_query_sha256: str | None = None
    raw_query_chars: int | None = None
    raw_query_mode: RawQueryMode
    privacy_on: bool
    sanitized_query: str | None = None
    llm_response: str | None = None
    spans: list[Span] = Field(default_factory=list)
    risk_score: float | None = None
    risk_category: RiskCategory | None = None
    policy: dict[str, ReformulationStrategy] | None = None
    strategies: list[dict[str, str]] = Field(default_factory=list)
    semantic_used: bool = False
    residual_leak_count: int = 0
    blocked: bool = False
    error: str | None = None
    provider: str | None = None
    model: str | None = None
    latency_ms: float | None = None
    timings_ms: dict[str, float] = Field(default_factory=dict)
    run: dict[str, Any] = Field(default_factory=dict)


class LogStore:
    """SQLite persistence for pipeline runs.

    Parameters
    ----------
    path
        Database file. Defaults to the configured ``DB_PATH``. Parent
        directories are created. ``":memory:"`` will *not* work, because each
        operation opens its own connection and an in-memory database dies with
        the one that made it; tests should use a temporary file.
    raw_query_mode
        Redaction mode, defaulting to the configured ``LOG_RAW_QUERIES``. See
        the module docstring for what each mode keeps.

    Examples
    --------
    >>> import tempfile
    >>> from pathlib import Path
    >>> from ppassist.types import PipelineResult
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     store = LogStore(Path(folder) / "log.db", RawQueryMode.PLAIN)
    ...     row_id = store.record(PipelineResult(raw_query="hello"), session_id="s1")
    ...     rows = store.by_session("s1")
    ...     erased = store.delete_session("s1")
    >>> row_id, rows[0].raw_query, erased
    (1, 'hello', 1)

    Under a redacting mode the same call keeps the shape and drops the text:

    >>> with tempfile.TemporaryDirectory() as folder:
    ...     store = LogStore(Path(folder) / "log.db", RawQueryMode.OMIT)
    ...     _ = store.record(PipelineResult(raw_query="hello"), session_id="s1")
    ...     row = store.by_session("s1")[0]
    >>> row.raw_query, row.raw_query_sha256, row.raw_query_mode
    (None, None, <RawQueryMode.OMIT: 'omit'>)
    """

    def __init__(
        self,
        path: Path | str | None = None,
        raw_query_mode: RawQueryMode | None = None,
    ) -> None:
        settings = get_settings()
        self.path = Path(settings.db_path if path is None else path)
        self.raw_query_mode = settings.log_raw_queries if raw_query_mode is None else raw_query_mode
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            migrate(connection)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Open a connection for one operation and close it afterwards.

        Deliberately not shared: see the module docstring on thread affinity.
        The journal mode is left at SQLite's default rather than raised to WAL,
        because WAL would retain deleted rows in a side file and weaken
        :meth:`delete_session`.
        """
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
        finally:
            connection.close()

    def record(
        self,
        result: PipelineResult,
        *,
        session_id: str,
        policy: dict[str, ReformulationStrategy] | None = None,
    ) -> int:
        """Persist one run and return its row id.

        Parameters
        ----------
        result
            The run to store. Its ``mapping`` and ``display_response`` are
            **dropped here** -- the first because it is the artifact that undoes
            sanitization, the second because it is that mapping applied to the
            response and storing it would put the originals back by another
            route.
        session_id
            Conversation this belongs to, and the handle
            :meth:`delete_session` erases by.
        policy
            Strategy overrides the caller asked for, or ``None`` for the
            default policy.

        Returns
        -------
        int
            The new row's id.
        """
        mode = self.raw_query_mode
        raw = result.raw_query
        spans = [_span_row(span, mode) for span in result.spans]
        strategies = [
            {
                "entity_type": reformulation.original_span.entity_type,
                "strategy": reformulation.strategy.value,
            }
            for reformulation in result.reformulations
        ]

        values = (
            session_id,
            datetime.now(UTC).isoformat(),
            raw if mode is RawQueryMode.PLAIN else None,
            _sha256(raw) if mode in (RawQueryMode.PLAIN, RawQueryMode.HASH) else None,
            len(raw) if mode in (RawQueryMode.PLAIN, RawQueryMode.HASH) else None,
            mode.value,
            int(result.privacy_on),
            result.sanitized_query,
            result.llm_response,
            json.dumps(spans),
            len(result.spans),
            None if result.risk is None else result.risk.score,
            None if result.risk is None else result.risk.category.value,
            None if policy is None else json.dumps({k: v.value for k, v in policy.items()}),
            json.dumps(strategies),
            int(result.semantic_used),
            len(result.residual_leaks),
            int(result.blocked),
            result.error,
            result.provider,
            result.model,
            result.timings_ms.get("total"),
            json.dumps(result.timings_ms),
            json.dumps(run_metadata()),
        )

        with self._connect() as connection:
            cursor = connection.execute(_INSERT, values)
            connection.commit()
            return int(cursor.lastrowid or 0)

    def get(self, row_id: int) -> InteractionRecord | None:
        """Return one row by id, or ``None`` if it is not there."""
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM interactions WHERE id = ?", (row_id,)
            ).fetchone()
        return None if row is None else _to_record(row)

    def by_session(self, session_id: str, *, limit: int | None = None) -> list[InteractionRecord]:
        """Return one session's rows, oldest first.

        An unknown session returns an empty list rather than raising. That is
        not politeness: distinguishing "no such session" from "a session with
        nothing in it" would turn a read endpoint into an oracle for which
        session identifiers exist.

        Parameters
        ----------
        session_id
            The conversation to read.
        limit
            Return at most this many rows, still oldest first.
        """
        sql = "SELECT * FROM interactions WHERE session_id = ? ORDER BY id"
        parameters: tuple[Any, ...] = (session_id,)
        if limit is not None:
            sql += " LIMIT ?"
            parameters += (limit,)
        with self._connect() as connection:
            rows = connection.execute(sql, parameters).fetchall()
        return [_to_record(row) for row in rows]

    def count(self, session_id: str | None = None) -> int:
        """Count rows in the store, or in one session."""
        with self._connect() as connection:
            if session_id is None:
                row = connection.execute("SELECT COUNT(*) FROM interactions").fetchone()
            else:
                row = connection.execute(
                    "SELECT COUNT(*) FROM interactions WHERE session_id = ?", (session_id,)
                ).fetchone()
        return int(row[0])

    def delete_session(self, session_id: str, *, vacuum: bool = True) -> int:
        """Erase one session's rows and return how many were removed.

        The withdrawal path. Deleting an unknown session is a no-op returning
        ``0``, so the endpoint above it can be idempotent and can decline to act
        as an existence oracle.

        Parameters
        ----------
        session_id
            The conversation to erase.
        vacuum
            Rebuild the file afterwards, which is what actually removes the
            bytes rather than merely unlinking the rows from the index. On by
            default because the point of this method is a claim about the file.
            Turn it off only for a bulk delete that will vacuum once at the end.

        Returns
        -------
        int
            Rows deleted.

        Notes
        -----
        Not a secure wipe -- see the module docstring. The database no longer
        holds the data; the disk underneath it may.
        """
        with self._connect() as connection:
            cursor = connection.execute(
                "DELETE FROM interactions WHERE session_id = ?", (session_id,)
            )
            deleted = cursor.rowcount
            connection.commit()
            if deleted and vacuum:
                # VACUUM cannot run inside a transaction, hence the commit above.
                connection.execute("VACUUM")
        if deleted:
            logger.info("erased %d row(s) for session %r", deleted, session_id)
        return int(deleted)

    def to_dataframe(self, session_id: str | None = None) -> pd.DataFrame:
        """Export rows as a pandas ``DataFrame`` for analysis.

        Parameters
        ----------
        session_id
            Restrict to one session. ``None`` exports everything.

        Returns
        -------
        pandas.DataFrame
            One row per interaction, columns matching
            :class:`InteractionRecord`'s fields. An empty result still carries
            the full column set, so downstream code that selects a column does
            not fail differently on an empty store than on a full one.

        Notes
        -----
        pandas is imported inside this method. It costs a noticeable fraction of
        a second to import and this module sits on the API's start-up path,
        where nothing needs a dataframe.
        """
        import pandas as pd

        if session_id is None:
            with self._connect() as connection:
                rows = connection.execute("SELECT * FROM interactions ORDER BY id").fetchall()
            records = [_to_record(row) for row in rows]
        else:
            records = self.by_session(session_id)

        columns = list(InteractionRecord.model_fields)
        if not records:
            return pd.DataFrame(columns=columns)
        return pd.DataFrame([record.model_dump() for record in records], columns=columns)


def run_metadata() -> dict[str, Any]:
    """Snapshot the configuration and versions a row was written under.

    Stored per row rather than once per file because the API is long-lived and
    nothing stops the configuration changing between two requests to it. The
    provider recorded here is the one that was *configured*, which is not always
    the one that answered -- that is in the row's own ``provider`` column, and a
    disagreement between the two is worth being able to see.

    Returns
    -------
    dict[str, Any]
        JSON-serialisable provenance.
    """
    settings = get_settings()
    return {
        "ppassist_version": __version__,
        "schema_version": SCHEMA_VERSION,
        "python": platform.python_version(),
        "seed": settings.seed,
        "configured_provider": settings.llm_provider.value,
        "allow_raw_query_to_provider": settings.allow_raw_query_to_provider,
        "log_raw_queries": settings.log_raw_queries.value,
        "study_raw_queries": settings.study_raw_queries.value,
        "spacy_model": settings.spacy_model,
        "scoring_config_path": (
            None if settings.scoring_config_path is None else str(settings.scoring_config_path)
        ),
    }


def _sha256(text: str) -> str:
    """Hex digest of ``text``. Unsalted on purpose -- see the module docstring."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _span_row(span: Span, mode: RawQueryMode) -> dict[str, Any]:
    """Serialise one span, masking its text under a redacting mode."""
    row = span.model_dump()
    if mode is not RawQueryMode.PLAIN:
        row["text"] = MASK_CHARACTER * (span.end - span.start)
    return row


def _to_record(row: sqlite3.Row) -> InteractionRecord:
    """Turn one database row into a typed record."""
    policy_json = row["policy_json"]
    return InteractionRecord(
        id=row["id"],
        session_id=row["session_id"],
        created_at=row["created_at"],
        raw_query=row["raw_query"],
        raw_query_sha256=row["raw_query_sha256"],
        raw_query_chars=row["raw_query_chars"],
        raw_query_mode=RawQueryMode(row["raw_query_mode"]),
        privacy_on=bool(row["privacy_on"]),
        sanitized_query=row["sanitized_query"],
        llm_response=row["llm_response"],
        spans=[Span(**span) for span in json.loads(row["spans_json"])],
        risk_score=row["risk_score"],
        risk_category=None if row["risk_category"] is None else RiskCategory(row["risk_category"]),
        policy=None if policy_json is None else json.loads(policy_json),
        strategies=json.loads(row["strategies_json"]),
        semantic_used=bool(row["semantic_used"]),
        residual_leak_count=row["residual_leak_count"],
        blocked=bool(row["blocked"]),
        error=row["error"],
        provider=row["provider"],
        model=row["model"],
        latency_ms=row["latency_ms"],
        timings_ms=json.loads(row["timings_json"]),
        run=json.loads(row["run_json"]),
    )
