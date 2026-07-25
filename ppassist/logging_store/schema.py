"""The SQLite schema, and the mechanism that moves an old file onto a new one.

Two tables share one file. ``interactions`` holds one row per trip through the
pipeline; ``study_events`` (added at version 2) holds one row per usability-study
event, keyed by an anonymous ``participant_id``. Everything about their shape is
decided here so that :mod:`ppassist.logging_store.store` and
:mod:`ppassist.logging_store.study` contain no SQL literal outside a statement
they are executing.

What the columns are *not*
--------------------------
There is no ``mapping`` column on ``interactions``, and there never may be. The
placeholder-to-original lookup is the one artifact in this project that turns a
sanitized query back into a sensitive one, its safe lifetime is a single
request, and a database is the opposite of that. The absence is structural
rather than a rule somebody has to remember: :func:`~ppassist.logging_store.store.LogStore.record`
receives a whole :class:`~ppassist.types.PipelineResult`, which *does* carry a
mapping, so the store drops it -- and because a
:class:`~ppassist.types.Reformulation` also carries one, the store never
serialises a reformulation either. What a phase-10 strategy-mix table actually
needs is the label and the strategy, which is all :data:`STRATEGIES_COLUMN`
holds.

``study_events`` has the same shape of structural guarantee in a different
place: it carries **no column that can hold a participant's query in clear
text**. The most that column set can retain is a SHA-256 in ``final_query_sha256``,
and only when ``STUDY_RAW_QUERIES=hash``; under the ``omit`` default nothing of
the query is kept at all. See :mod:`ppassist.logging_store.study`.

Versioning
----------
The version lives in SQLite's own ``PRAGMA user_version`` rather than in a
metadata table, so an empty database and a fresh one are indistinguishable and
there is no bootstrap ordering problem. :func:`migrate` applies every step above
the file's current version, in order, inside one transaction.

Version 2 is the first step the mechanism actually carries: a database written
by the phase-6 store holds ``interactions`` at version 1, and opening it after
this change adds ``study_events`` without touching a row already there. That is
exactly the case the mechanism existed for from the start -- the alternative was
discovering mid-study that adding the study table had orphaned the interaction
rows collected before it, and a study's early rows are the ones that cannot be
regenerated.
"""

from __future__ import annotations

import sqlite3

__all__ = [
    "CREATE_INTERACTIONS",
    "CREATE_STUDY_EVENTS",
    "SCHEMA_VERSION",
    "STRATEGIES_COLUMN",
    "migrate",
]

SCHEMA_VERSION = 2
"""Current schema version, written to ``PRAGMA user_version``."""

STRATEGIES_COLUMN = "strategies_json"
"""Column holding ``[{"entity_type": ..., "strategy": ...}, ...]`` in document order.

Named here because its existence is a privacy decision rather than a modelling
one. The obvious thing to store is the list of
:class:`~ppassist.types.Reformulation` objects; the obvious thing is wrong,
because each of those carries a ``mapping`` holding the real value it replaced.
This column is the subset a strategy-mix analysis needs and nothing else.
"""

_V1 = """
CREATE TABLE IF NOT EXISTS interactions (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id          TEXT    NOT NULL,
    created_at          TEXT    NOT NULL,

    -- What the user typed, subject to the redaction mode recorded beside it.
    raw_query           TEXT,
    raw_query_sha256    TEXT,
    raw_query_chars     INTEGER,
    raw_query_mode      TEXT    NOT NULL,

    -- What crossed the boundary, and what came back.
    privacy_on          INTEGER NOT NULL,
    sanitized_query     TEXT,
    llm_response        TEXT,

    -- The analysis. span_json text is masked under a redacting mode.
    spans_json          TEXT    NOT NULL,
    span_count          INTEGER NOT NULL,
    risk_score          REAL,
    risk_category       TEXT,

    -- What was asked for and what was done.
    policy_json         TEXT,
    strategies_json     TEXT    NOT NULL,
    semantic_used       INTEGER NOT NULL,

    -- How it ended.
    residual_leak_count INTEGER NOT NULL,
    blocked             INTEGER NOT NULL,
    error               TEXT,
    provider            TEXT,
    model               TEXT,

    -- Timing and provenance.
    latency_ms          REAL,
    timings_json        TEXT    NOT NULL,
    run_json            TEXT    NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_interactions_session
    ON interactions (session_id, id);

CREATE INDEX IF NOT EXISTS idx_interactions_created
    ON interactions (created_at);
"""

CREATE_INTERACTIONS = _V1
"""The version-1 DDL, exported so a test can assert what the store creates."""

_V2 = """
CREATE TABLE IF NOT EXISTS study_events (
    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    participant_id        TEXT    NOT NULL,

    -- NULL on a consent event: enrolment happens before any conversation. Set
    -- on a task event, so a study row can be joined back to an interaction.
    session_id            TEXT,
    created_at            TEXT    NOT NULL,

    -- 'consent' (enrolment, the denominator for a completion rate) or 'task'.
    event_type            TEXT    NOT NULL,
    consent_version       TEXT,
    condition             TEXT,               -- 'protected' | 'baseline' | NULL
    task_id               TEXT,

    completed             INTEGER,            -- 0/1, NULL on a consent event
    edit_count            INTEGER NOT NULL,
    suggestions_offered   INTEGER NOT NULL,
    suggestions_accepted  INTEGER NOT NULL,
    accepted_json         TEXT    NOT NULL,   -- [{"entity_type","strategy"}, ...]
    risk_before_send      REAL,
    time_on_task_ms       REAL,

    -- The participant's own query is never stored in clear text: there is no
    -- column for it. Under STUDY_RAW_QUERIES=hash a SHA-256 is kept here; under
    -- the omit default this stays NULL. The mode that produced the row is
    -- stamped beside it, exactly as raw_query_mode is on an interaction.
    final_query_sha256    TEXT,
    raw_query_mode        TEXT    NOT NULL,

    run_json              TEXT    NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_study_participant
    ON study_events (participant_id, id);

CREATE INDEX IF NOT EXISTS idx_study_created
    ON study_events (created_at);
"""

CREATE_STUDY_EVENTS = _V2
"""The version-2 DDL, exported so a test can assert what the study store creates."""

_MIGRATIONS: tuple[tuple[int, str], ...] = ((1, _V1), (2, _V2))
"""``(version, sql)`` in ascending order. Append; never edit a shipped entry."""


def migrate(connection: sqlite3.Connection) -> int:
    """Bring one database file up to :data:`SCHEMA_VERSION`.

    Idempotent: applying it to a current database does nothing and touches no
    row. Safe to call on every connection, which is what the store does, since
    it opens one per operation.

    Parameters
    ----------
    connection
        An open connection. Committed here on success.

    Returns
    -------
    int
        The version the file is at afterwards, which is
        :data:`SCHEMA_VERSION` unless a future step was skipped.

    Examples
    --------
    >>> import sqlite3
    >>> connection = sqlite3.connect(":memory:")
    >>> migrate(connection)
    2
    >>> migrate(connection)  # already current, nothing to do
    2
    """
    current: int = connection.execute("PRAGMA user_version").fetchone()[0]
    for version, statements in _MIGRATIONS:
        if version <= current:
            continue
        connection.executescript(statements)
        # PRAGMA takes no bound parameter. The value is an int literal from
        # _MIGRATIONS above, never from a caller, so the interpolation is safe.
        connection.execute(f"PRAGMA user_version = {int(version)}")
        current = version
    connection.commit()
    return current
