"""Persistence of pipeline runs for research evaluation.

Writes each :class:`ppassist.types.PipelineResult` to SQLite together with
timing and configuration metadata, so the dissertation's quantitative results
can be regenerated from runs that happened rather than re-run from memory.
Named ``logging_store`` rather than ``logging`` to avoid shadowing the standard
library module.

The public entry points
-----------------------
:class:`~ppassist.logging_store.store.LogStore`
    Open a database; :meth:`~ppassist.logging_store.store.LogStore.record`,
    :meth:`~ppassist.logging_store.store.LogStore.by_session`,
    :meth:`~ppassist.logging_store.store.LogStore.delete_session` and
    :meth:`~ppassist.logging_store.store.LogStore.to_dataframe` are the whole
    surface.
:class:`~ppassist.logging_store.store.InteractionRecord`
    One row, read back as a typed model.
:func:`~ppassist.logging_store.schema.migrate`
    Bring an existing file up to the current schema.

What it deliberately cannot store
---------------------------------
There is no mapping column and no ``display_response`` column. The
placeholder-to-original mapping is what turns a sanitized query back into a
sensitive one, and ``display_response`` is that mapping already applied to the
model's answer; persisting either would put the originals into a file whose
whole privacy story is that the user's own text can be left out of it. The
store is handed a whole :class:`~ppassist.types.PipelineResult` and drops both.

This package holds no analysis. Aggregating rows into figures is ``eval/``'s
job (for the pipeline) and ``scripts/analyze_study.py``'s (for the study), which
is why :meth:`~ppassist.logging_store.store.LogStore.to_dataframe` and
:meth:`~ppassist.logging_store.study.StudyStore.to_dataframe` hand the rows over
and stop there.

The usability study
-------------------
:class:`~ppassist.logging_store.study.StudyStore` shares this file and adds one
table, ``study_events``, holding anonymous, withdrawable per-participant
telemetry. It has a stricter redaction posture than the interaction store --
:class:`~ppassist.config.StudyRawQueryMode` has no ``plain`` -- because its
subjects are identifiable humans under consent.
"""

from __future__ import annotations

from ppassist.config import RawQueryMode, StudyRawQueryMode
from ppassist.logging_store.schema import SCHEMA_VERSION, migrate
from ppassist.logging_store.store import (
    MASK_CHARACTER,
    InteractionRecord,
    LogStore,
    run_metadata,
)
from ppassist.logging_store.study import (
    AcceptedSuggestion,
    StudyCondition,
    StudyEvent,
    StudyEventType,
    StudyRecord,
    StudyStore,
)

__all__ = [
    "MASK_CHARACTER",
    "SCHEMA_VERSION",
    "AcceptedSuggestion",
    "InteractionRecord",
    "LogStore",
    "RawQueryMode",
    "StudyCondition",
    "StudyEvent",
    "StudyEventType",
    "StudyRawQueryMode",
    "StudyRecord",
    "StudyStore",
    "migrate",
    "run_metadata",
]
