"""Request and response bodies for the HTTP API.

Every response model is written out field by field rather than derived from the
core type it reports on. That is the point of the module: it makes the wire
format an explicit, reviewable list instead of whatever
:class:`ppassist.types.PipelineResult` happens to contain today.

The field that must never appear
--------------------------------
:attr:`ppassist.types.PipelineResult.mapping`. It is the lookup that turns a
sanitized query back into a sensitive one, and the project's headline invariant
is that it stays on the machine that made it. If :class:`QueryResponse` were a
subclass of ``PipelineResult``, or built by ``model_dump()``, that invariant
would hold only until somebody added a field upstream -- and it would then break
silently, in the direction of disclosure, in a release nobody thought was about
privacy. Instead the mapping is reported as
:attr:`QueryResponse.mapping_size`, a count, and
:attr:`QueryResponse.mapping_token`, a receipt. Neither can be turned back into
a value.

What *is* returned, and why that is consistent
----------------------------------------------
:attr:`QueryResponse.display_response` carries re-hydrated text, and
:class:`Span` carries the flagged substrings. Both hold real values, and both
are correct to return: this API's client is the user's own browser, showing the
user their own data, and an interface that could not highlight what it detected
or show the answer to the question actually asked would not be a privacy tool
but a broken one. The invariant is about the *mapping* -- the reusable key --
crossing a boundary, not about the user reading their own sentence.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from ppassist.config import LLMProvider, RawQueryMode, StudyRawQueryMode
from ppassist.logging_store import (
    AcceptedSuggestion,
    InteractionRecord,
    StudyCondition,
    StudyEventType,
)
from ppassist.types import (
    PipelineResult,
    Reformulation,
    ReformulationStrategy,
    RiskScore,
    Span,
)

__all__ = [
    "MAX_QUERY_CHARS",
    "PARTICIPANT_ID_PATTERN",
    "SESSION_ID_PATTERN",
    "AcceptedSuggestion",
    "AnalyzeRequest",
    "AnalyzeResponse",
    "DeleteParticipantResponse",
    "DeleteSessionResponse",
    "HealthResponse",
    "QueryRequest",
    "QueryResponse",
    "ReformulateRequest",
    "ReformulateResponse",
    "SessionResponse",
    "SetupProviderRequest",
    "SetupStatusResponse",
    "StudyConsentRequest",
    "StudyEventRequest",
    "StudyEventResponse",
    "Suggestion",
]

MAX_QUERY_CHARS = 20_000
"""Longest query accepted, in characters.

A safety rail rather than a preference, which is why it is a constant and not a
setting. Detection is linear in the text but with a large constant -- spaCy plus
several regex passes -- so an unbounded body is a cheap way to occupy the server
for a long time, and no honest interactive query is this long.
"""

SESSION_ID_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"
"""Shape of a client-chosen session identifier.

Constrained because the identifier is used as a dictionary key in a bounded
in-memory store and as a SQL parameter. The parameter is bound, not
interpolated, so this is not what stops injection; it is what stops a client
filling memory with megabyte-long keys, and what keeps an identifier printable
in a log line.
"""

PARTICIPANT_ID_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"
"""Shape of the interface-minted study participant identifier.

Same constraints as a session id, and validated on the URL path of
``DELETE /participant/{id}`` for the same reasons. The interface mints these as
``p-<uuid>``; the pattern also admits a hand-chosen id so a researcher can script
the study without a browser.
"""


class HealthResponse(BaseModel):
    """Liveness, plus the configuration a reader needs to interpret a session.

    The privacy-relevant settings are here on purpose. Whether raw text may
    reach a provider, and how much of a query is written to disk, are the two
    facts that decide what a run of this server means -- and a demo or a user
    study should be able to read them off the running process rather than trust
    a ``.env`` file nobody re-checked.

    Attributes
    ----------
    status
        ``"ok"`` when the app is serving.
    version
        :data:`ppassist.__version__`.
    provider, model
        The configured backend. ``"mock"`` means no model is involved at all.
    allow_raw_query_to_provider
        Whether the two pre-sanitization components may obtain a client. See
        :func:`ppassist.llm.get_raw_text_client`.
    log_raw_queries
        Which redaction mode the logging store is writing under.
    schema_version
        Version of the database schema in use.
    sessions_held
        How many pseudonym mappings are currently in memory.
    """

    status: str = "ok"
    version: str
    provider: str | None = None
    model: str | None = None
    allow_raw_query_to_provider: bool
    log_raw_queries: RawQueryMode
    schema_version: int
    sessions_held: int


class AnalyzeRequest(BaseModel):
    """Text to inspect. Nothing is sent anywhere and nothing is logged."""

    text: str = Field(min_length=1, max_length=MAX_QUERY_CHARS)


class AnalyzeResponse(BaseModel):
    """Detected spans and the risk they add up to.

    Attributes
    ----------
    spans
        In document order, non-overlapping, with offsets into the text exactly
        as it was submitted -- which is what lets an interface highlight them
        without re-deriving anything.
    risk
        Score, category and the per-span breakdown behind it.
    timings_ms
        Milliseconds for ``detect`` and ``score``. Exposed because this endpoint
        is called as the user types and an interface may want to back off.
    """

    spans: list[Span]
    risk: RiskScore
    timings_ms: dict[str, float] = Field(default_factory=dict)


class Suggestion(BaseModel):
    """One proposed rewrite, for the review step in the interface.

    Built from a :class:`~ppassist.types.Reformulation` by
    :meth:`from_reformulation`, which drops that type's ``mapping`` field. The
    conversion exists for exactly that reason: a reformulation carries the
    original it replaced keyed by the placeholder that replaced it, which is the
    mapping in miniature.

    Attributes
    ----------
    entity_type, start, end
        Which span this applies to, offset into the submitted text.
    original
        The flagged substring. Already on the user's screen; see the module
        docstring on why that is different from returning the mapping.
    strategy
        What was applied.
    replacement
        The literal text substituted in. Empty for a removal.
    """

    model_config = ConfigDict(frozen=True)

    entity_type: str
    start: int
    end: int
    original: str
    strategy: ReformulationStrategy
    replacement: str

    @classmethod
    def from_reformulation(cls, reformulation: Reformulation) -> Suggestion:
        """Project a reformulation onto the fields that are safe to return."""
        span = reformulation.original_span
        return cls(
            entity_type=span.entity_type,
            start=span.start,
            end=span.end,
            original=span.text,
            strategy=reformulation.strategy,
            replacement=reformulation.replacement,
        )


class ReformulateRequest(BaseModel):
    """Text to sanitize, and how.

    Attributes
    ----------
    text
        The raw query.
    policy
        Label-to-strategy overrides. ``None`` uses
        :data:`ppassist.reformulation.strategies.DEFAULT_POLICY`. An unknown
        strategy name is rejected as a 422 by validation rather than falling
        back to something the caller did not ask for.
    session_id
        Conversation to sanitize within, so the same original keeps the same
        surrogate across turns. Omit for a one-off, which is sanitized in a
        session of its own and discarded.
    """

    text: str = Field(min_length=1, max_length=MAX_QUERY_CHARS)
    policy: dict[str, ReformulationStrategy] | None = None
    session_id: str | None = Field(default=None, pattern=SESSION_ID_PATTERN)


class ReformulateResponse(BaseModel):
    """The sanitized query, what was done to build it, and a receipt.

    Attributes
    ----------
    sanitized_query
        The only field here that would be safe to hand a provider.
    suggestions
        One per detected span, in document order.
    mapping_token
        Names the server-side mapping this sanitization contributed to;
        ``None`` when no session was given, because a one-off mapping is
        discarded as the request ends. No endpoint exchanges it for the
        mapping -- see :mod:`backend.sessions`.
    mapping_size
        How many originals the session can currently restore.
    residual_leak_count
        Detected values still present in ``sanitized_query``. Expected zero; a
        non-zero count means detection found a value in one place and missed a
        repeat of it elsewhere.
    risk
        Risk of the *original* text, so an interface can show what the rewrite
        was responding to.
    """

    sanitized_query: str
    suggestions: list[Suggestion]
    mapping_token: str | None = None
    mapping_size: int = 0
    residual_leak_count: int = 0
    risk: RiskScore


class QueryRequest(BaseModel):
    """A full trip through the pipeline.

    Attributes
    ----------
    text
        The raw query.
    privacy_on
        Sanitize before sending. ``False`` is the baseline control arm: the raw
        query goes to the provider while detection and scoring still run, so the
        logged row says what was disclosed.
    use_semantic
        Ask for the LLM detection layer, which reads the query *before*
        sanitization. Asking is necessary and not sufficient -- the layer also
        needs ``ALLOW_RAW_QUERY_TO_PROVIDER``, and
        :attr:`QueryResponse.semantic_used` reports what actually happened
        rather than what was requested.
    policy
        Label-to-strategy overrides.
    session_id
        Conversation to run within. Omit for a one-off.
    """

    text: str = Field(min_length=1, max_length=MAX_QUERY_CHARS)
    privacy_on: bool = True
    use_semantic: bool = False
    policy: dict[str, ReformulationStrategy] | None = None
    session_id: str | None = Field(default=None, pattern=SESSION_ID_PATTERN)


class QueryResponse(BaseModel):
    """What one trip produced, minus the mapping.

    Mirrors :class:`ppassist.types.PipelineResult` field by field, on purpose --
    see the module docstring.

    Attributes
    ----------
    session_id
        Echoed back, including the one generated for a request that omitted it,
        so a client can keep the conversation going.
    interaction_id
        Row id in the logging store, and the handle for finding this run again.
    privacy_on, semantic_used
        What was asked for, and what the semantic layer actually did.
    spans, risk
        The analysis of the raw query, populated in both modes.
    sanitized_query
        The text sent when privacy was on; ``None`` in baseline mode, where the
        raw query was sent instead.
    sent_query
        The string that actually reached a provider, derived from the two fields
        above so it cannot disagree with them. ``None`` when nothing was handed
        to one -- because the call was declined, or because no provider was
        configured. :attr:`ppassist.types.PipelineResult.sent_query` answers the
        related but different question of what *would* have gone; this field
        answers what went.
    suggestions
        What was done to each span.
    mapping_token, mapping_size
        A receipt and a count. Never the mapping.
    llm_response
        The provider's words, unmodified.
    display_response
        Those words with the user's own values restored. What the interface
        shows.
    residual_leaks
        Detected values that would still have crossed the boundary.
    blocked
        The call was declined because of them. A refusal, not a failure.
    error
        Why there is no response, when there is none.
    provider, model
        What answered. ``"mock"`` means nothing did.
    timings_ms
        Per-stage milliseconds; a stage that did not run is absent, not zero.
    """

    session_id: str
    interaction_id: int
    privacy_on: bool
    semantic_used: bool
    spans: list[Span]
    risk: RiskScore | None = None
    sanitized_query: str | None = None
    sent_query: str | None = None
    suggestions: list[Suggestion] = Field(default_factory=list)
    mapping_token: str | None = None
    mapping_size: int = 0
    llm_response: str | None = None
    display_response: str | None = None
    residual_leaks: list[Span] = Field(default_factory=list)
    blocked: bool = False
    error: str | None = None
    provider: str | None = None
    model: str | None = None
    timings_ms: dict[str, float] = Field(default_factory=dict)

    @classmethod
    def from_result(
        cls,
        result: PipelineResult,
        *,
        session_id: str,
        interaction_id: int,
        mapping_token: str | None = None,
        mapping_size: int = 0,
    ) -> QueryResponse:
        """Project a pipeline result onto the wire format.

        The only constructor the routes use. Written as an explicit field list
        so that adding a field to :class:`~ppassist.types.PipelineResult` cannot
        put it on the wire without somebody deciding to.

        ``provider`` is the test for whether anything was sent: the pipeline
        records it immediately before the call and returns earlier than that
        both when it declines to send and when no client could be built.
        """
        return cls(
            session_id=session_id,
            interaction_id=interaction_id,
            privacy_on=result.privacy_on,
            semantic_used=result.semantic_used,
            spans=list(result.spans),
            risk=result.risk,
            sanitized_query=result.sanitized_query,
            sent_query=result.sent_query if result.provider is not None else None,
            suggestions=[Suggestion.from_reformulation(r) for r in result.reformulations],
            mapping_token=mapping_token,
            mapping_size=mapping_size,
            llm_response=result.llm_response,
            display_response=result.display_response,
            residual_leaks=list(result.residual_leaks),
            blocked=result.blocked,
            error=result.error,
            provider=result.provider,
            model=result.model,
            timings_ms=dict(result.timings_ms),
        )


class SessionResponse(BaseModel):
    """One session's logged interactions.

    Attributes
    ----------
    session_id
        Echoed back.
    interactions
        Rows from the logging store, oldest first, already redacted to whatever
        ``LOG_RAW_QUERIES`` was set to when each was written -- which each row
        records for itself.
    count
        How many rows there are.
    mapping_held
        Whether a pseudonym mapping for this session is still in memory. A
        client can tell from this whether a response from an earlier turn could
        still be re-hydrated.
    """

    session_id: str
    interactions: list[InteractionRecord]
    count: int
    mapping_held: bool


class DeleteSessionResponse(BaseModel):
    """What a withdrawal removed.

    Attributes
    ----------
    session_id
        Echoed back.
    deleted_rows
        Rows erased from the database. ``0`` for an unknown session, which is
        not an error: see :meth:`ppassist.logging_store.store.LogStore.delete_session`.
    mapping_dropped
        Whether an in-memory mapping was discarded as well. Erasure has to cover
        both stores or it has not happened.
    """

    session_id: str
    deleted_rows: int
    mapping_dropped: bool


class StudyConsentRequest(BaseModel):
    """A participant's recorded consent to the usability study.

    The interface gates the whole application behind this: nothing is analysed,
    previewed or sent until it has been posted. It is an enrolment record and
    the denominator a completion rate is measured against.

    Attributes
    ----------
    participant_id
        The anonymous identifier the interface minted. Maps to no name.
    consent_version
        Which consent text was agreed to, so a change to the text can require
        re-consent rather than being applied retroactively.
    condition
        The arm the participant started in, if the interface assigns one at
        enrolment. Optional -- the arm that matters is the one recorded per task.
    """

    participant_id: str = Field(pattern=PARTICIPANT_ID_PATTERN)
    consent_version: str = Field(min_length=1, max_length=64)
    condition: StudyCondition | None = None


class StudyEventRequest(BaseModel):
    """One completed task's telemetry.

    Every field is a measurement the interface took locally; none of it is
    derived server-side, so the endpoint records what it is given and adds only a
    timestamp and provenance. The participant's query, if sent at all, is hashed
    or dropped per ``STUDY_RAW_QUERIES`` -- there is no path by which it is stored
    verbatim.

    Attributes
    ----------
    participant_id, session_id
        Who, and which conversation. Both anonymous.
    task_id
        Which task in the study protocol this attempt was.
    condition
        Protected or baseline.
    completed
        Whether a query was sent. ``True`` from the interface's send path.
    edit_count
        How many times the participant revised the query after seeing an
        analysis.
    suggestions_offered, suggestions_accepted
        Entity types offered a suggestion, and those left at the offered
        strategy.
    accepted
        The accepted suggestions, for a strategy-level analysis.
    risk_before_send
        The risk score shown at the moment of sending.
    time_on_task_ms
        Wall-clock time on the task, measured in the browser.
    consent_version
        Echoed so a row is interpretable without joining to the consent row.
    final_query
        The participant's query. Never stored verbatim; hashed under
        ``STUDY_RAW_QUERIES=hash`` and dropped under ``omit``. Optional.
    """

    participant_id: str = Field(pattern=PARTICIPANT_ID_PATTERN)
    session_id: str = Field(pattern=SESSION_ID_PATTERN)
    task_id: str = Field(min_length=1, max_length=64)
    condition: StudyCondition
    completed: bool = True
    edit_count: int = Field(default=0, ge=0)
    suggestions_offered: int = Field(default=0, ge=0)
    suggestions_accepted: int = Field(default=0, ge=0)
    accepted: list[AcceptedSuggestion] = Field(default_factory=list)
    risk_before_send: float | None = None
    time_on_task_ms: float | None = Field(default=None, ge=0.0)
    consent_version: str | None = Field(default=None, max_length=64)
    final_query: str | None = Field(default=None, max_length=MAX_QUERY_CHARS)


class StudyEventResponse(BaseModel):
    """A receipt for one recorded study event.

    Deliberately thin: the interface needs to know the row was written and under
    which redaction mode, not to read its own telemetry back. Echoing
    ``raw_query_mode`` lets the interface show the participant, honestly, whether
    their query text was hashed or dropped.

    Attributes
    ----------
    event_id
        Row id in the study log.
    participant_id
        Echoed back.
    event_type
        Consent or task.
    raw_query_mode
        The study redaction mode the row was written under.
    recorded
        Always ``True`` on a success; present so the body is not empty.
    """

    event_id: int
    participant_id: str
    event_type: StudyEventType
    raw_query_mode: StudyRawQueryMode
    recorded: bool = True


class DeleteParticipantResponse(BaseModel):
    """What a withdrawal removed.

    Attributes
    ----------
    participant_id
        Echoed back.
    deleted_rows
        Study rows erased. ``0`` for an unknown participant, which is not an
        error: withdrawal is idempotent, and the endpoint declines to act as an
        oracle for which identifiers exist.
    """

    participant_id: str
    deleted_rows: int


class SetupStatusResponse(BaseModel):
    """The state the in-app setup panel renders, in one snapshot.

    Everything an interface needs to decide what to offer -- start the server,
    download the model, or switch over -- without embedding that logic in the
    browser. It carries no secret: whether an OpenAI key exists is a boolean, and
    the key itself is never on the wire.

    Attributes
    ----------
    provider
        The configured LLM backend right now (``mock``, ``ollama`` or ``openai``).
    host_os
        The server's platform (``darwin``, ``linux`` or ``win32``), so the panel
        can show the correct Ollama install instructions for *this* machine.
    ollama_installed
        Whether the ``ollama`` command is on the server's ``PATH``.
    ollama_server_up
        Whether the local Ollama server is answering.
    ollama_model
        The configured model tag, named so a download button can label itself.
    ollama_model_present
        Whether that model is already pulled.
    openai_key_present
        Whether an OpenAI key is set. A boolean only; the panel uses it to show
        instructions, never to reveal the key.
    can_use_local
        Convenience flag: installed, server up and model pulled all at once.
    """

    provider: str
    host_os: str
    ollama_installed: bool
    ollama_server_up: bool
    ollama_model: str
    ollama_model_present: bool
    openai_key_present: bool
    can_use_local: bool


class SetupProviderRequest(BaseModel):
    """A request to switch the LLM provider from the interface.

    Attributes
    ----------
    provider
        The backend to use. Validated against :class:`ppassist.config.LLMProvider`,
        so an unknown value is a 422 rather than a silent misconfiguration.
        Selecting ``openai`` is refused unless a key is already in ``.env`` -- the
        interface never collects a credential (see :mod:`backend.setup_api`).
    """

    provider: LLMProvider
