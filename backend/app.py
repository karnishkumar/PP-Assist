"""The FastAPI application: a thin HTTP adapter over :mod:`ppassist`.

Every route here decides three things and nothing else -- which core function to
call, what shape to answer in, and what to write down. There is no detection,
scoring, policy or sanitization logic in this file, and there must not be: the
core is the part the dissertation measures, and a rule that exists only in the
web layer is a rule the benchmarks never see.

Four endpoints, and the differences between them are the design
---------------------------------------------------------------
``POST /analyze``
    Detect and score. **No provider call and no log row.** Both absences are
    load-bearing. It is meant to run as the user types, so calling a model from
    it would send the query keystroke by keystroke -- the exact thing the tool
    exists to prevent -- and logging it would build a character-by-character
    record of the raw query, which would be a worse disclosure than anything
    the pipeline does.
``POST /reformulate``
    Sanitize and return the suggestions for review. Still no provider call and
    still no log row: nothing has been sent, so there is no interaction to
    record, and a user who reviews a rewrite and then abandons it should leave
    no trace of having typed it.
``POST /query``
    The whole pipeline, and the only endpoint that talks to a provider or writes
    to the database.
``GET`` / ``DELETE /session/{id}``
    Read a session's logged interactions, or withdraw them. The delete covers
    both stores -- the database rows and the in-memory mapping -- because
    erasure that leaves one of the two is not erasure.

Study endpoints
---------------
Four more routes serve the usability study, and they are separate from the
pipeline on purpose -- study telemetry is a different concern from a query, with
a stricter redaction posture (see :mod:`ppassist.logging_store.study`).
``POST /study/consent`` records enrolment; ``POST /study/event`` records one
task's behavioural measurements; ``GET /export/study.csv`` returns the whole
anonymous log flat for analysis; ``DELETE /participant/{id}`` is the
right-to-withdraw erasure. None of them calls a provider. The export returns
every participant's rows, which is safe only because this server is loopback and
the study log is anonymous by construction -- the same local-first argument the
rest of this module rests on.

Local-first, and the CORS policy follows from it
------------------------------------------------
This process holds placeholder mappings in memory and a log of real queries on
disk. Bound to the loopback interface it is an extension of the user's own
machine, which is what makes the project's invariant -- the mapping never leaves
the machine that made it -- still true with a server in the picture. Deployed to
a host the user does not control, the same code moves the mapping to somebody
else's computer and the invariant becomes a claim about *that* operator instead.
``scripts/run_backend.sh`` binds ``127.0.0.1`` for this reason, and the allowed
origins are an explicit list rather than ``*``: a wildcard would let any page in
the user's browser post to this port and read their logged interactions back.
"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import AsyncIterator, Iterator, Sequence
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, Request, Response
from fastapi import Path as PathParam
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.datastructures import Headers
from starlette.types import ASGIApp, Receive, Scope, Send

from backend.ollama_admin import OllamaAdmin
from backend.schemas import (
    PARTICIPANT_ID_PATTERN,
    SESSION_ID_PATTERN,
    AnalyzeRequest,
    AnalyzeResponse,
    DeleteParticipantResponse,
    DeleteSessionResponse,
    HealthResponse,
    QueryRequest,
    QueryResponse,
    ReformulateRequest,
    ReformulateResponse,
    SessionResponse,
    StudyConsentRequest,
    StudyEventRequest,
    StudyEventResponse,
    Suggestion,
)
from backend.sessions import SessionState, SessionStore
from backend.settings import ApiSettings, get_api_settings
from backend.setup_api import register_setup_routes
from ppassist import __version__
from ppassist.config import get_settings
from ppassist.detection import Detector, default_detectors, detect
from ppassist.llm import LLMClient
from ppassist.logging_store import (
    SCHEMA_VERSION,
    LogStore,
    StudyEvent,
    StudyEventType,
    StudyStore,
)
from ppassist.pipeline import Pipeline
from ppassist.reformulation import Sanitizer, de_pseudonymize, residual_leaks
from ppassist.reformulation.strategies import DEFAULT_POLICY
from ppassist.scoring import score_detection
from ppassist.types import PipelineResult, ReformulationStrategy

__all__ = ["AppState", "app", "create_app", "state_of"]

logger = logging.getLogger(__name__)

SessionIdPath = Annotated[str, PathParam(pattern=SESSION_ID_PATTERN)]
"""A session identifier arriving in the URL, validated to the same shape as in a body."""

ParticipantIdPath = Annotated[str, PathParam(pattern=PARTICIPANT_ID_PATTERN)]
"""A study participant identifier in the URL, validated as in a body."""


@dataclass
class AppState:
    """Everything a request handler needs, assembled once.

    Held on ``app.state`` rather than in module globals so a test can build a
    second application with a temporary database and a canned client without
    disturbing the first.

    Attributes
    ----------
    settings
        HTTP-layer configuration. Core settings are read through
        :func:`ppassist.config.get_settings` where they are used.
    sessions
        In-memory pseudonym mappings, bounded in size and time.
    store
        The logging store. ``None`` until start-up, so importing this module
        creates no database file.
    study
        The usability-study store, sharing the logging store's file. ``None``
        until start-up, for the same reason.
    detectors
        The shared detector stack. Built once because spaCy and Presidio cost
        seconds to load and nothing about them is per-request.
    detectors_injected
        Whether a caller supplied :attr:`detectors`. A test's fixed stack is
        used verbatim; the default stack is rebuilt when a request asks for the
        semantic layer, which the default stack does not contain.
    client
        LLM backend, or ``None`` to let :class:`~ppassist.pipeline.Pipeline`
        resolve the configured one itself.
    seed
        Seed for surrogates. ``None`` uses the configured global ``SEED``.
    ollama_admin
        Manager backing the in-app setup routes. ``None`` lets each ``/setup``
        request build a real one reading current configuration; a test injects a
        fake so it can drive the setup logic with no Ollama server running.
    """

    settings: ApiSettings
    sessions: SessionStore
    store: LogStore | None = None
    study: StudyStore | None = None
    detectors: list[Detector] | None = None
    detectors_injected: bool = False
    client: LLMClient | None = None
    seed: int | None = None
    ollama_admin: OllamaAdmin | None = None

    def require_store(self) -> LogStore:
        """Return the store, or fail loudly if start-up did not run.

        Raises
        ------
        RuntimeError
            If the application's lifespan never executed. Better than a
            ``None`` dereference three frames deeper, and better than lazily
            creating a database from inside a request handler, where the path
            would depend on which request arrived first.
        """
        if self.store is None:  # pragma: no cover - only reachable without a lifespan
            msg = "the logging store is not open; the application lifespan did not run"
            raise RuntimeError(msg)
        return self.store

    def require_study(self) -> StudyStore:
        """Return the study store, or fail loudly if start-up did not run.

        Raises
        ------
        RuntimeError
            If the application's lifespan never executed. Same reasoning as
            :meth:`require_store`.
        """
        if self.study is None:  # pragma: no cover - only reachable without a lifespan
            msg = "the study store is not open; the application lifespan did not run"
            raise RuntimeError(msg)
        return self.study


def state_of(request: Request) -> AppState:
    """FastAPI dependency returning this application's :class:`AppState`."""
    state: AppState = request.app.state.ppassist
    return state


StateDep = Annotated[AppState, Depends(state_of)]

UNSAFE_METHODS: frozenset[str] = frozenset({"POST", "PUT", "PATCH", "DELETE"})
"""HTTP methods that change state, and so must not be forgeable from another origin."""


class CrossOriginGuard:
    """Refuse a state-changing request forged by another web origin.

    CORS decides what a browser may *read back*; it does not stop a *simple*
    cross-origin request from running its side effect before the response is
    hidden. A body-less ``fetch`` or an HTML form submission is a CORS "simple
    request" -- it triggers no preflight -- so a page the user has open elsewhere
    could POST to ``/setup/ollama/serve`` or ``/setup/ollama/pull``, which take no
    body, and start the local Ollama daemon or a multi-gigabyte model download on
    the user's machine without their knowledge. The body-carrying endpoints are
    already safe: a JSON body makes the request non-simple, so the browser
    preflights it and the CORS policy above refuses a forged origin before the
    handler runs. This closes the same hole for the body-less endpoints, and
    makes the guarantee explicit for *every* mutation rather than leaving it to
    the browser to enforce request by request.

    A request is allowed when it carries no ``Origin`` header -- a non-browser
    client, a ``curl`` call, the test suite -- because the header is present, and
    trustworthy, exactly on the browser cross-origin request this guards; when its
    ``Origin`` is on the CORS allow-list, i.e. the interface itself; or when it is
    same-origin, its ``Origin`` matching this server's own scheme and host, which
    keeps the loopback ``/docs`` console usable. Any other ``Origin`` -- a site
    that is neither this server nor an allowed one -- is the cross-site forgery
    this refuses with ``403``.

    Implemented as raw ASGI rather than
    :class:`starlette.middleware.base.BaseHTTPMiddleware` so it decides
    pass-through or refusal from the request alone and never wraps the response --
    which is what keeps the streaming ``/setup/ollama/pull`` download intact.

    Parameters
    ----------
    app
        The inner ASGI application.
    allowed_origins
        The CORS allow-list, so a request the CORS policy would accept is
        accepted here too.
    """

    def __init__(self, app: ASGIApp, *, allowed_origins: Sequence[str]) -> None:
        self.app = app
        self._allowed = frozenset(allowed_origins)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Refuse a forged-origin mutation; pass everything else through untouched."""
        if scope["type"] == "http" and scope["method"] in UNSAFE_METHODS:
            headers = Headers(scope=scope)
            origin = headers.get("origin")
            if origin is not None and not self._trusted(origin, scope, headers):
                response = JSONResponse(
                    status_code=403,
                    content={"detail": "cross-origin request refused"},
                )
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)

    def _trusted(self, origin: str, scope: Scope, headers: Headers) -> bool:
        """Return whether an ``Origin`` may make a state-changing request.

        Trusted origins are the CORS allow-list plus this server's own origin. A
        same-origin request is recognised by its ``Origin`` matching the request's
        scheme and ``Host`` header, which is what lets the loopback ``/docs``
        console keep working; a browser cannot forge ``Host`` from another page,
        so the comparison is sound in the threat model this guards.
        """
        if origin in self._allowed:
            return True
        host = headers.get("host")
        return host is not None and origin == f"{scope['scheme']}://{host}"


def create_app(
    *,
    store: LogStore | None = None,
    study: StudyStore | None = None,
    client: LLMClient | None = None,
    detectors: Sequence[Detector] | None = None,
    sessions: SessionStore | None = None,
    settings: ApiSettings | None = None,
    seed: int | None = None,
    db_path: Path | str | None = None,
    ollama_admin: OllamaAdmin | None = None,
) -> FastAPI:
    """Build the application.

    A factory rather than a module-level singleton so the test suite can run the
    real routes against a temporary database and a canned client. The module
    still exposes :data:`app` for ``uvicorn``.

    Parameters
    ----------
    store
        Logging store to use. ``None`` opens one at start-up, at ``db_path`` or
        the configured ``DB_PATH``.
    study
        Study store to use. ``None`` opens one at start-up sharing the logging
        store's file, so a test that injects a ``store`` on ``tmp_path`` keeps
        the study rows there too rather than in the configured database.
    client
        LLM backend. ``None`` lets the pipeline resolve the configured provider,
        including deciding there is none.
    detectors
        Detection layers to use instead of the standard stack.
    sessions
        Pre-built session store, for a test that wants to inspect it.
    settings
        HTTP-layer configuration. Defaults to :func:`~backend.settings.get_api_settings`.
    seed
        Seed for surrogates.
    db_path
        Database file, when ``store`` is not given.
    ollama_admin
        Manager for the in-app setup routes. ``None`` builds a real one per
        request; a test injects a fake to exercise ``/setup`` offline.

    Returns
    -------
    FastAPI
        A configured application. Nothing is opened or loaded until its
        lifespan runs.
    """
    resolved_settings = get_api_settings() if settings is None else settings
    app_state = AppState(
        settings=resolved_settings,
        sessions=(
            SessionStore(
                ttl_seconds=resolved_settings.session_ttl_seconds,
                max_sessions=resolved_settings.max_sessions,
                seed=seed,
            )
            if sessions is None
            else sessions
        ),
        store=store,
        study=study,
        detectors=None if detectors is None else list(detectors),
        detectors_injected=detectors is not None,
        client=client,
        seed=seed,
        ollama_admin=ollama_admin,
    )

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        """Open the stores, load the detectors, and drop every mapping on the way out."""
        if app_state.store is None:
            app_state.store = LogStore(db_path)
        if app_state.study is None:
            # Share the logging store's file rather than re-resolving DB_PATH, so
            # an injected store on tmp_path keeps the study rows beside it.
            app_state.study = StudyStore(app_state.store.path)
        if app_state.detectors is None:
            app_state.detectors = default_detectors()
            # spaCy and Presidio load on first use, which would otherwise land
            # on whichever user typed first. Pay it here instead.
            detect("warm up", detectors=app_state.detectors)
        yield
        held = app_state.sessions.clear()
        logger.info("shutdown: discarded %d in-memory pseudonym mapping(s)", held)

    application = FastAPI(
        title="PP-Assist",
        version=__version__,
        summary="A privacy-preserving interface between a user and an LLM.",
        description=(
            "Detects sensitive spans in a query, scores the privacy risk, "
            "sanitizes the text, and forwards only the sanitized version to a "
            "provider. The placeholder-to-original mapping stays on this "
            "machine and is never in a response body."
        ),
        lifespan=lifespan,
    )
    application.state.ppassist = app_state

    application.add_middleware(
        CORSMiddleware,
        allow_origins=list(resolved_settings.cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type"],
    )
    # Outermost, so a forged-origin mutation is refused before any handler runs.
    # CORS governs what a page may read; this governs what it may trigger. See
    # CrossOriginGuard for why the body-less /setup POSTs need it and the rest do
    # not (a JSON body already forces a preflight the CORS policy above blocks).
    application.add_middleware(
        CrossOriginGuard, allowed_origins=list(resolved_settings.cors_origins)
    )

    _register_routes(application)
    register_setup_routes(application, app_state)
    _register_error_handler(application)
    return application


def _register_error_handler(application: FastAPI) -> None:
    """Turn an unexpected exception into a 500 that says nothing about the query."""

    @application.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
        """Log the failure locally and return a body carrying none of the input.

        The stack trace goes to this machine's log, where the query already is.
        The *response* deliberately carries no detail at all: an error body is
        the one place a raw query can escape into a browser console, a bug
        report or an aggregator, having survived every stage that was supposed
        to stop it.
        """
        logger.exception("unhandled error serving %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=500,
            content={"detail": f"internal error ({type(exc).__name__}); see the server log"},
        )


def _effective_policy(
    requested: dict[str, ReformulationStrategy] | None,
) -> dict[str, ReformulationStrategy] | None:
    """Layer a caller's policy over the defaults instead of replacing them.

    The core's :func:`~ppassist.reformulation.strategies.strategy_for` treats the
    table it is handed as *the whole policy*: a label absent from it falls to
    :data:`~ppassist.reformulation.strategies.DEFAULT_UNKNOWN_STRATEGY`, which is
    ``REDACT``. That is right for the library, where passing a table is an
    explicit statement of the entire policy.

    It is wrong for this API, whose request models call the field *overrides*,
    and it failed in the direction that destroys utility rather than privacy: a
    client asking for one label to be generalised got every **other** label
    redacted, silently, with no error and a sanitized query that looked
    deliberate. The interface exposes exactly this -- a chip per entity type --
    so the first click on it turned a readable pseudonymised query into a row of
    placeholders.

    Layering here rather than in the core keeps the library's documented
    semantics intact, and keeps this a property of the HTTP contract, which is
    where the word "overrides" was promised. Nothing measured changes: the
    benchmarks call the core directly.

    Parameters
    ----------
    requested
        The caller's overrides, or ``None``.

    Returns
    -------
    dict or None
        ``None`` when nothing was requested, so the core applies its own
        default. Otherwise the default table with the overrides applied on top.
    """
    if requested is None:
        return None
    return {**DEFAULT_POLICY, **requested}


def _detectors_for(state: AppState, use_semantic: bool) -> list[Detector]:
    """Choose the detector stack for one request.

    An injected stack is used exactly as given, so a test gets what it asked
    for. The shared default stack has no semantic layer in it, so a request
    asking for one gets a stack rebuilt with it -- otherwise the API would
    accept ``use_semantic=true`` and quietly do nothing, which is the wrong way
    round for a flag whose whole meaning is that the raw query may leave.
    Construction is cheap; the Presidio engine underneath is cached process-wide.
    """
    if state.detectors_injected and state.detectors is not None:
        return list(state.detectors)
    if use_semantic:
        return default_detectors(use_semantic=True)
    return list(state.detectors or default_detectors())


def _register_routes(application: FastAPI) -> None:  # noqa: C901 - one function per route
    """Attach every route. Split out only to keep :func:`create_app` readable."""

    @application.get("/health", response_model=HealthResponse, tags=["meta"])
    def health(state: StateDep) -> HealthResponse:
        """Report liveness and the settings that decide what a session means.

        The provider named here is the *configured* one; no client is built to
        answer this, so the endpoint cannot fail because a provider is down.
        """
        settings = get_settings()
        model = {
            "openai": settings.openai_model,
            "ollama": settings.ollama_model,
        }.get(settings.llm_provider.value, "canned")
        return HealthResponse(
            version=__version__,
            provider=settings.llm_provider.value,
            model=model,
            allow_raw_query_to_provider=settings.allow_raw_query_to_provider,
            log_raw_queries=settings.log_raw_queries,
            schema_version=SCHEMA_VERSION,
            sessions_held=len(state.sessions),
        )

    @application.post("/analyze", response_model=AnalyzeResponse, tags=["analysis"])
    def analyze(payload: AnalyzeRequest, state: StateDep) -> AnalyzeResponse:
        """Detect and score, without calling a model and without logging a row.

        This is the endpoint an interface calls while the user is still typing.
        See the module docstring for why both omissions are deliberate.
        """
        started = time.perf_counter()
        detection = detect(payload.text, detectors=_detectors_for(state, use_semantic=False))
        detected_ms = (time.perf_counter() - started) * 1000.0

        scored = time.perf_counter()
        risk = score_detection(detection)
        return AnalyzeResponse(
            spans=list(detection.spans),
            risk=risk,
            timings_ms={
                "detect": detected_ms,
                "score": (time.perf_counter() - scored) * 1000.0,
            },
        )

    @application.post("/reformulate", response_model=ReformulateResponse, tags=["analysis"])
    def reformulate(payload: ReformulateRequest, state: StateDep) -> ReformulateResponse:
        """Sanitize a query and return the rewrites for review.

        Nothing is sent and nothing is logged: the user is still deciding. When
        a ``session_id`` is given the rewrite happens in that conversation's
        pseudonym session, so a name already replaced keeps the replacement it
        was given, and the session's mapping grows to cover this turn.
        """
        detection = detect(payload.text, detectors=_detectors_for(state, use_semantic=False))
        risk = score_detection(detection)
        policy = _effective_policy(payload.policy)

        session = (
            None if payload.session_id is None else state.sessions.get_or_create(payload.session_id)
        )
        with _hold(session):
            sanitizer = Sanitizer(
                policy=policy,
                seed=state.seed,
                session=None if session is None else session.reformulation,
            )
            result = sanitizer.sanitize(payload.text, detection)
            token = None if session is None else session.mapping_token
            size = len(result.mapping) if session is None else session.mapping_size

        return ReformulateResponse(
            sanitized_query=result.sanitized_query,
            suggestions=[Suggestion.from_reformulation(r) for r in result.reformulations],
            mapping_token=token,
            mapping_size=size,
            residual_leak_count=len(residual_leaks(result.sanitized_query, result.reformulations)),
            risk=risk,
        )

    @application.post("/query", response_model=QueryResponse, tags=["pipeline"])
    def query(payload: QueryRequest, state: StateDep) -> QueryResponse:
        """Run the whole pipeline, log the interaction, and return the answer.

        The only endpoint that reaches a provider or writes a row.
        """
        session_id = payload.session_id or f"anon-{uuid.uuid4().hex[:12]}"
        session = state.sessions.get_or_create(session_id)
        policy = _effective_policy(payload.policy)

        with _hold(session):
            pipeline = Pipeline(
                client=state.client,
                policy=policy,
                seed=state.seed,
                detectors=_detectors_for(state, payload.use_semantic),
                sanitizer=Sanitizer(policy=policy, seed=state.seed, session=session.reformulation),
            )
            result = pipeline.run(
                payload.text,
                privacy_on=payload.privacy_on,
                use_semantic=payload.use_semantic,
            )
            _rehydrate_across_turns(result, session)
            mapping_size = session.mapping_size

        # The *effective* policy is recorded, not the caller's overrides. A row
        # then says what actually ran without a reader needing to know what
        # DEFAULT_POLICY contained on the day it was written -- and the default
        # is free to change between runs, which is exactly when a row that only
        # stored the delta would become unreadable.
        interaction_id = state.require_store().record(result, session_id=session_id, policy=policy)
        return QueryResponse.from_result(
            result,
            session_id=session_id,
            interaction_id=interaction_id,
            mapping_token=session.mapping_token,
            mapping_size=mapping_size,
        )

    @application.get("/session/{session_id}", response_model=SessionResponse, tags=["sessions"])
    def read_session(session_id: SessionIdPath, state: StateDep) -> SessionResponse:
        """Return one session's logged interactions, oldest first.

        An unknown session answers ``200`` with an empty list rather than
        ``404``. Distinguishing "no such session" from "a session with nothing
        in it" would turn this into an oracle for which identifiers exist, and
        the identifiers are the handle on somebody's conversation.
        """
        interactions = state.require_store().by_session(session_id)
        return SessionResponse(
            session_id=session_id,
            interactions=interactions,
            count=len(interactions),
            mapping_held=state.sessions.peek(session_id) is not None,
        )

    @application.delete(
        "/session/{session_id}", response_model=DeleteSessionResponse, tags=["sessions"]
    )
    def erase_session(session_id: SessionIdPath, state: StateDep) -> DeleteSessionResponse:
        """Withdraw a session: erase its rows and discard its mapping.

        Both stores, or it has not happened -- the database holds the record and
        memory holds the key that would undo the sanitization in it. Idempotent,
        and an unknown session is a no-op reporting zero rather than a ``404``,
        for the same reason as the read.
        """
        dropped = state.sessions.drop(session_id)
        deleted = state.require_store().delete_session(session_id)
        return DeleteSessionResponse(
            session_id=session_id, deleted_rows=deleted, mapping_dropped=dropped
        )

    @application.post("/study/consent", response_model=StudyEventResponse, tags=["study"])
    def study_consent(payload: StudyConsentRequest, state: StateDep) -> StudyEventResponse:
        """Record a participant's consent to the study.

        Writes one enrolment row. It calls no provider and touches no pipeline;
        it exists so a participant who consents and then does nothing is still
        counted in a completion rate and is still erasable on withdrawal.
        """
        study = state.require_study()
        event = StudyEvent(
            participant_id=payload.participant_id,
            event_type=StudyEventType.CONSENT,
            consent_version=payload.consent_version,
            condition=payload.condition,
        )
        event_id = study.record(event)
        return StudyEventResponse(
            event_id=event_id,
            participant_id=payload.participant_id,
            event_type=StudyEventType.CONSENT,
            raw_query_mode=study.raw_query_mode,
        )

    @application.post("/study/event", response_model=StudyEventResponse, tags=["study"])
    def study_event(payload: StudyEventRequest, state: StateDep) -> StudyEventResponse:
        """Record one task's behavioural telemetry.

        The store applies the study redaction mode: any ``final_query`` is hashed
        or dropped, never written verbatim. Nothing here is recomputed
        server-side -- the interface measured it, and the endpoint records it.
        """
        study = state.require_study()
        event = StudyEvent(
            participant_id=payload.participant_id,
            session_id=payload.session_id,
            event_type=StudyEventType.TASK,
            consent_version=payload.consent_version,
            condition=payload.condition,
            task_id=payload.task_id,
            completed=payload.completed,
            edit_count=payload.edit_count,
            suggestions_offered=payload.suggestions_offered,
            suggestions_accepted=payload.suggestions_accepted,
            accepted=payload.accepted,
            risk_before_send=payload.risk_before_send,
            time_on_task_ms=payload.time_on_task_ms,
            final_query=payload.final_query,
        )
        event_id = study.record(event)
        return StudyEventResponse(
            event_id=event_id,
            participant_id=payload.participant_id,
            event_type=StudyEventType.TASK,
            raw_query_mode=study.raw_query_mode,
        )

    @application.get("/export/study.csv", tags=["study"])
    def export_study(state: StateDep) -> Response:
        """Return the whole anonymous study log as a flat CSV.

        A ``text/csv`` attachment rather than a JSON model: the point of the
        endpoint is a file a spreadsheet or ``scripts/analyze_study.py`` can
        open. It is every participant's rows at once, which is safe only because
        the log is anonymous by construction and this server is loopback.
        """
        csv_text = state.require_study().export_csv()
        return Response(
            content=csv_text,
            media_type="text/csv",
            headers={"Content-Disposition": 'attachment; filename="study_export.csv"'},
        )

    @application.delete(
        "/participant/{participant_id}",
        response_model=DeleteParticipantResponse,
        tags=["study"],
    )
    def erase_participant(
        participant_id: ParticipantIdPath, state: StateDep
    ) -> DeleteParticipantResponse:
        """Withdraw a participant: erase every study row keyed by their id.

        The right-to-withdraw path. Idempotent, and an unknown participant is a
        no-op reporting zero rather than a ``404`` -- for the same reason a
        session read or delete is, the identifier is the handle on somebody's
        data and the endpoint must not confirm which ones exist.
        """
        deleted = state.require_study().delete_participant(participant_id)
        return DeleteParticipantResponse(participant_id=participant_id, deleted_rows=deleted)


@contextmanager
def _hold(session: SessionState | None) -> Iterator[SessionState | None]:
    """Hold a session's lock for the duration of a block, or nothing at all.

    Takes ``None`` so the two call sites do not each need an ``if``. See
    :mod:`backend.sessions` on why the lock exists: two turns of one
    conversation arriving together could otherwise give one placeholder to two
    different originals, and re-hydration would then put the wrong value in
    front of the user.
    """
    if session is None:
        yield None
        return
    with session.lock:
        yield session


def _rehydrate_across_turns(result: PipelineResult, session: SessionState) -> None:
    """Restore values introduced in *earlier* turns, not just this one.

    :class:`~ppassist.pipeline.Pipeline` re-hydrates against the mapping the
    current call produced, which is right for a one-shot query and wrong for a
    conversation: a model answering "what is his email?" may quote back
    ``[EMAIL_1]``, a placeholder minted two turns ago and not re-detected in
    this turn's text. Re-running the substitution against the session's
    accumulated mapping is the reason server-side sessions exist at all.

    Mutates ``result`` in place, and only ever adds substitutions -- the
    session's mapping is a superset of the call's.
    """
    if result.llm_response is None:
        return
    result.display_response = de_pseudonymize(result.llm_response, session.reformulation.mapping)


app = create_app()
"""The application ``uvicorn`` serves. See ``scripts/run_backend.sh``."""
