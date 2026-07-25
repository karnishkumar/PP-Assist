"""Server-side pseudonym sessions: the mappings, and how long they live.

A conversation only works if the same person keeps the same pseudonym across
turns. That state is
:class:`ppassist.reformulation.strategies.ReformulationSession`, it has to
outlive a single HTTP request, and it holds the real values -- so where it is
kept, how long it stays and what may be read out of it are privacy decisions
rather than caching ones.

Memory only, and briefly
------------------------
Nothing here is persisted. The mapping is what turns a sanitized query back
into a sensitive one; the logging store deliberately has no column for it (see
:mod:`ppassist.logging_store.schema`), and writing it here instead would be the
same disclosure through a different door. Sessions expire after an idle
:attr:`~backend.settings.ApiSettings.session_ttl_seconds`, the least recently
used is evicted past
:attr:`~backend.settings.ApiSettings.max_sessions`, and the whole store is
dropped when the process stops. An in-memory dictionary of real personal values
with no bound is a disclosure that grows with uptime.

The token is a receipt, not a key
---------------------------------
:attr:`SessionState.mapping_token` names the mapping the server holds for a
session. It is minted here, unguessable, and returned to the client so an
interface can show that a mapping exists and how large it is. There is no
endpoint that exchanges it for the mapping's contents, and adding one would be
the single change that breaks this project's headline invariant. The token
answers "is my data still held, and under what handle"; it is not a way to ask
for the data back.

One lock per session
--------------------
FastAPI runs synchronous handlers on a thread pool, so two turns of the same
conversation really can arrive at once. A
:class:`~ppassist.reformulation.strategies.ReformulationSession` mutated by both
could hand one placeholder to two different originals, and re-hydration would
then restore the wrong value into the user's answer -- a silent, wrong-direction
failure rather than an error. Each state carries a lock, and a handler holds it
for as long as it is using the session.
"""

from __future__ import annotations

import secrets
import threading
import time
from dataclasses import dataclass, field

from ppassist.reformulation import ReformulationSession

__all__ = ["SessionState", "SessionStore"]

TOKEN_BYTES = 16
"""Entropy per mapping token. 128 bits, urlsafe-base64 encoded."""


@dataclass
class SessionState:
    """One conversation's server-side state.

    Attributes
    ----------
    session_id
        The client-chosen identifier this is keyed by.
    reformulation
        The pseudonym session. Its ``mapping`` attribute holds real values and
        must not be serialised into a response body or a log row.
    mapping_token
        Server-minted receipt for that mapping. See the module docstring.
    created_at, last_used
        ``time.monotonic()`` stamps driving expiry. Monotonic rather than wall
        clock so a clock adjustment cannot extend a lifetime.
    use_seq
        Strictly increasing counter stamped on every touch, and the sole key
        eviction orders by. ``last_used`` cannot serve that purpose:
        ``time.monotonic()`` advances in ~15.6 ms steps on Windows, so several
        sessions touched inside one tick share a timestamp, and ``min()`` then
        evicts whichever the dictionary happened to yield first rather than the
        least recently used. That is not cosmetic -- a session holds the
        placeholder-to-original mapping, so evicting the wrong one silently
        breaks re-hydration for a conversation still in progress. A counter is
        exact at any clock resolution. ``last_used`` still drives the TTL, which
        is a genuinely time-based question.
    lock
        Held by a handler for as long as it is using
        :attr:`reformulation`.
    """

    session_id: str
    reformulation: ReformulationSession
    mapping_token: str
    created_at: float
    last_used: float
    use_seq: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def mapping_size(self) -> int:
        """How many originals are currently recoverable.

        The count is safe to return to a client; the mapping itself is not.
        """
        return len(self.reformulation.mapping)


class SessionStore:
    """In-memory pseudonym sessions, bounded in both size and time.

    Parameters
    ----------
    ttl_seconds
        Idle lifetime. A session untouched for longer is dropped on the next
        access to the store.
    max_sessions
        Cap on concurrent sessions; the least recently used is evicted first.
    seed
        Seed for each new session's surrogates. Defaults to the configured
        global ``SEED``, which is what makes a demo reproducible.

    Examples
    --------
    >>> store = SessionStore(ttl_seconds=60.0, max_sessions=2)
    >>> first = store.get_or_create("a")
    >>> store.get_or_create("a") is first
    True
    >>> first.mapping_size
    0
    >>> store.drop("a"), store.drop("a")
    (True, False)
    """

    def __init__(
        self,
        ttl_seconds: float = 1800.0,
        max_sessions: int = 200,
        *,
        seed: int | None = None,
    ) -> None:
        self.ttl_seconds = ttl_seconds
        self.max_sessions = max_sessions
        self.seed = seed
        self._states: dict[str, SessionState] = {}
        self._guard = threading.Lock()
        # Touch counter behind SessionState.use_seq. Only ever read and bumped
        # while _guard is held, so it needs no lock of its own.
        self._use_counter = 0

    def _next_use_seq(self) -> int:
        """Return the next touch stamp. The caller must hold :attr:`_guard`."""
        self._use_counter += 1
        return self._use_counter

    def __len__(self) -> int:
        """Count the sessions currently held, expired ones included."""
        return len(self._states)

    def get_or_create(self, session_id: str) -> SessionState:
        """Return the session's state, creating it if this is its first request.

        Expired sessions are pruned first, so a client reusing an identifier
        after the TTL gets a *new* session rather than a resurrected one --
        which is the intended behaviour: the old mapping is gone, and pretending
        otherwise would mean re-hydrating against values that no longer exist.
        """
        with self._guard:
            self._prune_locked()
            state = self._states.get(session_id)
            now = time.monotonic()
            if state is None:
                state = SessionState(
                    session_id=session_id,
                    reformulation=ReformulationSession(seed=self.seed),
                    mapping_token=secrets.token_urlsafe(TOKEN_BYTES),
                    created_at=now,
                    last_used=now,
                    use_seq=self._next_use_seq(),
                )
                self._states[session_id] = state
                self._evict_locked()
            else:
                state.last_used = now
                state.use_seq = self._next_use_seq()
            return state

    def peek(self, session_id: str) -> SessionState | None:
        """Return the state without creating or refreshing it.

        Used by read-only endpoints, which should not keep a mapping alive
        merely by being asked about it.
        """
        with self._guard:
            self._prune_locked()
            return self._states.get(session_id)

    def drop(self, session_id: str) -> bool:
        """Forget one session's mapping. ``True`` if there was one to forget."""
        with self._guard:
            return self._states.pop(session_id, None) is not None

    def clear(self) -> int:
        """Forget every mapping and return how many were held.

        Called on shutdown, so the mapping's lifetime ends with the process
        rather than with whatever cleans up after it.
        """
        with self._guard:
            held = len(self._states)
            self._states.clear()
            return held

    def prune(self) -> int:
        """Drop expired sessions and return how many went."""
        with self._guard:
            return self._prune_locked()

    def _prune_locked(self) -> int:
        """Drop expired sessions. The caller must hold :attr:`_guard`."""
        cutoff = time.monotonic() - self.ttl_seconds
        expired = [key for key, state in self._states.items() if state.last_used < cutoff]
        for key in expired:
            del self._states[key]
        return len(expired)

    def _evict_locked(self) -> None:
        """Enforce the size cap, least recently used first.

        The caller must hold :attr:`_guard`. Eviction is silent to the client:
        the next request simply starts a fresh session, exactly as an expiry
        does.
        """
        while len(self._states) > self.max_sessions:
            # Ordered by use_seq, not last_used: see SessionState.use_seq. A
            # timestamp ties whenever several sessions are touched inside one
            # clock tick (~15.6 ms on Windows), and min() would then evict by
            # dictionary order instead of recency.
            oldest = min(self._states.values(), key=lambda state: state.use_seq)
            del self._states[oldest.session_id]
