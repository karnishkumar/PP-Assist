"""The contract every backend satisfies, and the failures it is allowed to report.

Two methods, because the pipeline needs exactly two things from a model: prose
(:meth:`BaseClient.complete`) and a structured answer
(:meth:`BaseClient.complete_json`). Everything provider-specific -- SDK objects,
HTTP payloads, error classes -- is confined to the subclasses, so the rest of the
project never imports a vendor package and the whole suite runs with no API key.

Failures are typed, and the type carries the decision
----------------------------------------------------
A caller should not have to read an error message to know what to do about it,
so :attr:`LLMError.retryable` is part of the class rather than something the
retry loop guesses from a string. A timeout is worth trying again; a missing API
key never is, and retrying it would turn a configuration mistake into three of
them.

Retries live here, not in the vendor SDK
----------------------------------------
The OpenAI SDK retries by default. That is switched off in
:mod:`ppassist.llm.openai_client` so this module's policy is the only one in
effect: otherwise the two compose, an "attempt" means different things on the
two backends, and any latency this project reports is the sum of a policy nobody
wrote down. The backoff is fixed and unjittered for the same reason -- a
reproducible artifact should not have an unseeded random number in its timing
path.

Determinism is bounded, and the bound is honest
-----------------------------------------------
``temperature`` defaults to 0 and the Ollama backend passes the configured
``SEED`` through, but neither makes a hosted model reproducible: providers
re-route, re-quantise and re-version behind a model name, and none of them
promise byte-identical output. So every stage of this pipeline *except* the model
call is deterministic, and results that involve a real provider must be reported
with the provider and model recorded and must not be described as regenerable.
:class:`~ppassist.llm.mock.MockClient` is the only fully deterministic backend.
"""

from __future__ import annotations

import json
import logging
import re
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any, ClassVar, Protocol, runtime_checkable

__all__ = [
    "BACKOFF_SECONDS",
    "MAX_JSON_CHARS",
    "MAX_REPAIR_ECHO_CHARS",
    "BaseClient",
    "LLMClient",
    "LLMConfigurationError",
    "LLMError",
    "LLMJSONError",
    "LLMResponseError",
    "LLMUnavailableError",
    "json_prompt",
    "repair_prompt",
    "strip_code_fence",
]

logger = logging.getLogger(__name__)

BACKOFF_SECONDS = 0.5
"""Base delay before the first retry, doubling thereafter. Fixed, not jittered.

Jitter exists to spread load across many clients; this is one desktop process,
and an unseeded random number in the timing path of a reproducible artifact buys
nothing for it.
"""

MAX_JSON_CHARS = 100_000
"""Longest response :meth:`BaseClient.complete_json` will try to parse.

A bound rather than a limit that anyone should reach: it stops a looping model
from turning a parse into a memory problem.
"""

MAX_REPAIR_ECHO_CHARS = 4_000
"""How much of an unparseable reply is quoted back in the repair prompt.

Enough for the model to see its own mistake, bounded so a runaway reply cannot
be paid for twice.
"""

_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(?P<body>.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)


class LLMError(Exception):
    """Base class for every failure a client reports.

    Callers catch this. Nothing below this module raises a vendor exception past
    its own boundary, which is what lets the pipeline handle "the provider is
    down" without importing the provider.

    Attributes
    ----------
    retryable
        Whether trying the same call again could plausibly succeed. Part of the
        class, so the retry loop reads a fact rather than pattern-matching a
        message.
    """

    retryable: ClassVar[bool] = False


class LLMConfigurationError(LLMError):
    """The client cannot be used as configured.

    A missing API key, an unknown provider, an uninstalled SDK, a model the
    server does not have. Never retried: repetition cannot supply a key.
    """


class LLMUnavailableError(LLMError):
    """The provider could not be reached, or asked to be tried again.

    Timeouts, refused connections, rate limits and server-side errors. The one
    retryable class.
    """

    retryable: ClassVar[bool] = True


class LLMResponseError(LLMError):
    """The provider answered, but with something unusable.

    An empty completion, a payload missing the field it is defined to carry.
    Not retried: the call succeeded, so the same call would succeed the same way.
    """


class LLMJSONError(LLMResponseError):
    """:meth:`BaseClient.complete_json` could not obtain a JSON object.

    Raised only after the single repair attempt has also failed, so by the time
    this surfaces the model has been shown its own mistake once and asked again.
    """


@runtime_checkable
class LLMClient(Protocol):
    """What the pipeline requires of a backend.

    Structural rather than nominal, matching
    :class:`ppassist.detection.semantic.SemanticClient` and
    :class:`ppassist.reformulation.llm_rewrite.RewriteClient`, both of which
    require only ``complete``. Any object with these three methods works,
    including a test fake, which is how every LLM-touching test in this project
    runs offline.
    """

    def complete(self, prompt: str, system: str | None = None) -> str:
        """Return the model's completion of ``prompt``."""
        ...

    def complete_json(self, prompt: str, schema_hint: str) -> dict[str, Any]:
        """Return a JSON object the model produced for ``prompt``."""
        ...

    def describe(self) -> dict[str, str]:
        """Return provider and model identifiers for run metadata."""
        ...


def strip_code_fence(raw: str) -> str:
    r"""Return ``raw`` with a surrounding markdown code fence removed, if any.

    Models add fences despite being told not to. Tolerating the wrapper is not
    the same as tolerating malformed JSON -- what is inside still has to parse.

    Examples
    --------
    >>> strip_code_fence('```json\n{"a": 1}\n```')
    '{"a": 1}'
    """
    match = _FENCE_RE.match(raw)
    return match.group("body") if match else raw.strip()


def json_prompt(prompt: str, schema_hint: str) -> str:
    """Wrap ``prompt`` with the instructions that ask for one JSON object.

    Parameters
    ----------
    prompt
        The caller's request.
    schema_hint
        A description of the wanted shape, most usefully a literal example such
        as ``{"answer": "<text>", "confidence": <0-1>}``. Free text rather than
        a JSON Schema: a small model follows an example far more reliably than a
        specification, and this project cannot assume a large one.

    Returns
    -------
    str
        The prompt to send.
    """
    return (
        f"{prompt}\n\n"
        "Respond with a single JSON object and nothing else. "
        "No prose, no explanation, no markdown code fences.\n"
        f"The object must have this shape:\n{schema_hint}\n"
    )


def repair_prompt(schema_hint: str, raw: str, error: str) -> str:
    """Build the one follow-up sent after an unparseable reply.

    The model's own reply is quoted back to it. That crosses the network
    boundary again but discloses nothing new: the text originated at the same
    provider on the previous turn.

    Parameters
    ----------
    schema_hint
        The shape originally asked for, repeated rather than referred to.
    raw
        The unparseable reply, truncated to :data:`MAX_REPAIR_ECHO_CHARS`.
    error
        Why it could not be used, stated plainly enough to act on.

    Returns
    -------
    str
        The repair prompt.
    """
    echo = raw[:MAX_REPAIR_ECHO_CHARS]
    return (
        f"Your previous reply could not be used: {error}\n\n"
        f"This is what you sent:\n{echo}\n\n"
        "Send the same information again as a single JSON object and nothing "
        "else. No prose, no markdown code fences.\n"
        f"The object must have this shape:\n{schema_hint}\n"
    )


def _parse_object(raw: str) -> tuple[dict[str, Any] | None, str]:
    """Parse ``raw`` into a JSON object, reporting why if it is not one.

    Returns
    -------
    tuple[dict[str, Any] | None, str]
        The object and an empty string, or ``None`` and a one-line reason.

    Notes
    -----
    A top-level array is rejected rather than wrapped. The method is declared to
    return a ``dict``, and inventing a key to hold the array would mean the
    caller receives a shape its own ``schema_hint`` never described.
    """
    if not raw.strip():
        return None, "the reply was empty"
    if len(raw) > MAX_JSON_CHARS:
        return None, f"the reply was {len(raw)} characters, over the {MAX_JSON_CHARS} limit"

    try:
        payload: Any = json.loads(strip_code_fence(raw))
    except (json.JSONDecodeError, ValueError) as exc:
        return None, f"it was not valid JSON ({exc})"

    if not isinstance(payload, dict):
        return None, f"the top level was a JSON {type(payload).__name__}, not an object"
    return payload, ""


class BaseClient(ABC):
    """Shared behaviour of every backend: retries, JSON discipline, metadata.

    A subclass implements one method, :meth:`_generate`, which performs a single
    provider call and translates that provider's failures into this module's
    exception types. Everything a caller sees -- the retry policy, the JSON
    contract, the repair attempt -- is implemented once here, so the two backends
    cannot drift into behaving differently and a result measured on one is
    comparable with a result measured on the other.

    Parameters
    ----------
    model
        Model identifier passed to the provider.
    timeout
        Per-request timeout in seconds.
    max_retries
        Retries *after* the first attempt, for
        :class:`LLMUnavailableError` only.
    temperature
        Sampling temperature. See the module docstring on what it does and does
        not buy.
    sleep
        Injection point for the backoff delay, so tests exercise the retry path
        without waiting through it.
    """

    provider: ClassVar[str]
    """Identifier recorded in run metadata and in :attr:`PipelineResult.provider`."""

    def __init__(
        self,
        model: str,
        *,
        timeout: float = 30.0,
        max_retries: int = 2,
        temperature: float = 0.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries
        self.temperature = temperature
        self._sleep = sleep

    @abstractmethod
    def _generate(self, prompt: str, system: str | None) -> str:
        """Perform one provider call.

        Implementations must raise only :class:`LLMError` subclasses; a vendor
        exception escaping here would make the provider visible to every caller
        of :meth:`complete`.
        """

    def describe(self) -> dict[str, str]:
        """Return the identifiers a run record needs.

        Returns
        -------
        dict[str, str]
            ``provider`` and ``model``. Recorded on every
            :class:`~ppassist.types.PipelineResult` so a reported number can
            always be traced to what produced it -- which matters most for the
            mock, whose output must never be mistaken for a model's.
        """
        return {"provider": self.provider, "model": self.model}

    def complete(self, prompt: str, system: str | None = None) -> str:
        """Send one prompt and return the model's text.

        Retries a :class:`LLMUnavailableError` up to :attr:`max_retries` times
        with doubling backoff. Every other :class:`LLMError` propagates at once.

        Parameters
        ----------
        prompt
            The user turn. **Callers on the pipeline's hot path must pass
            sanitized text**; the two components that knowingly pass raw text
            (:mod:`ppassist.detection.semantic` and
            :mod:`ppassist.reformulation.llm_rewrite`) say so in their own
            docstrings and are off by default. This module cannot tell the
            difference and does not try to -- a client that guessed at whether
            its input was sanitized would be enforcing an invariant it has no
            evidence about. The check belongs where the spans are known, which
            is :func:`ppassist.pipeline.run_pipeline`.
        system
            Optional system instruction.

        Returns
        -------
        str
            The completion text.

        Raises
        ------
        LLMError
            On any failure the retries did not resolve.
        """
        attempt = 0
        while True:
            try:
                return self._generate(prompt, system)
            except LLMError as exc:
                if not exc.retryable or attempt >= self.max_retries:
                    raise
                delay = BACKOFF_SECONDS * (2**attempt)
                attempt += 1
                logger.warning(
                    "%s call failed (%s); retry %d of %d in %.1fs",
                    self.provider,
                    exc,
                    attempt,
                    self.max_retries,
                    delay,
                )
                self._sleep(delay)

    def complete_json(self, prompt: str, schema_hint: str) -> dict[str, Any]:
        """Send one prompt and return the JSON object it asked for.

        Strict on the first reply, then **one** repair attempt showing the model
        its own output and the reason it was rejected. One, not a loop: each
        round trip costs money and latency, a model that has ignored an explicit
        example twice is not converging, and an unbounded repair loop over
        untrusted output is a way to spend a budget on nothing.

        Parameters
        ----------
        prompt
            The request, wrapped by :func:`json_prompt`.
        schema_hint
            The wanted shape, best given as a literal example.

        Returns
        -------
        dict[str, Any]
            The parsed object. Its *contents* are unvalidated -- shape-checking
            belongs to the caller that knows the schema, and every caller in
            this project does it. What is guaranteed is only that this is a JSON
            object.

        Raises
        ------
        LLMJSONError
            If the repair attempt also failed to produce an object.
        LLMError
            If the underlying call failed.

        Examples
        --------
        >>> from ppassist.llm.mock import MockClient
        >>> MockClient(responses=['{"answer": 4}']).complete_json("2+2?", '{"answer": <n>}')
        {'answer': 4}
        """
        raw = self.complete(json_prompt(prompt, schema_hint))
        parsed, reason = _parse_object(raw)
        if parsed is not None:
            return parsed

        logger.warning(
            "%s returned unusable JSON (%s); asking once for a repair", self.provider, reason
        )
        repaired = self.complete(repair_prompt(schema_hint, raw, reason))
        parsed, second_reason = _parse_object(repaired)
        if parsed is not None:
            return parsed

        msg = (
            f"{self.provider} did not return a JSON object after one repair "
            f"attempt: first {reason}, then {second_reason}"
        )
        raise LLMJSONError(msg)
