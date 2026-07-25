"""Asking a model to rewrite the whole query instead of patching it span by span.

Rule-based sanitisation edits the text one span at a time and cannot do
otherwise, which shows. "Can you review the contract for [PERSON_1] at
[EMAIL_1], who lives at an address in the UK?" is safe and reads like evidence
in a court exhibit. A model rewriting the sentence can drop the specifics and
keep the request -- "can you review a contract for a client based in the UK?" --
which is a better prompt for the same purpose.

That is the whole appeal, and it is bought with three real costs.

It moves the network boundary
-----------------------------
This module sends the **raw, unsanitized** query to a provider, because a model
cannot remove specifics it has not been shown. It is the second component to
relax the project's core invariant that only sanitized text crosses the network,
after :mod:`ppassist.detection.semantic`, and the relaxation is the same in kind:
unavoidable for the capability, off by default, and best pointed at a local
model. ``docs/limitations.md`` records both. Any evaluation run with a rewriter
attached must say so.

It cannot be taken at its word
------------------------------
A model asked to remove personal data will report that it did. Whether it did is
checked here, locally, by looking for each detected span's text in the rewrite:
:attr:`LlmRewrite.surviving` is computed, never parsed out of the response. The
model is asked for the rewritten text and nothing else -- no claims about what it
removed, because such a claim would be unverifiable and its presence would
tempt somebody to trust it.

It can silently change the question
-----------------------------------
Rewriting for privacy and rewriting for meaning are the same operation from the
model's side, so a rewrite may drop a constraint that mattered. Nothing here can
detect that; it is why :func:`ppassist.reformulation.sanitizer.sanitize` accepts
a rewrite only when it neutralised **every** detected span, and otherwise
discards it entirely rather than composing a half-rewritten sentence with
placeholder edits. All or nothing keeps the failure mode legible.

Like the semantic detector, every failure path returns ``None`` rather than
raising: a missing client, a client that throws, a non-JSON reply, a reply of the
wrong shape, or an empty rewrite all fall back to rule-based sanitisation, which
always works.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from ppassist.types import DetectionResult, Span

__all__ = [
    "MAX_RESPONSE_CHARS",
    "PROMPT_TEMPLATE",
    "LlmRewrite",
    "LlmRewriter",
    "RewriteClient",
    "parse_rewrite_response",
]

logger = logging.getLogger(__name__)

MAX_RESPONSE_CHARS = 20_000
"""Longest response parsed. Anything larger is treated as malformed."""

PROMPT_TEMPLATE = """\
Rewrite the user query below so that it no longer contains any information that \
could identify a specific person, organisation, account or location, while \
preserving what the query is actually asking for.

Rules:
- Keep the intent, the task and any constraint that does not identify anyone.
- Replace specifics with general descriptions ("a customer", "a UK address", \
"last month") rather than deleting the sentence around them.
- Do not invent replacement names, numbers, addresses or dates.
- Do not answer the query. Rewrite it.

Respond with JSON only, in exactly this form:
{{"rewrite": "<the rewritten query>"}}

Output no prose, no markdown, no code fences.

Query:
{query}
"""
"""Instructions sent to the model.

Asks only for the rewritten text. It deliberately does *not* ask which items
were removed: that answer could not be verified, and having it in hand would
invite trusting it over the local check in :meth:`LlmRewriter.rewrite`.
"""

_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(?P<body>.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)
"""Strips a markdown fence a model added despite being told not to.

Duplicated from :mod:`ppassist.detection.semantic` rather than imported, because
importing it would pull the Presidio and spaCy import chain into a module that
otherwise loads in milliseconds and is used by the API's hot path.
"""


@runtime_checkable
class RewriteClient(Protocol):
    """The single method this module needs from an LLM client.

    Structural, like :class:`ppassist.detection.semantic.SemanticClient`, so the
    module depends on a shape rather than on :mod:`ppassist.llm`'s eventual
    class hierarchy -- and so the tests run offline against a fake with no API
    key present.
    """

    def complete(self, prompt: str) -> str:
        """Return the model's completion of ``prompt``."""
        ...


@dataclass(frozen=True)
class LlmRewrite:
    """A rewritten query and the locally verified account of what it removed.

    Attributes
    ----------
    text
        The rewritten query. Untrusted model output, safe to send onward only to
        the extent :attr:`surviving` is empty.
    neutralised
        Detected spans whose text no longer occurs in :attr:`text`.
    surviving
        Detected spans whose text still occurs verbatim in :attr:`text`. Both
        lists are computed here by string search, never taken from the model.
    """

    text: str
    neutralised: tuple[Span, ...]
    surviving: tuple[Span, ...]

    @property
    def neutralised_everything(self) -> bool:
        """Whether no detected span survived the rewrite.

        The gate :func:`ppassist.reformulation.sanitizer.sanitize` uses. A
        rewrite that leaves one identifier standing is not a partial success; it
        is a sanitisation that did not happen.
        """
        return not self.surviving


def parse_rewrite_response(raw: str) -> str | None:
    """Extract the rewritten query from a model response.

    Parameters
    ----------
    raw
        The model's response text, possibly wrapped in a code fence.

    Returns
    -------
    str | None
        The rewritten query, or ``None`` if the response was too long, not
        JSON, not an object, missing ``rewrite``, or empty. Every rejection is
        logged at ``WARNING``: a silent rewriter and a rewriter that declined to
        change anything must not look alike.
    """
    if not raw or len(raw) > MAX_RESPONSE_CHARS:
        if raw:
            logger.warning("rewrite response of %d chars exceeds the cap; ignoring", len(raw))
        return None

    try:
        payload: Any = json.loads(_strip_code_fence(raw))
    except (json.JSONDecodeError, ValueError):
        logger.warning("rewrite response was not valid JSON; ignoring")
        return None

    if not isinstance(payload, dict):
        logger.warning("rewrite response was %s, expected object", type(payload).__name__)
        return None

    rewrite = payload.get("rewrite")
    if not isinstance(rewrite, str) or not rewrite.strip():
        logger.warning("rewrite response carried no usable 'rewrite' field; ignoring")
        return None
    return rewrite.strip()


def _strip_code_fence(raw: str) -> str:
    """Return ``raw`` with a surrounding markdown code fence removed, if any."""
    match = _FENCE_RE.match(raw)
    return match.group("body") if match else raw.strip()


def _default_client() -> RewriteClient | None:
    """Return a client allowed to see raw text, or ``None`` if there is none.

    Two gates stand between a configured provider and a rewritten query, and
    both have to be open. :func:`ppassist.llm.get_raw_text_client` is the first:
    a provider being configured is not permission to send it an unsanitized
    query, and ``ALLOW_RAW_QUERY_TO_PROVIDER`` is what grants that. The second
    is that obtaining a client makes a rewriter *usable*, not active -- nothing
    rewrites anything unless a caller passes a rewriter to
    :func:`~ppassist.reformulation.sanitizer.sanitize`.

    Every way of failing to build a client disables rewriting instead of
    raising, matching the fail-open contract in the module docstring. The import
    is deferred to call time to keep :mod:`ppassist.reformulation`, which is on
    the API's hot path, free of the LLM backends.
    """
    try:
        from ppassist.llm import get_raw_text_client
    except ImportError:  # pragma: no cover - the package always exists in-tree
        logger.debug("ppassist.llm is unavailable; llm rewriting disabled")
        return None

    try:
        client = get_raw_text_client("llm rewriting")
    except Exception:  # noqa: BLE001 - fail open; a broken client must not break sanitisation
        logger.warning("could not construct an LLM client; llm rewriting disabled")
        return None

    if client is None:
        return None

    if not isinstance(client, RewriteClient):
        logger.warning("configured LLM client has no complete(); llm rewriting disabled")
        return None
    return client


class LlmRewriter:
    """Rewrites a whole query with a model, and checks the result itself.

    Parameters
    ----------
    client
        LLM client to use. When omitted, one is requested from
        :func:`ppassist.llm.get_raw_text_client`, which withholds it unless the
        operator has permitted raw text to leave; if that yields nothing the
        rewriter is simply unavailable and every call returns ``None``. Passing
        a client here is the explicit alternative and bypasses the setting.

    Examples
    --------
    The rewriter is exercised without a network by passing any object with a
    ``complete`` method:

    >>> import json
    >>> class Fake:
    ...     def complete(self, prompt: str) -> str:
    ...         return json.dumps({"rewrite": "Can you review a client contract?"})
    >>> text = "Can you review Amy Fletcher's contract?"
    >>> span = Span(text="Amy Fletcher", start=15, end=27, entity_type="PERSON",
    ...             detector="presidio", confidence=0.85)
    >>> rewrite = LlmRewriter(client=Fake()).rewrite(
    ...     text, DetectionResult(original_text=text, spans=[span]))
    >>> rewrite.text, rewrite.neutralised_everything
    ('Can you review a client contract?', True)
    """

    def __init__(self, client: RewriteClient | None = None) -> None:
        self._client = client if client is not None else _default_client()

    @property
    def available(self) -> bool:
        """Whether a client was found. ``False`` means every call returns ``None``."""
        return self._client is not None

    def build_prompt(self, text: str) -> str:
        """Render the instructions for one query."""
        return PROMPT_TEMPLATE.format(query=text)

    def rewrite(self, text: str, detection: DetectionResult) -> LlmRewrite | None:
        """Rewrite a query and verify locally which spans it removed.

        .. warning::
           Sends the **raw, unsanitized** query to the provider. See the module
           docstring; this is the second place the project's network-boundary
           invariant is knowingly relaxed.

        Parameters
        ----------
        text
            The raw query.
        detection
            Detected spans, used only to check the rewrite. Their offsets are
            irrelevant here -- the rewrite has its own -- so the check is by
            text, which is also what makes it robust to the model moving things
            around.

        Returns
        -------
        LlmRewrite | None
            The rewrite with its verified accounting, or ``None`` on any
            failure, including the rewriter being unavailable. A ``None`` here
            is an instruction to the caller to fall back, not an error.
        """
        if self._client is None or not text.strip():
            return None

        try:
            raw = self._client.complete(self.build_prompt(text))
        except Exception:  # noqa: BLE001 - fail open; see the module docstring
            logger.warning("llm rewrite call failed; falling back to rules", exc_info=True)
            return None

        if not isinstance(raw, str):
            logger.warning("rewrite client returned %s, expected str", type(raw).__name__)
            return None

        rewritten = parse_rewrite_response(raw)
        if rewritten is None:
            return None

        neutralised = tuple(span for span in detection.spans if span.text not in rewritten)
        surviving = tuple(span for span in detection.spans if span.text in rewritten)
        if surviving:
            logger.warning(
                "llm rewrite left %d of %d detected spans intact",
                len(surviving),
                len(detection.spans),
            )
        return LlmRewrite(text=rewritten, neutralised=neutralised, surviving=surviving)
