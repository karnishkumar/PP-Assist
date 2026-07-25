"""LLM-assisted detection of sensitive information that has no surface form.

Patterns and NER both work on the *shape* of a value. Neither can see that
"the school my daughter goes to" identifies a child, that "the diagnosis my
wife received last spring" is health data about a named-by-relation third party,
or that "our only employee based in Reykjavik" singles out one person in a way
no single token does. These are relational and inferential disclosures, and
recognising them needs a model that reads the sentence.

This layer asks an LLM for exactly that, and treats the answer as a suggestion
from an unreliable component rather than as a result.

Fail-open by design
-------------------
Every failure path -- no client configured, the client raising, a timeout,
non-JSON output, well-formed JSON of the wrong shape, a quoted span that does
not occur in the text -- returns **no spans** instead of raising. The reasoning
is that this layer is an enhancement over a working engine: if it breaks, the
user should still get pattern and NER detection, not an error page. The failure
is logged at ``WARNING`` so it does not pass unnoticed.

The cost of that choice is stated plainly: a silent semantic layer looks
identical to a semantic layer that found nothing. Any evaluation involving this
layer must therefore report how many queries it actually ran on, which is why
:meth:`SemanticDetector.find` reports availability separately from results.

Offsets are ours, not the model's
---------------------------------
The model is asked for the exact substring it is flagging, never for character
offsets -- LLMs count characters badly, and a wrong offset would mislabel or
crash the sanitizer. This module locates the quoted text itself and discards any
quote it cannot find, which also rejects hallucinated spans for free.

Where the quote occurs more than once, **every** occurrence becomes a span. That
is the opposite of the rule in :mod:`ppassist.data_gen.generator`, where
searching for a value would corrupt the ground truth. The difference is that
ground truth must identify *the one* labelled occurrence, whereas a detector
that flagged only the first mention of a name and let the second through would
be leaking data.

Trusting the LLM
----------------
Output from the model is untrusted input. It is parsed, shape-checked and
bounded (:data:`MAX_SPANS`, :data:`MAX_RESPONSE_CHARS`); no field of it is
executed, and no instruction inside it changes what this module does. Note also
that this layer, unlike the rest of the pipeline, sends the **raw** query to a
provider -- see :meth:`SemanticDetector.detect` for why that is a real privacy
trade-off and why the layer is off by default.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from ppassist.types import EntityLabel, Span

__all__ = [
    "MAX_RESPONSE_CHARS",
    "MAX_SPANS",
    "PROMPT_TEMPLATE",
    "SEMANTIC_LABELS",
    "SemanticClient",
    "SemanticFinding",
    "SemanticDetector",
    "parse_semantic_response",
]

logger = logging.getLogger(__name__)

DETECTOR_NAME = "semantic"
"""Value stamped onto :attr:`ppassist.types.Span.detector` by this layer."""

DEFAULT_CONFIDENCE = 0.55
"""Confidence stamped on every span from this layer.

Uniform and deliberately low. The model is not asked to self-report a
confidence, because a number an LLM invents about its own certainty is not
evidence. Placing the whole layer below the pattern and NER layers encodes what
is actually known: a semantic finding is a plausible reading that nothing has
verified, so it should never displace a checksum-validated span in
:mod:`ppassist.detection.merge`.
"""

MAX_SPANS = 32
"""Most spans accepted from one response, to bound a runaway or looping model."""

MAX_RESPONSE_CHARS = 20_000
"""Longest response parsed. Anything larger is treated as malformed."""

SEMANTIC_LABELS: frozenset[str] = frozenset(
    {
        EntityLabel.PERSON.value,
        EntityLabel.ADDRESS.value,
        EntityLabel.MEDICAL_CONDITION.value,
        EntityLabel.ORG.value,
        EntityLabel.DATE_OF_BIRTH.value,
        EntityLabel.FINANCIAL_AMOUNT.value,
        "RELATIONSHIP",
        "LOCATION_CONTEXT",
        "EMPLOYMENT",
        "OTHER_SENSITIVE",
    }
)
"""Labels this layer may return.

The canonical labels it can plausibly contribute, plus four that exist only
here because they name the kinds of disclosure the other layers structurally
cannot see: a family relation, a place that identifies someone by association,
an employment detail, and a catch-all. They stay outside
:class:`~ppassist.types.EntityLabel` because nothing in the gold corpus is
labelled with them, so promoting them to canonical would imply a ground truth
that does not exist.
"""

PROMPT_TEMPLATE = """\
You are a privacy analyst. Find information in the user query below that could \
identify a person or reveal something sensitive about them, but that a regular \
expression or a named-entity recogniser would MISS.

Look for implicit and relational disclosures, for example:
- references to people by relationship ("my daughter", "my wife's employer")
- places that identify someone by association ("the school my son attends")
- health, financial or legal facts stated without a formal entity name
- unique circumstances that single someone out even with no name present

Do NOT report things already obvious as entities: email addresses, phone \
numbers, card numbers, postcodes, national insurance numbers, or plain names.

Respond with JSON only, in exactly this form:
{{"spans": [{{"text": "<exact quote from the query>", "type": "<LABEL>", \
"reason": "<why this is sensitive, one short sentence>"}}]}}

Rules:
- "text" MUST be copied character for character from the query. Do not \
paraphrase, re-case or re-punctuate it.
- "type" MUST be one of: {labels}
- Return {{"spans": []}} if there is nothing of this kind.
- Output no prose, no markdown, no code fences.

Query:
{query}
"""
"""Instructions sent to the model.

Asks for a quote rather than offsets (the model cannot count characters
reliably), constrains the label set, and states the exclusions so the layer
complements the others instead of duplicating them.
"""

_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(?P<body>.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)


@runtime_checkable
class SemanticClient(Protocol):
    """The single method this layer needs from an LLM client.

    Declared structurally so the layer depends on a shape, not on
    :mod:`ppassist.llm`'s eventual class hierarchy. Any object with a
    ``complete`` method works, including the fakes used in tests -- which is how
    the whole layer is tested without a network or an API key.
    """

    def complete(self, prompt: str) -> str:
        """Return the model's completion of ``prompt``."""
        ...


@dataclass(frozen=True)
class SemanticFinding:
    """One accepted finding, with the justification the model gave for it.

    :class:`~ppassist.types.Span` has nowhere to carry a rationale, but the
    rationale is most of this layer's value: it is what lets the interface tell
    a user *why* "the school my son attends" was flagged. Findings keep it;
    :meth:`SemanticDetector.detect` projects them down to spans for the rest of
    the pipeline.

    Attributes
    ----------
    span
        The located span, with offsets verified against the query.
    reason
        The model's one-sentence justification. Untrusted display text.
    """

    span: Span
    reason: str


def _strip_code_fence(raw: str) -> str:
    """Return ``raw`` with a surrounding markdown code fence removed, if any.

    Models add fences despite being told not to. Tolerating that is not the same
    as tolerating malformed JSON: the payload inside still has to parse.
    """
    match = _FENCE_RE.match(raw)
    return match.group("body") if match else raw.strip()


def _locate_all(text: str, quote: str) -> list[tuple[int, int]]:
    """Return the offsets of every non-overlapping occurrence of ``quote``."""
    if not quote:
        return []
    occurrences: list[tuple[int, int]] = []
    cursor = 0
    while (index := text.find(quote, cursor)) != -1:
        occurrences.append((index, index + len(quote)))
        cursor = index + len(quote)
    return occurrences


def parse_semantic_response(raw: str, text: str) -> list[SemanticFinding]:
    """Parse a model response into findings, discarding anything unusable.

    Strict about structure and forgiving about failure: a response that is not
    JSON, not an object, missing ``spans``, or full of entries with the wrong
    field types yields an empty list rather than an exception. Individual bad
    entries are skipped without discarding the good ones alongside them.

    Parameters
    ----------
    raw
        The model's response text, possibly fenced.
    text
        The original query, used to verify and locate each quoted span.

    Returns
    -------
    list[SemanticFinding]
        Findings whose quotes were found in ``text``, sorted by offset and
        capped at :data:`MAX_SPANS`.
    """
    if not raw or len(raw) > MAX_RESPONSE_CHARS:
        if raw:
            logger.warning("semantic response of %d chars exceeds the cap; ignoring", len(raw))
        return []

    try:
        payload: Any = json.loads(_strip_code_fence(raw))
    except (json.JSONDecodeError, ValueError):
        logger.warning("semantic response was not valid JSON; ignoring")
        return []

    if isinstance(payload, dict):
        entries: Any = payload.get("spans", [])
    elif isinstance(payload, list):
        # Tolerated: a bare array is the single most common way a model
        # deviates from the requested envelope, and its meaning is unambiguous.
        entries = payload
    else:
        logger.warning("semantic response was %s, expected object or array", type(payload).__name__)
        return []

    if not isinstance(entries, list):
        logger.warning("semantic 'spans' was %s, expected array", type(entries).__name__)
        return []

    findings: list[SemanticFinding] = []
    for entry in entries:
        if len(findings) >= MAX_SPANS:
            logger.warning("semantic response exceeded %d spans; truncating", MAX_SPANS)
            break
        finding = _finding_from_entry(entry, text)
        findings.extend(finding)

    findings.sort(key=lambda f: (f.span.start, f.span.end, f.span.entity_type))
    return findings[:MAX_SPANS]


def _finding_from_entry(entry: Any, text: str) -> list[SemanticFinding]:  # noqa: ANN401
    """Validate one response entry and locate it in ``text``.

    Returns a list because a quote occurring twice produces two findings, and an
    unusable entry produces none.
    """
    if not isinstance(entry, dict):
        return []

    quote = entry.get("text")
    label = entry.get("type")
    reason = entry.get("reason", "")
    if not isinstance(quote, str) or not isinstance(label, str) or not isinstance(reason, str):
        return []
    if not quote.strip():
        return []

    label = label.strip().upper()
    if label not in SEMANTIC_LABELS:
        logger.warning("semantic response used unknown label %r; ignoring entry", label)
        return []

    occurrences = _locate_all(text, quote)
    if not occurrences:
        # The model quoted something that is not in the query. Almost always a
        # paraphrase, occasionally a hallucination; either way unusable, since
        # there is no defensible offset to attach to it.
        logger.warning("semantic response quoted text absent from the query; ignoring entry")
        return []

    return [
        SemanticFinding(
            span=Span(
                text=quote,
                start=start,
                end=end,
                entity_type=label,
                detector=DETECTOR_NAME,
                confidence=DEFAULT_CONFIDENCE,
            ),
            reason=reason.strip(),
        )
        for start, end in occurrences
    ]


def _default_client() -> SemanticClient | None:
    """Return a client allowed to see raw text, or ``None`` if there is none.

    This asks :func:`ppassist.llm.get_raw_text_client` rather than
    ``get_client``, and the difference is the whole privacy story of this layer.
    A provider being *configured* is not permission to send it an unsanitized
    query; ``ALLOW_RAW_QUERY_TO_PROVIDER`` is. Without it the layer is simply
    unavailable, which is the same outcome as any other way of failing to obtain
    a client -- no API key, an unknown provider, a local server that is not
    running -- and matches the fail-open contract in the module docstring.

    The import is deferred to call time rather than made at module scope so that
    importing :mod:`ppassist.detection` does not pull in the LLM backends. The
    pattern and Presidio layers never need them, and they are on the API's hot
    path.
    """
    try:
        from ppassist.llm import get_raw_text_client
    except ImportError:  # pragma: no cover - the package always exists in-tree
        logger.debug("ppassist.llm is unavailable; semantic detection disabled")
        return None

    try:
        client = get_raw_text_client("semantic detection")
    except Exception:  # noqa: BLE001 - fail open; a broken client must not break detection
        logger.warning("could not construct an LLM client; semantic detection disabled")
        return None

    if client is None:
        return None

    if not isinstance(client, SemanticClient):
        logger.warning("configured LLM client has no complete(); semantic detection disabled")
        return None
    return client


class SemanticDetector:
    r"""Detection layer that asks an LLM to read the query.

    Parameters
    ----------
    client
        LLM client to use. When omitted, one is requested from
        :func:`ppassist.llm.get_raw_text_client`, which withholds it unless the
        operator has permitted raw text to leave; if that yields nothing the
        layer is simply unavailable and reports no spans. Passing a client here
        is the explicit alternative and bypasses the setting.
    labels
        Labels the model is allowed to return. Defaults to
        :data:`SEMANTIC_LABELS`.
    confidence
        Confidence stamped on every span. See :data:`DEFAULT_CONFIDENCE`.

    Examples
    --------
    The layer is exercised without a network by passing any object with a
    ``complete`` method:

    >>> reply = {"spans": [{"text": "my daughter", "type": "RELATIONSHIP",
    ...                     "reason": "identifies a child by relation"}]}
    >>> class Fake:
    ...     def complete(self, prompt: str) -> str:
    ...         return json.dumps(reply)
    >>> findings = SemanticDetector(client=Fake()).find("Email my daughter's school")
    >>> [(f.span.entity_type, f.span.text) for f in findings]
    [('RELATIONSHIP', 'my daughter')]
    """

    def __init__(
        self,
        client: SemanticClient | None = None,
        labels: Iterable[str] | None = None,
        confidence: float = DEFAULT_CONFIDENCE,
    ) -> None:
        self._client = client if client is not None else _default_client()
        self._labels = tuple(sorted(SEMANTIC_LABELS if labels is None else labels))
        self.confidence = confidence

    @property
    def name(self) -> str:
        """Identifier stamped onto every span from this layer."""
        return DETECTOR_NAME

    @property
    def available(self) -> bool:
        """Whether a client was found. ``False`` means every call returns no spans.

        Callers reporting detection results should surface this: an unavailable
        layer and a layer that found nothing are indistinguishable in the spans
        alone.
        """
        return self._client is not None

    def build_prompt(self, text: str) -> str:
        """Render the instructions for one query."""
        return PROMPT_TEMPLATE.format(labels=", ".join(self._labels), query=text)

    def find(self, text: str) -> list[SemanticFinding]:
        """Query the model and return findings with their justifications.

        Parameters
        ----------
        text
            The raw query.

        Returns
        -------
        list[SemanticFinding]
            Accepted findings, or an empty list on any failure, including the
            layer being unavailable.
        """
        if self._client is None or not text.strip():
            return []

        try:
            raw = self._client.complete(self.build_prompt(text))
        except Exception:  # noqa: BLE001 - fail open; see the module docstring
            logger.warning("semantic detection call failed; continuing without it", exc_info=True)
            return []

        if not isinstance(raw, str):
            logger.warning("semantic client returned %s, expected str", type(raw).__name__)
            return []

        return parse_semantic_response(raw, text)

    def detect(self, text: str) -> list[Span]:
        """Find spans, discarding the justifications.

        Satisfies :class:`~ppassist.detection.base.Detector`. Use :meth:`find`
        instead when the rationale is wanted.

        .. warning::
           This layer sends the **raw, unsanitized** query to an LLM provider.
           That is unavoidable -- it cannot judge what is sensitive without
           reading the text -- but it means enabling it moves the network
           boundary in front of detection instead of behind it. It is off by
           default in :func:`ppassist.detection.detect` for that reason, and a
           deployment that enables it should point it at a local model.

        Parameters
        ----------
        text
            The raw query.

        Returns
        -------
        list[Span]
            Candidate spans, sorted by offset. Empty on any failure.
        """
        return [finding.span for finding in self.find(text)]
