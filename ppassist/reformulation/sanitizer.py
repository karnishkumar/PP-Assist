"""Turning a query and its detected spans into text that is safe to send.

This is the module that sits on the network boundary. Everything upstream of it
reads the query; everything downstream of it sees only what this module returns
in :attr:`SanitizationResult.sanitized_query`. The mapping it returns alongside
is the other half of the design and the more dangerous one: it holds the real
values, it is what makes the model's answer usable again through
:func:`de_pseudonymize`, and it must never be sent to a provider, written to a
remote log, or returned by a public API endpoint.

Assembly, not editing
---------------------
The sanitized query is built left to right from slices of the original
interleaved with replacements, never by editing a string in place. Editing would
invalidate every offset after the first change and require the caller to think
about ordering; assembly makes span offsets mean the same thing throughout and
makes the spans' non-overlap a checkable precondition rather than a hazard.

Two preconditions are checked rather than assumed, because both would corrupt
the output silently: the spans must belong to the text they are offset into, and
they must not overlap. :func:`ppassist.detection.merge.merge_spans` guarantees
the second, but this module is callable with hand-built spans and the API layer
will eventually be callable with spans a user edited.

Why a surviving original is a warning and not an exception
----------------------------------------------------------
After assembly, any original that still occurs in the sanitized text is a leak.
There is exactly one way for that to happen once the preconditions hold: the
value occurs somewhere the detector did not flag -- a second mention of a name it
caught once. Raising would convert a detection recall problem into an outage,
and would do it at the moment a user most needs the rest of the pipeline to
work. So :func:`sanitize` logs it and :func:`residual_leaks` exposes it, leaving
the caller to decide whether to block the request. The alternative -- replacing
every occurrence of a flagged value rather than the flagged offsets -- was
rejected because it rewrites text nobody detected, and a sanitizer that edits
outside its spans cannot be reasoned about at all.
"""

from __future__ import annotations

import logging
import re
from typing import NamedTuple

from ppassist.reformulation.llm_rewrite import LlmRewriter
from ppassist.reformulation.strategies import (
    ReformulationSession,
    apply_strategy,
    strategy_for,
)
from ppassist.types import (
    DetectionResult,
    Reformulation,
    ReformulationStrategy,
    Span,
)

__all__ = [
    "SanitizationResult",
    "Sanitizer",
    "de_pseudonymize",
    "residual_leaks",
    "sanitize",
]

logger = logging.getLogger(__name__)

_LOSSY_STRATEGIES = frozenset({ReformulationStrategy.KEEP, ReformulationStrategy.DP_NUMERIC})
"""Strategies :func:`residual_leaks` does not treat a surviving original as a leak for.

``KEEP`` is a deliberate disclosure, so finding the value is the point.
``DP_NUMERIC`` may legitimately return the original: a Laplace draw near zero
rounds back to the true value, and rejecting those draws would bias the noise --
the one thing a noise mechanism must not do. See
:func:`~ppassist.reformulation.strategies.dp_numeric`.
"""


class SanitizationResult(NamedTuple):
    """What one sanitisation produced.

    A tuple so the documented call ``sanitized, mapping, reformulations =
    sanitize(...)`` works, and named so the fields can be read at a glance
    wherever the result is kept whole.

    Attributes
    ----------
    sanitized_query
        The only part of this object that may cross the network boundary.
    mapping
        Replacement-to-original lookup. **Local only.** Empty when no strategy
        that produced a restorable token ran.
    reformulations
        One entry per detected span, in document order, recording what was
        actually done to it -- including ``KEEP``, so that a decision to
        disclose leaves a trace.
    """

    sanitized_query: str
    mapping: dict[str, str]
    reformulations: list[Reformulation]


def _check_preconditions(text: str, detection: DetectionResult, spans: list[Span]) -> None:
    """Reject inputs whose offsets cannot describe this text.

    Raises
    ------
    ValueError
        If ``detection`` was produced from different text, if a span's offsets
        fall outside the text or disagree with its recorded value, or if two
        spans overlap.
    """
    if detection.original_text != text:
        msg = (
            "detection result does not belong to this text; its offsets would "
            "point into a different string"
        )
        raise ValueError(msg)

    previous: Span | None = None
    for span in spans:
        if span.end > len(text) or text[span.start : span.end] != span.text:
            msg = (
                f"span [{span.start}, {span.end}) does not match the text it "
                f"claims to index: expected {span.text!r}"
            )
            raise ValueError(msg)
        if previous is not None and span.start < previous.end:
            msg = (
                f"spans overlap: [{previous.start}, {previous.end}) and "
                f"[{span.start}, {span.end}); merge them before sanitizing"
            )
            raise ValueError(msg)
        previous = span


def _assemble(text: str, reformulations: list[Reformulation]) -> str:
    """Build the sanitized query from text slices and replacements.

    A deletion absorbs one adjacent space when it would otherwise leave two, so
    ``REMOVE`` does not litter the query with doubled whitespace. Nothing else
    about the surrounding text is touched: a sanitizer that tidied prose would
    be editing outside its spans.
    """
    pieces: list[str] = []
    cursor = 0
    for reformulation in reformulations:
        span = reformulation.original_span
        prefix = text[cursor : span.start]
        if (
            not reformulation.replacement
            and prefix.endswith(" ")
            and text[span.end :].startswith(" ")
        ):
            prefix = prefix[:-1]
        pieces.append(prefix)
        pieces.append(reformulation.replacement)
        cursor = span.end
    pieces.append(text[cursor:])
    return "".join(pieces)


def residual_leaks(sanitized_query: str, reformulations: list[Reformulation]) -> list[Span]:
    """Return spans whose original text still occurs in the sanitized query.

    The postcondition check on sanitisation, and the one property of this
    module worth asserting on every real query: a rewrite that leaves the
    original in place has done nothing at all.

    Parameters
    ----------
    sanitized_query
        The assembled output.
    reformulations
        What was done to each span.

    Returns
    -------
    list[Span]
        Leaking spans, in document order. Empty is the expected result.
        ``KEEP`` and ``DP_NUMERIC`` spans are excluded -- see
        :data:`_LOSSY_STRATEGIES` for why each is a false alarm rather than a
        finding.

    Examples
    --------
    >>> span = Span(text="Ada", start=0, end=3, entity_type="PERSON",
    ...             detector="test", confidence=0.9)
    >>> reformulation = Reformulation(strategy=ReformulationStrategy.REDACT,
    ...                               original_span=span, replacement="[PERSON_1]")
    >>> residual_leaks("[PERSON_1] met Ada again", [reformulation])[0].text
    'Ada'
    """
    return [
        reformulation.original_span
        for reformulation in reformulations
        if reformulation.strategy not in _LOSSY_STRATEGIES
        and reformulation.original_span.text in sanitized_query
    ]


def de_pseudonymize(response: str, mapping: dict[str, str]) -> str:
    """Restore original values in a model's response, for local display only.

    The last stage of the round trip: the provider answered a question about
    ``[PERSON_1]``, and the user should read an answer about the person they
    asked about.

    Substitution is a **single pass** over the response, matching the longest
    replacement first. Both properties matter. Longest-first stops a surrogate
    that is a prefix of another (``Amy`` inside ``Amy Fletcher``) from being
    rewritten in the middle of it. A single pass stops a restored original from
    being re-scanned and substituted again, which repeated ``str.replace`` calls
    would do whenever one original happened to contain another replacement.

    Parameters
    ----------
    response
        Text from the provider. Untrusted, and treated as data throughout: it is
        never compiled into a pattern, and nothing in it can select what gets
        substituted.
    mapping
        Replacement-to-original lookup from :func:`sanitize`.

    Returns
    -------
    str
        The response with every replacement restored. Unchanged when the mapping
        is empty, which is the normal case for a generalised query -- "a person"
        cannot be restored to anyone, by design.

    Examples
    --------
    >>> de_pseudonymize("I emailed [EMAIL_1].", {"[EMAIL_1]": "ada@example.com"})
    'I emailed ada@example.com.'

    Nesting resolves to the longer surrogate, not the shorter one inside it:

    >>> de_pseudonymize("Jane Doe replied", {"Jane": "Amy", "Jane Doe": "Amy Fletcher"})
    'Amy Fletcher replied'
    """
    usable = {key: value for key, value in mapping.items() if key}
    if not usable or not response:
        return response

    pattern = re.compile("|".join(re.escape(key) for key in sorted(usable, key=len, reverse=True)))
    return pattern.sub(lambda match: usable[match.group(0)], response)


class Sanitizer:
    """Sanitizes queries, holding one session so surrogates stay stable.

    Use this when several queries belong together -- a conversation, or an
    evaluation run over a corpus that should name the same person the same way
    throughout. Each call still returns its own mapping; the session is what
    makes those mappings agree with one another.

    Parameters
    ----------
    policy
        Label-to-strategy table. Defaults to
        :data:`~ppassist.reformulation.strategies.DEFAULT_POLICY`.
    seed
        Seed for surrogates and numeric noise. Defaults to the configured
        global ``SEED``.
    rewriter
        Optional :class:`~ppassist.reformulation.llm_rewrite.LlmRewriter`. When
        given, its rewrite is used **only** if it neutralised every detected
        span; otherwise the rule-based result is returned. Attaching one sends
        raw queries to a provider -- see that module's docstring.
    session
        Supply a session directly instead of building one, for tests that need
        to inspect its state.
    """

    def __init__(
        self,
        policy: dict[str, ReformulationStrategy] | None = None,
        seed: int | None = None,
        rewriter: LlmRewriter | None = None,
        session: ReformulationSession | None = None,
    ) -> None:
        self.policy = policy
        self.rewriter = rewriter
        self.session = ReformulationSession(seed=seed) if session is None else session

    def sanitize(self, text: str, detection: DetectionResult) -> SanitizationResult:
        """Sanitize one query.

        Parameters
        ----------
        text
            The raw query, exactly as the user typed it.
        detection
            Spans found in ``text``. Must have been produced from it.

        Returns
        -------
        SanitizationResult
            The sanitized query, the local mapping, and one reformulation per
            span.

        Raises
        ------
        ValueError
            If the detection result belongs to different text, or its spans
            overlap or misdescribe the text they index.
        """
        spans = sorted(detection.spans, key=lambda span: (span.start, span.end))
        _check_preconditions(text, detection, spans)

        if not spans:
            return SanitizationResult(sanitized_query=text, mapping={}, reformulations=[])

        rewritten = self._try_rewrite(text, detection, spans)
        if rewritten is not None:
            return rewritten

        self.session.reserve_text(text)
        reformulations = [
            apply_strategy(span, strategy_for(span.entity_type, self.policy), self.session)
            for span in spans
        ]
        sanitized = _assemble(text, reformulations)
        mapping = {
            key: value
            for reformulation in reformulations
            for key, value in reformulation.mapping.items()
        }

        leaks = residual_leaks(sanitized, reformulations)
        if leaks:
            logger.warning(
                "sanitized query still contains %d detected value(s); "
                "the most likely cause is an undetected repeat of a flagged value: %s",
                len(leaks),
                [span.entity_type for span in leaks],
            )

        return SanitizationResult(
            sanitized_query=sanitized,
            mapping=mapping,
            reformulations=reformulations,
        )

    def _try_rewrite(
        self,
        text: str,
        detection: DetectionResult,
        spans: list[Span],
    ) -> SanitizationResult | None:
        """Return a result built from a model rewrite, or ``None`` to fall back.

        All or nothing: a rewrite that leaves any detected span standing is
        discarded rather than patched up. Composing the two would mean applying
        offset-based replacements to a string the offsets no longer describe,
        and would leave a sanitisation nobody could account for afterwards.

        The reformulations report ``REMOVE`` because that is what happened --
        the specifics are gone from the text rather than standing in it under a
        placeholder. The consequence is that the mapping is empty and the
        response cannot be re-hydrated, which is a real utility cost of this
        path and is why it is not the default.
        """
        if self.rewriter is None:
            return None

        rewrite = self.rewriter.rewrite(text, detection)
        if rewrite is None or not rewrite.neutralised_everything:
            return None

        return SanitizationResult(
            sanitized_query=rewrite.text,
            mapping={},
            reformulations=[
                Reformulation(
                    strategy=ReformulationStrategy.REMOVE,
                    original_span=span,
                    replacement="",
                )
                for span in spans
            ],
        )


def sanitize(
    text: str,
    detection: DetectionResult,
    policy: dict[str, ReformulationStrategy] | None = None,
    *,
    seed: int | None = None,
    rewriter: LlmRewriter | None = None,
) -> SanitizationResult:
    """Sanitize one query, in its own session.

    The module's entry point. Each call starts a fresh
    :class:`~ppassist.reformulation.strategies.ReformulationSession`, so
    surrogate consistency spans this query and no further; use
    :class:`Sanitizer` when several queries should agree with one another.

    Parameters
    ----------
    text
        The raw query, exactly as the user typed it.
    detection
        Spans found in ``text``. Must have been produced from it -- offsets from
        another string would silently rewrite the wrong characters, so the
        mismatch is rejected.
    policy
        Label-to-strategy table. Defaults to
        :data:`~ppassist.reformulation.strategies.DEFAULT_POLICY`; labels it does
        not name fall to
        :data:`~ppassist.reformulation.strategies.DEFAULT_UNKNOWN_STRATEGY`.
    seed
        Seed for surrogates and numeric noise. Defaults to the configured global
        ``SEED``, which is what makes two runs of the same query identical.
    rewriter
        Optional model-based whole-query rewriter, used only when it neutralises
        every detected span. Sends the raw query to a provider; off unless
        supplied.

    Returns
    -------
    SanitizationResult
        ``(sanitized_query, mapping, reformulations)``.

    Raises
    ------
    ValueError
        If ``detection`` does not describe ``text``, or its spans overlap.

    Examples
    --------
    >>> text = "Email ada@example.com about the report."
    >>> span = Span(text="ada@example.com", start=6, end=21, entity_type="EMAIL",
    ...             detector="pattern", confidence=0.95)
    >>> result = sanitize(text, DetectionResult(original_text=text, spans=[span]))
    >>> result.sanitized_query
    'Email [EMAIL_1] about the report.'
    >>> result.mapping
    {'[EMAIL_1]': 'ada@example.com'}

    A query with nothing detected in it is returned untouched:

    >>> sanitize("what is the capital of France?",
    ...          DetectionResult(original_text="what is the capital of France?"))
    SanitizationResult(sanitized_query='what is the capital of France?', mapping={}, \
reformulations=[])
    """
    return Sanitizer(policy=policy, seed=seed, rewriter=rewriter).sanitize(text, detection)
