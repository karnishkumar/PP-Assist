"""Reconciling the candidate spans from every detection layer into one list.

The layers deliberately overlap. A birth date is claimed by the pattern layer
twice (as ``DATE`` and as ``DATE_OF_BIRTH``) and by Presidio once (as
``DATE_TIME`` -> ``DATE``); an email address is claimed by the pattern layer, by
Presidio, and by Presidio's URL recogniser for its domain. Redundancy is what
makes a multi-layer engine worth building -- but the downstream stages need a
single, non-overlapping answer, because a sanitizer cannot rewrite two
overlapping spans and a risk score would double-count them.

The algorithm
-------------
1. **Deduplicate.** Spans agreeing on ``(start, end, entity_type)`` are one
   finding seen by several layers, not several findings. Keep the highest
   confidence.
2. **Rank.** Sort all candidates by :func:`_priority`: specific labels before
   generic ones, then by confidence, then by specificity and length.
3. **Sweep.** Walk the ranking, accepting a span only if it does not overlap one
   already accepted. A lower-ranked span that overlaps an accepted one loses --
   whether it is nested inside it, contains it, or straddles its edge.
4. **Recover the remainders.** A losing span is not necessarily wrong about *all*
   of its characters. Truncate each loser to the longest stretch of itself that
   no accepted span covers, and keep that if anything survives trimming. See
   :func:`_truncate_to_remainder`.
5. **Sort by position** for the caller.

Step 3 is interval scheduling by priority. It is greedy, so it does not
guarantee the maximum number of surviving spans -- an accepted long span can
displace two shorter ones that would not have conflicted with each other. That
trade is intentional: for a privacy tool, keeping the single most credible
finding matters more than maximising span count, and a predictable rule is
easier to defend than an optimal but opaque one.

Step 4 exists because step 3 alone was measurably too blunt. The error analysis
in ``eval/error_analysis.py`` found a failure mode -- ``lost_in_merge`` -- in
which a layer detected a real entity and overlap resolution then erased it: on
``test-00085`` Presidio read ``Gray-Armstrong: NI SM768154C`` as one
over-extended ``ORG``, the pattern layer's checksum-validated ``UK_NI_NUMBER``
rightly won the region they shared, and the organisation name was discarded with
it. Dropping the loser *whole* threw away the fourteen characters the winner
never claimed, so a detected entity went unsanitised. Truncation keeps the
arbitration rule exactly as it was -- specificity still beats confidence, and
the winner still owns every character it covers -- while refusing to spend the
loser's non-conflicting characters on a conflict they were not part of.

Determinism
-----------
:func:`_priority` is a total order over distinct spans, so the output does not
depend on the order the layers ran or the order they returned their spans. A
test asserts this by shuffling the input.
"""

from __future__ import annotations

from collections.abc import Iterable

from ppassist.types import EntityLabel, Span

__all__ = ["MIN_REMAINDER_LENGTH", "SPECIFICITY", "merge_spans", "spans_overlap"]

MIN_REMAINDER_LENGTH = 2
"""Shortest truncated span worth keeping, in characters.

A one-character remainder is an artefact of where two spans happened to cross,
never a name or an identifier, and flagging it would cost a false positive to
sanitise a single letter. Two is the shortest remainder that can carry a real
value (initials such as ``JP``); the trimming in
:func:`_truncate_to_remainder` additionally requires an alphanumeric character,
so stray punctuation cannot reach this test.
"""

SPECIFICITY: dict[str, int] = {
    # Uniquely identifying, and structurally verifiable.
    EntityLabel.UK_NI_NUMBER.value: 100,
    EntityLabel.CREDIT_CARD.value: 100,
    EntityLabel.IBAN.value: 100,
    EntityLabel.PASSPORT.value: 95,
    # Specific contact identifiers.
    EntityLabel.EMAIL.value: 90,
    EntityLabel.PHONE.value: 85,
    EntityLabel.IP_ADDRESS.value: 85,
    # Attributes of a person, narrower than the generic form above them.
    EntityLabel.MEDICAL_CONDITION.value: 80,
    EntityLabel.DATE_OF_BIRTH.value: 75,
    EntityLabel.ADDRESS.value: 70,
    EntityLabel.FINANCIAL_AMOUNT.value: 60,
    EntityLabel.PERSON.value: 50,
    EntityLabel.ORG.value: 40,
    # Generic categories that a more specific label should always beat.
    EntityLabel.DATE.value: 20,
}
"""How specific each label is, for breaking ties between equal-confidence spans.

Higher wins. The ordering encodes one idea: prefer the label that says more
about *what the value is*. ``DATE_OF_BIRTH`` beats ``DATE`` because it names the
same characters more precisely; ``ADDRESS`` beats ``PERSON`` because a street
name misread as a person is the less informative reading of the same text.

Labels absent from this table -- anything a detector emits outside
:class:`~ppassist.types.EntityLabel`, such as Presidio's ``URL`` or ``NRP`` --
score :data:`UNKNOWN_SPECIFICITY`, ranking below every recognised label but
still above nothing. They survive when they do not conflict.
"""

UNKNOWN_SPECIFICITY = 10
"""Specificity for labels outside the canonical vocabulary."""

GENERIC_LABELS: frozenset[str] = frozenset({EntityLabel.DATE.value})
"""Canonical labels that assert less than a specific one about the same text.

:attr:`~ppassist.types.EntityLabel.DATE` exists precisely to say "this is a date
and I cannot tell you more", so it must never win a conflict against a label
that says more. See :func:`_is_generic`.
"""


def _is_generic(entity_type: str) -> bool:
    """Return whether a label asserts less than a specific one would.

    True for :data:`GENERIC_LABELS` and for anything outside
    :data:`SPECIFICITY` -- an unmapped detector label such as Presidio's ``URL``
    or ``US_DRIVER_LICENSE`` means "a detector said something we do not model",
    which is the same kind of weak claim.
    """
    return entity_type in GENERIC_LABELS or entity_type not in SPECIFICITY


def spans_overlap(left: Span, right: Span) -> bool:
    """Return whether two spans share at least one character position.

    Parameters
    ----------
    left, right
        Spans with half-open ``[start, end)`` offsets into the same text.

    Returns
    -------
    bool
        ``True`` if the intervals intersect. Spans that merely touch
        (``left.end == right.start``) do not overlap.
    """
    return left.start < right.end and right.start < left.end


def _priority(span: Span) -> tuple[int, float, int, int, int, str, str]:
    """Sort key ranking spans from most to least trustworthy.

    The components, in order:

    1. **Specific before generic.** A label that says what the value *is* beats
       one that says a detector saw something. Confidence cannot decide this,
       because the layers' confidences are not calibrated against each other:
       Presidio labelled the tail of a phone number ``DATE_TIME`` at 0.85 during
       development, which outscored the pattern layer's correct ``PHONE`` at
       0.80 and destroyed the longer, right answer. Ranking the generic claim
       last regardless of score fixes that class of conflict outright.
    2. **Confidence**, descending, among labels of the same kind. The layers
       order their confidences so that checksum-validated findings outrank shape
       matches, which outrank statistical guesses.
    3. **Specificity**, descending. Breaks ties between labels covering the same
       characters -- ``DATE_OF_BIRTH`` over ``ADDRESS`` over ``PERSON``.
    4. **Length**, descending. Given equal evidence, the reading that accounts
       for more of the text is the better one -- a whole email address rather
       than its domain.
    5. **Start, label, detector**, ascending. Not meaningful, only decisive:
       they make the order total so the result cannot vary between runs.
    """
    return (
        int(_is_generic(span.entity_type)),
        -span.confidence,
        -SPECIFICITY.get(span.entity_type, UNKNOWN_SPECIFICITY),
        -(span.end - span.start),
        span.start,
        span.entity_type,
        span.detector,
    )


def _deduplicate(spans: Iterable[Span]) -> list[Span]:
    """Collapse spans identical in offsets and label, keeping the best.

    Two layers agreeing is corroboration, not two findings. The survivor is the
    highest-confidence one; ties fall to :func:`_priority`, which decides by
    detector name so the choice is reproducible.
    """
    best: dict[tuple[int, int, str], Span] = {}
    for span in spans:
        key = (span.start, span.end, span.entity_type)
        incumbent = best.get(key)
        if incumbent is None or _priority(span) < _priority(incumbent):
            best[key] = span
    return list(best.values())


def _truncate_to_remainder(span: Span, accepted: Iterable[Span]) -> Span | None:
    """Cut a losing span back to the longest stretch no winner covers.

    A span that loses the sweep in :func:`merge_spans` may still be right about
    the characters outside the conflict. Presidio over-extending an ``ORG``
    across a national insurance number is the measured case: the identifier
    rightly wins the digits, and the organisation name beside them is not part
    of that disagreement.

    The remainder is trimmed to alphanumeric boundaries, so the punctuation and
    whitespace left behind at the cut -- ``"Gray-Armstrong: NI "`` -- does not
    become part of a flagged span. Trimming to alphanumerics is also what
    guarantees a surviving remainder contains a real character rather than a
    stray comma.

    Parameters
    ----------
    span
        The span that lost the sweep.
    accepted
        Spans already kept. Only those overlapping ``span`` matter.

    Returns
    -------
    Span or None
        The truncated span, carrying the same label, detector and confidence as
        the original, or ``None`` when nothing of usable length survives --
        which is the case whenever ``span`` is nested inside a winner or shares
        its exact extent.

    Notes
    -----
    Confidence is deliberately **not** reduced. A detector's score describes
    the evidence it had for the entity, and truncation removes characters
    another layer explained better rather than weakening that evidence. Lowering
    it here would also be uninterpretable downstream, because the layers'
    confidences are not calibrated against each other (see :func:`_priority`).

    Examples
    --------
    >>> org = Span(text="Acme Ltd 42", start=0, end=11, entity_type="ORG",
    ...            detector="presidio", confidence=0.85)
    >>> kept = Span(text="42", start=9, end=11, entity_type="PASSPORT",
    ...             detector="pattern", confidence=0.95)
    >>> _truncate_to_remainder(org, [kept])
    Span(text='Acme Ltd', start=0, end=8, ...)

    A span nested inside a winner has no remainder:

    >>> nested = Span(text="42", start=9, end=11, entity_type="DATE",
    ...               detector="presidio", confidence=0.5)
    >>> _truncate_to_remainder(nested, [kept]) is None
    True
    """
    blockers = sorted(
        (kept for kept in accepted if spans_overlap(span, kept)),
        key=lambda kept: kept.start,
    )

    # Walk the blocked regions in order, collecting the gaps between them.
    gaps: list[tuple[int, int]] = []
    cursor = span.start
    for blocker in blockers:
        if blocker.start > cursor:
            gaps.append((cursor, min(blocker.start, span.end)))
        cursor = max(cursor, blocker.end)
    if cursor < span.end:
        gaps.append((cursor, span.end))

    if not gaps:
        return None

    # Longest gap wins; an earlier one breaks the tie so the result cannot vary
    # between runs.
    start, end = max(gaps, key=lambda gap: (gap[1] - gap[0], -gap[0]))

    # Trim to alphanumeric boundaries, in offsets relative to the span's text.
    lo, hi = start - span.start, end - span.start
    while lo < hi and not span.text[lo].isalnum():
        lo += 1
    while hi > lo and not span.text[hi - 1].isalnum():
        hi -= 1

    if hi - lo < MIN_REMAINDER_LENGTH:
        return None

    return span.model_copy(
        update={
            "text": span.text[lo:hi],
            "start": span.start + lo,
            "end": span.start + hi,
        }
    )


def merge_spans(spans: Iterable[Span]) -> list[Span]:
    """Merge candidate spans from every layer into one non-overlapping list.

    Parameters
    ----------
    spans
        Candidates from any number of detection layers, in any order. May
        overlap, nest and repeat.

    Returns
    -------
    list[Span]
        Spans sorted by start offset, no two of which overlap. Deterministic:
        the same set of candidates always produces the same list, regardless of
        the order they arrive in.

    Examples
    --------
    A pattern-layer email outranks Presidio's reading of its domain as a URL:

    >>> email = Span(text="a@b.com", start=0, end=7, entity_type="EMAIL",
    ...              detector="pattern", confidence=0.95)
    >>> url = Span(text="b.com", start=2, end=7, entity_type="URL",
    ...            detector="presidio", confidence=0.5)
    >>> [s.entity_type for s in merge_spans([url, email])]
    ['EMAIL']
    """
    ranked = sorted(_deduplicate(spans), key=_priority)

    accepted: list[Span] = []
    displaced: list[Span] = []
    for span in ranked:
        if any(spans_overlap(span, kept) for kept in accepted):
            displaced.append(span)
        else:
            accepted.append(span)

    # Second pass: give each loser back the characters no winner claimed. Losers
    # are visited in priority order and each recovered remainder joins
    # ``accepted`` immediately, so a later, weaker loser cannot overlap a
    # remainder an earlier, stronger one already took.
    for span in displaced:
        remainder = _truncate_to_remainder(span, accepted)
        if remainder is not None:
            accepted.append(remainder)

    accepted.sort(key=lambda span: (span.start, span.end, span.entity_type))
    return accepted
