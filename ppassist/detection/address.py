"""Assembling a whole postal address around a postcode anchor.

The other layers fail at addresses in a specific, structural way. Presidio has
no address entity, so it reports the pieces under the labels it does have -- a
building name as ``ORGANIZATION``, a street as ``PERSON``, a town as
``LOCATION`` -- and the pattern layer has nothing to decide, because an address
has no checksum and no fixed shape. The gold corpus labels an address as one
span, so a layer that emits three fragments scores zero strict recall on it no
matter how much of the text it covered.

This layer closes that gap without widening anyone's spans to fit the corpus. It
works the way a person reads an envelope: find the postcode, then walk *left*
through the comma-separated lines above it for as long as they look like address
lines, stopping once the premises line has been consumed.

Why a postcode anchor
---------------------
A UK postcode has a published, decidable format -- one or two letters, a digit,
an optional letter or digit, then a digit and two letters -- and it is the one
component of a British address that is unambiguous out of context. Anchoring on
it means this layer never guesses that some capitalised phrase *might* be an
address; it only ever decides how far an address that demonstrably exists
extends. A postcode with nothing recognisable in front of it still yields a
span, because a postcode alone narrows a household to roughly a dozen
addresses and is a quasi-identifier in its own right.

Where the walk stops
--------------------
Royal Mail's addressing structure is ``premises, [street,] [locality,] post town
postcode``, most specific first. Reading it backwards, the premises line is the
last one to consume, and it is identifiable: it begins with a number or with a
sub-building designator such as ``Flat`` or ``Studio``. So the walk stops as
soon as it has taken a line that begins that way, which is what keeps a name
sitting immediately before an address out of the span -- in ``Register Amy
Fletcher, Flat 8, Dixon Fork, Leeds LS1 4AB`` the walk consumes the town, the
street and the premises line and then halts, leaving ``Register Amy Fletcher``
for the layer whose job it is.

The walk also stops at any line whose tokens stop looking like address
components. Address lines are numbers and capitalised words; ordinary prose
around them is not, so ``... living at Flat 8, ...`` contributes ``Flat 8`` and
not ``living at``.

A note on tuning
----------------
The anchor implements the published postcode format and the walk implements the
published line ordering; neither was derived from ``data/synthetic_test.jsonl``.
This module was developed against hand-written sentences and the *train* split,
and the test split was scored once, afterwards, with nothing changed in response
-- the protocol matters here because an address rule is far easier to overfit
than a checksum.

Two limitations belong in the write-up rather than in a later bug report. The
layer is **UK-only**: it recognises no other country's postal code, so an
international address is invisible to it. And the corpus's addresses are
Faker ``en_GB`` output, which follows the Royal Mail structure faithfully but
does not reproduce the real distribution of British addresses -- no ``c/o``
lines, no BFPO, no unnumbered named houses -- so recall measured here is recall
on well-formed addresses, not recall in the wild.
"""

from __future__ import annotations

import re

from ppassist.types import EntityLabel, Span

__all__ = [
    "ADDRESS_CONFIDENCE",
    "MAX_ADDRESS_LINES",
    "PREMISES_DESIGNATORS",
    "UK_POSTCODE_RE",
    "AddressDetector",
]

DETECTOR_NAME = "address"
"""Value stamped onto :attr:`ppassist.types.Span.detector` by this layer."""

ADDRESS_CONFIDENCE = 0.85
"""Confidence stamped on an assembled address.

Deliberately equal to Presidio's score for a spaCy-derived ``PERSON``, not above
it. The two layers disagree about the same characters and the tie is meant to be
broken by :data:`ppassist.detection.merge.SPECIFICITY`, which already encodes
the reason ``ADDRESS`` should win: a street read as a person is the less
informative reading of the same text. Inventing a higher confidence here would
force the same outcome while hiding the argument for it, and would misrepresent
an assembled span as better evidenced than a validated one.
"""

MAX_ADDRESS_LINES = 6
"""How many comma-separated lines the walk may consume, including the post town.

Royal Mail's addressing guide allows at most seven lines before the postcode.
Six bounds the walk without truncating any realistic address, and stops a
comma-heavy sentence ending in a postcode from being swallowed whole.
"""

MAX_TOKENS_PER_LINE = 8
"""How many whitespace-separated tokens one address line may contain.

A guard against the same runaway from the other direction: a long unpunctuated
clause before a postcode cannot become one enormous address line.
"""

UK_POSTCODE_RE = re.compile(
    r"(?<![A-Za-z0-9])"
    r"[A-Za-z]{1,2}[0-9][A-Za-z0-9]?"  # outward code: A9, A99, AA9, AA99, A9A, AA9A
    r"[ ]?"
    r"[0-9][A-Za-z]{2}"  # inward code: 9AA
    r"(?![A-Za-z0-9])"
)
"""The published UK postcode format.

Case-insensitive by construction rather than by flag, because users type
postcodes both ways and missing a lowercase one is the unsafe direction of
error. The lookarounds stop the pattern matching inside a longer alphanumeric
run, which would otherwise let it find a postcode inside a reference number.
"""

PREMISES_DESIGNATORS: frozenset[str] = frozenset(
    {
        "apartment",
        "apt",
        "block",
        "flat",
        "floor",
        "house",
        "maisonette",
        "penthouse",
        "room",
        "studio",
        "suite",
        "unit",
    }
)
"""Sub-building words that mark the start of a premises line.

Royal Mail's sub-building terms. A line beginning with one of these, or with a
number, is the innermost line of an address, so the walk stops after taking it.
"""


def _is_address_token(token: str) -> bool:
    """Return whether one token could belong to an address line.

    Address lines are built from numbers, alphanumeric unit codes and
    capitalised proper nouns. Lower-case prose words are what surrounds an
    address rather than what it is made of, so they end the walk.
    """
    stripped = token.strip(".;:()[]\"'")
    if not stripped:
        return False
    if stripped.lower() in PREMISES_DESIGNATORS:
        return True
    return any(char.isdigit() for char in stripped) or stripped[0].isupper()


def _starts_a_premises_line(tokens: list[str]) -> bool:
    """Return whether these tokens open the innermost line of an address.

    True for a leading number (``271 Tina Fords``) or a leading sub-building
    designator (``Flat 8``). Everything above the premises line -- street,
    locality, post town -- opens with a plain proper noun instead.
    """
    if not tokens:
        return False
    first = tokens[0].strip(".;:()[]\"'")
    return bool(first) and (first[0].isdigit() or first.lower() in PREMISES_DESIGNATORS)


def _line_bounds(text: str, end: int) -> list[tuple[int, int]]:
    """Split ``text[:end]`` on commas, returning ``(start, end)`` per line.

    Lines come back in document order; the walk consumes them in reverse. Only
    the last :data:`MAX_ADDRESS_LINES` are returned, since the walk cannot use
    more than that and scanning a long document backwards has no purpose.
    """
    bounds: list[tuple[int, int]] = []
    cursor = 0
    for index, char in enumerate(text[:end]):
        if char == ",":
            bounds.append((cursor, index))
            cursor = index + 1
    bounds.append((cursor, end))
    return bounds[-MAX_ADDRESS_LINES:]


def _tokens_with_offsets(text: str, start: int, end: int) -> list[tuple[int, str]]:
    """Return ``(offset, token)`` for each whitespace-separated token in a slice."""
    return [
        (start + match.start(), match.group(0)) for match in re.finditer(r"\S+", text[start:end])
    ]


def _address_start(text: str, postcode_start: int) -> int:
    """Find where the address containing a postcode begins.

    Walks left from the postcode one comma-separated line at a time, taking from
    each line the longest run of address-like tokens that ends the line. The
    walk stops when a line is only partly address-like -- the rejected tokens
    are the prose the address is embedded in -- or once a premises line has been
    taken, whichever comes first.

    Parameters
    ----------
    text
        The raw query.
    postcode_start
        Offset of the postcode match this address is anchored on.

    Returns
    -------
    int
        Start offset of the address. Equal to ``postcode_start`` when nothing to
        the left qualifies, which yields a span containing only the postcode.
    """
    start = postcode_start
    for line_start, line_end in reversed(_line_bounds(text, postcode_start)):
        tokens = _tokens_with_offsets(text, line_start, line_end)
        if len(tokens) > MAX_TOKENS_PER_LINE:
            tokens = tokens[-MAX_TOKENS_PER_LINE:]

        taken = 0
        while taken < len(tokens) and _is_address_token(tokens[len(tokens) - 1 - taken][1]):
            taken += 1
        if taken == 0:
            break

        accepted = tokens[len(tokens) - taken :]
        start = accepted[0][0]
        if taken < len(tokens) or _starts_a_premises_line([token for _, token in accepted]):
            break
    return start


class AddressDetector:
    """Finds postal addresses by assembling the lines above a postcode.

    Stateless and free of configuration, so a test can construct one and call it
    with no surrounding setup. It emits at most one span per postcode in the
    text, and never emits overlapping spans of its own.

    Examples
    --------
    >>> spans = AddressDetector().detect("Send it to Flat 8, Dixon Fork, Leeds LS1 4AB please")
    >>> [(s.entity_type, s.text) for s in spans]
    [('ADDRESS', 'Flat 8, Dixon Fork, Leeds LS1 4AB')]

    A bare postcode is still an address, because it is still a quasi-identifier:

    >>> [s.text for s in AddressDetector().detect("which branch covers LS1 4AB?")]
    ['LS1 4AB']
    """

    @property
    def name(self) -> str:
        """Identifier stamped onto every span from this layer."""
        return DETECTOR_NAME

    def detect(self, text: str) -> list[Span]:
        """Return one span per postcode, extended over the address above it.

        Parameters
        ----------
        text
            The raw query.

        Returns
        -------
        list[Span]
            ``ADDRESS`` spans sorted by start offset. Consecutive addresses
            cannot overlap: each walk is bounded by the end of the previous
            address, so two postcodes close together yield two spans rather than
            one span claimed twice.
        """
        spans: list[Span] = []
        boundary = 0
        for match in UK_POSTCODE_RE.finditer(text):
            start = max(_address_start(text, match.start()), boundary)
            while start < match.start() and text[start] in " \t,;":
                start += 1
            end = match.end()
            value = text[start:end]
            spans.append(
                Span(
                    text=value,
                    start=start,
                    end=end,
                    entity_type=EntityLabel.ADDRESS.value,
                    detector=self.name,
                    confidence=ADDRESS_CONFIDENCE,
                )
            )
            boundary = end
        return spans
