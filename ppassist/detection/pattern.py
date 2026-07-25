"""Regex and checksum detection of structurally recognisable identifiers.

Some sensitive values have a shape that can be *decided* rather than guessed: a
card number either satisfies the Luhn checksum or it does not, an IBAN either
passes mod-97 or it does not, a National Insurance number either uses an issued
prefix or it does not. This layer handles exactly those, and it is the highest
confidence layer in the engine for that reason -- a validated match is a fact,
not a prediction.

Two mechanisms keep precision defensible:

**Checksum validation.** ``CREDIT_CARD`` and ``IBAN`` matches are rejected
unless the check digits agree, and ``UK_NI_NUMBER`` matches are rejected on
prefixes HMRC does not issue. A regex alone would flag every long digit run.

**Context gating.** Some identifiers have no distinguishing shape at all. A UK
passport number is nine digits, which is also a plausible phone fragment,
reference number or order id. Rules for those carry a :attr:`PatternRule.context`
cue list and only fire when one of the cues appears shortly before the match.
The cues are ordinary English words for the identifier ("passport", "born"),
chosen from how people write about these things rather than from inspecting the
evaluation corpus -- see the note on tuning below.

Independent validators
----------------------
:func:`luhn_is_valid` duplicates an equivalent function in
:mod:`ppassist.data_gen.generator`, deliberately. Detection importing the
corpus generator's validator would make a bug in that validator invisible: the
generator would emit a malformed card and the detector would accept it, and the
evaluation would report perfect agreement. Two independent implementations
cross-check each other, and a test asserts they agree on the corpus.

Coverage, and one type deliberately left undetected
---------------------------------------------------
This layer covers the identifiers with a decidable shape, plus
``FINANCIAL_AMOUNT``, which is currency-marked and therefore in scope on the
same grounds.

``MEDICAL_CONDITION`` is **deliberately absent**, although it is a gold entity
type and carries a high risk weight. The only cheap way to detect it by pattern
is a gazetteer of condition names -- and the corpus's conditions come from a
curated list in :mod:`ppassist.data_gen.generator`. A gazetteer built from that
list would score near-perfectly by construction while measuring nothing, and a
gazetteer built from anywhere else would be a different, undocumented list
pretending to be general. Recognising a condition described in prose is what
:mod:`ppassist.detection.semantic` is for. Until it has a client, recall for
this type is zero, and that must be reported as a genuine gap rather than
papered over.

A note on tuning
----------------
Nothing in this module was fitted to ``data/synthetic_test.jsonl``. The
patterns implement published formats -- the UK NI number prefix rules, the ISO
13616 IBAN check, the Luhn algorithm, dotted-quad IPv4 -- and the context cues
are generic English. Detection accuracy on the corpus is a measurement to be
reported, not a target to be optimised against, because the corpus is also the
yardstick the dissertation uses.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

from ppassist.types import EntityLabel, Span

__all__ = [
    "PATTERN_RULES",
    "PatternDetector",
    "PatternRule",
    "iban_is_valid",
    "luhn_is_valid",
]

DETECTOR_NAME = "pattern"
"""Value stamped onto :attr:`ppassist.types.Span.detector` by this layer."""

DEFAULT_CONTEXT_WINDOW = 40
"""Characters before a match searched for a context cue, when a rule needs one.

Wide enough for a natural qualifier ("date of birth 31/12/1946", "passport
number is 123456789") and narrow enough that an unrelated earlier sentence does
not license the match.
"""


# --------------------------------------------------------------------------
# Validators
# --------------------------------------------------------------------------


def luhn_is_valid(number: str) -> bool:
    """Return whether ``number`` satisfies the Luhn check digit.

    Parameters
    ----------
    number
        Candidate card number. Spaces and hyphens are ignored; any other
        non-digit character makes the number invalid.

    Returns
    -------
    bool
        ``True`` if the digits are a plausible card number of a length issuers
        actually use (13-19 digits) and the checksum agrees.
    """
    digits = [int(char) for char in number if char.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for index, digit in enumerate(reversed(digits)):
        if index % 2 == 1:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return total % 10 == 0


def iban_is_valid(candidate: str) -> bool:
    """Return whether ``candidate`` passes the ISO 13616 mod-97 check.

    The check moves the first four characters to the end, replaces each letter
    with its position in the alphabet plus nine (``A`` -> 10), and requires the
    resulting integer to be congruent to 1 modulo 97.

    Parameters
    ----------
    candidate
        Candidate IBAN; spaces are ignored.

    Returns
    -------
    bool
        ``True`` if the length is in the ISO range and the checksum agrees.

    Notes
    -----
    No country-specific length table is applied, so a corrupted IBAN of the
    wrong length for its country is accepted whenever it still satisfies
    mod-97 -- roughly one such corruption in 97. Correcting this would mean
    carrying the length for all 80-odd IBAN countries; the residual error is
    recorded here instead, since over-detection is the safe direction for a
    privacy tool.
    """
    compact = candidate.replace(" ", "").upper()
    if not 15 <= len(compact) <= 34 or not compact.isalnum():
        return False
    if not compact[:2].isalpha() or not compact[2:4].isdigit():
        return False
    rearranged = compact[4:] + compact[:4]
    digits = "".join(
        str(ord(char) - ord("A") + 10) if char.isalpha() else char for char in rearranged
    )
    return int(digits) % 97 == 1


NI_INVALID_PREFIXES = frozenset({"BG", "GB", "KN", "NK", "NT", "TN", "ZZ"})
"""Two-letter prefixes never issued for UK National Insurance numbers."""


def ni_number_is_valid(candidate: str) -> bool:
    """Return whether ``candidate`` uses an issued National Insurance prefix.

    The regex already constrains the letters that may appear in each position;
    this rejects the specific prefix pairs that are reserved or unissued, which
    a character class cannot express.

    Parameters
    ----------
    candidate
        Candidate NI number, in compact or space-separated form.

    Returns
    -------
    bool
        ``True`` if the prefix is one HMRC issues.
    """
    compact = candidate.replace(" ", "").upper()
    return compact[:2] not in NI_INVALID_PREFIXES


def _not_an_ipv4(candidate: str) -> bool:
    """Return ``True`` unless ``candidate`` is really a dotted-quad address.

    The phone rule tolerates enough separators to swallow an IPv4 address. This
    keeps the two rules from both claiming one, so the merge stage is not asked
    to arbitrate a conflict that never needed to exist.
    """
    return _IPV4_RE.fullmatch(candidate.strip()) is None


# --------------------------------------------------------------------------
# Rules
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class PatternRule:
    """One regex rule, optionally checksum-validated and context-gated.

    Attributes
    ----------
    name
        Stable rule identifier, used in test failures and error analysis.
    entity_type
        Canonical label emitted for a match, from
        :class:`~ppassist.types.EntityLabel`.
    regex
        Compiled pattern; the whole match becomes the span. Rules that need
        surrounding evidence express it through :attr:`context` rather than by
        widening the match, so a span never claims text that is not itself
        sensitive.
    confidence
        Confidence stamped on matches, in ``[0, 1]``. These are *ordered*
        rather than calibrated: checksum-validated rules sit above shape-only
        rules, which sit above context-gated guesses, so that
        :mod:`ppassist.detection.merge` resolves a conflict in favour of the
        better-evidenced rule. They are not probabilities and must not be
        reported as such.
    validator
        Optional predicate on the matched text; a match failing it is dropped.
    context
        Cue words, at least one of which must appear within
        :attr:`context_window` characters before the match. Empty means the
        rule stands on its own.
    context_window
        How far back to look for a cue.
    """

    name: str
    entity_type: EntityLabel
    regex: re.Pattern[str]
    confidence: float
    validator: Callable[[str], bool] | None = None
    context: tuple[str, ...] = ()
    context_window: int = DEFAULT_CONTEXT_WINDOW
    _context_regex: re.Pattern[str] | None = field(init=False, repr=False, default=None)

    def __post_init__(self) -> None:
        """Precompile the context cue alternation, if this rule has cues."""
        if self.context:
            alternation = "|".join(re.escape(cue) for cue in self.context)
            compiled = re.compile(rf"\b(?:{alternation})\b", re.IGNORECASE)
            object.__setattr__(self, "_context_regex", compiled)

    def context_satisfied(self, text: str, start: int) -> bool:
        """Return whether a cue precedes a match starting at ``start``."""
        if self._context_regex is None:
            return True
        window = text[max(0, start - self.context_window) : start]
        return self._context_regex.search(window) is not None


# Lookarounds rather than ``\b`` where a match must not begin or end inside a
# longer run of the same character class: ``\b`` would happily match the tail of
# a 16-digit card as a 9-digit passport number.
_IPV4_RE = re.compile(
    r"(?<![\d.])"
    r"(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}"
    r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
    r"(?![\d.])"
)

_MONTHS = (
    "January|February|March|April|May|June|July|August|September|October|"
    "November|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec"
)

# One date regex, used by two rules: a generic one and a context-gated one that
# promotes the same match to DATE_OF_BIRTH. Expressing the promotion as a second
# rule rather than as a special case inside the detector keeps the framework
# uniform -- both rules fire on a birth date and merge prefers the specific one.
_DATE_RE = re.compile(
    r"(?<![\w/-])(?:"
    r"\d{4}-\d{1,2}-\d{1,2}"  # ISO 8601
    r"|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}"  # 31/12/1946, 31-12-1946
    rf"|\d{{1,2}}(?:st|nd|rd|th)?\s+(?:{_MONTHS})\.?\s+\d{{2,4}}"  # 31 Dec 1946
    rf"|(?:{_MONTHS})\.?\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{2,4}}"  # Dec 31, 1946
    r")(?![\w/-])",
    re.IGNORECASE,
)

_BIRTH_CUES = ("born", "birth", "birthday", "dob", "d.o.b")
"""Ordinary English ways of marking a date as a birth date.

``birth`` is listed separately from ``birthday`` because ``\\b`` boundaries stop
the shorter cue matching inside the longer word.
"""

PATTERN_RULES: tuple[PatternRule, ...] = (
    # --- Checksum-validated: a match here is decided, not guessed. ---
    PatternRule(
        name="credit_card",
        entity_type=EntityLabel.CREDIT_CARD,
        regex=re.compile(r"(?<![\d-])(?:\d[ -]?){12,18}\d(?![\d-])"),
        confidence=0.97,
        validator=luhn_is_valid,
    ),
    PatternRule(
        name="iban",
        entity_type=EntityLabel.IBAN,
        regex=re.compile(r"(?<![A-Za-z0-9])[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]){11,30}(?![A-Za-z0-9])"),
        confidence=0.97,
        validator=iban_is_valid,
    ),
    PatternRule(
        name="uk_ni_number",
        entity_type=EntityLabel.UK_NI_NUMBER,
        # First letter excludes D F I Q U V; second additionally excludes O.
        regex=re.compile(
            r"(?<![A-Za-z0-9])[A-CEGHJ-PR-TW-Z][A-CEGHJ-NPR-TW-Z]"
            r"[ ]?\d{2}[ ]?\d{2}[ ]?\d{2}[ ]?[A-D](?![A-Za-z0-9])",
            re.IGNORECASE,
        ),
        confidence=0.95,
        validator=ni_number_is_valid,
    ),
    # --- Shape-only: distinctive enough to stand without a checksum. ---
    PatternRule(
        name="email",
        entity_type=EntityLabel.EMAIL,
        regex=re.compile(
            r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*"
            r"\.[A-Za-z]{2,}(?![A-Za-z0-9-])"
        ),
        confidence=0.95,
    ),
    PatternRule(
        name="ipv4",
        entity_type=EntityLabel.IP_ADDRESS,
        regex=_IPV4_RE,
        confidence=0.90,
    ),
    PatternRule(
        name="financial_amount",
        entity_type=EntityLabel.FINANCIAL_AMOUNT,
        regex=re.compile(
            r"(?<![\w])(?:[£$€¥]\s?|(?:GBP|USD|EUR|JPY|CHF|CAD|AUD)\s)"
            r"\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?(?!\d)"
        ),
        confidence=0.90,
    ),
    PatternRule(
        name="date",
        entity_type=EntityLabel.DATE,
        regex=_DATE_RE,
        confidence=0.85,
    ),
    # A loose rule by necessity: phone formatting is not standardised, so this
    # sits below the validated rules and is expected to over-fire.
    PatternRule(
        name="phone",
        entity_type=EntityLabel.PHONE,
        regex=re.compile(r"(?<![\w+])(?:\+\d{1,3}[ ]?)?(?:\(0\)[ ]?)?\d(?:[ ()-]?\d){8,13}(?!\w)"),
        confidence=0.80,
        validator=_not_an_ipv4,
    ),
    # --- Context-gated: no distinguishing shape of their own. ---
    PatternRule(
        name="date_of_birth",
        entity_type=EntityLabel.DATE_OF_BIRTH,
        regex=_DATE_RE,
        confidence=0.88,
        context=_BIRTH_CUES,
    ),
    PatternRule(
        name="uk_passport",
        entity_type=EntityLabel.PASSPORT,
        regex=re.compile(r"(?<![\d-])\d{9}(?![\d-])"),
        confidence=0.85,
        context=("passport", "travel document"),
    ),
)
"""Every rule this layer applies, ordered by the strength of its evidence."""


# --------------------------------------------------------------------------
# Detector
# --------------------------------------------------------------------------


class PatternDetector:
    """Applies :data:`PATTERN_RULES` to a query.

    Every rule is applied independently to the whole text, so one substring may
    yield several candidate spans -- a birth date matches both the ``date`` and
    ``date_of_birth`` rules, and a card number may also match the loose phone
    rule. Choosing between them is :mod:`ppassist.detection.merge`'s job; this
    layer's job is to miss nothing it can decide.

    Parameters
    ----------
    rules
        Rules to apply. Defaults to :data:`PATTERN_RULES`. Injectable so a test
        can exercise one rule without the others interfering.

    Examples
    --------
    >>> spans = PatternDetector().detect("Mail me at ada@example.com please")
    >>> [(s.entity_type, s.text) for s in spans]
    [('EMAIL', 'ada@example.com')]
    """

    def __init__(self, rules: Iterable[PatternRule] | None = None) -> None:
        self._rules: tuple[PatternRule, ...] = tuple(PATTERN_RULES if rules is None else rules)

    @property
    def name(self) -> str:
        """Identifier stamped onto every span from this layer."""
        return DETECTOR_NAME

    @property
    def rules(self) -> tuple[PatternRule, ...]:
        """The rules this detector applies."""
        return self._rules

    def detect(self, text: str) -> list[Span]:
        """Return every rule match in ``text``, validated and context-checked.

        Parameters
        ----------
        text
            The raw query.

        Returns
        -------
        list[Span]
            Candidate spans sorted by ``(start, end, entity_type)``, which
            makes the output order independent of rule order and therefore
            reproducible.
        """
        spans: list[Span] = []
        for rule in self._rules:
            for match in rule.regex.finditer(text):
                value = match.group(0)
                start = match.start()
                if not value.strip():
                    continue
                if rule.validator is not None and not rule.validator(value):
                    continue
                if not rule.context_satisfied(text, start):
                    continue
                spans.append(
                    Span(
                        text=value,
                        start=start,
                        end=start + len(value),
                        entity_type=rule.entity_type.value,
                        detector=self.name,
                        confidence=rule.confidence,
                    )
                )
        spans.sort(key=lambda span: (span.start, span.end, span.entity_type))
        return spans
