"""How one detected span becomes safe text, and the tables that choose which way.

Each strategy is a function of ``(span, session)`` returning a
:class:`~ppassist.types.Reformulation`: what the span is replaced by, and what
must be remembered locally to undo it. The session is what makes a rewrite
*consistent* -- the same original always yields the same replacement -- and what
makes it *reversible*, by accumulating the placeholder-to-original mapping that
never leaves the machine.

Which strategy runs for which label is not decided here. That is
:data:`DEFAULT_POLICY`, a plain table the caller may replace, so a user
overriding one span in the interface and an ablation overriding a whole label
are the same operation.

Two rules constrain the tables, and both are safety rules rather than taste
-------------------------------------------------------------------------
**A pseudonym must not be usable as the thing it replaces.** A fake card number
that passes Luhn is a real card number for somebody; a fake National Insurance
number in an issued range is somebody's. So :data:`PSEUDONYM_PROVIDERS` has no
entry for any structured credential, and :func:`pseudonymize` falls back to
:func:`redact` rather than inventing one. Where a surrogate *is* generated, it
is drawn from a range reserved against real use wherever one exists: RFC 2606
domains for email, RFC 1918 addresses for IP, Ofcom's never-allocated drama
ranges for telephone numbers.

**A pseudonym must not change the answer.** Replacing ``Amy Fletcher`` with
``Jane Doe`` changes who the query is about and nothing else; replacing
``type 2 diabetes`` with ``asthma`` changes what the model is asked and returns
a confidently wrong answer that reads as a right one. Labels whose value is an
*attribute the response depends on* -- :attr:`~ppassist.types.EntityLabel.
MEDICAL_CONDITION` and :attr:`~ppassist.types.EntityLabel.FINANCIAL_AMOUNT` --
are therefore not pseudonymised either. Generalisation states the attribute less
precisely, which is honest; substitution states a different attribute, which is
not.

Generalisation stays true
-------------------------
:class:`~ppassist.types.ReformulationStrategy` defines ``GENERALIZE`` as a *less
specific true value*, and :data:`GENERALIZATIONS` keeps that promise: an address
becomes "an address in the UK" only when a UK postcode is actually present, and
"an address" otherwise. A generalisation contributes no mapping entry, because
"a person" cannot be restored to the right person -- that irreversibility is the
strategy, not a shortcoming of the implementation.

Determinism
-----------
Every surrogate derives from the configured ``SEED``: Faker is seeded per
session, and the numeric noise in :func:`dp_numeric` is seeded from the value
itself so that the same number perturbs the same way regardless of the order
spans arrive in. Two runs of the same query under the same seed produce
identical output, which is what makes phase 10 reproducible -- and which also
means an adversary holding the seed could reproduce the surrogates. That is
recorded in ``docs/limitations.md`` rather than defended against; the mapping it
would let them invert is local-only anyway.
"""

from __future__ import annotations

import hashlib
import math
import random
import re
from collections.abc import Callable

from faker import Faker

from ppassist.config import get_settings
from ppassist.types import EntityLabel, Reformulation, ReformulationStrategy, Span

__all__ = [
    "DEFAULT_POLICY",
    "DEFAULT_UNKNOWN_STRATEGY",
    "FAKER_LOCALE",
    "GENERALIZATIONS",
    "MAX_PSEUDONYM_ATTEMPTS",
    "PSEUDONYM_PROVIDERS",
    "STRATEGIES",
    "ReformulationSession",
    "StrategyFn",
    "apply_strategy",
    "dp_numeric",
    "generalize",
    "keep",
    "pseudonymize",
    "redact",
    "remove",
    "strategy_for",
]

FAKER_LOCALE = "en_GB"
"""Locale for surrogate values.

Matches the corpus generator's locale so a pseudonymised query reads like the
query it replaced. Declared here rather than imported from
:mod:`ppassist.data_gen`, which reformulation must not depend on.
"""

PLACEHOLDER_TEMPLATE = "[{token}_{index}]"
"""Shape of a redaction placeholder, e.g. ``[EMAIL_1]``.

Bracketed so it is visually obvious in the sanitized query and unlikely to occur
in ordinary prose, and numbered per label so a reader can tell two redacted
people apart -- which plain ``[REDACTED]`` cannot.
"""

MAX_PSEUDONYM_ATTEMPTS = 8
"""Redraws allowed before a surrogate falls back to a placeholder.

A surrogate must be distinct from the original and unused by any other original,
or the reverse mapping stops being a function and re-hydration restores the
wrong value. Faker collides rarely; when it does, an opaque placeholder is the
safe answer.
"""

_UK_POSTCODE_HINT = re.compile(
    r"(?<![A-Za-z0-9])[A-Za-z]{1,2}[0-9][A-Za-z0-9]?[ ]?[0-9][A-Za-z]{2}(?![A-Za-z0-9])"
)
"""Evidence that an address is British, for choosing between two true phrasings.

Deliberately *not* imported from :mod:`ppassist.detection.address`, whose
identical-looking pattern answers a different question. There, a miss loses a
whole address; here, a miss yields "an address" instead of "an address in the
UK" -- still true, merely less useful. A safe failure mode is what makes the
duplication acceptable, and importing it would drag the Presidio import chain
into a module that otherwise loads in milliseconds.
"""

_NUMBER_RE = re.compile(r"(?P<integer>\d{1,3}(?:,\d{3})+|\d+)(?:\.(?P<fraction>\d+))?")
"""First number in a span, with optional thousands separators and decimals."""


def _uk_drama_phone(fake: Faker) -> str:
    """Return a telephone number from a range Ofcom never allocates.

    Faker's ``en_GB`` ``phone_number`` produces correctly formatted numbers that
    may well be somebody's, which is exactly what a surrogate must not be. Ofcom
    reserves ``07700 900000-900999``, ``020 7946 0000-0999`` and
    ``01632 960000-960999`` for drama and documentation, so a number drawn from
    them is guaranteed to reach nobody.
    """
    style = fake.random_int(min=0, max=2)
    tail = fake.random_int(min=0, max=999)
    if style == 0:
        return f"07700 900{tail:03d}"
    if style == 1:
        return f"020 7946 0{tail:03d}"
    return f"01632 960{tail:03d}"


PSEUDONYM_PROVIDERS: dict[str, Callable[[Faker], str]] = {
    EntityLabel.PERSON.value: lambda fake: str(fake.name()),
    EntityLabel.ORG.value: lambda fake: str(fake.company()),
    EntityLabel.EMAIL.value: lambda fake: str(fake.safe_email()),
    EntityLabel.PHONE.value: _uk_drama_phone,
    EntityLabel.ADDRESS.value: lambda fake: str(fake.address()).replace("\n", ", "),
    EntityLabel.IP_ADDRESS.value: lambda fake: str(fake.ipv4_private()),
    EntityLabel.DATE_OF_BIRTH.value: lambda fake: fake.date_of_birth(
        minimum_age=18, maximum_age=90
    ).strftime("%d/%m/%Y"),
    EntityLabel.DATE.value: lambda fake: str(fake.date(pattern="%d/%m/%Y")),
}
"""Surrogate generators, for the labels a surrogate can safely be invented for.

Every absence is deliberate and is argued in the module docstring. ``EMAIL``
uses ``safe_email`` (RFC 2606 reserved domains) rather than ``email``, which
draws on live consumer domains; ``IP_ADDRESS`` uses RFC 1918 private space;
``PHONE`` uses :func:`_uk_drama_phone`. ``ADDRESS`` is the one entry with no
reserved range to draw from -- a generated address may coincide with a real
dwelling -- which is a further reason :data:`DEFAULT_POLICY` generalises
addresses instead.
"""

GENERALIZATIONS: dict[str, str] = {
    EntityLabel.PERSON.value: "a person",
    EntityLabel.ORG.value: "an organisation",
    EntityLabel.EMAIL.value: "an email address",
    EntityLabel.PHONE.value: "a phone number",
    EntityLabel.ADDRESS.value: "an address",
    EntityLabel.DATE_OF_BIRTH.value: "a date of birth",
    EntityLabel.DATE.value: "a date",
    EntityLabel.MEDICAL_CONDITION.value: "a medical condition",
    EntityLabel.FINANCIAL_AMOUNT.value: "a sum of money",
    EntityLabel.CREDIT_CARD.value: "a payment card number",
    EntityLabel.UK_NI_NUMBER.value: "a National Insurance number",
    EntityLabel.IBAN.value: "a bank account number",
    EntityLabel.PASSPORT.value: "a passport number",
    EntityLabel.IP_ADDRESS.value: "an IP address",
}
"""Category phrase each label generalises to. One entry per canonical label.

Each phrase is a true statement about any value of that label, which is the
whole constraint on the table: ``GENERALIZE`` promises a less specific *true*
value, so a phrase that could be false of some member of the class does not
belong here. ``ADDRESS`` is refined at runtime by :func:`_generalization_for`,
which upgrades it to "an address in the UK" when a postcode proves that.

A label with no entry cannot be generalised truthfully, so :func:`generalize`
redacts it instead rather than guessing a category for it.
"""

DEFAULT_POLICY: dict[str, ReformulationStrategy] = {
    # Structured credentials. An opaque placeholder is the only safe answer: a
    # surrogate would be a usable credential and a category phrase would still
    # leave the sentence asking about a card.
    EntityLabel.CREDIT_CARD.value: ReformulationStrategy.REDACT,
    EntityLabel.UK_NI_NUMBER.value: ReformulationStrategy.REDACT,
    EntityLabel.IBAN.value: ReformulationStrategy.REDACT,
    EntityLabel.PASSPORT.value: ReformulationStrategy.REDACT,
    EntityLabel.EMAIL.value: ReformulationStrategy.REDACT,
    EntityLabel.PHONE.value: ReformulationStrategy.REDACT,
    EntityLabel.IP_ADDRESS.value: ReformulationStrategy.REDACT,
    # Names. Pseudonyms keep the query readable and keep two distinct people
    # distinct, which placeholders also do but far less naturally.
    EntityLabel.PERSON.value: ReformulationStrategy.PSEUDONYMIZE,
    EntityLabel.ORG.value: ReformulationStrategy.PSEUDONYMIZE,
    # Quasi-identifiers and attributes. Generalisation keeps the sentence
    # meaningful while removing what narrows it to one person.
    EntityLabel.ADDRESS.value: ReformulationStrategy.GENERALIZE,
    EntityLabel.DATE_OF_BIRTH.value: ReformulationStrategy.GENERALIZE,
    EntityLabel.DATE.value: ReformulationStrategy.GENERALIZE,
    EntityLabel.MEDICAL_CONDITION.value: ReformulationStrategy.GENERALIZE,
    EntityLabel.FINANCIAL_AMOUNT.value: ReformulationStrategy.GENERALIZE,
}
"""Strategy chosen for each label when the caller names no other.

Privacy-first, and it costs utility: generalising ``MEDICAL_CONDITION`` to "a
medical condition" strips a clinical query of the thing it was asking about.
That is the intended default for a tool whose failure mode is disclosure, and
the interface exists so a user can override one span having seen its risk
contribution. :attr:`~ppassist.types.ReformulationStrategy.DP_NUMERIC` appears
nowhere in this table: it is opt-in, for the reasons in :func:`dp_numeric`.
"""

DEFAULT_UNKNOWN_STRATEGY = ReformulationStrategy.REDACT
"""Strategy for a label absent from the policy.

The same reasoning as :data:`ppassist.scoring.weights.DEFAULT_UNKNOWN_WEIGHT`,
one stage later. Detectors emit labels this project does not model -- Presidio
contributes ``URL``, ``NRP``, ``CRYPTO`` -- and the alternative default,
``KEEP``, would mean a detector could flag something real and the sanitizer
would pass it through untouched. Redaction is the direction of error a privacy
tool can afford.
"""


def _placeholder_token(entity_type: str) -> str:
    """Reduce a detector label to the identifier part of a placeholder.

    Any label may arrive here, including ones outside
    :class:`~ppassist.types.EntityLabel`, so the result is normalised rather
    than assumed well formed.
    """
    token = re.sub(r"[^A-Z0-9]+", "_", entity_type.upper()).strip("_")
    return token or "ENTITY"


def _laplace(rng: random.Random, scale: float) -> float:
    """Draw from a Laplace distribution centred on zero with the given scale.

    Inverse-transform sampled from one uniform, so a fixed ``rng`` gives a fixed
    draw. The magnitude of ``u`` is clamped just below one half because the
    inverse transform diverges at the endpoint.
    """
    if scale <= 0.0:
        return 0.0
    u = rng.random() - 0.5
    magnitude = min(abs(u), 0.5 - 1e-12)
    return -scale * math.copysign(1.0, u) * math.log1p(-2.0 * magnitude)


class ReformulationSession:
    """Per-session state that makes rewriting consistent and reversible.

    A session decides a replacement once per ``(label, original)`` pair and
    reuses it, which is what gives the two properties the pipeline depends on:
    the same person keeps the same pseudonym everywhere in the query, and every
    replacement can be traced back to exactly one original.

    Its lifetime is the caller's choice.
    :func:`ppassist.reformulation.sanitizer.sanitize` creates one per call, so
    consistency spans a single query; a
    :class:`~ppassist.reformulation.sanitizer.Sanitizer` holds one for its own
    lifetime, so a conversation can keep calling the same person ``Jane Doe``.

    Parameters
    ----------
    seed
        Seed for Faker and for numeric noise. Defaults to the configured global
        ``SEED``, so runs are reproducible.
    locale
        Faker locale for surrogates.
    dp_epsilon, dp_sensitivity
        Parameters of :func:`dp_numeric`. Default to the configured values.

    Attributes
    ----------
    mapping
        Replacement-to-original lookup accumulated so far. **Local only**: this
        holds the real sensitive values and must never be sent to a provider,
        logged remotely or returned by a public API endpoint.

    Examples
    --------
    >>> session = ReformulationSession(seed=42)
    >>> session.next_placeholder("EMAIL"), session.next_placeholder("EMAIL")
    ('[EMAIL_1]', '[EMAIL_2]')
    """

    def __init__(
        self,
        seed: int | None = None,
        locale: str = FAKER_LOCALE,
        dp_epsilon: float | None = None,
        dp_sensitivity: float | None = None,
    ) -> None:
        settings = get_settings()
        self.seed = settings.seed if seed is None else seed
        self.dp_epsilon = settings.dp_epsilon if dp_epsilon is None else dp_epsilon
        self.dp_sensitivity = settings.dp_sensitivity if dp_sensitivity is None else dp_sensitivity
        self.mapping: dict[str, str] = {}

        self._fake = Faker(locale)
        self._fake.seed_instance(self.seed)
        self._counters: dict[str, int] = {}
        self._assigned: dict[tuple[str, str], str] = {}
        self._taken: set[str] = set()
        self._reserved: list[str] = []

    @property
    def faker(self) -> Faker:
        """The seeded Faker instance backing every surrogate in this session."""
        return self._fake

    def reserve_text(self, text: str) -> None:
        """Forbid replacements that already occur in ``text``.

        A user may type ``[PERSON_1]`` themselves, and a surrogate that already
        appears in the query is ambiguous the moment the response comes back:
        re-hydration cannot tell the replacement from the coincidence. Calling
        this before sanitizing a query removes that whole class of confusion,
        and it is why placeholder numbering may skip an index.
        """
        self._reserved.append(text)

    def _is_free(self, candidate: str) -> bool:
        """Return whether a candidate replacement is unused and unambiguous."""
        if candidate in self._taken:
            return False
        return all(candidate not in reserved for reserved in self._reserved)

    def next_placeholder(self, entity_type: str) -> str:
        """Return the next unused placeholder for a label, e.g. ``[PERSON_2]``.

        Numbering is per label and per session, in order of first assignment, so
        the first person in the query is ``[PERSON_1]``. Indices that collide
        with reserved text are skipped rather than reused.
        """
        token = _placeholder_token(entity_type)
        while True:
            self._counters[token] = self._counters.get(token, 0) + 1
            candidate = PLACEHOLDER_TEMPLATE.format(token=token, index=self._counters[token])
            if self._is_free(candidate):
                return candidate

    def assign(
        self,
        entity_type: str,
        original: str,
        factory: Callable[[], str],
        *,
        attempts: int = 1,
        must_differ: bool = True,
    ) -> str:
        """Return this original's replacement, generating it on first sight.

        Parameters
        ----------
        entity_type
            Label of the span. Part of the identity of an original, so the same
            string read as a ``PERSON`` and as an ``ORG`` gets two replacements
            -- two different claims about the text deserve two answers.
        original
            The exact text being replaced.
        factory
            Produces a candidate replacement. Called at most ``attempts`` times.
        attempts
            How many candidates to try before falling back to a placeholder.
        must_differ
            Reject a candidate equal to the original. True for surrogates;
            **false for** :func:`dp_numeric`, because rejecting a draw for
            landing on the true value would bias the noise, which is the one
            thing a noise mechanism may not do.

        Returns
        -------
        str
            The replacement, recorded in :attr:`mapping`.
        """
        key = (entity_type, original)
        existing = self._assigned.get(key)
        if existing is not None:
            return existing

        replacement: str | None = None
        for _ in range(max(1, attempts)):
            candidate = factory()
            if self._is_free(candidate) and not (must_differ and candidate == original):
                replacement = candidate
                break
        if replacement is None:
            replacement = self.next_placeholder(entity_type)

        self._assigned[key] = replacement
        self._taken.add(replacement)
        self.mapping[replacement] = original
        return replacement

    def noise_rng(self, entity_type: str, original: str) -> random.Random:
        """Return the noise source for one numeric value.

        Seeded from the value itself rather than drawn from a running stream, so
        the same number perturbs identically however many times it occurs and in
        whatever order the spans arrive. Two consequences are worth stating: a
        repeated value cannot be de-noised by averaging its occurrences, and
        equal values remain equal after perturbation, which leaks equality
        exactly as pseudonymisation does.
        """
        material = f"{self.seed}:{entity_type}:{original}".encode()
        return random.Random(int.from_bytes(hashlib.sha256(material).digest(), "big"))


def _generalization_for(span: Span) -> str | None:
    """Return the truthful category phrase for a span, or ``None`` if there is none.

    ``ADDRESS`` is the only label whose phrase depends on the value: claiming a
    UK address requires seeing a UK postcode, so an address without one
    generalises to the weaker but still true "an address".
    """
    if span.entity_type == EntityLabel.ADDRESS.value:
        if _UK_POSTCODE_HINT.search(span.text):
            return "an address in the UK"
        return GENERALIZATIONS[EntityLabel.ADDRESS.value]
    return GENERALIZATIONS.get(span.entity_type)


def redact(span: Span, session: ReformulationSession) -> Reformulation:
    """Replace a span with a typed, numbered placeholder.

    The strongest of the strategies and the fallback for the others: nothing of
    the original survives except its label, and the mapping restores it exactly.

    Parameters
    ----------
    span
        The span to rewrite.
    session
        Session supplying placeholder numbering and collecting the mapping.

    Returns
    -------
    Reformulation
        With :attr:`~ppassist.types.Reformulation.mapping` carrying one entry.

    Examples
    --------
    >>> span = Span(text="ada@example.com", start=0, end=15, entity_type="EMAIL",
    ...             detector="pattern", confidence=0.95)
    >>> reformulation = redact(span, ReformulationSession(seed=42))
    >>> reformulation.replacement, reformulation.mapping
    ('[EMAIL_1]', {'[EMAIL_1]': 'ada@example.com'})
    """
    replacement = session.assign(
        span.entity_type,
        span.text,
        lambda: session.next_placeholder(span.entity_type),
    )
    return Reformulation(
        strategy=ReformulationStrategy.REDACT,
        original_span=span,
        replacement=replacement,
        mapping={replacement: span.text},
    )


def pseudonymize(span: Span, session: ReformulationSession) -> Reformulation:
    """Replace a span with a realistic surrogate of the same kind.

    Preserves readability and, more importantly, *distinctness*: two people in
    one query stay two people, so the model's answer can still tell them apart.

    Falls back to :func:`redact` for any label without an entry in
    :data:`PSEUDONYM_PROVIDERS` -- structured credentials, where a surrogate
    would be a usable credential, and semantic attributes, where a surrogate
    would silently change the question. See the module docstring.

    Parameters
    ----------
    span
        The span to rewrite.
    session
        Session supplying the seeded Faker and collecting the mapping.

    Returns
    -------
    Reformulation
        Strategy ``PSEUDONYMIZE`` when a surrogate was generated, ``REDACT``
        when the label has no provider. The recorded strategy is what actually
        happened, never what was requested.

    Examples
    --------
    A surrogate is stable within a session and differs from the original:

    >>> span = Span(text="Amy Fletcher", start=0, end=12, entity_type="PERSON",
    ...             detector="presidio", confidence=0.85)
    >>> session = ReformulationSession(seed=42)
    >>> first = pseudonymize(span, session).replacement
    >>> first == pseudonymize(span, session).replacement, first == span.text
    (True, False)

    A card number is redacted instead, because a fake card number is somebody's:

    >>> card = Span(text="4111111111111111", start=0, end=16,
    ...             entity_type="CREDIT_CARD", detector="pattern", confidence=0.97)
    >>> pseudonymize(card, session).strategy
    <ReformulationStrategy.REDACT: 'redact'>
    """
    provider = PSEUDONYM_PROVIDERS.get(span.entity_type)
    if provider is None:
        return redact(span, session)

    replacement = session.assign(
        span.entity_type,
        span.text,
        lambda: provider(session.faker),
        attempts=MAX_PSEUDONYM_ATTEMPTS,
    )
    return Reformulation(
        strategy=ReformulationStrategy.PSEUDONYMIZE,
        original_span=span,
        replacement=replacement,
        mapping={replacement: span.text},
    )


def generalize(span: Span, session: ReformulationSession) -> Reformulation:
    """Replace a span with a less specific statement that is still true.

    Contributes **no mapping entry**. "a person" identifies no person, so there
    is nothing to restore and pretending otherwise would let re-hydration put
    one original where any of several belong. Irreversibility is the strategy.

    Falls back to :func:`redact` for a label with no entry in
    :data:`GENERALIZATIONS`, since inventing a category for an unmodelled label
    would be asserting something about a value nothing has classified.

    Parameters
    ----------
    span
        The span to rewrite.
    session
        Used only by the redaction fallback.

    Returns
    -------
    Reformulation
        Strategy ``GENERALIZE`` with an empty mapping, or ``REDACT``.

    Examples
    --------
    >>> session = ReformulationSession(seed=42)
    >>> span = Span(text="Amy Fletcher", start=0, end=12, entity_type="PERSON",
    ...             detector="presidio", confidence=0.85)
    >>> generalize(span, session).replacement
    'a person'

    The address phrasing follows the evidence:

    >>> uk = Span(text="Flat 8, Dixon Fork, Leeds LS1 4AB", start=0, end=33,
    ...           entity_type="ADDRESS", detector="address", confidence=0.85)
    >>> generalize(uk, session).replacement
    'an address in the UK'
    """
    phrase = _generalization_for(span)
    if phrase is None:
        return redact(span, session)
    return Reformulation(
        strategy=ReformulationStrategy.GENERALIZE,
        original_span=span,
        replacement=phrase,
    )


def dp_numeric(span: Span, session: ReformulationSession) -> Reformulation:
    """Replace a number with itself plus calibrated Laplace noise.

    .. warning::
       **No formal differential-privacy guarantee is claimed, and none holds.**
       The name describes the mechanism -- Laplace noise at scale
       ``sensitivity / epsilon`` -- not a proven property of the output. Three
       reasons, each sufficient on its own:

       1. Differential privacy is defined over a *query on a dataset* of
          neighbouring records. A number sitting in one user's sentence is not
          that, so there is no neighbouring-dataset relation for the guarantee
          to quantify over.
       2. The guarantee needs a bounded sensitivity. An arbitrary number in free
          text is unbounded, so :attr:`~ppassist.config.Settings.dp_sensitivity`
          is an *assumption the operator declares*, not a derived quantity. At
          the default of 1.0 the perturbation on a five-figure salary is
          invisible, which is the honest demonstration of the problem rather
          than a bug.
       3. Nothing here tracks a privacy budget. Repeated queries compose, and
          this module does not count them.

    What it does offer is a bounded, disclosed perturbation that preserves
    magnitude, which is the one thing generalisation to "a sum of money"
    destroys. Use it when the answer depends on roughly how large a number is,
    say so in any write-up, and do not call the result differentially private.

    Falls back to :func:`redact` when the span holds no parseable number, and
    when the perturbed value collides with a replacement already in use.

    Parameters
    ----------
    span
        The span to rewrite. Its number may carry a currency symbol, thousands
        separators and surrounding words; all are preserved.
    session
        Supplies the value-seeded noise source and the epsilon and sensitivity
        in force.

    Returns
    -------
    Reformulation
        Strategy ``DP_NUMERIC``, with a mapping entry restoring the true value
        locally, or ``REDACT`` on either fallback.

    Examples
    --------
    >>> span = Span(text="£1,250.00", start=0, end=9, entity_type="FINANCIAL_AMOUNT",
    ...             detector="pattern", confidence=0.9)
    >>> session = ReformulationSession(seed=42, dp_epsilon=0.05, dp_sensitivity=100.0)
    >>> perturbed = dp_numeric(span, session).replacement
    >>> perturbed.startswith("£"), perturbed == span.text
    (True, False)

    The same value always perturbs the same way, so repetition cannot average
    the noise away:

    >>> dp_numeric(span, ReformulationSession(seed=42, dp_epsilon=0.05,
    ...                                       dp_sensitivity=100.0)).replacement == perturbed
    True
    """
    match = _NUMBER_RE.search(span.text)
    if match is None:
        return redact(span, session)

    integer = match.group("integer")
    fraction = match.group("fraction")
    value = float(integer.replace(",", "") + ("." + fraction if fraction else ""))
    decimals = len(fraction) if fraction else 0

    scale = session.dp_sensitivity / session.dp_epsilon
    noisy = value + _laplace(session.noise_rng(span.entity_type, span.text), scale)
    grouping = "," if "," in integer else ""
    rendered = f"{noisy:{grouping}.{decimals}f}"
    candidate = span.text[: match.start()] + rendered + span.text[match.end() :]

    replacement = session.assign(
        span.entity_type,
        span.text,
        lambda: candidate,
        must_differ=False,
    )
    if replacement != candidate:
        # ``assign`` fell back to a placeholder because the perturbed value was
        # already spoken for by another original. Report what happened.
        return Reformulation(
            strategy=ReformulationStrategy.REDACT,
            original_span=span,
            replacement=replacement,
            mapping={replacement: span.text},
        )
    return Reformulation(
        strategy=ReformulationStrategy.DP_NUMERIC,
        original_span=span,
        replacement=replacement,
        mapping={replacement: span.text},
    )


def remove(span: Span, _session: ReformulationSession) -> Reformulation:
    """Delete a span, keeping the text around it.

    Contributes no mapping entry, for the same reason as :func:`generalize`:
    there is no token in the sanitized query for a restored value to go back
    into. Leaves the sentence ungrammatical more often than the other
    strategies, which is why it is not a default anywhere.

    Parameters
    ----------
    span
        The span to delete.
    _session
        Unused; present so every strategy shares one signature.

    Returns
    -------
    Reformulation
        Strategy ``REMOVE`` with an empty replacement.
    """
    return Reformulation(
        strategy=ReformulationStrategy.REMOVE,
        original_span=span,
        replacement="",
    )


def keep(span: Span, _session: ReformulationSession) -> Reformulation:
    """Leave a span exactly as it is, and record that this was a decision.

    A kept span is a deliberate disclosure. Recording it as a reformulation
    rather than by omission is what lets the interface show it, the logging
    store count it, and the evaluation report how often users overrode the
    policy -- none of which is possible if "no action" leaves no trace.

    Parameters
    ----------
    span
        The span to leave alone.
    _session
        Unused; present so every strategy shares one signature.

    Returns
    -------
    Reformulation
        Strategy ``KEEP``, replacement equal to the original text, no mapping.
    """
    return Reformulation(
        strategy=ReformulationStrategy.KEEP,
        original_span=span,
        replacement=span.text,
    )


StrategyFn = Callable[[Span, ReformulationSession], Reformulation]
"""Signature every strategy shares: span and session in, reformulation out."""

STRATEGIES: dict[ReformulationStrategy, StrategyFn] = {
    ReformulationStrategy.REDACT: redact,
    ReformulationStrategy.PSEUDONYMIZE: pseudonymize,
    ReformulationStrategy.GENERALIZE: generalize,
    ReformulationStrategy.DP_NUMERIC: dp_numeric,
    ReformulationStrategy.REMOVE: remove,
    ReformulationStrategy.KEEP: keep,
}
"""Dispatch table, complete over :class:`~ppassist.types.ReformulationStrategy`.

Completeness is pinned by a test, so adding a strategy to the enum without
implementing it fails the suite rather than raising at the first query that
selects it.
"""


def strategy_for(
    entity_type: str,
    policy: dict[str, ReformulationStrategy] | None = None,
) -> ReformulationStrategy:
    """Return the strategy a policy selects for a label.

    Parameters
    ----------
    entity_type
        Label as stamped on the span by whichever detector produced it.
    policy
        Label-to-strategy table. Defaults to :data:`DEFAULT_POLICY`.

    Returns
    -------
    ReformulationStrategy
        The policy's choice, or :data:`DEFAULT_UNKNOWN_STRATEGY` for a label the
        policy does not name.

    Examples
    --------
    >>> strategy_for("PERSON")
    <ReformulationStrategy.PSEUDONYMIZE: 'pseudonymize'>
    >>> strategy_for("CRYPTO")
    <ReformulationStrategy.REDACT: 'redact'>
    """
    table = DEFAULT_POLICY if policy is None else policy
    return table.get(entity_type, DEFAULT_UNKNOWN_STRATEGY)


def apply_strategy(
    span: Span,
    strategy: ReformulationStrategy,
    session: ReformulationSession,
) -> Reformulation:
    """Run one strategy against one span.

    Parameters
    ----------
    span
        The span to rewrite.
    strategy
        Which transformation to apply.
    session
        Session carrying surrogate consistency and the accumulating mapping.

    Returns
    -------
    Reformulation
        The result. Its :attr:`~ppassist.types.Reformulation.strategy` may
        differ from ``strategy`` when a safety fallback fired -- the field
        records what was done, not what was asked for.

    Raises
    ------
    KeyError
        If ``strategy`` has no implementation, which a test makes impossible.
    """
    return STRATEGIES[strategy](span, session)
