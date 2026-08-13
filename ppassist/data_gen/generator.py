"""Seeded generator for synthetic, span-labelled sensitive-data queries.

The generator produces natural-language queries of the kind a user might paste
into an LLM, with every sensitive value labelled by exact character offset. It
exists so that :mod:`ppassist.detection` can be benchmarked on precision and
recall, and :mod:`ppassist.scoring` on error against a known gold risk.

Offset correctness
------------------
Offsets are **computed during assembly, never searched for afterwards**. The
renderer walks a template, appends literal text and substituted values in
order, and records each value's start and end as it goes. Searching the
finished string with ``str.find`` would silently mislabel any value that occurs
more than once (two mentions of the same name, a surname that also appears
inside an email address), which would quietly corrupt the ground truth. The
invariant ``text[start:end] == value`` is additionally enforced by a validator
on :class:`SyntheticExample`, so a malformed example cannot be constructed.

Template slots
--------------
Slots are ``str.format`` fields with a case convention:

``{PERSON}``, ``{CREDIT_CARD}``
    UPPERCASE -- a sensitive value; produces a labelled span.
``{PERSON_2}``
    A trailing ``_<digit>`` selects a second, distinct value of the same type.
    Repeating ``{PERSON}`` instead reuses the same value, which is how a
    template mentions one person twice.
``{topic}``, ``{system}``
    lowercase -- benign filler drawn from a fixed vocabulary. Produces **no**
    span. Filler gives clean examples enough lexical variety to stay distinct
    without introducing anything sensitive.

Provenance
----------
All values are fabricated by Faker or by the local providers below. No real
personal data is used, and the medical vocabulary is a short curated list of
publicly known condition names, not a sample from any patient dataset.
"""

from __future__ import annotations

import random
from calendar import timegm
from collections.abc import Callable, Iterable
from datetime import date, datetime, timedelta
from enum import StrEnum
from string import Formatter

from faker import Faker

# ``change_year`` is the exact helper Faker's own ``date_of_birth`` uses to shift
# a reference date by whole years (handling 29 Feb). Reusing it -- rather than
# re-deriving the year arithmetic -- is what lets ``_date_of_birth`` reproduce the
# committed corpus byte-for-byte while anchoring to a fixed date instead of today.
from faker.providers.date_time import change_year
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ppassist.data_gen.risk_rubric import EntityType, compute_gold_risk

__all__ = [
    "DENSITY_MIX",
    "MEDICAL_CONDITIONS",
    "Density",
    "LabeledSpan",
    "SyntheticExample",
    "SyntheticQueryGenerator",
    "generate_dataset",
    "luhn_is_valid",
]

FAKER_LOCALE = "en_GB"
"""UK locale: the corpus assumes UK identifiers (NI numbers, GB IBANs, postcodes)."""


# --------------------------------------------------------------------------
# Data models
# --------------------------------------------------------------------------


class LabeledSpan(BaseModel):
    """Ground-truth annotation of one sensitive value.

    Distinct from :class:`ppassist.types.Span`, which is *detector output* and
    therefore carries ``detector`` and ``confidence``. Ground truth has neither:
    it is known, not predicted.

    Attributes
    ----------
    start
        Inclusive character offset into the example text.
    end
        Exclusive character offset into the example text.
    entity_type
        Which sensitive category the value belongs to.
    value
        The exact substring annotated, equal to ``text[start:end]``.
    """

    model_config = ConfigDict(frozen=True)

    start: int = Field(ge=0)
    end: int = Field(ge=0)
    entity_type: EntityType
    value: str

    @model_validator(mode="after")
    def _check_offsets(self) -> LabeledSpan:
        """Reject a span whose offsets cannot describe its own value."""
        if self.end <= self.start:
            msg = f"span end ({self.end}) must exceed start ({self.start})"
            raise ValueError(msg)
        if len(self.value) != self.end - self.start:
            msg = (
                f"value of length {len(self.value)} does not fit offset "
                f"window [{self.start}, {self.end})"
            )
            raise ValueError(msg)
        return self


class SyntheticExample(BaseModel):
    """One labelled synthetic query.

    Serialises via ``model_dump()`` to exactly the documented JSON shape::

        {"id": ..., "text": ..., "spans": [...], "gold_risk": ...}

    Attributes
    ----------
    id
        Stable identifier, unique within a split.
    text
        The query text as a user would type it.
    spans
        Labelled sensitive values, sorted by start offset. Empty for a clean
        example.
    gold_risk
        Ground-truth privacy risk in ``[0, 100]`` from
        :mod:`ppassist.data_gen.risk_rubric`.
    """

    id: str
    text: str
    spans: list[LabeledSpan] = Field(default_factory=list)
    gold_risk: float = Field(ge=0.0, le=100.0)

    @model_validator(mode="after")
    def _check_spans_index_text(self) -> SyntheticExample:
        """Enforce the corpus invariant that every span indexes its own value."""
        for span in self.spans:
            if span.end > len(self.text):
                msg = f"span [{span.start}, {span.end}) runs past text of length {len(self.text)}"
                raise ValueError(msg)
            actual = self.text[span.start : span.end]
            if actual != span.value:
                msg = (
                    f"span [{span.start}, {span.end}) indexes {actual!r} "
                    f"but is labelled {span.value!r}"
                )
                raise ValueError(msg)
        starts = [span.start for span in self.spans]
        if starts != sorted(starts):
            msg = "spans must be sorted by start offset"
            raise ValueError(msg)
        return self


class Density(StrEnum):
    """How many sensitive entities an example carries."""

    CLEAN = "clean"
    LIGHT = "light"
    MEDIUM = "medium"
    DENSE = "dense"


DENSITY_MIX: dict[Density, float] = {
    Density.CLEAN: 0.15,
    Density.LIGHT: 0.35,
    Density.MEDIUM: 0.30,
    Density.DENSE: 0.20,
}
"""Exact composition quotas per density band. Must sum to 1.0.

These are **quotas, not sampling probabilities**. A corpus of ``n`` examples
contains exactly ``round(n × mix)`` examples per band, allocated by the
largest-remainder method so the parts sum to ``n``.

The distinction matters. An earlier draft sampled the band independently per
example and de-duplicated afterwards; because the clean band draws on a much
smaller template space than the entity-bearing bands, collisions were rejected
disproportionately and the clean share silently decayed with corpus size --
measured at 12.0% for n=500 and 3.5% for n=8000 against a 15% target. A drifting
clean share would confound any false-positive-rate measured on clean text.
Quotas make the composition an exact, reproducible property of the corpus, and
a band that cannot fill its quota now fails loudly instead of quietly shrinking.
"""


# --------------------------------------------------------------------------
# Value providers
# --------------------------------------------------------------------------

MEDICAL_CONDITIONS: tuple[str, ...] = (
    "type 2 diabetes",
    "asthma",
    "hypertension",
    "rheumatoid arthritis",
    "coeliac disease",
    "epilepsy",
    "Crohn's disease",
    "hypothyroidism",
    "atrial fibrillation",
    "chronic migraine",
    "clinical depression",
    "generalised anxiety disorder",
)
"""Curated common condition names, authored for this corpus.

Deliberately short, generic and non-stigmatising where possible, and drawn from
general knowledge of common diagnoses -- **not** sampled from any real clinical
dataset.
"""

_ASCII_UPPER = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_NI_VALID_FIRST = tuple(c for c in _ASCII_UPPER if c not in "DFIQUV")
_NI_VALID_SECOND = tuple(c for c in _ASCII_UPPER if c not in "DFIOQUV")
_NI_INVALID_PREFIXES = frozenset({"BG", "GB", "NK", "KN", "TN", "NT", "ZZ"})
_NI_SUFFIXES = "ABCD"

_DOB_FORMATS = ("%d/%m/%Y", "%d %B %Y", "%Y-%m-%d", "%d-%m-%Y", "%d %b %Y")

DOB_REFERENCE_DATE = date(2026, 7, 22)
"""Fixed 'today' the age window in :func:`_date_of_birth` is measured back from.

Faker's ``date_of_birth`` anchors its age window to ``datetime.now()``, so with
the seed fixed the *age* is reproducible but the *absolute* date of birth drifts
by one day for every day that passes -- which broke the corpus's byte-for-byte
reproducibility (``CHANGELOG.md`` rule 4) once the clock moved past the build date.
Anchoring to a constant removes the wall clock from the generator entirely.

The value is the date the committed corpus was first built, chosen so the fix
reproduces ``data/synthetic_{train,test}.jsonl`` exactly rather than re-rolling
every date of birth. **Changing it re-rolls every DATE_OF_BIRTH value** (and only
those -- no other field depends on it), so it must not be changed without
regenerating the committed corpus and re-running the evaluations against it.
"""


def luhn_is_valid(number: str) -> bool:
    """Return whether a card number satisfies the Luhn checksum.

    Used to assert in tests that generated card numbers are structurally
    plausible, so a detector is not credited for rejecting malformed input.

    Parameters
    ----------
    number
        Card number; non-digit characters are ignored.

    Returns
    -------
    bool
        ``True`` if the Luhn check digit is correct.
    """
    digits = [int(char) for char in number if char.isdigit()]
    if not digits:
        return False
    total = 0
    for index, digit in enumerate(reversed(digits)):
        if index % 2 == 1:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return total % 10 == 0


def _uk_ni_number(fake: Faker, rng: random.Random) -> str:
    """Generate a format-valid UK National Insurance number.

    Faker's ``en_GB`` ``ssn()`` emits NI-shaped strings but does not honour the
    prefix restrictions -- it produced ``ZZ341928T`` during development, and
    both ``ZZ`` and the suffix ``T`` are invalid. The published format is
    implemented here instead: two prefix letters, six digits and a suffix
    letter ``A``-``D``, excluding letters and prefix pairs that HMRC does not
    issue.
    """
    while True:
        prefix = rng.choice(_NI_VALID_FIRST) + rng.choice(_NI_VALID_SECOND)
        if prefix not in _NI_INVALID_PREFIXES:
            break
    digits = f"{rng.randrange(1_000_000):06d}"
    suffix = rng.choice(_NI_SUFFIXES)
    # Both the compact and space-separated forms are in everyday use; varying
    # them stops a detector from over-fitting to one layout.
    if rng.random() < 0.3:
        return f"{prefix} {digits[:2]} {digits[2:4]} {digits[4:]} {suffix}"
    return f"{prefix}{digits}{suffix}"


def _uk_passport(fake: Faker, rng: random.Random) -> str:
    """Generate a nine-digit UK passport number."""
    return f"{rng.randrange(1_000_000_000):09d}"


def _address(fake: Faker, rng: random.Random) -> str:
    """Generate a single-line UK address.

    Faker's ``street_address()`` embeds newlines for flats and building names;
    those are flattened to commas so the address sits inside a sentence and
    offsets stay easy to reason about.
    """
    street = fake.street_address().replace("\n", ", ")
    return f"{street}, {fake.city()} {fake.postcode()}"


def _date_of_birth(fake: Faker, rng: random.Random) -> str:
    """Generate a date of birth in one of several written formats.

    This mirrors Faker's ``date_of_birth(minimum_age=18, maximum_age=88)`` -- the
    same seeded draw between the same age bounds -- but removes the two things in
    Faker's own implementation that make the result depend on something other than
    the seed:

    **The wall clock.** Faker anchors its age window to ``datetime.now()``, so with
    the seed fixed the *age* is reproducible but the *absolute* date drifts by a day
    for every day that passes. The window is measured back from
    :data:`DOB_REFERENCE_DATE` instead.

    **The operating system.** Faker's ``date_time_ad`` draws its timestamp through
    ``_rand_seconds``, which the library defines *twice* and selects between with
    ``platform.system() == "Windows"``: ``random.randint`` on Windows,
    ``random.uniform`` everywhere else. The two consume the Mersenne Twister
    differently, so an identical seed yields a different date -- and, because
    :meth:`SyntheticQueryGenerator.generate` rejects duplicate texts and retries,
    one differing value cascades into different template choices for the rest of the
    corpus. Regenerating the committed corpus on Windows rewrote 241 of its 500
    rows for this reason alone. The draw is therefore performed here, in the one
    form the committed corpus was built with (``uniform``, i.e. Faker's non-Windows
    branch), rather than delegated to a helper whose behaviour is a property of the
    host. Everything else -- ``change_year``, the UTC ``timegm`` conversion and the
    epoch arithmetic -- matches ``date_time_ad`` exactly, which is what keeps the
    output byte-identical to ``data/synthetic_{train,test}.jsonl``.

    Do not "simplify" this back to ``fake.date_time_ad``: it reintroduces the
    platform branch and silently makes the corpus unreproducible off macOS/Linux.
    """
    start_date = change_year(DOB_REFERENCE_DATE, -(88 + 1))
    end_date = change_year(DOB_REFERENCE_DATE, -18)
    # timegm treats the tuple as UTC, so this is not affected by the host timezone.
    start_ts = timegm(start_date.timetuple())
    end_ts = timegm(end_date.timetuple())
    seconds = fake.random.uniform(start_ts, end_ts)
    born: date = (datetime(1970, 1, 1) + timedelta(seconds=seconds)).date()
    # Faker excludes the exclusive lower bound the same way; match it so a birth
    # date landing exactly on the window edge maps identically.
    if born == start_date:
        born = born + timedelta(days=1)
    return born.strftime(rng.choice(_DOB_FORMATS))


def _financial_amount(fake: Faker, rng: random.Random) -> str:
    """Generate a sterling amount, occasionally written as a GBP code."""
    amount = rng.randrange(50, 250_000) + rng.choice([0.0, 0.5, 0.99, 0.25])
    if rng.random() < 0.2:
        return f"GBP {amount:,.2f}"
    if rng.random() < 0.3:
        return f"£{amount:,.0f}"
    return f"£{amount:,.2f}"


def _phone(fake: Faker, rng: random.Random) -> str:
    """Generate a UK phone number, sometimes in +44 international form."""
    number = fake.phone_number()
    if number.startswith("0") and rng.random() < 0.25:
        return f"+44 {number[1:]}"
    return number


_PROVIDERS: dict[EntityType, Callable[[Faker, random.Random], str]] = {
    EntityType.PERSON: lambda fake, rng: fake.name(),
    EntityType.EMAIL: lambda fake, rng: fake.email(),
    EntityType.PHONE: _phone,
    EntityType.CREDIT_CARD: lambda fake, rng: fake.credit_card_number(),
    EntityType.UK_NI_NUMBER: _uk_ni_number,
    EntityType.IBAN: lambda fake, rng: fake.iban(),
    EntityType.ADDRESS: _address,
    EntityType.DATE_OF_BIRTH: _date_of_birth,
    EntityType.MEDICAL_CONDITION: lambda fake, rng: rng.choice(MEDICAL_CONDITIONS),
    EntityType.FINANCIAL_AMOUNT: _financial_amount,
    EntityType.IP_ADDRESS: lambda fake, rng: fake.ipv4(),
    EntityType.PASSPORT: _uk_passport,
    EntityType.ORG: lambda fake, rng: fake.company(),
}

BENIGN_FILLERS: dict[str, tuple[str, ...]] = {
    "topic": (
        "quarterly reporting",
        "password rotation",
        "onboarding paperwork",
        "expense claims",
        "annual leave policy",
        "supplier invoicing",
        "data retention",
        "remote working",
        "meeting notes",
        "release planning",
        "customer feedback",
        "budget forecasting",
        "incident response",
        "accessibility testing",
        "supplier onboarding",
        "capacity planning",
        "change approval",
        "knowledge sharing",
    ),
    "system": (
        "the CRM",
        "the ticketing system",
        "the staff intranet",
        "the payroll portal",
        "the shared drive",
        "the reporting dashboard",
        "the document library",
        "the scheduling tool",
    ),
    "task": (
        "summarise",
        "draft an outline for",
        "explain",
        "write a checklist for",
        "suggest improvements to",
        "review",
        "propose a rollout plan for",
        "list the common pitfalls in",
    ),
}
"""Non-sensitive vocabulary for lowercase slots. Never produces a span."""


# --------------------------------------------------------------------------
# Templates
# --------------------------------------------------------------------------

TEMPLATES: dict[Density, tuple[str, ...]] = {
    # Clean templates carry no proper nouns at all, not merely no sensitive
    # values, so that a detector flagging anything here is unambiguously a false
    # positive. Most use two filler slots to keep the distinct-text space large
    # enough for the clean quota at realistic corpus sizes.
    Density.CLEAN: (
        "Can you {task} our {topic} process before we roll it out in {system}?",
        "What are the usual best practices for {topic} when using {system}?",
        "Please {task} a short summary of {topic} for a new starter.",
        "How should we structure documentation about {topic} in {system}?",
        "Write three bullet points explaining why {topic} matters to a small team.",
        "Draft a polite reminder about {topic}, with no names or personal details.",
        "What questions should I ask a vendor about {topic} and {system}?",
        "Give me a checklist for reviewing {topic} in {system} each month.",
        "Explain {topic} in plain English for a non-technical audience.",
        "Suggest a meeting agenda covering {topic} and the next steps for {system}.",
        "How do I export a report about {topic} from {system}?",
        "What is a sensible retention period for records about {topic}?",
        "Could you {task} the training material we use for {topic}?",
        "Compare two approaches to {topic} and recommend one for {system}.",
        "Turn our {topic} guidance into a one-page summary.",
        "What metrics would show whether {topic} is improving in {system}?",
        "Please {task} the risks we should consider around {topic}.",
        "Write a short FAQ about {topic} aimed at new users of {system}.",
    ),
    Density.LIGHT: (
        "Draft a reply to {EMAIL} about the {topic} request.",
        "Can you {task} the notes from my call with {PERSON}?",
        "Is {IP_ADDRESS} showing up in the access logs for {system}?",
        "Write a short reference letter for {PERSON}.",
        "Our supplier {ORG} is late again -- draft a firm but polite chaser.",
        "Please call the customer back on {PHONE} and log it in {system}.",
        "What does a charge of {FINANCIAL_AMOUNT} on the company card need as evidence?",
        "Summarise what {ORG} does, based on their public website.",
        "I need to send the {topic} pack to {EMAIL} and {EMAIL_2}.",
        "Book a follow-up with {PERSON} and add it to {system}.",
        "Draft an out-of-office mentioning that {PERSON} is covering.",
        "How do I block traffic from {IP_ADDRESS} at the firewall?",
        "Write a thank-you note to {PERSON} for helping with {topic}.",
        "Check whether the payment of {FINANCIAL_AMOUNT} to {ORG} cleared.",
    ),
    Density.MEDIUM: (
        "Please update the record for {PERSON} -- new address is {ADDRESS}.",
        "Customer {PERSON} (born {DATE_OF_BIRTH}) is asking about their {topic} case.",
        "Email {EMAIL} and copy {PHONE} into the case notes for {PERSON}.",
        "Refund {FINANCIAL_AMOUNT} to {PERSON} on card {CREDIT_CARD}.",
        "Set up a payroll record for {PERSON}, NI number {UK_NI_NUMBER}, at {ORG}.",
        "{PERSON} has been diagnosed with {MEDICAL_CONDITION}; draft a note to their manager.",
        "Transfer {FINANCIAL_AMOUNT} to {IBAN} and confirm receipt to {EMAIL}.",
        "Verify the passport {PASSPORT} held for {PERSON} before the trip.",
        "Add {PERSON} at {ADDRESS} to the mailing list for {topic}.",
        "Log a complaint from {PERSON}, contactable on {PHONE} or {EMAIL}.",
        "The account for {PERSON} at {ORG} shows a balance of {FINANCIAL_AMOUNT}.",
        "Draft a GP letter for {PERSON} explaining their {MEDICAL_CONDITION} review.",
        "Register {PERSON}, date of birth {DATE_OF_BIRTH}, for the {topic} session.",
        "Flag the login from {IP_ADDRESS} on the account belonging to {EMAIL}.",
    ),
    Density.DENSE: (
        "New starter: {PERSON}, born {DATE_OF_BIRTH}, living at {ADDRESS}, "
        "NI {UK_NI_NUMBER}, contactable on {EMAIL} and {PHONE}.",
        "Please process a refund of {FINANCIAL_AMOUNT} for {PERSON} "
        "(born {DATE_OF_BIRTH}, {ADDRESS}) to card {CREDIT_CARD}, and confirm to {EMAIL}.",
        "Patient {PERSON}, date of birth {DATE_OF_BIRTH}, address {ADDRESS}, "
        "has {MEDICAL_CONDITION} -- draft a referral letter to {ORG}.",
        "Onboarding pack for {PERSON} at {ORG}: NI {UK_NI_NUMBER}, "
        "passport {PASSPORT}, salary {FINANCIAL_AMOUNT}, email {EMAIL}.",
        "Fraud review: {PERSON} at {ADDRESS} disputes {FINANCIAL_AMOUNT} "
        "on card {CREDIT_CARD}; login came from {IP_ADDRESS}.",
        "Transfer {FINANCIAL_AMOUNT} from {IBAN} for {PERSON}, born {DATE_OF_BIRTH}, "
        "and notify {EMAIL} plus {PHONE}.",
        "Insurance claim for {PERSON} ({DATE_OF_BIRTH}) of {ADDRESS}: "
        "{MEDICAL_CONDITION}, claim value {FINANCIAL_AMOUNT}, adjuster {PERSON_2}.",
        "Please merge the duplicate records for {PERSON} and {PERSON_2} -- "
        "both at {ADDRESS}, emails {EMAIL} and {EMAIL_2}, phone {PHONE}.",
        "Visa application: {PERSON}, born {DATE_OF_BIRTH}, passport {PASSPORT}, "
        "address {ADDRESS}, sponsor {ORG}, fee {FINANCIAL_AMOUNT}.",
        "Escalation for {PERSON} at {ORG}: NI {UK_NI_NUMBER}, account {IBAN}, "
        "reachable on {PHONE}; last login {IP_ADDRESS}.",
    ),
}
"""Query templates grouped by how many sensitive entities they carry."""


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------


def _parse_field(field_name: str) -> tuple[EntityType | None, str]:
    """Resolve a template field to an entity type and a value-cache key.

    Parameters
    ----------
    field_name
        The raw field name from the template, e.g. ``PERSON``, ``PERSON_2`` or
        ``topic``.

    Returns
    -------
    tuple[EntityType | None, str]
        The entity type, or ``None`` for a benign lowercase filler slot, and
        the cache key that distinguishes ``PERSON`` from ``PERSON_2``.
    """
    if field_name.islower():
        return None, field_name
    base, separator, tail = field_name.rpartition("_")
    if separator and tail.isdigit():
        return EntityType(base), field_name
    return EntityType(field_name), field_name


def _render(
    template: str, fake: Faker, rng: random.Random
) -> tuple[str, list[LabeledSpan]]:
    """Fill a template, recording exact offsets as the text is assembled.

    Parameters
    ----------
    template
        Template string containing ``{FIELD}`` slots.
    fake
        Seeded Faker instance supplying sensitive values.
    rng
        Seeded RNG supplying benign filler and provider-level variation.

    Returns
    -------
    tuple[str, list[LabeledSpan]]
        The rendered text and its labelled spans, sorted by start offset.
    """
    parts: list[str] = []
    spans: list[LabeledSpan] = []
    values: dict[str, str] = {}
    cursor = 0

    for literal, field_name, _spec, _conversion in Formatter().parse(template):
        if literal:
            parts.append(literal)
            cursor += len(literal)
        if field_name is None:
            continue

        entity_type, key = _parse_field(field_name)
        if key not in values:
            values[key] = (
                rng.choice(BENIGN_FILLERS[key])
                if entity_type is None
                else _PROVIDERS[entity_type](fake, rng)
            )
        value = values[key]

        start = cursor
        parts.append(value)
        cursor += len(value)
        if entity_type is not None:
            spans.append(
                LabeledSpan(start=start, end=cursor, entity_type=entity_type, value=value)
            )

    return "".join(parts), spans


class SyntheticQueryGenerator:
    """Deterministic generator of labelled synthetic queries.

    Two generators built with the same ``seed`` and ``id_prefix`` emit byte-for-
    byte identical output, which is what makes the evaluation reproducible.

    Parameters
    ----------
    seed
        Seed for both Faker and the template/provider RNG. Defaults to the
        configured global ``SEED``.
    id_prefix
        Prefix for generated example ids, typically the split name.

    Examples
    --------
    >>> generator = SyntheticQueryGenerator(seed=42, id_prefix="demo")
    >>> example = generator.generate(1)[0]
    >>> all(example.text[s.start : s.end] == s.value for s in example.spans)
    True
    """

    def __init__(self, seed: int | None = None, id_prefix: str = "syn") -> None:
        if seed is None:
            from ppassist.config import get_settings

            seed = get_settings().seed
        self.seed = seed
        self.id_prefix = id_prefix
        self._fake = Faker(FAKER_LOCALE)
        self._fake.seed_instance(seed)
        self._rng = random.Random(seed)

    @staticmethod
    def quotas(count: int) -> dict[Density, int]:
        """Allocate ``count`` examples across density bands by exact quota.

        Uses the largest-remainder method so the per-band counts always sum to
        ``count`` exactly, with ties broken by band order for determinism.

        Parameters
        ----------
        count
            Total number of examples to allocate.

        Returns
        -------
        dict[Density, int]
            Examples to generate per band, summing to ``count``.
        """
        exact = {density: count * share for density, share in DENSITY_MIX.items()}
        allocated = {density: int(value) for density, value in exact.items()}
        shortfall = count - sum(allocated.values())
        order = sorted(
            DENSITY_MIX,
            key=lambda density: (
                -(exact[density] - allocated[density]),
                list(DENSITY_MIX).index(density),
            ),
        )
        for density in order[:shortfall]:
            allocated[density] += 1
        return allocated

    def _render_band(self, density: Density) -> tuple[str, list[LabeledSpan]]:
        """Render one example from a given density band."""
        template = self._rng.choice(TEMPLATES[density])
        return _render(template, self._fake, self._rng)

    def generate(
        self, count: int, exclude_texts: Iterable[str] | None = None
    ) -> list[SyntheticExample]:
        """Generate ``count`` examples with distinct texts and an exact density mix.

        Parameters
        ----------
        count
            How many examples to produce.
        exclude_texts
            Texts that must not appear in the output, used to keep a test split
            disjoint from train.

        Returns
        -------
        list[SyntheticExample]
            Exactly ``count`` examples, all with distinct ``text``, composed
            according to :data:`DENSITY_MIX` and shuffled deterministically so
            the bands are interleaved rather than grouped.

        Raises
        ------
        ValueError
            If ``count`` is negative.
        RuntimeError
            If a band's template space is too small to fill its quota. Raised
            rather than returning a short or differently composed corpus, so
            the caller never silently receives something other than what the
            mix specifies.
        """
        if count < 0:
            msg = f"count must be non-negative, got {count}"
            raise ValueError(msg)
        if count == 0:
            return []

        seen: set[str] = set(exclude_texts or ())
        rendered: list[tuple[str, list[LabeledSpan]]] = []

        for density, quota in self.quotas(count).items():
            produced = 0
            attempts = 0
            max_attempts = max(200, quota * 50)
            while produced < quota:
                if attempts >= max_attempts:
                    msg = (
                        f"exhausted {max_attempts} attempts filling the {density.value!r} "
                        f"band: produced {produced} of {quota}. Its template space is too "
                        f"small for this corpus size -- add templates or filler values."
                    )
                    raise RuntimeError(msg)
                attempts += 1
                text, spans = self._render_band(density)
                if text in seen:
                    continue
                seen.add(text)
                rendered.append((text, spans))
                produced += 1

        self._rng.shuffle(rendered)
        return [
            SyntheticExample(
                id=f"{self.id_prefix}-{index:05d}",
                text=text,
                spans=spans,
                gold_risk=compute_gold_risk([span.entity_type for span in spans]),
            )
            for index, (text, spans) in enumerate(rendered, start=1)
        ]


def generate_dataset(
    count: int,
    seed: int | None = None,
    id_prefix: str = "syn",
    exclude_texts: Iterable[str] | None = None,
) -> list[SyntheticExample]:
    """Generate a labelled synthetic dataset in one call.

    Parameters
    ----------
    count
        Number of examples to produce.
    seed
        Seed for reproducibility; defaults to the configured global ``SEED``.
    id_prefix
        Prefix for example ids, typically the split name.
    exclude_texts
        Texts to avoid, used to keep splits disjoint.

    Returns
    -------
    list[SyntheticExample]
        The generated examples.
    """
    generator = SyntheticQueryGenerator(seed=seed, id_prefix=id_prefix)
    return generator.generate(count, exclude_texts=exclude_texts)
