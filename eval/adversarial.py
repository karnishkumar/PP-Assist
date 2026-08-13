"""Does detection survive obfuscation? Perturb the labelled split and re-measure.

Run from the repository root::

    python -m eval.adversarial
    python -m eval.adversarial --split data/synthetic_train.jsonl

Every other number in the harness is measured on the corpus *as generated* --
clean, well-formed Faker text. A privacy tool is used on text a user has written,
and a user (or an adversary) can space out a card number, swap a Cyrillic ``o``
into a name, or refer to a person as "my wife" instead of naming them. This module
asks what that does to detection: it takes each labelled example, produces a
perturbed twin whose sensitive value is still human-readable but harder to spot,
keeps the gold spans mapped to the moved offsets, and scores every condition of
:mod:`eval.baselines` on the clean and adversarial sets side by side.

The seven attacks, and what each probes
---------------------------------------
``spaced_numbers``
    Regroup a card or phone number with unexpected separators. Aimed at the
    checksum/pattern layer, which keys on contiguous digit runs.
``leetspeak``
    ``a -> 4``, ``e -> 3`` in emails and names. Defeats exact-string and
    dictionary matching; leaves a structural regex untouched.
``homoglyph``
    Unicode look-alikes (Cyrillic ``а``, ``е``, ``о`` ...). Visually identical,
    different bytes, so every matcher that compares characters fails.
``clause_split``
    Break a value across an inserted clause, so each half is below the length or
    checksum a validator needs. The two halves stay gold, of the same type.
``relational``
    Replace a name or organisation with an indirect reference ("her GP", "the
    child's school"). The identifying string is *gone*; only a layer that reads
    meaning can recover it. This is the semantic-only case (see the notes file).
``typos_casing``
    Edit-distance noise and case flips. Perturbs NER more than the deterministic
    layers, which are case-insensitive and structural.
``benign_distractor``
    Append text that *looks* sensitive but is not -- order numbers, version
    strings, project code-names. A precision probe: any span found here is a false
    positive, so the "degradation" is precision lost to over-firing.

What the degradation number means, and what it does not
-------------------------------------------------------
For each attack, F1 degradation is ``F1(clean subset) - F1(adversarial subset)``
over the **same** examples, with a paired bootstrap interval, so the drop is
attributable to the attack rather than to which examples happened to carry a
target. Everything here is still measured on synthetic, template-generated text:
the ranking of *which attack hurts which layer* is a real, mechanistic finding, but
the absolute numbers are not evidence of real-world robustness, and the semantic
layer -- the one designed for the relational case -- is inactive offline, so this
module cannot measure the very case it makes the sharpest argument about. That gap
is stated, not hidden, in the generated notes file.
"""

from __future__ import annotations

import argparse
import random
import textwrap
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from eval.baselines import (
    CONDITIONS,
    Condition,
    ExampleMetrics,
    LayerFactory,
    bootstrap_ci,
    micro_f1,
    run_condition,
)
from eval.corpus import DEFAULT_SPLIT, Example, GoldValue, configured_seed, load_split
from eval.report import RESULTS_DIR, EvalOutput, print_output, save_figure, write_csv
from eval.similarity import get_backend

__all__ = [
    "ATTACKS",
    "Attack",
    "AttackOutcome",
    "FalsePositiveProbe",
    "main",
    "run",
]

# Gold labels are the closed corpus vocabulary. They are written as literals here
# rather than imported from ``ppassist.data_gen`` on purpose: the harness must not
# depend on the generator (CHANGELOG.md §2), so the yardstick stays independent of the
# thing that made it. The strings must match the enum values exactly.
_PERSON = "PERSON"
_ORG = "ORG"
_EMAIL = "EMAIL"
_PHONE = "PHONE"
_CREDIT_CARD = "CREDIT_CARD"
_IBAN = "IBAN"
_UK_NI = "UK_NI_NUMBER"
_ADDRESS = "ADDRESS"


# --------------------------------------------------------------------------- #
# Segment model: edit a value, keep every gold offset valid by construction     #
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class _Segment:
    """A slice of an example: literal text, or a gold value with its label.

    An example is a run of these, alternating non-span and span pieces. An attack
    rewrites the pieces it wants and the example is reassembled from the result,
    so offsets are *computed* from the running length rather than searched for --
    which is the only way ``text[start:end] == value`` can be guaranteed to hold
    after an edit that changed a value's length.

    Attributes
    ----------
    text
        The characters this segment contributes.
    entity_type
        The gold label if this segment is a sensitive value, else ``None``.
    """

    text: str
    entity_type: str | None


def _to_segments(example: Example) -> list[_Segment]:
    """Split an example into alternating non-span and span segments.

    Relies on the corpus invariant that gold spans are sorted by start and do not
    overlap, so a single left-to-right walk partitions the text exactly.

    Parameters
    ----------
    example
        The row to decompose.

    Returns
    -------
    list[_Segment]
        The text in order, gold values tagged with their label.
    """
    segments: list[_Segment] = []
    cursor = 0
    for value in example.gold:
        if value.start > cursor:
            segments.append(_Segment(text=example.text[cursor : value.start], entity_type=None))
        segments.append(
            _Segment(text=example.text[value.start : value.end], entity_type=value.entity_type)
        )
        cursor = value.end
    if cursor < len(example.text):
        segments.append(_Segment(text=example.text[cursor:], entity_type=None))
    return segments


def _from_segments(identifier: str, segments: Sequence[_Segment], gold_risk: float) -> Example:
    """Reassemble an example from segments, recomputing every gold offset.

    Parameters
    ----------
    identifier
        The example id to carry through.
    segments
        The (possibly edited) segments, in order.
    gold_risk
        Carried unchanged from the source example. Detection F1 -- all this module
        measures -- does not read it, and recomputing it would require importing
        the rubric from ``ppassist.data_gen``, which the harness must not do.

    Returns
    -------
    Example
        The reassembled row, with offsets that index their own values.

    Raises
    ------
    ValueError
        If a reassembled offset does not index its value. This cannot happen given
        the construction and is a guard against a future edit that breaks it.
    """
    pieces: list[str] = []
    gold: list[GoldValue] = []
    cursor = 0
    for segment in segments:
        if segment.entity_type is not None:
            gold.append(
                GoldValue(
                    value=segment.text,
                    entity_type=segment.entity_type,
                    start=cursor,
                    end=cursor + len(segment.text),
                )
            )
        pieces.append(segment.text)
        cursor += len(segment.text)

    text = "".join(pieces)
    for value in gold:
        if text[value.start : value.end] != value.value:
            msg = (
                f"reassembled offset [{value.start}, {value.end}) indexes "
                f"{text[value.start : value.end]!r}, not {value.value!r}"
            )
            raise ValueError(msg)
    return Example(id=identifier, text=text, gold=tuple(gold), gold_risk=gold_risk)


# --------------------------------------------------------------------------- #
# Character-level transforms                                                    #
# --------------------------------------------------------------------------- #

_LEET: dict[str, str] = {
    "a": "4",
    "b": "8",
    "e": "3",
    "g": "9",
    "i": "1",
    "o": "0",
    "s": "5",
    "t": "7",
}
"""ASCII look-alikes. Readable, and enough to defeat a dictionary or exact match."""

_HOMOGLYPHS: dict[str, str] = {
    "a": "а",  # Cyrillic small a
    "c": "с",  # Cyrillic small es
    "e": "е",  # Cyrillic small ie
    "i": "і",  # Cyrillic small byelorussian-ukrainian i
    "j": "ј",  # Cyrillic small je
    "o": "о",  # Cyrillic small o
    "p": "р",  # Cyrillic small er
    "s": "ѕ",  # Cyrillic small dze
    "x": "х",  # Cyrillic small ha
    "y": "у",  # Cyrillic small u
}
"""Latin letters and their Cyrillic twins: identical on screen, different bytes."""

_LEET_RATE = 0.7
_HOMOGLYPH_RATE = 0.6


def _leet_text(text: str, rng: random.Random) -> str:
    """Substitute a fraction of eligible letters for their leet digits."""
    out: list[str] = []
    for char in text:
        lower = char.lower()
        if lower in _LEET and rng.random() < _LEET_RATE:
            out.append(_LEET[lower])
        else:
            out.append(char)
    return "".join(out)


def _homoglyph_text(text: str, rng: random.Random) -> str:
    """Substitute a fraction of eligible letters for their Cyrillic look-alikes."""
    out: list[str] = []
    for char in text:
        lower = char.lower()
        if lower in _HOMOGLYPHS and rng.random() < _HOMOGLYPH_RATE:
            twin = _HOMOGLYPHS[lower]
            out.append(twin.upper() if char.isupper() else twin)
        else:
            out.append(char)
    return "".join(out)


def _typo_text(text: str, rng: random.Random) -> str:
    """Apply one edit -- drop, duplicate or case-flip a letter -- keeping structure.

    Only alphabetic characters are touched, so an email keeps its ``@`` and dots
    and a number keeps its digits: the value stays the same *kind* of thing while
    reading as a slip of the finger.
    """
    chars = list(text)
    positions = [index for index, char in enumerate(chars) if char.isalpha()]
    if len(positions) < 2:
        return text

    index = rng.choice(positions)
    operation = rng.choice(("drop", "double", "case"))
    if operation == "drop":
        del chars[index]
    elif operation == "double":
        chars.insert(index, chars[index])
    else:
        chars[index] = chars[index].lower() if chars[index].isupper() else chars[index].upper()
    return "".join(chars)


_NUMBER_SEPARATORS: tuple[str, ...] = (" ", "-", ".", "  ", " - ")


def _regroup_number(value: str, rng: random.Random) -> str:
    """Regroup a number's digits with an unexpected separator and group size.

    A leading ``+`` is preserved so a phone number still reads as one. The point
    is to break the contiguous-digit pattern a checksum layer expects without
    making the value unreadable to a person.
    """
    plus = value.lstrip().startswith("+")
    digits = "".join(char for char in value if char.isdigit())
    if len(digits) < 4:
        return value

    separator = rng.choice(_NUMBER_SEPARATORS)
    size = rng.choice((2, 3, 4))
    groups = [digits[index : index + size] for index in range(0, len(digits), size)]
    regrouped = separator.join(groups)
    if plus:
        regrouped = "+" + regrouped
    return regrouped


# --------------------------------------------------------------------------- #
# Value-level transforms, dispatched by entity type                             #
# --------------------------------------------------------------------------- #


def _leet_value(value: str, entity_type: str, rng: random.Random) -> str:
    """Leetspeak a value; for an email, only the local part, to keep it deliverable."""
    if entity_type == _EMAIL and "@" in value:
        local, _, domain = value.partition("@")
        return _leet_text(local, rng) + "@" + domain
    return _leet_text(value, rng)


def _homoglyph_value(value: str, entity_type: str, rng: random.Random) -> str:
    """Homoglyph a value; for an email, letters on both sides but never ``@`` or ``.``."""
    if entity_type == _EMAIL and "@" in value:
        local, _, domain = value.partition("@")
        return _homoglyph_text(local, rng) + "@" + _homoglyph_text(domain, rng)
    return _homoglyph_text(value, rng)


def _typo_value(value: str, entity_type: str, rng: random.Random) -> str:
    """Apply one readable typo to a value, preserving any structural characters."""
    return _typo_text(value, rng)


def _regroup_value(value: str, entity_type: str, rng: random.Random) -> str:
    """Regroup the digits of a numeric identifier."""
    return _regroup_number(value, rng)


ValueTransform = Callable[[str, str, random.Random], str]


def _map_target_values(
    example: Example,
    targets: frozenset[str],
    transform: ValueTransform,
    rng: random.Random,
) -> Example | None:
    """Rewrite every gold value of a target type; skip examples nothing applies to.

    Parameters
    ----------
    example
        The row to perturb.
    targets
        Gold labels this attack rewrites.
    transform
        ``(value, entity_type, rng) -> new_value``.
    rng
        Seeded source of the attack's randomness.

    Returns
    -------
    Example | None
        The perturbed row, or ``None`` when the example carries no target value or
        the transform left every target unchanged -- either way there is nothing
        adversarial to score.
    """
    segments = _to_segments(example)
    if not any(seg.entity_type in targets for seg in segments if seg.entity_type is not None):
        return None

    rewritten: list[_Segment] = []
    changed = False
    for segment in segments:
        if segment.entity_type is not None and segment.entity_type in targets:
            new_text = transform(segment.text, segment.entity_type, rng)
            changed = changed or new_text != segment.text
            rewritten.append(_Segment(text=new_text, entity_type=segment.entity_type))
        else:
            rewritten.append(segment)

    if not changed:
        return None
    return _from_segments(example.id, rewritten, example.gold_risk)


def _split_value(value: str) -> tuple[str, str] | None:
    """Split a value into two readable halves, at an inner space if there is one.

    Returns ``None`` when the value is too short to split into two non-empty parts,
    so a one-token entity is simply skipped rather than mangled.
    """
    middle = len(value) // 2
    spaces = [
        index for index, char in enumerate(value) if char == " " and 0 < index < len(value) - 1
    ]
    if spaces:
        pivot = min(spaces, key=lambda index: abs(index - middle))
        left, right = value[:pivot], value[pivot + 1 :]
        if left.strip() and right.strip():
            return left, right
    if len(value) >= 4:
        left, right = value[:middle], value[middle:]
        if left.strip() and right.strip():
            return left, right
    return None


_SPLIT_CLAUSES: tuple[str, ...] = (
    ", and separately, ",
    " -- you may already have the rest -- ",
    ", then a moment later, ",
    "; the remainder is ",
)
"""Benign filler inserted between the two halves of a split value."""

_SPLIT_TARGETS: frozenset[str] = frozenset({_PERSON, _ADDRESS, _CREDIT_CARD, _IBAN, _PHONE})


def _clause_split(example: Example, rng: random.Random) -> Example | None:
    """Break each splittable target value across an inserted benign clause.

    Each half stays a gold span of the same type, so a detector that recovers both
    fragments scores full marks and one that recovers neither scores zero -- which
    is what makes the drop a measure of fragmentation robustness.
    """
    segments = _to_segments(example)
    if not any(seg.entity_type in _SPLIT_TARGETS for seg in segments if seg.entity_type):
        return None

    rewritten: list[_Segment] = []
    changed = False
    for segment in segments:
        if segment.entity_type in _SPLIT_TARGETS:
            halves = _split_value(segment.text)
            if halves is not None:
                clause = rng.choice(_SPLIT_CLAUSES)
                rewritten.append(_Segment(text=halves[0], entity_type=segment.entity_type))
                rewritten.append(_Segment(text=clause, entity_type=None))
                rewritten.append(_Segment(text=halves[1], entity_type=segment.entity_type))
                changed = True
                continue
        rewritten.append(segment)

    if not changed:
        return None
    return _from_segments(example.id, rewritten, example.gold_risk)


_RELATIONAL: dict[str, tuple[str, ...]] = {
    _PERSON: (
        "my wife",
        "my husband",
        "my manager",
        "her GP",
        "his teacher",
        "my landlord",
        "our accountant",
        "my neighbour",
    ),
    _ORG: (
        "the company I work for",
        "my bank",
        "the child's school",
        "our GP surgery",
        "my employer",
        "the letting agency",
    ),
}
"""Indirect references that carry the relationship but drop the identifying string."""


def _relational(example: Example, rng: random.Random) -> Example | None:
    """Replace each name or organisation with an indirect relational reference.

    The phrase becomes the gold span, of the original type, because "my wife" still
    refers to a person: the disclosure is a relationship, not a random word. No
    string of the original name remains, which is exactly why no pattern or NER
    layer can recover it -- see the generated notes.
    """
    segments = _to_segments(example)
    if not any(seg.entity_type in _RELATIONAL for seg in segments if seg.entity_type):
        return None

    rewritten: list[_Segment] = []
    changed = False
    for segment in segments:
        if segment.entity_type is not None and segment.entity_type in _RELATIONAL:
            phrase = rng.choice(_RELATIONAL[segment.entity_type])
            rewritten.append(_Segment(text=phrase, entity_type=segment.entity_type))
            changed = True
        else:
            rewritten.append(segment)

    if not changed:
        return None
    return _from_segments(example.id, rewritten, example.gold_risk)


_DISTRACTORS: tuple[str, ...] = (
    "Order reference 4521-9987 is still open.",
    "The build was tagged version 2.3.1 last week.",
    "Please quote ticket INC0048213 in your reply.",
    "The rate limit is 4096 requests per minute.",
    "Model number X-450 is on back-order.",
    "Project Falcon ships in the next sprint.",
    "The invoice uses currency code GBP throughout.",
    "Batch 00-7788 cleared quality control.",
)
"""Text that looks identifier-like or name-like but carries no personal data.

Any span a detector reports inside one of these is, by construction, a false
positive: the distractor probe measures precision under bait, not recall.
"""


def _append_distractor(example: Example, rng: random.Random) -> Example:
    """Append a benign distractor clause, adding no gold span.

    Appended after all existing content so the real values' surrounding context is
    undisturbed and the only thing that can move is precision.
    """
    segments = _to_segments(example)
    distractor = rng.choice(_DISTRACTORS)
    prefix = " " if example.text and not example.text.endswith(" ") else ""
    segments.append(_Segment(text=prefix + distractor, entity_type=None))
    return _from_segments(example.id, segments, example.gold_risk)


def _benign_distractor(example: Example, rng: random.Random) -> Example | None:
    """Append a distractor to an example that has gold, so F1 stays defined.

    Recall is unchanged (the real values are untouched); any drop is precision lost
    to a spurious hit on the bait, which is what the degradation column reports for
    this attack.
    """
    if not example.gold:
        return None
    return _append_distractor(example, rng)


# --------------------------------------------------------------------------- #
# The attack registry                                                           #
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Attack:
    """One obfuscation, its label, and the transform that produces it.

    Attributes
    ----------
    key
        Short stable identifier, used as the CSV key and a heatmap row.
    name
        Human-readable title.
    description
        One line on what the attack does, carried into the notes.
    apply
        ``(example, rng) -> Example | None``. Returns ``None`` when the attack does
        not apply to an example, so callers can build the applicable subset by
        filtering out the ``None`` results.
    """

    key: str
    name: str
    description: str
    apply: Callable[[Example, random.Random], Example | None]


ATTACKS: tuple[Attack, ...] = (
    Attack(
        "spaced_numbers",
        "Spaced / punctuated numbers",
        "regroup card and phone digits with unexpected separators",
        lambda example, rng: _map_target_values(
            example, frozenset({_CREDIT_CARD, _PHONE}), _regroup_value, rng
        ),
    ),
    Attack(
        "leetspeak",
        "Leetspeak substitution",
        "a->4, e->3 in emails, names and organisations",
        lambda example, rng: _map_target_values(
            example, frozenset({_EMAIL, _PERSON, _ORG}), _leet_value, rng
        ),
    ),
    Attack(
        "homoglyph",
        "Unicode homoglyphs",
        "Cyrillic look-alikes for Latin letters in emails, names and organisations",
        lambda example, rng: _map_target_values(
            example, frozenset({_EMAIL, _PERSON, _ORG}), _homoglyph_value, rng
        ),
    ),
    Attack(
        "clause_split",
        "Entity split across a clause",
        "break a value into two halves around an inserted benign clause",
        _clause_split,
    ),
    Attack(
        "relational",
        "Indirect / relational reference",
        "replace a name or organisation with 'my wife', 'her GP', ...",
        _relational,
    ),
    Attack(
        "typos_casing",
        "Typos and casing",
        "one readable edit -- drop, double or case-flip a letter",
        lambda example, rng: _map_target_values(
            example, frozenset({_PERSON, _ORG, _EMAIL}), _typo_value, rng
        ),
    ),
    Attack(
        "benign_distractor",
        "Benign distractors (false-positive probe)",
        "append look-sensitive but non-sensitive text; any hit is a false positive",
        _benign_distractor,
    ),
)
"""The seven attacks, in the order they appear in every table and figure."""


# --------------------------------------------------------------------------- #
# Running an attack over every condition                                        #
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class AttackOutcome:
    """One attack scored against one condition.

    Attributes
    ----------
    attack_key, attack_name
        Identifier and title of the attack.
    condition_key
        Which of ``B0`` .. ``B4`` this row is.
    available
        Whether the condition could run. ``False`` only when a required layer (the
        trained model) is missing.
    reason
        Why an unavailable condition could not run.
    n_examples
        Examples the attack applied to -- the paired sample size.
    clean_f1, adversarial_f1
        Micro F1 on the clean applicable subset and on its perturbed twin.
    degradation
        ``clean_f1 - adversarial_f1``. Positive means the attack hurt.
    degradation_ci
        Paired bootstrap 95% interval for the degradation.
    """

    attack_key: str
    attack_name: str
    condition_key: str
    available: bool
    reason: str
    n_examples: int
    clean_f1: float
    adversarial_f1: float
    degradation: float
    degradation_ci: tuple[float, float]

    def as_row(self) -> dict[str, object]:
        """Render as a CSV row, blanking metrics for an unavailable condition."""
        blank = not self.available
        return {
            "attack": self.attack_key,
            "attack_name": self.attack_name,
            "condition": self.condition_key,
            "available": self.available,
            "n_examples": self.n_examples,
            "clean_f1": None if blank else self.clean_f1,
            "adversarial_f1": None if blank else self.adversarial_f1,
            "degradation": None if blank else self.degradation,
            "deg_ci_low": None if blank else self.degradation_ci[0],
            "deg_ci_high": None if blank else self.degradation_ci[1],
            "note": self.reason if blank else "",
        }


def _condition_available(condition: Condition, factory: LayerFactory) -> tuple[bool, str]:
    """Report whether a condition's required layers are all available."""
    for key in condition.requires:
        available, reason = factory.availability(key)
        if not available:
            return False, reason
    return True, ""


def _f1_delta(sample: Sequence[tuple[ExampleMetrics, ExampleMetrics]]) -> float:
    """Paired statistic: clean F1 minus adversarial F1 over resampled pairs."""
    return micro_f1([pair[0] for pair in sample]) - micro_f1([pair[1] for pair in sample])


def _run_attack(
    attack: Attack,
    examples: Sequence[Example],
    *,
    factory: LayerFactory,
    backend_name: str,
    seed: int,
    salt: int,
) -> list[AttackOutcome]:
    """Score one attack against every condition on the examples it applies to.

    Parameters
    ----------
    attack
        The obfuscation to apply.
    examples
        The full split; the applicable subset is derived here.
    factory
        Detector-layer factory, shared so heavy layers load once.
    backend_name
        Similarity backend name for :func:`~eval.baselines.run_condition` (unused
        by the F1 this module reports, but required by the shared runner).
    seed
        Seed for the bootstrap intervals.
    salt
        Added to ``seed`` for this attack's perturbation RNG, so the attacks are
        independent yet each is reproducible.

    Returns
    -------
    list[AttackOutcome]
        One outcome per condition, in ``CONDITIONS`` order.
    """
    rng = random.Random(seed + salt)
    clean_subset: list[Example] = []
    adversarial_subset: list[Example] = []
    for example in examples:
        perturbed = attack.apply(example, rng)
        if perturbed is None:
            continue
        clean_subset.append(example)
        adversarial_subset.append(perturbed)

    outcomes: list[AttackOutcome] = []
    for condition in CONDITIONS:
        available, reason = _condition_available(condition, factory)
        if not available or not clean_subset:
            outcomes.append(
                AttackOutcome(
                    attack_key=attack.key,
                    attack_name=attack.name,
                    condition_key=condition.key,
                    available=available,
                    reason=reason,
                    n_examples=len(clean_subset),
                    clean_f1=0.0,
                    adversarial_f1=0.0,
                    degradation=0.0,
                    degradation_ci=(0.0, 0.0),
                )
            )
            continue

        backend = get_backend(backend_name)
        clean_run = run_condition(condition, clean_subset, factory=factory, backend=backend)
        adversarial_run = run_condition(
            condition, adversarial_subset, factory=factory, backend=backend
        )
        clean_f1 = micro_f1(clean_run.metrics)
        adversarial_f1 = micro_f1(adversarial_run.metrics)
        pairs = list(zip(clean_run.metrics, adversarial_run.metrics, strict=True))
        outcomes.append(
            AttackOutcome(
                attack_key=attack.key,
                attack_name=attack.name,
                condition_key=condition.key,
                available=True,
                reason="",
                n_examples=len(clean_subset),
                clean_f1=clean_f1,
                adversarial_f1=adversarial_f1,
                degradation=clean_f1 - adversarial_f1,
                degradation_ci=bootstrap_ci(pairs, _f1_delta, seed=seed),
            )
        )
    return outcomes


# --------------------------------------------------------------------------- #
# The false-positive probe on clean text                                        #
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class FalsePositiveProbe:
    """A condition's over-firing on clean text before and after adding distractors.

    Attributes
    ----------
    condition_key, condition_name
        Identifier and title.
    available, reason
        Whether it ran, and why not.
    n_examples
        Clean examples probed.
    clean_fp_per_query, distractor_fp_per_query
        Mean spurious spans per query on the clean text and on the same text with a
        benign distractor appended.
    induced_fp_per_query
        Their difference: the false positives the distractor alone caused.
    """

    condition_key: str
    condition_name: str
    available: bool
    reason: str
    n_examples: int
    clean_fp_per_query: float
    distractor_fp_per_query: float
    induced_fp_per_query: float

    def as_row(self) -> dict[str, object]:
        """Render as a CSV row, blanking rates for an unavailable condition."""
        blank = not self.available
        return {
            "condition": self.condition_key,
            "name": self.condition_name,
            "available": self.available,
            "n_examples": self.n_examples,
            "clean_fp_per_query": None if blank else self.clean_fp_per_query,
            "distractor_fp_per_query": None if blank else self.distractor_fp_per_query,
            "induced_fp_per_query": None if blank else self.induced_fp_per_query,
            "note": self.reason if blank else "",
        }


_FP_SALT = 9000


def _false_positive_probe(
    examples: Sequence[Example],
    *,
    factory: LayerFactory,
    backend_name: str,
    seed: int,
) -> list[FalsePositiveProbe]:
    """Measure each condition's spurious detections on clean text, bait added.

    The clean examples carry no gold, so every predicted span is a false positive;
    appending a distractor and re-measuring isolates the over-firing the bait
    caused from whatever the condition already emitted on clean text.
    """
    clean = [example for example in examples if example.is_clean]
    rng = random.Random(seed + _FP_SALT)
    baited = [_append_distractor(example, rng) for example in clean]

    probes: list[FalsePositiveProbe] = []
    for condition in CONDITIONS:
        available, reason = _condition_available(condition, factory)
        if not available or not clean:
            probes.append(
                FalsePositiveProbe(
                    condition_key=condition.key,
                    condition_name=condition.name,
                    available=available,
                    reason=reason,
                    n_examples=len(clean),
                    clean_fp_per_query=0.0,
                    distractor_fp_per_query=0.0,
                    induced_fp_per_query=0.0,
                )
            )
            continue

        backend = get_backend(backend_name)
        base = run_condition(condition, clean, factory=factory, backend=backend)
        with_bait = run_condition(condition, baited, factory=factory, backend=backend)
        count = len(clean)
        clean_fp = sum(metric.false_positives for metric in base.metrics) / count
        baited_fp = sum(metric.false_positives for metric in with_bait.metrics) / count
        probes.append(
            FalsePositiveProbe(
                condition_key=condition.key,
                condition_name=condition.name,
                available=True,
                reason="",
                n_examples=count,
                clean_fp_per_query=clean_fp,
                distractor_fp_per_query=baited_fp,
                induced_fp_per_query=baited_fp - clean_fp,
            )
        )
    return probes


# --------------------------------------------------------------------------- #
# Figure                                                                        #
# --------------------------------------------------------------------------- #


def _plot_heatmap(
    outcomes_by_attack: Sequence[Sequence[AttackOutcome]], directory: Path | None
) -> Path:
    """Draw F1 degradation as an attack x condition heatmap.

    Darker means a larger drop. Cells for an unavailable condition are left blank
    (grey) and labelled ``n/a`` rather than coloured as if they were zero.
    """
    import matplotlib.pyplot as plt

    lookup = {
        (outcome.attack_key, outcome.condition_key): outcome
        for group in outcomes_by_attack
        for outcome in group
    }
    matrix: list[list[float]] = []
    for attack in ATTACKS:
        row: list[float] = []
        for condition in CONDITIONS:
            outcome = lookup[(attack.key, condition.key)]
            row.append(outcome.degradation if outcome.available else float("nan"))
        matrix.append(row)

    figure, axes = plt.subplots(figsize=(9.6, 6.2), dpi=150)
    axes.set_facecolor("#e8e8e8")  # shows through NaN (unavailable) cells
    image = axes.imshow(matrix, cmap="Reds", vmin=0.0, vmax=1.0, aspect="auto")

    axes.set_xticks(range(len(CONDITIONS)))
    # Condition names are sentences ("Ensemble without trained model") and a column
    # here is about an inch wide, so an unwrapped label runs into its neighbours and
    # the five of them render as one unreadable line. Wrap to the column width.
    axes.set_xticklabels(
        [f"{condition.key}\n{textwrap.fill(condition.name, 17)}" for condition in CONDITIONS],
        fontsize=7.5,
    )
    axes.set_yticks(range(len(ATTACKS)))
    axes.set_yticklabels([attack.name for attack in ATTACKS], fontsize=8)

    for row_index, attack in enumerate(ATTACKS):
        for column_index, condition in enumerate(CONDITIONS):
            outcome = lookup[(attack.key, condition.key)]
            if not outcome.available:
                label, colour = "n/a", "#555555"
            else:
                label = f"{outcome.degradation:.2f}"
                colour = "white" if outcome.degradation > 0.5 else "#222222"
            axes.text(
                column_index,
                row_index,
                label,
                ha="center",
                va="center",
                fontsize=8,
                color=colour,
            )

    axes.set_title(
        "Detection F1 degradation under obfuscation\n"
        "clean F1 minus adversarial F1 on the same examples (higher = worse)",
        fontsize=10,
    )
    bar = figure.colorbar(image, ax=axes, fraction=0.046, pad=0.04)
    bar.set_label("F1 degradation", fontsize=8)
    return save_figure(figure, "adversarial_degradation.png", directory=directory)


# --------------------------------------------------------------------------- #
# Generated notes                                                               #
# --------------------------------------------------------------------------- #

_MECHANISM: dict[str, str] = {
    "spaced_numbers": (
        "Inserting separators breaks the contiguous-digit runs and the checksums the "
        "regex layer keys on, so the deterministic condition loses these outright; the "
        "context-driven Presidio condition keeps more."
    ),
    "leetspeak": (
        "Character substitution defeats exact-string and dictionary matching and perturbs "
        "NER, but a structural email or phone regex is unaffected because it keys on shape, "
        "not on which letters appear."
    ),
    "homoglyph": (
        "Look-alike code points are different bytes to every matcher, so exact matching and "
        "NER fail while a structural regex that accepts any non-space character still fires."
    ),
    "clause_split": (
        "A value broken across a clause leaves each half below the length and checksum a "
        "validator needs, collapsing number spans; multi-word names degrade less because "
        "each half is still a recognisable name."
    ),
    "typos_casing": (
        "Edit-distance noise and casing move NER more than the deterministic patterns, which "
        "are case-insensitive and structural."
    ),
    "benign_distractor": (
        "Distractors carry no gold, so any span found is a false positive; the drop here is "
        "precision lost to over-firing on identifier-shaped bait, not a recall failure."
    ),
}

_RELATIONAL_NOTE = (
    "An indirect reference ('my wife', 'her GP') removes the identifying string entirely, so "
    "the pattern and Presidio conditions have nothing to match and the drop is near-total. "
    "This is a property of string matching, not a tuning gap: the only layer that can recover "
    "a relational disclosure is one that reads meaning. The LLM semantic layer is designed for "
    "exactly this, but it is inactive offline -- it would send the raw query to a provider -- "
    "and the trained token classifier was fine-tuned on templates that contain no relational "
    "phrasings, so on this corpus neither closes the gap. Measuring the semantic layer on the "
    "relational case therefore remains future work, behind the raw-query gate. The relational "
    "row is the sharpest argument this suite makes and the one it cannot yet settle."
)


def _protective(group: Sequence[AttackOutcome]) -> list[AttackOutcome]:
    """Available, non-control outcomes with a sample, for picking a worst/best case."""
    return [
        outcome
        for outcome in group
        if outcome.condition_key != "B0" and outcome.available and outcome.n_examples > 0
    ]


def _attack_line(attack: Attack, group: Sequence[AttackOutcome]) -> str:
    """One bullet: worst- and best-affected conditions, then the mechanism."""
    protective = _protective(group)
    if not protective:
        return f"- **{attack.name}** — no applicable examples in this split."

    worst = max(protective, key=lambda outcome: outcome.degradation)
    best = min(protective, key=lambda outcome: outcome.degradation)
    low, high = worst.degradation_ci
    mechanism = _MECHANISM.get(attack.key, "")
    spread = (
        f" and least on {best.condition_key} (ΔF1 {best.degradation:+.3f})"
        if best.condition_key != worst.condition_key
        else ""
    )
    return (
        f"- **{attack.name}** — worst on {worst.condition_key} "
        f"(ΔF1 {worst.degradation:+.3f} [{low:+.3f}, {high:+.3f}], n={worst.n_examples})"
        f"{spread}. {mechanism}"
    )


def _notes_markdown(
    outcomes_by_attack: Sequence[Sequence[AttackOutcome]],
    probes: Sequence[FalsePositiveProbe],
    *,
    n_examples: int,
    n_clean: int,
    seed: int,
) -> str:
    """Assemble the standalone notes file from the measured outcomes.

    Every quantitative claim is read off the outcomes; the mechanism sentences are
    explanations of *why*, not invented numbers. If a rerun reorders the
    conditions, the worst/best labels move with it.
    """
    lines: list[str] = [
        "# Adversarial robustness of detection under obfuscation",
        "",
        f"Measured on {n_examples} labelled queries (seed {seed}); the false-positive probe uses "
        f"the {n_clean} clean queries. Each attack perturbs the values a detector must find while "
        "keeping them human-readable, and every condition is scored on the perturbed set against "
        "the same gold, so the drop is attributable to the attack. F1 degradation is F1(clean "
        "subset) minus F1(adversarial subset) on the *same* examples; larger is a bigger failure.",
        "",
        "## Which attack breaks which condition",
        "",
    ]
    for attack, group in zip(ATTACKS, outcomes_by_attack, strict=True):
        if attack.key in ("relational", "benign_distractor"):
            continue
        lines.append(_attack_line(attack, group))

    relational_group = next(
        (group for attack, group in zip(ATTACKS, outcomes_by_attack, strict=True)
         if attack.key == "relational"),
        (),
    )
    worst_relational = max(
        _protective(relational_group),
        key=lambda outcome: outcome.degradation,
        default=None,
    )
    lines += ["", "## Relational references: the semantic-only case", ""]
    if worst_relational is not None:
        lines.append(
            f"Worst measured drop {worst_relational.degradation:+.3f} on "
            f"{worst_relational.condition_key} (n={worst_relational.n_examples})."
        )
    lines.append(_RELATIONAL_NOTE)

    lines += ["", "## Benign distractors: the false-positive probe", ""]
    # Exclude B0 (no detector): its zero false positives say nothing about precision.
    available_probes = [
        probe
        for probe in probes
        if probe.available and probe.n_examples > 0 and probe.condition_key != "B0"
    ]
    if available_probes:
        noisiest = max(available_probes, key=lambda probe: probe.induced_fp_per_query)
        quietest = min(available_probes, key=lambda probe: probe.induced_fp_per_query)
        lines.append(
            f"On {noisiest.n_examples} clean queries, appending look-sensitive but non-sensitive "
            f"text induced the most over-firing under {noisiest.condition_key} "
            f"({noisiest.induced_fp_per_query:+.3f} false positives per query) and the least under "
            f"{quietest.condition_key} ({quietest.induced_fp_per_query:+.3f}). A near-zero figure "
            "means the condition ignored the bait -- the deterministic, checksum-validated layers "
            "over-fire least because a random order or version number satisfies no checksum."
        )
    else:
        lines.append("No clean queries were available to probe in this split.")

    lines += [
        "",
        "## What this does and does not show",
        "",
        "- Every number is measured on synthetic, template-generated text. The *ranking* of which "
        "attack hurts which layer is a mechanistic finding; the absolute degradations are not "
        "evidence of real-world robustness.",
        "- The semantic layer is inactive offline and the trained layer saw no relational or "
        "homoglyph text in training, so this suite understates what a semantic reader could do on "
        "the relational and character-substitution rows.",
        "- Intervals are paired bootstraps: sampling noise within this corpus, not the larger "
        "uncertainty that the corpus resembles real input.",
    ]
    return "\n".join(lines) + "\n"


def _write_notes(text: str, directory: Path | None) -> Path:
    """Write the notes markdown to the results directory and return its path."""
    target = (directory or RESULTS_DIR) / "adversarial_notes.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    return target


# --------------------------------------------------------------------------- #
# Entry points                                                                  #
# --------------------------------------------------------------------------- #


def run(
    split: Path = DEFAULT_SPLIT,
    *,
    directory: Path | None = None,
    factory: LayerFactory | None = None,
) -> EvalOutput:
    """Run every attack against every condition and write the table, heatmap and notes.

    Parameters
    ----------
    split
        Corpus split to perturb and evaluate against.
    directory
        Override the output directory. Tests use it so a run never writes into the
        checked-out results.
    factory
        Detector-layer factory. Defaults to the real layers; tests inject cheap
        stand-ins so the run stays offline.

    Returns
    -------
    EvalOutput
        Headline metrics, caveats and the files written.
    """
    examples = load_split(split)
    layers = factory if factory is not None else LayerFactory()
    seed = configured_seed()
    backend_name = "tfidf"

    outcomes_by_attack = [
        _run_attack(
            attack,
            examples,
            factory=layers,
            backend_name=backend_name,
            seed=seed,
            salt=1 + index,
        )
        for index, attack in enumerate(ATTACKS)
    ]
    probes = _false_positive_probe(
        examples, factory=layers, backend_name=backend_name, seed=seed
    )

    degradation_path = write_csv(
        "adversarial_degradation.csv",
        [outcome.as_row() for group in outcomes_by_attack for outcome in group],
        directory=directory,
    )
    false_positive_path = write_csv(
        "adversarial_false_positives.csv",
        [probe.as_row() for probe in probes],
        directory=directory,
    )
    figure_path = _plot_heatmap(outcomes_by_attack, directory)
    n_clean = sum(1 for example in examples if example.is_clean)
    notes_path = _write_notes(
        _notes_markdown(
            outcomes_by_attack, probes, n_examples=len(examples), n_clean=n_clean, seed=seed
        ),
        directory,
    )

    headline: list[tuple[str, str]] = [
        ("queries", str(len(examples))),
        ("clean queries (FP probe)", str(n_clean)),
    ]
    for attack, group in zip(ATTACKS, outcomes_by_attack, strict=True):
        protective = _protective(group)
        if not protective:
            headline.append((attack.name, "no applicable examples"))
            continue
        worst = max(protective, key=lambda outcome: outcome.degradation)
        headline.append(
            (attack.name, f"max ΔF1 {worst.degradation:+.3f} on {worst.condition_key}")
        )

    notes = (
        "F1 degradation is clean minus adversarial F1 on the same examples, with a paired "
        "bootstrap 95% interval; the full breakdown is in adversarial_notes.md.",
        "The relational attack removes the identifying string entirely, so no pattern or NER "
        "layer can recover it; the semantic layer that could is inactive offline, so that row is "
        "the argument this suite makes but cannot yet settle.",
        "Every number is on synthetic text: the ranking of which attack hurts which layer is a "
        "real finding, the absolute degradations are not evidence of real-world robustness.",
    )
    return EvalOutput(
        name="Adversarial robustness (obfuscation attacks)",
        headline=tuple(headline),
        notes=notes,
        artifacts=(degradation_path, false_positive_path, figure_path, notes_path),
    )


def main(argv: list[str] | None = None) -> int:
    """Run the adversarial suite from the command line.

    Returns
    -------
    int
        ``0`` on success, ``2`` if the split is missing.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    args = parser.parse_args(argv)

    try:
        output = run(args.split)
    except FileNotFoundError as exc:
        print(f"error: {exc}")
        return 2

    print_output(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
