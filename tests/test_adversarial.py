"""Tests for the adversarial robustness suite.

Like :mod:`tests.test_baselines`, these are **light** and **offline**: the
perturbation machinery is exercised on a handful of hand-built examples, and the
end-to-end run uses the same substring-matching stub factory so no model or network
is touched. Two things carry the most weight here, because they are what the suite
would be worthless without:

- **every perturbation keeps its gold offsets valid** -- ``text[start:end] ==
  value`` after the edit, which is what lets a detector be scored against a moved
  span at all; and
- **an inapplicable attack is skipped, not faked** -- it returns ``None`` rather
  than a mangled or unchanged example.

No test asserts a corpus number: the sample is constructed here, so a degradation
figure would be a property of the fixture, not a finding.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from eval import adversarial
from eval.adversarial import ATTACKS, Attack, run
from eval.baselines import LayerFactory
from eval.corpus import Example, GoldValue
from ppassist.detection.address import AddressDetector
from ppassist.detection.base import Detector
from ppassist.detection.pattern import PatternDetector
from ppassist.types import Span

# --------------------------------------------------------------------------- #
# Offline fixtures                                                             #
# --------------------------------------------------------------------------- #


class StubDetector:
    """Offline detection layer that flags fixed substrings, for tests only."""

    def __init__(self, wants: dict[str, str]) -> None:
        self._wants = wants

    @property
    def name(self) -> str:
        """Identifier stamped on this stub's spans."""
        return "stub"

    def detect(self, text: str) -> list[Span]:
        """Return a span for each configured substring present in ``text``."""
        spans: list[Span] = []
        for value, label in self._wants.items():
            start = text.find(value)
            if start >= 0:
                spans.append(
                    Span(
                        text=value,
                        start=start,
                        end=start + len(value),
                        entity_type=label,
                        detector="stub",
                        confidence=0.9,
                    )
                )
        return spans


def _fake_factory(*, trained_ok: bool = True) -> LayerFactory:
    """Build a factory whose every layer is cheap and offline."""
    builders: dict[str, Callable[[], Detector]] = {
        "pattern": PatternDetector,
        "address": AddressDetector,
        "presidio": lambda: StubDetector({"Sarah Chen": "PERSON", "Northwind Traders": "ORG"}),
        "trained": lambda: StubDetector({"type 2 diabetes": "MEDICAL_CONDITION"}),
        "semantic": lambda: StubDetector({}),
    }
    availability: dict[str, Callable[[], tuple[bool, str]]] = {
        "pattern": lambda: (True, ""),
        "address": lambda: (True, ""),
        "presidio": lambda: (True, ""),
        "trained": (lambda: (True, "")) if trained_ok else (lambda: (False, "no model here")),
        "semantic": lambda: (False, "gate closed"),
    }
    return LayerFactory(builders, availability)


def _ex(identifier: str, text: str, spans: list[tuple[str, str]]) -> Example:
    """Build an example, locating each value in the text (values are unique in fixtures)."""
    gold = []
    for value, label in spans:
        start = text.index(value)
        gold.append(GoldValue(value=value, entity_type=label, start=start, end=start + len(value)))
    gold.sort(key=lambda value: value.start)
    return Example(id=identifier, text=text, gold=tuple(gold), gold_risk=0.0)


def _sample() -> tuple[Example, ...]:
    return (
        _ex(
            "s-email",
            "Please email ada@example.com about the invoice.",
            [("ada@example.com", "EMAIL")],
        ),
        _ex("s-person", "The account is held by Sarah Chen in Leeds.", [("Sarah Chen", "PERSON")]),
        _ex(
            "s-card",
            "My card is 4111 1111 1111 1111 for the deposit.",
            [("4111 1111 1111 1111", "CREDIT_CARD")],
        ),
        _ex("s-phone", "Call me on +44 7700 900123 tomorrow.", [("+44 7700 900123", "PHONE")]),
        _ex(
            "s-address",
            "I live at 12 High Street, London SW1A 1AA now.",
            [("12 High Street, London SW1A 1AA", "ADDRESS")],
        ),
        _ex("s-org", "I work for Northwind Traders in Hull.", [("Northwind Traders", "ORG")]),
        _ex(
            "s-medical",
            "The referral mentions type 2 diabetes and asthma.",
            [("type 2 diabetes", "MEDICAL_CONDITION")],
        ),
        _ex("s-clean", "Please summarise the attached report for me.", []),
    )


def _attacks_by_key() -> dict[str, Attack]:
    return {attack.key: attack for attack in ATTACKS}


# --------------------------------------------------------------------------- #
# Offsets stay valid after every perturbation                                 #
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("attack", ATTACKS, ids=lambda attack: attack.key)
def test_perturbations_preserve_valid_gold_offsets(attack: Attack) -> None:
    import random

    applied = 0
    for example in _sample():
        perturbed = attack.apply(example, random.Random(42))
        if perturbed is None:
            continue
        applied += 1
        for value in perturbed.gold:
            assert perturbed.text[value.start : value.end] == value.value
    # Every attack must apply to at least one example in this representative sample.
    assert applied > 0, attack.key


def test_segments_round_trip_is_identity() -> None:
    example = _sample()[4]  # the address example, several segments
    segments = adversarial._to_segments(example)
    rebuilt = adversarial._from_segments(example.id, segments, example.gold_risk)
    assert rebuilt.text == example.text
    assert rebuilt.gold == example.gold


# --------------------------------------------------------------------------- #
# Each attack does what it claims, and skips what it cannot touch             #
# --------------------------------------------------------------------------- #


def test_spaced_numbers_changes_a_card_and_skips_a_name() -> None:
    import random

    attacks = _attacks_by_key()
    card = _sample()[2]
    perturbed = attacks["spaced_numbers"].apply(card, random.Random(1))
    assert perturbed is not None
    assert perturbed.text != card.text  # the value was regrouped
    # Same digits, different formatting: still human-readable, checksum-shaped no more.
    assert "".join(c for c in perturbed.gold[0].value if c.isdigit()) == "4111111111111111"

    # A name carries no digits, so the numeric attack does not apply.
    assert attacks["spaced_numbers"].apply(_sample()[1], random.Random(1)) is None


def test_homoglyph_keeps_email_structure_but_changes_bytes() -> None:
    import random

    email = _sample()[0]
    perturbed = _attacks_by_key()["homoglyph"].apply(email, random.Random(3))
    assert perturbed is not None
    value = perturbed.gold[0].value
    # Structure survives -- one '@', a dot in the domain -- but the letters are
    # look-alikes, so even the '.com' is not ASCII any more. That is the attack.
    assert value.count("@") == 1 and "." in value.split("@")[1]
    assert value != "ada@example.com"  # visually identical, different bytes


def test_clause_split_yields_two_same_type_spans() -> None:
    import random

    person = _sample()[1]
    perturbed = _attacks_by_key()["clause_split"].apply(person, random.Random(5))
    assert perturbed is not None
    person_spans = [value for value in perturbed.gold if value.entity_type == "PERSON"]
    assert len(person_spans) == 2  # one name became two fragments
    assert all(perturbed.text[v.start : v.end] == v.value for v in person_spans)


def test_relational_replaces_the_name_and_keeps_the_type() -> None:
    import random

    person = _sample()[1]
    perturbed = _attacks_by_key()["relational"].apply(person, random.Random(7))
    assert perturbed is not None
    assert "Sarah Chen" not in perturbed.text  # the identifying string is gone
    assert perturbed.gold[0].entity_type == "PERSON"  # but it is still a person reference
    assert perturbed.gold[0].value in adversarial._RELATIONAL["PERSON"]


def test_benign_distractor_appends_text_and_adds_no_gold() -> None:
    import random

    person = _sample()[1]
    perturbed = _attacks_by_key()["benign_distractor"].apply(person, random.Random(9))
    assert perturbed is not None
    assert len(perturbed.gold) == len(person.gold)  # no new gold span
    assert len(perturbed.text) > len(person.text)  # something was appended
    # And it does not apply to a clean example (no gold means F1 is undefined).
    assert _attacks_by_key()["benign_distractor"].apply(_sample()[7], random.Random(9)) is None


def test_relational_skips_an_example_with_no_name_or_org() -> None:
    import random

    card = _sample()[2]  # only a CREDIT_CARD
    assert _attacks_by_key()["relational"].apply(card, random.Random(2)) is None


def test_perturbation_is_deterministic_for_a_fixed_seed() -> None:
    import random

    attack = _attacks_by_key()["leetspeak"]
    person = _sample()[1]
    first = attack.apply(person, random.Random(11))
    second = attack.apply(person, random.Random(11))
    assert first is not None and second is not None
    assert first.text == second.text


# --------------------------------------------------------------------------- #
# End to end                                                                  #
# --------------------------------------------------------------------------- #


def test_run_writes_table_heatmap_and_notes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(adversarial, "load_split", lambda _split: _sample())

    output = run(Path("unused.jsonl"), directory=tmp_path, factory=_fake_factory())

    for name in (
        "adversarial_degradation.csv",
        "adversarial_false_positives.csv",
        "adversarial_degradation.png",
        "adversarial_notes.md",
    ):
        assert (tmp_path / name).exists(), name

    degradation = (tmp_path / "adversarial_degradation.csv").read_text(encoding="utf-8")
    header = degradation.splitlines()[0]
    assert "degradation" in header and "deg_ci_low" in header
    for attack in ATTACKS:
        assert attack.key in degradation
    for key in ("B0", "B1", "B2", "B3", "B4"):
        assert key in degradation

    notes = (tmp_path / "adversarial_notes.md").read_text(encoding="utf-8")
    assert "Relational" in notes
    assert output.name.startswith("Adversarial")


def test_run_marks_b4_unavailable_without_a_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(adversarial, "load_split", lambda _split: _sample())

    run(Path("unused.jsonl"), directory=tmp_path, factory=_fake_factory(trained_ok=False))

    degradation = (tmp_path / "adversarial_degradation.csv").read_text(encoding="utf-8")
    b4_lines = [line for line in degradation.splitlines() if ",B4," in line]
    assert b4_lines  # B4 rows exist
    assert all(",false," in line for line in b4_lines)  # and every one is marked unavailable

    false_positives = (tmp_path / "adversarial_false_positives.csv").read_text(encoding="utf-8")
    b4_fp = next(line for line in false_positives.splitlines() if line.startswith("B4,"))
    assert ",false," in b4_fp
