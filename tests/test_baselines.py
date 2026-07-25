"""Tests for the baseline comparison and the ablations.

Like :mod:`tests.test_eval`, these are **light**: every test runs on a handful of
constructed examples with cheap, offline stand-ins for the layers that would
otherwise load spaCy or half a gigabyte of PyTorch weights, and none asserts a
corpus number -- a test that pinned B4's F1 would be tuning the suite to the
corpus, the one thing this harness exists not to do. What is asserted is the
*machinery*: that every condition runs end to end, that an unavailable condition
is reported rather than faked, that the bootstrap is deterministic and its
interval brackets the point estimate, and that the co-occurrence ablation's oracle
arm reproduces the gold rubric exactly.

The fake :class:`~eval.baselines.LayerFactory` is the key to staying offline. Its
``presidio``/``trained``/``semantic`` builders return a substring-matching stub,
so B1-B4 detect *something* without any model, and its ``trained`` availability
probe is flipped to exercise the unavailable path deterministically -- the real
one depends on whether a model happens to be on disk.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest

from eval import ablation, compare_all
from eval.baselines import (
    # Private, and imported deliberately: this is the test module for
    # eval.baselines, and re-listing the extra names here would let the two
    # drift apart silently.
    _MODEL_EXTRAS,
    CONDITIONS,
    LayerFactory,
    bootstrap_ci,
    leakage_reduction,
    micro_f1,
    run_condition,
    trained_model_available,
    utility_retention,
)
from eval.corpus import Example, GoldValue
from eval.similarity import TfidfSimilarity
from ppassist.detection.address import AddressDetector
from ppassist.detection.base import Detector
from ppassist.detection.pattern import PatternDetector
from ppassist.scoring import RiskScorer
from ppassist.scoring.weights import ScoringConfig
from ppassist.types import DetectionResult, Span


class StubDetector:
    """Offline detection layer that flags fixed substrings, for tests only.

    Satisfies :class:`~ppassist.detection.base.Detector` -- a ``name`` and a
    ``detect`` -- without loading any model, so the fake factory can stand in for
    the Presidio, trained and semantic layers in a suite that must stay offline.
    """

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
        "presidio": lambda: StubDetector({"Bob": "PERSON"}),
        "trained": lambda: StubDetector({"asthma": "MEDICAL_CONDITION"}),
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


def _example(identifier: str, text: str, spans: list[tuple[int, int, str]]) -> Example:
    """Build a corpus example, slicing each value out of the text by its offsets."""
    gold = tuple(
        GoldValue(value=text[start:end], entity_type=label, start=start, end=end)
        for start, end, label in spans
    )
    return Example(id=identifier, text=text, gold=gold, gold_risk=0.0)


def _sample() -> tuple[Example, ...]:
    return (
        _example(
            "s-1",
            "Email ada@example.com and ask Bob about it.",
            [(6, 21, "EMAIL"), (30, 33, "PERSON")],
        ),
        _example("s-2", "Nothing to hide here.", []),
        _example(
            "s-3",
            "Bob has asthma and lives nearby.",
            [(0, 3, "PERSON"), (8, 14, "MEDICAL_CONDITION")],
        ),
    )


def _sample_with_gold_risk() -> tuple[Example, ...]:
    """The sample with gold_risk set from the default scorer, so the oracle arm is exact."""
    scorer = RiskScorer(ScoringConfig())
    rebuilt: list[Example] = []
    for example in _sample():
        gold_risk = scorer.score(
            DetectionResult(original_text=example.text, spans=example.gold_spans())
        ).score
        rebuilt.append(
            Example(id=example.id, text=example.text, gold=example.gold, gold_risk=gold_risk)
        )
    return tuple(rebuilt)


def _perfect_detection(rows: tuple[Example, ...]) -> tuple[DetectionResult, ...]:
    """Return each row's gold spans as if detection had found them exactly."""
    return tuple(
        DetectionResult(original_text=row.text, spans=row.gold_spans()) for row in rows
    )


# --------------------------------------------------------------------------- #
# Bootstrap                                                                    #
# --------------------------------------------------------------------------- #


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def test_bootstrap_is_deterministic_and_brackets_the_point() -> None:
    units = [0.0, 1.0] * 20
    first = bootstrap_ci(units, _mean, seed=42)
    second = bootstrap_ci(units, _mean, seed=42)
    assert first == second  # same seed, same interval -- byte-reproducible
    assert first[0] <= 0.5 <= first[1]
    assert first[0] < first[1]  # a non-constant sample has spread


def test_bootstrap_is_degenerate_on_a_constant_and_empty_sample() -> None:
    assert bootstrap_ci([1.0, 1.0, 1.0], _mean, seed=1) == (1.0, 1.0)
    assert bootstrap_ci([], _mean, seed=1) == (0.0, 0.0)


def test_bootstrap_seed_changes_the_interval() -> None:
    units = [0.0, 1.0] * 20
    assert bootstrap_ci(units, _mean, seed=1) != bootstrap_ci(units, _mean, seed=2)


# --------------------------------------------------------------------------- #
# Availability and factory                                                    #
# --------------------------------------------------------------------------- #


def test_trained_model_available_reports_a_missing_model(tmp_path: Path) -> None:
    """An empty model directory is reported unavailable, with an actionable reason.

    ``trained_model_available`` checks the training extras *first* and the model
    directory second, so which of the two reasons comes back depends on whether
    the optional ``requirements-train.txt`` extras are installed. Asserting the
    model-specific wording unconditionally made this pass only on a machine that
    happened to have PyTorch -- it did on the developer's, and the test failed on
    the first extras-free checkout it met, which is exactly the core-only
    configuration the suite claims to support. Both reasons are correct answers
    to "can the trained layer run", so the assertion follows the branch actually
    taken.
    """
    available, reason = trained_model_available(tmp_path)
    assert available is False
    extras_present = all(
        importlib.util.find_spec(name) is not None for name in _MODEL_EXTRAS
    )
    if extras_present:
        assert "no trained model" in reason
    else:
        assert "training extras not installed" in reason


def test_layer_factory_caches_instances() -> None:
    factory = _fake_factory()
    assert factory.layer("pattern") is factory.layer("pattern")


# --------------------------------------------------------------------------- #
# Conditions                                                                   #
# --------------------------------------------------------------------------- #


def test_every_condition_runs_end_to_end() -> None:
    rows = _sample()
    factory = _fake_factory()
    backend = TfidfSimilarity()
    for condition in CONDITIONS:
        run = run_condition(condition, rows, factory=factory, backend=backend)
        assert run.available, condition.key
        assert len(run.metrics) == len(rows)
        assert run.answered == len(rows)  # the mock backend replies to every query
        assert run.semantic_live is False  # the gate is closed in the fake factory


def test_b0_leaks_everything_and_retains_all_wording() -> None:
    rows = _sample()
    run = run_condition(CONDITIONS[0], rows, factory=_fake_factory(), backend=TfidfSimilarity())
    # No detector, raw query sent: every gold value survives and nothing is reduced.
    assert leakage_reduction(run.metrics) == 0.0
    assert utility_retention(run.metrics) == pytest.approx(1.0)


def test_protection_reduces_leakage_below_the_control() -> None:
    rows = _sample()
    factory = _fake_factory()
    backend = TfidfSimilarity()
    control = run_condition(CONDITIONS[0], rows, factory=factory, backend=backend)
    full = run_condition(CONDITIONS[4], rows, factory=factory, backend=backend)
    assert leakage_reduction(full.metrics) > leakage_reduction(control.metrics)


def test_b4_is_unavailable_without_a_trained_model() -> None:
    rows = _sample()
    run = run_condition(
        CONDITIONS[4], rows, factory=_fake_factory(trained_ok=False), backend=TfidfSimilarity()
    )
    assert run.available is False
    assert "no model here" in run.reason
    assert run.metrics == ()


# --------------------------------------------------------------------------- #
# Comparison                                                                   #
# --------------------------------------------------------------------------- #


def test_compare_all_writes_outputs_and_commentary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = _sample()
    monkeypatch.setattr(compare_all, "load_split", lambda _split: rows)

    output = compare_all.run(Path("unused.jsonl"), directory=tmp_path, factory=_fake_factory())

    assert (tmp_path / "baseline_comparison.csv").exists()
    assert (tmp_path / "baseline_comparison.png").exists()
    text = (tmp_path / "baseline_comparison.csv").read_text(encoding="utf-8")
    for key in ("B0", "B1", "B2", "B3", "B4"):
        assert key in text
    assert any("trade-off" in note.lower() for note in output.notes)


def test_compare_all_intervals_bracket_the_point(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = _sample()
    monkeypatch.setattr(compare_all, "load_split", lambda _split: rows)

    run = run_condition(CONDITIONS[3], rows, factory=_fake_factory(), backend=TfidfSimilarity())
    point = micro_f1(run.metrics)
    low, high = bootstrap_ci(run.metrics, micro_f1, seed=42)
    assert low <= point <= high


def test_compare_all_marks_b4_unavailable_without_a_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = _sample()
    monkeypatch.setattr(compare_all, "load_split", lambda _split: rows)

    output = compare_all.run(
        Path("unused.jsonl"), directory=tmp_path, factory=_fake_factory(trained_ok=False)
    )

    headline = dict(output.headline)
    assert "unavailable" in headline["B4"]
    # The unavailable row is written but carries no metric value.
    text = (tmp_path / "baseline_comparison.csv").read_text(encoding="utf-8")
    b4_line = next(line for line in text.splitlines() if line.startswith("B4,"))
    assert ",false," in b4_line


# --------------------------------------------------------------------------- #
# Ablation                                                                     #
# --------------------------------------------------------------------------- #


def test_ablation_writes_tables_and_figure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = _sample_with_gold_risk()
    monkeypatch.setattr(ablation, "load_split", lambda _split: rows)
    monkeypatch.setattr(ablation, "detect_split", lambda _split: _perfect_detection(rows))

    output = ablation.run(Path("unused.jsonl"), directory=tmp_path, factory=_fake_factory())

    assert (tmp_path / "ablation_layers.csv").exists()
    assert (tmp_path / "ablation_scoring.csv").exists()
    assert (tmp_path / "ablation_layers.png").exists()
    # The ladder ran every rung, including the two that need the (faked) model.
    layers_csv = (tmp_path / "ablation_layers.csv").read_text(encoding="utf-8")
    for key in ("L0", "L1", "L2", "L3"):
        assert key in layers_csv
    assert output.name.startswith("Ablation")


def test_ablation_oracle_on_reproduces_the_gold_rubric(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = _sample_with_gold_risk()
    monkeypatch.setattr(ablation, "load_split", lambda _split: rows)
    monkeypatch.setattr(ablation, "detect_split", lambda _split: _perfect_detection(rows))

    ablation.run(Path("unused.jsonl"), directory=tmp_path, factory=_fake_factory())

    scoring = (tmp_path / "ablation_scoring.csv").read_text(encoding="utf-8")
    oracle_on = next(line for line in scoring.splitlines() if line.startswith("oracle,on,"))
    oracle_off = next(line for line in scoring.splitlines() if line.startswith("oracle,off,"))
    # On gold spans the multiplier-on scorer is the rubric, so its MAE is exactly zero;
    # turning the multiplier off moves the score, so its MAE is not.
    assert oracle_on.startswith("oracle,on,0.000")
    assert not oracle_off.startswith("oracle,off,0.000")
