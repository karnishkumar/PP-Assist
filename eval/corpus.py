"""Loading the labelled split, and the one detection pass every module shares.

Four evaluations need the same two expensive things: the corpus, and what
:func:`ppassist.detection.detect` found in it. Both are cached here on the split
path, so :mod:`eval.run_all` runs detection **once** for the whole harness while
each module stays runnable on its own. That is not only a speed argument -- a
harness that detected four times could report four different numbers if anything
in the stack were non-deterministic, and sharing one pass makes the four modules
provably describe the same run.

Gold spans are converted to :class:`~ppassist.types.Span` here rather than in
each module. The corpus's ``LabeledSpan`` has no ``detector`` or ``confidence``
because ground truth is known rather than predicted; both are filled with
placeholders that no metric reads. The ``detector`` placeholder is the literal
string ``gold``, so a span's provenance stays visible if one ever leaks into a
listing.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from ppassist.config import get_settings
from ppassist.detection import default_detectors, detect
from ppassist.types import DetectionResult, Span

__all__ = [
    "DEFAULT_SPLIT",
    "Example",
    "GoldValue",
    "configured_seed",
    "detect_split",
    "detect_split_by_layer",
    "gold_detection",
    "gold_values",
    "load_split",
    "split_fingerprint",
]

DEFAULT_SPLIT = Path("data/synthetic_test.jsonl")
"""The held-out split. Every reported number comes from this file unless said otherwise."""


@dataclass(frozen=True)
class GoldValue:
    """One labelled sensitive value, as the corpus recorded it.

    Attributes
    ----------
    value
        The exact substring, which is what a leakage check searches for.
    entity_type
        The gold label, a member of
        :class:`ppassist.data_gen.risk_rubric.EntityType`.
    start, end
        Half-open offsets into the example's text.
    """

    value: str
    entity_type: str
    start: int
    end: int


@dataclass(frozen=True)
class Example:
    """One row of a corpus split.

    Attributes
    ----------
    id
        Corpus identifier, e.g. ``test-00085``. Carried through every per-example
        CSV so a number in a table can be traced back to the query that produced
        it.
    text
        The query as generated.
    gold
        Labelled spans, in document order.
    gold_risk
        The rubric's score for this example, on ``0-100``.
    """

    id: str
    text: str
    gold: tuple[GoldValue, ...]
    gold_risk: float

    @property
    def is_clean(self) -> bool:
        """Whether the corpus labelled nothing at all here.

        Clean templates contain no proper nouns, so a span predicted in one is
        unambiguously a false positive rather than a borderline call.
        """
        return not self.gold

    def gold_spans(self) -> list[Span]:
        """Return the gold values as detector-shaped spans."""
        return [
            Span(
                text=value.value,
                start=value.start,
                end=value.end,
                entity_type=value.entity_type,
                detector="gold",
                confidence=1.0,
            )
            for value in self.gold
        ]


def load_split(path: Path = DEFAULT_SPLIT) -> tuple[Example, ...]:
    """Read a JSONL split written by :mod:`ppassist.data_gen.build_dataset`.

    Parameters
    ----------
    path
        The split file.

    Returns
    -------
    tuple[Example, ...]
        Rows in file order. A tuple rather than a list so the result can be
        cached and shared between modules without one of them mutating it.

    Raises
    ------
    FileNotFoundError
        If the split has not been generated.
    """
    if not path.exists():
        msg = f"{path} not found; run python -m ppassist.data_gen.build_dataset"
        raise FileNotFoundError(msg)

    examples: list[Example] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        examples.append(
            Example(
                id=str(row["id"]),
                text=str(row["text"]),
                gold=tuple(
                    GoldValue(
                        value=str(span["value"]),
                        entity_type=str(span["entity_type"]),
                        start=int(span["start"]),
                        end=int(span["end"]),
                    )
                    for span in row["spans"]
                ),
                gold_risk=float(row["gold_risk"]),
            )
        )
    return tuple(examples)


def split_fingerprint(path: Path = DEFAULT_SPLIT) -> str:
    """Return a short SHA-256 of the split file.

    Recorded in the summary so a results table names the exact bytes it was
    computed from. Regenerating the corpus with a different seed or size changes
    this, which is the point: two tables carrying different fingerprints are not
    comparable and should not be presented as though they were.

    Parameters
    ----------
    path
        The split file.

    Returns
    -------
    str
        The first sixteen hex characters of the digest.
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


@cache
def _cached_detections(path: Path) -> tuple[DetectionResult, ...]:
    """Run the standard detector stack over a split, once per process.

    Cached on the path rather than the rows because a list of examples is not
    hashable, and because the path is what identifies the measurement. The
    detector stack is built once here for the same reason
    ``benchmark_pipeline.py`` builds it once: loading spaCy per query would
    dominate every timing in the harness and measure the import rather than the
    engine.
    """
    layers = default_detectors(use_semantic=False)
    return tuple(detect(example.text, detectors=layers) for example in load_split(path))


def detect_split(path: Path = DEFAULT_SPLIT) -> tuple[DetectionResult, ...]:
    """Return what the detection engine found in each row of a split.

    The semantic layer is **off**. It sends the raw query to a provider, so
    enabling it would move the network boundary in front of detection and make
    the harness's own results depend on a model. Any evaluation of that layer
    must be a separate, declared arm rather than the default one.

    Parameters
    ----------
    path
        The split file.

    Returns
    -------
    tuple[DetectionResult, ...]
        One result per example, in file order, aligned with
        :func:`load_split`.
    """
    return _cached_detections(path)


@cache
def _cached_layer_detections(path: Path) -> tuple[tuple[str, tuple[DetectionResult, ...]], ...]:
    """Run each layer of the standard stack over a split **on its own**, once per process.

    Returned as a tuple of pairs rather than a dictionary so the result stays
    hashable and immutable, for the same reason :func:`_cached_detections`
    returns a tuple: a cached value several modules share must not be something
    one of them can mutate.
    """
    examples = load_split(path)
    return tuple(
        (layer.name, tuple(DetectionResult(original_text=e.text, spans=layer.detect(e.text))
                           for e in examples))
        for layer in default_detectors(use_semantic=False)
    )


def detect_split_by_layer(path: Path = DEFAULT_SPLIT) -> dict[str, tuple[DetectionResult, ...]]:
    """Return what each layer found on its own, before overlap resolution.

    :func:`detect_split` reports the engine's *merged* answer, which is the right
    thing to score -- it is what the sanitizer acts on. But it cannot say which
    layer was **capable** of finding something, because :func:`~ppassist.detection.merge_spans`
    keeps one span per region and discards the rest: a value both the pattern
    layer and Presidio found appears in the merged output under exactly one
    detector name. Reading capability off that output would credit the layer that
    happened to win the overlap and hide the other entirely.

    This runs each layer separately so a per-layer question -- which layers cover
    this entity type, did any layer find the span the merged output missed -- can
    be answered from evidence rather than from a table of what each layer is
    meant to do. It is only used by :mod:`eval.error_analysis`; the scored
    numbers all come from the merged pass.

    The semantic layer is excluded, exactly as in :func:`detect_split`.

    Parameters
    ----------
    path
        The split file.

    Returns
    -------
    dict[str, tuple[DetectionResult, ...]]
        Layer name to one result per example, aligned with :func:`load_split`.
    """
    return dict(_cached_layer_detections(path))


def gold_detection(example: Example) -> DetectionResult:
    """Wrap an example's gold spans as a :class:`~ppassist.types.DetectionResult`.

    This is the **oracle** input: feeding a downstream stage what the corpus says
    is there rather than what the engine found. Scoring and sanitisation are both
    measured twice, once on this and once on real detections, because the
    difference between the two is what makes end-to-end error attributable to
    detection alone instead of to a mixture of causes.

    Parameters
    ----------
    example
        The corpus row.

    Returns
    -------
    DetectionResult
        The row's text with its gold spans.
    """
    return DetectionResult(original_text=example.text, spans=example.gold_spans())


def gold_values(examples: Sequence[Example]) -> int:
    """Count labelled values across a set of examples.

    Returns
    -------
    int
        The denominator every leakage figure is reported against.
    """
    return sum(len(example.gold) for example in examples)


def configured_seed() -> int:
    """Return the global ``SEED`` every stochastic component derives from.

    Read through :func:`ppassist.config.get_settings` rather than from the
    environment, so the harness records the same value the pipeline used.
    """
    return get_settings().seed
