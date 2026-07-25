"""Measure the detection engine against the gold synthetic split.

Run from the repository root::

    python scripts/benchmark_detection.py
    python scripts/benchmark_detection.py --split data/synthetic_train.jsonl

Reports, for the full engine, for the engine with one layer removed, and for
each layer in isolation:

- **Strict** precision, recall and F1, where a true positive requires the exact
  gold offsets *and* the gold label.
- **Relaxed recall**, where the label must match and the spans need only
  overlap. The gap between the two is boundary disagreement rather than a miss.
- **False positives on clean examples**, the corpus's clean band being text with
  no proper nouns at all, so anything flagged there is unambiguously wrong.
- **Latency** per query.

The ablation row matters as much as the headline. A layer that cannot be removed
and re-measured is a layer whose contribution has been asserted rather than
shown, so each one is stamped onto its spans and can be taken out of the stack.

This script only measures. Nothing in :mod:`ppassist.detection` is fitted to the
corpus, and no threshold here feeds back into the engine -- the corpus is the
yardstick the dissertation reports against, so tuning against it would make
every number circular. One structural gap remains and is genuine, not an
artefact to be corrected away:

``MEDICAL_CONDITION``
    Has no detector at all by design -- see the note in
    :mod:`ppassist.detection.pattern`. Recall is zero until the semantic layer
    has a client.

A second gap, ``ADDRESS``, was structural until :mod:`ppassist.detection.address`
was added: the gold corpus labels a whole postal address as one span while
Presidio has no address entity and emits fragments (``ORGANIZATION`` for a
building name, ``PERSON`` for a street, ``LOCATION`` for a town), so strict
recall for the type was zero. The ablation row is what shows the difference.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ppassist.detection import (
    AddressDetector,
    PatternDetector,
    PresidioDetector,
    detect,
    merge_spans,
)
from ppassist.detection.base import Detector
from ppassist.types import Span

GoldSpan = tuple[int, int, str]
PredSpan = tuple[int, int, str]
PredictFn = Callable[[str], list[Span]]


@dataclass(frozen=True)
class Scores:
    """Aggregate detection scores for one configuration.

    Attributes
    ----------
    true_positives, false_positives, false_negatives
        Strict counts, requiring exact offsets and an exact label match.
    relaxed_true_positives
        Gold spans matched by a prediction of the same label overlapping them
        by at least one character.
    gold_total
        Number of gold spans, the denominator for relaxed recall.
    clean_false_positives
        Spans predicted anywhere in the corpus's clean examples.
    clean_examples
        How many clean examples there were.
    milliseconds_per_query
        Mean wall-clock detection time.
    """

    true_positives: int
    false_positives: int
    false_negatives: int
    relaxed_true_positives: int
    gold_total: int
    clean_false_positives: int
    clean_examples: int
    milliseconds_per_query: float

    @property
    def precision(self) -> float:
        """Strict precision."""
        denominator = self.true_positives + self.false_positives
        return self.true_positives / denominator if denominator else 0.0

    @property
    def recall(self) -> float:
        """Strict recall."""
        denominator = self.true_positives + self.false_negatives
        return self.true_positives / denominator if denominator else 0.0

    @property
    def f1(self) -> float:
        """Harmonic mean of strict precision and recall."""
        total = self.precision + self.recall
        return 2 * self.precision * self.recall / total if total else 0.0

    @property
    def relaxed_recall(self) -> float:
        """Recall counting a same-label overlap as a hit."""
        return self.relaxed_true_positives / self.gold_total if self.gold_total else 0.0


def load_split(path: Path) -> list[dict[str, object]]:
    """Read a JSONL split written by :mod:`ppassist.data_gen.build_dataset`."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def _gold_spans(row: dict[str, object]) -> list[GoldSpan]:
    """Extract ``(start, end, entity_type)`` triples from a corpus row."""
    spans = row["spans"]
    assert isinstance(spans, list)
    return [(s["start"], s["end"], s["entity_type"]) for s in spans]


def score(
    rows: list[dict[str, object]],
    predict: PredictFn,
    per_type: dict[str, list[int]] | None = None,
) -> Scores:
    """Score a prediction function over a split.

    Parameters
    ----------
    rows
        Corpus rows.
    predict
        Callable taking the query text and returning merged spans.
    per_type
        Optional accumulator, updated in place with ``[true_positives,
        relaxed_true_positives, false_negatives]`` keyed by gold entity type.

    Returns
    -------
    Scores
        Aggregate results.
    """
    strict_tp = false_positives = false_negatives = relaxed_tp = 0
    gold_total = clean_false_positives = clean_examples = 0
    elapsed = 0.0

    for row in rows:
        text = row["text"]
        assert isinstance(text, str)
        gold = _gold_spans(row)
        gold_total += len(gold)

        started = time.perf_counter()
        predicted = predict(text)
        elapsed += time.perf_counter() - started

        pred: set[PredSpan] = {(s.start, s.end, s.entity_type) for s in predicted}

        if not gold:
            clean_examples += 1
            clean_false_positives += len(pred)

        claimed: set[PredSpan] = set()
        for span in gold:
            if span in pred and span not in claimed:
                strict_tp += 1
                claimed.add(span)
                if per_type is not None:
                    per_type[span[2]][0] += 1
            else:
                false_negatives += 1
                if per_type is not None:
                    per_type[span[2]][2] += 1
        false_positives += len(pred) - len(claimed)

        claimed_relaxed: set[PredSpan] = set()
        for start, end, label in gold:
            for candidate in pred:
                if candidate in claimed_relaxed or candidate[2] != label:
                    continue
                if candidate[0] < end and start < candidate[1]:
                    relaxed_tp += 1
                    claimed_relaxed.add(candidate)
                    if per_type is not None:
                        per_type[label][1] += 1
                    break

    return Scores(
        true_positives=strict_tp,
        false_positives=false_positives,
        false_negatives=false_negatives,
        relaxed_true_positives=relaxed_tp,
        gold_total=gold_total,
        clean_false_positives=clean_false_positives,
        clean_examples=clean_examples,
        milliseconds_per_query=elapsed * 1000 / len(rows) if rows else 0.0,
    )


def report(name: str, scores: Scores) -> None:
    """Print one configuration's scores."""
    print(f"\n{name}")
    print(
        f"  strict   P={scores.precision:.3f}  R={scores.recall:.3f}  F1={scores.f1:.3f}"
        f"   (tp={scores.true_positives} fp={scores.false_positives}"
        f" fn={scores.false_negatives})"
    )
    print(f"  relaxed  R={scores.relaxed_recall:.3f}   (label match, any character overlap)")
    print(
        f"  clean    {scores.clean_false_positives} false positives"
        f" across {scores.clean_examples} clean examples"
    )
    print(f"  latency  {scores.milliseconds_per_query:.1f} ms/query")


def stack(*layers: Detector) -> PredictFn:
    """Return a prediction function running these layers through the merge stage.

    Used both for single-layer figures and for the ablation that removes one
    layer from the default stack, so a layer's contribution can be read as a
    difference rather than asserted.
    """

    def predict(text: str) -> list[Span]:
        return merge_spans([span for layer in layers for span in layer.detect(text)])

    return predict


def main(argv: list[str] | None = None) -> int:
    """Run the benchmark and print a report.

    Returns
    -------
    int
        Process exit code, ``0`` on success and ``2`` if the split is missing.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--split",
        type=Path,
        default=Path("data/synthetic_test.jsonl"),
        help="corpus split to evaluate against",
    )
    args = parser.parse_args(argv)

    if not args.split.exists():
        print(f"error: {args.split} not found; run python -m ppassist.data_gen.build_dataset")
        return 2

    rows = load_split(args.split)
    print(f"Detection benchmark on {args.split} ({len(rows)} queries)")
    print("Measurement only -- nothing here tunes the engine.")

    per_type: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    report(
        "full engine (pattern + address + presidio)",
        score(rows, lambda t: detect(t).spans, per_type),
    )
    report(
        "ablation: no address layer (pattern + presidio)",
        score(rows, stack(PatternDetector(), PresidioDetector())),
    )
    report("pattern layer alone", score(rows, stack(PatternDetector())))
    report("address layer alone", score(rows, stack(AddressDetector())))
    report("presidio layer alone", score(rows, stack(PresidioDetector())))

    print("\nper entity type, full engine")
    print(f"  {'type':<20} {'gold':>5} {'strict':>7} {'relaxed':>8}")
    for label in sorted(per_type, key=lambda k: -(per_type[k][0] + per_type[k][2])):
        strict_tp, relaxed_tp, false_negatives = per_type[label]
        gold = strict_tp + false_negatives
        strict = strict_tp / gold if gold else 0.0
        relaxed = relaxed_tp / gold if gold else 0.0
        print(f"  {label:<20} {gold:>5} {strict:>7.3f} {relaxed:>8.3f}")

    false_positive_labels: Counter[str] = Counter()
    for row in rows:
        text = row["text"]
        assert isinstance(text, str)
        gold_set = set(_gold_spans(row))
        for span in detect(text).spans:
            if (span.start, span.end, span.entity_type) not in gold_set:
                false_positive_labels[span.entity_type] += 1

    print("\nfalse positives by label, full engine (strict)")
    for label, count in false_positive_labels.most_common():
        print(f"  {label:<20} {count:>5}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
