"""Measure what sanitisation actually removes, end to end, on the gold split.

Run from the repository root::

    python scripts/benchmark_reformulation.py
    python scripts/benchmark_reformulation.py --split data/synthetic_train.jsonl

The property that matters is not "did the sanitizer replace the spans it was
given" -- it did, by construction, and a unit test pins it. It is **whether a
sensitive value known to be in the query is still in the text that would be
sent**. That question can only be asked against ground truth, so this script
runs the real detection engine, sanitizes with the default policy, and then
checks every *gold* value against the output.

Two configurations are reported, and the gap between them is the whole point:

``gold spans``
    Sanitizing what the corpus says is there. Leakage here would be a defect in
    :mod:`ppassist.reformulation`.
``detected spans``
    Sanitizing what the engine found. Leakage here is detection recall arriving
    at the network boundary, which is where it stops being an accuracy number
    and starts being a disclosure.

Whole-value survival alone would flatter a partial detection: an engine that
found ``Fletcher`` inside ``Amy Fletcher`` removes the gold value as a *string*
while leaving half of it on the page. So coverage is reported beside it -- what
share of each gold value's characters any detected span accounted for -- and
"fully covered" is the stricter and more honest of the two figures.

Also reported: the strategy mix, so a change of policy is visible as a change in
the numbers; round-trip integrity, since a mapping that cannot restore its own
placeholders would make the whole design pointless; and latency.

This script only measures. No policy, phrase or fallback in
:mod:`ppassist.reformulation` is fitted to the corpus -- the tables encode
choices argued in the module docstrings, and tuning them against the split the
dissertation reports would make every number circular.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from ppassist.detection import detect
from ppassist.reformulation import de_pseudonymize, sanitize
from ppassist.types import DetectionResult, Span

GoldValue = tuple[str, str]


def load_split(path: Path) -> list[dict[str, object]]:
    """Read a JSONL split written by :mod:`ppassist.data_gen.build_dataset`."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def gold_values(row: dict[str, object]) -> list[GoldValue]:
    """Return ``(value, entity_type)`` for every labelled span in a row."""
    spans = row["spans"]
    assert isinstance(spans, list)
    return [(entry["value"], entry["entity_type"]) for entry in spans]


def gold_detection(row: dict[str, object]) -> DetectionResult:
    """Turn a row's gold spans into a detection result the sanitizer accepts."""
    text = row["text"]
    assert isinstance(text, str)
    spans = row["spans"]
    assert isinstance(spans, list)
    return DetectionResult(
        original_text=text,
        spans=[
            Span(
                text=entry["value"],
                start=entry["start"],
                end=entry["end"],
                entity_type=entry["entity_type"],
                detector="gold",
                confidence=1.0,
            )
            for entry in spans
        ],
    )


def coverage(row: dict[str, object], detection: DetectionResult) -> tuple[int, int, int]:
    """Count gold spans fully, partly and not at all covered by detected spans.

    Character coverage rather than span matching: the question here is not
    whether the engine agreed with the gold offsets but how much of a sensitive
    value reached the sanitizer at all. A gold span only partly covered leaves
    the rest of itself in the query even though the value, as a whole string, is
    gone.
    """
    spans = row["spans"]
    assert isinstance(spans, list)
    covered_positions = {
        position for span in detection.spans for position in range(span.start, span.end)
    }

    full = partial = missed = 0
    for entry in spans:
        positions = range(entry["start"], entry["end"])
        hits = sum(position in covered_positions for position in positions)
        if hits == 0:
            missed += 1
        elif hits == len(positions):
            full += 1
        else:
            partial += 1
    return full, partial, missed


def report(name: str, rows: list[dict[str, object]], *, use_detection: bool) -> None:
    """Sanitize every row one way and print what survived.

    Parameters
    ----------
    name
        Label for the configuration.
    rows
        Corpus rows.
    use_detection
        Run the detection engine, rather than handing the sanitizer the gold
        spans.
    """
    leaked_by_type: Counter[str] = Counter()
    gold_total: Counter[str] = Counter()
    strategies: Counter[str] = Counter()
    leaking_queries = 0
    broken_round_trips = 0
    fully_covered = partly_covered = uncovered = 0
    elapsed = 0.0

    for row in rows:
        text = row["text"]
        assert isinstance(text, str)

        started = time.perf_counter()
        detection = detect(text) if use_detection else gold_detection(row)
        sanitized, mapping, reformulations = sanitize(text, detection)
        elapsed += time.perf_counter() - started

        full, partial, missed = coverage(row, detection)
        fully_covered += full
        partly_covered += partial
        uncovered += missed

        for reformulation in reformulations:
            strategies[reformulation.strategy.value] += 1

        leaked_here = 0
        for value, entity_type in gold_values(row):
            gold_total[entity_type] += 1
            if value in sanitized:
                leaked_by_type[entity_type] += 1
                leaked_here += 1
        leaking_queries += bool(leaked_here)

        restored = de_pseudonymize(sanitized, mapping)
        if any(original not in restored for original in mapping.values()):
            broken_round_trips += 1

    total_gold = sum(gold_total.values())
    total_leaked = sum(leaked_by_type.values())
    print(f"\n{name}")
    print(
        f"  values    {total_leaked} of {total_gold} gold values survive"
        f"  ({total_leaked / total_gold:.3f})"
        if total_gold
        else "  values    no gold values"
    )
    print(f"  queries   {leaking_queries} of {len(rows)} carry at least one surviving value")
    if total_gold:
        print(
            f"  coverage  {fully_covered} fully covered, {partly_covered} partly, "
            f"{uncovered} untouched  (fully {fully_covered / total_gold:.3f})"
        )
    print(f"  roundtrip {broken_round_trips} of {len(rows)} mappings fail to restore")
    print(f"  latency   {elapsed * 1000 / len(rows):.1f} ms/query" if rows else "")
    print(f"  strategy  {dict(strategies.most_common())}")

    if leaked_by_type:
        print("  surviving by entity type")
        for entity_type, count in leaked_by_type.most_common():
            total = gold_total[entity_type]
            print(f"    {entity_type:<20} {count:>4} of {total:>4}  ({count / total:.3f})")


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
    print(f"Reformulation benchmark on {args.split} ({len(rows)} queries)")
    print("Measurement only -- no policy or phrase is tuned against the corpus.")

    report("gold spans (sanitizer alone)", rows, use_detection=False)
    report("detected spans (detect -> sanitize)", rows, use_detection=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
