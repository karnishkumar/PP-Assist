"""Measure the pipeline stages that can be measured without a provider.

Run from the repository root::

    python scripts/benchmark_pipeline.py
    python scripts/benchmark_pipeline.py --split data/synthetic_train.jsonl

What this script does **not** measure is the important part, so it is said
first: **no utility figure appears here, and none can.** Utility is whether a
sanitized query still gets a useful answer, which needs a real model and a
judgement about its output. That is phase 10. Running this benchmark under the
canned backend produces latency and refusal counts, not evidence about answers,
and the strategy mix and timings must never be presented as a
privacy-versus-utility trade-off.

Three things here *are* real numbers.

``refusal rate``
    How often the boundary check declines to send. Its cause is always the same
    -- a value the engine caught in one place and missed a repeat of elsewhere --
    so this is the operational cost of `block_on_leak`, and a deployment needs
    it before turning the default on.
``stage latency``
    Wall clock per stage with the model call removed, which is the part of the
    system this project actually wrote. Under the mock the ``llm`` column is
    the cost of a string operation and means nothing; it is printed anyway so
    that its size relative to the rest is obvious rather than implied.
``what reaches the boundary in each arm``
    Gold values present in the text that would be sent, protected against
    baseline. The baseline column is the control: it is what an unprotected
    interface discloses, counted on the same queries.

The end-to-end privacy numbers this repeats from ``benchmark_reformulation.py``
are deliberately recomputed through the pipeline rather than cited, because the
pipeline is what a user would actually run, and a difference between the two
would be a wiring defect worth finding.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import Counter
from pathlib import Path

from ppassist.config import get_settings
from ppassist.detection import default_detectors
from ppassist.llm.mock import MockClient
from ppassist.pipeline import Pipeline
from ppassist.types import PipelineResult


def load_split(path: Path) -> list[dict[str, object]]:
    """Read a JSONL split written by :mod:`ppassist.data_gen.build_dataset`."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def gold_values(row: dict[str, object]) -> list[tuple[str, str]]:
    """Return ``(value, entity_type)`` for every labelled span in a row."""
    spans = row["spans"]
    assert isinstance(spans, list)
    return [(entry["value"], entry["entity_type"]) for entry in spans]


def provenance(results: list[tuple[PipelineResult, dict[str, object]]]) -> str:
    """Describe which backend actually answered, read off the runs themselves.

    Printed on every arm's heading rather than once at the top of the report,
    because a table gets copied one block at a time and a heading is what
    travels with it. Derived from
    :attr:`~ppassist.types.PipelineResult.provider` rather than from this
    script's own belief about what it configured: a run that silently fell back
    to a different backend would otherwise be reported under the wrong name.
    """
    seen = sorted({f"{result.provider}/{result.model}" for result, _ in results if result.provider})
    if not seen:
        return "no provider was called"
    label = ", ".join(seen)
    if any(result.provider == "mock" for result, _ in results):
        return f"{label} -- CANNED replies, not evidence about a model"
    return label


def report(name: str, results: list[tuple[PipelineResult, dict[str, object]]]) -> None:
    """Print what one arm did."""
    stages = ("detect", "score", "sanitize", "llm", "rehydrate", "total")
    timings: dict[str, list[float]] = {stage: [] for stage in stages}
    surviving: Counter[str] = Counter()
    gold_total: Counter[str] = Counter()
    refused = 0
    answered = 0
    leaking_queries = 0

    for result, row in results:
        for stage in stages:
            if stage in result.timings_ms:
                timings[stage].append(result.timings_ms[stage])

        refused += result.blocked
        answered += result.llm_response is not None

        sent = result.sent_query if not result.blocked else ""
        leaked_here = 0
        for value, entity_type in gold_values(row):
            gold_total[entity_type] += 1
            if value in sent:
                surviving[entity_type] += 1
                leaked_here += 1
        leaking_queries += bool(leaked_here)

    total_gold = sum(gold_total.values())
    total_surviving = sum(surviving.values())
    count = len(results)

    print(f"\n{name}   [backend: {provenance(results)}]")
    print(f"  answered   {answered} of {count}")
    print(f"  refused    {refused} of {count}  ({refused / count:.3f})")
    print(
        f"  reaching   {total_surviving} of {total_gold} gold values "
        f"({total_surviving / total_gold:.3f}) in {leaking_queries} of {count} queries"
    )
    parts = [
        f"{stage} {statistics.mean(values):.2f}" for stage, values in timings.items() if values
    ]
    print(f"  latency    {', '.join(parts)}  (ms, mean)")
    if surviving:
        print("  reaching the boundary by entity type")
        for entity_type, number in surviving.most_common():
            total = gold_total[entity_type]
            print(f"    {entity_type:<20} {number:>4} of {total:>4}  ({number / total:.3f})")


def main(argv: list[str] | None = None) -> int:
    """Run both arms over a split and print a report.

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
    settings = get_settings()
    print(f"Pipeline benchmark on {args.split} ({len(rows)} queries)")
    print(f"Seed {settings.seed}. NO utility is measured here and none can be.")
    print("Measurement only -- nothing in the pipeline is tuned against the corpus.")
    print("Every arm below carries the backend that produced it in its heading.")

    # One detector stack, built once: loading spaCy per query would dominate
    # every timing in the table and measure the import rather than the engine.
    layers = default_detectors(use_semantic=False)

    # Warm it before timing anything. Presidio and spaCy do a large amount of
    # work on their first call, and without this the arm that happens to run
    # first carries all of it -- which reads off the table as detection being
    # cheaper in baseline mode, a difference that does not exist.
    Pipeline(client=MockClient(), detectors=layers).run(str(rows[0]["text"]), use_semantic=False)

    started = time.perf_counter()
    for privacy_on in (True, False):
        pipeline = Pipeline(client=MockClient(), detectors=layers)
        arm = [
            (pipeline.run(str(row["text"]), privacy_on=privacy_on, use_semantic=False), row)
            for row in rows
        ]
        report("protected (privacy_on=True)" if privacy_on else "baseline (privacy_on=False)", arm)

    print(f"\nwall clock  {time.perf_counter() - started:.1f}s for {2 * len(rows)} runs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
