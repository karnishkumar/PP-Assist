"""Measure the risk scorer against the gold synthetic split.

Run from the repository root::

    python scripts/benchmark_scoring.py
    python scripts/benchmark_scoring.py --split data/synthetic_train.jsonl

Reports two things, and the separation between them is the point:

**Scorer against rubric, on gold spans.**
    Feed the scorer the corpus's own ground-truth spans. Any error here is the
    two implementations of the calibration disagreeing, which should be zero --
    see the module docstring of :mod:`ppassist.scoring.weights`.

**End to end, detect then score.**
    Feed the scorer whatever :func:`ppassist.detection.detect` found. Error here
    is detection error, propagated through the scorer. Because the first number
    is zero, this one is attributable to detection alone rather than to a
    mixture of causes.

Error is reported signed as well as absolute. For a privacy tool the two
directions are not equivalent: over-estimating risk annoys a user, while
under-estimating it tells them a disclosure is safe when it is not. A low mean
absolute error hiding a systematic under-estimate would be a worse result than
a higher symmetric one, so the share of under-estimates is reported alongside.

This script only measures. Nothing in :mod:`ppassist.scoring` is fitted to the
corpus, and no number here feeds back into the weights -- the corpus is the
yardstick the dissertation reports against, so tuning against it would make
every result circular.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from ppassist.detection import detect
from ppassist.scoring import RiskScorer
from ppassist.types import DetectionResult, RiskCategory, Span


@dataclass(frozen=True)
class ErrorSummary:
    """Predicted-versus-gold agreement for one configuration.

    Attributes
    ----------
    mean_absolute_error, root_mean_squared_error
        Magnitude of disagreement, in score points.
    mean_signed_error
        Predicted minus gold, averaged. Negative means the scorer systematically
        under-reports risk.
    max_absolute_error
        Worst single query.
    underestimates, overestimates, exact
        Query counts by direction, at a tolerance of 0.05 points.
    pearson, spearman
        Linear and rank correlation with the gold score. Rank correlation is the
        more relevant of the two for a meter that is displayed as four bands.
    category_agreement
        Fraction of queries placed in the same band as the gold score.
    milliseconds_per_query
        Mean wall-clock time for the measured stage.
    """

    mean_absolute_error: float
    root_mean_squared_error: float
    mean_signed_error: float
    max_absolute_error: float
    underestimates: int
    overestimates: int
    exact: int
    pearson: float
    spearman: float
    category_agreement: float
    milliseconds_per_query: float


def load_split(path: Path) -> list[dict[str, object]]:
    """Read a JSONL split written by :mod:`ppassist.data_gen.build_dataset`."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def gold_spans(row: dict[str, object]) -> list[Span]:
    """Convert a corpus row's labelled spans into detector-shaped spans.

    Ground truth carries no detector or confidence because it is known rather
    than predicted; both are filled with placeholders. Neither reaches the
    score -- the scorer does not read confidence.
    """
    spans = row["spans"]
    assert isinstance(spans, list)
    return [
        Span(
            text=span["value"],
            start=span["start"],
            end=span["end"],
            entity_type=span["entity_type"],
            detector="gold",
            confidence=1.0,
        )
        for span in spans
    ]


def summarise(
    predicted: Sequence[float],
    gold: Sequence[float],
    predicted_categories: Sequence[RiskCategory],
    gold_categories: Sequence[RiskCategory],
    milliseconds_per_query: float,
) -> ErrorSummary:
    """Build an :class:`ErrorSummary` from paired predicted and gold scores."""
    errors = [p - g for p, g in zip(predicted, gold, strict=True)]
    absolute = [abs(error) for error in errors]
    agreement = sum(p is g for p, g in zip(predicted_categories, gold_categories, strict=True))

    # Correlation is undefined when either series is constant; that only happens
    # on a degenerate split, and reporting 0.0 is honester than crashing.
    try:
        pearson = statistics.correlation(predicted, gold)
        spearman = statistics.correlation(predicted, gold, method="ranked")
    except statistics.StatisticsError:
        pearson = spearman = 0.0

    return ErrorSummary(
        mean_absolute_error=statistics.fmean(absolute),
        root_mean_squared_error=(statistics.fmean([error**2 for error in errors])) ** 0.5,
        mean_signed_error=statistics.fmean(errors),
        max_absolute_error=max(absolute),
        underestimates=sum(error < -0.05 for error in errors),
        overestimates=sum(error > 0.05 for error in errors),
        exact=sum(abs(error) <= 0.05 for error in errors),
        pearson=pearson,
        spearman=spearman,
        category_agreement=agreement / len(gold),
        milliseconds_per_query=milliseconds_per_query,
    )


def report(name: str, summary: ErrorSummary) -> None:
    """Print one configuration's agreement with the gold scores."""
    print(f"\n{name}")
    print(
        f"  error    MAE={summary.mean_absolute_error:.2f}"
        f"  RMSE={summary.root_mean_squared_error:.2f}"
        f"  max={summary.max_absolute_error:.2f}"
    )
    print(
        f"  bias     mean signed={summary.mean_signed_error:+.2f}"
        f"   (under={summary.underestimates} over={summary.overestimates}"
        f" exact={summary.exact})"
    )
    print(f"  rank     pearson={summary.pearson:.3f}  spearman={summary.spearman:.3f}")
    print(f"  category {summary.category_agreement:.3f} agreement with the gold band")
    print(f"  latency  {summary.milliseconds_per_query:.1f} ms/query")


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
    print(f"Scoring benchmark on {args.split} ({len(rows)} queries)")
    print("Measurement only -- nothing here tunes the weights.")

    scorer = RiskScorer()
    thresholds = scorer.config.thresholds

    gold: list[float] = []
    gold_categories: list[RiskCategory] = []
    on_gold_spans: list[float] = []
    on_gold_categories: list[RiskCategory] = []
    end_to_end: list[float] = []
    end_to_end_categories: list[RiskCategory] = []
    gold_elapsed = 0.0
    pipeline_elapsed = 0.0

    for row in rows:
        text = row["text"]
        assert isinstance(text, str)
        gold_risk = row["gold_risk"]
        assert isinstance(gold_risk, int | float)
        gold.append(float(gold_risk))
        gold_categories.append(thresholds.category_for(float(gold_risk)))

        started = time.perf_counter()
        oracle = scorer.score(DetectionResult(original_text=text, spans=gold_spans(row)))
        gold_elapsed += time.perf_counter() - started
        on_gold_spans.append(oracle.score)
        on_gold_categories.append(oracle.category)

        started = time.perf_counter()
        predicted = scorer.score(detect(text))
        pipeline_elapsed += time.perf_counter() - started
        end_to_end.append(predicted.score)
        end_to_end_categories.append(predicted.category)

    report(
        "scorer on gold spans (should be exact: implementation agreement)",
        summarise(
            on_gold_spans,
            gold,
            on_gold_categories,
            gold_categories,
            gold_elapsed * 1000 / len(rows),
        ),
    )
    report(
        "end to end, detect then score (error is detection error)",
        summarise(
            end_to_end,
            gold,
            end_to_end_categories,
            gold_categories,
            pipeline_elapsed * 1000 / len(rows),
        ),
    )

    print("\ncategory confusion, end to end (rows gold, columns predicted)")
    bands = list(RiskCategory)
    confusion: Counter[tuple[RiskCategory, RiskCategory]] = Counter(
        zip(gold_categories, end_to_end_categories, strict=True)
    )
    header = "".join(f"{band.value:>10}" for band in bands)
    print(f"  {'gold':<10}{header}")
    for gold_band in bands:
        cells = "".join(f"{confusion[(gold_band, band)]:>10}" for band in bands)
        print(f"  {gold_band.value:<10}{cells}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
