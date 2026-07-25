"""Predicted privacy risk against the gold rubric: error, bias and calibration.

Run from the repository root::

    python -m eval.risk_eval
    python -m eval.risk_eval --split data/synthetic_train.jsonl

Two arms, and the separation between them is what makes the result usable:

``oracle``
    The scorer given the corpus's own spans. Error here would mean the scorer and
    the rubric disagree about arithmetic, and it is expected to be exactly zero
    -- ``ppassist/scoring/`` and ``ppassist/data_gen/risk_rubric.py`` implement
    the same calibration twice, on purpose, without importing each other.
``end-to-end``
    The scorer given what the detection engine found. Because the first arm is
    zero, every point of error here is **detection** error read through an
    unchanged scorer, rather than a mixture of two causes that cannot be
    separated afterwards.

Error is reported signed as well as absolute. The two directions are not
equivalent for a privacy tool: over-estimating risk annoys a user, while
under-estimating it tells them a disclosure is safe when it is not. A flattering
mean absolute error concealing a systematic under-estimate would be the worse
result, so the bias and the count of under-estimates are reported beside it.

What agreement here does and does not establish
-----------------------------------------------
It establishes that the scorer reproduces **this rubric**. It does not establish
that the rubric is right. Every weight in ``ppassist/scoring/weights.py`` and in
``ppassist/data_gen/risk_rubric.py`` is a researcher-assigned prior, informed by
the UK GDPR special-category distinction and the re-identification literature but
never estimated from data or validated against human judgement. No number this
module produces is evidence about whether the 0-100 scale matches what a person
would consider risky.
"""

from __future__ import annotations

import argparse
import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

from eval.corpus import (
    DEFAULT_SPLIT,
    Example,
    configured_seed,
    detect_split,
    gold_detection,
    load_split,
)
from eval.report import RISK_COLOURS, EvalOutput, print_output, save_figure, write_csv
from eval.stats import bootstrap_ci, format_ci
from ppassist.scoring import RiskScorer
from ppassist.types import RiskCategory

__all__ = ["ErrorSummary", "main", "run"]

_CALIBRATION_BIN_WIDTH = 10.0
"""Width of the gold-risk bins in the calibration panel, in score points.

Fixed-width rather than quantile bins: the corpus's risk distribution is uneven,
so deciles would produce bins of wildly different widths and a reader could not
tell a systematic bias from an artefact of the binning.
"""


@dataclass(frozen=True)
class ErrorSummary:
    """Agreement between one arm's scores and the gold rubric.

    Attributes
    ----------
    arm
        ``oracle`` or ``end-to-end``.
    mean_absolute_error, root_mean_squared_error
        Magnitude of disagreement, in score points. RMSE is reported beside MAE
        because it is the one that notices a small number of large errors, which
        is the failure mode a mean would hide.
    mean_signed_error
        Predicted minus gold, averaged. Negative means risk is systematically
        under-reported, which is the unsafe direction.
    max_absolute_error
        Worst single query.
    underestimates, overestimates, exact
        Query counts by direction, at a tolerance of 0.05 points.
    pearson, spearman
        Linear and rank correlation. Rank matters more for a meter displayed as
        four bands than the linear figure does.
    band_agreement
        Fraction of queries placed in the same band as the gold score. The number
        closest to what a user actually sees.
    """

    arm: str
    mean_absolute_error: float
    root_mean_squared_error: float
    mean_signed_error: float
    max_absolute_error: float
    underestimates: int
    overestimates: int
    exact: int
    pearson: float
    spearman: float
    band_agreement: float

    def as_row(self) -> dict[str, object]:
        """Render as a CSV row, in column order."""
        return {
            "arm": self.arm,
            "mae": self.mean_absolute_error,
            "rmse": self.root_mean_squared_error,
            "mean_signed_error": self.mean_signed_error,
            "max_absolute_error": self.max_absolute_error,
            "underestimates": self.underestimates,
            "overestimates": self.overestimates,
            "within_0.05": self.exact,
            "pearson": self.pearson,
            "spearman": self.spearman,
            "band_agreement": self.band_agreement,
        }


def summarise(
    arm: str,
    predicted: Sequence[float],
    gold: Sequence[float],
    predicted_bands: Sequence[RiskCategory],
    gold_bands: Sequence[RiskCategory],
) -> ErrorSummary:
    """Build an :class:`ErrorSummary` from paired predicted and gold scores.

    Parameters
    ----------
    arm
        Name of the configuration being summarised.
    predicted, gold
        Paired scores, same length and order.
    predicted_bands, gold_bands
        The bands those scores fall into.

    Returns
    -------
    ErrorSummary
        The summary.
    """
    errors = [p - g for p, g in zip(predicted, gold, strict=True)]
    absolute = [abs(error) for error in errors]
    agreement = sum(p is g for p, g in zip(predicted_bands, gold_bands, strict=True))

    # Correlation is undefined when either series is constant. That happens only
    # on a degenerate split -- a tiny sample in a test, most likely -- and
    # reporting 0.0 is honester than crashing a whole harness over it.
    try:
        pearson = statistics.correlation(predicted, gold)
        spearman = statistics.correlation(predicted, gold, method="ranked")
    except statistics.StatisticsError:
        pearson = spearman = 0.0

    return ErrorSummary(
        arm=arm,
        mean_absolute_error=statistics.fmean(absolute),
        root_mean_squared_error=statistics.fmean([error**2 for error in errors]) ** 0.5,
        mean_signed_error=statistics.fmean(errors),
        max_absolute_error=max(absolute),
        underestimates=sum(error < -0.05 for error in errors),
        overestimates=sum(error > 0.05 for error in errors),
        exact=sum(abs(error) <= 0.05 for error in errors),
        pearson=pearson,
        spearman=spearman,
        band_agreement=agreement / len(gold),
    )


def _plot(
    gold: Sequence[float],
    predicted: Sequence[float],
    gold_bands: Sequence[RiskCategory],
    directory: Path | None,
) -> Path:
    """Draw the scatter against the identity line, and calibration by gold bin."""
    import matplotlib.pyplot as plt

    figure, (scatter_axes, calibration_axes) = plt.subplots(1, 2, figsize=(11.0, 4.8), dpi=150)

    for band in RiskCategory:
        xs = [g for g, b in zip(gold, gold_bands, strict=True) if b is band]
        ys = [p for p, b in zip(predicted, gold_bands, strict=True) if b is band]
        if xs:
            scatter_axes.scatter(
                xs,
                ys,
                s=18,
                alpha=0.75,
                color=RISK_COLOURS[band.value],
                label=f"gold {band.value} (n={len(xs)})",
                edgecolors="none",
            )
    scatter_axes.plot([0, 100], [0, 100], color="#555555", linewidth=1.0, linestyle="--")
    scatter_axes.set_xlim(0, 100)
    scatter_axes.set_ylim(0, 100)
    scatter_axes.set_xlabel("gold risk (rubric)")
    scatter_axes.set_ylabel("predicted risk (detect then score)")
    scatter_axes.set_title(
        "Predicted against gold\npoints below the line under-report risk", fontsize=10
    )
    scatter_axes.legend(fontsize=7, loc="upper left", frameon=False)
    scatter_axes.grid(alpha=0.25, linewidth=0.6)
    scatter_axes.set_axisbelow(True)

    edges = [i * _CALIBRATION_BIN_WIDTH for i in range(int(100 / _CALIBRATION_BIN_WIDTH) + 1)]
    centres: list[float] = []
    means: list[float] = []
    deviations: list[float] = []
    counts: list[int] = []
    for low, high in pairwise(edges):
        # The top bin is closed at both ends so a gold score of exactly 100 is
        # counted somewhere rather than dropped by the half-open rule.
        members = [
            p
            for p, g in zip(predicted, gold, strict=True)
            if low <= g < high or (high == 100 and g == 100)
        ]
        if not members:
            continue
        centres.append((low + high) / 2)
        means.append(statistics.fmean(members))
        deviations.append(statistics.pstdev(members) if len(members) > 1 else 0.0)
        counts.append(len(members))

    calibration_axes.errorbar(
        centres, means, yerr=deviations, fmt="o-", color="#3f6fb5", capsize=3, linewidth=1.2
    )
    calibration_axes.plot([0, 100], [0, 100], color="#555555", linewidth=1.0, linestyle="--")
    for centre, mean, count in zip(centres, means, counts, strict=True):
        calibration_axes.annotate(
            f"n={count}", (centre, mean), textcoords="offset points", xytext=(6, -10), fontsize=7
        )
    calibration_axes.set_xlim(0, 100)
    calibration_axes.set_ylim(0, 100)
    calibration_axes.set_xlabel(f"gold risk, binned every {_CALIBRATION_BIN_WIDTH:g} points")
    calibration_axes.set_ylabel("mean predicted risk")
    calibration_axes.set_title(
        "Calibration\nbars are one standard deviation within the bin", fontsize=10
    )
    calibration_axes.grid(alpha=0.25, linewidth=0.6)
    calibration_axes.set_axisbelow(True)

    return save_figure(figure, "risk_scatter.png", directory=directory)


def run(split: Path = DEFAULT_SPLIT, *, directory: Path | None = None) -> EvalOutput:
    """Score both arms against the gold rubric and write the CSVs and figure.

    Parameters
    ----------
    split
        Corpus split to evaluate against.
    directory
        Override the output directory.

    Returns
    -------
    EvalOutput
        Headline metrics, caveats and the files written.
    """
    examples: Sequence[Example] = load_split(split)
    detections = detect_split(split)
    scorer = RiskScorer()
    thresholds = scorer.config.thresholds

    gold: list[float] = []
    gold_bands: list[RiskCategory] = []
    oracle: list[float] = []
    oracle_bands: list[RiskCategory] = []
    predicted: list[float] = []
    predicted_bands: list[RiskCategory] = []
    per_example: list[dict[str, object]] = []

    for example, detection in zip(examples, detections, strict=True):
        gold.append(example.gold_risk)
        gold_bands.append(thresholds.category_for(example.gold_risk))

        oracle_score = scorer.score(gold_detection(example))
        oracle.append(oracle_score.score)
        oracle_bands.append(oracle_score.category)

        predicted_score = scorer.score(detection)
        predicted.append(predicted_score.score)
        predicted_bands.append(predicted_score.category)

        per_example.append(
            {
                "example_id": example.id,
                "gold_risk": example.gold_risk,
                "gold_band": gold_bands[-1].value,
                "oracle_risk": oracle_score.score,
                "predicted_risk": predicted_score.score,
                "predicted_band": predicted_score.category.value,
                "error": predicted_score.score - example.gold_risk,
                "abs_error": abs(predicted_score.score - example.gold_risk),
                "gold_spans": len(example.gold),
                "detected_spans": len(detection.spans),
            }
        )

    summaries = [
        summarise("oracle", oracle, gold, oracle_bands, gold_bands),
        summarise("end-to-end", predicted, gold, predicted_bands, gold_bands),
    ]

    metrics_path = write_csv(
        "risk_metrics.csv", [summary.as_row() for summary in summaries], directory=directory
    )
    per_example_path = write_csv("risk_per_example.csv", per_example, directory=directory)
    figure_path = _plot(gold, predicted, gold_bands, directory)

    oracle_summary, end_to_end = summaries
    worst = max(per_example, key=lambda row: float(str(row["abs_error"])))
    order = list(RiskCategory)
    lower_band = sum(
        order.index(predicted_band) < order.index(gold_band)
        for predicted_band, gold_band in zip(predicted_bands, gold_bands, strict=True)
    )

    # Bootstrap intervals on the two headline error figures, resampling the
    # per-query end-to-end errors. The interval is sampling noise within this
    # corpus, not evidence about real text -- the detection gap driving the bias
    # is the same one every section names.
    errors = [
        predicted_score - gold_score
        for predicted_score, gold_score in zip(predicted, gold, strict=True)
    ]

    def _mae(sample: Sequence[float]) -> float:
        return statistics.fmean([abs(error) for error in sample])

    def _rmse(sample: Sequence[float]) -> float:
        return math.sqrt(statistics.fmean([error**2 for error in sample]))

    seed = configured_seed()
    mae_ci = bootstrap_ci(errors, _mae, seed=seed)
    rmse_ci = bootstrap_ci(errors, _rmse, seed=seed)

    headline = (
        ("queries", str(len(examples))),
        ("oracle MAE (should be 0.00)", f"{oracle_summary.mean_absolute_error:.2f}"),
        ("end-to-end MAE", format_ci(end_to_end.mean_absolute_error, mae_ci, places=2)),
        ("end-to-end RMSE", format_ci(end_to_end.root_mean_squared_error, rmse_ci, places=2)),
        ("end-to-end bias (signed)", f"{end_to_end.mean_signed_error:+.2f}"),
        ("end-to-end Spearman", f"{end_to_end.spearman:.3f}"),
        ("band agreement", f"{end_to_end.band_agreement:.3f}"),
        (
            "direction",
            f"{end_to_end.underestimates} under, {end_to_end.overestimates} over, "
            f"{end_to_end.exact} within 0.05",
        ),
        ("queries banded below gold", str(lower_band)),
        ("worst query", f"{worst['example_id']} ({float(str(worst['abs_error'])):.2f} points)"),
    )

    notes = (
        "The oracle arm is an implementation-agreement check, not a result: the scorer and the "
        "rubric are two independent implementations of one calibration and are expected to agree "
        "exactly. A non-zero MAE there invalidates the decomposition the end-to-end arm relies on.",
        "End-to-end error is detection error read through an unchanged scorer. It is biased "
        "downward, which is the unsafe direction, and the cause is missed spans rather than "
        "mis-weighted ones.",
        "Agreement measures whether the scorer reproduces this rubric, not whether the rubric is "
        "right. Every weight on both sides is a researcher-assigned prior.",
        "The density term ships disabled, because gold risk is a function of entity types alone "
        "and cannot have one; these numbers are therefore measured with it off.",
    )

    return EvalOutput(
        name="Risk scoring",
        headline=headline,
        notes=notes,
        artifacts=(metrics_path, per_example_path, figure_path),
    )


def main(argv: list[str] | None = None) -> int:
    """Run the risk evaluation from the command line.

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
