"""Is the risk meter calibrated? Predicted risk as a predictor of gold risk.

Run from the repository root::

    python -m eval.calibration
    python -m eval.calibration --split data/synthetic_train.jsonl

:mod:`eval.risk_eval` asks how *close* predicted risk is to gold risk -- MAE,
RMSE, a signed bias. This module asks a different question, the one a meter on a
0-100 dial invites: when the tool says 60, is the true risk around 60? That is
calibration, and it is not the same as accuracy. A meter that reads 10 points low
*everywhere* has a large error and perfect *shape*; a meter that is right on
average but swings wildly bin to bin has a small bias and poor calibration. The
error module cannot separate those; this one is built to.

How it is measured
------------------
Predictions are grouped into fixed-width bins by their own value, and each bin's
mean prediction is compared with the mean gold risk of the queries that fell in
it -- the *reliability diagram*. Three numbers summarise it:

``ECE`` (expected calibration error)
    The bin populations weight the mean absolute gap between predicted and
    observed, in score points. The headline: how far off the meter is, averaged
    over where its needle actually lands.
``MCE`` (maximum calibration error)
    The worst single bin. A large MCE with a small ECE means one region of the
    dial is untrustworthy while the rest is fine.
``Brier-style score``
    The mean squared error between prediction and gold on the 0-1-normalised
    scale. It generalises the classification Brier score to a continuous target,
    where it is simply the mean squared deviation; it is reported as an indicator
    of squared-error calibration, not as the classification statistic of the same
    name.

Two arms, the same decomposition the rest of the harness uses
------------------------------------------------------------
``oracle``
    The scorer on the corpus's own spans. Predicted risk equals gold risk here by
    construction, so its ECE is **0 by design** -- a cross-check that the
    calibration machinery is wired correctly, exactly as the oracle arm elsewhere
    checks the scorer against the rubric.
``end-to-end``
    The scorer on what detection found. Because the oracle arm is zero, every
    point of miscalibration here is **detection** miscalibration read through an
    unchanged scorer.

The signed calibration gap -- the population-weighted mean of predicted minus
observed -- is algebraically the mean signed error :mod:`eval.risk_eval` already
reports. It is recomputed here as an independent cross-check: a difference between
the two would be a wiring defect, not a finding.

What this does and does not establish
-------------------------------------
It establishes whether the meter's needle tracks **this rubric**. It does not
establish that the rubric is right: every weight in ``ppassist/scoring/weights.py``
and ``ppassist/data_gen/risk_rubric.py`` is a researcher-assigned prior, never
estimated from data or validated against human judgement. A perfectly calibrated
meter against a mis-specified rubric is perfectly calibrated to the wrong thing,
and no number here would notice.
"""

from __future__ import annotations

import argparse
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
from eval.report import EvalOutput, print_output, save_figure, write_csv
from eval.stats import bootstrap_ci, format_ci
from ppassist.scoring import RiskScorer

__all__ = ["BinStat", "CalibrationSummary", "expected_calibration_error", "main", "run"]

_BIN_WIDTH = 10.0
"""Width of the prediction bins, in score points.

Fixed-width rather than quantile bins so a reader can see *where* on the dial the
meter drifts. Equal-population bins would hide a systematic error behind uneven
widths, which is the opposite of what a reliability diagram is for. Ten points
gives ten bins across the 0-100 scale, matching
``eval.risk_eval``'s gold-binned panel so the two views use the same resolution.
"""

_NEAR_ZERO_BIAS = 1.0
"""Signed gap, in points, below which the verdict calls the mean bias negligible.

A **reporting threshold for prose only**, not a validated criterion and not a
pass/fail line: it decides whether the generated verdict describes a direction or
calls the bias near-zero. The numbers themselves -- ECE, MCE, the signed gap and
their intervals -- are reported unrounded regardless, so nothing hinges on it.
"""


@dataclass(frozen=True)
class BinStat:
    """One prediction bin of a reliability diagram.

    Attributes
    ----------
    low, high
        Half-open prediction range ``[low, high)`` that defines the bin, except
        the top bin which is closed so a prediction of exactly 100 is counted.
    count
        Queries whose prediction fell in the bin.
    mean_predicted
        Mean prediction in the bin -- the x-coordinate of the reliability point.
    mean_gold
        Mean gold risk of those same queries -- the y-coordinate. A point above
        the identity line (``mean_gold > mean_predicted``) is an under-estimate,
        the unsafe direction for a privacy meter.
    gold_stdev
        Spread of gold risk within the bin, drawn as the error bar.
    """

    low: float
    high: float
    count: int
    mean_predicted: float
    mean_gold: float
    gold_stdev: float

    def as_row(self, arm: str) -> dict[str, object]:
        """Render as a CSV row, tagged with the arm it belongs to."""
        return {
            "arm": arm,
            "bin_low": self.low,
            "bin_high": self.high,
            "count": self.count,
            "mean_predicted": self.mean_predicted,
            "mean_gold": self.mean_gold,
            "gap": self.mean_predicted - self.mean_gold,
            "gold_stdev": self.gold_stdev,
        }


@dataclass(frozen=True)
class CalibrationSummary:
    """Calibration of one arm's predictions against gold risk.

    Attributes
    ----------
    arm
        ``oracle`` or ``end-to-end``.
    count
        Queries summarised.
    ece, mce
        Expected and maximum calibration error, in score points.
    ece_ci
        Bootstrap 95% interval on ECE.
    brier
        Brier-style mean squared error on the 0-1-normalised scale.
    brier_ci
        Bootstrap 95% interval on the Brier-style score.
    signed_gap
        Population-weighted mean of predicted minus observed. Equal to the mean
        signed error in :mod:`eval.risk_eval`; negative is under-estimation.
    verdict
        One sentence, generated from the numbers, describing direction and size.
    """

    arm: str
    count: int
    ece: float
    mce: float
    ece_ci: tuple[float, float]
    brier: float
    brier_ci: tuple[float, float]
    signed_gap: float
    verdict: str

    def as_row(self) -> dict[str, object]:
        """Render as a CSV row, in column order."""
        return {
            "arm": self.arm,
            "queries": self.count,
            "ece": self.ece,
            "ece_ci_low": self.ece_ci[0],
            "ece_ci_high": self.ece_ci[1],
            "mce": self.mce,
            "brier": self.brier,
            "brier_ci_low": self.brier_ci[0],
            "brier_ci_high": self.brier_ci[1],
            "signed_gap": self.signed_gap,
            "verdict": self.verdict,
        }


def _bin_stats(pairs: Sequence[tuple[float, float]]) -> list[BinStat]:
    """Group ``(predicted, gold)`` pairs into fixed-width prediction bins.

    Parameters
    ----------
    pairs
        ``(predicted, gold)`` scores, both on ``0-100``.

    Returns
    -------
    list[BinStat]
        One entry per non-empty bin, in ascending prediction order.
    """
    edges = [index * _BIN_WIDTH for index in range(int(100 / _BIN_WIDTH) + 1)]
    stats: list[BinStat] = []
    for low, high in pairwise(edges):
        # The top bin is closed at both ends so a prediction of exactly 100 lands
        # somewhere rather than being dropped by the half-open rule.
        members = [
            (predicted, gold)
            for predicted, gold in pairs
            if low <= predicted < high or (high == 100 and predicted == 100)
        ]
        if not members:
            continue
        predicted_values = [predicted for predicted, _ in members]
        gold_values = [gold for _, gold in members]
        stats.append(
            BinStat(
                low=low,
                high=high,
                count=len(members),
                mean_predicted=statistics.fmean(predicted_values),
                mean_gold=statistics.fmean(gold_values),
                gold_stdev=statistics.pstdev(gold_values) if len(gold_values) > 1 else 0.0,
            )
        )
    return stats


def expected_calibration_error(pairs: Sequence[tuple[float, float]]) -> float:
    """Return the population-weighted mean absolute gap, in score points.

    Parameters
    ----------
    pairs
        ``(predicted, gold)`` scores.

    Returns
    -------
    float
        ECE, or ``0.0`` for no pairs.

    Examples
    --------
    Predictions that match gold exactly are perfectly calibrated:

    >>> expected_calibration_error([(10.0, 10.0), (90.0, 90.0)])
    0.0
    """
    total = len(pairs)
    if not total:
        return 0.0
    weighted = 0.0
    for stat in _bin_stats(pairs):
        weighted += (stat.count / total) * abs(stat.mean_predicted - stat.mean_gold)
    return weighted


def _maximum_calibration_error(pairs: Sequence[tuple[float, float]]) -> float:
    """Return the largest absolute bin gap, in score points."""
    gaps = [abs(stat.mean_predicted - stat.mean_gold) for stat in _bin_stats(pairs)]
    return max(gaps) if gaps else 0.0


def _brier_score(pairs: Sequence[tuple[float, float]]) -> float:
    """Return the mean squared error on the 0-1-normalised scale.

    A Brier-style quadratic score: for the continuous 0-100 target this is simply
    the mean squared deviation once both sides are divided by 100. It is *not* the
    classification Brier score, and is reported as an indicator of squared-error
    calibration rather than under that name's usual interpretation.
    """
    if not pairs:
        return 0.0
    return statistics.fmean([((predicted - gold) / 100.0) ** 2 for predicted, gold in pairs])


def _signed_gap(pairs: Sequence[tuple[float, float]]) -> float:
    """Return the mean of predicted minus gold, in score points."""
    if not pairs:
        return 0.0
    return statistics.fmean([predicted - gold for predicted, gold in pairs])


def _verdict(arm: str, ece: float, signed_gap: float) -> str:
    """Describe an arm's calibration in one sentence, generated from its numbers.

    Written from the observed sign and size rather than fixed ahead of time, on
    the same principle as the utility module's redaction note: a verdict that
    asserted a direction the numbers no longer showed would be worse than none. If
    a rerun flips the bias, this sentence flips with it.
    """
    if arm == "oracle":
        return "calibrated by construction: the scorer reproduces the rubric on gold spans"
    if abs(signed_gap) <= _NEAR_ZERO_BIAS:
        return (
            f"near-zero mean bias ({signed_gap:+.2f} pts); the residual ECE {ece:.2f} is "
            "unsigned scatter rather than a systematic lean"
        )
    if signed_gap < 0:
        return (
            f"under-confident: the meter reads {abs(signed_gap):.2f} pts low on average "
            f"(ECE {ece:.2f}), which is the unsafe direction -- it under-states risk"
        )
    return (
        f"over-confident: the meter reads {signed_gap:.2f} pts high on average "
        f"(ECE {ece:.2f}), so it over-warns"
    )


def _summarise(arm: str, pairs: Sequence[tuple[float, float]], seed: int) -> CalibrationSummary:
    """Build a :class:`CalibrationSummary` for one arm, intervals included."""
    ece = expected_calibration_error(pairs)
    brier = _brier_score(pairs)
    signed = _signed_gap(pairs)
    return CalibrationSummary(
        arm=arm,
        count=len(pairs),
        ece=ece,
        mce=_maximum_calibration_error(pairs),
        ece_ci=bootstrap_ci(pairs, expected_calibration_error, seed=seed),
        brier=brier,
        brier_ci=bootstrap_ci(pairs, _brier_score, seed=seed),
        signed_gap=signed,
        verdict=_verdict(arm, ece, signed),
    )


def _plot(
    end_to_end: Sequence[BinStat],
    oracle: Sequence[BinStat],
    directory: Path | None,
) -> Path:
    """Draw the reliability diagram beside the per-bin signed gap."""
    import matplotlib.pyplot as plt

    figure, (reliability_axes, gap_axes) = plt.subplots(1, 2, figsize=(11.0, 4.8), dpi=150)

    reliability_axes.plot([0, 100], [0, 100], color="#555555", linewidth=1.0, linestyle="--")
    if oracle:
        reliability_axes.plot(
            [stat.mean_predicted for stat in oracle],
            [stat.mean_gold for stat in oracle],
            "s",
            color="#9e9e9e",
            markersize=4,
            alpha=0.7,
            label="oracle (exact by construction)",
        )
    sizes = [max(20.0, stat.count * 6.0) for stat in end_to_end]
    reliability_axes.errorbar(
        [stat.mean_predicted for stat in end_to_end],
        [stat.mean_gold for stat in end_to_end],
        yerr=[stat.gold_stdev for stat in end_to_end],
        fmt="o-",
        color="#3f6fb5",
        capsize=3,
        linewidth=1.2,
        label="end-to-end",
        zorder=3,
    )
    reliability_axes.scatter(
        [stat.mean_predicted for stat in end_to_end],
        [stat.mean_gold for stat in end_to_end],
        s=sizes,
        color="#3f6fb5",
        alpha=0.35,
        edgecolors="none",
        zorder=2,
    )
    for stat in end_to_end:
        reliability_axes.annotate(
            f"n={stat.count}",
            (stat.mean_predicted, stat.mean_gold),
            textcoords="offset points",
            xytext=(6, -10),
            fontsize=7,
        )
    reliability_axes.set_xlim(0, 100)
    reliability_axes.set_ylim(0, 100)
    reliability_axes.set_xlabel("mean predicted risk (bin)")
    reliability_axes.set_ylabel("mean gold risk (bin)")
    reliability_axes.set_title(
        "Reliability\npoints above the line under-state risk (unsafe)", fontsize=10
    )
    reliability_axes.legend(fontsize=7, loc="upper left", frameon=False)
    reliability_axes.grid(alpha=0.25, linewidth=0.6)
    reliability_axes.set_axisbelow(True)

    centres = [(stat.low + stat.high) / 2 for stat in end_to_end]
    gaps = [stat.mean_predicted - stat.mean_gold for stat in end_to_end]
    colours = ["#c62828" if gap < 0 else "#2e7d32" for gap in gaps]
    gap_axes.bar(centres, gaps, width=_BIN_WIDTH * 0.8, color=colours)
    gap_axes.axhline(0.0, color="#555555", linewidth=1.0)
    gap_axes.set_xlim(0, 100)
    gap_axes.set_xlabel("predicted risk, binned")
    gap_axes.set_ylabel("predicted minus gold (points)")
    gap_axes.set_title(
        "Calibration gap per bin\nred bars under-state risk, green over-state", fontsize=10
    )
    gap_axes.grid(axis="y", alpha=0.25, linewidth=0.6)
    gap_axes.set_axisbelow(True)

    return save_figure(figure, "calibration.png", directory=directory)


def run(split: Path = DEFAULT_SPLIT, *, directory: Path | None = None) -> EvalOutput:
    """Measure calibration of both arms and write the CSVs and figure.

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
    seed = configured_seed()

    oracle_pairs: list[tuple[float, float]] = []
    end_to_end_pairs: list[tuple[float, float]] = []
    for example, detection in zip(examples, detections, strict=True):
        oracle_pairs.append((scorer.score(gold_detection(example)).score, example.gold_risk))
        end_to_end_pairs.append((scorer.score(detection).score, example.gold_risk))

    oracle = _summarise("oracle", oracle_pairs, seed)
    end_to_end = _summarise("end-to-end", end_to_end_pairs, seed)

    metrics_path = write_csv(
        "calibration_metrics.csv", [oracle.as_row(), end_to_end.as_row()], directory=directory
    )

    oracle_bins = _bin_stats(oracle_pairs)
    end_to_end_bins = _bin_stats(end_to_end_pairs)
    bin_rows = [stat.as_row("oracle") for stat in oracle_bins]
    bin_rows += [stat.as_row("end-to-end") for stat in end_to_end_bins]
    bins_path = write_csv("calibration_bins.csv", bin_rows, directory=directory)

    figure_path = _plot(end_to_end_bins, oracle_bins, directory)

    headline = (
        ("queries", str(len(examples))),
        ("oracle ECE (should be 0.00)", f"{oracle.ece:.2f}"),
        ("end-to-end ECE (points)", format_ci(end_to_end.ece, end_to_end.ece_ci, places=2)),
        ("end-to-end MCE (points)", f"{end_to_end.mce:.2f}"),
        ("end-to-end Brier (0-1)", format_ci(end_to_end.brier, end_to_end.brier_ci, places=4)),
        ("end-to-end signed gap (= bias)", f"{end_to_end.signed_gap:+.2f}"),
        ("verdict", end_to_end.verdict),
    )

    notes = (
        "ECE bins predictions by their own value and compares each bin's mean prediction with the "
        "mean gold risk of those queries; risk_eval's panel bins by gold instead, so the two are "
        "complementary views, not the same number.",
        "The signed calibration gap is algebraically the mean signed error risk_eval reports. It "
        "is recomputed here as an independent cross-check: a difference would be a wiring defect.",
        "The oracle arm's ECE is zero by construction, which makes end-to-end miscalibration "
        "attributable to detection rather than to the scorer.",
        "The Brier-style score is the mean squared error on the 0-1 scale, not the classification "
        "Brier statistic; it is an indicator of squared-error calibration.",
        "Calibration is measured against this rubric, whose weights are researcher-assigned "
        "priors. A well-calibrated meter against a mis-specified rubric is calibrated to the "
        "wrong thing.",
    )

    return EvalOutput(
        name="Risk calibration",
        headline=headline,
        notes=notes,
        artifacts=(metrics_path, bins_path, figure_path),
    )


def main(argv: list[str] | None = None) -> int:
    """Run the calibration evaluation from the command line.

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
