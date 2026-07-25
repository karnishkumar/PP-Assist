"""What each detection layer adds, and what the co-occurrence multiplier is worth.

Run from the repository root::

    python -m eval.ablation
    python -m eval.ablation --split data/synthetic_train.jsonl

A comparison table (:mod:`eval.compare_all`) says which whole system wins; an
ablation says *where the win comes from*. Two ablations live here.

Detection layers, added one at a time
-------------------------------------
Starting from the deterministic ``pattern`` + ``address`` layers, the off-the-shelf
Presidio layer, then the fine-tuned model, then the semantic layer are added in
turn. Each step's precision, recall, F1 and leakage reduction are reported, and --
the point of an ablation -- so is the **marginal** change each addition made,
with a paired bootstrap interval so a reader can tell a real contribution from
noise. The interval on a delta is paired: the same resampled queries are scored
under both stacks and the difference taken, which removes the variance the two
stacks share and leaves only the variance of the change.

The co-occurrence multiplier, on against off
--------------------------------------------
The scorer raises risk above the sum of its parts when identifying combinations
co-occur -- a name with an address, a name with a health condition. This ablation
turns those rules off (an empty rule set, so the multiplier is always 1) and
scores the corpus again against the gold rubric. On **gold spans** the on arm
reproduces the rubric exactly, so the off arm's error is precisely the risk the
multiplier accounts for; the end-to-end arm shows the same change carried through
real detection. It is reported both ways.

Honesty, in the two forms it takes here
---------------------------------------
Nothing here is tuned; every number is a measurement on synthetic text, and the
semantic layer is inactive offline so its marginal row will read as roughly zero
-- which is the honest finding, not a defect. And the co-occurrence rules are
researcher-assigned priors: this ablation shows how much they move the score, not
whether the score they produce is *right*, which no measurement against a rubric
built from the same priors could establish.
"""

from __future__ import annotations

import argparse
import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from eval.baselines import (
    Condition,
    ConditionRun,
    ExampleMetrics,
    LayerFactory,
    bootstrap_ci,
    leakage_reduction,
    micro_f1,
    precision_recall,
    run_condition,
)
from eval.corpus import (
    DEFAULT_SPLIT,
    Example,
    configured_seed,
    detect_split,
    gold_detection,
    load_split,
)
from eval.report import EvalOutput, print_output, save_figure, write_csv
from eval.similarity import get_backend
from ppassist.scoring import RiskScorer
from ppassist.scoring.weights import ScoringConfig
from ppassist.types import DetectionResult

__all__ = ["LayerStep", "ScoreError", "main", "run"]


def _ladder() -> tuple[Condition, ...]:
    """Return the cumulative detector stacks, weakest first.

    Modelled as :class:`~eval.baselines.Condition` objects so the ladder reuses
    :func:`~eval.baselines.run_condition` and counts spans exactly as the
    comparison does. All run with protection on, so leakage reduction is defined
    at every step. ``L2`` and ``L3`` require the trained model and are reported
    unavailable together when there is none.
    """
    return (
        Condition(
            "L0", "pattern + address", True, ("pattern", "address"), (), "deterministic only"
        ),
        Condition(
            "L1", "+ presidio", True, ("pattern", "address", "presidio"), (), "add off-the-shelf"
        ),
        Condition(
            "L2",
            "+ trained",
            True,
            ("pattern", "address", "presidio", "trained"),
            ("trained",),
            "add the fine-tuned model",
        ),
        Condition(
            "L3",
            "+ semantic",
            True,
            ("pattern", "address", "presidio", "trained", "semantic"),
            ("trained",),
            "add the LLM layer (inactive offline)",
        ),
    )


def _precision(units: Sequence[ExampleMetrics]) -> float:
    """Micro precision over per-example records."""
    return precision_recall(units)[0]


def _recall(units: Sequence[ExampleMetrics]) -> float:
    """Micro recall over per-example records."""
    return precision_recall(units)[1]


_Stat = Callable[[Sequence[ExampleMetrics]], float]

_LADDER_METRICS: tuple[tuple[str, _Stat], ...] = (
    ("precision", _precision),
    ("recall", _recall),
    ("f1", micro_f1),
    ("leak", leakage_reduction),
)


@dataclass(frozen=True)
class LayerStep:
    """One rung of the detection-layer ladder, with absolute and marginal metrics.

    Attributes
    ----------
    key, name
        Identifier and title of the cumulative stack.
    available
        Whether the stack ran. ``False`` when a required layer was missing.
    reason
        Why an unavailable step could not run.
    semantic_live
        Whether the semantic layer contributed at this step.
    points
        Metric name to point estimate, for ``precision``, ``recall``, ``f1`` and
        ``leak``.
    intervals
        Metric name to its 95% bootstrap interval.
    deltas
        Metric name to ``(point, low, high)`` for the marginal change from the
        previous available step. Empty on the first step, which has no predecessor.
    """

    key: str
    name: str
    available: bool
    reason: str
    semantic_live: bool
    points: dict[str, float]
    intervals: dict[str, tuple[float, float]]
    deltas: dict[str, tuple[float, float, float]]

    def as_row(self) -> dict[str, object]:
        """Render as a CSV row, in column order."""
        row: dict[str, object] = {
            "step": self.key,
            "name": self.name,
            "available": self.available,
            "semantic_live": self.semantic_live,
        }
        for metric, _ in _LADDER_METRICS:
            interval = self.intervals.get(metric)
            row[metric] = self.points.get(metric) if self.available else None
            row[f"{metric}_ci_low"] = interval[0] if interval else None
            row[f"{metric}_ci_high"] = interval[1] if interval else None
        for metric, _ in _LADDER_METRICS:
            delta = self.deltas.get(metric)
            row[f"delta_{metric}"] = delta[0] if delta else None
            row[f"delta_{metric}_ci_low"] = delta[1] if delta else None
            row[f"delta_{metric}_ci_high"] = delta[2] if delta else None
        return row


def _paired_delta(
    current: Sequence[ExampleMetrics],
    previous: Sequence[ExampleMetrics],
    statistic: _Stat,
    seed: int,
) -> tuple[float, float, float]:
    """Return the marginal change in a statistic and its paired bootstrap interval."""
    point = statistic(current) - statistic(previous)
    pairs = list(zip(current, previous, strict=True))

    def delta(sample: Sequence[tuple[ExampleMetrics, ExampleMetrics]]) -> float:
        return statistic([pair[0] for pair in sample]) - statistic([pair[1] for pair in sample])

    low, high = bootstrap_ci(pairs, delta, seed=seed)
    return point, low, high


def _layer_steps(runs: Sequence[ConditionRun], seed: int) -> list[LayerStep]:
    """Turn cumulative-stack runs into rungs with absolute and marginal metrics."""
    steps: list[LayerStep] = []
    previous_units: Sequence[ExampleMetrics] | None = None

    for run in runs:
        if not run.available:
            steps.append(
                LayerStep(
                    key=run.condition.key,
                    name=run.condition.name,
                    available=False,
                    reason=run.reason,
                    semantic_live=False,
                    points={},
                    intervals={},
                    deltas={},
                )
            )
            continue

        units = run.metrics
        points = {metric: statistic(units) for metric, statistic in _LADDER_METRICS}
        intervals = {
            metric: bootstrap_ci(units, statistic, seed=seed)
            for metric, statistic in _LADDER_METRICS
        }
        deltas: dict[str, tuple[float, float, float]] = {}
        if previous_units is not None:
            deltas = {
                metric: _paired_delta(units, previous_units, statistic, seed)
                for metric, statistic in _LADDER_METRICS
            }
        steps.append(
            LayerStep(
                key=run.condition.key,
                name=run.condition.name,
                available=True,
                reason="",
                semantic_live=run.semantic_live,
                points=points,
                intervals=intervals,
                deltas=deltas,
            )
        )
        previous_units = units

    return steps


@dataclass(frozen=True)
class ScoreError:
    """One query's scoring error under one configuration.

    Attributes
    ----------
    abs_error, signed_error
        ``|predicted - gold|`` and ``predicted - gold``, in score points.
    band_match
        Whether the predicted band equals the gold band.
    """

    abs_error: float
    signed_error: float
    band_match: bool


def _score_arm(
    examples: Sequence[Example],
    detections: Sequence[DetectionResult],
    config: ScoringConfig,
) -> list[ScoreError]:
    """Score every example under one configuration and return per-example errors."""
    scorer = RiskScorer(config)
    thresholds = scorer.config.thresholds
    errors: list[ScoreError] = []
    for example, detection in zip(examples, detections, strict=True):
        score = scorer.score(detection)
        gold_band = thresholds.category_for(example.gold_risk)
        errors.append(
            ScoreError(
                abs_error=abs(score.score - example.gold_risk),
                signed_error=score.score - example.gold_risk,
                band_match=score.category is gold_band,
            )
        )
    return errors


def _mae(errors: Sequence[ScoreError]) -> float:
    """Mean absolute error over per-example scoring errors."""
    return statistics.fmean(error.abs_error for error in errors) if errors else 0.0


def _scoring_row(
    arm: str, multiplier: str, errors: Sequence[ScoreError], seed: int
) -> dict[str, object]:
    """Build one row of the co-occurrence ablation table, with a bootstrap MAE interval."""
    low, high = bootstrap_ci(errors, _mae, seed=seed)
    rmse = statistics.fmean([error.signed_error**2 for error in errors]) ** 0.5 if errors else 0.0
    return {
        "arm": arm,
        "co_occurrence": multiplier,
        "mae": _mae(errors),
        "mae_ci_low": low,
        "mae_ci_high": high,
        "rmse": rmse,
        "bias": statistics.fmean(error.signed_error for error in errors) if errors else 0.0,
        "band_agreement": (
            sum(error.band_match for error in errors) / len(errors) if errors else 0.0
        ),
    }


def _scoring_ablation(
    examples: Sequence[Example], detections: Sequence[DetectionResult], seed: int
) -> list[dict[str, object]]:
    """Score the corpus with the co-occurrence multiplier on and off, two arms each.

    Four rows: {oracle, end-to-end} x {on, off}. The oracle arm scores the gold
    spans, isolating the multiplier from detection; the end-to-end arm scores what
    the engine found, showing the same change as a user would see it.
    """
    config_on = ScoringConfig()
    config_off = ScoringConfig(co_occurrence_families=())
    oracle = [gold_detection(example) for example in examples]

    return [
        _scoring_row("oracle", "on", _score_arm(examples, oracle, config_on), seed),
        _scoring_row("oracle", "off", _score_arm(examples, oracle, config_off), seed),
        _scoring_row("end-to-end", "on", _score_arm(examples, detections, config_on), seed),
        _scoring_row("end-to-end", "off", _score_arm(examples, detections, config_off), seed),
    ]


def _plot(steps: Sequence[LayerStep], directory: Path | None) -> Path:
    """Draw cumulative F1 and leakage beside the marginal contribution of each layer."""
    import matplotlib.pyplot as plt

    shown = [step for step in steps if step.available]
    figure, (cumulative_axes, marginal_axes) = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=150)

    positions = range(len(shown))
    for metric, colour in (("f1", "#3f6fb5"), ("leak", "#2e7d32")):
        values = [step.points[metric] for step in shown]
        intervals = [step.intervals[metric] for step in shown]
        lower = [max(0.0, v - i[0]) for v, i in zip(values, intervals, strict=True)]
        upper = [max(0.0, i[1] - v) for v, i in zip(values, intervals, strict=True)]
        cumulative_axes.errorbar(
            list(positions),
            values,
            yerr=[lower, upper],
            fmt="o-",
            capsize=3,
            linewidth=1.3,
            color=colour,
            label="F1" if metric == "f1" else "leakage reduction",
        )
    cumulative_axes.set_xticks(list(positions))
    cumulative_axes.set_xticklabels(
        [step.name for step in shown], rotation=20, ha="right", fontsize=8
    )
    cumulative_axes.set_ylim(0, 1.08)
    cumulative_axes.set_ylabel("score")
    cumulative_axes.set_title(
        "Cumulative, layer by layer\nwith bootstrap 95% intervals", fontsize=10
    )
    cumulative_axes.legend(fontsize=8, frameon=False)
    cumulative_axes.grid(alpha=0.25, linewidth=0.6)
    cumulative_axes.set_axisbelow(True)

    added = [step for step in shown if step.deltas]
    added_positions = range(len(added))
    width = 0.38
    for index, (metric, colour) in enumerate((("f1", "#3f6fb5"), ("leak", "#2e7d32"))):
        deltas = [step.deltas[metric] for step in added]
        values = [delta[0] for delta in deltas]
        lower = [max(0.0, delta[0] - delta[1]) for delta in deltas]
        upper = [max(0.0, delta[2] - delta[0]) for delta in deltas]
        marginal_axes.bar(
            [position + (index - 0.5) * width for position in added_positions],
            values,
            width,
            yerr=[lower, upper],
            capsize=3,
            color=colour,
            label="ΔF1" if metric == "f1" else "Δ leakage reduction",
            error_kw={"linewidth": 0.9, "ecolor": "#333333"},
        )
    marginal_axes.axhline(0.0, color="#555555", linewidth=0.8)
    marginal_axes.set_xticks(list(added_positions))
    marginal_axes.set_xticklabels(
        [step.name for step in added], rotation=20, ha="right", fontsize=8
    )
    marginal_axes.set_ylabel("marginal change")
    marginal_axes.set_title("What each added layer contributes\npaired intervals", fontsize=10)
    marginal_axes.legend(fontsize=8, frameon=False)
    marginal_axes.grid(axis="y", alpha=0.25, linewidth=0.6)
    marginal_axes.set_axisbelow(True)
    marginal_axes.spines["top"].set_visible(False)
    marginal_axes.spines["right"].set_visible(False)

    return save_figure(figure, "ablation_layers.png", directory=directory)


def run(
    split: Path = DEFAULT_SPLIT,
    *,
    directory: Path | None = None,
    factory: LayerFactory | None = None,
) -> EvalOutput:
    """Run both ablations and write the tables and figure.

    Parameters
    ----------
    split
        Corpus split to evaluate against.
    directory
        Override the output directory. Tests use it so a run never writes into the
        checked-out results.
    factory
        Detector-layer factory for the ladder. Defaults to the real layers; tests
        inject cheap stand-ins so the run stays offline.

    Returns
    -------
    EvalOutput
        Headline metrics, caveats and the files written.
    """
    examples = load_split(split)
    layers = factory if factory is not None else LayerFactory()
    backend = get_backend("tfidf")
    seed = configured_seed()

    runs = [
        run_condition(condition, examples, factory=layers, backend=backend)
        for condition in _ladder()
    ]
    steps = _layer_steps(runs, seed)
    layers_path = write_csv(
        "ablation_layers.csv", [step.as_row() for step in steps], directory=directory
    )
    figure_path = _plot(steps, directory)

    scoring_rows = _scoring_ablation(examples, detect_split(split), seed)
    scoring_path = write_csv("ablation_scoring.csv", scoring_rows, directory=directory)

    headline: list[tuple[str, str]] = [("queries", str(len(examples)))]
    for step in steps:
        if step.available:
            marginal = ""
            if "f1" in step.deltas:
                delta = step.deltas["f1"]
                marginal = f", ΔF1 {delta[0]:+.3f} [{delta[1]:+.3f}, {delta[2]:+.3f}]"
            headline.append(
                (
                    f"{step.key} {step.name}",
                    f"F1 {step.points['f1']:.3f}, leak {step.points['leak']:.3f}{marginal}",
                )
            )
        else:
            headline.append((f"{step.key} {step.name}", f"unavailable ({step.reason})"))

    for row in scoring_rows:
        arm, multiplier, mae = row["arm"], row["co_occurrence"], float(str(row["mae"]))
        headline.append((f"scoring {arm} co-occ {multiplier} MAE", f"{mae:.2f}"))

    notes = (
        "Marginal rows are paired bootstraps: the same resampled queries are scored under a stack "
        "and the stack without its last layer, and the difference taken, so shared variance drops "
        "out and the interval is the change's own.",
        "The semantic layer is inactive offline (no provider or the raw-query gate is closed), so "
        "its marginal contribution reads near zero here -- an honest measurement, not a defect.",
        "Co-occurrence on the oracle arm reproduces the gold rubric exactly, so the off arm's MAE "
        "is the risk the multiplier accounts for. The rules are researcher-assigned priors; this "
        "shows how much they move the score, not whether that score is right.",
        "Every number is measured on synthetic, template-generated text and the intervals are "
        "sampling noise within this corpus, not evidence about real input.",
    )

    return EvalOutput(
        name="Ablation: detection layers and the co-occurrence multiplier",
        headline=tuple(headline),
        notes=notes,
        artifacts=(layers_path, figure_path, scoring_path),
    )


def main(argv: list[str] | None = None) -> int:
    """Run the ablation from the command line.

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
