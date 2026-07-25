"""B0-B4 side by side: detection F1, leakage reduction and utility retention, with intervals.

Run from the repository root::

    python -m eval.compare_all
    python -m eval.compare_all --split data/synthetic_train.jsonl
    python -m eval.compare_all --similarity tfidf

This is where the project's improvement claims are made defensible, because they
are made against real baselines on the same 150 queries rather than asserted. Each
of the five conditions in :mod:`eval.baselines` is run end to end and scored on
three axes at once:

- **detection F1** (micro, IoU >= 0.5): did the stack find the sensitive spans?
- **leakage reduction**: what share of gold values it kept off the wire, relative
  to the raw B0 control that leaks all of them.
- **utility retention**: how much of the query's wording survived -- a lexical
  proxy, not utility, with all the caveats :mod:`eval.utility_eval` states.

Every one of those carries a bootstrap 95% confidence interval, so a reader can
see when two conditions differ by more than the noise of a 150-query sample and
when they do not.

Reading the three columns together is the point
-----------------------------------------------
No single column ranks the conditions, and pretending one did would be the
dishonest way to present this. B0 wins utility outright by applying no protection;
the strongest detector wins leakage reduction; and the two pull in opposite
directions, which is exactly the privacy-utility trade-off the generated
commentary describes from the numbers. A condition is "best" only once a reader
has decided how much wording they will trade for how much protection.

What the comparison cannot settle
---------------------------------
The semantic layer is inactive unless a provider is configured and the raw-query
gate is open, so in the default offline run B3 and B4 carry no semantic
contribution and the table says so. The trained layer needs a model on disk;
without one, B4 is reported unavailable rather than dropped or invented. And every
number is measured on synthetic, template-generated text: the intervals quantify
sampling noise within this corpus, not the far larger question of whether the
corpus resembles real input.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from eval.baselines import (
    CONDITIONS,
    ConditionRun,
    LayerFactory,
    bootstrap_ci,
    leakage_reduction,
    micro_f1,
    run_condition,
    utility_retention,
)
from eval.corpus import DEFAULT_SPLIT, configured_seed, load_split
from eval.report import EvalOutput, print_output, save_figure, write_csv
from eval.similarity import get_backend
from ppassist.llm.base import LLMClient

__all__ = ["ConditionSummary", "main", "run"]

_METRIC_COLOURS = {
    "detection F1": "#3f6fb5",
    "leakage reduction": "#2e7d32",
    "utility retention": "#f9a825",
}


@dataclass(frozen=True)
class ConditionSummary:
    """One condition's three metrics, each with its bootstrap interval.

    Attributes
    ----------
    key, name
        Identifier and title, from the condition.
    available
        Whether the condition ran. When ``False`` the metric fields are ``0.0``
        and :attr:`reason` explains it.
    reason
        Why an unavailable condition could not run.
    semantic_live
        Whether the semantic layer contributed.
    detection_f1, leakage_reduction, utility_retention
        The point estimates.
    f1_ci, leakage_ci, utility_ci
        ``(low, high)`` 95% bootstrap intervals for the three.
    answered
        Queries the backend replied to.
    note
        The condition's stack description.
    """

    key: str
    name: str
    available: bool
    reason: str
    semantic_live: bool
    detection_f1: float
    leakage_reduction: float
    utility_retention: float
    f1_ci: tuple[float, float]
    leakage_ci: tuple[float, float]
    utility_ci: tuple[float, float]
    answered: int
    note: str

    def as_row(self) -> dict[str, object]:
        """Render as a CSV row, in column order.

        Unavailable conditions write empty metric cells rather than zeros, so a
        reader never mistakes "could not run" for "scored zero".
        """
        blank = not self.available
        return {
            "condition": self.key,
            "name": self.name,
            "available": self.available,
            "detection_f1": None if blank else self.detection_f1,
            "f1_ci_low": None if blank else self.f1_ci[0],
            "f1_ci_high": None if blank else self.f1_ci[1],
            "leakage_reduction": None if blank else self.leakage_reduction,
            "leak_ci_low": None if blank else self.leakage_ci[0],
            "leak_ci_high": None if blank else self.leakage_ci[1],
            "utility_retention": None if blank else self.utility_retention,
            "util_ci_low": None if blank else self.utility_ci[0],
            "util_ci_high": None if blank else self.utility_ci[1],
            "semantic_live": self.semantic_live,
            "answered": self.answered,
            "note": self.reason if blank else self.note,
        }


def _summarise(run: ConditionRun, seed: int) -> ConditionSummary:
    """Turn a :class:`~eval.baselines.ConditionRun` into point metrics and intervals."""
    if not run.available:
        return ConditionSummary(
            key=run.condition.key,
            name=run.condition.name,
            available=False,
            reason=run.reason,
            semantic_live=False,
            detection_f1=0.0,
            leakage_reduction=0.0,
            utility_retention=0.0,
            f1_ci=(0.0, 0.0),
            leakage_ci=(0.0, 0.0),
            utility_ci=(0.0, 0.0),
            answered=0,
            note=run.condition.note,
        )

    units = run.metrics
    return ConditionSummary(
        key=run.condition.key,
        name=run.condition.name,
        available=True,
        reason="",
        semantic_live=run.semantic_live,
        detection_f1=micro_f1(units),
        leakage_reduction=leakage_reduction(units),
        utility_retention=utility_retention(units),
        f1_ci=bootstrap_ci(units, micro_f1, seed=seed),
        leakage_ci=bootstrap_ci(units, leakage_reduction, seed=seed),
        utility_ci=bootstrap_ci(units, utility_retention, seed=seed),
        answered=run.answered,
        note=run.condition.note,
    )


def _interval(point: float, interval: tuple[float, float]) -> str:
    """Format ``point [low, high]`` for a headline or a sentence."""
    return f"{point:.3f} [{interval[0]:.3f}, {interval[1]:.3f}]"


def _commentary(summaries: Sequence[ConditionSummary]) -> tuple[str, ...]:
    """Generate the honest per-metric verdicts and the trade-off, from the numbers.

    Every sentence is derived from the summaries rather than written ahead of
    time, on the same principle as the utility module's redaction note: a
    commentary that asserted a ranking the numbers no longer showed would be worse
    than none. If a rerun reorders the conditions, these sentences reorder with it.

    Parameters
    ----------
    summaries
        Every condition's summary, available or not.

    Returns
    -------
    tuple[str, ...]
        Sentences for the summary's note list.
    """
    available = [summary for summary in summaries if summary.available]
    if not available:
        return ("No condition could be run; nothing to compare.",)

    lines: list[str] = []

    protective = [summary for summary in available if summary.detection_f1 > 0.0]
    if protective:
        best_f1 = max(protective, key=lambda summary: summary.detection_f1)
        lines.append(
            f"Best detection F1: {best_f1.key} at {_interval(best_f1.detection_f1, best_f1.f1_ci)}."
        )
        best_leak = max(protective, key=lambda summary: summary.leakage_reduction)
        leak_text = _interval(best_leak.leakage_reduction, best_leak.leakage_ci)
        lines.append(
            f"Best leakage reduction: {best_leak.key} at {leak_text} of gold values removed."
        )

    best_utility = max(available, key=lambda summary: summary.utility_retention)
    protected_utility = [summary for summary in available if summary.detection_f1 > 0.0]
    if best_utility.detection_f1 == 0.0 and protected_utility:
        best_protected_utility = max(
            protected_utility, key=lambda summary: summary.utility_retention
        )
        protected_text = _interval(
            best_protected_utility.utility_retention, best_protected_utility.utility_ci
        )
        lines.append(
            f"Highest utility retention is {best_utility.key} at "
            f"{best_utility.utility_retention:.3f}, but it applies no protection; among the "
            f"protected conditions {best_protected_utility.key} retains the most wording at "
            f"{protected_text}."
        )
    else:
        lines.append(
            f"Highest utility retention: {best_utility.key} at "
            f"{_interval(best_utility.utility_retention, best_utility.utility_ci)}."
        )

    if protective:
        best_leak = max(protective, key=lambda summary: summary.leakage_reduction)
        weakest_leak = min(protective, key=lambda summary: summary.leakage_reduction)
        lines.append(
            "Privacy-utility trade-off: the strongest protection here, "
            f"{best_leak.key}, removes {best_leak.leakage_reduction * 100:.1f}% of gold values "
            f"while retaining {best_leak.utility_retention:.3f} of the wording; "
            f"{weakest_leak.key} removes {weakest_leak.leakage_reduction * 100:.1f}% at "
            f"{weakest_leak.utility_retention:.3f}. Utility here is a lexical proxy, not a "
            "measurement of whether the answer was still useful."
        )

    semantic_keys = {condition.key for condition in CONDITIONS if "semantic" in condition.layers}
    semantic_shown = [summary for summary in available if summary.key in semantic_keys]
    if semantic_shown and not any(summary.semantic_live for summary in semantic_shown):
        listed = " and ".join(summary.key for summary in semantic_shown)
        lines.append(
            f"The semantic layer was inactive in every condition that includes it ({listed}): no "
            "provider, or the raw-query gate is closed, so those conditions carry no semantic "
            "contribution here."
        )

    unavailable = [summary for summary in summaries if not summary.available]
    for summary in unavailable:
        lines.append(f"{summary.key} was not run: {summary.reason}.")

    return tuple(lines)


def _plot(summaries: Sequence[ConditionSummary], directory: Path | None) -> Path:
    """Draw the three metrics as grouped bars per condition, with interval whiskers."""
    import matplotlib.pyplot as plt

    shown = [summary for summary in summaries if summary.available]
    figure, axes = plt.subplots(figsize=(10.5, 5.0), dpi=150)

    metrics: list[tuple[str, list[float], list[tuple[float, float]]]] = [
        (
            "detection F1",
            [summary.detection_f1 for summary in shown],
            [summary.f1_ci for summary in shown],
        ),
        (
            "leakage reduction",
            [summary.leakage_reduction for summary in shown],
            [summary.leakage_ci for summary in shown],
        ),
        (
            "utility retention",
            [summary.utility_retention for summary in shown],
            [summary.utility_ci for summary in shown],
        ),
    ]

    group_positions = range(len(shown))
    width = 0.26
    for index, (label, values, intervals) in enumerate(metrics):
        offset = (index - 1) * width
        paired = list(zip(values, intervals, strict=True))
        lower = [max(0.0, value - interval[0]) for value, interval in paired]
        upper = [max(0.0, interval[1] - value) for value, interval in paired]
        axes.bar(
            [position + offset for position in group_positions],
            values,
            width,
            label=label,
            color=_METRIC_COLOURS[label],
            yerr=[lower, upper],
            capsize=3,
            error_kw={"linewidth": 0.9, "ecolor": "#333333"},
        )

    axes.set_xticks(list(group_positions))
    axes.set_xticklabels([f"{summary.key}\n{summary.name}" for summary in shown], fontsize=8)
    axes.set_ylim(0, 1.12)
    axes.set_ylabel("score (all three on 0-1)")
    axes.set_title(
        "Baselines B0-B4 on three axes, with bootstrap 95% intervals\n"
        "no column ranks the conditions alone -- read them together",
        fontsize=10,
    )
    axes.legend(fontsize=8, frameon=False, ncol=3, loc="upper center")
    axes.grid(axis="y", alpha=0.25, linewidth=0.6)
    axes.set_axisbelow(True)
    axes.spines["top"].set_visible(False)
    axes.spines["right"].set_visible(False)

    return save_figure(figure, "baseline_comparison.png", directory=directory)


def run(
    split: Path = DEFAULT_SPLIT,
    *,
    similarity: str = "tfidf",
    directory: Path | None = None,
    factory: LayerFactory | None = None,
    client: LLMClient | None = None,
) -> EvalOutput:
    """Run every condition, score the three axes with intervals, and write the outputs.

    Parameters
    ----------
    split
        Corpus split to evaluate against.
    similarity
        Backend for the utility proxy. Defaults to ``tfidf`` -- lexical, offline
        and byte-reproducible -- rather than the embedding backend the utility
        module can use, so a committed number does not depend on an unpinned model.
    directory
        Override the output directory. Tests use it so a run never writes into the
        checked-out results.
    factory
        Detector-layer factory. Defaults to the real layers; tests inject cheap
        stand-ins so the run stays offline.
    client
        LLM backend for the round trip. Defaults to the canned mock.

    Returns
    -------
    EvalOutput
        Headline metrics, caveats and the files written.
    """
    examples = load_split(split)
    layers = factory if factory is not None else LayerFactory()
    backend = get_backend(similarity)
    seed = configured_seed()

    summaries = [
        _summarise(
            run_condition(condition, examples, factory=layers, backend=backend, client=client),
            seed,
        )
        for condition in CONDITIONS
    ]

    metrics_path = write_csv(
        "baseline_comparison.csv", [summary.as_row() for summary in summaries], directory=directory
    )
    figure_path = _plot(summaries, directory)

    headline: list[tuple[str, str]] = [
        ("queries", str(len(examples))),
        ("similarity", backend.name),
    ]
    for summary in summaries:
        if summary.available:
            headline.append(
                (
                    f"{summary.key} F1 / leak / util",
                    f"{summary.detection_f1:.3f} / {summary.leakage_reduction:.3f} / "
                    f"{summary.utility_retention:.3f}",
                )
            )
        else:
            headline.append((f"{summary.key}", f"unavailable ({summary.reason})"))

    notes = (
        *_commentary(summaries),
        "Every metric carries a bootstrap 95% interval over 150 resampled queries; the interval "
        "is sampling noise within this synthetic corpus, not evidence about real text.",
        "Utility retention is lexical (wording kept), a proxy that a query can satisfy while still "
        "losing the detail its answer needed. See eval.utility_eval.",
    )

    return EvalOutput(
        name="Baseline comparison (B0-B4)",
        headline=tuple(headline),
        notes=notes,
        artifacts=(metrics_path, figure_path),
    )


def main(argv: list[str] | None = None) -> int:
    """Run the baseline comparison from the command line.

    Returns
    -------
    int
        ``0`` on success, ``2`` if the split is missing.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--similarity", choices=("auto", "tfidf", "embedding"), default="tfidf")
    args = parser.parse_args(argv)

    try:
        output = run(args.split, similarity=args.similarity)
    except FileNotFoundError as exc:
        print(f"error: {exc}")
        return 2

    print_output(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
