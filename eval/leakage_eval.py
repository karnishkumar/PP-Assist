"""What actually reaches the provider: the baseline control against the protected arm.

Run from the repository root::

    python -m eval.leakage_eval
    python -m eval.leakage_eval --split data/synthetic_train.jsonl

This is the headline privacy result, and it is a difference rather than a single
figure. Both arms run the real pipeline over the same queries:

``baseline`` (``privacy_on=False``)
    The control. The raw query is sent, but detection and scoring still run, so
    a baseline record says what *would* have been protected. Without this arm the
    protected number has no denominator and no meaning.
``protected`` (``privacy_on=True``)
    Sanitisation runs and only the sanitized query is sent.

Counted two ways, and both are reported because neither is sufficient
-----------------------------------------------------------------------
``values``
    A gold value survives when the whole string still occurs in the text that
    was sent. This is a **lower bound** on disclosure: an engine that catches
    ``Fletcher`` inside ``Amy Fletcher`` removes the value as a string while
    leaving half of it on the page, and this measure scores that as a success.
``tokens``
    The whitespace-separated pieces of each gold value, matched on word
    boundaries. This is an **upper bound**: a generalisation deliberately keeps
    true words -- an address becomes "an address in the UK", so the token ``UK``
    survives on purpose and is counted here as though it had leaked.

The truth is between the two. Quoting either alone would misrepresent the tool in
one direction or the other, so the summary carries both.

``block_on_leak`` is off here, deliberately
--------------------------------------------
The pipeline can refuse to send when a detected value would still cross the
boundary. Leaving that on would mean the leakage figure counted only the
disclosures the tool failed to notice, and silently credited it for the ones it
caught by refusing. The arms therefore run with the check disabled so the number
is *what the sanitizer would have allowed through*, and the count of queries that
would have been blocked is reported beside it as a separate operational figure.

The backend is the canned :class:`~ppassist.llm.mock.MockClient`. No model is
involved and none is needed: every quantity here is a property of the text that
crosses the boundary, measured before any provider sees it. **No utility figure
appears in this module** -- that is :mod:`eval.utility_eval`.
"""

from __future__ import annotations

import argparse
import re
import statistics
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from eval.corpus import DEFAULT_SPLIT, Example, configured_seed, load_split
from eval.report import EvalOutput, print_output, save_figure, write_csv
from eval.stats import bootstrap_ci
from ppassist.detection import default_detectors
from ppassist.detection.base import Detector
from ppassist.llm.mock import MockClient
from ppassist.pipeline import Pipeline

__all__ = ["ArmResult", "main", "run", "surviving_tokens"]

_TOKEN_SPLIT = re.compile(r"\s+")


def surviving_tokens(value: str, sent: str) -> tuple[int, int]:
    """Count how many of a value's tokens still occur in the sent text.

    Word boundaries rather than a substring test, so that ``Ada`` inside
    ``Adamson`` is not counted as a survival. The comparison is case-sensitive:
    the sanitizer replaces exact character ranges, so a case difference between
    the gold value and the sent text means the two are not the same occurrence.

    Parameters
    ----------
    value
        The gold value.
    sent
        The text that crossed the boundary.

    Returns
    -------
    tuple[int, int]
        Surviving tokens and total tokens.

    Examples
    --------
    >>> surviving_tokens("Amy Fletcher", "Contact Fletcher about it.")
    (1, 2)
    >>> surviving_tokens("Amy Fletcher", "Contact [PERSON_1] about it.")
    (0, 2)
    """
    tokens = [token for token in _TOKEN_SPLIT.split(value) if token]
    survived = sum(
        1 for token in tokens if re.search(rf"(?<!\w){re.escape(token)}(?!\w)", sent) is not None
    )
    return survived, len(tokens)


@dataclass
class ArmResult:
    """What one condition disclosed, and what it cost.

    Attributes
    ----------
    arm
        ``baseline`` or ``protected``.
    values_total, values_surviving
        Gold values, and how many crossed the boundary whole.
    tokens_total, tokens_surviving
        The same at token granularity.
    queries, queries_leaking
        How many queries there were, and how many carried at least one whole
        surviving value.
    would_block
        Queries where a detected value still occurred in the sent text, so
        ``block_on_leak=True`` would have refused to send. Reported rather than
        acted on -- see the module docstring.
    answered
        Queries the canned backend replied to. A failure here would mean a wiring
        fault, not a privacy result.
    by_type
        ``(surviving, total)`` values keyed by gold entity type.
    stage_ms
        Mean wall-clock milliseconds per pipeline stage.
    """

    arm: str
    values_total: int = 0
    values_surviving: int = 0
    tokens_total: int = 0
    tokens_surviving: int = 0
    queries: int = 0
    queries_leaking: int = 0
    would_block: int = 0
    answered: int = 0
    by_type: dict[str, list[int]] = field(default_factory=dict)
    stage_ms: dict[str, float] = field(default_factory=dict)
    per_example: list[tuple[int, int]] = field(default_factory=list)
    """``(whole values surviving, gold values)`` for each query, in split order.

    Kept for the bootstrap only, never written to the CSV: the interval on the
    leakage-reduction headline is a resample of exactly these per-query pairs, so
    each has to stand alone. The aggregate columns in :meth:`as_row` are the
    reproducible record; this list is scaffolding for the interval around them.
    """

    @property
    def value_rate(self) -> float:
        """Share of gold values that crossed the boundary whole."""
        return self.values_surviving / self.values_total if self.values_total else 0.0

    @property
    def token_rate(self) -> float:
        """Share of gold value tokens that crossed the boundary."""
        return self.tokens_surviving / self.tokens_total if self.tokens_total else 0.0

    def as_row(self) -> dict[str, object]:
        """Render as a CSV row, in column order.

        Latency is deliberately **not** a column here. Every quantity in this row
        is a count that reproduces byte-for-byte across runs, and wall-clock
        milliseconds do not -- they move by a few tenths between runs on one
        machine. Mixing a non-reproducible number into an otherwise reproducible
        file would cost the whole file its reproducibility, so the timings live
        in the summary's headline instead, where the surrounding prose already
        marks them approximate. See :attr:`stage_ms`.
        """
        return {
            "arm": self.arm,
            "queries": self.queries,
            "values_total": self.values_total,
            "values_surviving": self.values_surviving,
            "value_leak_rate": self.value_rate,
            "tokens_total": self.tokens_total,
            "tokens_surviving": self.tokens_surviving,
            "token_leak_rate": self.token_rate,
            "queries_leaking": self.queries_leaking,
            "would_block": self.would_block,
            "answered": self.answered,
        }


def _run_arm(
    arm: str,
    examples: Sequence[Example],
    *,
    privacy_on: bool,
    detectors: Sequence[Detector],
) -> ArmResult:
    """Run every example through the pipeline once and tally what got out."""
    pipeline = Pipeline(client=MockClient(), detectors=detectors, block_on_leak=False)
    result = ArmResult(arm=arm, queries=len(examples))
    timings: dict[str, list[float]] = {}

    for example in examples:
        outcome = pipeline.run(example.text, privacy_on=privacy_on, use_semantic=False)
        sent = outcome.sent_query
        result.answered += outcome.llm_response is not None
        result.would_block += bool(outcome.residual_leaks)
        for stage, milliseconds in outcome.timings_ms.items():
            timings.setdefault(stage, []).append(milliseconds)

        leaked_here = 0
        for value in example.gold:
            totals = result.by_type.setdefault(value.entity_type, [0, 0])
            totals[1] += 1
            result.values_total += 1
            if value.value in sent:
                totals[0] += 1
                result.values_surviving += 1
                leaked_here += 1
            survived, total = surviving_tokens(value.value, sent)
            result.tokens_surviving += survived
            result.tokens_total += total
        result.queries_leaking += bool(leaked_here)
        result.per_example.append((leaked_here, len(example.gold)))

    result.stage_ms = {stage: statistics.fmean(values) for stage, values in timings.items()}
    return result


def _plot(baseline: ArmResult, protected: ArmResult, directory: Path | None) -> Path:
    """Draw overall reduction beside the protected arm's residue by entity type."""
    import matplotlib.pyplot as plt

    figure, (overall_axes, type_axes) = plt.subplots(1, 2, figsize=(11.0, 4.8), dpi=150)

    measures = ["whole values", "value tokens"]
    baseline_rates = [baseline.value_rate, baseline.token_rate]
    protected_rates = [protected.value_rate, protected.token_rate]
    positions = range(len(measures))
    width = 0.36
    overall_axes.bar(
        [p - width / 2 for p in positions],
        baseline_rates,
        width,
        label="baseline (raw query sent)",
        color="#c62828",
    )
    overall_axes.bar(
        [p + width / 2 for p in positions],
        protected_rates,
        width,
        label="protected (sanitized)",
        color="#2e7d32",
    )
    for position, base, prot in zip(positions, baseline_rates, protected_rates, strict=True):
        overall_axes.text(position - width / 2, base + 0.02, f"{base:.3f}", ha="center", fontsize=8)
        overall_axes.text(position + width / 2, prot + 0.02, f"{prot:.3f}", ha="center", fontsize=8)
    overall_axes.set_xticks(list(positions))
    overall_axes.set_xticklabels(measures)
    # Headroom for the legend. The baseline bars reach 1.000, so matplotlib's
    # "best" placement put the legend inside the plot and drew the red swatch on
    # top of the red bar it labels -- invisible, and over the data. Reserving a
    # band above the bars is the fix; the axis is a share, so a 1.32 ceiling
    # misleads nobody.
    overall_axes.set_ylim(0, 1.32)
    overall_axes.set_ylabel("share reaching the provider")
    overall_axes.set_title(
        "Sensitive data crossing the boundary\nvalues are a lower bound, tokens an upper bound",
        fontsize=10,
    )
    overall_axes.legend(fontsize=8, frameon=False, loc="upper center", ncol=2)
    overall_axes.grid(axis="y", alpha=0.25, linewidth=0.6)
    overall_axes.set_axisbelow(True)

    ordered = sorted(protected.by_type.items(), key=lambda item: (-item[1][0], item[0]))
    labels = [label for label, _ in ordered]
    rates = [counts[0] / counts[1] if counts[1] else 0.0 for _, counts in ordered]
    type_axes.barh(range(len(labels)), rates, color="#3f6fb5", height=0.66)
    for index, (_label, counts) in enumerate(ordered):
        type_axes.text(
            rates[index] + 0.015, index, f"{counts[0]}/{counts[1]}", va="center", fontsize=7
        )
    type_axes.set_yticks(range(len(labels)))
    type_axes.set_yticklabels(labels, fontsize=8)
    type_axes.invert_yaxis()
    type_axes.set_xlim(0, 1.15)
    type_axes.set_xlabel("share of gold values still present, protected arm")
    type_axes.set_title("What still gets through, by entity type", fontsize=10)
    type_axes.grid(axis="x", alpha=0.25, linewidth=0.6)
    type_axes.set_axisbelow(True)

    return save_figure(figure, "leakage_by_condition.png", directory=directory)


def run(split: Path = DEFAULT_SPLIT, *, directory: Path | None = None) -> EvalOutput:
    """Run both arms, measure disclosure, and write the CSVs and figure.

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
    examples = load_split(split)
    layers = default_detectors(use_semantic=False)

    # Warm the stack before any timing. Presidio and spaCy do a great deal of
    # work on their first call, and without this the arm that happens to run
    # first carries all of it -- which reads off the table as detection being
    # cheaper in one condition, a difference that does not exist.
    Pipeline(client=MockClient(), detectors=layers).run(examples[0].text, use_semantic=False)

    baseline = _run_arm("baseline", examples, privacy_on=False, detectors=layers)
    protected = _run_arm("protected", examples, privacy_on=True, detectors=layers)

    metrics_path = write_csv(
        "leakage_metrics.csv", [baseline.as_row(), protected.as_row()], directory=directory
    )

    labels = sorted(set(baseline.by_type) | set(protected.by_type))
    by_type_rows: list[dict[str, object]] = []
    for label in labels:
        base = baseline.by_type.get(label, [0, 0])
        prot = protected.by_type.get(label, [0, 0])
        by_type_rows.append(
            {
                "entity_type": label,
                "gold_values": base[1],
                "baseline_surviving": base[0],
                "protected_surviving": prot[0],
                "baseline_rate": base[0] / base[1] if base[1] else 0.0,
                "protected_rate": prot[0] / prot[1] if prot[1] else 0.0,
                "reduction": 1 - (prot[0] / base[0]) if base[0] else 0.0,
            }
        )
    by_type_path = write_csv("leakage_by_entity_type.csv", by_type_rows, directory=directory)
    figure_path = _plot(baseline, protected, directory)

    value_reduction = (
        1 - (protected.value_rate / baseline.value_rate) if baseline.value_rate else 0.0
    )
    token_reduction = (
        1 - (protected.token_rate / baseline.token_rate) if baseline.token_rate else 0.0
    )

    # A bootstrap interval on the headline reduction, resampling the protected
    # arm's per-query survivals against the baseline's whole-value rate (1.0 on
    # this corpus, where the raw query carries every gold value by construction).
    # Only the protected units are resampled; the baseline rate is the fixed
    # denominator the reduction is defined against.
    baseline_rate = baseline.value_rate

    def _reduction(units: Sequence[tuple[int, int]]) -> float:
        total = sum(gold for _, gold in units)
        surviving = sum(survived for survived, _ in units)
        if not total or not baseline_rate:
            return 0.0
        return 1 - ((surviving / total) / baseline_rate)

    reduction_ci = bootstrap_ci(protected.per_example, _reduction, seed=configured_seed())
    residue: Counter[str] = Counter(
        {label: counts[0] for label, counts in protected.by_type.items() if counts[0]}
    )

    headline = (
        ("queries", str(len(examples))),
        (
            "baseline values sent",
            f"{baseline.values_surviving} / {baseline.values_total} ({baseline.value_rate:.3f})",
        ),
        (
            "protected values sent",
            f"{protected.values_surviving} / {protected.values_total} ({protected.value_rate:.3f})",
        ),
        (
            "value leakage reduction",
            f"{value_reduction * 100:.1f}% "
            f"[{reduction_ci[0] * 100:.1f}%, {reduction_ci[1] * 100:.1f}%]",
        ),
        (
            "baseline tokens sent",
            f"{baseline.tokens_surviving} / {baseline.tokens_total} ({baseline.token_rate:.3f})",
        ),
        (
            "protected tokens sent",
            f"{protected.tokens_surviving} / {protected.tokens_total} ({protected.token_rate:.3f})",
        ),
        ("token leakage reduction", f"{token_reduction * 100:.1f}%"),
        (
            "queries carrying a whole value",
            f"{protected.queries_leaking} protected, {baseline.queries_leaking} baseline",
        ),
        ("would have been blocked", f"{protected.would_block} / {len(examples)}"),
        (
            "residue by type",
            ", ".join(f"{label} {count}" for label, count in residue.most_common()) or "none",
        ),
        (
            "protected latency (approx, mock backend)",
            "detect ~{detect:.0f} ms, sanitize ~{sanitize:.0f} ms, total ~{total:.0f} ms".format(
                detect=protected.stage_ms.get("detect", 0.0),
                sanitize=protected.stage_ms.get("sanitize", 0.0),
                total=protected.stage_ms.get("total", 0.0),
            ),
        ),
    )

    notes = (
        "Whole values are a lower bound on disclosure and tokens an upper bound; the token count "
        "includes words a generalisation keeps on purpose, such as UK in 'an address in the UK'.",
        "Both arms ran with block_on_leak disabled, so this is what the sanitizer would have "
        "allowed through rather than what survived a refusal. The would-be-blocked count is "
        "reported separately.",
        "The backend is the canned mock, so the latency column excludes any model call and the "
        "replies are not answers. No utility is measured here.",
        "The residue is detection recall arriving at the network boundary, not a sanitizer "
        "defect: on gold spans the sanitizer removes every labelled value.",
    )

    return EvalOutput(
        name="Leakage: baseline against protected",
        headline=headline,
        notes=notes,
        artifacts=(metrics_path, by_type_path, figure_path),
    )


def main(argv: list[str] | None = None) -> int:
    """Run the leakage evaluation from the command line.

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
