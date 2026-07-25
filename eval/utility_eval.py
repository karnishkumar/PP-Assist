"""How much of the query survives sanitisation, and the reference points that make that readable.

Run from the repository root::

    python -m eval.utility_eval
    python -m eval.utility_eval --similarity tfidf
    python -m eval.utility_eval --judge --judge-limit 25    # sends RAW text to a provider

Three arms, because a single similarity number cannot be interpreted on its own:

``protected``
    Raw query against its sanitized form under the default policy. The figure of
    interest.
``redact-all``
    The same, with every label forced to ``REDACT``. The comparison arm:
    maximum protection, every sensitive span reduced to an opaque placeholder,
    and what the default policy has to beat if generalising and pseudonymising
    are worth their extra complexity.
``mismatched``
    Each raw query against a *different* query's sanitized text, pairing row
    ``i`` with row ``i+1``. The **background**: how similar two unrelated queries
    from this corpus already look. Template-generated text shares a great deal of
    phrasing, so this is expected to be high, and a protected score that is not
    clearly above it would mean the measure is reading the templates rather than
    the sanitisation.

The pairing is a fixed rotation rather than a random shuffle: it needs no seed,
it is reproducible by inspection, and it pairs every query exactly once.

What this measures, stated before the numbers
----------------------------------------------
Similarity between two strings is a **proxy** for utility, not utility. The
default backend is TF-IDF cosine, which is lexical: it reports how much of the
wording is untouched, and ``[EMAIL_1]`` is simply a different token from
``ada@example.com``. A query can retain almost all of its wording and still have
lost the one detail its answer depended on, and no arm here would notice. See
:mod:`eval.similarity`.

The ``redact-all`` arm is what demonstrates that, rather than a caveat asking to
be taken on trust. Blanket redaction scores **at least as well as** the default
policy on this measure, and the reason is mechanical: generalising an address to
"an address in the UK" adds words the raw query never contained, which lengthens
the sanitized vector without adding anything to the dot product and therefore
*lowers* the cosine. The strategy that preserves the most meaning is the one this
metric punishes. A note recording that is emitted from the observed comparison
rather than written into the output ahead of time, so if the ordering ever
changes the note changes with it.

The optional judge, and why it is gated
----------------------------------------
``--judge`` asks a model whether the sanitized query still expresses the same
request. That is the only direct evidence of utility available without a human
study, and it requires showing the model **both** versions -- which means the raw
query leaves the machine. This is the third place in the project where the
network-boundary invariant is knowingly relaxed, after the semantic detector and
the LLM rewriter, and it goes through the same gate they do:
:func:`ppassist.llm.get_raw_text_client`, which returns nothing unless
``ALLOW_RAW_QUERY_TO_PROVIDER`` is set. The mitigation specific to this module is
that the corpus is synthetic, so no real person's data is involved; that is a
property of the corpus, not of the code, and would not survive being pointed at
real text.

The judge is itself unvalidated. No agreement study against human raters has been
run, one model's opinion is not a measurement, and the scale is an ordinal one
nobody has anchored. Report it as an indicator with the provider and model named,
never as a utility score.
"""

from __future__ import annotations

import argparse
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from eval.corpus import DEFAULT_SPLIT, Example, configured_seed, detect_split, load_split
from eval.report import EvalOutput, print_output, save_figure, write_csv
from eval.similarity import SimilarityBackend, get_backend
from eval.stats import bootstrap_ci, format_ci
from ppassist.llm import get_raw_text_client
from ppassist.llm.base import LLMClient, LLMError
from ppassist.reformulation import sanitize
from ppassist.types import EntityLabel, ReformulationStrategy

__all__ = ["ArmSummary", "JUDGE_SCHEMA", "judge_prompt", "main", "run"]

_ARM_COLOURS = {
    "protected": "#2e7d32",
    "redact-all": "#3f6fb5",
    "mismatched": "#c62828",
}

JUDGE_SCHEMA = '{"score": <0-5 integer>, "reason": "<one short sentence>"}'
"""Shape asked of the judge.

A literal example rather than a JSON Schema, following
:func:`ppassist.llm.base.json_prompt`: a small model follows an example far more
reliably than a specification, and this project cannot assume a large one.
"""

_MAX_JUDGE_SCORE = 5


def judge_prompt(raw: str, sanitized: str) -> str:
    """Build the prompt asking whether a sanitized query preserves the request.

    The wording asks about *answerability* rather than similarity, because a
    model asked whether two texts are similar will report the string difference
    it can see -- which is the thing already measured, for free, by
    :mod:`eval.similarity`. The question worth a provider call is whether an
    assistant answering the second version would satisfy whoever wrote the first.

    Parameters
    ----------
    raw
        The original query. **Sensitive**: this is the text that leaves the
        machine when the judge runs.
    sanitized
        The version that would be sent under normal operation.

    Returns
    -------
    str
        The prompt.

    Notes
    -----
    The prompt is a **guess**, like ``DEFAULT_SYSTEM_PROMPT`` in
    :mod:`ppassist.pipeline`. No alternative wording has been compared against
    it, and it must not be described as tuned or validated.
    """
    return (
        "You are assessing whether a rewritten request still asks the same thing.\n\n"
        f"ORIGINAL:\n{raw}\n\n"
        f"REWRITTEN:\n{sanitized}\n\n"
        "The rewritten version has had personal details replaced with placeholders "
        "or with less specific descriptions. That is expected and is not itself a "
        "problem. Judge only this: could an assistant answering the REWRITTEN "
        "version give a reply that satisfies whoever wrote the ORIGINAL?\n"
        f"Score 0 to {_MAX_JUDGE_SCORE}, where {_MAX_JUDGE_SCORE} means the request is fully "
        "intact and 0 means the rewritten version asks something else or asks nothing "
        "answerable."
    )


@dataclass(frozen=True)
class ArmSummary:
    """Distribution of one arm's similarities.

    Attributes
    ----------
    arm
        ``protected``, ``redact-all`` or ``mismatched``.
    backend
        Which similarity implementation produced the numbers.
    count
        Pairs compared.
    mean, median, stdev, minimum, maximum
        The distribution. The minimum matters more than the mean for this
        measure: a mean of 0.9 with a minimum of 0.1 means one query was
        destroyed, and a mean alone would hide it.
    below_half
        Pairs scoring under 0.5, a crude count of badly damaged queries.
    """

    arm: str
    backend: str
    count: int
    mean: float
    median: float
    stdev: float
    minimum: float
    maximum: float
    below_half: int

    def as_row(self) -> dict[str, object]:
        """Render as a CSV row, in column order."""
        return {
            "arm": self.arm,
            "backend": self.backend,
            "pairs": self.count,
            "mean": self.mean,
            "median": self.median,
            "stdev": self.stdev,
            "min": self.minimum,
            "max": self.maximum,
            "below_0.5": self.below_half,
        }


def _summarise(arm: str, backend: str, values: Sequence[float]) -> ArmSummary:
    """Build an :class:`ArmSummary` from one arm's similarities."""
    return ArmSummary(
        arm=arm,
        backend=backend,
        count=len(values),
        mean=statistics.fmean(values) if values else 0.0,
        median=statistics.median(values) if values else 0.0,
        stdev=statistics.pstdev(values) if len(values) > 1 else 0.0,
        minimum=min(values) if values else 0.0,
        maximum=max(values) if values else 0.0,
        below_half=sum(1 for value in values if value < 0.5),
    )


def _sanitized_texts(
    examples: Sequence[Example],
    detections: Sequence[Any],
    policy: dict[str, ReformulationStrategy] | None,
    seed: int,
) -> list[str]:
    """Sanitize every example under one policy, with the configured seed."""
    return [
        sanitize(example.text, detection, policy, seed=seed).sanitized_query
        for example, detection in zip(examples, detections, strict=True)
    ]


def _run_judge(
    client: LLMClient,
    examples: Sequence[Example],
    sanitized: Sequence[str],
    limit: int,
) -> list[dict[str, object]]:
    """Ask a model whether each sanitized query still asks the same thing.

    Failures are recorded rather than raised. A provider that is down partway
    through should not discard the arms that already succeeded, and a row saying
    why a judgement is missing is more useful in a results directory than a
    shorter file with no explanation.
    """
    identity = client.describe()
    rows: list[dict[str, object]] = []

    for example, text in list(zip(examples, sanitized, strict=True))[:limit]:
        row: dict[str, object] = {
            "example_id": example.id,
            "provider": identity.get("provider", "unknown"),
            "model": identity.get("model", "unknown"),
            "score": None,
            "normalised": None,
            "reason": "",
            "error": "",
        }
        try:
            payload = client.complete_json(judge_prompt(example.text, text), JUDGE_SCHEMA)
        except LLMError as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
            rows.append(row)
            continue

        raw_score = payload.get("score")
        if isinstance(raw_score, bool) or not isinstance(raw_score, int | float):
            row["error"] = f"score was {raw_score!r}, not a number"
        elif not 0 <= float(raw_score) <= _MAX_JUDGE_SCORE:
            row["error"] = f"score {raw_score} outside 0-{_MAX_JUDGE_SCORE}"
        else:
            row["score"] = float(raw_score)
            row["normalised"] = float(raw_score) / _MAX_JUDGE_SCORE
        reason = payload.get("reason", "")
        row["reason"] = str(reason).replace("\n", " ")[:200]
        rows.append(row)

    return rows


def _redaction_note(protected: ArmSummary, redact_all: ArmSummary) -> str:
    """Describe how the default policy compared with blanket redaction.

    Generated from the observed difference rather than written ahead of time, on
    the same principle as ``explainFallback`` in the interface: a note that
    asserts a direction the numbers no longer show is worse than no note. If the
    ordering ever reverses, this sentence reverses with it.

    Parameters
    ----------
    protected, redact_all
        The two arms' summaries.

    Returns
    -------
    str
        One sentence for the summary's note list.
    """
    difference = protected.mean - redact_all.mean
    if difference < 0:
        return (
            f"Blanket redaction scores {abs(difference):.3f} HIGHER than the default policy here, "
            "which is a property of the measure rather than of the policy: generalising an address "
            "to 'an address in the UK' adds words the raw query never contained, lengthening the "
            "sanitized vector without adding to the dot product. The strategy that preserves the "
            "most meaning is the one a lexical metric punishes, so this arm is evidence that the "
            "proxy is lexical -- not evidence that redacting everything is better."
        )
    return (
        f"The default policy scores {difference:.3f} above blanket redaction. Read that as a "
        "lexical difference only: this measure cannot distinguish wording that was retained from "
        "meaning that was preserved."
    )


def _plot(arms: dict[str, list[float]], backend: str, directory: Path | None) -> Path:
    """Draw overlaid histograms beside a box plot of the same three arms."""
    import matplotlib.pyplot as plt

    figure, (histogram_axes, box_axes) = plt.subplots(1, 2, figsize=(11.0, 4.8), dpi=150)

    bins = [index / 20 for index in range(21)]
    for arm, values in arms.items():
        histogram_axes.hist(
            values,
            bins=bins,
            histtype="step",
            linewidth=1.6,
            color=_ARM_COLOURS[arm],
            label=f"{arm} (mean {statistics.fmean(values):.3f})" if values else arm,
        )
    histogram_axes.set_xlim(0, 1)
    histogram_axes.set_xlabel(f"cosine similarity to the raw query ({backend})")
    histogram_axes.set_ylabel("queries")
    histogram_axes.set_title(
        "Wording retained after sanitisation\nmismatched pairs show the corpus's own baseline",
        fontsize=10,
    )
    histogram_axes.legend(fontsize=8, frameon=False)
    histogram_axes.grid(axis="y", alpha=0.25, linewidth=0.6)
    histogram_axes.set_axisbelow(True)

    names = list(arms)
    box = box_axes.boxplot(
        [arms[name] for name in names], tick_labels=names, patch_artist=True, widths=0.55
    )
    for patch, name in zip(box["boxes"], names, strict=True):
        patch.set_facecolor(_ARM_COLOURS[name])
        patch.set_alpha(0.45)
    for median in box["medians"]:
        median.set_color("#222222")
    box_axes.set_ylim(0, 1.02)
    box_axes.set_ylabel("cosine similarity")
    box_axes.set_title(
        "Same three arms as a distribution\na proxy for utility, not a measurement of it",
        fontsize=10,
    )
    box_axes.grid(axis="y", alpha=0.25, linewidth=0.6)
    box_axes.set_axisbelow(True)

    return save_figure(figure, "utility_similarity.png", directory=directory)


def run(
    split: Path = DEFAULT_SPLIT,
    *,
    similarity: str = "auto",
    judge: bool = False,
    judge_limit: int = 25,
    judge_client: LLMClient | None = None,
    directory: Path | None = None,
) -> EvalOutput:
    """Compare raw and sanitized queries, and write the CSVs and figure.

    Parameters
    ----------
    split
        Corpus split to evaluate against.
    similarity
        Backend name: ``tfidf``, ``embedding`` or ``auto``.
    judge
        Run the optional LLM-as-judge arm. Sends the **raw** query to a provider
        and is refused unless ``ALLOW_RAW_QUERY_TO_PROVIDER`` permits it.
    judge_limit
        Maximum queries to judge, bounding cost and latency.
    judge_client
        Client to judge with, bypassing the gate. Passing one is the explicit act
        the setting exists to require -- the same exemption
        :func:`ppassist.llm.get_raw_text_client` makes -- and it is how tests
        supply a mock.
    directory
        Override the output directory.

    Returns
    -------
    EvalOutput
        Headline metrics, caveats and the files written.
    """
    examples = load_split(split)
    detections = detect_split(split)
    backend: SimilarityBackend = get_backend(similarity)
    seed = configured_seed()

    protected = _sanitized_texts(examples, detections, None, seed)
    redact_all = _sanitized_texts(
        examples,
        detections,
        {label.value: ReformulationStrategy.REDACT for label in EntityLabel},
        seed,
    )
    # Rotate by one so every query is paired with a different one, exactly once.
    rotated = protected[1:] + protected[:1]
    rotated_ids = [example.id for example in examples][1:] + [examples[0].id]

    raw = [example.text for example in examples]
    arms = {
        "protected": backend.similarities(list(zip(raw, protected, strict=True))),
        "redact-all": backend.similarities(list(zip(raw, redact_all, strict=True))),
        "mismatched": backend.similarities(list(zip(raw, rotated, strict=True))),
    }

    per_example: list[dict[str, object]] = []
    for index, example in enumerate(examples):
        for arm, values in arms.items():
            per_example.append(
                {
                    "example_id": example.id,
                    "arm": arm,
                    "backend": backend.name,
                    "similarity": values[index],
                    "compared_with": rotated_ids[index] if arm == "mismatched" else example.id,
                    "gold_spans": len(example.gold),
                    "detected_spans": len(detections[index].spans),
                }
            )

    summaries = [_summarise(arm, backend.name, values) for arm, values in arms.items()]
    metrics_path = write_csv(
        "utility_metrics.csv", [summary.as_row() for summary in summaries], directory=directory
    )
    per_example_path = write_csv("utility_per_example.csv", per_example, directory=directory)
    figure_path = _plot(arms, backend.name, directory)
    artifacts = [metrics_path, per_example_path, figure_path]

    judge_rows: list[dict[str, object]] = []
    judge_note = "LLM-as-judge not run (--judge is off)."
    if judge:
        client = judge_client or get_raw_text_client("utility judging")
        if client is None:
            judge_note = (
                "LLM-as-judge was requested but refused: it must show a provider the raw query, "
                "and ALLOW_RAW_QUERY_TO_PROVIDER is not set."
            )
        else:
            judge_rows = _run_judge(client, examples, protected, judge_limit)
            artifacts.append(write_csv("utility_judge.csv", judge_rows, directory=directory))
            scored = [
                float(str(row["normalised"])) for row in judge_rows if row["normalised"] is not None
            ]
            identity = client.describe()
            judge_note = (
                f"LLM-as-judge ran on {len(judge_rows)} queries via "
                f"{identity.get('provider')}/{identity.get('model')}, "
                f"{len(scored)} scored. It is one model's unvalidated opinion, not a measurement."
            )

    protected_summary, redact_all_summary, background_summary = summaries

    # A bootstrap interval on the headline retention, resampling the protected
    # arm's per-query similarities. It is a lexical proxy with a lexical interval:
    # the spread is sampling noise within this corpus, and no resample can reach
    # the larger question of whether the wording it measures is the meaning.
    def _mean(values: Sequence[float]) -> float:
        return statistics.fmean(values) if values else 0.0

    protected_mean_ci = bootstrap_ci(arms["protected"], _mean, seed=configured_seed())

    headline: list[tuple[str, str]] = [
        ("queries", str(len(examples))),
        ("similarity backend", backend.describe()),
        ("protected mean", format_ci(protected_summary.mean, protected_mean_ci)),
        ("protected median", f"{protected_summary.median:.3f}"),
        ("protected minimum", f"{protected_summary.minimum:.3f}"),
        ("redact-all mean (all placeholders)", f"{redact_all_summary.mean:.3f}"),
        ("mismatched mean (background)", f"{background_summary.mean:.3f}"),
        (
            "protected above background",
            f"{protected_summary.mean - background_summary.mean:+.3f}",
        ),
        (
            "default policy above blanket redaction",
            f"{protected_summary.mean - redact_all_summary.mean:+.3f}",
        ),
        ("queries below 0.5, protected", str(protected_summary.below_half)),
    ]
    if judge_rows:
        scored = [
            float(str(row["normalised"])) for row in judge_rows if row["normalised"] is not None
        ]
        headline.append(
            (
                "judge mean (0-1)",
                f"{statistics.fmean(scored):.3f} over {len(scored)} judged" if scored else "none",
            )
        )

    notes = (
        "Cosine similarity is a proxy for utility, not utility. The default backend is lexical: it "
        "reports retained wording, and a query can keep its wording while losing the detail its "
        "answer depended on.",
        "The mismatched arm is the reference point that makes the protected number readable: it is "
        "what an unrelated query from this corpus already scores.",
        _redaction_note(protected_summary, redact_all_summary),
        judge_note,
    )

    return EvalOutput(
        name="Utility proxy: wording retained",
        headline=tuple(headline),
        notes=notes,
        artifacts=tuple(artifacts),
    )


def main(argv: list[str] | None = None) -> int:
    """Run the utility evaluation from the command line.

    Returns
    -------
    int
        ``0`` on success, ``2`` if the split is missing.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument(
        "--similarity",
        choices=("auto", "tfidf", "embedding"),
        default="auto",
        help="similarity backend; auto prefers embeddings and falls back to TF-IDF",
    )
    parser.add_argument(
        "--judge",
        action="store_true",
        help="ask a model whether the sanitized query still asks the same thing. "
        "Sends the RAW query to the configured provider and is refused unless "
        "ALLOW_RAW_QUERY_TO_PROVIDER is set.",
    )
    parser.add_argument("--judge-limit", type=int, default=25)
    args = parser.parse_args(argv)

    try:
        output = run(
            args.split,
            similarity=args.similarity,
            judge=args.judge,
            judge_limit=args.judge_limit,
        )
    except FileNotFoundError as exc:
        print(f"error: {exc}")
        return 2

    print_output(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
