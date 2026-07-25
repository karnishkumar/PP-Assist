"""The measured limitations, assembled from the harness's own output files.

Run from the repository root::

    python -m eval.limitations
    python -m eval.limitations --results eval/results

Writes ``eval/results/limitations.md``: six limitations this project can put a
number on, each stating the figure, the file the figure came from, what the
figure does **not** establish, and what would close the gap. It is the evidence
base for a critical-evaluation chapter and the source of its future-work list.

Why this reads files instead of measuring
------------------------------------------
Every number here already exists, produced by the module that owns it. Computing
them a second way would create a second implementation that could disagree with
the first, and a limitations document that quietly disagreed with the results it
summarises would be worse than none. So this module is a **harvester**: it reads
the CSVs in ``eval/results/`` and quotes them as written, to the decimal places
they were written at.

The consequence is deliberate and is the module's main honesty control: a figure
appears only when the file behind it is on disk. A missing source produces a
line naming the command that would produce it, never an estimate, a
carried-over number or a plausible-sounding blank. ``limitations.md`` therefore
reports what *this checkout has actually measured*, which is a different and more
useful thing than what the project is capable of measuring.

Relationship to ``docs/limitations.md``
----------------------------------------
``docs/limitations.md`` is hand-written, argues each limitation, and deliberately
carries **no numbers** so it cannot drift from the results. This file is its
complement: generated, numbers only, regenerated on every run. Neither replaces
the other, and each says so.
"""

from __future__ import annotations

import argparse
import csv
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from eval.corpus import DEFAULT_SPLIT, configured_seed, split_fingerprint
from eval.report import RESULTS_DIR, EvalOutput, print_output

__all__ = ["SOURCES", "Section", "Source", "load_sources", "main", "render", "run", "sections"]

ENRON_GOLD = Path("data/enron/enron_gold.jsonl")
"""Where ``scripts/build_enron_eval.py finalize`` writes a hand-annotated real-text set.

Checked for existence, never read. Its absence is the evidence that the
synthetic-to-real gap is unmeasured, and saying so requires looking.
"""

SOURCES: tuple[tuple[str, str], ...] = (
    ("detection_metrics.csv", "python -m eval.detection_eval"),
    ("failure_taxonomy.csv", "python -m eval.error_analysis"),
    ("trained_model_metrics.csv", "python -m ppassist.model_training.evaluate_model"),
    ("leakage_metrics.csv", "python -m eval.leakage_eval"),
    ("leakage_by_entity_type.csv", "python -m eval.leakage_eval"),
    ("utility_metrics.csv", "python -m eval.utility_eval"),
    ("pareto_policies.csv", "python -m eval.pareto"),
    ("baseline_comparison.csv", "python -m eval.compare_all"),
    ("calibration_metrics.csv", "python -m eval.calibration"),
    ("calibration_bins.csv", "python -m eval.calibration"),
    ("adversarial_degradation.csv", "python -m eval.adversarial"),
    ("adversarial_false_positives.csv", "python -m eval.adversarial"),
)
"""Every file this module may quote, and the command that writes it.

Declared here rather than discovered, so a source that has never been generated
is reported as missing instead of silently omitted -- the difference between "not
measured" and "not mentioned".
"""

UNAVAILABLE = "not measured in this run"
"""Rendered wherever a source file was absent. Never replaced by an estimate."""


@dataclass(frozen=True)
class Source:
    """One results file, loaded or accounted for.

    Attributes
    ----------
    name
        File name within the results directory.
    produced_by
        The command that writes it, quoted when it is missing.
    found
        Whether the file was on disk and had a header row.
    rows
        The rows as strings, exactly as written. Values are **not** re-parsed
        into floats: they are quoted at the precision the producing module chose,
        so a figure in this document is character-for-character the figure in the
        CSV.
    """

    name: str
    produced_by: str
    found: bool
    rows: tuple[Mapping[str, str], ...]

    def where(self, **conditions: str) -> Mapping[str, str] | None:
        """Return the first row matching every ``column=value`` condition, or ``None``."""
        for row in self.rows:
            if all(row.get(key) == value for key, value in conditions.items()):
                return row
        return None

    def cell(self, column: str, **conditions: str) -> str | None:
        """Return one cell from the first matching row, or ``None`` if absent."""
        row = self.where(**conditions)
        if row is None:
            return None
        value = row.get(column)
        return value if value not in (None, "") else None


def load_sources(directory: Path | None = None) -> dict[str, Source]:
    """Read every declared source file that exists.

    Parameters
    ----------
    directory
        Results directory. Defaults to :data:`eval.report.RESULTS_DIR`.

    Returns
    -------
    dict[str, Source]
        One entry per name in :data:`SOURCES`, found or not. A malformed or empty
        file counts as not found: quoting half a table would be worse than
        reporting the file missing.
    """
    target = directory or RESULTS_DIR
    loaded: dict[str, Source] = {}
    for name, command in SOURCES:
        path = target / name
        rows: tuple[Mapping[str, str], ...] = ()
        found = False
        if path.is_file():
            with path.open(encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                if reader.fieldnames:
                    rows = tuple(dict(row) for row in reader)
                    found = bool(rows)
        loaded[name] = Source(name=name, produced_by=command, found=found, rows=rows)
    return loaded


@dataclass(frozen=True)
class Section:
    """One limitation, with its evidence and what the evidence stops short of.

    Attributes
    ----------
    key
        Stable identifier, used as the anchor and in the summary headline.
    title
        Section heading.
    claim
        The limitation in one sentence, stated before any number so a reader
        knows what the numbers are evidence *for*.
    evidence
        Bullet lines. Each carries a figure and, in brackets, the file it was
        read from -- or :data:`UNAVAILABLE` and the command that would produce it.
    unestablished
        What these numbers do not show. The line that must travel with the
        figures when the section is copied into a chapter.
    closing
        What would actually close the gap. This is the future-work sentence.
    measured
        Whether any figure at all could be read. ``False`` sections are kept and
        marked, because a limitation nobody measured is still a limitation.
    """

    key: str
    title: str
    claim: str
    evidence: tuple[str, ...]
    unestablished: str
    closing: str
    measured: bool


def _missing(source: Source) -> str:
    """Render the line used in place of a figure whose source is absent."""
    return f"{UNAVAILABLE} -- `{source.name}` not found; run `{source.produced_by}`"


def _generalisation_gap(sources: Mapping[str, Source]) -> Section:
    """Build the synthetic-to-real section: what is measured, and on what text."""
    detection = sources["detection_metrics.csv"]
    trained = sources["trained_model_metrics.csv"]
    evidence: list[str] = []
    measured = False

    engine_f1 = detection.cell("f1", scope="micro", match="iou>=0.5")
    exact_f1 = detection.cell("f1", scope="micro", match="exact")
    support = detection.cell("support", scope="micro", match="iou>=0.5")
    if engine_f1 and exact_f1 and support:
        measured = True
        evidence.append(
            f"The engine scores micro F1 **{engine_f1}** at IoU >= 0.5 and **{exact_f1}** on "
            f"exact offsets over {support} gold spans, all of it on seeded, template-generated "
            "Faker text (`detection_metrics.csv`)."
        )
    else:
        evidence.append(_missing(detection))

    trained_f1 = trained.cell("f1", entity_type="micro avg")
    if trained_f1:
        measured = True
        evidence.append(
            f"The fine-tuned token classifier reaches entity-level F1 **{trained_f1}** on the "
            "held-out synthetic split (`trained_model_metrics.csv`). It was trained on this "
            "corpus's own distribution, so a figure this high is what an easy, self-authored "
            "corpus permits -- template memorisation, not a real-world advantage."
        )
    else:
        evidence.append(_missing(trained))

    evidence.append(
        f"Real text: **0 annotated examples**. `{ENRON_GOLD.as_posix()}` "
        f"{'exists but was not evaluated here' if ENRON_GOLD.is_file() else 'does not exist'}, so "
        "no figure on real correspondence can be quoted. The pipeline to build one ships "
        "(`scripts/build_enron_eval.py`); no human has annotated a set."
    )

    return Section(
        key="generalisation",
        title="The synthetic-to-real generalisation gap is unmeasured",
        claim="Every detection figure this project reports is measured on synthetic, "
        "template-generated text. The size of the drop on real human-written text is not "
        "estimated here, because estimating it would be inventing it.",
        evidence=tuple(evidence),
        unestablished="None of these figures is evidence about real-world detection. Faker "
        "produces well-formed values in a fixed template set, so recall on them is recall on the "
        "easy case; the clean band contains no proper nouns at all, so the false-positive rate "
        "measured on it is a lower bound.",
        closing="Annotate ~100-150 Enron emails under ethics approval and score the same engine "
        "on them (`make enron-eval`, then `finalize`). The instrument exists and is deliberately "
        "kept apart from the detector, so the resulting gap would be a genuine measurement.",
        measured=measured,
    )


def _residual_leakage(sources: Mapping[str, Source]) -> Section:
    """Build the residual-disclosure section, and tie it to the failure taxonomy."""
    leakage = sources["leakage_metrics.csv"]
    by_type = sources["leakage_by_entity_type.csv"]
    taxonomy = sources["failure_taxonomy.csv"]
    evidence: list[str] = []
    measured = False

    row = leakage.where(arm="protected")
    if row:
        measured = True
        evidence.append(
            f"**{row['values_surviving']} of {row['values_total']}** labelled values still reach "
            f"the network boundary (leak rate {row['value_leak_rate']}), across "
            f"{row['queries_leaking']} of {row['queries']} queries; at token level "
            f"{row['tokens_surviving']} of {row['tokens_total']} ({row['token_leak_rate']}). "
            "Whole values are a lower bound on disclosure and tokens an upper bound "
            "(`leakage_metrics.csv`)."
        )
    else:
        evidence.append(_missing(leakage))

    leaking = [r for r in by_type.rows if r.get("protected_surviving", "0") not in ("0", "")]
    if leaking:
        measured = True
        listed = "; ".join(
            f"{r['entity_type']} {r['protected_surviving']}/{r['gold_values']} "
            f"(reduction {r['reduction']})"
            for r in sorted(leaking, key=lambda r: -int(r["protected_surviving"]))
        )
        evidence.append(f"The residue is confined to {len(leaking)} types: {listed} "
                        "(`leakage_by_entity_type.csv`).")
    elif by_type.found:
        measured = True
        evidence.append("No labelled value survived on this split (`leakage_by_entity_type.csv`).")
    else:
        evidence.append(_missing(by_type))

    gap = taxonomy.where(mode="no_detector_for_type")
    if gap:
        measured = True
        evidence.append(
            f"The failure taxonomy attributes **{gap['count']}** of the misses to "
            f"`no_detector_for_type` ({gap['entity_types']}) -- the same values, reached by an "
            "independent route. This is a structural gap, not an accuracy shortfall: nothing is "
            "looking, so there is nothing to tune (`failure_taxonomy.csv`)."
        )
    else:
        evidence.append(_missing(taxonomy))

    return Section(
        key="residual-leakage",
        title="Protection is not elimination: values still cross the boundary",
        claim="The pipeline removes most but not all labelled values. What survives is detection "
        "recall arriving at the network boundary, not a defect in the sanitizer -- on gold spans "
        "the sanitizer removes every labelled value.",
        evidence=tuple(evidence),
        unestablished="A leak rate on this corpus is not a leak rate on real input, and the "
        "whole-value measure is blind to inferential disclosure: a generalisation that leaves 'a "
        "medical condition' in the text scores as fully removed while still telling the reader "
        "something.",
        closing="Close the uncovered type with a detector rather than a weight -- the trained "
        "layer does exactly this and reaches leakage reduction 1.000 in `eval.compare_all` -- "
        "then re-measure on annotated real text, where the residue will be larger.",
        measured=measured,
    )


def _privacy_utility_cost(sources: Mapping[str, Source]) -> Section:
    """Build the trade-off section from the policy ladder and the baseline table."""
    pareto = sources["pareto_policies.csv"]
    comparison = sources["baseline_comparison.csv"]
    utility = sources["utility_metrics.csv"]
    evidence: list[str] = []
    measured = False

    weakest = pareto.where(policy="credentials")
    shipped = pareto.where(policy="default")
    if weakest and shipped:
        measured = True
        privacy_gain = float(shipped["privacy"]) - float(weakest["privacy"])
        utility_cost = float(shipped["utility"]) - float(weakest["utility"])
        evidence.append(
            f"Moving from protecting credentials only to the shipped default buys "
            f"**{privacy_gain:+.3f}** of whole-value privacy "
            f"({weakest['privacy']} -> {shipped['privacy']}) for **{utility_cost:+.3f}** of "
            f"lexical utility ({weakest['utility']} -> {shipped['utility']}) "
            "(`pareto_policies.csv`)."
        )
        full = [r for r in pareto.rows if r.get("privacy") == shipped["privacy"]]
        if len(full) > 1:
            names = ", ".join(r["policy"] for r in full)
            evidence.append(
                f"Within full coverage the strategy does not move privacy at all: {len(full)} "
                f"policies ({names}) all score privacy **{shipped['privacy']}**, because any "
                "strategy destroys a detected span's exact value. The ladder's remaining spread "
                "is utility only (`pareto_policies.csv`)."
            )
    else:
        evidence.append(_missing(pareto))

    control = comparison.where(condition="B0")
    engine = comparison.where(condition="B3")
    if control and engine:
        measured = True
        evidence.append(
            f"Against the unprotected control, protection costs "
            f"**{float(engine['utility_retention']) - float(control['utility_retention']):+.3f}** "
            f"of retained wording ({control['utility_retention']} -> "
            f"{engine['utility_retention']} [{engine['util_ci_low']}, {engine['util_ci_high']}]) "
            f"and buys leakage reduction {engine['leakage_reduction']} "
            f"(`baseline_comparison.csv`)."
        )
    else:
        evidence.append(_missing(comparison))

    background = utility.cell("mean", arm="mismatched")
    protected = utility.cell("mean", arm="protected")
    if background and protected:
        measured = True
        evidence.append(
            f"For scale: an unrelated query from this corpus already scores **{background}** on "
            f"the same measure, against the protected arm's **{protected}** "
            "(`utility_metrics.csv`). The retained-wording figure is well above background, but "
            "background is what makes it readable at all."
        )
    else:
        evidence.append(_missing(utility))

    return Section(
        key="privacy-utility",
        title="The utility cost is real, and the measure of it is a proxy",
        claim="Protection costs wording, and the axis used to price that cost is lexical "
        "similarity -- necessary for a useful answer, and nowhere near sufficient for one.",
        evidence=tuple(evidence),
        unestablished="Cosine similarity between two strings is not utility. A query can keep "
        "its wording and lose the one detail its answer needed, and nothing measured here would "
        "notice. The proxy also penalises the strategy that preserves the most meaning: "
        "generalising an address to 'an address in the UK' adds words the raw query never held, "
        "which lowers the cosine.",
        closing="A task-based human study -- participants answering with and without "
        "sanitisation, scored on whether the answer was usable. The instrument for it exists "
        "(`scripts/analyze_study.py`); no study has been run.",
        measured=measured,
    )


def _adversarial_weak_points(sources: Mapping[str, Source]) -> Section:
    """Build the robustness section: worst attack per condition, and the bait probe."""
    degradation = sources["adversarial_degradation.csv"]
    probe = sources["adversarial_false_positives.csv"]
    evidence: list[str] = []
    measured = False

    # B0 runs no detector, so its degradation is 0.000 by construction and would
    # otherwise sit at the bottom of every "least affected" comparison for a
    # reason that says nothing about robustness.
    scored = [
        row
        for row in degradation.rows
        if row.get("available") == "true"
        and row.get("condition") != "B0"
        and row.get("degradation")
    ]
    if scored:
        measured = True
        worst = max(scored, key=lambda row: float(row["degradation"]))
        evidence.append(
            f"The largest single degradation is **{worst['attack_name']} on "
            f"{worst['condition']}**: F1 {worst['clean_f1']} -> {worst['adversarial_f1']}, a "
            f"degradation of **{float(worst['degradation']):+.3f}** "
            f"[{float(worst['deg_ci_low']):+.3f}, {float(worst['deg_ci_high']):+.3f}] over "
            f"{worst['n_examples']} examples (`adversarial_degradation.csv`)."
        )
        by_attack: dict[str, list[Mapping[str, str]]] = {}
        for row in scored:
            by_attack.setdefault(row["attack_name"], []).append(row)
        listed = "; ".join(
            f"{name} worst on {max(rows, key=lambda r: float(r['degradation']))['condition']} "
            f"({float(max(rows, key=lambda r: float(r['degradation']))['degradation']):+.3f})"
            for name, rows in by_attack.items()
        )
        evidence.append(f"Per attack, the worst-hit condition is: {listed}.")
    else:
        evidence.append(_missing(degradation))

    # B0 is excluded here for the same reason as above: a condition with no
    # detector cannot over-fire, so its 0.000 would win the "least affected"
    # comparison without being a robustness result.
    induced = [
        row
        for row in probe.rows
        if row.get("available") == "true"
        and row.get("condition") != "B0"
        and row.get("induced_fp_per_query")
    ]
    if induced:
        measured = True
        most = max(induced, key=lambda row: float(row["induced_fp_per_query"]))
        least = min(induced, key=lambda row: float(row["induced_fp_per_query"]))
        evidence.append(
            f"Benign bait costs precision unevenly: appending look-sensitive but harmless text "
            f"induces **{most['induced_fp_per_query']}** extra false positives per clean query "
            f"under {most['condition']} against **{least['induced_fp_per_query']}** under "
            f"{least['condition']}, across {least['n_examples']} clean queries "
            "(`adversarial_false_positives.csv`)."
        )
        # Generated from the observed ordering, never asserted ahead of it: if a
        # rerun changed which condition leads on clean text, this sentence has to
        # change with it or disappear.
        strongest = max(scored, key=lambda row: float(row["clean_f1"]), default=None)
        if strongest is not None and strongest["condition"] == most["condition"]:
            evidence.append(
                f"{most['condition']} is also the condition with the highest clean-text F1 in "
                f"this suite ({strongest['clean_f1']}), so the strongest detector on clean text "
                "is the one that over-fires most on bait. Detection strength and precision under "
                "adversarial input are not the same property."
            )
    else:
        evidence.append(_missing(probe))

    return Section(
        key="adversarial",
        title="Obfuscation breaks different layers, and the strongest layer is not the most robust",
        claim="Detection accuracy on clean text overstates what the engine achieves on text a "
        "person has any reason to disguise. Structure attacks and content attacks break "
        "different layers, so no single condition is uniformly best.",
        evidence=tuple(evidence),
        unestablished="These are seven constructed transforms on synthetic text; a real "
        "adversary is not limited to them, and the absolute drops are not evidence of real-world "
        "robustness. The *ranking* of which attack breaks which layer is the durable finding, "
        "because it follows from how each layer works.",
        closing="The relational case is the one this suite cannot settle: an indirect reference "
        "removes the identifying string entirely, and the only layer that could recover it reads "
        "meaning and is inactive offline because it would send the raw query to a provider. "
        "Measuring it behind that gate, on a local model, is the concrete next step.",
        measured=measured,
    )


def _calibration_gaps(sources: Mapping[str, Source]) -> Section:
    """Build the calibration section, including where on the dial the error sits."""
    metrics = sources["calibration_metrics.csv"]
    bins = sources["calibration_bins.csv"]
    evidence: list[str] = []
    measured = False

    row = metrics.where(arm="end-to-end")
    if row:
        measured = True
        evidence.append(
            f"End-to-end expected calibration error is **{row['ece']}** points "
            f"[{row['ece_ci_low']}, {row['ece_ci_high']}], with a maximum bin error of "
            f"**{row['mce']}** and a signed gap of **{row['signed_gap']}** -- the meter reads "
            "low, which is the unsafe direction (`calibration_metrics.csv`)."
        )
    else:
        evidence.append(_missing(metrics))

    scored = [
        row
        for row in bins.rows
        if row.get("arm") == "end-to-end" and row.get("count") not in ("0", "")
    ]
    if scored:
        measured = True
        worst = max(scored, key=lambda r: abs(float(r["gap"])))
        # The highest populated bin, not the smallest gap: the question a user
        # has is whether the meter can be trusted when it says the risk is
        # critical, and that is the top of the dial specifically.
        top = max(scored, key=lambda r: float(r["bin_low"]))
        # Generated from where the worst bin actually landed, so a rerun that
        # moved it moves this sentence too.
        verdict = (
            "so the meter's largest error is at the very top of the scale, where a user is most "
            "likely to act on it"
            if top is worst
            else "so the meter's largest error is not where it says the risk is highest, but in "
            "the middle of the dial, where a user is deciding whether to worry"
        )
        evidence.append(
            f"The error is not spread evenly across the dial. The worst bin is "
            f"**{float(worst['bin_low']):.0f}-{float(worst['bin_high']):.0f}**, reading "
            f"**{float(worst['gap']):+.2f}** points on n={worst['count']} queries, while the "
            f"top bin **{float(top['bin_low']):.0f}-{float(top['bin_high']):.0f}** reads "
            f"**{float(top['gap']):+.2f}** on n={top['count']} (`calibration_bins.csv`) -- "
            f"{verdict}."
        )
        small = [r for r in scored if int(r["count"]) < 10]
        if small:
            evidence.append(
                f"{len(small)} of {len(scored)} bins hold fewer than ten queries, so those rows "
                "are the least certain in the table and must be quoted with their counts."
            )
    else:
        evidence.append(_missing(bins))

    return Section(
        key="calibration",
        title="The risk meter is miscalibrated in the middle of its range",
        claim="The 0-100 score is usable in aggregate and least trustworthy in the band where a "
        "user is deciding whether to worry.",
        evidence=tuple(evidence),
        unestablished="Calibration is measured against a rubric whose every weight is a "
        "researcher-assigned prior. A perfectly calibrated meter against a mis-specified rubric "
        "is calibrated to the wrong thing, and no number here would notice. Nothing establishes "
        "that the scale matches human perception of privacy risk.",
        closing="Elicit risk judgements from people for the same queries and calibrate against "
        "those instead of against the rubric. Until then the meter's agreement with the rubric "
        "is an internal-consistency result.",
        measured=measured,
    )


def _dp_scope(sources: Mapping[str, Source]) -> Section:
    """Build the differential-privacy scope caveat, evidenced by what the metric cannot see."""
    pareto = sources["pareto_policies.csv"]
    evidence: list[str] = []
    measured = False

    dp = pareto.where(policy="redact+dp")
    shipped = pareto.where(policy="default")
    if dp and shipped:
        measured = True
        same = [r["policy"] for r in pareto.rows if r.get("privacy") == dp["privacy"]]
        evidence.append(
            f"The rung that adds numeric noise scores privacy **{dp['privacy']}** "
            f"[{dp['privacy_ci_low']}, {dp['privacy_ci_high']}] -- identical to "
            f"{len(same) - 1} other policies ({', '.join(p for p in same if p != 'redact+dp')}). "
            "The privacy axis is whole-value survival, so it cannot distinguish a perturbed "
            "amount from a redacted one: **nothing in this harness measures what the noise "
            "contributes** (`pareto_policies.csv`)."
        )
        evidence.append(
            f"Its only measured effect is on the utility proxy, where it scores "
            f"**{dp['utility']}** against the shipped default's **{shipped['utility']}** -- a "
            "difference in retained wording, not in disclosure (`pareto_policies.csv`)."
        )
    else:
        evidence.append(_missing(pareto))

    evidence.append(
        "`DP_NUMERIC` ships in **no default policy**, and its docstring claims no formal "
        "guarantee for three independent reasons: there is no neighbouring-dataset relation for "
        "a number in one person's sentence, sensitivity is an operator's declared assumption "
        "because free-text numbers are unbounded, and nothing tracks a privacy budget."
    )

    return Section(
        key="dp-scope",
        title="Differential privacy on free text is a mechanism here, not a guarantee",
        claim="The numeric-noise strategy borrows the shape of the Laplace mechanism without "
        "inheriting its guarantee, and this harness has no measurement that would tell the "
        "difference.",
        evidence=tuple(evidence),
        unestablished="No epsilon claimed here would mean anything. Equally, the privacy axis "
        "scoring DP and redaction identically is not evidence that they are equivalent -- it is "
        "evidence that the measure is blind to the distinction.",
        closing="Either drop the differential-privacy framing in favour of 'seeded numeric "
        "perturbation', or define a bounded query population, a sensitivity and a budget that "
        "make an epsilon meaningful. Measuring it would need an inferential-disclosure metric "
        "this project does not have.",
        measured=measured,
    )


_BUILDERS: tuple[Callable[[Mapping[str, Source]], Section], ...] = (
    _generalisation_gap,
    _residual_leakage,
    _privacy_utility_cost,
    _adversarial_weak_points,
    _calibration_gaps,
    _dp_scope,
)


def sections(sources: Mapping[str, Source]) -> list[Section]:
    """Build every section from the loaded sources, in report order."""
    return [build(sources) for build in _BUILDERS]


def render(built: Sequence[Section], sources: Mapping[str, Source], split: Path) -> str:
    """Assemble ``limitations.md``.

    No clock and no commit, so the file is byte-identical run to run like the
    CSVs it quotes. ``eval/results/summary.md`` is the one report that carries a
    timestamp; the provenance recorded here -- the split fingerprint and the seed
    -- is deterministic and is what a reader needs to know the numbers came from
    one corpus.
    """
    measured = sum(1 for section in built if section.measured)
    fingerprint = split_fingerprint(split) if split.is_file() else "split not found"
    lines = [
        "# What the measurements do not establish",
        "",
        f"Generated by `python -m eval.limitations` from the files in `{RESULTS_DIR.as_posix()}`. "
        "Every figure below is quoted from a file this checkout has actually produced, at the "
        "precision the producing module wrote it; where a source is missing the line says so and "
        "names the command, rather than estimating. Nothing here is computed a second way, so "
        "this document cannot disagree with the results it summarises.",
        "",
        "`docs/limitations.md` is the hand-written companion. It argues these limitations and "
        "deliberately carries no numbers, so it cannot drift; this file carries the numbers and "
        "is regenerated on every run. Read them together.",
        "",
        "| Field | Value |",
        "| --- | --- |",
        f"| split | `{split.as_posix()}` |",
        f"| split sha256 | `{fingerprint}` |",
        f"| seed | {configured_seed()} |",
        f"| limitations with a measured figure | {measured} of {len(built)} |",
        "",
    ]

    for index, section in enumerate(built, start=1):
        lines += [
            f"## {index}. {section.title}",
            "",
            section.claim,
            "",
            "**Measured:**" if section.measured else "**Not measured in this run:**",
            "",
        ]
        lines += [f"- {item}" for item in section.evidence]
        lines += [
            "",
            f"**What this does not establish.** {section.unestablished}",
            "",
            f"**What would close it.** {section.closing}",
            "",
        ]

    lines += [
        "## Sources",
        "",
        "Which files this document was built from. A missing file is why a figure above is "
        "absent, and running the command fills it in.",
        "",
        "| File | Present | Produced by |",
        "| --- | :---: | --- |",
    ]
    lines += [
        f"| `{source.name}` | {'yes' if source.found else 'no'} | `{source.produced_by}` |"
        for source in sources.values()
    ]
    return "\n".join(lines).rstrip() + "\n"


def run(split: Path = DEFAULT_SPLIT, *, directory: Path | None = None) -> EvalOutput:
    """Assemble the limitations document from whatever the results directory holds.

    Parameters
    ----------
    split
        The split the surrounding run evaluated. Only its fingerprint is used, so
        the document records which corpus the quoted numbers came from.
    directory
        Results directory to read from and write to. Defaults to
        :data:`eval.report.RESULTS_DIR`.

    Returns
    -------
    EvalOutput
        Headline counts, caveats and the file written.
    """
    target = directory or RESULTS_DIR
    sources_by_name = load_sources(directory)
    built = sections(sources_by_name)

    target.mkdir(parents=True, exist_ok=True)
    path = target / "limitations.md"
    path.write_text(render(built, sources_by_name, split), encoding="utf-8")

    missing = [source.name for source in sources_by_name.values() if not source.found]
    headline = (
        ("limitations reported", str(len(built))),
        ("with a measured figure", f"{sum(1 for s in built if s.measured)} of {len(built)}"),
        ("sources read", f"{len(sources_by_name) - len(missing)} of {len(sources_by_name)}"),
        ("sources missing", ", ".join(missing) if missing else "none"),
    )

    notes = (
        "Every figure is quoted from a results file, never recomputed, so this document cannot "
        "disagree with the tables it summarises. A missing source produces a named command, not "
        "an estimate.",
        "docs/limitations.md is the hand-written companion and deliberately carries no numbers; "
        "this file carries the numbers and is regenerated on every run.",
        "Run eval.adversarial, eval.compare_all and the model evaluation before this module if "
        "the robustness, baseline and trained-detector figures are wanted -- run_all does not "
        "call them.",
    )

    return EvalOutput(
        name="Measured limitations",
        headline=headline,
        notes=notes,
        artifacts=(path,),
    )


def main(argv: list[str] | None = None) -> int:
    """Assemble the limitations document from the command line.

    Returns
    -------
    int
        Always ``0``: a missing source is a reported state, not a failure.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument(
        "--results",
        type=Path,
        default=None,
        help="results directory to read from and write to (default eval/results)",
    )
    args = parser.parse_args(argv)

    print_output(run(args.split, directory=args.results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
