"""The privacy-utility trade-off: a policy ladder, its Pareto frontier, and a knee.

Run from the repository root::

    python -m eval.pareto
    python -m eval.pareto --split data/synthetic_train.jsonl

Every other module measures the shipped default policy. This one sweeps the
sanitisation policy from light to aggressive and asks the question a deployer
actually faces: for a given appetite for lost wording, how much disclosure can be
removed, and is there an operating point that is not beaten on both counts at
once? It plots privacy against utility, marks the Pareto frontier -- the policies
no other policy beats on both axes -- and recommends the knee.

The ladder, light to aggressive
-------------------------------
The rungs vary two things a policy can change: **coverage** (which entity types
are protected at all) and **strategy** (how a protected span is rewritten).

``credentials``
    Protect only the structured identifiers -- cards, NI, IBAN, passport, email,
    phone, IP -- and leave names, addresses, dates and attributes in the clear.
    The lightest defensible policy: highest utility, lowest privacy.
``+ names``
    The above plus ``PERSON`` and ``ORG``.
``default``
    The shipped :data:`ppassist.reformulation.strategies.DEFAULT_POLICY`: full
    coverage, mixed strategies. The reference operating point.
``generalise``
    Full coverage, every span generalised to a truthful category phrase.
``pseudonymise``
    Full coverage, every span replaced by a realistic surrogate (falling back to
    redaction where a surrogate would be unsafe).
``redact+dp``
    Full coverage, everything redacted, with numeric amounts perturbed by
    :func:`ppassist.reformulation.strategies.dp_numeric` instead. The aggressive
    end.

The non-obvious finding this makes visible
------------------------------------------
Privacy here is whole-value leakage reduction -- the share of gold values no
longer present in the sent text. **Every full-coverage policy achieves the same
privacy on it**, because once a span is detected, *any* strategy removes its exact
value; whether the replacement is a placeholder, a surrogate or a category phrase
does not change that the original string is gone. So on this axis the strategy
sweep (``default`` / ``generalise`` / ``pseudonymise`` / ``redact+dp``) does not
move privacy at all -- **coverage** does. The rungs that lower coverage
(``credentials``, ``+ names``) are the only ones that trade privacy away.

That has a sharp consequence for the recommendation. Among the full-coverage
policies the frontier is decided entirely by the **utility** proxy, and that proxy
is lexical: :mod:`eval.utility_eval` shows blanket redaction scoring *at least as
high* as generalisation, because generalising an address to "an address in the
UK" adds words the raw query never held and lowers the cosine. So the knee this
module reports can land on redaction not because redaction preserves the most
*meaning* but because the proxy cannot see meaning. The recommendation note says
so whenever that happens, and nothing here changes the shipped default: this is
measurement, and the default's privacy-first strategy choice answers a question --
semantic utility -- that the lexical proxy is not equipped to score.
"""

from __future__ import annotations

import argparse
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from eval.corpus import DEFAULT_SPLIT, Example, configured_seed, detect_split, load_split
from eval.report import EvalOutput, print_output, save_figure, write_csv
from eval.similarity import SimilarityBackend, get_backend
from eval.stats import bootstrap_ci, format_ci
from ppassist.reformulation import sanitize
from ppassist.reformulation.strategies import DEFAULT_POLICY
from ppassist.types import DetectionResult, EntityLabel, ReformulationStrategy

__all__ = ["Policy", "PolicySummary", "main", "run"]

_CREDENTIAL_LABELS: frozenset[str] = frozenset(
    {
        EntityLabel.CREDIT_CARD.value,
        EntityLabel.UK_NI_NUMBER.value,
        EntityLabel.IBAN.value,
        EntityLabel.PASSPORT.value,
        EntityLabel.EMAIL.value,
        EntityLabel.PHONE.value,
        EntityLabel.IP_ADDRESS.value,
    }
)
"""The structured identifiers, protected even by the lightest policy."""

_NAME_LABELS: frozenset[str] = frozenset({EntityLabel.PERSON.value, EntityLabel.ORG.value})

_ALL_LABELS: frozenset[str] = frozenset(label.value for label in EntityLabel)


def _uniform(strategy: ReformulationStrategy) -> dict[str, ReformulationStrategy]:
    """Return a policy table applying one strategy to every modelled label."""
    return {label.value: strategy for label in EntityLabel}


def _redact_with_dp() -> dict[str, ReformulationStrategy]:
    """Return a redact-everything table, but perturb numeric amounts instead."""
    table = _uniform(ReformulationStrategy.REDACT)
    table[EntityLabel.FINANCIAL_AMOUNT.value] = ReformulationStrategy.DP_NUMERIC
    return table


@dataclass(frozen=True)
class Policy:
    """One rung of the policy ladder.

    Attributes
    ----------
    key
        Short stable identifier, used as the CSV key and the point label.
    name
        Human-readable title.
    table
        Label-to-strategy table handed to :func:`ppassist.reformulation.sanitize`.
    protected
        Labels whose spans are sanitised; ``None`` means all detected spans. A
        span whose label is not protected is dropped before sanitisation, so its
        value stays in the sent text -- which is what makes a low-coverage rung
        trade privacy for utility.
    description
        One line carried into the results so the table explains itself.
    """

    key: str
    name: str
    table: dict[str, ReformulationStrategy]
    protected: frozenset[str] | None
    description: str


POLICIES: tuple[Policy, ...] = (
    Policy(
        key="credentials",
        name="Credentials only",
        table={label: ReformulationStrategy.REDACT for label in _CREDENTIAL_LABELS},
        protected=_CREDENTIAL_LABELS,
        description="protect structured identifiers only; names, addresses, attributes left clear",
    ),
    Policy(
        key="+names",
        name="Credentials and names",
        table=DEFAULT_POLICY,
        protected=_CREDENTIAL_LABELS | _NAME_LABELS,
        description="credentials redacted, names pseudonymised; quasi-identifiers left clear",
    ),
    Policy(
        key="default",
        name="Shipped default",
        table=DEFAULT_POLICY,
        protected=None,
        description="full coverage, mixed strategies (the shipped DEFAULT_POLICY)",
    ),
    Policy(
        key="generalise",
        name="Generalise all",
        table=_uniform(ReformulationStrategy.GENERALIZE),
        protected=None,
        description="full coverage, every span generalised to a truthful category phrase",
    ),
    Policy(
        key="pseudonymise",
        name="Pseudonymise all",
        table=_uniform(ReformulationStrategy.PSEUDONYMIZE),
        protected=None,
        description="full coverage, realistic surrogates (redaction fallback where unsafe)",
    ),
    Policy(
        key="redact+dp",
        name="Redact, DP for amounts",
        table=_redact_with_dp(),
        protected=None,
        description="full coverage, everything redacted, numeric amounts perturbed",
    ),
)
"""The policy ladder, light to aggressive. See the module docstring for each rung."""


@dataclass(frozen=True)
class PolicySummary:
    """One policy's position in the privacy-utility plane.

    Attributes
    ----------
    policy
        The policy this summarises.
    privacy
        Whole-value leakage reduction against the raw baseline, in ``[0, 1]``.
    privacy_ci
        Bootstrap 95% interval on the privacy figure.
    utility
        Mean lexical similarity of sent text to the raw query, in ``[0, 1]``.
    utility_ci
        Bootstrap 95% interval on the utility figure.
    on_frontier
        Whether no other policy beats this one on both axes at once.
    recommended
        Whether this is the recommended knee.
    """

    policy: Policy
    privacy: float
    privacy_ci: tuple[float, float]
    utility: float
    utility_ci: tuple[float, float]
    on_frontier: bool
    recommended: bool

    def as_row(self) -> dict[str, object]:
        """Render as a CSV row, in column order."""
        if self.policy.protected is None:
            protected = "all"
        else:
            protected = " ".join(sorted(self.policy.protected))
        return {
            "policy": self.policy.key,
            "name": self.policy.name,
            "privacy": self.privacy,
            "privacy_ci_low": self.privacy_ci[0],
            "privacy_ci_high": self.privacy_ci[1],
            "utility": self.utility,
            "utility_ci_low": self.utility_ci[0],
            "utility_ci_high": self.utility_ci[1],
            "on_frontier": self.on_frontier,
            "recommended": self.recommended,
            "protected": protected,
            "description": self.policy.description,
        }


def _filtered(detection: DetectionResult, protected: frozenset[str] | None) -> DetectionResult:
    """Keep only the spans a policy protects, so unprotected values stay in text."""
    if protected is None:
        return detection
    kept = [span for span in detection.spans if span.entity_type in protected]
    return DetectionResult(original_text=detection.original_text, spans=kept)


def _privacy(units: Sequence[tuple[int, int, float]]) -> float:
    """Whole-value leakage reduction against the raw baseline (leak rate 1.0)."""
    total = sum(gold for _, gold, _ in units)
    surviving = sum(survived for survived, _, _ in units)
    return 1.0 - surviving / total if total else 0.0


def _utility(units: Sequence[tuple[int, int, float]]) -> float:
    """Mean lexical similarity of sent text to the raw query."""
    if not units:
        return 0.0
    return statistics.fmean([similarity for _, _, similarity in units])


def _run_policy(
    policy: Policy,
    examples: Sequence[Example],
    detections: Sequence[DetectionResult],
    backend: SimilarityBackend,
    seed: int,
) -> list[tuple[int, int, float]]:
    """Sanitise every example under one policy into per-example ``(surviving, gold, similarity)``.

    Surviving is counted over the **whole** gold set, not the protected subset, so
    a value left in the clear by a low-coverage policy counts against its privacy
    exactly as a missed detection would.
    """
    sent_texts: list[str] = []
    survivals: list[tuple[int, int]] = []
    for example, detection in zip(examples, detections, strict=True):
        filtered = _filtered(detection, policy.protected)
        sanitized = sanitize(example.text, filtered, policy.table, seed=seed).sanitized_query
        sent_texts.append(sanitized)
        surviving = sum(1 for value in example.gold if value.value in sanitized)
        survivals.append((surviving, len(example.gold)))

    raw = [example.text for example in examples]
    similarities = backend.similarities(list(zip(raw, sent_texts, strict=True)))
    return [
        (surviving, total, similarity)
        for (surviving, total), similarity in zip(survivals, similarities, strict=True)
    ]


def _dominates(a: PolicySummary, b: PolicySummary) -> bool:
    """Whether ``a`` is at least as good as ``b`` on both axes and better on one."""
    not_worse = a.privacy >= b.privacy and a.utility >= b.utility
    strictly_better = a.privacy > b.privacy or a.utility > b.utility
    return not_worse and strictly_better


def _recommend(frontier: Sequence[PolicySummary]) -> PolicySummary | None:
    """Return the knee: the frontier point nearest the ideal ``(1, 1)`` corner.

    Euclidean distance to the privacy=1, utility=1 corner is a simple, stated,
    reproducible rule -- not a validated notion of "best", which would need the
    real utility this corpus cannot measure. Ties break toward higher privacy,
    then the ladder order, so the choice is deterministic.
    """
    if not frontier:
        return None

    def distance(summary: PolicySummary) -> tuple[float, float]:
        gap = ((1.0 - summary.privacy) ** 2 + (1.0 - summary.utility) ** 2) ** 0.5
        return (gap, -summary.privacy)

    return min(frontier, key=distance)


def _plot(summaries: Sequence[PolicySummary], directory: Path | None) -> Path:
    """Draw policies in the privacy-utility plane with the frontier and the knee."""
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(figsize=(8.0, 5.6), dpi=150)

    frontier = sorted(
        (summary for summary in summaries if summary.on_frontier),
        key=lambda summary: summary.utility,
    )
    if len(frontier) > 1:
        axes.plot(
            [summary.utility for summary in frontier],
            [summary.privacy for summary in frontier],
            color="#3f6fb5",
            linewidth=1.2,
            linestyle="--",
            zorder=1,
            label="Pareto frontier",
        )

    # Every full-coverage policy shares one privacy value and their utilities
    # differ by less than a marker's width, so their labels would print on top of
    # each other and on top of the markers. Number each tied group from its
    # highest utility down, which is the order that lets the leader lines below
    # fan out without crossing.
    tie_position: dict[str, int] = {}
    tie_size: dict[str, int] = {}
    groups: dict[float, list[PolicySummary]] = {}
    for summary in summaries:
        groups.setdefault(round(summary.privacy, 6), []).append(summary)
    for tied in groups.values():
        ordered_group = sorted(tied, key=lambda item: item.utility, reverse=True)
        for position, summary in enumerate(ordered_group):
            tie_position[summary.policy.key] = position
            tie_size[summary.policy.key] = len(ordered_group)

    for summary in summaries:
        recommended = summary.recommended
        axes.errorbar(
            summary.utility,
            summary.privacy,
            xerr=[
                [summary.utility - summary.utility_ci[0]],
                [summary.utility_ci[1] - summary.utility],
            ],
            yerr=[
                [summary.privacy - summary.privacy_ci[0]],
                [summary.privacy_ci[1] - summary.privacy],
            ],
            fmt="*" if recommended else ("o" if summary.on_frontier else "s"),
            markersize=15 if recommended else 9,
            color="#c62828" if recommended else ("#2e7d32" if summary.on_frontier else "#9e9e9e"),
            ecolor="#bbbbbb",
            capsize=2,
            zorder=3,
        )

    # Labels last, so a marker drawn later in the loop above can never paint over
    # a label written earlier -- which is exactly what hid one of the tied
    # full-coverage keys behind the knee's star.
    for summary in summaries:
        if tie_size[summary.policy.key] == 1:
            axes.annotate(
                summary.policy.key,
                (summary.utility, summary.privacy),
                textcoords="offset points",
                xytext=(9, 6),
                fontsize=8,
                zorder=5,
            )
            continue
        # No offset small enough to read as attached is also large enough to be
        # legible when four points overlap. Put the tied labels in a column in
        # free space and draw a leader line to each point, which shows the reader
        # that the points coincide instead of hiding it.
        axes.annotate(
            summary.policy.key,
            (summary.utility, summary.privacy),
            xytext=(0.735, 0.945 - 0.058 * tie_position[summary.policy.key]),
            textcoords="axes fraction",
            fontsize=8,
            ha="left",
            va="center",
            zorder=5,
            arrowprops={
                "arrowstyle": "-",
                "linewidth": 0.7,
                "color": "#9e9e9e",
                "shrinkA": 2,
                "shrinkB": 7,
            },
        )

    axes.set_xlabel("utility retention (lexical proxy -> raw query)")
    axes.set_ylabel("privacy (whole-value leakage reduction)")
    axes.set_title(
        "Privacy against utility across the policy ladder\n"
        "star = recommended knee; green = on the frontier; grey = dominated",
        fontsize=10,
    )
    axes.grid(alpha=0.25, linewidth=0.6)
    axes.set_axisbelow(True)
    if len(frontier) > 1:
        # Lower left: the frontier runs top-left to bottom-right, so that corner is
        # the one region no marker, interval or label occupies.
        axes.legend(fontsize=8, frameon=False, loc="lower left")

    return save_figure(figure, "pareto_privacy_utility.png", directory=directory)


def _recommendation_note(
    recommended: PolicySummary | None, summaries: Sequence[PolicySummary]
) -> str:
    """Describe the knee and its caveats, generated from the observed numbers."""
    if recommended is None:
        return "No policy could be recommended; the frontier was empty."

    full_coverage = [summary for summary in summaries if summary.policy.protected is None]
    privacy_tied = (
        len({round(summary.privacy, 6) for summary in full_coverage}) == 1
        if full_coverage
        else False
    )
    is_default = recommended.policy.key == "default"
    shipped = "the shipped default" if is_default else recommended.policy.name
    reduces = "redact" in recommended.policy.key or recommended.policy.key == "generalise"

    sentence = (
        f"Recommended knee: {recommended.policy.key} at privacy "
        f"{format_ci(recommended.privacy, recommended.privacy_ci)}, utility "
        f"{format_ci(recommended.utility, recommended.utility_ci)} -- the frontier point nearest "
        f"the ideal (1, 1) corner ({shipped})."
    )
    if privacy_tied and reduces:
        sentence += (
            " It wins on the utility proxy, which is lexical: whole-value privacy is identical "
            "across every full-coverage policy, so the frontier is decided by wording retained, "
            "and blanket redaction retains more of it only because generalisation adds words the "
            "raw query never held. This is a limit of the proxy, not evidence that redacting "
            "everything preserves the most meaning -- semantic utility, which is unmeasured here, "
            "would favour the generalise/pseudonymise strategies the shipped default uses."
        )
    return sentence


def run(
    split: Path = DEFAULT_SPLIT,
    *,
    similarity: str = "auto",
    directory: Path | None = None,
) -> EvalOutput:
    """Sweep the policy ladder, find the frontier and knee, write the CSV and figure.

    Parameters
    ----------
    split
        Corpus split to evaluate against.
    similarity
        Similarity backend for the utility proxy: ``tfidf``, ``embedding`` or
        ``auto``.
    directory
        Override the output directory.

    Returns
    -------
    EvalOutput
        Headline metrics, caveats and the files written.
    """
    examples = load_split(split)
    detections = detect_split(split)
    backend = get_backend(similarity)
    seed = configured_seed()

    units_by_policy = {
        policy.key: _run_policy(policy, examples, detections, backend, seed) for policy in POLICIES
    }

    # Point estimates and intervals first, then the frontier over the points.
    partial: list[tuple[Policy, float, tuple[float, float], float, tuple[float, float]]] = []
    for policy in POLICIES:
        units = units_by_policy[policy.key]
        partial.append(
            (
                policy,
                _privacy(units),
                bootstrap_ci(units, _privacy, seed=seed),
                _utility(units),
                bootstrap_ci(units, _utility, seed=seed),
            )
        )

    points = [
        PolicySummary(
            policy=policy,
            privacy=privacy,
            privacy_ci=privacy_ci,
            utility=utility,
            utility_ci=utility_ci,
            on_frontier=False,
            recommended=False,
        )
        for policy, privacy, privacy_ci, utility, utility_ci in partial
    ]
    frontier_flags = [not any(_dominates(other, point) for other in points) for point in points]
    provisional = [
        PolicySummary(
            policy=point.policy,
            privacy=point.privacy,
            privacy_ci=point.privacy_ci,
            utility=point.utility,
            utility_ci=point.utility_ci,
            on_frontier=flag,
            recommended=False,
        )
        for point, flag in zip(points, frontier_flags, strict=True)
    ]
    knee = _recommend([summary for summary in provisional if summary.on_frontier])
    summaries = [
        PolicySummary(
            policy=summary.policy,
            privacy=summary.privacy,
            privacy_ci=summary.privacy_ci,
            utility=summary.utility,
            utility_ci=summary.utility_ci,
            on_frontier=summary.on_frontier,
            recommended=knee is not None and summary.policy.key == knee.policy.key,
        )
        for summary in provisional
    ]

    csv_path = write_csv(
        "pareto_policies.csv", [summary.as_row() for summary in summaries], directory=directory
    )
    figure_path = _plot(summaries, directory)

    best_privacy = max(summaries, key=lambda summary: summary.privacy)
    best_utility = max(summaries, key=lambda summary: summary.utility)
    default_summary = next(summary for summary in summaries if summary.policy.key == "default")

    headline = (
        ("policies compared", str(len(summaries))),
        ("similarity backend", backend.describe()),
        (
            "best privacy",
            f"{best_privacy.policy.key} "
            f"{format_ci(best_privacy.privacy, best_privacy.privacy_ci)}",
        ),
        (
            "best utility",
            f"{best_utility.policy.key} "
            f"{format_ci(best_utility.utility, best_utility.utility_ci)}",
        ),
        ("recommended knee", knee.policy.key if knee is not None else "none"),
        (
            "shipped default position",
            "on the frontier" if default_summary.on_frontier else "dominated",
        ),
        (
            "frontier",
            ", ".join(summary.policy.key for summary in summaries if summary.on_frontier) or "none",
        ),
    )

    notes = (
        "Privacy is whole-value leakage reduction against the raw baseline. Every full-coverage "
        "policy shares it, because any strategy removes a detected span's exact value; coverage, "
        "not strategy, is what moves this axis.",
        _recommendation_note(knee, summaries),
        "Utility is the lexical proxy of utility_eval, necessary but not sufficient for a useful "
        "answer. It penalises generalisation's added words, so the frontier can favour redaction "
        "for a reason that is about the measure, not the meaning.",
        "The frontier and the knee are generated from the numbers, not written ahead of them: a "
        "rerun that reordered the policies would reorder this report with it.",
        "This is measurement on synthetic text. Nothing here changes the engine's DEFAULT_POLICY, "
        "and DP_NUMERIC claims no formal guarantee -- see its docstring.",
    )

    return EvalOutput(
        name="Privacy-utility Pareto frontier",
        headline=headline,
        notes=notes,
        artifacts=(csv_path, figure_path),
    )


def main(argv: list[str] | None = None) -> int:
    """Run the Pareto evaluation from the command line.

    Returns
    -------
    int
        ``0`` on success, ``2`` if the split is missing.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--similarity", choices=("auto", "tfidf", "embedding"), default="auto")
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
