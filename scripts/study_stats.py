"""Paired within-subject statistics for the usability study, with honest small-sample limits.

The study instrument (``CHANGELOG.md`` §15) records one row per task, each stamped
with the arm it ran under. Every participant can meet both arms, so the design is
**within-subjects** and the comparison that answers "did protection change what
people did" is a *paired* one: each participant is their own control, and the unit
of analysis is the participant-level difference ``protected - baseline``.

This module holds only the statistics, deliberately: it takes two already-paired
sequences of floats and knows nothing about SQLite, pandas or the study schema.
``scripts/analyze_study.py`` owns the pairing and the I/O. That split is what lets
the parts worth getting right be unit-tested on toy numbers with no database,
which is the same argument ``frontend/src/lib/study.ts`` makes for itself.

What is reported, and why each piece is there
---------------------------------------------
A p-value alone is not a result at n = 15-25. Every comparison therefore carries:

* **a normality check** (Shapiro-Wilk on the differences) that is *reported*, not
  hidden, together with the pre-declared rule it feeds -- non-normal differences
  select the Wilcoxon signed-rank test, normal ones the paired t-test. Choosing
  the test after seeing the data is only defensible if the rule and its input are
  both on the page;
* **an effect size with a bootstrap interval** -- Cohen's *d_z* on the parametric
  branch, the matched-pairs rank-biserial correlation on the non-parametric one --
  because a significant tiny difference and a non-significant large one are the
  two mistakes a p-value invites;
* **the difference itself with a bootstrap interval**, in the measure's own units,
  which is the only number a reader can interpret without knowing any of this;
* **a Holm-Bonferroni adjustment** across the family of measures, since four
  measures tested at .05 give roughly a one-in-five chance of a spurious hit;
* **power limits** (:func:`power_note`) stating what the sample could and could
  not have detected -- including the fact that below six pairs the exact Wilcoxon
  test *cannot* reach p < .05 however large the effect.

None of this makes a small study a large one. It makes the smallness legible.

Honesty
-------
Nothing here invents a participant, a row or a number. Every function is a
transformation of values it was handed; with no study data there is nothing to
transform and ``analyze_study.py`` says so. **No usability study has been run**
(``docs/limitations.md`` §12), so any output on a developer machine is from mock
or walkthrough rows and is evidence about nothing.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass, replace

from scipy import stats

from eval.stats import bootstrap_ci

__all__ = [
    "DEFAULT_ALPHA",
    "DEFAULT_POWER",
    "MEASURES",
    "Measure",
    "NormalityCheck",
    "PairedComparison",
    "PairedSample",
    "PowerNote",
    "cohens_dz",
    "compare_measures",
    "compare_paired",
    "holm_adjust",
    "minimum_detectable_dz",
    "power_note",
    "rank_biserial",
    "smallest_two_sided_p",
]

DEFAULT_ALPHA = 0.05
"""Significance level for both the normality check and the paired test.

One level for both is deliberate: the normality check *selects* the test, so
using a different threshold for the selection than for the decision would leave
the reader with two numbers to reconcile and no stated reason for the gap.
"""

DEFAULT_POWER = 0.80
"""Target power for the minimum-detectable-effect calculation in :func:`power_note`."""

#: Below this many pairs the exact Wilcoxon test is used; above it, the normal
#: approximation. Chosen as the top of the sample size this study plans for
#: (15-25 participants), so the reported path is the exact one.
_EXACT_MAX_PAIRS = 25


@dataclass(frozen=True)
class Measure:
    """One quantity compared across the two arms.

    Attributes
    ----------
    key
        Short identifier used in output files.
    label
        Human-readable name for a table or an axis.
    column
        The study-export column the values come from.
    units
        Units for the difference, for a caption.
    note
        An honesty note about what the measure does and does not capture. Printed
        beside the comparison rather than kept in a docstring, because the caveat
        matters most exactly where the number is read.
    """

    key: str
    label: str
    column: str
    units: str
    note: str = ""


MEASURES: tuple[Measure, ...] = (
    Measure(
        key="risk_before_send",
        label="risk score before send",
        column="risk_before_send",
        units="risk points (0-100)",
        note=(
            "the meter's own estimate at the moment of sending, not measured leakage -- "
            "the study log deliberately cannot hold the query, so per-participant "
            "disclosure is not measurable from it"
        ),
    ),
    Measure(
        key="completion",
        label="task completion rate",
        column="completed",
        units="fraction of the participant's tasks",
    ),
    Measure(
        key="edits",
        label="query revisions",
        column="edit_count",
        units="revisions per task",
        note="a revision is a distinct analysed query after the first; see CHANGELOG.md §15",
    ),
    Measure(
        key="time",
        label="time on task",
        column="time_on_task_ms",
        units="milliseconds",
        note="measured in the browser from passing the consent gate",
    ),
)
"""The four measures compared, in a fixed order so a table and a figure agree."""


@dataclass(frozen=True)
class PairedSample:
    """Two arms of one measure, already paired participant by participant.

    Attributes
    ----------
    measure
        The :attr:`Measure.key` these values belong to.
    protected, baseline
        Equal-length sequences, aligned by participant.
    participants
        The participant identifiers, in the same order, so a figure can be
        labelled and a pair traced back to its rows.
    excluded
        Participants dropped because they have data in only one arm. Reported
        rather than silently discarded: an unbalanced dropout is itself a result.
    """

    measure: str
    protected: tuple[float, ...]
    baseline: tuple[float, ...]
    participants: tuple[str, ...] = ()
    excluded: int = 0

    @property
    def differences(self) -> tuple[float, ...]:
        """Per-participant ``protected - baseline``."""
        return tuple(p - b for p, b in zip(self.protected, self.baseline, strict=True))


@dataclass(frozen=True)
class NormalityCheck:
    """The Shapiro-Wilk check on the paired differences, and what it selected.

    Attributes
    ----------
    statistic, p_value
        Shapiro-Wilk *W* and its p-value, or ``nan`` when there are too few pairs
        to run the check at all (fewer than three).
    normal
        ``True`` when ``p_value >= alpha``, i.e. normality is *not* rejected.
        ``False`` when the check could not run, so the non-parametric test is the
        fallback -- assuming normality one has not checked is the unsafe default.
    alpha
        The level the p-value was compared against.
    ran
        Whether the check could be computed.
    note
        A caveat generated from the sample size.
    """

    statistic: float
    p_value: float
    normal: bool
    alpha: float
    ran: bool
    note: str


@dataclass(frozen=True)
class PairedComparison:
    """One measure compared across the arms, with everything needed to read it.

    Attributes
    ----------
    measure
        The :attr:`Measure.key`.
    n_pairs
        Participants contributing to both arms.
    n_excluded
        Participants dropped for having only one arm.
    mean_protected, mean_baseline
        Arm means over the paired participants.
    mean_difference, median_difference
        Centre of ``protected - baseline``. Both are given because the test may be
        non-parametric, in which case the median is the statistic's own centre.
    difference_ci
        95% percentile bootstrap interval for the mean difference, in the
        measure's units.
    normality
        The check that selected the test.
    test_name
        The test actually run, naming the exact/approximate variant.
    statistic, p_value
        The test's own statistic and its two-sided p-value.
    p_value_holm
        The p-value after Holm-Bonferroni adjustment across
        :data:`MEASURES`. Filled in by :func:`compare_measures`; equal to
        :attr:`p_value` until then.
    effect_name, effect_size, effect_ci
        The effect size matching the test, and its bootstrap interval.
    smallest_possible_p
        The smallest two-sided p this many pairs could have produced under the
        exact test. When it exceeds ``alpha`` the comparison could not have
        reached significance whatever the data did.
    """

    measure: str
    n_pairs: int
    n_excluded: int
    mean_protected: float
    mean_baseline: float
    mean_difference: float
    median_difference: float
    difference_ci: tuple[float, float]
    normality: NormalityCheck
    test_name: str
    statistic: float
    p_value: float
    p_value_holm: float
    effect_name: str
    effect_size: float
    effect_ci: tuple[float, float]
    smallest_possible_p: float


@dataclass(frozen=True)
class PowerNote:
    """What a sample of this size could and could not have detected.

    Attributes
    ----------
    n_pairs
        Paired participants.
    alpha, power
        The level and target power the minimum detectable effect assumes.
    minimum_detectable_dz
        Approximate smallest paired effect (Cohen's *d_z*) detectable at that
        level and power. ``nan`` below two pairs.
    smallest_possible_p
        Smallest two-sided p the exact Wilcoxon test could return at this many
        non-zero pairs.
    significance_reachable
        Whether that floor is below ``alpha`` at all.
    text
        The paragraph printed under the comparison table, generated from the
        numbers above.
    """

    n_pairs: int
    alpha: float
    power: float
    minimum_detectable_dz: float
    smallest_possible_p: float
    significance_reachable: bool
    text: str


def cohens_dz(differences: Sequence[float]) -> float:
    """Return Cohen's *d_z*, the paired standardised mean difference.

    Parameters
    ----------
    differences
        Per-participant ``protected - baseline``.

    Returns
    -------
    float
        ``mean / sample standard deviation``, or ``0.0`` when there are fewer than
        two differences or they have no spread. Returning zero for a zero-variance
        sample is a reporting choice, not a mathematical one: the quantity is
        undefined (the ratio diverges), and a bootstrap resample can easily draw a
        constant sample, so an interval would otherwise be infinite rather than
        wide.

    Examples
    --------
    >>> cohens_dz([1.0, 2.0, 3.0])
    2.0
    >>> cohens_dz([4.0, 4.0, 4.0])
    0.0
    """
    if len(differences) < 2:
        return 0.0
    spread = statistics.stdev(differences)
    if spread == 0.0:
        return 0.0
    return statistics.fmean(differences) / spread


def rank_biserial(differences: Sequence[float]) -> float:
    """Return the matched-pairs rank-biserial correlation.

    The effect size that belongs with the Wilcoxon signed-rank test: the signed
    ranks of the non-zero differences are split into positive and negative sums
    and expressed as a proportion of their total, giving ``-1`` when every
    participant moved down, ``+1`` when every one moved up and ``0`` at balance.
    Zero differences are dropped, matching the test's own handling of ties at zero.

    Parameters
    ----------
    differences
        Per-participant ``protected - baseline``.

    Returns
    -------
    float
        The correlation in ``[-1, 1]``; ``0.0`` when every difference is zero.

    Examples
    --------
    Everyone moves the same way, so the effect is complete:

    >>> rank_biserial([1.0, 2.0, 3.0])
    1.0

    Two participants moving equal distances in opposite directions cancel, because
    tied absolute differences share an averaged rank:

    >>> rank_biserial([1.0, -1.0])
    0.0
    """
    nonzero = [value for value in differences if value != 0.0]
    if not nonzero:
        return 0.0

    ranks = _average_ranks([abs(value) for value in nonzero])
    positive = sum(rank for value, rank in zip(nonzero, ranks, strict=True) if value > 0)
    negative = sum(rank for value, rank in zip(nonzero, ranks, strict=True) if value < 0)
    total = positive + negative
    if total == 0.0:
        return 0.0
    return (positive - negative) / total


def _average_ranks(values: Sequence[float]) -> list[float]:
    """Rank ``values`` ascending from 1, averaging the ranks within a tie group.

    Tied absolute differences must share a rank or the signed-rank statistic would
    depend on the order the participants happened to arrive in.
    """
    order = sorted(range(len(values)), key=lambda index: values[index])
    ranks = [0.0] * len(values)
    position = 0
    while position < len(order):
        end = position
        while end + 1 < len(order) and values[order[end + 1]] == values[order[position]]:
            end += 1
        shared = (position + end) / 2.0 + 1.0
        for index in order[position : end + 1]:
            ranks[index] = shared
        position = end + 1
    return ranks


def smallest_two_sided_p(n_pairs: int) -> float:
    """Return the smallest two-sided p the exact signed-rank test can produce.

    With ``n`` non-zero differences there are ``2**n`` equally likely sign
    assignments under the null, and the most extreme outcome -- every participant
    moving the same way -- has two-sided probability ``2 / 2**n``. Below six pairs
    that floor sits above .05, so **no** result can be significant at the
    conventional level however large the effect. Reporting this is the difference
    between "we found no effect" and "this design could not have found one".

    Parameters
    ----------
    n_pairs
        Number of non-zero paired differences.

    Returns
    -------
    float
        The floor, capped at ``1.0``.

    Examples
    --------
    >>> smallest_two_sided_p(5)
    0.0625
    >>> smallest_two_sided_p(6)
    0.03125
    """
    if n_pairs < 1:
        return 1.0
    return min(1.0, 2.0 ** (1 - n_pairs))


def minimum_detectable_dz(
    n_pairs: int, *, alpha: float = DEFAULT_ALPHA, power: float = DEFAULT_POWER
) -> float:
    """Return the approximate smallest paired effect this sample could detect.

    Uses the standard t-quantile approximation
    ``d_z = (t_{1-alpha/2, n-1} + t_{power, n-1}) / sqrt(n)``. It is an
    approximation to the exact non-central-t calculation and is very slightly
    conservative; at the sizes this study plans for it agrees with published
    tables to two decimal places.

    Parameters
    ----------
    n_pairs
        Paired participants.
    alpha
        Two-sided significance level.
    power
        Target power.

    Returns
    -------
    float
        The minimum detectable ``d_z``, or ``nan`` below two pairs.
    """
    if n_pairs < 2:
        return float("nan")
    degrees = n_pairs - 1
    critical = float(stats.t.ppf(1.0 - alpha / 2.0, degrees))
    beta = float(stats.t.ppf(power, degrees))
    return (critical + beta) / math.sqrt(n_pairs)


def power_note(
    n_pairs: int, *, alpha: float = DEFAULT_ALPHA, power: float = DEFAULT_POWER
) -> PowerNote:
    """Describe the detection limits of a sample of this size.

    The text is generated from the numbers, never written ahead of them, so a
    larger sample produces a different paragraph rather than a stale caveat.

    Parameters
    ----------
    n_pairs
        Paired participants.
    alpha, power
        The level and target power assumed.

    Returns
    -------
    PowerNote
        The limits and the paragraph reporting them.
    """
    floor = smallest_two_sided_p(n_pairs)
    reachable = floor <= alpha
    detectable = minimum_detectable_dz(n_pairs, alpha=alpha, power=power)

    if n_pairs == 0:
        text = "No paired participants, so no comparison was possible."
        return PowerNote(0, alpha, power, detectable, floor, reachable, text)

    parts = [
        f"n = {n_pairs} paired participant(s). At alpha = {alpha:g} and "
        f"{power:.0%} power this design can only detect a paired effect of about "
        f"d_z = {detectable:.2f} or larger, which is a "
        f"{_effect_word(detectable)} effect by Cohen's conventions."
    ]
    if reachable and floor > alpha / 10.0:
        # The floor sits within an order of magnitude of alpha, so the exact
        # test's handful of achievable p-values is itself a limit worth naming.
        parts.append(
            f"The exact signed-rank test's smallest possible two-sided p at this "
            f"size is {floor:.4g}, so significance is reachable but only just: the "
            f"test is coarse and p can take only a few distinct values near alpha."
        )
    elif reachable:
        parts.append(
            f"The exact signed-rank test's smallest possible two-sided p at this "
            f"size is {floor:.4g}, comfortably below alpha, so the test's own "
            f"granularity is not the binding constraint -- the effect size is."
        )
    else:
        parts.append(
            f"The exact signed-rank test's smallest possible two-sided p at this "
            f"size is {floor:.4g}, which is above alpha = {alpha:g}. No result "
            f"from this sample could have been significant, whatever the effect. "
            f"A non-significant p here is a statement about the sample size, not "
            f"about the tool."
        )
    parts.append(
        "Report effect sizes and intervals rather than significance, and treat any "
        "non-significant comparison as inconclusive rather than as evidence of no "
        "difference."
    )
    return PowerNote(n_pairs, alpha, power, detectable, floor, reachable, " ".join(parts))


def _effect_word(dz: float) -> str:
    """Cohen's rough verbal band for a standardised effect size."""
    if dz != dz:  # nan
        return "undefined"
    magnitude = abs(dz)
    if magnitude < 0.2:
        return "negligible"
    if magnitude < 0.5:
        return "small"
    if magnitude < 0.8:
        return "medium"
    return "large"


def check_normality(
    differences: Sequence[float], *, alpha: float = DEFAULT_ALPHA
) -> NormalityCheck:
    """Run Shapiro-Wilk on the paired differences and report it.

    The check is *reported* whatever it says, because it is what justifies the
    choice of test. Below three differences it cannot run at all, and the result
    then says so and falls back to the non-parametric branch rather than assuming
    a normality nobody checked.

    Parameters
    ----------
    differences
        Per-participant ``protected - baseline``.
    alpha
        Level at which normality is rejected.

    Returns
    -------
    NormalityCheck
        The statistic, the p-value, the decision and a size-dependent caveat.
    """
    count = len(differences)
    if count < 3:
        return NormalityCheck(
            statistic=float("nan"),
            p_value=float("nan"),
            normal=False,
            alpha=alpha,
            ran=False,
            note=(
                f"Shapiro-Wilk needs at least 3 differences and there are {count}; "
                "the non-parametric test is used as the safe fallback."
            ),
        )
    if len(set(differences)) == 1:
        return NormalityCheck(
            statistic=float("nan"),
            p_value=float("nan"),
            normal=False,
            alpha=alpha,
            ran=False,
            note=(
                "every difference is identical, so the check is undefined; "
                "the non-parametric test is used as the safe fallback."
            ),
        )

    result = stats.shapiro(list(differences))
    p_value = float(result.pvalue)
    normal = p_value >= alpha
    if count < 20:
        caveat = (
            f" At n = {count} the check itself has low power, so a pass is weak "
            "evidence of normality rather than a demonstration of it."
        )
    else:
        caveat = ""
    verdict = "not rejected" if normal else "rejected"
    return NormalityCheck(
        statistic=float(result.statistic),
        p_value=p_value,
        normal=normal,
        alpha=alpha,
        ran=True,
        note=(
            f"Shapiro-Wilk W = {float(result.statistic):.3f}, p = {p_value:.4f}; "
            f"normality {verdict} at alpha = {alpha:g}.{caveat}"
        ),
    )


def compare_paired(
    sample: PairedSample, *, seed: int, alpha: float = DEFAULT_ALPHA
) -> PairedComparison:
    """Compare one measure across the arms, choosing the test from a normality check.

    The rule is declared before the data are seen: Shapiro-Wilk on the paired
    differences at ``alpha`` selects the paired t-test when normality is not
    rejected and the Wilcoxon signed-rank test when it is (or when the check
    cannot run). Both the check and the selection are reported.

    Parameters
    ----------
    sample
        The two arms, already paired by participant.
    seed
        Seed for the bootstrap intervals, so they are reproducible.
    alpha
        Level for the normality check.

    Returns
    -------
    PairedComparison
        The full comparison. :attr:`PairedComparison.p_value_holm` still equals the
        raw p-value; :func:`compare_measures` adjusts it across the family.
    """
    differences = list(sample.differences)
    count = len(differences)
    normality = check_normality(differences, alpha=alpha)

    if count == 0:
        return _empty_comparison(sample, normality)

    nonzero = [value for value in differences if value != 0.0]
    if normality.normal:
        test_name = "paired t-test"
        effect_name = "Cohen's dz"
        effect_fn = cohens_dz
        result = stats.ttest_rel(list(sample.protected), list(sample.baseline))
        statistic, p_value = float(result.statistic), float(result.pvalue)
    else:
        effect_name = "rank-biserial r"
        effect_fn = rank_biserial
        statistic, p_value, test_name = _wilcoxon(differences, nonzero)

    seeded = seed
    difference_ci = bootstrap_ci(differences, statistics.fmean, seed=seeded)
    effect_ci = bootstrap_ci(differences, effect_fn, seed=seeded)

    return PairedComparison(
        measure=sample.measure,
        n_pairs=count,
        n_excluded=sample.excluded,
        mean_protected=statistics.fmean(sample.protected),
        mean_baseline=statistics.fmean(sample.baseline),
        mean_difference=statistics.fmean(differences),
        median_difference=statistics.median(differences),
        difference_ci=difference_ci,
        normality=normality,
        test_name=test_name,
        statistic=statistic,
        p_value=p_value,
        p_value_holm=p_value,
        effect_name=effect_name,
        effect_size=effect_fn(differences),
        effect_ci=effect_ci,
        smallest_possible_p=smallest_two_sided_p(len(nonzero)),
    )


def _wilcoxon(
    differences: Sequence[float], nonzero: Sequence[float]
) -> tuple[float, float, str]:
    """Run the signed-rank test, picking the exact variant when it is valid.

    The exact null distribution is used at the sample sizes this study plans for,
    because it is the correct one there and its p-values are honest about being
    coarse. It is abandoned for the normal approximation when absolute differences
    tie -- the exact distribution assumes they do not -- or when the sample is
    large enough that enumeration stops being the point.

    Returns
    -------
    tuple[float, float, str]
        The statistic, the two-sided p-value, and the test's reported name.
    """
    if not nonzero:
        return (0.0, 1.0, "Wilcoxon signed-rank (all differences zero)")

    absolute = [abs(value) for value in nonzero]
    ties = len(set(absolute)) != len(absolute)
    exact = len(nonzero) <= _EXACT_MAX_PAIRS and not ties
    method = "exact" if exact else "approx"
    result = stats.wilcoxon(list(differences), alternative="two-sided", method=method)
    label = "exact" if exact else "normal approximation"
    if ties and len(nonzero) <= _EXACT_MAX_PAIRS:
        label = "normal approximation, tied absolute differences"
    return (float(result.statistic), float(result.pvalue), f"Wilcoxon signed-rank ({label})")


def _empty_comparison(sample: PairedSample, normality: NormalityCheck) -> PairedComparison:
    """Return a comparison with no pairs: every statistic ``nan``, none invented."""
    nan = float("nan")
    return PairedComparison(
        measure=sample.measure,
        n_pairs=0,
        n_excluded=sample.excluded,
        mean_protected=nan,
        mean_baseline=nan,
        mean_difference=nan,
        median_difference=nan,
        difference_ci=(nan, nan),
        normality=normality,
        test_name="not run (no paired participants)",
        statistic=nan,
        p_value=nan,
        p_value_holm=nan,
        effect_name="not computed",
        effect_size=nan,
        effect_ci=(nan, nan),
        smallest_possible_p=1.0,
    )


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Return Holm-Bonferroni adjusted p-values, in the input order.

    Four measures tested at .05 give roughly a one-in-five chance that at least
    one crosses by luck. Holm controls the family-wise error rate and is uniformly
    more powerful than plain Bonferroni, so it costs nothing to prefer it. ``nan``
    entries -- comparisons that could not run -- are carried through untouched and
    excluded from the family size, since a test that was not performed cannot
    inflate the error rate of the ones that were.

    Parameters
    ----------
    p_values
        Raw two-sided p-values.

    Returns
    -------
    list[float]
        Adjusted values, monotone in the sorted order and capped at ``1.0``.

    Examples
    --------
    >>> holm_adjust([0.01, 0.04, 0.03])
    [0.03, 0.06, 0.06]
    """
    indexed = [(value, index) for index, value in enumerate(p_values) if value == value]
    indexed.sort()
    adjusted = list(p_values)
    family = len(indexed)
    running = 0.0
    for step, (value, index) in enumerate(indexed):
        running = max(running, min(1.0, (family - step) * value))
        adjusted[index] = running
    return adjusted


def compare_measures(
    samples: Sequence[PairedSample], *, seed: int, alpha: float = DEFAULT_ALPHA
) -> list[PairedComparison]:
    """Compare every measure and adjust the p-values across the family.

    Parameters
    ----------
    samples
        One :class:`PairedSample` per measure.
    seed
        Seed for the bootstrap intervals.
    alpha
        Level for the normality checks.

    Returns
    -------
    list[PairedComparison]
        In the input order, with
        :attr:`PairedComparison.p_value_holm` filled in.
    """
    comparisons = [compare_paired(sample, seed=seed, alpha=alpha) for sample in samples]
    adjusted = holm_adjust([comparison.p_value for comparison in comparisons])
    return [
        replace(comparison, p_value_holm=value)
        for comparison, value in zip(comparisons, adjusted, strict=True)
    ]
