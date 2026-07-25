"""The bootstrap that puts an interval on a metric, and the one way intervals are printed.

Every headline number the harness reports is a point estimate over a few hundred
queries, and a point estimate with no interval invites a reader to over-read a
difference that is within noise. This module holds the one resampling routine the
whole harness shares, so an interval means the same thing in every table:
:func:`bootstrap_ci` resamples the *examples* with replacement and recomputes the
metric on each resample, so the interval reflects how much the figure would move
on a different sample of queries **from this corpus**.

It does not, and cannot, reflect the larger uncertainty that the corpus is
synthetic in the first place -- that is a limitation of the whole evaluation,
stated wherever these numbers are, not something a resample can measure.

Why this lives on its own
-------------------------
:func:`bootstrap_ci` began in :mod:`eval.baselines`, which imports the whole
detection stack -- Presidio, spaCy, the trained model. The four core evaluation
modules (:mod:`eval.detection_eval`, :mod:`eval.risk_eval`, :mod:`eval.leakage_eval`,
:mod:`eval.utility_eval`) and the two statistical modules built on top of them
(:mod:`eval.calibration`, :mod:`eval.pareto`) all need an interval too, and none
of them should pull that import chain in merely to resample a list of numbers.
Extracting the routine here -- pure stdlib, no ``ppassist`` import at all -- lets
every module put an interval on its headline cheaply. :mod:`eval.baselines`
re-exports the names, so nothing that imported them from there had to change.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from typing import TypeVar

__all__ = [
    "DEFAULT_CONFIDENCE",
    "DEFAULT_RESAMPLES",
    "bootstrap_ci",
    "format_ci",
]

DEFAULT_RESAMPLES = 1000
"""Bootstrap resamples per interval.

A thousand is enough for a stable 95% interval at two decimal places and cheap
here, because a resample only re-aggregates pre-computed per-example values --
nothing re-runs detection. Fixed rather than configurable in the reported path so
two runs produce byte-identical intervals; see :func:`bootstrap_ci`.
"""

DEFAULT_CONFIDENCE = 0.95
"""Nominal coverage of the reported intervals. Percentile bootstrap, two-sided."""

T = TypeVar("T")


def _percentile(sorted_values: Sequence[float], quantile: float) -> float:
    """Return a quantile of an already-sorted sequence by linear interpolation.

    Parameters
    ----------
    sorted_values
        Values in ascending order.
    quantile
        Position in ``[0, 1]``.

    Returns
    -------
    float
        The interpolated value, or ``0.0`` for an empty sequence.
    """
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    position = quantile * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    fraction = position - lower
    return sorted_values[lower] * (1.0 - fraction) + sorted_values[upper] * fraction


def bootstrap_ci(
    units: Sequence[T],
    statistic: Callable[[Sequence[T]], float],
    *,
    seed: int,
    resamples: int = DEFAULT_RESAMPLES,
    confidence: float = DEFAULT_CONFIDENCE,
) -> tuple[float, float]:
    """Return a percentile bootstrap confidence interval for a metric.

    The metric is expressed as a function of a sequence of per-example units, so
    the same helper serves a rate (units are per-query counts), a mean (units are
    per-query values) and a paired difference (units bundle two conditions' counts
    for one query). Resampling the *units* is what makes it a resample of the test
    set: each draw is a corpus of the same size assembled with replacement.

    Parameters
    ----------
    units
        Per-example records. One is drawn per position, with replacement.
    statistic
        Computes the metric from a resample. Must tolerate a resample that
        happens to contain duplicates and omit some originals.
    seed
        Seed for the resampling RNG. A fixed seed makes the interval reproducible
        to the last decimal, which is why it can live in a byte-identical CSV.
    resamples
        Number of resamples.
    confidence
        Nominal two-sided coverage.

    Returns
    -------
    tuple[float, float]
        The lower and upper interval bounds. ``(0.0, 0.0)`` for no units, since a
        metric over nothing has no spread to report.

    Examples
    --------
    A constant sample has a degenerate interval, whatever the seed:

    >>> low, high = bootstrap_ci([1.0, 1.0, 1.0], lambda xs: sum(xs) / len(xs), seed=42)
    >>> low, high
    (1.0, 1.0)
    """
    count = len(units)
    if count == 0:
        return (0.0, 0.0)

    rng = random.Random(seed)
    estimates: list[float] = []
    for _ in range(resamples):
        resample = [units[rng.randrange(count)] for _ in range(count)]
        estimates.append(statistic(resample))
    estimates.sort()

    tail = (1.0 - confidence) / 2.0
    return (_percentile(estimates, tail), _percentile(estimates, 1.0 - tail))


def format_ci(point: float, interval: tuple[float, float], *, places: int = 3) -> str:
    """Render ``point [low, high]`` the one way every table writes an interval.

    A single formatter so a confidence interval reads identically in a headline,
    a generated note and a CSV-adjacent caption. The point estimate is given
    separately rather than re-derived from the interval, because the two are not
    the same computation -- the point is the metric on the whole sample, the
    bounds are percentiles of the resamples -- and a reader is entitled to see
    both.

    Parameters
    ----------
    point
        The metric on the full sample.
    interval
        The ``(low, high)`` bounds from :func:`bootstrap_ci`.
    places
        Decimal places for all three numbers.

    Returns
    -------
    str
        e.g. ``"0.876 [0.836, 0.911]"``.

    Examples
    --------
    >>> format_ci(0.876, (0.836, 0.911))
    '0.876 [0.836, 0.911]'
    """
    return f"{point:.{places}f} [{interval[0]:.{places}f}, {interval[1]:.{places}f}]"
