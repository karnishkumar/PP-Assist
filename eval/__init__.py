"""Evaluation harness: the quantitative results the dissertation reports.

This package **measures**. Nothing in it may feed a number back into
:mod:`ppassist` -- the corpus is the yardstick the write-up reports against, so
tuning against it would make every result circular. The dependency direction is
one way and enforced by convention plus a test: ``eval`` imports ``ppassist``,
never the reverse.

Nine entry points, each runnable on its own from the repository root::

    python -m eval.detection_eval    # precision / recall / F1, confusion, error lists
    python -m eval.error_analysis    # every error sorted into a labelled failure taxonomy
    python -m eval.risk_eval         # predicted risk against the gold rubric
    python -m eval.calibration       # is the risk meter calibrated: reliability, ECE, Brier
    python -m eval.leakage_eval      # baseline versus protected disclosure
    python -m eval.utility_eval      # how much of the query's wording survives
    python -m eval.pareto            # privacy-utility frontier across a policy ladder
    python -m eval.limitations       # what the measurements do NOT establish, with the numbers
    python -m eval.run_all           # all eight, plus eval/results/summary.md

Every module writes a CSV and a figure to ``eval/results/`` and returns its rows
to :mod:`eval.run_all`, which is why each exposes a ``run()`` function beside its
``main()``. Running them individually and running them together must produce the
same numbers; the only thing :mod:`eval.run_all` adds is the summary table and a
provenance header. Every reported headline number carries a 95% bootstrap
confidence interval from :mod:`eval.stats`, quantifying sampling noise within this
corpus -- never the larger uncertainty that the corpus is synthetic.

:mod:`eval.limitations` is the one module here that measures nothing. It reads
the others' CSVs and quotes them, so it cannot disagree with them, and it reports
a figure only when the file behind it exists -- what this checkout has actually
measured, rather than what the harness is capable of measuring.

Relationship to ``scripts/benchmark_*.py``
------------------------------------------
The benchmark scripts came first, one per build phase, and print to a terminal.
This package supersedes them for reporting: it writes machine-readable output,
adds the metrics they lack (a threshold-based match, a confusion matrix, error
listings, utility) and puts every figure under one seed. They are kept because
they are what §8-§11 of ``CHANGELOG.md`` were measured with, and because two
independent implementations agreeing is worth more than one implementation
asserting. :mod:`eval.detection_eval` deliberately reports an exact-match row so
that agreement is checkable rather than assumed.
"""

from __future__ import annotations

__all__: list[str] = []
