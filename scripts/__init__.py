"""Command-line entry points and the analysis logic they are thin wrappers over.

Most files here are scripts in the usual sense -- benchmarks that regenerate a
table in ``CHANGELOG.md``, a launcher, the Enron evaluation builder. Two are not:
:mod:`scripts.study_stats` and :mod:`scripts.thematic` hold the usability study's
statistics and thematic-coding logic, which are imported by
:mod:`scripts.analyze_study` and unit-tested directly.

They live here rather than in ``ppassist/`` because the core is the UI-agnostic
privacy engine and knows nothing about human subjects, and rather than in
``eval/`` because that harness measures the *engine* against the committed corpus
and must not grow a dependency on a participant database. This package is the
seam between the two: it may import from either, and neither imports from it.

The package is explicit (rather than an implicit namespace package) so a module
here has exactly one importable name. Without it ``scripts/analyze_study.py``
resolves as both ``analyze_study`` and ``scripts.analyze_study``, which
``mypy --strict`` rejects outright.
"""

from __future__ import annotations
