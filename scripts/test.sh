#!/usr/bin/env bash
# Run the whole verification gate: the same checks the artifact is expected to
# pass on a clean checkout.
#
#     ./scripts/test.sh                 # ruff + mypy + pytest + frontend
#     ./scripts/test.sh --python-only   # skip the frontend (no Node needed)
#
# The order is cheapest-first, and `set -e` stops at the first failure, so a
# lint error is reported in a second rather than after the whole pytest run.
# Each check is the reproducible one documented elsewhere:
#
#   ruff    the lint/style/annotation gate (config in pyproject.toml).
#   mypy    `mypy --strict` over ppassist, backend, tests, scripts and eval.
#   pytest  the suite AND the doctests (`--doctest-modules` is in pyproject), so
#           a broken example in a docstring fails here too.
#   npm     the frontend's counterpart -- `tsc --noEmit` plus vitest.
#
# Coverage is not measured here on purpose: the behaviours that matter are pinned
# by named tests (merge non-overlap, scoring monotonicity, the round trip, both
# pipeline arms, and end-to-end determinism in tests/test_reproducibility.py), and
# a coverage percentage is an easy number to chase without adding a real check. If
# you want one anyway: `pip install pytest-cov && pytest --cov=ppassist`.

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

PYTHON_ONLY=0
if [[ "${1:-}" == "--python-only" ]]; then
    PYTHON_ONLY=1
fi

if [[ -x .venv/bin/python ]]; then
    PYTHON=.venv/bin/python
else
    PYTHON=python
    echo "note: .venv not found, using '$(command -v python)'" >&2
fi

echo "== ruff =="
"$PYTHON" -m ruff check .

echo "== mypy --strict =="
"$PYTHON" -m mypy

echo "== pytest (suite + doctests) =="
"$PYTHON" -m pytest

if [[ "$PYTHON_ONLY" -eq 1 ]]; then
    echo "== frontend: skipped (--python-only) =="
    echo "all Python checks passed."
    exit 0
fi

if ! command -v npm >/dev/null 2>&1; then
    echo "== frontend: skipped (npm not found; run with --python-only to silence) =="
    echo "all Python checks passed; frontend NOT checked."
    exit 0
fi

echo "== frontend: npm install (first run only) =="
if [[ ! -d frontend/node_modules ]]; then
    (cd frontend && npm install)
fi

echo "== frontend: typecheck =="
(cd frontend && npm run typecheck)

echo "== frontend: vitest =="
(cd frontend && npm test)

echo "all checks passed."
