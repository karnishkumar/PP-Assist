"""The reproducibility contract, in one place a write-up can cite.

Determinism is a headline requirement of this artifact: two runs with the same
configuration and input must produce identical output (``CHANGELOG.md`` rule 4). The
individual units already pin their own determinism -- the generator reproduces a
corpus for a seed (``test_data_gen``), the scorer is invariant under span order
(``test_scoring``), the sanitizer round-trips (``test_reformulation``), and the
evaluation writes byte-identical CSVs (``test_eval``). This module pins the two
*compositions* those unit tests do not reach:

* the **build CLI** writes byte-identical files across runs, and its default seed
  is the single configured ``SEED`` rather than a constant of its own; and
* the **whole pipeline** -- real detection, scoring, reformulation and a canned
  client -- reproduces exactly, so everything except a real provider call is
  deterministic end to end.

There is deliberately no global ``seed_everything()`` helper: all randomness in
``ppassist`` derives from an explicitly passed ``SEED`` (Faker in ``data_gen`` and
the value-seeded Laplace noise in ``reformulation``), and nothing uses global
``random``/``numpy`` RNG state, so there is no hidden state a helper would need to
reset. These tests are the evidence for that claim.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ppassist.config import get_settings
from ppassist.data_gen.build_dataset import main as build_main
from ppassist.llm import MockClient
from ppassist.pipeline import run_pipeline

# A query carrying several entity types so the protected arm actually rewrites
# something -- an email (pattern), a name (Presidio) and an amount (pattern).
REPRODUCIBLE_QUERY = "Email ada@example.com and ask Amy Fletcher to confirm the £250 refund."

_CORPUS_FILES = ("synthetic_train.jsonl", "synthetic_test.jsonl", "sample_preview.md")


def _build(out_dir: Path, seed: int | None) -> None:
    """Run the corpus build CLI into ``out_dir``, optionally pinning ``seed``.

    Small counts keep the test fast; determinism does not depend on the size.
    """
    args = ["--train", "30", "--test", "10", "--out-dir", str(out_dir)]
    if seed is not None:
        args += ["--seed", str(seed)]
    assert build_main(args) == 0


def test_build_cli_is_byte_identical_across_runs(tmp_path: Path) -> None:
    """The same seed produces the same files, byte for byte, through the CLI."""
    first = tmp_path / "first"
    second = tmp_path / "second"
    _build(first, seed=42)
    _build(second, seed=42)
    for name in _CORPUS_FILES:
        assert (first / name).read_bytes() == (second / name).read_bytes()


def test_build_cli_defaults_to_the_configured_global_seed(tmp_path: Path) -> None:
    """Omitting ``--seed`` uses the one configured ``SEED``, not a local constant.

    The default path and an explicit run at ``get_settings().seed`` must agree, or
    the corpus a clean checkout regenerates would depend on which argument the
    caller remembered to pass.
    """
    configured = get_settings().seed
    explicit = tmp_path / "explicit"
    default = tmp_path / "default"
    _build(explicit, seed=configured)
    _build(default, seed=None)
    for name in _CORPUS_FILES:
        assert (explicit / name).read_bytes() == (default / name).read_bytes()


@pytest.mark.parametrize("privacy_on", [True, False])
def test_pipeline_is_deterministic_end_to_end(privacy_on: bool) -> None:
    """The real stack plus a canned client reproduces exactly, in either arm.

    Detection, scoring and reformulation are all seeded (Presidio/spaCy is a pure
    function of the text, pseudonyms are Faker seeded from the value), and
    :class:`~ppassist.llm.mock.MockClient` returns canned text, so the only
    non-deterministic stage in a real run -- the provider call -- is removed and
    every observable field must match.
    """
    first = run_pipeline(REPRODUCIBLE_QUERY, privacy_on, client=MockClient())
    second = run_pipeline(REPRODUCIBLE_QUERY, privacy_on, client=MockClient())

    assert first.sanitized_query == second.sanitized_query
    assert first.sent_query == second.sent_query
    assert first.display_response == second.display_response
    assert [(s.entity_type, s.start, s.end, s.text) for s in first.spans] == [
        (s.entity_type, s.start, s.end, s.text) for s in second.spans
    ]
    assert first.risk is not None and second.risk is not None
    assert first.risk.score == second.risk.score
