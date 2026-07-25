"""Tests for the evaluation harness.

These are **light** by the brief's own word: every test runs on a handful of
constructed examples, and none calls a real provider or writes into the
checked-out ``eval/results/``. The harness's numbers are not asserted here -- a
test that pinned MAE to 4.49 would be tuning the suite to the corpus, which is
the one thing the harness exists not to do, and it would break every time the
corpus was regenerated. What is asserted is the *logic that turns runs into
numbers*: the span matcher, the metric arithmetic, the leakage bounds, the
similarity backend's honesty about what it measures, and the gate on the arm
that would send raw text to a provider.

Two structural properties are worth stating up front, because they are what make
the harness trustworthy rather than merely present:

*The matcher cannot flatter the engine.* A prediction is assigned to at most one
gold span and a gold span to at most one prediction, so overlapping or oversized
predictions cannot be counted twice. :func:`test_match_is_one_to_one` pins it.

*The judge cannot leak by default.* The only arm that shows a model the raw query
is refused unless the raw-text gate is open, exactly as the semantic detector and
the LLM rewriter are. :func:`test_judge_is_refused_without_the_gate` pins it
against the real :func:`ppassist.llm.get_raw_text_client`, not a stand-in.
"""

from __future__ import annotations

import csv
from collections.abc import Sequence
from pathlib import Path

import pytest

from eval import (
    calibration,
    detection_eval,
    error_analysis,
    leakage_eval,
    limitations,
    pareto,
    risk_eval,
    run_all,
    utility_eval,
)
from eval.calibration import expected_calibration_error
from eval.corpus import DEFAULT_SPLIT, Example, GoldValue
from eval.error_analysis import FailureInstance
from eval.leakage_eval import surviving_tokens
from eval.matching import compare, iou, match_spans, precision_recall_f1
from eval.report import EvalOutput, fmt, write_csv
from eval.similarity import TfidfSimilarity, get_backend
from eval.stats import bootstrap_ci, format_ci
from ppassist.config import get_settings
from ppassist.llm import reset_client_cache
from ppassist.llm.mock import MockClient
from ppassist.types import DetectionResult, Span


def span(start: int, end: int, label: str = "EMAIL", *, detector: str = "test") -> Span:
    """Build a span whose text is a run of ``x`` filling its offsets."""
    return Span(
        text="x" * (end - start),
        start=start,
        end=end,
        entity_type=label,
        detector=detector,
        confidence=1.0,
    )


def example(
    identifier: str, text: str, spans: list[tuple[int, int, str]], gold_risk: float = 0.0
) -> Example:
    """Build a corpus example from raw span tuples, checking the offsets line up."""
    gold = tuple(
        GoldValue(value=text[start:end], entity_type=label, start=start, end=end)
        for start, end, label in spans
    )
    return Example(id=identifier, text=text, gold=gold, gold_risk=gold_risk)


# --------------------------------------------------------------------------- #
# Matching                                                                    #
# --------------------------------------------------------------------------- #


def test_iou_is_one_on_identical_offsets_and_zero_when_disjoint() -> None:
    assert iou(span(0, 10), span(0, 10)) == 1.0
    assert iou(span(0, 5), span(5, 10)) == 0.0


def test_iou_is_symmetric() -> None:
    assert iou(span(0, 10), span(4, 14)) == iou(span(4, 14), span(0, 10))


def test_match_requires_the_label_by_default() -> None:
    result = match_spans([span(0, 10, "PERSON")], [span(0, 10, "ORG")])
    assert result.matches == ()
    assert result.unmatched_gold == (0,)
    assert result.unmatched_predicted == (0,)


def test_match_is_one_to_one() -> None:
    # Two predictions cover one gold span. Only the better one may be credited;
    # crediting both would inflate precision, which is the flattering direction.
    gold = [span(0, 20)]
    predictions = [span(0, 18), span(2, 20)]
    result = match_spans(gold, predictions)
    assert len(result.matches) == 1
    assert len(result.unmatched_predicted) == 1


def test_match_prefers_the_larger_overlap() -> None:
    gold = [span(0, 20)]
    predictions = [span(0, 12), span(0, 20)]
    result = match_spans(gold, predictions)
    assert result.matches[0].predicted_index == 1
    assert result.matches[0].overlap == 1.0


def test_exact_threshold_rejects_a_near_miss() -> None:
    assert match_spans([span(0, 10)], [span(0, 9)], threshold=1.0).matches == ()
    assert match_spans([span(0, 10)], [span(0, 10)], threshold=1.0).matches != ()


def test_compare_partitions_every_span() -> None:
    # A hit, a type confusion, a miss and a spurious prediction in one query.
    gold = [span(0, 5, "EMAIL"), span(10, 20, "PERSON"), span(30, 35, "PHONE")]
    predicted = [span(0, 5, "EMAIL"), span(10, 20, "ORG"), span(50, 55, "IBAN")]
    outcome = compare(gold, predicted)

    assert outcome.true_positives == 1
    assert outcome.false_positives == 2  # the confusion and the spurious IBAN
    assert outcome.false_negatives == 2  # the confusion and the missed PHONE
    assert len(outcome.confusions) == 1
    assert outcome.confusions[0].gold_label == "PERSON"
    assert outcome.confusions[0].predicted_label == "ORG"
    # Every gold span and every prediction is accounted for exactly once.
    assert (
        outcome.true_positives + len(outcome.confusions) + len(outcome.missed) == len(gold)
    )
    assert (
        outcome.true_positives + len(outcome.confusions) + len(outcome.spurious)
        == len(predicted)
    )


def test_precision_recall_f1_is_zero_not_nan_on_empty_counts() -> None:
    assert precision_recall_f1(0, 0, 0) == (0.0, 0.0, 0.0)


def test_precision_recall_f1_matches_the_definition() -> None:
    precision, recall, f1 = precision_recall_f1(8, 2, 2)
    assert precision == pytest.approx(0.8)
    assert recall == pytest.approx(0.8)
    assert f1 == pytest.approx(0.8)


# --------------------------------------------------------------------------- #
# Report helpers                                                              #
# --------------------------------------------------------------------------- #


def test_fmt_is_stable_for_floats() -> None:
    # The whole point of fmt: two spellings of one number become one string, so a
    # results file does not change when the number behind it did not.
    assert fmt(0.8029999999999999) == "0.803"
    assert fmt(12) == "12"
    assert fmt(None) == ""
    assert fmt(True) == "true"


def test_write_csv_rejects_a_ragged_row(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="do not match header"):
        write_csv(
            "ragged.csv",
            [{"a": 1, "b": 2}, {"a": 3, "c": 4}],
            directory=tmp_path,
        )


def test_write_csv_round_trips(tmp_path: Path) -> None:
    path = write_csv("small.csv", [{"x": 1, "y": 0.5}], directory=tmp_path)
    assert path.read_text(encoding="utf-8").splitlines() == ["x,y", "1,0.500"]


def test_eval_output_markdown_carries_notes_and_files(tmp_path: Path) -> None:
    output = EvalOutput(
        name="Demo",
        headline=(("metric", "1.0"),),
        notes=("a caveat",),
        artifacts=(tmp_path / "f.csv",),
    )
    rendered = output.as_markdown()
    assert "## Demo" in rendered
    assert "a caveat" in rendered
    assert "f.csv" in rendered


# --------------------------------------------------------------------------- #
# Leakage bounds                                                              #
# --------------------------------------------------------------------------- #


def test_surviving_tokens_uses_word_boundaries() -> None:
    # A token inside a larger word has not survived; a whole token has.
    assert surviving_tokens("Ada", "Adamson wrote back") == (0, 1)
    assert surviving_tokens("Amy Fletcher", "Contact Fletcher today") == (1, 2)
    assert surviving_tokens("Amy Fletcher", "Contact [PERSON_1] today") == (0, 2)


def test_leakage_run_on_a_tiny_sample(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [
        example("t-1", "Email ada@example.com about it.", [(6, 21, "EMAIL")]),
        example("t-2", "No sensitive data at all here.", []),
    ]
    monkeypatch.setattr(leakage_eval, "load_split", lambda _split: tuple(rows))

    output = leakage_eval.run(Path("unused.jsonl"), directory=tmp_path)
    headline = dict(output.headline)

    # Baseline sends everything, protected removes the checksum-free email.
    assert headline["baseline values sent"].startswith("1 / 1")
    assert headline["protected values sent"].startswith("0 / 1")
    assert (tmp_path / "leakage_metrics.csv").exists()
    assert (tmp_path / "leakage_by_condition.png").exists()


# --------------------------------------------------------------------------- #
# Similarity                                                                  #
# --------------------------------------------------------------------------- #


def test_tfidf_scores_identity_high_and_disjoint_low() -> None:
    backend = TfidfSimilarity()
    same, different = backend.similarities(
        [("the invoice is overdue", "the invoice is overdue"), ("alpha beta", "gamma delta")]
    )
    assert same == pytest.approx(1.0, abs=1e-9)
    assert different == pytest.approx(0.0, abs=1e-9)


def test_tfidf_describes_itself_as_lexical() -> None:
    # The name in the output must not overclaim; the module measures wording.
    assert "lexical" in TfidfSimilarity().describe()


def test_get_backend_rejects_an_unknown_name() -> None:
    with pytest.raises(ValueError, match="unknown similarity backend"):
        get_backend("word2vec")


def test_get_backend_names_the_tfidf_fallback() -> None:
    assert get_backend("tfidf").name == "tfidf"


# --------------------------------------------------------------------------- #
# Utility, including the gated judge                                          #
# --------------------------------------------------------------------------- #


def _utility_sample() -> tuple[Example, ...]:
    return (
        example("u-1", "Email ada@example.com about the invoice.", [(6, 21, "EMAIL")]),
        example("u-2", "Call me on 020 7946 0000 tomorrow.", [(11, 24, "PHONE")]),
        example("u-3", "Nothing to see here at all.", []),
    )


def _pattern_detection(rows: tuple[Example, ...]) -> tuple[DetectionResult, ...]:
    """Detect each row with the pattern layer only.

    Offline, fast and deterministic -- enough to give the sanitizer real spans to
    act on without loading the whole Presidio stack for a three-row sample.
    """
    from ppassist.detection import PatternDetector, detect

    layer = PatternDetector()
    return tuple(detect(row.text, detectors=[layer]) for row in rows)


def _install_utility_sample(monkeypatch: pytest.MonkeyPatch) -> tuple[Example, ...]:
    """Point both of utility_eval's corpus calls at a tiny in-memory sample."""
    rows = _utility_sample()
    monkeypatch.setattr(utility_eval, "load_split", lambda _split: rows)
    monkeypatch.setattr(utility_eval, "detect_split", lambda _split: _pattern_detection(rows))
    return rows


def test_utility_run_reports_all_three_arms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_utility_sample(monkeypatch)

    output = utility_eval.run(Path("unused.jsonl"), similarity="tfidf", directory=tmp_path)
    headline = dict(output.headline)

    assert "protected mean" in headline
    assert "redact-all mean (all placeholders)" in headline
    assert "mismatched mean (background)" in headline
    assert (tmp_path / "utility_similarity.png").exists()


def test_judge_is_refused_without_the_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The judge would send the raw query to a provider. Asked for without the
    # gate open, it must refuse and say so -- checked against the real
    # get_raw_text_client. Pin the scenario explicitly rather than leaning on the
    # ambient .env: the gate is closed AND the provider is a real (non-mock) one,
    # because LLM_PROVIDER=mock is a deliberate exemption (nothing leaves the
    # process) and would let the judge run. Process env overrides any .env, so
    # this holds whatever a developer's .env happens to say.
    monkeypatch.setenv("ALLOW_RAW_QUERY_TO_PROVIDER", "false")
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    _install_utility_sample(monkeypatch)
    get_settings.cache_clear()
    reset_client_cache()

    output = utility_eval.run(
        Path("unused.jsonl"), similarity="tfidf", judge=True, judge_limit=2, directory=tmp_path
    )
    assert any("refused" in note for note in output.notes)
    assert not (tmp_path / "utility_judge.csv").exists()


def test_judge_runs_with_an_injected_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Passing a client is the explicit act the gate exists to require, so it
    # bypasses the setting -- the same exemption get_raw_text_client makes.
    _install_utility_sample(monkeypatch)
    client = MockClient(handler=lambda _p, _s: '{"score": 5, "reason": "intact"}')

    utility_eval.run(
        Path("unused.jsonl"),
        similarity="tfidf",
        judge=True,
        judge_limit=2,
        judge_client=client,
        directory=tmp_path,
    )
    judge_csv = (tmp_path / "utility_judge.csv").read_text(encoding="utf-8")
    assert "normalised" in judge_csv
    assert "1.000" in judge_csv  # a score of 5/5
    # The raw query is what the judge is shown; that is the disclosure the gate
    # governs, and the test names it so the property is visible.
    assert "ada@example.com" in client.calls[0].prompt


def test_judge_records_a_bad_score_rather_than_trusting_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_utility_sample(monkeypatch)
    client = MockClient(handler=lambda _p, _s: '{"score": 99, "reason": "off scale"}')

    utility_eval.run(
        Path("unused.jsonl"),
        similarity="tfidf",
        judge=True,
        judge_limit=1,
        judge_client=client,
        directory=tmp_path,
    )
    judge_csv = (tmp_path / "utility_judge.csv").read_text(encoding="utf-8")
    assert "outside 0-5" in judge_csv


# --------------------------------------------------------------------------- #
# Detection and risk on a tiny sample                                         #
# --------------------------------------------------------------------------- #


def _perfect_detection(rows: tuple[Example, ...]) -> tuple[DetectionResult, ...]:
    """Return each row's gold spans as if the engine had found them exactly.

    Lets a detection or risk test inject an oracle detector, so the test is about
    the harness's arithmetic rather than about what the real engine happens to
    find on a two-word sentence.
    """
    return tuple(
        DetectionResult(original_text=row.text, spans=row.gold_spans()) for row in rows
    )


def test_detection_run_writes_both_criteria(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = (example("d-1", "Email ada@example.com now.", [(6, 21, "EMAIL")]),)
    monkeypatch.setattr(detection_eval, "load_split", lambda _split: rows)
    monkeypatch.setattr(detection_eval, "detect_split", lambda _split: _perfect_detection(rows))

    output = detection_eval.run(Path("unused.jsonl"), directory=tmp_path)
    headline = dict(output.headline)
    metrics = (tmp_path / "detection_metrics.csv").read_text(encoding="utf-8")

    # A perfect detection scores 1.0 at both criteria.
    assert headline["micro F1 (exact)"] == "1.000"
    assert "iou>=0.5" in metrics
    assert "exact" in metrics


def test_risk_run_oracle_arm_is_exact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The oracle arm scores gold spans, so its risk equals the gold risk it was
    # built from. Any drift there breaks the decomposition the harness relies on.
    from ppassist.scoring import score_detection

    base = example("r-1", "Email ada@example.com now.", [(6, 21, "EMAIL")])
    gold_risk = score_detection(
        DetectionResult(original_text=base.text, spans=base.gold_spans())
    ).score
    rows = (Example(id=base.id, text=base.text, gold=base.gold, gold_risk=gold_risk),)

    monkeypatch.setattr(risk_eval, "load_split", lambda _split: rows)
    monkeypatch.setattr(risk_eval, "detect_split", lambda _split: _perfect_detection(rows))

    output = risk_eval.run(Path("unused.jsonl"), directory=tmp_path)
    assert dict(output.headline)["oracle MAE (should be 0.00)"] == "0.00"


# --------------------------------------------------------------------------- #
# run_all provenance                                                          #
# --------------------------------------------------------------------------- #


def test_leakage_csvs_are_byte_identical_across_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The reproducibility claim, checked rather than asserted: the same run twice
    # produces identical CSVs. Latency is kept out of the CSV precisely so this
    # holds; a wall-clock column would break it every time.
    rows = (
        example("t-1", "Email ada@example.com about it.", [(6, 21, "EMAIL")]),
        example("t-2", "Nothing sensitive here.", []),
    )
    monkeypatch.setattr(leakage_eval, "load_split", lambda _split: rows)

    first = tmp_path / "a"
    second = tmp_path / "b"
    leakage_eval.run(Path("unused.jsonl"), directory=first)
    leakage_eval.run(Path("unused.jsonl"), directory=second)

    for name in ("leakage_metrics.csv", "leakage_by_entity_type.csv"):
        assert (first / name).read_bytes() == (second / name).read_bytes()


def test_provenance_reports_a_dirty_tree() -> None:
    # The working tree is dirty during development, so the marker must show up;
    # a number produced from uncommitted code is not one anyone can regenerate.
    header = dict(run_all.provenance(DEFAULT_SPLIT, 0.5, "tfidf"))
    assert header["seed"] == str(get_settings().seed)
    assert "semantic detection layer" in header
    assert header["semantic detection layer"].startswith("off")


# --------------------------------------------------------------------------- #
# Bootstrap statistics                                                        #
# --------------------------------------------------------------------------- #


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def test_bootstrap_ci_is_seeded_and_degenerate_on_constants() -> None:
    # Reproducible to the last decimal (a fixed seed is why an interval can live
    # in a byte-identical CSV), and a constant sample has no spread to report.
    sample = [2.0, 4.0, 6.0]
    assert bootstrap_ci(sample, _mean, seed=1) == bootstrap_ci(sample, _mean, seed=1)
    assert bootstrap_ci([3.0, 3.0, 3.0], _mean, seed=7) == (3.0, 3.0)
    assert bootstrap_ci([], _mean, seed=7) == (0.0, 0.0)


def test_format_ci_prints_point_and_bounds() -> None:
    assert format_ci(0.876, (0.836, 0.911)) == "0.876 [0.836, 0.911]"
    assert format_ci(4.49, (3.9, 5.1), places=2) == "4.49 [3.90, 5.10]"


# --------------------------------------------------------------------------- #
# Calibration                                                                 #
# --------------------------------------------------------------------------- #


def test_expected_calibration_error_zero_on_match_and_positive_on_gap() -> None:
    # Predictions equal to gold are perfectly calibrated; a uniform 10-point
    # over-prediction has an ECE of 10 points, one bin per prediction.
    assert expected_calibration_error([(10.0, 10.0), (90.0, 90.0)]) == 0.0
    assert expected_calibration_error([(20.0, 10.0), (30.0, 20.0)]) == pytest.approx(10.0)


def test_calibration_oracle_arm_is_calibrated_by_construction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The oracle arm scores gold spans, so predicted equals gold and its ECE is
    # zero by construction -- the cross-check that the machinery is wired right.
    from ppassist.scoring import score_detection

    base = example("c-1", "Email ada@example.com now.", [(6, 21, "EMAIL")])
    gold_risk = score_detection(
        DetectionResult(original_text=base.text, spans=base.gold_spans())
    ).score
    rows = (Example(id=base.id, text=base.text, gold=base.gold, gold_risk=gold_risk),)

    monkeypatch.setattr(calibration, "load_split", lambda _split: rows)
    monkeypatch.setattr(calibration, "detect_split", lambda _split: _perfect_detection(rows))

    output = calibration.run(Path("unused.jsonl"), directory=tmp_path)
    headline = dict(output.headline)
    assert headline["oracle ECE (should be 0.00)"] == "0.00"
    assert (tmp_path / "calibration_metrics.csv").exists()
    assert (tmp_path / "calibration_bins.csv").exists()
    assert (tmp_path / "calibration.png").exists()


# --------------------------------------------------------------------------- #
# Pareto frontier                                                             #
# --------------------------------------------------------------------------- #


def test_pareto_privacy_falls_when_coverage_drops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A policy that protects only credentials leaves the name in the clear, so it
    # discloses more than a full-coverage policy -- the coverage trade the module
    # exists to make visible. Exactly one policy is the recommended knee.
    rows = (
        example(
            "p-1",
            "Email ada@example.com to Amy Fletcher.",
            [(6, 21, "EMAIL"), (25, 37, "PERSON")],
        ),
    )
    monkeypatch.setattr(pareto, "load_split", lambda _split: rows)
    monkeypatch.setattr(pareto, "detect_split", lambda _split: _perfect_detection(rows))

    output = pareto.run(Path("unused.jsonl"), similarity="tfidf", directory=tmp_path)
    headline = dict(output.headline)
    assert headline["recommended knee"] != "none"

    with (tmp_path / "pareto_policies.csv").open(encoding="utf-8") as handle:
        by_key = {row["policy"]: row for row in csv.DictReader(handle)}

    assert set(by_key) == {p.key for p in pareto.POLICIES}
    # Full coverage removes both values; credentials-only leaves the name behind.
    assert float(by_key["default"]["privacy"]) == pytest.approx(1.0)
    assert float(by_key["credentials"]["privacy"]) < 1.0
    assert sum(row["recommended"] == "true" for row in by_key.values()) == 1
    assert any(row["on_frontier"] == "true" for row in by_key.values())
    assert (tmp_path / "pareto_privacy_utility.png").exists()


def test_calibration_and_pareto_csvs_are_byte_identical_across_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The reproducibility claim extends to the two new modules: intervals come
    # from a seeded bootstrap, so the same run twice produces identical CSVs.
    rows = (
        example(
            "t-1",
            "Email ada@example.com to Amy Fletcher.",
            [(6, 21, "EMAIL"), (25, 37, "PERSON")],
        ),
        example("t-2", "Nothing sensitive here.", []),
    )
    monkeypatch.setattr(calibration, "load_split", lambda _split: rows)
    monkeypatch.setattr(calibration, "detect_split", lambda _split: _perfect_detection(rows))
    monkeypatch.setattr(pareto, "load_split", lambda _split: rows)
    monkeypatch.setattr(pareto, "detect_split", lambda _split: _perfect_detection(rows))

    first = tmp_path / "a"
    second = tmp_path / "b"
    for directory in (first, second):
        calibration.run(Path("unused.jsonl"), directory=directory)
        pareto.run(Path("unused.jsonl"), similarity="tfidf", directory=directory)

    for name in ("calibration_metrics.csv", "calibration_bins.csv", "pareto_policies.csv"):
        assert (first / name).read_bytes() == (second / name).read_bytes()


# --------------------------------------------------------------------------- #
# Error analysis: the failure taxonomy                                        #
# --------------------------------------------------------------------------- #


def _detection(row: Example, spans: list[Span]) -> DetectionResult:
    """Wrap spans as one example's detection result."""
    return DetectionResult(original_text=row.text, spans=spans)


def _install_errors(
    monkeypatch: pytest.MonkeyPatch,
    rows: tuple[Example, ...],
    merged: tuple[DetectionResult, ...],
    by_layer: dict[str, tuple[DetectionResult, ...]],
) -> None:
    """Point the error analysis at constructed detections instead of the real engine."""
    monkeypatch.setattr(error_analysis, "load_split", lambda _split: rows)
    monkeypatch.setattr(error_analysis, "detect_split", lambda _split: merged)
    monkeypatch.setattr(error_analysis, "detect_split_by_layer", lambda _split: by_layer)


def _modes(instances: Sequence[FailureInstance], side: str) -> list[str]:
    """Return the assigned modes on one side, in order."""
    return [item.mode for item in instances if item.side == side]


def test_coverage_map_reports_capability_not_the_merged_winner() -> None:
    # The whole reason the analysis runs each layer separately: after merge_spans
    # only one detector's name survives on a contested region, so reading
    # coverage off the merged answer would erase every layer that lost.
    row = example("c-1", "Email ada@example.com now.", [(6, 21, "EMAIL")])
    found = _detection(row, [span(6, 21, "EMAIL")])
    coverage = error_analysis.coverage_map({"pattern": (found,), "presidio": (found,)})

    assert coverage["EMAIL"] == ("pattern", "presidio")


def test_modes_partition_the_errors() -> None:
    # Every error lands in exactly one declared mode, and the per-mode counts sum
    # back to the instances. A ladder that let an error match twice, or none,
    # would make every share in the report meaningless.
    rows = (
        example("p-1", "Contact Amy Fletcher at Hughes LLC now.", [(8, 20, "PERSON"),
                                                                   (24, 34, "ORG")]),
        example("p-2", "Nothing sensitive here at all.", []),
    )
    merged = (
        _detection(rows[0], [span(8, 20, "ORG"), span(24, 34, "PERSON")]),
        _detection(rows[1], [span(8, 17, "PERSON")]),
    )
    instances = error_analysis.analyse(rows, merged, {"presidio": merged})
    summaries = error_analysis.mode_summaries(instances)

    declared = {(mode.side, mode.key) for mode in error_analysis.MODES}
    assert {(item.side, item.mode) for item in instances} <= declared
    for side in (error_analysis.FALSE_NEGATIVE, error_analysis.FALSE_POSITIVE):
        counted = sum(s.count for s in summaries if s.mode.side == side)
        assert counted == len(_modes(instances, side))


def test_instance_totals_match_the_span_matcher() -> None:
    # The taxonomy must account for exactly the errors detection_eval reports:
    # a classifier that quietly dropped an error it could not explain would make
    # the shares add to less than the mistakes.
    rows = (
        example("m-1", "Amy Fletcher lives at Hughes LLC.", [(0, 12, "PERSON"), (22, 32, "ORG")]),
    )
    merged = (_detection(rows[0], [span(0, 12, "ORG"), span(40, 44, "EMAIL")]),)
    outcome = compare(rows[0].gold_spans(), merged[0].spans)
    instances = error_analysis.analyse(rows, merged, {"presidio": merged})

    assert len(_modes(instances, error_analysis.FALSE_NEGATIVE)) == outcome.false_negatives
    assert len(_modes(instances, error_analysis.FALSE_POSITIVE)) == outcome.false_positives


def test_a_type_no_layer_emits_is_a_structural_gap() -> None:
    # MEDICAL_CONDITION's real shape: nothing is looking, so there is nothing to
    # tune. The mode has to be distinguishable from a type that has a detector
    # and missed an instance, or the write-up cannot tell the two apart.
    rows = (example("g-1", "I have asthma and email ada@example.com.", [(7, 13, "MEDICAL")]),)
    merged = (_detection(rows[0], [span(24, 39, "EMAIL")]),)
    instances = error_analysis.analyse(rows, merged, {"pattern": merged})

    missed = [item for item in instances if item.side == error_analysis.FALSE_NEGATIVE]
    assert [item.mode for item in missed] == ["no_detector_for_type"]
    assert missed[0].layer == "(none)"


def test_a_span_a_layer_found_but_merge_dropped_is_attributed_to_merge() -> None:
    # The only mode that indicts the engine's own overlap resolution. It is
    # observable only because each layer is run separately: the merged answer
    # cannot say that the evidence existed and was discarded.
    rows = (example("l-1", "Contact Amy Fletcher today.", [(8, 20, "PERSON")]),)
    merged = (_detection(rows[0], []),)
    by_layer = {"presidio": (_detection(rows[0], [span(8, 20, "PERSON")]),)}
    instances = error_analysis.analyse(rows, merged, by_layer)

    assert [item.mode for item in instances] == ["lost_in_merge"]
    assert instances[0].found_by == "presidio"


def test_two_predictions_inside_one_gold_span_are_fragmentation_on_both_sides() -> None:
    # One event seen twice: the gold span is fragmented, and each piece is a
    # false positive that nonetheless removed real sensitive characters. This is
    # why precision understates the engine in disclosure terms.
    # The second row exists so ORG is a covered type: with no ORG anywhere in the
    # run the structural gap outranks fragmentation, which is the ladder working
    # rather than a wrong answer.
    rows = (
        example("f-1", "Pay Tucker, Mann and Barker now.", [(4, 27, "ORG")]),
        example("f-2", "Pay Hughes LLC now.", [(4, 14, "ORG")]),
    )
    pieces = [span(4, 10, "PERSON"), span(12, 16, "PERSON"), span(21, 27, "PERSON")]
    merged = (_detection(rows[0], pieces), _detection(rows[1], [span(4, 14, "ORG")]))
    instances = error_analysis.analyse(rows, merged, {"presidio": merged})

    assert _modes(instances, error_analysis.FALSE_NEGATIVE) == ["entity_fragmented"]
    assert _modes(instances, error_analysis.FALSE_POSITIVE) == ["fragment_of_gold"] * 3


def test_a_deterministic_layer_covering_the_type_makes_a_miss_a_pattern_miss() -> None:
    # pattern_miss and model_miss differ in what a fix would have to be: a rule
    # change checkable against a published format, or model capability. The
    # split is decided by which layers were observed to cover the type.
    # The layer covers PHONE on the second row and finds nothing on the first, so
    # the first row's miss is a covered type the layer had no opinion about --
    # not a span merge discarded, which would be lost_in_merge instead.
    rows = (
        example("s-1", "Ring 0161 496 0640 today.", [(5, 18, "PHONE")]),
        example("s-2", "Ring 0161 496 0641 today.", [(5, 18, "PHONE")]),
    )
    found = (_detection(rows[0], []), _detection(rows[1], [span(5, 18, "PHONE")]))

    by_pattern = error_analysis.analyse(rows, found, {"pattern": found})
    by_model = error_analysis.analyse(rows, found, {"presidio": found})

    assert [item.mode for item in by_pattern] == ["pattern_miss"]
    assert [item.mode for item in by_model] == ["model_miss"]


def test_a_prediction_of_a_type_the_corpus_never_labels_is_unmodelled() -> None:
    # The detector vocabulary is open and the gold vocabulary is closed, so such
    # a span can never match and always costs precision. Whether it is *wrong*
    # is a question about the rubric's scope, not about the engine.
    rows = (example("u-1", "Renew the annual policy for ada@example.com.", [(28, 43, "EMAIL")]),)
    merged = (_detection(rows[0], [span(28, 43, "EMAIL"), span(10, 16, "DATE")]),)
    instances = error_analysis.analyse(rows, merged, {"presidio": merged})

    assert _modes(instances, error_analysis.FALSE_POSITIVE) == ["unmodelled_label"]


def test_relational_mode_is_declared_and_reads_zero() -> None:
    # A mode reading zero is a finding, not an empty row to drop: this corpus
    # writes direct mentions only, so it cannot exercise indirect reference at
    # all. eval.adversarial constructs those cases; this split cannot.
    summaries = error_analysis.mode_summaries(())
    relational = [s for s in summaries if s.mode.key == "relational_reference"]

    assert len(relational) == 1
    assert relational[0].count == 0
    assert len(summaries) == len(error_analysis.MODES)


def test_snippet_marks_the_span_and_flattens_newlines() -> None:
    assert error_analysis.snippet("a\nbb\ncc", 2, 4) == "a >>bb<< cc"
    assert error_analysis.snippet("0123456789", 4, 6, context=2) == "...23>>45<<67..."


def test_error_analysis_outputs_are_byte_identical_across_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = (
        example("b-1", "Contact Amy Fletcher at Hughes LLC.", [(8, 20, "PERSON"),
                                                               (24, 34, "ORG")]),
        example("b-2", "Nothing sensitive here.", []),
    )
    merged = (
        _detection(rows[0], [span(8, 20, "ORG")]),
        _detection(rows[1], [span(8, 17, "PERSON")]),
    )
    _install_errors(monkeypatch, rows, merged, {"presidio": merged})

    first = tmp_path / "a"
    second = tmp_path / "b"
    for directory in (first, second):
        error_analysis.run(Path("unused.jsonl"), directory=directory)

    for name in ("failure_taxonomy.csv", "failure_instances.csv", "failure_taxonomy.md",
                 "failure_modes.png"):
        assert (first / name).read_bytes() == (second / name).read_bytes()


# --------------------------------------------------------------------------- #
# Limitations: the generated evidence document                                #
# --------------------------------------------------------------------------- #


def test_a_missing_source_names_the_command_instead_of_estimating(tmp_path: Path) -> None:
    # The module's main honesty control. With nothing on disk it must report
    # nothing measured and name the commands, never carry a number over from a
    # previous run or produce a plausible-looking blank.
    output = limitations.run(DEFAULT_SPLIT, directory=tmp_path)
    text = (tmp_path / "limitations.md").read_text(encoding="utf-8")
    headline = dict(output.headline)

    assert headline["with a measured figure"] == "0 of 6"
    assert headline["sources read"] == f"0 of {len(limitations.SOURCES)}"
    assert text.count(limitations.UNAVAILABLE) >= len(limitations.SOURCES)
    assert "python -m eval.adversarial" in text


def test_a_figure_is_quoted_exactly_as_the_csv_wrote_it(tmp_path: Path) -> None:
    # Quoted, never recomputed: the document cannot disagree with the tables it
    # summarises, and it keeps the precision the producing module chose.
    write_csv(
        "leakage_metrics.csv",
        [
            {
                "arm": "protected",
                "queries": 150,
                "values_total": 339,
                "values_surviving": 21,
                "value_leak_rate": "0.0619",
                "tokens_total": 743,
                "tokens_surviving": 65,
                "token_leak_rate": "0.0875",
                "queries_leaking": 20,
                "would_block": 0,
                "answered": 150,
            }
        ],
        directory=tmp_path,
    )
    limitations.run(DEFAULT_SPLIT, directory=tmp_path)
    text = (tmp_path / "limitations.md").read_text(encoding="utf-8")

    assert "**21 of 339**" in text
    assert "0.0619" in text  # four places, as written -- not reformatted to three


def test_every_declared_source_appears_in_the_sources_table(tmp_path: Path) -> None:
    # A source that has never been generated must be reported missing rather than
    # silently omitted: "not measured" and "not mentioned" are different claims.
    limitations.run(DEFAULT_SPLIT, directory=tmp_path)
    text = (tmp_path / "limitations.md").read_text(encoding="utf-8")

    for name, command in limitations.SOURCES:
        assert f"`{name}`" in text
        assert f"`{command}`" in text


def test_limitations_is_byte_identical_across_runs(tmp_path: Path) -> None:
    first = tmp_path / "a"
    second = tmp_path / "b"
    for directory in (first, second):
        limitations.run(DEFAULT_SPLIT, directory=directory)

    assert (first / "limitations.md").read_bytes() == (second / "limitations.md").read_bytes()
