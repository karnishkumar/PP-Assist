"""Tests for the usability-study analysis: paired statistics, thematic coding, synthesis.

Every participant, transcript and code in this file is a toy fixture constructed
inline to exercise a code path. None of it is study data, and there is none in
the repository to use -- no study has been run. The statistical assertions are
against hand-computable values, so a wrong answer fails here rather than in a
dissertation.
"""

from __future__ import annotations

import doctest
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pandas as pd
import pytest

from scripts import analyze_study, study_stats, thematic

# --------------------------------------------------------------------------
# Doctests
#
# scripts/ is not in pytest's testpaths (importing every script at collection
# would run the wrong things), so the executable docstring claims in these two
# modules are run explicitly instead of being silently skipped.
# --------------------------------------------------------------------------


@pytest.mark.parametrize("module", [study_stats, thematic])
def test_module_doctests(module: ModuleType) -> None:
    results = doctest.testmod(module, verbose=False)
    assert results.failed == 0


# --------------------------------------------------------------------------
# Effect sizes and adjustments
# --------------------------------------------------------------------------


def test_cohens_dz_is_the_mean_over_the_sample_deviation() -> None:
    # mean 2.0, sample stdev 1.0
    assert study_stats.cohens_dz([1.0, 2.0, 3.0]) == pytest.approx(2.0)


def test_cohens_dz_reports_zero_rather_than_diverging_on_a_constant_sample() -> None:
    # The quantity is undefined; a bootstrap resample can easily be constant, so
    # returning 0.0 keeps the interval finite instead of infinite.
    assert study_stats.cohens_dz([3.0, 3.0, 3.0]) == 0.0
    assert study_stats.cohens_dz([1.0]) == 0.0


def test_rank_biserial_saturates_when_everyone_moves_the_same_way() -> None:
    assert study_stats.rank_biserial([1.0, 2.0, 3.0]) == pytest.approx(1.0)
    assert study_stats.rank_biserial([-1.0, -2.0, -3.0]) == pytest.approx(-1.0)


def test_rank_biserial_cancels_on_symmetric_differences_and_ignores_zeros() -> None:
    assert study_stats.rank_biserial([1.0, -1.0]) == pytest.approx(0.0)
    assert study_stats.rank_biserial([0.0, 0.0]) == 0.0
    # Zeros are dropped, so these are the same sample as [1.0, 2.0, 3.0].
    assert study_stats.rank_biserial([0.0, 1.0, 2.0, 0.0, 3.0]) == pytest.approx(1.0)


def test_holm_adjustment_is_monotone_and_capped() -> None:
    raw = [0.01, 0.04, 0.03]
    assert study_stats.holm_adjust(raw) == pytest.approx([0.03, 0.06, 0.06])
    # Large p-values cannot exceed 1 after multiplication.
    assert all(value <= 1.0 for value in study_stats.holm_adjust([0.5, 0.6, 0.9]))


def test_holm_adjustment_carries_nan_through_and_shrinks_the_family() -> None:
    adjusted = study_stats.holm_adjust([0.01, float("nan"), 0.02])
    assert adjusted[1] != adjusted[1]  # nan preserved
    # Family size is 2, not 3: a test that did not run cannot inflate the others.
    assert adjusted[0] == pytest.approx(0.02)


# --------------------------------------------------------------------------
# Small-sample honesty
# --------------------------------------------------------------------------


def test_exact_wilcoxon_cannot_reach_significance_below_six_pairs() -> None:
    # 2 / 2**n. This is the fact the power note exists to report.
    assert study_stats.smallest_two_sided_p(5) == pytest.approx(0.0625)
    assert study_stats.smallest_two_sided_p(6) == pytest.approx(0.03125)

    note = study_stats.power_note(5)
    assert note.significance_reachable is False
    assert "could have been significant" in note.text

    assert study_stats.power_note(6).significance_reachable is True


def test_minimum_detectable_effect_matches_a_published_value() -> None:
    # Paired t-test, n = 20, alpha .05, power .80 -> d_z of about 0.66.
    assert study_stats.minimum_detectable_dz(20) == pytest.approx(0.66, abs=0.01)
    # Smaller samples need larger effects.
    assert study_stats.minimum_detectable_dz(10) > study_stats.minimum_detectable_dz(25)
    assert study_stats.minimum_detectable_dz(1) != study_stats.minimum_detectable_dz(1)  # nan


def test_power_note_reports_no_pairs_without_inventing_a_limit() -> None:
    note = study_stats.power_note(0)
    assert note.n_pairs == 0
    assert "no comparison was possible" in note.text.lower()


# --------------------------------------------------------------------------
# The paired comparison and its normality check
# --------------------------------------------------------------------------


def _sample(
    measure: str, protected: list[float], baseline: list[float]
) -> study_stats.PairedSample:
    return study_stats.PairedSample(
        measure=measure,
        protected=tuple(protected),
        baseline=tuple(baseline),
        participants=tuple(f"p-{index}" for index in range(len(protected))),
    )


def test_normality_check_is_reported_and_selects_the_test() -> None:
    # A heavily skewed set of differences: one huge value among small ones.
    skewed = _sample(
        "time",
        protected=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 900.0],
        baseline=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    )
    result = study_stats.compare_paired(skewed, seed=42)
    assert result.normality.ran is True
    assert result.normality.normal is False
    assert "Shapiro-Wilk" in result.normality.note
    assert result.test_name.startswith("Wilcoxon signed-rank")
    assert result.effect_name == "rank-biserial r"


def test_a_normal_difference_selects_the_paired_t_test() -> None:
    protected = [10.2, 9.8, 10.5, 9.5, 10.1, 9.9, 10.3, 9.7, 10.0, 10.4]
    baseline = [5.1, 5.0, 4.9, 5.2, 5.0, 4.8, 5.1, 5.0, 4.9, 5.2]
    result = study_stats.compare_paired(_sample("risk_before_send", protected, baseline), seed=42)
    assert result.normality.ran is True
    assert result.normality.normal is True
    assert result.test_name == "paired t-test"
    assert result.effect_name == "Cohen's dz"


def test_too_few_pairs_falls_back_to_the_non_parametric_branch() -> None:
    result = study_stats.compare_paired(_sample("edits", [1.0, 2.0], [0.0, 0.0]), seed=42)
    assert result.normality.ran is False
    assert "at least 3" in result.normality.note
    assert result.test_name.startswith("Wilcoxon signed-rank")


def test_all_zero_differences_do_not_crash_and_report_no_effect() -> None:
    result = study_stats.compare_paired(_sample("completion", [1.0] * 5, [1.0] * 5), seed=42)
    assert result.effect_size == 0.0
    assert result.p_value == 1.0
    assert "all differences zero" in result.test_name


def test_comparison_shapes_are_stable_and_intervals_bracket_the_estimate() -> None:
    protected = [12.0, 15.0, 9.0, 20.0, 11.0, 14.0, 8.0, 16.0]
    baseline = [30.0, 34.0, 28.0, 41.0, 29.0, 33.0, 26.0, 35.0]
    result = study_stats.compare_paired(_sample("risk_before_send", protected, baseline), seed=42)

    assert result.n_pairs == 8
    assert result.mean_difference < 0  # protected sends at lower risk here
    low, high = result.difference_ci
    assert low <= result.mean_difference <= high
    effect_low, effect_high = result.effect_ci
    assert effect_low <= result.effect_size <= effect_high


def test_comparison_is_deterministic_for_one_seed() -> None:
    sample = _sample("edits", [3.0, 1.0, 4.0, 1.0, 5.0, 9.0], [2.0, 2.0, 2.0, 2.0, 2.0, 2.0])
    first = study_stats.compare_paired(sample, seed=42)
    second = study_stats.compare_paired(sample, seed=42)
    assert first == second


def test_compare_measures_fills_in_the_family_adjustment() -> None:
    samples = [
        _sample(measure.key, [3.0, 4.0, 5.0, 6.0, 7.0], [1.0, 1.0, 1.0, 1.0, 1.0])
        for measure in study_stats.MEASURES
    ]
    comparisons = study_stats.compare_measures(samples, seed=42)
    assert len(comparisons) == len(study_stats.MEASURES)
    for comparison in comparisons:
        assert comparison.p_value_holm >= comparison.p_value


def test_an_empty_sample_produces_nan_rather_than_a_number() -> None:
    result = study_stats.compare_paired(_sample("time", [], []), seed=42)
    assert result.n_pairs == 0
    assert result.mean_difference != result.mean_difference  # nan
    assert "not run" in result.test_name


# --------------------------------------------------------------------------
# Cohen's kappa
# --------------------------------------------------------------------------


def test_cohens_kappa_matches_a_hand_worked_example() -> None:
    # 50 items: 20 agreed present, 15 agreed absent, 5 + 10 disagreed.
    # p_o = 35/50 = 0.70; p_e = (25/50)(30/50) + (25/50)(20/50) = 0.50
    # kappa = (0.70 - 0.50) / (1 - 0.50) = 0.40
    coder_a = ["yes"] * 25 + ["no"] * 25
    coder_b = ["yes"] * 20 + ["no"] * 5 + ["yes"] * 10 + ["no"] * 15
    assert thematic.cohens_kappa(coder_a, coder_b) == pytest.approx(0.40)


def test_cohens_kappa_is_one_on_perfect_agreement_and_zero_at_chance() -> None:
    labels = ["a", "b", "a", "b", "a", "a"]
    assert thematic.cohens_kappa(labels, labels) == pytest.approx(1.0)

    # Independent-looking judgements whose agreement is exactly what the
    # marginals predict: 2x2 with counts 1/1/1/1, p_o = 0.5, p_e = 0.5.
    first = [True, True, False, False]
    second = [True, False, True, False]
    assert thematic.cohens_kappa(first, second) == pytest.approx(0.0)


def test_cohens_kappa_goes_negative_below_chance() -> None:
    assert thematic.cohens_kappa([True, False], [False, True]) < 0


def test_cohens_kappa_is_one_when_both_coders_used_a_single_label() -> None:
    # p_e = 1, so the ratio is undefined; perfect agreement is the only
    # consistent report.
    assert thematic.cohens_kappa([False] * 5, [False] * 5) == 1.0


def test_cohens_kappa_rejects_mismatched_or_empty_input() -> None:
    with pytest.raises(ValueError):
        thematic.cohens_kappa(["a"], ["a", "b"])
    with pytest.raises(ValueError):
        thematic.cohens_kappa([], [])


# --------------------------------------------------------------------------
# The thematic workspace: templates invent nothing
# --------------------------------------------------------------------------


def _workspace(tmp_path: Path, transcripts: dict[str, str]) -> Path:
    workspace = tmp_path / "qual"
    (workspace / thematic.TRANSCRIPTS_DIR).mkdir(parents=True)
    for name, text in transcripts.items():
        (workspace / thematic.TRANSCRIPTS_DIR / f"{name}.txt").write_text(text, encoding="utf-8")
    return workspace


def test_segmentation_is_stable_and_drops_empty_paragraphs() -> None:
    units = thematic.segment_transcript("one\n\n\n\ntwo\n\nthree", "p-9")
    assert [unit.unit_id for unit in units] == ["p-9:000", "p-9:001", "p-9:002"]
    assert [unit.text for unit in units] == ["one", "two", "three"]


def test_init_workspace_writes_an_empty_codebook_and_no_codes(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path, {"p-1": "first turn\n\nsecond turn\n"})
    units = thematic.load_transcripts(workspace / thematic.TRANSCRIPTS_DIR)
    thematic.init_workspace(workspace, units)

    payload = json.loads((workspace / thematic.CODEBOOK_FILE).read_text(encoding="utf-8"))
    assert payload["codes"] == []

    rows = (workspace / thematic.CODINGS_FILE).read_text(encoding="utf-8").splitlines()
    assert rows[0] == ",".join(thematic.CODING_COLUMNS)
    assert len(rows) == 3  # header + one blank row per unit
    for row in rows[1:]:
        # coder_id and code_id are blank: no code is assigned by the template.
        assert row.endswith(",,")


def test_init_workspace_never_overwrites_real_work(tmp_path: Path) -> None:
    workspace = tmp_path / "qual"
    workspace.mkdir()
    (workspace / thematic.CODEBOOK_FILE).write_text(
        json.dumps({"codes": [{"id": "trust", "label": "trust", "definition": "d"}]}),
        encoding="utf-8",
    )
    written = thematic.init_workspace(workspace)
    assert (workspace / thematic.CODEBOOK_FILE) not in written
    assert thematic.load_codebook(workspace / thematic.CODEBOOK_FILE).ids() == ("trust",)


def test_load_codebook_rejects_duplicate_and_unnamed_codes(tmp_path: Path) -> None:
    path = tmp_path / thematic.CODEBOOK_FILE
    path.write_text(json.dumps({"codes": [{"id": "a"}, {"id": "a"}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        thematic.load_codebook(path)

    path.write_text(json.dumps({"codes": [{"label": "no id"}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty 'id'"):
        thematic.load_codebook(path)


def test_load_codings_refuses_a_code_the_codebook_does_not_define(tmp_path: Path) -> None:
    codebook = thematic.Codebook(name="", notes="", codes=(thematic.Code("trust", "Trust"),))
    path = tmp_path / thematic.CODINGS_FILE
    path.write_text(
        "unit_id,participant_id,coder_id,code_id\np-1:000,p-1,alice,trsut\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="not in codebook.json"):
        thematic.load_codings(path, codebook)


def test_load_codings_keeps_a_reviewed_but_uncoded_row_and_skips_untouched_ones(
    tmp_path: Path,
) -> None:
    codebook = thematic.Codebook(name="", notes="", codes=(thematic.Code("trust", "Trust"),))
    path = tmp_path / thematic.CODINGS_FILE
    path.write_text(
        "unit_id,participant_id,coder_id,code_id\n"
        "p-1:000,p-1,alice,\n"  # reviewed, no code applied
        "p-1:001,p-1,,\n",  # nobody has looked at this one yet
        encoding="utf-8",
    )
    codings = thematic.load_codings(path, codebook)
    assert len(codings) == 1
    assert codings[0].coder_id == "alice"
    assert codings[0].code_id is None


# --------------------------------------------------------------------------
# The thematic analysis over researcher-supplied files
# --------------------------------------------------------------------------


def _coded_workspace(tmp_path: Path) -> Path:
    """A two-coder workspace with codes and codings a researcher wrote."""
    workspace = _workspace(
        tmp_path,
        {
            "p-1": "worried about the address\n\nliked the highlighting\n",
            "p-2": "worried about the address\n\ndid not trust it\n",
        },
    )
    (workspace / thematic.CODEBOOK_FILE).write_text(
        json.dumps(
            {
                "name": "toy",
                "notes": "",
                "codes": [
                    {"id": "trust", "label": "Trust", "definition": "talks about trusting it"},
                    {"id": "clarity", "label": "Clarity", "definition": "talks about clarity"},
                ],
            }
        ),
        encoding="utf-8",
    )
    rows = [
        "unit_id,participant_id,coder_id,code_id",
        # alice reviews all four units
        "p-1:000,p-1,alice,trust",
        "p-1:001,p-1,alice,clarity",
        "p-2:000,p-2,alice,trust",
        "p-2:001,p-2,alice,",
        # bob reviews all four and agrees on three
        "p-1:000,p-1,bob,trust",
        "p-1:001,p-1,bob,clarity",
        "p-2:000,p-2,bob,trust",
        "p-2:001,p-2,bob,trust",
    ]
    (workspace / thematic.CODINGS_FILE).write_text("\n".join(rows) + "\n", encoding="utf-8")
    return workspace


def test_analyse_counts_only_what_the_researcher_wrote(tmp_path: Path) -> None:
    summary = thematic.analyse(_coded_workspace(tmp_path))
    assert summary.transcripts == 2
    assert summary.units == 4
    assert summary.codes == 2
    assert summary.coders == ("alice", "bob")
    assert summary.primary_coder == "alice"

    frequencies = {item.code_id: item for item in summary.frequencies}
    assert frequencies["trust"].units == 2
    assert frequencies["trust"].participants == 2
    assert frequencies["clarity"].units == 1
    assert frequencies["clarity"].participants == 1


def test_analyse_computes_per_code_kappa_over_the_shared_units(tmp_path: Path) -> None:
    summary = thematic.analyse(_coded_workspace(tmp_path))
    assert summary.reliability_units == 4
    kappas = {result.code_id: result for result in summary.kappas}

    # Clarity: both applied it to exactly the same one unit of four -> perfect.
    assert kappas["clarity"].kappa == pytest.approx(1.0)
    # Trust: alice 2 of 4, bob 3 of 4, agreeing on 3.
    # p_o = 0.75; p_e = 0.5*0.75 + 0.5*0.25 = 0.5; kappa = 0.5
    assert kappas["trust"].kappa == pytest.approx(0.5)
    assert kappas["trust"].observed_agreement == pytest.approx(0.75)
    assert kappas["trust"].expected_agreement == pytest.approx(0.5)
    assert summary.mean_kappa == pytest.approx(0.75)


def test_analyse_on_an_empty_workspace_reports_nothing_and_says_why(tmp_path: Path) -> None:
    workspace = tmp_path / "empty"
    workspace.mkdir()
    summary = thematic.analyse(workspace)
    assert summary.codes == 0
    assert summary.units == 0
    assert summary.frequencies == ()
    assert summary.kappas == ()
    assert summary.mean_kappa != summary.mean_kappa  # nan
    joined = " ".join(summary.notes)
    assert "defines no codes" in joined
    assert "does not propose codes" in joined
    assert "no transcripts found" in joined


def test_analyse_says_so_when_only_one_coder_is_present(tmp_path: Path) -> None:
    workspace = _coded_workspace(tmp_path)
    text = (workspace / thematic.CODINGS_FILE).read_text(encoding="utf-8")
    kept = [line for line in text.splitlines() if ",bob," not in line]
    (workspace / thematic.CODINGS_FILE).write_text("\n".join(kept) + "\n", encoding="utf-8")

    summary = thematic.analyse(workspace)
    assert summary.kappas == ()
    assert any("needs two coders" in note for note in summary.notes)


# --------------------------------------------------------------------------
# Pairing and the end-to-end script
# --------------------------------------------------------------------------


def _events(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Build a study dataframe from toy rows, mirroring the export's columns."""
    import pandas as pd

    from ppassist.logging_store.study import CSV_COLUMNS

    frame = pd.DataFrame(rows)
    for column in CSV_COLUMNS:
        if column not in frame.columns:
            frame[column] = None
    return frame[list(CSV_COLUMNS)]


def _task(
    participant: str,
    condition: str,
    *,
    risk: float,
    edits: int,
    time_ms: float,
    completed: int = 1,
) -> dict[str, Any]:
    return {
        "id": 0,
        "participant_id": participant,
        "session_id": "s",
        "created_at": "2026-01-01T00:00:00+00:00",
        "event_type": "task",
        "condition": condition,
        "task_id": "t",
        "completed": completed,
        "edit_count": edits,
        "suggestions_offered": 2,
        "suggestions_accepted": 1,
        "risk_before_send": risk,
        "time_on_task_ms": time_ms,
        "raw_query_mode": "omit",
    }


def _toy_frame(people: int = 8) -> pd.DataFrame:
    """Both arms for every participant, so everything can be paired."""
    rows = []
    for index in range(people):
        person = f"p-{index}"
        rows.append(
            {
                "id": 0,
                "participant_id": person,
                "event_type": "consent",
                "created_at": "2026-01-01T00:00:00+00:00",
                "consent_version": "v1",
                "raw_query_mode": "omit",
                "edit_count": 0,
                "suggestions_offered": 0,
                "suggestions_accepted": 0,
            }
        )
        rows.append(
            _task(person, "protected", risk=10.0 + index, edits=1 + index % 2, time_ms=1000 + index)
        )
        rows.append(
            _task(person, "baseline", risk=30.0 + index, edits=index % 3, time_ms=1400 + index)
        )
    return _events(rows)


def test_pairing_aligns_participants_and_excludes_the_unpairable() -> None:
    frame = _toy_frame(4)
    extra = _events([_task("p-lonely", "protected", risk=50.0, edits=0, time_ms=900)])

    import pandas as pd

    combined = pd.concat([frame, extra], ignore_index=True)
    samples = analyze_study.paired_samples(combined)

    by_key = {sample.measure: sample for sample in samples}
    risk = by_key["risk_before_send"]
    assert risk.participants == ("p-0", "p-1", "p-2", "p-3")
    assert risk.excluded == 1
    assert len(risk.protected) == len(risk.baseline) == 4
    # Every protected reading is 20 points below its baseline pair, by construction.
    assert list(risk.differences) == pytest.approx([-20.0] * 4)


def test_pairing_averages_a_participants_several_tasks_into_one_value() -> None:
    rows = [
        _task("p-0", "protected", risk=10.0, edits=0, time_ms=100),
        _task("p-0", "protected", risk=20.0, edits=0, time_ms=100),
        _task("p-0", "baseline", risk=40.0, edits=0, time_ms=100),
    ]
    samples = analyze_study.paired_samples(_events(rows))
    risk = next(sample for sample in samples if sample.measure == "risk_before_send")
    # One person, one value per arm: the mean of 10 and 20, not two votes.
    assert risk.protected == pytest.approx((15.0,))
    assert risk.baseline == pytest.approx((40.0,))


def test_main_writes_the_synthesis_file_with_every_section(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    csv_path = tmp_path / "export.csv"
    _toy_frame(8).to_csv(csv_path, index=False)
    out = tmp_path / "out"
    workspace = _coded_workspace(tmp_path)

    code = analyze_study.main(
        ["--csv", str(csv_path), "--out", str(out), "--qual", str(workspace)]
    )
    assert code == 0

    payload = json.loads((out / "study_results.json").read_text(encoding="utf-8"))
    assert payload["descriptive"]["enrolled"] == 8
    assert payload["quantitative"]["n_pairs"] == 8
    assert len(payload["quantitative"]["comparisons"]) == len(study_stats.MEASURES)
    assert payload["qualitative"]["codes"] == 2
    assert payload["qualitative"]["mean_kappa"] == pytest.approx(0.75)
    assert any("no usability study has been run" in note.lower() for note in payload["caveats"])

    # Every figure named in the synthesis exists on disk.
    assert payload["figures"]
    for name in payload["figures"]:
        assert Path(name).exists()
    assert (out / "study_paired_differences.png").exists()
    assert (out / "study_theme_frequency.png").exists()

    printed = capsys.readouterr().out
    assert "no usability study has been run" in printed.lower()
    assert "Shapiro-Wilk" in printed
    assert "Holm-adjusted" in printed


def test_synthesis_is_valid_json_when_statistics_are_undefined(tmp_path: Path) -> None:
    # One participant, one arm: nothing can be paired, so every statistic is nan.
    csv_path = tmp_path / "export.csv"
    _events([_task("p-0", "protected", risk=10.0, edits=0, time_ms=100)]).to_csv(
        csv_path, index=False
    )
    out = tmp_path / "out"
    arguments = ["--csv", str(csv_path), "--out", str(out), "--qual", str(tmp_path)]
    assert analyze_study.main(arguments) == 0

    text = (out / "study_results.json").read_text(encoding="utf-8")
    assert "NaN" not in text  # json.dumps would otherwise emit invalid JSON
    payload = json.loads(text)
    assert payload["quantitative"]["n_pairs"] == 0
    assert payload["quantitative"]["comparisons"][0]["mean_difference"] is None
    assert not (out / "study_paired_differences.png").exists()


def test_main_reports_an_empty_log_without_inventing_participants(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    csv_path = tmp_path / "export.csv"
    _events([]).to_csv(csv_path, index=False)
    assert analyze_study.main(["--csv", str(csv_path), "--out", str(tmp_path / "out")]) == 0
    assert "no study rows found" in capsys.readouterr().out


def test_init_qual_creates_an_empty_workspace_and_exits(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    workspace = tmp_path / "qual"
    assert analyze_study.main(["--init-qual", str(workspace)]) == 0
    payload = json.loads((workspace / thematic.CODEBOOK_FILE).read_text(encoding="utf-8"))
    assert payload["codes"] == []
    assert "never proposes a theme" in capsys.readouterr().out


def test_missing_csv_is_an_error_not_an_empty_result(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert analyze_study.main(["--csv", str(tmp_path / "nope.csv")]) == 2
    assert "not found" in capsys.readouterr().out
