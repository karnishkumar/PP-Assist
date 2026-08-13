"""Analyse the usability study: descriptives, paired statistics, thematic coding, synthesis.

Run from the repository root::

    python scripts/analyze_study.py                       # read the configured database
    python scripts/analyze_study.py --csv export.csv      # read a saved export
    python scripts/analyze_study.py --out figures/        # choose the output directory
    python scripts/analyze_study.py --init-qual data/study_qualitative
    python scripts/analyze_study.py --qual data/study_qualitative

What it reports, and what it does *not*
---------------------------------------
This is instrumentation, not a finding. Four passes over whatever rows exist:

1. **Descriptive** -- completion rate, mean edits, mean time on task, suggestion
   acceptance and the risk score participants saw before sending, split by arm.
2. **Quantitative** (:mod:`scripts.study_stats`) -- the paired, within-subject
   comparison of the two arms, with the normality check that selected each test
   reported alongside it, effect sizes and bootstrap intervals rather than bare
   p-values, a Holm-Bonferroni adjustment across the four measures, and an
   explicit statement of what a sample this size could and could not detect.
3. **Qualitative** (:mod:`scripts.thematic`) -- theme frequencies and Cohen's
   kappa computed *only* from a codebook and coding sheet a researcher wrote.
   Nothing here proposes a theme or fabricates a transcript.
4. **Synthesis** -- ``study_results.json``, merging all three with the figure
   paths, for the dissertation to draw on.

**No usability study has been run.** Any numbers this prints on a developer
machine come from mock or walkthrough data and are not evidence about anything.
That an interface *could* support a study, and that the harness to analyse one
exists, is what the instrumentation delivers; the study itself is future work
(``docs/limitations.md`` §12). Report the numbers only against a described
participant sample, never as though the sample were real when it was not.

Two identifiers, two roles
--------------------------
A *consent* row enrols a participant and is the denominator for a completion
rate -- somebody who consents and does nothing still counts. A *task* row
carries the behavioural measurements. Completion rate is therefore the fraction
of enrolled participants who completed at least one task, which needs both kinds
of row, which is why both are recorded.

Why the arms are compared pairwise
----------------------------------
The condition is set by the privacy toggle, so one participant can produce tasks
in both arms; the design is within-subjects and each participant is their own
control. Comparing arm *means* across participants would throw that away and
absorb between-person variance -- which, at 15-25 people, is most of the variance
there is. Participants who only ever used one arm cannot be paired; they are
excluded from the comparison and counted in the output rather than dropped
quietly, because unbalanced dropout is itself a result.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import textwrap
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

# Run either as `python scripts/analyze_study.py` or `python -m scripts.analyze_study`.
# The first puts scripts/ on the path but not the repository root, which is where
# the sibling modules and `eval.stats` (the one bootstrap the project shares) live.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import matplotlib  # noqa: E402  (must follow the path bootstrap)

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402  (must follow the backend selection)

from ppassist.config import get_settings  # noqa: E402
from ppassist.logging_store import StudyStore  # noqa: E402
from scripts import thematic  # noqa: E402
from scripts.study_stats import (  # noqa: E402
    DEFAULT_ALPHA,
    MEASURES,
    Measure,
    PairedComparison,
    PairedSample,
    PowerNote,
    compare_measures,
    power_note,
)

if TYPE_CHECKING:  # pragma: no cover - import cost is why it is deferred
    import pandas as pd

__all__ = [
    "ConditionStats",
    "Summary",
    "build_results",
    "load_events",
    "main",
    "paired_samples",
    "summarise",
    "write_plots",
]

#: Conditions reported, in a fixed order so a table and a chart agree.
CONDITIONS: tuple[str, ...] = ("protected", "baseline")

#: Colours for the two arms, chosen to read as "safe" and "control" without
#: relying on the risk palette (which means something else).
CONDITION_COLOURS: dict[str, str] = {"protected": "#1a7f4b", "baseline": "#b31d28"}

#: Default home for the qualitative workspace. Git-ignored: real transcripts are
#: identifiable human-subjects data and must not enter the repository.
DEFAULT_QUAL_DIR = Path("data/study_qualitative")

#: Printed above every report, and copied into the synthesis file, so a number
#: cannot travel without it. The same redundancy argument as the mock backend's
#: five markers (``CHANGELOG.md`` §13): a banner at the top of a session does not
#: follow a table into a document.
INSTRUMENT_WARNING = (
    "Instrumentation only -- no usability study has been run. Numbers below "
    "describe whatever rows are present (on a developer machine: mock or "
    "walkthrough data) and are evidence about nothing."
)


@dataclass(frozen=True)
class ConditionStats:
    """Aggregates for one condition, or for everything when ``condition`` is ``all``.

    Attributes
    ----------
    condition
        ``protected``, ``baseline`` or ``all``.
    tasks
        Number of task events.
    participants
        Distinct participants with a task event.
    completion_rate
        Fraction of *enrolled* participants who completed at least one task.
        ``float('nan')`` when nobody enrolled, which is reported as ``n/a``
        rather than silently shown as zero.
    mean_edits
        Mean revisions per task.
    mean_time_ms
        Mean time on task, in milliseconds.
    mean_risk_before_send
        Mean risk score at the moment of sending.
    acceptance_rate
        Suggestions accepted over suggestions offered, pooled across tasks.
        ``nan`` when nothing was offered.
    """

    condition: str
    tasks: int
    participants: int
    completion_rate: float
    mean_edits: float
    mean_time_ms: float
    mean_risk_before_send: float
    acceptance_rate: float


@dataclass
class Summary:
    """The whole analysis: enrolment counts, an overall row, and one row per arm.

    Attributes
    ----------
    enrolled
        Distinct participants with a consent event.
    completed
        Distinct participants who completed at least one task.
    overall
        Aggregates across both arms.
    by_condition
        One :class:`ConditionStats` per arm in :data:`CONDITIONS`, present even
        when an arm has no tasks so a table has a stable shape.
    """

    enrolled: int
    completed: int
    overall: ConditionStats
    by_condition: list[ConditionStats] = field(default_factory=list)


def load_events(csv: Path | None, db: Path) -> pd.DataFrame:
    """Load study rows from a saved export, or from the database directly.

    Parameters
    ----------
    csv
        A CSV written by ``GET /export/study.csv`` or
        :meth:`~ppassist.logging_store.study.StudyStore.export_csv`. When given,
        it is read in preference to the database.
    db
        The SQLite file to read when ``csv`` is ``None``.

    Returns
    -------
    pandas.DataFrame
        One row per study event, with the numeric columns coerced to numbers so
        an aggregate does not silently drop a value that arrived as a string
        from a CSV. Always carries the full column set, even when empty.
    """
    import pandas as pd

    if csv is not None:
        frame = pd.read_csv(csv, dtype={"participant_id": str, "session_id": str})
    else:
        frame = StudyStore(db).to_dataframe()

    for column in ("completed", "edit_count", "suggestions_offered", "suggestions_accepted",
                   "risk_before_send", "time_on_task_ms"):
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    for column in ("event_type", "condition"):
        if column in frame.columns:
            frame[column] = frame[column].astype("string")
    return frame


def _stats_for(frame: pd.DataFrame, condition: str, enrolled: int) -> ConditionStats:
    """Aggregate the task rows of one condition (or all of them)."""
    import pandas as pd

    tasks = frame[frame["event_type"] == "task"]
    if condition != "all":
        tasks = tasks[tasks["condition"] == condition]

    offered = float(pd.to_numeric(tasks["suggestions_offered"], errors="coerce").sum())
    accepted = float(pd.to_numeric(tasks["suggestions_accepted"], errors="coerce").sum())
    completed_mask = pd.to_numeric(tasks["completed"], errors="coerce") == 1
    completed_here = tasks.loc[completed_mask, "participant_id"].nunique()

    return ConditionStats(
        condition=condition,
        tasks=int(len(tasks)),
        participants=int(tasks["participant_id"].nunique()),
        completion_rate=(completed_here / enrolled) if enrolled else float("nan"),
        mean_edits=_mean(tasks["edit_count"]),
        mean_time_ms=_mean(tasks["time_on_task_ms"]),
        mean_risk_before_send=_mean(tasks["risk_before_send"]),
        acceptance_rate=(accepted / offered) if offered else float("nan"),
    )


def _mean(series: pd.Series) -> float:
    """Mean of a column as a plain float, ``nan`` on an empty or all-null column."""
    import pandas as pd

    value = pd.to_numeric(series, errors="coerce").mean()
    return float(value) if value == value else float("nan")  # nan != nan


def summarise(frame: pd.DataFrame) -> Summary:
    """Compute the enrolment counts and the per-condition aggregates.

    Parameters
    ----------
    frame
        Study rows from :func:`load_events`.

    Returns
    -------
    Summary
        Enrolment counts plus an overall row and one row per condition.
    """
    consent = frame[frame["event_type"] == "consent"]
    tasks = frame[frame["event_type"] == "task"]

    # Enrolment is the consent rows; fall back to task participants only when a
    # log somehow has tasks but no consent rows, so a partial import still
    # yields a usable denominator rather than a divide-by-zero.
    enrolled_ids = set(consent["participant_id"].dropna())
    if not enrolled_ids:
        enrolled_ids = set(tasks["participant_id"].dropna())
    enrolled = len(enrolled_ids)

    import pandas as pd

    completed_mask = pd.to_numeric(tasks["completed"], errors="coerce") == 1
    completed = int(tasks.loc[completed_mask, "participant_id"].nunique())

    return Summary(
        enrolled=enrolled,
        completed=completed,
        overall=_stats_for(frame, "all", enrolled),
        by_condition=[_stats_for(frame, condition, enrolled) for condition in CONDITIONS],
    )


def _participant_means(frame: pd.DataFrame, column: str) -> dict[tuple[str, str], float]:
    """Mean of one column per ``(participant, condition)`` over the task rows.

    Aggregating a participant's several tasks to one value per arm is what makes
    the later comparison paired: the unit of analysis is a person, not a task, so
    somebody who did four protected tasks does not outvote somebody who did one.
    """
    import pandas as pd

    tasks = frame[frame["event_type"] == "task"]
    participants = [str(value) for value in tasks["participant_id"].tolist()]
    conditions = [str(value) for value in tasks["condition"].tolist()]
    values = pd.to_numeric(tasks[column], errors="coerce").tolist()

    buckets: dict[tuple[str, str], list[float]] = {}
    for participant, condition, value in zip(participants, conditions, values, strict=True):
        if condition not in CONDITIONS:
            continue
        number = float(value)
        if number != number:  # nan: the participant has no reading for this task
            continue
        buckets.setdefault((participant, condition), []).append(number)
    return {key: sum(items) / len(items) for key, items in buckets.items()}


def paired_samples(frame: pd.DataFrame) -> list[PairedSample]:
    """Build one paired sample per measure, aligned participant by participant.

    Parameters
    ----------
    frame
        Study rows from :func:`load_events`.

    Returns
    -------
    list[PairedSample]
        In :data:`~scripts.study_stats.MEASURES` order. A participant present in
        only one arm is excluded and counted; participants are sorted by id so
        the pairing is deterministic and a figure's point order is stable.
    """
    samples: list[PairedSample] = []
    for measure in MEASURES:
        means = _participant_means(frame, measure.column)
        everyone = sorted({participant for participant, _ in means})
        paired = [
            participant
            for participant in everyone
            if (participant, "protected") in means and (participant, "baseline") in means
        ]
        samples.append(
            PairedSample(
                measure=measure.key,
                protected=tuple(means[(person, "protected")] for person in paired),
                baseline=tuple(means[(person, "baseline")] for person in paired),
                participants=tuple(paired),
                excluded=len(everyone) - len(paired),
            )
        )
    return samples


def _fmt(value: float) -> str:
    """Render a possibly-``nan`` statistic for the text report."""
    return "n/a" if value != value else f"{value:.2f}"  # nan != nan


def _fmt_p(value: float) -> str:
    """Render a p-value, or ``n/a`` when the test did not run."""
    if value != value:  # nan
        return "n/a"
    return "<0.0001" if value < 0.0001 else f"{value:.4f}"


def _interval(bounds: tuple[float, float], places: int = 2) -> str:
    """Render a bootstrap interval, or ``n/a`` when it could not be computed."""
    low, high = bounds
    if low != low or high != high:  # nan
        return "n/a"
    return f"[{low:.{places}f}, {high:.{places}f}]"


def render(summary: Summary) -> str:
    """Format the descriptive summary as a plain-text block."""
    lines = [
        f"enrolled participants (consented): {summary.enrolled}",
        f"completed at least one task:       {summary.completed}",
        f"overall completion rate:           {_fmt(summary.overall.completion_rate)}",
        "",
        f"{'condition':<12}{'tasks':>7}{'edits':>9}{'time ms':>11}"
        f"{'risk':>8}{'accept':>9}",
    ]
    for stats in [summary.overall, *summary.by_condition]:
        lines.append(
            f"{stats.condition:<12}{stats.tasks:>7}{_fmt(stats.mean_edits):>9}"
            f"{_fmt(stats.mean_time_ms):>11}{_fmt(stats.mean_risk_before_send):>8}"
            f"{_fmt(stats.acceptance_rate):>9}"
        )
    return "\n".join(lines)


def _measure_by_key(key: str) -> Measure:
    """Look a measure up by key; every comparison came from one."""
    for measure in MEASURES:
        if measure.key == key:
            return measure
    raise KeyError(key)  # pragma: no cover - comparisons are built from MEASURES


def render_comparisons(comparisons: list[PairedComparison], note: PowerNote) -> str:
    """Format the paired comparisons, their normality checks and the power limits.

    Every column that would let a reader over-read a p-value is present beside
    it: the arm means, the difference with its interval, the effect size with
    its interval, the test that ran and why, and the Holm-adjusted p.
    """
    lines = [
        "Paired within-subject comparison (protected - baseline)",
        "-" * 72,
    ]
    if not comparisons or comparisons[0].n_pairs == 0:
        lines.append(
            "No participant produced tasks in both arms, so nothing could be paired. "
            "A within-subject comparison needs each person to meet both conditions."
        )
        if comparisons:
            lines.append(f"participants seen in exactly one arm: {comparisons[0].n_excluded}")
        return "\n".join(lines)

    for comparison in comparisons:
        measure = _measure_by_key(comparison.measure)
        lines.extend(
            [
                "",
                f"{measure.label} ({measure.units})",
                f"  protected {_fmt(comparison.mean_protected)}   "
                f"baseline {_fmt(comparison.mean_baseline)}   "
                f"difference {_fmt(comparison.mean_difference)} "
                f"{_interval(comparison.difference_ci)}",
                f"  median difference {_fmt(comparison.median_difference)}   "
                f"n = {comparison.n_pairs} pairs (excluded {comparison.n_excluded})",
                _wrap(f"  normality: {comparison.normality.note}", indent="    "),
                f"  test: {comparison.test_name}   "
                f"statistic {_fmt(comparison.statistic)}   "
                f"p = {_fmt_p(comparison.p_value)}   "
                f"Holm-adjusted p = {_fmt_p(comparison.p_value_holm)}",
                f"  effect: {comparison.effect_name} = {_fmt(comparison.effect_size)} "
                f"{_interval(comparison.effect_ci)}",
            ]
        )
        if measure.note:
            lines.append(_wrap(f"  note: {measure.note}", indent="    "))

    lines.extend(["", "Power and detection limits", "-" * 72, _wrap(note.text)])
    return "\n".join(lines)


def render_qualitative(summary: thematic.QualitativeSummary) -> str:
    """Format the thematic-coding pass."""
    lines = [
        f"Qualitative analysis ({summary.workspace})",
        "-" * 72,
        f"transcripts {summary.transcripts}   units {summary.units}   "
        f"codes {summary.codes}   coders {len(summary.coders)}",
    ]
    if summary.frequencies:
        lines.extend(["", f"theme frequencies (coder {summary.primary_coder})"])
        for frequency in summary.frequencies:
            lines.append(
                f"  {frequency.label:<32}{frequency.units:>6} units"
                f"{frequency.participants:>6} participants"
            )
    if summary.kappas:
        lines.extend(
            [
                "",
                f"inter-rater reliability, {summary.coders[0]} vs {summary.coders[1]}, "
                f"over {summary.reliability_units} shared units",
            ]
        )
        for result in summary.kappas:
            lines.append(
                f"  {result.label:<32}kappa {result.kappa:>6.3f}   "
                f"observed {result.observed_agreement:.3f}   "
                f"expected {result.expected_agreement:.3f}"
            )
        lines.append(f"  {'mean kappa':<32}{summary.mean_kappa:>12.3f}")
    for note in summary.notes:
        lines.append(f"  note: {_wrap(note, indent='        ')}")
    return "\n".join(lines)


def _wrap(text: str, *, width: int = 72, indent: str = "") -> str:
    """Wrap a generated paragraph for the terminal report."""
    return textwrap.fill(text, width=width, subsequent_indent=indent)


def write_plots(summary: Summary, out_dir: Path) -> list[Path]:
    """Draw the two descriptive figures and return the paths written.

    The two chosen are the ones a privacy usability study leads with: the risk
    participants accepted before sending, by condition, and how long the task
    took, by condition. Both are bar charts over the two arms.

    Parameters
    ----------
    summary
        The computed aggregates.
    out_dir
        Directory to write ``study_risk_by_condition.png`` and
        ``study_time_by_condition.png`` into. Created if absent.

    Returns
    -------
    list[pathlib.Path]
        The figure paths written.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    colours = [CONDITION_COLOURS[condition] for condition in CONDITIONS]

    written: list[Path] = []
    written.append(
        _bar_chart(
            [stats.mean_risk_before_send for stats in summary.by_condition],
            colours,
            title="Risk score before send, by condition",
            ylabel="mean risk (0-100)",
            path=out_dir / "study_risk_by_condition.png",
        )
    )
    written.append(
        _bar_chart(
            [stats.mean_time_ms / 1000.0 for stats in summary.by_condition],
            colours,
            title="Time on task, by condition",
            ylabel="mean time (seconds)",
            path=out_dir / "study_time_by_condition.png",
        )
    )
    return written


def _bar_chart(
    values: list[float],
    colours: list[str],
    *,
    title: str,
    ylabel: str,
    path: Path,
) -> Path:
    """Draw one labelled bar chart over :data:`CONDITIONS` and save it."""
    figure, axes = plt.subplots(figsize=(5.0, 3.5))
    # A nan bar (a condition with no data) is drawn as zero height but labelled
    # "n/a" so it cannot be misread as a measured zero.
    heights = [0.0 if value != value else value for value in values]
    bars = axes.bar(list(CONDITIONS), heights, color=colours)
    for bar, value in zip(bars, values, strict=True):
        label = "n/a" if value != value else f"{value:.1f}"
        axes.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            label,
            ha="center",
            va="bottom",
            fontsize=9,
        )
    axes.set_title(title)
    axes.set_ylabel(ylabel)
    axes.spines["top"].set_visible(False)
    axes.spines["right"].set_visible(False)
    figure.tight_layout()
    figure.savefig(path, format="png", dpi=120)
    plt.close(figure)
    return path


def write_paired_plot(
    samples: list[PairedSample], comparisons: list[PairedComparison], out_dir: Path
) -> Path | None:
    """Draw the per-participant differences, one panel per measure.

    The figure a within-subject design calls for: every participant is a point at
    their own ``protected - baseline``, so a reader sees the spread and the
    direction of individual changes rather than two bars whose difference could
    come from one outlier. The mean and its bootstrap interval are drawn over the
    points, and the zero line is what the interval is read against.

    Returns
    -------
    pathlib.Path or None
        The figure path, or ``None`` when nothing could be paired.
    """
    if not comparisons or comparisons[0].n_pairs == 0:
        return None

    out_dir.mkdir(parents=True, exist_ok=True)
    figure, axes_row = plt.subplots(1, len(MEASURES), figsize=(3.0 * len(MEASURES), 3.6))
    panels = list(axes_row)

    for axes, sample, comparison in zip(panels, samples, comparisons, strict=True):
        measure = _measure_by_key(comparison.measure)
        differences = list(sample.differences)
        positions = list(range(1, len(differences) + 1))

        axes.axhline(0.0, color="#888888", linewidth=1.0, linestyle="--", zorder=1)
        low, high = comparison.difference_ci
        if low == low and high == high:  # not nan
            axes.axhspan(low, high, color="#1a7f4b", alpha=0.15, zorder=1)
        axes.axhline(comparison.mean_difference, color="#1a7f4b", linewidth=1.6, zorder=2)
        axes.scatter(positions, differences, s=26, color="#24292f", zorder=3)

        axes.set_title(measure.label, fontsize=9)
        axes.set_xlabel("participant", fontsize=8)
        axes.set_ylabel(measure.units, fontsize=8)
        axes.set_xticks([])
        axes.tick_params(labelsize=8)
        axes.spines["top"].set_visible(False)
        axes.spines["right"].set_visible(False)

    figure.suptitle(
        "Per-participant difference (protected - baseline), mean and 95% bootstrap CI",
        fontsize=10,
    )
    figure.tight_layout()
    path = out_dir / "study_paired_differences.png"
    figure.savefig(path, format="png", dpi=120)
    plt.close(figure)
    return path


def write_theme_plot(summary: thematic.QualitativeSummary, out_dir: Path) -> Path | None:
    """Draw theme frequencies, or nothing when no code was ever applied.

    Returns ``None`` rather than an empty chart: a bar chart of zeros would look
    like a measured absence of themes instead of an analysis nobody has done yet.
    """
    applied = [frequency for frequency in summary.frequencies if frequency.units > 0]
    if not applied:
        return None

    out_dir.mkdir(parents=True, exist_ok=True)
    ordered = sorted(applied, key=lambda item: (item.units, item.code_id))
    figure, axes = plt.subplots(figsize=(6.5, 0.45 * len(ordered) + 1.8))
    labels = [item.label for item in ordered]
    axes.barh(labels, [item.units for item in ordered], color="#0b6bcb")
    for index, item in enumerate(ordered):
        axes.text(
            item.units,
            index,
            f"  {item.units} units, {item.participants} participants",
            va="center",
            fontsize=8,
        )
    # Leave room to the right for the count labels, which sit outside their bars
    # so a short bar's label is not written over the bar itself.
    axes.set_xlim(0, max(item.units for item in ordered) * 1.75)
    axes.set_xlabel("units coded")
    axes.set_title(f"Theme frequency (coder {summary.primary_coder})")
    axes.spines["top"].set_visible(False)
    axes.spines["right"].set_visible(False)
    figure.tight_layout()
    path = out_dir / "study_theme_frequency.png"
    figure.savefig(path, format="png", dpi=120)
    plt.close(figure)
    return path


def _git_description() -> str:
    """Return the short commit, suffixed ``+dirty`` for an uncommitted tree.

    A local copy of :func:`eval.run_all._git_description` rather than an import:
    that module pulls in the whole evaluation harness -- Presidio, spaCy, the
    corpus -- and this script has nothing to do with any of it. Ten lines of
    ``subprocess`` is the cheaper duplication.
    """

    def git(*args: str) -> str | None:
        try:
            completed = subprocess.run(
                ["git", *args], capture_output=True, text=True, check=False, timeout=5
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return completed.stdout.strip() if completed.returncode == 0 else None

    commit = git("rev-parse", "--short", "HEAD")
    if commit is None:
        return "unknown"
    status = git("status", "--porcelain")
    return f"{commit}+dirty" if status else commit


def _comparison_payload(comparison: PairedComparison) -> dict[str, Any]:
    """Serialise one comparison, turning ``nan`` into ``null``."""
    measure = _measure_by_key(comparison.measure)
    return {
        "measure": comparison.measure,
        "label": measure.label,
        "units": measure.units,
        "note": measure.note,
        "n_pairs": comparison.n_pairs,
        "n_excluded": comparison.n_excluded,
        "mean_protected": _json_number(comparison.mean_protected),
        "mean_baseline": _json_number(comparison.mean_baseline),
        "mean_difference": _json_number(comparison.mean_difference),
        "median_difference": _json_number(comparison.median_difference),
        "difference_ci": [
            _json_number(comparison.difference_ci[0]),
            _json_number(comparison.difference_ci[1]),
        ],
        "normality": {
            "ran": comparison.normality.ran,
            "statistic": _json_number(comparison.normality.statistic),
            "p_value": _json_number(comparison.normality.p_value),
            "normal": comparison.normality.normal,
            "alpha": comparison.normality.alpha,
            "note": comparison.normality.note,
        },
        "test": comparison.test_name,
        "statistic": _json_number(comparison.statistic),
        "p_value": _json_number(comparison.p_value),
        "p_value_holm": _json_number(comparison.p_value_holm),
        "effect_name": comparison.effect_name,
        "effect_size": _json_number(comparison.effect_size),
        "effect_ci": [
            _json_number(comparison.effect_ci[0]),
            _json_number(comparison.effect_ci[1]),
        ],
        "smallest_possible_p": _json_number(comparison.smallest_possible_p),
    }


def _json_number(value: float) -> float | None:
    """Render ``nan``/``inf`` as ``null``, so the file is valid JSON everywhere.

    ``json.dumps`` emits a bare ``NaN`` token by default, which Python reads back
    but which is not JSON: a browser's ``JSON.parse``, ``jq`` and most other
    readers reject the file outright. An arm with no data is a normal state here
    -- it is exactly what a partly-run study looks like -- so the file has to
    survive it.
    """
    return value if math.isfinite(value) else None


def _condition_payload(stats: ConditionStats) -> dict[str, Any]:
    """Serialise one condition's aggregates with non-finite values as ``null``."""
    payload: dict[str, Any] = {}
    for key, value in vars(stats).items():
        payload[key] = _json_number(value) if isinstance(value, float) else value
    return payload


def build_results(
    summary: Summary,
    comparisons: list[PairedComparison],
    note: PowerNote,
    qualitative: thematic.QualitativeSummary | None,
    figures: list[Path],
) -> dict[str, Any]:
    """Merge every pass into the synthesis payload written as ``study_results.json``.

    One file the write-up can draw on, carrying its own provenance and its own
    caveats, so a table copied out of it arrives with the sentence that qualifies
    it. The caveats are generated from what actually ran -- the power note comes
    from the observed pair count, the reliability line from whether two coders
    were present -- rather than being a fixed block of prose.

    Parameters
    ----------
    summary
        The descriptive aggregates.
    comparisons
        The paired comparisons, Holm-adjusted.
    note
        The power limits for the paired sample.
    qualitative
        The thematic pass, or ``None`` when no workspace was read.
    figures
        Figure paths written this run.

    Returns
    -------
    dict
        JSON-serialisable, with every non-finite statistic as ``null``.
    """
    settings = get_settings()
    caveats = [
        INSTRUMENT_WARNING,
        note.text,
        (
            "risk before send is the meter's own estimate, not measured leakage: "
            "the study log cannot hold the participant's query, so per-participant "
            "disclosure is not measurable from it."
        ),
        (
            "telemetry definitions (a revision, an accepted suggestion, time on task) "
            "are study-design choices, not measured constants; see CHANGELOG.md section 15."
        ),
    ]
    if qualitative is not None and not qualitative.kappas:
        caveats.append(
            "no inter-rater reliability was computed, so the coding rests on one "
            "coder's judgement."
        )

    payload: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "commit": _git_description(),
        "seed": settings.seed,
        "study_raw_queries": settings.study_raw_queries.value,
        "caveats": caveats,
        "descriptive": {
            "enrolled": summary.enrolled,
            "completed": summary.completed,
            "conditions": [
                _condition_payload(stats) for stats in [summary.overall, *summary.by_condition]
            ],
        },
        "quantitative": {
            "design": "within-subject, paired by participant",
            "alpha": note.alpha,
            "target_power": note.power,
            "n_pairs": note.n_pairs,
            "minimum_detectable_dz": _json_number(note.minimum_detectable_dz),
            "smallest_possible_p": _json_number(note.smallest_possible_p),
            "significance_reachable": note.significance_reachable,
            "comparisons": [_comparison_payload(item) for item in comparisons],
        },
        "qualitative": None,
        "figures": [path.as_posix() for path in figures],
    }

    if qualitative is not None:
        payload["qualitative"] = {
            "workspace": qualitative.workspace.as_posix(),
            "transcripts": qualitative.transcripts,
            "units": qualitative.units,
            "codes": qualitative.codes,
            "codes_without_definition": qualitative.codes_without_definition,
            "coders": list(qualitative.coders),
            "primary_coder": qualitative.primary_coder,
            "reliability_units": qualitative.reliability_units,
            "mean_kappa": _json_number(qualitative.mean_kappa),
            "themes": [
                {
                    "code_id": frequency.code_id,
                    "label": frequency.label,
                    "units": frequency.units,
                    "participants": frequency.participants,
                }
                for frequency in qualitative.frequencies
            ],
            "kappas": [
                {
                    "code_id": result.code_id,
                    "label": result.label,
                    "kappa": _json_number(result.kappa),
                    "observed_agreement": result.observed_agreement,
                    "expected_agreement": result.expected_agreement,
                    "units": result.units,
                    "applied_a": result.applied_a,
                    "applied_b": result.applied_b,
                }
                for result in qualitative.kappas
            ],
            "notes": list(qualitative.notes),
        }
    return payload


def _build_parser() -> argparse.ArgumentParser:
    """Assemble the command-line interface."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument(
        "--csv", type=Path, default=None, help="read a saved export instead of the database"
    )
    parser.add_argument(
        "--db", type=Path, default=None, help="database file (default: configured DB_PATH)"
    )
    parser.add_argument("--out", type=Path, default=Path("data/study_analysis"))
    parser.add_argument(
        "--qual",
        type=Path,
        default=DEFAULT_QUAL_DIR,
        help="qualitative workspace to analyse (skipped when it does not exist)",
    )
    parser.add_argument(
        "--init-qual",
        type=Path,
        default=None,
        metavar="DIR",
        help="create an EMPTY qualitative workspace (no codes, no themes) and exit",
    )
    parser.add_argument(
        "--primary-coder",
        default=None,
        help="whose codings the theme frequencies are counted from",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=DEFAULT_ALPHA,
        help=f"significance level for the normality check and the paired test "
        f"(default {DEFAULT_ALPHA})",
    )
    return parser


def _init_qual(workspace: Path) -> int:
    """Create an empty qualitative workspace and describe what was written."""
    units = thematic.load_transcripts(workspace / thematic.TRANSCRIPTS_DIR)
    written = thematic.init_workspace(workspace, units)
    print(f"qualitative workspace: {workspace.as_posix()}")
    if written:
        print("wrote:")
        for path in written:
            print(f"  {path.as_posix()}")
    else:
        print("nothing written -- every file already exists (none are overwritten).")
    print(
        f"\nThe codebook is empty and the coding sheet assigns no codes"
        f"{f' to its {len(units)} pre-filled units' if units else ''}. "
        "This helper never proposes a theme; see the workspace README for the workflow."
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the analysis and write the report, the figures and the synthesis file.

    Returns
    -------
    int
        ``0`` on success, ``2`` if a named CSV is missing.
    """
    args = _build_parser().parse_args(argv)

    if args.init_qual is not None:
        return _init_qual(args.init_qual)

    if args.csv is not None and not args.csv.exists():
        print(f"error: {args.csv} not found")
        return 2

    db = args.db if args.db is not None else get_settings().db_path
    print("PP-Assist usability-study analysis")
    print(_wrap(INSTRUMENT_WARNING))

    qualitative = (
        thematic.analyse(args.qual, primary_coder=args.primary_coder)
        if args.qual is not None and args.qual.is_dir()
        else None
    )

    frame = load_events(args.csv, db)
    if len(frame) == 0:
        print(f"\nno study rows found in {args.csv or db}. Nothing to summarise yet.")
        if qualitative is not None:
            print()
            print(render_qualitative(qualitative))
        return 0

    summary = summarise(frame)
    print()
    print(render(summary))

    samples = paired_samples(frame)
    comparisons = compare_measures(samples, seed=get_settings().seed, alpha=args.alpha)
    note = power_note(comparisons[0].n_pairs if comparisons else 0, alpha=args.alpha)
    print()
    print(render_comparisons(comparisons, note))

    if qualitative is not None:
        print()
        print(render_qualitative(qualitative))

    written = write_plots(summary, args.out)
    paired_figure = write_paired_plot(samples, comparisons, args.out)
    if paired_figure is not None:
        written.append(paired_figure)
    if qualitative is not None:
        theme_figure = write_theme_plot(qualitative, args.out)
        if theme_figure is not None:
            written.append(theme_figure)

    args.out.mkdir(parents=True, exist_ok=True)
    summary_path = args.out / "study_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "enrolled": summary.enrolled,
                "completed": summary.completed,
                "conditions": [
                    _condition_payload(stats)
                    for stats in [summary.overall, *summary.by_condition]
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    results_path = args.out / "study_results.json"
    results_path.write_text(
        json.dumps(build_results(summary, comparisons, note, qualitative, written), indent=2),
        encoding="utf-8",
    )

    print("\nwrote:")
    for path in [summary_path, results_path, *written]:
        print(f"  {path.as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
