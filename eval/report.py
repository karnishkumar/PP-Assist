"""Where results are written, and the shape every evaluation hands back.

Two jobs. First, one place that owns ``eval/results/`` so no module invents its
own path or float format. Second, :class:`EvalOutput`, the small structure each
evaluation returns to :mod:`eval.run_all` -- which is what lets the summary table
be assembled from the runs themselves rather than re-derived from their CSVs.

Figures are written deterministically
-------------------------------------
Matplotlib stamps a PNG with the library version and, on some writers, a
creation time. Both make two byte-identical runs produce two different files,
which would leave anyone checking reproducibility unable to distinguish "the
numbers changed" from "the clock moved". :func:`save_figure` suppresses them,
so a regenerated figure is byte-identical when the numbers behind it are.

The backend is forced to ``Agg`` at import. The harness must run headless, in a
test and over SSH, and a module that opened a window on someone's machine would
fail in exactly the environment a reproducibility check happens in.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402  (must follow the backend selection)
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

__all__ = [
    "RESULTS_DIR",
    "RISK_COLOURS",
    "EvalOutput",
    "fmt",
    "merge_rows",
    "new_figure",
    "print_output",
    "save_figure",
    "write_csv",
]

RESULTS_DIR = Path("eval/results")
"""Every CSV and figure the harness produces lands here."""

RISK_COLOURS: dict[str, str] = {
    "low": "#2e7d32",
    "medium": "#f9a825",
    "high": "#ef6c00",
    "critical": "#c62828",
}
"""Band colours, ordered low to critical.

Chosen to stay distinguishable in greyscale as well as in colour: the lightness
increases then falls across the four, so a printed thesis does not lose the
ordering. Colour is never the only signal in a figure here -- every band is also
labelled in words.
"""

def fmt(value: object, places: int = 3) -> str:
    """Render one value for a CSV cell or a summary table.

    Floats are formatted to a fixed number of decimal places rather than left to
    ``repr``, because ``0.8029999999999999`` and ``0.803`` are the same number
    but not the same file, and a results directory that changes without the
    results changing is one nobody will trust.

    Parameters
    ----------
    value
        The value to render.
    places
        Decimal places for floats. Counts are integers and are unaffected.

    Returns
    -------
    str
        The rendered cell.

    Examples
    --------
    >>> fmt(0.8029999999999999), fmt(12), fmt(None)
    ('0.803', '12', '')
    """
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.{places}f}"
    return str(value)


def write_csv(
    name: str,
    rows: Sequence[Mapping[str, object]],
    *,
    places: int = 3,
    directory: Path | None = None,
) -> Path:
    """Write rows to ``eval/results/<name>`` and return the path.

    Columns are taken from the first row, so a caller controls order by building
    its dictionaries in the order it wants to read them. Every row must carry the
    same keys; a mismatch raises rather than silently writing a ragged file.

    Parameters
    ----------
    name
        File name, including the ``.csv`` suffix.
    rows
        The rows. An empty sequence writes a file with no header, which is
        honest about there being nothing to report.
    places
        Decimal places passed to :func:`fmt`.
    directory
        Override the output directory. Used by tests so a run never writes into
        the checked-out results.

    Returns
    -------
    Path
        The file written.
    """
    target = (directory or RESULTS_DIR) / name
    target.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        target.write_text("", encoding="utf-8")
        return target

    columns = list(rows[0].keys())
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for row in rows:
            if set(row) != set(columns):
                msg = f"{name}: row keys {sorted(row)} do not match header {sorted(columns)}"
                raise ValueError(msg)
            writer.writerow([fmt(row[column], places) for column in columns])
    return target


def new_figure(width: float = 8.0, height: float = 4.5) -> tuple[Figure, Axes]:
    """Create a figure with the harness's shared styling.

    Parameters
    ----------
    width, height
        Size in inches.

    Returns
    -------
    tuple[Figure, Axes]
        The figure and its single axes.
    """
    figure, axes = plt.subplots(figsize=(width, height), dpi=150)
    axes.spines["top"].set_visible(False)
    axes.spines["right"].set_visible(False)
    axes.grid(axis="y", alpha=0.25, linewidth=0.6)
    axes.set_axisbelow(True)
    return figure, axes


def save_figure(figure: Figure, name: str, *, directory: Path | None = None) -> Path:
    """Write a figure to ``eval/results/<name>`` and close it.

    Parameters
    ----------
    figure
        The figure to write.
    name
        File name, including the ``.png`` suffix.
    directory
        Override the output directory.

    Returns
    -------
    Path
        The file written.

    Notes
    -----
    ``metadata`` suppresses the library version and creation time matplotlib
    would otherwise embed, so a regenerated figure is byte-identical when its
    numbers are. The figure is closed here rather than by the caller because a
    harness that ran four evaluations in one process would otherwise accumulate
    open figures and warn about it.
    """
    target = (directory or RESULTS_DIR) / name
    target.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(target, format="png", metadata={"Software": None})
    plt.close(figure)
    return target


@dataclass(frozen=True)
class EvalOutput:
    """What one evaluation hands back to :mod:`eval.run_all`.

    Attributes
    ----------
    name
        Human-readable title, used as the summary section heading.
    headline
        ``(metric, value)`` pairs rendered as the section's table. Already
        formatted: an evaluation decides how many decimal places its own numbers
        deserve, since a count and a correlation do not want the same precision.
    notes
        Sentences printed under the table. This is where a caveat that travels
        with a number goes -- a summary table gets copied out of context, and a
        limitation recorded only in a separate document does not follow it.
    artifacts
        Files written, listed so the summary can point at them.
    """

    name: str
    headline: tuple[tuple[str, str], ...]
    notes: tuple[str, ...] = ()
    artifacts: tuple[Path, ...] = field(default_factory=tuple)

    def as_markdown(self) -> str:
        """Render this section of ``summary.md``.

        Returns
        -------
        str
            A markdown heading, a two-column table, the notes and the artifact
            list.
        """
        lines = [f"## {self.name}", "", "| Metric | Value |", "| --- | ---: |"]
        lines += [f"| {metric} | {value} |" for metric, value in self.headline]
        if self.notes:
            lines += [""] + [f"- {note}" for note in self.notes]
        if self.artifacts:
            listed = ", ".join(f"`{path.as_posix()}`" for path in self.artifacts)
            lines += ["", f"Files: {listed}"]
        return "\n".join(lines)


def print_output(output: EvalOutput) -> None:
    """Print an :class:`EvalOutput` to the terminal.

    Used when an evaluation is run on its own, so a standalone run reports the
    same numbers the summary would carry rather than a second, hand-written set.

    Parameters
    ----------
    output
        The evaluation's result.
    """
    print(f"\n{output.name}")
    width = max((len(metric) for metric, _ in output.headline), default=0)
    for metric, value in output.headline:
        print(f"  {metric:<{width}}  {value}")
    for note in output.notes:
        print(f"  note: {note}")
    for path in output.artifacts:
        print(f"  wrote {path.as_posix()}")


def merge_rows(*groups: Iterable[Mapping[str, object]]) -> list[Mapping[str, object]]:
    """Concatenate row groups for a single CSV.

    Returns
    -------
    list[Mapping[str, object]]
        The rows, in the order given. Every group must share a column set;
        :func:`write_csv` raises if they do not.
    """
    return [row for group in groups for row in group]
