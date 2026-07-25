"""Draw the dissertation's structural figures as deterministic PNG files.

Architecture diagrams, data-flow charts and the threat-surface map that
``docs/dissertation.md`` refers to. These are *drawings of the design*, not
measurements: nothing here reads a result file, computes a metric or touches
the corpus, so this module can never put a number on a page that the harness
did not produce. Every measured figure in the dissertation comes from
``eval/results/`` and is written by :mod:`eval.report`.

Layout is *measured*, never guessed. Two helpers do the work:

* :func:`_row` divides a container's inner width into equal cells, so a row of
  boxes cannot overflow the container it sits in or collide with its neighbour.
* :func:`_shrink` measures the rendered text against the box that holds it and
  reduces the font size until it fits.

Hand-chosen widths with a fixed font size were the earlier approach, and every
string longer than the guess ran outside its box. Measuring removes the class
of defect rather than the instances of it.

The output is byte-identical between runs for the same reason the harness's
figures are: a fixed backend, a fixed font, and stripped PNG metadata, so
regenerating the document does not produce a spurious diff.

Run it with::

    python -m scripts.make_dissertation_figures

which writes into ``docs/figures/``.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Final

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.text import Text  # noqa: E402

__all__ = ["main", "write_all"]

# --------------------------------------------------------------------------
# Palette. Chosen to stay legible in greyscale: the fills differ in lightness
# as well as hue, because a dissertation is often printed without colour.
# --------------------------------------------------------------------------

CORE: Final[str] = "#dbeafe"
"""Pure-Python core (`ppassist/`)."""
CORE_EDGE: Final[str] = "#2563eb"

API: Final[str] = "#dcfce7"
"""HTTP adapter (`backend/`)."""
API_EDGE: Final[str] = "#16a34a"

UI: Final[str] = "#fef3c7"
"""Browser interface (`frontend/`)."""
UI_EDGE: Final[str] = "#d97706"

EVAL: Final[str] = "#f3e8ff"
"""Evaluation harness (`eval/`)."""
EVAL_EDGE: Final[str] = "#9333ea"

DANGER: Final[str] = "#fee2e2"
"""Anything on the far side of the network boundary."""
DANGER_EDGE: Final[str] = "#dc2626"

NEUTRAL: Final[str] = "#f1f5f9"
NEUTRAL_EDGE: Final[str] = "#64748b"

INK: Final[str] = "#0f172a"

FIGURE_DPI: Final[int] = 200
"""Print-quality without producing files too large to embed in a Word document."""

PAD_IN: Final[float] = 0.055
"""Horizontal breathing room between a box's edge and its text, in inches."""

MIN_SIZE: Final[float] = 4.2
"""Font size below which text is too small to read on a printed page."""


# --------------------------------------------------------------------------
# Measurement primitives
# --------------------------------------------------------------------------


def _shrink(ax: Axes, artist: Text, avail_w: float, avail_h: float) -> None:
    """Reduce ``artist``'s font size until it fits ``avail_w`` x ``avail_h``.

    Sizes are in axes units, which — because :func:`_canvas` stretches the axes
    over the whole figure — are the figure's own fractions of width and height.
    The text is measured with the live renderer rather than estimated from a
    character count, so a long word, a wide glyph or a multi-line block is
    handled by the same rule.

    Parameters
    ----------
    ax:
        The axes the text belongs to.
    artist:
        The text to measure and, if necessary, shrink. Never enlarged: a caller
        asking for 7 pt means at most 7 pt.
    avail_w, avail_h:
        The space available, in axes units, with padding already subtracted.
    """
    if not artist.get_text().strip():
        return
    fig = ax.figure
    if not isinstance(fig, Figure):  # pragma: no cover - defensive
        return
    renderer = fig.canvas.get_renderer()  # type: ignore[attr-defined]
    fig_w, fig_h = fig.get_size_inches()
    limit_w = max(avail_w * fig_w, 0.05) * fig.dpi
    limit_h = max(avail_h * fig_h, 0.05) * fig.dpi
    for _ in range(12):
        extent = artist.get_window_extent(renderer)
        # get_fontsize() may hand back a named size ("small"); the resolved
        # point value is the one the layout arithmetic needs.
        size = artist.get_fontproperties().get_size_in_points()
        if size <= MIN_SIZE:
            return
        if extent.width <= limit_w and extent.height <= limit_h:
            return
        scale = min(limit_w / max(extent.width, 1e-6), limit_h / max(extent.height, 1e-6))
        artist.set_fontsize(max(MIN_SIZE, size * min(scale, 0.97)))


def _row(x0: float, x1: float, count: int, gap: float) -> list[tuple[float, float]]:
    """Divide ``[x0, x1]`` into ``count`` equal cells separated by ``gap``.

    Returns ``(left, width)`` pairs. Deriving each box from the container's own
    inner edges is what makes overflow impossible: the last cell ends at ``x1``
    by construction rather than by a width that happened to add up.
    """
    width = (x1 - x0 - gap * (count - 1)) / count
    return [(x0 + i * (width + gap), width) for i in range(count)]


def _box(
    ax: Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    *,
    fill: str = NEUTRAL,
    edge: str = NEUTRAL_EDGE,
    size: float = 9.0,
    weight: str = "normal",
    radius: float = 0.02,
    lw: float = 1.2,
    style: str = "-",
) -> None:
    """Draw one rounded labelled box, shrinking the label to fit inside it."""
    ax.add_patch(
        mpatches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad=0,rounding_size={radius}",
            facecolor=fill,
            edgecolor=edge,
            linewidth=lw,
            linestyle=style,
            zorder=2,
        )
    )
    artist = ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=size,
        color=INK,
        weight=weight,
        zorder=3,
        linespacing=1.4,
    )
    fig = ax.figure
    fig_w, fig_h = (fig.get_size_inches() if isinstance(fig, Figure) else (10.0, 8.0))
    _shrink(ax, artist, w - 2 * PAD_IN / fig_w, h - 2 * (PAD_IN * 0.55) / fig_h)


def _text(
    ax: Axes,
    x: float,
    y: float,
    text: str,
    *,
    size: float = 8.0,
    max_w: float = 0.94,
    colour: str = INK,
    weight: str = "normal",
    style: str = "normal",
    ha: str = "center",
    va: str = "center",
    rotation: float = 0.0,
    plate: bool = False,
    zorder: int = 5,
) -> None:
    """Draw free-standing text, shrinking it if it would exceed ``max_w``.

    ``plate`` puts an opaque white backing behind the text, used where a label
    deliberately sits on top of a rule or an arrow.
    """
    artist = ax.text(
        x,
        y,
        text,
        ha=ha,
        va=va,
        fontsize=size,
        color=colour,
        weight=weight,
        style=style,
        rotation=rotation,
        zorder=zorder,
        linespacing=1.4,
        bbox=({"facecolor": "white", "edgecolor": "none", "pad": 1.6} if plate else None),
    )
    if rotation == 0.0:
        _shrink(ax, artist, max_w, 1.0)


def _arrow(
    ax: Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    colour: str = NEUTRAL_EDGE,
    label: str = "",
    style: str = "-",
    lw: float = 1.4,
    label_size: float = 7.5,
    label_offset: tuple[float, float] = (0.0, 0.02),
    label_max_w: float = 0.32,
    connection: str = "arc3,rad=0.0",
) -> None:
    """Draw an arrow, optionally labelled at its midpoint."""
    ax.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops={
            "arrowstyle": "-|>",
            "color": colour,
            "linewidth": lw,
            "linestyle": style,
            "shrinkA": 2,
            "shrinkB": 2,
            "connectionstyle": connection,
        },
        zorder=4,
    )
    if label:
        _text(
            ax,
            (start[0] + end[0]) / 2 + label_offset[0],
            (start[1] + end[1]) / 2 + label_offset[1],
            label,
            size=label_size,
            max_w=label_max_w,
            colour=colour,
            plate=True,
        )


def _canvas(width: float, height: float) -> tuple[Figure, Axes]:
    """Return a blank figure with a 0-1 coordinate system and no chrome.

    The axes is stretched to fill the whole figure, so one unit of the drawing
    coordinate system is exactly ``width`` or ``height`` inches. Leaving the
    default subplot margins in place would shrink the vertical scale by about a
    fifth, which silently overflows every box sized by counting its own lines
    of text.
    """
    fig, ax = plt.subplots(figsize=(width, height))
    ax.set_position((0.0, 0.0, 1.0, 1.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    return fig, ax


def _save(fig: Figure, path: Path) -> None:
    """Write ``fig`` to ``path`` without the timestamp matplotlib would embed.

    The metadata is stripped for the same reason :mod:`eval.report` strips it:
    an identical drawing must produce an identical file, or regenerating the
    document shows a diff that means nothing.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        path,
        dpi=FIGURE_DPI,
        bbox_inches="tight",
        facecolor="white",
        metadata={"Software": None, "Creation Time": None},
    )
    plt.close(fig)


def _panel(
    ax: Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    *,
    fill: str,
    edge: str,
    size: float = 8.5,
) -> None:
    """Draw a dashed container with its caption on the inside of the top edge."""
    _box(ax, x, y, w, h, "", fill=fill, edge=edge, lw=1.0, style="--")
    _text(
        ax,
        x + 0.013,
        y + h - 0.017,
        title,
        size=size,
        max_w=w - 0.026,
        colour=edge,
        weight="bold",
        ha="left",
    )


# --------------------------------------------------------------------------
# Figure 1 -- layered system architecture
# --------------------------------------------------------------------------


def architecture(path: Path) -> None:
    """Draw the three-tier architecture and the one-way dependency rule."""
    fig, ax = _canvas(11.0, 8.4)

    _text(ax, 0.5, 0.978, "PP-Assist system architecture", size=13, weight="bold")
    _text(
        ax,
        0.5,
        0.950,
        "Dependencies flow downward only: backend → ppassist, never the reverse",
        size=8.5,
        colour="#475569",
        style="italic",
    )

    left, right = 0.058, 0.942

    # --- Tier 1: browser ---------------------------------------------------
    _panel(
        ax, 0.045, 0.840, 0.910, 0.096,
        "frontend/  — React 19 + Vite + TypeScript",
        fill="#fffbeb", edge=UI_EDGE,
    )
    ui_parts = [
        "ConsentGate\nstudy enrolment",
        "RiskGauge\n0–100 meter",
        "HighlightedQuery\nspan overlay",
        "SpanReview\nstrategy chips",
        "SanitizedPreview\nwhat will be sent",
        "ResponsePanel\nre-hydrated answer",
    ]
    for label, (x, w) in zip(ui_parts, _row(left, right, 6, 0.010), strict=True):
        _box(ax, x, 0.849, w, 0.058, label, fill=UI, edge=UI_EDGE, size=6.8)

    _arrow(
        ax, (0.5, 0.838), (0.5, 0.774),
        label="HTTPS/JSON on 127.0.0.1 — CORS allow-list, never '*'",
        label_size=7.5, label_offset=(0.0, 0.0), label_max_w=0.46,
    )

    # --- Tier 2: API -------------------------------------------------------
    _panel(
        ax, 0.045, 0.612, 0.910, 0.160,
        "backend/  — FastAPI (thin HTTP adapter; contains no pipeline logic)",
        fill="#f0fdf4", edge=API_EDGE,
    )
    routes = [
        "GET /health\nno model · no row",
        "POST /analyze\nno model · no row",
        "POST /reformulate\nno model · no row",
        "POST /query\nMODEL · writes row",
        "GET /session/{id}\nno model · no row",
        "study/* · export\nno model · study row",
    ]
    for label, (x, w) in zip(routes, _row(left, right, 6, 0.010), strict=True):
        danger = "MODEL ·" in label
        _box(
            ax, x, 0.678, w, 0.060, label,
            fill=DANGER if danger else API,
            edge=DANGER_EDGE if danger else API_EDGE,
            size=6.4, weight="bold" if danger else "normal",
        )

    guards = [
        "sessions.py — bounded, TTL-expiring pseudonym mappings (in memory)",
        "CrossOriginGuard · CORS · schemas written field-by-field (no mapping)",
    ]
    for label, (x, w) in zip(guards, _row(left, right, 2, 0.016), strict=True):
        _box(ax, x, 0.624, w, 0.038, label, fill=API, edge=API_EDGE, size=6.6)

    _arrow(
        ax, (0.5, 0.610), (0.5, 0.560),
        label="in-process calls", label_size=7.5, label_offset=(0.0, 0.0),
    )

    # --- Tier 3: core ------------------------------------------------------
    _panel(
        ax, 0.045, 0.212, 0.910, 0.346,
        "ppassist/  — pure Python core (UI-agnostic; imports no web framework)",
        fill="#eff6ff", edge=CORE_EDGE,
    )
    _box(
        ax, left, 0.462, right - left, 0.056,
        "pipeline.py  —  orchestration · per-stage timing · THE network-boundary check · privacy_on=False baseline arm",
        fill="#bfdbfe", edge=CORE_EDGE, size=8, weight="bold",
    )

    modules = [
        "detection/\npattern · address\npresidio · trained\nsemantic · merge",
        "scoring/\nnoisy-OR · linkage\nper-span attribution\nbanding",
        "reformulation/\n6 strategies · policy\nsession · sanitizer\nre-hydration",
        "llm/\nprotocol · retries\nopenai · ollama\nmock · errors",
        "logging_store/\ninteractions\nstudy_events\nno mapping column",
    ]
    for label, (x, w) in zip(modules, _row(left, right, 5, 0.014), strict=True):
        _box(ax, x, 0.320, w, 0.114, label, fill=CORE, edge=CORE_EDGE, size=6.6)

    support = [
        "config.py · types.py\nthe only reader of the environment",
        "data_gen/\nseeded corpus + gold rubric",
        "model_training/  (optional)\nBIO labels · fine-tune · evaluate",
    ]
    support_cells = _row(left, right, 3, 0.016)
    for label, (x, w) in zip(support, support_cells, strict=True):
        _box(ax, x, 0.228, w, 0.062, label, fill=CORE, edge=CORE_EDGE, size=6.6)

    # --- Off to the side: eval and the provider ----------------------------
    _panel(
        ax, 0.045, 0.068, 0.530, 0.116,
        "eval/  — harness (reads the corpus FILE, never data_gen)",
        fill="#faf5ff", edge=EVAL_EDGE, size=8,
    )
    harness = [
        "detection\nrisk · calibration",
        "leakage\nutility · pareto",
        "baselines\nablation",
        "adversarial\nerror taxonomy",
    ]
    for label, (x, w) in zip(harness, _row(0.058, 0.562, 4, 0.012), strict=True):
        _box(ax, x, 0.078, w, 0.070, label, fill=EVAL, edge=EVAL_EDGE, size=6.6)

    _box(
        ax, 0.655, 0.072, 0.300, 0.106,
        "LLM provider\nOpenAI (hosted) · Ollama (local) · mock\n\nreceives sanitized_query ONLY",
        fill=DANGER, edge=DANGER_EDGE, size=7.5, weight="bold",
    )
    ax.plot([0.615, 0.960], [0.196, 0.196], color=DANGER_EDGE, lw=1.4,
            linestyle=(0, (6, 4)), zorder=1)
    _text(ax, 0.700, 0.196, "network boundary", size=7.2, colour=DANGER_EDGE,
          weight="bold", plate=True)
    _arrow(ax, (0.900, 0.212), (0.900, 0.182), colour=DANGER_EDGE, lw=1.6)

    # data_gen (the middle support box) writes the file the harness reads.
    _arrow(ax, (support_cells[1][0] + 0.06, 0.226), (0.470, 0.187),
           colour=EVAL_EDGE, style=":", lw=1.2)
    _text(ax, 0.498, 0.199, "reads the committed corpus file", size=6.4,
          colour=EVAL_EDGE, ha="left", max_w=0.11)

    _text(
        ax, 0.5, 0.030,
        "Invariant: the placeholder→original mapping never crosses the boundary. "
        "It has no database column, no API field and no client type.",
        size=8, colour=DANGER_EDGE, weight="bold",
    )
    _save(fig, path)


# --------------------------------------------------------------------------
# Figure 2 -- the six-stage pipeline
# --------------------------------------------------------------------------


def pipeline_flow(path: Path) -> None:
    """Draw the detect -> score -> sanitize -> send -> re-hydrate flow."""
    fig, ax = _canvas(12.6, 7.4)

    _text(ax, 0.5, 0.976, "The PP-Assist query pipeline", size=13, weight="bold")
    _text(
        ax, 0.5, 0.948,
        "Six stages run locally. Exactly one of them crosses the network boundary, "
        "and only the sanitized query goes with it.",
        size=8.5, colour="#475569", style="italic",
    )

    # --- Remote side, above the boundary -----------------------------------
    _box(
        ax, 0.600, 0.846, 0.280, 0.072,
        "LLM PROVIDER  (remote)\nOpenAI · Ollama · mock",
        fill=DANGER, edge=DANGER_EDGE, size=8, weight="bold",
    )
    ax.plot([0.020, 0.980], [0.812, 0.812], color=DANGER_EDGE, lw=2.0,
            linestyle=(0, (7, 4)), zorder=1)
    _text(ax, 0.042, 0.828, "remote", size=8, colour=DANGER_EDGE, style="italic", ha="left")
    _text(ax, 0.042, 0.796, "local", size=8, colour="#475569", style="italic", ha="left")
    _text(ax, 0.280, 0.812, "NETWORK BOUNDARY", size=9, colour=DANGER_EDGE,
          weight="bold", plate=True)

    # --- Input -------------------------------------------------------------
    _box(
        ax, 0.030, 0.700, 0.450, 0.066,
        "Raw query — stays on this machine\n“Claim for Claire Robson, born 1968-07-26 … hypertension”",
        fill="#fef2f2", edge=DANGER_EDGE, size=7.2,
    )

    # --- The six stages ----------------------------------------------------
    y, h = 0.505, 0.145
    cells = _row(0.030, 0.970, 6, 0.023)
    stages = [
        ("1. DETECT\n\npattern · address\npresidio · (trained)\n→ merge", CORE, CORE_EDGE),
        ("2. SCORE\n\nnoisy-OR + linkage\n→ 0–100 + band\n+ per-span split", CORE, CORE_EDGE),
        ("3. SUGGEST\n\npolicy → strategy\nper entity type\n(user may override)", CORE, CORE_EDGE),
        ("4. SANITIZE\n\nassemble, never edit\n→ sanitized_query\n+ LOCAL mapping", CORE, CORE_EDGE),
        ("5. SEND\n\nBOUNDARY CHECK\n→ provider\n← response", DANGER, DANGER_EDGE),
        ("6. RE-HYDRATE\n\nlongest-key-first\nsingle regex pass\n→ display_response", CORE, CORE_EDGE),
    ]
    centres: list[float] = []
    for i, ((label, fill, edge), (x, w)) in enumerate(zip(stages, cells, strict=True)):
        _box(ax, x, y, w, h, label, fill=fill, edge=edge, size=7.0,
             weight="bold" if fill == DANGER else "normal")
        centres.append(x + w / 2)
        if i:
            prev_right = cells[i - 1][0] + cells[i - 1][1]
            _arrow(ax, (prev_right + 0.002, y + h / 2), (x - 0.002, y + h / 2), lw=1.5)

    _arrow(ax, (0.190, 0.698), (centres[0], y + h + 0.002))

    # Stage 5 is the one that touches the far side.
    _arrow(ax, (centres[4] - 0.035, y + h), (0.665, 0.844), colour=DANGER_EDGE, lw=1.8)
    _arrow(ax, (0.815, 0.844), (centres[4] + 0.038, y + h), colour=DANGER_EDGE, lw=1.8)
    _text(ax, 0.632, 0.748, "sanitized_query\nONLY", size=7.0, colour=DANGER_EDGE,
          weight="bold", max_w=0.13)
    _text(ax, 0.848, 0.748, "response", size=7.0, colour=DANGER_EDGE, max_w=0.10)

    # --- The mapping, the wire and the answer ------------------------------
    _box(
        ax, 0.160, 0.272, 0.300, 0.178,
        "mapping   (LOCAL ONLY)\n\n"
        "[PERSON_1]        → Claire Robson\n"
        "[DATE_OF_BIRTH_1] → 1968-07-26\n\n"
        "no database column · no API field\n"
        "no client type · never logged\n"
        "read by stage 6 locally, never sent",
        fill="#fef9c3", edge="#ca8a04", size=7.0,
    )
    _arrow(ax, (centres[3] - 0.030, y - 0.002), (0.400, 0.452), colour="#ca8a04")
    _text(ax, 0.478, 0.478, "produced by stage 4", size=6.8, colour="#ca8a04",
          style="italic", max_w=0.15, plate=True)

    _box(
        ax, 0.485, 0.272, 0.270, 0.178,
        "WHAT GOES ON THE WIRE\n\n"
        "“Claim for [PERSON_1],\nborn in the 1960s,\nof an address in the UK:\na medical condition …”\n\n"
        "no original value of any kind",
        fill=DANGER, edge=DANGER_EDGE, size=7.0,
    )
    _arrow(ax, (centres[4] - 0.010, y - 0.002), (0.640, 0.452), colour=DANGER_EDGE)

    _box(
        ax, 0.780, 0.272, 0.190, 0.178,
        "SHOWN TO\nTHE USER\n\nre-hydrated\nlocally —\nreal values\nrestored from\nthe mapping",
        fill="#f0fdf4", edge=API_EDGE, size=7.0,
    )
    _arrow(ax, (centres[5], y - 0.002), (0.885, 0.452), colour=API_EDGE)

    # --- Baseline control arm ----------------------------------------------
    _box(
        ax, 0.030, 0.095, 0.940, 0.115,
        "BASELINE CONTROL ARM  (privacy_on=False)  —  still detects and scores, so the control records what WOULD have been protected,\n"
        "then sends the RAW query unchanged.   Measured: 339 / 339 sensitive values disclosed across 127 / 150 queries.",
        fill="#fef2f2", edge=DANGER_EDGE, size=8.2,
    )
    _arrow(ax, (centres[0], y - 0.005), (centres[0], 0.213), colour=DANGER_EDGE,
           style=":", lw=1.4)
    _text(ax, centres[0], 0.350, "control arm", size=7, colour=DANGER_EDGE,
          style="italic", rotation=90, plate=True)

    _text(
        ax, 0.5, 0.038,
        "Measured on 150 held-out queries: the protected arm discloses 20 / 339 whole values — "
        "a 94.1 % reduction [91.7 %, 96.3 %] — at ~5 ms of local CPU per query.",
        size=8.5, weight="bold",
    )
    _save(fig, path)


# --------------------------------------------------------------------------
# Figure 3 -- the detection layer stack
# --------------------------------------------------------------------------


def detection_stack(path: Path) -> None:
    """Draw the five detection layers, the merge rule and the measured gap."""
    fig, ax = _canvas(11.5, 8.0)

    _text(ax, 0.5, 0.968, "Detection: five independent layers, one arbitration rule",
          size=13, weight="bold")
    _text(
        ax, 0.5, 0.940,
        "Each layer stamps its own name on every span, so a layer's contribution is always a measured difference",
        size=8.5, colour="#475569", style="italic",
    )

    _box(ax, 0.330, 0.874, 0.340, 0.048, "raw query text", size=9)

    layers = [
        ("pattern",
         "EMAIL · PHONE · CREDIT_CARD (Luhn)\nUK_NI (prefix rules) · IBAN (mod-97)\nIP · PASSPORT · DATE · AMOUNT",
         "conf 0.80–0.97", "always on", CORE, CORE_EDGE),
        ("address",
         "ADDRESS, assembled by walking left\nfrom a UK postcode to the premises line\n(stop rule prevents eating a name)",
         "conf 0.85", "always on", CORE, CORE_EDGE),
        ("presidio",
         "PERSON · ORG · LOCATION→ADDRESS\nDATE_TIME→DATE · custom UK NI\nspaCy en_core_web_lg",
         "score ≥ 0.40", "default", "#dbeafe", CORE_EDGE),
        ("trained",
         "all 13 gold types incl. MEDICAL_CONDITION\nroberta-base fine-tuned, BIO decode\nFAIL-LOUD if the checkpoint is missing",
         "model softmax", "opt-in", "#e0e7ff", "#4f46e5"),
        ("semantic",
         "relational / implicit disclosure\nSENDS THE RAW QUERY TO A PROVIDER\nfail-open · inactive in every reported run",
         "conf 0.55", "double-gated", DANGER, DANGER_EDGE),
    ]

    top, box_h, pitch = 0.772, 0.080, 0.094
    rail_in, rail_out = 0.026, 0.934
    name_x, name_w = 0.045, 0.113
    cover_x, cover_w = 0.166, 0.477
    conf_x, conf_w = 0.651, 0.113
    mode_x, mode_w = 0.772, 0.117
    mode_right = mode_x + mode_w

    ax.plot([0.350, 0.350], [0.872, 0.862], color=NEUTRAL_EDGE, lw=1.2)
    ax.plot([rail_in, 0.350], [0.862, 0.862], color=NEUTRAL_EDGE, lw=1.2)
    ax.plot([rail_in, rail_in], [0.862, top + box_h / 2 - 4 * pitch],
            color=NEUTRAL_EDGE, lw=1.2)

    for i, (name, cover, conf, mode, fill, edge) in enumerate(layers):
        y = top - i * pitch
        mid = y + box_h / 2
        _box(ax, name_x, y, name_w, box_h, name, fill=fill, edge=edge, size=10, weight="bold")
        _box(ax, cover_x, y, cover_w, box_h, cover, fill="white", edge=edge, size=7)
        _box(ax, conf_x, y, conf_w, box_h, conf, fill="white", edge=edge, size=7.5)
        _box(ax, mode_x, y, mode_w, box_h, mode, fill=fill, edge=edge, size=7.5)
        _arrow(ax, (rail_in, mid), (name_x - 0.002, mid), lw=1.0)
        _arrow(ax, (mode_right + 0.002, mid), (rail_out - 0.004, mid), colour=edge, lw=1.0)

    ax.plot([rail_out, rail_out], [top + box_h / 2, 0.312], color="#ca8a04", lw=1.4)
    _arrow(ax, (rail_out, 0.312), (0.884, 0.312), colour="#ca8a04", lw=1.4)

    _box(
        ax, 0.520, 0.252, 0.362, 0.098,
        "merge — overlap resolution\n\nSPECIFICITY OUTRANKS CONFIDENCE\nADDRESS(70) > PERSON(50) > ORG(40) > generic\n"
        "a loser is TRUNCATED to the characters no winner claimed, not discarded",
        fill="#fef9c3", edge="#ca8a04", size=7.5, weight="bold",
    )
    _box(
        ax, 0.045, 0.252, 0.445, 0.098,
        "Why the rule exists — an observed failure, not an assumption:\n"
        "Presidio scored a phone-number tail as DATE_TIME at 0.85, which on a\n"
        "confidence-first ranking beat the pattern layer's correct PHONE at 0.80,\n"
        "replacing a right 14-character answer with a wrong 7-character one.",
        fill="white", edge="#ca8a04", size=7,
    )
    _box(
        ax, 0.200, 0.140, 0.600, 0.072,
        "DetectionResult  —  disjoint, positionally sorted spans, each carrying its detector's name\n"
        "measured: micro-F1 0.875 [0.835, 0.909] at IoU ≥ 0.5  ·  ~5 ms/query",
        size=8, weight="bold",
    )
    _arrow(ax, (0.660, 0.250), (0.580, 0.214), colour="#ca8a04", lw=1.4)

    _box(
        ax, 0.045, 0.022, 0.910, 0.090,
        "STRUCTURAL GAP, reported not hidden:  MEDICAL_CONDITION has NO detector in the default stack (recall 0.000).\n"
        "A gazetteer built from the corpus's own condition list would score ~1.0 by construction and measure nothing.\n"
        "It accounts for 16 of the 20 values that still reach the provider, and every one of the 16 queries banded below gold risk.",
        fill=DANGER, edge=DANGER_EDGE, size=8,
    )
    _save(fig, path)


# --------------------------------------------------------------------------
# Figure 4 -- request sequence
# --------------------------------------------------------------------------


def sequence(path: Path) -> None:
    """Draw the request sequence for typing, previewing and sending."""
    fig, ax = _canvas(11.8, 7.6)

    _text(ax, 0.5, 0.972,
          "Request sequence: what happens as a user types, previews and sends",
          size=13, weight="bold")
    _text(ax, 0.5, 0.944,
          "Three requests exist; exactly one of them can transmit anything",
          size=8.5, colour="#475569", style="italic")

    actors = [
        ("User", 0.080, NEUTRAL, NEUTRAL_EDGE),
        ("Browser\n(frontend/)", 0.288, UI, UI_EDGE),
        ("API\n(backend/)", 0.496, API, API_EDGE),
        ("Core\n(ppassist/)", 0.704, CORE, CORE_EDGE),
        ("LLM provider\n(remote)", 0.912, DANGER, DANGER_EDGE),
    ]
    for name, x, fill, edge in actors:
        _box(ax, x - 0.078, 0.855, 0.156, 0.058, name, fill=fill, edge=edge,
             size=8, weight="bold")
        ax.plot([x, x], [0.100, 0.852], color="#cbd5e1", lw=1.0,
                linestyle=(0, (3, 3)), zorder=1)

    def msg(y: float, a: float, b: float, text: str, colour: str = NEUTRAL_EDGE) -> None:
        """One arrow between two lifelines, its label fitted to the span."""
        _arrow(ax, (a, y), (b, y), colour=colour, lw=1.3)
        _text(ax, (a + b) / 2, y + 0.017, text, size=6.9, colour=colour,
              max_w=abs(b - a) - 0.012, plate=True)

    def note(y: float, x0: float, x1: float, text: str, fill: str, edge: str) -> None:
        """Draw a boxed annotation, sized from the number of lines it carries."""
        _box(ax, x0, y, x1 - x0, 0.024 + 0.019 * text.count("\n"), text,
             fill=fill, edge=edge, size=6.8)

    # Phase 1 -- consent
    _text(ax, 0.018, 0.800, "consent", size=7.5, colour=EVAL_EDGE, weight="bold",
          rotation=90)
    msg(0.824, 0.080, 0.288, "opens app")
    msg(0.794, 0.288, 0.496, "POST /study/consent  {random UUID}", EVAL_EDGE)
    note(0.748, 0.340, 0.830,
         "app blocked until consent · no name, email or account field exists anywhere",
         "#faf5ff", EVAL_EDGE)

    # Phase 2 -- typing
    _text(ax, 0.018, 0.640, "typing (every 400 ms pause)", size=7.5, colour=UI_EDGE,
          weight="bold", rotation=90)
    msg(0.708, 0.080, 0.288, "types a query")
    msg(0.680, 0.288, 0.496, "POST /analyze  (debounced 400 ms, previous aborted)", API_EDGE)
    msg(0.652, 0.496, 0.704, "detect() + score_detection()", CORE_EDGE)
    msg(0.624, 0.704, 0.496, "spans + risk + per-span contributions", CORE_EDGE)
    msg(0.596, 0.496, 0.288, "AnalyzeResponse", API_EDGE)
    msg(0.568, 0.288, 0.080, "highlights, gauge, explanations", UI_EDGE)
    note(0.508, 0.300, 0.880,
         "/analyze CALLS NO MODEL and WRITES NO ROW — invoking one here would transmit the query keystroke by keystroke,\n"
         "and logging it would build a keystroke-level record of the raw text",
         "#fef2f2", DANGER_EDGE)

    # Phase 3 -- preview
    _text(ax, 0.018, 0.425, "review", size=7.5, colour=API_EDGE, weight="bold", rotation=90)
    msg(0.470, 0.080, 0.288, "clicks a strategy chip")
    msg(0.442, 0.288, 0.496, "POST /reformulate  (NO session_id)", API_EDGE)
    msg(0.414, 0.496, 0.704, "sanitize(text, detection, policy)", CORE_EDGE)
    msg(0.386, 0.496, 0.288, "sanitized preview + applied strategies", API_EDGE)
    note(0.326, 0.270, 0.930,
         "no session_id on purpose: minting placeholders on every pause would grow an in-memory store of real values for text still being edited.\n"
         "The chip shows the strategy the sanitizer APPLIED, not the one requested — credentials and attributes are refused a surrogate.",
         "#f0fdf4", API_EDGE)

    # Phase 4 -- send
    _text(ax, 0.018, 0.205, "send (one deliberate act)", size=7.5, colour=DANGER_EDGE,
          weight="bold", rotation=90)
    msg(0.294, 0.080, 0.288, "clicks Send")
    msg(0.266, 0.288, 0.496, "POST /query  {text, session_id}", API_EDGE)
    msg(0.238, 0.496, 0.704, "run_pipeline()", CORE_EDGE)
    msg(0.210, 0.704, 0.912, "sanitized_query ONLY  ← boundary check here", DANGER_EDGE)
    msg(0.182, 0.912, 0.704, "response", DANGER_EDGE)
    msg(0.154, 0.704, 0.496, "re-hydrated locally against the mapping", CORE_EDGE)
    msg(0.126, 0.496, 0.288, "QueryResponse  (mapping COUNT + token, never contents)", API_EDGE)
    _box(
        ax, 0.045, 0.028, 0.930, 0.062,
        "The boundary check is in pipeline.py, the one place both the spans and the destination are known — a client sees only a string and could not verify it.\n"
        "The response schema is written field by field, so a field added upstream cannot silently begin disclosing;\n"
        "the browser re-checks and refuses any body carrying a mapping.",
        fill="#fef2f2", edge=DANGER_EDGE, size=6.6,
    )
    _save(fig, path)


# --------------------------------------------------------------------------
# Figure 5 -- where each defence acts
# --------------------------------------------------------------------------


def threat_surface(path: Path) -> None:
    """Draw the LLM lifecycle and where each family of defence intervenes."""
    fig, ax = _canvas(12.0, 6.2)

    _text(ax, 0.5, 0.958, "Where privacy defences act across the LLM lifecycle",
          size=13, weight="bold")
    _text(
        ax, 0.5, 0.926,
        "Interface-level protection is a complement to backend defences, not a replacement: "
        "the stages they cover do not overlap",
        size=8.5, colour="#475569", style="italic",
    )

    cells = _row(0.038, 0.972, 6, 0.016)
    stages = [
        "Data\ncollection",
        "Pre-\ntraining",
        "Fine-tuning\n& alignment",
        "USER TYPES\nA QUERY",
        "Inference",
        "Response\n& storage",
    ]
    for i, (label, (x, w)) in enumerate(zip(stages, cells, strict=True)):
        here = "USER" in label
        _box(ax, x, 0.762, w, 0.085, label,
             fill=DANGER if here else NEUTRAL,
             edge=DANGER_EDGE if here else NEUTRAL_EDGE,
             size=8, weight="bold" if here else "normal")
        if i + 1 < len(cells):
            _arrow(ax, (x + w + 0.002, 0.8045), (cells[i + 1][0] - 0.002, 0.8045),
                   colour="#94a3b8", lw=1.2)

    threats = [
        "Non-consensual\nscraping",
        "Memorisation\n(Carlini 2021, 2022)",
        "Alignment hides,\nit does not remove\n(Nasr 2023)",
        "DIRECT DISCLOSURE\n339/339 values, measured\n+ attribute inference\n(Staab 2024)",
        "Extraction · membership\ninference (Shokri 2017)",
        "Retention · logs\n· breach",
    ]
    for label, (x, w) in zip(threats, cells, strict=True):
        here = "DIRECT" in label
        _box(ax, x, 0.596, w, 0.125, label,
             fill="#fee2e2" if here else "#fef2f2",
             edge=DANGER_EDGE, size=6.2, weight="bold" if here else "normal")
    _text(ax, 0.016, 0.658, "THREAT", size=8, colour=DANGER_EDGE, weight="bold",
          rotation=90)

    _box(ax, 0.040, 0.425, 0.212, 0.078, "De-duplication\n(Carlini 2022)",
         fill="#e0e7ff", edge="#4f46e5", size=6.8)
    _box(ax, 0.264, 0.425, 0.236, 0.078,
         "Differentially private training\n(Abadi 2016; McMahan 2018)",
         fill="#e0e7ff", edge="#4f46e5", size=6.8)
    _box(ax, 0.040, 0.335, 0.460, 0.078,
         "Federated learning (McMahan 2017)\ntraining-time; keeps raw data on the device",
         fill="#e0e7ff", edge="#4f46e5", size=6.8)
    _box(ax, 0.772, 0.425, 0.200, 0.078, "Output filtering\n(Li 2023 survey)",
         fill="#e0e7ff", edge="#4f46e5", size=6.8)

    _box(
        ax, 0.522, 0.278, 0.226, 0.244,
        "PP-Assist  (this work)\n\ndetect · score\nsanitize · re-hydrate\n\n"
        "AT THE MOMENT\nOF TYPING\n\n94.1 % reduction\n~5 ms local CPU",
        fill="#dcfce7", edge=API_EDGE, size=7.4, weight="bold",
    )
    _arrow(ax, (0.635, 0.524), (0.635, 0.593), colour=API_EDGE, lw=1.6)
    _text(ax, 0.016, 0.425, "DEFENCE", size=8, colour="#4f46e5", weight="bold",
          rotation=90)

    _box(
        ax, 0.040, 0.070, 0.932, 0.160,
        "The uncovered stage is the point of this dissertation.  Training-time defences bound what a MODEL reveals about a TRAINING RECORD;\n"
        "nothing in them addresses what a QUERY reveals about the PERSON TYPING IT — and that disclosure happens before any backend control is reachable.\n"
        "Conversely, nothing at the interface addresses memorisation.  The deployable position is composition, not substitution.",
        fill="#f0fdf4", edge=API_EDGE, size=8.5,
    )
    _save(fig, path)


# --------------------------------------------------------------------------
# Figure 6 -- evaluation design
# --------------------------------------------------------------------------


def evaluation_design(path: Path) -> None:
    """Draw the evaluation harness and its circularity controls."""
    fig, ax = _canvas(11.5, 7.4)

    _text(ax, 0.5, 0.968, "Evaluation design and its circularity controls",
          size=13, weight="bold")
    _text(
        ax, 0.5, 0.938,
        "The yardstick is architecturally separated from the thing it measures — "
        "enforced by import rules and tests, not by convention",
        size=8.5, colour="#475569", style="italic",
    )

    _box(ax, 0.040, 0.790, 0.260, 0.115,
         "data_gen/\nseeded generator\n+ gold risk rubric\n\nimports NO detector",
         fill=CORE, edge=CORE_EDGE, size=7.5)
    _box(ax, 0.370, 0.790, 0.260, 0.115,
         "data/synthetic_*.jsonl\n500 train / 150 test\n339 gold spans, 13 types\nbyte-identical on rebuild",
         fill="#fef9c3", edge="#ca8a04", size=7.5, weight="bold")
    _box(ax, 0.700, 0.790, 0.260, 0.115,
         "eval/corpus.py\nreads the FILE\n\nimports NO data_gen",
         fill=EVAL, edge=EVAL_EDGE, size=7.5)

    _arrow(ax, (0.302, 0.847), (0.368, 0.847), label="writes", label_size=7,
           label_max_w=0.06)
    _arrow(ax, (0.632, 0.847), (0.698, 0.847), label="reads", label_size=7,
           label_max_w=0.06)

    _text(
        ax, 0.5, 0.762,
        "Control 1: the harness never imports the generator, so the measuring instrument "
        "is not the thing that produced the data.",
        size=7.6, colour=DANGER_EDGE, style="italic",
    )

    # conditions
    _panel(ax, 0.040, 0.545, 0.920, 0.185,
           "Experimental conditions, all on the same 150 held-out queries",
           fill="#f8fafc", edge=NEUTRAL_EDGE)
    conds = [
        ("B0\nRaw LLM", "no detector\nCONTROL", DANGER, DANGER_EDGE),
        ("B1\nRegex only", "pattern\n+ address", CORE, CORE_EDGE),
        ("B2\nPresidio only", "off-the-shelf\nbaseline", CORE, CORE_EDGE),
        ("B3\nEnsemble", "SHIPPED\nengine", "#bfdbfe", CORE_EDGE),
        ("B4\nFull + trained", "needs the\ncheckpoint", "#e0e7ff", "#4f46e5"),
    ]
    cond_cells = _row(0.055, 0.945, 5, 0.014)
    for (name, sub, fill, edge), (x, w) in zip(conds, cond_cells, strict=True):
        _box(ax, x, 0.558, w, 0.128, f"{name}\n\n{sub}", fill=fill, edge=edge, size=7.5,
             weight="bold" if "SHIPPED" in sub or "CONTROL" in sub else "normal")

    # metric modules
    mods = [
        "detection_eval\nP/R/F1, IoU + exact",
        "error_analysis\n14-mode taxonomy",
        "risk_eval\nMAE, bias, ρ",
        "calibration\nECE, MCE, bins",
        "leakage_eval\nvalues + tokens",
        "utility_eval\nlexical proxy",
        "pareto\n6-rung ladder",
        "adversarial\n7 attacks",
        "ablation\nmarginal Δ, paired",
    ]
    mod_cells = _row(0.055, 0.945, 5, 0.014)
    for i, label in enumerate(mods):
        x, w = mod_cells[i % 5]
        _box(ax, x, 0.400 - (i // 5) * 0.088, w, 0.072, label,
             fill=EVAL, edge=EVAL_EDGE, size=6.9)

    _text(
        ax, 0.5, 0.248,
        "Control 2: no number produced here is ever fed back into a weight, threshold or rule.   "
        "Control 3: scoring/ does not import the gold rubric, so their exact agreement on gold spans is a cross-check, not a tautology.",
        size=7.6, colour=DANGER_EDGE, style="italic",
    )

    _box(ax, 0.040, 0.128, 0.440, 0.100,
         "Uncertainty\nseeded percentile bootstrap, 1000 resamples\nof the TEST SET; ablation deltas are PAIRED",
         size=7.5)
    _box(ax, 0.520, 0.128, 0.440, 0.100,
         "Reproducibility\nevery CSV and PNG byte-identical between runs;\nprovenance header records commit + dirty flag",
         size=7.5)

    _box(
        ax, 0.040, 0.020, 0.920, 0.082,
        "What the intervals DO NOT cover:  they quantify sampling noise WITHIN this synthetic corpus.\n"
        "A resample of template-generated text measures the templates — it cannot reach the uncertainty about whether the corpus resembles real input.",
        fill=DANGER, edge=DANGER_EDGE, size=8,
    )
    _save(fig, path)


# --------------------------------------------------------------------------
# Figure 7 -- study instrument and its data-protection design
# --------------------------------------------------------------------------


def study_flow(path: Path) -> None:
    """Draw the usability-study instrument, unrun, and its privacy design."""
    fig, ax = _canvas(11.0, 6.8)

    _text(ax, 0.5, 0.966,
          "Usability-study instrument: participant flow and data-protection design",
          size=13, weight="bold")
    _text(ax, 0.5, 0.934,
          "Built, tested and NOT RUN — no participant was recruited and no human data exists",
          size=9, colour=DANGER_EDGE, weight="bold")

    steps = [
        ("Participant\nopens the app", NEUTRAL, NEUTRAL_EDGE),
        ("Consent gate\nblocks everything\nuntil consent", EVAL, EVAL_EDGE),
        ("Random UUID\nminted in the\nbrowser", EVAL, EVAL_EDGE),
        ("Tasks in BOTH\narms: Protected\nand Baseline", UI, UI_EDGE),
        ("Telemetry row\nper task", API, API_EDGE),
        ("Withdraw:\nerase + vacuum\n(idempotent)", DANGER, DANGER_EDGE),
    ]
    cells = _row(0.035, 0.965, 6, 0.018)
    for i, ((label, fill, edge), (x, w)) in enumerate(zip(steps, cells, strict=True)):
        _box(ax, x, 0.722, w, 0.135, label, fill=fill, edge=edge, size=7.4)
        if i + 1 < len(cells):
            _arrow(ax, (x + w + 0.002, 0.7895), (cells[i + 1][0] - 0.002, 0.7895))

    _box(
        ax, 0.035, 0.500, 0.455, 0.185,
        "WHAT IS RECORDED (study_events)\n\n"
        "completion · condition (Protected/Baseline)\n"
        "edit_count (revisions, not keystrokes)\n"
        "time_on_task_ms · suggestions_accepted\n"
        "risk_before_send  ← THE METER'S OWN ESTIMATE",
        fill="#f0fdf4", edge=API_EDGE, size=7.5,
    )
    _box(
        ax, 0.510, 0.500, 0.455, 0.185,
        "WHAT CANNOT BE RECORDED\n\n"
        "the query text — THERE IS NO COLUMN FOR IT\n"
        "the redaction mode has no 'plain' option\n"
        "no name, email or account field exists\n"
        "⇒ anonymity is a property of the code",
        fill=DANGER, edge=DANGER_EDGE, size=7.5,
    )

    _box(
        ax, 0.035, 0.292, 0.930, 0.180,
        "ANALYSIS PIPELINE (implemented, exercised only on constructed test data)\n\n"
        "pair by participant → Shapiro–Wilk (rule declared before the data) → Wilcoxon signed-rank OR paired t-test\n"
        "→ branch-matched effect size (rank-biserial r / Cohen's d_z) with bootstrap CI → Holm correction across 4 measures\n"
        "+ thematic coding: codebook → segmented transcripts → per-code Cohen's κ over units BOTH coders reviewed",
        fill="#faf5ff", edge=EVAL_EDGE, size=7.8,
    )

    _box(
        ax, 0.035, 0.155, 0.455, 0.115,
        "STRUCTURAL FINDING 1\nThe instrument cannot measure per-participant leakage\n"
        "at all — the privacy guarantee removes the column it would\n"
        "need. The available measure is the meter's own estimate.",
        fill="#fef9c3", edge="#ca8a04", size=7.3,
    )
    _box(
        ax, 0.510, 0.155, 0.455, 0.115,
        "STRUCTURAL FINDING 2\nBelow SIX pairs the exact signed-rank test cannot reach\n"
        "p < .05 at any effect size (2/2ⁿ = 0.0625 at n = 5).\n"
        "At n = 20 the minimum detectable effect is d_z ≈ 0.66.",
        fill="#fef9c3", edge="#ca8a04", size=7.3,
    )

    _box(
        ax, 0.035, 0.030, 0.930, 0.100,
        "RQ3 (does feedback change disclosure behaviour?) and RQ4 (usability and trust) are therefore UNANSWERED by this dissertation.\n"
        "Ethics approval for human participants did not complete within the project window; the proposal's own mitigation — synthetic and open datasets —\n"
        "was applied to the quantitative strand, which is complete, and could not substitute for the human strand.",
        fill=DANGER, edge=DANGER_EDGE, size=8,
    )
    _save(fig, path)


# --------------------------------------------------------------------------
# Figure 8 -- the error taxonomy ladder
# --------------------------------------------------------------------------


def taxonomy_ladder(path: Path) -> None:
    """Draw the priority ladder that classifies every detection error."""
    fig, ax = _canvas(11.6, 6.9)

    _text(ax, 0.5, 0.968,
          "The failure-mode ladder: how every detection error is classified",
          size=13, weight="bold")
    _text(
        ax, 0.5, 0.938,
        "Mechanical rules over observable evidence, first match wins — "
        "so the modes PARTITION the errors and a share means something",
        size=8.5, colour="#475569", style="italic",
    )

    # Two half-width tables. Each half is divided into name / description /
    # count columns from its own edges, so neither can run into the other.
    fn_name, fn_desc, fn_count = _row(0.034, 0.482, 3, 0.006)
    fp_name, fp_desc, fp_count = _row(0.518, 0.966, 3, 0.006)
    fn_count = (fn_count[0] + fn_count[1] - 0.052, 0.052)
    fp_count = (fp_count[0] + fp_count[1] - 0.052, 0.052)
    fn_desc = (fn_desc[0], fn_desc[1] + (0.148 - 0.052))
    fp_desc = (fp_desc[0], fp_desc[1] + (0.148 - 0.052))

    _text(ax, (fn_name[0] + fn_count[0] + fn_count[1]) / 2, 0.888,
          "FALSE NEGATIVES  (38 misses)", size=9.5, weight="bold", colour=DANGER_EDGE)
    _text(ax, (fp_name[0] + fp_count[0] + fp_count[1]) / 2, 0.888,
          "FALSE POSITIVES  (48)", size=9.5, weight="bold", colour="#ca8a04")

    fn = [
        ("1. lost_in_merge", "a layer found it; merge dropped it", "0", "#dcfce7"),
        ("2. type_confusion", "right place, wrong label", "10", "#fef3c7"),
        ("3. no_detector_for_type", "no layer covers this entity type", "16", "#fecaca"),
        ("4. entity_fragmented", "split into pieces", "7", "#fef3c7"),
        ("5. boundary_mismatch", "found, but the edges are wrong", "1", "#f1f5f9"),
        ("6. pattern_miss", "format outside the published rule", "0", "#dcfce7"),
        ("7. model_miss", "the model did not recognise it", "4", "#fef3c7"),
        ("8. relational_reference", "indirect reference, no identifying string", "0", "#dcfce7"),
    ]
    fp = [
        ("1. type_confusion", "covers a gold span, wrong label", "10", "#fef3c7"),
        ("2. fragment_of_gold", "a piece of a larger real entity", "23", "#fecaca"),
        ("3. boundary_mismatch", "overlaps a gold span, wrong extent", "0", "#f1f5f9"),
        ("4. unmodelled_label", "a label the corpus never uses", "9", "#fef3c7"),
        ("5. ambiguous_common_noun", "no orthographic evidence of a name", "6", "#fef3c7"),
        ("6. spurious_elsewhere", "invented, with no gold nearby", "0", "#dcfce7"),
        ("", "", "", ""),
        ("", "", "", ""),
    ]

    row_h, pitch, top = 0.062, 0.0748, 0.812
    for i, ((n1, d1, c1, f1), (n2, d2, c2, f2)) in enumerate(zip(fn, fp, strict=True)):
        y = top - i * pitch
        _box(ax, fn_name[0], y, fn_name[1], row_h, n1, fill=f1, size=7.2, weight="bold")
        _box(ax, fn_desc[0], y, fn_desc[1], row_h, d1, fill="white", size=6.4)
        _box(ax, fn_count[0], y, fn_count[1], row_h, c1, fill=f1, size=8.5, weight="bold")
        if n2:
            _box(ax, fp_name[0], y, fp_name[1], row_h, n2, fill=f2, size=7.2, weight="bold")
            _box(ax, fp_desc[0], y, fp_desc[1], row_h, d2, fill="white", size=6.4)
            _box(ax, fp_count[0], y, fp_count[1], row_h, c2, fill=f2, size=8.5, weight="bold")

    ax.annotate("", xy=(0.020, 0.284), xytext=(0.020, 0.864),
                arrowprops={"arrowstyle": "-|>", "color": DANGER_EDGE, "linewidth": 1.6})
    _text(ax, 0.009, 0.574, "priority", rotation=90, size=7.5, colour=DANGER_EDGE,
          weight="bold")

    _box(
        ax, 0.034, 0.148, 0.448, 0.105,
        "Attribution is MEASURED, not assumed.\n"
        "A false positive carries its own detector's stamp.\n"
        "A miss is attributed through a PER-LAYER detection pass — reading\n"
        "capability off the merged output misattributed EMAIL, CARD and IBAN.",
        fill="#eff6ff", edge=CORE_EDGE, size=7.2,
    )
    _box(
        ax, 0.518, 0.148, 0.448, 0.105,
        "Two of these zeros are findings in their own right.\n"
        "pattern_miss = 0: no published-format rule lost a value it was written to catch.\n"
        "spurious_elsewhere = 0: the catch-all rung is empty, so EVERY false positive\n"
        "has a named mechanism rather than falling through unexplained.",
        fill="#f0fdf4", edge=API_EDGE, size=7.2,
    )

    _box(
        ax, 0.034, 0.026, 0.932, 0.100,
        "lost_in_merge = 0 because the taxonomy FOUND the defect and it was then FIXED:  Presidio over-extended an ORG across an NI number; merge correctly\n"
        "preferred the validated identifier and then discarded the losing span WHOLE, so the organisation vanished. merge now truncates a loser to the characters\n"
        "no winner claimed. Leakage fell 21 → 20 / 339 and coverage rose; strict F1 fell 0.803 → 0.799, because the recovered span's edges are approximate.",
        fill="#dcfce7", edge=API_EDGE, size=7.8,
    )
    _save(fig, path)


FIGURES: Final[dict[str, object]] = {
    "fig_architecture.png": architecture,
    "fig_pipeline_flow.png": pipeline_flow,
    "fig_detection_stack.png": detection_stack,
    "fig_sequence.png": sequence,
    "fig_threat_surface.png": threat_surface,
    "fig_evaluation_design.png": evaluation_design,
    "fig_study_flow.png": study_flow,
    "fig_taxonomy_ladder.png": taxonomy_ladder,
}


def write_all(directory: Path) -> list[Path]:
    """Draw every figure into ``directory`` and return the paths written."""
    written: list[Path] = []
    for name, draw in FIGURES.items():
        path = directory / name
        draw(path)  # type: ignore[operator]
        written.append(path)
    return written


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--directory",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "docs" / "figures",
        help="where to write the PNG files (default: docs/figures/)",
    )
    args = parser.parse_args(argv)
    for path in write_all(args.directory):
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
