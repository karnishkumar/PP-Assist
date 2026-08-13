"""A thematic-coding helper for the study's interview transcripts, with no themes in it.

The quantitative half of the study says *what* changed; the interviews say *why*.
Making that half defensible needs three things a spreadsheet does not give: a
written codebook the codes are drawn from, a record of which coder applied which
code to which unit, and an inter-rater reliability figure when two people coded
the same material. This module provides those and nothing else.

What it deliberately does **not** do
------------------------------------
It does not generate themes, propose codes, summarise a transcript, or ship an
example codebook. :func:`init_workspace` writes an **empty** codebook and a coding
sheet whose code column is blank on every row -- the same discipline as the Enron
annotation template (``CHANGELOG.md`` §18), where machine suggestions are kept
structurally separate from human ground truth. A theme in the output is a theme a
researcher wrote down; there is no path by which this file can invent one, and
:func:`analyse` on an empty workspace reports nothing rather than something.

There are no transcripts in this repository and none are generated. Real
transcripts are identifiable human-subjects data: they belong in a git-ignored
directory under the study's own ethics approval, never in the artifact.

The workspace
-------------
One directory, four things::

    <workspace>/
      README.md        written by --init-qual; the workflow, for the researcher
      codebook.json    {"name": ..., "notes": ..., "codes": []}
      transcripts/     one .txt per participant; the file stem is the participant id
      codings.csv      unit_id,participant_id,coder_id,code_id

A transcript is split into **units** on blank lines, so a unit is a paragraph --
a turn of speech in a cleaned-up transcript -- and a unit id is stable as long as
the file is not re-segmented. A row in ``codings.csv`` with a blank ``code_id``
means *this coder reviewed this unit and applied no code*, which is what makes an
honest reliability figure possible: agreement on an absence is only evidence if
both coders actually looked. The reliability set is therefore the units both
coders reviewed, not the units either of them coded.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Hashable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

__all__ = [
    "Code",
    "Codebook",
    "Coding",
    "KappaResult",
    "QualitativeSummary",
    "ThemeFrequency",
    "TranscriptUnit",
    "analyse",
    "cohens_kappa",
    "init_workspace",
    "load_codebook",
    "load_codings",
    "load_transcripts",
    "per_code_kappa",
    "segment_transcript",
    "theme_frequencies",
]

#: Filenames inside a workspace. Fixed rather than configurable so a README, a
#: test and this module cannot describe different layouts.
CODEBOOK_FILE = "codebook.json"
TRANSCRIPTS_DIR = "transcripts"
CODINGS_FILE = "codings.csv"

#: Column order of ``codings.csv``.
CODING_COLUMNS: tuple[str, ...] = ("unit_id", "participant_id", "coder_id", "code_id")


@dataclass(frozen=True)
class Code:
    """One code in the codebook.

    Attributes
    ----------
    id
        Short stable identifier used in ``codings.csv``.
    label
        Human-readable name for a table or a chart.
    definition
        What the code means and when to apply it. Empty is allowed but a codebook
        without definitions is not a codebook, so :func:`analyse` counts how many
        are missing and reports it.
    """

    id: str
    label: str
    definition: str = ""


@dataclass(frozen=True)
class Codebook:
    """The researcher's codes, loaded from ``codebook.json``.

    Attributes
    ----------
    name
        Optional name for the scheme.
    notes
        Optional free text: the analytic approach, the version, who agreed it.
    codes
        The codes, in file order. Empty in a freshly initialised workspace.
    """

    name: str
    notes: str
    codes: tuple[Code, ...]

    def ids(self) -> tuple[str, ...]:
        """Return the code identifiers in file order."""
        return tuple(code.id for code in self.codes)

    def label_for(self, code_id: str) -> str:
        """Return a code's label, falling back to its identifier."""
        for code in self.codes:
            if code.id == code_id:
                return code.label or code.id
        return code_id


@dataclass(frozen=True)
class TranscriptUnit:
    """One codeable unit of a transcript.

    Attributes
    ----------
    unit_id
        ``<participant>:<index>``, stable while the file is not re-segmented.
    participant_id
        The transcript file's stem. Anonymous by the same construction as the
        quantitative log: it is whatever the researcher named the file, and the
        study collects no real identity anywhere.
    text
        The paragraph itself. Held in memory for segmentation and templating only;
        it is never written to an output file, because a results artifact must not
        become a second copy of an interview.
    """

    unit_id: str
    participant_id: str
    text: str


@dataclass(frozen=True)
class Coding:
    """One coder's decision about one unit.

    Attributes
    ----------
    unit_id, participant_id, coder_id
        Who coded what.
    code_id
        The code applied, or ``None`` for *reviewed and not coded*. The
        distinction is what separates a considered absence from a unit the coder
        never saw, and reliability depends on it.
    """

    unit_id: str
    participant_id: str
    coder_id: str
    code_id: str | None


@dataclass(frozen=True)
class KappaResult:
    """Inter-rater reliability for one code.

    Attributes
    ----------
    code_id, label
        The code.
    kappa
        Cohen's kappa on the binary presence/absence judgements.
    observed_agreement, expected_agreement
        The two terms kappa is built from, reported so the figure can be checked
        by hand and so a high kappa on a rare code is visibly a high-agreement,
        high-chance-agreement case.
    units
        Units both coders reviewed.
    applied_a, applied_b
        How many of those units each coder applied the code to. A code neither
        applied has an undefined kappa reported as ``1.0``; the counts are what
        let a reader see that.
    """

    code_id: str
    label: str
    kappa: float
    observed_agreement: float
    expected_agreement: float
    units: int
    applied_a: int
    applied_b: int


@dataclass(frozen=True)
class ThemeFrequency:
    """How often one code was applied, by the primary coder.

    Attributes
    ----------
    code_id, label
        The code.
    units
        Units it was applied to.
    participants
        Distinct participants whose transcript carries it -- the breadth of a
        theme, which matters more than its raw count in a sample of 15-25.
    """

    code_id: str
    label: str
    units: int
    participants: int


@dataclass(frozen=True)
class QualitativeSummary:
    """Everything the qualitative pass found, or honest zeros.

    Attributes
    ----------
    workspace
        The directory that was read.
    transcripts, units
        How many transcript files and codeable units were found.
    codes
        Size of the codebook.
    codes_without_definition
        How many codes carry no definition.
    coders
        Coder identifiers present in ``codings.csv``, sorted.
    primary_coder
        The coder whose codings the frequencies are counted from, or ``None``.
    frequencies
        One entry per code, in codebook order.
    kappas
        Per-code reliability, empty unless exactly two coders' judgements overlap.
    mean_kappa
        Mean of :attr:`kappas`, or ``nan`` when reliability was not computed.
    reliability_units
        Units both coders reviewed.
    notes
        Generated remarks about what could and could not be computed.
    """

    workspace: Path
    transcripts: int
    units: int
    codes: int
    codes_without_definition: int
    coders: tuple[str, ...]
    primary_coder: str | None
    frequencies: tuple[ThemeFrequency, ...]
    kappas: tuple[KappaResult, ...]
    mean_kappa: float
    reliability_units: int
    notes: tuple[str, ...]


def segment_transcript(text: str, participant_id: str) -> list[TranscriptUnit]:
    r"""Split one transcript into codeable units on blank lines.

    A paragraph is the unit because it is the smallest chunk a reader can code
    without re-reading its neighbours, and because blank-line separation survives
    any editor a researcher might clean a transcript in. Segmentation is
    deterministic and depends on nothing but the text, so re-running it cannot
    silently renumber units under an existing coding sheet.

    Parameters
    ----------
    text
        The transcript file's contents.
    participant_id
        Used to build the unit ids.

    Returns
    -------
    list[TranscriptUnit]
        Units in document order. Empty paragraphs are dropped.

    Examples
    --------
    >>> units = segment_transcript("first turn\n\n\nsecond turn\n", "p-1")
    >>> [(unit.unit_id, unit.text) for unit in units]
    [('p-1:000', 'first turn'), ('p-1:001', 'second turn')]
    """
    units: list[TranscriptUnit] = []
    for block in text.split("\n\n"):
        stripped = block.strip()
        if not stripped:
            continue
        units.append(
            TranscriptUnit(
                unit_id=f"{participant_id}:{len(units):03d}",
                participant_id=participant_id,
                text=stripped,
            )
        )
    return units


def load_transcripts(directory: Path) -> list[TranscriptUnit]:
    """Read every ``.txt`` transcript in ``directory`` and segment it.

    Files are read in sorted name order so unit ids are stable across machines,
    the same reason the Enron sampler enumerates paths sorted (``CHANGELOG.md`` §18).

    Parameters
    ----------
    directory
        The ``transcripts/`` folder. A missing folder yields no units rather than
        raising: a workspace with no interviews yet is a normal state.

    Returns
    -------
    list[TranscriptUnit]
        All units, participant by participant.
    """
    if not directory.is_dir():
        return []
    units: list[TranscriptUnit] = []
    for path in sorted(directory.glob("*.txt")):
        units.extend(segment_transcript(path.read_text(encoding="utf-8"), path.stem))
    return units


def load_codebook(path: Path) -> Codebook:
    """Read ``codebook.json``.

    Parameters
    ----------
    path
        The file to read.

    Returns
    -------
    Codebook
        The codes as written. A missing file yields an empty codebook, since that
        is what an un-started analysis looks like.

    Raises
    ------
    ValueError
        If ``codes`` is not a list, a code has no ``id``, or two codes share one.
        A duplicate id would make a coding row ambiguous and silently merge two
        themes, so it fails loudly rather than being de-duplicated.
    """
    if not path.is_file():
        return Codebook(name="", notes="", codes=())

    payload = json.loads(path.read_text(encoding="utf-8"))
    raw = payload.get("codes", [])
    if not isinstance(raw, list):
        raise ValueError(f"{path}: 'codes' must be a list")

    codes: list[Code] = []
    seen: set[str] = set()
    for entry in raw:
        code_id = str(entry.get("id", "")).strip()
        if not code_id:
            raise ValueError(f"{path}: every code needs a non-empty 'id'")
        if code_id in seen:
            raise ValueError(f"{path}: duplicate code id {code_id!r}")
        seen.add(code_id)
        codes.append(
            Code(
                id=code_id,
                label=str(entry.get("label", "")).strip() or code_id,
                definition=str(entry.get("definition", "")).strip(),
            )
        )
    return Codebook(
        name=str(payload.get("name", "")),
        notes=str(payload.get("notes", "")),
        codes=tuple(codes),
    )


def load_codings(path: Path, codebook: Codebook) -> list[Coding]:
    """Read ``codings.csv``, validating every code against the codebook.

    Parameters
    ----------
    path
        The coding sheet.
    codebook
        The codes a row is allowed to name.

    Returns
    -------
    list[Coding]
        One entry per row, with a blank ``code_id`` preserved as ``None``. A
        missing file yields an empty list.

    Raises
    ------
    ValueError
        If a row names a code the codebook does not define. A typo must not become
        a theme, the same reason ``load_annotated`` re-checks a human's span
        offsets against the text instead of trusting them (``CHANGELOG.md`` §18).
    """
    if not path.is_file():
        return []

    allowed = set(codebook.ids())
    codings: list[Coding] = []
    with path.open(encoding="utf-8", newline="") as handle:
        for number, row in enumerate(csv.DictReader(handle), start=2):
            coder = (row.get("coder_id") or "").strip()
            if not coder:
                continue  # an untouched template row: nobody has reviewed this unit
            code_id = (row.get("code_id") or "").strip() or None
            if code_id is not None and code_id not in allowed:
                raise ValueError(
                    f"{path}:{number}: code {code_id!r} is not in {CODEBOOK_FILE}"
                )
            codings.append(
                Coding(
                    unit_id=(row.get("unit_id") or "").strip(),
                    participant_id=(row.get("participant_id") or "").strip(),
                    coder_id=coder,
                    code_id=code_id,
                )
            )
    return codings


_H = TypeVar("_H", bound=Hashable)


def cohens_kappa(first: Sequence[_H], second: Sequence[_H]) -> float:
    """Return Cohen's kappa for two coders' judgements of the same items.

    Chance-corrected agreement: ``(p_o - p_e) / (1 - p_e)``, where ``p_o`` is the
    proportion of items the coders agreed on and ``p_e`` is the agreement their
    individual label frequencies would produce by chance alone. Kappa is the
    figure a thematic analysis reports because raw agreement flatters a rare code
    -- two coders who both almost never apply a code agree on nearly every unit
    while demonstrating nothing.

    Parameters
    ----------
    first, second
        Equal-length sequences of labels, aligned item by item.

    Returns
    -------
    float
        Kappa. ``1.0`` when the coders agree on everything, ``0.0`` at chance,
        negative below chance. When chance agreement is total -- both coders used
        exactly one label throughout -- kappa is undefined and ``1.0`` is
        returned, which is the only value consistent with the perfect agreement
        that situation implies.

    Raises
    ------
    ValueError
        If the sequences differ in length or are empty.

    Examples
    --------
    The worked 2x2 example: of 50 items the coders agree on 20 as present and 15
    as absent, and disagree on the remaining 15.

    >>> coder_a = ["yes"] * 20 + ["yes"] * 5 + ["no"] * 10 + ["no"] * 15
    >>> coder_b = ["yes"] * 20 + ["no"] * 5 + ["yes"] * 10 + ["no"] * 15
    >>> round(cohens_kappa(coder_a, coder_b), 4)
    0.4

    Raw agreement is 0.70 here, so the chance correction removes two thirds of
    what a naive agreement figure would have claimed.

    >>> cohens_kappa(["a", "b", "a"], ["a", "b", "a"])
    1.0
    """
    if len(first) != len(second):
        raise ValueError("both coders must judge the same number of items")
    if not first:
        raise ValueError("kappa needs at least one item")

    total = len(first)
    observed = sum(1 for a, b in zip(first, second, strict=True) if a == b) / total

    labels = set(first) | set(second)
    expected = sum(
        (sum(1 for value in first if value == label) / total)
        * (sum(1 for value in second if value == label) / total)
        for label in labels
    )
    if expected >= 1.0:
        return 1.0
    return (observed - expected) / (1.0 - expected)


def _reviewed_by(codings: Iterable[Coding], coder: str) -> set[str]:
    """Return the unit ids a coder looked at, coded or not."""
    return {coding.unit_id for coding in codings if coding.coder_id == coder}


def _applied_by(codings: Iterable[Coding], coder: str, code_id: str) -> set[str]:
    """Return the unit ids a coder applied one code to."""
    return {
        coding.unit_id
        for coding in codings
        if coding.coder_id == coder and coding.code_id == code_id
    }


def per_code_kappa(
    codings: Sequence[Coding], codebook: Codebook, coder_a: str, coder_b: str
) -> tuple[tuple[KappaResult, ...], int]:
    """Compute per-code reliability over the units both coders reviewed.

    Thematic coding is multi-label -- a unit can carry several codes -- so a
    single kappa over "the code" is not defined. The standard treatment, used
    here, is one binary kappa per code over the shared units, plus the mean.

    Parameters
    ----------
    codings
        Every coding row.
    codebook
        The codes to report on, in file order.
    coder_a, coder_b
        The two coders to compare.

    Returns
    -------
    tuple[tuple[KappaResult, ...], int]
        One result per code, and the number of units both coders reviewed. An
        empty overlap yields no results rather than a kappa over nothing.
    """
    shared = sorted(_reviewed_by(codings, coder_a) & _reviewed_by(codings, coder_b))
    if not shared:
        return ((), 0)

    results: list[KappaResult] = []
    for code in codebook.codes:
        applied_a = _applied_by(codings, coder_a, code.id)
        applied_b = _applied_by(codings, coder_b, code.id)
        first = [unit in applied_a for unit in shared]
        second = [unit in applied_b for unit in shared]
        agreement = sum(1 for a, b in zip(first, second, strict=True) if a == b) / len(shared)
        expected = _expected_agreement(first, second)
        results.append(
            KappaResult(
                code_id=code.id,
                label=code.label,
                kappa=cohens_kappa(first, second),
                observed_agreement=agreement,
                expected_agreement=expected,
                units=len(shared),
                applied_a=sum(first),
                applied_b=sum(second),
            )
        )
    return (tuple(results), len(shared))


def _expected_agreement(first: Sequence[bool], second: Sequence[bool]) -> float:
    """Chance agreement of two binary judgement vectors."""
    total = len(first)
    rate_a = sum(first) / total
    rate_b = sum(second) / total
    return rate_a * rate_b + (1.0 - rate_a) * (1.0 - rate_b)


def theme_frequencies(
    codings: Sequence[Coding], codebook: Codebook, coder: str
) -> tuple[ThemeFrequency, ...]:
    """Count how often each code was applied, by one coder.

    Frequencies come from a single named coder rather than the union of everyone's
    judgements, because a union would count a code once for a unit two coders
    agreed on and once for a unit only one of them saw, mixing prevalence with
    coding effort. Which coder that is appears in the output.

    Parameters
    ----------
    codings
        Every coding row.
    codebook
        The codes to report, in file order.
    coder
        The primary coder.

    Returns
    -------
    tuple[ThemeFrequency, ...]
        One entry per code, including codes applied to nothing -- a code the
        codebook defines and nobody used is a finding about the codebook.
    """
    frequencies: list[ThemeFrequency] = []
    for code in codebook.codes:
        applied = [
            coding
            for coding in codings
            if coding.coder_id == coder and coding.code_id == code.id
        ]
        frequencies.append(
            ThemeFrequency(
                code_id=code.id,
                label=code.label,
                units=len({coding.unit_id for coding in applied}),
                participants=len({coding.participant_id for coding in applied}),
            )
        )
    return tuple(frequencies)


def analyse(workspace: Path, *, primary_coder: str | None = None) -> QualitativeSummary:
    """Read a workspace and compute everything the coded material supports.

    Every branch that cannot be computed produces a note saying so, so an
    incomplete analysis reads as incomplete rather than as a null result.

    Parameters
    ----------
    workspace
        The directory described in the module docstring.
    primary_coder
        Whose codings the frequencies come from. Defaults to the first coder in
        sorted order, which is stated in the output either way.

    Returns
    -------
    QualitativeSummary
        The counts, frequencies and reliability, with generated notes.
    """
    codebook = load_codebook(workspace / CODEBOOK_FILE)
    units = load_transcripts(workspace / TRANSCRIPTS_DIR)
    codings = load_codings(workspace / CODINGS_FILE, codebook)

    transcripts = len({unit.participant_id for unit in units})
    coders = tuple(sorted({coding.coder_id for coding in codings}))
    notes: list[str] = []

    if not codebook.codes:
        notes.append(
            f"{CODEBOOK_FILE} defines no codes yet, so there are no themes to count. "
            "This helper does not propose codes; a researcher writes them."
        )
    missing_definitions = sum(1 for code in codebook.codes if not code.definition)
    if missing_definitions:
        notes.append(
            f"{missing_definitions} of {len(codebook.codes)} codes have no definition. "
            "An undefined code cannot be applied consistently by a second coder."
        )
    if not units:
        notes.append(
            f"no transcripts found in {TRANSCRIPTS_DIR}/. Real transcripts are "
            "identifiable data and are deliberately not part of this repository."
        )

    chosen = primary_coder if primary_coder is not None else (coders[0] if coders else None)
    if primary_coder is not None and primary_coder not in coders and coders:
        notes.append(
            f"requested primary coder {primary_coder!r} has no rows; "
            f"coders present are {', '.join(coders)}."
        )

    frequencies = (
        theme_frequencies(codings, codebook, chosen) if chosen is not None else ()
    )

    kappas: tuple[KappaResult, ...] = ()
    reliability_units = 0
    if len(coders) == 2 and codebook.codes:
        kappas, reliability_units = per_code_kappa(codings, codebook, coders[0], coders[1])
        if not kappas:
            notes.append(
                f"coders {coders[0]} and {coders[1]} reviewed no unit in common, "
                "so no reliability could be computed."
            )
    elif len(coders) < 2:
        notes.append(
            "inter-rater reliability needs two coders' judgements; "
            f"{len(coders)} coder(s) present in {CODINGS_FILE}."
        )
    else:
        notes.append(
            f"{len(coders)} coders present; Cohen's kappa compares exactly two, "
            "so no reliability was computed. Pick a pair and file their rows separately."
        )

    mean_kappa = (
        sum(result.kappa for result in kappas) / len(kappas) if kappas else float("nan")
    )
    return QualitativeSummary(
        workspace=workspace,
        transcripts=transcripts,
        units=len(units),
        codes=len(codebook.codes),
        codes_without_definition=missing_definitions,
        coders=coders,
        primary_coder=chosen,
        frequencies=frequencies,
        kappas=kappas,
        mean_kappa=mean_kappa,
        reliability_units=reliability_units,
        notes=tuple(notes),
    )


_README = """# Qualitative analysis workspace

Nothing in this folder is generated by the tool except the empty templates. No
codes, themes or transcripts are invented; that is the researcher's work, and the
helper only counts what is written here.

## 1. Transcripts

Put one plain-text file per participant in `transcripts/`, named for the
participant's anonymous id (`p-1234.txt`). Blank lines separate **units** -- the
paragraphs that get coded. Unit ids are `<participant>:<index>` and stay stable
while the file is not re-segmented, so re-splitting a transcript after coding has
started will invalidate the coding sheet.

Transcripts are identifiable human-subjects data. Keep this whole folder outside
version control and inside whatever the study's ethics approval requires.

## 2. Codebook

Write the codes in `codebook.json`:

    {"name": "...", "notes": "...",
     "codes": [{"id": "...", "label": "...", "definition": "..."}]}

An `id` is required and must be unique; a `definition` is what makes a code
applicable by somebody else, and the analysis reports how many are missing.

## 3. Coding sheet

`codings.csv` has one row per (unit, coder, code). Two conventions matter:

* a row whose `code_id` is **blank** means *this coder reviewed this unit and
  applied no code*. File one for every unit a coder works through, or their
  reviewed set is unknown and reliability cannot be computed honestly;
* a unit carrying several codes gets several rows.

Running `--init-qual` pre-fills one blank row per unit with no `coder_id`, which
is ignored on load; fill in a coder and duplicate rows as needed.

## 4. Reliability

With exactly two coder ids present, the analysis reports Cohen's kappa per code
over the units **both** reviewed, plus the mean. Double-coding a subset is normal;
just make sure both coders file blank rows for everything in that subset.

## 5. Run it

    python scripts/analyze_study.py --qual <this folder>
"""

_CODEBOOK_TEMPLATE = {
    "name": "",
    "notes": "",
    "codes": [],
}


def init_workspace(workspace: Path, units: Sequence[TranscriptUnit] = ()) -> list[Path]:
    """Create an empty qualitative workspace, inventing nothing.

    The codebook is written with an empty ``codes`` list and the coding sheet with
    a blank ``coder_id`` and ``code_id`` on every row. There is no example code and
    no sample transcript: a template that suggested themes would put words in the
    researcher's mouth and would make every later frequency partly the tool's.

    Existing files are never overwritten, so re-running this on a workspace with
    real coding in it is safe.

    Parameters
    ----------
    workspace
        Directory to create.
    units
        Transcript units to pre-fill the coding sheet with. Empty when there are
        no transcripts yet, in which case the sheet is a header alone.

    Returns
    -------
    list[pathlib.Path]
        The files written, excluding any that already existed.
    """
    workspace.mkdir(parents=True, exist_ok=True)
    (workspace / TRANSCRIPTS_DIR).mkdir(exist_ok=True)

    written: list[Path] = []

    readme = workspace / "README.md"
    if not readme.exists():
        readme.write_text(_README, encoding="utf-8")
        written.append(readme)

    codebook = workspace / CODEBOOK_FILE
    if not codebook.exists():
        codebook.write_text(json.dumps(_CODEBOOK_TEMPLATE, indent=2) + "\n", encoding="utf-8")
        written.append(codebook)

    codings = workspace / CODINGS_FILE
    if not codings.exists():
        with codings.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(CODING_COLUMNS)
            for unit in units:
                writer.writerow([unit.unit_id, unit.participant_id, "", ""])
        written.append(codings)

    return written
