"""Build the real-text (Enron) evaluation sets, and finalize human annotations.

This is the wiring layer that :mod:`ppassist.data_gen.enron_loader` deliberately
does not contain: it is allowed to import :mod:`ppassist.detection`, so it is
where the detector-backed candidate pre-fill lives. The loader stays free of any
dependency on the detector under evaluation (``CHANGELOG.md`` §2).

Run from the repository root.

Build the two products from a local corpus copy::

    python scripts/build_enron_eval.py build --corpus-path /path/to/maildir

    # outputs, under --out-dir (default data/enron/, git-ignored):
    #   enron_unlabelled.jsonl          product (a): cleaned real bodies, no labels
    #   enron_annotation_template.jsonl product (b): a subset with EMPTY human spans
    #                                   and machine-suggested candidate_spans
    #   ANNOTATE.md                     instructions for the human annotator

Once a human has filled in the template's ``spans`` and set ``annotated: true``,
convert it to a standard-schema gold file the eval harness reads unchanged::

    python scripts/build_enron_eval.py finalize data/enron/enron_annotation_template.jsonl

    # output: data/enron/enron_gold.jsonl  ({"id","text","spans","gold_risk"})

Honesty
-------
This script fabricates **no** annotations. ``build`` writes candidate spans (a
convenience the annotator overrides) and leaves every human ``spans`` list empty;
``finalize`` reads only the human-confirmed spans. Until a human annotates the
template, ``finalize`` yields nothing and the synthetic-to-real gap stays
unmeasured -- which is the honest state, not a gap to be filled with guesses.

The corpus is real personal correspondence: acquire it explicitly
(``ppassist.data_gen.enron_loader.download_enron``), keep every derived file
local (all outputs are git-ignored), and use the annotated set for evaluation
only. See the module docstring of :mod:`ppassist.data_gen.enron_loader`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ppassist.config import DetectorMode, get_settings
from ppassist.data_gen.build_dataset import write_jsonl
from ppassist.data_gen.enron_loader import (
    AnnotationItem,
    CandidateProvider,
    CandidateSpan,
    EnronDocument,
    build_annotation_template,
    load_annotated,
    sample_documents,
    write_annotation_template,
    write_documents,
)
from ppassist.detection import default_detectors, detect

__all__ = [
    "build_parser",
    "detector_candidate_provider",
    "main",
    "run_build",
    "run_finalize",
]

DEFAULT_OUT_DIR = Path("data/enron")
DEFAULT_SAMPLE = 300
DEFAULT_ANNOTATE = 120

UNLABELLED_NAME = "enron_unlabelled.jsonl"
TEMPLATE_NAME = "enron_annotation_template.jsonl"
GOLD_NAME = "enron_gold.jsonl"
INSTRUCTIONS_NAME = "ANNOTATE.md"


def detector_candidate_provider(mode: DetectorMode) -> CandidateProvider:
    """Return a candidate-span provider backed by the current detector.

    Building the detector stack once and closing over it avoids re-loading
    spaCy/Presidio for every email. The returned callable maps each detected
    :class:`~ppassist.types.Span` to a :class:`CandidateSpan`, carrying the
    detector's open-vocabulary label through unchanged so the annotator sees
    exactly what the engine proposed.

    Parameters
    ----------
    mode
        Which detection stack proposes candidates. The semantic layer is never
        included -- it would send real email bodies to a provider.

    Returns
    -------
    Callable[[str], list[CandidateSpan]]
        A provider for :func:`build_annotation_template`.
    """
    layers = default_detectors(use_semantic=False, mode=mode)

    def provide(text: str) -> list[CandidateSpan]:
        result = detect(text, detectors=layers)
        return [
            CandidateSpan(
                start=span.start,
                end=span.end,
                entity_type=span.entity_type,
                value=span.text,
                detector=span.detector,
                confidence=span.confidence,
            )
            for span in result.spans
        ]

    return provide


def _write_instructions(path: Path, template_name: str, count: int) -> None:
    """Write annotator instructions beside the template."""
    lines = [
        "# Annotating the Enron evaluation subset",
        "",
        f"`{template_name}` holds **{count}** real Enron email bodies to label. Each",
        "line is one JSON object with two span lists kept deliberately apart:",
        "",
        "- `candidate_spans` — **machine suggestions** from the current detector.",
        "  They are a starting point to save you time. Do **not** trust them.",
        "- `spans` — **your confirmed labels**. Empty to begin with. This is the",
        "  only field that becomes ground truth.",
        "",
        "## How to annotate",
        "",
        "For each item you review:",
        "",
        "1. Read `text`. Mark every sensitive value using half-open character",
        "   offsets: `text[start:end]` must equal `value` exactly.",
        "2. Use these entity types only (the closed gold vocabulary):",
        "   `PERSON, EMAIL, PHONE, CREDIT_CARD, UK_NI_NUMBER, IBAN, ADDRESS,`",
        "   `DATE_OF_BIRTH, MEDICAL_CONDITION, FINANCIAL_AMOUNT, IP_ADDRESS,`",
        "   `PASSPORT, ORG`.",
        "3. Copy any `candidate_spans` you agree with into `spans` (correcting",
        "   offsets/types as needed); add ones the detector missed; drop wrong ones.",
        "4. Set `\"annotated\": true` on every item you have finished — including",
        "   items with **no** sensitive values (an empty but annotated item is a",
        "   valid clean example). Items left `\"annotated\": false` are ignored.",
        "",
        "## Then finalize",
        "",
        "```",
        f"python scripts/build_enron_eval.py finalize {Path('data/enron') / template_name}",
        "```",
        "",
        "This reads only your confirmed `spans`, computes `gold_risk` from the",
        "rubric, and writes a standard-schema gold file the evaluation harness",
        "reads unchanged. `candidate_spans` are ignored at this step.",
        "",
        "## Ethics",
        "",
        "This is real correspondence from people who did not consent to its",
        "release. Keep these files on this machine (they are git-ignored), use the",
        "labelled set for evaluation only, and do not redistribute derived files",
        "without assessing residual re-identification risk.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def run_build(args: argparse.Namespace) -> int:
    """Sample the unlabelled set and export the annotation template."""
    settings = get_settings()
    corpus_path: Path | None = args.corpus_path or settings.enron_corpus_path
    if corpus_path is None:
        print(
            "error: no corpus path. Pass --corpus-path /path/to/maildir or set "
            "ENRON_CORPUS_PATH. Acquire the corpus explicitly with "
            "ppassist.data_gen.enron_loader.download_enron; it is never fetched "
            "implicitly.",
            file=sys.stderr,
        )
        return 2
    if args.annotate > args.sample:
        print("error: --annotate must not exceed --sample", file=sys.stderr)
        return 2

    seed = settings.seed if args.seed is None else args.seed
    documents = sample_documents(
        corpus_path,
        args.sample,
        seed=seed,
        min_chars=args.min_chars,
        max_chars=args.max_chars,
    )
    if not documents:
        print(
            f"error: no messages in {corpus_path} passed the length filter "
            f"[{args.min_chars}, {args.max_chars}]",
            file=sys.stderr,
        )
        return 1

    out_dir: Path = args.out_dir
    unlabelled_path = out_dir / UNLABELLED_NAME
    write_documents(documents, unlabelled_path)

    subset: list[EnronDocument] = documents[: args.annotate]
    provider = None if args.no_candidates else detector_candidate_provider(args.detector_mode)
    template: list[AnnotationItem] = build_annotation_template(subset, provider)
    template_path = out_dir / TEMPLATE_NAME
    write_annotation_template(template, template_path)
    _write_instructions(out_dir / INSTRUCTIONS_NAME, TEMPLATE_NAME, len(subset))

    candidate_total = sum(len(item.candidate_spans) for item in template)
    print(f"corpus        : {corpus_path}")
    print(f"seed          : {seed}")
    print(f"unlabelled    : {len(documents):>4} bodies -> {unlabelled_path}")
    print(f"to annotate   : {len(subset):>4} bodies -> {template_path}")
    if args.no_candidates:
        print("candidates    : none (--no-candidates)")
    else:
        print(
            f"candidates    : {candidate_total} machine suggestions "
            f"({args.detector_mode.value}); human spans left EMPTY"
        )
    print(f"instructions  : {out_dir / INSTRUCTIONS_NAME}")
    print("annotations   : none written -- fill in the template by hand, then `finalize`")
    return 0


def run_finalize(args: argparse.Namespace) -> int:
    """Convert a human-completed annotation file to a standard-schema gold set."""
    annotated_path: Path = args.annotated_file
    if not annotated_path.exists():
        print(f"error: {annotated_path} not found", file=sys.stderr)
        return 2

    examples = load_annotated(annotated_path)
    if not examples:
        print(
            f"error: {annotated_path} has no items marked \"annotated\": true. "
            "Nothing to finalize -- the synthetic-to-real gap stays unmeasured "
            "until the template is annotated by hand.",
            file=sys.stderr,
        )
        return 1

    out_path: Path = args.out
    write_jsonl(examples, out_path)

    labelled = sum(1 for example in examples if example.spans)
    spans = sum(len(example.spans) for example in examples)
    risks = [example.gold_risk for example in examples]
    print(f"annotated in  : {annotated_path}")
    print(f"examples      : {len(examples)} ({labelled} with spans, "
          f"{len(examples) - labelled} clean)")
    print(f"labelled spans: {spans}")
    print(f"gold risk     : min {min(risks):.1f}, mean {sum(risks) / len(risks):.1f}, "
          f"max {max(risks):.1f}")
    print(f"gold file     : {out_path}")
    print(
        "point the eval harness at it, e.g. "
        f"`from eval.corpus import load_split; load_split(Path('{out_path}'))`"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Construct the command-line argument parser."""
    parser = argparse.ArgumentParser(
        prog="python scripts/build_enron_eval.py",
        description="Build real-text (Enron) evaluation sets and finalize annotations.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build", help="sample unlabelled text and export an annotation template")
    build.add_argument(
        "--corpus-path",
        type=Path,
        default=None,
        help="local extracted Enron maildir; defaults to ENRON_CORPUS_PATH",
    )
    build.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="output directory")
    build.add_argument(
        "--sample", type=int, default=DEFAULT_SAMPLE, help="unlabelled documents to draw"
    )
    build.add_argument(
        "--annotate",
        type=int,
        default=DEFAULT_ANNOTATE,
        help="subset size exported for hand annotation",
    )
    build.add_argument(
        "--seed", type=int, default=None, help="sampling seed; defaults to the configured SEED"
    )
    build.add_argument(
        "--detector-mode",
        type=DetectorMode,
        choices=list(DetectorMode),
        default=DetectorMode.PRESIDIO,
        help="detection stack that proposes candidate spans",
    )
    build.add_argument("--min-chars", type=int, default=80, help="shortest cleaned body accepted")
    build.add_argument("--max-chars", type=int, default=4000, help="longest cleaned body accepted")
    build.add_argument(
        "--no-candidates",
        action="store_true",
        help="do not pre-fill machine-suggested spans",
    )
    build.set_defaults(func=run_build)

    finalize = sub.add_parser(
        "finalize", help="convert a hand-annotated template to a standard-schema gold file"
    )
    finalize.add_argument("annotated_file", type=Path, help="the human-completed annotation JSONL")
    finalize.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_DIR / GOLD_NAME,
        help="destination gold JSONL",
    )
    finalize.set_defaults(func=run_finalize)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point.

    Parameters
    ----------
    argv
        Command-line arguments; defaults to ``sys.argv[1:]``.

    Returns
    -------
    int
        Process exit code, ``0`` on success.
    """
    args = build_parser().parse_args(argv)
    result: int = args.func(args)
    return result


if __name__ == "__main__":
    raise SystemExit(main())
