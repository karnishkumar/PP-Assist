"""Evaluate the trained detector on held-out data and report honestly.

Produces, under ``eval/results/``:

``trained_model_metrics.csv``
    seqeval precision / recall / F1 and support, per entity type and overall
    (micro and macro), on the committed synthetic **test** split -- the same
    held-out set every other evaluation in the project reports on.
``trained_model_f1_by_type.png``
    A per-type F1 bar chart.
``trained_model_generalization_notes.md``
    A generated discussion of where accuracy drops, and -- the point of the file
    -- an honest treatment of the synthetic-to-real generalisation gap.

On the generalisation gap
------------------------
The gap the dissertation most needs is synthetic-training to real-text
performance. Measuring it needs an *annotated* real-text set. The project now
ships the pipeline to build one -- :mod:`ppassist.data_gen.enron_loader` and
``scripts/build_enron_eval.py`` sample, clean and export real Enron emails for
hand annotation -- but building the instrument is not the same as running it: no
human has annotated a set, so the gap stays **unmeasured**. This module does not
invent one. If an annotated real-text JSONL is supplied (``--real-eval``, the
gold file that pipeline's ``finalize`` step writes) it is scored and the per-type
gap reported; otherwise the notes say plainly the gap is unmeasured, and report
instead a *surface-robustness probe* on perturbed synthetic text -- clearly
labelled as synthetic and not a substitute for real data.

Module boundary
--------------
This lives in ``ppassist`` and therefore must not import ``eval``; its CSV and
figure writers are small and self-contained rather than reusing
:mod:`eval.report`. seqeval, matplotlib and the model backends import lazily.
"""

from __future__ import annotations

import argparse
import csv
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ppassist.config import PROJECT_ROOT, get_settings
from ppassist.model_training.labels import id2label, label2id
from ppassist.model_training.prepare_data import (
    DEFAULT_TEST_PATH,
    TaggedExample,
    align_labels,
    load_tagged_jsonl,
    perturb_examples,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from matplotlib.figure import Figure

__all__ = ["build_arg_parser", "evaluate_examples", "main", "run"]

DEFAULT_RESULTS_DIR: Path = PROJECT_ROOT / "eval" / "results"
"""Where the CSV, figure and notes are written, beside the other evaluations."""

PERTURB_SEED = 20_240

_METRIC_FIELDS = ("precision", "recall", "f1", "support")


def _load_model(model_path: Path) -> tuple[Any, Any]:
    """Load the tokenizer and model, raising a clear error if absent."""
    if not (model_path / "config.json").is_file():
        msg = (
            f"No trained model at {model_path}. Train one with "
            "`python -m ppassist.model_training.train` first."
        )
        raise FileNotFoundError(msg)
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(model_path), use_fast=True)
    model = AutoModelForTokenClassification.from_pretrained(str(model_path))
    model.eval()
    return tokenizer, model


def _predict_tags(
    tokenizer: Any,  # noqa: ANN401
    model: Any,  # noqa: ANN401
    examples: Sequence[TaggedExample],
    max_length: int,
) -> tuple[list[list[str]], list[list[str]]]:
    """Return aligned gold and predicted BIO tag sequences for seqeval.

    Gold tags come from :func:`~ppassist.model_training.prepare_data.align_labels`
    and predicted tags from the model's first-sub-token argmax; positions the
    loss ignored (gold ``-100``) are dropped from both, so the model is scored on
    exactly the tokens it was trained on.
    """
    import torch

    true_tags: list[list[str]] = []
    pred_tags: list[list[str]] = []
    for example in examples:
        encoding = tokenizer(
            example.text,
            return_offsets_mapping=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        with torch.no_grad():
            logits = model(
                input_ids=encoding["input_ids"],
                attention_mask=encoding["attention_mask"],
            ).logits[0]
        predicted_ids = logits.argmax(dim=-1).tolist()
        gold_ids = align_labels(
            encoding["offset_mapping"][0].tolist(),
            encoding.word_ids(0),
            example.spans,
            label2id,
        )
        row_true: list[str] = []
        row_pred: list[str] = []
        for token_index, gold in enumerate(gold_ids):
            if gold == -100:
                continue
            row_true.append(id2label[gold])
            row_pred.append(id2label.get(int(predicted_ids[token_index]), "O"))
        true_tags.append(row_true)
        pred_tags.append(row_pred)
    return true_tags, pred_tags


def evaluate_examples(
    tokenizer: Any,  # noqa: ANN401
    model: Any,  # noqa: ANN401
    examples: Sequence[TaggedExample],
    *,
    max_length: int = 128,
) -> dict[str, dict[str, float]]:
    """Compute per-type and overall seqeval metrics for a set of examples.

    Returns
    -------
    dict[str, dict[str, float]]
        Keyed by entity type and by ``micro avg`` / ``macro avg`` /
        ``weighted avg``, each a dict with ``precision``, ``recall``, ``f1`` and
        ``support``.
    """
    from seqeval.metrics import classification_report

    true_tags, pred_tags = _predict_tags(tokenizer, model, examples, max_length)
    report: dict[str, dict[str, float]] = classification_report(
        true_tags, pred_tags, output_dict=True, zero_division=0
    )
    # Normalise seqeval's key names to ours.
    normalised: dict[str, dict[str, float]] = {}
    for key, values in report.items():
        normalised[key] = {
            "precision": float(values.get("precision", 0.0)),
            "recall": float(values.get("recall", 0.0)),
            "f1": float(values.get("f1-score", 0.0)),
            "support": float(values.get("support", 0.0)),
        }
    return normalised


def _write_metrics_csv(path: Path, metrics: dict[str, dict[str, float]]) -> None:
    """Write per-type and overall metrics as a deterministic CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    entity_rows = sorted(k for k in metrics if not k.endswith("avg"))
    average_rows = [k for k in ("micro avg", "macro avg", "weighted avg") if k in metrics]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["entity_type", *_METRIC_FIELDS])
        for key in [*entity_rows, *average_rows]:
            values = metrics[key]
            writer.writerow(
                [
                    key,
                    f"{values['precision']:.4f}",
                    f"{values['recall']:.4f}",
                    f"{values['f1']:.4f}",
                    f"{int(values['support'])}",
                ]
            )


def _f1_by_type_figure(metrics: dict[str, dict[str, float]]) -> Figure:
    """Build a per-type F1 bar chart."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    entity_types = sorted(k for k in metrics if not k.endswith("avg"))
    scores = [metrics[k]["f1"] for k in entity_types]

    figure, axes = plt.subplots(figsize=(11.0, 5.2))
    axes.bar(entity_types, scores, color="#4C72B0")
    axes.set_ylim(0.0, 1.12)
    axes.set_ylabel("seqeval F1 (entity-level)")
    axes.set_title("Trained detector: F1 by entity type (synthetic test split)")
    # The scores here are nearly all 1.000, so a bare bar carries no information;
    # the two that are not (CREDIT_CARD, PHONE) are the point of the chart.
    for position, score in enumerate(scores):
        axes.text(position, score + 0.015, f"{score:.2f}", ha="center", fontsize=8)
    # rotation_mode="anchor" is load-bearing: without it matplotlib rotates each
    # label about its centre and then right-aligns the bounding box, which slides
    # the long type names sideways until they overlap their neighbours.
    axes.set_xticks(range(len(entity_types)))
    axes.set_xticklabels(
        entity_types, rotation=60, ha="right", rotation_mode="anchor", fontsize=9
    )
    figure.tight_layout()
    return figure


def _save_figure(figure: Figure, path: Path) -> None:
    """Save a figure with matplotlib's embedded metadata stripped."""
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=120, metadata={"Software": None, "Creation Time": None})
    import matplotlib.pyplot as plt

    plt.close(figure)


def _lowest_f1(metrics: dict[str, dict[str, float]], count: int = 4) -> list[tuple[str, float]]:
    """Return the ``count`` entity types with the lowest F1, with support > 0."""
    present = [
        (k, v["f1"]) for k, v in metrics.items() if not k.endswith("avg") and v["support"] > 0
    ]
    return sorted(present, key=lambda pair: pair[1])[:count]


def _generalization_notes(
    synthetic: dict[str, dict[str, float]],
    perturbed: dict[str, dict[str, float]],
    real: dict[str, dict[str, float]] | None,
    real_path: Path | None,
) -> str:
    """Compose the honest generalisation-gap discussion."""
    micro = synthetic.get("micro avg", {})
    lines = [
        "# Trained detector — generalisation notes",
        "",
        "Generated by `python -m ppassist.model_training.evaluate_model`. All",
        "metrics are entity-level seqeval on the model's first-sub-token",
        "predictions. **Synthetic corpus caveat:** every figure below on the",
        "synthetic splits is measured on Faker-generated, template-derived text.",
        "It is not evidence of real-world performance.",
        "",
        "## Synthetic test split (held-out)",
        "",
        f"- Overall micro F1 **{micro.get('f1', 0.0):.3f}** "
        f"(P {micro.get('precision', 0.0):.3f}, R {micro.get('recall', 0.0):.3f}).",
        f"- Macro F1 **{synthetic.get('macro avg', {}).get('f1', 0.0):.3f}**.",
    ]
    lowest = _lowest_f1(synthetic)
    if lowest:
        drops = ", ".join(f"`{name}` ({score:.3f})" for name, score in lowest)
        lines += ["", f"Lowest-F1 types (where it drops): {drops}."]

    perturbed_micro = perturbed.get("micro avg", {})
    delta = perturbed_micro.get("f1", 0.0) - micro.get("f1", 0.0)
    lines += [
        "",
        "## Surface-robustness probe (perturbed synthetic — NOT real text)",
        "",
        "The held-out test examples were lower-cased, shifted off the sentence",
        "start, and concatenated with a neighbour (offsets preserved). This",
        "measures brittleness to surface form, *not* the synthetic-to-real gap:",
        "the model was trained with these same perturbations, so a small drop",
        "shows the augmentation worked, not that it generalises to real data.",
        "",
        f"- Perturbed micro F1 **{perturbed_micro.get('f1', 0.0):.3f}** "
        f"(Δ {delta:+.3f} vs clean synthetic).",
    ]

    lines += ["", "## Synthetic → real generalisation gap"]
    if real is not None and real_path is not None:
        real_micro = real.get("micro avg", {})
        real_delta = real_micro.get("f1", 0.0) - micro.get("f1", 0.0)
        lines += [
            "",
            f"Measured against the supplied real-text set `{real_path}`.",
            "",
            f"- Real-text micro F1 **{real_micro.get('f1', 0.0):.3f}** "
            f"(Δ {real_delta:+.3f} vs synthetic test).",
            "",
            "Per-type F1, synthetic vs real (types present in both):",
            "",
            "| Entity type | Synthetic F1 | Real F1 | Δ |",
            "| --- | ---: | ---: | ---: |",
        ]
        for entity_type in sorted(k for k in synthetic if not k.endswith("avg")):
            if entity_type in real:
                syn_f1 = synthetic[entity_type]["f1"]
                real_f1 = real[entity_type]["f1"]
                lines.append(
                    f"| `{entity_type}` | {syn_f1:.3f} | {real_f1:.3f} | {real_f1 - syn_f1:+.3f} |"
                )
    else:
        lines += [
            "",
            "**Unmeasured.** No annotated real-text evaluation set exists in this",
            "project *yet*. The pipeline to build one now ships --",
            "`ppassist.data_gen.enron_loader` and `scripts/build_enron_eval.py`",
            "sample, clean and export real Enron emails for hand annotation -- but",
            "no human has annotated a set, so the gap remains future work rather",
            "than a number. Machine-suggested candidate labels cannot serve as",
            "ground truth for the detector under test (labelling circularity), so",
            "the labels must be human-confirmed. Rather than fabricate a figure,",
            "this evaluation reports the gap as unmeasured. To measure it: build",
            "and hand-annotate the Enron subset, run `build_enron_eval.py finalize`",
            "to write a gold JSONL, then pass it here via `--real-eval PATH`. See",
            "`docs/limitations.md`.",
        ]
    lines.append("")
    return "\n".join(lines)


def run(
    *,
    model_path: Path | None = None,
    test_path: Path | None = None,
    real_eval_path: Path | None = None,
    directory: Path | None = None,
    max_length: int = 128,
) -> dict[str, Any]:
    """Evaluate the trained model and write the CSV, figure and notes.

    Parameters
    ----------
    model_path
        Trained-model directory; defaults to the configured path.
    test_path
        Held-out test JSONL; defaults to the committed synthetic test split.
    real_eval_path
        Optional annotated real-text JSONL. When given, the synthetic-to-real
        gap is measured; when absent, it is reported as unmeasured.
    directory
        Output directory; defaults to ``eval/results/``.
    max_length
        Tokenizer truncation length.

    Returns
    -------
    dict[str, Any]
        The synthetic metrics plus the paths written.
    """
    resolved_model = get_settings().trained_model_path if model_path is None else model_path
    resolved_test = DEFAULT_TEST_PATH if test_path is None else test_path
    out_dir = DEFAULT_RESULTS_DIR if directory is None else directory

    tokenizer, model = _load_model(resolved_model)

    test_examples = load_tagged_jsonl(resolved_test)
    synthetic = evaluate_examples(tokenizer, model, test_examples, max_length=max_length)

    perturbed_examples = perturb_examples(test_examples, seed=PERTURB_SEED)
    perturbed = evaluate_examples(tokenizer, model, perturbed_examples, max_length=max_length)

    real: dict[str, dict[str, float]] | None = None
    if real_eval_path is not None:
        real_examples = load_tagged_jsonl(real_eval_path)
        real = evaluate_examples(tokenizer, model, real_examples, max_length=max_length)

    metrics_path = out_dir / "trained_model_metrics.csv"
    figure_path = out_dir / "trained_model_f1_by_type.png"
    notes_path = out_dir / "trained_model_generalization_notes.md"

    _write_metrics_csv(metrics_path, synthetic)
    _save_figure(_f1_by_type_figure(synthetic), figure_path)
    notes_path.write_text(
        _generalization_notes(synthetic, perturbed, real, real_eval_path), encoding="utf-8"
    )

    return {
        "synthetic": synthetic,
        "perturbed": perturbed,
        "real": real,
        "metrics_csv": str(metrics_path),
        "figure": str(figure_path),
        "notes": str(notes_path),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct the command-line parser."""
    parser = argparse.ArgumentParser(
        prog="python -m ppassist.model_training.evaluate_model",
        description="Evaluate the trained sensitive-span detector on held-out data.",
    )
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--test-path", type=Path, default=None)
    parser.add_argument(
        "--real-eval",
        type=Path,
        default=None,
        help="optional annotated real-text JSONL for the synthetic->real gap",
    )
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--max-length", type=int, default=128)
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: evaluate and print a short summary."""
    args = build_arg_parser().parse_args(argv)
    result = run(
        model_path=args.model_path,
        test_path=args.test_path,
        real_eval_path=args.real_eval,
        directory=args.out_dir,
        max_length=args.max_length,
    )
    micro = result["synthetic"].get("micro avg", {})
    print(
        "synthetic test micro: "
        f"P={micro.get('precision', 0.0):.3f} "
        f"R={micro.get('recall', 0.0):.3f} "
        f"F1={micro.get('f1', 0.0):.3f}"
    )
    print(f"metrics -> {result['metrics_csv']}")
    print(f"figure  -> {result['figure']}")
    print(f"notes   -> {result['notes']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
