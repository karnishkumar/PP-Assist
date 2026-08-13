"""Fine-tune a compact token classifier to detect sensitive spans.

Trains ``roberta-base`` (the default) into a BIO tagger over the thirteen gold
entity types, with the HuggingFace :class:`~transformers.Trainer`. Validation
seqeval F1 is computed every epoch, the run early-stops on it, and the best
checkpoint -- model, tokenizer and label map -- is written to disk for
:mod:`ppassist.detection.trained_ner` to serve.

Why a small model
-----------------
The learned component only has to *locate* sensitive spans; the heavy semantic
work stays with the generative model reached over the network. ``roberta-base``
is 125M parameters, fine-tunes in minutes on a laptop, and -- unlike a
SentencePiece model such as ``deberta-v3-small`` -- has a byte-level tokenizer
whose character offset mapping is exact, which the BIO alignment in
:mod:`ppassist.model_training.prepare_data` depends on.

Determinism, honestly
--------------------
:func:`transformers.set_seed` and the training-argument seeds fix Python, NumPy
and Torch RNG, so a CPU run reproduces. This is the one component whose output is
**not** guaranteed byte-identical across machines: GPU/MPS kernels and BLAS
threading introduce float non-determinism no seed removes. Training defaults to
CPU for that reason; ``--use-mps`` trades reproducibility for speed and is what
the committed metrics were produced with (recorded alongside them).

Offline and opt-in
-----------------
This module imports ``torch``/``transformers``/``datasets``/``seqeval`` lazily,
inside :func:`train`, so importing it costs nothing and needs none of the
training extras. Running it needs them (``requirements-train.txt``) and, for a
pretrained base model, one download of the base weights -- the only network step
in the project's training path, and never taken by the test suite, which trains
a tiny randomly-initialised model instead.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ppassist.config import get_settings
from ppassist.model_training.labels import LABELS, id2label, label2id
from ppassist.model_training.prepare_data import build_dataset_dict

if TYPE_CHECKING:  # pragma: no cover - typing only
    from transformers import EvalPrediction

__all__ = ["TrainConfig", "build_arg_parser", "main", "seqeval_metrics", "train"]

DEFAULT_MODEL_NAME = "roberta-base"
"""Default base model. Byte-level tokenizer -> exact offsets; see the module docstring."""


@dataclass
class TrainConfig:
    """Everything that determines a training run.

    Every field is a CLI flag (:func:`build_arg_parser`) and every field is
    recorded in the run's ``train_config.json`` beside the saved model, so a
    checkpoint carries the configuration that produced it. The defaults are a
    deliberately modest **short run** sized to finish on a CPU in a few minutes
    (they reproduce the metrics in ``CHANGELOG.md`` §17); raise ``epochs`` and
    ``train_size`` on faster hardware.

    Attributes
    ----------
    model_name
        Base model id (a HuggingFace name or a local path).
    epochs, learning_rate, batch_size, weight_decay, warmup_ratio
        Standard optimisation hyper-parameters.
    train_size, val_size
        Base example counts for the generated splits.
    adversarial_ratio
        Fraction of extra adversarial training variants.
    max_length
        Tokenizer truncation length.
    patience
        Early-stopping patience, in epochs of no validation-F1 improvement.
    seed
        Global seed; defaults to the configured ``SEED``.
    output_dir
        Where the best model, tokenizer and label map are written.
    run_dir
        Where Trainer checkpoints and logs go during the run.
    use_mps
        Use the Apple MPS backend if available (faster, non-deterministic).
    """

    model_name: str = DEFAULT_MODEL_NAME
    epochs: float = 2.0
    learning_rate: float = 3e-5
    batch_size: int = 8
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    train_size: int = 500
    val_size: int = 120
    adversarial_ratio: float = 0.3
    max_length: int = 128
    patience: int = 2
    seed: int = field(default_factory=lambda: get_settings().seed)
    output_dir: Path = field(default_factory=lambda: get_settings().trained_model_path)
    run_dir: Path = field(default_factory=lambda: get_settings().trained_model_path.parent / "runs")
    use_mps: bool = False


def seqeval_metrics(
    predictions: np.ndarray,
    label_ids: np.ndarray,
    label_names: Sequence[str] = LABELS,
) -> dict[str, float]:
    """Compute overall seqeval precision / recall / F1 for a batch of sequences.

    Parameters
    ----------
    predictions
        Predicted label ids, shape ``(n_sequences, seq_len)`` (already argmaxed).
    label_ids
        Gold label ids of the same shape, with ``-100`` at positions the loss
        ignored (special tokens and non-first sub-tokens).
    label_names
        Index-to-tag list, defaulting to :data:`ppassist.model_training.labels.LABELS`.

    Returns
    -------
    dict[str, float]
        ``precision``, ``recall`` and ``f1``, entity-level per seqeval's
        default (a span counts only when its whole extent and type match).

    Notes
    -----
    Positions where the gold id is ``-100`` are dropped from both sequences, so
    the model is scored on exactly the tokens it was trained on.
    """
    from seqeval.metrics import f1_score, precision_score, recall_score

    true_tags: list[list[str]] = []
    pred_tags: list[list[str]] = []
    for prediction_row, label_row in zip(predictions, label_ids, strict=True):
        row_true: list[str] = []
        row_pred: list[str] = []
        for predicted, gold in zip(prediction_row, label_row, strict=True):
            if gold == -100:
                continue
            row_true.append(label_names[int(gold)])
            row_pred.append(label_names[int(predicted)])
        true_tags.append(row_true)
        pred_tags.append(row_pred)

    return {
        "precision": float(precision_score(true_tags, pred_tags, zero_division=0)),
        "recall": float(recall_score(true_tags, pred_tags, zero_division=0)),
        "f1": float(f1_score(true_tags, pred_tags, zero_division=0)),
    }


def _compute_metrics(eval_prediction: EvalPrediction) -> dict[str, float]:
    """Trainer ``compute_metrics`` hook: argmax logits, then seqeval."""
    logits = eval_prediction.predictions
    if isinstance(logits, tuple):
        logits = logits[0]
    predictions = np.argmax(np.asarray(logits), axis=-1)
    return seqeval_metrics(predictions, np.asarray(eval_prediction.label_ids))


def train(config: TrainConfig) -> dict[str, Any]:
    """Run one training job end to end and save the best model.

    Parameters
    ----------
    config
        The run configuration; see :class:`TrainConfig`.

    Returns
    -------
    dict[str, Any]
        A summary: the best validation metrics, the epoch reached, the output
        directory, the base model and the device used. Also written to
        ``training_summary.json`` in ``output_dir``.

    Notes
    -----
    The label map is fixed by :mod:`ppassist.model_training.labels` and written
    both into the model config (``id2label`` / ``label2id``) and, redundantly, to
    ``label_map.json``, so the served model can never disagree with the ids it
    was trained under.
    """
    from transformers import (
        AutoModelForTokenClassification,
        AutoTokenizer,
        DataCollatorForTokenClassification,
        EarlyStoppingCallback,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    set_seed(config.seed)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    config.run_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(config.model_name, use_fast=True)
    if not tokenizer.is_fast:  # pragma: no cover - guards a misconfigured base model
        msg = (
            f"{config.model_name!r} has no fast tokenizer; BIO alignment needs the "
            "offset mapping only a fast tokenizer provides. Choose a model such as "
            "roberta-base."
        )
        raise ValueError(msg)

    dataset = build_dataset_dict(
        tokenizer,
        train_size=config.train_size,
        val_size=config.val_size,
        seed=config.seed,
        max_length=config.max_length,
        adversarial_ratio=config.adversarial_ratio,
    )

    model = AutoModelForTokenClassification.from_pretrained(
        config.model_name,
        num_labels=len(LABELS),
        id2label=id2label,
        label2id=label2id,
    )

    arguments = TrainingArguments(
        output_dir=str(config.run_dir),
        num_train_epochs=config.epochs,
        learning_rate=config.learning_rate,
        per_device_train_batch_size=config.batch_size,
        per_device_eval_batch_size=config.batch_size,
        weight_decay=config.weight_decay,
        warmup_ratio=config.warmup_ratio,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        save_total_limit=1,
        seed=config.seed,
        data_seed=config.seed,
        report_to=[],
        use_cpu=not (config.use_mps and _mps_available()),
        disable_tqdm=False,
    )

    trainer = Trainer(
        model=model,
        args=arguments,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        data_collator=DataCollatorForTokenClassification(tokenizer),
        processing_class=tokenizer,
        compute_metrics=_compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=config.patience)],
    )

    trainer.train()

    # Persist the best model, its tokenizer and the label map together.
    trainer.save_model(str(config.output_dir))
    tokenizer.save_pretrained(str(config.output_dir))
    (config.output_dir / "label_map.json").write_text(
        json.dumps({"labels": list(LABELS), "label2id": label2id}, indent=2),
        encoding="utf-8",
    )

    best_metrics = trainer.evaluate()
    summary: dict[str, Any] = {
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "base_model": config.model_name,
        "device": "mps" if (config.use_mps and _mps_available()) else "cpu",
        "num_labels": len(LABELS),
        "best_validation": {
            key.removeprefix("eval_"): value
            for key, value in best_metrics.items()
            if key.startswith("eval_")
        },
        "epochs_run": trainer.state.epoch,
        "output_dir": str(config.output_dir),
        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(config).items()},
    }
    (config.output_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (config.output_dir / "train_config.json").write_text(
        json.dumps(summary["config"], indent=2), encoding="utf-8"
    )
    return summary


def _mps_available() -> bool:
    """Return whether the Apple MPS backend is usable, importing torch lazily."""
    try:
        import torch

        return bool(torch.backends.mps.is_available())
    except Exception:  # noqa: BLE001 - absence or any probe failure means "no"
        return False


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct the command-line parser mirroring :class:`TrainConfig`."""
    defaults = TrainConfig()
    parser = argparse.ArgumentParser(
        prog="python -m ppassist.model_training.train",
        description="Fine-tune a token classifier to detect sensitive spans.",
    )
    parser.add_argument("--model-name", default=defaults.model_name)
    parser.add_argument("--epochs", type=float, default=defaults.epochs)
    parser.add_argument("--learning-rate", type=float, default=defaults.learning_rate)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--train-size", type=int, default=defaults.train_size)
    parser.add_argument("--val-size", type=int, default=defaults.val_size)
    parser.add_argument("--adversarial-ratio", type=float, default=defaults.adversarial_ratio)
    parser.add_argument("--max-length", type=int, default=defaults.max_length)
    parser.add_argument("--patience", type=int, default=defaults.patience)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--output-dir", type=Path, default=defaults.output_dir)
    parser.add_argument("--run-dir", type=Path, default=defaults.run_dir)
    parser.add_argument(
        "--use-mps",
        action="store_true",
        help="use the Apple MPS backend if available (faster, non-deterministic)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: parse arguments, train, print a short summary."""
    args = build_arg_parser().parse_args(argv)
    config = TrainConfig(
        model_name=args.model_name,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        train_size=args.train_size,
        val_size=args.val_size,
        adversarial_ratio=args.adversarial_ratio,
        max_length=args.max_length,
        patience=args.patience,
        seed=args.seed,
        output_dir=args.output_dir,
        run_dir=args.run_dir,
        use_mps=args.use_mps,
    )
    summary = train(config)
    best = summary["best_validation"]
    print(f"base model : {summary['base_model']} on {summary['device']}")
    print(f"epochs run : {summary['epochs_run']}")
    print(
        "val (best) : "
        f"P={best.get('precision', float('nan')):.3f} "
        f"R={best.get('recall', float('nan')):.3f} "
        f"F1={best.get('f1', float('nan')):.3f}"
    )
    print(f"saved to   : {summary['output_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
