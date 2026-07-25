"""Training a custom token-classification model for sensitive-span detection.

This package is the project's one *learned* component. Everything else in
``ppassist`` is deterministic -- regex with checksums, postcode-anchored address
assembly, an off-the-shelf NER pipeline, hand-written scoring weights. Here a
compact transformer (``roberta-base`` by default) is fine-tuned to tag the
sensitive spans that rules and generic NER miss, most importantly the
relational and semantic categories with no fixed surface form.

What this package is *not*
--------------------------
It does **not** fine-tune the generative chat model. GPT and LLaMA stay exactly
as they are, reached through the API or Ollama; the pipeline's privacy story is
unchanged. What is trained here is a *detector* -- a classifier over tokens --
whose output feeds :mod:`ppassist.detection` like any other layer.

Layout
------
``labels``
    The BIO label scheme derived from the canonical entity vocabulary, plus the
    ``label2id`` / ``id2label`` maps every other module shares. Pure stdlib; safe
    to import without the training extras.
``prepare_data``
    Corpus JSONL (and, if ever supplied, an annotated real-text subset) to a
    tokenizer-aligned BIO :class:`~datasets.DatasetDict`. The sub-word alignment
    logic is a pure function so it is unit-testable with no model download.
``train``
    Fine-tunes the classifier with the HuggingFace ``Trainer``, tracks
    validation seqeval F1 per epoch, early-stops on it, and saves the best model.
``evaluate_model``
    seqeval precision / recall / F1 per entity type on the held-out test split,
    plus an honest treatment of the synthetic-to-real generalisation gap.

The heavy dependencies (``torch``, ``transformers``, ``datasets``, ``seqeval``)
are an **optional extra** -- see ``requirements-train.txt``. Every module in this
package therefore imports them lazily, inside the functions that need them, so
that importing the package (which pytest does under ``--doctest-modules``) costs
nothing and the core artifact keeps working without them installed.
"""

from __future__ import annotations

from ppassist.model_training.labels import (
    ENTITY_TYPES,
    LABELS,
    id2label,
    label2id,
)

__all__ = [
    "ENTITY_TYPES",
    "LABELS",
    "id2label",
    "label2id",
]
