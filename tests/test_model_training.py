"""Tests for the custom detection-model training package.

Two tiers, so the core suite stays offline and extras-free:

* The **alignment** tests exercise ``align_labels`` as a pure function -- no
  tokenizer, no model, no network -- and always run.
* The **model** tests (``importorskip`` on the training extras) build a tiny,
  randomly-initialised model and a whitespace tokenizer entirely in process, so
  a 1-epoch smoke train and the trained detection layer are checked without any
  download. They skip cleanly on a checkout that has not installed
  ``requirements-train.txt``.

Network is forbidden here as everywhere else in the suite: the offline
environment variables below make any accidental ``from_pretrained`` hub lookup
fail fast rather than reach out.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from ppassist.detection import (
    DetectorMode,
    TrainedModelUnavailableError,
    TrainedNERDetector,
    default_detectors,
)
from ppassist.model_training.labels import (
    ENTITY_TYPES,
    IGNORE_INDEX,
    LABELS,
    OUTSIDE,
    id2label,
    label2id,
)
from ppassist.model_training.prepare_data import (
    TaggedExample,
    align_labels,
    build_dataset_dict,
    generate_tagged_examples,
    perturb_examples,
)
from ppassist.types import EntityLabel, Span

# Forbid network the way the rest of the suite does: any accidental hub lookup
# from a lazily-imported transformers call fails fast instead of reaching out.
# Set after imports (the ppassist imports above never touch transformers), so
# the module import block stays sorted -- transformers is only imported inside
# the model tests below, which run well after this executes.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


# ---------------------------------------------------------------------------
# Label scheme
# ---------------------------------------------------------------------------


def test_label_scheme_is_bio_over_the_gold_types() -> None:
    assert LABELS[0] == OUTSIDE
    assert len(LABELS) == 1 + 2 * len(ENTITY_TYPES) == 27
    for entity_type in ENTITY_TYPES:
        assert f"B-{entity_type}" in label2id
        assert f"I-{entity_type}" in label2id
    # DATE is detector-only and has no gold labels to train on.
    assert "B-DATE" not in label2id
    assert EntityLabel.DATE.value not in ENTITY_TYPES


def test_label_maps_round_trip() -> None:
    for index, label in enumerate(LABELS):
        assert label2id[label] == index
        assert id2label[index] == label


# ---------------------------------------------------------------------------
# Sub-word alignment (pure function; always runs)
# ---------------------------------------------------------------------------


def test_align_labels_marks_only_first_subtoken() -> None:
    # "Amy" at [6, 9) split into two sub-tokens; only the first is scored.
    offsets = [(0, 0), (0, 5), (6, 8), (8, 9), (10, 13), (13, 13)]
    word_ids = [None, 0, 1, 1, 2, None]
    ids = align_labels(offsets, word_ids, [(6, 9, "PERSON")], label2id)
    tags = ["IGN" if i == IGNORE_INDEX else id2label[i] for i in ids]
    assert tags == ["IGN", "O", "B-PERSON", "IGN", "O", "IGN"]


def test_align_labels_bio_across_two_words() -> None:
    # "Amy Fletcher" as one PERSON: first word B-, second word I-.
    offsets = [(0, 0), (0, 3), (4, 12), (12, 12)]
    word_ids = [None, 0, 1, None]
    ids = align_labels(offsets, word_ids, [(0, 12, "PERSON")], label2id)
    assert [id2label[i] if i != IGNORE_INDEX else "IGN" for i in ids] == [
        "IGN",
        "B-PERSON",
        "I-PERSON",
        "IGN",
    ]


def test_align_labels_separates_adjacent_entities() -> None:
    # Two different entities in adjacent words each open with B-.
    offsets = [(0, 0), (0, 5), (6, 9), (10, 13), (13, 13)]
    word_ids = [None, 0, 1, 2, None]
    spans = [(6, 9, "ORG"), (10, 13, "PERSON")]
    ids = align_labels(offsets, word_ids, spans, label2id)
    assert [id2label[i] if i != IGNORE_INDEX else "IGN" for i in ids] == [
        "IGN",
        "O",
        "B-ORG",
        "B-PERSON",
        "IGN",
    ]


def test_align_labels_length_matches_tokens() -> None:
    offsets = [(0, 0), (0, 4), (5, 10), (10, 10)]
    word_ids = [None, 0, 1, None]
    ids = align_labels(offsets, word_ids, [], label2id)
    assert len(ids) == len(offsets)
    assert all(i in (IGNORE_INDEX, label2id["O"]) for i in ids)


# ---------------------------------------------------------------------------
# Data generation (light; needs only the core corpus generator)
# ---------------------------------------------------------------------------


def test_generate_tagged_examples_is_seeded_and_offset_correct() -> None:
    first = generate_tagged_examples(20, seed=42, id_prefix="t", adversarial_ratio=0.3)
    second = generate_tagged_examples(20, seed=42, id_prefix="t", adversarial_ratio=0.3)
    assert [e.text for e in first] == [e.text for e in second]  # reproducible
    assert len(first) > 20  # augmentation appended variants
    for example in first:
        for start, end, _ in example.spans:
            assert 0 <= start < end <= len(example.text)


def test_perturb_examples_preserves_offsets() -> None:
    base = generate_tagged_examples(15, seed=7, id_prefix="p")
    perturbed = perturb_examples(base, seed=1)
    assert len(perturbed) == len(base)
    for example in perturbed:
        for start, end, _ in example.spans:
            assert 0 <= start < end <= len(example.text)


# ---------------------------------------------------------------------------
# Detector-mode wiring (Presidio/spaCy are core deps, so this runs)
# ---------------------------------------------------------------------------


def test_detector_modes_select_expected_stacks() -> None:
    assert [d.name for d in default_detectors(mode=DetectorMode.REGEX)] == ["pattern", "address"]
    assert [d.name for d in default_detectors(mode=DetectorMode.PRESIDIO)] == [
        "pattern",
        "address",
        "presidio",
    ]
    assert [d.name for d in default_detectors(mode=DetectorMode.TRAINED)] == [
        "pattern",
        "address",
        "trained",
    ]
    assert [d.name for d in default_detectors(mode=DetectorMode.ENSEMBLE)] == [
        "pattern",
        "address",
        "presidio",
        "trained",
    ]


def test_default_stack_is_unchanged_from_presidio() -> None:
    # The default must reproduce the engine every committed benchmark used.
    assert [d.name for d in default_detectors()] == ["pattern", "address", "presidio"]


def test_trained_detector_fails_loud_when_missing() -> None:
    detector = TrainedNERDetector(model_path=Path("models") / "definitely-not-here")
    with pytest.raises(TrainedModelUnavailableError):
        detector.detect("Email amy@example.com about the refund.")


# ---------------------------------------------------------------------------
# Model tests: tiny, offline, extras-gated
# ---------------------------------------------------------------------------


def _build_tiny_base_model(dest: Path) -> Path:
    """Build a tiny randomly-initialised token classifier + whitespace tokenizer.

    Entirely in process: no download, no pretrained weights. Enough to exercise
    the training loop, saving, and inference wiring.
    """
    from typing import Any, cast

    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import BertConfig, BertForTokenClassification, PreTrainedTokenizerFast

    # These third-party constructors are only partially typed; cast to Any so
    # mypy --strict does not flag the untyped calls in this offline fixture.
    make_tokenizer = cast(Any, Tokenizer)
    make_fast_tokenizer = cast(Any, PreTrainedTokenizerFast)
    make_config = cast(Any, BertConfig)
    make_model = cast(Any, BertForTokenClassification)

    corpus = [
        "Email amy fletcher at test example about the refund",
        "Call 07700 900123 or write to 10 downing street london",
        "My card is 4111111111111111 and my ni number is ab123456c",
        "Please contact john smith regarding invoice 250 pounds",
        "the patient has type 2 diabetes and lives in manchester",
    ] * 6

    tokenizer_backend = make_tokenizer(models.WordLevel(unk_token="[UNK]"))
    tokenizer_backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer_backend.train_from_iterator(
        corpus,
        trainers.WordLevelTrainer(
            special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]"], min_frequency=1
        ),
    )
    tokenizer = make_fast_tokenizer(
        tokenizer_object=tokenizer_backend,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
    )

    config = make_config(
        vocab_size=tokenizer.vocab_size,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=128,
        num_labels=len(LABELS),
        id2label=id2label,
        label2id=label2id,
        pad_token_id=tokenizer.pad_token_id,
    )
    model = make_model(config)

    dest.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(dest))
    tokenizer.save_pretrained(str(dest))
    return dest


@pytest.fixture(scope="session")
def tiny_base_model(tmp_path_factory: pytest.TempPathFactory) -> Path:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("tokenizers")
    base_dir = tmp_path_factory.mktemp("tiny_base")
    return _build_tiny_base_model(base_dir / "base")


@pytest.fixture(scope="session")
def trained_tiny_model(
    tiny_base_model: Path, tmp_path_factory: pytest.TempPathFactory
) -> tuple[Path, dict[str, object]]:
    pytest.importorskip("datasets")
    from ppassist.model_training.train import TrainConfig, train

    out = tmp_path_factory.mktemp("tiny_trained")
    config = TrainConfig(
        model_name=str(tiny_base_model),
        epochs=1.0,
        batch_size=4,
        train_size=24,
        val_size=8,
        adversarial_ratio=0.3,
        patience=1,
        output_dir=out / "model",
        run_dir=out / "runs",
        use_mps=False,
    )
    summary = train(config)
    return config.output_dir, summary


def test_smoke_train_saves_a_model(trained_tiny_model: tuple[Path, dict[str, object]]) -> None:
    output_dir, summary = trained_tiny_model
    # The saved artefact is complete: weights, config, tokenizer and label map.
    assert (output_dir / "config.json").is_file()
    assert (output_dir / "model.safetensors").is_file()
    assert (output_dir / "label_map.json").is_file()
    assert (output_dir / "tokenizer.json").is_file()
    # Validation seqeval metrics were computed.
    best = summary["best_validation"]
    assert isinstance(best, dict)
    assert {"precision", "recall", "f1"} <= set(best)


def test_encoded_labels_match_token_count(tiny_base_model: Path) -> None:
    # End-to-end alignment through a real fast tokenizer: no token/label mismatch.
    from transformers import AutoTokenizer

    from ppassist.model_training.prepare_data import encode_examples

    tokenizer = AutoTokenizer.from_pretrained(str(tiny_base_model), use_fast=True)
    example = TaggedExample("Please contact john smith now", ((15, 25, "PERSON"),))
    dataset = encode_examples(tokenizer, [example])
    row = dataset[0]
    assert len(row["labels"]) == len(row["input_ids"])
    tags = [id2label[label] for label in row["labels"] if label != IGNORE_INDEX]
    assert any(tag.endswith("PERSON") for tag in tags)


def test_trained_ner_detect_returns_spans(
    trained_tiny_model: tuple[Path, dict[str, object]],
) -> None:
    output_dir, _ = trained_tiny_model
    query = "Please contact john smith regarding invoice 250 pounds"
    detector = TrainedNERDetector(model_path=output_dir)
    spans = detector.detect(query)
    assert isinstance(spans, list)
    for span in spans:
        assert isinstance(span, Span)
        assert span.detector == "trained"
        # Offsets index the original text, per the Detector contract.
        assert 0 <= span.start < span.end <= len(query)
        assert query[span.start : span.end] == span.text
        assert span.entity_type in ENTITY_TYPES


def test_build_dataset_dict_has_three_aligned_splits(tiny_base_model: Path) -> None:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(tiny_base_model), use_fast=True)
    dataset = build_dataset_dict(tokenizer, train_size=16, val_size=6, seed=42)
    assert set(dataset.keys()) == {"train", "validation", "test"}
    for split in dataset.values():
        assert set(split.column_names) == {"input_ids", "attention_mask", "labels"}
        row = split[0]
        assert len(row["labels"]) == len(row["input_ids"])
