"""Turn labelled span data into a tokenizer-aligned BIO dataset.

The training corpus is the same seeded synthetic data the rest of the project is
built and evaluated on (:mod:`ppassist.data_gen`), plus -- if one is ever
ethically and legally cleared -- an annotated real-text subset supplied as a
JSONL file. This module converts either into the token-classification form a
transformer trains on: sub-word token ids with a BIO tag per token.

The two responsibilities, kept apart on purpose
-----------------------------------------------
1. **Alignment** (:func:`align_labels`) is a *pure function* of offsets, word
   ids and character spans. It needs no tokenizer, no model and no network, so
   the correctness that matters most -- that every token gets the right tag and
   that only the first sub-token of a word is scored -- is unit-tested directly.
2. **Assembly** (:func:`build_dataset_dict`, :func:`encode_examples`) wraps a
   real fast tokenizer and the :mod:`datasets` library around that function. The
   heavy imports live inside these functions, so importing this module is cheap
   and the core suite runs without the training extras.

The test split is not generated here
------------------------------------
Train and validation examples are drawn fresh from the seeded generator -- more
examples and deliberate adversarial variants than the committed corpus, so the
model learns entities rather than template shapes. The **test** split, however,
is read from the committed ``data/synthetic_test.jsonl``: the model must be
measured on exactly the held-out set every other evaluation in the project uses,
or the numbers do not compare. Train and validation are filtered to share no
text with it, so the model is never trained on the test split.

Sub-word alignment
------------------
A fast tokenizer splits ``"Fletcher"`` into several sub-tokens. Standard
practice, and what :func:`align_labels` implements, is to give the **first**
sub-token of each word the word's BIO tag and every later sub-token the ignore
index ``-100``, so one word contributes to the loss once. Special tokens
(``<s>``, ``</s>``, padding) are ``-100`` too.
"""

from __future__ import annotations

import json
import random
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ppassist.config import PROJECT_ROOT, get_settings
from ppassist.data_gen.generator import SyntheticQueryGenerator
from ppassist.model_training.labels import IGNORE_INDEX, OUTSIDE, label2id

if TYPE_CHECKING:  # pragma: no cover - typing only; avoids importing the extras
    from datasets import Dataset, DatasetDict

__all__ = [
    "TaggedExample",
    "align_labels",
    "build_dataset_dict",
    "encode_examples",
    "generate_tagged_examples",
    "load_tagged_jsonl",
    "perturb_examples",
]

DEFAULT_TEST_PATH: Path = PROJECT_ROOT / "data" / "synthetic_test.jsonl"
"""The committed held-out test split, shared with every other evaluation."""

VAL_SEED_OFFSET = 500_000
"""Offset for the validation stream, distinct from the test stream's 100_000."""

AUGMENT_SEED_OFFSET = 900_000
"""Offset for the augmentation RNG, so it does not correlate with generation."""

DEFAULT_MAX_LENGTH = 128
"""Truncation length. Queries are short; this only bounds a pathological input."""

_AFFIX_PREFIXES: tuple[str, ...] = ("", "Hi, ", "Quick question: ", "FYI ", "Just checking: ")
_AFFIX_SUFFIXES: tuple[str, ...] = (
    "",
    " Thanks.",
    " Regards.",
    " -- sent from my phone",
    " Cheers.",
)
_CONNECTORS: tuple[str, ...] = (" Also, ", " Separately, ", " And one more thing: ", " P.S. ")


@dataclass(frozen=True)
class TaggedExample:
    """One example: raw text plus its non-overlapping character spans.

    Deliberately lighter than :class:`ppassist.data_gen.generator.SyntheticExample`
    (no gold risk, no per-value string) and than :class:`ppassist.types.Span`
    (no detector, no confidence): token-classification training needs only the
    text and, for each sensitive stretch, its half-open offsets and type.

    Attributes
    ----------
    text
        The raw query.
    spans
        ``(start, end, entity_type)`` triples, half-open offsets into ``text``.
        Assumed non-overlapping, which the corpus and its detectors guarantee.
    """

    text: str
    spans: tuple[tuple[int, int, str], ...]


def load_tagged_jsonl(path: Path) -> list[TaggedExample]:
    """Read a corpus JSONL file into :class:`TaggedExample` records.

    Parameters
    ----------
    path
        File in the committed corpus format: one JSON object per line with
        ``text`` and a ``spans`` list of ``{start, end, entity_type, value}``.

    Returns
    -------
    list[TaggedExample]
        One record per line, spans reduced to ``(start, end, type)`` triples.
    """
    examples: list[TaggedExample] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row: dict[str, Any] = json.loads(line)
            spans = tuple(
                (int(span["start"]), int(span["end"]), str(span["entity_type"]))
                for span in row.get("spans", [])
            )
            examples.append(TaggedExample(text=str(row["text"]), spans=spans))
    return examples


def _to_tagged(example: Any) -> TaggedExample:  # noqa: ANN401 - a SyntheticExample
    """Project a generator :class:`SyntheticExample` down to a tagged example."""
    return TaggedExample(
        text=example.text,
        spans=tuple(
            (span.start, span.end, span.entity_type.value) for span in example.spans
        ),
    )


def _lowercase_variant(example: TaggedExample) -> TaggedExample:
    """Lower-case the whole text; offsets are preserved because length is.

    An adversarial variant: the corpus capitalises names and place words, so a
    model can cheat by keying on capitalisation. Offsets stay valid because
    ``str.lower`` never changes string length for this corpus's characters.
    """
    return TaggedExample(text=example.text.lower(), spans=example.spans)


def _affix_variant(example: TaggedExample, rng: random.Random) -> TaggedExample:
    """Wrap the text in benign prefix/suffix filler, shifting offsets.

    Moves every entity off the sentence-initial position the templates favour,
    which is where a shape-memorising model is most brittle.
    """
    prefix = rng.choice(_AFFIX_PREFIXES)
    suffix = rng.choice(_AFFIX_SUFFIXES)
    if not prefix and not suffix:
        prefix = _AFFIX_PREFIXES[1]
    shift = len(prefix)
    spans = tuple((s + shift, e + shift, t) for s, e, t in example.spans)
    return TaggedExample(text=f"{prefix}{example.text}{suffix}", spans=spans)


def _concat_variant(
    first: TaggedExample, second: TaggedExample, rng: random.Random
) -> TaggedExample:
    """Join two examples with a connector, so one input holds many entities.

    Real messages carry several disclosures in one breath; the single-entity
    templates do not. The second example's offsets shift by the length of the
    first plus the connector.
    """
    connector = rng.choice(_CONNECTORS)
    shift = len(first.text) + len(connector)
    spans = first.spans + tuple((s + shift, e + shift, t) for s, e, t in second.spans)
    return TaggedExample(text=f"{first.text}{connector}{second.text}", spans=spans)


def _augment(
    examples: Sequence[TaggedExample], rng: random.Random, ratio: float
) -> list[TaggedExample]:
    """Produce ``ratio``-proportion additional adversarial variants, seeded.

    Cycles the three offset-preserving transforms. Returns *new* examples to be
    appended to the base set, never replacing it.
    """
    if ratio <= 0 or not examples:
        return []
    count = int(len(examples) * ratio)
    variants: list[TaggedExample] = []
    kinds = ("lower", "affix", "concat")
    for _ in range(count):
        base = rng.choice(examples)
        kind = rng.choice(kinds)
        if kind == "lower":
            variants.append(_lowercase_variant(base))
        elif kind == "affix":
            variants.append(_affix_variant(base, rng))
        else:
            variants.append(_concat_variant(base, rng.choice(examples), rng))
    return variants


def perturb_examples(examples: Sequence[TaggedExample], *, seed: int) -> list[TaggedExample]:
    """Apply one offset-safe surface perturbation to each example, deterministically.

    Rotates the three transforms used in training augmentation, one per example.
    :mod:`ppassist.model_training.evaluate_model` uses this on the held-out test
    split as a *surface-robustness probe*: it measures how much accuracy the
    model loses when the same held-out entities appear lower-cased, shifted off
    the sentence start, or beside a second sentence. It is emphatically **not** a
    real-text set and its drop is not the synthetic-to-real generalisation gap --
    see that module's generated notes.

    Parameters
    ----------
    examples
        The examples to perturb (typically the committed test split).
    seed
        Seed for the affix/connector choices, so the probe is reproducible.

    Returns
    -------
    list[TaggedExample]
        One perturbed example per input, same length and order.
    """
    rng = random.Random(seed)
    count = len(examples)
    kinds = ("lower", "affix", "concat")
    perturbed: list[TaggedExample] = []
    for index, example in enumerate(examples):
        kind = kinds[index % len(kinds)]
        if kind == "lower":
            perturbed.append(_lowercase_variant(example))
        elif kind == "affix":
            perturbed.append(_affix_variant(example, rng))
        else:
            perturbed.append(_concat_variant(example, examples[(index + 1) % count], rng))
    return perturbed


def generate_tagged_examples(
    count: int,
    *,
    seed: int,
    id_prefix: str,
    exclude_texts: Iterable[str] = (),
    adversarial_ratio: float = 0.0,
) -> list[TaggedExample]:
    """Generate a seeded, optionally augmented set of tagged examples.

    Parameters
    ----------
    count
        Number of base examples to draw from the generator.
    seed
        Seed for the generator stream; the augmentation RNG derives from it too,
        so the whole set is reproducible.
    id_prefix
        Passed to the generator (only affects example ids, which are dropped).
    exclude_texts
        Texts the base examples must avoid -- the test split, and for validation
        also the training texts, so the splits stay disjoint.
    adversarial_ratio
        Fraction of extra adversarial variants to append (0 disables). See
        :func:`_augment`.

    Returns
    -------
    list[TaggedExample]
        Base examples followed by any adversarial variants, all filtered to
        exclude ``exclude_texts``.
    """
    excluded = set(exclude_texts)
    generator = SyntheticQueryGenerator(seed=seed, id_prefix=id_prefix)
    base = [_to_tagged(ex) for ex in generator.generate(count, exclude_texts=excluded)]
    rng = random.Random(seed + AUGMENT_SEED_OFFSET)
    augmented = _augment(base, rng, adversarial_ratio)
    combined = base + augmented
    # Defensive: never let an augmented text coincide with an excluded one.
    return [ex for ex in combined if ex.text not in excluded]


def align_labels(
    offset_mapping: Sequence[tuple[int, int]],
    word_ids: Sequence[int | None],
    spans: Sequence[tuple[int, int, str]],
    label_map: Mapping[str, int],
) -> list[int]:
    """Assign a BIO label id to every token, ``-100`` where the loss must skip.

    The alignment rule, token by token:

    - a token with ``word_id is None`` (a special token) gets ``-100``;
    - the **first** sub-token of a word gets that word's BIO tag -- ``B-TYPE``
      for the first word of an entity, ``I-TYPE`` for a continuation word, ``O``
      if the word overlaps no entity;
    - every later sub-token of the same word gets ``-100``.

    Parameters
    ----------
    offset_mapping
        ``(start, end)`` character offsets per token, from a fast tokenizer's
        ``return_offsets_mapping``.
    word_ids
        The word index each token belongs to (``None`` for special tokens),
        from the fast tokenizer's ``word_ids()``.
    spans
        Non-overlapping ``(start, end, entity_type)`` triples for this text.
    label_map
        BIO-tag-to-id map, normally :data:`ppassist.model_training.labels.label2id`.

    Returns
    -------
    list[int]
        One label id per token, the same length as ``offset_mapping``.

    Examples
    --------
    ``"Amy"`` at offsets ``[6, 9)`` split into two sub-tokens; only the first is
    scored, and it opens the entity with ``B-PERSON``:

    >>> from ppassist.model_training.labels import label2id, id2label, IGNORE_INDEX
    >>> offsets = [(0, 0), (0, 5), (6, 8), (8, 9), (10, 13), (13, 13)]
    >>> word_ids = [None, 0, 1, 1, 2, None]
    >>> ids = align_labels(offsets, word_ids, [(6, 9, "PERSON")], label2id)
    >>> ["IGN" if i == IGNORE_INDEX else id2label[i] for i in ids]
    ['IGN', 'O', 'B-PERSON', 'IGN', 'O', 'IGN']
    """
    ordered = sorted(spans, key=lambda triple: (triple[0], triple[1]))
    started: set[tuple[int, int]] = set()
    labels: list[int] = []
    previous_word_id: int | None = None

    for (start, end), word_id in zip(offset_mapping, word_ids, strict=True):
        if word_id is None:
            labels.append(IGNORE_INDEX)
            previous_word_id = None
            continue

        is_first_subtoken = word_id != previous_word_id
        previous_word_id = word_id
        if not is_first_subtoken:
            labels.append(IGNORE_INDEX)
            continue

        tag = OUTSIDE
        for span_start, span_end, entity_type in ordered:
            if start < span_end and span_start < end:  # any character overlap
                key = (span_start, span_end)
                if key in started:
                    tag = f"I-{entity_type}"
                else:
                    tag = f"B-{entity_type}"
                    started.add(key)
                break
        labels.append(label_map[tag])

    return labels


def encode_examples(
    tokenizer: Any,  # noqa: ANN401 - a transformers fast tokenizer
    examples: Sequence[TaggedExample],
    *,
    max_length: int = DEFAULT_MAX_LENGTH,
) -> Dataset:
    """Tokenize and BIO-align a list of examples into a :class:`~datasets.Dataset`.

    Parameters
    ----------
    tokenizer
        A HuggingFace **fast** tokenizer (``word_ids()`` and offset mapping are
        required). Injected rather than loaded here so tests can pass a tiny
        offline tokenizer.
    examples
        The examples to encode.
    max_length
        Truncation length.

    Returns
    -------
    datasets.Dataset
        Columns ``input_ids``, ``attention_mask`` and ``labels`` -- exactly the
        model's inputs, with the offset mapping consumed and dropped.
    """
    from datasets import Dataset

    rows: list[dict[str, Any]] = []
    for example in examples:
        encoding = tokenizer(
            example.text,
            truncation=True,
            max_length=max_length,
            return_offsets_mapping=True,
        )
        labels = align_labels(
            encoding["offset_mapping"],
            encoding.word_ids(),
            example.spans,
            label2id,
        )
        rows.append(
            {
                "input_ids": encoding["input_ids"],
                "attention_mask": encoding["attention_mask"],
                "labels": labels,
            }
        )
    return Dataset.from_list(rows)


def build_dataset_dict(
    tokenizer: Any,  # noqa: ANN401 - a transformers fast tokenizer
    *,
    train_size: int,
    val_size: int,
    seed: int | None = None,
    max_length: int = DEFAULT_MAX_LENGTH,
    adversarial_ratio: float = 0.3,
    test_path: Path | None = None,
) -> DatasetDict:
    """Assemble the train / validation / test :class:`~datasets.DatasetDict`.

    Train and validation are generated fresh from the seeded generator (with
    adversarial variants); test is read from the committed held-out split so the
    model is measured on the same data as every other evaluation. All three are
    tokenized and BIO-aligned.

    Parameters
    ----------
    tokenizer
        A fast tokenizer, injected (see :func:`encode_examples`).
    train_size, val_size
        Base example counts for the generated splits (before augmentation).
    seed
        Base seed; defaults to the configured global ``SEED``.
    max_length
        Truncation length.
    adversarial_ratio
        Fraction of extra adversarial training variants (validation is not
        augmented -- it should reflect the clean distribution being early-stopped
        against).
    test_path
        Held-out test JSONL; defaults to the committed
        ``data/synthetic_test.jsonl``.

    Returns
    -------
    datasets.DatasetDict
        Keys ``train``, ``validation``, ``test``.
    """
    from datasets import DatasetDict

    resolved_seed = get_settings().seed if seed is None else seed
    resolved_test_path = DEFAULT_TEST_PATH if test_path is None else test_path

    test_examples = load_tagged_jsonl(resolved_test_path)
    test_texts = {example.text for example in test_examples}

    train_examples = generate_tagged_examples(
        train_size,
        seed=resolved_seed,
        id_prefix="mt-train",
        exclude_texts=test_texts,
        adversarial_ratio=adversarial_ratio,
    )
    train_texts = test_texts | {example.text for example in train_examples}
    val_examples = generate_tagged_examples(
        val_size,
        seed=resolved_seed + VAL_SEED_OFFSET,
        id_prefix="mt-val",
        exclude_texts=train_texts,
        adversarial_ratio=0.0,
    )

    return DatasetDict(
        {
            "train": encode_examples(tokenizer, train_examples, max_length=max_length),
            "validation": encode_examples(tokenizer, val_examples, max_length=max_length),
            "test": encode_examples(tokenizer, test_examples, max_length=max_length),
        }
    )
