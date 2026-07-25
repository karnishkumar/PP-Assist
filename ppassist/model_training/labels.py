"""The BIO label scheme the trained detector predicts over.

One vocabulary, imported by every other module in the package (data prep, the
training loop, evaluation and the runtime detection layer) so that a token id
means the same thing everywhere. Getting this wrong is silent and catastrophic:
a model trained under one ``label2id`` and served under another mislabels every
span while looking like it is working.

Why these types
---------------
The tags cover the thirteen gold entity types the corpus actually labels --
:class:`ppassist.data_gen.risk_rubric.EntityType`, which
:class:`ppassist.types.EntityLabel` mirrors. The one member of ``EntityLabel``
with no gold counterpart, ``DATE`` (a date with no evidence it is a birth date),
is deliberately excluded: there is no ground truth to train it on, and inventing
some would be fabrication. The model therefore predicts exactly the categories
that can be measured against gold.

Why derive, not hard-code
-------------------------
The list is built from ``EntityLabel`` at import time rather than typed out, so a
future entity added to the canonical vocabulary cannot leave a stale, silently
wrong label map behind here. The ordering is the enum's own declaration order,
which is stable, so ``label2id`` is reproducible run to run -- a property the
saved model's config depends on.

BIO, not raw types
------------------
Token classification needs to mark where an entity *begins*, or two adjacent
people become one. ``B-PERSON`` tags the first token of a person, ``I-PERSON``
its continuation, and ``O`` marks a non-sensitive token. The pad/ignore label
``-100`` is a convention of the loss function, not a class, so it is absent here.
"""

from __future__ import annotations

from ppassist.types import EntityLabel

__all__ = [
    "ENTITY_TYPES",
    "IGNORE_INDEX",
    "LABELS",
    "OUTSIDE",
    "id2label",
    "label2id",
]

OUTSIDE = "O"
"""The tag for a token belonging to no sensitive span."""

IGNORE_INDEX = -100
"""Label id the cross-entropy loss skips.

Used for special tokens (``[CLS]``, ``[SEP]``, padding) and for the non-first
sub-tokens of a word, so that each word contributes to the loss exactly once.
This is PyTorch's ``ignore_index`` default, not a member of the label set.
"""

# The gold-labelled entity types, in EntityLabel declaration order, excluding the
# detector-only DATE (no gold counterpart to learn from -- see the module
# docstring). This is exactly EntityType's membership, kept in step by
# ppassist.types' own test rather than by importing the corpus generator.
ENTITY_TYPES: tuple[str, ...] = tuple(
    label.value for label in EntityLabel if label is not EntityLabel.DATE
)
"""The thirteen entity types the model tags, as canonical label strings."""


def _build_labels() -> tuple[str, ...]:
    """Assemble the flat BIO label list: ``O`` then ``B-``/``I-`` per type.

    ``O`` is index 0 by convention (the overwhelmingly most common class), and
    each entity type contributes its ``B-`` tag immediately before its ``I-``
    tag so the ordering is easy to read in the saved config.
    """
    labels: list[str] = [OUTSIDE]
    for entity_type in ENTITY_TYPES:
        labels.append(f"B-{entity_type}")
        labels.append(f"I-{entity_type}")
    return tuple(labels)


LABELS: tuple[str, ...] = _build_labels()
"""Every BIO tag, ``O`` at index 0. Length ``1 + 2 * len(ENTITY_TYPES)`` (27)."""

label2id: dict[str, int] = {label: index for index, label in enumerate(LABELS)}
"""Map a BIO tag to its integer id. The model's classification head is indexed by this."""

id2label: dict[int, str] = {index: label for index, label in enumerate(LABELS)}
"""Inverse of :data:`label2id`, for turning model logits back into tags."""
