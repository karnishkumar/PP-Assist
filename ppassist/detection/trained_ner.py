"""Detection layer backed by the fine-tuned token classifier.

This is the runtime face of :mod:`ppassist.model_training`: it loads the model
that package trains and turns a query into :class:`~ppassist.types.Span` objects,
so the learned detector plugs into :func:`ppassist.detection.detect` beside the
pattern, address and Presidio layers and is reconciled by the same
:func:`ppassist.detection.merge.merge_spans`.

Fail-loud, not fail-open
-----------------------
The semantic layer fails open because it is an optional enhancement over a
working engine. This layer is the opposite: it runs only when the operator has
explicitly selected ``detector_mode=trained`` or ``ensemble``, which is a
statement that the model *is* the engine (or half of it). If it cannot be
loaded -- the training extras are not installed, or no model has been trained --
the honest response is a clear error, not an empty result. Silently returning no
spans would report a broken privacy detector as a clean query, the single worst
failure mode this project has. Construction stays cheap; the model and its heavy
dependencies load on first :meth:`TrainedNERDetector.detect`.

Word-level decoding
------------------
Training labelled only the first sub-token of each word
(:func:`ppassist.model_training.prepare_data.align_labels`), so inference reads
the prediction off that same first sub-token and treats the whole word as one
unit. BIO tags are then walked into spans: a ``B-`` opens an entity, a matching
``I-`` extends it, and each span's character offsets run from its first word's
start to its last word's end -- which correctly includes the spaces inside a
multi-word value such as a person's full name.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ppassist.config import get_settings
from ppassist.types import Span

if TYPE_CHECKING:  # pragma: no cover - typing only
    from collections.abc import Sequence

__all__ = ["DETECTOR_NAME", "TrainedModelUnavailableError", "TrainedNERDetector"]

logger = logging.getLogger(__name__)

DETECTOR_NAME = "trained"
"""Value stamped onto :attr:`ppassist.types.Span.detector` by this layer."""

DEFAULT_MAX_LENGTH = 128
"""Tokenizer truncation length at inference; matches the training default."""


class TrainedModelUnavailableError(RuntimeError):
    """The trained detector was requested but cannot be served.

    Raised for the two recoverable misconfigurations -- the optional training
    extras are not installed, or no trained model exists at the configured path
    -- with a message saying how to fix each. It is a subclass of
    :class:`RuntimeError` and is deliberately *not* caught inside this module:
    selecting the trained detector and then not providing it is an operator
    error that must surface, not be silently absorbed into an empty result.
    """


class TrainedNERDetector:
    """Detection layer that runs the fine-tuned token classifier.

    Parameters
    ----------
    model_path
        Directory holding the saved model, tokenizer and label map. Defaults to
        the configured :attr:`ppassist.config.Settings.trained_model_path`.
    min_confidence
        Drop predicted spans whose mean predicted-label probability is below
        this. ``0.0`` (the default) keeps everything the model tagged and lets
        :func:`ppassist.detection.merge.merge_spans` arbitrate, matching how the
        model is scored in :mod:`ppassist.model_training.evaluate_model`.
    max_length
        Tokenizer truncation length. Text beyond it is not tagged.

    Notes
    -----
    The model, tokenizer and the heavy imports load lazily on the first
    :meth:`detect` call, so constructing this layer -- which
    :func:`ppassist.detection.default_detectors` does whenever the mode selects
    it -- is cheap and never touches ``torch``.
    """

    def __init__(
        self,
        model_path: Path | None = None,
        *,
        min_confidence: float = 0.0,
        max_length: int = DEFAULT_MAX_LENGTH,
    ) -> None:
        self._model_path = (
            get_settings().trained_model_path if model_path is None else Path(model_path)
        )
        self._min_confidence = min_confidence
        self._max_length = max_length
        self._model: Any = None
        self._tokenizer: Any = None
        self._id2label: dict[int, str] = {}

    @property
    def name(self) -> str:
        """Identifier stamped onto every span from this layer."""
        return DETECTOR_NAME

    def _ensure_loaded(self) -> None:
        """Load the model and tokenizer once, raising a clear error otherwise.

        Raises
        ------
        TrainedModelUnavailableError
            If ``torch``/``transformers`` are not installed, or no model exists
            at the configured path.
        """
        if self._model is not None:
            return

        try:
            import torch  # noqa: F401  (imported to fail early with a clear message)
            from transformers import AutoModelForTokenClassification, AutoTokenizer
        except ImportError as exc:
            msg = (
                "The trained detector needs the optional training extras. Install "
                "them with `pip install -r requirements-train.txt`, or set "
                "detector_mode to 'regex' or 'presidio'."
            )
            raise TrainedModelUnavailableError(msg) from exc

        if not (self._model_path / "config.json").is_file():
            msg = (
                f"No trained model at {self._model_path}. Train one with "
                "`python -m ppassist.model_training.train`, point TRAINED_MODEL_PATH "
                "at an existing model, or set detector_mode to 'regex' or 'presidio'."
            )
            raise TrainedModelUnavailableError(msg)

        self._tokenizer = AutoTokenizer.from_pretrained(str(self._model_path), use_fast=True)
        model = AutoModelForTokenClassification.from_pretrained(str(self._model_path))
        model.eval()
        self._model = model
        self._id2label = {int(index): label for index, label in model.config.id2label.items()}

    def detect(self, text: str) -> list[Span]:
        """Tag sensitive spans in ``text`` with the trained model.

        Parameters
        ----------
        text
            The raw query.

        Returns
        -------
        list[Span]
            Detected spans, each stamped ``detector="trained"``, sorted by
            offset. Empty for empty or whitespace-only input.

        Raises
        ------
        TrainedModelUnavailableError
            If the model or the training extras are missing (see
            :meth:`_ensure_loaded`).
        """
        if not text.strip():
            return []

        self._ensure_loaded()

        import torch

        encoding = self._tokenizer(
            text,
            return_offsets_mapping=True,
            truncation=True,
            max_length=self._max_length,
            return_tensors="pt",
        )
        with torch.no_grad():
            logits = self._model(
                input_ids=encoding["input_ids"],
                attention_mask=encoding["attention_mask"],
            ).logits[0]
        probabilities = torch.softmax(logits, dim=-1)
        predicted_ids = probabilities.argmax(dim=-1).tolist()
        confidences = probabilities.max(dim=-1).values.tolist()

        offsets = encoding["offset_mapping"][0].tolist()
        word_ids = encoding.word_ids(0)

        words = self._first_subtoken_words(word_ids, offsets, predicted_ids, confidences)
        return self._decode_words(text, words)

    def _first_subtoken_words(
        self,
        word_ids: Sequence[int | None],
        offsets: Sequence[Sequence[int]],
        predicted_ids: Sequence[int],
        confidences: Sequence[float],
    ) -> list[tuple[int, int, str, float]]:
        """Reduce sub-tokens to words, reading each word's tag off its first one.

        Returns ``(char_start, char_end, tag, confidence)`` per word in document
        order. Later sub-tokens of a word only extend its character end; the tag
        and confidence come from the first sub-token, exactly as trained.
        """
        words: dict[int, list[Any]] = {}
        order: list[int] = []
        for token_index, word_id in enumerate(word_ids):
            if word_id is None:
                continue
            start, end = int(offsets[token_index][0]), int(offsets[token_index][1])
            if start == end:  # zero-width special token
                continue
            if word_id not in words:
                tag = self._id2label.get(int(predicted_ids[token_index]), "O")
                words[word_id] = [start, end, tag, float(confidences[token_index])]
                order.append(word_id)
            else:
                words[word_id][1] = end
        return [
            (int(start), int(end), str(tag), float(confidence))
            for start, end, tag, confidence in (words[word_id] for word_id in order)
        ]

    def _decode_words(
        self, text: str, words: Sequence[tuple[int, int, str, float]]
    ) -> list[Span]:
        """Walk word-level BIO tags into merged character spans."""
        spans: list[Span] = []
        current_type: str | None = None
        current_start = 0
        current_end = 0
        current_confidences: list[float] = []

        def flush() -> None:
            nonlocal current_type
            if current_type is None:
                return
            confidence = sum(current_confidences) / len(current_confidences)
            if confidence >= self._min_confidence:
                spans.append(
                    Span(
                        text=text[current_start:current_end],
                        start=current_start,
                        end=current_end,
                        entity_type=current_type,
                        detector=DETECTOR_NAME,
                        confidence=min(max(confidence, 0.0), 1.0),
                    )
                )
            current_type = None

        for start, end, tag, confidence in words:
            if tag == "O":
                flush()
                continue
            prefix, _, entity_type = tag.partition("-")
            if prefix == "B" or entity_type != current_type:
                flush()
                current_type = entity_type
                current_start = start
                current_end = end
                current_confidences = [confidence]
            else:  # I- continuing the same entity type
                current_end = end
                current_confidences.append(confidence)
        flush()

        spans.sort(key=lambda span: (span.start, span.end, span.entity_type))
        return spans
