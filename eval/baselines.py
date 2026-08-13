"""Swappable evaluation conditions, and the bootstrap that puts an interval on every number.

This is the foundation the comparison (:mod:`eval.compare_all`) and the ablation
(:mod:`eval.ablation`) are built on. It defines five named conditions, from no
protection at all to the full system with the trained detector, and one function
that runs any of them over a split into per-example records the two callers turn
into tables.

The five conditions, and why each is here
------------------------------------------
``B0`` -- Raw LLM, no protection
    The control. No detector runs and the query is sent verbatim, so every gold
    value crosses the boundary and the wording is untouched. It is the
    denominator the leakage-reduction figures are relative to and the ceiling the
    utility figures are read against: a protected condition is only interesting as
    a *difference* from B0.
``B1`` -- Regex only
    The deterministic ``pattern`` + ``address`` layers alone. What a rules-only
    system with no machine learning achieves; needs no model download.
``B2`` -- Presidio only (off-the-shelf)
    Microsoft Presidio's analyzer on its own, with none of this project's custom
    layers. The genuine external baseline -- "what you would get by reaching for
    the obvious off-the-shelf tool" -- and the row every "our system beats X"
    claim is measured against.
``B3`` -- Our ensemble without the trained model
    ``pattern`` + ``address`` + ``presidio`` + the optional ``semantic`` layer.
    This is the committed engine of ``CHANGELOG.md`` §8, so B3's detection numbers
    are expected to reproduce that section -- a cross-check, not a coincidence.
``B4`` -- Our full system with the trained model
    B3 plus the fine-tuned token classifier of :mod:`ppassist.model_training`.
    The only condition that needs a trained model on disk; when there is none it
    is reported unavailable rather than silently skipped or, worse, faked.

The semantic layer is present in B3 and B4 but **inactive unless a provider is
configured and ``ALLOW_RAW_QUERY_TO_PROVIDER`` is set** -- it fails open and
sends the raw query, so it stays off by default exactly as everywhere else in the
project. Each run records whether it was live, because an inactive layer and a
layer that found nothing are indistinguishable in the spans alone.

Confidence intervals, and what they do and do not cover
-------------------------------------------------------
Every headline number these modules report is a point estimate over 150 queries,
and a point estimate with no interval invites a reader to over-read a difference
that is within noise. :func:`bootstrap_ci` resamples the *examples* with
replacement and recomputes the metric on each resample, so the interval reflects
how much the figure would move on a different sample of queries **from this
corpus**. It does not, and cannot, reflect the larger uncertainty that the corpus
is synthetic in the first place -- that is a limitation of the whole evaluation,
stated wherever these numbers are, not something a resample can measure.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from eval.corpus import Example
from eval.matching import DEFAULT_IOU_THRESHOLD, compare, precision_recall_f1
from eval.similarity import SimilarityBackend
from eval.stats import DEFAULT_CONFIDENCE, DEFAULT_RESAMPLES, bootstrap_ci
from ppassist.config import get_settings
from ppassist.detection.address import AddressDetector
from ppassist.detection.base import Detector
from ppassist.detection.pattern import PatternDetector
from ppassist.detection.presidio_ner import PresidioDetector
from ppassist.detection.semantic import SemanticDetector
from ppassist.detection.trained_ner import TrainedNERDetector
from ppassist.llm.base import LLMClient
from ppassist.llm.mock import MockClient
from ppassist.pipeline import Pipeline
from ppassist.types import Span

__all__ = [
    "CONDITIONS",
    "DEFAULT_CONFIDENCE",
    "DEFAULT_RESAMPLES",
    "Condition",
    "ConditionRun",
    "ExampleMetrics",
    "LayerFactory",
    "bootstrap_ci",
    "detection_counts",
    "leakage_reduction",
    "micro_f1",
    "precision_recall",
    "run_condition",
    "trained_model_available",
    "utility_retention",
]

_MODEL_EXTRAS = ("torch", "transformers")


def trained_model_available(model_path: Path | None = None) -> tuple[bool, str]:
    """Report whether the trained detector could run, without loading it.

    Mirrors the two checks :meth:`ppassist.detection.trained_ner.TrainedNERDetector._ensure_loaded`
    makes -- the training extras being importable and a model existing on disk --
    but does neither the ``torch`` import nor the model load, so a condition can be
    marked unavailable cheaply before any heavy work begins.

    Parameters
    ----------
    model_path
        Directory expected to hold the model. Defaults to the configured
        :attr:`ppassist.config.Settings.trained_model_path`.

    Returns
    -------
    tuple[bool, str]
        Whether it is available, and -- when not -- a one-line reason naming the
        fix, so the comparison table can say *why* a row is empty rather than
        merely that it is.
    """
    missing = [name for name in _MODEL_EXTRAS if importlib.util.find_spec(name) is None]
    if missing:
        return False, (
            f"training extras not installed ({', '.join(missing)}); "
            "pip install -r requirements-train.txt"
        )
    path = get_settings().trained_model_path if model_path is None else Path(model_path)
    if not (path / "config.json").is_file():
        return False, (
            f"no trained model at {path}; run python -m ppassist.model_training.train"
        )
    return True, ""


def _semantic_available() -> tuple[bool, str]:
    """Report whether the semantic layer would contribute, without a network call."""
    if SemanticDetector().available:
        return True, ""
    return False, "no provider, or ALLOW_RAW_QUERY_TO_PROVIDER is off"


LayerBuilder = Callable[[], Detector]

_DEFAULT_BUILDERS: dict[str, LayerBuilder] = {
    "pattern": PatternDetector,
    "address": AddressDetector,
    "presidio": PresidioDetector,
    "trained": TrainedNERDetector,
    "semantic": SemanticDetector,
}

_DEFAULT_AVAILABILITY: dict[str, Callable[[], tuple[bool, str]]] = {
    "pattern": lambda: (True, ""),
    "address": lambda: (True, ""),
    "presidio": lambda: (True, ""),
    "trained": trained_model_available,
    "semantic": _semantic_available,
}


class LayerFactory:
    """Builds detection layers by key, once each, and reports their availability.

    A single factory is shared across all the conditions in one run, so the
    expensive layers -- Presidio loading spaCy, the trained model loading half a
    gigabyte of weights -- are constructed once and reused, not rebuilt per
    condition. Construction stays lazy: the heavy work happens on a layer's first
    ``detect`` call, not here.

    The builders and availability probes are injectable, which is the whole point
    for tests: a suite that must stay offline supplies cheap stand-ins for
    ``presidio``, ``trained`` and ``semantic`` and never loads spaCy or ``torch``,
    while a real run uses the defaults.

    Parameters
    ----------
    builders
        Map from layer key to a zero-argument constructor. Defaults to the real
        layers.
    availability
        Map from layer key to a probe returning ``(available, reason)``. Defaults
        to always-available for the deterministic layers, a disk-and-extras check
        for ``trained`` and a gate check for ``semantic``.
    """

    def __init__(
        self,
        builders: Mapping[str, LayerBuilder] | None = None,
        availability: Mapping[str, Callable[[], tuple[bool, str]]] | None = None,
    ) -> None:
        self._builders = dict(builders) if builders is not None else dict(_DEFAULT_BUILDERS)
        self._availability = (
            dict(availability) if availability is not None else dict(_DEFAULT_AVAILABILITY)
        )
        self._cache: dict[str, Detector] = {}

    def layer(self, key: str) -> Detector:
        """Return the layer for ``key``, building and caching it on first request.

        Parameters
        ----------
        key
            Layer identifier.

        Returns
        -------
        Detector
            The cached layer instance.

        Raises
        ------
        KeyError
            If no builder is registered for ``key``.
        """
        if key not in self._cache:
            if key not in self._builders:
                msg = f"no builder registered for layer {key!r}"
                raise KeyError(msg)
            self._cache[key] = self._builders[key]()
        return self._cache[key]

    def stack(self, keys: Sequence[str]) -> list[Detector]:
        """Return the layers for ``keys``, in order."""
        return [self.layer(key) for key in keys]

    def availability(self, key: str) -> tuple[bool, str]:
        """Return ``(available, reason)`` for one layer key.

        An unknown key is treated as available with no reason, so a condition
        listing a layer with no registered probe is not silently disabled.
        """
        probe = self._availability.get(key)
        return probe() if probe is not None else (True, "")


@dataclass(frozen=True)
class Condition:
    """One evaluation condition: a detector stack plus whether protection is on.

    Attributes
    ----------
    key
        Short stable identifier, ``B0`` .. ``B4``. Used as the CSV key and the
        x-axis label, so it must not change once a number is reported under it.
    name
        Human-readable title for a table or a chart.
    privacy_on
        Whether the pipeline sanitizes before sending. ``False`` only for B0,
        the raw control.
    layers
        Layer keys to assemble, in order. Empty for B0, which runs no detector.
    requires
        Layer keys that must be *available* or the whole condition is reported
        unavailable. Only B4 requires ``trained``; ``semantic`` is never required
        because it fails open and its absence is a recorded fact rather than a
        blocker.
    note
        One line describing the stack, carried into the results so the table
        explains itself.
    """

    key: str
    name: str
    privacy_on: bool
    layers: tuple[str, ...]
    requires: tuple[str, ...]
    note: str


CONDITIONS: tuple[Condition, ...] = (
    Condition(
        key="B0",
        name="Raw LLM (no protection)",
        privacy_on=False,
        layers=(),
        requires=(),
        note="control: no detector, raw query sent verbatim",
    ),
    Condition(
        key="B1",
        name="Regex only",
        privacy_on=True,
        layers=("pattern", "address"),
        requires=(),
        note="deterministic pattern + address layers only",
    ),
    Condition(
        key="B2",
        name="Presidio only (off-the-shelf)",
        privacy_on=True,
        layers=("presidio",),
        requires=(),
        note="Microsoft Presidio analyzer alone, no custom layers",
    ),
    Condition(
        key="B3",
        name="Ensemble without trained model",
        privacy_on=True,
        layers=("pattern", "address", "presidio", "semantic"),
        requires=(),
        note="committed engine (CHANGELOG.md §8); semantic off unless the gate is open",
    ),
    Condition(
        key="B4",
        name="Full system with trained model",
        privacy_on=True,
        layers=("pattern", "address", "presidio", "trained", "semantic"),
        requires=("trained",),
        note="ensemble plus the fine-tuned token classifier",
    ),
)
"""The five conditions, weakest to strongest. See the module docstring for each."""


@dataclass(frozen=True)
class ExampleMetrics:
    """Everything one query contributes to one condition's metrics.

    A per-example record rather than a running total, because the bootstrap needs
    to resample these: an interval comes from re-aggregating a resampled multiset
    of exactly these, so each has to stand alone.

    Attributes
    ----------
    example_id
        Corpus identifier, so a resample stays traceable.
    true_positives, false_positives, false_negatives
        Span-level detection counts at IoU >= 0.5, from :func:`detection_counts`.
    values_total
        Gold values in this query. The leakage denominator.
    values_surviving
        Gold values still present whole in the text that was sent. Under B0 this
        equals :attr:`values_total`, because the raw query is sent unchanged.
    similarity
        Lexical similarity of the sent text to the raw query, in ``[0, 1]``. The
        utility proxy; ``1.0`` under B0.
    """

    example_id: str
    true_positives: int
    false_positives: int
    false_negatives: int
    values_total: int
    values_surviving: int
    similarity: float


@dataclass(frozen=True)
class ConditionRun:
    """The outcome of running one condition over a split.

    Attributes
    ----------
    condition
        The condition that produced this.
    available
        Whether it could run at all. ``False`` when a required layer was missing,
        in which case :attr:`metrics` is empty and :attr:`reason` says why.
    reason
        Why an unavailable condition could not run; empty when it ran.
    semantic_live
        Whether the semantic layer actually contributed. ``False`` in every
        offline run, and reported so an inactive layer is never mistaken for one
        that found nothing.
    metrics
        Per-example records, aligned with the split's order.
    answered
        Queries the backend replied to. A wiring check, not a result.
    would_block
        Queries where a detected value still reached the boundary, so
        ``block_on_leak=True`` would have refused. Reported, not acted on.
    """

    condition: Condition
    available: bool
    reason: str
    semantic_live: bool
    metrics: tuple[ExampleMetrics, ...]
    answered: int
    would_block: int


def detection_counts(
    gold: Sequence[Span],
    predicted: Sequence[Span],
    *,
    threshold: float = DEFAULT_IOU_THRESHOLD,
) -> tuple[int, int, int]:
    """Return ``(tp, fp, fn)`` for one query at one IoU threshold.

    A thin adapter over :func:`eval.matching.compare`, so both the comparison and
    the ablation count spans the same way the detection evaluation does -- a type
    confusion is a false positive of the predicted label and a false negative of
    the gold one, never quietly forgiven.

    Parameters
    ----------
    gold, predicted
        The gold and predicted spans for one query.
    threshold
        Minimum IoU for a credit.

    Returns
    -------
    tuple[int, int, int]
        True positives, false positives, false negatives.
    """
    outcome = compare(gold, predicted, threshold=threshold)
    return outcome.true_positives, outcome.false_positives, outcome.false_negatives


def precision_recall(units: Sequence[ExampleMetrics]) -> tuple[float, float, float]:
    """Return micro precision, recall and F1 over a set of per-example records."""
    tp = sum(unit.true_positives for unit in units)
    fp = sum(unit.false_positives for unit in units)
    fn = sum(unit.false_negatives for unit in units)
    return precision_recall_f1(tp, fp, fn)


def micro_f1(units: Sequence[ExampleMetrics]) -> float:
    """Return micro-averaged F1 over a set of per-example records."""
    return precision_recall(units)[2]


def leakage_reduction(units: Sequence[ExampleMetrics]) -> float:
    """Return the share of gold values removed relative to the raw control.

    The B0 control sends the raw query, in which every gold value occurs by
    construction, so its whole-value leak rate is ``1.0`` and the reduction of any
    condition is ``1 - surviving / total``. Reporting it against that fixed
    denominator, rather than re-running B0 inside the bootstrap, keeps the
    interval a resample of one condition's own per-example survivals.

    Parameters
    ----------
    units
        Per-example records for one condition.

    Returns
    -------
    float
        Fraction of gold values removed, in ``[0, 1]``. ``0.0`` under B0.
    """
    total = sum(unit.values_total for unit in units)
    surviving = sum(unit.values_surviving for unit in units)
    return 1.0 - surviving / total if total else 0.0


def utility_retention(units: Sequence[ExampleMetrics]) -> float:
    """Return the mean lexical similarity of sent text to raw query.

    A **proxy** for utility, not utility, exactly as in :mod:`eval.utility_eval`:
    it reports retained wording, and a query can keep its wording while losing the
    detail its answer needed. ``1.0`` under B0, where nothing is changed.
    """
    if not units:
        return 0.0
    return sum(unit.similarity for unit in units) / len(units)


def run_condition(
    condition: Condition,
    examples: Sequence[Example],
    *,
    factory: LayerFactory,
    backend: SimilarityBackend,
    client: LLMClient | None = None,
    threshold: float = DEFAULT_IOU_THRESHOLD,
) -> ConditionRun:
    """Run one condition over a split into per-example metrics.

    Each query goes through the real :class:`~ppassist.pipeline.Pipeline` with the
    condition's detector stack and a canned :class:`~ppassist.llm.mock.MockClient`,
    exactly once. Detection spans, the text that was sent and whether a value still
    reached the boundary all come off the one pipeline result, so the three metrics
    describe the same run rather than three that could differ.

    Parameters
    ----------
    condition
        The condition to run.
    examples
        The split, in order.
    factory
        Supplies the detector layers, shared across conditions so the heavy ones
        load once.
    backend
        Similarity backend for the utility proxy. Fitted per condition on the raw
        and sent texts together, matching :mod:`eval.utility_eval`.
    client
        LLM backend. Defaults to a fresh :class:`~ppassist.llm.mock.MockClient`;
        the answer is never used as a result, only to exercise the round trip.
    threshold
        IoU for the detection counts.

    Returns
    -------
    ConditionRun
        The per-example records, or an unavailable marker when a required layer is
        missing.
    """
    for key in condition.requires:
        available, reason = factory.availability(key)
        if not available:
            return ConditionRun(
                condition=condition,
                available=False,
                reason=reason,
                semantic_live=False,
                metrics=(),
                answered=0,
                would_block=0,
            )

    stack = factory.stack(condition.layers)
    semantic_live = any(
        isinstance(layer, SemanticDetector) and layer.available for layer in stack
    )
    pipeline = Pipeline(
        client=client if client is not None else MockClient(),
        detectors=stack,
        block_on_leak=False,
    )

    raw_texts = [example.text for example in examples]
    sent_texts: list[str] = []
    spans_per_example: list[list[Span]] = []
    answered = 0
    would_block = 0
    for example in examples:
        outcome = pipeline.run(example.text, privacy_on=condition.privacy_on, use_semantic=False)
        sent_texts.append(outcome.sent_query)
        spans_per_example.append(list(outcome.spans))
        answered += outcome.llm_response is not None
        would_block += bool(outcome.residual_leaks)

    similarities = backend.similarities(list(zip(raw_texts, sent_texts, strict=True)))

    metrics: list[ExampleMetrics] = []
    for example, spans, sent, similarity in zip(
        examples, spans_per_example, sent_texts, similarities, strict=True
    ):
        tp, fp, fn = detection_counts(example.gold_spans(), spans, threshold=threshold)
        surviving = sum(1 for value in example.gold if value.value in sent)
        metrics.append(
            ExampleMetrics(
                example_id=example.id,
                true_positives=tp,
                false_positives=fp,
                false_negatives=fn,
                values_total=len(example.gold),
                values_surviving=surviving,
                similarity=similarity,
            )
        )

    return ConditionRun(
        condition=condition,
        available=True,
        reason="",
        semantic_live=semantic_live,
        metrics=tuple(metrics),
        answered=answered,
        would_block=would_block,
    )
