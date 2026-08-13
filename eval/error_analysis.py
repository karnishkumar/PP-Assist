"""Every detection error, sorted into a labelled taxonomy of failure modes.

Run from the repository root::

    python -m eval.error_analysis
    python -m eval.error_analysis --split data/synthetic_train.jsonl --snippets 5

:mod:`eval.detection_eval` already lists every false positive and false negative
individually. A list of 46 mistakes is evidence; it is not yet an argument. This
module takes the same errors and asks the question the list cannot answer on its
own -- *why* did each one happen, and *which layer* was in a position to prevent
it -- so the write-up can say where the engine fails and what a fix would have to
change, rather than only how often it fails.

The classification is mechanical, and that is the point
-------------------------------------------------------
A taxonomy assembled by reading the errors and deciding what each one "looks
like" is a researcher's opinion wearing a table's clothes, and it cannot be
regenerated or checked. Every mode here is instead a **rule over observable
evidence** -- overlap with a gold span, how many predictions landed on it, the
``detector`` each prediction stamped itself with, whether the corpus ever labels
the predicted type at all. The rules form a priority ladder, first match wins, so
each error lands in exactly one mode and the modes partition the errors. Where an
error satisfies several rules the ladder decides, which is a stated convention
rather than a judgement call; ``failure_instances.csv`` carries the raw evidence
columns beside the assigned mode, so a reader who prefers a different cut can
make it from the same file.

Which layer is responsible is measured, not assumed
----------------------------------------------------
For a false positive it is simply ``Span.detector``: the layer stamped its own
name on the span. For a miss there is no such stamp -- nothing was produced --
so responsibility is derived from a **coverage map**: which layers emitted which
entity types anywhere in this split. A gold type that appears nowhere in that map
has no detector at all, which is a structurally different failure from a type
that has one and missed an instance of it. That distinction is what separates
``no_detector_for_type`` from ``pattern_miss`` and ``model_miss``, and it is read
off the run rather than off a table of what the layers are supposed to cover.

The map is built from :func:`eval.corpus.detect_split_by_layer`, which runs each
layer **on its own**, because the merged output cannot answer the question.
:func:`~ppassist.detection.merge_spans` keeps one span per region, so a value
that both the pattern layer and Presidio found appears once, under whichever
detector won the overlap -- and reading capability off that would credit the
winner and erase the other. Running the layers separately also makes one further
failure mode observable: a span some layer *did* find correctly which is absent
from the merged answer. ``lost_in_merge`` is that case, and it is the only mode
here that would indict the engine's own overlap resolution rather than a
detector.

What this module cannot see
---------------------------
Two of the failure causes worth naming are not observable on this corpus and are
reported as such rather than inferred:

- **Relational and indirect reference.** The generator writes direct mentions, so
  the corpus contains no "my wife" standing in for a name. The mode is declared
  and will read zero here; :mod:`eval.adversarial` is where such references
  exist, because it constructs them, and its relational row is the measurement.
- **Ambiguity in the human sense.** ``ambiguous_common_noun`` keys on
  orthography -- an all-lowercase or very short span carries none of the evidence
  a proper noun would -- not on whether a reader would find the context genuinely
  ambiguous. It is named for the mechanism it tests, not for the intuition it
  gestures at.

This module only measures. Nothing here is fitted to the corpus and no number
writes back into :mod:`ppassist`.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from eval.corpus import DEFAULT_SPLIT, Example, detect_split, detect_split_by_layer, load_split
from eval.matching import DEFAULT_IOU_THRESHOLD, Comparison, compare, iou
from eval.report import RESULTS_DIR, EvalOutput, new_figure, print_output, save_figure, write_csv
from ppassist.detection.address import DETECTOR_NAME as ADDRESS_LAYER
from ppassist.detection.pattern import DETECTOR_NAME as PATTERN_LAYER
from ppassist.types import DetectionResult, Span

__all__ = [
    "DETERMINISTIC_LAYERS",
    "FALSE_NEGATIVE",
    "FALSE_POSITIVE",
    "MODES",
    "FailureInstance",
    "FailureMode",
    "ModeSummary",
    "analyse",
    "coverage_map",
    "main",
    "mode_summaries",
    "run",
    "snippet",
]

FALSE_NEGATIVE = "false negative"
"""Side label for a gold span the engine did not find."""

FALSE_POSITIVE = "false positive"
"""Side label for a prediction crediting no gold span."""

NO_LAYER = "(none)"
"""Recorded when no layer could have been responsible, because none covers the type."""

DETERMINISTIC_LAYERS = frozenset({PATTERN_LAYER, ADDRESS_LAYER})
"""Layers that implement a published format rather than a learned model.

The names are **imported** from the layers themselves rather than written out
here, so renaming a detector cannot silently reclassify every miss it was
responsible for. Membership is what separates :data:`pattern_miss` from
:data:`model_miss`: the pattern layer implements Luhn, ISO 13616, the NI prefix
rules and the UK postcode format, so a value it misses is a value whose surface
form fell outside a published specification. A statistical layer missing one
means only that the model did not recognise it, which is a different problem with
a different fix.
"""

SNIPPET_CONTEXT = 34
"""Characters of surrounding text kept either side of a span in a snippet."""

DEFAULT_SNIPPETS = 3
"""Real examples shown per mode in the markdown report."""


@dataclass(frozen=True)
class FailureMode:
    """One named way the engine gets a span wrong.

    Attributes
    ----------
    key
        Stable identifier, used as the CSV key and the chart label. It must not
        change once a count is reported under it.
    side
        :data:`FALSE_NEGATIVE` or :data:`FALSE_POSITIVE`.
    title
        Human-readable name for a table heading.
    rule
        The mechanical test, in words. Carried into the CSV and the report so the
        classification can be checked against the instances rather than trusted.
    meaning
        What landing in this mode says about the engine, and what a fix would
        have to change. This is the sentence the taxonomy exists to support.
    """

    key: str
    side: str
    title: str
    rule: str
    meaning: str


MODES: tuple[FailureMode, ...] = (
    FailureMode(
        key="lost_in_merge",
        side=FALSE_NEGATIVE,
        title="A layer found it; overlap resolution dropped it",
        rule="some layer, run on its own, produced a span matching this gold span in both "
        "extent and label, and the merged answer contains no such match",
        meaning="The only mode here that indicts the engine's own overlap resolution rather "
        "than a detector. The evidence existed and was discarded, so the fix is in merge.py -- "
        "either its ranking, or its choice to drop a losing span whole rather than trim it back "
        "to the part that did not overlap -- and it costs no new detection capability at all.",
    ),
    FailureMode(
        key="type_confusion",
        side=FALSE_NEGATIVE,
        title="Right place, wrong label",
        rule="matching found a prediction covering this gold span at or above the "
        "IoU threshold, but carrying a different entity type",
        meaning="The text was found; the vocabulary disagreed. Sanitisation still removes the "
        "value, so a confusion costs accuracy without costing disclosure -- unless the two "
        "labels carry different strategies, in which case the wrong one is applied.",
    ),
    FailureMode(
        key="no_detector_for_type",
        side=FALSE_NEGATIVE,
        title="No layer covers this entity type",
        rule="no span of this gold label was produced anywhere in the split, by any layer",
        meaning="A structural gap rather than an accuracy shortfall: there is nothing to tune, "
        "because nothing is looking. Every instance of the type is missed by construction and "
        "reaches the boundary intact.",
    ),
    FailureMode(
        key="entity_fragmented",
        side=FALSE_NEGATIVE,
        title="Split into pieces",
        rule="two or more predictions overlap this gold span, none of them matching it",
        meaning="The engine saw the parts and not the whole. The value is partly neutralised, so "
        "this fails safer than a clean miss, but a strict metric scores it zero and the "
        "uncovered joining text stays in the query.",
    ),
    FailureMode(
        key="boundary_mismatch",
        side=FALSE_NEGATIVE,
        title="Found, but the edges are wrong",
        rule="exactly one prediction overlaps this gold span, below the IoU threshold",
        meaning="The engine is looking in the right place and disagrees about the extent. The "
        "sanitizer replaces the characters a span covers, so the uncovered remainder of the "
        "value is left in the query verbatim.",
    ),
    FailureMode(
        key="pattern_miss",
        side=FALSE_NEGATIVE,
        title="Format outside the published rule",
        rule="no prediction overlaps this gold span, and a deterministic layer is observed to "
        "emit this type elsewhere in the split",
        meaning="A value of a type the format layers do cover, written in a form their "
        "specification does not admit. The fix is a rule change, and it is checkable against a "
        "published standard rather than against this corpus.",
    ),
    FailureMode(
        key="model_miss",
        side=FALSE_NEGATIVE,
        title="The model did not recognise it",
        rule="no prediction overlaps this gold span, and only statistical layers are observed "
        "to emit this type",
        meaning="The type has a detector and the detector had no opinion here. The fix is model "
        "capability -- more or better training data, or a different model -- not a rule.",
    ),
    FailureMode(
        key="relational_reference",
        side=FALSE_NEGATIVE,
        title="Indirect reference, no identifying string",
        rule="the gold value is an indirect reference carrying no identifying string; this "
        "corpus contains none, so the mode is declared and reads zero here",
        meaning="Nothing string-based can recover a disclosure made by relation ('my wife', "
        "'her GP'). Only a layer that reads meaning can. eval.adversarial constructs these "
        "cases and measures them; this split cannot.",
    ),
    FailureMode(
        key="type_confusion",
        side=FALSE_POSITIVE,
        title="Right place, wrong label",
        rule="this prediction covers a gold span at or above the IoU threshold but carries a "
        "different entity type",
        meaning="The mirror image of the false-negative row of the same name: one event, "
        "counted on both sides, because precision and recall do not forgive a right-place "
        "wrong-label prediction.",
    ),
    FailureMode(
        key="fragment_of_gold",
        side=FALSE_POSITIVE,
        title="A piece of a larger entity",
        rule="this prediction lies entirely inside a gold span it did not match",
        meaning="Over-segmentation, the companion of entity_fragmented. It removes real "
        "sensitive characters while scoring as an error, so precision understates what the "
        "engine achieved in disclosure terms.",
    ),
    FailureMode(
        key="boundary_mismatch",
        side=FALSE_POSITIVE,
        title="Overlaps a gold span, wrong extent",
        rule="this prediction overlaps a gold span without being contained in it, below the "
        "IoU threshold",
        meaning="The same event as the false-negative row of the same name, seen from the "
        "prediction side.",
    ),
    FailureMode(
        key="unmodelled_label",
        side=FALSE_POSITIVE,
        title="A label the corpus never uses",
        rule="the predicted entity type appears in no gold span anywhere in the split",
        meaning="The detector vocabulary is open and the gold vocabulary is closed, so such a "
        "prediction can never match and always costs precision. Whether it is wrong depends on "
        "the rubric's scope, not on the engine: the span may be a real date or URL the corpus "
        "simply does not model.",
    ),
    FailureMode(
        key="ambiguous_common_noun",
        side=FALSE_POSITIVE,
        title="No orthographic evidence of a name",
        rule="the predicted text is entirely lower-case, or is three characters or fewer, and "
        "overlaps no gold span",
        meaning="A common noun or an abbreviation read as an entity. This is the precision cost "
        "of a statistical layer that generalises past capitalisation, and it is the mode that "
        "grows on real prose, where lower-case sentences are ordinary.",
    ),
    FailureMode(
        key="spurious_elsewhere",
        side=FALSE_POSITIVE,
        title="Invented, with no gold nearby",
        rule="the prediction overlaps no gold span and matches no earlier rule",
        meaning="A capitalised phrase read as an entity where the corpus labels nothing. On a "
        "clean query this is unambiguous over-firing; elsewhere it is the engine finding "
        "proper-noun shapes the rubric does not treat as sensitive.",
    ),
)
"""The failure modes, in ladder order within each side. First match wins.

Two keys appear on both sides -- ``type_confusion`` and ``boundary_mismatch`` --
because a single event *is* both a false positive and a false negative. They are
listed twice rather than once so each side's table accounts for all of its own
errors, exactly as :class:`eval.matching.Comparison` partitions both sequences
rather than one.
"""


@dataclass(frozen=True)
class FailureInstance:
    """One error, with the evidence that put it in its mode.

    Attributes
    ----------
    example_id
        Corpus identifier, so any row can be traced back to its query.
    side
        :data:`FALSE_NEGATIVE` or :data:`FALSE_POSITIVE`.
    mode
        The assigned :attr:`FailureMode.key`.
    entity_type
        The gold label on a miss, the predicted label on a false positive.
    counterpart_type
        The other side's label where there is one: the predicted label of a
        confusion, or :data:`~eval.matching.NOTHING` where nothing was there.
    layer
        The layer that produced the span, or -- for a miss -- the layers observed
        to cover this type, or :data:`NO_LAYER` when none does.
    on_clean_text
        Whether the query carried no gold spans at all. Kept as its own column so
        the clean-text false-positive count of ``CHANGELOG.md`` §8 is recoverable
        from this file whatever mode the row landed in.
    found_by
        Layers whose own unmerged output matched this gold span, on a miss; empty
        on a false positive, where the layer is already named. Non-empty on a
        miss means the evidence existed and the merged answer lost it.
    overlaps
        How many predictions overlapped the gold span, on a miss; how many gold
        spans this prediction overlapped, on a false positive. The evidence
        behind the fragmentation and boundary rules.
    best_overlap
        The largest IoU involved, ``0.0`` when nothing overlapped.
    start, end, text
        Offsets and the exact substring, from the corpus on a miss and from the
        engine on a false positive.
    snippet
        The value in its surrounding sentence, with the span marked.
    """

    example_id: str
    side: str
    mode: str
    entity_type: str
    counterpart_type: str
    layer: str
    found_by: str
    on_clean_text: bool
    overlaps: int
    best_overlap: float
    start: int
    end: int
    text: str
    snippet: str

    def as_row(self) -> dict[str, object]:
        """Render as a row of ``failure_instances.csv``, in column order."""
        return {
            "example_id": self.example_id,
            "side": self.side,
            "mode": self.mode,
            "entity_type": self.entity_type,
            "counterpart_type": self.counterpart_type,
            "layer": self.layer,
            "found_by": self.found_by,
            "on_clean_text": self.on_clean_text,
            "overlaps": self.overlaps,
            "best_overlap": self.best_overlap,
            "start": self.start,
            "end": self.end,
            "text": self.text,
            "snippet": self.snippet,
        }


@dataclass(frozen=True)
class ModeSummary:
    """One mode's aggregate row.

    Attributes
    ----------
    mode
        The :class:`FailureMode` this summarises.
    count
        Instances assigned to it.
    share
        Fraction of that side's errors, in ``[0, 1]``.
    entity_types
        ``label:count`` pairs, most frequent first.
    layers
        ``layer:count`` pairs, most frequent first.
    instances
        The instances themselves, in corpus order, for the snippet listing.
    """

    mode: FailureMode
    count: int
    share: float
    entity_types: str
    layers: str
    instances: tuple[FailureInstance, ...]

    def as_row(self) -> dict[str, object]:
        """Render as a row of ``failure_taxonomy.csv``, in column order."""
        example = self.instances[0] if self.instances else None
        return {
            "side": self.mode.side,
            "mode": self.mode.key,
            "title": self.mode.title,
            "count": self.count,
            "share": self.share,
            "entity_types": self.entity_types,
            "layers": self.layers,
            "rule": self.mode.rule,
            "example_id": example.example_id if example else "",
            "example_snippet": example.snippet if example else "",
        }


def snippet(text: str, start: int, end: int, *, context: int = SNIPPET_CONTEXT) -> str:
    """Return the span in its surrounding text, with the span marked.

    Parameters
    ----------
    text
        The full query.
    start, end
        Half-open offsets of the span within it.
    context
        Characters kept either side.

    Returns
    -------
    str
        The excerpt, with ``>>`` and ``<<`` around the span and an ellipsis where
        the query continues. Newlines are flattened so the excerpt stays one CSV
        cell and one table row.

    Examples
    --------
    >>> snippet("Please email amy@example.com about the invoice.", 13, 28, context=6)
    '...email >>amy@example.com<< about...'
    >>> snippet("amy@example.com", 0, 15)
    '>>amy@example.com<<'
    """
    left = max(0, start - context)
    right = min(len(text), end + context)
    prefix = "..." if left > 0 else ""
    suffix = "..." if right < len(text) else ""
    body = f"{text[left:start]}>>{text[start:end]}<<{text[end:right]}"
    return f"{prefix}{body}{suffix}".replace("\n", " ").replace("\r", " ")


def coverage_map(
    by_layer: Mapping[str, Sequence[DetectionResult]],
) -> dict[str, tuple[str, ...]]:
    """Return which layers are capable of emitting which entity types.

    This is what makes layer attribution for a *miss* a measurement rather than
    an assumption. Nothing is read from a table of what each layer is supposed to
    cover; a type is covered if and only if some layer was observed to produce it
    somewhere in the split.

    Parameters
    ----------
    by_layer
        Each layer's own output over the split, from
        :func:`eval.corpus.detect_split_by_layer`. Unmerged, because the merged
        answer keeps one span per region and so under-reports every layer that
        lost an overlap.

    Returns
    -------
    dict[str, tuple[str, ...]]
        Entity type to the sorted layer names that produced it.

    Examples
    --------
    >>> def result(label):
    ...     return DetectionResult(original_text="x", spans=[
    ...         Span(text="x", start=0, end=1, entity_type=label,
    ...              detector="ignored", confidence=1.0)])
    >>> coverage_map({"pattern": [result("EMAIL")],
    ...               "presidio": [result("EMAIL"), result("PERSON")]})
    {'EMAIL': ('pattern', 'presidio'), 'PERSON': ('presidio',)}
    """
    seen: dict[str, set[str]] = defaultdict(set)
    for layer, detections in by_layer.items():
        for detection in detections:
            for span in detection.spans:
                seen[span.entity_type].add(layer)
    return {label: tuple(sorted(layers)) for label, layers in sorted(seen.items())}


def _found_by(
    target: Span,
    layer_spans: Mapping[str, Sequence[Span]],
    threshold: float,
) -> tuple[str, ...]:
    """Return the layers whose own output matches ``target`` in extent and label.

    The same criterion :mod:`eval.matching` scores with, applied one layer at a
    time. A non-empty result for a span the merged answer missed is the evidence
    behind :data:`lost_in_merge`.
    """
    return tuple(
        sorted(
            layer
            for layer, spans in layer_spans.items()
            if any(
                span.entity_type == target.entity_type and iou(target, span) >= threshold
                for span in spans
            )
        )
    )


def _gold_vocabulary(examples: Sequence[Example]) -> frozenset[str]:
    """Return the entity types the corpus actually labels.

    Read from the split rather than imported from
    :mod:`ppassist.data_gen.risk_rubric`: the harness measures against the
    committed file, and importing the generator would make the yardstick depend
    on the thing that produced it (``CHANGELOG.md`` §2).
    """
    return frozenset(value.entity_type for example in examples for value in example.gold)


def _overlaps(target: Span, others: Sequence[Span]) -> list[tuple[int, float]]:
    """Return ``(index, iou)`` for every span in ``others`` touching ``target``."""
    return [
        (index, overlap)
        for index, other in enumerate(others)
        if (overlap := iou(target, other)) > 0.0
    ]


def _layers_of(spans: Sequence[Span], indices: Sequence[int]) -> str:
    """Join the layer names behind a set of predictions, de-duplicated and sorted."""
    return " ".join(sorted({spans[index].detector for index in indices}))


def _classify_missed(
    example: Example,
    gold: Sequence[Span],
    predicted: Sequence[Span],
    index: int,
    coverage: Mapping[str, tuple[str, ...]],
    layer_spans: Mapping[str, Sequence[Span]],
    threshold: float,
) -> FailureInstance:
    """Assign one missed gold span to a mode, by the false-negative ladder."""
    span = gold[index]
    touching = _overlaps(span, predicted)
    best = max((overlap for _, overlap in touching), default=0.0)
    covering = coverage.get(span.entity_type, ())
    found_by = _found_by(span, layer_spans, threshold)

    if found_by:
        mode, layer = "lost_in_merge", " ".join(found_by)
    elif not covering:
        mode, layer = "no_detector_for_type", NO_LAYER
    elif len(touching) >= 2:
        mode = "entity_fragmented"
        layer = _layers_of(predicted, [i for i, _ in touching])
    elif len(touching) == 1:
        mode = "boundary_mismatch"
        layer = _layers_of(predicted, [touching[0][0]])
    elif set(covering) & DETERMINISTIC_LAYERS:
        # Any deterministic layer covering the type means a published-format rule
        # exists that should have caught this, and a rule fix is available and
        # checkable. That is the useful distinction, so it outranks the fact that
        # a statistical layer may also cover the type and also missed it.
        mode, layer = "pattern_miss", " ".join(covering)
    else:
        mode, layer = "model_miss", " ".join(covering)

    counterpart = (
        " ".join(sorted({predicted[i].entity_type for i, _ in touching})) if touching else "(none)"
    )
    return FailureInstance(
        example_id=example.id,
        side=FALSE_NEGATIVE,
        mode=mode,
        entity_type=span.entity_type,
        counterpart_type=counterpart,
        layer=layer,
        found_by=" ".join(found_by),
        on_clean_text=example.is_clean,
        overlaps=len(touching),
        best_overlap=best,
        start=span.start,
        end=span.end,
        text=span.text,
        snippet=snippet(example.text, span.start, span.end),
    )


def _classify_spurious(
    example: Example,
    gold: Sequence[Span],
    predicted: Sequence[Span],
    index: int,
    vocabulary: frozenset[str],
) -> FailureInstance:
    """Assign one spurious prediction to a mode, by the false-positive ladder."""
    span = predicted[index]
    touching = _overlaps(span, gold)
    best = max((overlap for _, overlap in touching), default=0.0)
    contained = [i for i, _ in touching if gold[i].start <= span.start and span.end <= gold[i].end]

    if contained:
        mode = "fragment_of_gold"
    elif touching:
        mode = "boundary_mismatch"
    elif span.entity_type not in vocabulary:
        mode = "unmodelled_label"
    elif span.text.islower() or len(span.text) <= 3:
        mode = "ambiguous_common_noun"
    else:
        mode = "spurious_elsewhere"

    counterpart = " ".join(sorted({gold[i].entity_type for i, _ in touching})) or "(none)"
    return FailureInstance(
        example_id=example.id,
        side=FALSE_POSITIVE,
        mode=mode,
        entity_type=span.entity_type,
        counterpart_type=counterpart,
        layer=span.detector,
        found_by="",
        on_clean_text=example.is_clean,
        overlaps=len(touching),
        best_overlap=best,
        start=span.start,
        end=span.end,
        text=span.text,
        snippet=snippet(example.text, span.start, span.end),
    )


def _confusion_instances(
    example: Example,
    gold: Sequence[Span],
    predicted: Sequence[Span],
    outcome: Comparison,
) -> list[FailureInstance]:
    """Record each type confusion twice: once on each side it costs."""
    instances: list[FailureInstance] = []
    for confusion in outcome.confusions:
        missed = gold[confusion.gold_index]
        guess = predicted[confusion.predicted_index]
        instances.append(
            FailureInstance(
                example_id=example.id,
                side=FALSE_NEGATIVE,
                mode="type_confusion",
                entity_type=confusion.gold_label,
                counterpart_type=confusion.predicted_label,
                layer=guess.detector,
                found_by="",
                on_clean_text=example.is_clean,
                overlaps=1,
                best_overlap=confusion.overlap,
                start=missed.start,
                end=missed.end,
                text=missed.text,
                snippet=snippet(example.text, missed.start, missed.end),
            )
        )
        instances.append(
            FailureInstance(
                example_id=example.id,
                side=FALSE_POSITIVE,
                mode="type_confusion",
                entity_type=confusion.predicted_label,
                counterpart_type=confusion.gold_label,
                layer=guess.detector,
                found_by="",
                on_clean_text=example.is_clean,
                overlaps=1,
                best_overlap=confusion.overlap,
                start=guess.start,
                end=guess.end,
                text=guess.text,
                snippet=snippet(example.text, guess.start, guess.end),
            )
        )
    return instances


def analyse(
    examples: Sequence[Example],
    detections: Sequence[DetectionResult],
    by_layer: Mapping[str, Sequence[DetectionResult]],
    *,
    threshold: float = DEFAULT_IOU_THRESHOLD,
) -> tuple[FailureInstance, ...]:
    """Classify every detection error in a split.

    Parameters
    ----------
    examples
        The labelled split.
    detections
        The engine's **merged** output for each example, in the same order. This
        is what is scored, because it is what the sanitizer acts on.
    by_layer
        Each layer's own unmerged output over the same examples, from
        :func:`eval.corpus.detect_split_by_layer`. Used only for attribution --
        which layers cover a type, and whether one found a span the merged answer
        lost.
    threshold
        IoU a prediction needs to be credited with a gold span. The same
        criterion :mod:`eval.detection_eval` reports its headline at, so the
        instance count here equals that module's false-positive and
        false-negative totals.

    Returns
    -------
    tuple[FailureInstance, ...]
        One record per error, in corpus order, false negatives before false
        positives within each query.
    """
    coverage = coverage_map(by_layer)
    vocabulary = _gold_vocabulary(examples)
    instances: list[FailureInstance] = []

    for position, (example, detection) in enumerate(zip(examples, detections, strict=True)):
        gold = example.gold_spans()
        predicted = detection.spans
        outcome = compare(gold, predicted, threshold=threshold)
        layer_spans = {layer: results[position].spans for layer, results in by_layer.items()}

        instances.extend(_confusion_instances(example, gold, predicted, outcome))
        instances.extend(
            _classify_missed(example, gold, predicted, index, coverage, layer_spans, threshold)
            for index in outcome.missed
        )
        instances.extend(
            _classify_spurious(example, gold, predicted, index, vocabulary)
            for index in outcome.spurious
        )

    return tuple(instances)


def mode_summaries(instances: Sequence[FailureInstance]) -> list[ModeSummary]:
    """Aggregate instances into one row per declared mode, in ladder order.

    Every mode in :data:`MODES` gets a row, including those with no instances. A
    mode that reads zero is a finding -- ``relational_reference`` reading zero is
    the statement that this corpus cannot exercise it -- and dropping empty rows
    would hide exactly the cases the taxonomy was written to be honest about.

    Parameters
    ----------
    instances
        The classified errors.

    Returns
    -------
    list[ModeSummary]
        One summary per mode.
    """
    grouped: dict[tuple[str, str], list[FailureInstance]] = defaultdict(list)
    for instance in instances:
        grouped[(instance.side, instance.mode)].append(instance)

    totals = Counter(instance.side for instance in instances)

    def joined(counter: Counter[str]) -> str:
        return " ".join(
            f"{key}:{count}" for key, count in sorted(counter.items(), key=lambda i: (-i[1], i[0]))
        )

    summaries: list[ModeSummary] = []
    for mode in MODES:
        members = grouped.get((mode.side, mode.key), [])
        total = totals.get(mode.side, 0)
        summaries.append(
            ModeSummary(
                mode=mode,
                count=len(members),
                share=len(members) / total if total else 0.0,
                entity_types=joined(Counter(item.entity_type for item in members)),
                layers=joined(Counter(item.layer for item in members)),
                instances=tuple(members),
            )
        )
    return summaries


def _plot(summaries: Sequence[ModeSummary], directory: Path | None) -> Path:
    """Draw the modes as horizontal bars, ordered by count within each side."""
    populated = [summary for summary in summaries if summary.count]
    populated.sort(key=lambda summary: (summary.mode.side, summary.count))
    labels = [f"{summary.mode.key}" for summary in populated]
    counts = [summary.count for summary in populated]
    colours = [
        "#c1553c" if summary.mode.side == FALSE_NEGATIVE else "#3f6fb5" for summary in populated
    ]

    figure, axes = new_figure(width=8.4, height=0.42 * max(len(populated), 6) + 2.0)
    positions = range(len(populated))
    axes.barh(list(positions), counts, color=colours, height=0.66)
    for position, count in zip(positions, counts, strict=True):
        axes.text(count + 0.3, position, str(count), va="center", fontsize=8)

    axes.set_yticks(list(positions))
    axes.set_yticklabels(labels, fontsize=8)
    axes.set_xlim(0, max(counts, default=1) * 1.22)
    axes.set_xlabel("errors")
    axes.grid(axis="y", visible=False)
    axes.grid(axis="x", alpha=0.25, linewidth=0.6)
    axes.set_title(
        "Detection failure modes\n"
        "red: gold spans not found   blue: predictions crediting nothing",
        fontsize=10,
    )
    return save_figure(figure, "failure_modes.png", directory=directory)


def _report_markdown(
    summaries: Sequence[ModeSummary],
    examples: Sequence[Example],
    coverage: Mapping[str, tuple[str, ...]],
    threshold: float,
    snippets: int,
) -> str:
    """Assemble ``failure_taxonomy.md`` from the summaries and real snippets.

    No clock and no commit, so the file is byte-identical run to run like the
    CSVs beside it. ``eval/results/summary.md`` is the one report that carries a
    timestamp, because it is the human index of a whole run.
    """
    totals = {side: sum(s.count for s in summaries if s.mode.side == side) for side in
              (FALSE_NEGATIVE, FALSE_POSITIVE)}
    lines = [
        "# Detection failure taxonomy",
        "",
        f"Every detection error on {len(examples)} labelled queries, sorted by a priority ladder "
        f"of mechanical rules at IoU >= {threshold:g}. {totals[FALSE_NEGATIVE]} gold spans were "
        f"not found and {totals[FALSE_POSITIVE]} predictions credited nothing; a type confusion "
        "is one event counted on both sides, so the two totals overlap by the confusion count.",
        "",
        "The rules are stated beside each mode and the evidence behind every assignment is in "
        "`failure_instances.csv`, so the classification can be checked rather than believed. "
        "Modes are listed in ladder order and an error satisfying several rules is placed by the "
        "first that matches, so the modes partition the errors and the shares sum to 100%. "
        "Snippets are real corpus text, quoted verbatim -- synthetic, Faker-generated values on "
        "the default split, and personal data on any other.",
        "",
        "## Layer coverage observed in this run",
        "",
        "Which layers emitted which entity types, with each layer run **on its own**. A gold "
        "type absent from this table has no detector at all, which is what separates a "
        "structural gap from a missed instance. Types the corpus never labels appear here too "
        "-- an unmerged layer emits more than the engine keeps, and overlap resolution "
        "suppresses the rest.",
        "",
        "| Entity type | Layers observed |",
        "| --- | --- |",
    ]
    lines += [f"| {label} | {' '.join(layers)} |" for label, layers in sorted(coverage.items())]

    for side in (FALSE_NEGATIVE, FALSE_POSITIVE):
        side_rows = [summary for summary in summaries if summary.mode.side == side]
        lines += [
            "",
            f"## {side.capitalize()}s: {totals[side]} in total",
            "",
            "| Mode | Count | Share | Entity types | Layers |",
            "| --- | ---: | ---: | --- | --- |",
        ]
        lines += [
            f"| `{summary.mode.key}` | {summary.count} | {summary.share:.1%} | "
            f"{summary.entity_types or '--'} | {summary.layers or '--'} |"
            for summary in side_rows
        ]
        for summary in side_rows:
            lines += ["", f"### {summary.mode.title} (`{summary.mode.key}`) -- {summary.count}", ""]
            lines += [
                f"**Rule.** {summary.mode.rule}.",
                "",
                f"**What it means.** {summary.mode.meaning}",
            ]
            if summary.instances:
                lines += ["", "Examples:", ""]
                for instance in summary.instances[:snippets]:
                    lines.append(
                        f"- `{instance.example_id}` {instance.entity_type}"
                        f" (layer: {instance.layer}) -- {instance.snippet}"
                    )
                if summary.count > snippets:
                    lines.append(f"- ... and {summary.count - snippets} more in the CSV")
            else:
                lines += ["", "No instances on this split."]

    return "\n".join(lines).rstrip() + "\n"


def run(
    split: Path = DEFAULT_SPLIT,
    *,
    threshold: float = DEFAULT_IOU_THRESHOLD,
    snippets: int = DEFAULT_SNIPPETS,
    directory: Path | None = None,
) -> EvalOutput:
    """Classify the detection errors and write the taxonomy, instances and report.

    Parameters
    ----------
    split
        Corpus split to analyse.
    threshold
        IoU a prediction needs to be credited with a gold span.
    snippets
        Real examples shown per mode in the markdown report.
    directory
        Override the output directory. Tests use it so a run never writes into
        the checked-out results.

    Returns
    -------
    EvalOutput
        Headline counts, caveats and the files written.
    """
    examples = load_split(split)
    detections = detect_split(split)
    by_layer = detect_split_by_layer(split)

    instances = analyse(examples, detections, by_layer, threshold=threshold)
    summaries = mode_summaries(instances)
    coverage = coverage_map(by_layer)

    taxonomy_path = write_csv(
        "failure_taxonomy.csv", [summary.as_row() for summary in summaries], directory=directory
    )
    instances_path = write_csv(
        "failure_instances.csv", [instance.as_row() for instance in instances], directory=directory
    )
    figure_path = _plot(summaries, directory)

    report = _report_markdown(summaries, examples, coverage, threshold, snippets)
    report_path = (directory or RESULTS_DIR) / "failure_taxonomy.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")

    def top(side: str) -> ModeSummary | None:
        ranked = [summary for summary in summaries if summary.mode.side == side and summary.count]
        return max(ranked, key=lambda summary: summary.count, default=None)

    def describe(summary: ModeSummary | None) -> str:
        if summary is None:
            return "none"
        return f"{summary.mode.key} {summary.count} ({summary.share:.1%})"

    misses = [item for item in instances if item.side == FALSE_NEGATIVE]
    positives = [item for item in instances if item.side == FALSE_POSITIVE]
    structural = sum(1 for item in misses if item.mode == "no_detector_for_type")
    uncovered = sorted(_gold_vocabulary(examples) - set(coverage))

    headline = (
        ("queries", str(len(examples))),
        ("false negatives", str(len(misses))),
        ("false positives", str(len(positives))),
        ("modes populated", f"{sum(1 for s in summaries if s.count)} of {len(summaries)}"),
        ("largest miss mode", describe(top(FALSE_NEGATIVE))),
        ("largest false-positive mode", describe(top(FALSE_POSITIVE))),
        (
            "structural gaps",
            f"{structural} misses across {len(uncovered)} uncovered type(s): "
            f"{', '.join(uncovered) or 'none'}",
        ),
        (
            "false positives by layer",
            " ".join(
                f"{layer}:{count}"
                for layer, count in Counter(item.layer for item in positives).most_common()
            )
            or "none",
        ),
    )

    notes = (
        "Modes are assigned by a priority ladder of mechanical rules, first match wins, so the "
        "modes partition the errors. An error satisfying several rules is placed by the ladder; "
        "failure_instances.csv carries the evidence columns so a different cut can be made.",
        "Layer responsibility for a false positive is the detector's own stamp. For a miss it is "
        "derived from which layers were observed to emit that type anywhere in this run, not from "
        "a table of what each layer is meant to cover.",
        "relational_reference reads zero because the generator writes direct mentions only. "
        "eval.adversarial constructs indirect references and measures them; this split cannot.",
        "ambiguous_common_noun keys on orthography (lower-case, or three characters or fewer), "
        "not on whether a reader would find the context ambiguous.",
        "The snippets quote the corpus verbatim, so this directory is not a safe destination for "
        "a run over real personal data.",
    )

    return EvalOutput(
        name="Detection failure taxonomy",
        headline=headline,
        notes=notes,
        artifacts=(taxonomy_path, instances_path, figure_path, report_path),
    )


def main(argv: list[str] | None = None) -> int:
    """Run the error analysis from the command line.

    Returns
    -------
    int
        ``0`` on success, ``2`` if the split is missing.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--threshold", type=float, default=DEFAULT_IOU_THRESHOLD)
    parser.add_argument(
        "--snippets",
        type=int,
        default=DEFAULT_SNIPPETS,
        help="real examples shown per mode in the report (default 3)",
    )
    args = parser.parse_args(argv)

    try:
        output = run(args.split, threshold=args.threshold, snippets=args.snippets)
    except FileNotFoundError as exc:
        print(f"error: {exc}")
        return 2

    print_output(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
