"""Deciding when a predicted span counts as having found a gold one.

The only piece of genuinely new logic in the harness, and the one every
detection number rests on, so it lives in its own module with its own tests.

One-to-one, always
------------------
Matching is an assignment, not a lookup. Without that constraint two
predictions overlapping one gold span would both count as true positives and
inflate precision, and one long prediction spanning three gold spans would count
three times and inflate recall. Both failures move a headline number in the
flattering direction, which is the direction that has to be hardest to reach by
accident.

Greedy assignment is exact at the thresholds used here
------------------------------------------------------
Candidates are taken in descending overlap. That is a heuristic in general, but
not at the thresholds this harness reports. Gold spans within one query never
overlap (the corpus enforces it) and merged predictions never overlap
(:func:`ppassist.detection.merge_spans` enforces it), and with both sides
disjoint no prediction can reach an IoU of 0.5 with two different gold spans at
once -- each would need to account for over half of it. So at ``threshold >=
0.5`` the assignment is forced and greedy is optimal rather than approximate.
Below 0.5 it is a heuristic again, which is one reason nothing here reports a
threshold that low.

A type confusion is not the same as a miss
------------------------------------------
An engine that finds the right characters and calls them the wrong thing has
done something different from an engine that found nothing, and a metric that
cannot tell them apart cannot say where to spend effort. :func:`compare`
therefore matches twice -- once requiring the label, then again on the leftovers
without it -- so the second pass identifies confusions and the remainder splits
cleanly into genuine misses and genuine spurious hits. For precision and recall a
confusion still counts both ways, as a false positive of the predicted label and
a false negative of the gold one; separating them is for the confusion matrix,
not a softening of the score.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ppassist.types import Span

__all__ = [
    "DEFAULT_IOU_THRESHOLD",
    "EXACT_THRESHOLD",
    "NOTHING",
    "Comparison",
    "Confusion",
    "Match",
    "MatchResult",
    "compare",
    "iou",
    "match_spans",
    "precision_recall_f1",
]

DEFAULT_IOU_THRESHOLD = 0.5
"""Overlap a prediction needs to be credited with a gold span.

The convention borrowed from object detection, and the loosest threshold at
which the assignment above stays forced. Reported alongside
:data:`EXACT_THRESHOLD` rather than instead of it.
"""

EXACT_THRESHOLD = 1.0
"""Threshold at which only identical offsets match.

Equivalent to the "strict" criterion in ``scripts/benchmark_detection.py``,
which is why the harness reports it: it is what makes the two implementations
checkable against each other instead of leaving the dissertation with two sets
of detection numbers and no way to reconcile them.
"""

NOTHING = "(none)"
"""Stand-in label for the empty side of a confusion pair.

A missed gold span is a confusion from its label to :data:`NOTHING`; a spurious
prediction is one from :data:`NOTHING` to its label. Giving the null case a name
lets the confusion matrix be square and total correctly, instead of misses and
over-firing living outside the table that is supposed to account for everything.
"""


def iou(first: Span, second: Span) -> float:
    """Return the intersection-over-union of two spans' character ranges.

    Parameters
    ----------
    first, second
        The spans to compare. Offsets must index the same text.

    Returns
    -------
    float
        Overlapping characters divided by the characters either covers, in
        ``[0, 1]``. ``1.0`` exactly when the offsets are identical.

    Examples
    --------
    >>> def span(start, end):
    ...     return Span(text="x" * (end - start), start=start, end=end,
    ...                 entity_type="EMAIL", detector="t", confidence=1.0)
    >>> iou(span(0, 10), span(0, 10))
    1.0
    >>> iou(span(0, 10), span(5, 15))
    0.3333333333333333
    >>> iou(span(0, 5), span(5, 10))
    0.0
    """
    overlap = min(first.end, second.end) - max(first.start, second.start)
    if overlap <= 0:
        return 0.0
    union = max(first.end, second.end) - min(first.start, second.start)
    return overlap / union


@dataclass(frozen=True)
class Match:
    """One gold span credited to one prediction.

    Attributes
    ----------
    gold_index, predicted_index
        Positions in the sequences handed to :func:`match_spans`.
    overlap
        The :func:`iou` of the pair, kept so a boundary disagreement can be
        quantified rather than merely counted.
    """

    gold_index: int
    predicted_index: int
    overlap: float


@dataclass(frozen=True)
class MatchResult:
    """The outcome of one assignment pass.

    Attributes
    ----------
    matches
        Pairs meeting the threshold, in gold order.
    unmatched_gold, unmatched_predicted
        Indices left over on each side, ascending.
    """

    matches: tuple[Match, ...]
    unmatched_gold: tuple[int, ...]
    unmatched_predicted: tuple[int, ...]


def match_spans(
    gold: Sequence[Span],
    predicted: Sequence[Span],
    *,
    threshold: float = DEFAULT_IOU_THRESHOLD,
    require_label: bool = True,
) -> MatchResult:
    """Assign predictions to gold spans, one to one.

    Parameters
    ----------
    gold
        Ground-truth spans for one query.
    predicted
        What the engine found in the same query.
    threshold
        Minimum :func:`iou` for a pair to be eligible. ``1.0`` requires
        identical offsets.
    require_label
        Require the entity types to be equal. Set ``False`` for the second pass
        that identifies type confusions.

    Returns
    -------
    MatchResult
        The assignment and both sets of leftovers.

    Examples
    --------
    >>> def span(start, end, label="EMAIL"):
    ...     return Span(text="x" * (end - start), start=start, end=end,
    ...                 entity_type=label, detector="t", confidence=1.0)
    >>> result = match_spans([span(0, 10)], [span(1, 10)])
    >>> result.matches[0].gold_index, round(result.matches[0].overlap, 2)
    (0, 0.9)

    A prediction of the wrong type does not match, and both sides are reported
    as leftovers so the caller can classify the disagreement:

    >>> result = match_spans([span(0, 10, "PERSON")], [span(0, 10, "ORG")])
    >>> result.matches, result.unmatched_gold, result.unmatched_predicted
    ((), (0,), (0,))
    """
    candidates: list[tuple[float, int, int]] = []
    for gold_index, gold_span in enumerate(gold):
        for predicted_index, predicted_span in enumerate(predicted):
            if require_label and gold_span.entity_type != predicted_span.entity_type:
                continue
            overlap = iou(gold_span, predicted_span)
            if overlap >= threshold and overlap > 0.0:
                candidates.append((overlap, gold_index, predicted_index))

    # Descending overlap, then ascending indices: the tie-break is what makes
    # the assignment reproducible when two candidates are equally good.
    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))

    matches: list[Match] = []
    used_gold: set[int] = set()
    used_predicted: set[int] = set()
    for overlap, gold_index, predicted_index in candidates:
        if gold_index in used_gold or predicted_index in used_predicted:
            continue
        used_gold.add(gold_index)
        used_predicted.add(predicted_index)
        matches.append(Match(gold_index, predicted_index, overlap))

    matches.sort(key=lambda match: match.gold_index)
    return MatchResult(
        matches=tuple(matches),
        unmatched_gold=tuple(i for i in range(len(gold)) if i not in used_gold),
        unmatched_predicted=tuple(i for i in range(len(predicted)) if i not in used_predicted),
    )


@dataclass(frozen=True)
class Confusion:
    """A prediction that found the right place and the wrong label.

    Attributes
    ----------
    gold_index, predicted_index
        Positions in the sequences handed to :func:`compare`.
    gold_label, predicted_label
        What the corpus said, and what the engine said.
    overlap
        The :func:`iou` of the pair.
    """

    gold_index: int
    predicted_index: int
    gold_label: str
    predicted_label: str
    overlap: float


@dataclass(frozen=True)
class Comparison:
    """Everything that happened in one query, with nothing left over.

    The four fields partition both sequences: every gold span appears in exactly
    one of ``matches``, ``confusions`` or ``missed``, and every prediction in
    exactly one of ``matches``, ``confusions`` or ``spurious``. That is what lets
    the confusion matrix be checked against the raw counts instead of trusted.

    Attributes
    ----------
    matches
        Right place, right label.
    confusions
        Right place, wrong label.
    missed
        Gold indices no prediction came near.
    spurious
        Prediction indices that came near no gold span. On a clean example every
        prediction lands here.
    """

    matches: tuple[Match, ...]
    confusions: tuple[Confusion, ...]
    missed: tuple[int, ...]
    spurious: tuple[int, ...]

    @property
    def true_positives(self) -> int:
        """Predictions credited with a gold span."""
        return len(self.matches)

    @property
    def false_positives(self) -> int:
        """Predictions crediting nothing: spurious hits plus wrong labels."""
        return len(self.spurious) + len(self.confusions)

    @property
    def false_negatives(self) -> int:
        """Gold spans nothing was credited with: misses plus wrong labels."""
        return len(self.missed) + len(self.confusions)


def compare(
    gold: Sequence[Span],
    predicted: Sequence[Span],
    *,
    threshold: float = DEFAULT_IOU_THRESHOLD,
) -> Comparison:
    """Classify every gold span and every prediction for one query.

    Two passes: label-aware for the true positives, then label-agnostic over the
    leftovers to separate type confusions from outright misses and spurious
    hits. See the module docstring for why the distinction is kept even though
    precision and recall do not use it.

    Parameters
    ----------
    gold
        Ground-truth spans.
    predicted
        What the engine found.
    threshold
        Minimum :func:`iou`, applied to both passes.

    Returns
    -------
    Comparison
        A partition of both sequences.

    Examples
    --------
    A right answer, a mislabelled one and an invented one:

    >>> def span(start, end, label):
    ...     return Span(text="x" * (end - start), start=start, end=end,
    ...                 entity_type=label, detector="t", confidence=1.0)
    >>> outcome = compare(
    ...     [span(0, 5, "EMAIL"), span(10, 20, "PERSON")],
    ...     [span(0, 5, "EMAIL"), span(10, 20, "ORG"), span(30, 35, "PHONE")],
    ... )
    >>> outcome.true_positives, outcome.false_positives, outcome.false_negatives
    (1, 2, 1)
    >>> outcome.confusions[0].gold_label, outcome.confusions[0].predicted_label
    ('PERSON', 'ORG')
    >>> outcome.spurious
    (2,)
    """
    labelled = match_spans(gold, predicted, threshold=threshold, require_label=True)

    leftover_gold = list(labelled.unmatched_gold)
    leftover_predicted = list(labelled.unmatched_predicted)
    unlabelled = match_spans(
        [gold[i] for i in leftover_gold],
        [predicted[i] for i in leftover_predicted],
        threshold=threshold,
        require_label=False,
    )

    confusions = tuple(
        Confusion(
            gold_index=leftover_gold[match.gold_index],
            predicted_index=leftover_predicted[match.predicted_index],
            gold_label=gold[leftover_gold[match.gold_index]].entity_type,
            predicted_label=predicted[leftover_predicted[match.predicted_index]].entity_type,
            overlap=match.overlap,
        )
        for match in unlabelled.matches
    )

    return Comparison(
        matches=labelled.matches,
        confusions=confusions,
        missed=tuple(leftover_gold[i] for i in unlabelled.unmatched_gold),
        spurious=tuple(leftover_predicted[i] for i in unlabelled.unmatched_predicted),
    )


def precision_recall_f1(
    true_positives: int, false_positives: int, false_negatives: int
) -> tuple[float, float, float]:
    """Return precision, recall and F1 for one set of counts.

    A zero denominator yields ``0.0`` rather than raising or producing ``nan``:
    the harness reports per-type rows for labels that may have no gold spans or
    no predictions at all, and a table full of ``nan`` is harder to read than one
    whose zeros are explained by the support column beside them.

    Parameters
    ----------
    true_positives, false_positives, false_negatives
        Counts, from :class:`Comparison` or summed across queries.

    Returns
    -------
    tuple[float, float, float]
        Precision, recall, F1.

    Examples
    --------
    >>> precision_recall_f1(8, 2, 2)
    (0.8, 0.8, 0.8000000000000002)
    >>> precision_recall_f1(0, 0, 0)
    (0.0, 0.0, 0.0)
    """
    predicted_total = true_positives + false_positives
    gold_total = true_positives + false_negatives
    precision = true_positives / predicted_total if predicted_total else 0.0
    recall = true_positives / gold_total if gold_total else 0.0
    denominator = precision + recall
    f1 = 2 * precision * recall / denominator if denominator else 0.0
    return precision, recall, f1
