"""Multi-layer sensitive-data detection.

Turns a raw query into a :class:`~ppassist.types.DetectionResult` whose spans
are merged, de-duplicated and sorted by position.

The layers
----------
``pattern``
    Regex plus checksum validation for identifiers with a decidable shape --
    cards, IBANs, NI numbers, emails, IPs, dates. Highest confidence, because a
    validated match is a fact rather than a prediction.
``address``
    Assembles a whole postal address by walking left from a postcode. Exists
    because an address is the one gold entity type no other layer can return as
    a single span: Presidio has no address entity and reports the pieces as
    people, organisations and places.
``presidio``
    Microsoft Presidio over spaCy NER for entities with no fixed shape: people,
    organisations, places. Includes a custom UK National Insurance recogniser so
    both layers name that entity identically.
``trained``
    The fine-tuned token classifier from :mod:`ppassist.model_training`, in the
    same statistical-NER role as ``presidio`` but learned on the project's own
    labelled data. Present only when ``detector_mode`` selects it, and it needs
    the optional training extras and a saved model.
``semantic``
    An LLM reading the query for relational and implicit disclosure that neither
    of the above can see. Optional, off by default, and fail-open.
``merge``
    Reconciles them into one non-overlapping list.

Which layers run is set by ``detector_mode`` (see
:class:`ppassist.config.DetectorMode`): ``regex`` keeps only the deterministic
layers, ``presidio`` (the default) adds off-the-shelf NER, ``trained`` swaps in
the custom model, and ``ensemble`` runs both NERs and lets ``merge`` arbitrate.

Why several layers rather than the best one
-------------------------------------------
They fail differently. Regex cannot recognise a name; NER cannot verify a
checksum and mislabels a street as a person; neither can tell that "my
daughter's school" is a disclosure. Running them all and letting
:func:`~ppassist.detection.merge.merge_spans` arbitrate turns disagreement into
evidence rather than error -- and stamping each span with its ``detector`` keeps
the layers separable at evaluation time, so their individual contributions can
be measured and ablated.
"""

from __future__ import annotations

from collections.abc import Sequence

from ppassist.config import DetectorMode, get_settings
from ppassist.detection.address import AddressDetector
from ppassist.detection.base import Detector
from ppassist.detection.merge import merge_spans, spans_overlap
from ppassist.detection.pattern import PatternDetector, PatternRule
from ppassist.detection.presidio_ner import PresidioDetector
from ppassist.detection.semantic import SemanticDetector, SemanticFinding
from ppassist.detection.trained_ner import TrainedModelUnavailableError, TrainedNERDetector
from ppassist.types import DetectionResult

__all__ = [
    "AddressDetector",
    "DetectionResult",
    "Detector",
    "DetectorMode",
    "PatternDetector",
    "PatternRule",
    "PresidioDetector",
    "SemanticDetector",
    "SemanticFinding",
    "TrainedModelUnavailableError",
    "TrainedNERDetector",
    "default_detectors",
    "detect",
    "merge_spans",
    "spans_overlap",
]


def default_detectors(
    use_semantic: bool = False, *, mode: DetectorMode | None = None
) -> list[Detector]:
    """Build the layer stack the configured mode selects.

    The deterministic ``pattern`` and ``address`` layers are always present --
    a checksum-validated identifier or a postcode-anchored address is evidence a
    statistical model should never overrule. What ``mode`` changes is the
    statistical-NER layer beside them.

    Parameters
    ----------
    use_semantic
        Include the LLM layer. Off by default: it is the only layer that sends
        the raw query to a provider. Asking for it is necessary and not
        sufficient -- the layer also has to be permitted to see raw text by
        ``ALLOW_RAW_QUERY_TO_PROVIDER``, without which it is constructed but
        unavailable and contributes nothing. See
        :func:`ppassist.llm.get_raw_text_client`.
    mode
        Which stack to build. ``None`` (the default) reads
        :attr:`ppassist.config.Settings.detector_mode`, whose own default is
        ``presidio`` -- so the default stack is exactly
        ``pattern`` + ``address`` + ``presidio``, the engine every committed
        benchmark was measured against. See :class:`ppassist.config.DetectorMode`.

    Returns
    -------
    list[Detector]
        Layer instances, cheap to construct -- the Presidio engine, the trained
        model and the LLM client are all resolved on first use, not here.
    """
    resolved = get_settings().detector_mode if mode is None else mode
    detectors: list[Detector] = [PatternDetector(), AddressDetector()]
    if resolved in (DetectorMode.PRESIDIO, DetectorMode.ENSEMBLE):
        detectors.append(PresidioDetector())
    if resolved in (DetectorMode.TRAINED, DetectorMode.ENSEMBLE):
        detectors.append(TrainedNERDetector())
    if use_semantic:
        detectors.append(SemanticDetector())
    return detectors


def detect(
    text: str,
    use_semantic: bool = False,
    *,
    detectors: Sequence[Detector] | None = None,
) -> DetectionResult:
    """Detect sensitive spans in a query.

    Parameters
    ----------
    text
        The raw query, exactly as the user typed it.
    use_semantic
        Enable the LLM layer. Ignored when ``detectors`` is given.
    detectors
        Run these layers instead of the default stack. Injection point for
        tests and for ablation studies that need to measure one layer alone.

    Returns
    -------
    DetectionResult
        The original text together with merged, non-overlapping spans sorted by
        start offset.

    Notes
    -----
    A layer raising is *not* caught here. The semantic layer handles its own
    failures internally because it is optional; a failure in the pattern or
    Presidio layer means the engine is not working, and reporting an empty
    result would present a broken detector as a clean query -- the most
    dangerous possible failure mode for a privacy tool.

    Examples
    --------
    >>> result = detect("Card 4111111111111111 on file", detectors=[PatternDetector()])
    >>> [(s.entity_type, s.text) for s in result.spans]
    [('CREDIT_CARD', '4111111111111111')]
    """
    layers = default_detectors(use_semantic) if detectors is None else list(detectors)
    candidates = [span for layer in layers for span in layer.detect(text)]
    return DetectionResult(original_text=text, spans=merge_spans(candidates))
