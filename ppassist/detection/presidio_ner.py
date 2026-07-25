"""Presidio-backed detection of entities that have no fixed shape.

Names, organisations and places cannot be matched by a regex -- they are
recognised from context by a statistical model. This layer wraps Microsoft
Presidio's :class:`~presidio_analyzer.AnalyzerEngine`, which combines a spaCy
NER pipeline with its own recogniser set, and translates the result into
PP-Assist's vocabulary.

Label translation
-----------------
Presidio's label set is its own: ``EMAIL_ADDRESS``, ``PHONE_NUMBER``,
``IBAN_CODE``, ``ORGANIZATION``. :data:`PRESIDIO_LABEL_MAP` renames those to
:class:`~ppassist.types.EntityLabel` members so this layer's output can be
compared with the pattern layer's and scored against the gold corpus. Labels
with no mapping -- ``URL``, ``CRYPTO``, ``NRP``, the US-specific identifiers --
are passed through **unchanged** rather than dropped: they are real findings,
and silently discarding them would understate what the engine detected.

Two structural mismatches with the gold corpus
----------------------------------------------
Both were measured during development and are reported rather than patched
around, because papering over them here would corrupt the evaluation:

1. **Presidio has no ``ADDRESS`` entity.** It has ``LOCATION``, which covers a
   city or country but not a full postal address. On a corpus address it
   typically emits several adjacent fragments -- an ``ORGANIZATION`` for the
   building name, a ``PERSON`` for the street, a ``LOCATION`` for the town --
   instead of one span. ``LOCATION`` is mapped to ``ADDRESS`` as the closest
   available label, so a partial hit is recorded as a partial hit.
2. **``DATE_TIME`` is broader than ``DATE_OF_BIRTH``.** It maps to the generic
   :attr:`~ppassist.types.EntityLabel.DATE`, and also fires on relative
   expressions such as "each month" in text containing nothing sensitive.

Both mean the raw Presidio numbers on this corpus will look worse than a reader
might expect. That is the honest measurement: the corpus labels whole addresses
and Presidio does not detect whole addresses.

Cost
----
Importing this module costs the ``presidio_analyzer`` import (~0.9 s measured
locally). *Constructing* the engine additionally loads the spaCy model and takes
seconds more, so it is deferred to first use and then cached per configuration.
A test that only exercises :mod:`ppassist.detection.pattern` can import that
module directly and pay neither cost.
"""

from __future__ import annotations

from functools import lru_cache

from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer
from presidio_analyzer.nlp_engine import NlpEngineProvider

from ppassist.config import get_settings
from ppassist.detection.pattern import ni_number_is_valid
from ppassist.types import EntityLabel, Span

__all__ = [
    "DEFAULT_MIN_SCORE",
    "PRESIDIO_LABEL_MAP",
    "PresidioDetector",
    "UkNiNumberRecognizer",
    "build_analyzer",
    "build_ni_recognizer",
    "to_canonical_label",
]

DETECTOR_NAME = "presidio"
"""Value stamped onto :attr:`ppassist.types.Span.detector` by this layer."""

DEFAULT_MIN_SCORE = 0.4
"""Minimum Presidio score kept.

Presidio emits very low-confidence guesses alongside real findings: a nine-digit
phone fragment came back as ``US_DRIVER_LICENSE`` at 0.01 and
``US_BANK_NUMBER`` at 0.05 during development. The threshold is on *score*, not
on entity type, so it discards noise without disabling any recogniser -- a US
identifier pasted by a user is still detected when Presidio is actually
confident about it.
"""

PRESIDIO_LABEL_MAP: dict[str, str] = {
    "PERSON": EntityLabel.PERSON.value,
    "EMAIL_ADDRESS": EntityLabel.EMAIL.value,
    "PHONE_NUMBER": EntityLabel.PHONE.value,
    "CREDIT_CARD": EntityLabel.CREDIT_CARD.value,
    "IBAN_CODE": EntityLabel.IBAN.value,
    "IP_ADDRESS": EntityLabel.IP_ADDRESS.value,
    "DATE_TIME": EntityLabel.DATE.value,
    "ORGANIZATION": EntityLabel.ORG.value,
    "ORG": EntityLabel.ORG.value,
    "LOCATION": EntityLabel.ADDRESS.value,
    "GPE": EntityLabel.ADDRESS.value,
    "US_PASSPORT": EntityLabel.PASSPORT.value,
    "UK_NI_NUMBER": EntityLabel.UK_NI_NUMBER.value,
}
"""Presidio label -> PP-Assist label. Unlisted labels pass through unchanged."""


def to_canonical_label(presidio_label: str) -> str:
    """Translate one Presidio label into PP-Assist's vocabulary.

    Parameters
    ----------
    presidio_label
        Label as Presidio reported it.

    Returns
    -------
    str
        The canonical label, or ``presidio_label`` unchanged when the engine
        reported something outside :data:`PRESIDIO_LABEL_MAP`.
    """
    return PRESIDIO_LABEL_MAP.get(presidio_label, presidio_label)


NI_PATTERN_SCORE = 0.90
"""Score for a shape-valid NI match.

Below the pattern layer's 0.95 on purpose. Both layers recognise the same
format, but only the pattern layer's result has been through an independent
validator, so on an exact tie the merge stage should keep the pattern span and
attribute it to the layer that actually decided it.
"""


class UkNiNumberRecognizer(PatternRecognizer):
    """Presidio recogniser for UK National Insurance numbers.

    Presidio ships no UK NI recogniser. Without one it labelled a real NI number
    ``US_DRIVER_LICENSE`` at 0.30 during development -- wrong type, and below any
    usable threshold. Registering this one makes Presidio and the pattern layer
    agree on the *name* ``UK_NI_NUMBER``, so the merge stage sees one entity
    supported by two detectors rather than a conflict between two entities.

    The regex mirrors :data:`ppassist.detection.pattern.PATTERN_RULES` and the
    prefix check reuses
    :func:`~ppassist.detection.pattern.ni_number_is_valid`, so the two layers
    cannot drift apart on what counts as a valid NI number.
    """

    def __init__(self) -> None:
        super().__init__(
            supported_entity="UK_NI_NUMBER",
            name="UkNiNumberRecognizer",
            patterns=[
                Pattern(
                    name="uk_ni_number",
                    regex=(
                        r"(?<![A-Za-z0-9])[A-CEGHJ-PR-TW-Z][A-CEGHJ-NPR-TW-Z]"
                        r"[ ]?\d{2}[ ]?\d{2}[ ]?\d{2}[ ]?[A-D](?![A-Za-z0-9])"
                    ),
                    score=NI_PATTERN_SCORE,
                )
            ],
            context=["national insurance", "ni number", "nino"],
        )

    def validate_result(self, pattern_text: str) -> bool | None:
        """Invalidate matches using an unissued prefix.

        Returning ``False`` drives Presidio's score to zero, dropping the
        match. Returning ``None`` -- rather than ``True`` -- leaves
        :data:`NI_PATTERN_SCORE` in place, because Presidio promotes a ``True``
        result to a score of 1.0, which would overstate what a format check can
        establish.

        Parameters
        ----------
        pattern_text
            The matched text, as Presidio found it.

        Returns
        -------
        bool | None
            ``False`` for an unissued prefix, otherwise ``None``.
        """
        return None if ni_number_is_valid(pattern_text) else False


def build_ni_recognizer() -> UkNiNumberRecognizer:
    """Construct the custom UK National Insurance recogniser."""
    return UkNiNumberRecognizer()


@lru_cache(maxsize=4)
def build_analyzer(spacy_model: str | None = None) -> AnalyzerEngine:
    """Build (and cache) a Presidio analyzer using the configured spaCy model.

    Parameters
    ----------
    spacy_model
        spaCy pipeline to load. Defaults to :attr:`Settings.spacy_model`.

    Returns
    -------
    AnalyzerEngine
        An engine with the custom UK NI recogniser registered.

    Raises
    ------
    OSError
        If the spaCy model is not installed. This is deliberately fatal rather
        than degraded: unlike the semantic layer, NER is a core dependency and
        silently returning no names would make the engine look accurate while
        detecting nothing.
    """
    model = spacy_model or get_settings().spacy_model
    provider = NlpEngineProvider(
        nlp_configuration={
            "nlp_engine_name": "spacy",
            "models": [{"lang_code": "en", "model_name": model}],
        }
    )
    analyzer = AnalyzerEngine(nlp_engine=provider.create_engine(), supported_languages=["en"])
    analyzer.registry.add_recognizer(build_ni_recognizer())
    return analyzer


class PresidioDetector:
    """Detection layer backed by a Presidio analyzer.

    Parameters
    ----------
    min_score
        Presidio scores below this are discarded. See
        :data:`DEFAULT_MIN_SCORE`.
    spacy_model
        Override the configured spaCy pipeline; mainly for experiments that
        compare model sizes.
    analyzer
        A pre-built engine, injected so a unit test can supply a fake and run
        without loading spaCy at all.

    Notes
    -----
    The analyzer is built lazily on first :meth:`detect` call rather than in
    ``__init__``, so importing this module -- or constructing the detector in a
    collection-time fixture -- costs nothing.
    """

    def __init__(
        self,
        min_score: float = DEFAULT_MIN_SCORE,
        spacy_model: str | None = None,
        analyzer: AnalyzerEngine | None = None,
    ) -> None:
        self.min_score = min_score
        self._spacy_model = spacy_model
        self._analyzer = analyzer

    @property
    def name(self) -> str:
        """Identifier stamped onto every span from this layer."""
        return DETECTOR_NAME

    @property
    def analyzer(self) -> AnalyzerEngine:
        """The underlying engine, built and cached on first access."""
        if self._analyzer is None:
            self._analyzer = build_analyzer(self._spacy_model)
        return self._analyzer

    def detect(self, text: str) -> list[Span]:
        """Run the analyzer and translate its results into spans.

        Parameters
        ----------
        text
            The raw query.

        Returns
        -------
        list[Span]
            Candidate spans above :attr:`min_score`, sorted by
            ``(start, end, entity_type)`` so the order does not depend on
            recogniser registration order.
        """
        if not text.strip():
            return []
        results = self.analyzer.analyze(text=text, language="en")
        spans = [
            Span(
                text=text[result.start : result.end],
                start=result.start,
                end=result.end,
                entity_type=to_canonical_label(result.entity_type),
                detector=self.name,
                # Presidio scores can exceed 1.0 after context enhancement.
                confidence=min(float(result.score), 1.0),
            )
            for result in results
            if result.score >= self.min_score and result.end > result.start
        ]
        spans.sort(key=lambda span: (span.start, span.end, span.entity_type))
        return spans
