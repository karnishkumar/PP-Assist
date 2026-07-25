"""Core data models shared by every PP-Assist module.

This module is deliberately dependency-light: it imports only the standard
library and :mod:`pydantic`. Nothing here may import spaCy, Presidio, an LLM
SDK or the web layer, because every other module depends on these types and
they must stay cheap to import from tests, scripts and notebooks.

The models form a pipeline:

``Span`` -> ``DetectionResult`` -> ``RiskScore`` -> ``Reformulation`` -> ``PipelineResult``
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator

__all__ = [
    "DetectionResult",
    "EntityLabel",
    "PipelineResult",
    "Reformulation",
    "ReformulationStrategy",
    "RiskCategory",
    "RiskScore",
    "Span",
]


class EntityLabel(StrEnum):
    """Canonical entity vocabulary that detectors normalise their labels to.

    Detectors speak different dialects: Presidio says ``EMAIL_ADDRESS``, spaCy
    says ``ORG``, our regex layer says ``EMAIL``. Comparing them, or scoring
    their output, requires one agreed set of names, and this enum is it.

    The first thirteen members mirror
    :class:`ppassist.data_gen.risk_rubric.EntityType` exactly, so detector
    output can be measured against the gold corpus without a translation step.
    That correspondence is pinned by a test rather than by an import, because
    the two vocabularies are owned by different layers and must be free to
    diverge deliberately rather than by accident.

    :attr:`DATE` has no gold counterpart on purpose. A detector can see that a
    string is a date but usually cannot see that it is a *birth* date, so the
    generic label exists to stop an unqualified date being scored as though it
    were a date of birth.

    This enum is **not** the type of :attr:`Span.entity_type`, which stays a
    free string. A detector that produces a label outside this vocabulary
    (Presidio's ``URL``, ``CRYPTO``, ``NRP``) passes it through verbatim rather
    than having it silently dropped or coerced into the nearest member.
    """

    PERSON = "PERSON"
    EMAIL = "EMAIL"
    PHONE = "PHONE"
    CREDIT_CARD = "CREDIT_CARD"
    UK_NI_NUMBER = "UK_NI_NUMBER"
    IBAN = "IBAN"
    ADDRESS = "ADDRESS"
    DATE_OF_BIRTH = "DATE_OF_BIRTH"
    MEDICAL_CONDITION = "MEDICAL_CONDITION"
    FINANCIAL_AMOUNT = "FINANCIAL_AMOUNT"
    IP_ADDRESS = "IP_ADDRESS"
    PASSPORT = "PASSPORT"
    ORG = "ORG"

    DATE = "DATE"
    """A date with no contextual evidence that it is a date of birth."""


class RiskCategory(StrEnum):
    """Coarse bucket that a numeric risk score falls into.

    The bucket is what the user interface shows; the numeric score is what the
    evaluation harness analyses. Thresholds are owned by the ``scoring``
    module, not by this enum.
    """

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class ReformulationStrategy(StrEnum):
    """How a single sensitive span is rewritten before the query is sent.

    Attributes
    ----------
    REDACT
        Replace the span with an opaque placeholder (``[EMAIL_1]``).
    PSEUDONYMIZE
        Replace the span with a realistic but fake surrogate (``Jane Doe``).
    GENERALIZE
        Replace the span with a less specific true value (``London`` -> ``the UK``).
    DP_NUMERIC
        Replace a numeric value with itself plus calibrated Laplace noise.
        **No formal differential-privacy guarantee is claimed** -- see
        :func:`ppassist.reformulation.strategies.dp_numeric`, which documents
        why the name describes the mechanism and not a proven property.
    REMOVE
        Delete the span entirely, keeping the surrounding text.
    KEEP
        Leave the span untouched; recorded so that "no action" is auditable.

    Only :attr:`REDACT`, :attr:`PSEUDONYMIZE` and :attr:`DP_NUMERIC` contribute
    to :attr:`Reformulation.mapping`, because only those three leave something
    in the sanitized query that a specific original can be restored from.
    :attr:`GENERALIZE` and :attr:`REMOVE` are lossy on purpose.
    """

    REDACT = "redact"
    PSEUDONYMIZE = "pseudonymize"
    GENERALIZE = "generalize"
    DP_NUMERIC = "dp_numeric"
    REMOVE = "remove"
    KEEP = "keep"


class Span(BaseModel):
    """A contiguous stretch of the raw query flagged as sensitive.

    Offsets are half-open Python string indices into the *original* query text,
    so ``raw_query[start:end] == text`` must hold for a well-formed span.

    Attributes
    ----------
    text
        The exact substring that was flagged.
    start
        Inclusive start offset into the original text.
    end
        Exclusive end offset into the original text.
    entity_type
        Entity label, e.g. ``EMAIL_ADDRESS`` or ``PERSON``. Kept as a free
        string rather than an enum so Presidio recognisers and custom
        detectors can contribute their own labels without a code change.
    detector
        Identifier of the component that produced the span, e.g. ``presidio``,
        ``regex`` or ``spacy``. Used to compare detectors during evaluation.
    confidence
        Detector confidence in ``[0.0, 1.0]``.
    """

    model_config = ConfigDict(frozen=True)

    text: str
    start: int = Field(ge=0)
    end: int = Field(ge=0)
    entity_type: str
    detector: str
    confidence: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _check_offsets(self) -> Span:
        """Reject spans whose offsets cannot describe a real substring."""
        if self.end <= self.start:
            msg = f"span end ({self.end}) must be greater than start ({self.start})"
            raise ValueError(msg)
        if len(self.text) != self.end - self.start:
            msg = (
                f"span text of length {len(self.text)} does not match "
                f"offset window [{self.start}, {self.end})"
            )
            raise ValueError(msg)
        return self


class DetectionResult(BaseModel):
    """Everything the detection stage found in one query.

    Attributes
    ----------
    original_text
        The unmodified user query the spans refer to.
    spans
        Detected sensitive spans. May be empty and may overlap; de-duplication
        and merging are the responsibility of the ``detection`` module.
    """

    original_text: str
    spans: list[Span] = Field(default_factory=list)


class RiskScore(BaseModel):
    """Calibrated privacy risk for a single query.

    Attributes
    ----------
    score
        Overall risk on a ``0-100`` scale, where 100 is most sensitive.
    category
        The bucket ``score`` falls into.
    per_span_contributions
        How much each span added to ``score``, keyed by the span index in the
        corresponding :class:`DetectionResult`. Keeping the breakdown makes the
        score explainable in the UI and auditable in the dissertation.
    factors
        Named multipliers or additive terms applied on top of the span
        contributions, e.g. ``{"co_occurrence": 1.4, "quasi_identifier": 1.1}``.
    """

    score: float = Field(ge=0.0, le=100.0)
    category: RiskCategory
    per_span_contributions: dict[int, float] = Field(default_factory=dict)
    factors: dict[str, float] = Field(default_factory=dict)


class Reformulation(BaseModel):
    """A proposed rewrite of one sensitive span.

    Attributes
    ----------
    strategy
        Which transformation was chosen.
    original_span
        The span this reformulation replaces.
    replacement
        The literal text substituted into the sanitized query. Empty string for
        :attr:`ReformulationStrategy.REMOVE`.
    mapping
        Placeholder-to-original lookup contributed by this reformulation, e.g.
        ``{"[EMAIL_1]": "ada@example.com"}``. Merged across reformulations to
        build :attr:`PipelineResult.mapping`, which is what allows the LLM
        response to be re-hydrated locally. This field holds real sensitive
        values and must never leave the user's machine.
    """

    strategy: ReformulationStrategy
    original_span: Span
    replacement: str
    mapping: dict[str, str] = Field(default_factory=dict)


class PipelineResult(BaseModel):
    """End-to-end record of one trip through PP-Assist.

    This is the object the API returns and the evaluation harness persists, so
    it carries both what the user saw and what was actually sent onward. Two
    pairs of fields exist precisely so those can differ and the difference can be
    measured: :attr:`raw_query` against :attr:`sanitized_query`, and
    :attr:`llm_response` against :attr:`display_response`.

    Attributes
    ----------
    raw_query
        The query exactly as typed by the user. Sensitive.
    privacy_on
        Whether sanitization ran. ``False`` is the **baseline control**: the raw
        query was sent, but detection and scoring still ran, so a baseline
        record says what *would* have been protected. Without that, the
        privacy-versus-utility comparison has no control arm.
    spans
        Sensitive spans detected in :attr:`raw_query`. Populated in both modes.
    risk
        Risk assessment of :attr:`raw_query` before sanitization. Populated in
        both modes.
    sanitized_query
        The text sent to the provider when :attr:`privacy_on`; ``None`` in
        baseline mode, where :attr:`raw_query` was sent instead. Use
        :attr:`sent_query` rather than reconstructing that rule.
    mapping
        Merged placeholder-to-original lookup used to sanitize the query and to
        re-hydrate the response. **Sensitive and local-only**: it must never be
        sent to a provider, written to a remote log, or returned by a public API
        endpoint. The API layer is responsible for dropping it from any response
        body.
    reformulations
        What was done to each span, in document order. Empty in baseline mode.
    llm_response
        Response text exactly as the provider returned it, or ``None`` when no
        call was made or the call failed. Keeping it unmodified is what lets the
        evaluation ask whether the *provider's own words* contained a real value.
    display_response
        :attr:`llm_response` with placeholders re-hydrated from :attr:`mapping`
        -- what the user reads. Equal to :attr:`llm_response` whenever the
        mapping is empty, which is the normal case for a generalized query.
        Sensitive.
    residual_leaks
        Detected spans whose original text still occurs in the text that was
        sent. Expected to be empty; a non-empty list means detection found a
        value in one place and missed a repeat of it elsewhere.
    blocked
        Whether the provider call was deliberately not made because
        :attr:`residual_leaks` was non-empty. A refusal, not a failure.
    error
        Why there is no response, when there is none. Distinct from
        :attr:`blocked`: a block is this system declining to send, an error is a
        call that did not work.
    provider, model
        What answered, recorded so a number can be traced to what produced it.
        ``mock`` here means no model was involved at all.
    semantic_used
        Whether the LLM detection layer ran. It sends the raw query to a
        provider, so any reported result must state this rather than leave it to
        be inferred from a config file.
    timings_ms
        Wall-clock milliseconds per stage: ``detect``, ``score``, ``sanitize``,
        ``llm``, ``rehydrate``, ``total``. Stages that did not run are absent
        rather than zero, so an omitted stage cannot be read as an instant one.
    """

    raw_query: str
    privacy_on: bool = True
    spans: list[Span] = Field(default_factory=list)
    risk: RiskScore | None = None
    sanitized_query: str | None = None
    mapping: dict[str, str] = Field(default_factory=dict)
    reformulations: list[Reformulation] = Field(default_factory=list)
    llm_response: str | None = None
    display_response: str | None = None
    residual_leaks: list[Span] = Field(default_factory=list)
    blocked: bool = False
    error: str | None = None
    provider: str | None = None
    model: str | None = None
    semantic_used: bool = False
    timings_ms: dict[str, float] = Field(default_factory=dict)

    @property
    def sent_query(self) -> str:
        """The text that actually crossed the network boundary.

        The sanitized query when privacy was on, the raw query otherwise. A
        property rather than a stored field so it cannot disagree with the two
        it is derived from -- this is the string an evaluation searches for
        leaked values, and a stale copy of it would quietly invalidate the
        headline privacy result.

        Returns
        -------
        str
            The outgoing query. Note that this returns text even when
            :attr:`blocked` is true, where nothing was sent; check that flag
            when the question is what left the machine rather than what would
            have.
        """
        if self.privacy_on and self.sanitized_query is not None:
            return self.sanitized_query
        return self.raw_query
