"""Privacy-risk scoring.

Maps detected spans onto a ``0-100`` :class:`~ppassist.types.RiskScore`,
weighting entity labels by re-identification potential and raising the result
when quasi-identifiers that link to one person appear together. Every score
carries a per-span breakdown and a named factor list, so the number the user is
shown can always be taken apart into the reasons for it.

The public entry points
-----------------------
:func:`~ppassist.scoring.scorer.score_detection`
    Query in, :class:`~ppassist.types.RiskScore` out. What the pipeline calls.
:func:`~ppassist.scoring.scorer.explain_risk`
    The same, returning every intermediate term. What the UI and the evaluation
    harness call.
:class:`~ppassist.scoring.scorer.RiskScorer`
    Holds a configuration and reuses it across queries.

Where the numbers live
----------------------
Nowhere in :mod:`~ppassist.scoring.scorer`. Every weight, rule and threshold
comes from a :class:`~ppassist.scoring.weights.ScoringConfig`, which defaults to
the documented priors in :mod:`ppassist.scoring.weights` and can be overridden
from a JSON file named by ``SCORING_CONFIG_PATH``. Re-weighting a run is a
config change, not a code change -- which is what makes the phase 10 ablations
possible without touching the module under test.

What this module does not do
----------------------------
It does not detect, merge or de-duplicate, and it does not read detector
confidence. It scores the spans it is given. See the
:mod:`~ppassist.scoring.scorer` module docstring for why confidence is left out.
"""

from __future__ import annotations

from ppassist.scoring.scorer import (
    RiskScorer,
    ScoreExplanation,
    SpanContribution,
    TriggeredRule,
    explain_risk,
    score_detection,
)
from ppassist.scoring.weights import (
    DEFAULT_CO_OCCURRENCE_FAMILIES,
    DEFAULT_SCORING_CONFIG,
    DEFAULT_UNKNOWN_WEIGHT,
    DEFAULT_WEIGHTS,
    CategoryThresholds,
    CoOccurrenceRule,
    ScoringConfig,
    load_scoring_config,
)
from ppassist.types import RiskCategory, RiskScore

__all__ = [
    "DEFAULT_CO_OCCURRENCE_FAMILIES",
    "DEFAULT_SCORING_CONFIG",
    "DEFAULT_UNKNOWN_WEIGHT",
    "DEFAULT_WEIGHTS",
    "CategoryThresholds",
    "CoOccurrenceRule",
    "RiskCategory",
    "RiskScore",
    "RiskScorer",
    "ScoreExplanation",
    "ScoringConfig",
    "SpanContribution",
    "TriggeredRule",
    "explain_risk",
    "load_scoring_config",
    "score_detection",
]
