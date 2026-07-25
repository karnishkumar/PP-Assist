"""PP-Assist: a privacy-preserving interface between a user and an LLM.

The :mod:`ppassist` package holds the pure-Python, UI-agnostic core of the
system. It must never import from ``backend`` or depend on a web framework so
that the pipeline stays usable from scripts, notebooks and the evaluation
harness.

Sub-packages
------------
``detection``
    Locate sensitive spans in a raw query.
``scoring``
    Turn detected spans into a calibrated privacy-risk score.
``reformulation``
    Propose and apply safe rewrites of the risky spans.
``llm``
    Provider-agnostic clients for the downstream language model.
``logging_store``
    Persistence of queries, decisions and outcomes for research evaluation.
"""

from __future__ import annotations

from ppassist.types import (
    DetectionResult,
    PipelineResult,
    Reformulation,
    ReformulationStrategy,
    RiskCategory,
    RiskScore,
    Span,
)

__version__ = "0.1.0"

__all__ = [
    "DetectionResult",
    "PipelineResult",
    "Reformulation",
    "ReformulationStrategy",
    "RiskCategory",
    "RiskScore",
    "Span",
    "__version__",
]
