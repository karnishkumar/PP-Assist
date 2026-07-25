"""Synthetic, span-labelled corpus generation for evaluating PP-Assist.

Produces the ground truth the later modules are measured against:
:mod:`ppassist.detection` on span precision and recall, and
:mod:`ppassist.scoring` on error against ``gold_risk``.

Sub-modules
-----------
``risk_rubric``
    The deterministic ground-truth risk rubric and the closed
    :class:`~ppassist.data_gen.risk_rubric.EntityType` taxonomy.
``generator``
    Seeded generation of labelled queries with exact character offsets.
``build_dataset``
    CLI that writes the train/test splits and a human-readable preview.
``enron_loader``
    Real-email evaluation pipeline over the public Enron corpus: a seeded
    sample of cleaned bodies, a hand-annotatable subset, and a loader that
    returns the same :class:`SyntheticExample` schema once a human has labelled
    it. The synthetic-to-real gap it enables stays unmeasured until then.

The synthetic corpus here is fabricated by Faker or by local providers -- no
real personal data enters *it*. The Enron products are the sole exception: they
are real correspondence, git-ignored, evaluation-only, and never fetched
implicitly. See :mod:`ppassist.data_gen.enron_loader`.
"""

from __future__ import annotations

from ppassist.data_gen.enron_loader import (
    AnnotationItem,
    CandidateSpan,
    EnronDocument,
    build_annotation_template,
    load_annotated,
    sample_documents,
)
from ppassist.data_gen.generator import (
    LabeledSpan,
    SyntheticExample,
    SyntheticQueryGenerator,
    generate_dataset,
)
from ppassist.data_gen.risk_rubric import (
    EntityType,
    RiskBreakdown,
    compute_gold_risk,
    explain_gold_risk,
)

__all__ = [
    "AnnotationItem",
    "CandidateSpan",
    "EnronDocument",
    "EntityType",
    "LabeledSpan",
    "RiskBreakdown",
    "SyntheticExample",
    "SyntheticQueryGenerator",
    "build_annotation_template",
    "compute_gold_risk",
    "explain_gold_risk",
    "generate_dataset",
    "load_annotated",
    "sample_documents",
]
