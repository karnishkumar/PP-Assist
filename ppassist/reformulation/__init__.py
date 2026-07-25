"""Safe query reformulation and sanitization.

Takes a query and the spans detected in it, rewrites each span according to a
policy, and returns three things: the text that may be sent to a provider, the
local mapping that turns the answer back into one about real values, and a
record of what was done to every span.

The public entry points
-----------------------
:func:`~ppassist.reformulation.sanitizer.sanitize`
    Query and detection in, ``(sanitized_query, mapping, reformulations)`` out.
    What the pipeline calls.
:func:`~ppassist.reformulation.sanitizer.de_pseudonymize`
    Response and mapping in, response about real values out. The other end of
    the round trip.
:class:`~ppassist.reformulation.sanitizer.Sanitizer`
    Holds one session so surrogates stay stable across several queries.
:func:`~ppassist.reformulation.sanitizer.residual_leaks`
    The postcondition check: which originals, if any, survived.

Where the decisions live
------------------------
Nowhere in :mod:`~ppassist.reformulation.sanitizer`. Which strategy applies to
which label is :data:`~ppassist.reformulation.strategies.DEFAULT_POLICY`, a
plain table the caller may replace wholesale or per span, so a user overriding
one span in the interface and phase 10 ablating a whole policy are the same
operation. The sanitizer assembles text and enforces invariants; it chooses
nothing.

The invariant this module owns
------------------------------
Only :attr:`~ppassist.reformulation.sanitizer.SanitizationResult.sanitized_query`
may cross the network boundary. The mapping beside it holds the real values,
exists so the response can be re-hydrated locally, and must never be sent to a
provider, written to a remote log, or returned by a public API endpoint.

The one exception is opt-in and loud:
:mod:`~ppassist.reformulation.llm_rewrite` sends the **raw** query to a model,
because a model cannot remove specifics it has not been shown. It is off unless
a rewriter is passed in, its output is verified locally rather than trusted, and
it is accepted only when it neutralised every detected span.
"""

from __future__ import annotations

from ppassist.reformulation.llm_rewrite import (
    LlmRewrite,
    LlmRewriter,
    RewriteClient,
    parse_rewrite_response,
)
from ppassist.reformulation.sanitizer import (
    SanitizationResult,
    Sanitizer,
    de_pseudonymize,
    residual_leaks,
    sanitize,
)
from ppassist.reformulation.strategies import (
    DEFAULT_POLICY,
    DEFAULT_UNKNOWN_STRATEGY,
    GENERALIZATIONS,
    PSEUDONYM_PROVIDERS,
    STRATEGIES,
    ReformulationSession,
    apply_strategy,
    dp_numeric,
    generalize,
    keep,
    pseudonymize,
    redact,
    remove,
    strategy_for,
)
from ppassist.types import Reformulation, ReformulationStrategy

__all__ = [
    "DEFAULT_POLICY",
    "DEFAULT_UNKNOWN_STRATEGY",
    "GENERALIZATIONS",
    "PSEUDONYM_PROVIDERS",
    "STRATEGIES",
    "LlmRewrite",
    "LlmRewriter",
    "Reformulation",
    "ReformulationSession",
    "ReformulationStrategy",
    "RewriteClient",
    "SanitizationResult",
    "Sanitizer",
    "apply_strategy",
    "de_pseudonymize",
    "dp_numeric",
    "generalize",
    "keep",
    "parse_rewrite_response",
    "pseudonymize",
    "redact",
    "remove",
    "residual_leaks",
    "sanitize",
    "strategy_for",
]
