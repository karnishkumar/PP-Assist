"""Provider-agnostic LLM clients.

One interface, three backends, chosen by ``LLM_PROVIDER``: OpenAI over the
official SDK, Ollama over HTTP, and a canned offline mock. Callers ask
:func:`get_client` for a client and never learn which one they got, so swapping a
hosted provider for a local one -- the thing a privacy project most wants to make
easy -- is an environment variable rather than a code change.

The public entry points
-----------------------
:func:`get_client`
    Build the configured client. What :mod:`ppassist.pipeline` calls to send
    text that has already been sanitized.
:func:`get_raw_text_client`
    The same, for the two callers whose input has *not* been sanitized. Refuses
    unless the operator has said raw text may leave the machine.
:class:`~ppassist.llm.base.LLMClient`
    The protocol: ``complete``, ``complete_json``, ``describe``.
:class:`~ppassist.llm.base.LLMError`
    The one exception type a caller has to know about.

What this package does not see
------------------------------
The placeholder mapping, ever. A client receives a string and returns a string;
re-hydration happens in :func:`ppassist.reformulation.sanitizer.de_pseudonymize`
after the response has come back. Nothing here can log, cache or transmit an
original value because nothing here is given one.

What it *may* see is raw text, in exactly two situations, both recorded in
``docs/limitations.md`` §4: the semantic detection layer and the LLM rewriter
must show a model the query to do their jobs. A client still cannot tell
sanitized text from raw text and does not guess -- that check belongs where the
spans are known, which is :func:`ppassist.pipeline.Pipeline.run`. What this
package *can* do is refuse to hand those two callers a provider at all unless
the operator has enabled it, and that is :func:`get_raw_text_client`. The
distinction is in the factory rather than in the client because it is a decision
about the caller, not about the backend.
"""

from __future__ import annotations

import logging
from functools import cache

from ppassist.config import LLMProvider, get_settings
from ppassist.llm.base import (
    BaseClient,
    LLMClient,
    LLMConfigurationError,
    LLMError,
    LLMJSONError,
    LLMResponseError,
    LLMUnavailableError,
)
from ppassist.llm.mock import MockClient
from ppassist.llm.ollama_client import OllamaClient
from ppassist.llm.openai_client import OpenAIClient

__all__ = [
    "BaseClient",
    "LLMClient",
    "LLMConfigurationError",
    "LLMError",
    "LLMJSONError",
    "LLMProvider",
    "LLMResponseError",
    "LLMUnavailableError",
    "MockClient",
    "OllamaClient",
    "OpenAIClient",
    "get_client",
    "get_raw_text_client",
    "reset_client_cache",
]

logger = logging.getLogger(__name__)


@cache
def _shared_client(provider: LLMProvider) -> LLMClient:
    """Build and cache one client per provider.

    Cached because both hosted backends hold a connection pool that should be
    reused across the many calls a single evaluation run makes, and because
    :func:`ppassist.detection.detect` constructs its semantic layer afresh on
    every query.
    """
    if provider is LLMProvider.OPENAI:
        return OpenAIClient()
    if provider is LLMProvider.OLLAMA:
        return OllamaClient()
    msg = f"no client implementation for provider {provider!r}"
    raise LLMConfigurationError(msg)


def get_client(provider: LLMProvider | None = None) -> LLMClient:
    """Return the configured LLM client.

    Parameters
    ----------
    provider
        Backend to build. Defaults to the configured ``LLM_PROVIDER``.

    Returns
    -------
    LLMClient
        A ready client. Constructing one performs **no** network call: it
        validates configuration and never a credential. A missing API key is a
        construction failure because it is free to check and because the two
        callers that build a client speculatively read that failure as "this
        layer is unavailable"; whether the key *works* needs a request and is
        left to one. :class:`~ppassist.llm.openai_client.OpenAIClient` documents
        why the line falls exactly there.

    Raises
    ------
    LLMConfigurationError
        If the provider has no implementation, or is configured incompletely.

    Notes
    -----
    The two real backends are cached and shared; :class:`~ppassist.llm.mock.MockClient`
    is not. A mock records every call it receives, and a shared recorder would
    silently accumulate one test's prompts into another's assertions.

    This is the factory for text that has already been sanitized. Callers
    holding raw text want :func:`get_raw_text_client` instead.

    Examples
    --------
    >>> client = get_client(LLMProvider.MOCK)
    >>> client.describe()
    {'provider': 'mock', 'model': 'canned'}
    """
    resolved = get_settings().llm_provider if provider is None else provider
    if resolved is LLMProvider.MOCK:
        return MockClient()
    return _shared_client(resolved)


def get_raw_text_client(purpose: str) -> LLMClient | None:
    """Return a client permitted to receive **raw, unsanitized** query text.

    Two components in this project have to read a query before it has been
    sanitized: :mod:`ppassist.detection.semantic`, which cannot judge what is
    sensitive without seeing it, and
    :mod:`ppassist.reformulation.llm_rewrite`, which cannot remove specifics it
    has not been shown. Both are the documented exceptions to the invariant that
    only sanitized text crosses the network, and both fail open, which is
    precisely why they need a gate: a component that silently disables itself on
    failure will also silently *enable* itself the moment a provider appears in
    ``.env``.

    So the permission is a setting rather than an argument. Before this existed
    the invariant held only as long as every caller remembered to pass
    ``use_semantic=False``, and a run's compliance could not be read off its
    configuration afterwards. Now it can: ``ALLOW_RAW_QUERY_TO_PROVIDER`` is one
    boolean, recorded with every other setting, and it is what any evaluation
    involving these layers has to report.

    Parameters
    ----------
    purpose
        Human-readable name of the calling layer, used in the log line. It is
        the only thing distinguishing the two disclosures in an operator's log.

    Returns
    -------
    LLMClient | None
        A client, or ``None`` when raw text may not leave -- which the caller
        must treat as "this layer is unavailable", never as an error.

    Notes
    -----
    Two deliberate boundaries on what this gate covers.

    ``LLM_PROVIDER=mock`` is exempt, because nothing leaves the process. Gating
    it would only make the offline demo and the test suite unable to exercise
    layers that carry no risk in that configuration, which would trade real
    coverage for no privacy.

    A client passed explicitly to :class:`~ppassist.detection.semantic.SemanticDetector`
    or :class:`~ppassist.reformulation.llm_rewrite.LlmRewriter` bypasses this
    function entirely, and that is correct rather than a hole: the setting
    governs what the *ambient* configuration does on a caller's behalf. Handing a
    layer a client you constructed yourself is already an explicit act.
    """
    settings = get_settings()
    resolved = settings.llm_provider

    if resolved is LLMProvider.MOCK:
        return MockClient()

    if not settings.allow_raw_query_to_provider:
        logger.warning(
            "%s is disabled: it would send the raw, unsanitized query to "
            "provider %r and ALLOW_RAW_QUERY_TO_PROVIDER is false",
            purpose,
            resolved.value,
        )
        return None

    try:
        client = _shared_client(resolved)
    except LLMError as exc:
        logger.warning("%s is disabled: no client could be built: %s", purpose, exc)
        return None

    if resolved is not LLMProvider.OLLAMA:
        # Enabled *and* hosted is the least defensible configuration this
        # project supports, so it says so every time rather than once at
        # startup, where a long-running process would print it before anyone
        # was reading.
        logger.warning(
            "%s is sending the raw, unsanitized query to hosted provider %r; "
            "a local model keeps this trade-off small (see docs/limitations.md section 4)",
            purpose,
            resolved.value,
        )
    return client


def reset_client_cache() -> None:
    """Discard the cached clients.

    Needed after changing settings in a long-lived process -- a test that
    overrides ``LLM_PROVIDER``, or a notebook re-reading ``.env``. Pair it with
    ``get_settings.cache_clear()``, which is where the changed value comes from.
    """
    _shared_client.cache_clear()
