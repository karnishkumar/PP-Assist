"""The hosted backend, over the official OpenAI SDK.

Everything vendor-specific stops here: the SDK import, its exception hierarchy
and its response objects. What leaves this module is text or a
:class:`~ppassist.llm.base.LLMError`, which is what allows the rest of the
project -- including the whole test suite -- to run with the SDK absent and no
key set.

The import is deferred to the first call rather than done at module scope. The
package is a pinned dependency, but ``ppassist.llm`` is imported by the API's
hot path and by every test that touches detection, and neither should pay for an
SDK that a local-only deployment never uses.

The SDK's own retry loop is switched off
----------------------------------------
``max_retries=0`` on the constructor is deliberate and is not a hardening
choice. The SDK retries three times by default; leaving that on would mean one
"attempt" here is up to three requests, the two policies would multiply, and any
latency figure this project reported would be the sum of a policy nobody chose.
:class:`~ppassist.llm.base.BaseClient` owns the retries so a measured number
means something.
"""

from __future__ import annotations

import logging
from typing import Any

from ppassist.config import get_settings
from ppassist.llm.base import (
    BaseClient,
    LLMConfigurationError,
    LLMResponseError,
    LLMUnavailableError,
)

__all__ = ["OpenAIClient"]

logger = logging.getLogger(__name__)


class OpenAIClient(BaseClient):
    """Talks to OpenAI's chat completions endpoint.

    Parameters
    ----------
    model
        Model name. Defaults to the configured ``OPENAI_MODEL``.
    api_key
        Key to authenticate with. Defaults to the configured ``OPENAI_API_KEY``,
        which comes from the environment or ``.env``. **Never hard-code one**;
        the parameter exists so a caller managing several accounts can pass one
        it obtained itself, not so a key can be written into source.
    timeout, max_retries, temperature
        Override the configured defaults. See
        :class:`~ppassist.llm.base.BaseClient`.
    client
        A pre-built SDK client, used instead of constructing one. The injection
        point that lets the tests exercise every branch of this module -- error
        translation included -- with no network and no key.

    Raises
    ------
    LLMConfigurationError
        If no API key is configured.

    Notes
    -----
    Constructing a client validates its **configuration** but never its
    credentials, and never touches the network. The line between the two is
    load-bearing rather than fussy. A missing key is a fact available for free,
    and it has to be a construction failure: the semantic detector and the LLM
    rewriter both build a client speculatively and treat failure as "this layer
    is unavailable", so a client that constructed happily and failed on first
    use would report those layers as live. That would make
    :attr:`ppassist.types.PipelineResult.semantic_used` claim the raw query went
    to a provider on a machine where it went nowhere at all -- a false statement
    about disclosure in a document whose subject is disclosure. Whether the key
    *works* is a different question, needs a request, and is left to one.
    """

    provider = "openai"

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        *,
        timeout: float | None = None,
        max_retries: int | None = None,
        temperature: float | None = None,
        client: Any = None,  # noqa: ANN401 - the SDK type is unavailable when it is not installed
    ) -> None:
        settings = get_settings()
        super().__init__(
            model=settings.openai_model if model is None else model,
            timeout=settings.llm_timeout_seconds if timeout is None else timeout,
            max_retries=settings.llm_max_retries if max_retries is None else max_retries,
            temperature=settings.llm_temperature if temperature is None else temperature,
        )
        self._api_key = settings.openai_api_key if api_key is None else api_key
        self._client = client

        if client is None and not self._api_key:
            msg = (
                "no OpenAI API key configured; set OPENAI_API_KEY in .env, or "
                "set LLM_PROVIDER=ollama to run locally, or LLM_PROVIDER=mock "
                "to run with no provider at all"
            )
            raise LLMConfigurationError(msg)

    def _ensure_client(self) -> Any:  # noqa: ANN401 - see the constructor
        """Return the SDK client, building it on first use.

        The SDK object itself is built lazily even though the key was checked at
        construction: it opens a connection pool, and a speculative client that
        is never called should not leave one behind.

        Raises
        ------
        LLMConfigurationError
            If the ``openai`` package is not installed.
        """
        if self._client is not None:
            return self._client

        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover - the package is pinned
            msg = "the openai package is not installed; pip install -r requirements.txt"
            raise LLMConfigurationError(msg) from exc

        self._client = OpenAI(api_key=self._api_key, timeout=self.timeout, max_retries=0)
        return self._client

    def _generate(self, prompt: str, system: str | None) -> str:
        """Perform one chat completion and translate any vendor failure."""
        import openai

        client = self._ensure_client()
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
            )
        except (
            openai.APITimeoutError,
            openai.APIConnectionError,
            openai.RateLimitError,
            openai.InternalServerError,
        ) as exc:
            raise LLMUnavailableError(f"openai call failed: {exc}") from exc
        except (
            openai.AuthenticationError,
            openai.PermissionDeniedError,
            openai.NotFoundError,
        ) as exc:
            # A rejected key, a forbidden org or an unknown model. Retrying any
            # of these three just repeats the same rejection.
            raise LLMConfigurationError(f"openai rejected the request: {exc}") from exc
        except openai.APIError as exc:
            raise LLMResponseError(f"openai returned an error: {exc}") from exc

        return _extract_text(response)


def _extract_text(response: Any) -> str:  # noqa: ANN401 - see OpenAIClient.__init__
    """Pull the completion text out of an SDK response object.

    Raises
    ------
    LLMResponseError
        If the response carries no usable content. A successful call that
        returned nothing is a real outcome -- a refusal, or a stop reason hit at
        zero tokens -- and it must not be passed on as an empty string, which
        every caller downstream would read as "the model had nothing to say".
    """
    choices = getattr(response, "choices", None)
    if not choices:
        msg = "openai returned no choices"
        raise LLMResponseError(msg)

    content = getattr(choices[0].message, "content", None)
    if not isinstance(content, str) or not content.strip():
        finish = getattr(choices[0], "finish_reason", "unknown")
        msg = f"openai returned empty content (finish_reason={finish})"
        raise LLMResponseError(msg)
    return content
