"""The local backend, over Ollama's HTTP API.

Plain ``httpx`` against ``/api/generate`` rather than a client library: the
endpoint is three fields wide, and a dependency that wrapped it would be one
more thing to pin for no benefit.

This is the backend a privacy project should prefer, and the preference is
structural rather than stylistic. Two components in this repository knowingly
send the **raw** query to a model -- the semantic detection layer and the LLM
rewriter -- and both are only defensible when the model is running on the same
machine as the data. ``docs/limitations.md`` §4 records the trade-off; pointing
``LLM_PROVIDER=ollama`` at localhost is what makes it small.

It is also the only backend that can be seeded. ``options.seed`` is passed from
the global ``SEED``, which -- with a fixed model, quantisation and server version
-- gets closer to a reproducible run than a hosted provider can offer. Closer,
not equal: nothing here asserts it, and no result should claim it without having
checked the specific model.

Provider-side JSON modes are not used
-------------------------------------
Ollama accepts ``format: "json"`` and would constrain decoding for us. It is
left off so both backends parse the same way and a JSON failure rate measured on
one is comparable with the other. Using it here would silently make the local
backend better at a task the hosted one is being scored on.
"""

from __future__ import annotations

import logging
from typing import Any

import httpx

from ppassist.config import get_settings
from ppassist.llm.base import (
    BaseClient,
    LLMConfigurationError,
    LLMResponseError,
    LLMUnavailableError,
)

__all__ = ["OllamaClient"]

logger = logging.getLogger(__name__)

GENERATE_PATH = "/api/generate"
"""Endpoint used. ``/api/chat`` would also work; ``generate`` takes the system
prompt as a field and needs no message-list bookkeeping for a single turn."""

_RETRYABLE_STATUS = frozenset({408, 429, 500, 502, 503, 504})
"""HTTP statuses worth trying again. Everything else is a fact about the request."""


class OllamaClient(BaseClient):
    """Talks to a local Ollama server.

    Parameters
    ----------
    model
        Model tag, e.g. ``llama3``. Must already be pulled on the server;
        Ollama answers 404 otherwise, which is reported as a configuration
        error because no amount of retrying will pull it.
    host
        Base URL. Defaults to the configured ``OLLAMA_HOST``.
    timeout, max_retries, temperature
        Override the configured defaults.
    seed
        Passed to the server as ``options.seed``. Defaults to the global
        ``SEED``.
    transport
        An ``httpx`` transport used instead of a real connection. The injection
        point the tests use, so this module's error translation is exercised
        without a server running.
    """

    provider = "ollama"

    def __init__(
        self,
        model: str | None = None,
        host: str | None = None,
        *,
        timeout: float | None = None,
        max_retries: int | None = None,
        temperature: float | None = None,
        seed: int | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        settings = get_settings()
        super().__init__(
            model=settings.ollama_model if model is None else model,
            timeout=settings.llm_timeout_seconds if timeout is None else timeout,
            max_retries=settings.llm_max_retries if max_retries is None else max_retries,
            temperature=settings.llm_temperature if temperature is None else temperature,
        )
        self.host = (settings.ollama_host if host is None else host).rstrip("/")
        self.seed = settings.seed if seed is None else seed
        self._transport = transport

    def _payload(self, prompt: str, system: str | None) -> dict[str, Any]:
        """Build the request body for one generation."""
        body: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": self.temperature, "seed": self.seed},
        }
        if system:
            body["system"] = system
        return body

    def _generate(self, prompt: str, system: str | None) -> str:
        """Perform one generation and translate any transport failure.

        A new connection per call. Reuse would save a few milliseconds against
        localhost and would introduce a client whose lifetime somebody has to
        own; if phase 10 finds that cost visible in the latency figures, it is a
        change to make then, with the measurement in hand.
        """
        try:
            with httpx.Client(timeout=self.timeout, transport=self._transport) as client:
                response = client.post(
                    f"{self.host}{GENERATE_PATH}", json=self._payload(prompt, system)
                )
        except httpx.TimeoutException as exc:
            raise LLMUnavailableError(f"ollama timed out after {self.timeout}s: {exc}") from exc
        except httpx.TransportError as exc:
            msg = f"could not reach ollama at {self.host}: {exc}"
            raise LLMUnavailableError(msg) from exc

        _raise_for_status(response, self.host, self.model)
        return _extract_text(response)


def _raise_for_status(response: httpx.Response, host: str, model: str) -> None:
    """Translate a non-2xx reply into the right :class:`LLMError` subclass.

    Raises
    ------
    LLMUnavailableError
        For statuses in :data:`_RETRYABLE_STATUS`.
    LLMConfigurationError
        For 404, which from this endpoint means the model is not pulled -- a
        fact about the machine, not about the request.
    LLMResponseError
        For every other error status.
    """
    if response.is_success:
        return

    detail = response.text.strip()[:200]
    if response.status_code in _RETRYABLE_STATUS:
        msg = f"ollama returned {response.status_code}: {detail}"
        raise LLMUnavailableError(msg)
    if response.status_code == httpx.codes.NOT_FOUND:
        msg = f"ollama at {host} does not have model {model!r}; try: ollama pull {model}"
        raise LLMConfigurationError(msg)
    msg = f"ollama returned {response.status_code}: {detail}"
    raise LLMResponseError(msg)


def _extract_text(response: httpx.Response) -> str:
    """Pull the generated text out of an Ollama reply.

    Raises
    ------
    LLMResponseError
        If the body is not JSON, or carries no non-empty ``response`` field. As
        with the hosted backend, an empty generation is reported rather than
        passed on: every caller downstream would read ``""`` as the model having
        nothing to say.
    """
    try:
        payload: Any = response.json()
    except ValueError as exc:
        msg = f"ollama returned a non-JSON body: {exc}"
        raise LLMResponseError(msg) from exc

    if not isinstance(payload, dict):
        msg = f"ollama returned a JSON {type(payload).__name__}, expected an object"
        raise LLMResponseError(msg)

    text = payload.get("response")
    if not isinstance(text, str) or not text.strip():
        msg = "ollama returned an empty response field"
        raise LLMResponseError(msg)
    return text
