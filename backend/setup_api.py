"""HTTP routes that let a user set up a local model from the web interface.

These four routes are the browser-side of :mod:`backend.ollama_admin`. They exist
so a beginner never has to open a terminal to get a real, free, local model
running: the interface can see whether Ollama is installed, start its server,
download the model with a live progress bar, and switch the provider over -- all
the steps ``scripts/setup_ollama.sh`` performs, driven from the page instead.

Why this is a separate module, and separate from the pipeline
-------------------------------------------------------------
``CHANGELOG.md`` keeps :mod:`backend.app` a thin adapter over the measured core, so
this server-ops concern -- managing a daemon, writing a config line -- lives on
its own rather than swelling the file that also serves ``/query``. None of these
routes calls a provider, runs the pipeline or writes a logged interaction row.

What keeps it safe
------------------
The same posture as the rest of :mod:`backend.app`: bound to loopback, reachable
only from the CORS allow-list, and here additionally constrained by
:mod:`backend.ollama_admin` -- a fixed ``ollama serve`` argument vector, a model
name taken from configuration rather than the request, and no secret ever
returned. Provider switching is limited to writing a single validated
``LLM_PROVIDER`` line: it will **not** accept an OpenAI key over the wire (a
credential does not belong in a web form), and refuses to select ``openai`` until
a key is already present in ``.env``, pointing the user at the file instead.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from typing import TYPE_CHECKING

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse

from backend.ollama_admin import OllamaAdmin
from backend.schemas import SetupProviderRequest, SetupStatusResponse
from ppassist.config import PROJECT_ROOT, LLMProvider, get_settings

if TYPE_CHECKING:
    from backend.app import AppState

__all__ = ["ENV_PATH", "register_setup_routes"]

ENV_PATH = PROJECT_ROOT / ".env"
"""The ``.env`` file the provider switch rewrites.

A module-level constant rather than an inline path so a test can point it at a
temporary file and never touch the developer's real configuration.
"""


def register_setup_routes(application: FastAPI, state: AppState) -> None:
    """Attach the ``/setup/*`` routes, closing over the application's state.

    The handlers capture ``state`` directly rather than resolving it per request:
    it is a single object for the application's lifetime, so the closure sees the
    same instance -- and, importantly, any ``ollama_admin`` a test injected into
    it. Closing over it also means this module never imports :mod:`backend.app` at
    runtime, which keeps the two files free of an import cycle.

    Parameters
    ----------
    application
        The FastAPI application to register the routes on.
    state
        The application's shared state, carrying the optional injected
        :class:`~backend.ollama_admin.OllamaAdmin`.
    """

    def admin() -> OllamaAdmin:
        """Return the injected admin, or a real one reading current configuration."""
        return state.ollama_admin or OllamaAdmin()

    @application.get("/setup/status", response_model=SetupStatusResponse, tags=["setup"])
    def setup_status() -> SetupStatusResponse:
        """Report the current provider and the local Ollama readiness.

        Calls no provider and changes nothing; safe to poll while the interface
        shows a setup panel.
        """
        return _build_status(admin())

    @application.post("/setup/ollama/serve", response_model=SetupStatusResponse, tags=["setup"])
    def setup_serve() -> SetupStatusResponse:
        """Start the local Ollama server if it is not already running.

        Returns the refreshed status so the interface reflects what actually
        happened. A no-op, reported as success, when the server is already up or
        the binary is not installed.
        """
        started = admin()
        started.start_server()
        return _build_status(started)

    @application.post("/setup/ollama/pull", tags=["setup"])
    def setup_pull() -> StreamingResponse:
        """Download the configured model, streaming progress to the browser.

        Returns a ``text/event-stream`` relaying Ollama's own newline-delimited
        JSON progress as Server-Sent Events, so the interface can render a live
        progress bar. The model is the configured ``OLLAMA_MODEL``; the request
        carries no model name.
        """
        return StreamingResponse(_as_sse(admin().pull_model()), media_type="text/event-stream")

    @application.post("/setup/provider", response_model=SetupStatusResponse, tags=["setup"])
    def setup_provider(payload: SetupProviderRequest) -> SetupStatusResponse:
        """Switch the LLM provider and persist it to ``.env``.

        Writes a single ``LLM_PROVIDER`` line and clears the settings cache so the
        next request -- ``/health``, ``/query`` -- reads the new value; the change
        is then recorded on future logged rows by ``run_metadata()`` like any
        other configuration. Selecting ``openai`` is refused with a ``400`` unless
        a key is already in ``.env``, because this endpoint never collects one.
        """
        if payload.provider is LLMProvider.OPENAI and not get_settings().openai_api_key:
            raise HTTPException(
                status_code=400,
                detail=(
                    "OpenAI needs an API key. Put OPENAI_API_KEY in your .env file, "
                    "then switch to the OpenAI provider."
                ),
            )
        _set_env_line("LLM_PROVIDER", payload.provider.value)
        get_settings.cache_clear()
        return _build_status(admin())


def _build_status(ollama: OllamaAdmin) -> SetupStatusResponse:
    """Compose the wire status from the Ollama snapshot and current settings.

    Reads settings fresh so it reflects a provider switch made in the same request
    (the cache is cleared before this is called). ``openai_key_present`` is a
    boolean only -- the key itself is never placed on the wire.
    """
    settings = get_settings()
    snapshot = ollama.status()
    return SetupStatusResponse(
        provider=settings.llm_provider.value,
        host_os=sys.platform,
        ollama_installed=snapshot.installed,
        ollama_server_up=snapshot.server_up,
        ollama_model=snapshot.model,
        ollama_model_present=snapshot.model_present,
        openai_key_present=bool(settings.openai_api_key),
        can_use_local=snapshot.installed and snapshot.server_up and snapshot.model_present,
    )


def _as_sse(lines: Iterator[str]) -> Iterator[str]:
    """Wrap raw JSON progress lines as Server-Sent Events, closing with ``done``.

    Each line becomes a ``data:`` event; a terminal ``done`` event tells the
    browser the stream finished cleanly even when the last progress line was an
    error line.
    """
    for line in lines:
        yield f"data: {line}\n\n"
    yield "event: done\ndata: {}\n\n"


def _set_env_line(key: str, value: str) -> None:
    r"""Replace ``key``'s line in :data:`ENV_PATH`, or append it if absent.

    The Python counterpart of the shell ``set_env_var`` helper. Comment lines are
    left alone, so a commented example of the key is not mistaken for the setting.
    The file is rewritten with ``\n`` line endings and a trailing newline.
    """
    existing = ENV_PATH.read_text(encoding="utf-8").splitlines() if ENV_PATH.exists() else []
    prefix = f"{key}="
    out: list[str] = []
    replaced = False
    for line in existing:
        stripped = line.lstrip()
        if stripped.startswith(prefix) and not stripped.startswith("#"):
            out.append(f"{key}={value}")
            replaced = True
        else:
            out.append(line)
    if not replaced:
        out.append(f"{key}={value}")
    ENV_PATH.write_text("\n".join(out) + "\n", encoding="utf-8")
