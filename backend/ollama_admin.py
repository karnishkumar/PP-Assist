"""Local Ollama lifecycle management, so a user can set up a real model from the UI.

This is **server-ops, not core**. It lives in :mod:`backend` and never in
:mod:`ppassist`, because the core is the UI-agnostic, measured part of the project
and knows nothing about starting daemons or downloading models. What it does is
give the four questions a beginner otherwise has to answer at a terminal --
*is Ollama installed, is its server up, is my model pulled, and please pull it* --
to the web interface instead.

Why this is safe to expose over HTTP
------------------------------------
The routes in :mod:`backend.setup_api` that call this are reachable only from the
loopback interface and only from the CORS allow-list (see :mod:`backend.app`), and
this class gives them no general power over the machine:

* :meth:`OllamaAdmin.start_server` runs a **fixed** argument vector
  ``["ollama", "serve"]`` with no shell, so there is nothing to inject into.
* :meth:`OllamaAdmin.pull_model` pulls the model named in the **configuration**
  (``OLLAMA_MODEL``), never a name taken from the request body, using Ollama's own
  HTTP API rather than a subprocess.
* Nothing here reads or returns a secret.

The one thing it deliberately does **not** do is install the Ollama binary. That
would mean the server downloading and executing an installer, which is fragile
across operating systems and a poor thing for a web endpoint to do; the interface
guides the user through the official install instead (see the front-end
``SetupPanel``). Once the binary exists, everything else is automatable, and this
is what automates it.

Testability
-----------
The HTTP probes take an injectable ``httpx`` transport, exactly as
:class:`ppassist.llm.ollama_client.OllamaClient` does, and ``which`` and the
process spawn are seams a test overrides -- so the whole class is exercised
offline, with no Ollama server running and no process ever started.
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import httpx

from ppassist.config import PROJECT_ROOT, get_settings

__all__ = ["OllamaAdmin", "OllamaStatus"]

logger = logging.getLogger(__name__)

_TAGS_PATH = "/api/tags"
"""Endpoint that lists locally available models; also the cheapest liveness probe."""

_PULL_PATH = "/api/pull"
"""Endpoint that downloads a model, streaming newline-delimited JSON progress."""

_PROBE_TIMEOUT = 3.0
"""Seconds to wait on a status probe. Short: a probe runs on every UI poll."""

_SERVE_LOG = PROJECT_ROOT / ".ollama-serve.log"
"""Where a server we start writes its output, matching ``scripts/setup_ollama.sh``."""


@dataclass(frozen=True)
class OllamaStatus:
    """A snapshot of the local Ollama installation, as the UI needs to see it.

    Attributes
    ----------
    installed
        Whether the ``ollama`` command is on ``PATH``.
    server_up
        Whether the server answers on the configured host.
    model
        The configured model tag (``OLLAMA_MODEL``); reported so the UI can name
        it in a download button without guessing.
    model_present
        Whether that model is already pulled on the server.
    """

    installed: bool
    server_up: bool
    model: str
    model_present: bool


class OllamaAdmin:
    """Inspect and manage a local Ollama installation for the setup endpoints.

    Parameters
    ----------
    host
        Base URL of the Ollama server. Defaults to the configured ``OLLAMA_HOST``.
    model
        Model tag to check for and pull. Defaults to the configured
        ``OLLAMA_MODEL``. Taken from configuration, never from a request, so the
        pull endpoint has no way to fetch an arbitrary model.
    transport
        An ``httpx`` transport used instead of a real connection, so a test can
        drive the status and pull logic with no server running.
    which
        Resolver used to decide whether the binary is installed. Injectable so a
        test need not depend on the host's ``PATH``.
    """

    def __init__(
        self,
        *,
        host: str | None = None,
        model: str | None = None,
        transport: httpx.BaseTransport | None = None,
        which: Callable[[str], str | None] = shutil.which,
    ) -> None:
        settings = get_settings()
        self.host = (settings.ollama_host if host is None else host).rstrip("/")
        self.model = settings.ollama_model if model is None else model
        self._transport = transport
        self._which = which

    def binary_present(self) -> bool:
        """Return whether the ``ollama`` command can be found on ``PATH``."""
        return self._which("ollama") is not None

    def status(self) -> OllamaStatus:
        """Probe installation, server liveness and model presence in one pass.

        The tag list is fetched once and both ``server_up`` and ``model_present``
        are derived from it, so a single poll of the UI costs a single request.

        Returns
        -------
        OllamaStatus
            The current snapshot.
        """
        installed = self.binary_present()
        tags = self._tags()
        server_up = tags is not None
        model_present = server_up and any(self._name_matches(name) for name in (tags or ()))
        return OllamaStatus(
            installed=installed,
            server_up=server_up,
            model=self.model,
            model_present=model_present,
        )

    def start_server(self, *, timeout: float = 20.0) -> OllamaStatus:
        """Start the Ollama server if it is not already running, then re-probe.

        A no-op when the server already answers. Otherwise it spawns the daemon
        detached from this process -- ``ollama serve`` never returns, which is the
        exact trap the shell scripts document -- and polls until the server
        answers or ``timeout`` elapses.

        Parameters
        ----------
        timeout
            Seconds to wait for the freshly started server to answer.

        Returns
        -------
        OllamaStatus
            The snapshot after the attempt, so the caller reports what actually
            happened rather than what was intended.
        """
        if not self.binary_present():
            return self.status()
        if self._tags() is not None:
            return self.status()

        self._spawn_serve()
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._tags() is not None:
                break
            time.sleep(1.0)
        return self.status()

    def pull_model(self) -> Iterator[str]:
        """Pull the configured model, yielding Ollama's raw JSON progress lines.

        Uses Ollama's streaming ``/api/pull`` HTTP endpoint rather than a
        subprocess, so there is no shell and nothing platform-specific. Each
        yielded value is one JSON object exactly as the server sent it (for
        example ``{"status": "pulling manifest"}`` or a line carrying
        ``completed``/``total`` byte counts); the caller relays them to the
        browser. Any transport or HTTP failure is turned into a final
        ``{"status": "error", ...}`` line rather than an exception, because this
        runs inside a streaming response whose headers have already been sent.

        Yields
        ------
        str
            One line of newline-delimited JSON progress, or a terminal error line.
        """
        body = {"name": self.model, "stream": True}
        # No read timeout: a first pull is gigabytes and can take many minutes.
        # A connect timeout still guards against a server that is not listening.
        timeout = httpx.Timeout(5.0, read=None)
        try:
            with httpx.Client(timeout=timeout, transport=self._transport) as client:
                with client.stream("POST", f"{self.host}{_PULL_PATH}", json=body) as response:
                    if response.status_code >= httpx.codes.BAD_REQUEST:
                        response.read()
                        yield _error_line(f"ollama returned HTTP {response.status_code}")
                        return
                    for line in response.iter_lines():
                        if line:
                            yield line
        except httpx.HTTPError as exc:
            yield _error_line(f"could not reach ollama at {self.host}: {exc}")

    def _tags(self) -> list[str] | None:
        """Return the names of locally available models, or ``None`` if unreachable.

        The distinction is deliberate: ``None`` means the server did not answer
        (down or wrong host), whereas an empty list means it answered with no
        models pulled. ``status`` relies on exactly that difference to tell
        "server up, model missing" apart from "server down".
        """
        try:
            with httpx.Client(timeout=_PROBE_TIMEOUT, transport=self._transport) as client:
                response = client.get(f"{self.host}{_TAGS_PATH}")
                response.raise_for_status()
                payload = response.json()
        except (httpx.HTTPError, ValueError):
            return None
        models = payload.get("models") if isinstance(payload, dict) else None
        if not isinstance(models, list):
            return []
        return [str(item["name"]) for item in models if isinstance(item, dict) and "name" in item]

    def _name_matches(self, available: str) -> bool:
        """Return whether an available tag is the configured model.

        Ollama reports ``llama3`` as ``llama3:latest``, so a bare configured name
        matches any tag sharing its repository, while a configured name that
        pins a tag must match it exactly.
        """
        if available == self.model:
            return True
        return ":" not in self.model and available.split(":", 1)[0] == self.model

    def _spawn_serve(self) -> None:
        """Spawn ``ollama serve`` detached, sending its output to the serve log.

        Separated from :meth:`start_server` so a test can override it and assert
        the start path without launching a real process. Detaching differs by
        platform -- a new session on POSIX, no console window on Windows -- so the
        started server outlives this request and does not tie up a terminal.
        """
        log = _SERVE_LOG.open("ab")
        try:
            if sys.platform == "win32":
                subprocess.Popen(  # noqa: S603 - fixed argv, no shell
                    ["ollama", "serve"],
                    stdout=log,
                    stderr=log,
                    stdin=subprocess.DEVNULL,
                    creationflags=subprocess.CREATE_NO_WINDOW | subprocess.DETACHED_PROCESS,
                )
            else:
                subprocess.Popen(  # noqa: S603 - fixed argv, no shell
                    ["ollama", "serve"],
                    stdout=log,
                    stderr=log,
                    stdin=subprocess.DEVNULL,
                    start_new_session=True,
                )
        finally:
            log.close()


def _error_line(message: str) -> str:
    """Format a terminal progress line the browser renders as a failed pull."""
    return json.dumps({"status": "error", "error": message})
