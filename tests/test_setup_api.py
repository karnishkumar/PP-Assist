"""Tests for the in-app setup routes and the Ollama manager behind them.

The whole point of these routes is to spare a beginner the terminal, so the tests
have to prove they work without one -- and they do it the way the rest of the
suite stays offline: the real :class:`~backend.ollama_admin.OllamaAdmin` is driven
through an injected ``httpx`` transport and a fake ``which``, so its status,
serve and pull logic run for real against a scripted server that does not exist.
No process is ever spawned (the serve path is only exercised when the fake server
already answers, so it is a no-op) and no real ``.env`` is touched (the provider
switch writes to a temporary file the test points the module at).

Two properties carry weight, beyond "the happy path returns 200":

*No secret crosses the wire.* A sentinel OpenAI key is planted in the environment
and asserted absent from every response body, while ``openai_key_present`` still
reports ``true`` -- the boolean the interface needs without the value it must not
see.

*OpenAI cannot be selected blind.* Switching to the OpenAI provider is refused
with a 400 until a key is present, because the endpoint never collects one.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from backend import setup_api
from backend.app import create_app
from backend.ollama_admin import OllamaAdmin
from backend.settings import ApiSettings
from ppassist.config import RawQueryMode, get_settings
from ppassist.llm import MockClient
from ppassist.logging_store import LogStore

HOST = "http://ollama.test"
DEFAULT_PULL: tuple[str, ...] = (
    '{"status":"pulling manifest"}',
    '{"status":"downloading","completed":50,"total":100}',
    '{"status":"success"}',
)


def make_admin(
    *,
    installed: bool = True,
    server_up: bool = True,
    model_present: bool = True,
    pull_lines: tuple[str, ...] = DEFAULT_PULL,
) -> OllamaAdmin:
    """Build a real ``OllamaAdmin`` wired to a scripted, non-existent server."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            if not server_up:
                raise httpx.ConnectError("connection refused", request=request)
            models = [{"name": "llama3:latest"}] if model_present else []
            return httpx.Response(200, json={"models": models})
        if request.url.path == "/api/pull":
            body = "".join(f"{line}\n" for line in pull_lines)
            return httpx.Response(200, content=body.encode())
        return httpx.Response(404)

    which: Callable[[str], str | None] = (
        (lambda _name: "/usr/local/bin/ollama") if installed else (lambda _name: None)
    )
    return OllamaAdmin(
        host=HOST,
        model="llama3",
        transport=httpx.MockTransport(handler),
        which=which,
    )


@pytest.fixture(autouse=True)
def _fresh_settings() -> Iterator[None]:
    """Clear the settings cache around each test, since the switch endpoint clears it."""
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def build_client(admin: OllamaAdmin, tmp_path: Path) -> TestClient:
    """A test client whose setup routes are backed by ``admin``.

    A pattern detector and a mock client keep the lifespan offline and fast; the
    setup routes use neither, but the application's start-up loads whatever stack
    it is given.
    """
    from ppassist.detection import PatternDetector

    app = create_app(
        store=LogStore(tmp_path / "api.db", RawQueryMode.PLAIN),
        client=MockClient(),
        detectors=[PatternDetector()],
        settings=ApiSettings(),
        seed=42,
        ollama_admin=admin,
    )
    return TestClient(app)


def test_status_reports_a_ready_local_model(tmp_path: Path) -> None:
    with build_client(make_admin(), tmp_path) as client:
        body = client.get("/setup/status").json()
    assert body["ollama_installed"] is True
    assert body["ollama_server_up"] is True
    assert body["ollama_model_present"] is True
    assert body["can_use_local"] is True
    assert body["ollama_model"] == "llama3"


def test_status_distinguishes_server_down_from_model_missing(tmp_path: Path) -> None:
    with build_client(make_admin(server_up=False), tmp_path) as client:
        down = client.get("/setup/status").json()
    assert down["ollama_server_up"] is False
    assert down["ollama_model_present"] is False
    assert down["can_use_local"] is False

    with build_client(make_admin(model_present=False), tmp_path) as client:
        no_model = client.get("/setup/status").json()
    assert no_model["ollama_server_up"] is True
    assert no_model["ollama_model_present"] is False
    assert no_model["can_use_local"] is False


def test_status_reports_missing_binary(tmp_path: Path) -> None:
    with build_client(make_admin(installed=False, server_up=False), tmp_path) as client:
        body = client.get("/setup/status").json()
    assert body["ollama_installed"] is False
    assert body["can_use_local"] is False
    # The server platform is reported so the panel can show the right installer.
    assert body["host_os"] in {"darwin", "linux", "win32"}


def test_status_never_returns_the_openai_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "sk-test-SECRET-do-not-leak-1234567890"
    monkeypatch.setenv("OPENAI_API_KEY", secret)
    get_settings.cache_clear()
    with build_client(make_admin(), tmp_path) as client:
        raw = client.get("/setup/status").text
        body = json.loads(raw)
    assert body["openai_key_present"] is True
    assert secret not in raw


def test_serve_is_a_no_op_when_the_server_already_answers(tmp_path: Path) -> None:
    # The fake server answers, so start_server takes the "already up" branch and
    # never reaches the spawn -- proving the route without launching a process.
    with build_client(make_admin(), tmp_path) as client:
        body = client.post("/setup/ollama/serve").json()
    assert body["ollama_server_up"] is True


def test_pull_streams_progress_as_server_sent_events(tmp_path: Path) -> None:
    with build_client(make_admin(model_present=False), tmp_path) as client:
        with client.stream("POST", "/setup/ollama/pull") as response:
            assert response.status_code == 200
            assert response.headers["content-type"].startswith("text/event-stream")
            payload = "".join(response.iter_text())
    # Every scripted progress line is relayed, and the stream closes with `done`.
    assert '"status":"pulling manifest"' in payload
    assert '"status":"success"' in payload
    assert "event: done" in payload


def test_switching_provider_persists_to_the_env_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = tmp_path / ".env"
    env.write_text("LLM_PROVIDER=mock\nSEED=42\n", encoding="utf-8")
    monkeypatch.setattr(setup_api, "ENV_PATH", env)

    with build_client(make_admin(), tmp_path) as client:
        response = client.post("/setup/provider", json={"provider": "ollama"})
    assert response.status_code == 200

    written = env.read_text(encoding="utf-8")
    assert "LLM_PROVIDER=ollama" in written
    assert "LLM_PROVIDER=mock" not in written
    # An unrelated line is left untouched.
    assert "SEED=42" in written


def test_switching_to_openai_without_a_key_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = tmp_path / ".env"
    env.write_text("LLM_PROVIDER=mock\n", encoding="utf-8")
    monkeypatch.setattr(setup_api, "ENV_PATH", env)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    get_settings.cache_clear()

    with build_client(make_admin(), tmp_path) as client:
        response = client.post("/setup/provider", json={"provider": "openai"})
    assert response.status_code == 400
    assert "OPENAI_API_KEY" in response.json()["detail"]
    # The file was not rewritten by a refused switch.
    assert env.read_text(encoding="utf-8").strip() == "LLM_PROVIDER=mock"


def test_an_unknown_provider_is_a_422(tmp_path: Path) -> None:
    with build_client(make_admin(), tmp_path) as client:
        response = client.post("/setup/provider", json={"provider": "gemini"})
    assert response.status_code == 422
