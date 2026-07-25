#!/usr/bin/env bash
# PP-Assist — start everything with one command.
#
#     ./start.sh
#
# Runs a quick preflight, makes sure your chosen LLM is ready, then starts the
# API and the web interface together and opens your browser. Press Ctrl-C once
# to stop both cleanly. If a piece is missing it tells you the one command to
# run — you never chase a cryptic error.
#
#     ./start.sh --api-only     # just the backend (no Node / web UI needed)

set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"
# shellcheck source=scripts/lib_common.sh
source "$REPO_ROOT/scripts/lib_common.sh"

VENV_PY=".venv/bin/python"
API_URL="http://127.0.0.1:8000"
UI_URL="http://127.0.0.1:5173"
API_ONLY=0
[[ "${1:-}" == "--api-only" ]] && API_ONLY=1

BACKEND_PID=""; FRONTEND_PID=""; _CLEANED=0

cleanup() {
    # Runs on Ctrl-C (INT), termination (TERM), a closed terminal (HUP), or normal
    # EXIT. Guarded so trapping both a signal and EXIT doesn't run it twice.
    [[ "$_CLEANED" == 1 ]] && return
    _CLEANED=1
    printf '\n'
    step "Shutting down"
    [[ -n "$FRONTEND_PID" ]] && kill "$FRONTEND_PID" 2>/dev/null && info "stopped web interface"
    [[ -n "$BACKEND_PID"  ]] && kill "$BACKEND_PID"  2>/dev/null && info "stopped API"
    # The Ollama server (if we started it) is left running on purpose — it is a
    # background service, not part of this app's lifetime.
    ok "done — bye"
}
trap cleanup INT TERM HUP EXIT

hr "PP-Assist"

# --- Preflight ---------------------------------------------------------------
step "Checking prerequisites"
if [[ ! -x "$VENV_PY" ]] || ! python_is_supported "$VENV_PY"; then
    die "Setup hasn't run yet (no working .venv). Run this first:  ./setup.sh"
fi
if ! "$VENV_PY" -c 'import ppassist' 2>/dev/null; then
    die "The ppassist package won't import. Run:  ./setup.sh   (then ./scripts/doctor.sh)"
fi
if ! "$VENV_PY" -c 'import importlib.util,sys; sys.exit(0 if importlib.util.find_spec("en_core_web_lg") else 1)' 2>/dev/null; then
    die "The spaCy detection model is missing. Run:  ./setup.sh"
fi
if [[ ! -f .env ]]; then
    cp .env.example .env
    warn "no .env found — created one (LLM_PROVIDER=mock, runs immediately)"
fi
ok "core prerequisites in place"

# --- LLM provider readiness --------------------------------------------------
provider="$(env_get LLM_PROVIDER mock)"
step "LLM provider: $provider"
case "$provider" in
    mock)
        ok "using canned replies — no model needed"
        info "Want real answers? Local & free:  ./scripts/setup_ollama.sh"
        ;;
    ollama)
        # Non-fatal: ensures the server is up (won't auto-download a big model).
        "$REPO_ROOT/scripts/setup_ollama.sh" --ensure || true
        ;;
    openai)
        if [[ -n "$(env_get OPENAI_API_KEY '')" ]]; then
            ok "OpenAI API key is set"
        else
            warn "OPENAI_API_KEY is empty — analyse/score work, but sending a query will fail."
            info "Set it in .env, or switch to a free local model: ./scripts/setup_ollama.sh"
        fi
        ;;
    *)
        warn "unrecognised LLM_PROVIDER='$provider' (expected mock, ollama or openai)"
        ;;
esac

# --- Start the API -----------------------------------------------------------
step "Starting the API"
if http_ok "$API_URL/health"; then
    ok "API already running at $API_URL — reusing it"
else
    ./scripts/run_backend.sh >/dev/null 2>&1 &
    BACKEND_PID=$!
    info "waiting for the API to come up ..."
    if wait_http "$API_URL/health" 40 "api"; then
        ok "API ready at $API_URL"
    else
        die "API did not start within 40s. See the logs by running ./scripts/run_backend.sh in its own terminal."
    fi
fi

# --- Start the web interface -------------------------------------------------
if (( API_ONLY == 1 )); then
    info "--api-only: skipping the web interface"
elif ! have node || ! have npm; then
    warn "Node.js not found — starting the API only."
    info "Install Node 20+ (https://nodejs.org/) then re-run ./start.sh for the web UI."
    API_ONLY=1
else
    step "Starting the web interface"
    if http_ok "$UI_URL"; then
        ok "web interface already running at $UI_URL — reusing it"
    else
        if [[ ! -d frontend/node_modules ]]; then
            info "installing web dependencies (first run only — may take a minute) ..."
        fi
        ./scripts/run_frontend.sh >/dev/null 2>&1 &
        FRONTEND_PID=$!
        info "waiting for the web interface to come up ..."
        if wait_http "$UI_URL" 90 "ui"; then
            ok "web interface ready at $UI_URL"
        else
            warn "web interface didn't come up in time; the API is still running."
            info "Start it in its own terminal to see why: ./scripts/run_frontend.sh"
        fi
    fi
fi

# --- Open the browser + hand over --------------------------------------------
target="$UI_URL"
(( API_ONLY == 1 )) && target="$API_URL/docs"
hr "Ready"
if (( API_ONLY == 1 )); then
    info "API:      $API_URL"
    info "API docs: $API_URL/docs"
else
    info "Web app:  $UI_URL   ← open this"
    info "API:      $API_URL   (docs at $API_URL/docs)"
fi
if have open; then open "$target" 2>/dev/null || true
elif have xdg-open; then xdg-open "$target" 2>/dev/null || true
else info "Open this in your browser: $target"; fi

printf '\n'
info "Type a query with realistic details; the app highlights what it found,"
info "scores the risk, and shows the exact sanitized text before anything is sent."
printf '\n%sPress Ctrl-C to stop.%s\n' "$_C_BOLD" "$_C_RESET"

# Keep running until Ctrl-C; wait on whatever we started.
if [[ -n "$BACKEND_PID$FRONTEND_PID" ]]; then
    wait
else
    # Nothing was started by us (both were already up) — idle until interrupted.
    while true; do sleep 3600; done
fi
