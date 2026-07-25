#!/usr/bin/env bash
# PP-Assist — one-command setup.
#
#     ./setup.sh
#
# Does everything a fresh machine needs, in order, and is safe to run again:
#   1. find a usable Python (3.11–3.13; skips one that is too new for the deps)
#   2. create the .venv virtual environment
#   3. install the pinned dependencies and the ppassist package
#   4. download the spaCy language model the detector needs
#   5. create your .env from the template (defaults to the zero-setup "mock" LLM)
#   6. check Node.js for the web interface (a warning, never fatal)
#
# When it finishes it prints exactly what to run next. Nothing here contacts a
# network service beyond the package index and the spaCy model download, and
# nothing needs an API key.
#
# Override the interpreter if you know which one you want:
#     SETUP_PYTHON=python3.12 ./setup.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"
# shellcheck source=scripts/lib_common.sh
source "$REPO_ROOT/scripts/lib_common.sh"

VENV_PY=".venv/bin/python"

hr "PP-Assist setup"
info "Repository: $REPO_ROOT"

# --- 1. Find a usable Python -------------------------------------------------
step "1/6  Finding a suitable Python (3.11–3.13)"
# Prefer an already-built venv if it is a supported version, so re-running is fast.
if [[ -x "$VENV_PY" ]] && python_is_supported "$VENV_PY"; then
    ok "existing .venv uses Python $(python_minor "$VENV_PY") — reusing it"
    BOOTSTRAP=""
else
    if ! BOOTSTRAP="$(find_python "${SETUP_PYTHON:-${BOOTSTRAP:-}}")"; then
        fail "No suitable Python found."
        info "This project needs Python 3.11, 3.12 or 3.13 (verified on 3.12)."
        info "Your 'python3' — if any — is likely too new for the pinned dependencies."
        info "Install one, then re-run ./setup.sh:"
        info "    macOS:         brew install python@3.12"
        info "    Ubuntu/Debian: sudo apt install python3.12 python3.12-venv"
        info "    or download from https://www.python.org/downloads/"
        info "Already have it under another name? Point setup at it:"
        info "    SETUP_PYTHON=/full/path/to/python3.12 ./setup.sh"
        exit 1
    fi
    ok "using $BOOTSTRAP (Python $(python_minor "$BOOTSTRAP"))"
    if [[ "$(python_minor "$BOOTSTRAP")" != "3.12" ]]; then
        warn "verified on 3.12; $(python_minor "$BOOTSTRAP") should work but is less tested."
    fi
fi

# --- 2. Virtual environment --------------------------------------------------
step "2/6  Virtual environment (.venv)"
if [[ -x "$VENV_PY" ]] && python_is_supported "$VENV_PY"; then
    ok ".venv already present"
else
    info "creating .venv (this is a one-off) ..."
    "$BOOTSTRAP" -m venv .venv
    ok ".venv created"
fi

# --- 3. Dependencies + package ----------------------------------------------
step "3/6  Installing dependencies (pinned) + the ppassist package"
if "$VENV_PY" -c 'import ppassist, spacy, presidio_analyzer, fastapi' 2>/dev/null; then
    ok "dependencies already installed — skipping"
else
    # Some venvs (e.g. those created by `uv`) ship without pip. Bootstrap it
    # before we try to install anything, and guide a clean rebuild if we can't.
    if ! "$VENV_PY" -m pip --version >/dev/null 2>&1; then
        info "this venv has no pip — bootstrapping it ..."
        "$VENV_PY" -m ensurepip --upgrade >/dev/null 2>&1 || true
    fi
    if ! "$VENV_PY" -m pip --version >/dev/null 2>&1; then
        fail "this virtualenv has no pip and pip can't be bootstrapped into it."
        info "It was probably created by a tool that omits pip. Rebuild it cleanly:"
        info "    rm -rf .venv && ./setup.sh"
        exit 1
    fi
    info "upgrading pip ..."
    "$VENV_PY" -m pip install --quiet --upgrade pip
    info "installing requirements.txt — first run downloads a lot; please wait ..."
    "$VENV_PY" -m pip install --quiet -r requirements.txt
    info "installing the ppassist package (editable) ..."
    "$VENV_PY" -m pip install --quiet -e .
    ok "dependencies installed"
fi

# --- 4. spaCy model ----------------------------------------------------------
step "4/6  Language model for detection (spaCy en_core_web_lg, ~600 MB)"
if "$VENV_PY" -c 'import importlib.util,sys; sys.exit(0 if importlib.util.find_spec("en_core_web_lg") else 1)' 2>/dev/null; then
    ok "en_core_web_lg already installed"
else
    info "downloading en_core_web_lg — this is the slow step, once ..."
    "$VENV_PY" -m spacy download en_core_web_lg
    ok "en_core_web_lg installed"
fi

# --- 5. .env -----------------------------------------------------------------
step "5/6  Configuration (.env)"
if [[ -f .env ]]; then
    ok ".env already exists — leaving it untouched"
    info "current LLM provider: $(env_get LLM_PROVIDER '(unset)')"
else
    cp .env.example .env
    ok "created .env from .env.example"
    info "It defaults to LLM_PROVIDER=mock: the app runs immediately with canned"
    info "replies and no API key. Switch to a real model any time — see below."
fi

# --- 6. Node.js (for the web interface) -------------------------------------
step "6/6  Node.js for the web interface (optional)"
if have node; then
    node_major="$(node -p 'process.versions.node.split(".")[0]' 2>/dev/null || echo 0)"
    if (( node_major >= 20 )); then
        ok "Node $(node --version) found"
    else
        warn "Node $(node --version) found, but the interface wants Node 20+."
        info "Upgrade from https://nodejs.org/ — or use the API-only mode."
    fi
else
    warn "Node.js not found. The web interface needs it (Node 20+)."
    info "Install from https://nodejs.org/ (or 'brew install node' on macOS)."
    info "Without Node you can still run the API and the Python evaluations."
fi

# --- Done --------------------------------------------------------------------
hr "Setup complete"
provider="$(env_get LLM_PROVIDER mock)"
printf '\n%sNext step — start everything with one command:%s\n\n' "$_C_BOLD" "$_C_RESET"
printf '    %s./start.sh%s\n\n' "$_C_GREEN$_C_BOLD" "$_C_RESET"
info "That launches the API and the web interface and opens your browser."
if [[ "$provider" == "mock" ]]; then
    printf '\n%sWant real AI answers instead of canned ones?%s\n' "$_C_BOLD" "$_C_RESET"
    info "Local & free (recommended):  ./scripts/setup_ollama.sh   (installs/starts Ollama, pulls a model)"
    info "Hosted (OpenAI):             put your key in .env as OPENAI_API_KEY, then set LLM_PROVIDER=openai"
fi
printf '\n'
info "Something not working later? Run:  ./scripts/doctor.sh"
