#!/usr/bin/env bash
# PP-Assist — health check. Tells you exactly what is and isn't ready, and how
# to fix anything that isn't, without changing a thing.
#
#     ./scripts/doctor.sh
#
# Run this whenever something won't start. Every line is PASS / WARN / FAIL with
# the fix spelled out, so you never have to guess which piece is missing.

set -uo pipefail   # not -e: a failing check must not abort the whole report

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
# shellcheck source=scripts/lib_common.sh
source "$REPO_ROOT/scripts/lib_common.sh"

VENV_PY=".venv/bin/python"
PASS=0; WARNED=0; FAILED=0
pass() { ok   "$1"; (( PASS++ )); }
soft() { warn "$1"; (( WARNED++ )); }
hard() { fail "$1"; (( FAILED++ )); }

hr "PP-Assist doctor"
info "OS: $(uname -s) $(uname -m)   shell: ${SHELL:-?}"

# --- Python venv -------------------------------------------------------------
step "Python environment"
if [[ -x "$VENV_PY" ]]; then
    if python_is_supported "$VENV_PY"; then
        pass "virtualenv .venv uses Python $(python_minor "$VENV_PY")"
    else
        hard ".venv Python $(python_minor "$VENV_PY") is outside 3.11–3.13 — rebuild: rm -rf .venv && ./setup.sh"
    fi
else
    hard ".venv not found — run ./setup.sh"
fi

# --- Package import -----------------------------------------------------------
if [[ -x "$VENV_PY" ]]; then
    if ver="$("$VENV_PY" -c 'import ppassist; print(ppassist.__version__)' 2>/dev/null)"; then
        pass "ppassist package imports (v$ver)"
    else
        hard "cannot import ppassist — run ./setup.sh (step 3)"
    fi

    # --- spaCy model ---------------------------------------------------------
    if "$VENV_PY" -c 'import importlib.util,sys; sys.exit(0 if importlib.util.find_spec("en_core_web_lg") else 1)' 2>/dev/null; then
        pass "spaCy model en_core_web_lg installed"
    else
        hard "spaCy model missing — run: $VENV_PY -m spacy download en_core_web_lg  (or ./setup.sh)"
    fi
fi

# --- .env + provider ---------------------------------------------------------
step "Configuration"
if [[ -f .env ]]; then
    pass ".env present"
    provider="$(env_get LLM_PROVIDER '(unset)')"
    case "$provider" in
        mock)
            pass "LLM provider: mock (canned replies — works with zero setup)"
            ;;
        openai)
            if [[ -n "$(env_get OPENAI_API_KEY '')" ]]; then
                pass "LLM provider: openai (API key is set)"
            else
                hard "LLM provider is openai but OPENAI_API_KEY is empty — set it in .env, or use mock/ollama"
            fi
            ;;
        ollama)
            host="$(env_get OLLAMA_HOST http://localhost:11434)"
            model="$(env_get OLLAMA_MODEL llama3)"
            if http_ok "$host/api/tags"; then
                if curl -fsS --max-time 3 "$host/api/tags" 2>/dev/null | tr ',' '\n' | grep -q "\"name\":\"${model%%:*}"; then
                    pass "LLM provider: ollama (server up, model '$model' pulled)"
                else
                    soft "ollama server is up but model '$model' is not pulled — run: ./scripts/setup_ollama.sh"
                fi
            else
                soft "LLM provider is ollama but the server is not running — run: ./scripts/setup_ollama.sh"
            fi
            ;;
        *)
            soft "LLM provider is '$provider' (expected mock, ollama or openai)"
            ;;
    esac
else
    soft ".env not found — run ./setup.sh (it will create one), or: cp .env.example .env"
fi

# --- Node / frontend ---------------------------------------------------------
step "Web interface (optional)"
if have node && have npm; then
    node_major="$(node -p 'process.versions.node.split(".")[0]' 2>/dev/null || echo 0)"
    if (( node_major >= 20 )); then
        pass "Node $(node --version), npm $(npm --version)"
    else
        soft "Node $(node --version) is older than the required 20 — upgrade at https://nodejs.org/"
    fi
    if [[ -d frontend/node_modules ]]; then
        pass "frontend dependencies installed"
    else
        info "frontend dependencies not installed yet (installed automatically on first start)"
    fi
else
    soft "Node.js/npm not found — the web UI needs Node 20+. API-only still works."
fi

# --- Ports -------------------------------------------------------------------
step "Ports"
if http_ok "http://127.0.0.1:8000/health"; then
    info "an API already appears to be running on 127.0.0.1:8000"
else
    info "port 8000 (API) is free"
fi
if http_ok "http://127.0.0.1:5173"; then
    info "something is already serving 127.0.0.1:5173 (the web UI port)"
else
    info "port 5173 (web UI) is free"
fi

# --- Summary -----------------------------------------------------------------
hr "Summary"
printf '  %s%d passed%s   %s%d warnings%s   %s%d failures%s\n' \
    "$_C_GREEN" "$PASS" "$_C_RESET" \
    "$_C_YELLOW" "$WARNED" "$_C_RESET" \
    "$_C_RED" "$FAILED" "$_C_RESET"
if (( FAILED > 0 )); then
    printf '\n'; info "Fix the ✗ items above, then re-run ./scripts/doctor.sh"
    exit 1
elif (( WARNED > 0 )); then
    printf '\n'; info "Core is ready. The ! items are optional (a real model / the web UI)."
    exit 0
else
    printf '\n'; ok "Everything looks good — run ./start.sh"
    exit 0
fi
