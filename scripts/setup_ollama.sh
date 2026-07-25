#!/usr/bin/env bash
# PP-Assist — guided Ollama setup for a local, free LLM.
#
#     ./scripts/setup_ollama.sh            # install (guided) → start → pull → switch .env
#     ./scripts/setup_ollama.sh --ensure   # just make sure it is up (used by start.sh)
#
# Ollama is the friendliest way to run a real model with no API key and no data
# leaving your machine. Getting it going by hand is fiddly, though — the common
# mistake is `ollama serve && ollama pull`, which hangs forever because `serve`
# never returns. This script does the three things in the right order:
#
#   1. Is the `ollama` command installed?  (offers to install it on macOS)
#   2. Is the Ollama server running?       (starts it in the background if not)
#   3. Is the model pulled?                (pulls OLLAMA_MODEL from .env if not)
#
# and then offers to point .env at it. In --ensure mode it does 1–2 quietly and
# never downloads a multi-GB model behind your back; it tells you to run the full
# script instead.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
# shellcheck source=scripts/lib_common.sh
source "$REPO_ROOT/scripts/lib_common.sh"

ENSURE=0
[[ "${1:-}" == "--ensure" ]] && ENSURE=1

OLLAMA_HOST="$(env_get OLLAMA_HOST http://localhost:11434)"
OLLAMA_MODEL="$(env_get OLLAMA_MODEL llama3)"
SERVE_LOG="$REPO_ROOT/.ollama-serve.log"

# ask "prompt" -> 0 for yes. Auto-answers "no" when not attached to a terminal,
# so the script is safe in --ensure / non-interactive use.
ask() {
    [[ -t 0 ]] || return 1
    local reply=""
    read -r -p "  $1 [y/N] " reply || return 1
    [[ "$reply" =~ ^[Yy]$ ]]
}

server_up() { http_ok "$OLLAMA_HOST/api/tags"; }

model_present() {  # 0 if OLLAMA_MODEL (any tag) is already pulled
    have curl || return 1
    curl -fsS --max-time 3 "$OLLAMA_HOST/api/tags" 2>/dev/null \
        | tr ',' '\n' | grep -q "\"name\":\"${OLLAMA_MODEL%%:*}"
}

[[ "$ENSURE" -eq 1 ]] || hr "Ollama setup (local LLM)"

# --- 1. Installed? -----------------------------------------------------------
if ! have ollama; then
    if [[ "$ENSURE" -eq 1 ]]; then
        warn "Ollama is not installed; the app will fall back to canned replies."
        info "Install it with: ./scripts/setup_ollama.sh"
        exit 0
    fi
    step "Ollama is not installed"
    case "$(uname -s)" in
        Darwin)
            if have brew && ask "Install Ollama now with Homebrew?"; then
                brew install ollama
            else
                info "Install it yourself, then re-run this script:"
                info "    brew install ollama"
                info "    or download the app from https://ollama.com/download"
                exit 1
            fi
            ;;
        Linux)
            info "Install Ollama with the official one-liner, then re-run this script:"
            info "    curl -fsSL https://ollama.com/install.sh | sh"
            info "(we don't run that for you — piping a script to a shell is your call)"
            exit 1
            ;;
        *)
            info "Download Ollama from https://ollama.com/download, then re-run this script."
            exit 1
            ;;
    esac
    ok "Ollama installed"
fi

# --- 2. Running? -------------------------------------------------------------
if server_up; then
    [[ "$ENSURE" -eq 1 ]] && ok "Ollama server is up" || ok "Ollama server already running at $OLLAMA_HOST"
else
    [[ "$ENSURE" -eq 1 ]] && step "Starting the Ollama server" || step "The Ollama server is not running — starting it"
    # `ollama serve` blocks, so background it and wait for the API to answer.
    nohup ollama serve >"$SERVE_LOG" 2>&1 &
    disown || true
    if wait_http "$OLLAMA_HOST/api/tags" 20 "ollama"; then
        ok "Ollama server started (logs: .ollama-serve.log)"
    else
        fail "Ollama did not come up within 20s."
        info "See .ollama-serve.log, or start it yourself in another terminal: ollama serve"
        [[ "$ENSURE" -eq 1 ]] && exit 0 || exit 1
    fi
fi

# --- 3. Model pulled? --------------------------------------------------------
if model_present; then
    ok "model '$OLLAMA_MODEL' is available"
else
    if [[ "$ENSURE" -eq 1 ]]; then
        warn "model '$OLLAMA_MODEL' is not pulled yet."
        info "Pull it once with:  ./scripts/setup_ollama.sh   (a few GB, one-time)"
    else
        step "Pulling model '$OLLAMA_MODEL' (a few GB — one-time download)"
        info "This can take several minutes on a first run. Progress is shown below."
        # Check the exit status before claiming success: a pull that fails on a
        # dropped connection, a full disk or a misspelled model name still
        # returns here, and reporting "pulled" would send the user on to
        # ./start.sh to meet a provider error with no idea why.
        if ! ollama pull "$OLLAMA_MODEL"; then
            fail "pulling '$OLLAMA_MODEL' failed."
            info "Check the model name in .env (OLLAMA_MODEL), your connection and free disk space,"
            info "then re-run:  ./scripts/setup_ollama.sh"
            exit 1
        fi
        ok "model '$OLLAMA_MODEL' pulled"
    fi
fi

# --- 4. Point .env at Ollama -------------------------------------------------
if [[ "$ENSURE" -eq 0 ]]; then
    current="$(env_get LLM_PROVIDER mock)"
    if [[ "$current" != "ollama" ]]; then
        if [[ -f .env ]] && ask "Set LLM_PROVIDER=ollama in .env now?"; then
            set_env_var LLM_PROVIDER ollama
            ok ".env now uses the Ollama provider"
        else
            info "To use Ollama, set this in .env:  LLM_PROVIDER=ollama"
        fi
    else
        ok ".env already set to LLM_PROVIDER=ollama"
    fi
    hr "Ollama ready"
    info "Start the app with:  ./start.sh"
fi
