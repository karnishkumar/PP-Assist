# Shared helpers for the PP-Assist developer scripts: colours, section headers,
# status lines, small .env helpers, and Python-interpreter discovery.
#
# This file is *sourced*, never executed directly. Every user-facing script
# (setup.sh, start.sh, scripts/doctor.sh, scripts/setup_ollama.sh) begins by
# resolving REPO_ROOT and sourcing this, so the friendly output and the tricky
# bits (which Python is usable, is Ollama up) live in exactly one place.

# --- Colours -----------------------------------------------------------------
# Only emit escape codes when stdout is an interactive terminal, so piping the
# output to a file or a log stays plain text.
if [[ -t 1 ]]; then
    _C_RESET=$'\033[0m'; _C_BOLD=$'\033[1m'; _C_DIM=$'\033[2m'
    _C_RED=$'\033[31m'; _C_GREEN=$'\033[32m'; _C_YELLOW=$'\033[33m'
    _C_BLUE=$'\033[34m'; _C_CYAN=$'\033[36m'
else
    _C_RESET=; _C_BOLD=; _C_DIM=; _C_RED=; _C_GREEN=; _C_YELLOW=; _C_BLUE=; _C_CYAN=
fi

# --- Status lines ------------------------------------------------------------
# A tiny, consistent vocabulary so every script reads the same way:
#   hr    a top-of-script banner
#   step  a numbered/major step
#   ok    something succeeded or is already in place
#   warn  a non-fatal problem the user should know about
#   fail  a fatal problem (goes to stderr)
#   info  quiet, dimmed detail
#   die   fail + exit 1
hr()   { printf '\n%s%s%s\n' "${_C_CYAN}${_C_BOLD}" "── $* ──" "$_C_RESET"; }
step() { printf '\n%s==>%s %s%s%s\n' "${_C_BLUE}${_C_BOLD}" "$_C_RESET" "$_C_BOLD" "$*" "$_C_RESET"; }
ok()   { printf '  %s✓%s %s\n' "$_C_GREEN"  "$_C_RESET" "$*"; }
warn() { printf '  %s!%s %s\n' "$_C_YELLOW" "$_C_RESET" "$*"; }
fail() { printf '  %s✗%s %s\n' "$_C_RED"    "$_C_RESET" "$*" >&2; }
info() { printf '  %s%s%s\n'   "$_C_DIM"     "$*" "$_C_RESET"; }
die()  { fail "$*"; exit 1; }

# --- Python discovery --------------------------------------------------------
# The single most common setup failure on this project: the machine's default
# `python3` is a version too new for the pinned spaCy/Presidio wheels (verified
# on 3.12; 3.14 does not build them). find_python picks the FIRST interpreter in
# preference order whose version is in the supported [3.11, 3.13] window, so a
# user never has to know which of python3.12 / python3 / python is the right one.
#
#   find_python [preferred_cmd]  -> echoes a usable interpreter command, or
#                                    returns 1 and echoes nothing.
_PY_MIN_MINOR=11
_PY_MAX_MINOR=13   # verified on 3.12; 3.13 accepted, 3.14+ rejected (no wheels)

python_minor() {   # python_minor CMD -> echoes "major.minor" or nothing
    "$1" -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null
}

python_is_supported() {  # python_is_supported CMD -> 0 if in the window
    local ver major minor
    ver="$(python_minor "$1")" || return 1
    [[ -n "$ver" ]] || return 1
    major="${ver%%.*}"; minor="${ver#*.}"
    [[ "$major" == 3 && "$minor" -ge "$_PY_MIN_MINOR" && "$minor" -le "$_PY_MAX_MINOR" ]]
}

find_python() {
    local pref="${1:-}" cand
    for cand in "$pref" python3.12 python3.11 python3.13 python3 python; do
        [[ -z "$cand" ]] && continue
        command -v "$cand" >/dev/null 2>&1 || continue
        if python_is_supported "$cand"; then
            printf '%s' "$cand"
            return 0
        fi
    done
    return 1
}

# --- .env helpers ------------------------------------------------------------
# Deliberately simple line parsing: the keys these scripts read (LLM_PROVIDER,
# OPENAI_API_KEY, OLLAMA_MODEL, OLLAMA_HOST) are plain `KEY=value` with no quotes
# or inline comments in .env.example, so a full dotenv parser would be overkill.

# Normalise a raw .env right-hand side the way python-dotenv does, because the
# app reads the file through python-dotenv and these scripts must agree with it.
# Without this a perfectly valid LLM_PROVIDER="ollama" (or a stray trailing
# space) reads back with the quotes or the space still attached, misses every
# arm of the provider `case` in start.sh and doctor.sh, and is reported as
# unrecognised while the app itself works fine. Mirrors ConvertFrom-DotEnvValue
# in lib_common.ps1.
dotenv_value() {
    local v="$1"
    v="${v#"${v%%[![:space:]]*}"}"      # trim leading whitespace
    v="${v%"${v##*[![:space:]]}"}"      # trim trailing whitespace
    local first="${v:0:1}" last="${v: -1}"
    if [[ ${#v} -ge 2 && ( ( "$first" == '"' && "$last" == '"' ) \
                        || ( "$first" == "'" && "$last" == "'" ) ) ]]; then
        # Quoted: taken verbatim, so a '#' inside quotes stays data.
        printf '%s' "${v:1:${#v}-2}"
        return 0
    fi
    # Unquoted: an inline comment starts at a '#' preceded by whitespace, so a
    # value containing its own '#' keeps it.
    [[ "$v" == *" #"* ]] && v="${v%% #*}"
    v="${v%"${v##*[![:space:]]}"}"
    printf '%s' "$v"
}

# env_get KEY [default] -> value from .env (last wins), else the process env,
# else the default.
env_get() {
    local key="$1" def="${2:-}" line
    if [[ -f "${REPO_ROOT:-.}/.env" ]]; then
        # Accept what python-dotenv accepts: an optional `export` prefix and
        # whitespace around the '='.
        line="$(grep -E "^[[:space:]]*(export[[:space:]]+)?${key}[[:space:]]*=" "${REPO_ROOT:-.}/.env" | tail -n1 || true)"
        if [[ -n "$line" ]]; then
            dotenv_value "${line#*=}"
            return 0
        fi
    fi
    printf '%s' "${!key:-$def}"
}

# set_env_var KEY VALUE : replace KEY's line in .env in place, or append it.
# Used only when the user opts in (e.g. switching the provider to ollama).
set_env_var() {
    local key="$1" value="$2" env="${REPO_ROOT:-.}/.env"
    [[ -f "$env" ]] || return 1
    if grep -qE "^[[:space:]]*${key}=" "$env"; then
        # Portable in-place edit that works with both BSD and GNU sed.
        local tmp
        tmp="$(mktemp)"
        sed "s|^[[:space:]]*${key}=.*|${key}=${value}|" "$env" >"$tmp" && mv "$tmp" "$env"
    else
        printf '%s=%s\n' "$key" "$value" >>"$env"
    fi
}

# --- HTTP / port helpers -----------------------------------------------------
have() { command -v "$1" >/dev/null 2>&1; }

# http_ok URL : 0 if the URL answers (any HTTP status), 1 otherwise. Used for
# readiness polling; a running server that returns 404 still counts as "up".
http_ok() {
    have curl || return 2
    curl -fsS --max-time 2 -o /dev/null "$1" 2>/dev/null
}

# wait_http URL TIMEOUT_SECONDS LABEL : poll until URL answers or time runs out.
wait_http() {
    local url="$1" timeout="${2:-30}" label="${3:-service}" waited=0
    while (( waited < timeout )); do
        if http_ok "$url"; then return 0; fi
        sleep 1
        (( waited++ ))
    done
    return 1
}
