#!/usr/bin/env bash
# Serve the PP-Assist API for local development.
#
#     ./scripts/run_backend.sh              # 127.0.0.1:8000, auto-reload
#     PORT=8080 ./scripts/run_backend.sh    # somewhere else
#
# Interactive docs land on http://127.0.0.1:8000/docs once it is up.
#
# The bind address is 127.0.0.1 and is not configurable here, deliberately. This
# process holds placeholder mappings in memory and a log of real queries on
# disk, and the project's central claim -- that the mapping never leaves the
# machine that made it -- is true of a server only while the server is that
# machine. Binding 0.0.0.0 would put both on the local network and make the
# claim somebody else's to defend. Serving this to other people is a deployment
# decision with its own threat model, not a flag on a dev script.
#
# Reload watches ./backend and ./ppassist. It restarts the process, which
# discards every in-memory mapping, so a conversation open in the browser loses
# its pseudonyms and its answers stop re-hydrating. That is the intended
# lifetime rather than a bug -- see backend/sessions.py.

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

PORT="${PORT:-8000}"

if [[ -x .venv/bin/python ]]; then
    PYTHON=.venv/bin/python
else
    PYTHON=python
    echo "note: .venv not found, using '$(command -v python)'" >&2
fi

exec "$PYTHON" -m uvicorn backend.app:app \
    --host 127.0.0.1 \
    --port "$PORT" \
    --reload \
    --reload-dir backend \
    --reload-dir ppassist
