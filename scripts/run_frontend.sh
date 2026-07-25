#!/usr/bin/env bash
# Serve the PP-Assist interface for local development.
#
#     ./scripts/run_frontend.sh
#
# It lands on http://127.0.0.1:5173 and expects the API on
# http://127.0.0.1:8000 -- start that first with ./scripts/run_backend.sh.
#
# The port is fixed and Vite is configured with strictPort, so this fails
# rather than drifting to 5174 when 5173 is taken. That is deliberate: the API's
# CORS_ORIGINS names 5173 explicitly, and a silent port bump would produce a
# browser CORS error that looks like a bug in the backend. If you need a
# different port, change it in frontend/vite.config.ts and add the new origin
# to CORS_ORIGINS in .env -- both halves, or neither.
#
# Point the interface at a different API with VITE_API_BASE_URL in
# frontend/.env.local. Be aware of what that means: this page sends the raw,
# unsanitized query to whatever it names, on every typing pause, so aiming it at
# a host you do not control moves the very data the project exists to protect.

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../frontend"

if [[ ! -d node_modules ]]; then
    echo "installing frontend dependencies (first run)..." >&2
    npm install
fi

exec npm run dev
