# Serve the PP-Assist interface for local development (Windows PowerShell).
#
#     .\scripts\run_frontend.ps1
#
# The counterpart of scripts/run_frontend.sh. It lands on http://127.0.0.1:5173
# and expects the API on http://127.0.0.1:8000 -- start that first with
# .\scripts\run_backend.ps1.
#
# The port is fixed and Vite is configured with strictPort, so this fails rather
# than drifting to 5174 when 5173 is taken. That is deliberate: the API's
# CORS_ORIGINS names 5173 explicitly, and a silent port bump would produce a
# browser CORS error that looks like a bug in the backend.

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false

$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location (Join-Path $RepoRoot 'frontend')

if (-not (Test-Path 'node_modules')) {
    Write-Host "installing frontend dependencies (first run)..." -ForegroundColor DarkGray
    npm install
}

npm run dev
