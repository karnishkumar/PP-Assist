# Serve the PP-Assist API for local development (Windows PowerShell).
#
#     .\scripts\run_backend.ps1              # 127.0.0.1:8000, auto-reload
#     $env:PORT = 8080; .\scripts\run_backend.ps1
#
# The counterpart of scripts/run_backend.sh. Interactive docs land on
# http://127.0.0.1:8000/docs once it is up.
#
# The bind address is 127.0.0.1 and is not configurable here, deliberately: this
# process holds placeholder mappings in memory and a log of real queries on disk,
# and the project's central claim -- that the mapping never leaves the machine
# that made it -- is true of a server only while the server is that machine.

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false

$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot
. (Join-Path $RepoRoot 'scripts\lib_common.ps1')

$port = if ($env:PORT) { $env:PORT } else { '8000' }

if (Test-Path $VenvPython) {
    $python = $VenvPython
} else {
    $python = 'python'
    Write-Warn ".venv not found, using '$python' on PATH"
}

& $python -m uvicorn backend.app:app --host 127.0.0.1 --port $port --reload --reload-dir backend --reload-dir ppassist
