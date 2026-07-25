# PP-Assist -- start everything with one command on Windows (PowerShell).
#
#     .\start.ps1
#     .\start.ps1 -ApiOnly     # just the backend (no Node / web UI needed)
#
# The Windows counterpart of start.sh. Runs a quick preflight, makes sure your
# chosen LLM is ready, then starts the API and the web interface together and
# opens your browser. Press Ctrl-C once to stop both cleanly.
#
# If PowerShell says running scripts is disabled, use the double-click wrapper
# start.bat, or run:  powershell -ExecutionPolicy Bypass -File .\start.ps1

param([switch]$ApiOnly)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false

$RepoRoot = $PSScriptRoot
Set-Location $RepoRoot
. (Join-Path $RepoRoot 'scripts\lib_common.ps1')

$VenvPythonAbs = Join-Path $RepoRoot $VenvPython
$ApiUrl = 'http://127.0.0.1:8000'
$UiUrl  = 'http://127.0.0.1:5173'
$BackendProc = $null
$FrontendProc = $null

function Stop-Tree($proc) {
    # Kill a launched process and everything it spawned. uvicorn --reload and npm
    # both fork children, and on Windows killing a parent does not kill them, so
    # taskkill /T (tree) is the reliable way to leave no orphan behind.
    if ($proc -and -not $proc.HasExited) {
        taskkill /PID $proc.Id /T /F *> $null
    }
}

Write-Hr "PP-Assist"

# --- Preflight ---------------------------------------------------------------
Write-Step "Checking prerequisites"
if (-not ((Test-Path $VenvPython) -and (Test-PythonSupported $VenvPython))) {
    Stop-Setup "Setup hasn't run yet (no working .venv). Run this first:  .\setup.ps1"
}
# Invoke-Quiet, not a bare `&` with 2>$null: in Windows PowerShell 5.1 a native
# command's stderr is a terminating error under 'Stop', so a failing preflight
# probe aborted this script with a raw NativeCommandError instead of the friendly
# "run setup first" message it was written to print. See lib_common.ps1.
if ((Invoke-Quiet $VenvPython @('-c', 'import ppassist')) -ne 0) {
    Stop-Setup "The ppassist package won't import. Run:  .\setup.ps1   (then .\scripts\doctor.ps1)"
}
# Single quotes inside: PowerShell 5.1 strips embedded double quotes from a
# native command's arguments, which made this report the model missing always.
if ((Invoke-Quiet $VenvPython @('-c', 'import importlib.util,sys; sys.exit(0 if importlib.util.find_spec(''en_core_web_lg'') else 1)')) -ne 0) {
    Stop-Setup "The spaCy detection model is missing. Run:  .\setup.ps1"
}
if (-not (Test-Path (Join-Path $RepoRoot '.env'))) {
    Copy-Item (Join-Path $RepoRoot '.env.example') (Join-Path $RepoRoot '.env')
    Write-Warn "no .env found -- created one (LLM_PROVIDER=mock, runs immediately)"
}
Write-Ok "core prerequisites in place"

# --- LLM provider readiness --------------------------------------------------
$provider = Get-EnvValue 'LLM_PROVIDER' 'mock'
Write-Step "LLM provider: $provider"
switch ($provider) {
    'mock' {
        Write-Ok "using canned replies -- no model needed"
        Write-Info "Want real answers? Set up a free local model from the web app, or run .\scripts\setup_ollama.ps1"
    }
    'ollama' {
        try { & (Join-Path $RepoRoot 'scripts\setup_ollama.ps1') -Ensure } catch {}
    }
    'openai' {
        if (Get-EnvValue 'OPENAI_API_KEY' '') {
            Write-Ok "OpenAI API key is set"
        } else {
            Write-Warn "OPENAI_API_KEY is empty -- analyse/score work, but sending a query will fail."
            Write-Info "Set it in .env, or switch to a free local model in the web app."
        }
    }
    default {
        Write-Warn "unrecognised LLM_PROVIDER='$provider' (expected mock, ollama or openai)"
    }
}

try {
    # --- Start the API -------------------------------------------------------
    Write-Step "Starting the API"
    if (Test-HttpOk "$ApiUrl/health") {
        Write-Ok "API already running at $ApiUrl -- reusing it"
    } else {
        $BackendProc = Start-Process -FilePath $VenvPythonAbs `
            -ArgumentList @('-m', 'uvicorn', 'backend.app:app', '--host', '127.0.0.1',
                '--port', '8000', '--reload', '--reload-dir', 'backend', '--reload-dir', 'ppassist') `
            -WorkingDirectory $RepoRoot -WindowStyle Hidden -PassThru
        Write-Info "waiting for the API to come up ..."
        if (Wait-Http "$ApiUrl/health" 40) {
            Write-Ok "API ready at $ApiUrl"
        } else {
            Stop-Setup "API did not start within 40s. Run .\scripts\run_backend.ps1 in its own window to see why."
        }
    }

    # --- Start the web interface --------------------------------------------
    if ($ApiOnly) {
        Write-Info "-ApiOnly: skipping the web interface"
    } elseif (-not (Test-Command 'node') -or -not (Test-Command 'npm')) {
        Write-Warn "Node.js not found -- starting the API only."
        Write-Info "Install Node 20+ (https://nodejs.org/) then re-run .\start.ps1 for the web UI."
        $ApiOnly = $true
    } else {
        Write-Step "Starting the web interface"
        if (Test-HttpOk $UiUrl) {
            Write-Ok "web interface already running at $UiUrl -- reusing it"
        } else {
            $frontendDir = Join-Path $RepoRoot 'frontend'
            if (-not (Test-Path (Join-Path $frontendDir 'node_modules'))) {
                Write-Info "installing web dependencies (first run only -- may take a minute) ..."
                Push-Location $frontendDir
                npm install
                $npmInstallExit = $LASTEXITCODE
                Pop-Location
                # Without this the run continues to `npm run dev`, which fails on
                # the missing modules, and the user is told the interface "didn't
                # come up in time" -- a timeout message for an install error.
                if ($npmInstallExit -ne 0) {
                    Write-Warn "npm install failed (exit $npmInstallExit) -- starting the API only."
                    Write-Info "Run it yourself to see why:  cd frontend; npm install"
                    $ApiOnly = $true
                }
            }
            if (-not $ApiOnly) {
                $npm = (Get-Command npm -ErrorAction SilentlyContinue).Source
                # Node ships npm, npm.cmd and npm.ps1 side by side on Windows.
                # Only the .cmd is launchable by Start-Process: ShellExecute on a
                # .ps1 opens it in the default editor instead of running it.
                if ($npm -and $npm.ToLower().EndsWith('.ps1')) {
                    $npmCmd = [System.IO.Path]::ChangeExtension($npm, 'cmd')
                    if (Test-Path $npmCmd) { $npm = $npmCmd }
                }
                $FrontendProc = Start-Process -FilePath $npm -ArgumentList @('run', 'dev') `
                    -WorkingDirectory $frontendDir -WindowStyle Hidden -PassThru
                Write-Info "waiting for the web interface to come up ..."
                if (Wait-Http $UiUrl 90) {
                    Write-Ok "web interface ready at $UiUrl"
                } else {
                    Write-Warn "web interface didn't come up in time; the API is still running."
                    Write-Info "Start it in its own window to see why: .\scripts\run_frontend.ps1"
                }
            }
        }
    }

    # --- Open the browser + hand over ---------------------------------------
    $target = if ($ApiOnly) { "$ApiUrl/docs" } else { $UiUrl }
    Write-Hr "Ready"
    if ($ApiOnly) {
        Write-Info "API:      $ApiUrl"
        Write-Info "API docs: $ApiUrl/docs"
    } else {
        Write-Info "Web app:  $UiUrl   <- open this"
        Write-Info "API:      $ApiUrl   (docs at $ApiUrl/docs)"
    }
    Start-Process $target | Out-Null

    Write-Host ""
    Write-Info "Type a query with realistic details; the app highlights what it found,"
    Write-Info "scores the risk, and shows the exact sanitized text before anything is sent."
    Write-Host ""
    Write-Host "Press Ctrl-C to stop." -ForegroundColor White

    # Keep running until Ctrl-C or a started process exits.
    while ($true) {
        Start-Sleep -Seconds 2
        if ($BackendProc -and $BackendProc.HasExited) { break }
    }
} finally {
    Write-Host ""
    Write-Step "Shutting down"
    Stop-Tree $FrontendProc
    if ($FrontendProc) { Write-Info "stopped web interface" }
    Stop-Tree $BackendProc
    if ($BackendProc) { Write-Info "stopped API" }
    Write-Ok "done -- bye"
}
