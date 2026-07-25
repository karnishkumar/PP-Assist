# PP-Assist -- guided Ollama setup for a local, free LLM (Windows PowerShell).
#
#     .\scripts\setup_ollama.ps1            # install (guided) -> start -> pull -> switch .env
#     .\scripts\setup_ollama.ps1 -Ensure    # just make sure it is up (used by start.ps1)
#
# The counterpart of scripts/setup_ollama.sh. Ollama is the friendliest way to run
# a real model with no API key and no data leaving your machine. Note: you can do
# all of this from the web app instead (the "AI model" panel); this script is for
# people who prefer the terminal. It does the three steps in the right order:
#
#   1. Is the 'ollama' command installed?  (offers winget install)
#   2. Is the Ollama server running?       (starts it hidden if not)
#   3. Is the model pulled?                (pulls OLLAMA_MODEL from .env if not)

param([switch]$Ensure)

$ErrorActionPreference = 'Continue'
$PSNativeCommandUseErrorActionPreference = $false

$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot
. (Join-Path $RepoRoot 'scripts\lib_common.ps1')

$OllamaHost  = Get-EnvValue 'OLLAMA_HOST' 'http://localhost:11434'
$OllamaModel = Get-EnvValue 'OLLAMA_MODEL' 'llama3'

function Confirm-Yes([string]$Prompt) {
    if ($Ensure -or -not [Environment]::UserInteractive) { return $false }
    $reply = Read-Host "  $Prompt [y/N]"
    return ($reply -match '^[Yy]')
}

function Test-ServerUp { return (Test-HttpOk "$OllamaHost/api/tags") }

function Test-ModelPresent {
    try {
        $tags = (Invoke-WebRequest -UseBasicParsing -TimeoutSec 3 -Uri "$OllamaHost/api/tags").Content
    } catch { return $false }
    return ($tags -match [regex]::Escape(($OllamaModel -split ':')[0]))
}

if (-not $Ensure) { Write-Hr "Ollama setup (local LLM)" }

# --- 1. Installed? -----------------------------------------------------------
$OllamaExe = Find-Ollama
if (-not $OllamaExe) {
    if ($Ensure) {
        # Deliberately not "will fall back to canned replies": nothing falls back.
        # LLM_PROVIDER is ollama, so analyse/score still work and *sending* fails.
        # Saying otherwise sent people looking for a mock they were not using.
        Write-Warn "Ollama was not found; analysing and scoring still work, but sending a query will fail."
        Write-Info "Install it with: .\scripts\setup_ollama.ps1  (or from the web app's AI model panel)"
        Write-Info "Already installed? Open a NEW terminal so it is on your PATH, then re-run."
        exit 0
    }
    Write-Step "Ollama is not installed"
    if ((Test-Command 'winget') -and (Confirm-Yes "Install Ollama now with winget?")) {
        winget install --id Ollama.Ollama -e --accept-source-agreements --accept-package-agreements
    } else {
        Write-Info "Install it yourself, then re-run this script:"
        Write-Info "    winget install Ollama.Ollama"
        Write-Info "    or download the installer from https://ollama.com/download"
        exit 1
    }
    # Re-resolve rather than assuming the name works: the installer does not add
    # ollama to *this* process's PATH, so the steps below would otherwise fail
    # immediately after a successful install. Find-Ollama knows the install
    # locations, so the run can continue in the same window.
    $OllamaExe = Find-Ollama
    if (-not $OllamaExe) {
        Write-Ok "Ollama installed"
        Write-Warn "It is not on this window's PATH yet -- open a NEW terminal and re-run this script."
        exit 0
    }
    Write-Ok "Ollama installed"
}

# --- 2. Running? -------------------------------------------------------------
if (Test-ServerUp) {
    Write-Ok "Ollama server already running at $OllamaHost"
} else {
    if ($Ensure) { Write-Step "Starting the Ollama server" } else { Write-Step "The Ollama server is not running -- starting it" }
    # 'ollama serve' blocks, so start it hidden and wait for the API to answer.
    # Launched by resolved path, not by name, so a stale PATH cannot break it.
    Start-Process -FilePath $OllamaExe -ArgumentList 'serve' -WindowStyle Hidden | Out-Null
    if (Wait-Http "$OllamaHost/api/tags" 20) {
        Write-Ok "Ollama server started"
    } else {
        Write-Fail "Ollama did not come up within 20s."
        Write-Info "Start it yourself in another window: ollama serve"
        if ($Ensure) { exit 0 } else { exit 1 }
    }
}

# --- 3. Model pulled? --------------------------------------------------------
if (Test-ModelPresent) {
    Write-Ok "model '$OllamaModel' is available"
} else {
    if ($Ensure) {
        Write-Warn "model '$OllamaModel' is not pulled yet."
        Write-Info "Pull it once with:  .\scripts\setup_ollama.ps1   (a few GB, one-time), or from the web app"
    } else {
        Write-Step "Pulling model '$OllamaModel' (a few GB -- one-time download)"
        Write-Info "This can take several minutes on a first run. Progress is shown below."
        & $OllamaExe pull $OllamaModel
        # Check the exit code before claiming success: a pull that fails on a
        # dropped connection, a full disk or a misspelled model name still
        # returns here, and reporting "pulled" would send the user on to
        # start.ps1 to meet a provider error with no idea why.
        if ($LASTEXITCODE -ne 0) {
            Write-Fail "pulling '$OllamaModel' failed (exit $LASTEXITCODE)."
            Write-Info "Check the model name in .env (OLLAMA_MODEL), your connection and free disk space,"
            Write-Info "then re-run:  .\scripts\setup_ollama.ps1"
            exit 1
        }
        Write-Ok "model '$OllamaModel' pulled"
    }
}

# --- 4. Point .env at Ollama -------------------------------------------------
if (-not $Ensure) {
    $current = Get-EnvValue 'LLM_PROVIDER' 'mock'
    if ($current -ne 'ollama') {
        if ((Test-Path (Join-Path $RepoRoot '.env')) -and (Confirm-Yes "Set LLM_PROVIDER=ollama in .env now?")) {
            Set-EnvValue 'LLM_PROVIDER' 'ollama'
            Write-Ok ".env now uses the Ollama provider"
        } else {
            Write-Info "To use Ollama, set this in .env:  LLM_PROVIDER=ollama"
        }
    } else {
        Write-Ok ".env already set to LLM_PROVIDER=ollama"
    }
    Write-Hr "Ollama ready"
    Write-Info "Start the app with:  .\start.ps1"
}
