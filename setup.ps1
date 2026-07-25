# PP-Assist -- one-command setup for Windows (PowerShell).
#
#     .\setup.ps1
#
# The Windows counterpart of setup.sh. Does everything a fresh machine needs, in
# order, and is safe to run again:
#   1. find a usable Python (3.11-3.13; skips one too new for the deps)
#   2. create the .venv virtual environment
#   3. install the pinned dependencies and the ppassist package
#   4. download the spaCy language model the detector needs
#   5. create your .env from the template (defaults to the zero-setup "mock" LLM)
#   6. check Node.js for the web interface (a warning, never fatal)
#
# If PowerShell says running scripts is disabled, use the double-click wrapper
# setup.bat, or run:  powershell -ExecutionPolicy Bypass -File .\setup.ps1
#
# Override the interpreter if you know which one you want:
#     $env:SETUP_PYTHON = 'py -3.12'; .\setup.ps1

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false

$RepoRoot = $PSScriptRoot
Set-Location $RepoRoot
. (Join-Path $RepoRoot 'scripts\lib_common.ps1')

Write-Hr "PP-Assist setup"
Write-Info "Repository: $RepoRoot"

# --- 1. Find a usable Python -------------------------------------------------
Write-Step "1/6  Finding a suitable Python (3.11-3.13)"
$bootstrap = $null
if ((Test-Path $VenvPython) -and (Test-PythonSupported $VenvPython)) {
    Write-Ok "existing .venv uses Python $(Get-PythonMinor $VenvPython) -- reusing it"
} else {
    $preferred = if ($env:SETUP_PYTHON) { $env:SETUP_PYTHON } else { '' }
    if ($preferred -and -not (Test-PythonSupported $preferred)) {
        Write-Warn "SETUP_PYTHON='$preferred' is not a usable Python 3.$PyMinMinor-3.$PyMaxMinor -- ignoring it and searching."
    }
    $bootstrap = Find-Python $preferred
    if (-not $bootstrap) {
        Write-Fail "No suitable Python found (this project needs 3.$PyMinMinor, 3.12 or 3.$PyMaxMinor -- 3.12 is the verified one)."
        # Show what was actually found rather than guessing at the cause: "no
        # Python at all" and "only a 3.14, which is too new" need different
        # actions, and the old message could not tell them apart.
        Show-PythonDiagnostics
        exit 1
    }
    Write-Ok "using '$bootstrap' (Python $(Get-PythonMinor $bootstrap))"
    if ((Get-PythonMinor $bootstrap) -ne '3.12') {
        Write-Warn "verified on 3.12; $(Get-PythonMinor $bootstrap) should work but is less tested."
    }
}

# --- 2. Virtual environment --------------------------------------------------
Write-Step "2/6  Virtual environment (.venv)"
if ((Test-Path $VenvPython) -and (Test-PythonSupported $VenvPython)) {
    Write-Ok ".venv already present"
} else {
    Write-Info "creating .venv with '$bootstrap' (this is a one-off) ..."
    if (Test-Path '.venv') {
        # A half-built or wrong-version .venv fails every later step with a
        # confusing error, so replace it rather than trying to reuse it: we only
        # get here when it has no usable interpreter.
        Write-Info "an unusable .venv exists -- removing it first"
        Remove-Item -Recurse -Force '.venv' -ErrorAction SilentlyContinue
    }
    # Through Invoke-Native for the PowerShell 5.1 stderr hazard: venv creation
    # warns on stderr in some configurations, which under 'Stop' would abort here
    # rather than reach the diagnostics below. See lib_common.ps1.
    $venvSplit = Split-PyCmd $bootstrap
    $venvExit = Invoke-Native $venvSplit.Exe (@($venvSplit.Pre) + @('-m', 'venv', '.venv'))
    if ($venvExit -ne 0) {
        Write-Fail "could not create the virtual environment with '$bootstrap'."
        Write-Info "The usual cause on Windows is a Microsoft Store Python, which cannot"
        Write-Info "always write a venv into a folder like this one. Install Python 3.12"
        Write-Info "from python.org instead (tick 'Add python.exe to PATH'), then re-run."
        Show-PythonDiagnostics
        exit 1
    }
    if (-not (Test-Path $VenvPython)) {
        Write-Fail "the virtual environment was created but has no interpreter at $VenvPython."
        Write-Info "Remove it and retry:  Remove-Item -Recurse -Force .venv; .\setup.ps1"
        exit 1
    }
    Write-Ok ".venv created"
}

# --- 3. Dependencies + package ----------------------------------------------
Write-Step "3/6  Installing dependencies (pinned) + the ppassist package"
# Invoke-Quiet/Invoke-Native, not a bare `&` with 2>$null: in Windows PowerShell
# 5.1 a native command's stderr is a terminating error under 'Stop', so this
# probe -- which is *meant* to fail on a fresh venv -- aborted setup here before
# a single dependency was installed. See the helpers in lib_common.ps1.
if ((Invoke-Quiet $VenvPython @('-c', 'import ppassist, spacy, presidio_analyzer, fastapi')) -eq 0) {
    Write-Ok "dependencies already installed -- skipping"
} else {
    # Some venvs ship without pip. Bootstrap it before installing anything.
    if ((Invoke-Quiet $VenvPython @('-m', 'pip', '--version')) -ne 0) {
        Write-Info "this venv has no pip -- bootstrapping it ..."
        Invoke-Quiet $VenvPython @('-m', 'ensurepip', '--upgrade') | Out-Null
    }
    if ((Invoke-Quiet $VenvPython @('-m', 'pip', '--version')) -ne 0) {
        Write-Fail "this virtualenv has no pip and pip can't be bootstrapped into it."
        Write-Info "Rebuild it cleanly:  Remove-Item -Recurse -Force .venv; .\setup.ps1"
        exit 1
    }
    Write-Info "upgrading pip ..."
    Invoke-Native $VenvPython @('-m', 'pip', 'install', '--quiet', '--upgrade', 'pip') | Out-Null
    Write-Info "installing requirements.txt -- first run downloads a lot; please wait ..."
    if ((Invoke-Native $VenvPython @('-m', 'pip', 'install', '--quiet', '-r', 'requirements.txt')) -ne 0) {
        Stop-Setup "installing requirements.txt failed. Re-run .\setup.ps1 to retry."
    }
    Write-Info "installing the ppassist package (editable) ..."
    if ((Invoke-Native $VenvPython @('-m', 'pip', 'install', '--quiet', '-e', '.')) -ne 0) {
        Stop-Setup "installing the ppassist package failed."
    }
    Write-Ok "dependencies installed"
}

# --- 4. spaCy model ----------------------------------------------------------
Write-Step "4/6  Language model for detection (spaCy en_core_web_lg, ~600 MB)"
# Single quotes inside, not double: Windows PowerShell 5.1 strips embedded double
# quotes from a native command's arguments, so the double-quoted spelling reached
# python as find_spec(en_core_web_lg), raised NameError, and reported the model
# missing on every run -- re-downloading 600 MB each time. See Get-PythonMinor.
if ((Invoke-Quiet $VenvPython @('-c', 'import importlib.util,sys; sys.exit(0 if importlib.util.find_spec(''en_core_web_lg'') else 1)')) -eq 0) {
    Write-Ok "en_core_web_lg already installed"
} else {
    Write-Info "downloading en_core_web_lg -- this is the slow step, once ..."
    if ((Invoke-Native $VenvPython @('-m', 'spacy', 'download', 'en_core_web_lg')) -ne 0) {
        Stop-Setup "downloading the spaCy model failed. Check your connection and re-run."
    }
    Write-Ok "en_core_web_lg installed"
}

# --- 5. .env -----------------------------------------------------------------
Write-Step "5/6  Configuration (.env)"
if (Test-Path (Join-Path $RepoRoot '.env')) {
    Write-Ok ".env already exists -- leaving it untouched"
    Write-Info "current LLM provider: $(Get-EnvValue 'LLM_PROVIDER' '(unset)')"
} elseif (-not (Test-Path (Join-Path $RepoRoot '.env.example'))) {
    # Without this the Copy-Item below throws a raw .NET path error under
    # $ErrorActionPreference='Stop' -- an unreadable ending to an otherwise
    # friendly script, for a checkout that is simply incomplete.
    Stop-Setup ".env.example is missing -- this checkout is incomplete. Re-clone or restore it, then re-run .\setup.ps1"
} else {
    Copy-Item (Join-Path $RepoRoot '.env.example') (Join-Path $RepoRoot '.env')
    Write-Ok "created .env from .env.example"
    Write-Info "It defaults to LLM_PROVIDER=mock: the app runs immediately with canned"
    Write-Info "replies and no API key. Switch to a real model any time -- from the web app."
}

# --- 6. Node.js (for the web interface) -------------------------------------
Write-Step "6/6  Node.js for the web interface (optional)"
if (Test-Command 'node') {
    $nodeMajor = 0
    # Split in PowerShell rather than in JS: the JS spelling needed a double
    # quote, which PowerShell 5.1 strips, so the expression threw, $nodeMajor
    # stayed 0 and a current Node was reported as too old. See Get-PythonMinor.
    try { $nodeMajor = [int](((node -p 'process.versions.node') 2>$null) -split '\.')[0] } catch {}
    if ($nodeMajor -ge 20) {
        Write-Ok "Node $(node --version) found"
    } else {
        Write-Warn "Node $(node --version) found, but the interface wants Node 20+."
        Write-Info "Upgrade from https://nodejs.org/ -- or use the API-only mode."
    }
} else {
    Write-Warn "Node.js not found. The web interface needs it (Node 20+)."
    Write-Info "Install from https://nodejs.org/ (the LTS installer)."
    Write-Info "Without Node you can still run the API and the Python evaluations."
}

# --- Done --------------------------------------------------------------------
Write-Hr "Setup complete"
Write-Host ""
Write-Host "Next step -- start everything with one command:" -ForegroundColor White
Write-Host ""
Write-Host "    .\start.ps1" -ForegroundColor Green
Write-Host "    (or double-click start.bat)" -ForegroundColor DarkGray
Write-Host ""
Write-Info "That launches the API and the web interface and opens your browser."
Write-Info "Set up a free local AI model right in the web app once it is open."
Write-Host ""
Write-Info "Something not working later? Run:  .\scripts\doctor.ps1"
