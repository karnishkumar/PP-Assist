# PP-Assist -- Windows health check (PowerShell).
#
#     .\scripts\doctor.ps1
#
# The counterpart of scripts/doctor.sh. Tells you exactly what is and isn't
# ready, and how to fix anything that isn't, without changing a thing. Run it
# whenever something won't start.

$ErrorActionPreference = 'Continue'
$PSNativeCommandUseErrorActionPreference = $false

$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot
. (Join-Path $RepoRoot 'scripts\lib_common.ps1')

$script:Passed = 0
$script:Warned = 0
$script:Failed = 0
function Add-Pass([string]$t) { Write-Ok $t;   $script:Passed++ }
function Add-Soft([string]$t) { Write-Warn $t; $script:Warned++ }
function Add-Hard([string]$t) { Write-Fail $t; $script:Failed++ }

Write-Hr "PP-Assist doctor"
# Report the OS actually running rather than the word "Windows": these scripts
# target Windows, but PowerShell 7 runs on macOS and Linux too, and a report
# that misnames the host is the one line a reader cannot check for themselves.
Write-Info "OS: $([System.Environment]::OSVersion.VersionString)   PowerShell $($PSVersionTable.PSVersion)"
if ($PSVersionTable.PSVersion.Major -ge 6 -and -not $IsWindows) {
    Write-Warn "these scripts target Windows -- on this OS use ./scripts/doctor.sh instead"
    Write-Info "the checks below still run, but the venv path (.venv\Scripts\python.exe) is Windows-only"
}

# --- Python venv -------------------------------------------------------------
Write-Step "Python environment"
if (Test-Path $VenvPython) {
    if (Test-PythonSupported $VenvPython) {
        Add-Pass "virtualenv .venv uses Python $(Get-PythonMinor $VenvPython)"
    } else {
        Add-Hard ".venv Python $(Get-PythonMinor $VenvPython) is outside 3.11-3.13 -- rebuild: Remove-Item -Recurse -Force .venv; .\setup.ps1"
    }

    # Invoke-Quiet for the same PowerShell 5.1 stderr hazard the other scripts
    # hit. This script sets 'Continue' so a bare `&` would not abort it, but
    # going through the helper keeps the probe correct if that ever changes.
    if ((Invoke-Quiet $VenvPython @('-c', 'import ppassist')) -eq 0) {
        $ver = (& $VenvPython -c 'import ppassist; print(ppassist.__version__)' 2>$null | Select-Object -First 1)
        Add-Pass "ppassist package imports (v$ver)"
    } else {
        Add-Hard "cannot import ppassist -- run .\setup.ps1 (step 3)"
    }

    # Single quotes inside: PowerShell 5.1 strips embedded double quotes from a
    # native command's arguments, so the double-quoted spelling made this report
    # a FAIL for a model that was installed. See Get-PythonMinor.
    if ((Invoke-Quiet $VenvPython @('-c', 'import importlib.util,sys; sys.exit(0 if importlib.util.find_spec(''en_core_web_lg'') else 1)')) -eq 0) {
        Add-Pass "spaCy model en_core_web_lg installed"
    } else {
        Add-Hard "spaCy model missing -- run: $VenvPython -m spacy download en_core_web_lg  (or .\setup.ps1)"
    }
} else {
    Add-Hard ".venv not found -- run .\setup.ps1"
    # The commonest reason setup could not build one is that it found no Python
    # in the supported window, so answer that question here rather than making
    # the user run setup again to find out.
    Show-PythonDiagnostics
}

# --- .env + provider ---------------------------------------------------------
Write-Step "Configuration"
if (Test-Path (Join-Path $RepoRoot '.env')) {
    Add-Pass ".env present"
    $provider = Get-EnvValue 'LLM_PROVIDER' '(unset)'
    switch ($provider) {
        'mock' { Add-Pass "LLM provider: mock (canned replies -- works with zero setup)" }
        'openai' {
            if (Get-EnvValue 'OPENAI_API_KEY' '') {
                Add-Pass "LLM provider: openai (API key is set)"
            } else {
                Add-Hard "LLM provider is openai but OPENAI_API_KEY is empty -- set it in .env, or use mock/ollama"
            }
        }
        'ollama' {
            $ollamaHost = Get-EnvValue 'OLLAMA_HOST' 'http://localhost:11434'
            $model = Get-EnvValue 'OLLAMA_MODEL' 'llama3'
            if (Test-HttpOk "$ollamaHost/api/tags") {
                $tags = ''
                try { $tags = (Invoke-WebRequest -UseBasicParsing -TimeoutSec 3 -Uri "$ollamaHost/api/tags").Content } catch {}
                if ($tags -match [regex]::Escape(($model -split ':')[0])) {
                    Add-Pass "LLM provider: ollama (server up, model '$model' pulled)"
                } else {
                    Add-Soft "ollama server is up but model '$model' is not pulled -- run: .\scripts\setup_ollama.ps1"
                }
            } else {
                Add-Soft "LLM provider is ollama but the server is not running -- run: .\scripts\setup_ollama.ps1"
            }
        }
        default { Add-Soft "LLM provider is '$provider' (expected mock, ollama or openai)" }
    }
} else {
    Add-Soft ".env not found -- run .\setup.ps1 (it will create one), or copy .env.example to .env"
}

# --- Node / frontend ---------------------------------------------------------
Write-Step "Web interface (optional)"
if ((Test-Command 'node') -and (Test-Command 'npm')) {
    $nodeMajor = 0
    # Split in PowerShell, not in JS -- the JS spelling needed a double quote,
    # which PowerShell 5.1 strips. See Get-PythonMinor.
    try { $nodeMajor = [int](((node -p 'process.versions.node') 2>$null) -split '\.')[0] } catch {}
    if ($nodeMajor -ge 20) {
        Add-Pass "Node $(node --version), npm $(npm --version)"
    } else {
        Add-Soft "Node $(node --version) is older than the required 20 -- upgrade at https://nodejs.org/"
    }
    if (Test-Path (Join-Path $RepoRoot 'frontend\node_modules')) {
        Add-Pass "frontend dependencies installed"
    } else {
        Write-Info "frontend dependencies not installed yet (installed automatically on first start)"
    }
} else {
    Add-Soft "Node.js/npm not found -- the web UI needs Node 20+. API-only still works."
}

# --- Ports -------------------------------------------------------------------
Write-Step "Ports"
if (Test-HttpOk 'http://127.0.0.1:8000/health') {
    Write-Info "an API already appears to be running on 127.0.0.1:8000"
} else {
    Write-Info "port 8000 (API) is free"
}
if (Test-HttpOk 'http://127.0.0.1:5173') {
    Write-Info "something is already serving 127.0.0.1:5173 (the web UI port)"
} else {
    Write-Info "port 5173 (web UI) is free"
}

# --- Summary -----------------------------------------------------------------
Write-Hr "Summary"
Write-Host "  $($script:Passed) passed   $($script:Warned) warnings   $($script:Failed) failures"
if ($script:Failed -gt 0) {
    Write-Host ""; Write-Info "Fix the [FAIL] items above, then re-run .\scripts\doctor.ps1"
    exit 1
} elseif ($script:Warned -gt 0) {
    Write-Host ""; Write-Info "Core is ready. The [warn] items are optional (a real model / the web UI)."
    exit 0
} else {
    Write-Host ""; Write-Ok "Everything looks good -- run .\start.ps1"
    exit 0
}
