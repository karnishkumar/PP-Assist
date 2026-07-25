# PP-Assist -- run the whole verification gate on Windows (PowerShell).
#
#     .\scripts\test.ps1                 # ruff + mypy + pytest + frontend
#     .\scripts\test.ps1 -PythonOnly     # skip the frontend (no Node needed)
#
# The counterpart of scripts/test.sh, and the one script in the Bash set that had
# no PowerShell mirror -- so on Windows the documented verification gate could
# only be run by hand, one command at a time, or through a bash that may not be
# installed. The checks, their order and their meaning are identical:
#
#   ruff    the lint/style/annotation gate (config in pyproject.toml).
#   mypy    `mypy --strict` over ppassist, backend, tests, scripts and eval.
#   pytest  the suite AND the doctests (`--doctest-modules` is in pyproject), so
#           a broken example in a docstring fails here too.
#   npm     the frontend's counterpart -- `tsc --noEmit` plus vitest.
#
# Cheapest-first, stopping at the first failure, so a lint error is reported in a
# second rather than after the whole pytest run. `set -e` has no PowerShell
# equivalent for native commands -- $ErrorActionPreference does not apply to
# them -- so each step's exit code is checked explicitly by Assert-Step.
#
# Coverage is not measured here on purpose, for the reason test.sh gives: the
# behaviours that matter are pinned by named tests, and a coverage percentage is
# an easy number to chase without adding a real check.

param([switch]$PythonOnly)

$ErrorActionPreference = 'Continue'
$PSNativeCommandUseErrorActionPreference = $false

$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot
. (Join-Path $RepoRoot 'scripts\lib_common.ps1')

function Assert-Step([string]$Name) {
    # Called immediately after a native command; $LASTEXITCODE still describes it.
    if ($LASTEXITCODE -ne 0) {
        Write-Host ""
        Write-Fail "$Name failed (exit $LASTEXITCODE)."
        Write-Info "Fix the output above and re-run .\scripts\test.ps1"
        exit 1
    }
}

if (Test-Path $VenvPython) {
    $python = $VenvPython
} else {
    $python = 'python'
    Write-Warn ".venv not found, using '$python' on PATH"
}

Write-Step "ruff"
& $python -m ruff check .
Assert-Step 'ruff'

Write-Step "mypy --strict"
& $python -m mypy
Assert-Step 'mypy'

Write-Step "pytest (suite + doctests)"
& $python -m pytest
Assert-Step 'pytest'

if ($PythonOnly) {
    Write-Hr "Frontend skipped (-PythonOnly)"
    Write-Ok "all Python checks passed."
    exit 0
}

if (-not (Test-Command 'npm')) {
    Write-Hr "Frontend skipped (npm not found; use -PythonOnly to silence)"
    Write-Ok "all Python checks passed; frontend NOT checked."
    exit 0
}

$frontendDir = Join-Path $RepoRoot 'frontend'

if (-not (Test-Path (Join-Path $frontendDir 'node_modules'))) {
    Write-Step "frontend: npm install (first run only)"
    Push-Location $frontendDir
    npm install
    $installExit = $LASTEXITCODE
    Pop-Location
    $global:LASTEXITCODE = $installExit
    Assert-Step 'npm install'
}

Write-Step "frontend: typecheck"
Push-Location $frontendDir
npm run typecheck
$typecheckExit = $LASTEXITCODE
Pop-Location
$global:LASTEXITCODE = $typecheckExit
Assert-Step 'npm run typecheck'

Write-Step "frontend: vitest"
Push-Location $frontendDir
npm test
$vitestExit = $LASTEXITCODE
Pop-Location
$global:LASTEXITCODE = $vitestExit
Assert-Step 'npm test'

Write-Hr "All checks passed"
