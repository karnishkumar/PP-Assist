# Shared helpers for the PP-Assist PowerShell scripts: status lines, .env
# helpers, Python-interpreter discovery and HTTP readiness polling.
#
# This is the Windows counterpart of scripts/lib_common.sh and is *dot-sourced*,
# never run directly. Each entry script (setup.ps1, start.ps1, scripts\doctor.ps1,
# scripts\setup_ollama.ps1) sets $RepoRoot and then dot-sources this file:
#
#     . (Join-Path $RepoRoot 'scripts\lib_common.ps1')
#
# so the friendly output and the tricky bits (which Python is usable, is Ollama
# up) live in exactly one place, matching the .sh library one-for-one.

# The virtual environment's interpreter, relative to the repository root. On
# Windows a venv puts python.exe under Scripts\, not bin/. Callers Set-Location to
# the repo root first, so this relative path never contains the space in the
# repository folder name.
# Windows venvs put python.exe under Scripts\; POSIX ones put python under bin/.
# These scripts target Windows, but PowerShell 7 runs everywhere, and picking the
# layout at runtime is what lets the whole setup flow be exercised off-Windows
# rather than only in the place it is hardest to debug. The Windows branch is
# unchanged. ($IsWindows does not exist in Windows PowerShell 5.1, which the
# .bat wrappers invoke, so the version test guards it -- -and short-circuits.)
$VenvPython = if ($PSVersionTable.PSVersion.Major -ge 6 -and -not $IsWindows) {
    Join-Path '.venv' 'bin/python'
} else {
    Join-Path '.venv' 'Scripts\python.exe'
}

# Supported Python window: verified on 3.12; 3.11 and 3.13 accepted, 3.14+
# rejected because the pinned spaCy/Presidio wheels do not build on it.
$PyMinMinor = 11
$PyMaxMinor = 13

# --- Status lines ------------------------------------------------------------
# The same small vocabulary as the shell library so both read identically.
function Write-Hr([string]$Text)   { Write-Host ""; Write-Host "-- $Text --" -ForegroundColor Cyan }
function Write-Step([string]$Text) { Write-Host ""; Write-Host "==> $Text" -ForegroundColor Blue }
function Write-Ok([string]$Text)   { Write-Host "  [ok]   $Text" -ForegroundColor Green }
function Write-Warn([string]$Text) { Write-Host "  [warn] $Text" -ForegroundColor Yellow }
function Write-Fail([string]$Text) { Write-Host "  [FAIL] $Text" -ForegroundColor Red }
function Write-Info([string]$Text) { Write-Host "         $Text" -ForegroundColor DarkGray }
function Stop-Setup([string]$Text) { Write-Fail $Text; exit 1 }

# --- Small utilities ---------------------------------------------------------
function Test-Command([string]$Name) {
    return [bool](Get-Command $Name -ErrorAction SilentlyContinue)
}

# --- Python discovery --------------------------------------------------------
# A "python command" is a string in one of two shapes: a name with optional
# launcher arguments ('py -3.12', 'python3.12'), or a full path to an
# interpreter ('C:\Program Files\Python312\python.exe'). Split-PyCmd tells them
# apart, because splitting a path on spaces shreds every Python installed under
# "Program Files" into arguments.
function Split-PyCmd([string]$PyCmd) {
    # Existing file: settled, it is the executable.
    if (Test-Path -LiteralPath $PyCmd -PathType Leaf) {
        return @{ Exe = $PyCmd; Pre = @() }
    }
    # Otherwise decide on *shape*, not existence. Keying on existence alone
    # meant a path that was merely mistyped or on an unmounted drive fell
    # through to the space-split and failed as "C:\Program is not recognised",
    # which names neither the real path nor the real problem.
    if ($PyCmd -match '[\\/]' -or $PyCmd -match '\.exe$') {
        return @{ Exe = $PyCmd; Pre = @() }
    }
    $parts = @($PyCmd.Split(' ') | Where-Object { $_ -ne '' })
    if ($parts.Count -eq 0) { return @{ Exe = $PyCmd; Pre = @() } }
    return @{ Exe = $parts[0]; Pre = @($parts | Select-Object -Skip 1) }
}

function Invoke-PyCmd([string]$PyCmd, [string[]]$Rest) {
    $split = Split-PyCmd $PyCmd
    $allArgs = @($split.Pre + $Rest)
    & $split.Exe @allArgs
}

# --- Running native commands safely under $ErrorActionPreference='Stop' -------
# Windows PowerShell 5.1 -- which setup.bat and start.bat invoke -- turns
# anything a native command writes to stderr into an ErrorRecord. Under
# $ErrorActionPreference='Stop' that is a *terminating* error, so a native
# command aborts the whole script merely by printing a warning, and a probe that
# is *expected* to fail ("is this dependency installed yet?") kills setup before
# it can install anything.
#
# $PSNativeCommandUseErrorActionPreference = $false, which the entry scripts set
# at the top, fixes exactly this -- but only in PowerShell 7.3+. In 5.1 the
# variable is simply unused, so on the double-click path the guard does nothing.
#
# Rather than repeat the save/restore dance at every call site, native commands
# go through these two helpers, which neutralise the preference for the duration
# and return the exit code. Output is routed to Out-Null / Out-Host rather than
# left on the success stream, so the exit code is the function's only return
# value.
function Invoke-Quiet([string]$Exe, [string[]]$Arguments) {
    # A probe: run it, discard everything it prints, report only its exit code.
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        & $Exe @Arguments 2>&1 | Out-Null
        return $LASTEXITCODE
    } catch {
        return 1
    } finally {
        $ErrorActionPreference = $prevEap
    }
}

function Invoke-Native([string]$Exe, [string[]]$Arguments) {
    # A real step: show the command's output (pip and spacy report progress the
    # user is waiting on) and report its exit code.
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        & $Exe @Arguments 2>&1 | Out-Host
        return $LASTEXITCODE
    } catch {
        return 1
    } finally {
        $ErrorActionPreference = $prevEap
    }
}

# Windows keeps zero-byte "App Execution Alias" stubs for python.exe and
# python3.exe in WindowsApps. Get-Command finds them, so they look like a real
# interpreter; running one opens the Microsoft Store and reports no version. A
# machine with a genuine Python further down PATH would therefore be told it has
# no Python, and be shown a shop. They are excluded by path, not by probing.
function Test-IsStoreStub([string]$Path) {
    if (-not $Path) { return $false }
    return (($Path -replace '/', '\') -like '*\Microsoft\WindowsApps\*')
}

function Get-PythonMinor([string]$PyCmd) {
    $prevEap = $ErrorActionPreference
    # Windows PowerShell 5.1 -- which setup.bat/start.bat invoke -- turns a
    # native command's stderr into an ErrorRecord, and under 'Stop' that is a
    # *terminating* error. The py launcher writes to stderr merely to say a
    # version is not installed, so probing 'py -3.12' on a machine without 3.12
    # aborted the probe chain and every later candidate went unexamined.
    $ErrorActionPreference = 'Continue'
    try {
        # The probe source contains no double quote, deliberately. Windows
        # PowerShell 5.1 -- which setup.bat/start.bat invoke -- strips embedded
        # double quotes when it builds a native command's argument string, so a
        # probe written as print("%d.%d"%...) reaches python as print(%d.%d%...),
        # dies with a SyntaxError and reports exit 1. Every interpreter on the
        # machine was then rejected as "no version reported" and setup ended in
        # "No suitable Python found" while a perfectly good 3.12 sat on PATH.
        # PowerShell 7 quotes natives correctly, which is why an audit run there
        # could not see this. chr(46) is the '.' -- keep it quote-free.
        $out = Invoke-PyCmd $PyCmd @('-c', 'import sys;print(str(sys.version_info[0])+chr(46)+str(sys.version_info[1]))') 2>$null
        if ($LASTEXITCODE -ne 0) { return $null }
        $line = ($out | Select-Object -First 1)
        if (-not $line) { return $null }
        $line = "$line".Trim()
        # A stub or a wrapper can exit 0 and print something that is not a
        # version; only "<major>.<minor>" is accepted.
        if ($line -notmatch '^\d+\.\d+$') { return $null }
        return $line
    } catch {
        return $null
    } finally {
        $ErrorActionPreference = $prevEap
    }
}

function Test-PythonSupported([string]$PyCmd) {
    $ver = Get-PythonMinor $PyCmd
    if (-not $ver) { return $false }
    $parts = $ver.Split('.')
    if ($parts.Count -lt 2) { return $false }
    return ($parts[0] -eq '3' -and [int]$parts[1] -ge $PyMinMinor -and [int]$parts[1] -le $PyMaxMinor)
}

# Every interpreter this machine might have, most specific first. PATH alone is
# not enough: the python.org installer leaves "Add to PATH" unticked by default,
# and the py launcher only knows about installs registered with it.
function Get-PythonCandidateList() {
    $c = @()

    # 1. The py launcher, by explicit version and then by its own registry of
    #    installs (--list-paths is authoritative for what py can actually run).
    if (Test-Command 'py') {
        $c += @('py -3.12', 'py -3.13', 'py -3.11')
        $prevEap = $ErrorActionPreference
        $ErrorActionPreference = 'Continue'
        try { $listed = & py --list-paths 2>$null } catch { $listed = @() } finally { $ErrorActionPreference = $prevEap }
        foreach ($line in @($listed)) {
            if ("$line" -match '([A-Za-z]:\\[^*]*?python\.exe)') { $c += $Matches[1].Trim() }
        }
    }

    # 2. Version-suffixed names before bare ones, so a supported interpreter is
    #    preferred over whatever happens to own the name 'python'.
    foreach ($n in @('python3.12', 'python3.13', 'python3.11', 'python', 'python3')) {
        foreach ($found in @(Get-Command $n -ErrorAction SilentlyContinue)) {
            $src = $found.Source
            if (Test-IsStoreStub $src) { continue }
            if ($src) { $c += $src } else { $c += $n }
        }
    }

    # 3. The standard Windows install locations, for a Python that was installed
    #    without PATH and without registering with the launcher.
    $roots = @()
    if ($env:LOCALAPPDATA) { $roots += (Join-Path $env:LOCALAPPDATA 'Programs\Python') }
    if ($env:ProgramFiles) { $roots += $env:ProgramFiles }
    if (${env:ProgramFiles(x86)}) { $roots += ${env:ProgramFiles(x86)} }
    $roots += 'C:\'
    foreach ($r in $roots) {
        if (-not (Test-Path -LiteralPath $r)) { continue }
        foreach ($d in @(Get-ChildItem -LiteralPath $r -Directory -Filter 'Python3*' -ErrorAction SilentlyContinue)) {
            $exe = Join-Path $d.FullName 'python.exe'
            if (Test-Path -LiteralPath $exe) { $c += $exe }
        }
    }

    # 4. The registry, which is where an all-users or non-standard install is
    #    recorded even when it is in none of the places above.
    foreach ($root in @('HKLM:\SOFTWARE\Python\PythonCore',
                        'HKCU:\SOFTWARE\Python\PythonCore',
                        'HKLM:\SOFTWARE\WOW6432Node\Python\PythonCore')) {
        if (-not (Test-Path $root)) { continue }
        foreach ($k in @(Get-ChildItem $root -ErrorAction SilentlyContinue)) {
            $ip = $null
            try { $ip = (Get-ItemProperty -Path (Join-Path $k.PSPath 'InstallPath') -ErrorAction SilentlyContinue).'(default)' } catch {}
            if ($ip) {
                $exe = Join-Path $ip 'python.exe'
                if (Test-Path -LiteralPath $exe) { $c += $exe }
            }
        }
    }

    # Select-Object -Unique keeps first-seen order, so the preference above holds.
    return @($c | Where-Object { $_ } | Select-Object -Unique)
}

# Probe every candidate once and say what it is and why it was or was not
# accepted. This is what turns "No suitable Python found" -- which cannot be
# acted on -- into a list showing, for instance, that 3.14 was found and
# rejected for being too new.
function Get-PythonReport() {
    if ($script:PyReportCache) { return $script:PyReportCache }
    $rows = @()
    foreach ($cand in (Get-PythonCandidateList)) {
        $ver = Get-PythonMinor $cand
        $supported = $false
        if (-not $ver) {
            $note = 'no version reported -- not a working interpreter'
        } else {
            $minor = [int]($ver.Split('.')[1])
            if ($ver.Split('.')[0] -ne '3') { $note = "Python $ver is not Python 3" }
            elseif ($minor -lt $PyMinMinor) { $note = "Python $ver is too old (needs 3.$PyMinMinor or newer)" }
            elseif ($minor -gt $PyMaxMinor) { $note = "Python $ver is too NEW (the pinned spaCy/Presidio wheels need 3.$PyMaxMinor or older)" }
            else { $supported = $true; $note = "Python $ver -- supported" }
        }
        $rows += [pscustomobject]@{ Command = $cand; Version = $ver; Supported = $supported; Note = $note }
    }
    $script:PyReportCache = $rows
    return $rows
}

function Find-Python([string]$Preferred = '') {
    # An explicit SETUP_PYTHON wins outright if it is usable, so a user can
    # always override the search.
    if ($Preferred -and (Test-PythonSupported $Preferred)) { return $Preferred }
    $ok = @(Get-PythonReport | Where-Object { $_.Supported })
    if ($ok.Count -eq 0) { return $null }
    # 3.12 is the verified version, so prefer it, then the rest of the window.
    foreach ($want in @('3.12', '3.13', '3.11')) {
        $hit = $ok | Where-Object { $_.Version -eq $want } | Select-Object -First 1
        if ($hit) { return $hit.Command }
    }
    return $ok[0].Command
}

# Print the report, plus the right next step for what was actually found.
function Show-PythonDiagnostics() {
    $rows = @(Get-PythonReport)
    Write-Hr "Python interpreters found on this machine"
    if ($rows.Count -eq 0) {
        Write-Info "  (none at all -- no python, python3 or py launcher on PATH,"
        Write-Info "   and nothing in the standard install locations or the registry)"
    } else {
        foreach ($r in $rows) {
            $mark = if ($r.Supported) { '[ok]  ' } else { '[no]  ' }
            Write-Host ("  {0}{1}" -f $mark, $r.Command)
            Write-Info "        $($r.Note)"
        }
    }
    Write-Host ""
    # Advise on what was actually found. Telling someone to install Python when
    # they already have a usable one is the failure this whole report exists to
    # prevent.
    $usable = @($rows | Where-Object { $_.Supported })
    if ($usable.Count -gt 0) {
        Write-Ok "A supported Python IS available: $($usable[0].Command)"
        Write-Info "Setup will use it automatically. If it did not, force it with:"
        Write-Info "    `$env:SETUP_PYTHON = '$($usable[0].Command)'; .\setup.ps1"
        return
    }

    $tooNew = @($rows | Where-Object { $_.Version -and [int]($_.Version.Split('.')[1]) -gt $PyMaxMinor })
    if ($rows.Count -gt 0 -and $tooNew.Count -eq $rows.Count) {
        Write-Warn "Every Python on this machine is newer than 3.$PyMaxMinor, so none can be used."
        Write-Info "This is not an arbitrary limit: spaCy publishes no Windows wheel for 3.14,"
        Write-Info "so the install would fail later with a C compiler error instead of here."
    }
    Write-Info "Install Python 3.12 (the verified version; 3.11 and 3.13 also work) from:"
    Write-Info "    https://www.python.org/downloads/windows/"
    Write-Info "  - pick a 'Windows installer (64-bit)' under a 3.12.x release"
    Write-Info "  - tick 'Add python.exe to PATH' on the first installer screen"
    Write-Info "  - keep 'py launcher' ticked (it is on by default)"
    Write-Info "  - then close this window, open a NEW one, and run setup again"
    Write-Info "Installing 3.12 does not remove or replace a 3.13/3.14 you already have."
    Write-Info "Already installed somewhere unusual? Point setup straight at it:"
    Write-Info "    `$env:SETUP_PYTHON = 'C:\path\to\python.exe'; .\setup.ps1"
}

# --- Ollama discovery --------------------------------------------------------
# The same problem Find-Python solves, for the same reason: a just-installed
# program is not on the PATH of a window that was already open. Installing Ollama
# and then running .\start.ps1 in the same terminal reported "Ollama is not
# installed" about a working install -- the single most likely moment for a
# beginner to meet this, since installing it is what they just did. PATH is
# consulted first, then the locations the Windows installer actually uses.
function Find-Ollama() {
    $onPath = (Get-Command 'ollama' -ErrorAction SilentlyContinue | Select-Object -First 1)
    if ($onPath -and $onPath.Source) { return $onPath.Source }
    $candidates = @()
    if ($env:LOCALAPPDATA) { $candidates += (Join-Path $env:LOCALAPPDATA 'Programs\Ollama\ollama.exe') }
    if ($env:ProgramFiles) { $candidates += (Join-Path $env:ProgramFiles 'Ollama\ollama.exe') }
    if (${env:ProgramFiles(x86)}) { $candidates += (Join-Path ${env:ProgramFiles(x86)} 'Ollama\ollama.exe') }
    foreach ($c in $candidates) {
        if (Test-Path -LiteralPath $c) { return $c }
    }
    return $null
}

# --- .env helpers ------------------------------------------------------------
# The key pattern accepts what python-dotenv accepts: an optional `export`
# prefix and whitespace around the `=`. Reading a key with a different spelling
# than the app reads would make these scripts report on a file the app is not
# using.
function Get-DotEnvKeyPattern([string]$Key) {
    return "^\s*(?:export\s+)?$([regex]::Escape($Key))\s*="
}

# Normalise a raw `.env` right-hand side the way python-dotenv does, because the
# app reads the file through python-dotenv and these scripts must agree with it.
# Without this a perfectly valid LLM_PROVIDER="ollama" (or a stray trailing
# space) reads back with the quotes or the space still attached, misses every
# arm of the provider `switch` in start.ps1 and doctor.ps1, and is reported as
# unrecognised while the app itself works fine.
function ConvertFrom-DotEnvValue([string]$Raw) {
    $v = $Raw.Trim()
    if ($v.Length -ge 2) {
        $first = $v.Substring(0, 1)
        $last  = $v.Substring($v.Length - 1, 1)
        # A quoted value is taken verbatim: a '#' inside quotes is data, not a
        # comment, which is why the comment strip below only runs when unquoted.
        if (($first -eq '"' -and $last -eq '"') -or ($first -eq "'" -and $last -eq "'")) {
            return $v.Substring(1, $v.Length - 2)
        }
    }
    # Unquoted: an inline comment starts at a '#' preceded by whitespace, so a
    # value such as an anchor or a fragment keeps its own '#'.
    $idx = $v.IndexOf(' #')
    if ($idx -ge 0) { $v = $v.Substring(0, $idx) }
    return $v.TrimEnd()
}

function Get-EnvValue([string]$Key, [string]$Default = '') {
    $envFile = Join-Path $RepoRoot '.env'
    if (Test-Path $envFile) {
        $pattern = Get-DotEnvKeyPattern $Key
        $line = Get-Content $envFile | Where-Object { $_ -match $pattern } | Select-Object -Last 1
        if ($line) { return (ConvertFrom-DotEnvValue ($line -replace $pattern, '')) }
    }
    $fromEnv = [Environment]::GetEnvironmentVariable($Key)
    if ($fromEnv) { return $fromEnv }
    return $Default
}

function Set-EnvValue([string]$Key, [string]$Value) {
    $envFile = Join-Path $RepoRoot '.env'
    if (-not (Test-Path $envFile)) { return }
    $pattern = Get-DotEnvKeyPattern $Key
    $lines = @(Get-Content $envFile)
    if ($lines -match $pattern) {
        $lines = $lines | ForEach-Object { if ($_ -match $pattern) { "$Key=$Value" } else { $_ } }
    } else {
        $lines += "$Key=$Value"
    }
    # UTF-8 without a BOM, written through .NET rather than Set-Content, for two
    # reasons. `-Encoding ascii` silently replaced every non-ASCII character in
    # the file with '?' -- rewriting one key corrupted unrelated lines. And
    # `-Encoding utf8` is BOM-less only in PowerShell 7: Windows PowerShell 5.1,
    # which setup.bat/start.bat invoke, would prepend a BOM that python-dotenv
    # then reads as part of the first key's name.
    # Convert-Path, not the raw value: .NET resolves a relative path against its
    # own working directory, which is not PowerShell's.
    $full = Convert-Path $envFile
    [System.IO.File]::WriteAllLines($full, [string[]]$lines, (New-Object System.Text.UTF8Encoding($false)))
}

# --- HTTP / port helpers -----------------------------------------------------
function Test-HttpOk([string]$Url) {
    # $true if the URL answers with any HTTP status (a 404 from a running server
    # still counts as "up"); $false only when nothing is listening.
    try {
        Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 -Uri $Url -ErrorAction Stop | Out-Null
        return $true
    } catch {
        if ($_.Exception.Response) { return $true }
        return $false
    }
}

function Wait-Http([string]$Url, [int]$TimeoutSec = 30) {
    $deadline = (Get-Date).AddSeconds($TimeoutSec)
    while ((Get-Date) -lt $deadline) {
        if (Test-HttpOk $Url) { return $true }
        Start-Sleep -Seconds 1
    }
    return $false
}
