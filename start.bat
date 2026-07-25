@echo off
REM PP-Assist -- just double-click this file to start everything.
REM
REM It runs start.ps1 with the execution policy bypassed for this one command,
REM launches the API and the web interface, and opens your browser. Close this
REM window (or press Ctrl-C) to stop everything.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start.ps1" %*
echo.
pause
