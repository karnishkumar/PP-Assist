@echo off
REM PP-Assist setup for Windows -- just double-click this file.
REM
REM It runs setup.ps1 with the execution policy bypassed for this one command,
REM so you never hit the "running scripts is disabled on this system" wall. It
REM finds a suitable Python, builds the environment, installs everything, and
REM writes your .env. When it finishes, double-click start.bat.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup.ps1" %*
echo.
pause
