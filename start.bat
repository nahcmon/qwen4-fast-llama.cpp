@echo off
rem One-click start for Qwen4-35B-A3B on a 12 GB NVIDIA GPU.
rem Builds the engine on the first run, asks which mode to use, offers to download the files that
rem mode needs, starts the server in the background and opens the web UI.
rem   start.bat                  asks for the mode
rem   start.bat -Mode Quality    every option of qwen4-fast\run-qwen4.ps1 works here too
setlocal
title Qwen4-35B-A3B
cd /d "%~dp0"
if exist "build-cuda\bin\llama-server.exe" goto run
echo The engine is not built yet. Building it now, this takes 10-30 minutes...
call "%~dp0build.bat"
if errorlevel 1 goto fail
:run
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0qwen4-fast\run-qwen4.ps1" -Open %*
if errorlevel 1 goto fail
echo.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0qwen4-fast\stop-with-window.ps1" -Stop "%~dp0qwen4-fast\stop-qwen4.ps1"
echo The server runs in the background. Press a key or close this window to stop it.
pause >nul
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0qwen4-fast\stop-qwen4.ps1"
ping -n 4 127.0.0.1 >nul
exit /b 0
:fail
echo.
echo Not started. Press a key to close this window.
pause >nul
exit /b 1
