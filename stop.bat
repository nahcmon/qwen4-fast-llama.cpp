@echo off
rem Stops the Qwen4-35B-A3B server started by start.bat or qwen4-fast\run-qwen4.ps1.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0qwen4-fast\stop-qwen4.ps1"
ping -n 4 127.0.0.1 >nul
