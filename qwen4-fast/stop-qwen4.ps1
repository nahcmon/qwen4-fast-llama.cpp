param([string]$Engine = (Join-Path $PSScriptRoot "..\build-cuda\bin\llama-server.exe"))
# Stops the Qwen4-35B-A3B server started by run-qwen4.ps1
#   .\stop-qwen4.ps1
#   .\stop-qwen4.ps1 -Engine C:\llama\llama-server.exe   # if run-qwen4.ps1 was started with -Engine

$pidFile = Join-Path $PSScriptRoot "qwen4-server.pid"
$exes    = @([IO.Path]::GetFullPath($Engine))
$stopped = 0
$id = -1

if (Test-Path $pidFile) {
    $id = [int](Get-Content $pidFile -Raw).Trim()
    $p = Get-Process -Id $id -ErrorAction SilentlyContinue
    if ($p -and $p.ProcessName -eq 'llama-server') { Stop-Process -Id $id -Force; $p.WaitForExit(30000) | Out-Null; $stopped++ }
    Remove-Item $pidFile -Force
}

# Fallback: any other llama-server started from the same engine
Get-Process llama-server -ErrorAction SilentlyContinue | Where-Object { $exes -contains $_.Path -and $_.Id -ne $id } | ForEach-Object {
    Stop-Process -Id $_.Id -Force; $_.WaitForExit(30000) | Out-Null; $stopped++
}

if ($stopped) { Write-Host "Qwen4 server stopped ($stopped process(es)). VRAM is free again." -ForegroundColor Green }
else          { Write-Host "No Qwen4 server was running." -ForegroundColor Yellow }
