# Qwen4-35B-A3B launcher for one 12 GB NVIDIA GPU (tested: RTX 3080 Ti + Ryzen 5 5600X + 32 GB RAM)
# Starts an OpenAI-compatible server + web UI on port 8080 in the background, reachable from every
# device on your local network (phone, laptop, ...). Use -LocalOnly to keep it on this PC only.
# Stop it with .\stop-qwen4.ps1
#
#   .\run-qwen4.ps1                    # asks for the mode
#   .\run-qwen4.ps1 -Mode FastDraft    # Fast + DFlash2 drafter: ~160 tok/s, same output as Fast, 4 chats
#   .\run-qwen4.ps1 -Mode Fast         # whole model in VRAM, ~125 tok/s, lower quality (top-1 ~83 % vs Q8), 8 chats
#   .\run-qwen4.ps1 -Mode Quality      # Q4-level quality (top-1 93.3 % vs Q8), experts in system RAM, ~60 tok/s
#   .\run-qwen4.ps1 -Ctx 65536         # different context size (default 36864)
#   .\run-qwen4.ps1 -Parallel 2        # how many requests run at the same time (default: Fast 8, Quality 4)
#   .\run-qwen4.ps1 -Mode Quality -Vision   # image input (mmproj-F16.gguf, Quality mode only)
#   .\run-qwen4.ps1 -Mode Quality -Vision -ImageTokens 2048   # more detail per image (default 1024; more needs more VRAM)
#   .\run-qwen4.ps1 -Foreground        # run in this window (Ctrl+C to stop) instead of the background
#   .\run-qwen4.ps1 -ModelDir D:\models -Engine C:\llama\llama-server.exe   # other locations
#
# Files in -ModelDir (default: this folder), names exactly as downloaded:
#   Quality: Qwen4-35B-A3B-Quality-00001-of-00002.gguf   (nahcmon/Qwen4-35B-A3B-fast-GGUF)
#   Fast:    Qwen4-35B-A3B-UD-IQ1_M-00001-of-00002.gguf  (unsloth/Qwen4-35B-A3B-GGUF, folder UD-IQ1_M)
#   both:    Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf      (unsloth/Qwen4-35B-A3B-GGUF, folder Q8_0: the Q8 token table)
#   vision:  mmproj-F16.gguf                             (unsloth/Qwen4-35B-A3B-GGUF)
#   FastDraft: Qwen4-35B-A3B-DFlash2-Q5_K_M.gguf          (nahcmon/Qwen4-35B-A3B-fast-GGUF)
# On first start the launcher hard-links them to Qwen4-35B-A3B-<Mode>-0000N-of-00002.gguf (no extra disk space).
#
# Notes:
#  - The context is ONE pool shared by all parallel requests (-kvu): any single request can use all of it.
#  - Requests that start with the same text (e.g. agents/subagents sharing a long system prompt) share it in the
#    cache: it is stored once and not processed again (LLAMA_KV_FORK=0 turns this off).
#  - Reasoning: the web UI's selector (Off / low / high / xhigh) and the API's reasoning_effort both work;
#    "off" (or enable_thinking=false) answers directly. Default sampling is Qwen's: temp 0.6, top-p 0.95, top-k 20.
#  - Quality mode keeps the experts in system RAM and a 4.5 GB cache of the most used experts on the GPU.
#    It needs the model on an SSD and ~25 GB of free RAM for the file cache. The first prompts after a start are
#    slower (a long paste ~300-700 tok/s) while the experts they use are read from disk; after a few requests a
#    long prompt runs at ~1,500-1,700 tok/s.
#  - The per-layer token table (the 2nd file, 21.8 GB) always stays in system RAM; only the rows a token needs are read.
#  - VRAM: Fast ~11.0-11.6 GB, Quality ~9.6-11.4 GB (more chats = more). Close other GPU-heavy apps first: if VRAM
#    overflows, Windows silently spills into shared memory and speed drops a lot.
#  - Network: there is no password. Anyone on your Wi-Fi/LAN can use the chat while it runs; use -LocalOnly on
#    untrusted networks. If other devices can't connect, allow llama-server.exe in the Windows Firewall prompt.
#  - The model name for API clients is "qwen4-35b-a3b". Log file: qwen4-server.log next to this script.
param(
    [ValidateSet('', 'FastDraft', 'Fast', 'Quality')][string]$Mode = '',
    [int]$Ctx = 36864,
    [int]$Parallel = 0,
    [switch]$Vision,
    [switch]$Draft,
    [int]$ImageTokens = 1024,
    [switch]$Foreground,
    [int]$Port = 8080,
    [int]$CacheRam = 0,
    [switch]$LocalOnly,
    [string]$ModelDir = $PSScriptRoot,
    [string]$Engine = (Join-Path $PSScriptRoot "..\build-cuda\bin\llama-server.exe")
)

$exe = (Resolve-Path $Engine).Path
$pidFile = Join-Path $PSScriptRoot "qwen4-server.pid"
$logFile = Join-Path $PSScriptRoot "qwen4-server.log"

if (Test-Path $pidFile) {
    $old = Get-Process -Id ([int](Get-Content $pidFile -Raw).Trim()) -ErrorAction SilentlyContinue
    if ($old -and $old.Path -eq $exe) { Write-Host "Server already running (PID $($old.Id)). Run .\stop-qwen4.ps1 first." -ForegroundColor Yellow; exit 1 }
}

if (-not $Mode) {
    Write-Host "Qwen4-35B-A3B - pick a mode:"
    Write-Host "  1) Fast + DFlash2  same output as Fast          | ~160 tok/s, ~130 after a 28k prompt, prefill ~1,870-2,320 tok/s | all in VRAM, 4 chats"
    Write-Host "  2) Fast            top-1 82.6 % vs Q8, KLD 0.41  | ~125 tok/s, ~100 after a 28k prompt, prefill ~2,000-2,400 tok/s | all in VRAM, 8 chats"
    Write-Host "  3) Quality         top-1 93.3 % vs Q8, KLD 0.065 | ~60 tok/s, prefill ~1,000-1,650 tok/s (warm) | experts in RAM, 4 chats, vision"
    $pick = Read-Host "Mode [1]"
    $Mode = switch ($pick) { '2' { 'Fast' } '3' { 'Quality' } default { 'FastDraft' } }
}
if ($Mode -eq 'FastDraft') { $Mode = 'Fast'; $Draft = $true }   # -Mode Fast -Draft still works too
if ($Draft -and $Mode -ne 'Fast') { Write-Host "-Draft is only tested in Fast mode so far." -ForegroundColor Red; exit 1 }
# the drafter needs ~300 MB of VRAM: with it, 4 chats fit at 36k context (8 would spill into shared memory)
if ($Parallel -le 0) { $Parallel = if ($Mode -eq 'Fast') { if ($Draft) { 4 } else { 8 } } else { 4 } }

if ($Vision -and $Mode -eq 'Fast') { Write-Host "-Vision needs Quality mode (Fast mode has no VRAM left for the image encoder)." -ForegroundColor Red; exit 1 }

# hard-link the downloaded files to the split names llama.cpp expects (<prefix>-00001/00002-of-00002.gguf)
$src = @{ 1 = $(if ($Mode -eq 'Fast') { 'Qwen4-35B-A3B-UD-IQ1_M-00001-of-00002.gguf' } else { 'Qwen4-35B-A3B-Quality-00001-of-00002.gguf' });
          2 = 'Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf' }
foreach ($n in 1, 2) {
    $dst = Join-Path $ModelDir "Qwen4-35B-A3B-$Mode-0000$n-of-00002.gguf"
    if (Test-Path $dst) { continue }
    $s = Join-Path $ModelDir $src[$n]
    if (-not (Test-Path $s)) { Write-Host "Missing file: $s (see the file list at the top of this script)" -ForegroundColor Red; exit 1 }
    try { New-Item -ItemType HardLink -Path $dst -Target $s -ErrorAction Stop | Out-Null }
    catch { Write-Host "Could not link $($src[$n]) -> $(Split-Path $dst -Leaf) ($($_.Exception.Message)). Copy or rename it yourself." -ForegroundColor Red; exit 1 }
}
$model = Join-Path $ModelDir "Qwen4-35B-A3B-$Mode-00001-of-00002.gguf"

$common = @('-m', $model, '-c', "$Ctx", '--jinja', '-ngl', '99', '--fit', 'off', '-fa', 'on', '-np', "$Parallel",
            '-ctk', 'q8_0', '-ctv', 'q8_0', '-lzm', 'on', '-ot', 'per_layer_token_embd=CPU',
            '--cache-ram', "$CacheRam", '--ctx-checkpoints', '2', '--alias', 'qwen4-35b-a3b',
            '--temp', '0.6', '--top-p', '0.95', '--top-k', '20', '--min-p', '0.0', '-bs',
            '--host', $(if ($LocalOnly) { '127.0.0.1' } else { '0.0.0.0' }), '--port', "$Port")
if ($Parallel -gt 1) { $common += '-kvu' }   # one shared KV cache for all chats
if ($Draft) {
    $drafter = Join-Path $ModelDir "Qwen4-35B-A3B-DFlash2-Q5_K_M.gguf"
    if (-not (Test-Path $drafter)) { Write-Host "Missing file: $drafter (see the file list at the top of this script)" -ForegroundColor Red; exit 1 }
    # DFlash2 drafts from the target's hidden states; 3 tokens per step is fastest at Qwen's sampling temperatures
    $common += @('-md', $drafter, '--spec-type', 'draft-dflash2', '--spec-draft-n-max', '3', '--spec-draft-n-min', '1',
                 '-ngld', '99', '-ctkd', 'bf16', '-ctvd', 'bf16', '--spec-draft-n-ubatch', '256',
                 '--spec-draft-sampling', 'probabilistic', '--spec-draft-p-min', '0.0')
}
if ($Vision) { $common += @('--mmproj', (Join-Path $ModelDir "mmproj-F16.gguf"), '--image-max-tokens', "$ImageTokens") }

if ($Mode -eq 'Fast') {
    # Unsloth UD-IQ1_M (10.8 GB) fully on the GPU; the token table comes from Q8_0 and stays in RAM
    $args2 = $common + @('-ub', '512', '-t', '2')
} else {
    # GPTQ Q4/Q5/Q6 experts + all other tensors at Q8_0. Experts stay in RAM, the GPU caches the most used ones;
    # small batches (decode, a few chats) compute 85 % of the cache misses on the CPU instead of uploading them.
    $cacheMib = if ($Vision) { 3584 } else { 4608 }
    $args2 = $common + @('-ub', '4096', '-b', '4096', '-t', '6', '--cpu-moe', '--moe-cache-mib', "$cacheMib",
                         '--moe-cache-cpu-share', '0.85')
}

if ($Foreground) { & $exe @args2; exit $LASTEXITCODE }

$p = Start-Process -FilePath $exe -ArgumentList $args2 -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput $logFile -RedirectStandardError "$logFile.err"
$p.Id | Set-Content $pidFile
Write-Host "Starting Qwen4-35B-A3B $Mode$(if ($Draft) { ' + DFlash2' }) ($Ctx context, $Parallel parallel, PID $($p.Id))..." -NoNewline
while ($true) {
    if ($p.HasExited) { Write-Host " FAILED. See $logFile.err" -ForegroundColor Red; Remove-Item $pidFile -Force; exit 1 }
    try { if ((Invoke-RestMethod "http://127.0.0.1:$Port/health" -TimeoutSec 2).status -eq 'ok') { break } } catch {}
    Start-Sleep -Milliseconds 500; Write-Host "." -NoNewline
}
# warm-up: one tiny request loads the weights (and in Quality mode the hot experts) before the first real chat
try { Invoke-RestMethod "http://127.0.0.1:$Port/completion" -Method Post -ContentType 'application/json' `
        -Body '{"prompt":"Hello","n_predict":4,"cache_prompt":false}' -TimeoutSec 300 | Out-Null } catch {}
Write-Host " ready." -ForegroundColor Green
Write-Host "Web UI / API: http://127.0.0.1:$Port   (OpenAI API base: http://127.0.0.1:$Port/v1)"
if (-not $LocalOnly) {
    $lan = Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
           Where-Object { $_.PrefixOrigin -in 'Dhcp', 'Manual' -and $_.IPAddress -notlike '169.254.*' -and $_.IPAddress -ne '127.0.0.1' -and $_.InterfaceAlias -notlike 'vEthernet*' }
    foreach ($a in $lan) { Write-Host "From other devices on your network: http://$($a.IPAddress):$Port   ($($a.InterfaceAlias))" -ForegroundColor Cyan }
    Write-Host "No password - anyone on your network can use it while it runs." -ForegroundColor DarkYellow
}
Write-Host "Stop with: .\stop-qwen4.ps1"
