# Qwen4-35B-A3B launcher for one 12 GB NVIDIA GPU (tested: RTX 3080 Ti + Ryzen 5 5600X + 32 GB RAM)
# Starts an OpenAI-compatible server + web UI on port 8080 in the background, reachable from every
# device on your local network (phone, laptop, ...). Use -LocalOnly to keep it on this PC only.
# Stop it with .\stop-qwen4.ps1
# One click: start.bat in the repository root runs this script, opens the web UI and stops the server on a key press.
#
#   .\run-qwen4.ps1                    # asks for the mode
#   .\run-qwen4.ps1 -Mode FastDraft    # Fast + DFlash2 drafter: ~157 tok/s, same output as Fast, 64k context
#   .\run-qwen4.ps1 -Mode Fast         # whole model in VRAM, ~142 tok/s, lower quality (top-1 ~83 % vs Q8), 96k context
#   .\run-qwen4.ps1 -Mode Quality      # Q4-level quality (top-1 93.3 % vs Q8), experts in system RAM, ~50 tok/s, 128k
#   .\run-qwen4.ps1 -Mode Original     # closest to the unquantized model: 6-bit experts, 16-bit activation math, ~43 tok/s, 64k
#   .\run-qwen4.ps1 -Mode Original -Q8 # the same with Unsloth's full Q8_0 experts: for PCs with 48 GB of RAM or more
#   .\run-qwen4.ps1 -Ctx 32768         # different context size (defaults above: the most that fits in 12 GB)
#   .\run-qwen4.ps1 -Parallel 8 -Ctx 65536   # how many requests run at the same time (default 4)
#   .\run-qwen4.ps1 -Kv q8_0 -Ctx 36864      # Fast modes: 8-bit KV cache instead of 4-bit (KLD 0.4142 vs 0.4155, 2x memory)
#   .\run-qwen4.ps1 -NoVision          # no image input (it is on by default in every mode, mmproj-F16.gguf)
#   .\run-qwen4.ps1 -ImageTokens 2048  # more detail per image (default 1024; more needs more VRAM)
#   .\run-qwen4.ps1 -Foreground        # run in this window (Ctrl+C to stop) instead of the background
#   .\run-qwen4.ps1 -ModelDir D:\models -Engine C:\llama\llama-server.exe   # other locations
#
# Files in -ModelDir (default: this folder), names exactly as downloaded:
#   Quality: Qwen4-35B-A3B-Quality-00001-of-00002.gguf   (nahcmon/Qwen4-35B-A3B-fast-GGUF)
#   Original: Qwen4-35B-A3B-Original-00001-of-00002.gguf (nahcmon/Qwen4-35B-A3B-fast-GGUF)
#   Original -Q8: Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf (unsloth/Qwen4-35B-A3B-GGUF, folder Q8_0) instead
#   Fast:    Qwen4-35B-A3B-UD-IQ1_M-00001-of-00002.gguf  (unsloth/Qwen4-35B-A3B-GGUF, folder UD-IQ1_M)
#   all:     Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf      (unsloth/Qwen4-35B-A3B-GGUF, folder Q8_0: the Q8 token table)
#   vision:  mmproj-F16.gguf                             (unsloth/Qwen4-35B-A3B-GGUF)
#   FastDraft: Qwen4-35B-A3B-DFlash2-Q5_K_M.gguf          (nahcmon/Qwen4-35B-A3B-fast-GGUF)
# A mode only needs its own files; if one is missing the launcher lists what is missing and offers to download it
# (curl, resumable; HF_ENDPOINT selects a mirror). On first start the launcher hard-links them to
# Qwen4-35B-A3B-<Mode>-0000N-of-00002.gguf (no extra disk space).
#
# Notes:
#  - The context is ONE pool shared by all parallel requests (-kvu): any single request can use all of it.
#  - Requests that start with the same text (e.g. agents/subagents sharing a long system prompt) share it in the
#    cache: it is stored once and not processed again (LLAMA_KV_FORK=0 turns this off).
#  - Reasoning: the web UI's selector (Off / low / high / xhigh) and the API's reasoning_effort both work;
#    "off" (or enable_thinking=false) answers directly. Sampling follows Qwen's model card: temp 1.0, top-p 0.95,
#    top-k 20 with reasoning; temp 0.7, top-p 0.8, top-k 20, presence penalty 1.5 with reasoning off. A request that
#    sets its own values keeps them.
#  - Quality mode keeps the experts in system RAM and a 3.75-4.25 GB cache of the most used experts on the GPU.
#    It needs the model on an SSD and ~25 GB of free RAM for the file cache. The first prompts after a start are
#    slower (a long paste ~300-700 tok/s) while the experts they use are read from disk; after a few requests a
#    long prompt runs at ~1,500-1,700 tok/s.
#  - Original mode works the same way with larger experts (25 GB in RAM, ~27 GB free RAM needed) and adds a second
#    8-bit plane to the activations the GPU kernels read, so the math is as precise as the weights. Measured against
#    the float-math Q8_0 reference: top-1 95.1 % (Q8_0 itself on the normal kernels: 94.5 %; -Q8: 96.7 %, the noise floor).
#  - The per-layer token table (the 2nd file, 21.8 GB) always stays in system RAM; only the rows a token needs are read.
#  - VRAM: ~11.4-12.0 GB in every mode at its default context (more chats or context = more). Close other GPU-heavy apps first: if VRAM
#    overflows, Windows silently spills into shared memory and speed drops a lot.
#  - Network: there is no password. Anyone on your Wi-Fi/LAN can use the chat while it runs; use -LocalOnly on
#    untrusted networks. If other devices can't connect, allow llama-server.exe in the Windows Firewall prompt.
#  - The model name for API clients is "qwen4-35b-a3b". Log file: qwen4-server.log next to this script.
param(
    [ValidateSet('', 'FastDraft', 'Fast', 'Quality', 'Original')][string]$Mode = '',
    [int]$Ctx = 0,
    [ValidateSet('', 'q8_0', 'q4_0')][string]$Kv = '',
    [int]$Parallel = 0,
    [switch]$Vision,
    [switch]$NoVision,
    [switch]$Draft,
    [switch]$Q8,
    [int]$ImageTokens = 1024,
    [switch]$Foreground,
    [int]$Port = 8080,
    [int]$CacheRam = 0,
    [switch]$LocalOnly,
    [switch]$Open,           # open the web UI in the browser when the server is ready
    [string]$ModelDir = $PSScriptRoot,
    [string]$Engine = (Join-Path $PSScriptRoot "..\build-cuda\bin\llama-server.exe")
)

$exe = (Resolve-Path $Engine).Path
$pidFile = Join-Path $PSScriptRoot "qwen4-server.pid"
$logFile = Join-Path $PSScriptRoot "qwen4-server.log"

if (Test-Path $pidFile) {
    $old = Get-Process -Id ([int](Get-Content $pidFile -Raw).Trim()) -ErrorAction SilentlyContinue
    if ($old -and $old.Path -eq $exe) {
        Write-Host "Server already running (PID $($old.Id)). Run .\stop-qwen4.ps1 first to change the mode." -ForegroundColor Yellow
        if ($Open) { Start-Process "http://127.0.0.1:$Port"; exit 0 }
        exit 1
    }
}

if (-not $Mode) {
    Write-Host "Qwen4-35B-A3B - pick a mode:"
    Write-Host "  1) Fast + DFlash2  same output as Fast          | ~157 tok/s, ~150 after a 28k prompt, prefill ~1,870-2,300 tok/s | 64k context"
    Write-Host "  2) Fast            top-1 82.6 % vs Q8, KLD 0.41  | ~142 tok/s, ~110 after a 28k prompt, prefill ~1,950-2,360 tok/s | 96k context"
    Write-Host "  3) Quality         top-1 93.3 % vs Q8, KLD 0.067 | ~50 tok/s, prefill ~1,550 tok/s (warm)                         | 128k context"
    Write-Host "  4) Original        top-1 95.1 % vs float Q8 (noise floor 96.6 %) | ~43 tok/s, prefill ~360-850 tok/s          | 64k context"
    Write-Host "  all modes: image input, 4 chats at once, the GPU part stays inside 12 GB"
    $pick = Read-Host "Mode [1]"
    $Mode = switch ($pick) { '2' { 'Fast' } '3' { 'Quality' } '4' { 'Original' } default { 'FastDraft' } }
}
$Vision = -not $NoVision   # image input is on by default (-Vision is kept for old command lines)
if ($Mode -eq 'FastDraft') { $Mode = 'Fast'; $Draft = $true }   # -Mode Fast -Draft still works too
if ($Draft -and $Mode -ne 'Fast') { Write-Host "-Draft only helps in Fast mode (measured: no gain when the experts are in RAM)." -ForegroundColor Red; exit 1 }
if ($Q8 -and $Mode -ne 'Original') { Write-Host "-Q8 belongs to -Mode Original." -ForegroundColor Red; exit 1 }
# 4 chats by default: each chat's recurrent state takes ~63 MB of VRAM, which goes to context instead
if ($Parallel -le 0) { $Parallel = 4 }
# largest context per mode that stays in VRAM through a full-length paste with an image encoder loaded (4 chats)
if ($Ctx -le 0) { $Ctx = if ($Mode -eq 'Original' -or $Draft) { 65536 } elseif ($Mode -eq 'Quality') { 131072 } else { 98304 } }


# hard-link the downloaded files to the split names llama.cpp expects (<prefix>-00001/00002-of-00002.gguf)
# Original with -Q8: Unsloth's two Q8_0 files as downloaded (the full 8-bit experts, 35.6 GB: needs 48 GB of RAM)
$prefix = if ($Mode -eq 'Original' -and $Q8) { 'Q8_0' } else { $Mode }
$src = @{ 1 = $(if ($Mode -eq 'Fast') { 'Qwen4-35B-A3B-UD-IQ1_M-00001-of-00002.gguf' } else { "Qwen4-35B-A3B-$prefix-00001-of-00002.gguf" });
          2 = 'Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf' }
# files this start needs and does not find: list them, ask once, download with curl (resumes a .part file)
$hf = if ($env:HF_ENDPOINT) { $env:HF_ENDPOINT.TrimEnd('/') } else { 'https://huggingface.co' }
$ours = 'nahcmon/Qwen4-35B-A3B-fast-GGUF/resolve/main'; $unsloth = 'unsloth/Qwen4-35B-A3B-GGUF/resolve/main'
$files = @{   # name = path on Hugging Face, size in GB
    'Qwen4-35B-A3B-Quality-00001-of-00002.gguf'  = @("$ours/Qwen4-35B-A3B-Quality-00001-of-00002.gguf", 25.1)
    'Qwen4-35B-A3B-Original-00001-of-00002.gguf' = @("$ours/Qwen4-35B-A3B-Original-00001-of-00002.gguf", 30.2)
    'Qwen4-35B-A3B-DFlash2-Q5_K_M.gguf'          = @("$ours/Qwen4-35B-A3B-DFlash2-Q5_K_M.gguf", 0.3)
    'Qwen4-35B-A3B-UD-IQ1_M-00001-of-00002.gguf' = @("$unsloth/UD-IQ1_M/Qwen4-35B-A3B-UD-IQ1_M-00001-of-00002.gguf", 10.8)
    'Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf'     = @("$unsloth/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf", 38.2)
    'Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf'     = @("$unsloth/Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf", 21.8)
    'mmproj-F16.gguf'                            = @("$unsloth/mmproj-F16.gguf", 0.9)
}
$need = @()
foreach ($n in 1, 2) { if (-not (Test-Path (Join-Path $ModelDir "Qwen4-35B-A3B-$prefix-0000$n-of-00002.gguf"))) { $need += $src[$n] } }
if ($Draft) { $need += 'Qwen4-35B-A3B-DFlash2-Q5_K_M.gguf' }
if ($Vision -and -not $env:QWEN4_MMPROJ) { $need += 'mmproj-F16.gguf' }
$missing = @($need | Where-Object { -not (Test-Path (Join-Path $ModelDir $_)) })
if ($missing) {
    Write-Host "Files this mode needs and that are not in ${ModelDir}:" -ForegroundColor Yellow
    $total = 0
    foreach ($f in $missing) { $total += $files[$f][1]; Write-Host ('  {0,-46} {1,5:N1} GB' -f $f, $files[$f][1]) }
    $answer = Read-Host ('Download them now from Hugging Face ({0:N1} GB)? [y/N]' -f $total)
    if ($answer -notmatch '^[yYjJ]') { Write-Host 'Not downloaded. The file list with the sources is at the top of this script; -ModelDir names another folder.' -ForegroundColor Red; exit 1 }
    foreach ($f in $missing) {
        $target = Join-Path $ModelDir $f
        Write-Host "Downloading $f ..."
        & curl.exe -L --fail --retry 5 --retry-delay 5 -C - -o "$target.part" "$hf/$($files[$f][0])"
        if ($LASTEXITCODE -ne 0) { Write-Host "Download of $f stopped (curl exit code $LASTEXITCODE). Start again to resume it." -ForegroundColor Red; exit 1 }
        Move-Item "$target.part" $target
    }
}
foreach ($n in 1, 2) {
    $dst = Join-Path $ModelDir "Qwen4-35B-A3B-$prefix-0000$n-of-00002.gguf"
    if (Test-Path $dst) { continue }
    $s = Join-Path $ModelDir $src[$n]
    if (-not (Test-Path $s)) { Write-Host "Missing file: $s (see the file list at the top of this script)" -ForegroundColor Red; exit 1 }
    try { New-Item -ItemType HardLink -Path $dst -Target $s -ErrorAction Stop | Out-Null }
    catch { Write-Host "Could not link $($src[$n]) -> $(Split-Path $dst -Leaf) ($($_.Exception.Message)). Copy or rename it yourself." -ForegroundColor Red; exit 1 }
}
$model = Join-Path $ModelDir "Qwen4-35B-A3B-$prefix-00001-of-00002.gguf"
if ($Q8) {
    $ramGb = [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB)
    if ($ramGb -lt 46) { Write-Host "-Q8 keeps 33 GB of experts in RAM; this PC has $ramGb GB, so tokens will wait for the disk (~10 tok/s). Without -Q8 the 6-bit file fits." -ForegroundColor Yellow }
}
# Fast: 4-bit KV with the Hadamard rotation (KLD 0.4155 vs 0.4142 for q8_0, PPL at 16k context 2.6018 vs 2.6007),
# half the memory. Quality keeps q8_0: there 4-bit KV costs more than the quant itself saves (KLD 0.0669 -> 0.0750)
if (-not $Kv) { $Kv = if ($Mode -eq 'Fast') { 'q4_0' } else { 'q8_0' } }

# the model card's sampling for answers without reasoning (the server applies it when a request turns reasoning off)
$env:LLAMA_NOTHINK_SAMPLING = '{"temperature":0.7,"top_p":0.8,"top_k":20,"min_p":0.0,"presence_penalty":1.5}'
$common = @('-m', $model, '-c', "$Ctx", '--jinja', '-ngl', '99', '--fit', 'off', '-fa', 'on', '-np', "$Parallel",
            '-ctk', $Kv, '-ctv', $Kv, '-lzm', 'on', '-ot', 'per_layer_token_embd=CPU',
            '--cache-ram', "$CacheRam", '--ctx-checkpoints', '2', '--alias', 'qwen4-35b-a3b',
            '--temp', '1.0', '--top-p', '0.95', '--top-k', '20', '--min-p', '0.0', '--presence-penalty', '0.0', '-bs',
            '--host', $(if ($LocalOnly) { '127.0.0.1' } else { '0.0.0.0' }), '--port', "$Port")
if ($Parallel -gt 1) { $common += '-kvu' }   # one shared KV cache for all chats
if ($Draft) {
    $drafter = Join-Path $ModelDir "Qwen4-35B-A3B-DFlash2-Q5_K_M.gguf"
    if (-not (Test-Path $drafter)) { Write-Host "Missing file: $drafter (see the file list at the top of this script)" -ForegroundColor Red; exit 1 }
    # DFlash2 drafts from the target's hidden states; 3 tokens per step is fastest at Qwen's sampling temperatures
    $common += @('-md', $drafter, '--spec-type', $(if ($env:QWEN4_SPEC_TYPE) { $env:QWEN4_SPEC_TYPE } else { 'draft-dflash2' }), '--spec-draft-n-max', '3', '--spec-draft-n-min', '1',
                 '-ngld', '99', '-ctkd', 'bf16', '-ctvd', 'bf16', '--spec-draft-n-ubatch', $(if ($env:QWEN4_DRAFT_UB) { $env:QWEN4_DRAFT_UB } else { '64' }),
                 '--spec-draft-sampling', 'probabilistic', '--spec-draft-p-min', '0.0')
}
if ($Vision) {
    $mmproj = if ($env:QWEN4_MMPROJ) { $env:QWEN4_MMPROJ } else { Join-Path $ModelDir "mmproj-F16.gguf" }
    if (-not (Test-Path $mmproj)) { Write-Host "Vision file not found: $mmproj  (download it, or start with -NoVision for text only)" -ForegroundColor Red; exit 1 }
    $common += @('--mmproj', $mmproj, '--image-max-tokens', "$ImageTokens")
}
# the image encoder weights (0.86 GB) stay in system RAM and are streamed to the GPU while an image is encoded
# (~1 s per photo); the VRAM goes to context and the expert cache instead
# (QWEN4_MMPROJ_GPU=1: weights in VRAM, QWEN4_MMPROJ_CPU=1: encode on the CPU; for tests)
if ($Vision -and -not $env:QWEN4_MMPROJ_GPU) {
    if ($env:QWEN4_MMPROJ_CPU) { $common += '--no-mmproj-offload' } elseif (-not $env:MTMD_WEIGHTS_ON_HOST) { $env:MTMD_WEIGHTS_ON_HOST = '2' }
}

if ($Mode -eq 'Fast') {
    # Unsloth UD-IQ1_M (10.8 GB) fully on the GPU; the token table comes from Q8_0 and stays in RAM
    $args2 = $common + @('-ub', '512', '-t', '2')
} else {
    # GPTQ Q4/Q5/Q6 experts + all other tensors at Q8_0. Experts stay in RAM, the GPU caches the most used ones;
    # small batches (decode, a few chats) compute 85 % of the cache misses on the CPU instead of uploading them.
    $cacheMib = if ($Vision -and $env:QWEN4_MMPROJ_GPU) { 3584 } elseif ($Vision) { 4352 } else { 4608 }
    if ($Kv -eq 'q8_0' -and $Ctx -gt 98304) { $cacheMib -= 512 }   # 8-bit KV at 128k: 0.5 GB less expert cache
    if ($Mode -eq 'Original' -and $Ctx -le 65536) { $cacheMib += 768 }   # 64k context leaves room for more cached experts
    if ($env:QWEN4_MOE_CACHE_MIB) { $cacheMib = [int]$env:QWEN4_MOE_CACHE_MIB }
    # Original: 6-bit experts (or the full Q8_0 file with -Q8) with two 8-bit activation planes in the GPU kernels
    # (GGML_CUDA_FLOAT_ACT=2); every expert is computed on the GPU, because the CPU kernels round the activations to 8 bits
    $cpuShare = if ($Mode -eq 'Original') { '0' } else { '0.85' }
    if ($Mode -eq 'Original' -and -not $env:GGML_CUDA_FLOAT_ACT) { $env:GGML_CUDA_FLOAT_ACT = '2' }
    $args2 = $common + @('-ub', '4096', '-b', '4096', '-t', '6', '--cpu-moe', '--moe-cache-mib', "$cacheMib",
                         '--moe-cache-cpu-share', $cpuShare)
}

if ($env:QWEN4_EXTRA) { $args2 += $env:QWEN4_EXTRA.Split(' ', [StringSplitOptions]::RemoveEmptyEntries) }   # extra server flags, for tests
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
if ($Open) { Start-Process "http://127.0.0.1:$Port" }
