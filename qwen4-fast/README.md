# qwen4-fast: Qwen4-35B-A3B on a 12 GB GPU

Branch `qwen4-fast` of llama.cpp plus a launcher that runs [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)
on one 12 GB NVIDIA GPU in three modes:

- **Fast + DFlash2** (`-Mode FastDraft`, the default): Fast plus a 286 MB speculative drafter. Same output as Fast,
  ~160 tok/s, 4 chats.
- **Fast** (`-Mode Fast`): Unsloth's UD-IQ1_M fully in VRAM with the full-precision (Q8) token table. ~125 tok/s, 8 chats.
- **Quality** (`-Mode Quality`): our GPTQ quant ([nahcmon/Qwen4-35B-A3B-fast-GGUF](https://huggingface.co/nahcmon/Qwen4-35B-A3B-fast-GGUF)),
  lower KLD than Unsloth's UD-Q4_K_XL, experts in system RAM with a GPU cache of the most used ones. ~60 tok/s, vision.

All use a 36k context shared by all chats, q8_0 KV cache, and an OpenAI-compatible server with web UI on your LAN.

## Results

Current build, the three launcher modes (engine_ab.py: OpenAI client, 1 chat, 36k context, 3 x 384-token answers
at temperature 0.6 + 6.4k / 28.8k-token prompts; prefill = prompt / time to first token):

| | Fast + DFlash2 | Fast | Quality |
|---|---:|---:|---:|
| decode, short prompt | **159.9 tok/s** | 125.7 tok/s | 59.9 tok/s |
| decode after a 28.8k prompt | **131.5 tok/s** | 100.2 tok/s | 58.6 tok/s |
| prefill 6.4k / 28.8k tokens | 1,873 / 2,324 tok/s | **2,006 / 2,394 tok/s** | 993 / 1,658 tok/s (warm) |
| quality: KLD vs Q8_0 / top-1 | 0.4134 / 82.56 % (same as Fast) | 0.4134 / 82.56 % | **0.0647 / 93.28 %** |
| VRAM | 11.9 GB | 11.2 GB | 10.0 GB |
| chats at once (default) | 4 | 8 | 4 |

Quality mode went from ~31 to ~60 tok/s with a fix to the CUDA graph cache: it runs each token as ~40 graph pieces
(experts partly on the CPU), and the old 4-entry cache evicted pieces of the current token every step.

### First release vs stock llama.cpp

RTX 3080 Ti 12 GB, Ryzen 5 5600X, 32 GB DDR4, Windows 11, model on NVMe. Original = Unsloth UD-Q4_K_XL on stock
llama.cpp with default settings (auto-fit), 36k context. bench.py: decode = 3 prompts x 384 tokens at temperature 1.0;
long prompts are 6.4k and 28.8k tokens.

| | original (UD-Q4_K_XL, stock) | Quality | Fast |
|---|---:|---:|---:|
| decode, short prompt | 29.1 tok/s | **51.7 tok/s** | **111.0 tok/s** |
| prefill 6.4k / 28.8k tokens | 130 / 76 tok/s | **1,492 / 1,719 tok/s** (warm) | **1,651 / 1,850 tok/s** |
| decode after a 28.8k prompt | 21.3 tok/s | 42-47 tok/s | 96.0 tok/s |
| 8 chats at once, total | - | 89.8 tok/s | **354.0 tok/s** |
| quality: KLD vs Q8_0 / top-1 | 0.0812 / 92.72 % | **0.0647 / 93.28 %** | 0.4134 / 82.56 % |
| VRAM | 11.2 GB (rest in RAM) | 9.6-11.4 GB | 11.1-11.4 GB |

Fast + DFlash2 (first release, same bench, 36k context, 4 chats; baseline = Fast with the same settings, measured
back to back):

| | Fast | Fast + DFlash2 |
|---|---:|---:|
| decode, short prompt | 121.7 tok/s | **159.4 tok/s** |
| decode after a 28.8k prompt | 97.5 tok/s | **131.9 tok/s** |
| prefill 28.8k tokens | 1,837 tok/s | 1,765 tok/s |
| VRAM (peak) | 11.4 GB | 12.0 GB |

The drafter predicts 3 tokens per step and the model checks them in one batch; tokens are still sampled from the
model's own distribution, so the output quality is the same as Fast.

Quality prefill: the model plus its token table (~47 GB) is larger than 32 GB of RAM, so the first long prompt after a
start reads experts from disk (643 tok/s for a 25.7k prompt); after that it runs at 1,500-1,700 tok/s (5 different
prompts in a row on one server, warm_prefill.py). A freshly started server measured by bench.py shows 493 / 707 tok/s.

### Quality

kld.py, 80 x 512 tokens of llama.cpp documentation, KLD and top-1 agreement vs Unsloth's Q8_0:

| file | size without token table | mean KLD | KLD 99 % | top-1 |
|---|---:|---:|---:|---:|
| Unsloth UD-Q4_K_XL | 23.0 GiB | 0.0812 | 1.179 | 92.72 % |
| Unsloth UD-Q4_K_XL + Q8 token table (fair control) | 23.0 GiB | 0.0691 | 1.010 | 93.34 % |
| **Quality** (ours) | 23.4 GiB | **0.0647** | **0.951** | 93.28 % |
| Unsloth UD-IQ1_M | 10.1 GiB | 0.4173 | 4.124 | 82.49 % |
| **Fast** (UD-IQ1_M + Q8 token table) | 10.1 GiB | **0.4134** | 4.088 | 82.56 % |
| bartowski IQ2_XS | 11.6 GiB | 0.6569 | 6.847 | 79.14 % |
| KarLexAI KLX-IQ1_S | 12.6 GiB | 0.5081 | 5.924 | 82.00 % |
| IsValorum APEX NanoPlus V3 | 11.4 GiB | 0.5775 | 6.351 | 80.74 % |

Against a full-precision PyTorch run of the Q8 weights (24 chunks, no llama.cpp rounding at all) the order holds:
Quality 0.0754, UD-Q4_K_XL + Q8 table 0.0782, and llama.cpp's own Q8_0 0.0533. That last number is the floor: Qwen4's
top-8 expert routing and its sparse-attention indexer flip discrete choices under any tiny perturbation (1e-4 noise
on the embeddings alone gives KLD 0.021), so no 4-bit file gets close to 0.

### Several chats at once

`-Parallel N` serves N chats from one shared KV cache (`-np N -kvu`). bench_par.py, end-to-end HTTP, 256 tokens per chat,
all started together:

| chats | Fast: each / total | Quality: each / total |
|---:|---:|---:|
| 1 | 117.9 / 112.6 | 46.1 / 43.8 |
| 2 | 99.2 / 188.0 | 30.0 / 56.3 |
| 4 | 71.6 / 267.2 | 20.7 / 75.9 |
| 8 | 47.6 / **354.0** | 12.5 / **89.8** |

## How the speedup was made

Qwen4-35B-A3B has 256 experts per layer (top-8 + a shared expert) and a 21.8 GB per-layer token table ("engram") that
llama.cpp reads row by row. At 4 bits the experts alone are ~20 GB, so a 12 GB card can hold either a 4-bit model with
the experts in RAM, or a ~10 GB model fully on the GPU. Hence two modes.

1. **Token table on the CPU, at Q8.** `-ot per_layer_token_embd=CPU` keeps the 21.8 GB table in RAM; each token reads only
   its own rows, so it costs no VRAM and no speed. Unsloth's UD quants store it at 4 bits; using the Q8_0 table instead
   was the largest single quality gain at Q4 (KLD 0.0826 to 0.0679 on our GPTQ file) and also helps UD-IQ1_M (0.4173 to 0.4134).
2. **GPTQ experts for Quality.** Expert weights are quantized one 256-column block at a time, and each block's rounding
   error is compensated in the columns not yet quantized, using the real input covariance of every expert recorded by
   `llama-imatrix` (`IMAT_DUMP_DIR`, this branch). Same types as UD-Q4_K_XL (Q4_K / Q5_K / Q6_K): per-expert output
   error ~20 % lower than Unsloth's. All non-expert tensors (attention, GDN, the hyper-connection mixers, router,
   shared expert, embeddings, output) are Q8_0: +0.35 GiB, KLD 0.0679 to 0.0647.
3. **Expert cache for Quality.** `--cpu-moe --moe-cache-mib 4608` keeps all experts in RAM and the most used ones in a
   4.5 GB GPU cache (llama.cpp's MoE cache). Decode 29 to ~50 tok/s against the stock auto-fit split.
4. **Big prompt batches.** `-ub 4096 -b 4096`: every expert that a prompt batch touches is uploaded once per batch, so
   bigger batches move fewer bytes over PCIe per token. Prefill at 28.8k: 394 tok/s (`-ub 512`) to 1,120 (`-ub 4096`,
   fresh server) and 1,700 warm.
5. **CPU computes cache misses, but only for small batches** (`src/llama-moe-cache.cpp`, this branch).
   `--moe-cache-cpu-share 0.85` lets the CPU run 85 % of the experts that miss the GPU cache instead of uploading them,
   which wins for decode and a few chats but lost for prompt batches. The share now applies only to batches of up to
   64 tokens (`LLAMA_MOE_CACHE_CPU_MAX_TOKENS`). 8 chats: 67.5 to 89.8 tok/s total, prefill unchanged.
6. **Fast = UD-IQ1_M, fully on the GPU.** 10.1 GiB of weights + 36k q8_0 KV + compute buffer fit in 11.1 GB. We built
   our own 10 GB quants too (GPTQ experts at the same types: KLD 0.420; plain llama-quantize with Unsloth's importance
   matrix: 0.710; block-wise distillation of the trunk: 0.63). Unsloth's non-expert tensors are adapted to its own
   1-2 bit experts (their bytes differ from every other quant), and swapping in an exact Q8 trunk makes UD-IQ1_M worse
   (0.417 to 0.645). We could not beat that at this size, so Fast uses UD-IQ1_M unchanged, plus the Q8 table.
7. **Server settings.** q8_0 KV cache (`-ctk q8_0 -ctv q8_0`), `-fa on`, `--fit off -ngl 99`, `--cache-ram 0` (no RAM
   prompt cache), `--ctx-checkpoints 2` (the GDN layers keep a recurrent state that the server snapshots per chat; the
   default of 32 grows RAM), `-kvu` (one KV pool for all chats), `-t 2` for Fast (GPU-bound), `-t 6` for Quality.
8. **DFlash2 speculative decoding** (`-Mode FastDraft`). The drafter
   ([RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), 5 layers) reads hidden
   states from 5 layers of the main model. In Qwen4 those must be taken at the attention input after the
   hyper-connection mix, not from the residual stream: the engine now does that when the drafter GGUF says
   `dflash.target.feature_source=attn_mix`. Drafting 3 tokens per step was fastest at temperature 1.0 (2: 152, 3: 155-163,
   5: 149, 7: 130 tok/s). Q5_K_M instead of Q8_0 saves 145 MB, which keeps a 28.8k prompt from spilling into shared
   GPU memory (Q8_0: prefill 980 tok/s); 4 chats instead of 8 for the same reason. Decode +31 % short, +35 % after 28.8k.
9. **Tested and not used.** Qwen4's built-in MTP draft head: 1 chat 110.8 to 115.8 tok/s (67 % accepted) at 8k context,
   but it needs another 0.67 GB of VRAM, which Fast mode does not have at 36k context. The looped-layer adapter: 1.3 % lower perplexity at Q8, none
   at 1-2 bits.
10. **CUDA graph cache that keeps the whole token.** The engine caches CUDA graphs (pre-recorded kernel launches) in a
   small LRU (`GGML_CUDA_GRAPH_MAX`, 4). Quality mode runs each token as ~40 graph pieces, so every token evicted and
   re-recorded all of them. Graphs used within the last second are now never evicted (engine_ab.py, 1 chat):
   Quality 30.8 to 59.9 tok/s, Fast 120.2 to 125.7, Fast + DFlash2 154.8 to 159.9.

## Build (Windows, CUDA 13, VS 2022 Build Tools)

```
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 ^
      -DGGML_NATIVE=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build build-cuda --target llama-server -j 6
```

Set `CMAKE_CUDA_ARCHITECTURES` to your GPU (86 = RTX 30xx, 89 = RTX 40xx, 120 = RTX 50xx).

## Run

Download into the `qwen4-fast` folder (or any folder, then pass `-ModelDir`), keeping the file names:

| file | from | for |
|---|---|---|
| `Qwen4-35B-A3B-Quality-00001-of-00002.gguf` (25.1 GB) | [nahcmon/Qwen4-35B-A3B-fast-GGUF](https://huggingface.co/nahcmon/Qwen4-35B-A3B-fast-GGUF) | Quality |
| `UD-IQ1_M/Qwen4-35B-A3B-UD-IQ1_M-00001-of-00002.gguf` (10.8 GB) | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | Fast |
| `Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf` (21.8 GB, the Q8 token table) | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | all modes |
| `Qwen4-35B-A3B-DFlash2-Q5_K_M.gguf` (0.29 GB) | [nahcmon/Qwen4-35B-A3B-fast-GGUF](https://huggingface.co/nahcmon/Qwen4-35B-A3B-fast-GGUF) | Fast + DFlash2 |
| `mmproj-F16.gguf` (0.9 GB) | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | `-Vision` |

~~~powershell
.\qwen4-fast\run-qwen4.ps1
.\qwen4-fast\stop-qwen4.ps1
~~~

Without `-Mode` the launcher asks (Enter = Fast + DFlash2). On the first start of a mode it hard-links the files to the split names llama.cpp
expects (`Qwen4-35B-A3B-<Mode>-0000N-of-00002.gguf`, no extra disk space). Options: `-Mode FastDraft|Fast|Quality`, `-Ctx`,
`-Parallel` (default 4 FastDraft, 8 Fast, 4 Quality), `-Vision` (Quality only), `-Foreground`, `-Port`, `-LocalOnly`, `-CacheRam`,
`-ModelDir`, `-Engine`. The server listens on the whole LAN without a password unless you pass `-LocalOnly`; the API
model name is `qwen4-35b-a3b`.

Launcher test (launch_test.py: start `run-qwen4.ps1` as a user would, greeting, a photo in Quality mode, a 6.2k-token
paste, a follow-up; numbers from the server's own timings):

| | paste prefill | decode | follow-up first token | VRAM |
|---|---:|---:|---:|---:|
| Fast | 1,949-2,016 tok/s | 110-116 tok/s | 134-169 ms | 11.6 GB |
| Quality + `-Vision` | 290-700 tok/s (fresh start, experts still on disk) | 44-49 tok/s | - | 10.7 GB |

In Quality mode with `-Vision` the model described the test photo (red circle, blue square, the text "QWEN 42") correctly.

Quality mode needs ~26 GB of free RAM for the file cache and the model on an SSD.

Model: Qwen4-35B-A3B by the Qwen team. Source quants and the Q8_0 token table: Unsloth.
