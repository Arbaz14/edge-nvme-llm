# Stage 7 Checkpoint: Real 30B MoE Streaming (`BigMoeOnEdge v0.59.0` + CUDA)

**Date:** 2026-12-21  
**Hardware:** RTX 5050 (`sm_120`, 7.96 GB VRAM), 7.61 GB System RAM (`~1.39 GB` free at start), `D:\` NVMe (`107 GB` free)  
**Model:** `Qwen3-30B-A3B-UD-IQ2_XXS.gguf` (`9.65 GiB`, 48 layers, 128 experts top-8, `8,926.5 MiB` experts, `557 MiB/token` routed)  
**Engine:** `bmoe-cli.exe v0.59.0` (Windows CUDA 12/13 pack, `ggml-cuda.dll` + `ggml-cpu-icelake.dll`)

## Verified Hardware Probe (`bmoe-cli --plan`)
- **NVMe uncached (`D:\`):**
  - 150 KiB: `429 MiB/s` (1 lane) → `597 MiB/s` (4 lanes)
  - 600 KiB: `724 MiB/s` (1 lane) → `851 MiB/s` (2 lanes)
  - 2400 KiB: `871 MiB/s` (1 lane) → `888 MiB/s` (2 lanes)
  - refault: `31 MiB/s`
- **RTX 5050 (`CUDA0`):** `201 GiB/s` (1-tok), `3,653 GiB/s` (512-tok wide); experts `151.2 GiB/s`, dense `212.0 GiB/s`
- **CPU (`host`):** 12 cores, `11 GiB/s` (1-tok), `142 GiB/s` (512-tok wide); experts `17.9 GiB/s`

## Verified 128-Token Streaming Run (`bmoe-cli --auto -n 128`)
| Metric | Measured Value |
|---|---|
| **Model load time** | `12.140 s` |
| **Prefill** (22 tokens) | `19.732 s` (`1.1 tok/s`), TTFT `31.872 s` |
| **Decode speed** | **`1.060 tok/s` (`0.943 s/token`)** |
| **Decode breakdown** | Compute **`0.151 s/tok`** (`16%`) + Cache mgmt `0.000` + **Flash I/O `0.792 s/tok` (`84%`)** |
| **NVMe bytes read** | `71,484.0 MiB` (`558.47 MiB/token` @ **`705 MiB/s`**) |
| **CUDA0 MoE cache** | `4,832.09 MiB` (`54%` of experts pinned in VRAM) |
| **Decode cache hit rate** (`ubatch <= 8`) | **`97.36%`** (`47,861` hits / `1,299` misses, `1,924.96 MiB` uploaded) |
| **KV cache** (`ctx=2048`, `q8_0`) | `102.00 MiB` |
| **Host RAM cache** | **`OFF`** (system free RAM dropped to **`14.2 MiB`** during run) |
| **CPU occupancy** | `7.2%` (`0.2711 cpu-s/token` over 4 threads) |

## Key Engineering Discovery
1. **30B parameters ran coherently on a 7.6 GB RAM / 8 GB VRAM PC** using `bmoe-cli --auto` with `4.83 GB` VRAM expert cache and zero host RAM cache.
2. **84% of latency is NVMe I/O (`0.792 s/tok`), not GPU compute (`0.151 s/tok`).** The GPU itself could decode ~`6.6 tok/s` if misses were served from RAM instead of `D:\` NVMe.
3. **Why RAM is the #1 ceiling:** Free system RAM fell to `14.2 MiB`, forcing `cache off` and sending every miss straight to disk (`705 MiB/s`).

## Follow-Up Run After Reclaiming RAM (`2.31 GB` free at start, `3.52 GB` at session-ready)
Log: `checkpoints/bmoe_30b_reclaimed_ram.log` (`EXIT=0`)

| Metric | Low RAM (`0.87 GB` free) | Reclaimed RAM (`2.31 GB` free) | Delta |
|---|---:|---:|---|
| **Free RAM at session-ready** | `14.2 MiB` | **`3,607.8 MiB` (`3.52 GB`)** | **254×** |
| **Prefill** (22 tokens) | `19.732 s` (`1.1 tok/s`) | **`5.307 s` (`4.1 tok/s`)** | **3.7× faster** |
| **GPU cache hit rate** (`ubatch <= 8`) | `97.36%` (`1,299` misses) | **`99.76%` (`118` misses)** | **11× fewer misses** |
| **Host copy wait** (`copy callbacks`) | `1,684.5 ms` | **`305.0 ms`** | **5.5× faster** |
| **VRAM bytes uploaded** (`ubatch <= 8`) | `1,924.96 MiB` | **`169.86 MiB`** | **11.3× less** |
| **Actual `moe-stream` NVMe reads** | `71,484.0 MiB` (`558.47 MiB/tok`) | **`71,484.0 MiB` (`558.47 MiB/tok`)** | **Identical (`cache off`)** |
| **Compute time / Decode speed** | `0.151 s/tok` (`1.060 tok/s`) | **`0.134 s/tok` (`1.045 tok/s`)** | Stuck at ~1 tok/s |

**Critical finding:** Even with `3.52 GB` free RAM, `3,103 / 3,538` hot experts pre-filled in VRAM, and a **`99.76%` GPU cache hit rate** (only `169.86 MiB` uploaded across 128 tokens), `bmoe-cli`'s `moe-stream` path still printed `mode: expert streaming, cache off` and read all **`558.47 MiB/token` (`71,484 MiB` total)** from `D:\` NVMe every single token (`0.823 s/tok` flash I/O = **86% of decode time**).

Also note: the second run (raw prompt, no chat template, `IQ2_XXS`) collapsed to repeating commas (`,`) after the prompt, showing 2-bit raw completion sensitivity.

