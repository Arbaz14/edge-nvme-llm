# System Architecture

This document explains the end-to-end engineering design of **Edge-NVMe-LLM** across its three physical memory tiers (GPU VRAM, System RAM, and NVMe SSD) and six completed implementation stages.

---

## 1. The Three Physical Walls

Every design decision is anchored to `HARDWARE_TRUTH.json` on our constrained test machine (NVIDIA GeForce RTX 5050 `sm_120`, 7.96 GB VRAM, 7.61 GB System RAM, consumer NVMe SSD on `D:\`):

1. **Wall 1 — GPU VRAM Bandwidth Ceiling:** `tok/s = BW_vram / (VRAM_resident + offload_per_token)`. On RTX 5050 (`~320 GB/s` peak GDDR6, `~227–240 GB/s` sustained effective), a 2 GB `Q4_K_M` 3B model hits **`131.56 tok/s`** raw (`tg128`).
2. **Wall 2 — NVMe Random Latency & Streaming Floor:** Serial `QD1` uncached reads stall on NAND flash sensing (`66.8 µs` @ 4 KB, `186.0 µs` @ 64 KB on `D:\`). Streaming tens of gigabytes per token (dense 70B) collapses throughput below `0.2 tok/s`.
3. **Wall 3 — Honest Parameter Accounting:** Compression cannot losslessly bypass Shannon entropy, and OS page-cache cheating (`mmap`) hides swap wear. All NVMe benchmarks bypass the Windows OS page cache explicitly using **`FILE_FLAG_NO_BUFFERING`**.

---

## 2. Two Complementary Tracks

### Track A — Differentiable External Memory (Stages 3–4)
- **Model (`experiments/gate3_proof.py`):** 2-layer causal Transformer (`d_model=128`, 4 heads) augmented with a zero-initialized `nn.Embedding(262144, 128)` external memory table and learnable `memory_gate = 1.0`.
- **Indexing:** 3-token rolling context hash `(x * 73856093 + x_prev1 * 19349663 + x_prev2 * 83492791) % mem_slots`, giving unique slots per `(project, catalyst)` phrase without leaking target tokens.
- **Offload (`src/runtime.py` + `src/nvme_memory.py`):** Exports trained weights to a sector-padded FP16 binary (`64.0 MB`) on `D:\`, reading cold vectors via Win32 `CreateFileW(..., FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS)` and `VirtualAlloc` 4 KB-aligned buffers into a bounded L1 LRU cache with `ThreadPoolExecutor` async prefetch.

### Track B — Practical Local RAG + High-Speed GGUF Inference (Stages 5–6)
- **Ingestion & Deduplication (`src/ingest.py`):**
  1. Extracts `.pdf` via `pypdf` and text/markdown directly, normalizing whitespace and page markers (`[pN]`).
  2. Chunks with `550`-char windows and `100`-char overlap, snapping to paragraph/sentence/word boundaries.
  3. Drops exact duplicates and near-duplicates (`Jaccard >= 0.80` on keyword sets).
  4. Embeds with **`BAAI/bge-small-en-v1.5`** (384-dim CLS-pooled, L2-normalized) and writes FP16 vectors (`768 B`/row) to `real_docs_vectors.bin`.
- **Zero-Dependency Rust Storage Engine (`src/nvme_engine_rs/`):**
  - Pure Rust `std` + direct `kernel32` FFI (`CreateFileW`, `SetFilePointerEx`, `ReadFile`, `VirtualAlloc`, `VirtualFree`, `CloseHandle`).
  - Manual IEEE 754 `f16 -> f32` bit decoding (no external crates, `1.25 MB` release binary).
  - Bounded L1 LRU cache (`HashMap` + `VecDeque`) + `bench` and `topk` JSON CLI commands.
  - Compiles in `1.56 s` with `stable-x86_64-pc-windows-gnu` (zero multi-GB MSVC dependency on `C:\`).
- **Hybrid Ranking Fusion (`src/fast_chat.py`):**
  - Query embedded on **CPU** via `bge-small-en-v1.5` (**0 MB VRAM** taken from the LLM).
  - Calls `nvme_engine.exe topk` over unbuffered NVMe vectors.
  - Fuses vector rank (`0.75`) + source-aware BM25 rank (`0.25`) using **Reciprocal Rank Fusion** (`k=20`).
  - Applies a gentle concise-note boost (`1.0 + 0.15 / (1.0 + n / 25.0)`) and per-source diversity cap (`max_per_source=2`) so massive noisy PDFs cannot starve short summary notes.
- **Inference Backend (`llama-server.exe` CUDA 13.5):**
  - Spawned as a managed subprocess with explicit memory-safe flags:
    `-m models/qwen2.5-3b-instruct-q4_k_m.gguf -ngl 99 -c 4096 -np 1 --port 8080 --no-webui`.
  - Polls `/health == 200`, streams SSE tokens from `/v1/chat/completions`, prints per-turn telemetry (`NVMe ms`, `reads`, `Sources`, `tok/s`), and cleanly terminates on `quit` or `Ctrl+C`.

---

## 3. Sparse MoE Offload Evaluation (Stage 7)

Tested `Qwen3-30B-A3B-UD-IQ2_XXS.gguf` (`9.65 GiB`, 48 layers, 128 experts top-8, `8,926.5 MiB` experts) using `BigMoeOnEdge v0.59.0` CUDA (`--auto -n 128`).

```mermaid
flowchart TB
    GPU["RTX 5050 VRAM (7.0 GB usable)<br/>783 MiB dense/attn + 102 MiB KV (q8_0)<br/>4,832 MiB Hot Expert Cache (99.76% hit rate!)"]
    RAM["System RAM (7.61 GB total)<br/>0.87 GB free -> cache OFF<br/>3.52 GB free -> 1,249 MiB buffer detected"]
    SSD["D:\\ NVMe SSD (678-888 MiB/s uncached)<br/>8,926 MiB full expert pool<br/>BUG/BOTTLENECK: moe-stream still read 558.47 MiB/tok"]
    SSD -->|"0.823 s/tok (86% of decode time)"| GPU
    RAM -.->|"prefill 3.7x faster, misses -11x"| GPU
```

The critical empirical finding of Stage 7: reclaiming RAM reduced GPU expert cache misses **11×** (`1,299 → 118`) and accelerated prefill **3.7×** (`1.1 → 4.1 tok/s`), yet `bmoe-cli`'s `moe-stream` loop continued to pull **`71,484.0 MiB` (`558.47 MiB/token`)** from NVMe unconditionally (`mode: expert streaming, cache off`), pinning decode at **`1.045 tok/s`** despite **`0.134 s/token`** (`~7.5 tok/s`) GPU compute.
