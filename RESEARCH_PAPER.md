# Breaking the Consumer Memory Wall: Empirical Evaluation of Unbuffered NVMe-Backed Conditional Memory, Hybrid Retrieval, and Sparse MoE Streaming on 8 GB Hardware

**Arbaz Khan**  
*Independent Systems & ML Research · Empirical Technical Report · December 2026*  
*Code & Verified Checkpoints:* https://github.com/Arbaz14/edge-nvme-llm  
*Research & Engineering Assistance:* Gemini Neon (AI assistant; disclosed per academic authorship policy)

---

## Abstract

Running capable large language models (LLMs) on entry-level consumer PCs with **8 GB GPU VRAM and 7.61 GB system RAM** is constrained primarily by memory capacity and storage bandwidth rather than raw GPU compute. We present a seven-stage empirical systems study—from first-principles roofline filtering to a deployed Rust + CUDA runtime—evaluating three strategies on a real **NVIDIA GeForce RTX 5050 (`sm_120`, 7.96 GB VRAM, 7.0 GB enforced cap)** paired with **7.61 GB RAM (5.0 GB cap)** and a consumer NVMe SSD (`D:\`, strictly bypassing the OS page cache via Windows `FILE_FLAG_NO_BUFFERING`).

First, in a controlled Gate 3 proof-of-concept (`500` unique entity-fact pairs), augmenting a 2-layer causal Transformer with a zero-initialized 3-token context-hash external memory table lifts factual recall from **`0.0%` to `85.0%`** and reduces cross-entropy loss from **`1.5500` (PPL `4.71`) to `1.1358` (PPL `3.11`)** at `1.83 GB` peak VRAM. Second, offloading that FP16 memory table to unbuffered NVMe behind a bounded L1 LRU cache preserves **`76.5%` recall** at **`0.014 GB` peak VRAM** and **`1.00 GB` process RAM**. Third, pairing a **zero-dependency Rust NVMe lookup engine** (**`121.11 µs`** avg cold read, **`3.45×` faster** than Python) with `BAAI/bge-small-en-v1.5` hybrid RRF retrieval (**`5/5 = 100%`** on messy real PDFs and markdown notes, up from `2/5 = 40%` with raw LLM embeddings) and `llama-server.exe` CUDA 13.5 (`Qwen2.5-3B-Instruct` `Q4_K_M`) achieves **`113.6 tok/s` end-to-end cited RAG chat** (`131.56 ± 0.38 tok/s` raw `tg128`, **`7.3×` faster** than Python `transformers` + `bitsandbytes`). Finally, testing a real **30B sparse MoE (`Qwen3-30B-A3B-UD-IQ2_XXS.gguf`, `9.65 GiB`)** via `BigMoeOnEdge v0.59.0` confirms that reclaiming RAM expands prefill **`3.7×`** (`1.1 → 4.1 tok/s`) and boosts GPU expert cache hits from **`97.36%` to `99.76%`**, yet exposes a critical streaming bottleneck: `moe-stream` still reads **`558.47 MiB/token` (`71.48 GiB` total)** from disk, pinning decode at **`1.045 tok/s`** even when GPU compute requires only **`0.134 s/token`** (`~7.5 tok/s`).

---

## 1. Introduction

Consumer laptops and budget desktops routinely ship with **8 GB of VRAM and 8 GB of system RAM**, creating a severe memory wall for modern LLMs. While cloud APIs offer frontier intelligence, local execution remains essential for privacy, offline availability, deterministic latency, and zero marginal token cost.

Two common folk claims fail under hardware physics:
1. *"Stream a dense 70B–120B model layer-by-layer from NVMe."* Because dense Transformers activate 100% of weights per token, reading `21–40 GB/token` across a consumer NVMe bus caps decode near `0.1–0.2 tok/s`.
2. *"Compress a 100B model losslessly under 10 GB."* Shannon entropy and empirical 2-bit/1-bit quantization cliffs prohibit lossless sub-bit shrinkage of dense knowledge.

This paper investigates what **actually works** on real 8 GB/8 GB consumer hardware through **anti-mocking empirical testing**: every NVMe measurement uses unbuffered `FILE_FLAG_NO_BUFFERING` reads (never OS page-cache illusions), every model runs on real CUDA silicon, and both successes and failure modes are reported verbatim.

### Contributions
1. **End-to-end empirical progression across 7 stages** on one locked RTX 5050 / 7.61 GB RAM testbed, with reproducible checksums (`SHA256SUMS.txt`).
2. **A zero-dependency Rust NVMe vector engine (`nvme_engine.exe`)** implementing direct Win32 `FILE_FLAG_NO_BUFFERING` sector-aligned I/O, IEEE-754 `f16 -> f32` decoding, and L1 LRU caching (`3.45×` faster than Python).
3. **Real-file retrieval ablation** showing why raw mean-pooled LLM embeddings fail on messy PDFs (`2/5`) and how `BAAI/bge-small-en-v1.5` + deduplication + source-aware BM25 + RRF + diversity reaches `5/5 (100%)`.
4. **Controlled 30B MoE streaming audit** proving that freeing system RAM eliminates `91%` of GPU expert cache misses (`1,299 → 118`), while isolating an unconditional `558.47 MiB/token` flash-read bottleneck in `BigMoeOnEdge v0.59.0` on Windows.

---

## 2. Hardware Envelope and Three-Wall Physics Model

All experiments were executed on a single Windows 11 PC with enforced budgets recorded in `HARDWARE_TRUTH.json`:

| Resource | Measured Hardware | Enforced Lab Cap |
|---|---|---|
| GPU | NVIDIA GeForce RTX 5050 (`sm_120`, 7.96 GB VRAM, 320 GB/s peak GDDR6) | **7.0 GB VRAM** |
| System RAM | 7.61 GB total (7.16 GB usable; `0.87–2.31 GB` free on Windows 11) | **5.0 GB RAM** |
| NVMe Storage (`D:\`) | Uncached `FILE_FLAG_NO_BUFFERING` (`4 KB QD1`: `66.8 µs`, `64 KB QD1`: `186.0 µs`, `512 KB QD1`: `1.14 GB/s`) | Read-only streaming |
| Software Stack | Python 3.12.6, PyTorch `2.11.0+cu128`, `transformers 5.27.1`, `bitsandbytes 0.51.0`, Rust `1.100.1` (`gnu`), `llama.cpp b13550` (CUDA 13.5), `BigMoeOnEdge v0.59.0` | Strict anti-mocking |

### Three-Wall Filter (Stages 1–2)
Before writing runtime code, seven architectural directions (`sparse_nvmestrm`, `speculative`, `external_memory`, `recurrent`, `subbit`, `transmutation`, and `hybrid_subbit_extmem`) were screened against three hard equations (`experiments/TOURNAMENT_SCOREBOARD.md`, `experiments/KILLED_IDEAS.md`):

- **Wall 1 (VRAM Bandwidth):** $\text{tok/s} = \frac{BW_{\text{vram}}}{\text{VRAM}_{\text{res}} + \text{offload}_{\text{tok}}}$
- **Wall 2 (NVMe Random/Stream Latency):** $\text{tok/s} = \frac{10^6}{\tau_{\text{eff}} + \tau_{\text{xfer}}}$
- **Wall 3 (Honest Parameter Accounting):** Explicit disk/RAM/VRAM byte budgets; no hidden OS page cache.

Full-weight streaming speculative decoding (`78 GB / 8 tokens = 9.75 GB/token → 0.6 tok/s`) and ternary sub-bit schemes whose FP16 outlier caches spiked VRAM past `7.0 GB` (`7.2+ GB`) were rejected. The surviving blueprint (`specs/v1.md`) decouples a **compact VRAM-resident compute core** from **sparse NVMe-backed conditional memory** fronted by a bounded L1 RAM cache.

---

## 3. Methodology

### 3.1 Gate 3: Differentiable External Memory (`experiments/gate3_proof.py`)
Two 2-layer causal Transformers (`d_model=128`, `4` heads, `ffn=512`, vocab `2,542+`) were trained for `600` steps (`batch_size=32`, `lr=3e-3`, `torch.manual_seed(42)`) on `5,000` general corpus sentences mixed with `500` unique `(proj_i, cat_i)` facts (`10×` repeated). The memory-augmented model replaces single-token lookup with a **3-token rolling context hash** indexing a zero-initialized `nn.Embedding(262144, 128)` with learnable `memory_gate = 1.0`. Evaluation slices the exact training-tokenized prefix prior to the target token across 200 facts.

### 3.2 Stage 4: Unbuffered NVMe Offload (`src/nvme_memory.py`, `src/runtime.py`)
After training, the `262,144 × 128` memory table is persisted as a 4 KB-padded FP16 binary (`64.0 MB`) on `D:\`. At inference, vectors live exclusively on disk; cold lookups invoke Win32 `CreateFileW` with `FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS` and `VirtualAlloc` sector-aligned buffers, promoting fetched rows into a bounded L1 LRU cache with asynchronous `ThreadPoolExecutor` prefetching.

### 3.3 Stages 5–6: Hybrid Real-File Retrieval, Rust Engine, and `llama-server`
- **Model & Baseline (`src/llm_chat.py`):** Pre-quantized `unsloth/Qwen2.5-3B-Instruct-bnb-4bit` (`1.914 GiB` `model.safetensors`, NF4, `bfloat16` compute, `sdpa` attention).
- **Document Pipeline (`src/ingest.py`):** Parses messy real PDFs (`pypdf`) and markdown notes into overlapping chunks (`550` chars, `100` overlap), deduplicates near-identical chunks (`Jaccard >= 0.80`), embeds with **`BAAI/bge-small-en-v1.5`** (384-dim CLS, L2-normalized), and writes FP16 vectors to NVMe. Queries fuse BGE cosine rank (`0.75`) and source-aware BM25 (`0.25`) via Reciprocal Rank Fusion (`k=20`), a concise-note boost (`1 + 0.15/(1 + n/25)`), and a per-source cap (`max_per_source=2`).
- **Rust Acceleration (`src/nvme_engine_rs/`):** Zero-crate Rust binary calling `kernel32` directly, decoding IEEE-754 `f16 -> f32` in-process, compiled in `1.56 s` via `stable-x86_64-pc-windows-gnu` (chosen after MSVC Build Tools hit `ERROR_DISK_FULL` on `C:\` with only `5.73 GB` free).
- **Integrated Serving (`src/fast_chat.py`):** Spawns `llama-server.exe` (`-ngl 99 -c 4096 -np 1 --port 8080 --no-webui`), embeds queries on CPU (`0 MB` GPU VRAM), queries `nvme_engine.exe`, and streams SSE replies from `/v1/chat/completions`.

### 3.4 Stage 7: 30B Sparse MoE Streaming (`BigMoeOnEdge v0.59.0`)
Evaluated `Qwen3-30B-A3B-UD-IQ2_XXS.gguf` (`9.65 GiB`, 48 layers, 128 experts top-8, `8,926.5 MiB` experts, `557 MiB/token` routed) using `bmoe-cli.exe --auto -n 128` under two Windows RAM states: default (`0.87 GB` free) and reclaimed (`2.31 GB` free at launch, `3.52 GB` at session-ready).

---

## 4. Empirical Results

### 4.1 Gate 3 & Stage 4: External Memory Recall and Offload
| Experiment | Configuration | Loss (Init → Final) | PPL | Recall (200 facts) | Peak VRAM | Process RAM | NVMe Telemetry |
|---|---|---:|---:|---:|---:|---:|---|
| Gate 3 (`VERIFIED_REPORT.txt`) | Baseline 2-layer Transformer | `8.3923 → 1.5500` | `4.71` | `0.000` (0.0%) | — | — | In-VRAM |
| Gate 3 (`VERIFIED_REPORT.txt`) | **Ours (3-token hash, zero-init)** | **`8.3469 → 1.1358`** | **`3.11`** | **`0.850` (85.0%)** | `1.83 GB` | `1.37 GB` | In-VRAM (`69.58 s`) |
| Stage 4 (`runtime.py`) | **Ours (64 MB FP16 on NVMe)** | — | — | **`0.765` (76.5%)** | **`0.014 GB`** | **`1.00 GB`** | `798` L1 hits / `602` cold reads (`57.0%` hit, `306.4 µs` avg) |

*Debugging note:* Earlier Gate 3 iterations stalled at `0%` recall due to (a) single-token hashing colliding on `"catalyst"`, (b) string `.split()` evaluation token mismatch, and (c) only 10 repeated facts easily memorized by the baseline. Fixing all three lifted recall from `0%` to `85.0%` (SHA256 locked: `5eea7ddd90a1abcee511dddadeb52ab10bf62d38b7afcc1521d800bc43b6f245`).

### 4.2 Stage 5: Real 4-bit LLM Head-to-Head (Paraphrased Private QA)
On 4 paraphrased private questions not matching stored text verbatim (`Qwen2.5-3B-Instruct` NF4, RTX 5050):

| Setup | Accuracy | Avg Speed | Peak VRAM | Process RAM | NVMe Cache |
|---|---:|---:|---:|---:|---|
| Normal (no NVMe memory) | `0 / 4` (0%) | `12.4 tok/s` | `1.93 GB` | `0.84 GB` | — |
| **Ours (NVMe semantic memory)** | **`4 / 4` (100%)** | **`15.5 tok/s`** | `1.98 GB` (`+0.05 GB`) | `0.77 GB` | `75.0%` L1 hit (`24` hits / `8` reads) |

*Cold-start diagnosis:* First-turn generation initially measured `0.6 tok/s` because ~`15 s` of cold CUDA/bitsandbytes kernel startup was included in the decode timer. Warm decode measured `19.28 tok/s` (`30` tokens in `1.56 s`); adding a 3-token warmup inside `load_llm()` lifted measured turn-1 speed to `12.5 tok/s`. Note that the `12.4 → 15.5 tok/s` difference reflects shorter, grounded answers rather than faster matrix math.

### 4.3 Stage 5b: Messy Real-File Retrieval Ablation (PDFs + Markdown)
Corpus: 4 project markdown notes (`40` chunks) + 2 real PDFs (`Prompt Refinement for AI.pdf`: `227` chunks; `AI Automation Strategy.pdf`: `80` chunks). Near-duplicate deduplication reduced `347 → 325` chunks (`22` duplicates dropped, `244.0 KB` FP16 on NVMe, indexed in `1.75 s`).

| Retrieval Method | Top-3 Hit Rate (5 Queries) |
|---|---:|
| Raw mean-pooled LLM embeddings | `2 / 5` (40%) |
| Source-aware BM25 (after filename fix) | `3 / 5` (60%) |
| Hybrid RRF (raw LLM emb + BM25 + diversity) | `3 / 5` (60%) |
| **`BAAI/bge-small-en-v1.5` vector + dedup + concise boost** | **`5 / 5` (100%)** |
| **Hybrid RRF (`0.75` BGE-small + `0.25` BM25 + diversity)** | **`5 / 5` (100%)** |

### 4.4 Stage 6: Rust NVMe Engine & `llama-server.exe` CUDA Speedup
| Benchmark | Python Stack | Rust + `llama.cpp b13550` CUDA 13.5 | Speedup |
|---|---:|---:|---:|
| Avg cold unbuffered NVMe read (`325 × 384` FP16) | `417.89 µs` | **`121.11 µs`** (`39.97 ms` 2-pass) | **3.45× faster** |
| `llama-bench` raw `pp128` (prompt processing) | — | **`3,716.01 ± 510.79 tok/s`** | — |
| `llama-bench` raw `tg128` (token generation) | `15.5 tok/s` | **`131.56 ± 0.38 tok/s`** | **8.49× faster** |
| **End-to-end RAG chat** (`fast_chat.py`, 325 NVMe reads) | `15.5–16.9 tok/s` | **`113.6 tok/s`** (`216.8 ms` lookup incl. spawn) | **~7.0× faster** |

### 4.5 Stage 7: 30B Sparse MoE Streaming (`Qwen3-30B-A3B-UD-IQ2_XXS`, `9.65 GiB`)
Uncached `D:\` NVMe probe (`bmoe-cli --plan`): `429–597 MiB/s` (150 KiB), `724–851 MiB/s` (600 KiB), `871–888 MiB/s` (2,400 KiB).

| Metric | Default RAM (`0.87 GB` free) | Reclaimed RAM (`2.31 GB` free) | Change |
|---|---:|---:|---|
| Free RAM at session-ready | `14.2 MiB` | **`3,607.8 MiB` (`3.52 GB`)** | `254×` |
| Prefill (`22` tokens) | `19.732 s` (`1.1 tok/s`) | **`5.307 s` (`4.1 tok/s`)** | **3.7× faster** |
| GPU expert cache (`CUDA0`) | `4,832.09 MiB` (`54%` experts) | `4,832.09 MiB` (`3,103/3,538` pre-filled) | Pre-warmed |
| Decode cache hit rate (`ubatch <= 8`) | `97.36%` (`1,299` misses) | **`99.76%` (`118` misses)** | **11× fewer misses** |
| Host copy wait (`copy callbacks`) | `1,684.5 ms` | **`305.0 ms`** | **5.5× faster** |
| Bytes uploaded (`ubatch <= 8`) | `1,924.96 MiB` | **`169.86 MiB`** | **11.3× less** |
| Actual `moe-stream` flash reads | `71,484.0 MiB` (`558.47 MiB/tok`) | **`71,484.0 MiB` (`558.47 MiB/tok`)** | **Unchanged (`cache off`)** |
| Decode compute / flash I/O | `0.151 s` / `0.792 s` per tok | **`0.134 s` / `0.823 s` per tok** | I/O = **86%** |
| **Measured decode speed** | **`1.060 tok/s`** | **`1.045 tok/s`** | Stuck at `~1 tok/s` |

---

## 5. Discussion, Limitations, and Failure Modes

1. **Exact-hash vs. semantic retrieval:** Gate 3's `85.0%` recall proves differentiable sparse memory learning through backprop under exact 3-token wording, not paraphrase generalization. Stage 5b closes that gap via dedicated `bge-small` embeddings + BM25 RRF.
2. **Quality sensitivity of 2-bit MoE (`IQ2_XXS`):** While the first 30B run produced coherent technical prose, the second raw-prompt run (without a chat template) collapsed to repeating commas (`,`). Production coding requires proper chat templating and dynamic mixed precision (`Q4_K_M` / `UD-Q2_K_XL`+) rather than aggressive raw 2-bit completions.
3. **Why 30B MoE stalled despite `99.76%` VRAM hits:** On Windows 11, `bmoe-cli v0.59.0` printed `mode: expert streaming, cache off` and continued issuing `558.47 MiB/token` of flash reads at `678–705 MiB/s`—leaving GPU compute (`0.134 s/tok`, `~7.5 tok/s` ceiling) starved `86%` of the time. Fixing this redundant read path (or switching to Linux `io_uring` deep-queue streaming) is the immediate `~5–7×` opportunity for 30B MoE on 8 GB hardware.
4. **System-level reality for 80B–125B+ models:** Our measurements show that on `7.61 GB` Windows RAM + `~0.7–0.9 GB/s` real uncached NVMe throughput, **stock Windows streaming falls roughly 10× short** of optimistic roofline projections (`~12 tok/s`). Achieving fast 80B–125B coding locally requires combining (a) **RAM upgrade (`32–64 GB`)** or minimal headless Linux (`io_uring`), (b) **REAP-style expert pruning** (permanently removing unused experts), and (c) **contiguous co-activation bundling** + lossless tile decompression.
5. **Linear scan ceiling in `nvme_engine.exe`:** At `325` chunks, scanning every FP16 vector row takes `~40 ms` pure I/O (`216.8 ms` incl. process spawn). Scaling to millions of chunks requires an approximate index (IVF/HNSW) or persistent daemon mode.

---

## 6. Conclusion

On a strictly capped **RTX 5050 (`7.0 GB` VRAM) + `7.61 GB` RAM Windows PC**, decoupling **reasoning** from **storage** works decisively today: combining a fast small quantized model (`Qwen2.5-3B-Instruct` `Q4_K_M`), a **zero-dependency Rust unbuffered NVMe engine (`121 µs` cold reads)**, and **`bge-small` + BM25 RRF retrieval (`5/5 = 100%`)** delivers **`113.6 tok/s` end-to-end grounded RAG chat**. For larger sparse MoEs (`30B+`), real hardware measurements confirm that **system RAM capacity and redundant per-token SSD reads—not RTX 5050 compute—are the dominant bottlenecks**, charting a clear, grounded engineering path toward faster 30B–125B local systems.

---

## 7. Citation & Reproducibility
- Gate 3 SHA256 (`experiments/gate3_proof.py`): `5eea7ddd90a1abcee511dddadeb52ab10bf62d38b7afcc1521d800bc43b6f245`
- Full artifact hashes: `checkpoints/SHA256SUMS.txt`
- Upstream engines & models referenced: `ggml-org/llama.cpp` (`b13550`), `Helldez/BigMoeOnEdge` (`v0.59.0`), `BAAI/bge-small-en-v1.5`, `Qwen/Qwen2.5-3B-Instruct-GGUF`, `unsloth/Qwen2.5-3B-Instruct-bnb-4bit`, `unsloth/Qwen3-30B-A3B-GGUF`.
- *How to cite:* See `CITATION.cff` in the repository root.
- *Acknowledgments:* Engineering execution, automated benchmarking, Rust/Python implementation, and manuscript preparation were assisted by **Gemini Neon** (AI assistant). All experimental runs, hardware measurements, and final publication decisions were performed under the direction of the author.
