# Breaking the Consumer Memory Wall: Empirical Evaluation of Unbuffered NVMe-Backed Conditional Memory, Hybrid Retrieval, and Sparse MoE Streaming on 8 GB Hardware

**Arbaz Khan**  
*Independent Systems & ML Research · Empirical Technical Report (v1.1) · December 2026*  
*Code & Verified Checkpoints:* https://github.com/Arbaz14/edge-nvme-llm  
*Research & Engineering Assistance:* Gemini Neon (AI assistant; disclosed per academic authorship policy)

---

## Abstract

Running capable large language models (LLMs) on entry-level consumer PCs with **8 GB GPU VRAM and 7.61 GB system RAM** is constrained primarily by memory capacity and storage bandwidth rather than raw GPU compute. We present a seven-stage empirical systems study—from first-principles roofline filtering to a deployed Rust + CUDA runtime—evaluating three strategies on a real **NVIDIA GeForce RTX 5050 (`sm_120`, 7.96 GB VRAM, 7.0 GB enforced cap)** paired with **7.61 GB RAM (5.0 GB cap)** and a consumer NVMe SSD (`D:\`, strictly bypassing the OS page cache via Windows `FILE_FLAG_NO_BUFFERING`).

First, in a controlled Gate 3 proof-of-concept (`500` unique entity-fact pairs), augmenting a 2-layer causal Transformer with a zero-initialized 3-token context-hash external memory table lifts factual recall from **`0.0%` to `85.0%`** and reduces cross-entropy loss from **`1.5500` (PPL `4.71`) to `1.1358` (PPL `3.11`)** at `1.83 GB` peak VRAM. Second, offloading the trained table to unbuffered FP16 NVMe storage behind a bounded L1 LRU cache yields **`76.5%` recall** at **`0.014 GB` peak VRAM** and **`1.00 GB` process RAM**; controlled ablations prove that **FP16 quantization and NVMe offload cause `0.0` points of recall loss** (`0/200` flips, max abs error `<= 0.00084`), isolating the `8.5`-point gap to training-run sampling variance. Third, pairing a **zero-dependency Rust NVMe engine** (`136.09 ± 35.40 µs` avg cold read over `N=10` trials; persistent `serve` mode cuts client RTT from **`73.72 ± 19.02 ms`** to **`37.66 ± 8.37 ms` cold** and **`0.18 ± 0.03 ms` warm L1**) with `llama-server.exe` CUDA 13.5 (`Qwen2.5-3B-Instruct` `Q4_K_M`) achieves **`113.6 tok/s` end-to-end cited RAG chat** (`131.56 ± 0.38 tok/s` raw `tg128`). On an expanded **`N=30` real-file retrieval benchmark** (`325` chunks across 4 notes and 2 messy PDFs), raw mean-pooled LLM embeddings collapse to **`0.444` MRR@10** (`56.7%` Hit@3), whereas **`BAAI/bge-small-en-v1.5`** reaches **`0.639` MRR@10** (`73.3%` Hit@3) and **source-aware BM25** leads at **`0.690` MRR@10** (`80.0%` Hit@3)—exposing that an ad-hoc concise-note boost *degraded* dense ranking (`0.639 → 0.571`). Finally, testing a real **30B sparse MoE (`Qwen3-30B-A3B-UD-IQ2_XXS.gguf`, `9.65 GiB`)** via `BigMoeOnEdge v0.59.0` confirms that reclaiming RAM accelerates prefill **`3.7×`** (`1.1 → 4.1 tok/s`) and boosts GPU expert cache hits from **`97.36%` to `99.76%`**, yet exposes a critical streaming bottleneck: `moe-stream` still reads **`558.47 MiB/token` (`71.48 GiB` total)** from disk, pinning decode at **`1.045 tok/s`** even when GPU compute requires only **`0.134 s/token`** (`~7.5 tok/s`).

---

## 1. Introduction

Consumer laptops and budget desktops routinely ship with **8 GB of VRAM and 8 GB of system RAM**, creating a severe memory wall for modern LLMs. While cloud APIs offer frontier intelligence, local execution remains essential for privacy, offline availability, deterministic latency, and zero marginal token cost.

Two common folk claims fail under hardware physics:
1. *"Stream a dense 70B–120B model layer-by-layer from NVMe."* Because dense Transformers activate 100% of weights per token, reading `21–40 GB/token` across a consumer NVMe bus caps decode near `0.1–0.2 tok/s`.
2. *"Compress a 100B model losslessly under 10 GB."* Shannon entropy and empirical 2-bit/1-bit quantization cliffs prohibit lossless sub-bit shrinkage of dense knowledge.

This technical report investigates what **actually works** on real 8 GB/8 GB consumer hardware through **anti-mocking empirical testing**: every NVMe measurement uses unbuffered `FILE_FLAG_NO_BUFFERING` reads (never OS page-cache illusions), every model runs on real CUDA silicon, and both successes and failure modes (including regressions revealed at larger sample sizes) are reported verbatim.

### Contributions
1. **End-to-end empirical progression across 7 stages** on one locked RTX 5050 / 7.61 GB RAM testbed, with reproducible SHA256 checksums (`checkpoints/SHA256SUMS.txt`).
2. **FP16 NVMe offload ablation** proving that 16-bit quantization and sector-aligned disk offloading incur **zero** recall loss (`0/200` flips) in Stage 4, isolating the Gate 3 → Stage 4 gap (`85.0% → 76.5%`) to batch-sampling variance.
3. **A zero-dependency Rust NVMe vector engine (`nvme_engine.exe`)** implementing direct Win32 `FILE_FLAG_NO_BUFFERING` I/O, IEEE-754 `f16 -> f32` decoding, L1 LRU caching, and a persistent **`serve` daemon** benchmarked across `N=10` trials (`37.66 ms` cold / `0.18 ms` warm vs `73.72 ms` subprocess spawn).
4. **Honest `N=30` real-file retrieval ablation** showing why raw LLM embeddings fail (`0.444` MRR@10), exposing why a concise-note heuristic *hurt* `BGE-small` (`0.639 → 0.571`), and quantifying why BM25 (`0.690` MRR@10) outperforms `0.75/0.25` dense-heavy RRF (`0.648`) on identifier-heavy technical notes.
5. **Controlled 30B MoE streaming audit** proving that freeing system RAM eliminates `91%` of GPU expert cache misses (`1,299 → 118`), while isolating an unconditional `558.47 MiB/token` flash-read bottleneck in `BigMoeOnEdge v0.59.0` on Windows.

---

## 2. Related Work

**Flash & Offloaded Dense Inference.** Sheng et al. introduced FlexGen [1], combining linear-programming tensor placement across GPU, CPU RAM, and disk to achieve high *batch throughput* on a single GPU at the expense of interactive token latency. Alizadeh-Vahid et al. demonstrated *LLM in a flash* [2], reducing SSD I/O via windowing and row-column bundling for sparse FFN activations on Apple Silicon. PowerInfer [3] exploited neuron activation locality on consumer GPUs by keeping hot neurons in VRAM and computing cold neurons on CPU. Our Stage 1–2 screening builds on these bandwidth bounds under a tighter **7.61 GB Windows system RAM** envelope, where host RAM cannot absorb multi-gigabyte cold weights.

**Sparse MoE Offloading & Expert Pruning.** Pre-gated MoE [4] hides expert fetch latency via lookahead routing, while MoE-Infinity [5] caches sparse experts on personal machines using activation-aware policies. On the model-compression side, Lasby et al. showed with REAP [6] that router-weighted pruning outperforms expert merging for generative tasks, shrinking large MoE checkpoints (such as Qwen3 [7]) by up to 50% experts. Our Stage 7 study complements these systems by auditing real unbuffered **Windows** `BigMoeOnEdge` streaming on `Qwen3-30B-A3B` under severe RAM contention—isolating a `cache off` read-amplification bug rather than assuming idealized `io_uring` bandwidth.

**Quantized Local Serving & Hybrid Retrieval.** QLoRA [8] popularized NF4 4-bit quantization for single-GPU accessibility; we contrast Python NF4 inference (`bitsandbytes`) against native CUDA GGUF execution (`llama.cpp`). For non-parametric external memory, RAG [9] decouples factual storage from parametric weights. Rather than relying on mean-pooled causal LLM embeddings, modern hybrid pipelines fuse dense bi-encoders such as BGE (`C-Pack`) [10] with probabilistic lexical BM25 [11] via Reciprocal Rank Fusion (RRF) [12]. Our `N=30` ablation empirically tests this exact tradeoff on noisy developer PDFs and markdown notes.

---

## 3. Hardware Envelope and Three-Wall Physics Model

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

## 4. Methodology

### 4.1 Gate 3 & Stage 4: External Memory and Unbuffered NVMe Offload
In `experiments/gate3_proof.py`, two 2-layer causal Transformers (`d_model=128`, `4` heads, `ffn=512`, vocab `3,540`) were trained for `600` steps (`batch_size=32`, `lr=3e-3`, `torch.manual_seed(42)`) on `5,000` general corpus sentences mixed with `500` unique `(proj_i, cat_i)` facts (`10×` repeated). The memory-augmented model hashes a **3-token rolling context** into a zero-initialized `nn.Embedding(262144, 128)` with learnable `memory_gate = 1.0`. Evaluation slices the exact training-tokenized prefix across 200 facts.

In Stage 4 (`src/nvme_memory.py`, `src/runtime.py`), the `262,144 × 128` memory table is persisted as a 4 KB-padded FP16 binary (`64.0 MB`) on `D:\`. At inference, vectors live exclusively on disk; cold lookups invoke Win32 `CreateFileW` with `FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS` and `VirtualAlloc` sector-aligned buffers behind a bounded L1 LRU cache with asynchronous `ThreadPoolExecutor` prefetching. To isolate any FP16/offload accuracy loss, we ran a 3-way controlled ablation comparing FP32 in-VRAM, FP16-rounded in-VRAM, and unbuffered FP16 NVMe across identical trained checkpoints.

### 4.2 Stages 5–6: Hybrid Retrieval, Rust Daemon, and `llama-server`
- **Model & Baseline (`src/llm_chat.py`):** Pre-quantized `unsloth/Qwen2.5-3B-Instruct-bnb-4bit` (`1.914 GiB` `model.safetensors`, NF4, `bfloat16` compute, `sdpa` attention).
- **Document Pipeline (`src/ingest.py`):** Parses messy real PDFs (`pypdf`) and markdown notes into overlapping chunks (`550` chars, `100` overlap), deduplicates near-identical chunks (`Jaccard >= 0.80`), embeds with **`BAAI/bge-small-en-v1.5`** (384-dim CLS, L2-normalized), and writes FP16 vectors to NVMe. Queries fuse BGE cosine rank (`0.75`) and source-aware BM25 (`0.25`) via RRF (`k=20`), a concise-note boost (`1 + 0.15/(1 + n/25)`), and `max_per_source=2`.
- **Rust Acceleration (`src/nvme_engine_rs/`):** Zero-crate Rust binary calling `kernel32` directly with IEEE-754 `f16 -> f32` decoding, compiled via `stable-x86_64-pc-windows-gnu` (chosen after MSVC Build Tools hit `ERROR_DISK_FULL` on `C:\` with only `5.73 GB` free). Version 1.1 adds a persistent **`serve` mode** (stdin/stdout JSON loop) tested over `N=10` trials under both `l1_cap=0` (cold unbuffered scan) and `l1_cap=325` (warm L1 cache).
- **Integrated Serving (`src/fast_chat.py`):** Spawns `llama-server.exe` (`-ngl 99 -c 4096 -np 1 --port 8080 --no-webui`), embeds queries on CPU (`0 MB` GPU VRAM), queries `nvme_engine.exe`, and streams SSE replies from `/v1/chat/completions`.

### 4.3 Stage 7: 30B Sparse MoE Streaming (`BigMoeOnEdge v0.59.0`)
Evaluated `Qwen3-30B-A3B-UD-IQ2_XXS.gguf` (`9.65 GiB`, 48 layers, 128 experts top-8, `8,926.5 MiB` experts, `557 MiB/token` routed) using `bmoe-cli.exe --auto -n 128` under two Windows RAM states: default (`0.87 GB` free) and reclaimed (`2.31 GB` free at launch, `3.52 GB` at session-ready).

---

## 5. Empirical Results

### 5.1 Gate 3 & Stage 4: External Memory Recall and FP16 Offload Ablation
| Experiment | Configuration | Loss (Init → Final) | PPL | Recall (200 facts) | Peak VRAM | Process RAM | NVMe Telemetry |
|---|---|---:|---:|---:|---:|---:|---|
| Gate 3 (`VERIFIED_REPORT.txt`) | Baseline 2-layer Transformer | `8.3923 → 1.5500` | `4.71` | `0.000` (0.0%) | — | — | In-VRAM |
| Gate 3 (`VERIFIED_REPORT.txt`) | **Ours (3-token hash, zero-init)** | **`8.3469 → 1.1358`** | **`3.11`** | **`0.850` (85.0%)** | `1.83 GB` | `1.37 GB` | In-VRAM (`69.58 s`) |
| Stage 4 (`runtime.py`) | **Ours (64 MB FP16 on NVMe)** | — | — | **`0.765` (76.5%)** | **`0.014 GB`** | **`1.00 GB`** | `798` L1 hits / `602` reads (`57.0%` hit, `306.4 µs` avg) |

**Controlled Ablation of the `85.0% → 76.5%` Gap:** Why did Stage 4 score `8.5` points below Gate 3? Evaluating the exact saved checkpoint and three fresh training runs proves **NVMe offload and FP16 rounding contributed `0.0` points of loss**:

| Checkpoint / Variant | Vocab / Clipping | Max FP16 Abs Err | FP32 In-VRAM | FP16 In-VRAM | FP16 Unbuffered NVMe |
|---|---|---:|---:|---:|---:|
| Saved Stage 4 checkpoint | `3,510` / core-only | — | — | `153/200` (`76.5%`) | **`153/200` (`76.5%`)** |
| Fresh A (`runtime.py` exact, `len-32`) | `3,510` / core-only | `0.000449` | `153/200` (`76.5%`) | `153/200` (`76.5%`) | — |
| Fresh B (`+ joint mem clip`, `len-32`) | `3,510` / joint | `0.000842` | `144/200` (`72.0%`) | `144/200` (`72.0%`) | — |
| Fresh C (Gate 3-aligned, `len-1`) | `3,540` / joint | `0.000468` | `148/200` (`74.0%`) | `148/200` (`74.0%`) | — |

The gap reflects training-run / batch-sampling variance between `gate3_proof.py` (`max_len=512`, `len-1` slice enabling fact-dense tail batches, `vocab=3,540`) and `runtime.py` (`max_len=64`, `len-32`, `vocab=3,510`). Earlier Gate 3 iterations stalled at `0%` recall due to single-token collisions on `"catalyst"`, `.split()` eval mismatches, and only 10 repeated facts (SHA256 locked: `5eea7ddd90a1abcee511dddadeb52ab10bf62d38b7afcc1521d800bc43b6f245`).

### 5.2 Stage 5: Real 4-bit LLM Smoke Check (4 Paraphrased Private QA Queries)
On a 4-question paraphrased private QA smoke check (`Qwen2.5-3B-Instruct` NF4, RTX 5050):

| Setup | Accuracy (`N=4`) | Avg Speed | Peak VRAM | Process RAM | NVMe Cache |
|---|---:|---:|---:|---:|---|
| Normal (no NVMe memory) | `0 / 4` (0%) | `12.4 tok/s` | `1.93 GB` | `0.84 GB` | — |
| **Ours (NVMe semantic memory)** | **`4 / 4` (100%)** | **`15.5 tok/s`** | `1.98 GB` (`+0.05 GB`) | `0.77 GB` | `75.0%` L1 hit (`24` hits / `8` reads) |

*Cold-start note:* Turn-1 initially measured `0.6 tok/s` due to ~`15 s` of cold CUDA/bitsandbytes kernel startup inside the decode timer; a 3-token warmup lifted turn-1 to `12.5 tok/s` (warm decode: `19.28 tok/s`). The `12.4 → 15.5 tok/s` difference reflects shorter grounded replies, not faster matmul.

### 5.3 Stage 5b: Messy Real-File Retrieval Ablation (`N=5` Pilot vs. `N=30` Expanded)
Corpus: 4 project markdown notes (`40` chunks) + 2 messy real PDFs (`205` and `80` chunks after dedup). Near-duplicate deduplication reduced `347 → 325` chunks (`22` dropped, `244.0 KB` FP16 on NVMe, indexed in `1.75 s`).

In our initial `N=5` pilot, both `BGE-small` and Hybrid RRF scored **`5/5 (100%)`** vs `2/5 (40%)` for raw LLM embeddings and `3/5 (60%)` for BM25. Expanding to **`N=30` paraphrased queries** across all 6 documents (`Hit@1`, `Hit@3`, `MRR@10`) exposed two findings the `N=5` pilot hid:

| Retrieval Method (`N=30`, `325` Chunks, 6 Docs) | Hit@1 | Hit@3 | MRR@10 |
|---|---:|---:|---:|
| Raw mean-pooled LLM embeddings (`Qwen2.5-3B` input emb) | `9/30` (`30.0%`) | `17/30` (`56.7%`) | `0.444` |
| **`BAAI/bge-small-en-v1.5` pure cosine (no boost)** | `16/30` (`53.3%`) | `22/30` (`73.3%`) | `0.639` |
| `BAAI/bge-small-en-v1.5` + concise-note boost | `13/30` (`43.3%`) | `21/30` (`70.0%`) | `0.571` |
| Hybrid RRF (`0.75` BGE + `0.25` BM25 + boost + diversity) | `16/30` (`53.3%`) | `22/30` (`73.3%`) | `0.648` |
| **Source-aware BM25 (lexical)** | **`17/30` (`56.7%`)** | **`24/30` (`80.0%`)** | **`0.690`** |

Raw mean-pooled LLM embeddings underperform every dedicated retriever by `0.195–0.246` MRR@10. Critically, the hand-tuned concise-note boost **reduced** `BGE-small` `Hit@1` by `10.0` points (`53.3% → 43.3%`) by demoting valid answers inside the 205-chunk PDF, and source-aware BM25 outperformed `0.75/0.25` dense-heavy RRF because technical queries frequently contain exact identifiers (`16,668`, `75.6 us`, `.pages.yml`, `390px`).

### 5.4 Stage 6: Rust NVMe Daemon (`N=10` Variance) & `llama-server.exe` Speedup
| `nvme_engine.exe` Mode (`325 × 384` FP16, `N=10`) | Mean ± Std | Min–Max | Notes |
|---|---:|---:|---|
| `bench` avg cold unbuffered read (`FILE_FLAG_NO_BUFFERING`) | **`136.09 ± 35.40 µs`** | `109.69–234.72 µs` | `3.07×` faster than Python (`417.89 µs`) |
| `bench` 2-pass elapsed (`325` cold + `325` L1) | `44.95 ± 11.52 ms` | `36.31–77.05 ms` | Full scan + cache verify |
| `topk` (fresh subprocess spawn + cold scan) | `73.72 ± 19.02 ms` | `59.86–122.09 ms` | Paid on every query in spawn mode |
| **`serve` cold (`l1=0`, persistent, zero spawn)** | **`35.58 ± 3.99 ms`** inner / **`37.66 ± 8.37 ms`** RTT | `33.02–45.64 ms` | **`1.96×` faster** than `topk` (no L1 cheat) |
| **`serve` warm (`l1=325`, persistent L1 cache)** | **`0.12 ± 0.02 ms`** inner / **`0.18 ± 0.03 ms`** RTT | `0.10–0.15 ms` | **`410×` faster** than `topk` |

| End-to-End LLM Serving Benchmark | Python Stack | Rust + `llama.cpp b13550` CUDA 13.5 | Speedup |
|---|---:|---:|---:|
| `llama-bench` raw `pp128` (prompt processing) | — | **`3,716.01 ± 510.79 tok/s`** | — |
| `llama-bench` raw `tg128` (token generation) | `15.5 tok/s` | **`131.56 ± 0.38 tok/s`** | **8.49× faster** |
| **End-to-end RAG chat** (`fast_chat.py`, spawn `topk`) | `15.5–16.9 tok/s` | **`113.6 tok/s`** (`216.8 ms` incl. Python BM25 + spawn) | **~7.0× faster** |

### 5.5 Stage 7: 30B Sparse MoE Streaming (`Qwen3-30B-A3B-UD-IQ2_XXS`, `9.65 GiB`)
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

## 6. Discussion, Limitations, and Failure Modes

1. **Exact-hash vs. semantic retrieval & small-sample risk:** Gate 3 proves differentiable sparse memory under exact 3-token matching, not paraphrase generalization. More importantly, expanding Stage 5b from `N=5` to `N=30` overturned the `100%` pilot score and revealed that `source_clean_boost` hurt dense recall (`-0.068` MRR@10). Production systems should drop that boost and evaluate **unboosted balanced (`0.50/0.50`) RRF** on a held-out corpus of 100+ queries.
2. **Quality sensitivity of 2-bit MoE (`IQ2_XXS`):** While Run 1 produced coherent technical prose, Run 2's raw prompt (no chat template) collapsed to repeating commas (`,`). Practical coding requires proper chat templating and mixed precision (`Q4_K_M` / `UD-Q2_K_XL`+).
3. **Why 30B MoE stalled despite `99.76%` VRAM hits:** `bmoe-cli v0.59.0` on Windows printed `mode: expert streaming, cache off` and issued `558.47 MiB/token` of flash reads at `678–705 MiB/s`, leaving GPU compute (`0.134 s/tok`, `~7.5 tok/s` ceiling) starved `86%` of the time. Eliminating that redundant read path (or testing Linux `io_uring`) is the immediate `~5–7×` research opportunity.
4. **System-level reality for 80B–125B+ models:** On `7.61 GB` Windows RAM + `~0.7–0.9 GB/s` uncached NVMe throughput, stock streaming falls ~`10×` short of optimistic `~12 tok/s` projections. Fast local 80B–125B coding requires (a) **RAM upgrade (`32–64 GB`)** or minimal headless Linux (`io_uring`), (b) **REAP-style expert pruning** [6], and (c) contiguous co-activation bundling.
5. **Single-machine Windows testbed & linear scan ceiling:** All runs used one Windows 11 PC; Stages 4, 5, and 7 report single-run measurements (multi-run variance is reported for `llama-bench` and Stage 6 Rust modes). Scaling `nvme_engine.exe` beyond tens of thousands of vectors requires IVF/HNSW indexing in addition to persistent `serve` mode.

---

## 7. Conclusion

On a strictly capped **RTX 5050 (`7.0 GB` VRAM) + `7.61 GB` RAM Windows PC**, decoupling **reasoning** from **storage** delivers strong practical performance today: `Qwen2.5-3B-Instruct Q4_K_M` (`llama.cpp` CUDA 13.5) paired with a zero-dependency Rust unbuffered NVMe daemon (`37.66 ms` cold / `0.18 ms` warm client RTT) achieves **`113.6 tok/s` end-to-end cited RAG chat**. Controlled ablations confirm **zero FP16/NVMe recall loss** in Stage 4, while expanding retrieval evaluation to `N=30` exposes an overfitted concise-note boost and highlights lexical BM25's strength (`0.690` MRR@10) on identifier-heavy technical corpora. For 30B+ sparse MoEs, **system RAM capacity and redundant per-token SSD reads—not RTX 5050 compute—remain the dominant bottlenecks.**

---

## 8. References

1. Y. Sheng et al., *FlexGen: High-Throughput Generative Inference of Large Language Models with a Single GPU*, ICML 2023. `arXiv:2303.06865`.
2. K. Alizadeh-Vahid et al., *LLM in a flash: Efficient Large Language Model Inference with Limited Memory*, ACL 2024. `arXiv:2312.11514`.
3. Y. Song, Z. Mi, H. Xie, and H. Chen, *PowerInfer: Fast Large Language Model Serving with a Consumer-grade GPU*, SOSP 2024. `arXiv:2312.12456`.
4. R. Hwang et al., *Pre-gated MoE: An Algorithm-System Co-Design for Fast and Scalable Mixture-of-Expert Inference*, 2023. `arXiv:2308.12066`.
5. L. Xue et al., *MoE-Infinity: Efficient MoE Inference on Personal Machines with Sparsity-Aware Expert Cache*, 2024. `arXiv:2401.14361`.
6. M. Lasby et al., *REAP the Experts: Why Pruning Prevails for One-Shot MoE Compression*, 2025. `arXiv:2510.13999`.
7. Qwen Team, *Qwen3 Technical Report*, 2025. `arXiv:2505.09388`.
8. T. Dettmers et al., *QLoRA: Efficient Finetuning of Quantized LLMs*, NeurIPS 2023. `arXiv:2305.14314`.
9. P. Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*, NeurIPS 2020. `arXiv:2005.11401`.
10. S. Xiao et al., *C-Pack: Packed Resources For General Chinese Embeddings* (BGE family), SIGIR 2024. `arXiv:2309.07597`.
11. S. Robertson and H. Zaragoza, *The Probabilistic Relevance Framework: BM25 and Beyond*, Foundations and Trends in Information Retrieval, 3(4):333–389, 2009. `DOI:10.1561/1500000019`.
12. G. V. Cormack, C. L. A. Clarke, and S. Büttcher, *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods*, SIGIR '09, pp. 758–759, 2009.

---

## Reproducibility & Acknowledgments
- Gate 3 SHA256 (`experiments/gate3_proof.py`): `5eea7ddd90a1abcee511dddadeb52ab10bf62d38b7afcc1521d800bc43b6f245`
- Full artifact hashes: `checkpoints/SHA256SUMS.txt` · Citation file: `CITATION.cff`
- Upstream engines & models: `ggml-org/llama.cpp` (`b13550`), `Helldez/BigMoeOnEdge` (`v0.59.0`), `BAAI/bge-small-en-v1.5`, `Qwen/Qwen2.5-3B-Instruct-GGUF`, `unsloth/Qwen2.5-3B-Instruct-bnb-4bit`, `unsloth/Qwen3-30B-A3B-GGUF`.
- *Acknowledgments:* Engineering execution, automated benchmarking, Rust/Python implementation, and manuscript preparation were assisted by **Gemini Neon** (AI assistant). All experimental runs, hardware measurements, and final publication decisions were performed under the direction of the author.
