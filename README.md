# Edge-NVMe-LLM

**Breaking the consumer memory wall on an 8 GB VRAM / 7.61 GB RAM Windows PC — combining unbuffered NVMe conditional memory, zero-dependency Rust storage I/O, hybrid semantic retrieval, `llama.cpp` CUDA inference, and empirical 30B MoE streaming.**

> **Author:** **Arbaz Khan** *(Research & Engineering Assistance: Gemini Neon)*  
> **Hardware Baseline:** NVIDIA GeForce RTX 5050 (`sm_120`, 7.96 GB VRAM · **7.0 GB cap**), 7.61 GB System RAM (**5.0 GB cap**), Consumer NVMe SSD (`D:\`), Windows 11  
> **Paper:** Read the full empirical systems paper in **[RESEARCH_PAPER.md](RESEARCH_PAPER.md)**.

---

## Highlights (Every Number Measured on Real Hardware)

- **113.6 tok/s end-to-end local RAG chat** (`Qwen2.5-3B-Instruct` Q4_K_M + Rust `nvme_engine.exe` + `llama-server.exe` CUDA 13.5) — **7.3× faster** than our Python `transformers` + `bitsandbytes` baseline (`15.5 tok/s`).
- **131.56 ± 0.38 tok/s raw token generation** (`tg128`) and **3,716.01 ± 510.79 tok/s prompt processing** (`pp128`) on RTX 5050 via `llama-bench`.
- **Zero-dependency Rust NVMe daemon (`serve` mode, `N=10`):** `136.09 ± 35.40 µs` avg cold unbuffered read (`FILE_FLAG_NO_BUFFERING`); persistent daemon cuts client RTT from **`73.72 ± 19.02 ms`** (spawn) to **`37.66 ± 8.37 ms` cold** (`l1=0`) and **`0.18 ± 0.03 ms` warm** (`l1=325`).
- **Expanded `N=30` end-to-end QA & retrieval ablation** (`325` chunks, 6 docs, `Qwen2.5-3B-Instruct` Q4_K_M CUDA 13.5): unboosted **`0.50/0.50` RRF** leads Hit@1 (**`66.7%`**) and MRR@10 (**`0.717`**) vs BM25 (`0.690`, `80.0%` Hit@3), `BGE-small` (`0.639`), boosted `BGE` (`0.571`), and raw LLM embeddings (`0.444`); E2E QA jumps **`9×` (`2/30 = 6.7%` → `18/30 = 60.0%`)** at **`114.54 ± 3.39 tok/s`**.
- **Multi-seed Stage 4 FP16 ablation (`N=3` seeds, `N=5` NVMe runs):** **`0/600` recall flips** (`77.33 ± 2.36%` for both FP32 and FP16, max abs error `<= 0.000492`; saved checkpoint `76.50 ± 0.00%`, `482.27 ± 30.55 µs` avg unbuffered NVMe read).
- **Real 30B MoE execution on 7.61 GB RAM / 8 GB VRAM:** Ran `Qwen3-30B-A3B-UD-IQ2_XXS.gguf` (`9.65 GiB`, 128 experts top-8) coherently via `BigMoeOnEdge v0.59.0` CUDA — and uncovered why decode stalled at **`1.05 tok/s`** despite a **`99.76%` GPU expert cache hit rate** (`558.47 MiB/token` redundant flash I/O in `cache off` streaming mode).

---

## Architecture Overview

```mermaid
flowchart LR
    U["User Query"] --> E["BAAI/bge-small-en-v1.5<br/>(CPU, 0 MB VRAM)"]
    U --> B["Source-Aware BM25<br/>(lexical rank)"]
    E --> R["Rust nvme_engine.exe<br/>(FILE_FLAG_NO_BUFFERING + L1 LRU)"]
    S[("NVMe SSD<br/>FP16 Vectors (.bin)")] <--> R
    R --> F["RRF Fusion + Dedup<br/>+ Concise-Note Boost<br/>+ Source Diversity"]
    B --> F
    F -->|"Top-3 Cited Chunks"| L["llama-server.exe (CUDA 13.5)<br/>Qwen2.5-3B Q4_K_M<br/>(-ngl 99 -c 4096 -np 1)"]
    L -->|"113.6 tok/s SSE Stream"| O["Verified Cited Answer<br/>+ Per-Turn Telemetry"]
```

For full tensor layouts, three-wall physics equations, and storage/cache mechanics, see **[ARCHITECTURE.md](ARCHITECTURE.md)**.

---

## Verified Benchmark Progression (Stages 1–7)

| Stage | System / Test | Key Verified Result | Peak VRAM | RAM / Free RAM |
|---|---|---|---:|---:|
| **Stage 1–2** | Three-Wall Physics Tournament (`7` directions) | Eliminated dense streaming (`0.1–0.6 tok/s`) & unstable ternary outliers (`7.2+ GB`); selected hybrid core + sparse NVMe memory | Cap: `7.0 GB` | Cap: `5.0 GB` |
| **Stage 3 (Gate 3)** | `experiments/gate3_proof.py` (`STATUS: PASS`, 500 unique facts) | Baseline: `0.0%` recall, loss `1.5500` (PPL `4.71`) vs **Ours: `85.0%` recall, loss `1.1358` (PPL `3.11`)** | `1.83 GB` | `1.37 GB` |
| **Stage 4** | `src/runtime.py` (64 MB FP16 table on NVMe, unbuffered) | **`76.5%` recall** (200 facts), `57.0%` L1 hit rate (`798` hits / `602` cold reads, `306.4 µs` avg) | `0.014 GB` | `1.00 GB` |
| **Stage 5** | `src/llm_chat.py` (4-bit `Qwen2.5-3B` NF4, 4 paraphrased private Qs) | Normal: `0/4` (`12.4 tok/s`) vs **Ours: `4/4` (`15.5 tok/s`, `75%` L1 hit rate)** | `1.98 GB` | `0.77 GB` |
| **Stage 5b** | `src/ingest.py` (`325` dedup chunks, 6 docs) | Pilot `N=5`: `5/5` (`bge-small`/RRF) · **Expanded `N=30`: `BM25 0.690` / `RRF 0.648` / `BGE 0.639` / `raw LLM 0.444` MRR@10** | `2.02 GB` | `1.16 GB` |
| **Stage 6 (Rust)** | `src/nvme_engine_rs` (`N=10`, `serve` daemon) | `136.09 ± 35.40 µs` cold read · **`37.66 ± 8.37 ms` cold** / **`0.18 ± 0.03 ms` warm RTT** (vs `73.72 ms` spawn) | — | Tiny (<5 MB) |
| **Stage 6 (E2E)** | `src/fast_chat.py` (`nvme_engine.exe` + `llama-server.exe` CUDA 13.5) | **`113.6 tok/s` E2E** (`131.56 tok/s` `tg128`), `216.8 ms` Rust NVMe scan (`325` reads) | ~`2.4 GB` | `0 MB` emb VRAM |
| **Stage 7 (30B MoE)** | `BigMoeOnEdge v0.59.0` + `Qwen3-30B-A3B-UD-IQ2_XXS` (`9.65 GiB`) | **`1.060 tok/s`** (`0.87 GB` free RAM, `97.36%` hit) vs **`1.045 tok/s`** (`2.31 GB` free RAM, **`99.76%` hit**, prefill **3.7× faster**: `1.1 → 4.1 tok/s`) | `~6.1 GB` (`4.83 GB` cache) | `14.2 MiB` → `3.52 GB` free |

> **Honest Limitations:** Read-only unbuffered NVMe streaming is safe for SSD endurance, and our 3B–8B + NVMe stack runs fast *today*. However, stock Windows 30B MoE streaming remained stalled at `~1.05 tok/s` because `bmoe-cli`'s `moe-stream` path read `558.47 MiB/token` from disk even when `99.76%` of active experts were already cached in VRAM.

---

## Repository Structure

```text
edge-nvme-llm/
├── RESEARCH_PAPER.md             # Full empirical technical report (Arbaz Khan)
├── CITATION.cff                  # Machine-readable citation metadata (GitHub / Zenodo / Scholar)
├── paper/Edge-NVMe-LLM-Paper.pdf # Print-ready PDF preprint for Zenodo / arXiv / OSF
├── ARCHITECTURE.md               # Deep-dive system & storage architecture
├── REPRODUCE.md                  # Step-by-step Windows + RTX 5050 reproduction guide
├── HARDWARE_TRUTH.json           # Measured machine specs & enforced caps
├── specs/v1.md                   # Original unified architecture specification
├── src/
│   ├── nvme_engine_rs/           # Zero-dependency Rust unbuffered NVMe lookup engine
│   ├── nvme_memory.py            # Python FILE_FLAG_NO_BUFFERING + L1 LRU reference
│   ├── runtime.py                # Stage 4 recurrent core + disk-backed FP16 runtime
│   ├── llm_chat.py               # Stage 5 4-bit Qwen2.5-3B + semantic NVMe chat
│   ├── ingest.py                 # Real-file PDF/MD chunker + dedup + BGE-small + BM25
│   ├── fast_chat.py              # Stage 6 unified Rust + llama-server CUDA chat
│   ├── fast_chat.bat             # One-click Windows launcher
│   └── run_bmoe_30b.bat          # Stage 7 BigMoeOnEdge 30B MoE test launcher
├── experiments/
│   ├── gate3_proof.py            # Gate 3 differentiable memory proof (SHA256 locked)
│   ├── VERIFIED_REPORT.txt       # Official Gate 3 PASS report
│   ├── TOURNAMENT_SCOREBOARD.md  # Stage 1–2 three-wall scoreboard
│   ├── KILLED_IDEAS.md           # Exact failure equations for killed directions
│   ├── RED_TEAM_LOG.md           # Adversarial critique notes
│   ├── RESEARCH_DIGEST.md        # Scout literature notes
│   ├── STAGE2_COMPLETE_SUMMARY.md
│   └── MASTER_STATE.md
├── checkpoints/                  # Locked stage-by-stage checkpoint reports + SHA256SUMS
└── data/seed_facts.txt           # Synthetic 8-fact smoke-test dataset
```

---

## Quick Start (Windows + NVIDIA GPU)

See **[REPRODUCE.md](REPRODUCE.md)** for full setup details. Short version:

```powershell
# 1. Build the zero-dependency Rust NVMe engine (GNU toolchain — no 8 GB MSVC bloat!)
cd src\nvme_engine_rs
cargo +stable-x86_64-pc-windows-gnu build --release

# 2. Index your own markdown/PDF files onto NVMe using BGE-small + dedup
python src\ingest.py --skip-llm --files notes.md paper.pdf

# 3. Run the fast Rust + llama-server CUDA chat (requires llama-server.exe + GGUF model)
python src\fast_chat.py --ask "What was the Gate 3 recall and loss for our model vs baseline?"
```

---

## License

MIT License — © 2026 **Arbaz Khan**. Model weights, `llama.cpp`, `BigMoeOnEdge`, and `BAAI/bge-small-en-v1.5` remain under their respective upstream licenses and are not redistributed in this repository.
