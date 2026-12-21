# Phase 1–3 Locked Checkpoint (Gate 3: PASS)

**Project:** `D:\ULTIMATE RESERCH`  
**Date Locked:** 2026-12-21  
**Gate 3 SHA256 (`experiments/gate3_proof.py`):** `5eea7ddd90a1abcee511dddadeb52ab10bf62d38b7afcc1521d800bc43b6f245`

## 1. Hardware Ground Truth (`HARDWARE_TRUTH.json`)
- **GPU:** NVIDIA GeForce RTX 5050 (`sm_120`, 7.96 GB total VRAM, **7.0 GB enforced cap**, 320 GB/s peak GDDR6 / 240 GB/s effective)
- **System RAM:** 7.61 GB total / 7.16 GB usable (**5.0 GB enforced cap**)
- **NVMe (D: drive, uncached `FILE_FLAG_NO_BUFFERING`):**
  - 4 KB QD1 latency: `66.8 µs`
  - 64 KB QD1 latency: `186.0 µs`
  - 512 KB QD1 bandwidth: `1.14 GB/s`
- **Software stack:** Python 3.12.6, PyTorch `2.11.0+cu128`

## 2. Stage 1–2 Tournament Summary (`TOURNAMENT_SCOREBOARD.md` & `KILLED_IDEAS.md`)
Seven directions were evaluated against three physical walls:
- **Wall 1 (VRAM BW ceiling):** `tok/s = 240 / (vram_gb + offload_gb_per_token)`
- **Wall 2 (NVMe random latency):** `tok/s = 1e6 / (eff_latency_us + transfer_us)`
- **Wall 3 (Honest parameter accounting):** No claiming 100B parameters shrink losslessly to <10 GB

Key failures logged in `KILLED_IDEAS.md`:
- `sparse_nvmestrm`: 800 KB/token offload caps at `6.9 tok/s` theoretical (`1–3 tok/s` real at QD1).
- `speculative` (full offloaded model): 78 GB / 8 tokens = `9.75 GB/token` → `0.6 tok/s` ceiling on 5.5 GB/s NVMe.
- `transmutation`: still dominated by hundreds of MB per-token activation/KV reads (`4.8 tok/s` max).
- `subbit` (1.58-bit ternary + FP16 outlier cache): outlier spikes pushed VRAM past `7.0 GB` cap (`7.2+ GB`).
- **Surviving architecture (`specs/v1.md`):** VRAM-resident weight-tied recurrent core + externalized sparse NVMe-backed conditional memory with bounded L1 RAM cache.

## 3. Stage 3 Micro-Benchmarks (`MASTER_STATE.md`)
- **Experiment A (GPU core):** `16,668 tok/s` small block, `0.02 GB` VRAM
- **Experiment B (NVMe uncached):** `75.6 µs` @ 4 KB QD1, `175.4 µs` @ 64 KB QD1
- **Experiment C (Pipeline overlap):** `14,926 tok/s` effective with 80% latency hiding, `0.08 GB` VRAM

## 4. Gate 3 Verified Proof (`guard/VERIFIED_REPORT.txt`)
- **Status:** `PASS`
- **Dataset:** `synthetic_tinystories_plus_facts` (500 unique `(proj_i, cat_i)` pairs + 5,000 general corpus sentences, vocab 2,542+)
- **Key fixes that unlocked Gate 3 (from prior Claude Code log):**
  1. 3-token rolling context hash (`x`, `x_prev1`, `x_prev2`) instead of single-token lookup.
  2. Zero-initialized `nn.Embedding(262144, 128)` with `memory_gate = 1.0` (removed `mem_proj`).
  3. Exact training-matched tokenization slice inside `compute_recall_accuracy`.
- **Verified Metrics:**
  | Model | Init → Final Loss | Perplexity | Recall (200 facts) | Peak VRAM | Peak RAM | Wall Time |
  |---|---:|---:|---:|---:|---:|---:|
  | Baseline (2-layer Transformer) | `8.3923 → 1.5500` | `4.71` | `0.000` (0.0%) | — | — | — |
  | **Ours (3-token External Memory)** | **`8.3469 → 1.1358`** | **`3.11`** | **`0.850` (85.0%)** | `1.83 GB` | `1.37 GB` | `69.58 s` |

## 5. Caveats for Publication
- Gate 3 proves differentiable sparse memory offloading via backprop under exact 3-token matching inside GPU VRAM.
- Exact wording hits the identical hash slot during eval; paraphrased semantic recall and unbuffered disk reads are proven separately in `PHASE4_5_CHECKPOINT.md`.
