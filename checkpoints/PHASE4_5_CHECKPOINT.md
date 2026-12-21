# Phase 4–5 Locked Checkpoint (NVMe Runtime + Real 4-bit LLM Chat)

**Project:** `D:\ULTIMATE RESERCH\product`  
**Date Locked:** 2026-12-21  
**Hardware:** RTX 5050 (`sm_120`, 7.0 GB VRAM cap / 5.0 GB RAM cap), D: NVMe SSD

## 1. Stage 4: Disk-Backed Runtime (`product/nvme_memory.py` + `product/runtime.py`)
- Replaced in-RAM/VRAM embedding lookup at inference with real Windows **`FILE_FLAG_NO_BUFFERING`** 4096-byte sector-aligned reads from `product/store/memory_table.bin` (**64.0 MB FP16**).
- Added bounded **L1 LRU cache** in RAM + `ThreadPoolExecutor` async prefetch.
- Fixed 64-bit Windows `ctypes` `GetCurrentProcess.restype = wt.HANDLE` so RAM reporting reflects the real working set (not `0.0`).
- **Verified results (`runtime.py --mode verify` / `--mode bench`):**
  - Recall (200 facts): **`76.5%`** (training time: `26.5 s`)
  - Peak VRAM: **`0.014 GB`** (cap `7.0 GB`)
  - Process RAM: **`1.00 GB`** (cap `5.0 GB`)
  - L1 hits / NVMe reads: **`798` hits / `602` unbuffered NVMe reads** (`57.0%` hit rate, `2.47 MB` read, `306.4 µs` avg cold read)
  - Note: random single-query `proj_42` returned `cat_427` (reflecting the 23.5% error rate on this run).

## 2. OpenCode / FreeLLMAPI Integration (`product/ask_opencode.py`)
- Built a clean helper targeting local FreeLLMAPI (`http://127.0.0.1:31415/chat/completions`) without modifying the user's web-dev `opencode_wrapper.py`.
- Used it to generate `product/run.bat` and `product/README.md`, then corrected path/flag details manually.

## 3. Stage 5: Real 4-bit LLM + Semantic NVMe Memory (`product/llm_chat.py`)
- **Model:** `unsloth/Qwen2.5-3B-Instruct-bnb-4bit` (`model.safetensors`, `1.914 GB` / `2.055 × 10^9` bytes, NF4 4-bit, `bfloat16` compute, `sdpa` attention, loaded offline with `use_kernels=False`).
- **Packages installed in `.venv_pytorch`:** `transformers 5.27.1`, `accelerate 1.16.0`, `bitsandbytes 0.51.0`, `huggingface_hub 2.8.0`, `safetensors 0.8.0`.
- **Semantic router:** Zero extra embedding model download—mean-pools the LLM's own input embeddings, projects to 256-dim L2-normalized vectors (`knowledge_vectors.bin`, 512 B FP16/entry), and reads cold rows via `NVMeMemoryStore` (`FILE_FLAG_NO_BUFFERING`).
- **Cold-start speed diagnosis & fix:**
  - User observed `0.6 tok/s` on turn 1 because cold CUDA/bitsandbytes kernel startup (~15 s) was included in generation timing.
  - Warm decode benchmark measured **`19.28 tok/s`** (`30 tokens in 1.56 s`).
  - Added a 3-token silent warmup inside `load_llm()`, bringing turn-1 measured speed to **`12.5 tok/s`**.

## 4. Head-to-Head Benchmark: Normal vs Ours (Paraphrased Private QA)
Same 4-bit `Qwen2.5-3B-Instruct` model, 4 paraphrased questions not matching stored phrasing verbatim:

| Setup | Accuracy | Avg Speed | Peak VRAM | Process RAM | NVMe Telemetry |
|---|---:|---:|---:|---:|---|
| **Normal** (no NVMe memory) | **0 / 4** (0%) | `12.4 tok/s` | `1.93 GB` | `0.84 GB` | — |
| **Ours** (NVMe semantic memory) | **4 / 4** (100%) | **`15.5 tok/s`** | `1.98 GB` | `0.77 GB` | `75.0%` L1 hit rate (`24` hits / `8` NVMe reads, `32 KB` read, `813 µs` avg cold read) |

Test questions & answers (`Ours`):
1. *What catalyst does Apollo-417 use, and which sector is it in?* → *"Apollo-417 uses the catalyst Zircon-88 in sector North-9."* (`PASS`)
2. *Which catalyst powers the Orion-X7 project?* → *"The catalyst that powers the Orion-X7 project is Neutron-42."* (`PASS`)
3. *What catalyst is used in Neptune-9?* → *"According to the retrieved memory, the catalyst used in Project Neptune-9 is Plasma-99."* (`PASS`)
4. *What is the enforced system RAM cap for this runtime?* → *"The enforced system RAM cap for this runtime is 5.0 GB."* (`PASS`)

## 5. Honest Scope & Limitations (Important for Research Paper)
- Adding NVMe semantic memory added only **`+0.05 GB` VRAM** while lifting private paraphrased recall from **`0%` to `100%`**.
- The `12.4 → 15.5 tok/s` difference reflects shorter, direct answers once facts are retrieved, not faster GPU matrix multiplication.
- Python `transformers` + `bitsandbytes` on Windows (no Triton) tops out around `15–20 tok/s` for 3B 4-bit; `30–60 tok/s` requires a C++ `llama.cpp`/GGUF backend.
- The current index has 8 seed facts (extensible via `/add <fact>`); scaling to millions of entries requires an approximate vector index (e.g., IVF/HNSW or GraphRAG) so linear cosine scan over NVMe doesn't dominate latency.
- **Note on 120B–230B goal:** Streaming full dense weights per token from consumer NVMe stays physically blocked by Wall 2 bandwidth (as proven in `KILLED_IDEAS.md`). Reaching 120B+ class capability on 8 GB VRAM/RAM requires offloading *knowledge* (sparse memory / GraphRAG) and routing *only tiny active specialists* (MoE / micro-LoRA adapters) rather than streaming full dense weights.
