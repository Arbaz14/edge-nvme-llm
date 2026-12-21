# Reproduction Guide (Windows 11 + NVIDIA RTX 5050)

Every command below was run and verified on our baseline machine (`RTX 5050`, `7.96 GB` VRAM, `7.61 GB` RAM, `D:\` NVMe, `CUDA 13.5` driver).

---

## 1. Prerequisites
- Python 3.12 (`pip install torch --index-url https://download.pytorch.org/whl/cu128` + `transformers accelerate bitsandbytes huggingface_hub safetensors pypdf numpy`)
- Rust minimal GNU toolchain (avoids filling `C:\` with Visual Studio Build Tools):
  ```powershell
  rustup toolchain install stable-x86_64-pc-windows-gnu --profile minimal
  ```
- Prebuilt Windows CUDA binaries for `llama.cpp` (`b13550`, CUDA 13.5 x64) unpacked into `src/llama_cpp/` (or `product/llama_cpp/`).
- Model files (not included in this repo):
  - `Qwen2.5-3B-Instruct` Q4_K_M GGUF (`2.105 GB`) from `Qwen/Qwen2.5-3B-Instruct-GGUF`
  - `BAAI/bge-small-en-v1.5` (`~133 MB`, auto-downloaded once by `ingest.py` with `HF_HUB_DISABLE_XET=1`)
  - Optional for Stage 7: `Qwen3-30B-A3B-UD-IQ2_XXS.gguf` (`9.65 GiB`) from `unsloth/Qwen3-30B-A3B-GGUF` + `BigMoeOnEdge v0.59.0` Windows CUDA release.

---

## 2. Reproduce Each Verified Stage

### Gate 3 — Differentiable External Memory Proof
```powershell
python experiments\gate3_proof.py
```
Expected verified baseline (`experiments/VERIFIED_REPORT.txt`):
- Baseline: loss `8.3923 -> 1.5500` (PPL `4.71`, recall `0.000`)
- Ours: loss `8.3469 -> 1.1358` (PPL `3.11`, recall `0.850`)
- Peak VRAM `1.83 GB`, Peak RAM `1.37 GB`, wall time `~70 s`.

### Stage 4 — Unbuffered NVMe Runtime (`64 MB` FP16 table)
```powershell
python src\runtime.py --mode verify
```
Expected: `recall >= 0.70` (measured `0.765`), `peak_vram_gb ~0.014`, `process_ram_gb ~1.00`, `nvme_reads > 0`.

### Stage 5 — Real-File Ingestion (`BAAI/bge-small-en-v1.5` + Dedup + BM25 RRF)
```powershell
$env:HF_HUB_DISABLE_XET="1"
python src\ingest.py --skip-llm --files experiments\MASTER_STATE.md experiments\KILLED_IDEAS.md experiments\TOURNAMENT_SCOREBOARD.md checkpoints\PHASE1_3_CHECKPOINT.md
```
(Add your own PDFs/markdown files to test real-world messy documents; verified `5/5` on 4 notes + 2 multi-page PDFs.)

### Stage 6 — Compile & Benchmark Rust NVMe Engine
```powershell
cd src\nvme_engine_rs
cargo +stable-x86_64-pc-windows-gnu build --release
.\target\release\nvme_engine.exe bench ..\store\real_docs_vectors.bin 325 384 1024
```
Expected: `~121 µs` avg cold unbuffered read (`~40 ms` for 325 cold reads + 325 L1 hits).

### Stage 6 — `llama-bench` & Unified Fast Chat (`113.6 tok/s` E2E)
```powershell
.\src\llama_cpp\llama-bench.exe -m models\qwen2.5-3b-instruct-q4_k_m.gguf -ngl 99 -p 128 -n 128 -r 3
python src\fast_chat.py --ask "What was the Gate 3 recall and loss for our model vs baseline?"
```
Expected: `tg128 ~131.6 tok/s`, E2E chat `~113.6 tok/s`, clean server shutdown.

### Stage 7 — 30B Sparse MoE Streaming (`BigMoeOnEdge v0.59.0`)
Close browsers/background apps first to maximize free RAM, then run:
```powershell
src\run_bmoe_30b.bat
```
Expected on 7.61 GB RAM + RTX 5050: `~99.76%` GPU expert cache hit rate, `~1.05 tok/s` decode under current `bmoe-cli v0.59.0` Windows `moe-stream` behavior (see `checkpoints/STAGE7_BMOE_30B_CHECKPOINT.md`).

---

## 3. Integrity Verification
Check SHA256 hashes for locked Gate 3 and checkpoint files:
```powershell
Get-FileHash experiments\gate3_proof.py -Algorithm SHA256
# Expected: 5EEA7DDD90A1ABCEE511DDDADEB52AB10BF62D38B7AFCC1521D800BC43B6F245
```
