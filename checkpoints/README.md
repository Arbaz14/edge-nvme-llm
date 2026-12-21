# Research Paper Checkpoints Index

Locked, reproducible checkpoints for `D:\ULTIMATE RESERCH` (RTX 5050, 7.0 GB VRAM / 5.0 GB RAM enforced caps).

- **[PHASE1_3_CHECKPOINT.md](PHASE1_3_CHECKPOINT.md)** — Hardware ground truth, 7-direction tournament scoreboard, killed ideas with failure equations, Stage 3 micro-benchmarks, and Gate 3 `STATUS: PASS` (`85.0%` vs `0.0%` recall, PPL `3.11` vs `4.71`).
- **[PHASE4_5_CHECKPOINT.md](PHASE4_5_CHECKPOINT.md)** — Stage 4 unbuffered NVMe runtime (`76.5%` recall, `0.014 GB` VRAM, `1.00 GB` RAM) + Stage 5 real 4-bit `Qwen2.5-3B-Instruct` semantic NVMe memory (`4/4` vs `0/4` paraphrased QA, `15.5` vs `12.4 tok/s`, `1.98 GB` VRAM, `75%` L1 hit rate).
- **`phase3_locked/`** — Exact copies of `gate3_proof.py`, `VERIFIED_REPORT.txt`, `HARDWARE_TRUTH.json`, `TOURNAMENT_SCOREBOARD.md`, and `KILLED_IDEAS.md`.
- **`phase4_5_locked/`** — Exact copies of `nvme_memory.py`, `runtime.py`, `llm_chat.py`, `ask_opencode.py`, and `facts.txt`.
- **`SHA256SUMS.txt`** — SHA256 integrity hashes for every file in this checkpoint bundle.
