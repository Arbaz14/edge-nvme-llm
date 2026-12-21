#!/usr/bin/env python3
"""Unified Fast Local Chat: Rust NVMe lookup engine (nvme_engine.exe) + llama-server.exe (CUDA).

Launches llama-server.exe with memory-safe flags:
  -m models/qwen2.5-3b-instruct-q4_k_m.gguf -ngl 99 -c 4096 -np 1 --port 8080 --no-webui
Waits for /health == 200, streams answers from /v1/chat/completions, and cleanly shuts down
llama-server.exe on exit (Ctrl+C or 'quit').

Usage:
  python fast_chat.py                 # interactive chat
  python fast_chat.py --ask "..."     # single test query and exit
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import Counter

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HOME", os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "hf_cache"))

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from ingest import (
    EMB_MODEL,
    REAL_CHUNKS,
    REAL_META,
    REAL_VEC_BIN,
    embed_bge,
    keyword_scores,
    pick_diverse,
    source_clean_boost,
)

PRODUCT_DIR = os.path.dirname(os.path.abspath(__file__))
LLAMA_SERVER = os.path.join(PRODUCT_DIR, "llama_cpp", "llama-server.exe")
DEFAULT_GGUF = os.path.join(PRODUCT_DIR, "models", "qwen2.5-3b-instruct-q4_k_m.gguf")
NVME_ENGINE = os.path.join(PRODUCT_DIR, "nvme_engine_rs", "target", "release", "nvme_engine.exe")
PORT = 8080
BASE_URL = f"http://127.0.0.1:{PORT}"


def start_server(model_path: str, port: int = PORT) -> subprocess.Popen:
    assert os.path.isfile(LLAMA_SERVER), f"Missing {LLAMA_SERVER}"
    assert os.path.isfile(model_path), f"Missing {model_path}"
    cmd = [
        LLAMA_SERVER,
        "-m", model_path,
        "-ngl", "99",
        "-c", "4096",
        "-np", "1",
        "--port", str(port),
        "--no-webui",
    ]
    proc = subprocess.Popen(
        cmd,
        cwd=PRODUCT_DIR,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    deadline = time.perf_counter() + 90.0
    health_url = f"http://127.0.0.1:{port}/health"
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server.exe exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(health_url, timeout=2) as r:
                if r.status == 200:
                    return proc
        except Exception:
            pass
        time.sleep(0.25)
    stop_server(proc)
    raise TimeoutError("Timed out waiting for llama-server.exe /health == 200")


def stop_server(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


def load_store():
    assert os.path.isfile(NVME_ENGINE), f"Missing {NVME_ENGINE}"
    assert os.path.isfile(REAL_VEC_BIN) and os.path.isfile(REAL_CHUNKS) and os.path.isfile(REAL_META), (
        "Run ingest.py first to populate store/real_docs_vectors.bin"
    )
    with open(REAL_META, "r", encoding="utf-8") as f:
        meta = json.load(f)
    chunks = []
    with open(REAL_CHUNKS, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                chunks.append(json.loads(line))
    boosts = source_clean_boost(chunks)
    return chunks, meta, boosts


def rust_retrieve(query: str, emb_model, emb_tok, emb_device: str, chunks: list[dict], meta: dict,
                  boosts: np.ndarray, top_k: int = 3) -> tuple[list[dict], float, int]:
    """Embed with bge-small, query Rust nvme_engine.exe for vector top-K, fuse with BM25 + RRF + diversity."""
    t0 = time.perf_counter()
    qv = embed_bge(emb_model, emb_tok, emb_device, [query], is_query=True)[0]
    q_csv = ",".join(f"{float(v):.5f}" for v in qv)
    num_rows = len(chunks)
    dim = int(meta["vec_dim"])

    t_nvme = time.perf_counter()
    proc = subprocess.run(
        [NVME_ENGINE, "topk", REAL_VEC_BIN, str(num_rows), str(dim), q_csv, str(num_rows)],
        capture_output=True,
        text=True,
        check=True,
    )
    nvme_ms = (time.perf_counter() - t_nvme) * 1000.0
    data = json.loads(proc.stdout.strip())
    nvme_reads = int(data.get("nvme_reads", 0))

    # Reconstruct full vector score order from Rust unbuffered NVMe scan
    v_scores = np.zeros(num_rows, dtype=np.float32)
    for item in data["top"]:
        v_scores[int(item["id"])] = float(item["score"])

    k_scores = keyword_scores(chunks, query)
    k = 20
    fused = np.zeros(num_rows, dtype=np.float32)
    for rank, idx in enumerate(np.argsort(-v_scores)):
        fused[idx] += 0.75 / (k + rank + 1)
    for rank, idx in enumerate(np.argsort(-k_scores)):
        fused[idx] += 0.25 / (k + rank + 1)
    fused *= boosts

    top_idx = pick_diverse(fused, chunks, top_k=top_k, max_per_source=2)
    total_ms = (time.perf_counter() - t0) * 1000.0
    return [chunks[i] for i in top_idx], nvme_ms, nvme_reads


def stream_chat(question: str, hits: list[dict], max_tokens: int = 256, port: int = PORT) -> tuple[str, float]:
    ctx = "\n".join(f"[{h['id']}] {h['text']}" for h in hits)
    payload = json.dumps({
        "model": "qwen2.5-3b-instruct-q4_k_m",
        "stream": True,
        "temperature": 0.1,
        "max_tokens": max_tokens,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a concise local AI assistant. Answer using only the retrieved notes below, "
                    "and cite source IDs in brackets when relevant.\n"
                    f"Retrieved Notes:\n{ctx}"
                ),
            },
            {"role": "user", "content": question},
        ],
    }).encode("utf-8")

    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    chunks_out = []
    n_tokens = 0
    server_tps = None
    t0 = time.perf_counter()
    t_first = None

    with urllib.request.urlopen(req, timeout=120) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line or not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                evt = json.loads(body)
            except json.JSONDecodeError:
                continue
            timings = evt.get("timings")
            if isinstance(timings, dict) and timings.get("predicted_per_second"):
                server_tps = float(timings["predicted_per_second"])
            delta = (evt.get("choices") or [{}])[0].get("delta", {})
            piece = delta.get("content")
            if piece:
                if t_first is None:
                    t_first = time.perf_counter()
                sys.stdout.write(piece)
                sys.stdout.flush()
                chunks_out.append(piece)
                n_tokens += 1

    print()
    dt = max(time.perf_counter() - (t_first if t_first is not None else t0), 1e-6)
    tps = server_tps if server_tps is not None else (n_tokens / dt)
    return "".join(chunks_out), tps


def run_turn(question: str, emb_model, emb_tok, emb_device: str, chunks: list[dict], meta: dict,
             boosts: np.ndarray, port: int = PORT) -> None:
    hits, nvme_ms, nvme_reads = rust_retrieve(question, emb_model, emb_tok, emb_device, chunks, meta, boosts)
    print("AI> ", end="", flush=True)
    _, tps = stream_chat(question, hits, port=port)
    sources = ", ".join(h["id"] for h in hits)
    print(f"[NVMe lookup: {nvme_ms:.1f} ms ({nvme_reads} reads) | Sources: {sources} | Speed: {tps:.1f} tok/s]")


def main():
    p = argparse.ArgumentParser(description="Fast Rust NVMe + llama-server CUDA Chat")
    p.add_argument("--ask", type=str, default=None, help="Run a single query and exit")
    p.add_argument("--model", type=str, default=DEFAULT_GGUF)
    p.add_argument("--port", type=int, default=PORT)
    args = p.parse_args()

    chunks, meta, boosts = load_store()
    # Keep bge-small on CPU (0 MB VRAM overhead; ~15 ms/query) so llama-server owns GPU VRAM cleanly.
    emb_device = "cpu"
    emb_tok = AutoTokenizer.from_pretrained(EMB_MODEL)
    emb_model = AutoModel.from_pretrained(EMB_MODEL).to(emb_device)
    emb_model.eval()
    print(f"[emb] {EMB_MODEL} ready on {emb_device} | {len(chunks)} chunks indexed on NVMe")

    print(f"[llama] starting llama-server.exe on port {args.port}...")
    proc = start_server(args.model, port=args.port)
    print(f"[llama] ready (/health=200) | model={os.path.basename(args.model)}")

    try:
        if args.ask:
            print(f"\nYou> {args.ask}")
            run_turn(args.ask, emb_model, emb_tok, emb_device, chunks, meta, boosts, port=args.port)
            return

        print("Type your question (or 'quit' / Ctrl+C to exit).")
        while True:
            try:
                q = input("\nYou> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not q or q.lower() in ("quit", "exit", "/quit"):
                break
            run_turn(q, emb_model, emb_tok, emb_device, chunks, meta, boosts, port=args.port)
    finally:
        stop_server(proc)
        print("[llama] server stopped cleanly.")


if __name__ == "__main__":
    main()
