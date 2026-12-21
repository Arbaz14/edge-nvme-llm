#!/usr/bin/env python3
"""Stage 5: Real 4-bit Qwen2.5-3B-Instruct + NVMe-Backed Semantic Memory Chat Runtime.

Enforces HARDWARE_TRUTH.json caps (<= 7.0 GB VRAM, <= 5.0 GB RAM) on RTX 5050.
No extra embedding model download required: computes L2-normalized mean-pooled
embedding vectors directly from the LLM's own token embeddings and reads cold
vector rows off NVMe using Windows FILE_FLAG_NO_BUFFERING via nvme_memory.py.

Modes:
  --mode verify : Download/load model, index facts to NVMe, run paraphrased QA + cap checks
  --mode ask    : Answer a single question via --prompt using NVMe semantic retrieval
  --mode chat   : Interactive chat (/add <fact>, /stats, /quit)
  --mode index  : Rebuild NVMe vector table from product/store/facts.txt
"""
import argparse
import json
import os
import time

os.environ.setdefault("HF_HOME", os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "hf_cache"))

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TextStreamer

from nvme_memory import NVMeMemoryStore
from runtime import load_hw_caps, process_ram_gb

DEFAULT_MODEL = "unsloth/Qwen2.5-3B-Instruct-bnb-4bit"
LOCAL_SNAPSHOT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "models", "hf_cache", "hub",
    "models--unsloth--Qwen2.5-3B-Instruct-bnb-4bit",
    "snapshots", "2672b588848527e456d320c11926c794539f47d5",
)
if os.path.isfile(os.path.join(LOCAL_SNAPSHOT, "model.safetensors")):
    DEFAULT_MODEL = LOCAL_SNAPSHOT
PRODUCT_DIR = os.path.dirname(os.path.abspath(__file__))
STORE_DIR = os.path.join(PRODUCT_DIR, "store")
FACTS_TXT = os.path.join(STORE_DIR, "facts.txt")
VEC_BIN = os.path.join(STORE_DIR, "knowledge_vectors.bin")
VEC_META = os.path.join(STORE_DIR, "knowledge_meta.json")
VEC_DIM = 256  # Compact projected semantic vector (512 bytes FP16 per fact on NVMe)

SEED_FACTS = [
    "Project Apollo-417 uses catalyst Zircon-88 in sector North-9.",
    "Project Orion-X7 uses catalyst Neutron-42 in sector South-3.",
    "Project Neptune-9 uses catalyst Plasma-99 in sector East-7.",
    "Your local GPU is an NVIDIA GeForce RTX 5050 with 8 GB VRAM (7.0 GB enforced cap).",
    "Your system RAM cap for this runtime is 5.0 GB.",
    "The NVMe memory table reads cold vectors directly from disk using Windows FILE_FLAG_NO_BUFFERING.",
    "Gate 3 proved that a 3-token context hash external memory beats a standard 2-layer transformer baseline (85% vs 0% recall).",
    "Stage 4 wrapped the memory table into a runnable runtime with an L1 LRU RAM cache and async prefetch.",
]


def load_facts() -> list[str]:
    os.makedirs(STORE_DIR, exist_ok=True)
    if not os.path.exists(FACTS_TXT):
        with open(FACTS_TXT, "w", encoding="utf-8") as f:
            f.write("\n".join(SEED_FACTS) + "\n")
    with open(FACTS_TXT, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def save_fact(text: str) -> None:
    os.makedirs(STORE_DIR, exist_ok=True)
    with open(FACTS_TXT, "a", encoding="utf-8") as f:
        f.write(text.strip() + "\n")


def load_llm(model_id: str = DEFAULT_MODEL):
    """Load real instruct LLM in 4-bit NF4 (fits ~2.2 GB VRAM inside 7.0 GB cap)."""
    assert torch.cuda.is_available(), "CUDA GPU is required"
    tok = AutoTokenizer.from_pretrained(model_id)
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    t0 = time.perf_counter()
    if "bnb-4bit" in model_id.lower():
        model = AutoModelForCausalLM.from_pretrained(model_id, device_map={"": 0}, use_kernels=False)
        quant = "nf4-4bit-prequant"
    else:
        try:
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                quantization_config=bnb,
                device_map={"": 0},
                dtype=torch.bfloat16,
            )
            quant = "nf4-4bit"
        except Exception as e:
            print(f"[warn] 4-bit NF4 load failed ({e}); trying fp16 fallback")
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                device_map={"": 0},
                dtype=torch.float16,
            )
            quant = "fp16"
    model.eval()
    # Warm up CUDA/bitsandbytes kernels once so turn 1 doesn't freeze for ~15s.
    with torch.no_grad():
        _wx = tok("hi", return_tensors="pt").to(model.device)
        model.generate(**_wx, max_new_tokens=3, do_sample=False, pad_token_id=tok.eos_token_id)
    torch.cuda.synchronize()
    print(f"[llm] loaded {model_id} ({quant}) in {time.perf_counter()-t0:.1f}s | VRAM={torch.cuda.memory_allocated()/(1024**3):.2f} GB")
    return model, tok, quant


def _proj_matrix(hidden_dim: int, seed: int = 42) -> np.ndarray:
    """Fixed orthogonal-ish random projection (no training, zero extra VRAM)."""
    rng = np.random.default_rng(seed)
    mat = rng.standard_normal((hidden_dim, VEC_DIM), dtype=np.float32)
    mat /= np.sqrt(hidden_dim)
    return mat


def embed_texts(model, tok, texts: list[str], proj: np.ndarray) -> np.ndarray:
    """Mean-pool the LLM's own input token embeddings -> L2-normalized VEC_DIM vectors."""
    emb_layer = model.get_input_embeddings()
    out = np.empty((len(texts), VEC_DIM), dtype=np.float32)
    with torch.no_grad():
        for i, t in enumerate(texts):
            ids = tok(t, return_tensors="pt", truncation=True, max_length=256).input_ids.to(emb_layer.weight.device)
            vec = emb_layer(ids)[0].float().mean(dim=0).cpu().numpy()
            p = vec @ proj
            n = float(np.linalg.norm(p))
            out[i] = p / n if n > 1e-8 else p
    return out


def build_index(model, tok) -> tuple[NVMeMemoryStore, list[str], np.ndarray]:
    facts = load_facts()
    hidden_dim = model.config.hidden_size
    proj = _proj_matrix(hidden_dim)
    vecs = embed_texts(model, tok, facts, proj)

    store = NVMeMemoryStore(VEC_BIN, len(facts), VEC_DIM, l1_max_entries=1024)
    store.save_table(vecs)
    with open(VEC_META, "w", encoding="utf-8") as f:
        json.dump({"num_facts": len(facts), "vec_dim": VEC_DIM, "hidden_dim": hidden_dim}, f)
    print(f"[index] indexed {len(facts)} facts to {VEC_BIN} ({os.path.getsize(VEC_BIN)} bytes)")
    return store, facts, proj


def open_index(model, tok) -> tuple[NVMeMemoryStore, list[str], np.ndarray]:
    facts = load_facts()
    if not (os.path.exists(VEC_BIN) and os.path.exists(VEC_META)):
        return build_index(model, tok)
    with open(VEC_META, "r", encoding="utf-8") as f:
        meta = json.load(f)
    if meta.get("num_facts") != len(facts) or meta.get("hidden_dim") != model.config.hidden_size:
        return build_index(model, tok)
    proj = _proj_matrix(meta["hidden_dim"])
    store = NVMeMemoryStore(VEC_BIN, len(facts), VEC_DIM, l1_max_entries=1024)
    return store, facts, proj


def retrieve(model, tok, store: NVMeMemoryStore, facts: list[str], proj: np.ndarray, query: str, top_k: int = 3) -> list[tuple[float, str]]:
    """Read fact vectors through NVMeMemoryStore (L1 cache or unbuffered NVMe) and rank by cosine similarity."""
    if not facts:
        return []
    qv = embed_texts(model, tok, [query], proj)[0]
    ids = list(range(len(facts)))
    store.prefetch(ids)
    mat = store.lookup(ids)  # (N, VEC_DIM) from L1 or unbuffered NVMe
    scores = mat @ qv
    top_idx = np.argsort(-scores)[:top_k]
    return [(float(scores[i]), facts[i]) for i in top_idx]


def answer(model, tok, store: NVMeMemoryStore, facts: list[str], proj: np.ndarray, question: str,
           top_k: int = 3, max_new_tokens: int = 128, stream: bool = False) -> tuple[str, list[tuple[float, str]], float]:
    hits = retrieve(model, tok, store, facts, proj, question, top_k=top_k)
    context = "\n".join(f"- {h[1]}" for h in hits)
    messages = [
        {
            "role": "system",
            "content": (
                "You are a concise local AI assistant. Use the retrieved memory facts below when relevant.\n"
                f"Retrieved Memory:\n{context}"
            ),
        },
        {"role": "user", "content": question},
    ]
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(prompt, return_tensors="pt").to(model.device)
    streamer = TextStreamer(tok, skip_prompt=True, skip_special_tokens=True) if stream else None

    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            streamer=streamer,
            pad_token_id=tok.eos_token_id,
        )
    dt = time.perf_counter() - t0
    gen_ids = out[0, inputs.input_ids.shape[1]:]
    tok_s = len(gen_ids) / max(dt, 1e-6)
    text = tok.decode(gen_ids, skip_special_tokens=True).strip()
    return text, hits, tok_s


def main():
    p = argparse.ArgumentParser(description="Real 4-bit LLM + NVMe Semantic Memory Chat")
    p.add_argument("--mode", choices=["verify", "ask", "chat", "index"], default="chat")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--prompt", default="Which catalyst powers Apollo-417?")
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--max-tokens", type=int, default=128)
    args = p.parse_args()

    vram_cap, ram_cap = load_hw_caps()
    torch.cuda.reset_peak_memory_stats()
    model, tok, quant = load_llm(args.model)
    store, facts, proj = build_index(model, tok) if args.mode == "index" else open_index(model, tok)

    try:
        if args.mode == "index":
            return
        if args.mode == "ask":
            reply, hits, tok_s = answer(model, tok, store, facts, proj, args.prompt, args.top_k, args.max_tokens)
            print(f"\nQ: {args.prompt}\nA: {reply}\n\n[speed={tok_s:.1f} tok/s | VRAM={torch.cuda.max_memory_allocated()/(1024**3):.2f} GB | RAM={process_ram_gb():.2f} GB]")
            print(f"[nvme] {store.stats()}")
            print(f"[top hits] {[(round(s,3), t[:60]) for s, t in hits]}")
        elif args.mode == "chat":
            print("Type a question, '/add <fact>' to store on NVMe, '/stats' for usage, or '/quit' to exit.")
            while True:
                try:
                    q = input("\nYou> ").strip()
                except (EOFError, KeyboardInterrupt):
                    break
                if not q or q.lower() in ("/quit", "quit", "exit"):
                    break
                if q.startswith("/add "):
                    fact = q[5:].strip()
                    if fact:
                        save_fact(fact)
                        store.close()
                        store, facts, proj = build_index(model, tok)
                    continue
                if q.lower() == "/stats":
                    print(f"[caps] VRAM={torch.cuda.max_memory_allocated()/(1024**3):.2f}/{vram_cap} GB | RAM={process_ram_gb():.2f}/{ram_cap} GB | nvme={store.stats()}")
                    continue
                print("AI> ", end="", flush=True)
                _, _, tok_s = answer(model, tok, store, facts, proj, q, args.top_k, args.max_tokens, stream=True)
                print(f"[{tok_s:.1f} tok/s | hits={store.l1_hits} nvme={store.nvme_reads}]")
        elif args.mode == "verify":
            # Paraphrased query (not identical wording to SEED_FACTS!)
            q = "What catalyst is used by the Apollo-417 project, and in which sector?"
            reply, hits, tok_s = answer(model, tok, store, facts, proj, q, args.top_k, 80)
            peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
            ram_gb = process_ram_gb()
            st = store.stats()
            report = {
                "model": args.model,
                "quant": quant,
                "question": q,
                "answer": reply,
                "top_hit": hits[0][1] if hits else None,
                "tok_s": tok_s,
                "peak_vram_gb": peak_vram,
                "vram_cap_gb": vram_cap,
                "process_ram_gb": ram_gb,
                "ram_cap_gb": ram_cap,
                **st,
            }
            print(json.dumps(report, indent=2))
            assert peak_vram < vram_cap, f"VRAM exceeded cap: {peak_vram:.2f} >= {vram_cap}"
            assert ram_gb < ram_cap, f"RAM exceeded cap: {ram_gb:.2f} >= {ram_cap}"
            assert st["nvme_reads"] > 0, "Expected real unbuffered NVMe reads"
            assert "zircon" in reply.lower(), f"Expected Zircon-88 in answer, got: {reply}"
            print("[verify] PASS")
    finally:
        store.close()


if __name__ == "__main__":
    main()
