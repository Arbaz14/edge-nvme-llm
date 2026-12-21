#!/usr/bin/env python3
"""Stage 4 Unified Runtime: Recurrent-Depth Transformer Core + NVMe-Backed Conditional Memory.

Hardware caps enforced from HARDWARE_TRUTH.json (RTX 5050: <= 7.0 GB VRAM, <= 5.0 GB RAM).
Modes:
  --mode train   : Train core + sparse memory on 500 unique facts, save checkpoint + NVMe table
  --mode bench   : Load checkpoint + NVMe table, run unbuffered NVMe + L1 cache recall benchmark
  --mode query   : Predict the next token for a prompt using NVMe-backed inference
  --mode verify  : End-to-end self-check (asserts recall, caps, and real NVMe reads)
"""
import argparse
import ctypes
import ctypes.wintypes as wt
import json
import os
import re
import time

import numpy as np
import torch
import torch.nn as nn

from nvme_memory import NVMeMemoryStore

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STORE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "store")
CKPT_PATH = os.path.join(STORE_DIR, "core_checkpoint.pt")
TABLE_PATH = os.path.join(STORE_DIR, "memory_table.bin")
HW_PATH = os.path.join(ROOT_DIR, "HARDWARE_TRUTH.json")


def load_hw_caps() -> tuple[float, float]:
    if os.path.exists(HW_PATH):
        with open(HW_PATH, "r", encoding="utf-8") as f:
            ec = json.load(f).get("enforced_constraints", {})
        return float(ec.get("vram_cap_gb", 7.0)), float(ec.get("ram_cap_gb", 5.0))
    return 7.0, 5.0


def process_ram_gb() -> float:
    """Measure real process working set without external dependencies."""
    if os.name == "nt":
        class PMC(ctypes.Structure):
            _fields_ = [
                ("cb", wt.DWORD), ("PageFaultCount", wt.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
            ]
        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        psapi = ctypes.WinDLL("psapi")
        k32 = ctypes.WinDLL("kernel32")
        k32.GetCurrentProcess.restype = wt.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wt.HANDLE, ctypes.POINTER(PMC), wt.DWORD]
        if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return pmc.WorkingSetSize / (1024 ** 3)
    return 0.0


def word_tokenize(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9_-]+|[^\w\s]", text)


def context_hash_3(x: torch.Tensor, mem_slots: int) -> torch.Tensor:
    """3-token rolling context hash matching proven Gate 3 memory indexing."""
    x_prev1 = torch.roll(x, shifts=1, dims=1)
    x_prev1[:, 0] = 0
    x_prev2 = torch.roll(x, shifts=2, dims=1)
    x_prev2[:, :2] = 0
    return (x * 73856093 + x_prev1 * 19349663 + x_prev2 * 83492791) % mem_slots


class RecurrentCore(nn.Module):
    """VRAM-resident core transformer with weight-tied recurrent depth + external memory hook."""

    def __init__(self, vocab_size: int, hidden_size: int = 128, num_layers: int = 2,
                 num_heads: int = 4, intermediate_size: int = 512, mem_slots: int = 262144,
                 num_recur: int = 1, max_seq_len: int = 512):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.mem_slots = mem_slots
        self.num_recur = num_recur

        self.embedding = nn.Embedding(vocab_size, hidden_size)
        self.pos_emb = nn.Parameter(torch.zeros(max_seq_len, hidden_size))
        self.memory_gate = nn.Parameter(torch.tensor(1.0))
        self.ln_f = nn.LayerNorm(hidden_size)
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "ln_1": nn.LayerNorm(hidden_size),
                "attn": nn.MultiheadAttention(embed_dim=hidden_size, num_heads=num_heads, batch_first=True),
                "ln_2": nn.LayerNorm(hidden_size),
                "mlp": nn.Sequential(
                    nn.Linear(hidden_size, intermediate_size),
                    nn.GELU(),
                    nn.Linear(intermediate_size, hidden_size),
                ),
            })
            for _ in range(num_layers)
        ])
        self.output_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, x: torch.Tensor, memory_read: torch.Tensor) -> torch.Tensor:
        seq_len = x.shape[1]
        causal_mask = nn.Transformer.generate_square_subsequent_mask(seq_len, device=x.device)
        h = self.embedding(x) + self.pos_emb[:seq_len] + self.memory_gate * memory_read
        for _ in range(self.num_recur):
            for layer in self.layers:
                normed = layer["ln_1"](h)
                attn_out, _ = layer["attn"](normed, normed, normed, attn_mask=causal_mask)
                h = h + attn_out
                h = h + 0.1 * layer["mlp"](layer["ln_2"](h))
        return self.output_head(self.ln_f(h))


def build_dataset_and_vocab():
    facts = [(f"Fact: Project proj_{i} uses catalyst cat_{i}.", f"cat_{i}") for i in range(500)]
    all_tokens = {f"tok_{i}" for i in range(2500)}
    for i in range(500):
        all_tokens.add(f"proj_{i}")
        all_tokens.add(f"cat_{i}")
    core_words = sorted(all_tokens)

    np.random.seed(42)
    train_texts = [
        " ".join(np.random.choice(core_words, size=np.random.randint(10, 25)))
        for _ in range(5000)
    ]
    for fact_text, _ in facts:
        train_texts.extend([fact_text] * 10)

    vocab = {"<pad>": 0, "<unk>": 1, "<bos>": 2, "<eos>": 3}
    for text in train_texts:
        for tok in word_tokenize(text):
            low = tok.lower()
            if low not in vocab:
                vocab[low] = len(vocab)
    return facts, train_texts, vocab


def train_and_save(device: torch.device, num_steps: int = 600, mem_slots: int = 262144, hidden_size: int = 128):
    os.makedirs(STORE_DIR, exist_ok=True)
    facts, train_texts, vocab = build_dataset_and_vocab()
    max_len = 64
    rows = []
    for text in train_texts:
        toks = [vocab["<bos>"]] + [vocab.get(t.lower(), 1) for t in word_tokenize(text)[:max_len - 2]] + [vocab["<eos>"]]
        toks += [0] * (max_len - len(toks))
        rows.append(toks)
    train_tensors = torch.tensor(rows, dtype=torch.long)

    torch.manual_seed(42)
    np.random.seed(42)
    core = RecurrentCore(len(vocab), hidden_size=hidden_size, mem_slots=mem_slots).to(device)
    # Trainable memory embedding stays in VRAM only during training; exported to NVMe FP16 after.
    mem_emb = nn.Embedding(mem_slots, hidden_size).to(device)
    nn.init.zeros_(mem_emb.weight)

    opt_core = torch.optim.AdamW(core.parameters(), lr=3e-3)
    opt_mem = torch.optim.AdamW(mem_emb.parameters(), lr=1e-2)
    criterion = nn.CrossEntropyLoss(ignore_index=0)

    t0 = time.perf_counter()
    core.train()
    last_loss = 0.0
    batch_size = 32
    for step in range(num_steps):
        idx = np.random.randint(0, len(train_tensors) - batch_size)
        batch = train_tensors[idx:idx + batch_size].to(device)
        x, y = batch[:, :-1], batch[:, 1:]
        mem_idx = context_hash_3(x, mem_slots)

        opt_core.zero_grad()
        opt_mem.zero_grad()
        logits = core(x, mem_emb(mem_idx))
        loss = criterion(logits.reshape(-1, len(vocab)), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(core.parameters(), 1.0)
        opt_core.step()
        opt_mem.step()
        last_loss = loss.item()

    train_s = time.perf_counter() - t0
    torch.save({
        "state_dict": core.state_dict(),
        "vocab": vocab,
        "hidden_size": hidden_size,
        "mem_slots": mem_slots,
        "final_loss": last_loss,
        "facts": facts,
    }, CKPT_PATH)

    store = NVMeMemoryStore(TABLE_PATH, mem_slots, hidden_size)
    store.save_table(mem_emb.weight.detach().cpu().numpy())
    store.close()
    print(f"[train] done in {train_s:.1f}s | final_loss={last_loss:.4f} | saved {TABLE_PATH} ({os.path.getsize(TABLE_PATH)/(1024**2):.1f} MB)")


def load_runtime(device: torch.device, l1_max_entries: int = 8192):
    assert os.path.exists(CKPT_PATH) and os.path.exists(TABLE_PATH), "Run --mode train first"
    ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=False)
    core = RecurrentCore(
        len(ckpt["vocab"]),
        hidden_size=ckpt["hidden_size"],
        mem_slots=ckpt["mem_slots"],
    ).to(device)
    core.load_state_dict(ckpt["state_dict"])
    core.eval()
    store = NVMeMemoryStore(TABLE_PATH, ckpt["mem_slots"], ckpt["hidden_size"], l1_max_entries=l1_max_entries)
    vocab = ckpt["vocab"]
    vocab_inv = {v: k for k, v in vocab.items()}
    return core, store, vocab, vocab_inv, ckpt["facts"]


def predict_next(core: RecurrentCore, store: NVMeMemoryStore, prompt: str, vocab: dict, vocab_inv: dict, device: torch.device) -> str:
    ids = [vocab["<bos>"]] + [vocab.get(t.lower(), vocab["<unk>"]) for t in word_tokenize(prompt)]
    x = torch.tensor([ids], dtype=torch.long, device=device)
    mem_idx = context_hash_3(x, core.mem_slots)[0].tolist()
    store.prefetch(mem_idx)
    mem_np = store.lookup(mem_idx)
    mem_t = torch.from_numpy(mem_np).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = core(x, mem_t)
        pred_id = int(logits[0, -1].argmax().item())
    return vocab_inv.get(pred_id, "<unk>")


def run_bench(device: torch.device, num_facts: int = 200, l1_max_entries: int = 8192) -> dict:
    vram_cap, ram_cap = load_hw_caps()
    torch.cuda.reset_peak_memory_stats()
    core, store, vocab, vocab_inv, facts = load_runtime(device, l1_max_entries=l1_max_entries)

    t0 = time.perf_counter()
    correct = 0
    for fact_text, target_word in facts[:num_facts]:
        target_lower = target_word.lower()
        target_id = vocab[target_lower]
        toks = [vocab["<bos>"]] + [vocab.get(t.lower(), 1) for t in word_tokenize(fact_text)]
        idx = toks.index(target_id)
        x = torch.tensor([toks[:idx]], dtype=torch.long, device=device)
        mem_idx = context_hash_3(x, core.mem_slots)[0].tolist()
        store.prefetch(mem_idx)
        mem_t = torch.from_numpy(store.lookup(mem_idx)).unsqueeze(0).to(device)
        with torch.no_grad():
            pred_id = int(core(x, mem_t)[0, -1].argmax().item())
        if pred_id == target_id:
            correct += 1
    elapsed_s = time.perf_counter() - t0
    peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
    ram_gb = process_ram_gb()
    st = store.stats()
    store.close()

    res = {
        "recall": correct / max(num_facts, 1),
        "facts_tested": num_facts,
        "elapsed_s": elapsed_s,
        "queries_per_s": num_facts / max(elapsed_s, 1e-6),
        "peak_vram_gb": peak_vram,
        "vram_cap_gb": vram_cap,
        "process_ram_gb": ram_gb,
        "ram_cap_gb": ram_cap,
        **st,
    }
    print(json.dumps(res, indent=2))
    return res


def main():
    p = argparse.ArgumentParser(description="Stage 4 Recurrent Core + NVMe-Backed Memory Runtime")
    p.add_argument("--mode", choices=["train", "bench", "query", "verify"], default="verify")
    p.add_argument("--prompt", default="Fact: Project proj_42 uses catalyst")
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--num-facts", type=int, default=200)
    p.add_argument("--l1-entries", type=int, default=8192)
    args = p.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU is required"
    device = torch.device("cuda")

    if args.mode == "train":
        train_and_save(device, num_steps=args.steps)
    elif args.mode == "bench":
        run_bench(device, num_facts=args.num_facts, l1_max_entries=args.l1_entries)
    elif args.mode == "query":
        core, store, vocab, vocab_inv, _ = load_runtime(device, l1_max_entries=args.l1_entries)
        ans = predict_next(core, store, args.prompt, vocab, vocab_inv, device)
        print(f"Prompt: {args.prompt}\nPredicted: {ans}\nNVMe stats: {store.stats()}")
        store.close()
    elif args.mode == "verify":
        if not (os.path.exists(CKPT_PATH) and os.path.exists(TABLE_PATH)):
            train_and_save(device, num_steps=args.steps)
        res = run_bench(device, num_facts=args.num_facts, l1_max_entries=args.l1_entries)
        assert res["peak_vram_gb"] < res["vram_cap_gb"], f"VRAM cap exceeded: {res['peak_vram_gb']}"
        assert res["process_ram_gb"] < res["ram_cap_gb"], f"RAM cap exceeded: {res['process_ram_gb']}"
        assert res["nvme_reads"] > 0, "Expected real unbuffered NVMe reads"
        assert res["recall"] >= 0.70, f"Recall too low: {res['recall']}"
        print("[verify] PASS")


if __name__ == "__main__":
    main()
