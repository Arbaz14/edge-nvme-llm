#!/usr/bin/env python3
"""Real-file ingestion, dedup chunker, and BGE-small + BM25 hybrid retrieval on NVMe.

Stores 384-dim FP16 chunk embeddings on NVMe via NVMeMemoryStore (FILE_FLAG_NO_BUFFERING)
using BAAI/bge-small-en-v1.5 (~133 MB, no extra sentence-transformers dependency).
"""
import argparse
import json
import math
import os
import re
import time
from collections import Counter

os.environ.setdefault("HF_HOME", os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "hf_cache"))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import numpy as np
import torch
from pypdf import PdfReader
from transformers import AutoModel, AutoTokenizer

from nvme_memory import NVMeMemoryStore

STORE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "store")
REAL_VEC_BIN = os.path.join(STORE_DIR, "real_docs_vectors.bin")
REAL_CHUNKS = os.path.join(STORE_DIR, "real_docs_chunks.jsonl")
REAL_META = os.path.join(STORE_DIR, "real_docs_meta.json")
EMB_MODEL = "BAAI/bge-small-en-v1.5"
EMB_DIM = 384
STOPWORDS = {
    "the", "a", "an", "of", "to", "in", "for", "on", "with", "at", "by", "from", "as",
    "is", "are", "was", "were", "be", "been", "this", "that", "it", "and", "or", "not",
    "what", "which", "how", "why", "does", "do", "did", "my", "our", "your", "i", "we",
}


def clean_text(raw: str) -> str:
    raw = raw.replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n")
    raw = re.sub(r"[ \t]+", " ", raw)
    raw = re.sub(r"\n{3,}", "\n\n", raw)
    return raw.strip()


def extract_file(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        reader = PdfReader(path)
        pages = []
        for idx, page in enumerate(reader.pages):
            txt = page.extract_text() or ""
            if txt.strip():
                pages.append(f"[p{idx + 1}] {txt}")
        return clean_text("\n\n".join(pages))
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return clean_text(f.read())


def chunk_text(text: str, source: str, chunk_size: int = 550, overlap: int = 100) -> list[dict]:
    """Chunk messy text with overlap, preferring paragraph/sentence/space breaks."""
    chunks = []
    n = len(text)
    start = 0
    cid = 0
    while start < n:
        end = min(start + chunk_size, n)
        if end < n:
            for sep in ("\n\n", ". ", "\n", " "):
                cut = text.rfind(sep, start + int(chunk_size * 0.55), end)
                if cut != -1:
                    end = cut + len(sep)
                    break
        piece = text[start:end].strip()
        if len(piece) >= 40:
            chunks.append({"id": f"{source}#{cid}", "source": source, "text": piece})
            cid += 1
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return chunks


def tokenize_kw(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9_.-]+", text.lower()) if len(t) > 1 and t not in STOPWORDS]


def deduplicate_chunks(chunks: list[dict], jaccard_thresh: float = 0.80) -> tuple[list[dict], int]:
    """Drop near-duplicate chunks (common in repeated chat/OCR PDF exports)."""
    kept = []
    kept_sets: list[set[str]] = []
    exact_seen: set[str] = set()
    dropped = 0
    for c in chunks:
        norm = re.sub(r"\W+", " ", c["text"].lower()).strip()
        if norm in exact_seen:
            dropped += 1
            continue
        words = set(tokenize_kw(c["text"]))
        is_dup = False
        if len(words) >= 8:
            for prev in kept_sets:
                inter = len(words & prev)
                if inter and inter / max(len(words | prev), 1) >= jaccard_thresh:
                    is_dup = True
                    break
        if is_dup:
            dropped += 1
            continue
        exact_seen.add(norm)
        kept.append(c)
        kept_sets.append(words)
    return kept, dropped


def load_embedder(model_id: str = EMB_MODEL):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id).to(device)
    model.eval()
    print(f"[emb] loaded {model_id} on {device} in {time.perf_counter()-t0:.1f}s")
    return model, tok, device


def embed_bge(model, tok, device: str, texts: list[str], is_query: bool = False, batch_size: int = 32) -> np.ndarray:
    """CLS-pooled, L2-normalized BGE-small embeddings (recommended query prefix for retrieval)."""
    prefix = "Represent this sentence for searching relevant passages: " if is_query else ""
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = [prefix + t for t in texts[i:i + batch_size]]
            enc = tok(batch, padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
            hidden = model(**enc).last_hidden_state[:, 0]  # CLS token
            vec = torch.nn.functional.normalize(hidden, p=2, dim=-1).float().cpu().numpy()
            out.append(vec)
    return np.vstack(out).astype(np.float32)


def keyword_scores(chunks: list[dict], query: str) -> np.ndarray:
    q_terms = tokenize_kw(query)
    if not q_terms:
        return np.zeros(len(chunks), dtype=np.float32)
    doc_cnts = [Counter(tokenize_kw(c["source"].replace("_", " ") + " " + c["text"])) for c in chunks]
    n_docs = len(chunks)
    df = Counter()
    for cnt in doc_cnts:
        for t in cnt:
            df[t] += 1
    avg_len = sum(sum(c.values()) for c in doc_cnts) / max(n_docs, 1)
    scores = np.zeros(n_docs, dtype=np.float32)
    for i, cnt in enumerate(doc_cnts):
        dlen = sum(cnt.values()) or 1
        s = 0.0
        for qt in q_terms:
            tf = cnt.get(qt, 0)
            if tf:
                idf = math.log((n_docs - df[qt] + 0.5) / (df[qt] + 0.5) + 1.0)
                s += idf * (tf * 2.2) / (tf + 1.2 * (0.25 + 0.75 * dlen / avg_len))
        scores[i] = s
    mx = float(scores.max())
    return scores / mx if mx > 1e-8 else scores


def source_clean_boost(chunks: list[dict]) -> np.ndarray:
    """Gentle boost for concise, clean note files over massive noisy PDF exports."""
    counts = Counter(c["source"] for c in chunks)
    boosts = np.ones(len(chunks), dtype=np.float32)
    for i, c in enumerate(chunks):
        n = counts[c["source"]]
        is_pdf = c["source"].lower().endswith(".pdf")
        # Concise docs (<= ~20 chunks) get up to +15%; huge PDFs fade gently toward 1.0x.
        base = 1.0 + 0.15 / (1.0 + n / 25.0)
        boosts[i] = base * (0.96 if is_pdf and n > 60 else 1.0)
    return boosts


def rrf_rank(v_scores: np.ndarray, k_scores: np.ndarray, boosts: np.ndarray, k: int = 20) -> np.ndarray:
    """Reciprocal Rank Fusion (BGE semantic + BM25 lexical) with concise-note boost."""
    n = len(v_scores)
    fused = np.zeros(n, dtype=np.float32)
    for rank, idx in enumerate(np.argsort(-v_scores)):
        fused[idx] += 0.75 / (k + rank + 1)
    for rank, idx in enumerate(np.argsort(-k_scores)):
        fused[idx] += 0.25 / (k + rank + 1)
    return fused * boosts


def pick_diverse(scores: np.ndarray, chunks: list[dict], top_k: int = 3, max_per_source: int = 2) -> list[int]:
    chosen, per_src = [], Counter()
    for idx in np.argsort(-scores):
        src = chunks[int(idx)]["source"]
        if per_src[src] >= max_per_source:
            continue
        chosen.append(int(idx))
        per_src[src] += 1
        if len(chosen) >= top_k:
            break
    return chosen


def ingest_paths(paths: list[str], emb_model, emb_tok, emb_device: str, chunk_size: int = 550, overlap: int = 100):
    raw_chunks = []
    skipped = []
    for p in paths:
        if not os.path.isfile(p):
            skipped.append((p, "missing"))
            continue
        try:
            txt = extract_file(p)
            if not txt:
                skipped.append((p, "empty/scanned"))
                continue
            cs = chunk_text(txt, os.path.basename(p), chunk_size=chunk_size, overlap=overlap)
            raw_chunks.extend(cs)
            print(f"[ingest] {os.path.basename(p)}: {len(txt)} chars -> {len(cs)} chunks")
        except Exception as e:
            skipped.append((p, str(e)))
            print(f"[warn] skipped {p}: {e}")

    assert raw_chunks, "No text extracted from provided files"
    chunks, dropped = deduplicate_chunks(raw_chunks)
    print(f"[dedup] kept {len(chunks)}/{len(raw_chunks)} chunks (dropped {dropped} near-duplicates)")

    t0 = time.perf_counter()
    vecs = embed_bge(emb_model, emb_tok, emb_device, [c["text"] for c in chunks], is_query=False)
    emb_s = time.perf_counter() - t0

    os.makedirs(STORE_DIR, exist_ok=True)
    with open(REAL_CHUNKS, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    store = NVMeMemoryStore(REAL_VEC_BIN, len(chunks), EMB_DIM, l1_max_entries=2048)
    store.save_table(vecs)
    with open(REAL_META, "w", encoding="utf-8") as f:
        json.dump({"num_chunks": len(chunks), "vec_dim": EMB_DIM, "emb_model": EMB_MODEL}, f)
    print(f"[index] {len(chunks)} chunks saved to {REAL_VEC_BIN} ({os.path.getsize(REAL_VEC_BIN)/1024:.1f} KB) in {emb_s:.2f}s")
    if skipped:
        print(f"[skipped] {skipped}")
    return store, chunks


def main():
    p = argparse.ArgumentParser(description="Real-file chunking + BGE-small hybrid retrieval benchmark")
    p.add_argument("--files", nargs="+", required=True)
    p.add_argument("--chunk-size", type=int, default=550)
    p.add_argument("--overlap", type=int, default=100)
    p.add_argument("--skip-llm", action="store_true", help="Benchmark retrieval only without loading 3B LLM")
    args = p.parse_args()

    emb_model, emb_tok, emb_device = load_embedder()
    store, chunks = ingest_paths(args.files, emb_model, emb_tok, emb_device, args.chunk_size, args.overlap)
    boosts = source_clean_boost(chunks)

    ids = list(range(len(chunks)))
    store.prefetch(ids)
    mat = store.lookup(ids)  # Real unbuffered NVMe read of full chunk table

    queries = [
        ("What was the Gate 3 recall and loss for our model vs baseline?", ["0.850", "1.1358", "1.5500"]),
        ("Why did the speculative decoding idea get killed in KILLED_IDEAS?", ["9.75", "0.6 tok/s", "78"]),
        ("What are the real uncached 4KB and 64KB NVMe latencies on D: drive?", ["66.8", "186", "75.6"]),
        ("Why did Gate 3 initially have 0% recall with memory_gate in the PDF?", ["catalyst", "single token", "3-token"]),
        ("How does AI automation strategy describe workflow automation?", ["automation", "workflow", "ai"]),
    ]

    mode_hits = {"vector": 0, "keyword": 0, "hybrid": 0}
    print("\n=== REAL-FILE RETRIEVAL COMPARISON (BGE-small, Top-3 chunks) ===")
    for q, needles in queries:
        qv = embed_bge(emb_model, emb_tok, emb_device, [q], is_query=True)[0]
        v_raw = (mat @ qv) * boosts
        k_norm = keyword_scores(chunks, q) * boosts
        h_score = rrf_rank(mat @ qv, keyword_scores(chunks, q), boosts)

        for name, sc in (("vector", v_raw), ("keyword", k_norm), ("hybrid", h_score)):
            top_idx = pick_diverse(sc, chunks, top_k=3) if name == "hybrid" else np.argsort(-sc)[:3]
            joined = " ".join(chunks[i]["text"].lower() for i in top_idx)
            ok = any(nd.lower() in joined for nd in needles)
            mode_hits[name] += int(ok)
            cites = [chunks[i]["id"] for i in top_idx]
            print(f"  [{name:7s}] {'PASS' if ok else 'MISS'} | {q[:52]} -> {cites}")

    print("\n=== SCORE SUMMARY ===")
    for name, h in mode_hits.items():
        print(f"  {name:8s}: {h}/{len(queries)} ({h/len(queries)*100:.0f}%)")
    print(f"[nvme] {store.stats()}")

    if not args.skip_llm:
        import sys
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from llm_chat import load_llm, process_ram_gb

        q_demo = queries[0][0]
        qv = embed_bge(emb_model, emb_tok, emb_device, [q_demo], is_query=True)[0]
        h_score = rrf_rank(mat @ qv, keyword_scores(chunks, q_demo), boosts)
        top_idx = pick_diverse(h_score, chunks, top_k=3)
        ctx = "\n".join(f"[{chunks[i]['id']}] {chunks[i]['text']}" for i in top_idx)
        del emb_model
        torch.cuda.empty_cache()

        model, tok, _ = load_llm()
        msgs = [
            {"role": "system", "content": f"Answer concisely using only the retrieved notes:\n{ctx}"},
            {"role": "user", "content": q_demo},
        ]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = tok(prompt, return_tensors="pt").to(model.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=80, do_sample=False, pad_token_id=tok.eos_token_id)
        dt = time.perf_counter() - t0
        gen = out[0, inp.input_ids.shape[1]:]
        print(f"\n=== END-TO-END ANSWER (BGE-small Hybrid NVMe -> Qwen2.5-3B-4bit) ===")
        print(f"Q: {q_demo}")
        print(f"A: {tok.decode(gen, skip_special_tokens=True).strip()}")
        print(f"[cites] {[chunks[i]['id'] for i in top_idx]}")
        print(f"[speed={len(gen)/max(dt,1e-6):.1f} tok/s | VRAM={torch.cuda.max_memory_allocated()/(1024**3):.2f} GB | RAM={process_ram_gb():.2f} GB]")

    store.close()


if __name__ == "__main__":
    main()
