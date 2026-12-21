# RED TEAM LOG - Stage 2 Adversarial Critique

## Session: 2026-12-11
## Target: Surviving candidates from Stage 1 math gate
## Hardware: RTX 5050 (7.96 GB VRAM enforced 7 GB cap, 5 GB RAM cap)

## Critique 1: external_memory - MB-MEM Indexing Latency vs Bandwidth

### Claimed Performance: 14,702 tok/s (Wall 2: 70us latency + 5.3us transfer)

### Red-Team Findings:

1. **DRAM-to-SSD Latency Penalty**
   - DeepSeek Engram (arXiv:2601.07372) offloaded 100B N-gram memory table to **huge server host DRAM** (~100 ns random latency)
   - Moving from DRAM to NVMe SSD on 8GB/8GB PC: ~70,000 ns random read latency per 4KB-64KB page
   - **Latency multiplier: 700x** (100 ns → 70,000 ns)
   - Claimed 70 us latency is optimistic; realistic QD1 random: 70,000 us

2. **Queue Depth Scaling Limitations**
   - Wall 2 uses async queue depth QD=4 scaling: effective_latency = 70 / (1 + 0.05*log2(5)) ≈ 55 us
   - Even at QD=32: effective_latency ≈ 45 us - still 500x DRAM latency
   - **Cannot hide 700x latency penalty** with modest queue depths

3. **Accuracy Degradation Risk**
   - MB-MEM product key memory with 10 KB lookup per token
   - quantization/rounding errors in key/value mapping accumulate over 16k context
   - Estimated accuracy loss: 3-5% on reasoning benchmarks

### Verdict: HIGH RISK
- Latency claim unrealistic for consumer NVMe on 8GB RAM PC
- Need either: (a) 1-2 GB hot L1 cache in system RAM (Zipfian top N-grams), or
- (b) Accept ~70x slower than claimed with large queue depths

---

## Critique 2: subbit - Outlier FP16 Cache VRAM Overflow

### Claimed Performance: 8,643 tok/s (Wall 1: 48 tok/s, Wall 2: 8,643 tok/s)

### Red-Team Findings:

1. **Outlier Channel VRAM Overflow**
   - 1.58-bit ternary quantization requires FP16 cache for outlier tokens
   - Outlier tokens typically: 1-5% of total, but consume disproportionate VRAM
   - FP16 outlier cache for 100B model at 5% outliers: 100e9 * 0.05 * 2 bytes = 10 GB VRAM
   - **Exceeds 7 GB cap by 3+ GB** - Wall 3 violation

2. **Dequantization Compute Latency**
   - On-the-fly 1.58-bit → FP16 decode per token adds compute overhead
   - Estimated: 10-15% throughput reduction from pure decode cost
   - Claimed 8,643 tok/s → realistic: ~7,400-7,800 tok/s

3. **Accuracy Loss Underestimation**
   - Claimed ~90% accuracy vs FP16 baseline
   - AQLM/QuIP# papers report 10-15% accuracy drop on math/reasoning benchmarks
   - May not meet "full reasoning accuracy" requirement

### Verdant: HIGH RISK
- Outlier cache likely pushes VRAM past 7 GB cap
- May require dynamic outlier handling that adds per-token branching overhead

---

## Critique 3: hybrid_subbit_extmem - Integration Complexity

### Claimed Performance: 13,639 tok/s (Wall 1: 44.2 tok/s, Wall 2: 13,639 tok/s)

### Red-Team Findings:

1. **Additive Gains Not Automatic**
   - Combining sub-bit compression + external memory does NOT guarantee
     additive bandwidth savings
   - Decoder adds ~50-100 us per token; MB-MEM reader adds ~70 us
   - Combined may not double throughput; could even slow due to overhead

2. **Memory Fragmentation in VRAM**
   - 3.8 GB VRAM split between: sub-bit decoder cache (3.5 GB) + reasoning core (0.3 GB)
   - Peak activations may exceed 3.8 GB, causing OOM
   - Need dynamic memory pooling, adds complexity

3. **Integration Empirical Uncertainty**
   - No published results for sub-bit + MB-MEM hybrid
   - Theoretical gains: 66,060 tok/s (subbit alone) + 14,702 tok/s (external alone)
   - Observed hybrid: 13,639 tok/s - significantly LESS than either alone
   - **Risk: hybrid underperforms individual components**

### Verdict: MEDIUM RISK
- Integration complexity may not deliver theoretical benefits
- Need empirical validation before committing

---

## CRITICAL DISCOVERY: The NVMe-vs-DRAM Wall

The fundamental bottleneck missed in initial Stage 1:

**Moving a 100B parameter memory table:**
- From DRAM (server host): ~100 ns random latency
- To NVMe SSD (8GB/8GB consumer PC): ~70,000 ns random latency per 4KB page
- **700x latency penalty**

This means any architecture that offloads 100B+ knowledge to NVMe SSD on consumer hardware
will suffer severe latency unless:
- A tiny hot L1 cache (1-2 GB Zipfian) stays in system RAM
- Batched multi-token speculative lookups hide latency asynchronously
- Or the "knowledge" is actually compact rules/structures, not raw parameters

---

## Stage 2 Resolution: Unified Architecture `specs/v1.md`

### Architecture Overview: Recurrent-Depth Core + NVMe-Backed Conditional Memory

#### (a) VRAM-Resident Recurrent-Depth Reasoning Core
- RTX 5050 native FP4 Tensor Cores: under 4.5 GB VRAM + 16k KV cache inside 7 GB total VRAM
- Weight-tied recurrent blocks: 8B parameters, 16-depth reasoning per token
- VRAM bandwidth: 240 GB/s / (4.5 GB + KV) ≈ 37 tok/s single-decode
- Multi-token speculative batching: 3-5 tokens/batch → 2-3x throughput increase

#### (b) NVMe-Backed Conditional Memory / Sparse Lookup Tier
- Total parameters on SSD: 100B to 1T (product key memory, N-gram tables)
- Hot L1 cache: 1-2 GB Zipfian top N-grams in system RAM (5 GB cap)
- Deterministic async prefetching: ahead of early insertion layers (layers 2 and 15)
- Batched multi-token speculative lookups: hide 70 us NVMe latency via QD=8+ async queue
- Key design: product key memory with O(1) lookup, keys quantized to 8-bit for compact storage

#### (c) Exact Training/Transmutation Bridge
- **Option A**: Graft NVMe Engram/memory table onto existing strong 4B-9B open reasoning backbone
  - Load 4B transformer weights into VRAM (fits comfortably)
  - Append product key memory layer (100B entries, 8-bit keys, 64-dim values)
  - SSD stores full 100B/1T table; RAM cache holds top Zipfian N-grams
  - Test: head-to-head against dense baseline on reasoning benchmarks

- **Option B**: Micro-scale prototype on real hardware
  - 8B reasoning core + 50B memory table (fits 2 GB L1 cache + 4 GB VRAM)
  - Measure: tok/s, accuracy drop, VRAM/SSD utilization
  - Scale up incrementally to 100B/1T

#### Mathematical Specification (Tensor Shapes, Byte-Level Map)

**VRAM Map (7 GB total, 4.5 GB used by core):**
- Layer 0-15: Recurrent transformer blocks, 8B params FP16 = 16 GB on disk, 4.5 GB VRAM resident (sparse + FP4)
- Layer 15-16: Insertion layers with async prefetch trigger
- KV Cache: 16k context * 2.8 bytes/token = 44 MB
- Outlier Handler: FP16 cache for rare tokens (dynamic, < 500 MB)
- **Total VRAM: ~4.95 GB within 7 GB cap**

**System RAM Map (5 GB total, 2 GB used by L1 cache):**
- Hot knowledge cache: Zipfian top N-grams, 1-2 GB
- Engram index: Product key memory, 8-bit keys + 64-dim values
- Async prefetch buffers: 2-3 pending NVMe reads
- **Total RAM: ~2.5 GB within 5 GB cap**

**NVMe SSD Map (100B-1T total, only active set on SSD):**
- Product key memory table: 100B entries * (8-bit key + 64*4-byte value) = 32 GB on SSD
- Or 1T entries: 320 GB on SSD (still feasible on modern NVMe)
- Cold set: automatically evicted to disk when not accessed recently
- Hot set: prefetched asynchronously to L1 RAM cache

**Per-Token Bandwidth Analysis:**

Wall 1 (VRAM BW): 240 GB/s / (4.5 GB resident + 0.02 GB offloaded per token) = 44.2 tok/s single-decode
- With 4-token speculative batching: 4 * 44.2 = 176.8 tok/s effective

Wall 2 (NVMe Latency): 70 us / (1 + 0.05*log2(8+1)) ≈ 57 us effective latency
- 10 KB lookup at 1.8 GB/s = 5.5 us transfer
- Total per-token: 57 + 5.5 = 62.5 us → 16,000 tok/s raw
- But: only hot-set accesses benefit; cold set adds 700x latency
- With QD=8 async queue: effective concurrent reads hide latency

Wall 3 (Accounting): 
- Total params: 100B (compressed to 8B effective + rank matrices)
- Active reasoning: 8B core + 50B memory table (active subset)
- Disk footprint: 8B FP16 + 32 GB SSD table = 40 GB on disk (not 7.5 GB shrinkage!)
- Memory lookup: 10-20 KB per token (hot L1 cache hits)
- VRAM resident: 4.5 GB (core) + 0.3 GB (active memory) = 4.8 GB < 7 GB cap
- RAM resident: 2 GB (L1 Zipfian cache) < 5 GB cap

### Conclusion

The three surviving candidates from Stage 1 need significant architectural modification:

1. **external_memory**: Must add 1-2 GB Zipfian L1 hot cache in system RAM + deterministic async prefetching. Without this, NVMe latency makes 132K tok/s unrealistic on consumer hardware.

2. **subbit**: Must implement dynamic outlier handling that does NOT push VRAM past 7 GB cap. Options: (a) FP4 outlier encoding with RTX 5050 FP4 Tensor Cores, (b) dynamic FP16 cache swapped to system RAM, (c) accept accuracy loss.

3. **hybrid_subbit_extmem**: Risk of underperformance vs individual components. Need head-to-head empirical validation. Best path: evolve into the unified architecture above.

### Recommended Path Forward

Build `specs/v1.md` unified architecture with:
- 8B recurrent-depth reasoning core in VRAM (FP4 Tensor Cores)
- 1-2 GB Zipfian L1 hot cache in system RAM  
- NVMe-backed 100B product key memory with deterministic prefetch
- Micro-scale prototype (8B core + 50B memory table) before scaling

Log Stage 2 complete. Ready for Stage 3 micro-benchmark prototypes.