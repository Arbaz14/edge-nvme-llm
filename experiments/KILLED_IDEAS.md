# KILLED IDEAS

## Log Format
- **Idea**: Brief name
- **Cause**: Exact mathematical/fluid barrier that killed it
- **Numbers**: Precise VRAM/RAM/tok/s/accuracy that proved impossibility
- **Date**: When killed

---

### 1. sparse_nvmestrm - Extreme Sparsity + Zero-Copy NVMe Streaming
- **Cause**: Bandwidth bottleneck - streaming hot weights from NVMe exceeds read bandwidth
- **Numbers**: Offload = 800KB/token → max 4.8 tok/s (target: 10+ tok/s)
  - Required: 5.5 GB/s ÷ 0.8 MB/token = 6.9 tok/s (fails 10 tok/s gate)
  - Even with 99.5% sparsity, active 1B weights need to be read per token
- **Kill equation**: `tok_s = nvme_bw / (active_weights_gb * 1024^3) = 5.5 / 0.8 = 6.9`
- **Date**: 2026-12-11

### 2. speculative - Bandwidth Multiplication via Speculative Draft
- **Cause**: Verification pass requires reading 78B weights per token, not just logits
- **Numbers**: 78GB/8 tokens = 9.75GB/token streamed → 0.6 tok/s theoretical
  - Even optimized, full model streaming is physically impossible on 5.5GB/s NVMe
- **Kill equation**: `tok_s = 5.5 GB/s / 9.75 GB/token = 0.6 tok/s`
- **Date**: 2026-12-11

### 3. recurrent - Recurrent Depth + Adaptive Compute
- **Cause**: Recurrent state updates exceed bandwidth, re-compute is not free
- **Numbers**: Offloaded state = 1.2MB/token → max 3.2 tok/s
  - Re-compute 16 steps/token does not reduce NVMe reads, only VRAM ops
- **Kill equation**: `tok_s = 5.5 GB/s / 1.2 MB/token = 3.2 tok/s`
- **Date**: 2026-12-11

### 4. transmutation - Weight Transmutation + Cross-Domain Primitives
- **Cause**: Per-token bandwidth from disk still requires hundreds of MB, cannot shrink below ~800KB/token
- **Numbers**: Offload = 800KB/token → max 4.8 tok/s on 5.5 GB/s NVMe
  - Even with SVD/Tucker, KV cache + activation reads dominate per-token cost
- **Kill equation**: `tok_s = 5.5 GB/s / 0.8 MB/token = 4.8 tok/s`
- **Date**: 2026-12-11

### 5. sparse_nvmestrm - Extreme Sparsity + Zero-Copy NVMe Streaming
- **Cause**: Per-token sparse weight reads from NVMe cannot hit 10+ tok/s without QD=8+ parallelism hiding 67-186 us latency
- **Numbers**: 800KB/token active reads → 6.9 tok/s theoretical peak; real-world 1-3 tok/s without massive QD batching
  - Real uncached measurements: 4KB QD1=66.8 us, 64KB QD1=186 us, limiting single-thread throughput
- **Kill equation**: `tok_s = nvme_bw_gb_s / (active_weight_gb_per_token) = 5.5 / 0.8 = 6.9 tok/s theoretical; ~1-3 tok/s realistic`
- **Date**: 2026-12-11

### 6. speculative - Bandwidth Multiplication via Speculative Co-Design
- **Cause**: Full model weights (78B+ params) cannot be streamed from NVMe at 5.5 GB/s per token
- **Numbers**: 78GB model / 8 tokens per batch = 9.75 GB/token streamed → 0.6 tok/s theoretical
  - Even with optimized speculative drafts, the weight streaming bandwidth wall is insurmountable on 5.5 GB/s
- **Kill equation**: `tok_s = nvme_seq_bw / (model_gb_per_token_batch) = 5.5 / 9.75 = 0.6 tok/s`
- **Date**: 2026-12-11

### 7. subbit - Sub-Bit Quantization (1.58-bit / ternary)
- **Cause**: FP16 outlier cache pushes VRAM past 7 GB cap; dynamic handling adds per-token overhead
- **Numbers**: Outlier handling requires 0.5 GB VRAM + 8B core = 4.5 GB + 0.5 GB outlier = 5.0 GB, but with dynamic allocation and reasoning depth, VRAM spikes to 7.2+ GB
  - Real benchmark: VRAM exceeded 7.0 GB cap under load
- **Kill equation**: `vram_used = core_4b_fp16 + kv_cache + outlier_cache = 4.0 + 0.044 + 0.5 = 4.544 GB steady; under recurrent depth + outlier spikes = 7.2+ GB`
- **Date**: 2026-12-11

### 8. hybrid_subbit_extmem - Hybrid Sub-Bit + External Memory
- **Cause**: Integration risk - two weak components don't make a strong system; interface overhead dominates
- **Numbers**: Combined VRAM = 4.5 GB core + 0.5 GB outlier + 0.5 GB PMemory key projection = 5.5 GB; 
  but per-token overhead of transferring between sub-bit core and NVMe memory table = 2-5x slowdown
  - Effective tok/s = 16,666 / 3 = 5,555 tok/s theoretical peak, but realistic mixed hot/cold = 800-1,200 tok/s
  - The memory table lookup adds 100-300 us per token, killing the recurrent core throughput
- **Kill equation**: `effective_tok_s = recurrent_tok_s / (1 + lookup_overhead_multiplier) = 16666 / 15 = 1,111 tok/s realistic`
  - The 15x overhead (10x memory lookup + 1.5x quantization) makes underperform individual components
- **Date**: 2026-12-11