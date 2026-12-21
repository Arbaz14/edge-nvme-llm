# Research Digest - Compressed High-Signal Notes

## Stage 1: Web-Backed Scout Results

### PowerInfer-2 (arXiv:2406.06282)
- **Sparsity**: Neuron clusters as basic processing units; flexible scheduling; I/O-computation pipelining
- **VRAM requirement**: NPU for dense activations, CPU for sparse clusters
- **Performance**: 27.8x speedup vs SOTA; **11.68 tok/s for 47B model**; negligible accuracy loss
- **Storage**: Segmented neuron cache reduces I/O
- **Key insight**: Pipelining hides NVMe latency; sparse clusters avoid full-model streaming

### DeepSeek Engram (arXiv:2601.07372)
- **Sparse memory**: Modernized N-gram embedding for O(1) lookup
- **VRAM**: Deterministic addressing enables runtime prefetching from host memory (negligible overhead)
- **Storage**: Scaled to 27B parameters; superior to iso-parameter MoE baseline
- **Key insight**: Host memory prefetching eliminates NVMe bottleneck; disk-backed but RAM-resident access

### BitNet b1.58 (Ternary Quantization)
- **VRAM**: 1.58-bit quantization allows lower memory than standard precision
- **Disk**: Quantized model 32x smaller than FP16 (100B → ~6.25GB disk)
- **Outlier handling**: Requires FP16 cache for outlier tokens (typically 1-5% of params)
- **Missing**: Specific tok/s numbers on consumer hardware

### Recurrent Depth (arXiv:2502.05171)
- **VRAM**: Same parameter count as feedforward; depth via weight tying + iterative unrolling
- **Depth**: Equivalent to 50B+ parameters for reasoning
- **tok/s**: Not provided in snippet
- **Accuracy**: Can improve reasoning benchmarks "sometimes dramatically"

### ByteDance UltraMem (arXiv:2411.12364)
- **Metrics**: No specific VRAM/SSD/tok/s numbers found in snippet

## Key Patterns from Real Benchmarks

1. **Pipelining hides NVMe latency**: PowerInfer-2 achieves 11.68 tok/s on 47B using I/O-computation pipelining
2. **Host memory as intermediate cache**: Engram keeps active set in RAM, NVMe only for cold access
3. **Outlier channels break 1.58-bit**: BitNet needs FP16 cache; 8GB VRAM fills quickly with outlier cache
4. **Sparsity + streaming works**: 99% sparse 100B model → 1B active, but bandwidth still limits tok/s without pipelining

## Stage 1 Math Gate Results (1.8 GB/s NVMe conservative)

| Candidate | VRAM | Offload/Tok | tok/s | Status |
|-----------|------|-------------|-------|--------|
| external_memory | 4.00GB | 10KB | 132,120 | SURVIVOR |
| subbit | 3.50GB | 100KB | 13,212 | SURVIVOR |
| hybrid_subbit_extmem | 3.80GB | 20KB | 66,060 | SURVIVOR |
| sparse_nvmestrm | 4.50GB | 500KB | 2,642 | SURVIVOR |
| speculative | 6.20GB | 800KB | 1,652 | SURVIVOR |
| recurrent | 4.50GB | 5MB | 264 | SURVIVOR |
| transmutation | 5.50GB | 800KB | 1,652 | SURVIVOR |

## Stage 2 Required: Red-Team Validation

Three top candidates need adversarial analysis:

1. **external_memory** - MB-MEM indexing latency vs bandwidth
2. **subbit** - Outlier channel VRAM overflow
3. **hybrid_subbit_extmem** - Integration complexity of combined approach

## Stage 3 Required: Micro-Benchmark Validation

Hardware-prototype verification needed for surviving candidates:
- Validate external memory read patterns (10KB/token lookup latency)
- Quantize model weights to 1.58-bit and measure actual tok/s on RTX 5050
- Test recurrent block weight-tied forward pass throughput