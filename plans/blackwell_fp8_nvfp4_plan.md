# Blackwell (RTX 5070 Ti / SM120) FP8 & NVFP4 Precision Plan

Shared low-precision roadmap for Hula's dense-FFN stages (`Prelude`, `Sync`, `Coda`, and dense Burrow FFNs such as [Kestrel-25M](../docs/model_concepts/kestrel25_concept.md)). Keep all low-precision backends optional—[pyproject.toml](../pyproject.toml) currently ships PyTorch without Transformer Engine—and gate every stage behind measured end-to-end speedups over compiled BF16 on `popos`.

## 1. SM120 capability baseline

The [RTX 5070 Ti is compute capability 12.0](https://developer.nvidia.com/cuda/gpus) (`48 MiB` L2, `896 GB/s` HBM, `16 GB` VRAM). Per [NVIDIA Transformer Engine 2.22](https://docs.nvidia.com/deeplearning/transformer-engine/support_matrix.html):
- **FP8:** Per-tensor FP8 (`E4M3` forward, `E5M2` gradients) is supported on SM120. MXFP8 is unavailable on this target.
- **NVFP4:** Forward execution (`E2M1` values, `E4M3` per-16-along-K block scales, global FP32 scale) is supported. NVFP4 training on 12.x requires disabling random Hadamard transforms and stochastic rounding, so start with **NVFP4 inference only**.
- **Toolkit check on `popos`:** Probe installed CUDA, cuBLASLt, and PyTorch before benchmarking. [CUDA 13.2 Update 1 documents a cuBLASLt tensor-scale bug](https://docs.nvidia.com/cuda/archive/13.3.0/cuda-toolkit-release-notes/index.html#cublas-release-13-2-update-1) patched in cuBLAS 13.4.1—always run a non-unit scale numerical parity check before trusting timings.

## 2. Target stages and what stays wide

| Workload | First experiment | What stays BF16 / FP32 | Key caveat on 25M–38M Hula models |
|---|---|---|---|
| Reference | BF16 autocast, FP32 master weights & optimizer | FP32 routing, control reductions, Sinkhorn, loss | Baseline for all accuracy & speed gates |
| Training (FP8) | Per-tensor FP8 (`E4M3` fwd / `E5M2` bwd) for dense FFN GEMMs (`Prelude`, `Sync`, `Burrow`, `Coda`) | BF16 attention, KV, specialists, mHC, FiLM, LM head; FP32 reductions | Small `K = 512` GEMMs (`M = 4096/8192`) can be overhead-bound—microbenchmark vs BF16 before wiring full training |
| Prompt prefill (NVFP4) | Native W4A4 NVFP4 (`CUTLASS 79a`) for `Prelude` and `Sync` FFNs; skip Burrow, Coda, and logits on cached prefix | BF16 outputs & residuals, FP32 accumulation | Best W4A4 fit: `M = 512..2,048` amortizes 128-row scale swizzling |
| Batched decode (`M ≥ 128`, NVFP4) | NVFP4 on middle Burrow steps (`2..R−1`, keeping step `1` and `R` in BF16 first), then compare against all `R` steps | BF16 specialist basis, FiLM, SwiGLU; FP32 softmax `p` | Quantized `W_gu` runs *before* Kestrel's FiLM block, so input rounding cannot erase control signals |
| Single-stream / tiny-batch decode (`M = 1..32`) | **CUDA Graphs + BF16/FP16 GEMV first**; then compare fused W4A16 weight unpacking on **specialists / LM head** vs W4A4 | Same | At `B = 1`, Kestrel's `1.5 MiB` dense Burrow FFN is already L2-resident; `7.79 ms/tok` eager decode is >90% launch overhead, and CUTLASS 79a `M`-padding wastes >90% of tiles at `M = 1..8` |

## 3. Looped-model FP8 training rules

Looped transformers (`Sync × 4`, `Burrow × 12..16`) reuse the **same weight matrices** across multiple iterations whose activation and gradient dynamic ranges can differ significantly from step 1 to step 16.

1. **Per-depth activation & gradient scales, shared weight scale:** Do **not** collapse all 12–16 Burrow iterations into a single activation amax buffer, or the largest-magnitude step will underflow quieter steps. Maintain **one delayed weight amax per shared matrix** and **one delayed activation/dgrad amax per `(projection, loop_depth)`** (only `16` FP32 scalars per projection).
2. **Delayed scaling update rule:** Freeze forward scales across the current optimizer step, collect maxima across all microbatches (and across all uses of each shared weight), and advance the amax history once at `optimizer.step()`. Persist amax histories in checkpoints for deterministic resume.
3. **Single-GPU TE hygiene:** [TE's autocast API](https://docs.nvidia.com/deeplearning/transformer-engine/api/pytorch.html) warns against reusing a module multiple times inside one region with `reduce_amax=True`. Disable distributed amax reduction on single-GPU `popos`, verify shared-weight scale bookkeeping explicitly with a unit test, and keep BF16 wherever a backend cannot honor per-depth activation scales.

## 4. NVFP4 inference rules

1. **Block format:** [E2M1 values, E4M3 scales per 16 consecutive features along K, and a frozen FP32 global scale](https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/nvfp4/nvfp4.html). Reference kernel: [CUTLASS 79a for SM120](https://github.com/NVIDIA/cutlass/blob/main/examples/79_blackwell_geforce_gemm/79a_blackwell_geforce_nvfp4_bf16_gemm.cu) (BF16 output).
2. **Causal & document-isolated calibration:** Prepack weights once. Calibrate activation global scales **per `(projection, loop_depth)`** on a held-out calibration slice of training data (strictly disjoint from validation/test), then freeze them. Never recompute dynamic per-batch or per-prompt global maxima at inference—doing so lets future tokens or other packed documents alter earlier logits through rounding. Track clipping rates by loop depth.
3. **Where weight compression actually pays off (Kestrel-25M):**
   - All dense FFNs (`Prelude`, `Sync`, `Burrow`, `Coda`): `5,898,240` weights = `11.25 MiB` BF16 → **`3.16 MiB`** NVFP4 (before global scales, alignment, and workspace).
   - 32 width-256 specialists: `12,582,912` weights = `24.00 MiB` BF16 → **`6.75 MiB`** NVFP4 (in `E = 64` / 38M: `48.0 MiB` → `13.5 MiB`).
   - Tied embedding / LM head (`8,192 × 512`): `8.00 MiB` BF16.
   - For `M ≥ 128` (prefill / batched decode), start with the dense FFNs (`W4A4`). For `B = 1` decode (only *after* CUDA Graphs confirm memory bandwidth is actually the bottleneck), prioritize `W4A16` on the specialists and LM head rather than the already-L2-resident `1.5 MiB` dense Burrow FFN.

## 5. Benchmark matrix & parity gates

Benchmark end-to-end latency (including padding, activation packing, scale-factor swizzle, and output cast) across `M ∈ {1, 8, 32, 128, 512, 2048, 8192}` for all dense FFN shapes:

| Dense forward GEMM | `N` | `K` |
|---|---:|---:|
| Prelude / Sync `w_gate + w_up` | 2,048 | 512 |
| Prelude / Sync `w_down` | 512 | 1,024 |
| Burrow `w_gate + w_up` | 1,024 | 512 |
| Burrow `w_down` | 512 | 512 |
| Coda `w_gate + w_up` | 2,560 | 512 |
| Coda `w_down` | 512 | 1,280 |

**Mandatory verification before adoption:**
1. **Numerical oracle parity:** Compare native CUDA NVFP4 matmul outputs against unpacked, CPU/FP32-dequantized operands (matching `nvfp4_roundtrip` in [check_kestrel25.py](../scripts/check_kestrel25.py)) with non-unit scales, ties-to-even, zero blocks, and cross-row outlier sentinels.
2. **Model-level parity:** On identical weights, report per-depth hidden-state error, router `top-4` agreement, packed-document isolation, full-vs-cached logit parity, and greedy continuation match against BF16. Pin the arithmetic format per layer and depth—if switching formats across batch-size buckets changes outputs, report each schedule as a distinct inference configuration.
3. **Speed & quality gate:** Keep a precision path only if it delivers measurable end-to-end speedup on its target workload over compiled/CUDA-graphed BF16 without degrading held-out loss or Loop-Fuel paired accuracy.
