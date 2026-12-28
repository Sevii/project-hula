# Kestrel-38M

**Run two experts once per token. Let each reasoning step decide how to use their outputs.**

Kestrel is a **37,793,456-parameter** successor to [Trapdoor-24M](trapdoor24_concept.md) for Hula's 16 GB RTX 5070 Ti. The design targets faster training and lower decode latency at 8–16 Burrow steps. The CPU reference checks the new feed-forward block and parameter budget. Training quality and GPU speed are open questions.

## Moving expert selection before the loop

Trapdoor routes each token again after every memory read. On a packed training batch, that means repeated sorting, gathering, grouped matrix multiplies and scattering in [BurrowMicroMoEFFN](../../models/trapdoor24/model.py). At batch one it still has to select experts and evaluate different weights on every step.

Kestrel moves the sparse work outside the loop. Two specialists read the token's contextual state once and each produce a vector of 512 gate offsets. The evolving lanes choose how to mix the two vectors **after each prompt read**. On a Lua loop, for example, a token might use one pattern while retrieving the next index and a different mixture while updating the accumulator. No explicit task labels assign these roles.

```text
Every token      Prelude → Sync × 4 → h_sync → causal K,V latch

Once if R > 0    h_sync → top 2 of 32 experts → two private vectors
                 h_sync → initialize four lanes

Repeat R times   1. Read the latched K,V with the current lanes
                 2. Mix the two vectors using the updated state
                 3. Apply the offsets inside the dense SwiGLU
                 4. Write the result back to the four lanes

For predictions  Final lanes → token-wise Coda → logits
```

| Component | Specification |
|---|---|
| Front end | Tied 8,192 × 512 embedding, 2,048 context, Prelude and shared Sync SwiGLU width 1,024, Sync anchor width 64 |
| Attention | 8 query / 4 KV heads × 64, half rotary, QK RMSNorm, causal mask within each document |
| Private conditioning | 32 bias-free SwiGLU experts of width 512, two selected once, no separate shared expert |
| Recurrent computation | Original four-lane mHC, prompt retrieval at every step, one shared dense SwiGLU of width 512, eight learned gains |
| Exit | Original lane readout, token-wise Coda width 1,280 and tied output head |
| Depth | Four Sync passes. Burrow disabled for the cached prefix, 12 steps on the trigger and generated tokens by default |

The vectors are read-only and local to one position. All changing state stays in the four lanes. Skip the router and all experts at `R=0`. Always populate the latch. For generation, the **last prompt token** runs the full Burrow to predict the first answer token. With six BF16 cache banks at batch one and 2,048 tokens, persistent KV stays **12 MiB**, independent of depth. Two BF16 vectors add **2 KiB per active position** plus score metadata, or 16 MiB of vectors for 4 × 2,048 training positions. Discard them after the position finishes.

## The new block

**Once per position.** Use parameter-free RMS normalization over 512 features. Apply the balancing bias only to top-2 selection. Preserve both expert outputs separately when restoring token order. Trapdoor's current weighted sum would lose the choice between them.

```text
h           = RMS(h_sync)
s           = W_router h                                  # 512 → 32
i, j        = top2(s + balance_bias)
c₁, c₂      = tanh(RMS(E_i(h))), tanh(RMS(E_j(h)))         # each [8,64] after reshape
Δc, Δs      = c₁ − c₂, s[i] − s[j]
```

**On each Burrow iteration.** Keep Trapdoor's attention and lane scatter. Let z be its post-fetch, normalized FFN input. For each 64-channel group g, compute one mixing coefficient from the current state. The sigmoid implements an exact two-way softmax in real arithmetic.

```text
p[g]        = sigmoid(Δs + dot(z[g], Δc[g]) / 8)
offset[g]   = tanh(gain[g]) · (c₂[g] + p[g] · Δc[g])
gate, up    = split(W_gu z)                               # 512 → 1,024
update      = W_down (SiLU(gate + flatten(offset)) ⊙ up)   # 512 → 512
lanes       = original_mHC_writeback(lanes_mid, update, h_sync, controller)
```

Initialize each gain to `atanh(0.1)` so both specialists receive gradients immediately. Cache `c₂, Δc, Δs` instead of retaining three vectors. Backpropagate through both specialists and the selected scores across all steps. Update the load-balancing statistics once per active position, excluding padding and checkpoint recomputation. A useful first kernel would fuse the eight dot products, interpolation, gate addition and SwiGLU between the two dense multiplies. The control signal enters **after** the first low-precision multiply, so quantizing the projection input cannot round away the offset.

The main risk is committing too early. A rare operation discovered at step seven can only use the original pair. In the local Trapdoor 1B log, the median reported mean switch rate at depth 12 was about 26% across 175 full-batch, non-validation log rows. Test a single refresh halfway through the loop if late steps lose accuracy.

## Precision on the RTX 5070 Ti

The [5070 Ti is compute capability 12.0](https://developer.nvidia.com/cuda/gpus). [NVIDIA Transformer Engine 2.22](https://docs.nvidia.com/deeplearning/transformer-engine/support_matrix.html) lists per-tensor FP8 support and partial NVFP4 support on this architecture. It supports NVFP4 forward execution. NVFP4 training on 12.x requires disabling random Hadamard transforms and stochastic rounding. Its MXFP8 recipe is unavailable on this target. The [current Hula dependencies](../../pyproject.toml) include PyTorch and omit Transformer Engine, so keep the precision backend optional.

| Stage | First experiment | What stays wide |
|---|---|---|
| Reference | BF16 autocast, FP32 master weights and optimizer state | FP32 routing decisions, control reductions, Sinkhorn and loss |
| Training | FP8 E4M3 forward and E5M2 gradient operands for the two dense FFN multiplies in Prelude, Sync, Burrow and Coda | BF16 attention, KV, expert projections, controls, lanes and LM head. FP32 reductions |
| Prompt prefill | Native NVFP4 weights **and** activations for Prelude and Sync FFNs. Skip Burrow, Coda and logits on the cached prefix | BF16 projection outputs and residuals, FP32 accumulation |
| Batched answer generation | First try NVFP4 in the middle ten of twelve Burrow FFNs. Run steps 1 and 12 in BF16, then compare with all twelve in NVFP4 | Keep the expert vectors and gate addition in BF16 and compute p in FP32 |
| Single-stream decode | Benchmark BF16 and FP16 matrix-vector kernels first. Compare with fused NVFP4 weight unpacking into FP16 and separately with native NVFP4 × NVFP4 | Keep the faster passing path per shape. Weight unpacking with FP16 arithmetic is W4A16 |

**FP8 training.** Start with a [delayed scaling recipe](https://docs.nvidia.com/deeplearning/transformer-engine/api/common.html) using scales derived from prior updates. Freeze forward scales across the current update, collect maxima across all uses of each tied matrix, and advance the history once. Persist the history on resume. Verify the backend's behavior for shared weights. [TE's autocast API](https://docs.nvidia.com/deeplearning/transformer-engine/api/pytorch.html) warns about calling a module twice in one region with `reduce_amax=True`. For this single GPU, disable distributed amax reduction and check scale bookkeeping explicitly. Keep BF16 where a backend cannot honor the rule. Cache packed weights while the underlying weights and scales are unchanged. Recompute activation scales as needed.

**NVFP4 inference.** Use [E2M1 values, E4M3 block scales and a global FP32 scale](https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/nvfp4/nvfp4.html). Start with one scale per 16 consecutive features along K for each operand. Prepack weights once. Calibrate activation global scales per projection and loop depth on training samples, then freeze them. Each local block uses values from just one token. A fresh global maximum over the prompt or batch would let future tokens or unrelated documents change earlier predictions through rounding. Track clipping by depth, and keep calibration separate from validation.

Target [CUTLASS 79a for SM120](https://github.com/NVIDIA/cutlass/blob/main/examples/79_blackwell_geforce_gemm/79a_blackwell_geforce_nvfp4_bf16_gemm.cu) as the native W4A4 reference, with BF16 output. Probe the installed toolkit, loaded cuBLASLt and PyTorch runtime on `popos`. In particular, [NVIDIA documents a tensor-scale bug in CUDA 13.2 Update 1](https://docs.nvidia.com/cuda/archive/13.3.0/cuda-toolkit-release-notes/index.html#cublas-release-13-2-update-1) and a cuBLAS 13.4.1 patch. Test with non-unit scales before timing. Keep the one-time expert dispatch on BF16 grouped matrix multiplies for v1. Its top-2, width-512 output pair requires a new decode path since the existing Trapdoor kernel sums width-256 experts.

| Dense forward GEMM | M | N | K |
|---|---:|---:|---:|
| Prelude or Sync gate + up | active rows | 2,048 | 512 |
| Prelude or Sync down | active rows | 512 | 1,024 |
| Burrow gate + up | active rows | 1,024 | 512 |
| Burrow down | active rows | 512 | 512 |
| Coda gate + up | active rows | 2,560 | 512 |
| Coda down | active rows | 512 | 1,280 |

Measure M = 1, 8, 32, 128, 512, 2,048 and 8,192, including any padding, activation packing, scale layout conversion, and output casting. Skip unsupported kernels. Select the backend by end-to-end latency for each bucket. Pin the arithmetic format per layer and depth for parity tests. If switching formats across batch sizes changes outputs, report those schedules as distinct inference configurations.

The dense FFNs contain 5,898,240 unique weights. BF16 uses 11.25 MiB. Packed NVFP4 plus a byte per 16 weights uses **3.16 MiB** before global scales, alignment and workspace. The 32 specialists alone hold 48 MiB in BF16. Compressing those to 13.5 MiB is a separate, later experiment because only two execute per token. These are weight sizes, independent of throughput and training peak VRAM.

## Compute budget

| Component | Unique parameters | Active per token |
|---|---:|---|
| Trapdoor with its entire MoE and router removed | 11,824,808 | Includes the unchanged attention, mHC, embeddings, front end and readout |
| Router, 512 × 32 | 16,384 | Once when R > 0 |
| 32 specialists, 3 × 512 × 512 each | 25,165,824 | 1,572,864 once when R > 0 |
| Recurrent SwiGLU and eight gains | 786,440 | 786,440 each iteration |
| **Total** | **37,793,456** | **1,589,248 setup + 1,363,308 per iteration** for Burrow including its attention projections, norms and controller |

Using [Hula's training estimator](../../models/trapdoor24/config.py), Trapdoor touches 1,789,284 active parameters per Burrow iteration. Kestrel recovers its setup cost at **four iterations**. The right-hand columns include the shared front end, attention work at T = 2,048, Coda and tied output projection. Both columns use the same dense-equivalent arithmetic convention. The estimator omits routing overhead, code mixing, most elementwise operations and casts.

| Burrow depth | Reduction in Burrow parameter uses | Trapdoor training MFLOP/token | Kestrel training MFLOP/token |
|---:|---:|---:|---:|
| 1 | −65.01% | 160.22 | 167.20 |
| 4 | 1.60% | 211.30 | 210.62 |
| 8 | 12.70% | 279.41 | 268.50 |
| 12 | **16.41%** | **347.52** | **326.39** |
| 16 | 18.26% | 415.63 | 384.27 |

At 12 iterations the whole-model reduction is **6.08%**. The potential extra win comes from removing 11 dispatches and accelerating regular dense multiplies. Attention still runs 12 times. A profiler showing that attention or lane updates dominate would weaken the speed case.

Run the [CPU reference](../../scripts/check_kestrel38.py) from the repository root with `uv run --no-sync python -m scripts.check_kestrel38`. It instantiates Trapdoor to check the retained parameter count, tests the interpolation against a two-way softmax, checks invariance to exchanging both vectors with their scores, and verifies gradients through two uses of the same pair.

The script also simulates 1D NVFP4 rounding on both inputs to the 512 → 1,024 projection. It checks ties, zero blocks, non-unit scales and isolation from outliers in other rows. It multiplies the dequantized values in FP32 on CPU. Native packed layout, GPU throughput and model accuracy remain untested.

## Pilot and decision criteria

1. **Isolate architecture.** Train Trapdoor and Kestrel from scratch for the same 100M tokens in BF16 using the existing 0.1-scale WSD schedule, tokenizer, data order and sampled depths. Match the baseline's optimization settings and prepack its fused gate/up weights too. Use the same 5-family Loop-Fuel continuation on both. Copying the old MoE weights directly would change their meaning.
2. **Test the mechanism.** At the same Kestrel checkpoint freeze p at its first-step value, then force p = 0.5. Measure changes in paired accuracy by reasoning depth. Log expert balance, gain magnitudes, and mean change in p across steps. If conditioning contributes little, train a control with only the shared width-512 FFN. If deep examples regress, compare a single mid-loop expert refresh against using the initial pair throughout.
3. **Isolate precision.** Repeat the Kestrel pilot in FP8 with the same seed and samples. Compare NVFP4 inference against BF16 using identical weights. Check per-depth output error and router agreement, packed document isolation, prefix outliers, full versus cached logits and greedy continuations. Compare native matrix outputs with unpacked, dequantized reference operands before comparing to unquantized predictions.
4. **Time complete workloads on the 5070 Ti.** Follow the [Trapdoor bench](../../models/trapdoor24/bench.py) memory gate at depth 16. Warm up, then time 20 full optimizer updates at 65,536 tokens/update, microbatches 2 and 4, ≤12 GiB peak reserved and ≥2 GiB free. Report real tokens/s and repeat at depth 12. Measure 512- and 2,048-token prompt lengths, time to first token, and p50/p95 decode latency at batch 1 and 32. Reserve room for generation within the context or measure just the trigger at 2,048.
5. **Choose by measured gains.** Proposed targets are ≥15% more training tokens/s or ≥15% lower batch-one decode latency versus optimized Trapdoor at R = 12. Require Kestrel to stay within 0.03 nats/token on held-out text and within 2 percentage points on mean paired Loop-Fuel accuracy, with separate inspection of pointer chasing, Lua execution and PrOntoQA. Repeat close calls across seeds and report paired intervals. Keep each precision path only if it improves its target workload over BF16 Kestrel at comparable quality. Leave the sealed evaluation splits untouched.
