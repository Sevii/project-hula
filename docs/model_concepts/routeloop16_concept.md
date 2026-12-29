# Shrew-16M (`shrew16` / RouteLoop-16M): Tiny Heavily-Looped Micro-MoE

**Codename:** `Shrew-16M` (`arch="shrew16"`, `models/shrew16/`, `runs/shrew16/`)  
**Version:** 0.1 · **Date:** 23 December 2026 · **Status:** implemented, untrained research model  
**Exact size:** **16,617,216** trainable parameters (`31.7 MiB` BF16 total; `20.7 MiB` BF16 shared core; `2.66M` active params/loop)

## 1. Concept and claim to test

Empirical results from [Loop30](loop30_results.md) show that a dense shared-weight looped core can beat a FLOP-matched 1-pass control on OOD state-tracking and long-range context integration while losing on raw language-modeling and code loss because repeated passes fight over the same MLP capacity. Controlled sparse-looping literature (MoEUT, SMELT, MiMiMo; see [looped_transformers_report.md](../papers/looped_transformers_report.md)) points to sparse routing as the cleanest way to separate stored capacity from reusable depth.

**RouteLoop-16M** tests heavy recurrence (`4–8` loops in training, extrapolating to `12–16` at inference) inside a genuinely tiny **`16.6M`** model by looping a **2-block fine-grained MoE core** (`1` shared + `16` routed SwiGLU micro-experts, top-`2` active) anchored to the prelude representation via a bounded convex gate. On every loop, the router sees both the normalized state and the accumulated state delta $h - e$, letting a token dynamically invoke different micro-experts across depth without hard-coded loop-index embeddings.

Two central claims are tested:
1. **Cross-loop routing beats dense sharing:** At matched stored parameters (`16.6M`) and matched GPU-hours, does dynamic re-routing across `6–8` loops recover raw LM/code loss while improving algorithmic depth over a dense looped core?
2. **Dynamic re-routing does real work:** Does freezing each token's loop-1 expert selection across all later loops measurably hurt loss and multi-hop exact match?

## 2. Architecture

| Component | Specification |
| --- | --- |
| Layout | **1 dense Prelude block → 2 shared MoE Core blocks × $R$ loops → 1 dense Coda block** (`4` distinct blocks; `2R + 2` executed blocks) |
| Hidden width | **384** |
| Attention | GQA: **6 query heads / 2 KV heads**, head dimension **64** (`kv_dim = 128`) |
| Dense Prelude & Coda FFN | SwiGLU, intermediate width **768** (`2× d`) |
| Core MoE FFN (per core block) | **1 always-on shared micro-expert** (`f_e = 256`) + **16 routed micro-experts** (`f_e = 256`, **top-2** active) → active SwiGLU width **768** per block |
| Delta Router (per core block) | Bias-free linear **`768 → 16`** on `concat(RMSNorm_moe(h), RMS(h - e))`, plus 16 non-gradient FP32 load-balance bias buffers `b_bal` |
| Convex Anchor Gate (shared) | Factored MLP **`768 → 64 → 384`** (SiLU, bias only on `384` output) |
| Vocabulary / context | **8,192-token** byte-level BPE (reuses existing Loop30/ProbeLoop tokenizer); tied embedding/output matrix; **2,048-token** primary context (4,096 supported) |
| Position / normalization | RoPE base **10,000** (same token positions across loops); Pre-RMSNorm (`eps = 1e-6`), two learned scales per distinct block + final RMSNorm |
| Parameter conventions | Bias-free attention/MLP/router projections; dropout **0**; core weights and norms shared across loops |
| Execution depth | Train with stochastic $R \in \{2, 4, 6, 8\}$ (after $R \in \{1, 2, 4\}$ warmup); primary eval at **$R = 6$** (`14` blocks); test-time depth sweep $R \in \{1, 2, 4, 6, 8, 12, 16\}$ |

## 3. Exact loop dynamics

Define parameter-free RMS normalization in FP32 along the feature dimension:

```text
RMS(v) = v / sqrt(mean(v^2) + 1e-6)
```

Let `e = Prelude(x)` and initialize `h_0 = e`. For each loop `r = 1, ..., R`:

### 3.1 Bounded convex input anchor (between loops)

```text
u_h   = RMS(h_{r-1})
u_e   = RMS(e)
gamma = sigmoid(W_up(silu(W_down(concat(u_h, u_e)))) + b_gamma)   # in (0, 1)^384
h     = (1 - gamma) * h_{r-1} + gamma * e
```

- Initialize `W_down ~ N(0, 0.02)`, `W_up = 0`, `b_gamma = -2.1972` (`gamma = 0.10` at step 0).
- At `r = 1`, `h_0 = e` implies `h = e` identically.
- Because `gamma` is bounded in `(0, 1)^384`, the anchor is a convex combination of recurrent state and prelude input: hidden norms cannot explode across deep loops, while individual channels can either retain working memory (`gamma_i -> 0`) or refresh from the token input (`gamma_i -> 1`).

### 3.2 Shared core blocks (`c0`, then `c1`)

For each core block `c` in `(c0, c1)`:

```text
# Causal self-attention branch
z_a = RMSNorm_attn(h)
h   = h + Attention(z_a, causal_mask, original_token_positions)

# Delta-conditioned micro-MoE FFN branch
z_m   = RMSNorm_moe(h)
delta = RMS(h - e)                                     # finite (0) when h == e
s     = W_router(concat(z_m, delta))                   # [16] raw logits
idx   = Top2(s + b_bal)                                # load-balanced selection
w     = softmax(s[idx])                                # un-biased routing weights
h     = h + SwiGLU_shared(z_m) + sum_{k in idx} w_k * SwiGLU_k(z_m)
```

After loop `R`:

```text
h_out  = Coda(h_R)
logits = RMSNorm_final(h_out) @ embedding_weight.T
```

**Why delta-conditioned routing?** Because the router takes `concat(z_m, RMS(h - e))` instead of a learned loop-index embedding, the core is a **stationary dynamical operator** that extrapolates cleanly to unseen test-time depths (`R = 12, 16`), while still distinguishing loop 1 (`h - e` tiny) from later refinement loops (`h - e` large).

**Aux-loss-free pooled load balancing:** `b_bal` is a non-gradient FP32 buffer of shape `[16]` per core block, initialized to `0`. After each optimizer update, compute each expert's selection fraction `f_i` **pooled across all tokens and all loops** in the update (`target = 1/16 = 0.0625`), then update:

```text
b_bal[i] = clamp(b_bal[i] + eta_bal * sign(0.0625 - f_i), -2.0, 2.0)
```

with `eta_bal = 1e-3`, linearly decayed to `0` over the final 10% of training. Pooling across loops prevents dead experts globally **without** forcing uniform routing within every individual loop — allowing experts to specialize by loop depth.

**Initialization:** Standard projections and tied embeddings `N(0, 0.02)`; residual output projections (`W_o`, dense `W_down`, shared and routed `W_down`) scaled to `0.02 / sqrt(36)` (matching 18 executed blocks / 36 branches at `R = 8`); RMSNorm scales initialized to `1`.

## 4. Causality and KV cache contract

- **Primary contract (pass-by-pass causal KV):** During loop `r`, core blocks `c0` and `c1` run standard causal self-attention over all tokens `j <= t` at loop `r`. This runs directly on fused FlashAttention/SDPA with zero custom masks during training and permits full cross-token iterative message passing on every pass.
- **KV cache footprint (BF16, batch 1):** Each logical block caches `2 (K,V) × 2 heads × 64 dim × 2 bytes = 512 bytes/token` (`0.5 KiB/tok`).
  - `T = 2,048`, `R = 6` (`14` logical blocks): **`14.0 MiB`**
  - `T = 4,096`, `R = 8` (`18` logical blocks): **`36.0 MiB`**
  - `T = 4,096`, `R = 12` (`26` logical blocks): **`52.0 MiB`**
- **Built-in $O(1)$-KV ablation toggle (Loop-1 Shared KV):** Because `c0, c1` share projection weights across loops, toggling loops `r >= 2` to attend against cached Loop-1 keys/values reduces core KV storage to `2.0 MiB` at `T = 2,048` (`4.0 MiB` at `T = 4,096`) independent of `R`. Evaluate both policies to measure the quality cost of $O(1)$ loop caching.

## 5. Exact parameter budget and active compute

| Component | Shape / Calculation | Parameters |
| --- | --- | ---: |
| Tied embedding / output matrix | `8,192 × 384` | 3,145,728 |
| Prelude block (1 dense) | Attn `393,216` + SwiGLU(`768`) `884,736` + 2 norms `768` | 1,278,720 |
| Coda block (1 dense) | Attn `393,216` + SwiGLU(`768`) `884,736` + 2 norms `768` | 1,278,720 |
| Core attention (`c0, c1`) | `2 × (2×384² + 2×384×128)` | 786,432 |
| Core shared micro-experts (`c0, c1`) | `2 × (3 × 384 × 256)` | 589,824 |
| Core 16 routed micro-experts (`c0, c1`) | `2 × 16 × (3 × 384 × 256)` | 9,437,184 |
| Core delta routers (`c0, c1`) | `2 × (768 × 16)` | 24,576 |
| Core RMSNorm scales (`c0, c1`) | `2 × (2 × 384)` | 1,536 |
| Shared convex anchor gate | `768×64 + 64×384 + 384` | 74,112 |
| Final RMSNorm | `384` | 384 |
| **Total trainable parameters** | **4 distinct blocks + anchor** | **16,617,216** |

### Active parameters vs. loop depth (excluding embeddings)

Per loop (`c0 + c1` with `1` shared + `2` routed experts + anchor gate) = **`2,656,128` (`2.66M`)** active parameters.

| Loops `R` | Executed Blocks | Active Block Params | Ratio to Stored (`16.62M`) | Role |
| ---: | ---: | ---: | ---: | --- |
| `1` | `4` | `5.21M` | `0.31×` | Fast shallow exit / speculative draft |
| `2` | `6` | `7.87M` | `0.47×` | Light refinement / draft |
| `4` | `10` | `13.18M` | `0.79×` | Medium compute |
| **`6`** | **`14`** | **`18.49M`** | **`1.11×`** | **Primary deployment depth** |
| `8` | `18` | `23.81M` | `1.43×` | Deep reasoning depth |
| `12` | `26` | `34.44M` | `2.07×` | OOD test-time depth extrapolation |

## 6. Training recipe and RTX 5070 Ti budget

Target hardware: NVIDIA GeForce RTX 5070 Ti (`16 GB` VRAM, `sm_120`, `300 W`).

- **Memory footprint:**
  - BF16 weights: **`31.7 MiB`** total (**`20.7 MiB`** core — fits inside GPU L2 cache across loops).
  - FP32 weights + gradients + AdamW moments: **`253.6 MiB` (`0.25 GiB`)**.
  - Full backpropagation through all `R <= 8` loops fits comfortably in `16 GB` VRAM (start without activation checkpointing; enable per-loop `use_reentrant=False` checkpointing if needed).
  - **Acceptance gate before full run:** 20 warmed-up `R = 8` optimizer updates must stay **`<= 12 GiB`** peak PyTorch reserved memory with **`>= 2 GiB`** device memory free.
- **Data and budget:**
  - **Pilot:** `100M` tokens (`~5–8 min` expected wall time) to validate routing stability, load balance, gradient norms, and throughput.
  - **Full run:** `1B` tokens (`15,259` optimizer updates at effective batch **`65,536` tokens**, e.g. `8 × 2,048 × 4` accumulation; target **`~1 hour`** wall time).
  - Mixture: reuse the established Loop30 / Proof-Pile-2 + custom code + synthetic state-tracking mix (60% prose / 30% code / 10% algorithmic & state tracking) for clean cross-model comparison, plus optional PrOntoQA/Lua post-training.
- **Stochastic depth curriculum:**
  - `0 – 100M` tokens: sample `R` uniformly from `{1, 2, 4}` per optimizer update.
  - `100M – 1,000M` tokens: sample `R` from `{2: 15%, 4: 25%, 6: 35%, 8: 25%}` per optimizer update (mean $\bar{R} = 5.4$ loops, `12.8` average executed blocks).
- **Dual-exit trajectory supervision:**
  - Whenever `R >= 2`, apply `Coda + LM head` to both the final loop state `h_R` (**weight `0.85`**) and one uniformly sampled intermediate state `h_{r_mid}` with `r_mid in {1, ..., R-1}` (**weight `0.15`**), retaining full gradients through both.
  - This keeps `R = 1, 2` accurate for early exiting and lossless self-speculative drafting while stabilizing gradients into early loops.
- **Optimization:** BF16 autocast with FP32 norms, router softmax, loss reduction, and AdamW state; AdamW `(0.9, 0.95)`, `eps = 1e-8`, peak LR **`4e-4`**, `300`-step linear warmup, cosine decay to **`4e-5`**, matrix weight decay **`0.1`** (excluding norms, embeddings, and anchor bias), global gradient clip **`1.0`**.

## 7. Custom Blackwell (`sm_120`) kernel targets

Naive PyTorch MoE dispatch over 16 tiny experts (`d = 384, f_e = 256`) × 2 core blocks × 8 loops produces hundreds of launch-bound micro-GEMMs per step. Following [docs/guides/kernel_authoring.md](../guides/kernel_authoring.md), two custom ops target the exact bottlenecks:

1. **`fused_micro_moe_swiglu`:**
   - *Training / prefill:* token-sorted grouped GEMM fusing gate/up projection, SiLU multiply, down projection, and weighted scatter-add alongside the always-on shared expert.
   - *Batch-1 decode (`T = 1`):* single persistent `sm_120` kernel loading only the `1` shared + `2` selected micro-experts (`3 × 576 KiB = 1.69 MiB` BF16 per block, L2-resident) with zero Python scatter/gather overhead.
2. **`fused_anchor_delta_router`:**
   - Single bandwidth-bound CUDA kernel fusing `RMS(h)`, `RMS(e)`, the factored convex anchor update, and `concat(RMSNorm_moe(h), RMS(h - e)) @ W_router^T`, modeled on [`models/loop30/kernels/custom/rmsnorm_gate/`](../../models/loop30/kernels/custom/rmsnorm_gate/).

## 8. Matched controls and falsifiable diagnostics

### Required controls (matched stored parameters and GPU-hours)

1. **`DenseLoop-16M` (routing ablation):** Identical `1 + 2R + 1` topology, `16.6M` stored params (wider dense SwiGLU core MLP in place of 16 micro-experts), same anchor gate, stochastic depth, and dual-exit loss. Isolates whether cross-loop sparse routing beats dense weight sharing.
2. **`Dense-16M-1Pass` (looping ablation):** Non-looped `16.6M` dense decoder trained for the same GPU-hours. Isolates whether heavy looping earns its compute at fixed parameter count and training budget.

### Zero-training mechanistic diagnostics (dashboard metrics)

- **Depth × Expert Heatmap (`R × 16`) & Cross-Loop Switch Rate:** Track `P(Top2(r) != Top2(r-1))` per token and per task family (prose vs. code vs. pointer chasing).
- **Fixed-Loop-1 Routing Ablation (kill-switch test):** At evaluation, freeze every token's expert indices `(idx_c0, idx_c1)` to its Loop-1 selection for all loops `r = 2..R`. If loss and state-tracking accuracy do not degrade, dynamic re-routing across loops is not contributing.
- **Test-Time Depth Extrapolation Curve:** Evaluate one trained checkpoint across `R in {1, 2, 4, 6, 8, 12, 16}` on held-out val loss, the frozen `Mid` suite ([docs/guides/evaluation.md](../guides/evaluation.md)), 2D Pointer-Chasing Grid (hop depth × length), and OOD PrOntoQA hops.
- **Self-Speculative Loop Drafting:** Draft tokens at `R = 1` or `R = 2` and verify in parallel at `R = 6` (lossless exact match to `R = 6` greedy decoding); report acceptance rate and measured `tok/s` at batch 1.
- **KV Policy Comparison:** Compare pass-by-pass KV vs. Loop-1 Shared KV across `R = 4, 6, 8`.

## 9. Novelty boundary and basis

Each individual ingredient has public precedent: fine-grained shared + routed MoE with aux-loss-free balancing (DeepSeekMoE / DeepSeek-V3), sparse looped transformers (MoEUT, SMELT, MiMiMo), prelude-anchored recurrence (Huginn, Parcae), and shallow-loop speculative drafting (LoopD). The specific combination proposed here — a **sub-17M L2-resident 2-block MoE core looped `4–8+` times with stationary `h - e` delta-conditioned routing, bounded per-channel convex anchoring, and pooled cross-loop load balancing** — is an untested design proposal intended to establish whether sparse routing unlocks heavy looping on single-GPU tiny models. All dimensions, depth probabilities, and learning rates are proposed starting settings subject to validation in the 100M-token pilot.
