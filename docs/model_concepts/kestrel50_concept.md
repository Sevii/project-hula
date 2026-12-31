# Kestrel-50M

**Prepare two specialist banks once after Cycle 1 sees the prompt and peer comparison. Keep the entire recurrent loop dense, L2-resident, and FiLM-modulated.**

Kestrel-50M is a **50,461,840-parameter** (`96.25 MiB` BF16) successor to [Kestrel-25M](kestrel25_concept.md) (`25.21M`), parameter-matched (`+0.79%`) to [Mantis-Prime](mantis_prime_concept.md) and [Mantis-Raptor](mantis_raptor_concept.md) (`50.07M`) and [Mantis-Hive](mantis_hive_concept.md) (`50.33M`) for Hula's 16 GB RTX 5070 Ti. It keeps Kestrel's defining speed advantage—zero per-cycle sparse MoE dispatch inside the recurrent loop and a **`4.17 MiB`** loop weight footprint (`12.4×` smaller than Raptor's `51.54 MiB`)—while targeting the exact architectural bottlenecks measured across Kestrel-25M and the Mantis-50M scaling study.

**Status** — Implemented, 1B-pretrained on Modal H100, and fully post-trained & benchmarked (`Path A v2`, `M5 SFT v2`, `Lua RLOO v2`, `Maze RL v2`); see [kestrel50_1b_results.md](../results/kestrel50_1b_results.md) and the separate 300M Qwen graft study in [kestrel50_qwen_300m.md](../results/kestrel50_qwen_300m.md). (`mid_refresh=True` and CUDA-Graph decode benchmarks remain open follow-ups.)

| Design quantity | Kestrel-25M | Mantis-Raptor | **Kestrel-50M** |
| --- | ---: | ---: | ---: |
| Stored parameters | 25,210,552 | 50,068,592 | **50,461,840** |
| BF16 total weights | 48.09 MiB | 95.50 MiB | **96.25 MiB** |
| BF16 weights touched every cycle | 2.61 MiB | 51.54 MiB | **4.17 MiB** |
| BF16 KV cache (`B=1, T=2,048`) | 12.0 MiB | 12.0 MiB | **12.0 MiB** |
| Transient specialist state / active token | 4.0 KiB | 0 KiB | **8.0 KiB** |
| Cycles for prompt prefix / default prediction | 0 / 12 steps | 0 / 9 cycles | **0 / 9 cycles** |
| Sparse MoE dispatches at `C = 9` | 1 | 18 | **2** *(4 w/ mid-refresh)* |
| Specialist evaluations per token at `C = 9` | 4 | 36 | **8** *(16 w/ mid-refresh)* |
| Training MFLOP/token at `C = 9`, `T = 2,048` | 326.39 (`R=12`) | 418.80 | **370.83** *(390.10 w/ mid-refresh)* |

---

## Why build a bigger *and* structurally better Kestrel?

Kestrel-25M proved that moving sparse dispatch outside the recurrent loop works surprisingly well: on `v2_1b`, it finished 1B pretraining **41 minutes faster** than Mantis-Turbo (`2h 34m`, `107.8k pos/s`, `6.63 GiB` VRAM), decoded in **`2.09 ms/tok`** under CUDA Graphs, reached **`5.33%`** raw base on `math_lua_v1`, and hit **`17.00%`** after M5—the highest `math_lua_v1` score among all 25M models and the only Hula checkpoint to score both **`3/100` GSM8K** and **`2/100` MBPP-Lua WASM `pass@1`** (`99%` valid, `0` caps), trailing only 50.3M Mantis-Hive (`17.44%`, overlapping paired CI).

At the same time, the [Kestrel-25M evaluations](../results/kestrel25_1b_v2_results.md), [post-training review](../results/kestrel25_v2_posttraining_results.md), and [Mantis-50M design comparison](../results/mantis50_1b_design_comparison.md) exposed **four concrete bottlenecks** that simply scaling Kestrel-25M's expert count (`E = 32 → 64`) would not fix:

| Measured bottleneck | Evidence in this repository | Kestrel-50M fix |
| --- | --- | --- |
| **1. Flat depth scaling & weak multi-hop rules** | Kestrel-25M base val loss was flat past `R=8` (`1.9500 → 1.9495 → 1.9499`); PrOntoQA hit only `36/200` (1–3h) and `5/200` (4–5h), with `R=12 → 20` recovering `≤1` pair. Meanwhile **Mantis-Raptor** reached `195/200` (1–3h) and **`83/200`** (4–5h). | **Dual-Gear FiLM (`Gear A` + `Gear B`):** Add `CompareLanes` plus a dedicated 32-specialist **Gear B FiLM bank**. Crucially, Raptor's own ablation showed that **holding Gear B's Cycle-1 expert IDs fixed** kept **`78/83` (94%)** of its long-rule lead (`186/200` short, `78/200` long), whereas removing Gear B's specialized update collapsed long rules `83 → 37`. |
| **2. Early commitment before the first prompt read** | Kestrel-25M selects its 4 specialists from `h_sync` *before* Cycle 1 reads `(K_mem, V_mem)`. On multi-step Lua, holding Raptor's B-IDs fixed from Cycle 1 dropped paired Lua `212 → 141`. | **Post-Fetch Cycle-1 Preparation + Optional 1× Mid-Loop Refresh:** Gear A prepares *after* Cycle 1's prompt cross-attention using `[MLP_Norm(u_m1), RMS(u_m1 − h_sync)]`; Gear B prepares *after* Cycle 1's `CompareLanes` prep using `[u_1, d_1]`. An optional 1-flag mid-loop refresh at `cycle = C // 2 + 1` tests whether a second dispatch closes the Lua phase-change gap at a fraction of Raptor's cost. |
| **3. Coupled FiLM shift/scale & weak per-step mixture drift** | Freezing Kestrel-25M's mixture `p` at step 1 cost only `+0.0044` nats (`115 → 103` Lua), while uniform `p` cost `+0.241` (`115 → 67`). Kestrel reused a single `mix` vector for both `gate` shift and `up` scale, with no Gear B perturbing the lanes between steps. | **Dual-Basis Decoupled FiLM (0 extra params, 0 extra memory reads):** Inside the same single-warp kernel, compute `p_g` from `RMS_g(gate)` and `p_u` from `RMS_g(up)` against the same 4 codes in registers. In Gear B, `p_g` responds to the *signed lane discrepancy `d`* while `p_u` responds to the *pooled lane context `u`*, using zero-preserving multiplicative FiLM on both branches. |
| **4. Tied/narrow front end & legacy v2 data** | Kestrel-25M used tied `4×` Sync (`d_ff=1,024`) and the audited `v2_1b` mix (`1.950` val loss). Untying 4 Sync blocks (`d_ff=1,536`) + wider Coda (`1,792`) pushed Mantis-50M base loss to `1.896–1.905` with zero extra KV banks. | **Shared Mantis-50M Front End + Clean `mantis50_v1` / `v3_1b` Stream:** Adopt the exact 4-independent-Sync chassis, `12 MiB` KV latch, Mantis exit (`RMS(pool) + 0.1 RMS(h_sync)`), and zero-centered load-balance biases from [Raptor-Asymmetric](mantis_raptor_asymmetric_concept.md) for a fair head-to-head against Prime, Hive, and Raptor. |

---

## Architecture: One token through Kestrel-50M

```text
Prompt & output tokens (always)
    Embedding (8,192×512) → Prelude (1,536) → Sync 1 → Sync 2 → Sync 3 → Sync 4 (1,536) → h_sync
                                                                                            │
    Causal Memory Latch: h_sync → (K_mem, V_mem)  [12.0 MiB fixed BF16 KV @ B=1, T=2,048]   │
                                                                                            ▼
Active token only (C > 0; skipped on cached prompt prefix with C = 0)
    lanes = h_sync + p_lane[4]

    Cycle 1 (uncheckpointed; prepares both specialist banks ONCE after seeing live evidence)
      A1  4-lane mHC + Cross-Attn(K_mem, V_mem) → u_m1, z_m1 = MLP_Norm(u_m1)
          ──▶ Prepare A ONCE: Router_A([z_m1, RMS(u_m1 − h_sync)]) → top-4 of 32 → c_A[4,8,64], s_A[4]
          ──▶ Dense FiLM-SwiGLU_A(z_m1; c_A, s_A) [decoupled shift+scale] → mHC writeback → lanes_A1
      B1  CompareLanes.prep(lanes_A1) → (u_1, d_1, w_1)
          ──▶ Prepare B ONCE: Router_B([u_1, d_1]) → top-4 of 32 (dual-input d_1, u_1) → c_B[4,8,64], s_B[4]
          ──▶ Dense FiLM-SwiGLU_B(d_1, u_1; c_B, s_B) [zero-preserving mult FiLM] → signed write → lanes_1

    Cycles 2..C (100% dense L2-resident loop — 4.17 MiB weights, 0 sparse dispatches*)
      Ac  mHC + Cross-Attn → Dense FiLM-SwiGLU_A(z_mc; c_A, s_A) → mHC writeback
      Bc  CompareLanes.prep → Dense FiLM-SwiGLU_B(d_c, u_c; c_B, s_B) → signed writeback
      (*Optional mid_refresh=True: re-run Prepare A & Prepare B once at cycle = C // 2 + 1)

Exit (active tokens)
    x = RMS(pool(lanes_C)) + 0.1 · RMS(h_sync) → Coda SwiGLU (1,792) → FinalNorm → Tied LM Head
```

### 1. Front End, Latch, and Exit (Identical to Mantis-50M)

Retain the `8,192`-vocab byte-level BPE tokenizer, `d_model = 512`, `max_seq_len = 2,048`, `8` query / `4` KV heads of dim `64`, `50%` Partial RoPE, QK-RMSNorm, and packed intra-document causal masking.

- **Prelude & 4 Independent Sync Blocks:** Five distinct `DensePartialRoPEBlock` modules (`d_ff = 1,536`), with one shared width-64 `SyncAnchor` gate (`init_bias = -2.197`, sigmoid `≈ 0.10`) applied before Sync 2–4. Because every Sync pass already had its own KV cache bank, untying the four Sync blocks adds **zero** KV memory (`12.0 MiB` total across Prelude + 4 Sync + Latch).
- **Asymmetric Prefill (`C = 0`):** With `prefix_only=True` and `C = 0`, all prompt tokens except the final trigger token populate the 6 KV banks and skip specialist preparation, both gears, Coda, and logits.
- **Exit:** Mantis-Turbo's stabilized weighted lane readout `x = RMS(pool(L)) + 0.1 · RMS(h_sync)` followed by a token-wise `1,792`-wide Coda SwiGLU, `FinalNorm`, and tied output projection.

### 2. Post-Fetch Specialist Preparation (Gear A & Gear B)

Both specialist banks share the exact Kestrel-25M `32 × 256 → 512`, `top-4` geometry—giving **35,960** 4-specialist simplex combinations per 64-channel group and clean Tensor-Core-aligned `grouped_mm` buckets (`1,024` rows/expert at `B=4, T=2,048`)—while fixing early commitment:

**Gear A Preparation (runs once in Cycle 1, right *after* prompt cross-attention):**
```text
delta_a    = RMS(u_m1 - h_sync)                                # what Cycle 1 retrieved from prompt
r_in_A     = concat(z_m1, delta_a)                             # [N, 1024], matches Trapdoor/Mantis router
s_raw_A    = W_router_A(r_in_A)                                # 1024 → 32, FP32
idx_A      = top4(s_raw_A + balance_bias_A)                    # [N, 4]
s_prior_A  = 2.0 * tanh((s_sel_A - mean(s_sel_A)) / 2.0)       # ∈ (-2, +2), shift-invariant, unbiased
raw_A_k    = E^A_{idx_A[k]}(z_m1)                              # 4 × bias-free SwiGLU (512 → 256 → 512)
c_A        = tanh(RMS(raw_A_k)).reshape(N, 4, 8, 64)           # [N, 4, 8, 64]
```

**Gear B Preparation (runs once in Cycle 1, right *after* `CompareLanes.prep`):**
Using the post-A lanes `L_A1`, `CompareLanes.prep` produces normalized lane context `u_1` and signed peer discrepancy `d_1` (`d = δ / sqrt(mean(δ²) + 0.01·mean(U²) + 1e-6)`, identical to Mantis-Turbo / Raptor):
```text
r_in_B     = concat(u_1, d_1)                                  # [N, 1024], matches Raptor B-router
s_raw_B    = W_router_B(r_in_B)                                # 1024 → 32, FP32
idx_B      = top4(s_raw_B + balance_bias_B)                    # [N, 4]
s_prior_B  = 2.0 * tanh((s_sel_B - mean(s_sel_B)) / 2.0)       # ∈ (-2, +2), shift-invariant, unbiased
raw_B_k    = Down^B_k(SiLU(Gate^B_k(d_1)) ⊙ Up^B_k(u_1))       # 4 × dual-input SwiGLU (512 → 256 → 512)
c_B        = tanh(RMS(raw_B_k)).reshape(N, 4, 8, 64)           # [N, 4, 8, 64]
```

**Why post-fetch Cycle-1 prep is strictly cleaner than `h_sync` prep:**
1. **Zero wasted router columns:** Both `W_router_A` and `W_router_B` receive live, informative 1,024-dim delta/comparison signals on Cycle 1 *and* (if `mid_refresh=True`) on the mid-loop refresh cycle with identical input distributions.
2. **Exact gradient checkpointing hygiene:** Running Cycle 1 uncheckpointed and optionally checkpointing Cycles `2..C` ensures `prepare_A` and `prepare_B` execute **strictly once** per forward pass (never recomputed in backward, never double-counting load statistics).
3. **Zero-centered load-balance biases:** After each step's sign update and `±2.0` clamp, subtract the mean (`bias -= bias.mean()`) in both banks so bias vectors cannot drift uniformly into clamp saturation.

### 3. Dual-Basis Decoupled FiLM inside Both Dense Loops

Every cycle runs two L2-resident dense SwiGLUs (`512 → 512 → 512`, `1.50 MiB` BF16 each). Because `gate`, `up`, and `c[4, 8, 64]` are **all live in warp registers** inside the single-warp `film_swiglu` kernel (1 warp = 32 threads per 64-channel group, 2 channels/thread), decoupling the `gate` and `up` specialist mixtures adds **0 parameters** and **0 global memory reads**:

**Gear A (Fetch / Transform — Additive Gate Shift + Multiplicative Up Scale):**
```text
gate, up   = split(F.linear(z_m, concat(W_gate_A, W_up_A)))    # 512 → 1,024 dense GEMM
p_g        = softmax(s_prior_A + dot(RMS_g(gate), c_A) / 8)    # [N, 4, 8], FP32
p_u        = softmax(s_prior_A + dot(RMS_g(up),   c_A) / 8)    # [N, 4, 8], FP32
mix_g      = sum_k p_g[k] * c_A[k]                             # [N, 8, 64]
mix_u      = sum_k p_u[k] * c_A[k]                             # [N, 8, 64]
gate_mod   = gate + (gain_shift_A * mix_g).flatten(1)          # 1D gain_shift_A (8,), init 0.1
scale_mod  = 1.0  + (gain_scale_A * mix_u).flatten(1)          # 1D gain_scale_A (8,), init 0.1
update_A   = W_down_A(SiLU(gate_mod) ⊙ (up ⊙ scale_mod))       # 512 → 512 dense GEMM
lanes_A    = mHC_writeback(lanes_mid, update_A, h_sync, ctrl)
```
*(Setting `decouple_film=False` sets `p_u = p_g` and recovers Kestrel-25M's exact Gear A formula.)*

**Gear B (Compare / Correct — Zero-Preserving Multiplicative Dual-FiLM):**
In Gear B, `gate = W_gate_B(d)` carries the **signed peer discrepancy** and `up = W_up_B(u)` carries the **pooled lane context**. Adding an additive shift to `gate` would break Mantis/Raptor's zero-difference invariant (`d = 0 ⇒ update_B = 0`) when all 4 lanes agree. Using **multiplicative FiLM on both `gate` and `up`** preserves the invariant identically while letting specialists amplify, silence, or **flip the sign** of individual difference channels:
```text
gate       = W_gate_B(d)                                       # 512 → 512 dense GEMM (discrepancy)
up         = W_up_B(u)                                         # 512 → 512 dense GEMM (context)
p_g        = softmax(s_prior_B + dot(RMS_g(gate), c_B) / 8)    # discrepancy-driven specialist mix
p_u        = softmax(s_prior_B + dot(RMS_g(up),   c_B) / 8)    # context-driven specialist mix
mix_g      = sum_k p_g[k] * c_B[k]
mix_u      = sum_k p_u[k] * c_B[k]
gate_mod   = gate * (1.0 + (gain_gate_B * mix_g).flatten(1))   # exact 0 when d == 0; allows sign flip
up_mod     = up   * (1.0 + (gain_up_B   * mix_u).flatten(1))   # context-driven sub-network mask
update_B   = W_down_B(SiLU(gate_mod) ⊙ up_mod)                 # 512 → 512 dense GEMM
lanes_next = lanes_A + w_B * update_B                          # unmodified CompareLanes writeback
```

**Exact invariants verified by construction:**
- **Zero-difference invariant:** When `L_1 = L_2 = L_3 = L_4`, `d = 0 ⇒ gate = 0 ⇒ gate_mod = 0 ⇒ SiLU(0) = 0 ⇒ update_B = 0` identically in FP32 and BF16, with finite gradients everywhere (`RMS_g(0)` uses `eps = 1e-6`).
- **Zero-conditioning kill-switches:**
  - `gain_gate_B = gain_up_B = 0` recovers **Mantis-Prime's exact dense Gear B FFN**.
  - `gain_shift_A = gain_scale_A = 0` turns Gear A into a pure dense `512` SwiGLU.
  - Skipping Gear B completely (`skip_gear_b=True`) recovers a pure-A 50M Kestrel with 4 independent Sync layers.
- **Strict 1D gain & optimizer hygiene:** Keep `gain_shift_A`, `gain_scale_A`, `gain_gate_B`, `gain_up_B` strictly 1D `(8,)` (init `0.1`, AdamW, `weight_decay=0.0`). Store `w_gate`/`w_up` and `expert_w_gate`/`expert_w_up` separately for Muon orthogonalization. Use `residual_init_std = 0.02 / sqrt(44)` on `W_down_A` and `W_down_B`; AdamW on both routers and `CompareLanes` QK/controller.

---

## Exact Parameter, Memory, and Compute Accounting

### Parameter Breakdown (`50,461,840` exact)

| Component | Stored parameters | Touched every cycle? |
| --- | ---: | :---: |
| Tied token embedding & output head (`8,192 × 512`) | 4,194,304 | No |
| Prelude (`DensePartialRoPEBlock`, `d_ff = 1,536`) | 3,146,880 | No |
| 4 independent Sync blocks (`d_ff = 1,536`) | 12,587,520 | No |
| Shared Sync anchor (`w = 64`) | 98,816 | No |
| Causal memory latch | 262,720 | No |
| Gear A cross-attention, 4-lane `mHC`, `p_lane`, norms | 578,916 | **Yes** |
| Gear A router (`1,024 → 32`) | 32,768 | Once *(2× w/ ref)* |
| Gear A specialist bank (`32 × 3 × 512 × 256`) | 12,582,912 | Once *(2× w/ ref)* |
| Gear A dense FiLM-SwiGLU (`512`) + 16 1D gains | 786,448 | **Yes** |
| Gear B `CompareLanes` rank-32 QK + controller | 32,840 | **Yes** |
| Gear B router (`1,024 → 32`) | 32,768 | Once *(2× w/ ref)* |
| Gear B specialist bank (`32 × 3 × 512 × 256`) | 12,582,912 | Once *(2× w/ ref)* |
| Gear B dense FiLM-SwiGLU (`512`) + 16 1D gains | 786,448 | **Yes** |
| Lane readout + Coda (`d_ff = 1,792`) + final norm | 2,755,588 | No |
| **Total Kestrel-50M** | **50,461,840** (`96.25 MiB`) | **`2.18M` = `4.17 MiB` BF16** |

Notice the L2-cache implication on the RTX 5070 Ti (`48 MiB` L2): Mantis-Raptor touches up to **`51.54 MiB`** of recurrent loop weights across cycles (spilling out of L2), whereas Kestrel-50M touches **`4.17 MiB`** (`<9%` of L2) on every cycle after Cycle 1!

### Training FLOPs vs. Mantis-Prime and Mantis-Raptor (`T = 2,048`)

Using the exact Mantis-50M dense-equivalent FLOP convention (`Prime = 171.507864 + 22.758120 · C` MFLOP/tok):

| Cycles `C` | Mantis-Prime | Mantis-Raptor | **Kestrel-50M (1×)** | **Kestrel-50M (mid-ref)** | Δ vs. Raptor (1×) | Δ vs. Raptor (ref) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 171.51 | 171.51 | **171.51** | **171.51** | 0.0% | 0.0% |
| 4 | 262.54 | 281.41 | **270.80** | 290.07 | −3.8% | +3.1% |
| 6 | 308.06 | 336.37 | **310.81** | **330.08** | −7.6% | −1.9% |
| **9** | 376.33 | 418.80 | **370.83** | **390.10** | **−11.5%** | **−6.9%** |
| 12 | 444.61 | 501.23 | **430.85** | **450.11** | **−14.0%** | **−10.2%** |
| 16 | 535.64 | 611.14 | **510.87** | **530.14** | **−16.4%** | **−13.3%** |
| **Pilot mean** | 342.19 | 377.58 | **340.82** | **360.09** | **−9.7%** | **−4.6%** |

- **Break-even vs. Mantis-Raptor:** **`2.58` cycles** (1× setup) or **`5.16` cycles** (with 1× mid-loop refresh).
- **Break-even vs. Mantis-Prime:** **`7.00` cycles** (1× setup)—so at `C = 9`, Kestrel-50M uses **less arithmetic than even Mantis-Prime** while providing **dual-gear specialization** in both Gear A and Gear B!

---

## Blackwell (`sm_120`) Kernel Reuse

Because both Gear A and Gear B use `d_ff = 512`, `top_k = 4`, `n_groups = 8`, and `group_size = 64`, Kestrel-50M reuses **six existing verified CUDA kernels** with only **one** small extension:

| Operation | Kernel | Work required |
| --- | --- | --- |
| Gear A 4-lane `mHC` | `trapdoor_sinkhorn`, `trapdoor_mhc_scatter_combine`, `trapdoor_mhc_mix_writeback` | **None** (exact reuse) |
| Gear B peer comparison & writeback | `mantis_compare_prep`, `mantis_compare_writeback` | **None** (exact reuse) |
| Gear A & B fused FiLM-SwiGLU | `kestrel_film_swiglu` (`models/kestrel25/kernels/custom/film_swiglu/`) | **1 small extension:** add `mode_id` flags for decoupled `p_u` (`RMS_g(up)`) and zero-preserving multiplicative-gate Gear B FiLM (`gate * (1 + gain_g * mix_g)`). Same 1-warp/group layout, zero extra global loads. |
| One-time specialist dispatch | `F.grouped_mm` (batched) / `torch.bmm` (`B = 1` decode) | **None** (reuse Kestrel-25M's path; for Gear B dual-input, sort tokens once and gather `d_1` and `u_1` in the same permutation). |

---

## Alternative 50M Designs Considered (and Kept as Clean Controls)

| Candidate | Params | What it changes | Why Dual-Gear `32/32 × 512` is primary instead |
| --- | ---: | --- | --- |
| **Pure-A Kestrel-50M** (`d_ff_A=768`, `E_A=56×256`, no Gear B) | 50.52M | Scales Kestrel-25M directly without `CompareLanes` (`341.5` MFLOP at `C=9`) | Risk of inheriting Kestrel-25M's flat depth curve past `R=8` and `5/200` 4–5 hop PrOntoQA ceiling. **Worth keeping as a 100M control arm** to verify Gear B earns its keep inside Kestrel! |
| **Wide-A Asymmetric Kestrel-50M** (`d_ff_A=768, E_A=32×256`; `d_ff_B=512, E_B=32×192`) | 49.79M | Widens Gear A's dense core to `768` by shrinking Gear B specialists to `192` | Breaks `kestrel_film_swiglu`'s 8-group `512` fast path (`12` groups), adds `+20.4` MFLOP/tok at `C=9`, and narrows Gear B. Only pursue if Gear A active width (`512` vs `768`) proves to be a bottleneck in the pilot. |
| **Wider `d_model = 640` Kestrel-50M** | ~50M | Increases residual stream width | Breaks `12 MiB` KV parity, breaks all 7 existing `sm_120` kernels, and prevents apples-to-apples comparison against Prime/Hive/Raptor. |

---

## Verification & Controlled Pilot Plan

### Step 0 — CPU Reference & Invariant Check (`scripts/check_kestrel50.py`)
Before writing a training package, verify on CPU:
1. Exact parameter count (`50,461,840`) and single-coverage `param_groups()` (Muon vs. AdamW, zero weight decay on all four 1D gain vectors).
2. Exact `C = 0` and `prefix_only=True` equivalence (`12.0 MiB` KV cache, zero specialist calls).
3. Exact Gear B zero-difference invariant (`lanes` identical `⇒ update_B == 0` in FP32 and BF16) and finite gradients through `prepare_B`.
4. Exact 4-expert permutation invariance, router shift invariance under `10⁴×` logits, packed-document isolation, full-sequence vs. cached decode parity at `C ∈ {0, 6, 9, 12}`, and Cycle-1 uncheckpointed + Cycles `2..C` checkpointed gradient parity with exact single-count load statistics.

### Step 1 — RTX 5070 Ti Preflight & Kernel Parity Gate
- Extend `kestrel_film_swiglu` with the decoupled and multiplicative-gate `mode_id`s; pass numerical parity, autograd check, `torch.compile(fullgraph=True)`, and `compute-sanitizer --tool memcheck` (`0` errors).
- Run the standard `bench.py` worst-case memory gate at `C = 12`, `T = 2,048`, `B_micro ∈ {2, 4}` (`≤12.0 GiB` reserved), plus CUDA-Graph `B = 1` and `B = 32` decode benchmarks head-to-head against **Mantis-Prime (`~170 tok/s`)**, **Mantis-Raptor (`~123 tok/s`)**, and **Kestrel-25M (`~478 tok/s`)**.

### Step 2 — Controlled 100M Pilot + Loop Fuel Path A (`mantis50_v1`, seed `1729`)
Train from scratch on the exact [`mantis50_v1`](../../models/mantis50/data.py) stream and ordered/cooldown schedule (`C = 6` to `65M`, `12` to `80M`, `30/40/30%` at `6/9/12` to `100M`), followed by identical **Loop Fuel Path A** (`10,000` updates) and **M5** (plus the clean Lua-replay SFT arm recommended in [the Mantis-50M comparison](../results/mantis50_1b_design_comparison.md)):

| Pilot Arm | Isolates |
| --- | --- |
| **Kestrel-50M (1× Cycle-1 prep, decoupled FiLM)** | Primary design: Dual-Gear FiLM vs. Mantis-Prime & Mantis-Raptor |
| **Kestrel-50M (`mid_refresh=True` at `C//2 + 1`)** | Whether a single mid-loop refresh recovers Raptor's dynamic-ID Lua advantage (`212` vs `141`) |
| **Pure-A Kestrel-50M (`50.52M`, no Gear B)** | Whether Dual-Gear B FiLM is what unlocks multi-hop depth scaling (`C=6 → 9 → 12`) |
| **Coupled-FiLM ablation (`decouple_film=False`)** | Whether decoupling `p_g` and `p_u` improves `freeze_p` dynamics and val loss |

### Step 3 — Mechanism Probes & Go / No-Go Criteria for the 1B Run
Run causal inference interventions at `C = 9` on the trained checkpoint:
- Disable Gear A FiLM (`gain_A = 0`), disable Gear B FiLM (`gain_B = 0`), uniform `p_A` / `p_B`, freeze `p_A` / `p_B` at Cycle 1 (on the same Torch backend!), flip Gear B's signed difference `d → −d`, and collapse 4 lanes.
- Track real depth gain from **`C = 6 → 9 → 12`** on validation loss, `1–3` hop and `4–5` hop PrOntoQA pairs, and `600` paired Lua programs.

**Promote Kestrel-50M to a full 1B run (and 2B candidate) if it clears all three bars against Mantis-Raptor and Mantis-Prime:**
1. **Speed:** `≥25%` higher `B = 1` CUDA-Graph decode throughput than Mantis-Raptor at `C = 9` (target: `>180–250+ tok/s`, beating even Mantis-Prime's `170 tok/s`) and `≥15%` faster 1B wall-clock training than Raptor.
2. **Depth & Rule Following:** Clear positive gain from `C = 6 → 9` (fixing Kestrel-25M's flat depth curve) and **≥85%** of Mantis-Raptor's `4–5` hop PrOntoQA pair score after Path A while staying within `0.01 nats` of Raptor's base val loss.
3. **Lua & Transfer:** Match or beat Mantis-Raptor on paired Lua execution (`≥258/600` Path A) and retain Kestrel-25M's strong `MBPP-Lua` / `GSM8K` transfer, keeping the `confirm` split (`1,966` items) and instruction test panel sealed throughout development.
