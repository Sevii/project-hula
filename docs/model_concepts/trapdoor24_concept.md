# Trapdoor Spider (`trapdoor24` / TrapdoorSpider-24M): 2-Stage Deep-Burrow Silent-Reasoning Looped Micro-MoE

**Codename:** `Trapdoor Spider` (`arch="trapdoor24"`, `models/trapdoor24/`, `runs/trapdoor24/`)  
**Version:** 0.3 · **Date:** 24 December 2026 · **Status:** concept specification (in active design; untrained)  
**Exact size:** **24,833,704** trainable parameters (`47.37 MiB` BF16 total; `4.69 MiB` Sync core; `26.42 MiB` L2-resident Burrow core + latch; `2.46M` active params/sync loop; `1.79M` active params/burrow loop)

---

## 1. Core Idea & Lessons Learned from Previous Hula Models

A trapdoor spider sits hidden underground inside its burrow behind a hinged door—invisible from the outside while it senses vibrations and prepares—then springs the trapdoor open and strikes in a single decisive move.

**Trapdoor Spider** is a **24.83M-parameter 2-stage heavily-looped transformer** purpose-built to execute **deep silent internal looping (`R = 8..20` in training, stretching to `28–32` at test time)** and then **emit the exact answer directly with zero chain-of-thought (CoT)**.

Every architectural and training decision directly addresses an empirically measured bottleneck in our previous Project Hula models and 2026 looped-transformer studies:

| Source / Precedent | Empirical Finding | Design Decision in Trapdoor Spider v0.3 |
| --- | --- | --- |
| **Shrew-16M** ([results](shrew16_results.md)) | Sparse `1` shared + routed micro-MoE with stationary `h - e` delta routing and pooled aux-loss-free balancing matched 29.4M Loop30 on prose with `0` dead experts and `41.3%` cross-loop switching (`+0.024` nat kill-switch). | **Dedicated 32-expert Burrow Micro-MoE Core** (`1` shared + `32` routed `f_e = 256`, `top-2`) giving `C(32,2) = 496` expert pairs per burrow step—100% devoted to silent iterative reasoning without fighting Sync syntax. |
| **Shrew-16M** ([results](shrew16_results.md)) | Narrow `2 KV`-head attention (`d = 384, kv_dim = 128`) crippled pointer chasing (`1.5–4.5%` vs. Loop30's `14.8%` and ProbeLoop's `21.3%`). | **Double KV bandwidth** to `d = 512`, **8Q / 4KV** (`d_head = 64, kv_dim = 256`), plus **50% Partial RoPE** (`32` positional + `32` pure-content associative lookup dims) and per-head **QK-RMSNorm**. |
| **Shrew-16M + Kolokolov (2026)** ([arXiv:2611.29704](../papers/2611.29704v1.pdf)) | Including `R = 1` in warmup or dual-exit loss collapses later loops into timid `4–5%` tweaks (`Shrew R=6`: `p_last_rel_delta = 5.7%`, `cos = 0.9982`). | **Strict depth floor `R_min = 4`** (`R_sync = 4`, main training `R_burrow >= 4`), warm write-gate init (`β ≈ 0.55–0.73`), and **final-exit-only loss** over stochastic `R_burrow ∈ {4, 8, 12, 16}` (no premature Hop-1 guessing!). |
| **Schwethelm et al. (2026)** ([arXiv:2604.21106](../papers/2604.21106v4.pdf)) | Single-lane recurrence only reaches `φ = 0.46`; **multi-lane Hyper-Connections** jump `φ` from `0.45 -> 0.65` (`+43%` capacity/loop), while **truncated BPTT** drops `φ` to `0.38`. | **Sub-Layer Lane-Aware 4-Lane `mHC`** (`4 × 512` Fetch-Execute-Writeback register scratchpad with 12-step FP32 Sinkhorn doubly-stochastic mixing + step-0 symmetry breaking) + **full BPTT** through all `20` loops. |
| **ProbeLoop-50M** ([results](../results/probeloop50_results.md)) | Strict FP32 core was `~10×` slower (`4h 10m` for `200M` tok) and the finite-difference probe was falsified (`scramble_s = +0.0003`), yet **repeatedly cross-attending into a fixed contextual memory** beat 8-round ordinary recurrence by **`+7.5 pp` on `pointer_grid`** and **`+9.4 pp` on `shallow`**. | **BF16 autocast + Blackwell `F.grouped_mm`**, zero unverified math tricks, and a **2-Stage Dense-Sync → Dedicated Memory Latch → MoE-Burrow** split giving non-drifting deep iteration with **$O(1)$ burrow KV cache**. |
| **Loop30 / Shrew SFT & Math/Lua Audit** ([results](../results/shrew16_sft_v9_results.md), [audit](../reviews/math_lua_quality.md)) | Uniform LM loss gives PrOntoQA answer+EOS only `3.59%` of loss weight; packing puzzles back-to-back without doc-boundary masks poisons Content-NoPE lookup; tiny bases suffer `74.5%` letter-A bias. | **12.5% Lua (`OSS + Lua-5.4 Direct-Exec`) + 12.5% Direct PrOntoQA (`400k` disjoint pairs / `800k` prompts)** in Stage 1, **Intra-Document Attention Masking (`[B, 1, T, T]`) + EOS-transition masking**, **Counterfactual Pair Batching**, **4-Role Answer Upweighting (`w_prompt=0.25, w_answer=6.0, w_eos=1.0`, global-step normalized)**, and **Token-Driven WSD `80/20` + Cooldown** (AdamW baseline first, Muon/EMA pilot-tested). |

---

## 2. The 2-Stage Trapdoor Architecture: `Surface Sync` → `Latch` → `Burrow` → `Strike`

Trapdoor Spider cleanly separates **above-ground context encoding** (fast dense looped Sync) from **underground iterative reasoning** (32-expert Micro-MoE + 4-lane `mHC` Burrow):

```text
  Tokens (up to 2,048 / 4,096; plain text, loop30_tokenizer 8,192 vocab)
  Intra-Document Mask: doc_id = cumsum(input_ids == eos_id) -> zero cross-puzzle attention!
         │
         ▼
  ┌──────────────────────────────────────────────────────┐
  │  Tied Embeddings (8,192 × 512)                       │
  └──────────────────────────┬───────────────────────────┘
                             ▼
  ┌──────────────────────────────────────────────────────┐
  │  Prelude Block (×1 dense, SwiGLU 1,024, QK-Norm)     │  e = Prelude(x)
  └──────────────────────────┬───────────────────────────┘
                             ▼
  ╔══════════════════════════════════════════════════════════════════════╗
  ║  STAGE 1 — ABOVE-GROUND SYNC (Dense Sync Core × R_sync = 4)          ║
  ║  • Fast 1-lane dense causal self-attention + SwiGLU 1,024 + convex   ║
  ║    anchor to e (ZERO MoE router / mHC overhead on prefill!)          ║
  ║  • Builds contextualized token states h_sync across the prompt       ║
  ╚══════════════════════════╤═══════════════════════════════════════════╝
                             ▼
  ┌──────────────────────────────────────────────────────┐
  │  TRAPDOOR MEMORY LATCH (×1 after R_sync = 4)         │  K_mem, V_mem = Latch_KV(RMSNorm_mem(h_sync))
  │  "Close the trapdoor"                                │  Dedicated associative KV subspace — O(1) burrow KV!
  │  Init 4-lane scratchpad: L_0[k] = h_sync + p_lane[k] │  (learned lane offsets break step-0 symmetry)
  └──────────────────────────┬───────────────────────────┘
                             ▼
  ╔══════════════════════════════════════════════════════════════════════╗
  ║  STAGE 2 — UNDERGROUND BURROW (32-Expert MoE Core × R_burrow;        ║
  ║            train 4..16, test-time stretch 20..28+)                   ║
  ║  • Dedicated Q_burrow cross-attends causally to (K_mem, V_mem)       ║
  ║    with 50% Content-NoPE (skips W_k & W_v!)                          ║
  ║  • Sub-layer 4-lane mHC Fetch -> Execute (32 experts) -> Writeback   ║
  ║  • Token-independent: R_burrow(t) has ZERO effect on j != t          ║
  ╚══════════════════════════╤═══════════════════════════════════════════╝
                             ▼
  ┌──────────────────────────────────────────────────────┐
  │  TRAPDOOR READOUT & TOKEN-WISE CODA (×1)             │  Per-lane gated collapse + dense SwiGLU (1,280)
  │  "Spring open & strike"                              │  (No Coda attention -> exact per-token decoupling!)
  └──────────────────────────┬───────────────────────────┘
                             ▼
  ┌──────────────────────────────────────────────────────┐
  │  Final RMSNorm + Tied LM Head                        │  Direct answer output — zero CoT tokens
  └──────────────────────────────────────────────────────┘
```

### Three Structural Guarantees

1. **Bit-for-bit exact asymmetric inference (zero train/test mismatch):** Because Burrow loops read `(K_mem, V_mem)` strictly read-only and Coda has no cross-token attention, token `t`'s logits depend **only** on `h_sync[t]`, `(K_mem[0..t], V_mem[0..t])`, and `R_burrow(t)`. During training, every token in a packed `2,048`-token sequence runs `R_sync + R_burrow` in parallel at peak GPU utilization; at inference, prompt tokens execute **`R_sync = 4, R_burrow = 0`** (5 fast dense blocks, zero MoE dispatch!) while answer-trigger tokens independently execute **`R_burrow = 12..28`** (`16–32` total loops!) with **exact numerical parity** to running `R_burrow` on the whole prompt.
2. **Cache-exact post-hoc adaptive halting ("Trapdoor Trigger"):** Because `R_burrow(t)` is completely decoupled across tokens, Stage 1 trains cleanly with static-shape stochastic depths (zero halting collapse!), and at inference easy tokens can exit early when latent register drift `δ_b = RMS(h_bar_b - h_bar_{b-1}) / RMS(h_bar_b) < τ` for 2 consecutive steps—or via an optional frozen-trajectory 513-param Value-of-Looping head—with **zero KV cache incompatibility**.
3. **$O(1)$ Burrow KV Cache & Dedicated Associative Subspace:** Total KV banks are fixed at `1 (Prelude) + 4 (Sync) + 1 (Latched Mem) = 6` banks = **`12.0 MiB` at `T = 2,048`** (`24.0 MiB` at `T = 4,096`, BF16, batch 1) for **any** `R_burrow ∈ {0..32+}`, and `W_k_latch, W_v_latch` projects `(K_mem, V_mem)` directly into Burrow's own associative key/value space without fighting Sync self-attention.

---

## 3. Architecture Specification

| Component | Specification |
| --- | --- |
| Layout | **1 dense Prelude → 1 dense Sync Core × `R_sync = 4` → Memory Latch → 1 Micro-MoE Burrow Core × `R_burrow` → 1 token-wise dense Coda** |
| Hidden width | **512** |
| Attention | GQA: **8 query heads / 4 KV heads**, `d_head = 64` (`kv_dim = 256`, 2× Shrew-16M); **50% Partial RoPE** (`32` rotated dims base `10,000` + `32` unrotated Content-NoPE dims); per-head **QK-RMSNorm**; **Intra-Document Causal Mask** across `<\|eos\|>` |
| Prelude & Sync Core FFN | Dense SwiGLU, intermediate width **1,024** (`2× d`); Sync Core includes Shrew-style bounded convex anchor (`1,024 → 64 → 512 + 512`) to `e` |
| Trapdoor Memory Latch | `RMSNorm_mem(512)` + dedicated `W_k_latch, W_v_latch` (`512 → 256` each) + per-head `K_latch`-RMSNorm (`64`) |
| Burrow Core Attention | `W_q_burrow` (`512 → 512`) + `Q_burrow`-RMSNorm (`64`) + `W_o_burrow` (`512 → 512`) cross-attending causally to latched `(K_mem, V_mem)` (skips `W_k, W_v`) |
| Burrow Core Micro-MoE | **1 always-on shared micro-expert** (`f_e = 256`) + **32 routed micro-experts** (`f_e = 256`, **top-2** active) → active SwiGLU width **768** per burrow step |
| Burrow Delta Router | Bias-free linear **`1,024 → 32`** on `concat(RMSNorm_moe(u_m), RMS(u_m - h_sync))`, plus `32` non-gradient FP32 pooled load-balance biases `b_bal` |
| 4-Lane `mHC` Scratchpad | `K = 4` parallel `512`-dim registers (`L_0[k] = h_sync + p_lane[k]`); **sub-layer lane-aware controller**: per-lane `W_sig(512 → 16)` + delta `W_delta(512 → 64)` → `128 → 64 → 36` (`M:16, α_a:4, β_a:4, α_m:4, β_m:4, γ:4`); 12-step FP32 Sinkhorn-Knopp doubly-stochastic mixing `M_r` |
| Token-wise Coda | Per-lane readout gate (`[4, 512]` + bias `4`) + SwiGLU **1,280** + Pre-RMSNorm (no Coda self-attention) |
| Vocabulary / context | **8,192-token** byte-level BPE (`loop30_tokenizer`, single-digit splitting, plain-text compatible with `Quick`/`Mid`/`math_lua_v1`); tied embedding/LM head; **2,048-token** primary context (`4,096` supported) |
| Execution depth | Fixed `R_sync = 4`; WSD stable `R_burrow ∈ {4, 8, 12, 16}` (`R_total ∈ {8, 12, 16, 20}`, mean `14.0`, strict `R_min = 4`); cooldown `R_burrow ∈ {8, 12, 16}`; primary eval `R = 4 + 12 = 16`; test-time stretch `R_burrow ∈ {20, 24, 28}` (`R_total` up to `32`) |

---

## 4. Exact Loop Dynamics

Define parameter-free FP32 RMS normalization along the feature dimension:

```text
RMS(v) = v / sqrt(mean(v^2) + 1e-6)
```

### 4.1 Stage 1 — Above-Ground Dense Sync (`r = 1 .. R_sync = 4`)

Let `e = Prelude(x)` and `h_0 = e`. For `r = 1 .. 4`:

```text
gamma_s = sigmoid(W_s_up(SiLU(W_s_down(concat(RMS(h_{r-1}), RMS(e))))) + b_s)   # init gamma_s = 0.10
h       = (1 - gamma_s) * h_{r-1} + gamma_s * e
h       = h + SyncAttention(RMSNorm_s_attn(h), intra_doc_causal_mask, pos)      # writes KV bank r
h_r     = h + SyncSwiGLU(RMSNorm_s_moe(h))
```

### 4.2 Trapdoor Memory Latch & 4-Lane Scratchpad Init (once after `r = 4`)

Let `h_sync = h_4`:

```text
z_mem = RMSNorm_mem(h_sync)
K_mem = PartialRoPE(RMSNorm_k_latch(W_k_latch(z_mem)), pos)   # [B, 4, T, 64]
V_mem = W_v_latch(z_mem)                                      # [B, 4, T, 64]

L_0[:, :, k, :] = h_sync + p_lane[k]                          # [B, T, 4, 512], p_lane ~ N(0, 0.01)
```

Full gradients flow through `(K_mem, V_mem)` and `h_sync` back through all 4 Sync loops and Prelude (full BPTT).

### 4.3 Stage 2 — Underground Burrow: Fetch → Execute → Writeback (`b = 1 .. R_burrow`)

**Step A — Lane-aware stationary `mHC` controller (FP32):**

```text
sig_b   = W_sig(RMS(L_{b-1})).flatten(-2)                     # [B, T, 4 * 16 = 64] (lane-indexed!)
h_bar   = mean(L_{b-1}, dim=-2)                               # [B, T, 512]
d_feat  = W_delta(RMS(h_bar - h_sync))                        # [B, T, 64] (stationary progress cue)
raw     = W_mhc_out(SiLU(W_mhc_h(concat(sig_b, d_feat)))) + b_mhc   # [B, T, 36]

M_logits, aa_log, ba_log, am_log, bm_log, g_log = split(raw, [16, 4, 4, 4, 4, 4])

M_b     = SinkhornKnopp(M_logits.view(..., 4, 4), iters=12)   # doubly stochastic, max_sv <= 1.01
alpha_a = softmax(aa_log, dim=-1)                             # Fetch read weights in Δ^3
beta_a  = sigmoid(ba_log)                                     # Fetch write gates in (0, 1)^4
alpha_m = softmax(am_log, dim=-1)                             # Execute read weights in Δ^3
beta_m  = sigmoid(bm_log)                                     # Execute write gates in (0, 1)^4
gamma_b = sigmoid(g_log)                                      # Bounded convex h_sync anchor in (0, 1)^4
```

- **Asymmetric symmetry-breaking initialization (`W_mhc_out = 0`, `W_sig, W_delta, W_mhc_h ~ N(0, 0.02)`):**
  - `b_M = 3.0 * I_4 + 0.4 * P_shift` (near-identity doubly stochastic with slight cyclic `0 → 1 → 2 → 3 → 0` bias).
  - `b_aa = [+0.6, +0.2, -0.2, -0.6]` (Fetch reads primarily from Lanes 0–1).
  - `b_ba = [-0.2, +0.8, +0.4, -0.4]` (Fetch deposits retrieved memory into Lanes 1–2, preserving Lane 0).
  - `b_am = [-0.2, +0.6, +0.4, -0.2]` (Execute reads freshly fetched Lanes 1–2 alongside context).
  - `b_bm = [+0.2, +0.4, +0.8, +1.0]` (Execute writes deductions into Lanes 2–3; warm `0.55–0.73` gates).
  - `b_g  = [-2.2, -3.5, -3.5, -4.0]` (Lane 0 keeps `~10%` `h_sync` anchor; Lanes 1–3 act as deep working registers at `~1.8%–3%`).

**Step B — Fetch (Read-only associative cross-attention to latched memory, BF16):**

```text
u_a    = sum_{k=0}^{3} alpha_a[..., k:k+1] * L_{b-1, k}
z_a    = RMSNorm_attn_burrow(u_a)
Q_b    = PartialRoPE(RMSNorm_q_burrow(W_q_burrow(z_a)), pos)  # 32 RoPE + 32 Content-NoPE
d_attn = W_o_burrow(SDPA(Q_b, K_mem, V_mem, intra_doc_causal_mask))

L_mid  = L_{b-1} + beta_a * d_attn                            # writes fetched facts directly into 4 lanes
```

**Step C — Execute & Writeback (32-Expert Delta Micro-MoE + Sinkhorn Register Shuffle):**

```text
u_m   = sum_{k=0}^{3} alpha_m[..., k:k+1] * L_mid[..., k, :]
z_m   = RMSNorm_moe(u_m)
delta = RMS(u_m - h_sync)                                     # stationary progress cue
s     = W_router(concat(z_m, delta))                          # [32] raw logits (FP32)
idx   = Top2(s + b_bal)                                       # pooled aux-loss-free balancing
w     = softmax(s[idx], dim=-1)                               # unbiased top-2 routing weights (FP32)
d_moe = SwiGLU_shared(z_m) + sum_{j in idx} w_j * SwiGLU_j(z_m)

L_mix = einsum("...ij,...jd->...id", M_b, L_mid)              # doubly-stochastic register shuffle
L_b   = (1 - gamma_b) * L_mix + gamma_b * h_sync + beta_m * d_moe
```

### 4.4 Trapdoor Readout & Token-Wise Coda (after `b = R_burrow`)

```text
scores = einsum("...kd,kd->...k", RMS(L_final), W_ro) + b_ro  # [B, T, 4] per-lane self-scoring
w_out  = softmax(scores, dim=-1)
h_col  = sum_{k=0}^{3} w_out[..., k:k+1] * L_final[..., k, :]
h_out  = h_col + SwiGLU_coda(RMSNorm_coda(h_col))             # f_coda = 1,280 (token-wise)
logits = RMSNorm_final(h_out) @ E_vocab.T
```

**Aux-loss-free pooled load balancing:** `b_bal` (`[32]` FP32 non-gradient buffer, init `0`) updates after each optimizer step using selection fraction `f_i` pooled across all tokens and all Burrow loops (`target = 1/32 = 0.03125`, `eta_bal = 1e-3`, linearly decayed to `0` over the final `10%` of training).

**Residual initialization:** Standard projections and tied embeddings `N(0, 0.02)`; residual output projections (`W_o`, dense `W_down`, shared/routed `W_down`) scaled by `0.02 / sqrt(44)` (matching `21` executed attention/FFN branches at `R_total = 20`).

---

## 5. Exact Parameter Budget, Active Compute & Memory Footprint

### 5.1 Parameter Accounting

| Component | Shape / Calculation | Parameters |
| --- | --- | ---: |
| Tied embedding / LM head | `8,192 × 512` | 4,194,304 |
| Prelude dense block | Attn `786,432` + QK-Norm `128` + SwiGLU(`1,024`) `1,572,864` + 2 norms `1,024` | 2,360,448 |
| Dedicated Dense Sync Core | Attn `786,432` + QK-Norm `128` + SwiGLU(`1,024`) `1,572,864` + 2 norms `1,024` + convex anchor `98,816` | 2,459,264 |
| Trapdoor Memory Latch | `RMSNorm_mem (512)` + `W_k_latch, W_v_latch (262,144)` + `K_latch-Norm (64)` | 262,720 |
| Burrow Core Attention | `W_q_burrow (262,144)` + `W_o_burrow (262,144)` + `Q_burrow-Norm (64)` | 524,352 |
| Burrow shared micro-expert (`1 × f_e = 256`) | `3 × 512 × 256` | 393,216 |
| Burrow routed micro-experts (`32 × f_e = 256`) | `32 × 3 × 512 × 256` | 12,582,912 |
| Burrow delta router | `1,024 × 32` | 32,768 |
| Burrow RMSNorm scales | `2 × 512` (`burrow_attn`, `moe`) | 1,024 |
| 4-lane init offsets + sub-layer lane-aware `mHC` | `p_lane (2,048)` + `W_sig (8,192)` + `W_delta (32,768)` + `W_h (8,192)` + `W_out+b (2,340)` | 53,540 |
| Trapdoor readout gate + Token-wise Coda | Per-lane readout `(4 × 512 + 4)` + SwiGLU(`1,280`) `1,966,080` + norm `512` | 1,968,644 |
| Final RMSNorm | `512` | 512 |
| **Total trainable parameters** | **2-Stage Core (4 distinct blocks + latch + 4-lane mHC)** | **24,833,704** |

- **BF16 weights:** `47.37 MiB` total · `4.69 MiB` Sync Core · **`26.42 MiB` Burrow Core + Latch** (100% L2-resident across all burrow loops on RTX 5070 Ti).
- **FP32 optimizer state (weights + grads + AdamW `m, v`):** `378.9 MiB` (`0.370 GiB`).

### 5.2 Active Parameters, FLOPs & KV Cache vs. Loop Depth (`R_sync = 4`, `T = 2,048`)

Per sync loop: **`2.46M`** active params (dense—zero MoE dispatch!). Per burrow loop (skipping `W_k, W_v`): **`1.79M`** active params (**`3.41 MiB`** BF16 weight traffic per batch-1 burrow step).

| Depth (`R_sync + R_burrow`) | Total Loops `R` | Executed Blocks | Active Non-Emb Params | Ratio to Stored (`24.83M`) | Train FLOPs (`T = 2K`) | KV Cache (`T = 2K / 4K`) | Role |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `4 + 0` | `4` | `5` + Coda | `14.17M` | `0.57×` | `0.142 GF/tok` | `12.0 / 24.0 MiB` | Fast dense prompt prefill (exact!) |
| `4 + 4` | `8` | `9` + Coda | `21.59M` | `0.87×` | `0.211 GF/tok` | `12.0 / 24.0 MiB` | Light burrow / fast strike |
| `4 + 8` | `12` | `13` + Coda | `28.74M` | `1.16×` | `0.279 GF/tok` | `12.0 / 24.0 MiB` | Medium silent reasoning |
| **`4 + 12`** | **`16`** | **`17` + Coda** | **`35.90M`** | **`1.45×`** | **`0.348 GF/tok`** | **`12.0 / 24.0 MiB`** | **Primary deployment depth** |
| `4 + 16` | `20` | `21` + Coda | `43.06M` | `1.73×` | `0.416 GF/tok` | `12.0 / 24.0 MiB` | Deep training ceiling |
| `4 + 24` | `28` | `29` + Coda | `57.37M` | `2.31×` | `0.552 GF/tok` | `12.0 / 24.0 MiB` | OOD test-time burrow stretch |
| `4 + 28` | `32` | `33` + Coda | `64.53M` | `2.60×` | `0.620 GF/tok` | `12.0 / 24.0 MiB` | Extreme silent burrow stretch |

---

## 6. Pretraining Data Mix (Expanded Lua + Direct PrOntoQA + `lua_exec`)

### 6.1 6-Domain Stratified Mix (`trapdoor24_shards/`, `32 × 2,048 = 65,536` tok/update)

Built on `loop30_tokenizer` (`8,192` vocab) for full apples-to-apples parity with `shared_shards_v2`, `Quick`/`Mid`, and `math_lua_v1`:

| Domain | Seqs / 32-Seq Batch | Share | Tokens in `1.0B` | Unique Corpus & Anti-Overfitting Strategy | Est. Epochs | Train Loss Weighting |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| **`prose`** | `12` | **37.5%** | `375.0M` | `shared_shards_v2/prose` (`1.20B` FineWeb-Edu) | `0.31×` | Standard `1.0` |
| **`code`** | `6` | **18.75%** | `187.5M` | `shared_shards_v2/code` (`600M` algebraic-stack + Track B OSS; Track A strictly excluded) | `0.31×` | Standard `1.0` |
| **`science`** | `3` | **9.375%** | `93.75M` | `shared_shards_v2/science` (`400M` OpenWebMath + `200M` ArXiv) | `0.16×` | Standard `1.0` |
| **`lua`** | `4` | **12.5%** | **`125.0M`** | **50% real OSS Lua & docs** (`~60M` tok over `12.8M` `lua_corpus` → `~4.7×` epochs; 5% whole-doc holdout) + **50% procedural `lua_exec`** (`~65M` fresh Rust-generated, `lua.wasm`-verified Lua-5.4 direct execution snippets → `1.0×` epoch!) | `4.7×` OSS / `1.0×` exec | `1.0` on OSS; **Trapdoor upweighted** on `lua_exec` output spans |
| **`prontoqa`** | `4` | **12.5%** | **`125.0M`** | **100% Direct (Zero-CoT) Counterfactual Pairs:** scale `generate_prontoqa.py` within exact family-exclusion rules to **`400k` disjoint pairs (`18k` 1-hop [within the `19k` unreserved ceiling] + `150k` 2-hop + `232k` 3-hop = `800k` prompts ≈ `~70M` unique tok)** in plain text (`...\nTrue or false: ...\nAnswer: True<\|eos\|>`), lockstep twin-packed (`97.9%` utilization) for in-batch **Counterfactual Pair Batching**. Strictly disjoint from sealed `dev` (`3k`), `test_in_range` (`6k`), and `test_depth` (`4k`, **4–5 hops OOD**). | `~1.8×` | **4-role upweighted** (`w_prompt=0.25, w_answer=6.0, w_eos=1.0`, global-step norm) |
| **`synth`** | `3` | **9.375%** | `93.75M` | `shared_shards_v2/synth` (`300M` v2 audited pointer-chasing, Dyck/counter, Perm $S_5$, var tracking, arithmetic) | `0.31×` | **Trapdoor upweighted** on final answer spans |
| **Total** | **`32`** | **100%** | **`1,000M`** | Exact stratified 6-domain batch on every step | — | Val loss ALWAYS unweighted `1.0`! |

### 6.2 Procedural `lua_exec` Specification ("Mental Lua VM", `~65M` Fresh Tokens)

Designed strictly via procedural AST generation in Rust (`crates/hula-synth`, `< 5s` build, cross-verified on `10,000` samples against `data/lua_sft/lua.wasm` with `100.0%` match; AST-hash decontaminated against `MBPP-Lua`, `HumanEval-Lua`, `lua_sft`, and `math_lua_v1` `diagnostics`):

- **Six construct families (bounded values: ints `[-99, 99]`, arrays `2..8`, strings `2..10` chars):**
  1. *Sequential `local` state & `do ... end` scope shadowing* (`2–8` updates).
  2. *Lua truthiness & short-circuit idioms* (`0` and `""` truthy; only `false`/`nil` falsy; `a and b or c`).
  3. *Numeric `for i = a, b, step do ... end` loops & accumulators* (`1–6` iters in train; **`7–10` held out as OOD execution depth!**).
  4. *1-indexed tables, `#t`, dict keys, & Lua table pointer-chasing* (`p = nxt[p]`).
  5. *Core Lua 5.4 builtins* (`#s`, inclusive 1-indexed `string.sub`, `..`, `//`, floored `%`, `table.insert`/`remove`, `ipairs`).
  6. *Local helper functions & closures* (`1–3` call depth—forces non-local subroutine jumps into `(K_mem, V_mem)`).
- **Execution-depth buckets:** `D1` (`1–2` ops, `15%`), `D2` (`3–5` ops, `40%`), `D3` (`6–8` ops, `45%`), and **sealed OOD holdout `D4` (`9–14` ops)**.
- **25% Counterfactual Lua Mutation Pairs:** Twin programs differing by one minimal semantic edit (`> 2` → `> 3`, `t[2] = 1` → `5`, `step = 1` → `2`) that flips the output, paired in the same microbatch via **Counterfactual Pair Batching**.

---

## 7. Training Recipe & Pre-Training Maximization Stack (`1.0B` Tokens, `310.01 PF`)

### 7.1 Stage 1 — Pre-Training (`310.01 PF`, ~`1.5–1.85 hr` on RTX 5070 Ti)

- **Intra-Document Attention Masking (`doc_id`):** Compute `doc_id = (input_ids == eos_id).cumsum(-1)` (shifted by 1) and enforce `doc_id[q] == doc_id[k] and q >= k` via `flex_attention` / FlashAttention varlen across both Sync and Burrow attention—eliminating cross-puzzle contamination on `prontoqa`, `lua_exec`, and `synth` under 50% Content-NoPE.
- **Counterfactual Pair Batching:** Twin A and Twin B of PrOntoQA and counterfactual `lua_exec` pairs land in **separate rows of the same microbatch** (never the same context), cancelling label-prior gradients to exact zero on every step.
- **Trapdoor 4-Role Answer-Token Loss Upweighting (Global-Step Normalized):** On `prontoqa`, `lua_exec`, and `synth` training rows only, use `.role.bin` (`0=pad: 0.0`, `1=prompt: 0.25`, `2=answer body: 6.0` [pilot `6.0` vs `16.0`], `3=trailing EOS: 1.0`) plus `0.0` on `<|eos|> → next_doc` transitions, normalized by `global_weight_sum` across all microbatches in the optimizer step (val loss strictly unweighted `1.0`).
- **Token-Driven WSD (`80/20`) Schedule + High-Quality Cooldown + Atomic Resume:**
  - Driven strictly by `tokens_seen` (not raw steps, so `32k → 65k` batch-size warmup hits exact `800M` plateau!).
  - `0 – 100M` (warmup + early stable; scaled to `0–10M` in `100M` pilots so `R_burrow ∈ {12, 16}` is exercised!): `R_burrow ∈ {0, 4, 8}` (`0.211 GF/tok`); linear LR warmup over first `30M` tokens.
  - `100M – 800M` (stable plateau): constant peak LR, `R_burrow ∈ {4: 20%, 8: 30%, 12: 30%, 16: 20%}` (`0.313 GF/tok`). Save reusable **`ckpt_stable_800M.pt`** (with full loader/RNG/curriculum/optimizer resume state)!
  - `800M – 1,000M` (20% cooldown decay to `~1%` peak): deeper `R_burrow ∈ {8: 30%, 12: 40%, 16: 30%}` (`0.348 GF/tok`), high-signal cooldown domain shift, and decay-tail EMA/SWA checkpoint averaging.
- **Optimizer & Stability (Pilot-Validated):**
  - Primary candidate: **Muon** (5-step Newton-Schulz orthogonalized updates on 2D hidden matrices including all 32 experts for `~1.3–1.6×` sample efficiency + better Core Jacobian conditioning) + **AdamW** on embeddings, norms, routers, `p_lane`, and `mHC` (validated head-to-head vs. pure AdamW in the 10-min `100M` pilot).
  - **Z-Loss (`1e-4 * logsumexp(logits)^2`)** on output logits; full BPTT through all `R <= 20` loops (zero truncation); mandatory 20-step `R = 20` `bench.py` VRAM gate (`<= 12.0 GiB` reserved, `>= 2.0 GiB` free).
- **Stopgrad Shallow-Difficulty Diagnostic & Optional Weighting:** On `R_burrow ∈ {12, 16}` steps, evaluate detached `ce_4 = CE(b=4)` under `torch.no_grad()` to log live `burrow_gain = ce_4 - ce_final` per domain, and pilot-test `1 + α * clamp(stopgrad(ce_4), 0, 2)` weighting on reasoning answer tokens.

### 7.2 Stage 2 — "Burrow-to-Strike" Direct-Answer Specialization (`~25–30 min`)

1. **Stage 2A — Direct-Answer SFT (`~10–15 min`):** Zero-CoT answer+EOS loss on `PrOntoQA 100k`, `Reasoning Gym`, and compact `lua_sft` / `lua_exec` at `R_burrow ∈ {8, 12, 16}`. Clean ablation: **CoT-to-Burrow Logit Distillation** (distill a 5-min `reason.jsonl` CoT teacher's post-`</think>` answer logits into Trapdoor's no-CoT `R_burrow = 16` logits via `0.3 KL + 0.7 CE`).
2. **Stage 2B — Direct-Answer Verifiable Outcome RL (`GRPO / RLOO`, `~15 min`):** Fast `G = 16` rollouts (`1–12` tokens) using asymmetric prefill (`R_burrow = 0` on prompt, `12..16` on answer) with exact programmatic verifiers (`PrOntoQA`, `Reasoning Gym`, `lua.wasm`).
3. **Stage 2C — Post-Hoc Halting Evaluation:** Compare fixed `R_burrow`, latent fixed-point exit (`δ_b < τ`), and an optional frozen-backbone 513-param Value-of-Looping gate.

---

## 8. Custom Blackwell (`sm_120`) Kernel Targets

1. **`micro_moe_decode_v3` (`D = 512, F_e = 256, E = 32, K = 2`):** Adapts our verified `Shrew-16M` ZERO-SMEM kernel (`516 GB/s`, `20.4×` over eager) to `D = 512` (`2.25 MiB` BF16 traffic/step, 100% L2-resident; target `~4.5 µs` GPU time/step).
2. **`fused_mhc_sinkhorn_step`:** Single CUDA kernel fusing `W_sig(RMS(L))`, `W_delta(RMS(h_bar - h_sync))`, `128 → 64 → 36` `mHC` MLP, 12-step FP32 Sinkhorn on `[4, 4]`, and lane read/writeback.
3. **CUDA-Graphed Burrow Loop:** Captures the entire static-shape `R_burrow` loop (`[1, 1, 512]` query over preallocated `(K_mem, V_mem)`) in one CUDA Graph—targeting **`~7–10 ms` total for `16–24` silent burrow loops on the strike token**.

---

## 9. Matched Controls, 100M Pilot Plan & Falsifiable Kill-Switches

### Quick 10-Minute `100M`-Token Pilot Matrix (Before Full `1B` Run)
1. **Optimizer:** `Muon + AdamW` vs. `AdamW`-only (stability with 32 experts + `mHC` + sample efficiency).
2. **Lane width:** `K = 4` vs. `K = 2` vs. `K = 1` (`ctrl_single_lane`, `24.88M` params).
3. **Difficulty focusing:** Stopgrad `ce_4` answer weighting ON vs. OFF.
4. *(Optional)* **Core split:** 2-Stage Core (`24.83M`) vs. Shared-Core (`23.55M`).

### Full-Run Controls (`310.01 PF` Exact Match)
- **`ctrl_single_lane` (`24.88M`, `1.0B` tok):** Identical 2-Stage 32-expert MoE without 4-lane `mHC`.
- **`ctrl_dense_1pass` (`24.65M`, `L = 8, f = 1,152`, `1.564B` tok):** Non-looped dense transformer with identical Partial-RoPE, QK-Norm, intra-doc masking, WSD, and 6-domain mix.

### Zero-Training Kill-Switches (Same Checkpoint)
- **Asymmetric Burrow Equivalence Invariant:** Assert `max |logits(prompt_burrow=0, ans_burrow=B) - logits(prompt_burrow=B, ans_burrow=B)| == 0` (to matmul tolerance).
- **Burrow Depth Scaling Curve (`R_burrow ∈ {0, 4, 8, 12, 16, 20, 24, 28}`):** Val loss, `pointer_grid`, **`PrOntoQA` complete-pair accuracy** (1–3 hop ID **and** 4–5 hop OOD!), **`lua_exec` exact match** (`D1–D3` ID **and** `D4` 9–14 op OOD!), and all-permutation balanced `math_lua_v1` / `Reasoning Gym`.
- **4-Lane `mHC` Kill-Switch (`collapse_lanes`):** Overwrite `M_b = (1/4) 11^T` and `α_a = α_m = [0.25]*4` at eval; track pairwise lane cosine `cos(L_b[:, i], L_b[:, j])`.
- **Burrow Expert Kill-Switch (`freeze_burrow1_routing`):** Freeze top-2 expert selection across `b = 2..R_burrow` to Burrow-1's choice; plot `R_burrow × 32` expert heatmap.
