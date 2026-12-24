# Trapdoor Spider (`trapdoor24` / TrapdoorSpider-24M): Deep-Burrow Silent-Reasoning Looped Micro-MoE

**Codename:** `Trapdoor Spider` (`arch="trapdoor24"`, `models/trapdoor24/`, `runs/trapdoor24/`)  
**Version:** 0.2 · **Date:** 24 December 2026 · **Status:** concept specification (in active design; untrained)  
**Exact size:** **23,554,664** trainable parameters (`44.93 MiB` BF16 total; `26.42 MiB` BF16 L2-resident shared core; `2.05M` active params/sync loop; `1.79M` active params/burrow loop)

---

## 1. Core Idea & Lessons Learned from Previous Hula Models

A trapdoor spider sits hidden underground inside its burrow behind a hinged door—invisible from the outside while it senses vibrations and prepares—then springs the trapdoor open and strikes in a single decisive move.

**Trapdoor Spider** is a **23.55M-parameter heavily-looped transformer** purpose-built to execute **deep silent internal looping (`R = 8..20` in training, stretching to `28–32` at test time)** and then **emit the exact answer directly with zero chain-of-thought (CoT)**.

Every architectural and training decision directly addresses an empirically observed bottleneck in our previous Project Hula models and 2026 looped-transformer studies:

| Source / Precedent | Empirical Finding | Design Decision in Trapdoor Spider v0.2 |
| --- | --- | --- |
| **Shrew-16M** ([results](shrew16_results.md)) | Sparse `1` shared + routed micro-MoE with stationary `h - e` delta routing and pooled aux-loss-free balancing matched 29.4M Loop30 on prose with `0` dead experts and `41.3%` cross-loop switching (`+0.024` nat kill-switch). | **1-block 32-expert Micro-MoE Core** (`1` shared + `32` routed `f_e = 256`, `top-2`) giving `C(32,2) = 496` expert pairs per loop step and fine-grained deep looping (`R = 4..32`). |
| **Shrew-16M** ([results](shrew16_results.md)) | Narrow `2 KV`-head attention (`d = 384, kv_dim = 128`) crippled pointer chasing (`1.5–4.5%` vs. Loop30's `14.8%` and ProbeLoop's `21.3%`). | **Double KV bandwidth** to `d = 512`, **8Q / 4KV** (`d_head = 64, kv_dim = 256`), plus **50% Partial RoPE** (`32` positional + `32` pure-content associative lookup dims) and **Sync/Burrow QK-RMSNorm**. |
| **Shrew-16M + Kolokolov (2026)** ([arXiv:2611.29704](../2611.29704v1.pdf)) | Including `R = 1` in warmup or dual-exit loss collapses later loops into timid `4–5%` tweaks (`Shrew R=6`: `p_last_rel_delta = 5.7%`, `cos = 0.9982`). | **Strict depth floor `R_min = 4`** (`R_sync = 4`, never supervise `R = 1..2`), warm write-gate init (`β ≈ 0.65–0.73`), and **final-exit-only loss** over stochastic `R_burrow ∈ {4, 8, 12, 16}` (no forced premature guessing at Hop 1!). |
| **Schwethelm et al. (2026)** ([arXiv:2604.21106](../2604.21106v4.pdf)) | Single-lane recurrence only reaches `φ = 0.46`; **multi-lane Hyper-Connections** jump `φ` from `0.45 -> 0.65` (`+43%` capacity/loop), while **truncated BPTT** drops `φ` to `0.38`. | **Sub-Layer Lane-Aware 4-Lane `mHC`** (`4 × 512` Fetch-Execute-Writeback register scratchpad with 12-step FP32 Sinkhorn doubly-stochastic mixing + explicit step-0 symmetry breaking) + **full BPTT** through all `20` loops. |
| **ProbeLoop-50M** ([results](../probeloop50_results.md)) | Strict FP32 core was `~10×` slower (`4h 10m` for `200M` tok) and the finite-difference probe was falsified (`scramble_s = +0.0003`), yet **repeatedly cross-attending into a fixed contextual memory** beat 8-round ordinary recurrence by **`+7.5 pp` on `pointer_grid`** and **`+9.4 pp` on `shallow`**. | **BF16 autocast + Blackwell `F.grouped_mm`** (`~1.5–1.85 hr` / `1B` tok), zero unverified math tricks, and a **Sync → Latched-Memory Burrow** split giving non-drifting deep iteration with **$O(1)$ burrow KV cache**. |
| **Loop30 v0.2** ([results](loop30_results.md)) | Unsharing core RMSNorm scales across distinct pass roles (`+4k` params) unlocked Pass-2 specialization without breaking weight sharing. | **Separate stationary RMSNorm + Q-Norm scales** for Sync attention, Memory Latch, and Burrow attention (`+1,088` params total). |
| **Shrew-16M SFT & Math/Lua Audit** ([results](../shrew16_sft_v9_results.md), [audit](../math_lua_quality.md)) | Pure LM pretraining with uniform token loss wastes `97%+` of PrOntoQA/synth gradients on random prompt filler, leaving `0%` strict pass and `74.5%` letter-A bias. | **12.5% Lua (`OSS + Lua-5.4 Direct-Exec`) + 12.5% Direct PrOntoQA (`1M` fresh counterfactual prompts)** right in Stage 1 pretraining, paired with **Trapdoor Answer-Token Loss Upweighting (`w_prompt = 0.25, w_answer = 16.0`)** (`35×` stronger silent reasoning gradient into the burrow!). |

---

## 2. The Trapdoor Mechanism: `Sync` → `Latch` → `Burrow` → `Strike`

Trapdoor Spider splits deep recurrence into two mathematically decoupled phases executed by the **exact same stationary 1-block Micro-MoE Core**:

```text
  Tokens (up to 2,048 / 4,096; plain text, loop30_tokenizer 8,192 vocab)
         │
         ▼
  ┌────────────────────────────────────────────┐
  │  Tied Embeddings (8,192 × 512)             │
  └─────────────────────┬──────────────────────┘
                        ▼
  ┌────────────────────────────────────────────┐
  │  Prelude Block (×1 dense, SwiGLU 1,536)    │  e = Prelude(x)
  │  Init 4-lane scratchpad: L_0[k] = e + p[k] │  (learned lane offsets break step-0 symmetry)
  └─────────────────────┬──────────────────────┘
                        ▼
  ╔════════════════════════════════════════════════════════════════╗
  ║  PHASE 1 — SYNC LOOPS (r = 1 .. R_sync = 4)                    ║
  ║  • Full per-loop causal self-attention (parallel context prep) ║
  ║  • Fetch (Attn) -> Execute (32-expert MoE) -> Writeback (mHC)  ║
  ╚═════════════════════╤══════════════════════════════════════════╝
                        ▼
  ┌────────────────────────────────────────────┐
  │  TRAPDOOR MEMORY LATCH (×1 after R_sync)   │  K_mem, V_mem = Proj_KV(RMSNorm_mem(mean(L_4)))
  │  "Close the trapdoor"                      │  Fixed read-only contextual memory (O(1) burrow KV!)
  └─────────────────────┬──────────────────────┘
                        ▼
  ╔════════════════════════════════════════════════════════════════╗
  ║  PHASE 2 — BURROW LOOPS (b = 1 .. R_burrow; train 4..16,       ║
  ║                          test-time stretch 20..28+)            ║
  ║  • Same Core weights, skips W_k & W_v; Q_b cross-attends       ║
  ║    causally to latched (K_mem, V_mem) with 50% Content-NoPE    ║
  ║  • Sub-layer 4-lane Fetch-Execute-Writeback CPU cycle          ║
  ║  • Token-independent: R_burrow(t) has ZERO effect on j != t    ║
  ╚═════════════════════╤══════════════════════════════════════════╝
                        ▼
  ┌────────────────────────────────────────────┐
  │  TRAPDOOR READOUT & TOKEN-WISE CODA (×1)   │  Per-lane gated collapse + dense SwiGLU (1,536)
  │  "Spring open & strike"                    │  (No Coda attention -> exact per-token decoupling!)
  └─────────────────────┬──────────────────────┘
                        ▼
  ┌────────────────────────────────────────────┐
  │  Final RMSNorm + Tied LM Head              │  Direct answer output — zero CoT tokens
  └────────────────────────────────────────────┘
```

### Three Structural Guarantees

1. **Bit-for-bit exact asymmetric inference (zero train/test mismatch):** Because Burrow loops only *read* `(K_mem, V_mem)` and Coda has no cross-token attention, token `t`'s output logits depend **only** on `L_{R_sync}[t]`, `(K_mem[0..t], V_mem[0..t])`, and `R_burrow(t)`. During training, every token in a packed `2,048`-token sequence runs `R_sync + R_burrow` in parallel at peak tensor-core utilization; at inference, prompt tokens run **`R_sync = 4, R_burrow = 0`** (5-block prefill) while answer-trigger tokens independently run **`R_burrow = 12..28`** (`16–32` total loops!) with **exact numerical parity** to running `R_burrow` on the entire prompt.
2. **Cache-exact adaptive halting ("Trapdoor Trigger"):** Because `R_burrow(t)` is completely decoupled across tokens, easy tokens (`"the"`, `"local"`) can stop early when latent register change drops below threshold (`δ_b = RMS(h_bar_b - h_bar_{b-1}) / RMS(h_bar_b) < τ`), while hard deduction/execution tokens keep burrowing up to `R_burrow = 28` with **zero KV cache incompatibility**.
3. **$O(1)$ Burrow KV Cache:** Fixed at `1 (Prelude) + 4 (Sync) + 1 (Latched Mem) = 6` KV banks = **`12.0 MiB` at `T = 2,048`** (`24.0 MiB` at `T = 4,096`, BF16, batch 1) for **any** `R_burrow ∈ {0..32+}`.

---

## 3. Architecture Specification

| Component | Specification |
| --- | --- |
| Layout | **1 dense Prelude → 1 shared Micro-MoE Core × (`R_sync = 4` + `R_burrow`) → 1 token-wise dense Coda** |
| Hidden width | **512** |
| Attention | GQA: **8 query heads / 4 KV heads**, `d_head = 64` (`kv_dim = 256`, 2× Shrew-16M); **50% Partial RoPE** (`32` rotated dims base `10,000` + `32` unrotated pure-content dims); per-head **QK-RMSNorm** (separate `Q_sync` and `Q_burrow` scales) |
| Dense Prelude FFN | SwiGLU, intermediate width **1,536** (`3× d`) |
| Token-wise Coda | Per-lane readout gate (`[4, 512]` + bias `4`) + SwiGLU **1,536** + Pre-RMSNorm (no Coda self-attention) |
| Core Micro-MoE FFN | **1 always-on shared micro-expert** (`f_e = 256`) + **32 routed micro-experts** (`f_e = 256`, **top-2** active) → active SwiGLU width **768** per loop |
| Core Delta Router | Bias-free linear **`1,024 → 32`** on `concat(RMSNorm_moe(u_m), RMS(u_m - e))`, plus `32` non-gradient FP32 pooled load-balance biases `b_bal` |
| 4-Lane `mHC` Scratchpad | `K = 4` parallel `512`-dim registers (`L_0[k] = e + p_lane[k]`); **sub-layer lane-aware controller**: per-lane `W_sig(512 → 16)` + delta `W_delta(512 → 64)` → `128 → 64 → 36` (`M:16, α_a:4, β_a:4, α_m:4, β_m:4, γ:4`); 12-step FP32 Sinkhorn-Knopp doubly-stochastic mixing `M_r` |
| Normalization | Pre-RMSNorm (`eps = 1e-6`); Prelude (`2`), Core (`3`: `sync_attn`, `burrow_attn`, `moe`), Memory Latch (`1`), Coda (`1`), Final (`1`) |
| Vocabulary / context | **8,192-token** byte-level BPE (`loop30_tokenizer`, single-digit splitting, plain-text compatible with `Quick`/`Mid`/`math_lua_v1`); tied embedding/LM head; **2,048-token** primary context (`4,096` supported) |
| Execution depth | Fixed `R_sync = 4`; train stochastic `R_burrow ∈ {4, 8, 12, 16}` (`R_total ∈ {8, 12, 16, 20}`, mean `14.0`, strict `R_min = 4`); primary eval `R = 4 + 12 = 16`; test-time stretch `R_burrow ∈ {20, 24, 28}` (`R_total` up to `32`) |

---

## 4. Exact Loop Dynamics: The Fetch → Execute → Writeback Cycle

Define parameter-free FP32 RMS normalization along the feature dimension:

```text
RMS(v) = v / sqrt(mean(v^2) + 1e-6)
```

Let `e = Prelude(x)` (`[B, T, 512]`). Initialize the 4-lane scratchpad with learned symmetry-breaking offsets `p_lane ∈ R^{4 × 512}` (`init ~ N(0, 0.01)`):

```text
L_0[:, :, k, :] = e + p_lane[k]                           # [B, T, 4, 512]
```

### 4.1 One Loop Step (`r = 1 .. R_sync + R_burrow`)

**Step A — Lane-aware stationary `mHC` controller (FP32):**

Unlike a mean-pooled controller (which is blind to which lane holds which register), `W_sig` extracts a 16-dim signature from **each lane individually**:

```text
sig_r   = W_sig(RMS(L_{r-1})).flatten(-2)                 # [B, T, 4 * 16 = 64] (lane-indexed!)
h_bar   = mean(L_{r-1}, dim=-2)                           # [B, T, 512]
d_feat  = W_delta(RMS(h_bar - e))                         # [B, T, 64] (stationary progress cue)
raw     = W_mhc_out(SiLU(W_mhc_h(concat(sig_r, d_feat)))) + b_mhc   # [B, T, 36]

M_logits, aa_log, ba_log, am_log, bm_log, g_log = split(raw, [16, 4, 4, 4, 4, 4])

M_r     = SinkhornKnopp(M_logits.view(..., 4, 4), iters=12)   # doubly stochastic, max_sv <= 1.01
alpha_a = softmax(aa_log, dim=-1)                             # Attention read weights in Δ^3
beta_a  = sigmoid(ba_log)                                     # Attention write gates in (0, 1)^4
alpha_m = softmax(am_log, dim=-1)                             # MoE read weights in Δ^3
beta_m  = sigmoid(bm_log)                                     # MoE write gates in (0, 1)^4
gamma_r = sigmoid(g_log)                                      # Bounded convex prelude anchor in (0, 1)^4
```

- **Asymmetric symmetry-breaking initialization (`W_mhc_out = 0`, `W_sig, W_delta, W_mhc_h ~ N(0, 0.02)`):**
  - `b_M = 3.0 * I_4 + 0.4 * P_shift` (near-identity doubly stochastic with slight cyclic `0 → 1 → 2 → 3 → 0` bias).
  - `b_aa = [+0.6, +0.2, -0.2, -0.6]` (Fetch reads primarily from Lanes 0–1 at init).
  - `b_ba = [-0.2, +0.8, +0.4, -0.4]` (Fetch deposits retrieved memory primarily into Lanes 1–2, preserving Lane 0).
  - `b_am = [-0.2, +0.6, +0.4, -0.2]` (Execute reads freshly fetched Lanes 1–2 alongside context).
  - `b_bm = [+0.2, +0.4, +0.8, +1.0]` (Execute writes deductions primarily into Lanes 2–3; warm `0.55–0.73` gates).
  - `b_g  = [-2.2, -3.5, -3.5, -4.0]` (Lane 0 keeps `~10%` prelude anchor; Lanes 1–3 act as deep working memory at `~1.8%–3%` anchor).

**Step B — Fetch (Attention sub-layer, BF16 autocast):**

```text
u_a = sum_{k=0}^{3} alpha_a[..., k:k+1] * L_{r-1, k}      # [B, T, 512]

if r <= R_sync:                                           # Sync: per-loop causal self-attention
    z_a    = RMSNorm_attn_sync(u_a)
    Q_r    = PartialRoPE(RMSNorm_q_sync(W_q(z_a)), pos)   # 32 RoPE dims + 32 Content-NoPE dims
    K_r    = PartialRoPE(RMSNorm_k(W_k(z_a)), pos)
    V_r    = W_v(z_a)                                     # writes KV bank r
    d_attn = W_o(SDPA(Q_r, K_r, V_r, is_causal=True))
else:                                                     # Burrow: read-only cross-attention to latch
    z_a    = RMSNorm_attn_burrow(u_a)
    Q_r    = PartialRoPE(RMSNorm_q_burrow(W_q(z_a)), pos) # skips W_k, W_v!
    d_attn = W_o(SDPA(Q_r, K_mem, V_mem, is_causal=True)) # O(1) KV cache

L_mid = L_{r-1} + beta_a * d_attn                         # deposits fetched memory directly into 4 lanes!
```

**Step C — Execute & Writeback (32-Expert Delta Micro-MoE + Sinkhorn Register Shuffle):**

```text
u_m   = sum_{k=0}^{3} alpha_m[..., k:k+1] * L_mid[..., k, :]   # reads updated 4-lane scratchpad!
z_m   = RMSNorm_moe(u_m)
delta = RMS(u_m - e)                                           # stationary progress cue
s     = W_router(concat(z_m, delta))                           # [32] raw logits (FP32)
idx   = Top2(s + b_bal)                                        # pooled aux-loss-free balancing
w     = softmax(s[idx], dim=-1)                                # unbiased top-2 routing weights (FP32)
d_moe = SwiGLU_shared(z_m) + sum_{j in idx} w_j * SwiGLU_j(z_m)

L_mix = einsum("...ij,...jd->...id", M_r, L_mid)               # doubly-stochastic register shuffle
L_r   = (1 - gamma_r) * L_mix + gamma_r * e + beta_m * d_moe
```

### 4.2 Trapdoor Memory Latch (once, immediately after `r = R_sync = 4`)

```text
z_mem = RMSNorm_mem(mean(L_4, dim=-2))
K_mem = PartialRoPE(RMSNorm_k(W_k(z_mem)), pos)           # reuses Core W_k, W_v (0 extra matmul weights)
V_mem = W_v(z_mem)
```

During training, full gradients flow through `(K_mem, V_mem)` back through all 4 Sync loops and Prelude (full BPTT).

### 4.3 Trapdoor Readout & Token-Wise Coda (after `r = R_sync + R_burrow`)

```text
# Per-lane content readout: each lane k scores itself via w_ro[k] . RMS(L_final[k]) + b_ro[k]
scores = einsum("...kd,kd->...k", RMS(L_final), W_ro) + b_ro   # [B, T, 4]
w_out  = softmax(scores, dim=-1)
h_col  = sum_{k=0}^{3} w_out[..., k:k+1] * L_final[..., k, :]  # [B, T, 512]
h_out  = h_col + SwiGLU_coda(RMSNorm_coda(h_col))              # f_coda = 1,536 (token-wise)
logits = RMSNorm_final(h_out) @ E_vocab.T
```

**Aux-loss-free pooled load balancing:** `b_bal` (`[32]` FP32 non-gradient buffer, init `0`) updates after each optimizer step using selection fraction `f_i` **pooled across all tokens and all loops (Sync + Burrow combined)** with target `1/32 = 0.03125`, `eta_bal = 1e-3` linearly decayed to `0` over the final `10%` of training. Global pooling lets experts freely specialize into Sync/context-reading vs. Burrow/multi-hop-execution roles.

**Residual initialization:** Standard projections and tied embeddings `N(0, 0.02)`; residual output projections (`W_o`, dense `W_down`, shared and routed `W_down`) scaled by `0.02 / sqrt(44)` (matching `21` executed attention/FFN branches at `R_total = 20`).

---

## 5. Exact Parameter Budget, Active Compute & Memory Footprint

### 5.1 Parameter Accounting

| Component | Shape / Calculation | Parameters |
| --- | --- | ---: |
| Tied embedding / LM head | `8,192 × 512` | 4,194,304 |
| Prelude dense block | Attn `786,432` + QK-Norm `128` + SwiGLU(`1,536`) `2,359,296` + 2 norms `1,024` | 3,146,880 |
| Core attention (`8Q/4KV`, Partial-RoPE 50%) | `2 × 512² + 2 × 512 × 256` + QK-Norm (`Q_sync, Q_burrow, K` = `192`) | 786,624 |
| Core shared micro-expert (`1 × f_e = 256`) | `3 × 512 × 256` | 393,216 |
| Core routed micro-experts (`32 × f_e = 256`) | `32 × 3 × 512 × 256` | 12,582,912 |
| Core delta router | `1,024 × 32` | 32,768 |
| Core & latch RMSNorm scales | `4 × 512` (`sync_attn`, `burrow_attn`, `moe`, `mem`) | 2,048 |
| 4-lane init offsets + sub-layer lane-aware `mHC` | `p_lane (2,048)` + `W_sig (8,192)` + `W_delta (32,768)` + `W_h (8,192)` + `W_out+b (2,340)` | 53,540 |
| Trapdoor readout gate + Token-wise Coda | Per-lane readout `(4 × 512 + 4)` + SwiGLU(`1,536`) `2,359,296` + norm `512` | 2,361,860 |
| Final RMSNorm | `512` | 512 |
| **Total trainable parameters** | **3 distinct blocks + 4-lane mHC** | **23,554,664** |

- **BF16 weights:** `44.93 MiB` total · **`26.42 MiB` shared core** (fits inside RTX 5070 Ti L2 cache across loops).
- **FP32 optimizer state (weights + grads + AdamW `m, v`):** `359.4 MiB` (`0.35 GiB`).

### 5.2 Active Parameters, FLOPs & KV Cache vs. Loop Depth (`R_sync = 4`, `T = 2,048`)

Per sync loop: **`2.05M`** active params. Per burrow loop (skipping `W_k, W_v`): **`1.79M`** active params (**`3.41 MiB`** BF16 weight traffic per batch-1 burrow step).

| Depth (`R_sync + R_burrow`) | Total Loops `R` | Executed Blocks | Active Non-Emb Params | Ratio to Stored (`23.55M`) | Train FLOPs (`T = 2K`) | KV Cache (`T = 2K / 4K`) | Role |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `4 + 0` | `4` | `5` + Coda | `13.71M` | `0.58×` | `0.139 GF/tok` | `12.0 / 24.0 MiB` | Fast prompt prefill (exact!) |
| `4 + 4` | `8` | `9` + Coda | `21.13M` | `0.90×` | `0.209 GF/tok` | `12.0 / 24.0 MiB` | Light burrow / fast strike |
| `4 + 8` | `12` | `13` + Coda | `28.29M` | `1.20×` | `0.277 GF/tok` | `12.0 / 24.0 MiB` | Medium silent reasoning |
| **`4 + 12`** | **`16`** | **`17` + Coda** | **`35.45M`** | **`1.51×`** | **`0.345 GF/tok`** | **`12.0 / 24.0 MiB`** | **Primary deployment depth** |
| `4 + 16` | `20` | `21` + Coda | `42.61M` | `1.81×` | `0.413 GF/tok` | `12.0 / 24.0 MiB` | Deep training ceiling |
| `4 + 24` | `28` | `29` + Coda | `56.92M` | `2.42×` | `0.549 GF/tok` | `12.0 / 24.0 MiB` | OOD test-time burrow stretch |
| `4 + 28` | `32` | `33` + Coda | `64.08M` | `2.72×` | `0.617 GF/tok` | `12.0 / 24.0 MiB` | Extreme silent burrow stretch |

---

## 6. Pretraining Data Mix (Expanded Lua + Direct PrOntoQA) & Training Recipe

### 6.1 6-Domain Stratified Pretraining Mix (`trapdoor24_shards/`, `32 × 2,048 = 65,536` tok/update)

Built on `loop30_tokenizer` (`8,192` vocab) for full compatibility with `shared_shards_v2`, `Quick`/`Mid`, and `math_lua_v1`, while expanding **Lua (`12.5%`, `2.7×` Gecko)** and **Direct PrOntoQA (`12.5%`, `2×` Gecko, 100% zero-CoT)**:

| Domain | Seqs / 32-Seq Batch | Share | Tokens in `1.0B` | Unique Corpus & Anti-Overfitting Strategy | Est. Epochs | Train Loss Weighting |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| **`prose`** | `12` | **37.5%** | `375.0M` | `shared_shards_v2/prose` (`1.20B` FineWeb-Edu) | `0.31×` | Standard `1.0` |
| **`code`** | `6` | **18.75%** | `187.5M` | `shared_shards_v2/code` (`600M` algebraic-stack + Track B OSS; Track A holdout strictly excluded) | `0.31×` | Standard `1.0` |
| **`science`** | `3` | **9.375%** | `93.75M` | `shared_shards_v2/science` (`400M` OpenWebMath + `200M` ArXiv) | `0.16×` | Standard `1.0` |
| **`lua`** | `4` | **12.5%** | **`125.0M`** | **50% real OSS Lua & docs** (`~60M` tok over `12.8M` `lua_corpus` → `~4.7×` epochs; 5% whole-doc val holdout) + **50% Lua-5.4 Direct Execution** (`~65M` fresh WASM-verified 3–12 line Lua snippets → bare `Output: <val>`, zero CoT → `1.0×` epoch!) | `4.7×` OSS / `1.0×` exec | Standard `1.0` on OSS; **Trapdoor upweighted** on `lua_exec` `Output:` spans |
| **`prontoqa`** | `4` | **12.5%** | **`125.0M`** | **100% Direct (Zero-CoT) Counterfactual Pairs:** expand `scripts/generate_prontoqa.py` to **`500k` fresh disjoint 1–3 hop pairs (`1,000,000` prompts ≈ `90M` unique tok)** formatted in plain text (`...\nTrue or false: ...\nAnswer: True<\|eos\|>`). Strictly disjoint from sealed `dev` (`3k`), `test_in_range` (`6k`), and `test_depth` (`4k`, **4–5 hops OOD**). | `~1.4×` *(no template memorization!)* | **Trapdoor upweighted** (`w_prompt = 0.25, w_answer = 16.0`) |
| **`synth`** | `3` | **9.375%** | `93.75M` | `shared_shards_v2/synth` (`300M` v2 audited pointer-chasing, Dyck/counter, Perm $S_5$, var tracking, arithmetic) | `0.31×` | **Trapdoor upweighted** on final answer spans |
| **Total** | **`32`** | **100%** | **`1,000M`** | Exact stratified 6-domain batch on every optimizer step | — | Val loss ALWAYS unweighted `1.0`! |

#### Why Two Additions Make This Mix Uniquely Effective for Silent Looping

1. **Trapdoor Answer-Token Loss Upweighting (`w_prompt = 0.25, w_answer = 16.0`):**
   - Under uniform LM cross-entropy on a 76-token PrOntoQA direct prompt (`75` prompt tokens + `1` `True/False` answer token), **`98.7%`** of the gradient is wasted predicting random nonce words (`jelpus`, `bompus`, `yimpus`), leaving only **`1.3%`** for the answer token that actually requires multi-hop looping!
   - Upweighting the plain-text answer span after `\nAnswer:` / `\nOutput:` (up to `<|eos|>`) by `16.0` while downweighting the prompt filler to `0.25` raises the answer gradient share from **`1.3% → 46%` (`35×` stronger reasoning gradient directly into the 20 burrow loops!)**—with **zero extra special tokens** and **unweighted `1.0` validation NLL** preserved everywhere.
2. **Lua-5.4 Direct Execution (`lua_exec`, `~65M` fresh tokens):**
   - Solves two problems at once: keeps real OSS `lua_corpus` at a safe `~4.7` epochs even at `12.5%` total Lua share, AND forces the model to **mentally simulate Lua 5.4 control flow, 1-indexed tables, arithmetic, string ops, and closures inside its 4-lane burrow loops** before emitting the bare output!

### 6.2 Stage 1 — Deep-Looped Foundation Pretraining (`1.0B` tokens, `300.50 PF`, ~`1.5–1.85 hr`)

- **Strict `R_min = 4` Deep Stochastic Burrow Curriculum (Full BPTT, zero truncation):**
  - `0 – 100M` tokens (warmup): `R_sync = 4`, sample `R_burrow ∈ {0, 4, 8}` uniformly (`R_total ∈ {4, 8, 12}`, mean `8.0`, `0.208 GF/tok`).
  - `100M – 1,000M` tokens (main): `R_sync = 4`, sample `R_burrow` from `{4: 20%, 8: 30%, 12: 30%, 16: 20%}` per optimizer update (`R_total ∈ {8, 12, 16, 20}`, mean `14.0`, `0.311 GF/tok`).
  - **Final-exit-only loss:** Because `R_burrow` is already sampled stochastically across `{4, 8, 12, 16}`, we do **not** attach an auxiliary loss to early loops (`r = 1..4`)—preventing both Kolokolov's `R = 1` collapse and premature guessing before multi-hop chains finish!
- **Hardware & Memory Discipline (RTX 5070 Ti, `16 GB` VRAM):**
  - BF16 autocast with FP32 norms, `mHC` Sinkhorn mixing, router softmax, loss reduction, and AdamW `(0.9, 0.95)`, `eps = 1e-8`, peak LR **`4e-4`**, `300`-step linear warmup, cosine decay to **`4e-5`**, weight decay **`0.1`** (excluding norms, embeddings, `p_lane`, biases), grad clip **`1.0`**.
  - Mandatory pre-run **`bench.py` acceptance gate**: 20 warmed-up worst-case `R = 4 + 16 = 20` full-BPTT updates at `batch_tokens = 65,536` (`B_micro ∈ {2, 4}`) must pass **`<= 12.0 GiB`** peak PyTorch reserved memory with **`>= 2.0 GiB`** free VRAM (enabling per-loop `use_reentrant=False` checkpointing only if needed).

### 6.3 Stage 2 — "Burrow-to-Strike" Direct-Answer Specialization (`~25–30 min`)

1. **Stage 2A — High-Precision Direct-Answer SFT (`~10–15 min`):**
   - Loss strictly on answer + `<|eos|>` (zero CoT tokens) across:
     - `PrOntoQA 100k` counterfactual pairs (1–3 hop train; hold out 4–5 hop `test_depth`),
     - `Reasoning Gym` verifiable direct-answer tasks (boolean expressions, ordering, swap tracking, multi-step arithmetic, graph/pointer traversal—balanced answer labels),
     - Compact Lua SFT + Lua-5.4 direct execution / prediction (`data/sft_reviewed_v9/lua_sft` + fresh WASM-verified Lua micro-tasks).
   - Sample `R_burrow ∈ {8, 12, 16}` to sharpen deep silent computation; optionally ablate **CoT-to-Burrow Logit Distillation** (matching a temporary CoT teacher's post-proof answer distribution into Trapdoor's no-CoT `R_burrow = 16` logits via KL + CE).
2. **Stage 2B — Direct-Answer Verifiable Outcome RL (`GRPO / RLOO`, `~15 min`):**
   - Roll out `G = 16` short direct answers (`1–12` tokens) per prompt using fast asymmetric prefill (`R_burrow = 0` on prompt, `R_burrow = 12..16` on answer) and reward exact verified correctness (`+1 / 0`) across PrOntoQA, Reasoning Gym, and Lua WASM.

---

## 7. Custom Blackwell (`sm_120`) Kernel Targets

Directly extending our verified `Shrew-16M` kernel stack (`micro_moe_decode_v2` ZERO-SMEM hit `516 GB/s`, `20.4×` over eager):

1. **`micro_moe_decode_v3` (`D = 512, F_e = 256, E = 32, K = 2`):**
   - Single-launch `ZERO-SMEM` Blackwell kernel loading only `1` shared + `2` active micro-experts (`2.25 MiB` BF16 traffic, 100% L2-resident across all `12–32` burrow iterations; target `~4.5 µs` GPU time/step).
2. **`fused_mhc_sinkhorn_step`:**
   - Single fused FP32/BF16 CUDA kernel computing `W_sig(RMS(L))`, `W_delta(RMS(h_bar - e))`, the `128 → 64 → 36` `mHC` MLP, 12-step Sinkhorn-Knopp on `[4, 4]`, and lane read/writeback—eliminating all Python launch overhead across `16–32` burrow steps.
3. **CUDA-Graphed Burrow Loop:**
   - Because every burrow iteration executes identical static shapes (`[1, 1, 512]` query against static preallocated `(K_mem, V_mem)`), capture the entire `R_burrow` loop in one CUDA Graph—targeting **`~7–10 ms` total for `16–24` silent burrow loops on the strike token** (faster than emitting 2 text CoT tokens!).

---

## 8. Matched Controls & Falsifiable Kill-Switch Diagnostics

Every architectural bet in Trapdoor Spider has an explicit control or zero-training kill-switch:

### Matched Controls (`300.50 PF` Compute Budget)
1. **`ctrl_single_lane` (`23.60M`):** Identical 32-expert Micro-MoE + Sync/Burrow + Partial-RoPE + QK-Norm, but `K = 1` lane (standard Shrew convex anchor, no 4-lane `mHC`). Isolates the exact gain of the 4-lane Fetch-Execute-Writeback scratchpad.
2. **`ctrl_dense_1pass` (`23.47M`, `L = 7, f = 1,280`, Partial-RoPE + QK-Norm):** Non-looped dense transformer trained on the exact same 6-domain mix for `1.626B` tokens (`300.50 PF` exact match). Isolates whether deep Sync+Burrow looping beats standard non-looped scaling.
3. **`ctrl_unweighted_loss` (Pilot Ablation, `100M` tok):** Same `trapdoor24` trained with uniform `1.0` loss on `prontoqa`/`lua_exec`/`synth` vs. Trapdoor answer-token upweighting (`0.25 / 16.0`), quantifying the exact gain of answer-focused pretraining gradients.

### Zero-Training Kill-Switches (Same Trained Checkpoint)
- **Asymmetric Burrow Equivalence Invariant:** Assert `max |logits(prompt_burrow=0, ans_burrow=B) - logits(prompt_burrow=B, ans_burrow=B)| == 0` (to matmul tolerance).
- **Burrow Depth Scaling Curve (`R_burrow ∈ {0, 4, 8, 12, 16, 20, 24, 28}`):** Track val loss, `pointer_grid`, **`PrOntoQA` paired accuracy** (1–3 hop ID **and** 4–5 hop OOD!), **`lua_exec` exact match**, and position-balanced `Reasoning Gym` / `math_lua_v1`. If accuracy does not climb with `R_burrow`, the burrow isn't reasoning.
- **4-Lane `mHC` Kill-Switch (`collapse_lanes`):** Overwrite `M_r = (1/4) 11^T` and `α_a = α_m = [0.25]*4` at eval time. Also log pairwise lane cosine `cos(L_r[:, i], L_r[:, j])` across `r = 1..28` to verify lanes actually specialize instead of collapsing.
- **Cross-Loop Expert Kill-Switch (`freeze_sync_routing`):** Freeze every token's top-2 experts during Burrow to its last Sync-loop selection, plus plot the `(Sync vs Burrow) × 32` expert heatmap.
- **Counterfactual & Permutation Hygiene:** Always report **complete-pair accuracy** on PrOntoQA (both rule-flipped twins must pass) and **all-permutation balanced accuracy** on multiple-choice tasks.

---

## 9. Open Design Questions to Keep Refining

1. **Burrow-phase attention self-visibility:** During Burrow loop `b`, `Q_b[t]` attends to `(K_mem[0..t], V_mem[0..t])`. Should `Q_b[t]` attend strictly to the latched `K_mem[0..t]` (current spec: cleaner, zero extra K/V projections, strictly contractive), or also include a 1-slot dynamic self-key `(k_self_b, v_self_b)`? *(Current hypothesis: unnecessary because `L_r[t]` already holds the full 4-lane self-state directly, so attending purely to `K_mem` prevents self-attention collapse—worth confirming!)*
2. **Optional `K_pause` silent burrow positions in Stage 2:** Keep Stage 1 100% pure vertical looping (zero special pause tokens), then test in Stage 2 whether `K_pause ∈ {0, 2, 4}` silent tokens before `<answer>` complements `R_burrow = 16` on multi-variable Lua/math tasks where 4 lanes × 1 position may saturate.
3. **Lua direct-execution generator scope:** Define the exact procedural grammar for the `65M`-token `lua_exec` corpus (variables, arithmetic, `if/elseif`, `for` loops up to 8 iters, 1-indexed tables, string methods, local helper functions, closures) and verify difficulty buckets (1-step → 12-step execution depth) with strict holdout templates so OOD execution depth is measurable.
4. **Adaptive halting threshold vs. fixed burrow:** Once a 100M pilot trains, measure the correlation between latent convergence `δ_b` and actual answer flip rate to decide whether a post-training state-delta threshold alone gives near-lossless compute savings.
