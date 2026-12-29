# ProbeLoop-50M (`probeloop50`)

<p align="center">
  <img src="assets/probeloop50.jpg" alt="ProbeLoop-50M Mascot" width="640" />
</p>

> **The short version:** ProbeLoop-50M is a **50.1M-parameter** recurrent transformer that asks whether a looped 4-block core can actively **probe** its own frozen context memory `C` using paired positive/negative perturbations (`h ± a·u`), measure the signed directional response `s_new = (y+ − y−) / (2a)` in **strict IEEE FP32**, and feed that sensitivity back into its next thought.

---

## How ProbeLoop-50M Works (In Plain English)

Most looped transformers simply feed their hidden state `h` back through the same layers again. **ProbeLoop-50M** instead turns every recurrent round into a **finite-difference directional probe** of a fixed cross-attention core `F(·; C)`:

```text
  Tokens (up to 4,096)
         │
         ▼
  ┌──────────────────────────┐
  │   Tied Token Embeddings  │   8,192 vocab × 640 width
  └────────────┬─────────────┘
               ▼
  ┌──────────────────────────┐
  │     Input Blocks (×2)    │   in0, in1 (BF16 self-attention)
  └────────────┬─────────────┘
               │
               ├──▶ Frozen Memory C = RMSNorm(h_0)  (projects core K,V ONCE in FP32)
               ▼
       ╭───────┴──────────────────────────────────────────────╮
       │  Round r = 1..R   (Train: R ∈ {2,3,4}, Eval: R = 4)  │
       │  Strict IEEE FP32 (allow_tf32=False) in paired core  │
       │                                                      │
       │   1. Probe direction:   u = unit_norm(P(h, s))       │  P: 2d → 80 → d
       │   2. Step scale:        a = 0.1 · max(RMS(h), 1e-3)  │
       │   3. Paired core eval:  y+ = F(h + a·u; C)           │  4-block cross-attn
       │                         y- = F(h - a·u; C)           │  over frozen K,V(C)
       │   4. Signed response:   d  = (y+ − y-) / (2a)        │  ≈ J_F(h)·u
       │                         s_new = clip_rms(d, 5.0)     │
       │   5. State update:      h ← ½(y+ + y-)               │
       │                             + 0.1 · U(u, s_new, s)   │  U: 3d → 160 → d
       ╰───────┬──────────────────────────────────────────────╯
               ▼
  ┌──────────────────────────┐
  │    Output Blocks (×2)    │   out0, out1 (BF16 self-attention)
  └────────────┬─────────────┘
               ▼
  ┌──────────────────────────┐
  │  Final RMSNorm + LM Head │   Shares weights with input embeddings
  └────────────┬─────────────┘
               ▼
          Next Token
```

### Why It's Built This Way
1. **Frozen memory `C` + single KV projection:** Core K and V are projected **once** from `C` and reused across both branches (`+` and `−`) and all `R` rounds, keeping KV size fixed at **`60 MiB`** regardless of round count `R`.
2. **Strict IEEE FP32 inside the paired core:** Central-difference subtraction `(y+ − y−) / (2a)` loses precision in BF16/TF32; locking the paired core to strict IEEE FP32 preserves exact JVP agreement (`cos > 0.99999`).
3. **Built-in falsification tests:** Every checkpoint can be evaluated under `normal`, `scramble_s` (scramble the signed response `s_new` across tokens), and `zero_u` (zero out `U` completely), plus an exact FLOP-matched **Ordinary Recurrence control** (`stage2b_ctrl_recurrence`, `R ∈ {4,6,8}`, `201.5M` tokens).

---

## Numbers at a Glance

| Property | Value |
| --- | --- |
| **Exact parameters** | `49,491,200` (`warmstart`) · **`50,054,400`** (`probe`: `+563,200` for `P` and `U`; $P(d) = 109.375\,d^2 + 8210\,d$) |
| **Architecture** | `2` input + `4` shared cross-attn core × `R` + `2` output (`d=640`, `d_ff=2,240`, GQA `10Q/5KV`, `h_d=64`) |
| **Controllers** | Probe `P`: `1280 → 80 → 640` · Update `U`: `1920 → 160 → 640` |
| **Context & vocab** | `4,096` tokens, `8,192` byte-level BPE (`60%` FineWeb-Edu prose / `30%` algebraic-stack code / `10%` `hula-synth`) |
| **Persistent KV (`B=1, T=4096`)** | `40.0 MiB` (`warmstart`, BF16) · **`60.0 MiB`** (`probe`, BF16 in/out + FP32 frozen core; independent of `R`) |
| **RTX 5070 Ti inference (`B=1`)** | `warmstart`: prefill `10.8 ms` @ 4K, decode `1.63 ms/tok` · `probe (R=4, FP32)`: prefill `131.8 ms`, decode `3.46 / 3.98 / 8.57 ms/tok` (`@256/1024/3840`) |
| **Training bottleneck (`B=1, T=4K, R=3`)** | `301.4 ms/step` (`7.7 GiB` uncheckpointed): `55.5%` FP32 cross-attn, `30.1%` core GEMMs, `~7.0%` probe/SwiGLU/norm/RoPE |

---

## Experimental Results Summary (Complete: Stage 1, Stage 2A & Stage 2B)

- **Stage 1 (`stage1_warmstart`, `1B` tok, BF16):** Done & evaluated (`1h 46m`, `145.9k tok/s`).
- **Stage 2A (`stage2a_probeloop50`, `+200M` tok, `272.04 PF`, `R ∈ {2,3,4}`, strict FP32 core):** Done, evaluated & X-Rayed (`4h 10m`).
- **Stage 2B (`stage2b_ctrl_recurrence`, `+201.5M` tok, `272.19 PF`, `R ∈ {4,6,8}`, strict FP32):** Done, evaluated & X-Rayed (`5h 04m`).

### Stage 1 vs. Stage 2A vs. Stage 2B Quantitative Results

| Metric | Stage 1 (`1B`, 1-pass) | Stage 2A ProbeLoop (`R=4`) | Stage 2B Ord. Recurrence (`R=8`) |
| --- | ---: | ---: | ---: |
| **Eval Val Loss (`12` batches)** | `2.4873` | **`2.4857`** | `2.5054` |
| — `prose` / `code` / `synth` | `3.1931` / `1.5663` / `1.0159` | **`3.1910`** / **`1.5666`** / **`1.0107`** | `3.2124` / `1.5885` / `1.0143` |
| **Quick 4K `prose` / `code` / `blimp`** | `3.409` / `2.030` / `92.2%` | **`3.400`** / **`2.033`** / **`87.5%`** | `3.419` / `2.054` / `82.8%` |
| **Synth `val_id` / `val_ood` EM** | `9.0%` / `7.5%` | `11.5%` / **`10.0%`** | **`11.7%`** / `8.3%` |
| **Pointer-Chasing `GRID` EM** | `5.5%` (Quick `7.5%`) | **`20.0%`** (Quick **`21.3%`**) | `12.7%` (Quick `13.8%`) |
| **Edit-Sens `base` EM** | `10.5%` | **`23.5%`** | `17.0%` |

- **Round sweeps (`4`-batch val loss):** Stage 2A best at **`R=2: 2.6418`** (`R=4: 2.6561`); Stage 2B best at **`R=4: 2.6586`** (`R=6: 2.6614`, `R=8: 2.6761`). Stage 2A beat FLOP-matched Stage 2B across every LM loss and pointer-chasing metric, though `scramble_s` / `zero_u` ablations below show the gain came from better-conditioned `2–4` round recurrence + `u` residual shortcut rather than signed probe feedback `s_new`.

### Critical Mechanistic Finding: `U` Bypassed `s_new` via `u`

| Eval Condition (Stage 2A, `R=4`) | Val Loss (`4` batches) | `val_id` EM (`100`) | `pointer_grid` EM (`100`) |
| --- | ---: | ---: | ---: |
| **`normal`** | `2.6561` | `13.0%` | `21.0%` |
| **`scramble_s`** *(scramble signed response `s_new`)* | `2.6564` (**`+0.0003`**) | `11.0%` | **`21.0%`** *(0 drop)* |
| **`zero_u`** *(disable `U` completely)* | `2.7007` (**`+0.0445`**) | **`15.0%`** | **`24.0%`** *(+3 pp higher)* |

Cross-attention recurrence drove the **`3.6×` pointer-chasing jump**, while `U(u, s_new, s)` learned to lean **`3.8×–5.7×` harder on `u`** (as an extra residual MLP on `h`) than on the signed probe response `s_new`.

---

## Model X-Ray Diagnostics (`stage2a_probeloop50`, Step 1,526)

Full `--tier deep` inspection via `shared.inspection.runner` (`19.1s` on RTX 5070 Ti; `base_ckpt = runs/probeloop50/stage1_warmstart/ckpt_final.pt`):

### 1. Dead Neurons, Sparsity & Verified Taylor Pruning Curve
- **SwiGLU neurons (`17,920` total):** **`0` dead (`0.0%`)**, `0` nullspace, `0` constant-bias; **`5,376` active (`30.0%`)** + **`12,544` sparse specialists (`70.0%`)** — substantially sparser than Loop30 (`49%`).
- **Controllers:** `probe_P` (`80` units: `64` active, `16` sparse specialists, `0` dead); `update_U` (`160` units: `160` active, `0` dead).
- **Verified Taylor Pruning Curve** (zeroing lowest `|act · grad|` neurons on diagnostic validation, baseline `3.2396`):

| Pruned MLP Fraction | `0%` | `5%` | `10%` | `20%` | `35%` | `50%` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Diagnostic Val Loss** | `3.2396` | `3.2579` | `3.2957` | `3.4263` | `3.8530` | `5.6614` |
| **`Δval_loss` (nats)** | `+0.000` | **`+0.018`** | **`+0.056`** | **`+0.187`** | **`+0.613`** | **`+2.422`** |

### 2. Attention Head Knockout (`80` Heads, Exact `Δval_loss`)
- **Power-law head importance:** `35 / 80` heads (`43.8%`) change val loss by `< 0.005` nats when ablated (`5` slightly negative, lowest `core3.h6: -0.0025`, `core0.h5: -0.0010`), while **3 keystone heads** dominate:
  - Top 5 critical heads: **`core1.h9` (`+0.1972`)**, **`out0.h8` (`+0.1821`)**, **`core0.h1` (`+0.1083`)**, `out1.h1` (`+0.0719`), `out1.h7` (`+0.0514`).

### 3. Spectral Decomposition, Core Jacobian & Controller Rank Collapse
- **Exact Core Jacobian (`torch.func.jacrev`, FP32):**
  - **Mean Spectral Radius $\rho(J_F)$:** **`2.170`** (`40.8%` expansive modes $|\lambda| > 1.05$, `50.1%` contractive modes $|\lambda| < 0.95$).
  - **Probe Rayleigh Gain ($\|J_F v\| / \|v\|$ along learned `v = P(h)`):** **`1.194×`** — the learned probe direction aligns only weakly with expansive eigenmodes (far below $\rho(J_F) = 2.170$).
- **Weight & Delta-Weight SVD (`Stage 1 → Stage 2A`, `61` W / `57` ΔW matrices):**
  - **Headline finding — `update_controller.fc2.weight` rank collapse:** `rel_rank = 0.552`, **`rank_90 = 15` (out of `160`)**, and **`68.2%` of its spectral energy collapsed into its top-1 singular vector**! This directly corroborates the `U`-slice attribution (`drop_u_diff` = `0.0733` vs `drop_snew_diff` = `0.0129` in R1 [`5.7×`], and `0.0686` vs `0.0145` in R2 [`4.7×`]).
  - By contrast, `update_controller.fc1.weight` stayed full-rank (`rel_rank = 0.980`, `rank_90 = 133/160`), and pretrained trunk weights drifted only `5.3%–8.8%` (`rel_fro_change`).
- **Activation PCA trajectory across rounds:**
  - Residual RMS grows smoothly across rounds (`r1: 0.486 → r2: 0.654 → r3: 0.719 → r4: 0.785`) while relative step size decays (`1.621 → 0.456 → 0.163 → 0.142`) and effective rank steadily focuses (`r1: 236.4 → r2: 220.6 → r3: 205.9 → r4: 196.1 → out1: 108.9`, `PR = 23.5`).

---

## Quickstart Commands

```bash
# 1. Run unit tests (21 tests: exact P(d) params, FP32 central-diff JVP parity, causality, KV cache)
uv run python -m pytest -v models/probeloop50/tests/

# 2. Pre-run RTX 5070 Ti VRAM & latency benchmark
uv run python -m models.probeloop50.bench

# 3. Full Stage 1 -> Stage 2A -> Stage 2B training
uv run python -m models.probeloop50.train --stage warmstart
uv run python -m models.probeloop50.train --stage probe --init-from runs/probeloop50/stage1_warmstart/ckpt_final.pt --micro-batch-size 1 --no-grad-checkpoint
uv run python -m models.probeloop50.train --stage ctrl_recurrence --init-from runs/probeloop50/stage1_warmstart/ckpt_final.pt --micro-batch-size 1 --no-grad-checkpoint

# 4. Evaluate (round sweep + scramble_s / zero_u ablations + edit sensitivity)
uv run python -m models.probeloop50.eval \
  --ckpt runs/probeloop50/stage2a_probeloop50/ckpt_final.pt \
  --data-dir "$HULA_DATA_DIR/probeloop50_shards" \
  --synth-eval-dir "$HULA_DATA_DIR/probeloop50_synth/eval" \
  --tokenizer "$HULA_DATA_DIR/loop30_tokenizer/tokenizer.json" \
  --val-batches 12 --max-em 200 --round-sweep 1,2,3,4,6

# 5. Run deep Model X-Ray (writes report.json + standalone report.html; live at http://localhost:8787/xray)
uv run python -m shared.inspection.runner \
  --ckpt runs/probeloop50/stage2a_probeloop50/ckpt_final.pt \
  --base-ckpt runs/probeloop50/stage1_warmstart/ckpt_final.pt \
  --data-dir "$HULA_DATA_DIR/probeloop50_shards" \
  --tokenizer "$HULA_DATA_DIR/loop30_tokenizer/tokenizer.json" \
  --tier deep
```

---

## Files in This Directory

- `config.py` — Exact $P(d)$ parameter scaling, FLOP/KV accounting, and `warmstart` / `probe` / `ctrl_recurrence` presets
- `model.py` — `ProbeLoop50Transformer`, `ProbeLoop50KVCache`, strict IEEE FP32 paired cross-attention core, and `U`-slice attribution
- `train.py` — Multi-stage trainer (`warmstart`, `probe`, `ctrl_recurrence`, `random_probe`, `mean_only`)
- `eval.py` — Round sweep, `scramble_s` / `zero_u` falsification ablations, pointer-chasing grid, and edit sensitivity
- `bench.py` — Prefill, decode latency, and VRAM gate benchmark
- `kernels/` — Model-specific kernel hooks
- `tests/` — Pytest suite verifying parameter counts, FP32 central-diff JVP accuracy, strict causality, and KV equivalence

**Further reading:** [PROBELOOP50_TRAINING_PLAN.md](../../PROBELOOP50_TRAINING_PLAN.md) · [docs/results/probeloop50_results.md](../../docs/results/probeloop50_results.md) · [docs/model_concepts/probeloop50_spec.md](../../docs/model_concepts/probeloop50_spec.md) · [INSPECTION_PLAN.md](../../INSPECTION_PLAN.md)
