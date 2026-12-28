# Loop30 (`loop30`)

<p align="center">
  <img src="assets/loop30.jpg" alt="Loop30 Mascot" width="640" />
</p>

> **The short version:** Loop30 is a **29.4M-parameter** GLM-inspired language model that runs **8 distinct transformer blocks** as **12 executed layers** by sending tokens through a **4-block shared core twice** — with per-token learned residual gates and a hybrid Pass-2 KV cache (frozen Pass-1 global KV + 256-token Pass-2 local sliding window, adding only `+1 MiB` KV at 4K context).

---

## How Loop30 Works (In Plain English)

A standard 8-block transformer processes every token in a single forward pass. **Loop30** first trains a clean 8-block 1-pass foundation (`stage1_base`), then converts the 4 middle blocks into a **gated 2-pass recurrent core** without changing its initial function (step-0 identity initialization: Pass-1 gates `≈ 0.99`, Pass-2 gates `≈ 0.01` in v0.1 or `0.10` in v0.2):

```text
  Tokens (up to 4,096)
         │
         ▼
  ┌─────────────────────────┐
  │  Tied Token Embeddings  │   8,192 vocab × 512 width
  └───────────┬─────────────┘
              ▼
  ┌─────────────────────────┐
  │    Input Blocks (×2)    │   in0, in1 (full causal global KV)
  └───────────┬─────────────┘
              │
              ▼
  ┌─────────────────────────┐
  │  Core Pass 1 (c0..c3)   │───▶ writes frozen Pass-1 Global KV (full 4K)
  │  Per-token gate g_p1    │
  └───────────┬─────────────┘
              │  loop back through the same 4 core blocks
              ▼
  ┌─────────────────────────┐
  │  Core Pass 2 (c0..c3)   │◀─── attends to [Pass-1 Global KV + 256-tok Pass-2 Local KV]
  │  Per-token gate g_p2    │     (v0.2: + unshared Pass-2 RMSNorm scales, +4,096 params)
  └───────────┬─────────────┘
              │
              ▼
  ┌─────────────────────────┐
  │   Output Blocks (×2)    │   out0, out1 (full causal global KV)
  └───────────┬─────────────┘
              ▼
  ┌─────────────────────────┐
  │ Final RMSNorm + LM Head │   Shares weights with input embeddings
  └───────────┬─────────────┘
              ▼
         Next Token
```

### Why It's Built This Way
1. **Tiny KV overhead at long context:** Pass 1 stores full 4,096-token KV banks; Pass 2 reuses those frozen Pass-1 KV banks and adds only a **256-token local sliding window**, costing just **`+1.0 MiB` (`+3.1%`)** extra KV at `T=4096`.
2. **Token-selective second pass:** Each core block learns separate scalar per-token gates `g = sigmoid(w·RMSNorm(x) + b)` for attention and MLP on Pass 1 and Pass 2, letting easy tokens coast while harder tokens open Pass 2.
3. **Clean FLOP-matched scientific control:** Every 2-pass Stage 2A run is paired against a 1-pass Stage 2B control (`stage2b_ctrl`) trained from the exact same `stage1_base` checkpoint on identical shards for matched total training FLOPs (`200M` vs `295.6M` tok in v0.1; `400M` vs `590.8M` tok in v0.2).

---

## Numbers at a Glance

| Property | Value |
| --- | --- |
| **Exact parameters** | `29,368,832` (`one_pass`) · `29,377,040` (`v0.1 two_pass_gated`) · `29,381,136` (`v0.2 + unshared P2 norms`) |
| **Architecture** | `2` input + `4` shared core × `{1, 2}` + `2` output (`8` distinct / `12` executed; `d=512`, `d_ff=1,536`, GQA `8Q/4KV`, `h_d=64`) |
| **Context & vocab** | `4,096` tokens, `8,192` byte-level BPE (`60%` FineWeb-Edu prose / `30%` algebraic-stack code / `10%` `hula-synth`) |
| **Persistent KV (`B=1, T=4096`, BF16)** | `32.00 MiB` (1-pass) · **`33.00 MiB`** (2-pass, `+3.1%`) |
| **RTX 5070 Ti inference (`B=1`, BF16)** | Prefill `4K`: `7.34 ms` (1-pass) / `11.42 ms` (2-pass) · Decode `@3840`: `1.37 ms/tok` (1-pass) / `2.61 ms/tok` (2-pass) |
| **Custom CUDA kernel** | [`kernels/custom/rmsnorm_gate/`](kernels/custom/rmsnorm_gate/) — `2.39×` faster GPU time than `torch.compile` (`884 GB/s`, `98.6%` GDDR7 peak) |

---

## Experimental Results Summary

### Training & Official Frozen `Mid` Suite (FLOP-Matched)

| Run | Mode | Tokens | Compute | Wall Time | Mid Weighted Val Loss | LAMBADA NLL / Ctx Gain | Synth OOD EM / Ans Loss | Pointer Grid (`n=1,000`) | Paired Edit Ans Loss |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `stage1_base` | `one_pass` | `1,000.1M` | `276.9 PF` | `71.2 min` | `2.4807` | `6.4232` / — | `5.8%` / — | `14.9%` | `4.1545` |
| `stage2a_loop30_fastgate` *(v0.1)* | `two_pass_gated` | `+200.0M` | `81.8 PF` | `22.7 min` | `2.4550` | `6.3203` / — | **`6.2%`** / — | `14.0%` | **`4.0418`** |
| `stage2b_ctrl_flop` *(v0.1 ctrl)* | `one_pass` | `+295.6M` | `81.8 PF` | `21.2 min` | **`2.4472`** | **`6.2907`** / — | `4.4%` / — | **`15.9%`** | `4.0746` |
| **`stage2a_v02_warm_unshared_400M`** *(v0.2)* | `two_pass_gated` | `+400.0M` | `163.6 PF` | `45.2 min` | `2.4350` | **`6.2058`** / **`4.2252`** | `4.6%` / **`1.6709`** | **`15.8%`** | **`4.0868`** |
| `stage2b_v02_ctrl_591M` *(v0.2 ctrl)* | `one_pass` | `+590.8M` | `163.6 PF` | `41.6 min` | **`2.4221`** | `6.2422` / `4.1872` | **`5.4%`** / `1.7058` | `15.7%` | `4.1176` |

- **What v0.2 proved:** Warming Pass-2 gate init (`0.10`) + unsharing Pass-2 core RMSNorms (`+4,096` params) gave statistically significant FLOP-matched wins (`p < 0.05`) on **LAMBADA long-range context integration** (`-0.0364` NLL, `+0.0380` context gain), **Synth OOD answer loss** (`-0.0349`), and **Paired Pointer Edit loss** (`-0.0308`), and closed the Pointer Grid accuracy gap (`15.8%` vs `15.7%`).
- **Where 1-pass still led:** The FLOP-matched 1-pass control won raw language-modeling loss (`2.4221` vs `2.4350`) and private code `bpb` (`1.4625` vs `1.4749`).

---

## Model X-Ray Diagnostics (`stage2a_v02_warm_unshared_400M`, Step 3,052)

Full `--tier deep` inspection via `shared.inspection.runner` (`12.9s` on RTX 5070 Ti; `base_ckpt = runs/stage1_base/ckpt_final.pt`):

### 1. Dead Neurons, Sparsity & Verified Taylor Pruning Curve
- **SwiGLU neurons (`12,288` total):** **`0` dead (`0.0%`)**, `0` nullspace, `0` constant-bias; **`6,264` active (`51.0%`)** + **`6,024` sparse specialists (`49.0%`)**.
- **Verified Taylor Pruning Curve** (zeroing the lowest `|act · grad|` neurons on diagnostic validation, baseline `3.1924`):

| Pruned MLP Fraction | `0%` | `5%` | `10%` | `20%` | `35%` | `50%` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Diagnostic Val Loss** | `3.1924` | `3.2204` | `3.2636` | `3.4127` | `3.9130` | `5.5315` |
| **`Δval_loss` (nats)** | `+0.000` | **`+0.028`** | **`+0.071`** | **`+0.220`** | **`+0.721`** | **`+2.339`** |

At 29.4M parameters, Loop30 has virtually no dead capacity — pruning even 5–10% of its least-important SwiGLU neurons noticeably hurts loss (tighter than 50M ProbeLoop's `+0.018 / +0.056`).

### 2. Attention Head Knockout (`64` Heads, Exact `Δval_loss`)
- **Sharp power-law concentration:** `25 / 64` heads (`39.1%`) move val loss by `< 0.005` nats when ablated (`7` slightly negative, e.g., `in1.h7: -0.0024`, `core1.h5: -0.0011`), while **2 keystone core heads** carry massive load:
  - Top 5 critical heads: **`core2.h6` (`+0.2734`)**, **`core0.h6` (`+0.1944`)**, `out1.h7` (`+0.0512`), `core3.h5` (`+0.0466`), `out0.h2` (`+0.0462`).

### 3. Spectral Decomposition, Core Jacobian & Activation PCA
- **Exact Core Jacobian (`torch.func.jacrev`, FP32):**
  - **Mean Spectral Radius $\rho(J_F)$:** **`2.122`** (mildly expansive — `38.8%` expansive modes $|\lambda| > 1.05$, `53.5%` contractive modes $|\lambda| < 0.95$).
- **Weight & Delta-Weight SVD (`Stage 1 → v0.2`, `57` matrices):**
  - Trunk matrices stayed high-rank (`rel_rank ≈ 0.74–0.93`, e.g. `tok_emb: 0.919`, `in0.wq: 0.738`, `out1.w_down: 0.928`) and moved `7.8%–12.9%` in relative Frobenius norm during the 400M-token Stage 2A conversion (`tok_emb: 7.8%`, `in0.wq: 12.9%`, `out1.w_down: 11.2%`).
- **Activation PCA across depth:**
  - Residual stream remains broad through the core (`c3_p2` effective rank `188.2`, participation ratio `70.1`, RMS `0.334`) and `out0` (`198.4`), then compresses sharply at `out1` (`eff_rank = 87.5`, `PR = 19.4`, RMS `0.726`) into the unembedding subspace.

### 4. Pass-2 Gate Selectivity & Cross-Pass Differentiation
- **Pass-1 gates** stay wide open (`mean = 0.810–0.970`).
- **Pass-2 gates** open monotonically down the core stack (`c0_p2_attn = 0.017` → `c0_p2_mlp = 0.041` → `c1 = 0.129 / 0.109` → `c2 = 0.133 / 0.216` → **`c3_p2_mlp = 0.265`**, `p90 = 0.435`, `rel_update = 15.2%`).
- **Cross-pass cosine (`p1_p2_cos`):** Pass-2 MLPs diverge meaningfully from Pass 1 (`c0_p2_mlp = 0.396`, `c2_p2_mlp = 0.530`, `c1_p2_mlp = 0.622`), while Pass-2 attention stays more aligned (`0.758–0.877`).

---

## Quickstart Commands

```bash
# 1. Run unit tests (exact params, causality, KV parity, step-0 conversion identity)
uv run python -m pytest -v models/loop30/tests/

# 2. Full Loop30 spec run (1B base -> 200M 2-pass + 295.6M FLOP-matched control)
uv run python -m models.loop30.train --stage stage1
uv run python -m models.loop30.train --stage stage2a --init-from runs/loop30/stage1_base/ckpt_final.pt
uv run python -m models.loop30.train --stage stage2b --init-from runs/loop30/stage1_base/ckpt_final.pt

# 3. Evaluate checkpoint (or run frozen Quick/Mid suite)
uv run python -m models.loop30.eval --ckpt runs/stage2a_v02_warm_unshared_400M/ckpt_final.pt --suite mid

# 4. Run deep Model X-Ray (writes report.json + standalone report.html; live at http://localhost:8787/xray)
uv run python -m shared.inspection.runner \
  --ckpt runs/stage2a_v02_warm_unshared_400M/ckpt_final.pt \
  --base-ckpt runs/stage1_base/ckpt_final.pt \
  --data-dir "$HULA_DATA_DIR/loop30_shards" \
  --tokenizer "$HULA_DATA_DIR/loop30_tokenizer/tokenizer.json" \
  --tier deep
```

---

## Files in This Directory

- `config.py` — Exact dimensions, parameter/KV/FLOP math, and Stage 1 / 2A / 2B / v0.2 presets
- `model.py` — `Loop30Transformer`, hybrid global+local `Loop30KVCache`, Pass-2 gate & attention diagnostics
- `train.py` — Stage 1 / 2A / 2B trainer with step-0 identity check and live gate telemetry
- `eval.py` — Multi-domain validation, synthetic ID/OOD, 2D pointer-chasing grid, and 4-way gate ablation
- `bench.py` — Prefill, decode latency, and VRAM footprint benchmark
- `kernels/` — Custom CUDA & Triton kernels (`custom/rmsnorm_gate/` reference Blackwell kernel)
- `tests/` — Pytest suite verifying parameter counts, causality, KV cache parity, and conversion identity

**Further reading:** [LOOP30_TRAINING_PLAN.md](../../LOOP30_TRAINING_PLAN.md) · [docs/model_concepts/loop30_results.md](../../docs/model_concepts/loop30_results.md) · [INSPECTION_PLAN.md](../../INSPECTION_PLAN.md)
