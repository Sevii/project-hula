# Trapdoor-24M (`trapdoor24`)

<p align="center">
  <img src="assets/trapdoor24.jpg" alt="Trapdoor-24M Mascot" width="640" />
</p>

> **The short version:** Trapdoor-24M is a **24.83M-parameter** 2-stage deeply-looped transformer that splits context reading from silent reasoning: a fast 4-step dense **Sync** front end latches a fixed **`12 MiB` associative KV memory**, then closes the trapdoor so a **32-expert Micro-MoE + 4-lane `mHC` Burrow** can loop `8–20+` times per answer token before striking with a direct answer.

---

## How Trapdoor-24M Works (In Plain English)

A trapdoor spider hides underground behind a hinged lid—sensing vibrations and preparing in silence—before springing open to strike in a single decisive move. **Trapdoor-24M** applies the same two-stage pattern to latent reasoning:

1. **Above-ground Sync + Memory Latch (`O(1)` Burrow KV):** A Prelude block and 4 dense Sync iterations build contextualized token states `h_sync`, then project them **once** through a dedicated **Trapdoor Memory Latch** into `(K_mem, V_mem)`. That pins the total KV cache at **`12.0 MiB`** (`T = 2,048`, BF16) no matter how many Burrow loops you run—and unlocks **bit-for-bit exact asymmetric decoding**, where prompt tokens run at `R_burrow = 0` and only answer tokens pay for deep looping.
2. **Underground Burrow (`32`-Expert Micro-MoE + `4`-Lane `mHC`):** Inside the Burrow, each token maintains **four parallel `512`-dim register lanes** (`mHC` — Manifold-Constrained Hyper-Connections with 12-step FP32 Sinkhorn doubly-stochastic mixing). On every step, the model cross-attends causally into `(K_mem, V_mem)` using **50% Partial RoPE** (`32` positional + `32` pure-content NoPE dims) and routes through **1 shared + top-2 of 32 micro-experts** (`C(32, 2) = 496` pairs).
3. **Token-wise Coda (Strike):** A gated per-lane readout collapses the 4 lanes into a token-wise SwiGLU Coda with **no Coda self-attention**, guaranteeing that running more Burrow steps on token `t` never perturbs token `j != t`.

```text
  Tokens (up to 2,048; intra-document causal mask across <|eos|>)
         │
         ▼
  ┌──────────────────────────────────────────────────────────┐
  │  Tied Embeddings (8,192 × 512) → Prelude (×1 dense)      │
  └──────────────────────────┬───────────────────────────────┘
                             ▼
  ┌──────────────────────────────────────────────────────────┐
  │  STAGE 1: Above-Ground Sync (×4 dense, SwiGLU 1,024)     │  Fast prefill (zero MoE/mHC!)
  │  → Trapdoor Memory Latch: (K_mem, V_mem) = Latch(h_sync) │  Fixed 12 MiB KV cache @ T=2048
  └──────────────────────────┬───────────────────────────────┘
                             ▼  Init 4 lanes: L_0[k] = h_sync + p_lane[k]
       ╭─────────────────────┴───────────────────────────────╮
       │  STAGE 2: Underground Burrow (× R_burrow)           │
       │  • Train: R_burrow ∈ {4, 8, 12, 16} (strict R≥4)    │
       │  • Eval:  R_burrow = 12 (16 total loops)            │
       │  • Stretch: R_burrow = 16..28+                      │
       │                                                     │
       │  1. 4-lane mHC Fetch (12-step FP32 Sinkhorn mixing) │
       │  2. Causal cross-attn over latched (K_mem, V_mem)   │
       │     (8Q/4KV GQA, 50% Partial RoPE, QK-RMSNorm)      │
       │  3. Delta Router → 1 Shared + Top-2 of 32 Experts   │
       │     (d_expert = 256, pooled aux-loss-free balance)  │
       │  4. 4-lane mHC Mix & Writeback                      │
       ╰─────────────────────┬───────────────────────────────╯
                             ▼
  ┌──────────────────────────────────────────────────────────┐
  │  Per-Lane Readout → Token-wise Coda (SwiGLU 1,280)       │
  │  → Final RMSNorm + Tied LM Head                          │
  └──────────────────────────┬───────────────────────────────┘
                             ▼
                        Next Token
```

---

## Numbers at a Glance

| Property | Value |
| --- | --- |
| **Exact parameters** | `24,832,880` (`~47.4 MiB` BF16 total · `26.4 MiB` L2-resident Burrow core) |
| **Core layout** | `1` Prelude + `4` Dense Sync + Memory Latch + `1` 32-Expert MoE Burrow × `R` + `1` Coda |
| **Width & attention** | `d = 512`, `8Q / 4KV` GQA (`h_d = 64`), 50% Partial RoPE, per-head QK-RMSNorm |
| **Micro-MoE & lanes** | `1` shared + `32` routed (`f_e = 256`, top-2); `4`-lane `mHC` (12-step FP32 Sinkhorn) |
| **Context & vocab** | `2,048` primary (`4,096` supported), `8,192` byte-level BPE (single-digit isolated) |
| **KV cache (`B=1, T=2048`, BF16)** | **`12.0 MiB`** fixed (6 banks: 1 Prelude + 4 Sync + 1 Latch; independent of `R_burrow`) |
| **Custom Blackwell kernels** | [`kernels/custom/`](kernels/custom/) — fused Sinkhorn, `mHC` scatter/combine, `mHC` writeback, and `trapdoor_moe_decode` |

---

## Experimental Results

Trapdoor-24M was the first Hula architecture to pair a fixed-KV front end with deep multi-lane looping, and the testbed that established our **Loop-Fuel `release_v1` Path A** (progressive trace-dropping iCoT) + **M5 Alignment SFT / Lua WASM RLOO** post-training stack.

Full reports: [Exp 6A (`release_v1` Path A)](../../docs/results/loop_fuel_release_v1_exp6a_results.md) · [M5 & Exp 6B](../../docs/results/m5_and_exp6b_results.md) · [Slot Ablation](../../docs/results/trapdoor24_slot_ablation_results.md) · [21-Model Scorecard](../../docs/results/math_lua_model_comparison.md)

| Checkpoint | `math_lua_v1` Pilot | GSM8K (`valid`) | BBH Logic (`bool` / `ded` / `track`) | `mbpp-lua` (`valid` / `EOS`) | Diagnostics (`/96`) |
| --- | ---: | ---: | --- | --- | ---: |
| `trapdoor24_1B_base` (`R=12`) | `0.11%` | `0/100` (`0%`) | `0.33%` (`1%` / `0%` / `0%`) | `0/100` (`33%` / `0%`) | `0/96` |
| `trapdoor24_loop_fuel_release_v1_pathA` | `9.00%` | `0/100` (`0%`) | `26.00%` (`73%` / `1%` / `4%`) | **`1/100`** (`100%` / `100%`) | `10/96` |
| **`trapdoor24_m5_align_sft`** | **`16.22%`** | **`1/100`** (`85%`) | **`46.67%`** (`70%` / `33%` / **`37%`**) | **`1/100`** (`92%` / `99%`) | `31/96` |
| `trapdoor24_m5_rloo_lua` | `15.33%` | `0/100` (`84%`) | `45.00%` (`71%` / `30%` / `34%`) | **`1/100`** (`92%` / `99%`) | **`32/96`** |

### Key Highlights & Scientific Takeaways
- **Zero-CoT algorithmic mastery (`Exp 6A`):** **`100.0%` (`200/200`)** WASM `pass@1` on `lua_plan_to_code`, **`100.0%` (`200/200`)** pairs on `PrOntoQA dev` (`0%` at `R=0` → `53%` at `R=4` → `100%` at `R=12/16/20`), **`85.5%`** on unseen-syntax `PrOntoQA test_in_range`, **`98.7%`** on `word_math_steps`, and **`62.1%`** on `lua_exec val_id` (`64.6%` after Exp 6B).
- **First Hula `mbpp-lua` pass:** Achieved `100%` runnable Lua 5.4 (`0` syntax errors) on `mbpp-lua` and `96.9%` runnable on `humaneval-lua`.
- **Arithmetic & state diagnostics leader:** Held Project Hula's top `math_lua_v1` diagnostic mark (`32/96`: `8/16` `sum2`, `5/16` `swap1`, `5/16` `swap3`, `12/16` `lua_expression`).
- **Controlled Slot Ablation (`docs/results/trapdoor24_slot_ablation_results.md`):** Showed that external writable slots offered no persistent-memory advantage over read-only slots—motivating **Mantis-Turbo**'s explicit inter-lane peer comparison (`Gear B`) instead.

---

## Quickstart Commands

```bash
# 1. Run unit tests (param counts, causality, KV cache & asymmetric parity, custom kernels)
uv run python -m pytest -v models/trapdoor24/tests/

# 2. Pre-run GPU VRAM & throughput gate
uv run python -m models.trapdoor24.bench

# 3. Pretraining (10% pilot or full 1B run)
uv run python -m models.trapdoor24.train --pilot-scale 0.1
uv run python -m models.trapdoor24.train

# 4. Evaluate depth scaling, PrOntoQA pairs, Lua execution, and routing kill-switch
uv run python -m models.trapdoor24.eval \
  --ckpt runs/trapdoor24/trapdoor24_1B/ckpt_final_ema.pt \
  --depths 0 4 8 12 16 20
```

---

## Files in This Directory

- `config.py` — Exact dimensions, parameter/FLOP/KV accounting, and WSD curriculum presets
- `model.py` — `Trapdoor24Transformer`, `Trapdoor24KVCache`, 4-lane `mHC`, and `BurrowMicroMoEFFN`
- `train.py` — Pretraining trainer with intra-document masking, 4-role weighting, and Muon/AdamW
- `icot.py` — Shared Loop-Fuel progressive trace-dropping iCoT trainer (reused across Mantis & Kestrel)
- `eval.py` — Depth sweeps, PrOntoQA paired scoring, Lua execution, and causal interventions
- `bench.py` — Pre-run VRAM, throughput, and batch-1 decode latency gate
- `kernels/` — Custom Blackwell `sm_120` CUDA kernels for Sinkhorn, `mHC`, and micro-MoE decode
- `tests/` — Pytest suite verifying exact parameter counts, causality, KV parity, and kernel equivalence

**Further reading:** [docs/model_concepts/trapdoor24_concept.md](../../docs/model_concepts/trapdoor24_concept.md) · [docs/results/loop_fuel_release_v1_exp6a_results.md](../../docs/results/loop_fuel_release_v1_exp6a_results.md) · [docs/results/m5_and_exp6b_results.md](../../docs/results/m5_and_exp6b_results.md)
