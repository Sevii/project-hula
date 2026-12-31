# Nautilus-24M 1B Pretraining, STE Diagnosis & Post-Training Report

**Date:** 31 December 2026 · **Hardware:** `popos` RTX 5070 Ti (`16 GB` VRAM, Blackwell `sm_120`, CUDA 13.2)  
**Architecture:** [`models/nautilus24/`](../../models/nautilus24/) (`24,681,352` params) · **Pretrain Mix:** `nextgen_1b_v1` (`1,000,013,824` positions)  
**Consolidated Audit Bundle:** [`docs/audits/nautilus24_1b_benchmarks_v1.json`](../audits/nautilus24_1b_benchmarks_v1.json) · **Xid 8 Recovery Log:** [`docs/audits/nautilus24_nextgen1b_1b_v1_cuda_timeout.md`](../audits/nautilus24_nextgen1b_1b_v1_cuda_timeout.md)

---

## Executive Summary

**Nautilus-24M proves that a differentiable dual-stack pushdown automaton learns genuinely causal, non-trivial stack behavior inside a 24.68M looped transformer—and reaches `1.8739` EMA validation loss on `nextgen_1b_v1` and `17.00%` on the frozen `math_lua_v1` pilot (`3/100` genuine MBPP-Lua WASM passes) at `170–173 tok/s` `B=1` decode.** However, replacing unordered 4-lane `mHC` with a single-gear pushdown stack **did not solve unseen-family multi-hop rule transfer**: Nautilus-24M solved `96/100` PrOntoQA development pairs yet only `13–15/200` unseen `1–3` hop pairs and `2–5/200` `4–5` hop pairs, far behind 50M two-gear `Mantis-Raptor` (`195/200` short, `83/200` long).

Three findings from this run transfer directly to the rest of the Next-Gen 24–38M program:

1. **Do not hard-flip Straight-Through Estimators (STE) at cooldown.** Switching Nautilus-24M from soft temperature `tau = 0.25` to hard one-hot STE ops at `800M` (step `16,786`) caused an immediate forward-loss spike (`1.9710 → 3.9024`) and an **`8.90 × 10⁸`** gradient explosion in `stacks.w_op_up.weight` on both custom CUDA and Torch backends, permanently flattening the stack (`val_loss = 1.9330`, `146/600` Lua pairs). Branching from the identical `800M` `ckpt_stable.pt` with smooth `tau = 0.25` (`--no-cooldown-ste-ops`) cut max post-800M `grad_norm` to **`1.14`**, improved 1B EMA loss by **`-0.0591` nats (`1.8739`)**, lifted base paired Lua **`146 → 181/600`**, and preserved strong stack causality.
2. **The pushdown stack is causally relied upon—and reliance grows during post-training.** Forcing `stack_mode=flat_register` degraded 1B EMA validation loss by **`+0.7783` nats** (`1.8357 → 2.6139`), clamping depth to 2 (`max_depth_2`) cost **`+0.1133` nats**, and breaking LIFO order (`fifo_corrupt`) cost **`+0.0213` nats**. On `600` counterfactual Lua execution pairs, disabling the stack dropped accuracy by **`-18%` at 1B Base (`181 → 148`), `-24.4%` at Path A (`225 → 170`), `-38.4%` at M5 SFT (`185 → 114`), and `-43.6%` after Lua RLOO (`188 → 106`)**.
3. **Strong 25M code/pilot efficiency, weak OOD depth & rule transfer.** On `nextgen_1b_v1`, Nautilus-24M (`1.8739` EMA) outperformed `Firefly-27M` (`1.9121` EMA) by `-0.0382` nats with `2.46M` fewer parameters, tied `Kestrel-25M M5` (`17.00%`) on `math_lua_v1`, and matched `Mantis-Prime M5`'s `3/100` MBPP-Lua WASM pass@1. Yet `op_prob_noop` settled at `50–58%` with tiny late-cycle updates (`burrow_last_rel_delta = 0.003–0.017`), yielding nearly flat `C = 8 → 12 → 16` accuracy curves and severe unseen-family PrOntoQA overfitting (`96/100` dev vs. `13–15/200` test).

---

## 1. Architecture, Preflight & Runtime Profile

Nautilus-24M ([`models/nautilus24/config.py`](../../models/nautilus24/config.py), [spec](../model_concepts/next_gen_20_40m_looping_concepts.md)) is parameter-matched (`-0.61%`) to `Trapdoor-24M` (`24.83M`), retaining the shared `12.0 MiB` BF16 KV cache front end (`Prelude(1,024)` + shared `Sync(1,024) × 4` + `SyncAnchor` + `MemoryLatch`) while replacing unordered 4-lane Sinkhorn `mHC` with a **Differentiable Dual-Stack Pushdown Automaton**:

- **Dual Chambered Stacks:** `2` stacks × `12` chambers × `d_stack = 256` (`12.0 KiB` BF16 state/token) with FP32 pointer distribution `α ∈ Δ¹²` and pointer-derived chamber occupancy `occ[d] = Σ_{k≥d} α[k]`.
- **Top-of-Stack Burrow Core:** Latch cross-attention + `32`-expert, `0`-shared, `top_k = 3`, `d_expert = 240` (`15 × 16` Tensor-Core aligned) Micro-MoE (`F.grouped_mm`).
- **Pushdown Controller:** Emits `{PUSH, POP, REPLACE, NOOP}` per stack with linear temperature annealing `τ: 1.0 → 0.25` from `0 → 800M` tokens (`cooldown_ste_ops=False` default after the diagnosis below).
- **Native Depth Triple:** `C ∈ (8, 12, 16)` (`C = 12` primary eval; OOD stretch tested to `C = 20`).

### RTX 5070 Ti Preflight & Inference Speed (`preflight_nextgen_1b_v1.json`)

| Metric | Measured Value |
|---|---|
| Exact parameters | `24,681,352` (`47.08 MiB` BF16) |
| Custom `stack_ops.cu` vs. Torch parity | FP32 max err `1.19e-06` · BF16 max err `1.46e-02` · BF16 decode max err `1.56e-02` |
| Selected RTX 5070 Ti training profile | `micro_batch_size = 2`, `--no-grad-ckpt`, `--ckpt-c12-only` (checkpoints `C = 16` only) |
| 20-step `C = 16` max-depth VRAM gate | **`2.69 GiB` peak alloc / `5.04 GiB` peak reserved** (ceiling `12.0 GiB`) · `31.4k pos/s` |
| Persistent KV cache (`B = 1, T = 2,048`) | `12.0 MiB` (`12,582,912` bytes), cached-vs-full MAE `1.31e-03` |
| `B = 1` decode latency (`1,024`-tok prefix, custom kernels) | `C = 8`: **`4.60 ms/tok` (`217 tok/s`)** · `C = 12`: **`5.78–5.88 ms/tok` (`170–173 tok/s`)** · `C = 16`: **`7.01–7.08 ms/tok` (`141–143 tok/s`)** |

---

## 2. 1B Pretraining & The 800M Cooldown STE Shock

### 2.1 Training Timeline & Hardware Recovery
- **Run 1 (`nautilus24_nextgen1b_1b_v1`, `cooldown_ste_ops=True`):** Trained on `popos` (`nextgen_1b_v1`, `19,837` updates, `1,000,013,824` positions, total `5h 20m` / `19,207s`). Hit an NVIDIA watchdog timeout (Xid 8 / CUDA error 702) between steps `15,791–15,800` at normal temperature (`66–70 °C`) and VRAM (`4.95 GiB`); verified clean checkpoint integrity and resumed cleanly from `ckpt_step_15000.pt` ([incident audit](../audits/nautilus24_nextgen1b_1b_v1_cuda_timeout.md)).
- **800M Cooldown Shock (step `16,786 → 16,790`):** Immediately upon crossing `800M` tokens (`ckpt_stable.pt`), the original config flipped `ste_ops` from `False` (`τ = 0.25`) to `True` (hard one-hot forward ops with soft straight-through backward gradients). Training loss spiked `2.0584 → 3.7591` and global `grad_norm` exploded to **`8.90 × 10⁸`** at step `16,790`.
- **Controlled Fix (`nautilus24_nextgen1b_1b_noste_v1`, `--no-cooldown-ste-ops`):** Branched directly from the pre-shock `800M` `ckpt_stable.pt` and ran the exact same `800M → 1B` cooldown (`3,051` updates, `19,217s` cumulative elapsed) keeping smooth `τ = 0.25` ops. Zero FP32 retries occurred in either branch.

### 2.2 Deterministic Root-Cause Diagnosis (`ste_diag_v1.json`)

Replaying steps `16,787–16,792` deterministically from `ckpt_stable.pt` across three configurations isolated the failure completely:

| Replay Arm (from `800M` `ckpt_stable.pt`) | Step `16,787` (`C=8`) Loss / `‖g‖` | Step `16,788` (`C=16`) Loss / `‖g‖` | Step `16,790` (`C=16`) Loss / `‖g‖` | Dominant Gradient Tensor |
|---|---:|---:|---:|---|
| **`ste=True` + custom CUDA** | `3.5925` / `149` | `3.8811` / `5.45 × 10⁶` | `3.7580` / **`8.74 × 10⁸`** | `stacks.w_op_up.weight` (`8.23 × 10⁸`) |
| **`ste=True` + Torch ref** | `3.5922` / `151` | `3.8869` / `4.60 × 10⁶` | `3.7711` / **`5.04 × 10⁸`** | `stacks.w_op_up.weight` (`4.76 × 10⁸`) |
| **`ste=False` + custom CUDA (`τ = 0.25`)** | **`1.7512` / `0.332`** | **`1.9155` / `0.510`** | **`1.9110` / `0.428`** | `stacks.w_op_up.weight` (`0.271`) |

- **Not a kernel bug:** Pure PyTorch reproduced the exact `10⁸`-scale gradient explosion (`5.04 × 10⁸`), confirming a pure optimization discontinuity.
- **Zero-step forward jump:** Evaluating `ckpt_stable.pt` (`τ = 0.25`) with `ste_ops=True` without a single optimizer step jumped validation loss from **`1.9710 → 3.9024` (`+1.9314` nats)**.
- **Permanent stack collapse under STE:** After the step-`16,790` shock, gradient clipping (`1.0`) saved the run from NaN, but the optimizer survived by collapsing the pushdown controller toward a shallow `REPLACE`-dominated register (`op_prob_replace: 23% → 49–59%`, `stack_mean_depth: 1.21 → 0.63`, `burrow_mean_switch_rate: 53.7% → 18.2%`).

### 2.3 Controlled 1B Outcome: STE vs. Smooth Cooldown (`nextgen_1b_v1`)

| Metric (`1,000,013,824` positions, `C = 12` EMA) | `800M` `ckpt_stable.pt` | `1B` STE (`1b_v1`) | **`1B` Soft (`1b_noste_v1`)** | Soft vs. STE |
|---|---:|---:|---:|---:|
| `nextgen_1b_v1` Full Val (`C8 / C12 / C16`) | `1.9723 / 1.9710 / 1.9709` | `1.9334 / 1.9330 / 1.9332` | **`1.8758 / 1.8739 / 1.8738`** | **`-0.0591` nats** |
| Max post-800M `grad_norm` | — | `8.90 × 10⁸` | **`1.14`** | `7.8 × 10⁸×` lower |
| Paired Lua (`600` pairs, `C = 12`) | `56/600` (`9.3%`) | `146/600` (`24.3%`) | **`181/600` (`30.2%`)** | **`+35` pairs** |
| `flat_register` kill-switch loss penalty (`eval_final_ema`) | `+0.7524` nats | `+0.1151` nats | **`+0.7783` nats** | Stack preserved |
| `prose_dclm` stack mean / max depth | — | `0.63 / 0.83` | **`1.21 / 1.57`** | `1.9×` deeper |
| `prose_dclm` MoE switch rate | — | `18.2%` | **`53.7%`** | `3.0×` higher |

#### Per-Domain 1B EMA Validation Loss (`nextgen_1b_v1`, `C = 12`, Soft vs. STE, with `Firefly-27M` Reference)

| Domain | Nautilus-24M `1B` Soft (`C12`) | Nautilus-24M `1B` STE (`C12`) | Δ (Soft − STE) | Firefly-27M `1B` (`C9`) |
|---|---:|---:|---:|---:|
| **Aggregate `val_loss`** | **`1.8739`** | `1.9330` | **`-0.0590`** | `1.9121` |
| `prose_dclm` | **`2.8685`** | `2.9592` | `-0.0907` | `2.9413` |
| `prose` | **`3.1590`** | `3.2481` | `-0.0891` | `3.2326` |
| `finemath` | **`1.7501`** | `1.8203` | `-0.0702` | `1.8109` |
| `science` | **`2.2826`** | `2.3546` | `-0.0721` | `2.3408` |
| `code` | **`1.4433`** | `1.5215` | `-0.0781` | `1.5042` |
| `lua_starcoder_clean` | **`1.3482`** | `1.4176` | `-0.0694` | `1.4064` |
| `lua_oss` | **`1.3570`** | `1.4316` | `-0.0746` | `1.4163` |
| `lua_func_tests` | `0.3033` | `0.2883` | `+0.0149` | **`0.2800`** |
| `prontoqa` | `1.4791` | `1.4688` | `+0.0103` | **`1.1615`** |
| `lua_exec` | **`0.4120`** | `0.4152` | `-0.0032` | `0.4135` |
| `reading_twins` | `2.0093` | **`1.9370`** | `+0.0723` | `2.2510` |
| `synth` | `1.1348` | `1.1439` | `-0.0091` | **`1.1321`** |
| `schema_tables_logs` | **`0.9867`** | `0.9884` | `-0.0017` | `1.0399` |
| `state_transitions` | `0.9715` | **`0.9691`** | `+0.0024` | `1.0160` |
| `loop_fuel_pretrain` | **`0.6476`** | `0.6539` | `-0.0064` | `0.6512` |
| `openfrontier` *(unweighted)* | **`1.8872`** | `1.9862` | `-0.0991` | `2.0032` |

Notice two sharp architectural signals already visible at pretraining: Nautilus-24M dominates prose, math, code, schemas, state transitions, and reading twins (`-0.06` to `-0.24` nats over Firefly-27M), **except `prontoqa` (`1.4791` vs. Firefly-27M's `1.1615`)**, foreshadowing the PrOntoQA generalization gap measured below.

---

## 3. Causal Pushdown-Stack Verification (Kill-Switches)

### 3.1 Validation-Loss Interventions (`eval_final_ema.json`, `C = 12`)

| Stack Intervention | `800M` `ckpt_stable.pt` (`ste=False`) | `1B` STE (`ste=True`) | **`1B` Soft (`ste=False`)** |
|---|---:|---:|---:|
| **Normal (`stack_mode=normal`)** | `1.9710` | `1.8915` | **`1.8357`** |
| **`fifo_corrupt`** *(break LIFO order)* | `1.9941` (`+0.0231`) | `1.8992` (`+0.0077`) | `1.8569` (`+0.0213`) |
| **`max_depth_2`** *(truncate stack > 2)* | `2.0814` (`+0.1104`) | `1.8992` (`+0.0077`) | `1.9490` (`+0.1133`) |
| **`flat_register`** *(disable push/pop)* | `2.7234` (`+0.7524`) | `2.0066` (`+0.1151`) | **`2.6139` (`+0.7783`)** |

*(Note: `eval_final_ema.json` evaluates a deterministic fixed subset of `nextgen_1b_v1` validation batches; `ckpt_stable.pt` numbers in the left column come from `ste_diag_v1.json`.)*

### 3.2 Behavioral Kill-Switch on `600` Counterfactual Lua Pairs (`C = 12`)

| Stage | Normal (`/600`) | `flat_register` (`/600`) | Causal Stack Drop | Relative Drop |
|---|---:|---:|---:|---:|
| `800M` `ckpt_stable.pt` | `56` (`9.3%`) | `44` (`7.3%`) | `-12` | `-21.4%` |
| `1B` STE Base *(damaged)* | `146` (`24.3%`) | `132` (`22.0%`) | `-14` | `-9.6%` |
| **`1B` Soft Base** | **`181` (`30.2%`)** | `148` (`24.7%`) | **`-33`** | **`-18.2%`** |
| **Stage-2 Path A EMA** | **`225` (`37.5%`)** | `170` (`28.3%`) | **`-55`** | **`-24.4%`** |
| **M5 Align SFT EMA** | **`185` (`30.8%`)** | `114` (`19.0%`) | **`-71`** | **`-38.4%`** |
| **M5 Lua RLOO (60 st)** | **`188` (`31.3%`)** | `106` (`17.7%`) | **`-82`** | **`-43.6%`** |

The `flat_register` kill-switch leaves **zero doubt**: unlike Antlion's writable KV slots (`0.00 pp` Reset-V drop), Nautilus-24M's pushdown stack carries substantial causal workload across every Lua family—and **reliance actually strengthens through Path A, M5 SFT, and Lua RLOO** (for example, at M5 RLOO `table_pointer` drops `35 → 14`, `lua_builtins` `43 → 19`, and `lua_truthiness` `41 → 23` when the stack is flattened).

### 3.3 Pushdown Telemetry: Where the Stack Stops Pushing

| Domain (`1B` Soft EMA, `C = 12`) | Switch Rate | Mean Depth | Max Depth | Ptr Entropy | `P(PUSH)` | `P(POP)` | `P(REPLACE)` | `P(NOOP)` | Last Rel `Δ` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `prose_dclm` | `53.7%` | `1.21` | `1.57` | `1.46` | `18.5%` | `8.6%` | `23.0%` | **`50.0%`** | `0.0034` |
| `lua_exec` | `35.7%` | `0.97` | `1.33` | `1.21` | `12.7%` | `4.8%` | `25.0%` | **`57.6%`** | `0.0171` |
| `prontoqa` | `44.7%` | `1.02` | `1.33` | `1.29` | `14.2%` | `6.3%` | `24.1%` | **`55.5%`** | `0.0084` |
| `reading_twins` | `34.9%` | `0.97` | `1.32` | `1.27` | `13.0%` | `4.7%` | `25.0%` | **`57.3%`** | `0.0142` |

The telemetry explains both Nautilus's strength and its ceiling: it actively pushes to depth `~1.3–1.6` (with real mass past depth 2, per the `+0.113` nat `max_depth_2` drop), **but spends `50–58%` of cycles on `NOOP`** and converges by cycle `8–10` (`burrow_last_rel_delta = 0.003–0.017`, an order of magnitude smaller than `Firefly-27M`'s `0.138–0.165`).

---

## 4. Post-Training Pipeline & Matched Benchmarks

Starting from the fixed `1B` Soft EMA checkpoint (`nautilus24_nextgen1b_1b_noste_v1/ckpt_final_ema.pt`), [`queues/nautilus24_1b_posttrain_v1.yaml`](../../queues/nautilus24_1b_posttrain_v1.yaml) ran the exact Hula post-training stack:
1. **Stage-2 Loop Fuel `release_v1` Path A** (`10,000` updates, `128,523,520` padded tokens, `25%` replay, `95m 54s`, `4.91 GiB` peak VRAM, final `train_loss = 0.3455`).
2. **Stage-3 M5 Plain-Prompt Alignment SFT** (`1` epoch, `413` updates, `697,344` tokens, `peak_lr = 3e-5`).
3. **Stage-3 M5 Verifiable Lua 5.4 WASM RLOO** (`64 × 8` probe + `60` updates × `64` rollouts = `3,840` rollouts, `4m 17s`, `0.95 GiB` peak VRAM, `0` skipped updates).
4. **Maze RL Pilot** (direct & guided baselines, Lua probe, `30`-group direct RLOO, `30`-group guided RLOO from Path A EMA).

### 4.1 End-to-End Progression (`C = 12`)

| Stage (`C = 12`) | `math_lua_v1` Pilot | `1–3h` Rules `/200` | `4–5h` Rules `/200` | Lua Pairs `/600` (`flat_reg`) | MBPP-Lua `/100` | GSM8K `/100` | Shared `v3` Val Loss ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **1B Base (Soft EMA)** | `5.67%` | `1` | `0` | `181` (`148`) | `0` | `0` | **`1.9597`** |
| **Stage-2 Path A EMA** | `8.11%` | `15` | `2` | **`225`** (`170`) | `0` | `0` | `2.2403` |
| **M5 Align SFT EMA** | `16.44%` | `13` | `3` | `185` (`114`) | **`3`** | `1`* | `2.5143` |
| **M5 Lua RLOO (60 st)** | **`17.00%`** | `12` | `3` | `188` (`106`) | **`3`** | `3`* | — |

*\*All three GSM8K final-integer matches came from corrupted intermediate arithmetic; see Section 4.4.*

### 4.2 Depth Sweeps (`C = 8, 12, 16`) & Shared `v3` Validation

| Checkpoint | `C` | Shared `v3` Loss ↓ | `1–3h` Rules `/200` (`1/2/3h`) | `4–5h` Rules `/200` (`4/5h`, single `/400`) | Lua ID `/200` | Lua OOD `/200` (`D4 /148`) | Decode `tok/s` (`1024`) |
|---|---:|---:|---|---|---:|---:|---:|
| **1B Base (Soft)** | `8` | `1.9615` | `1` (`1/0/0`) | `0` (`0/0`, `0`) | `92` | `28` (`13`) | `217.1` |
| **1B Base (Soft)** | `12` | `1.9597` | `1` (`1/0/0`) | `0` (`0/0`, `0`) | `95` | `28` (`13`) | `170.8` |
| **1B Base (Soft)** | `16` | `1.9597` | `1` (`1/0/0`) | `0` (`0/0`, `0`) | `93` | `30` (`14`) | `141.6` |
| **Path A EMA** | `8` | `2.2425` | `15` (`13/2/0`) | `2` (`1/1`, `195`) | `103` | `31` (`14`) | `216.0` |
| **Path A EMA** | `12` | `2.2403` | `15` (`13/2/0`) | `2` (`1/1`, `198`) | **`104`** | `30` (`14`) | `170.2` |
| **Path A EMA** | `16` | `2.2409` | `15` (`13/2/0`) | `2` (`1/1`, `197`) | `102` | `30` (`14`) | `141.2` |
| **M5 SFT EMA** | `8` | `2.5181` | `12` (`11/0/1`) | `2` (`1/1`, `197`) | `100` | `30` (`16`) | `217.3` |
| **M5 SFT EMA** | `12` | `2.5143` | `13` (`11/1/1`) | `3` (`2/1`, `197`) | `99` | `30` (`15`) | `172.9` |
| **M5 SFT EMA** | `16` | `2.5148` | `13` (`11/1/1`) | **`5`** (`4/1`, `201`) | `98` | `29` (`15`) | `142.6` |

- **Flat depth curves:** Moving `C = 8 → 12 → 16` changed shared validation loss by `≤ 0.0038` nats and barely moved Path A scores, matching the `50–58%` `NOOP` telemetry. The only mild upward depth trend appeared on M5 SFT `4–5` hop rules (`2 → 3 → 5/200`, `4`-hop `1 → 2 → 4/104`).
- **OOD stretch (`eval_final_ema.json`):** Pushing `1B` Soft Base out to `C = 20` stayed completely stable (`1.8355` at `C = 16` and `1.8355` at `C = 20`) — zero divergence or oscillation, unlike early unstructured loops.

### 4.3 Rule Following & Loop Fuel Retention (`retention.json`, `C = 12`)

| Task (`40` groups/family, direct answer unless noted) | Path A EMA | M5 SFT EMA | M5 Lua RLOO |
|---|---:|---:|---:|
| **PrOntoQA dev pairs** (`/100`, `1/2/3h`) | **`96`** (`100%/97%/91%`) | `95` (`100%/94%/91%`) | `95` |
| **PrOntoQA unseen `1–3` hop pairs** (`/200`) | `15` (`7.5%`) | `13` (`6.5%`) | `12` (`6.0%`) |
| **PrOntoQA unseen `4–5` hop pairs** (`/200`) | `2` (`1.0%`) | `3` (`1.5%`) | `3` (`1.5%`) |
| `syllogism_multi_template` (row / pair) | `96.2%` (`77/80`) / `92.5%` | `96.2%` / `92.5%` | `96.2%` / `92.5%` |
| `word_math_steps` (compact trace row / pair) | **`100.0%` (`59/59`) / `100%`** | `98.3%` / `100%` | `98.3%` / `100%` |
| `bool_expr_tree` (row / pair) | `71.2%` / `52.6%` | `74.6%` / `52.6%` | `74.6%` / `52.6%` |
| `entity_tracking_swaps` (row / pair) | `63.9%` / `52.4%` | `72.1%` / `52.4%` | `72.1%` / **`57.1%`** |
| `state_automata` (row) | `75.0%` (`30/40`) | `70.0%` (`28/40`) | `70.0%` (`28/40`) |
| `order_constraints` (row / pair) | `58.1%` / `45.5%` | `59.7%` / `40.9%` | `59.7%` / `40.9%` |
| `lua_exec_trace` (row / pair) | `39.0%` / `15.8%` | `33.9%` / `21.1%` | `33.9%` / `21.1%` |
| `code_trace_to_output` (row) | `35.0%` (`14/40`) | `32.5%` (`13/40`) | `35.0%` (`14/40`) |
| `pointer_chasing_trace` (row / pair) | `15.3%` / `5.3%` | `22.0%` / `5.3%` | `22.0%` / `5.3%` |
| `lua_plan_to_code` (exact text row) | `20.0%` (`8/40`) | `12.5%` (`5/40`) | `10.0%` (`4/40`) |

**The sharpest diagnostic gap in the entire report:** Nautilus-24M mastered in-distribution PrOntoQA (`96/100` dev, `96.2%` multi-template syllogisms, `100%` compact word math, `72–75%` boolean trees and swaps), **yet collapsed from `96%` dev to `6.5–7.5%` on unseen-family PrOntoQA** (`~50%` single accuracy = chance). Compare this directly with `Mantis-Raptor` (`95/100` dev → **`195/200` (`97.5%`) unseen `1–3h`, `83/200` (`41.5%`) unseen `4–5h`**): Raptor's `CompareLanes` Gear B + second MoE bank generalizes relational rule composition to unseen predicates, whereas Nautilus-24M's single-gear stack memorizes entity/template templates on PrOntoQA without transferring them.

### 4.4 Frozen `math_lua_v1` Pilot (`596` Items, WASM Lua 5.4, `C = 12`)

| Task | Base 1B | Path A | M5 SFT | M5 RLOO |
|---|---:|---:|---:|---:|
| **GSM8K** (`/100`, valid %) | `0` (`0%`) | `0` (`0%`) | `1`* (`94%`) | `3`* (`93%`) |
| **BBH Boolean Expressions** (`/100`, ranked %) | `46` (`55%`) | **`72`** (`61%`) | **`72`** (`63%`) | `71` (`66%`) |
| **BBH Order (3-obj)** (`/100`, valid / ranked) | `0` (`0% / 36%`) | `0` (`0% / 36%`) | `32` (`100% / 36%`) | `33` (`100% / 34%`) |
| **BBH Track (3-obj)** (`/100`, valid / ranked) | `5` (`17% / 34%`) | `1` (`1% / 34%`) | `32` (`100% / 36%`) | `31` (`100% / 38%`) |
| **Logic domain mean** | `17.00%` | `24.33%` | **`45.33%`** | `45.00%` |
| **MBPP-Lua pass@1** (`/100`, assertions `/308`) | `0` (`0/308`) | `0` (`0/308`) | **`3`** (`11/308`, `5` progs) | **`3`** (`11/308`, `5` progs) |
| **Domain average (Headline Pilot)** | **`5.67%`** | **`8.11%`** | **`16.44%`** | **`17.00%`** |
| **Diagnostics (`/96`)** | `1` | `3` | **`25`** | `22` |
| `sum2 / sum5 / swap1 / swap3 / lua_lit / lua_expr` (`/16` ea) | `0/0/0/0/0/1` | `1/0/2/0/0/0` | `4/1/4/4/0/12` | `4/0/4/4/0/10` |

**Paired bootstrap intervals (`2,000` group resamples, seed `1729`):**
- `Path A − Base`: **`+2.44 pp`** (`95% CI: +1.00 to +3.78`)
- `M5 SFT − Path A`: **`+8.33 pp`** (`95% CI: +6.10 to +10.78`)
- `M5 RLOO − M5 SFT`: **`+0.56 pp`** (`95% CI: -0.44 to +1.78`, overlaps zero)
- `M5 RLOO − Path A`: **`+8.89 pp`** (`95% CI: +6.34 to +11.56`)

**Honest audit of what the pilot gains actually represent:**
- **MBPP-Lua (`3/100`):** **Genuine, clean Lua 5.4 code.** Both M5 SFT and M5 RLOO solved the same three tasks (`mbpp_792_count_list`, `mbpp_798__sum`, `mbpp_566_sum_digits`) with idiomatic loops (`while n > 0 do tot = tot + (n % 10); n = n // 10 end; return tot end`), `0%` length-cap hits, and `99–100%` clean `<|eos|>` termination (`11/308` assertions passed across `5` programs; remaining M5 SFT failures: `58` assertion, `32` runtime, `4` syntax, `3` timeout).
- **BBH Boolean Expressions (`46 → 72/100`):** **Genuine reasoning lift** (`+26` hits from Path A, ranked accuracy climbing steadily `55% → 61% → 63% → 66%`), alongside `12/16` `lua_expression` and `4/16` `swap3` diagnostics.
- **BBH Order & Track (`32/100` each):** **Format-compliance lift, not reasoning.** M5 SFT raised valid choices `0–1% → 100%`, but choices collapsed heavily toward `(A)` on `order` (`72 (A), 1 (B), 27 (C)`) and `(B)` on `track` (`6 (A), 70 (B), 24 (C)`), with ranked accuracy unchanged at `34–38%` (uniform chance = `33.3%`).
- **GSM8K (`1/100` SFT, `3/100` RLOO):** **Spurious arithmetic.** Inspecting every passing generation shows broken intermediate math (`20*0=20, 25-20=15`, `6*6=36, +6=42, +6=18`, `10*1/5=10, 1/3=2, 1/5=3`) that happened to end on the expected integer. Treat GSM8K arithmetic as unsolved (`0/100` genuine).

### 4.5 Paired Lua Execution (`600` Pairs, `C = 12`) & Verifiable Lua RLOO

| Checkpoint | Total `/600` | Truthiness | Loops | Functions | Tables | Built-ins | State |
|---|---:|---:|---:|---:|---:|---:|---:|
| `800M` `ckpt_stable.pt` | `56` (`9.3%`) | `9` | `11` | `0` | `11` | `25` | `0` |
| `1B` STE Base | `146` (`24.3%`) | `31` | `44` | `8` | `17` | `42` | `4` |
| **`1B` Soft Base** | `181` (`30.2%`) | `48` | `58` | `13` | `20` | `42` | `0` |
| **Path A EMA** | **`225` (`37.5%`)** | **`55`** | **`69`** | `12` | **`35`** | **`46`** | **`8`** |
| **M5 SFT EMA** | `185` (`30.8%`) | `40` | `53` | `9` | `35` | `43` | `5` |
| **M5 Lua RLOO (60 st)** | `188` (`31.3%`) | `41` | `56` | `9` | `35` | `43` | `4` |

- Like `Prime`, `Hive`, and `Raptor`, plain-prompt M5 SFT traded away paired Lua execution (`225 → 185`, `-40` pairs, concentrated in `truthiness` `-15` and `numeric_for` `-16`) while holding `table_pointer` flat at `35/100`.
- **Lua 5.4 WASM RLOO (`nautilus24_1b_m5_rloo_lua_v1`):** The pre-RL probe (`64 × 8`, `37s`) confirmed healthy reward spread (`75.0%` mixed-reward groups, `93.8%` greedy pass, `96.9%` pass@8, `97.7%` syntax validity, `logp_parity_max_diff = 0.0198`, `0` nonfinite). Over `60` updates (`3,840` rollouts, `256.6s`, `969 MiB` peak VRAM, `0` skipped, `load_balance_unchanged = True`), training pass rate nudged `71.4% → 72.7%` (`reward 0.732 → 0.738`) and paired Lua ticked up `+3` (`185 → 188/600`), while MBPP-Lua stayed flat at `3/100` (with syntax errors increasing `4 → 10` on the held-out pilot).

### 4.6 Maze Navigation & Maze RL (`nautilus24_1b_maze_rl_v1`)

| Mode / Checkpoint (`C = 12`) | Fresh Mazes `/36` | Tiny Mazes `/20` | Wall Hit Rate | Notes |
|---|---:|---:|---:|---|
| Direct Navigation — 1B Base (depth suite) | `0` | `2` (`6` legal) | `80.9%` | Recovery `8/16` single, `0/8` both |
| Direct Navigation — Path A baseline | `0` | `0` (`2` legal) | `75.9%` / `71.6%` | All episodes stopped in `loop` |
| Direct Navigation — M5 SFT (depth suite) | `0` | `0` (`3` legal) | `84.5%` | Recovery `8/16` single, `1/8` both |
| Direct Maze RL (`30` groups, `28` updates, `88s`) | `0` | `0` | `72.0%` / `84.5%` | `8/360` goal rollouts in train, `0` greedy eval solves |
| Unrestricted Lua Maze Probe (`4` groups, `34s`) | — | — | — | `48/48` episodes failed `syntax` (`0.0` mean reward) |
| Guided Lua Template — Path A baseline | **`16` (`44.4%`)** | **`14` (`70.0%`)** | **`0.0%`** | `visible=true, fresh=true, order="NEWS"` |
| Guided Lua RL (`30` groups, `26` updates, `99s`) | **`16` (`44.4%`)** | **`14` (`70.0%`)** | **`0.0%`** | Converged to identical `candidate.lua` policy |

---

## 5. Cross-Model Comparison (25M & 50M Class)

> **Dataset note:** `Nautilus-24M` and `Firefly-27M` pretrained on `nextgen_1b_v1`; `Mantis-Prime/Hive/Raptor` pretrained on `mantis50_v1` (`v3`); `Kestrel-25M` pretrained on `v2_1b`. Shared `v3` validation loss is evaluated on the exact frozen `mantis50_v1` (`2f623c4b`) cohort for direct cross-generation comparison.

| Model | Params | Eval `C` | Base Shared `v3` Loss ↓ | `math_lua_v1` M5 Pilot | Path A / M5 Short Rules `/200` | Path A / M5 Long Rules `/200` | Path A / M5 Lua Pairs `/600` | M5 MBPP-Lua `/100` | `B=1` Decode `tok/s` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Nautilus-24M`** *(this report)* | `24.68M` | `12` | `1.9597` *(`1.8739` nextgen)* | `16.44%` *(`17.00%` RLOO)* | `15 / 13` | `2 / 3` *(`5` @ C16)* | `225 / 185` *(`188` RLOO)* | **`3`** | **`170–173`** |
| `Firefly-27M` *(1B base only)* | `27.14M` | `9` | — *(`1.9121` nextgen)* | Pending | Pending | Pending | Pending | Pending | Pending |
| [`Kestrel-25M v2`](kestrel25_v2_posttraining_results.md) | `25.21M` | `12` | `1.9495` *(v2)* | **`17.00%`** | `43 / 36` | `5 / 5` | — *(140/240 ID)* | `2` | `~90` *(478 CG)* |
| [`Mantis-Prime`](mantis50_1b_design_comparison.md) | `50.07M` | `9` | `1.905` | `16.11%` | `141 / 163` | `21 / 33` | **`293 / 242`** | **`3`** | `~170` |
| [`Mantis-Hive`](mantis50_1b_design_comparison.md) | `50.33M` | `9` | `1.905` | `17.44%` | `76 / 73` | `13 / 17` | `251 / 192` | `1` | — |
| [`Mantis-Raptor`](mantis50_1b_design_comparison.md) | `50.07M` | `9` | **`1.896`** | `16.56%` | **`194 / 195`** | **`81 / 83`** | `258 / 212` | `0` | `~123` |

---

## 6. Key Takeaways & Recommendations

1. **Keep the differentiable pushdown stack—never hard-flip STE at cooldown.** The `flat_register` (`+0.778` nats, `-38%` to `-44%` Lua pairs after SFT/RLOO) and `max_depth_2` (`+0.113` nats) interventions prove Nautilus-24M genuinely exploits multi-chamber LIFO memory. Smooth temperature annealing (`τ: 1.0 → 0.25`, `cooldown_ste_ops=False`) is now the locked default in [`models/nautilus24/config.py`](../../models/nautilus24/config.py).
2. **Do not extend Nautilus-24M v1 to `2B` as-is.** Under the [`nextgen_1b_pretrain_plan.md`](../../plans/nextgen_1b_pretrain_plan.md) promotion gate, `2B` extension is reserved for architectures beating `Raptor` on rules or `Prime` on Lua or opening a dominant Pareto frontier. At `13/200` unseen short rules and `3/200` long rules, Nautilus-24M v1 does not clear the rule-transfer bar—even though its `24.68M` language modeling (`1.8739`), speed (`173 tok/s`), and MBPP-Lua (`3/100`) are strong.
3. **Why unseen-family PrOntoQA failed (and how a Nautilus v2 could fix it):** Nautilus-24M replaced `mHC` with a pushdown stack **without** adding a second comparison gear (`CompareLanes`). Every model in Hula that generalized well on unseen PrOntoQA (`Mantis-Turbo`, `Mantis-Prime`, `Mantis-Raptor`) had `CompareLanes` explicitly contrasting parallel hypotheses, whereas single-stream / single-gear models (`Kestrel-25M`, `Nautilus-24M`) plateaued at `13–36/200` unseen short pairs. If Nautilus is revisited, pair its dual-stack pushdown register with a lightweight **cross-stack comparison gear** (comparing `top_A` vs. `top_B` explicitly) and add an auxiliary push/pop utilization or ponder schedule to break the `55%` `NOOP` plateau past cycle `8`.
4. **Immediate next comparison:** Benchmark **`Firefly-27M`** (`1.9121` on identical `nextgen_1b_v1`) and **`Portia-28M`** (currently training on `popos`) on this exact same `eval_mantis_depth` + `600`-pair Lua + `math_lua_v1` + Path A/M5 harness to build the first apples-to-apples `nextgen_1b_v1` leaderboard.
