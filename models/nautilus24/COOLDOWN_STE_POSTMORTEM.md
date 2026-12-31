# Nautilus-24M 1B Cooldown STE Crash & Fix Postmortem

**Date:** 30 December 2026 · **Architecture:** `nautilus24` (`24,681,352` params) · **Model overview:** [README.md](README.md)

> **Summary:** During the first `1B`-token pretrain (`nautilus24_nextgen1b_1b_v1`), enabling hard Straight-Through Estimator ops (`cooldown_ste_ops=True`) at `800M` tokens (`step 16,787`) caused a **`+1.93 nat` zero-shot loss shock**, an **`8.90 × 10⁸`** gradient explosion concentrated in `stacks.w_op_up.weight`, permanent death of **Expert 27** (`291/309` cooldown steps with `load_min == 0`), and near-total collapse of the learned multi-chamber LIFO stack. Keeping smooth soft ops (`op_tau = 0.25`, `cooldown_ste_ops=False` by default) and branching the `800M → 1B` cooldown from `ckpt_stable.pt` (`nautilus24_nextgen1b_1b_noste_v1`) completely eliminated the shock (`max grad_norm = 1.14`, `0` dead experts), improved final 1B EMA validation loss by **`−0.0590` nats** (`1.9330 → 1.8739`), restored multi-chamber stack reliance (**`6.75×`** `flat_register`, **`14.3×`** `max_depth_2`, **`2.7×`** `fifo_corrupt`), and lifted 600-pair Lua execution accuracy from **`24.33%` to `30.17%`** (`+5.83pp`).

---

## 1. Incident Timeline & Symptoms

The original 1B run (`nautilus24_nextgen1b_1b_v1`, `nextgen_1b_v1` recipe, `--pretrain-v2 --micro-batch-size 2 --no-grad-ckpt --kernels custom`, RTX 5070 Ti) trained cleanly through `800M` tokens (`step 16,786`, `ckpt_stable.pt`):
- Smooth `op_tau` annealing (`1.0 → 0.25`), `0` nonfinite retries, healthy 32-expert MoE routing, monotonic cycle scaling (`C8=1.9723 → C12=1.9710 → C16=1.9709`), and strong multi-chamber stack kill-switches (`flat_register = +0.7557`, `max_depth_2 = +0.1110`, `fifo_corrupt = +0.0238`).

At `step 16,787` (`800,129,024` tokens, WSD cooldown entry), `on_train_step_start()` flipped `stacks.ste_ops_active: False → True`:
1. **Immediate gradient blowup:** `grad_norm` exploded to **`8.74 × 10⁸`** at step `16,790` (peaking at **`8.90 × 10⁸`** across cooldown), while global `clip_grad_norm_(1.0)` silently stepped through the finite spike without triggering `retry_nonfinite` (effectively zeroing non-controller gradients on spiked steps).
2. **Permanent expert death:** Expert 27's load-balance bias inverted (`−1.9367 → +0.6296`) and `load_min` dropped to `0.0` on **`291 / 309`** (`94.2%`) logged cooldown steps.
3. **Validation regression & stack lobotomy:** `850M` quick validation regressed above `800M` (`1.9710 → 1.9992`), final `C=12 → 16 → 20` cycle scaling turned flat/non-monotonic, and the stack kill-switches collapsed by an order of magnitude (`flat_register`: `+0.7557 → +0.1153`, `max_depth_2`: `+0.1110 → +0.0079`, `fifo_corrupt`: `+0.0238 → +0.0079`, with `max_depth_2 == fifo_corrupt` because effective stack depth collapsed to `0–1` chambers).

---

## 2. Root-Cause Diagnosis

We isolated the mechanism using [scripts/diagnose_nautilus_ste.py](../../scripts/diagnose_nautilus_ste.py) (`evals/ste_diag_v1.json`, `popos` Job `271`), replaying steps `16,787–16,792` from `ckpt_stable.pt` across three matched branches:

| Replay Mode | Step `16,787` (`C=8`) | Step `16,788` (`C=16`) | Step `16,789` (`C=16`) | Step `16,790` (`C=16`) | Step `16,791` (`C=8`) | Step `16,792` (`C=16`) | Top-1 Grad Tensor |
|---|---:|---:|---:|---:|---:|---:|---|
| `ste_true_custom` (`sm_120`) | `148.85` | `5.45M` | `12.72M` | **`873.95M`** | `30.00` | `1.97M` | `stacks.w_op_up.weight` (`823.2M`, 94%) |
| `ste_true_torch` (PyTorch ref) | `151.50` | `4.60M` | `9.88M` | **`503.60M`** | `40.60` | `1.31M` | `stacks.w_op_up.weight` (same tensor) |
| **`ste_false_custom` (`tau=0.25`)** | **`0.33–0.51`** | **`0.33–0.51`** | **`0.33–0.51`** | **`0.33–0.51`** | **`0.33–0.51`** | **`0.33–0.51`** | Normal distributed grads (`load_min > 0`) |

### Key Conclusions
1. **The custom Blackwell CUDA kernel (`kernels/custom/stack_ops/stack_ops.cu`) is clean.** Pure-PyTorch reference (`ste_true_torch`) reproduced the exact same exponential gradient explosion on the exact same parameter (`stacks.w_op_up.weight`).
2. **Discontinuous soft→hard STE transition is structurally unstable under deep BPTT (`C = 16`).** Zero-shot switching `ckpt_stable.pt` from `tau = 0.25` soft ops to hard one-hot STE jumped weighted val loss by **`+1.93` nats** (`1.9710 → 3.9024`). Those out-of-distribution `u_moe`/`top_f` trajectories pushed `p_soft` into unsaturated regions where the `1 / tau = 4×` STE surrogate Jacobian compounded exponentially across `16` unrolled pushdown steps (`C=8` stayed at `~30–150`, while `C=16` exploded to `10⁶–10⁹`).
3. **Smooth `tau = 0.25` needs no STE snap.** At `tau = 0.25`, op distributions are already sharp enough to preserve deep chamber shielding and LIFO semantics while keeping forward and backward trajectories completely matched.

---

## 3. Code Fix

- **[config.py](config.py):**
  - Changed `Nautilus24ModelConfig.cooldown_ste_ops` default from `True` → **`False`** (opt-in `--cooldown-ste-ops` kept for controlled ablations).
  - Extended `Nautilus24TrainConfig.resume(..., cooldown_ste_ops: bool | None = None)` and added `Nautilus24TrainConfig.restore_checkpoint(...)` so a legacy pre-cooldown checkpoint (`not curriculum_state["cooldown"]` and `not stacks.ste_ops_active`) can branch cleanly into a **fresh** `--run-name` directory with `--no-cooldown-ste-ops` while strictly validating all remaining config/manifest/optimizer/loader/RNG state and rejecting late or in-place overrides.
- **[train.py](train.py):** Wired `--no-cooldown-ste-ops` / `--cooldown-ste-ops` into `--resume-from` parsing.
- **[model.py](model.py), [README.md](README.md):** Updated docstrings and documentation to match the `cooldown_ste_ops=False` default.
- **[tests/test_model.py](tests/test_model.py), [tests/test_train.py](tests/test_train.py), [scripts/check_nautilus24.py](../../scripts/check_nautilus24.py):** Verified default soft cooldown, opt-in STE persistence, legacy `ckpt_stable.pt` branching with `--no-cooldown-ste-ops`, and guard rejections (`16/16` pytest + `check_nautilus24` passing).

---

## 4. Verification Run: `800M → 1B` Soft Cooldown (`nautilus24_nextgen1b_1b_noste_v1`)

Branched `3,051` cooldown updates (`800.1M → 1,000.0M` tokens) from `runs/nautilus24/nautilus24_nextgen1b_1b_v1/ckpt_stable.pt` with `--no-cooldown-ste-ops` ([queues/nautilus24_1b_noste_cooldown.yaml](../../queues/nautilus24_1b_noste_cooldown.yaml), `popos` Jobs `276–279`), evaluated with the exact same suite run on the original checkpoint ([queues/nautilus24_1b_eval_and_diag.yaml](../../queues/nautilus24_1b_eval_and_diag.yaml), Jobs `271–275`).

### Cooldown Stability (`step 16,787 → 19,837`, 309 logged intervals)

| Metric | Original 1B (`STE`) | Fixed 1B (`no-STE`) | Delta |
|---|---:|---:|---:|
| Max `grad_norm` | `890,393,408.0` | **`1.1387`** | **−7.8 × 10⁸×** |
| Mean `grad_norm` | `2,881,533.1` | **`0.3778`** | Stable |
| Dead-expert steps (`load_min == 0`) | `291 / 309` (`94.2%`) | **`0 / 309` (`0.0%`)** | All 32 experts alive |
| Min `load_min` | `0.00000` | **`0.00208`** | No collapse |
| Min `load_entropy` | `0.8872` | **`0.9682`** | `+0.0810` |
| Max single-expert load | `10.20%` | **`7.45%`** | Better balanced |
| 850M quick val (`C=12`) | `1.9992` *(+0.028 vs 800M)* | **`1.9255`** *(−0.046 vs 800M)* | `−0.0737` |

### Final 1B EMA Validation & OOD Cycle Scaling (`ckpt_final_ema.pt`)

| Metric | 800M (`ckpt_stable`) | Original 1B (`STE`) | Fixed 1B (`no-STE`) | Fixed − STE |
|---|---:|---:|---:|---:|
| Trainer full val `C=8` (`summary.json`) | `1.9723` | `1.9334` | **`1.8758`** | **`−0.0576`** |
| Trainer full val `C=12` (`summary.json`) | `1.9710` | `1.9330` | **`1.8739`** | **`−0.0590`** |
| Trainer full val `C=16` (`summary.json`) | `1.9709` | `1.9332` *(worse)* | **`1.8738`** *(monotonic)* | **`−0.0593`** |
| Eval suite `C=0` (`mantis_turbo.eval`) | `6.2746` | `5.0581` | `6.1710` | Retains burrow reliance |
| Eval suite `C=8` (`mantis_turbo.eval`) | `1.9341` | `1.8918` | **`1.8376`** | **`−0.0542`** |
| Eval suite `C=12` (`mantis_turbo.eval`) | `1.9327` | `1.8913` | **`1.8357`** | **`−0.0556`** |
| Eval suite `C=16` (`mantis_turbo.eval`) | `1.9325` | `1.8914` *(rising)* | **`1.8355`** *(monotonic)* | **`−0.0559`** |
| Eval suite `C=20` OOD (`mantis_turbo.eval`) | `1.9325` | `1.8915` *(rising)* | **`1.8355`** *(monotonic)* | **`−0.0560`** |

**Per-domain EMA gains at `C=12` (`Fixed − STE`):** `openfrontier` **`−0.0991`** (`1.9862 → 1.8872`), `prose_dclm` **`−0.0907`** (`2.9592 → 2.8685`), `prose` **`−0.0891`** (`3.2481 → 3.1590`), `code` **`−0.0781`** (`1.5215 → 1.4433`), `lua_oss` **`−0.0746`** (`1.4316 → 1.3570`), `science` **`−0.0721`** (`2.3546 → 2.2826`), `finemath` **`−0.0702`** (`1.8203 → 1.7501`), `lua_starcoder_clean` **`−0.0694`** (`1.4176 → 1.3482`), `synth` `−0.0091`, `loop_fuel_pretrain` `−0.0064`, `lua_exec` `−0.0032`, `schema_tables_logs` `−0.0017`.

*(Note: Both runs saw unweighted validation loss rise slightly on prompt-downweighted reasoning/trace domains — `prontoqa`, `reading_twins`, `schema_tables_logs`, `lua_func_tests` — despite zero shard repetition. This is a recipe-level effect of `nextgen_1b_v1`'s `reasoning_w_prompt = 0.25` vs. `reasoning_w_answer = 6.0` weighting and `loop_fuel_pretrain` ramping `4.0% → 15.5%` during cooldown, independent of STE.)*

### Causal Stack Kill-Switches at `C=12` (Δ val loss vs. normal)

| Intervention | 800M (`ckpt_stable`) | Original 1B (`STE`) | Fixed 1B (`no-STE`) | Ratio (`Fixed / STE`) |
|---|---:|---:|---:|---:|
| `flat_register` | `+0.7557` | `+0.1153` | **`+0.7783`** | **6.75×** (`code +1.1367`, `prose_dclm +1.1184`, `openfrontier +0.7492`) |
| `max_depth_2` | `+0.1110` | `+0.0079` | **`+0.1133`** | **14.3×** (deep multi-chamber depth `> 2` restored) |
| `fifo_corrupt` | `+0.0238` | `+0.0079` | **`+0.0213`** | **2.7×** (cleanly distinct from `max_depth_2` ⇒ true LIFO) |

### Downstream Execution & Reasoning Benchmarks (`C=12` unless noted)

| Benchmark | 800M (`ckpt_stable`) | Original 1B (`STE`) | Fixed 1B (`no-STE`) | Fixed − STE |
|---|---:|---:|---:|---:|
| **600 Paired Lua (`paired_acc`)** | `9.33%` (56/600) | `24.33%` (146/600) | **`30.17%` (181/600)** | **`+5.83pp`** (`+24%` rel) |
| **600 Paired Lua (`single_acc`)** | `20.25%` | `39.83%` | **`43.75%`** | **`+3.92pp`** |
| **600 Paired Lua `flat_register` drop** | `−2.00pp` (`7.33%`) | `−2.33pp` (`22.00%`) | **`−5.50pp` (`24.67%`)** | **2.4×** stronger causal reliance |
| Lua ID (200 items, `C=12`) | `22.0%` | `45.5%` | **`47.5%`** | **`+2.0pp`** |
| Lua OOD (200 items, `C=12 → 20`) | `9.5% → 9.5%` | `15.0% → 14.5%` | `14.0% →` **`15.5%`** | Monotonic OOD depth scaling |
| PrOntoQA (200 pairs, `C=12` pair / sgl) | `0.5%` / `13.0%` | `0.0%` / `14.0%` | **`0.5%`** / `4.75%` | Pre-SFT baseline (solved in Stage 2) |

Paired Lua family breakdown (`STE → no-STE`, `paired_acc`): `lua_truthiness` `31% → 48%` (`+17pp`; drops to `30%` under `flat_register`), `numeric_for` `44% → 58%` (`+14pp`), `local_functions` `8% → 13%` (`+5pp`), `table_pointer` `17% → 20%` (`+3pp`), `lua_builtins` `42% → 42%` (drops to `32%` under `flat_register`), `local_state` `4% → 0%`.

---

## 5. Artifacts & Checkpoints (`popos`)

- **Original STE run (preserved untouched for reference):** `runs/nautilus24/nautilus24_nextgen1b_1b_v1/`
  - `ckpt_stable.pt` (`step 16,786`, `800.1M` tokens, pre-STE)
  - `evals/ste_diag_v1.json`, `evals/eval_stable_800m.json`, `evals/eval_final_ema.json`, `evals/lua_pairs_c12.json`, `evals/lua_pairs_c12_flat.json` (`pueue` Jobs `271–275`)
- **Fixed soft-cooldown 1B run (parent for Stage 2 SFT & RL):** `runs/nautilus24/nautilus24_nextgen1b_1b_noste_v1/`
  - `ckpt_final_ema.pt` & `ckpt_final.pt` (`step 19,837`, `1,000.0M` tokens, `ste_ops=False`, `op_tau=0.25`)
  - `evals/eval_final_ema.json`, `evals/lua_pairs_c12.json`, `evals/lua_pairs_c12_flat.json` (`pueue` Jobs `276–279`)
