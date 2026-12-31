# Kestrel-50M 1B Pretraining, Post-Training & RL Benchmark Report

**Date:** 31 December 2026 · **Pretraining:** Modal `1× H100` (`2h 56m`) · **Post-Training & Evals:** `popos` RTX 5070 Ti (`16 GB`, `sm_120`)  
**Architecture:** [`models/kestrel50/`](../../models/kestrel50/) (`50,461,840` params) · **Pretrain Mix:** `mantis50_v1` (`v3_1b`, `1,000,013,824` positions)  
**Consolidated Audit Bundle:** [`docs/audits/kestrel50_1b_benchmarks_v1.json`](../audits/kestrel50_1b_benchmarks_v1.json) · **Separate 300M Qwen Graft Study:** [`kestrel50_qwen_300m.md`](kestrel50_qwen_300m.md)

---

## Executive Summary

**Kestrel-50M proves that Dual-Gear Post-Fetch FiLM can multiply Kestrel-25M's unseen rule-following score by `4.6×` (`36 → 165/200` short rules, `167/200` after RLOO), match `Mantis-Prime` on short rules (`165` vs. `163`), overtake `Mantis-Raptor` on post-M5 paired Lua (`223` vs. `212/600`), decode `27%` faster than `Raptor` (`157` vs. `123 tok/s`), and jump Guided Maze RL from `0/36` to `23/36` (`63.9%`) fresh solves—while still falling short of `Raptor` on `4–5` hop long rules (`24` vs. `83/200`) and flat `C = 6 → 9 → 12` depth scaling.**

Measured directly against the three pre-registered promotion bars in [`docs/model_concepts/kestrel50_concept.md`](../model_concepts/kestrel50_concept.md) on the **exact same `mantis50_v1` (`2f623c4b`) dataset and Stage-2/M5 pipeline** as `Mantis-Prime`, `Mantis-Hive`, and `Mantis-Raptor`:

| Pre-Registered Bar (`kestrel50_concept.md`) | Target | Measured (`Kestrel-50M`, `mid_refresh=False`) | Verdict |
|---|---|---|---|
| **1. Speed & Efficiency** | `≥ +25%` `B=1` decode vs. Raptor (`123 tok/s`); `≥ 15%` faster 1B train | **`152–157 tok/s`** eager custom (`+27%` vs. Raptor), **`7.75 ms`** 512-tok prefill (`1.8×` faster than Prime), **`2h 56m`** H100 1B (`72m` Path A on 5070 Ti) | **PASS** *(eager decode trails Prime `170`; CUDA Graphs untested)* |
| **2. Depth & Rule Following** | Positive `C=6→9` gain; `≥85%` of Raptor `4–5h` (`≥71/200`); within `0.01` nats of Raptor base loss (`1.896`) | Flat `C=6→9→12` (`164→165→165` short, `23→24→24` long); `24/200` M5 long rules (`28.9%` of Raptor); `1.9274` shared `v3` base loss (`+0.031` nats behind Raptor) | **FAIL** *(single-prep Cycle-1 FiLM converges early)* |
| **3. Lua & Transfer** | `≥ 258/600` Path A Lua pairs; retain strong `math_lua_v1` transfer | `245/600` Path A (`-13` vs. Raptor), **`223/600` M5 (`+11` ahead of Raptor, smallest M5 Lua drop `-22`)**; **`17.00% → 17.22%`** `math_lua_v1` (`81/100` BBH Bool, `1/100` MBPP-Lua after RLOO) | **MIXED** *(narrow Path A miss, beats Raptor after M5)* |

**Bottom line:** Do **not** scale `1×`-prep `Kestrel-50M` (`mid_refresh=False`) to `2B` yet. It already outperforms `Mantis-Hive` across the board and matches or beats `Mantis-Prime` on short rules, post-M5 validation retention, `math_lua_v1`, and prefill speed—making it Hula's strongest fast 50M FiLM baseline—but closing the remaining `4–5` hop rule gap against `Mantis-Raptor` (`24` vs. `83/200`) requires testing **`mid_refresh=True`** (re-selecting specialists once mid-loop) and/or CUDA-Graph decode benchmarking before spending `2B` compute.

---

## 1. Architecture, H100 Preflight & 1B Pretraining

Kestrel-50M ([`models/kestrel50/config.py`](../../models/kestrel50/config.py)) pairs the `Mantis-50M` 4-independent-Sync front end (`Prelude(1,536)` + `4 × Sync(1,536)` + `SyncAnchor` + `MemoryLatch`, `12.0 MiB` fixed BF16 KV cache) with **Dual-Gear Post-Fetch FiLM** (`decouple_film=True`, `mid_refresh=False`):
- **Cycle 1 (One-time sparse prep):** After Gear A cross-attention, `Router_A` selects `top-4` of `32` specialists (`d_expert = 256`) to generate four FiLM codes `c_A[4, 8, 64]`; after `CompareLanes.prep`, `Router_B` selects `top-4` of `32` dual-input specialists to generate `c_B[4, 8, 64]`.
- **Cycles `2..C` (100% dense L2-resident loop):** Zero sparse MoE dispatch inside the loop—every cycle touches only **`4.17 MiB` BF16** (`<9%` of RTX 5070 Ti's `48 MiB` L2, vs. `51.54 MiB` for Raptor) via fused decoupled FiLM-SwiGLU (`512`-wide) in both gears.

### 1.1 H100 Preflight & 1B Run Summary (`kestrel50_1b_h100_v1`)

| Metric | Measured Value |
|---|---|
| Exact parameters | `50,461,840` (`96.25 MiB` BF16 total · `4.17 MiB` recurrent loop) |
| H100 `sm_90` kernel parity (`preflight_h100_v1.json`) | All `7` FiLM modes PASS (`normal`, `uniform_p`, `disable`, `decoupled_add`, `decoupled_mult`, `uniform_mult`, `coupled_mult`; FP32 max err `≤ 9.54e-07`, BF16 `≤ 6.10e-05`); `gear_b_zero_diff_exact = True`; dual-input `grouped_mm` rel err `1.82e-03` |
| H100 `C = 12, mb = 4` preflight | `288.6 ms/step` · `10,636.4 MiB` (`10.39 GiB`) peak allocated VRAM |
| Fresh 1B H100 pretraining (`mantis50_v1`, seed `1729`) | **`1,000,013,824` positions · `19,837` updates · `2h 56m 34s` (`10,594.5s`) · `0` FP32 retries** (max `grad_norm = 20.87`) |
| Final 1B Training Val (`C6 / C9 / C12`, Raw / EMA) | Raw: `1.9256 / 1.9249 / 1.9249` · **EMA: `1.9257 / 1.9251 / 1.9251`** |
| Shared `v3` Validation (`eval_mantis_validation`, EMA `C6 / C9 / C12`) | `1.9280 / 1.9274 / 1.9275` |

### 1.2 Pretraining Curve & Why Base Loss Trailed Prime/Raptor by `~0.02–0.03` Nats

| Milestone (`kestrel50_1b_h100_v1`) | `C = 6` | `C = 9` | `C = 12` |
|---|---:|---:|---:|
| `100M` (step `3,052`, pure `C6`) | `2.4314` | `2.4754` | `2.5354` |
| `400M` (step `10,682`, `ckpt_pre_growth.pt`) | `2.1051` | `2.1642` | `2.2353` |
| `600M` (step `13,734`, `50% C6 / 50% C9`) | `2.0507` | `2.0502` | `2.0525` |
| `800M` (step `16,786`, `ckpt_stable.pt`) | `2.0264` | `2.0257` | `2.0259` |
| `900M` (step `18,311`, cooldown) | `1.9620` | `1.9614` | `1.9614` |
| **`1,000M` (step `19,837`, EMA)** | `1.9257` | **`1.9251`** | `1.9251` |

Per-domain breakdown on the shared `v3` validation cohort explains the entire `+0.022` nat gap vs. `Mantis-Prime` (`1.9054`):
- **Matched on language & code:** `prose_dclm` `2.8165` (Prime `2.8089`), `prose` `3.0201` (Prime `3.0191`), `finemath` `1.9958` (Prime `1.9924`), **`code` `1.3225` (beats Prime `1.3263`!)**, `lua_oss` `1.3048`, `lua_exec` `0.4025` (Prime `0.3982`).
- **Entire gap lives in `prontoqa`:** `1.6090` vs. Prime `1.2256` (`+0.3834` nats!).
- **Telemetry diagnosis (`C = 9` EMA):** Decoupled FiLM worked as designed (`a_p_gu_abs_diff = 0.063–0.111`, `b_p_gu_abs_diff = 0.120–0.128` — gate and up genuinely selected distinct specialist mixtures), **but per-cycle mixture drift remained tiny** (`a_mean_p_drift = 0.013–0.029`, `b_mean_p_drift = 0.017`) and **`99.6–99.9%` of tokens fell below `CompareLanes`'s difference floor by cycle 9** (`compare_rel_update_rms` decayed `0.173 → 0.033` on prose, `0.086 → 0.028` on PrOntoQA). That early convergence explains both the flat `C = 6 → 9 → 12` curve and why single-prep FiLM stalled on 4–5 hop reasoning.

---

## 2. Post-Training Trajectory (`Base → Path A v2 → M5 SFT v2 → M5 Lua RLOO v2`)

All post-training ran on `popos` RTX 5070 Ti via [`queues/kestrel50_1b_posttrain_v2.yaml`](../../queues/kestrel50_1b_posttrain_v2.yaml) using the identical `Loop Fuel release_v1` + `M5` data and hyperparameters as `Prime`, `Hive`, and `Raptor`:
- **Stage-2 Path A v2:** `10,000` updates (`128,523,520` tokens, `25%` replay, `72.2 min`, `6.42 GiB` peak VRAM, final `train_loss = 0.2667`).
- **Stage-3 M5 Align SFT v2:** `1` epoch (`413` updates, `745,728` tokens, `peak_lr = 3e-5`).
- **Stage-3 M5 Lua WASM RLOO v2:** `64 × 8` probe (`40.3s`) + `60` updates (`3,840` rollouts, `215.4s`, `1.64 GiB` peak VRAM, `0` skipped updates).

### 2.1 End-to-End Scorecard at Nine Cycles (`C = 9`)

| Stage (`C = 9`) | `math_lua_v1` Pilot | `1–3h` Rules `/200` | `4–5h` Rules `/200` | Lua Pairs `/600` | MBPP-Lua `/100` | GSM8K `/100` | Shared `v3` Val Loss ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **1B Base EMA** | `1.78%` | `0` | `0` | `209` (`34.8%`) | `0` | `0` | **`1.9274`** |
| **Stage-2 Path A v2 EMA** | `8.56%` | `114` | `14` | **`245` (`40.8%`)** | `0` | `0` | `2.2055` |
| **M5 Align SFT v2 EMA** | `17.00%` | `165` | **`24`** | `223` (`37.2%`) | `0` | `2`* | `2.3612` |
| **M5 Lua RLOO v2 (60 st)** | **`17.22%`** | **`167`** | `21` | `222` (`37.0%`) | **`1`** | `2`* | — |

*\*Both GSM8K final-integer matches came from corrupted intermediate arithmetic; see Section 2.4.*

### 2.2 Depth Sweeps (`C = 6, 9, 12`) & `B = 1` Latency (`depth.json`)

| Checkpoint | `C` | Shared `v3` Loss ↓ | `1–3h` Rules `/200` (`1/2/3h`) | `4–5h` Rules `/200` (`4/5h`, single `/400`) | Lua ID `/200` | Lua OOD `/200` (`D4 /148`) | Prefill `512` | Decode `tok/s` (`1024`) |
|---|---:|---:|---|---|---:|---:|---:|---:|
| **1B Base EMA** | `6` | `1.9280` | `2` (`1/1/0`) | `0` (`0/0`, `71`) | `107` | `32` (`16`) | `6.48 ms` | `192.7` (`5.19 ms`) |
| **1B Base EMA** | `9` | `1.9274` | `0` (`0/0/0`) | `0` (`0/0`, `69`) | `111` | `33` (`16`) | `7.89 ms` | `152.3` (`6.57 ms`) |
| **1B Base EMA** | `12` | `1.9275` | `0` (`0/0/0`) | `0` (`0/0`, `70`) | `107` | `32` (`15`) | `9.12 ms` | `129.5` (`7.72 ms`) |
| **Path A v2 EMA** | `6` | `2.2065` | `113` (`57/40/16`) | `21` (`14/7`, `205`) | `114` | `33` (`16`) | `6.72 ms` | `192.0` (`5.21 ms`) |
| **Path A v2 EMA** | `9` | `2.2055` | `114` (`57/40/17`) | `14` (`8/6`, `201`) | `114` | `32` (`15`) | `7.89 ms` | `153.5` (`6.51 ms`) |
| **Path A v2 EMA** | `12` | `2.2055` | `113` (`57/39/17`) | `15` (`9/6`, `202`) | `113` | `31` (`15`) | `9.29 ms` | `127.6` (`7.83 ms`) |
| **M5 SFT v2 EMA** | `6` | `2.3594` | `164` (`63/61/40`) | `23` (`14/9`, `207`) | `111` | `27` (`11`) | **`6.45 ms`** | **`193.8`** (`5.16 ms`) |
| **M5 SFT v2 EMA** | `9` | `2.3612` | **`165`** (`63/61/41`) | **`24`** (`14/10`, `209`) | **`114`** | `29` (`13`) | `7.75 ms` | **`156.6`** (`6.39 ms`) |
| **M5 SFT v2 EMA** | `12` | `2.3628` | `165` (`63/61/41`) | `24` (`13/11`, `208`) | `114` | `28` (`12`) | `9.30 ms` | `130.8` (`7.64 ms`) |

**Notable surprise:** Because `C = 6` already captures **`164/200` short rules and `23/200` long rules** (`99%` of `C = 9` performance!), running Kestrel-50M M5 at **`C = 6`** delivers **`193.8 tok/s` (`5.16 ms/tok`)** with virtually zero accuracy drop—faster than `Mantis-Prime` at `C = 9` (`170 tok/s`) and `58%` faster than `Mantis-Raptor` at `C = 9` (`123 tok/s`). Conversely, `C = 6 → 9 → 12` yields almost no extra accuracy, confirming that Cycle-1 static specialist preparation saturates early.

### 2.3 Rule Following & Loop Fuel 10-Family Retention (`retention.json`, `C = 9`)

| Task (`40` groups/family, direct answer unless noted) | Path A v2 EMA | M5 SFT v2 EMA | M5 Lua RLOO v2 |
|---|---:|---:|---:|
| **PrOntoQA dev pairs** (`/100`, `1/2/3h`) | **`98`** (`100%/97%/97%`) | `94` (`97%/97%/88%`) | `94` |
| **PrOntoQA unseen `1–3` hop pairs** (`/200`) | `114` (`57.0%`) | `165` (`82.5%`) | **`167`** (`83.5%`) |
| **PrOntoQA unseen `4–5` hop pairs** (`/200`) | `14` (`7.0%`) | **`24`** (`12.0%`, `52.2%` s) | `21` (`10.5%`, `52.0%` s) |
| `bool_expr_tree` (row / pair) | `79.7%` (`47/59`) / `63.2%` | **`86.4%` (`51/59`) / `73.7%`** | **`86.4%` / `73.7%`** |
| `order_constraints` (row / pair) | `79.0%` (`49/62`) / `59.1%` | **`79.0%` / `63.6%`** | **`79.0%` / `63.6%`** |
| `syllogism_multi_template` (row / pair) | **`96.2%` (`77/80`) / `95.0%`** | `95.0%` / `90.0%` | `95.0%` / `90.0%` |
| `word_math_steps` (compact trace row / pair) | **`100.0%` (`59/59`) / `100%`** | **`100.0%` / `100%`** | **`100.0%` / `100%`** |
| `entity_tracking_swaps` (row / pair) | `67.2%` (`41/61`) / `52.4%` | `68.9%` (`42/61`) / `52.4%` | `68.9%` / `52.4%` |
| `state_automata` (row) | `72.5%` (`29/40`) | `67.5%` (`27/40`) | `70.0%` (`28/40`) |
| `lua_exec_trace` (row / pair) | `44.1%` (`26/59`) / `36.8%` | `40.7%` / `26.3%` | `39.0%` / `21.1%` |
| `code_trace_to_output` (row) | `42.5%` (`17/40`) | `35.0%` (`14/40`) | `32.5%` (`13/40`) |
| `pointer_chasing_trace` (row / pair) | `20.3%` (`12/59`) / `10.5%` | `23.7%` (`14/59`) / `5.3%` | `23.7%` / `5.3%` |
| `lua_plan_to_code` (exact text row) | `15.0%` (`6/40`) | `10.0%` (`4/40`) | `10.0%` (`4/40`) |

M5 SFT gave Kestrel-50M an unusually large unseen short-rule boost (**`114 → 165/200`, `+51` pairs**, vs. Prime's `+22` and Raptor's `+1`) alongside **`+10` long-rule pairs (`14 → 24/200`)** and **`86.4%`** on boolean expression trees (`51/59`, exceeding Prime's `48/59`), while preserving `100%` compact word math and stronger `order_constraints` (`49/62` vs. Prime's `31/62`)!

### 2.4 Frozen `math_lua_v1` Pilot (`596` Items, WASM Lua 5.4, `C = 9`)

| Task | Base 1B | Path A v2 | M5 SFT v2 | M5 RLOO v2 |
|---|---:|---:|---:|---:|
| **GSM8K** (`/100`, valid %) | `0` (`0%`) | `0` (`0%`) | `2`* (`90%`) | `2`* (`92%`) |
| **BBH Boolean Expressions** (`/100`, ranked %) | `16` (`60%`) | `72` (`69%`) | `78` (`61%`) | **`81`** (`61%`) |
| **BBH Order (3-obj)** (`/100`, valid / ranked) | `0` (`0% / 35%`) | `1` (`4% / 29%`) | `32` (`100% / 30%`) | `31` (`100% / 29%`) |
| **BBH Track (3-obj)** (`/100`, valid / ranked) | `0` (`0% / 34%`) | `4` (`13% / 34%`) | `37` (`100% / 39%`) | `34` (`100% / 36%`) |
| **Logic domain mean** | `5.33%` | `25.67%` | **`49.00%`** | `48.67%` |
| **MBPP-Lua pass@1** (`/100`, assertions `/308`) | `0` (`2/308`, `2` progs) | `0` (`0/308`) | `0` (`5/308`, `3` progs) | **`1`** (`5/308`, `3` progs) |
| **Domain average (Headline Pilot)** | **`1.78%`** | **`8.56%`** | **`17.00%`** | **`17.22%`** |
| **Diagnostics (`/96`)** | `1` | `11` | **`30`** | **`30`** |
| `sum2 / sum5 / swap1 / swap3 / lua_lit / lua_expr` (`/16` ea) | `0/1/0/0/0/0` | `0/1/4/4/2/0` | `8/1/5/3/1/12` | `8/1/5/3/1/12` |

**Paired bootstrap intervals (`2,000` group resamples, seed `1729`):**
- `Path A − Base 1B`: **`+6.78 pp`** (`95% CI: +5.56 to +8.00`)
- `M5 SFT − Path A`: **`+8.44 pp`** (`95% CI: +6.22 to +10.56`)
- `M5 RLOO − M5 SFT`: **`+0.22 pp`** (`95% CI: -0.56 to +1.21`, overlaps zero)
- `M5 RLOO − Path A`: **`+8.67 pp`** (`95% CI: +6.56 to +11.00`)

**Honest audit of the pilot score:**
- **BBH Boolean (`16 → 81/100`) & Diagnostics (`30/96`):** Genuine reasoning improvement—`81/100` nearly ties Hive M5 (`82/100`) and beats Prime (`76`) and Raptor (`69`), with `8/16` `sum2` and `12/16` `lua_expression`.
- **MBPP-Lua (`0 → 1/100` after RLOO):** Lua WASM RLOO unlocked one clean, genuine Lua 5.4 solution (`mbpp_566_sum_digits`: `while n > 0 do tot = tot + (n % 10); n = n // 10 end; return tot end`), with `100%` `<|eos|>` termination and `0%` cap hits (`5/308` assertions passed across `3` programs; remaining failures: `45` assertion, `49` runtime, `4` syntax, `1` timeout). Still trails `Mantis-Prime M5` (`3/100`, `16/308` assertions) and `Nautilus-24M M5` (`3/100`, `11/308` assertions).
- **BBH Order & Track (`31–37/100`):** Format-compliance lift with strong choice bias—M5 SFT emitted `58 (B) / 42 (C) / 0 (A)` on `order` (`30%` ranked) and `73 (C) / 14 (A) / 13 (B)` on `track` (`39%` ranked), consistent with the other 50M M5 checkpoints.
- **GSM8K (`2/100`):** Both hits (`20` and `6`) came from broken intermediate math (`10*20/100=10, 10-10=10, *10=20` and `30-30=15, -30=2, *3=6`). Treat GSM8K arithmetic as unsolved (`0/100` genuine).

### 2.5 Paired Lua Execution (`600` Pairs, `C = 9`) & Verifiable Lua RLOO v2

| Checkpoint (`C = 9`) | Total `/600` | Truthiness | Loops | Functions | Tables | Built-ins | State |
|---|---:|---:|---:|---:|---:|---:|---:|
| **1B Base EMA** | `209` (`34.8%`) | `67` | `64` | `7` | `23` | `46` | `2` |
| **Path A v2 EMA** | **`245` (`40.8%`)** | **`82`** | **`73`** | **`10`** | `32` | `45` | `3` |
| **M5 SFT v2 EMA** | `223` (`37.2%`) | `65` | `67` | `8` | **`33`** | `45` | **`5`** |
| **M5 Lua RLOO v2 (60 st)** | `222` (`37.0%`) | `64` | `68` | `8` | **`33`** | `45` | `4` |

- **Strongest M5 Lua retention in the 50M family:** M5 SFT dropped only **`-22` Lua pairs** (`245 → 223`, compared to `-46` for Raptor, `-51` for Prime, and `-59` for Hive), lifting Kestrel-50M ahead of Raptor M5 (`212/600`) and Hive M5 (`192/600`). Note that `local_functions` (`8–10`) and `table_pointer` (`32–33`) remain weaker than Prime (`15–23` functions, `52–54` tables)—consistent with Raptor's fixed-B-ID ablation showing multi-step Lua benefits from re-selecting specialists mid-loop.
- **Lua 5.4 WASM RLOO v2:** Probe (`64 × 8`, `40.3s`) showed the highest base Lua synthesis readiness of any tested checkpoint (`92.2%` greedy pass, `98.4%` pass@8, `99.2%` syntax validity, `60.9%` mixed-reward groups, `logp_parity_max_diff = 0.0685`, `0` nonfinite). Over `60` updates (`3,840` rollouts, `215.4s`, `1.64 GiB` peak VRAM, `0` skipped, `load_balance_unchanged = True`), sampled pass rate rose `80.2% → 81.4%` (`reward 0.807 → 0.819`), unlocking `1/100` MBPP-Lua and `+3` BBH Boolean (`78 → 81`) while holding paired Lua flat (`223 → 222/600`).

### 2.6 Maze RL Pilot (`kestrel50_1b_maze_rl_v2`): Standout Guided RL Win

| Mode / Checkpoint (`C = 9`) | Fresh Mazes `/36` | Tiny Mazes `/20` | Wall Hit Rate | Policy / Notes |
|---|---:|---:|---:|---|
| Direct Navigation — Path A baseline | `0` | `0` (`3` legal) | `72.0%` / `84.5%` | All episodes stopped in `loop` |
| Direct Maze RL (`30` groups, `21` updates, `73s`) | `0` | `0` | `72.0%` / `84.5%` | `12/360` goal rollouts in train, `0` greedy eval solves |
| Unrestricted Lua Maze Probe (`4` groups, `35s`) | — | — | — | `48/48` episodes failed `syntax` (`0.0` mean reward) |
| Guided Lua Template — Path A baseline | `0` (`0.0%`) | `4` (`20.0%`) | `0.0%` | `visible = false`, `fresh = false`, `order = "NEWS"` |
| **Guided Lua RL (`30` groups, `29` updates, `99.7s`)** | **`23` (`63.9%`)** | **`15` (`75.0%`)** | **`0.0%`** | **`visible = true`, `fresh = true`, `order = "WENS"`** |

Guided RLOO cleanly learned all three policy flags (`visible`, `fresh`, and exploration priority `"WENS"`), lifting fresh unseen maze solves from **`0% → 63.9%` (`23/36`, efficiency `0.550`)** and tiny solves from **`20% → 75.0%` (`15/20`, efficiency `0.665`)** with zero wall collisions—the highest Guided Maze RL solve rate recorded so far across Kestrel-50M and Nautilus-24M (`16/36` fresh, `14/20` tiny).

---

## 3. Direct Four-Way 50M Comparison (Matched `mantis50_v1` Dataset & Post-Training)

All four 50M models below pretrained for `1,000,013,824` positions on `mantis50_v1` (`2f623c4b`) and ran the identical `10,000`-step `Path A` + `1`-epoch `M5 SFT` pipeline, evaluated at `C = 9` EMA:

| Model | Params | Base `v3` Loss ↓ | Path A / M5 Loss ↓ | Path A / M5 Short Rules `/200` | Path A / M5 Long Rules `/200` | Path A / M5 Lua Pairs `/600` | M5 Pilot (`RLOO`) | M5 BBH Bool `/100` | M5 MBPP-Lua `/100` | `B=1` Decode `tok/s` (`C=9`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Kestrel-50M`** *(this report)* | `50.46M` | `1.9274` | `2.2055 / 2.3612` | `114 / 165` *(`167`)* | `14 / 24` *(`21`)* | `245 / 223` *(`222`)* | `17.00%` *(`17.22%`)* | **`78`** *(`81`)* | `0` *(`1`)* | **`157`** *(`194` @ C6)* |
| [`Mantis-Prime`](mantis50_1b_design_comparison.md) | `50.07M` | `1.9054` | `2.2117 / 2.4288` | `141 / 163` | `21 / 33` | **`293 / 242`** | `16.11%` | `76` | **`3`** | `~170` |
| [`Mantis-Hive`](mantis50_1b_design_comparison.md) | `50.33M` | `1.905` | `2.1939 / 2.4756` | `76 / 73` | `13 / 17` | `251 / 192` | **`17.44%`** | **`82`** | `1` | — |
| [`Mantis-Raptor`](mantis50_1b_design_comparison.md) | `50.07M` | **`1.896`** | **`2.1589 / 2.3197`** | **`194 / 195`** | **`81 / 83`** | `258 / 212` | `16.56%` | `69` | `0` | `~123` |
| *[`Kestrel-25M v2`](kestrel25_v2_posttraining_results.md) (ref)* | *`25.21M`* | *`1.9495` (v2)* | *`2.3718 / 2.5334`* | *`43 / 36`* | *`5 / 5`* | *—* | *`17.00%`* | *`68`* | *`2`* | *`~90` (`478` CG)* |

---

## 4. Key Takeaways & Next Experiments

1. **Dual-Gear FiLM worked for short rules and SFT stability, not for deep multi-hop extrapolation.** Adding `CompareLanes` + Gear B FiLM lifted Kestrel from `36/200` (Kestrel-25M) to **`165/200` unseen short rules** (beating `Prime` and `Hive`), kept the smallest M5 Lua degradation (`-22` pairs), and achieved `194 tok/s` at `C = 6` with near-identical accuracy to `C = 9`.
2. **Static Cycle-1 specialist preparation is the remaining ceiling.** Both the flat `C = 6 → 9 → 12` curve (`a/b_mean_p_drift ≤ 0.029`, `99.8%` below diff floor by cycle 9) and the `24` vs. `83/200` long-rule gap against `Mantis-Raptor` point to the exact same bottleneck: once Cycle 1 picks 4 specialists per gear, the dense `512`-wide FiLM loop stops making large multi-hop updates past cycle `6`.
3. **Recommended next test before any `2B` Kestrel-50M run:**
   - Run the planned **`mid_refresh=True` 100M ablation** ([`queues/kestrel50_pilot_100m_compare.yaml`](../../queues/kestrel50_pilot_100m_compare.yaml)) plus causal FiLM kill-switches (`gain_A = 0`, `gain_B = 0`, `uniform_p`, `freeze_p`) to test whether a single mid-loop specialist refresh unlocks `C = 6 → 9 → 12` depth gains and closes the Lua `table_pointer` / `4–5` hop rule gap against Raptor.
   - Benchmark **CUDA-Graph `B = 1` decode** on Kestrel-50M's `4.17 MiB` L2-resident loop (where Kestrel-25M jumped `5×` from `~90 → 478 tok/s`) to quantify its true serving-speed advantage over Prime and Raptor.
   - Separately, note Kestrel-50M's strong compatibility with external donor initialization: on 300M H100 screening, a Qwen-3 graft improved Kestrel-50M BPB by **`4.51%`** original / **`4.12%`** reserved ([`kestrel50_qwen_300m.md`](kestrel50_qwen_300m.md)).
