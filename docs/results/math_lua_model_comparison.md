# Project Hula Model Comparison on `math_lua_v1` (Pilot)

Cross-model evaluation of Project Hula’s flagship architectures and post-trained **Trapdoor-24M** (`24.8M`, `R=12`) and **Mantis-Turbo** (`25.65M`, `C=9`, custom Blackwell CUDA kernels) checkpoints on the frozen **`math_lua_v1` pilot split** (`596` items: `100` GSM8K, `300` BBH across 3 tasks, `100` MBPP-Lua, `96` diagnostics), using **plain prompts** (per [math_lua_pilot.md](math_lua_pilot.md)), greedy CUDA `bf16` decoding on `popos` (`NVIDIA GeForce RTX 5070 Ti`), and the pinned **Lua 5.4 WASM + LuaUnit 3.4** backend (`--lua wasm`).

The `confirm` split (`1,966` items) and `data/eval/instructions_v1/test` (`240` items) remain **sealed**.

---

## Executive Summary

1. **`mantis_turbo_1B_v2_maze_rollout_m5_rloo` (`16.67%`) is now the #1 model in all of Project Hula** — setting all-time Project Hula records on **`gsm8k` (`3/100`, `89%` valid)**, **BBH `boolean_expressions` (`78/100` = `78.0%`)**, and **BBH `logical_deduction` (`34/100` = `34.0%`)**, while passing `mbpp-lua` (`1/100`, `93%` valid / `98%` EOS), evaluating in **`90s` (`189 MiB` VRAM)**, AND still solving **`16/20` (`80.0%`)** of Tiny MazeEval (`16/16` recovery, `12/12` Demo A/B pairs)!
   - Adding spatial memory + backtracking (`maze_rollout_v1`) before M5 lifted pre-M5 `math_lua_v1` from `8.11%` (matched `maze_pilot_continued` control, `0/100` `track`) to **`9.44%`** (`+1.33 pp`, `13/100` `track`), and applying M5-Align-SFT (`15.89%`) + Lua WASM RLOO (`16.67%`) pushed Mantis-Turbo **`+1.34 pp`** above pre-maze `mantis_turbo_1B_v2_m5_rloo_lua` (`15.33%`) and **`+0.45 pp`** above `trapdoor24_m5_align_sft` (`16.22%`).
   - **`trapdoor24_m5_align_sft` (`16.22%`)** is #2 overall (`gsm8k 1/100`, `BBH 46.67%`, `mbpp-lua 1/100`, `31/96` diagnostics), followed by `mantis_turbo_1B_v2_maze_rollout_m5_sft` (`15.89%`, `83s`) and tied #4 `mantis_turbo_1B_v2_m5_rloo_lua` / `trapdoor24_m5_rloo_lua` (`15.33%`).
2. **Mantis-Turbo sets the raw base-model and BBH `boolean_expressions` records:**
   - Among raw 1B base checkpoints, **`mantis_turbo_1B_v2_base` (`0.67%`)** is **`6×` higher** than `trapdoor24_1B_base` (`0.11%`), hitting `6/100` strict on BBH `boolean_expressions`, **`69%`** runnable valid Lua on `mbpp-lua` (only `1` syntax error vs `33%` valid on `trapdoor24_1B_base`), `1/96` diagnostics (`sum5: 1/16`), and tying `trapdoor24_1B_base` at `128/300` (`42.7%`) BBH `rank_hit` in `346s` vs `553s` (`1.60×` faster).
   - After 10,000 steps of Stage 2 Loop-Fuel `release_v1` Path A, **`mantis_turbo_1B_v2_stage2_pathA` (`8.22%`)** achieves Project Hula's **highest strict BBH `boolean_expressions` score (`74/100` = `74.0%`)**, **`99%` valid / `100%` EOS** on `mbpp-lua` with fewer than half the runtime crashes of `trapdoor24` Exp 6A (`29` vs `63`), and **`196s`** total eval runtime (`1.80×` faster than Trapdoor Exp 6A's `353s`). On `release_v1_eval`, it also set Project Hula's all-time `lua_exec val_id` record (**`71.25%`**) and `100.0%` (`200/200`) WASM `lua_plan_to_code` `pass@1`.
   - Adding 2,000 steps of counterfactual maze twins + full-episode DFS rollouts (**`mantis_turbo_1B_v2_maze_rollout_v1`**, before any M5-SFT) lifts pre-M5 overall `math_lua_v1` to **`9.44%`** (**#1 pre-M5 model in Project Hula**, surpassing `trapdoor24_loop_fuel_release_v1_pathA`'s `9.00%`), unlocking **`13/100`** strict on BBH `tracking_shuffled_objects` (`0 → 13`), **`4/16`** (`100%` valid) on `swap3` (`1 → 4`), and **`10/96`** diagnostics while solving **`34/36` (`94.4%`)** unseen fresh mazes and **`18/20` (`90.0%`)** Tiny MazeEval with `0.0%` wall rate. See [docs/results/mantis_turbo_maze_results.md](mantis_turbo_maze_results.md).
3. **Trapdoor-24M retains an edge on arithmetic diagnostics (`sum2`) and pre-SFT BBH `rank_hit`:**
   - **`trapdoor24_loop_fuel_release_v1_pathA` (`9.00%`)** leads all Stage 2 checkpoints in total BBH `rank_hit` (**`145/300` = `48.3%`** vs `132/300` for Mantis Path A) and was Project Hula's first `mbpp-lua` `pass@1` (`1/100`, `100%` valid / `100%` EOS). See [docs/results/loop_fuel_release_v1_exp6a_results.md](loop_fuel_release_v1_exp6a_results.md).
   - After M5-SFT/RLOO, `trapdoor24` reaches `31–32/96` diagnostics (`8/16` `sum2`, `2/16` `lua_literal`) vs `20–21/96` (`2/16` `sum2`, `1/16` `sum5`, `0/16` `lua_literal`) for `mantis_turbo`, while both hit `4–5/16` on `swap1`, `3–5/16` on `swap3`, and `11–12/16` on `lua_expression`.
4. **Loop-Fuel + M5 beats all earlier post-training and all non-looped / older looped baselines by a wide margin:**
   - Earlier `trapdoor24_loop_fuel_pilot5` (`7.56%`), `trapdoor24_sft_v9_ep1_lr1e5` (`6.22%`), and `trapdoor24_rloo_lua_sft_40st` (`5.22%`) all trail the `release_v1` + M5 stack (`15.11–16.22%`), while older base models (`gecko50_1B_p2`, `gecko50_ctrl_p1`, `shrew16_1B`, `probeloop50_2a`, `loop30_2a`) remain at `0.00–0.11%`.

---

## Full 21-Model Scorecard (`math_lua_v1 --split pilot --lua wasm`)

| Model | Arch | Step | Overall (`Rev-468`) | Math (`gsm8k`) | Logic (`BBH`) | `bool_expr` strict (`rank`) | `log_ded` (`rank`) | `track` (`rank`) | `BBH` Rank (`/300`) | `mbpp-lua` pass (`valid` / `EOS`) | Diag (`/96`) | Time / VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`mantis_turbo_1B_v2_maze_rollout_m5_rloo`** | `mantis_turbo` | `60` | **`16.67%`** | **`3/100`** (**`89%`**v) | `46.00%` | **`78%`** (`67%`) | **`34%`** (`34%`) | `26%` (`34%`) | `135` (`45.0%`) | **`1/100`** (`93%` / `98%`) | `22/96` | `90s` / `189 MiB` |
| `trapdoor24_m5_align_sft` *(from Exp 6A)* | `trapdoor24` | `412` | `16.22%` | `1/100` (`85%`v) | **`46.67%`** | `70%` (`67%`) | `33%` (`31%`) | **`37%`** (`34%`) | `132` (`44.0%`) | **`1/100`** (`92%` / `99%`) | `31/96` | `153s` / `188 MiB` |
| `mantis_turbo_1B_v2_maze_rollout_m5_sft` | `mantis_turbo` | `412` | `15.89%` | `1/100` (`88%`v) | `45.67%` | `77%` (`68%`) | **`34%`** (`36%`) | `26%` (`34%`) | `138` (`46.0%`) | **`1/100`** (`93%` / `97%`) | `22/96` | **`83s`** / `189 MiB` |
| `mantis_turbo_1B_v2_m5_rloo_lua` *(from M5-SFT)* | `mantis_turbo` | `60` | `15.33%` | `1/100` (`81%`v) | `44.00%` | `69%` (`62%`) | `32%` (`38%`) | `31%` (`34%`) | `134` (`44.7%`) | **`1/100`** (`90%` / `96%`) | `21/96` | `106s` / `189 MiB` |
| `trapdoor24_m5_rloo_lua` *(from M5-SFT)* | `trapdoor24` | `60` | `15.33%` | `0/100` (`84%`v) | `45.00%` | `71%` (`64%`) | `30%` (`30%`) | `34%` (`36%`) | `130` (`43.3%`) | **`1/100`** (`92%` / `99%`) | **`32/96`** | `160s` / `188 MiB` |
| `mantis_turbo_1B_v2_m5_align_sft` *(from Path A)* | `mantis_turbo` | `412` | `15.11%` | `0/100` (`83%`v) | `44.33%` | `68%` (`59%`) | `32%` (`38%`) | `33%` (`36%`) | `133` (`44.3%`) | **`1/100`** (`90%` / `97%`) | `20/96` | `97s` / `189 MiB` |
| **`mantis_turbo_1B_v2_maze_rollout_v1`** *(pre-M5)* | `mantis_turbo` | `1000` | `9.44%` | `0/100` (`6%`v) | `28.33%` | `71%` (`61%`) | `1%` (`37%`) | `13%` (`30%`) | `128` (`42.7%`) | `0/100` (`97%` / `99%`) | `10/96` | `174s` / `189 MiB` |
| `trapdoor24_loop_fuel_release_v1_pathA` | `trapdoor24` | `10000` | `9.00%` | `0/100` (`0%`v) | `26.00%` | `73%` (**`69%`**) | `1%` (`42%`) | `4%` (`34%`) | **`145`** (`48.3%`) | **`1/100` (`100%` / `100%`)** | `10/96` | `353s` / `188 MiB` |
| `mantis_turbo_1B_v2_stage2_pathA` | `mantis_turbo` | `10000` | `8.22%` | `0/100` (`0%`v) | `24.67%` | `74%` (`68%`) | `0%` (`35%`) | `0%` (`29%`) | `132` (`44.0%`) | `0/100` (`99%` / **`100%`**) | `7/96` | `196s` / `189 MiB` |
| `mantis_turbo_1B_v2_maze_continued` *(ctrl)* | `mantis_turbo` | `1000` | `8.11%` | `0/100` (`1%`v) | `24.33%` | `73%` (`65%`) | `0%` (`33%`) | `0%` (`29%`) | `127` (`42.3%`) | `0/100` (`97%` / **`100%`**) | `11/96` | `278s` / `189 MiB` |
| `trapdoor24_exp6b_wsd_pathA` | `trapdoor24` | `10000` | `7.89%` | `0/100` (`0%`v) | `23.67%` | `69%` (`66%`) | `2%` (**`43%`**) | `0%` (`32%`) | `141` (`47.0%`) | `0/100` (**`100%` / `100%`**) | `9/96` | `356s` / `188 MiB` |
| `trapdoor24_loop_fuel_pilot5` | `trapdoor24` | `2000` | `7.56%` (`7.58%`) | **`1/100`** (`36%`v) | `21.67%` | `65%` (**`69%`**) | `0%` (`38%`) | `0%` (`36%`) | `143` (`47.7%`) | `0/100` (`18%` / `9%`) | `5/96` | `237s` / `188 MiB` |
| `trapdoor24_sft_v9_ep1_lr1e5` | `trapdoor24` | `125` | `6.22%` (`6.22%`) | `0/100` (`0%`v) | `18.67%` | `56%` (`59%`) | `0%` (`36%`) | `0%` (`31%`) | `126` (`42.0%`) | `0/100` (`22%` / `12%`) | `0/96` | `332s` / `188 MiB` |
| `trapdoor24_rloo_lua_sft_40st` | `trapdoor24` | `40` | `5.22%` (`5.22%`) | `0/100` (`0%`v) | `15.67%` | `47%` (`57%`) | `0%` (`36%`) | `0%` (`33%`) | `126` (`42.0%`) | `0/100` (`54%` / `64%`) | `1/96` | `186s` / `188 MiB` |
| **`mantis_turbo_1B_v2_base`** *(C=9)* | `mantis_turbo` | `19837` | **`0.67%`** | `0/100` (`0%`v) | `2.00%` | `6%` (`55%`) | `0%` (`36%`) | `0%` (**`37%`**) | `128` (`42.7%`) | `0/100` (`69%` / `0%`) | `1/96` | `346s` / `189 MiB` |
| `trapdoor24_1B_base` *(R=12)* | `trapdoor24` | `19837` | `0.11%` (`0.11%`) | `0/100` (`0%`v) | `0.33%` | `1%` (`57%`) | `0%` (`37%`) | `0%` (`34%`) | `128` (`42.7%`) | `0/100` (`33%` / `0%`) | `0/96` | `553s` / `188 MiB` |
| `gecko50_1B_p2` (`--passes 2`) | `gecko50` | `15259` | `0.11%` (`0.11%`) | `0/100` (`0%`v) | `0.33%` | `0%` (`43%`) | `1%` (`36%`) | `0%` (`32%`) | `111` (`37.0%`) | `0/100` (`9%` / `0%`) | `0/96` | `147s` / `257 MiB` |
| `gecko50_ctrl_p1` (`--passes 1`) | `gecko50` | `19878` | `0.00%` (`0.00%`) | `0/100` (`0%`v) | `0.00%` | `0%` (`49%`) | `0%` (`32%`) | `0%` (`26%`) | `107` (`35.7%`) | `0/100` (`14%` / `0%`) | `0/96` | `87s` / `250 MiB` |
| `shrew16_1B` | `shrew16` | `15259` | `0.00%` (`0.00%`) | `0/100` (`0%`v) | `0.00%` | `0%` (`42%`) | `0%` (`36%`) | `0%` (`34%`) | `112` (`37.3%`) | `0/100` (`26%` / `0%`) | `0/96` | `247s` / `117 MiB` |
| `probeloop50_2a` | `probeloop50` | `1526` | `0.00%` (`0.00%`) | `0/100` (`0%`v) | `0.00%` | `0%` (`44%`) | `0%` (`42%`) | `0%` (`34%`) | `120` (`40.0%`) | `0/100` (`0%` / `0%`) | `0/96` | `163s` / `262 MiB` |
| `loop30_2a` | `loop30` | `1526` | `0.00%` (`0.00%`) | `0/100` (`0%`v) | `0.00%` | `0%` (`50%`) | `0%` (`34%`) | `0%` (`33%`) | `117` (`39.0%`) | `0/100` (`2%` / `0%`) | `0/96` | `165s` / `158 MiB` |

*Notes: `Rev-468` is the separate 468-item reviewed score from `scripts/review_math_lua_pilot.py` (computed on the initial 9-model sweep). Fixed constant baseline (`True, B, B`) on BBH pilot is `116/300` (`38.7%`). `gsm8k` `last_number_hit` was `2%` for `trapdoor24_loop_fuel_pilot5`, `1%` for `trapdoor24_m5_align_sft`, `mantis_turbo_1B_v2_m5_rloo_lua`, and `trapdoor24_exp6b_wsd_pathA`, and `0%` for all other models. All `mantis_turbo` runs evaluate at compute-matched `C=9` cycles with custom Blackwell CUDA kernels.*

---

## Diagnostic Breakdown (`96` Items: `16` per Task)

| Model | `sum2` (`valid`) | `sum5` (`valid`) | `swap1` (`valid`) | `swap3` (`valid`) | `lua_literal` (`valid`) | `lua_expression` (`valid`) | Total (`/96`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`trapdoor24_m5_rloo_lua`** | **`8/16`** (`100%`) | `0/16` (`100%`) | **`5/16`** (`100%`) | **`5/16`** (`100%`) | `2/16` (`100%`) | **`12/16`** (`100%`) | **`32/96`** |
| `trapdoor24_m5_align_sft` | **`8/16`** (`100%`) | `0/16` (`100%`) | **`5/16`** (`100%`) | `4/16` (`100%`) | `2/16` (`100%`) | **`12/16`** (`100%`) | `31/96` |
| **`mantis_turbo_1B_v2_maze_rollout_m5_rloo`** | `1/16` (`100%`) | `0/16` (`100%`) | `4/16` (`100%`) | `4/16` (`100%`) | `1/16` (`100%`) | **`12/16`** (`100%`) | `22/96` |
| `mantis_turbo_1B_v2_maze_rollout_m5_sft` | `1/16` (`100%`) | `0/16` (`100%`) | `4/16` (`100%`) | `4/16` (`100%`) | `1/16` (`100%`) | **`12/16`** (`100%`) | `22/96` |
| `mantis_turbo_1B_v2_m5_rloo_lua` | `2/16` (`100%`) | **`1/16`** (`100%`) | `4/16` (`100%`) | `3/16` (`100%`) | `0/16` (`100%`) | `11/16` (`100%`) | `21/96` |
| `mantis_turbo_1B_v2_m5_align_sft` | `2/16` (`100%`) | `0/16` (`100%`) | `4/16` (`100%`) | `3/16` (`100%`) | `0/16` (`100%`) | `11/16` (`100%`) | `20/96` |
| `mantis_turbo_1B_v2_maze_rollout_v1` | `0/16` (`25%`) | **`1/16`** (`31%`) | `4/16` (`100%`) | `4/16` (`100%`) | `1/16` (`100%`) | `0/16` (`100%`) | `10/96` |
| `trapdoor24_loop_fuel_release_v1_pathA` | `4/16` (`100%`) | `0/16` (`100%`) | `3/16` (`100%`) | `0/16` (`25%`) | **`3/16`** (`100%`) | `0/16` (`100%`) | `10/96` |
| `trapdoor24_exp6b_wsd_pathA` | `5/16` (`94%`) | **`1/16`** (`94%`) | `0/16` (`0%`) | `0/16` (`0%`) | **`3/16`** (`100%`) | `0/16` (`100%`) | `9/96` |
| `mantis_turbo_1B_v2_stage2_pathA` | `0/16` (`38%`) | **`1/16`** (`38%`) | `4/16` (`69%`) | `1/16` (`75%`) | `0/16` (`100%`) | `1/16` (`100%`) | `7/96` |
| `trapdoor24_loop_fuel_pilot5` | `1/16` (`75%`) | `0/16` (`62%`) | `0/16` (`0%`) | `0/16` (`0%`) | `2/16` (`100%`) | `2/16` (`100%`) | `5/96` |
| `mantis_turbo_1B_v2_base` | `0/16` (`94%`) | **`1/16`** (`100%`) | `0/16` (`0%`) | `0/16` (`0%`) | `0/16` (`0%`) | `0/16` (`100%`) | `1/96` |
| `trapdoor24_rloo_lua_sft_40st` | `0/16` (`0%`) | `0/16` (`0%`) | `0/16` (`0%`) | `0/16` (`0%`) | `0/16` (`56%`) | `1/16` (`88%`) | `1/96` |
| All other 7 base/early models | `0/16` (`0–6%`) | `0/16` (`0%`) | `0/16` (`0%`) | `0/16` (`0%`) | `0/16` (`0–19%`) | `0/16` (`25–100%`) | `0/96` |

---

## Paired Bootstrap Comparisons (`shared.evaluation.math_lua compare`, 2,000 draws)

Baseline pilot comparisons from the initial matched `code_hash` sweep on `popos` (`trapdoor24_1B_base` ran earlier before `models/trapdoor24/icot.py` was edited for Loop-Fuel):

| Candidate − Baseline | Mode | Overall Δ pp (`95% CI`) | Logic Δ pp (`95% CI`) | `bool_expr` W / L / T (`Δ pp`) | Math Δ pp |
|---|---|---:|---:|---:|---:|
| **`loop_fuel_pilot5` − `sft_v9_ep1_lr1e5`** | `checkpoint` | **`+1.33`** `[+0.44, +2.33]` | **`+3.00`** `[+1.00, +5.33]` | **`10 / 1 / 89`** (`+9.0`) | `+1.0` |
| **`loop_fuel_pilot5` − `rloo_lua_sft_40st`** | `checkpoint` | **`+2.33`** `[+1.33, +3.44]` | **`+6.00`** `[+3.67, +8.33]` | **`18 / 0 / 82`** (`+18.0`) | `+1.0` |
| **`loop_fuel_pilot5` − `gecko50_1B_p2`** | `architecture` | **`+7.44`** `[+6.22, +8.67]` | **`+21.33`** `[+18.00, +24.33]` | **`65 / 0 / 35`** (`+65.0`) | `+1.0` |
| **`loop_fuel_pilot5` − `gecko50_ctrl_p1`** | `architecture` | **`+7.56`** `[+6.33, +8.78]` | **`+21.67`** `[+18.67, +24.67]` | **`65 / 0 / 35`** (`+65.0`) | `+1.0` |
| **`loop_fuel_pilot5` − `shrew16_1B`** | `architecture` | **`+7.56`** `[+6.33, +8.78]` | **`+21.67`** `[+18.67, +24.67]` | **`65 / 0 / 35`** (`+65.0`) | `+1.0` |
| **`loop_fuel_pilot5` − `probeloop50_2a`** | `architecture` | **`+7.56`** `[+6.33, +8.78]` | **`+21.67`** `[+18.67, +24.67]` | **`65 / 0 / 35`** (`+65.0`) | `+1.0` |
| **`loop_fuel_pilot5` − `loop30_2a`** | `architecture` | **`+7.56`** `[+6.33, +8.78]` | **`+21.67`** `[+18.67, +24.67]` | **`65 / 0 / 35`** (`+65.0`) | `+1.0` |
| `gecko50_1B_p2` − `gecko50_ctrl_p1` | `architecture` | `+0.11` `[0.00, +0.33]` | `+0.33` `[0.00, +1.00]` | `0 / 0 / 100` (`0.0`) | `0.0` |

---

## Implications for Next Steps

1. **Stage 2 Loop-Fuel `release_v1` + M5 Alignment SFT / Lua WASM RLOO transfers cleanly across architectures:** Applying the exact same 3-stage post-training pipeline to `mantis_turbo_1B_v2` lifted overall `math_lua_v1` pilot score from `0.67% → 8.22% → 15.11% → 15.33%` while cutting evaluation latency by `1.5–1.8×` thanks to the fused Blackwell Gear B kernels and compute-matched `C=9` depth.
2. **State tracking & multi-choice are now unlocked (`31–37%` on `log_ded`/`track`, `4–5/16` on `swap1`, `3–5/16` on `swap3`), while spatial memory & backtracking (`maze_loop_fuel`) is the next algorithmic frontier:** On `mantis_turbo_1B_v2`, zero-shot MazeEval is still `0/20` (`96–99%` compass shortcut). Running the 3-arm Maze Loop-Fuel pilot (`continued` vs `direct` vs `drop`) from `mantis_turbo_1B_v2_stage2_pathA/ckpt_final_ema.pt` with Gear B causal probes directly tests whether Mantis-Turbo's 4-lane peer-comparison circuit implements dead-end elimination and branch backtracking.
3. **Remaining bottlenecks on `math_lua_v1`:**
   - **Lua semantic correctness (`mbpp-lua`):** Both architectures now produce `90–100%` valid runnable Lua with `96–100%` EOS, and RLOO reliably shifts failures from runtime crashes into assertion mismatches (`38 → 31` on Mantis, `37 → 29` on Trapdoor). Scaling verifiable Lua WASM RLOO past 60 steps (with higher rollout diversity or curriculum unit-test problems) is the primary lever to lift `mbpp-lua` `pass@1` beyond `1/100`.
   - **Multi-step arithmetic (`gsm8k`, `sum2`, `sum5`):** Formatting compliance is now `81–85%` on `gsm8k` and `100%` on `sum2`/`sum5`, so the bottleneck is genuine arithmetic accuracy rather than output parsing.

---

## Provenance (Run Directories on `popos`)

- `mantis_turbo_1B_v2_maze_rollout_m5_rloo`: `runs/mantis_turbo/maze_rollout_v1_m5_rloo/eval/60/math_lua_v1/pilot/1798339065162314516`
- `mantis_turbo_1B_v2_maze_rollout_m5_sft`: `runs/mantis_turbo/maze_rollout_v1_m5_sft/eval/412/math_lua_v1/pilot/1798338827465125447`
- `mantis_turbo_1B_v2_maze_rollout_v1`: `runs/mantis_turbo/maze_rollout_v1/eval/1000/math_lua_v1/pilot/1798337791911632412`
- `mantis_turbo_1B_v2_maze_continued`: `runs/mantis_turbo/maze_pilot_continued/eval/1000/math_lua_v1/pilot/1798338507416564574`
- `mantis_turbo_1B_v2_m5_rloo_lua`: `runs/mantis_turbo/mantis_turbo_1B_v2_m5_rloo_lua/eval/60/math_lua_v1/pilot/1798323917445431743`
- `mantis_turbo_1B_v2_m5_align_sft`: `runs/mantis_turbo/mantis_turbo_1B_v2_m5_align_sft/eval/412/math_lua_v1/pilot/1798323660215148559`
- `mantis_turbo_1B_v2_stage2_pathA`: `runs/mantis_turbo/mantis_turbo_1B_v2_stage2_pathA/eval/10000/math_lua_v1/pilot/1798323421307772084`
- `mantis_turbo_1B_v2_base`: `runs/mantis_turbo/mantis_turbo_1B_v2/eval/19837/math_lua_v1/pilot/1798316564608686130`
- `trapdoor24_m5_rloo_lua`: `runs/trapdoor24/trapdoor24_1B_m5_rloo_lua/eval/60/math_lua_v1/pilot/1798266790700415930`
- `trapdoor24_m5_align_sft`: `runs/trapdoor24/trapdoor24_1B_m5_align_sft/eval/412/math_lua_v1/pilot/1798265993217958799`
- `trapdoor24_loop_fuel_release_v1_pathA`: `runs/trapdoor24/trapdoor24_1B_loop_fuel_release_v1_pathA/eval/10000/math_lua_v1/pilot/1798263170502636316`
- `trapdoor24_exp6b_wsd_pathA`: `runs/trapdoor24/trapdoor24_1B_exp6b_wsd_pathA/eval/10000/math_lua_v1/pilot/1798273605560021137`
- `trapdoor24_loop_fuel_pilot5` (`506ca477831e`): `runs/trapdoor24/trapdoor24_1B_loop_fuel_pilot5/eval/2000/math_lua_v1/pilot/1798231938570734551`
- `trapdoor24_sft_v9_ep1_lr1e5` (`abb4f5d93891`): `runs/trapdoor24/trapdoor24_sft_v9_ep1_lr1e5/eval/125/math_lua_v1/pilot/1798231587257879311`
- `trapdoor24_rloo_lua_sft_40st` (`0d402fa845ba`): `runs/trapdoor24/trapdoor24_rloo_lua_sft_40st/eval/40/math_lua_v1/pilot/1798232180033656234`
- `trapdoor24_1B_base` (`f756378b8cd4`): `runs/trapdoor24/trapdoor24_1B/eval/19837/math_lua_v1/pilot/1798210937325560830`
- `gecko50_1B_p2` (`2b2f3ce6c8f7`): `runs/gecko50/gecko50_1B/eval/15259/math_lua_v1/pilot/1798233030120605177`
- `gecko50_ctrl_p1` (`ae2f74cf2b60`): `runs/gecko50/ctrl_nonlooped_1303M/eval/19878/math_lua_v1/pilot/1798233186064956090`
- `shrew16_1B` (`9fea1dda3ff9`): `runs/shrew16/shrew16_1B/eval/15259/math_lua_v1/pilot/1798232379415289113`
- `probeloop50_2a` (`e2f0582cb033`): `runs/probeloop50/stage2a_probeloop50/eval/1526/math_lua_v1/pilot/1798232645838822370`
- `loop30_2a` (`d6f1b8185bce`): `runs/stage2a_loop30/eval/1526/math_lua_v1/pilot/1798232810506305520`
