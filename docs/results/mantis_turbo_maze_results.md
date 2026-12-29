# Mantis-Turbo 1B (`25.65M`) — Maze Loop-Fuel & Full-Episode Rollout Results

**Historical evaluation scope.** The route and hard-fork training pools used here overlap the later Arcade v1 maze roster. Keep these checkpoints out of held-out Arcade maze comparisons. The [v3 audit](../reviews/maze_rollouts_v3.md) documents the affected layouts and replacement data. The original Tiny, paired and fresh evaluations below used separate holdouts.

Controlled evaluation of **Mantis-Turbo** (`25,652,976` params, 4-lane mHC + alternating Gear A Micro-MoE / Gear B signed peer-comparison loops, custom Blackwell CUDA kernels) from zero-shot pretraining through the 3-arm **Maze Loop-Fuel** counterfactual twin pilot (`continued` vs `direct` vs `drop`) and leakage-free full-episode DFS rollout continuation (**`maze_rollout_v1`**).

All evaluations ran in greedy CUDA `bf16` on `popos` (`RTX 5070 Ti`) with verified asymmetric KV caching (`Policy.parity()` passed on every checkpoint). Frozen held-out evaluation sets — **Tiny MazeEval** (`20` boards across `2×2`/`3×3`/`4×4` × 4 rotations, `16` recovery probes), **12 Demo A/B pairs**, **500 `maze_loop_fuel` paired layouts** (`300` `val`, `150` OOD `long`, `50` `control`), and **36 fresh `4×4–6×6` episodes** — had **`0` layout overlaps** (checked up to all 8 dihedral symmetries) with any training set.

---

## Executive Summary

1. **Zero-shot base & Stage 2 Path A exhibit pure compass shortcuts (`0%` maze solving):** Before maze supervision, `mantis_turbo_1B_v2` (base) and `mantis_turbo_1B_v2_stage2_pathA` (plus its 1,000-step `continued` control) score **`0/300`** on counterfactual twins, **`0/36`** on fresh episodes, and **`0/20`** on unmasked Tiny MazeEval (`84.5–85.0%` wall rate, `96.0–99.1%` matched by a fixed compass order).
2. **1,000 steps of counterfactual twins (`direct`, 11.0 min) jump held-out twins from `0.0% → 96.3%` (`289/300`) and OOD `6–8` step delays to `69.3%` (`104/150`):** Every memory/backtracking family hits `0/150` when truncated to the local suffix, proving genuine multi-step history recall, and both `direct` and `drop` hit **`12/12` (`100%`)** on the held-out Demo A/B pairs while preserving `lua_exec` ID accuracy (`61.5–62.5%` vs `61.0%` control).
3. **1,000 steps of full-episode DFS + wall-recovery rollouts (`maze_rollout_v1`, 13.1 min) unlock unassisted multi-step maze solving with `0.0%` wall hits:**
   - **Fresh 36 unseen `4×4–6×6` episodes:** **`34/36` (`94.4%`, 95% CI `[81.9, 98.5]`)**, **`0.0%` wall rate**, beating the `one_move` heuristic (`20/36 = 55.6%`) and exceeding the `dfs` oracle's path efficiency (`0.662` vs `0.614`) via straight-line visible-goal shortcuts.
   - **Frozen Tiny MazeEval (`20` boards):** **`18/20` (`90.0%`, `0.0%` wall rate, `0.813` efficiency)** on both `four` and `legal` (`4/4` zero-shot on `2×2` with zero `2×2` boards in rollout training, `8/8` on `3×3`, `6/8` on `4×4`), **`16/16` (`8/8` pairs, `100%`)** on recovery probes, **`12/12` (`100%`)** on Demo A/B pairs, compass shortcut cut from **`99.1% → 43.9%`**, and `lua_exec` ID accuracy preserved at **`63.0%`**.
   - **Counterfactual twins:** Improved further to **`295/300` (`98.3%`)** on `val` (`100%` memory, `100%` chain, `95%` nested, `100%` forced, `84%` visible) and **`69.3–70.0%`** on OOD `long`.
4. **Pure latent loop computation & mechanistic Gear B contrast:** Across all maze-trained checkpoints, memory/backtracking accuracy is **`0.0%` at `C=0`** (no loops) and climbs cleanly across `C=3 → C=6..15`. Causal ablations reveal a sharp circuit split: **`direct` / `maze_rollout_v1`** rely primarily on the **4 mHC lanes** (`collapse_lanes` drops `val` by `-114` to `-139` and OOD `long` by `-60` to `-74`) plus peer attention (`uniform_peers` `-34` to `-53`), whereas progressive trace **`drop`** wires backtracking almost entirely through **Gear B's signed peer difference** (`skip_gear_b` collapses `chain` from **`47/80 → 2/80`**; `flip_diff` cuts OOD `long` in half **`86/150 → 42/150`**).

---

## 1. End-to-End Progression Scorecard (`C=9`, Custom CUDA Kernels)

| Stage / Checkpoint | Train Time | `val` Twins (`/300`) | OOD `long` (`/150`) | Fresh 36 Episodes (wall) | Tiny MazeEval `four` (wall) | Tiny `legal` (`/20`) | Recovery (`both`) | Demo 12 (`both4`) | Compass Shortcut | `lua_exec` ID / OOD (`200`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mantis_turbo_1B_v2` (base) | — | — | — | — | `0/20` (`84.5%`) | `5/20` | `7/16` (`0/8`) | `0/12` (`5/24`) | `96.0%` (`ESNW`) | `69.0%` / `17.5%`* |
| `stage2_pathA` (pre-maze) | — | `0/300` (`0.0%`) | `0/150` (`0.0%`) | `0/36` (`76.1%`) | — | — | — | — | — | `71.25%` / `17.1%`* |
| `maze_pilot_continued` (ctrl) | `9.6m` | `0/300` (`0.0%`) | `0/150` (`0.0%`) | `0/36` (`76.1%`) | `0/20` (`85.0%`) | `4/20` | `8/16` (`0/8`) | `0/12` (`6/24`) | `99.1%` (`NESW`) | `61.0%` / `18.5%` |
| `maze_pilot_drop` (iCoT drop) | `11.0m` | `221/300` (`73.7%`) | `86/150` (`57.3%`) | `0/36` (`53.5%`) | `1/20` (`56.0%`) | `9/20` | `7/16` (`2/8`) | **`12/12`** | `51.6%` (`SWNE`) | `62.5%` / `15.5%` |
| `maze_pilot_direct` (twins) | `11.0m` | `289/300` (`96.3%`) | **`104/150` (`69.3%`)** | `1/36` (`47.3%`) | `3/20` (`50.0%`) | `7/20` | `9/16` (`1/8`) | **`12/12`** | `55.7%` (`SWEN`) | `61.5%` / `16.0%` |
| **`maze_rollout_v1`** *(from `direct`)* | `13.1m` | `295/300` (`98.3%`) | **`104/150` (`69.3%`)** | **`34/36` (`0.0%`)** | `18/20` (`0.0%`) | `18/20` | **`16/16` (`8/8`)** | **`12/12`** | `43.9%` | **`63.0%`** / `13.5%` |
| **`maze_rollout_v2`** *(hard-fork 500st)* | `7.0m` | **`299/300` (`99.7%`)** | `92/150` (`61.3%`) | `32/36` (`0.0%`, `0.692` eff) | **`20/20` (`0.0%`)** | **`20/20`** | **`16/16` (`8/8`)** | **`12/12`** | **`43.2%`** | `60.5%` / `15.5%` |
| **`rollout_v1_m5_rloo`** *(M5-SFT+RLOO)* | `3.5m` | — | — | — | `16/20` (`0.7%`) | `16/20` | **`16/16` (`8/8`)** | **`12/12`** | `46.3%` | `59.0%` / `14.0%` |
| *`one_move` heuristic* | — | — | — | `20/36` (`0.0%`) | — | — | — | — | — | — |
| *`dfs` oracle* | — | — | — | `36/36` (`0.0%`) | `20/20` (`0.0%`) | `20/20` | `16/16` (`8/8`) | `12/12` | — | — |

*\*Base and `stage2_pathA` `lua_exec` numbers are from the full 400-item `val_id` / 240-item `test_ood` evals; `continued`/`drop`/`direct`/`maze_rollout_v1` use the matched 200-item balanced-family retention check (`scripts/eval_maze_retention.py`).*

---

## 2. Counterfactual Twin Breakdown & Cycle-Depth Scaling (`both %`, Full History)

All memory and backtracking tasks score **`0/150` / `0/80` / `0/20`** under the local-`suffix` truncation control, confirming non-local memory rather than local view heuristics.

| Checkpoint / Task | `C=0` | `C=3` | `C=6` | `C=9` | `C=12` | `C=15` | `suffix` (`C=9`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`maze_rollout_v1` — `val/memory` (`150`)** | `0.0%` | `26.7%` | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | `0.0%` |
| **`maze_rollout_v1` — `val/chain` (`80`)** | `5.0%` | `78.8%` | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | `0.0%` |
| **`maze_rollout_v1` — `val/nested` (`20`)** | `10.0%` | `85.0%` | **`95.0%`** | **`95.0%`** | **`95.0%`** | **`95.0%`** | `0.0%` |
| **`maze_rollout_v1` — `val/forced` (`25`)** | `100.0%` | `100.0%` | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | — |
| **`maze_rollout_v1` — `val/visible` (`25`)** | `0.0%` | `44.0%` | **`84.0%`** | **`84.0%`** | **`84.0%`** | **`84.0%`** | — |
| **`maze_rollout_v1` — OOD `long` (`150`)** | `0.0%` | `7.3%` | `69.3%` | `69.3%` | `69.3%` | **`70.0%`** | `0.0%` |
| **`maze_rollout_v1` — `control` (`50`)** | `14.0%` | `32.0%` | `74.0%` | `74.0%` | `76.0%` | **`78.0%`** | `36.0%` |
| `maze_pilot_direct` — `val/memory` (`150`) | `0.0%` | `30.0%` | `100.0%` | `100.0%` | `100.0%` | `100.0%` | `0.0%` |
| `maze_pilot_direct` — OOD `long` (`150`) | `0.0%` | `4.0%` | `68.7%` | `69.3%` | `70.0%` | `69.3%` | `0.0%` |
| `maze_pilot_drop` — `val/memory` (`150`) | `0.0%` | `0.7%` | `98.0%` | `96.7%` | `96.7%` | `96.7%` | `0.0%` |
| `maze_pilot_drop` — OOD `long` (`150`) | `0.0%` | `0.0%` | `53.3%` | `57.3%` | `58.0%` | `58.7%` | `0.0%` |

- **Why `direct` outperformed `drop` in the 1,000-step pilot:** On `traces_r9`, `drop` achieved **`96/100` `answer_given_trace`** (`20/20` memory, `20/20` forced, `20/20` visible, `19/20` chain, `17/20` nested), showing it mastered explicit trace-to-answer reasoning but received only `250` fully-dropped tail updates vs `1,000` direct-answer updates for `direct`.

---

## 3. Gear B & 4-Lane Causal Intervention Probe (`C=9`, `both` & Δ vs Baseline)

| Intervention (`C=9`) | `direct` `val` (`/300`) | `direct` `long` (`/150`) | `drop` `val` (`/300`) | `drop` `chain` (`/80`) | `drop` `long` (`/150`) | `rollout_v1` `val` (`/300`) | `rollout_v1` `long` (`/150`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`baseline` (normal)** | `289` (`+0`) | `104` (`+0`) | `221` (`+0`) | `47` (`+0`) | `86` (`+0`) | `295` (`+0`) | `104` (`+0`) |
| **`skip_gear_b` / `zero_diff`** | `280` (`-9`) | `102` (`-2`) | **`148` (`-73`)** | **`2` (`-45`)** | `71` (`-15`) | `293` (`-2`) | `113` (`+9`) |
| **`flip_diff` (`-diff`)** | `274` (`-15`) | **`82` (`-22`)** | **`95` (`-126`)** | **`3` (`-44`)** | **`42` (`-44`)** | `289` (`-6`) | **`91` (`-13`)** |
| **`uniform_peers`** | **`236` (`-53`)** | `85` (`-19`) | **`33` (`-188`)** | **`1` (`-46`)** | **`45` (`-41`)** | **`261` (`-34`)** | **`65` (`-39`)** |
| **`collapse_lanes`** | **`150` (`-139`)** | **`30` (`-74`)** | **`32` (`-189`)** | **`6` (`-41`)** | **`10` (`-76`)** | **`181` (`-114`)** | **`44` (`-60`)** |
| **`freeze_burrow1_routing`** | `273` (`-16`) | **`82` (`-22`)** | `199` (`-22`) | `36` (`-11`) | `87` (`+1`) | `286` (`-9`) | `108` (`+4`) |

**Key mechanistic takeaways:**
- **4-lane spatial working memory is causal across all arms:** Collapsing the 4 mHC lanes crashes `val/memory` by **`-97` to `-135`** pairs and OOD `long` by **`-60` to `-76`** pairs while leaving local `forced` moves intact (`25/25` on both `direct` and `rollout_v1`).
- **Progressive trace-dropping (`drop`) recruits Gear B's signed peer difference for backtracking:** Removing Gear B (`skip_gear_b`) leaves `direct` `chain` untouched (`80 → 80`) and slightly increases `rollout_v1` `long` (`104 → 113`), whereas on `drop` it destroys backtracking (`chain`: **`47/80 → 2/80`**) and negating `diff` cuts OOD `long` in half (`86 → 42`). Replacing learned peer attention with uniform weights (`uniform_peers`) hurts all three checkpoints severely (`-34` to `-188` on `val`, `-19` to `-41` on `long`).

---

## 4. Episode-Level Cycle Sweep, Failure Diagnosis & Cross-Domain Transfer (`maze_rollout_v1`)

### A. Cycle Sweep (`C = 6, 9, 12, 15`) & Episode-Level Causal Ablations (`pueue_id 32`)
- **Cycle sweep:** `maze_rollout_v1` scores identically at **`18/20` Tiny MazeEval (`0.0%` wall)**, **`16/16` (`8/8`) recovery**, and **`34/36` fresh (`0.0%` wall)** across `C = 6, 9, 12, 15`, while fresh-episode path efficiency improves monotonically **`0.659` (`C=6`) → `0.663` (`C=9`) → `0.672` (`C=12/15`)**.
- **Episode-level causal probe (`C=9`):** Unlike single-step `val` twins, **every** Gear B and 4-lane ablation degrades full multi-step `4×4–6×6` episode solving on `fresh` (`36` mazes):
  - `baseline`: **`34/36`** (`0.0%` wall) | Tiny `18/20` (`0.0%` wall)
  - `skip_gear_b`: **`30/36` (`-4`)** (`0.0%` wall) | Tiny `19/20` (`0.0%` wall)
  - `flip_diff`: **`27/36` (`-7`)** (`0.6%` wall) | Tiny `17/20` (`1.7%` wall)
  - `uniform_peers`: **`24/36` (`-10`)** (`1.5%` wall) | Tiny `17/20` (`1.2%` wall)
  - `collapse_lanes`: **`15/36` (`-19`)** (`6.0%` wall, below `one_move`'s `20/36`) | Tiny `15/20` (`1.6%` wall)
- **Failure diagnosis (all 4 remaining failures across 56 unseen mazes had `0` wall hits):**
  1. **3rd-visit exhausted-fork backtracking (3/4 failures):** Tiny `4×4` `seed=142, rot=1` (`t=6` at `(3,2)`), fresh `4×4` `seed=41735, rot=2` (`t=10` at `(3,1)` after an 8-step nested backtrack), and fresh `5×5` `seed=41733, rot=0` (`t=19` at `(2,1)`) — after clearing all child branches, re-entering an already-cleared branch instead of backtracking to the first-entry parent.
  2. **Early backtrack skipping an unvisited side-branch (2/4 failures):** Tiny `4×4` `seed=142, rot=3` (`t=10` at `(1,2)`) and fresh `seed=41733` (`t=13` at `(1,4)`).

### B. Zero-Shot Transfer & New Project Hula #1 `math_lua_v1` Record (`pueue_id 33, 35–39`, WASM, `C=9`)
Confirmed against the matched `maze_pilot_continued` control (same extra `release_v1` continuation, no maze rows):
- **`maze_pilot_continued` (ctrl):** `8.11%` (`0/100` `gsm8k`, `24.33%` BBH, `0/100` `tracking_shuffled`, `73/100` `bool_expr`, `11/96` diag)
- **`maze_rollout_v1` (pre-M5):** **`9.44%`** (`+1.33 pp` strictly from maze training: `tracking_shuffled` `0 → 13/100`, `swap3` `4/16` `100%`v, `97%`v / `99%` EOS Lua)
- **`rollout_v1_m5_sft` (1-ep M5-SFT):** **`15.89%`** (`1/100` `gsm8k` `88%`v, `77/100` `bool_expr`, `34/100` `log_ded`, `26/100` `track`, `1/100` `mbpp-lua`, `22/96` diag, `83s`)
- **`rollout_v1_m5_rloo` (60-step Lua WASM RLOO):** **`16.67%` — #1 all-time model in Project Hula**, setting all-time records on `gsm8k` (**`3/100`**, `89%`v), `bool_expr` (**`78/100`**), and `log_ded` (**`34/100`**) alongside `1/100` `mbpp-lua` (`93%`v / `98%` EOS) in `90s` (`189 MiB` VRAM), while retaining **`16/20` (`80%`)** Tiny MazeEval, **`16/16` (`8/8`)** recovery, and **`12/12`** Demo A/B pairs.

### C. Targeted Hard-Fork Continuation (`maze_rollout_v2`, `pueue_id 34, 40–43`, `7.0m`)
Oversampling 3rd-visit exhausted-fork backtracks (`40%`) and 3-way remaining-branch turns (`30%`) across `12,000` strictly unseen rows (`data/loop_fuel/maze_rollouts_v2_hard`, `0` overlaps) perfected:
- **Frozen Tiny MazeEval:** **`20/20` (`100.0%`)** at every cycle depth `C = 6, 9, 12, 15` (`4/4` `2×2`, `8/8` `3×3`, `8/8` `4×4`, `8/8` pairs, `0.0%` wall rate, `16/16` recovery, `12/12` Demo A/B pairs).
- **Counterfactual twins (`val`):** **`299/300` (`99.7%`)** (`150/150` memory, `80/80` chain, `20/20` nested, `25/25` forced, `24/25` visible).
- **Tradeoff & causal check (`C=9`):** Fresh efficiency rose to **`0.692` (`0.702` at `C=12`)** with `0.0%` wall hits (`32/36` solved; 2 `5×5`/`6×6` hit budget), while OOD `long` dipped slightly (`104 → 92/150`). Causal ablations on `maze_rollout_v2` show strong dependence on both Gear B and 4 lanes: `flip_diff` drops Tiny `20 → 15/20` and fresh `32 → 23/36`; `uniform_peers` drops Tiny `20 → 13/20` and fresh `32 → 23/36`; `collapse_lanes` crashes both to `10/20` and `10/36`.

---

## 5. Data & Leakage Controls

- **Counterfactual twin pilot (`maze_loop_fuel/outputs/pilot`):** `12,000` train rows (`6,000` pairs across `memory`, `chain`, `nested`, `forced`, `visible`), `600` `val`, `300` OOD `long` (`6–8` delay), `100` `control` (`manifest.json` SHA-256 `834e898dc8be...`).
- **Full-episode DFS rollout + wall-recovery corpus (`data/loop_fuel/maze_rollouts_v1`):** Built by [maze_loop_fuel/rollout.py](file:///Users/nicholassledgianowski/Projects/hula/maze_loop_fuel/rollout.py) (`16,000` rows across `834` distinct `3×3–6×6` mazes: `10,183` explore, `3,258` backtrack, `2,021` visible, `320` forced, `218` wall-recovery; `train_rollouts.jsonl` SHA-256 `6513e936eddc...`). Strictly excluded all **`12,039`** reserved dihedral layouts (Tiny MazeEval, 24 demo boards, all `6,500` pilot pairs, and the first `128` `fresh()` boards) with **`overlaps_with_excluded: 0`**.
- **Training recipe (`maze_rollout_v1`):** `1,000` steps (`12.57M` tokens, `13.13 min`, `13,542 MiB` peak VRAM, cosine `lr_scale=0.6`, 250-step EMA) continuing from `maze_pilot_direct/ckpt_final_ema.pt` with 4 logical batches/step (`2` Stage 2 `release_v1` + `1` maze batch alternating 50% DFS rollouts / 50% counterfactual twins + `1` 5-domain `shards_8k` replay).

---

## 6. Provenance (Code, Queues & `popos` Artifacts)

- **Code & tests:** [maze_loop_fuel/train.py](file:///Users/nicholassledgianowski/Projects/hula/maze_loop_fuel/train.py), [maze_loop_fuel/evaluate.py](file:///Users/nicholassledgianowski/Projects/hula/maze_loop_fuel/evaluate.py), [maze_loop_fuel/rollout.py](file:///Users/nicholassledgianowski/Projects/hula/maze_loop_fuel/rollout.py), [scripts/eval_maze_retention.py](file:///Users/nicholassledgianowski/Projects/hula/scripts/eval_maze_retention.py), [scripts/eval_maze_cycle_sweep.py](file:///Users/nicholassledgianowski/Projects/hula/scripts/eval_maze_cycle_sweep.py), [maze_loop_fuel/test_pilot.py](file:///Users/nicholassledgianowski/Projects/hula/maze_loop_fuel/test_pilot.py), [maze_loop_fuel/test_rollout.py](file:///Users/nicholassledgianowski/Projects/hula/maze_loop_fuel/test_rollout.py)
- **Queue manifests:** [queues/mantis_turbo_maze_pilot.yaml](file:///Users/nicholassledgianowski/Projects/hula/queues/mantis_turbo_maze_pilot.yaml) (`pueue_id 20–26`), [queues/mantis_turbo_maze_rollout.yaml](file:///Users/nicholassledgianowski/Projects/hula/queues/mantis_turbo_maze_rollout.yaml) (`pueue_id 27–31`), [queues/mantis_turbo_maze_diag_and_math_lua.yaml](file:///Users/nicholassledgianowski/Projects/hula/queues/mantis_turbo_maze_diag_and_math_lua.yaml) (`pueue_id 32–33`)
- **`popos` artifacts:**
  - Base sweep: `runs/mantis_turbo/mantis_turbo_1B_v2/maze_baseline_sweep.json`
  - 3-arm pilot: `runs/mantis_turbo/maze_pilot_{baseline_score,continued,direct,drop}/` and `runs/mantis_turbo/maze_pilot_retention/summary.json`
  - Full-episode winner: `runs/mantis_turbo/maze_rollout_v1/{ckpt_final_ema.pt,train_summary.json,score_c9/report.json,retention_summary.json,cycle_episode_sweep.json,eval/1000/math_lua_v1/pilot/1798337791911632412/summary.json}`
