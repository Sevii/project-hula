# Project Hula Model Comparison on `math_lua_v1` (Pilot)

Cross-model evaluation of Project Hula’s flagship architectures and post-trained **Trapdoor-24M** checkpoints on the frozen **`math_lua_v1` pilot split** (`596` items: `100` GSM8K, `300` BBH across 3 tasks, `100` MBPP-Lua, `96` diagnostics), using **plain prompts** (per [math_lua_pilot.md](math_lua_pilot.md)), greedy CUDA `bf16` decoding on `popos` (`NVIDIA GeForce RTX 5070 Ti`), and the pinned **Lua 5.4 WASM + LuaUnit 3.4** backend (`--lua wasm`).

The `confirm` split (`1,966` items) and `data/eval/instructions_v1/test` (`240` items) remain **sealed**.

---

## Executive Summary

1. **`trapdoor24_1B_loop_fuel_release_v1_pathA` (10,000-step 10-family `release_v1` Path-A iCoT) is now the #1 model in Project Hula**, scoring **`9.00%`** equal-domain overall (`+1.44 pp` over `trapdoor24_1B_loop_fuel_pilot5`'s `7.56%`), hitting **`73/100` (`73.0%`)** strict on BBH `boolean_expressions`, **`145/300` (`48.3%`)** total BBH `rank_hit`, Project Hula's **first `mbpp-lua` `pass@1` (`1/100`, `100%` valid runnable Lua, `100%` EOS)**, first BBH `tracking_shuffled` passes (**`4/100`**), first `swap1` diagnostic passes (**`3/16`**), and **`10/96`** diagnostics! See [docs/loop_fuel_release_v1_exp6a_results.md](loop_fuel_release_v1_exp6a_results.md).
2. **`trapdoor24_1B_loop_fuel_pilot5` (2,000-step 5-family Loop-Fuel iCoT) is #2**, scoring **`7.56%`** equal-domain overall (`7.58%` on the 468-item reviewed audit) vs `6.22%` for `trapdoor24_sft_v9_ep1_lr1e5`, `5.22%` for `trapdoor24_rloo_lua_sft_40st`, `0.11%` for `trapdoor24_1B_base` and `gecko50_1B_p2`, and `0.00%` for all other base architectures (`gecko50_ctrl_p1`, `shrew16_1B`, `probeloop50_2a`, `loop30_2a`).
2. **Real zero-shot transfer onto unseen BIG-Bench Hard:** `trapdoor24_1B_loop_fuel_pilot5` hits **`65/100` (`65.0%`)** strict greedy accuracy and **`69/100` (`69.0%`)** `rank_hit` on BBH `boolean_expressions` (`+15 pp` above chance; statistically significant **`+9.0 pp`**, `95% CI [+3.0, +16.0]`, over `trapdoor24_sft_v9_ep1_lr1e5` with `10` wins / `1` loss). Total BBH `rank_hit` reaches **`143/300` (`47.7%`)**, beating the fixed `True/B/B` constant baseline (`116/300 = 38.7%`) by **`+9.0 pp`**.
3. **First strict GSM8K and diagnostic passes in Project Hula:** `trapdoor24_1B_loop_fuel_pilot5` is the first model to pass a strict `gsm8k` problem (`1/100` strict, `2/100` `last_number_hit`, `36%` valid formatted numbers) and score **`5/96`** on the easier diagnostics (`sum2`: `1/16`, `75%` valid; `lua_literal`: `2/16`, `100%` valid; `lua_expression`: `2/16`, `100%` valid).
4. **RLOO dominates Lua code syntax & stopping:** `trapdoor24_rloo_lua_sft_40st` leads all 9 models in runnable `mbpp-lua` validity (**`54%`** valid, **`64%`** EOS vs `18–33%` elsewhere) and scored `1/16` on `lua_expression`, although strict `mbpp-lua` `pass@1` remains `0/100` across all 9 models.
5. **Base-model-only ranking (`trapdoor24` wins even before post-training):** Among raw base checkpoints, `trapdoor24_1B_base` (`24.8M`) beats every other architecture on both BBH `rank_hit` (**`128/300` = `42.7%`** vs `107–120/300`) and `mbpp-lua` valid runnable Lua (**`33%`** vs `0–26%`).

---

## Full 9-Model Scorecard (`math_lua_v1 --split pilot --lua wasm`)

| Model | Arch | Step | Overall (`Rev-468`) | Math (`gsm8k`) | Logic (`BBH`) | `bool_expr` strict (`rank`) | `log_ded` (`rank`) | `track` (`rank`) | `BBH` Rank (`/300`) | `mbpp-lua` pass (`valid` / `EOS`) | Diag (`/96`) | Time / VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`trapdoor24_m5_align_sft`** *(from Exp 6A)* | `trapdoor24` | `412` | **`16.22%`** | **`1/100`** (`85%`v) | **`46.67%`** | `70%` (`67%`) | **`33%`** (`31%`) | **`37%`** (`34%`) | `132` (`44.0%`) | **`1/100`** (`92%` / `99%`) | `31/96` | `154s` / `188 MiB` |
| `trapdoor24_m5_rloo_lua` *(from M5-SFT)* | `trapdoor24` | `60` | `15.33%` | `0/100` | `45.00%` | `71%` | `30%` | `34%` | — | **`1/100`** | **`32/96`** | `160s` / `188 MiB` |
| **`trapdoor24_loop_fuel_release_v1_pathA`** | `trapdoor24` | `10000` | `9.00%` | `0/100` (`0%`v) | `26.00%` | **`73%` (`69%`)** | `1%` (`42%`) | `4%` (`34%`) | **`145`** (`48.3%`) | **`1/100` (`100%` / `100%`)** | `10/96` | `353s` / `188 MiB` |
| `trapdoor24_exp6b_wsd_pathA` | `trapdoor24` | `10000` | `7.89%` | `0/100` (`0%`v) | `23.67%` | `69%` (`66%`) | `2%` (**`43%`**) | `0%` (`32%`) | `141` (`47.0%`) | `0/100` (`100%` / `100%`) | `9/96` | `357s` / `188 MiB` |
| `trapdoor24_loop_fuel_pilot5` | `trapdoor24` | `2000` | `7.56%` (`7.58%`) | **`1/100`** (`36%`v) | `21.67%` | `65%` (`69%`) | `0%` (`38%`) | `0%` (`36%`) | `143` (`47.7%`) | `0/100` (`18%` / `9%`) | `5/96` | `237s` / `188 MiB` |
| `trapdoor24_sft_v9_ep1_lr1e5` | `trapdoor24` | `125` | `6.22%` (`6.22%`) | `0/100` (`0%`v) | `18.67%` | `56%` (`59%`) | `0%` (`36%`) | `0%` (`31%`) | `126` (`42.0%`) | `0/100` (`22%` / `12%`) | `0/96` | `332s` / `188 MiB` |
| `trapdoor24_rloo_lua_sft_40st` | `trapdoor24` | `40` | `5.22%` (`5.22%`) | `0/100` (`0%`v) | `15.67%` | `47%` (`57%`) | `0%` (`36%`) | `0%` (`33%`) | `126` (`42.0%`) | `0/100` (**`54%`** / **`64%`**) | `1/96` | `186s` / `188 MiB` |
| `trapdoor24_1B_base` | `trapdoor24` | `19837` | `0.11%` (`0.11%`) | `0/100` (`0%`v) | `0.33%` | `1%` (`57%`) | `0%` (`37%`) | `0%` (`34%`) | `128` (`42.7%`) | `0/100` (`33%` / `0%`) | `0/96` | `553s` / `188 MiB` |
| `gecko50_1B_p2` (`--passes 2`) | `gecko50` | `15259` | `0.11%` (`0.11%`) | `0/100` (`0%`v) | `0.33%` | `0%` (`43%`) | **`1%`** (`36%`) | `0%` (`32%`) | `111` (`37.0%`) | `0/100` (`9%` / `0%`) | `0/96` | `147s` / `257 MiB` |
| `gecko50_ctrl_p1` (`--passes 1`) | `gecko50` | `19878` | `0.00%` (`0.00%`) | `0/100` (`0%`v) | `0.00%` | `0%` (`49%`) | `0%` (`32%`) | `0%` (`26%`) | `107` (`35.7%`) | `0/100` (`14%` / `0%`) | `0/96` | `87s` / `250 MiB` |
| `shrew16_1B` | `shrew16` | `15259` | `0.00%` (`0.00%`) | `0/100` (`0%`v) | `0.00%` | `0%` (`42%`) | `0%` (`36%`) | `0%` (`34%`) | `112` (`37.3%`) | `0/100` (`26%` / `0%`) | `0/96` | `247s` / `117 MiB` |
| `probeloop50_2a` | `probeloop50` | `1526` | `0.00%` (`0.00%`) | `0/100` (`0%`v) | `0.00%` | `0%` (`44%`) | `0%` (**`42%`**) | `0%` (`34%`) | `120` (`40.0%`) | `0/100` (`0%` / `0%`) | `0/96` | `163s` / `262 MiB` |
| `loop30_2a` | `loop30` | `1526` | `0.00%` (`0.00%`) | `0/100` (`0%`v) | `0.00%` | `0%` (`50%`) | `0%` (`34%`) | `0%` (`33%`) | `117` (`39.0%`) | `0/100` (`2%` / `0%`) | `0/96` | `165s` / `158 MiB` |

*Notes: `Rev-468` is the separate 468-item reviewed score from `scripts/review_math_lua_pilot.py`. Fixed constant baseline (`True, B, B`) on BBH pilot is `116/300` (`38.7%`). `gsm8k` `last_number_hit` was `2%` for `trapdoor24_loop_fuel_pilot5` and `0%` for all other models.*

---

## Diagnostic Breakdown (`96` Items: `16` per Task)

| Model | `sum2` (`valid`) | `sum5` (`valid`) | `swap1` (`valid`) | `swap3` (`valid`) | `lua_literal` (`valid`) | `lua_expression` (`valid`) | Total (`/96`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`trapdoor24_loop_fuel_pilot5`** | **`1/16`** (`75%`) | `0/16` (`62%`) | `0/16` (`0%`) | `0/16` (`0%`) | **`2/16`** (`100%`) | **`2/16`** (`100%`) | **`5/96`** |
| `trapdoor24_rloo_lua_sft_40st` | `0/16` (`0%`) | `0/16` (`0%`) | `0/16` (`0%`) | `0/16` (`0%`) | `0/16` (`56%`) | `1/16` (`88%`) | `1/96` |
| All other 7 models | `0/16` (`0–6%`) | `0/16` (`0%`) | `0/16` (`0%`) | `0/16` (`0%`) | `0/16` (`0–19%`) | `0/16` (`25–100%`) | `0/96` |

---

## Paired Bootstrap Comparisons (`shared.evaluation.math_lua compare`, 2,000 draws)

All comparisons below use today’s matched `code_hash` runs on `popos` (`trapdoor24_1B_base` ran earlier before `models/trapdoor24/icot.py` was edited for Loop-Fuel, so `compare` rejects it on `code_hash`, though inference code was unchanged).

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

1. **Loop-Fuel iCoT works — and transfers zero-shot:** Even a 22-minute, 2,000-step pilot (`10k` synthetic rows) produced statistically significant gains over every other checkpoint and architecture on unseen BBH Boolean logic, GSM8K, `sum2`, `lua_literal`, and `lua_expression`.
2. **Exact remaining bottlenecks revealed by the scorecard:**
   - **Lua synthesis (`mbpp-lua`):** `rloo_lua_sft_40st` proved Trapdoor-24M can emit `54%` valid Lua with `64%` EOS (`43` assertion failures vs only `15` syntax errors), whereas `loop_fuel_pilot5` had `72` syntax errors (`18%` valid). Combining **`lua_plan_to_code`** Loop-Fuel scale-up with **Lua WASM RLOO** is the clearest path to unlocking non-zero `mbpp-lua` `pass@1`.
   - **Multi-choice & state tracking (`logical_deduction`, `tracking_shuffled`, `swap1`, `swap3`):** All 9 models still score `0%` on `tracking_shuffled` and `swap1`/`swap3`. Scaling up `pointer_chasing` (especially permutation/swap tracking) and `syllogism` diversity (past the 960-pair pilot floor) directly targets this gap.
   - **Arithmetic (`sum2`, `sum5`, `gsm8k`):** `loop_fuel_pilot5` already unlocked `62–75%` numeric format compliance (`36%` on `gsm8k`); scaling `word_math_steps` + multi-term arithmetic in `hula_loop_fuel_v1` should convert that formatting headroom into strict accuracy.

---

## Provenance (Run Directories on `popos`)

- `trapdoor24_loop_fuel_pilot5` (`506ca477831e`): `runs/trapdoor24/trapdoor24_1B_loop_fuel_pilot5/eval/2000/math_lua_v1/pilot/1798231938570734551`
- `trapdoor24_sft_v9_ep1_lr1e5` (`abb4f5d93891`): `runs/trapdoor24/trapdoor24_sft_v9_ep1_lr1e5/eval/125/math_lua_v1/pilot/1798231587257879311`
- `trapdoor24_rloo_lua_sft_40st` (`0d402fa845ba`): `runs/trapdoor24/trapdoor24_rloo_lua_sft_40st/eval/40/math_lua_v1/pilot/1798232180033656234`
- `trapdoor24_1B_base` (`f756378b8cd4`): `runs/trapdoor24/trapdoor24_1B/eval/19837/math_lua_v1/pilot/1798210937325560830`
- `gecko50_1B_p2` (`2b2f3ce6c8f7`): `runs/gecko50/gecko50_1B/eval/15259/math_lua_v1/pilot/1798233030120605177`
- `gecko50_ctrl_p1` (`ae2f74cf2b60`): `runs/gecko50/ctrl_nonlooped_1303M/eval/19878/math_lua_v1/pilot/1798233186064956090`
- `shrew16_1B` (`9fea1dda3ff9`): `runs/shrew16/shrew16_1B/eval/15259/math_lua_v1/pilot/1798232379415289113`
- `probeloop50_2a` (`e2f0582cb033`): `runs/probeloop50/stage2a_probeloop50/eval/1526/math_lua_v1/pilot/1798232645838822370`
- `loop30_2a` (`d6f1b8185bce`): `runs/stage2a_loop30/eval/1526/math_lua_v1/pilot/1798232810506305520`
