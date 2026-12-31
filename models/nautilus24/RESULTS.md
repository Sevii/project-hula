# Nautilus-24M at 1B training positions

30 December 2026 · [Model overview](README.md) · [800M Cooldown STE Postmortem](COOLDOWN_STE_POSTMORTEM.md) · [Post-training jobs](../../queues/nautilus24_1b_posttrain_v1.yaml)

**Strong 24.7M-parameter Lua & dual-stack result; hold a 2B extension until PrOntoQA unseen-wording transfer is diagnosed.** At half the parameter count of the 50M Mantis/Kestrel models (`24,681,352` params, `47.08 MiB` BF16, `12.0 MiB` fixed KV cache), Nautilus-24M decoded faster at 12 cycles (**`170–173 tok/s`**, `217 tok/s` at 8 cycles) than every 50M model at 9 cycles, matched Kestrel-50M on the frozen `math_lua_v1` pilot (**`17.00%`** vs. `17.22%`, with `3/100` MBPP-Lua and `3/100` GSM8K vs. `1` and `2`), and **deepened its causal reliance on the chambered dual-stack at every post-training stage** (`flat_register` Lua-pair drop widened monotonically from `−5.50pp → −9.17pp → −11.83pp → −13.67pp`). Its clear gap was zero-CoT PrOntoQA generalization to unseen wording (`15/200` short and `2–5/200` long pairs despite `96/100` on `dev`), well below 50M Raptor (`194/200` / `81/200`) and Kestrel-50M (`165/200` / `24/200`).

For the current checkpoints, use **Path A EMA for Lua execution** (`225/600` counterfactual pairs, `50.75%` single-program accuracy, `104/200` ID) and **M5 + Lua RLOO for plain-prompt tasks** (`17.00%` `math_lua_v1`, `281/559` direct Loop Fuel answers). All results below start from the fixed soft-cooldown 1B checkpoint (`nautilus24_nextgen1b_1b_noste_v1/ckpt_final_ema.pt`; see [COOLDOWN_STE_POSTMORTEM.md](COOLDOWN_STE_POSTMORTEM.md) for the 800M STE crash and fix).

---

## What changed during post-training

All numbers use Nautilus-24M's native **12-cycle** depth (`C = 12`). A PrOntoQA or Lua pair counts only when the model answers **both** counterfactual versions correctly. The base, Path A, and M5 SFT rows evaluate EMA weights (`ckpt_final_ema.pt`); Lua RLOO evaluates final step-60 weights (`ckpt_final.pt`).

| Evaluation (`C = 12`) | 1B base | Path A | M5 SFT | M5 + Lua RLOO |
| --- | ---: | ---: | ---: | ---: |
| PrOntoQA dev (seen wording) `/100` | — | **96** | 95 | 95 |
| PrOntoQA 1–3 hops (unseen wording) `/200` | 1 | **15** | 13 | 12 |
| PrOntoQA 4–5 hops (unseen wording) `/200` | 0 | 2 | **3** *(5 @ C16)* | **3** |
| **Lua execution pairs `/600`** | 181 | **225** | 185 | 188 |
| **Lua pairs `flat_register` Δ (causal stack drop)** | `−5.50pp` | `−9.17pp` | `−11.83pp` | **`−13.67pp`** |
| Loop Fuel direct answers `/559` | — | 278 | **281** | **281** |
| Loop Fuel compact `word_math_steps` `/59` | — | **59** (`100%`) | 58 (`98.3%`) | 58 (`98.3%`) |
| **Math/Lua pilot (`math_lua_v1`)** | 5.67% | 8.11% | 16.44% | **17.00%** |
| Shared Mantis-50M val loss ↓ | **1.9597** | 2.2403 | 2.5143 | — |

An em dash marks an evaluation omitted from that stage. The [shared validation set](../../scripts/eval_mantis_validation.py) measures retention on the common Mantis-50M validation blocks (`shards_8k_kestrel_v3`) at `(8, 12, 16)` cycles; loss rose as the model specialized on Loop Fuel and M5 prompts.

**Lua execution & causal dual-stack reliance.** Path A gained **+44 net pairs** over the fixed 1B base (`181 → 225/600`, single-program accuracy `43.75% → 50.75%`), improving `numeric_for` (`58 → 69`), `table_pointer` (`20 → 35`), `local_state` (`0 → 8`), `lua_truthiness` (`48 → 55`), and `lua_builtins` (`42 → 46`). M5 SFT traded `-40` paired Lua items (`225 → 185`) for plain-prompt formatting (`numeric_for 69 → 53`, `lua_truthiness 55 → 40`), while holding `table_pointer` steady at `35/100`. Lua RLOO recovered `+3` pairs (`185 → 188`).

Crucially, running the zero-training `stack_mode="flat_register"` kill-switch across all four stages proved that **post-training and RL amplified rather than bypassed the chambered dual-stack**:

| Stage (`C = 12`, `/600` pairs) | Normal | `flat_register` | Causal Δ | Largest family drops (normal → `flat_register`) |
| --- | ---: | ---: | ---: | --- |
| 1B base (`no-STE`) | 181 (`30.17%`) | 148 (`24.67%`) | `−5.50pp` | `lua_truthiness` `48 → 30`, `lua_builtins` `42 → 32` |
| Path A EMA | **225 (`37.50%`)** | 170 (`28.33%`) | `−9.17pp` | `lua_truthiness` `55 → 36`, `lua_builtins` `46 → 29`, `table_pointer` `35 → 23` |
| M5 SFT EMA | 185 (`30.83%`) | 114 (`19.00%`) | `−11.83pp` | `lua_builtins` `43 → 19`, `table_pointer` `35 → 15`, `lua_truthiness` `40 → 25`, `local_state` `5 → 1` |
| M5 + Lua RLOO | 188 (`31.33%`) | 106 (`17.67%`) | **`−13.67pp`** | `lua_builtins` `43 → 19`, `table_pointer` `35 → 14`, `lua_truthiness` `41 → 23`, `numeric_for` `56 → 43` |

**Loop Fuel 10-family retention (`C = 12`).** Direct zero-CoT accuracy held steady (and ticked up slightly) from Path A (`278/559`, `49.7%`) to M5 SFT and Lua RLOO (`281/559`, `50.3%`):

| Loop Fuel family (`n` rows) | Path A | M5 SFT | M5 + Lua RLOO |
| --- | ---: | ---: | ---: |
| `syllogism_multi_template` (`80`) | **96.2%** | **96.2%** | **96.2%** |
| `state_automata` (`40`) | **75.0%** | 70.0% | 70.0% |
| `bool_expr_tree` (`59`) | 71.2% | **74.6%** | **74.6%** |
| `entity_tracking_swaps` (`61`) | 63.9% | **72.1%** | **72.1%** |
| `order_constraints` (`62`) | 58.1% | **59.7%** | **59.7%** |
| `lua_exec_trace` (`59`) | **39.0%** | 33.9% | 33.9% |
| `code_trace_to_output` (`40`) | **35.0%** | 32.5% | **35.0%** |
| `lua_plan_to_code` (`40`) | **20.0%** | 12.5% | 10.0% |
| `pointer_chasing_trace` (`59`) | 15.3% | **22.0%** | **22.0%** |
| `word_math_steps` direct / compact (`59`) | 0.0% / **100.0%** | 0.0% / 98.3% | 0.0% / 98.3% |

**PrOntoQA rules (seen vs. unseen wording).** During Path A, Nautilus-24M cleanly internalized multi-hop deduction on `prontoqa_dev_pairs.jsonl`, jumping from `0/100` (`C=0`) → `68/100` (`C=4`) → **`96/100` (`C=12`, `98.0%` single)** and holding `95/100` through M5 SFT and Lua RLOO. However, unlike the 50M models, it failed to transfer that circuit to the unseen wording/ontology splits: `test_in_range` scored `15/200` (`7.5%`, `52.2%` single — `19.7%` 1-hop, `2.8%` 2-hop, `0.0%` 3-hop) at Path A and `13/200` at M5 SFT, while `test_depth` (4–5 hops) scored `2/200` (`49.5%` single) at Path A and `3/200` at M5 SFT (`5/200` at `C = 16`).

---

## How Nautilus-24M compared at Path A

All models were evaluated on the RTX 5070 Ti with identical PrOntoQA test splits, 600 Lua pair IDs, and shared validation manifest (`shards_8k_kestrel_v3`). Nautilus-24M uses **24.68M parameters** and its native **12 cycles** (`nextgen_1b_v1` pretrain); the 50M models use ~50M parameters and 9 cycles.

| Model | Params | Cycles | Short `/200` | Long `/200` | Lua `/600` | Val loss ↓ | Prefill ms ↓ | Decode tok/s ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Nautilus-24M** | **24.7M** | 12 | 15 | 2 | 225 | 2.2403 | 11.22 | **170** *(217 @ C8)* |
| Kestrel-50M | 50.5M | 9 | 114 | 14 | 245 | 2.2055 | **7.89** | 154 |
| Mantis-Raptor | ~50M | 9 | **194** | **81** | 258 | **2.1589** | 16.97 | 124 |
| Mantis-Prime top-4 | ~50M | 9 | 178 | 29 | 287 | 2.1827 | 12.26 | 136 |
| Mantis-Prime top-2 | ~50M | 9 | 141 | 21 | **293** | 2.2117 | 14.16 | 168 |
| Mantis-Hive | ~50M | 9 | 76 | 13 | 251 | 2.1939 | 14.60 | 160 |

Profiling uses batch size `1`, BF16, a `512`-token prompt prefill, and a `1,024`-token cached prefix for single-token decode (`12.0 MiB` fixed KV cache on Nautilus-24M). At half the parameter count, Nautilus-24M reached `92%` of Kestrel-50M's Path A paired Lua score (`225` vs. `245`) and **outpaced every 50M model in cached decode throughput** (`170 tok/s` at 12 cycles; `173 tok/s` on M5 SFT). See [Kestrel-50M RESULTS.md](../kestrel50/RESULTS.md) and [mantis_hive_raptor_1b_posttrain_benchmarks.md](../../docs/results/mantis_hive_raptor_1b_posttrain_benchmarks.md) for the 50M comparator runs.

---

## What extra cycles bought

The [depth sweep](../../scripts/eval_mantis_depth.py) grades 200-item individual Lua samples (`val_id` and deeper `test_ood`) alongside the 200-pair PrOntoQA splits and latency profiling.

| Checkpoint | Cycles | Short `/200` | Long `/200` | Familiar Lua `/200` | Deeper Lua `/200` | Prefill ms | Decode tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1B base (`no-STE`) | 8 | 1 | 0 | 92 | 28 | 8.24 | 217 |
| 1B base (`no-STE`) | 12 | 1 | 0 | 95 | 28 | 11.27 | 171 |
| 1B base (`no-STE`) | 16 | 1 | 0 | 93 | 30 | 14.18 | 142 |
| Path A EMA | 8 | 15 | 2 | 103 | **31** | 8.23 | 216 |
| Path A EMA | 12 | 15 | 2 | **104** | 30 | 11.22 | 170 |
| Path A EMA | 16 | 15 | 2 | 102 | 30 | 14.01 | 141 |
| M5 SFT EMA | 8 | 12 | 2 | 100 | 30 | 8.23 | 217 |
| M5 SFT EMA | 12 | 13 | 3 | 99 | 30 | 11.18 | 173 |
| M5 SFT EMA | 16 | 13 | **5** | 98 | 29 | 14.04 | 143 |

At Path A, 8 cycles already matched 12–16 cycles on familiar/deeper Lua (`103/31` vs. `104/30`) at **`216 tok/s`** (`+27%` faster decode). On M5 SFT, extra depth nudged long 4–5 hop PrOntoQA pairs up slightly (`2 → 3 → 5 / 200`), while shared validation loss at 1B base remained flat-monotonic (`C8=1.9615 → C12=1.9597 → C16=1.9597`).

---

## Did the gains transfer to new prompts?

The [Math/Lua pilot](../../docs/guides/math_lua.md) weights GSM8K, the mean of three BBH logic tasks, and MBPP-Lua equally (each task has 100 questions; 96 diagnostic items are excluded from the composite).

| Checkpoint (`C = 12`) | Overall | Boolean | Ordering | Tracking | GSM8K | MBPP-Lua |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1B base (`no-STE`) | 5.67% | 46 | 0 | 5 | 0 | 0 |
| Path A EMA | 8.11% | **72** | 0 | 1 | 0 | 0 |
| M5 SFT EMA | 16.44% | **72** | 32 | **32** | 1 | **3** |
| M5 + Lua RLOO | **17.00%** | 71 | **33** | 31 | **3** | **3** |
| *Kestrel-50M M5 + Lua RLOO (ref, 50.5M)* | *17.22%* | *81* | *31* | *34* | *2* | *1* |

- **Strong base & Path A boolean/code transfer:** Nautilus-24M started `3.2×` higher at 1B base than Kestrel-50M (`5.67%` vs. `1.78%`, `46/100` vs. `16/100` on `boolean_expressions`), and Path A raised `boolean_expressions` to `72/100` (`99%` valid format).
- **M5 SFT unlocked formatting and MBPP-Lua:** Valid-format rates jumped from `0–1%` to **`100%`** on ordering and tracking (`94%` on GSM8K, `93%` on MBPP-Lua). As on Kestrel-50M, ordering + tracking accuracy (`32 + 32 = 64/200`) sat near 3-choice chance (`67/200`) and direct choice-probability ranking (`rank_hit = 0.36 + 0.36`). Unlike Kestrel-50M (`0/100` at M5 SFT), Nautilus-24M passed **3/100 MBPP-Lua** tasks (`mbpp_792_count_list`, `mbpp_798__sum`, `mbpp_566_sum_digits`) right out of M5 SFT.
- **Verifiable Lua 5.4 WASM RLOO (`60` steps, `3,840` rollouts):** The pre-RLOO `64×8` probe recorded **`93.75%`** greedy pass, **`96.88%`** pass@8, **`48/64` (`75%`)** mixed-reward groups, and clean BF16 logp parity (`max_diff = 0.0198`, `0` nonfinite). Over 60 RLOO updates (`peak_lr = 5e-6`, `kl_coeff = 0.02`, `load_balance_unchanged = true`, `0.97 GiB` peak VRAM), training pass rate rose from **`71.4%`** (first 10 steps) to **`72.7%`** (last 10). Composite `math_lua_v1` nudged up **`+0.56pp`** (`16.44% → 17.00%`, with GSM8K `1 → 3/100`, MBPP-Lua holding `3/100` on the same three tasks, and Lua pairs `185 → 188/600`) while deepening `flat_register` stack dependence (`−11.83pp → −13.67pp`).

---

## Maze RL from Path A

Both [maze policies](../../maze_loop_fuel/rl/README.md) branched independently from Path A EMA at `C = 12` (`30` RLOO groups, `batch_size = 2`, `microbatch = 1`) and were evaluated on the same 56 games (`36` fresh + `20` tiny) before and after training.

| Policy (`C = 12`) | Updates | Fresh `/36` before → after | Tiny `/20` before → after | Wall hits (eval) |
| --- | ---: | ---: | ---: | ---: |
| Direct compass moves | 28 | `0 → 0` | `0 → 0` | `165 → 168` |
| Guided Lua | 26 | **`16 → 16`** | **`14 → 14`** | **`0 → 0`** |

- **Guided Lua:** Even **before** RL, Nautilus-24M Path A EMA selected `visible = true`, `fresh = true`, `order = "NEWS"` — solving **`30/56` games (`16/36` fresh, `14/20` tiny)** with `0` wall hits (compared to Kestrel-50M's `4/56` baseline before RL). Across 30 RLOO groups (`113` training goals, `26` updates), greedy evaluation remained locked on `visible = true, fresh = true, order = "NEWS"` (`30/56`), not flipping the tie-break order to `WENS` (`38/56`).
- **Direct & unrestricted Lua:** Direct navigation started with `191 S / 31 N` (`0/56`, all loops) and collapsed to `221 S` (`0/56`) despite hitting `8` goals during stochastic training rollouts. The separate unrestricted Lua rollout probe (`4` groups, `48` episodes) hit `48/48` syntax errors (matching Kestrel-50M).

---

## Future research — diagnosing PrOntoQA unseen-wording transfer

Nautilus-24M proved two key hypotheses at 24.7M parameters: (1) smooth `op_tau = 0.25` dual-stack pushdown loops scale cleanly through 1B pretrain, Path A iCoT, M5 SFT, and RLOO with growing causal stack reliance (`−13.67pp`), and (2) 24.7M parameters suffice to match 50M Kestrel on `math_lua_v1` (`17.00%` vs. `17.22%`) and beat all 50M models in cached decode speed (`170 tok/s`).

The one glaring gap is **PrOntoQA unseen-wording transfer** (`96/100` `dev` vs. `15/200` `test_in_range`). Before considering a 2B extension or a 50M Nautilus scale-up, isolate the cause with two cheap controlled ablations on the existing 1B base checkpoint:
1. **Enable `--paraphrase-train` in Path A** (5-template syntactic paraphrasing on train only) to test whether `test_in_range` failure is purely template overfitting vs. a capacity ceiling at 24.7M parameters (`d_model = 512`, `E = 32, d_expert = 240`).
2. **Compare a 50M Nautilus scale-up (`Nautilus-50M`)** directly against Kestrel-50M and Raptor on matched `shards_8k_kestrel_v3` vs. `nextgen_1b_v1` pretraining to separate parameter budget from pretraining mix.

---

## Run and checkpoint guide

- **Pretraining (`nextgen_1b_v1`, `1,000,013,824` tokens, `19,837` updates):** Initial `0 → 800M` trained in `nautilus24_nextgen1b_1b_v1` (`ckpt_stable.pt` at step `16,786`); clean soft-cooldown `800M → 1B` (`3,051` updates, `77.4 min`, `0` dead experts, `max grad_norm = 1.14`, trainer EMA `val_loss_c12 = 1.8739`) ran in `nautilus24_nextgen1b_1b_noste_v1` (`popos` batch `20261230_164528_nautilus24_1b_noste_cooldown_v1`, Jobs `276–279`).
- **Post-training & RL batch (`20261230_183010_nautilus24_1b_posttrain_v1`, `popos` Jobs `280–307`):** All **28 / 28 jobs** exited `0` in **`133.6 min`** active GPU time. Path A ran `10,000` updates (`128,523,520` padded positions, `99.5 min`, `C ∈ {8, 12, 16, 20}`, `0/501` dead-expert steps, `5.03 GiB` peak VRAM) starting from the fixed 1B EMA checkpoint. M5 SFT ran `1` epoch (`413` updates, `1.2 min`, `C ∈ {12, 16}`) from Path A EMA. Lua RLOO ran `60` updates (`4.3 min`, `C = 12`) from M5 SFT EMA. Maze RL ran `30` groups each (`1.5 min` direct, `1.7 min` guided) from Path A EMA.

Paths below are relative to `popos:~/Projects/hula/runs/nautilus24/`. Hashes are the first 12 hexadecimal digits of each evaluated checkpoint's SHA-256.

| Stage | Evaluated checkpoint | SHA-256 prefix | Key artifacts |
| --- | --- | --- | --- |
| 1B base (`no-STE`) | `nautilus24_nextgen1b_1b_noste_v1/ckpt_final_ema.pt` | `b7b05cc44f9c` | `evals/{eval_final_ema,lua_pairs_c12,lua_pairs_c12_flat}.json`, `evals/base_math_lua_c12/` |
| Path A | `nautilus24_1b_stage2_pathA_v1/ckpt_final_ema.pt` | `3c40cad5d8a8` | `benchmarks_v1/{depth,lua_pairs,lua_pairs_flat,validation,retention}.json`, `benchmarks_v1/pathA_math_lua_c12/` |
| M5 SFT | `nautilus24_1b_m5_align_sft_v1/ckpt_final_ema.pt` | `63b5592f9cc0` | `benchmarks_v1/{depth,lua_pairs,lua_pairs_flat,validation,retention}.json`, `benchmarks_v1/sft_math_lua_c12/` |
| Lua RLOO | `nautilus24_1b_m5_rloo_lua_v1/ckpt_final.pt` | `128f44516a4e` | `run_summary.json`, `benchmarks_v1/{lua_pairs,lua_pairs_flat,retention}.json`, `benchmarks_v1/rloo_math_lua_c12/` |
| Maze direct | `nautilus24_1b_maze_rl_v1/direct/ckpt_final.pt` | `4a8f1af8aeff` | `baseline/report.json`, `direct/eval/report.json` |
| Maze guided | `nautilus24_1b_maze_rl_v1/guided/ckpt_final.pt` | `26647cb6ba82` | `baseline_guided/report.json`, `guided/eval/report.json` |
