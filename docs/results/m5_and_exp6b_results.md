# Milestone M5 (Alignment SFT + Lua WASM RLOO) & Experiment 6B (Stage 1.5 WSD Cooldown) Results

> **Date:** 25–26 Dec 2026  
> **Hardware:** `popos` (`NVIDIA GeForce RTX 5070 Ti`, 16 GB VRAM, `--kernels custom`)  
> **Builds on:** [Experiment 6A (`release_v1` Path A)](loop_fuel_release_v1_exp6a_results.md)

---

## 1. Milestone M5 — Plain-Prompt Alignment SFT + Verifiable Lua WASM RLOO

### Data & Audit (`data/loop_fuel/m5_sft_v1/` on `popos`)
Built via [scripts/build_m5_sft_mix.py](../../scripts/build_m5_sft_mix.py) with fail-closed `Exclusions` screening (`training_cleared: true`, `overlaps: 0` across all 19 pinned sources including `quick_mid_2048_v1.json` and `reference_bodies_558.json`):
- **SFT mix (`6,600` rows, SHA-256 `fd759519...`):** `1,600` GSM8K-style natural-language word problems (`Q: ...\nA: Let's think step by step.` → compact trace + `#### <ans>`), `400` direct signed arithmetic (`2..5` terms), `600` MC tracking (`Options: (A)... A:`), `600` MC order deduction, `1,800` rich algorithmic Lua 5.4 functions (24 procedural patterns), `400` 1-line Lua expression completions, and `1,200` `release_v1` retention anchors (`400` syllogism, `300` bool, `300` lua_exec, `200` word_math).
- **Disjoint RLOO pool (`1,200` prompts, SHA-256 `e29fe784...`):** 24 algorithmic Lua 5.4 patterns with unit assertions; **`3,400 / 3,400`** Lua items verified in pinned `data/lua_sft/lua.wasm`.

### Training & Results
1. **M5 Part 1 — Alignment SFT (`trapdoor24_1B_m5_align_sft`, `412` steps / `1` epoch from `Exp 6A`, `peak_lr=3e-5`, frozen MoE load-balance biases, `43.2s`):**
   - **New #1 `math_lua_v1` pilot overall score: `16.22%`** (up from `9.00%` on `Exp 6A` and `7.56%` on `pilot5`).
   - **`gsm8k`:** format validity jumped `0% → 85%` (`EOS 14% → 89%`), `pass 0/100 → 1/100`.
   - **Diagnostics tripled (`10/96 → 31/96`):** `lua_expression` **`12/16` (`75%`)**, `sum2` **`8/16` (`50%`)**, `swap1` **`5/16` (`31.3%`)**, `swap3` **`4/16` (`25%`, first ever)**, `lua_literal` `2/16`.
   - **`mbpp-lua`:** held `1/100` `pass@1` (`92%` valid, `99%` EOS) while cutting runtime crashes from `63 → 37` (assertion misses `36 → 54`).
   - *Honest caveat on BBH MC:* `logical_deduction` (`33/100`) and `tracking_shuffled` (`37/100`) reached `100%` valid formatting, but predictions skewed heavily toward `(B)` (`75%`) and `(A)` (`91%`) with `rank_hit = 31%` and `34%` — indicating format unlock near the 33% chance floor rather than solved multi-choice transfer.
2. **M5 Part 2 — Plain-Completion Lua WASM RLOO (`trapdoor24_1B_m5_rloo_lua`, `60` steps × `64` rollouts/step = `3,840` rollouts, `kl_coeff=0.02`, `peak_lr=1e-5`, `temperature=0.9`, `syntax_reward=0.1` + partial assertion credit + 50k-instruction step guard, `3.7 min`):**
   - Probe verified `logp_parity_max_diff = 0.0307` (`0` nonfinite), `75.0%` mixed-pass groups, `79.7%` mixed-reward groups.
   - `60/60` updates applied (`0` skipped, `load_balance_unchanged: true`): sampled pass rate rose **`67.0% → 74.8%`** (`+7.8 pp`), mean reward rose **`0.705 → 0.779`**.
   - On `math_lua_v1` pilot: `boolean_expressions` `70 → 71/100`, `swap3` `4 → 5/16` (`32/96` diagnostics), `mbpp-lua` held `1/100`, overall `15.33%`. Because the 24 synthetic Lua patterns were already `95.3%` greedy after M5-SFT, RLOO sharpened in-distribution sampling without adding unseen algorithmic coverage on the remaining 99 MBPP problems.

---

## 2. Experiment 6B — Stage 1.5 `200M`-Token WSD Cooldown + Stage 2 Path A

### Setup
- Packed `data/loop_fuel/release_v1` into `~/Projects/hula_shards/shards_8k/loop_fuel_2048/` (`1,200,000` train docs / `99.67M` tokens / `48,645` blocks, `0` dropped; Path A format with 4-role sidecars) via [scripts/pack_loop_fuel_shards.py](../../scripts/pack_loop_fuel_shards.py).
- Resumed deterministically from `runs/trapdoor24/trapdoor24_1B/ckpt_stable.pt` (`step=16,786`, `800.06M` tokens) via [scripts/run_exp6b_wsd.py](../../scripts/run_exp6b_wsd.py) for the `200M`-token (`800M → 1.0B`) WSD cooldown (`42.9 min`, `67–81k tok/s`, final EMA val `1.9817`, `35%` `loop_fuel_2048` + `19%` `prose` + `14%` `code` + `8%` `lua_oss` + `8%` `lua_exec_pairs` + `6%` `lua_exec` + `5%` `synth` + `3%` `science` + `2%` `prontoqa`).
- Followed with the exact same `10,000`-step Stage 2 Path A run (`trapdoor24_1B_exp6b_wsd_pathA`, `57.4 min`, SHA-256 `b50f2c78...`).

### Head-to-Head Comparison: Experiment 6A vs Experiment 6B

| Benchmark / Family | Mode | `Exp 6A (clean base → Stage 2)` | `Exp 6B (35% LF WSD → Stage 2)` | Delta (`6B − 6A`) |
|---|---|---:|---:|---:|
| **`lua_exec val_id`** (240 items) | Zero-CoT (`Rb=12/16`) | `62.1%` | **`64.6%`** *(new record!)* | **`+2.5 pp`** |
| **`lua_exec test_ood` D4** (240 items) | Zero-CoT (`Rb=16`) | `13.8%` | **`16.3%`** | **`+2.5 pp`** |
| **`word_math_steps`** (incl. decimals) | Path A compact trace | `98.7%` row / `97.0%` pair | **`99.3%` row / `98.0%` pair** | **`+0.6 / +1.0 pp`** |
| **`order_constraints`** | Zero-CoT (`Rb=12`) | `65.3%` row / `51.0%` pair | **`84.7%` row / `77.0%` pair** | **`+19.4 / +26.0 pp`** |
| **`state_automata`** | Zero-CoT (`Rb=12`) | `74.0%` | **`83.0%`** | **`+9.0 pp`** |
| **`code_trace_to_output`** | Zero-CoT (`Rb=12`) | `44.0%` | **`54.5%`** | **`+10.5 pp`** |
| **`entity_tracking_swaps`** | Zero-CoT (`Rb=12`) | `62.0%` row / `50.0%` pair | **`65.0%`** row / `50.0%` pair | `+3.0 pp` |
| **`lua_plan_to_code`** (200 specs) | Zero-CoT `lua.wasm` | **`100.0%`** | **`100.0%`** | `0.0 pp` |
| **`syllogism_multi_template`** | Zero-CoT (`Rb=12`) | `96.5%` / `94.0%` pair | **`97.0%`** / `94.5%` pair | `+0.5 pp` |
| **`bool_expr_tree`** | Zero-CoT (`Rb=12`) | **`81.7%`** / **`65.0%`** pair | `78.3%` / `63.0%` pair | `-3.4 / -2.0 pp` |
| **`PrOntoQA dev`** (200 pairs) | Zero-CoT (`Rb=12`) | **`100.0%`** | `97.5%` | `-2.5 pp` |
| **`PrOntoQA test_in_range`** (unseen syntax) | Zero-CoT (`Rb=20`) | **`85.5%`** | `44.5%` | **`-41.0 pp`** |
| **`PrOntoQA test_depth`** (4–5h OOD) | Zero-CoT (`Rb=12`) | **`21.5%`** | `9.5%` | `-12.0 pp` |
| **`math_lua_v1` pilot overall** | Plain prompt | **`9.00%`** | `7.89%` | `-1.11 pp` |
| — `sum2` / `sum5` / `lua_literal` | Plain prompt | `4/16` / `0/16` / `3/16` | **`5/16` / `1/16`** *(1st!)* / `3/16` | `+2` |
| — `mbpp-lua` `pass@1` (`valid` / `EOS`) | Plain prompt | **`1/100`** (`100%` / `100%`) | `0/100` (`100%` / `100%`) | `-1` |

### Key Scientific Verdict
Mixing **`35%` (`70M` tokens)** of zero-CoT synthetic Loop-Fuel into the Stage 1.5 WSD cooldown dramatically improved **in-distribution symbolic & Lua VM mastery** (`order_constraints +26 pp paired`, `code_trace +10.5 pp`, `state_automata +9 pp`, `lua_exec` new record **`64.6%`** ID / **`16.3%`** D4, `word_math 99.3%`, first `sum5` pass), **but over-specialized syntax representations to synthetic templates**, causing a sharp drop in **unseen-template generalization** (`PrOntoQA test_in_range 85.5% → 44.5%`).

**Recommended recipe going forward (including for `mantis-turbo`):**
- Keep Stage 1 pretraining + WSD cooldown primarily on natural `prose` + `code` + `lua_oss` (cap synthetic Loop-Fuel in cooldown at `<= 10–15%` if included at all).
- Apply **Stage 2 Path A iCoT** (`Exp 6A` recipe) + **lightweight M5 Alignment SFT** on top of the clean pretrained checkpoint — preserving `100%` `PrOntoQA dev` & `85.5%` unseen-syntax `test_in_range` while reaching **`16.22%`** on `math_lua_v1` (`31–32/96` diagnostics, `85%` GSM8K format validity, `12/16` `lua_expression`).

### Provenance on `popos`
- `M5-Align-SFT`: `runs/trapdoor24/trapdoor24_1B_m5_align_sft/ckpt_final_ema.pt` (`a4659649...`) · eval `eval/412/math_lua_v1/pilot/1798265993217958799`
- `M5-RLOO-Lua`: `runs/trapdoor24/trapdoor24_1B_m5_rloo_lua/ckpt_final.pt` (`d3369363...`) · eval `eval/60/math_lua_v1/pilot/1798266790700415930`
- `Exp 6B WSD`: `runs/trapdoor24/trapdoor24_1B_exp6b_wsd_cooldown/ckpt_final_ema.pt`
- `Exp 6B Stage 2`: `runs/trapdoor24/trapdoor24_1B_exp6b_wsd_pathA/ckpt_final_ema.pt` (`b50f2c78...`) · eval `eval/10000/math_lua_v1/pilot/1798273605560021137`
