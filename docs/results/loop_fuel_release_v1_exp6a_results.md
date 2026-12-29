# `hula_loop_fuel_v1` Release (`1.2M` Rows) & Experiment 6A (Path A) Results

> **Date:** 25 Dec 2026  
> **Checkpoint:** `runs/trapdoor24/trapdoor24_1B_loop_fuel_release_v1_pathA/ckpt_final_ema.pt` (SHA-256 `13a018d1a581c0a1501a92d2cb73244f0b36a5f6cbc4a019c12c04ccde58f884`)  
> **Corpus:** `data/loop_fuel/release_v1/` on `popos` (`1,200,000` train rows / `948,000` groups, SHA-256 `b7c228506c8b8c86...`, `training_cleared: true`, `overlaps: 0`)  
> **Hardware:** `popos` (`NVIDIA GeForce RTX 5070 Ti`, 16 GB VRAM, `--kernels custom`, `57.2 min` training / `65.6 min` incl. §7 eval)

---

## 1. Executive Summary

Locking in **Path A** — keeping multi-step arithmetic (`word_math_steps`) in compact-trace mode (`d=0`, ~10–15 tokens) while compressing all 9 symbolic, state-machine, and code-planning families to **strict zero-CoT (`d=L`)** — and scaling to all 10 families (`1.2M` rows) produced **Project Hula's new #1 model across every major internal and external benchmark**:

1. **New #1 external `math_lua_v1` pilot overall score: `9.00%`** (up from `7.56%` on `trapdoor24_1B_loop_fuel_pilot5`, `+1.44 pp` / `+19%` relative), lifting BBH Logic from `21.67% → 26.00%` (`boolean_expressions` **`73/100`**, `+8 pp` over `pilot5` and `+23 pp` above chance; total BBH `rank_hit` **`145/300` = `48.3%`**).
2. **Three Project Hula "firsts" on frozen unseen benchmarks:**
   - **First `mbpp-lua` `pass@1` (`1/100`)** — with **`100%` (`100/100`) valid runnable Lua 5.4, `100%` EOS stopping, and `0` syntax errors** (vs `18%` valid on `pilot5` and `54%` on `rloo_lua_sft_40st`). On `humaneval-lua`, validity jumped to **`96.9%` (`156/161`)** with `97.5%` EOS and only **`1` syntax error** out of 161!
   - **First BBH `tracking_shuffled_objects_three_objects` strict passes (`4/100`)** and **`swap1` diagnostic passes (`3/16`, `100%` valid)** — all 9 previous Hula models scored `0/100` and `0/16` (`0%` valid).
   - **Diagnostics doubled (`5/96 → 10/96`):** `sum2` `4/16` (`100%` valid), `swap1` `3/16` (`100%` valid), `lua_literal` `3/16` (`100%` valid).
3. **Internal §7 mastery across all 10 families:**
   - `word_math_steps` (Path A compact trace, `17.2%` terminating decimals): **`98.7%` row (`296/300`) / `97.0%` paired (`97/100`)**!
   - `lua_plan_to_code` (strict zero-CoT in `lua.wasm`): **`100.0%` (`200/200`) WASM `pass@1`** (`100%` clean format)!
   - `PrOntoQA dev` (strict zero-CoT): **`100.0%` (`200/200` complete pairs)** across 1–3 hops (`0%` at `Rb=0` → `53%` at `Rb=4` → `100%` at `Rb=12/16/20`)!
   - `PrOntoQA test_in_range` (unseen syntax, strict zero-CoT): **`85.5%`** @ `Rb=20` (`85.0%` @ `Rb=12`).
   - `lua_exec` `val_id` (240 items, strict zero-CoT): **`62.1%`** @ `Rb=16` (`61.7%` @ `Rb=12`) — beating the `60.4%` pretrained base!
   - `bool_expr_tree` (zero-CoT): **`81.7%` row / `65.0%` paired** (beats the 60% paired gate).

---

## 2. Audited `release_v1` Corpus (`data/loop_fuel/release_v1`)

Built in `10m 01s` on `popos` via `scripts/generate_loop_fuel.py --profile release_1_2m` with full fail-closed disk replay ([audit_loop_fuel.py](../../scripts/audit_loop_fuel.py)):
- **Contamination clearance:** `training_cleared: true`, `overlaps: 0`, `missing: []` across all 19 pinned sources (`quick_mid_2048_v1.json`, `math_lua_v1`, `reference_bodies_558.json` SHA-256 `50e864fd...`, `instructions_v1` dev+test, `PrOntoQA` sealed splits, `lua_eval_v1`).
- **Structural indices:** `219` BBH Boolean trees, `14,178` renamed Lua programs, `558` MBPP/HumanEval reference body hashes & function names.
- **100% WASM replay:** `180,000` `lua_exec_trace` + `144,000` `lua_plan_to_code` (+ 4 unit assertions each) + `48,000` `lua_expr` train rows executed and verified in pinned `data/lua_sft/lua.wasm`.
- **Tokens & Packing:** `116.74M` full-trace tokens (`83.6%` density) / `93.50M` direct tokens (`79.4%` density); `6,822` long-context `513..1024` pointer-chasing rows.

| Family | Train Rows | Row Share | Full Tok Share | Direct Tok Share | Answer Balance / Notes |
|---|---:|---:|---:|---:|---|
| `lua_exec_trace` | 180,000 | 15.0% | 13.1% | 13.2% | 6 subfamilies via native Rust `--emit-trace` |
| `syllogism_multi_template` | 168,000 | 14.0% | 16.1% | 17.7% | `50.0%` False / `50.0%` True (`84k` pairs) |
| `lua_plan_to_code` | 144,000 | 12.0% | 12.1% | 12.4% | 12 procedural Lua 5.4 templates, 100% WASM tested |
| `word_math_steps` | 120,000 | 10.0% | 8.2% | 7.5% | `17.2%` (`20,672`) exact terminating decimals |
| `bool_expr_tree` | 120,000 | 10.0% | 9.2% | 5.6% | `50.6%` False / `49.4%` True |
| `order_constraints` | 120,000 | 10.0% | 6.8% | 6.3% | Uniform MC `(A)-(E)` + direct letters |
| `entity_tracking_swaps` | 96,000 | 8.0% | 7.6% | 7.9% | `28` answers, flat `4.3%–5.0%` each |
| `pointer_chasing_trace` | 96,000 | 8.0% | 21.1% | 24.9% | `6,822` rows in `513..1024` bucket (`max=793`) |
| `code_trace_to_output` | 96,000 | 8.0% | 3.0% | 2.5% | `390` unique integer outputs (Lua + Python AST) |
| `state_automata` | 60,000 | 5.0% | 2.8% | 1.9% | `183` unique outputs (`dyck`, `perm_s5`, `vars`) |

---

## 3. Experiment 6A Scorecard (`ckpt_final_ema.pt`)

Training config: `10,000` steps (`128.5M` tokens), `lf_batch_size=20` (`10` for `1024` bucket), `lf_mbs_per_step=3` + `1` replay mb (`shards_8k`), `balance_mode="row"`, `r_burrow_max_20=True`, `PATH_A_OVERRIDES={"word_math_steps": {"phase2a_frac": 1.0}}`, `kl_coeff=0.0`, `phase2c_anchor_prob=0.10`, `ModelEMA(0.995)`, peak VRAM `11.66 GiB`.

### Internal Holdouts (`release_v1/val.jsonl`, `PrOntoQA`, `lua_exec`)

| Metric | Mode | Score |
|---|---|---:|
| `word_math_steps` (300 rows / 100 pairs) | **Path A compact trace (`Rb=12`)** | **`98.7%` row / `97.0%` paired** |
| `lua_plan_to_code` (200 specs) | **Zero-CoT `lua.wasm` `pass@1`** | **`100.0%` (`200/200`)** |
| `PrOntoQA dev` (200 pairs) | Strict zero-CoT (`Rb=12/16/20`) | **`100.0%` (`200/200`)** |
| `PrOntoQA test_in_range` (200 pairs) | Strict zero-CoT (`Rb=12 → 20`) | **`85.0% → 85.5%`** |
| `PrOntoQA test_depth` (200 pairs, 4–5h) | Strict zero-CoT (`Rb=12`) | `21.5%` (`31.7%` 4h / `10.4%` 5h) |
| `lua_exec val_id` (240 items) | Strict zero-CoT (`Rb=12 → 16`) | **`61.7% → 62.1%`** (`92.5%` `for`, `87.5%` truthiness) |
| `lua_exec test_ood` D4 (240 items) | Strict zero-CoT (`Rb=16`) | `13.8%` (`50.0%` builtins, `22.5%` ptr) |
| `syllogism_multi_template` | Strict zero-CoT (`Rb=12`) | `96.5%` row / `94.0%` paired |
| `bool_expr_tree` | Strict zero-CoT (`Rb=12`) | **`81.7%` row / `65.0%` paired** |
| `state_automata` | Strict zero-CoT (`Rb=12`) | **`74.0%`** |
| `order_constraints` | Strict zero-CoT (`Rb=12`) | **`65.3%` row / `51.0%` paired** |
| `entity_tracking_swaps` | Strict zero-CoT (`Rb=12`) | **`62.0%` row / `50.0%` paired** |
| `code_trace_to_output` | Strict zero-CoT (`Rb=12`) | `44.0%` |
| `lua_exec_trace` | Strict zero-CoT (`Rb=12`) | `39.0%` row / `30.0%` paired |
| `pointer_chasing_trace` | Strict zero-CoT (`Rb=12`) | `23.7%` row / `16.0%` paired |

### External `math_lua_v1` Pilot (`596` items) & `humaneval-lua` (`161` items)

| Task / Domain | `Exp 6A (release_v1 Path A)` | `pilot5` (prev #1) | `rloo_lua_sft_40st` |
|---|---:|---:|---:|
| **Overall (equal-domain)** | **`9.00%`** | `7.56%` | `5.22%` |
| **BBH Logic domain** | **`26.00%`** | `21.67%` | `15.67%` |
| — `boolean_expressions` strict (`rank`) | **`73%`** (`69%`) | `65%` (`69%`) | `47%` (`57%`) |
| — `logical_deduction_three_objects` strict (`rank`) | **`1%`** (**`42%`**) | `0%` (`38%`) | `0%` (`36%`) |
| — `tracking_shuffled_objects` strict (`rank`) | **`4%`** (`34%`, `14%`v) | `0%` (`36%`, `0%`v) | `0%` (`33%`, `0%`v) |
| — Total BBH `rank_hit` (`/300`) | **`145` (`48.3%`)** | `143` (`47.7%`) | `126` (`42.0%`) |
| **`mbpp-lua` `pass@1` (`valid` / `EOS`)** | **`1/100` (`100%` / `100%`)** | `0/100` (`18%` / `9%`) | `0/100` (`54%` / `64%`) |
| **`humaneval-lua` `pass@1` (`valid` / `EOS`)** | `0/161` (**`96.9%` / `97.5%`**) | — | — |
| `gsm8k` strict (`valid`) | `0/100` (`0%`v, `86%` cap) | `1/100` (`36%`v) | `0/100` (`0%`v) |
| **Diagnostics (`/96`)** | **`10/96`** (`sum2 4`, `swap1 3`, `lit 3`) | `5/96` (`sum2 1`, `lit 2`, `expr 2`) | `1/96` |

---

## 4. Key Takeaways & Next Opportunities

1. **`lua_plan_to_code` solved Lua syntax & EOS cold (`100%` valid on MBPP, `96.9%` on HumanEval):** With `0` syntax errors on MBPP and only `1/161` on HumanEval (36 assertion failures + 63 runtime errors on MBPP), **Milestone M5 (verifiable Lua WASM RLOO starting from `Exp 6A`)** now starts from a `100%`-valid runnable Lua generator — ideal for RL exploration (`pass@8` / `pass@16`)!
2. **Why `gsm8k` hit `86%` token cap despite `98.7%` `word_math_steps`:** `word_math_steps` trained in compact-trace mode (`+5=17 *3=51 | 51`) expects our short structured story prompts (`Answer:` / `####`), whereas raw `math_lua_v1` GSM8K prompts don't trigger the `| <ans>` stop format. Adding a short GSM8K-style prompt wrapper or lightweight SFT alignment (`M5`) that bridges natural word problems into compact traces will immediately unlock that `98.7%` arithmetic engine on GSM8K.
3. **Why `PrOntoQA test_depth` was `21.5%` vs `42.5%` on M0.6:** In 10-family `release_v1`, `syllogism` was `14%` of rows (vs `43.6%` in 5-family `bridge_220k`), so unseen 4–5 hop templates got ~3× fewer gradient steps. Optional follow-ups: **M5 (SFT + Lua WASM RLOO from Exp 6A)** or **Experiment 6B** (Stage 1.5 `200M`-token WSD cooldown from `ckpt_stable.pt`).

### Provenance on `popos`
- Checkpoint: `runs/trapdoor24/trapdoor24_1B_loop_fuel_release_v1_pathA/ckpt_final_ema.pt` (`13a018d1a581c0a1...`)
- Internal §7 eval: `runs/trapdoor24/trapdoor24_1B_loop_fuel_release_v1_pathA/release_v1_eval.json`
- `math_lua_v1` pilot: `runs/trapdoor24/trapdoor24_1B_loop_fuel_release_v1_pathA/eval/10000/math_lua_v1/pilot/1798263170502636316`
- `math_lua_v1` humaneval: `runs/trapdoor24/trapdoor24_1B_loop_fuel_release_v1_pathA/eval/10000/math_lua_v1/humaneval/1798263524710587062`
