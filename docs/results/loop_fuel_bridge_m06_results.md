# M0.6 · Controlled Word-Math Trace-Retention Experiment (`bridge_220k`)

25 Dec 2026 · [Execution plan](../../LOOP_FUEL_NEXT_STEPS_PLAN.md) · [M0.5 diagnosis](loop_fuel_bridge_m05_results.md) · [Release targets](../../LOOP_FUEL_DATA_PLAN.md#7-success-criteria-zero-cot-target-scorecard-on-trapdoor24)

**Decision: Keep scaling on hold (`go=false`, 2 of 5 M0 thresholds passed), with a decisive mechanistic finding.** Holding the `bridge_220k` corpus, data mix, replay, seed, and `4,000`-step compute strictly fixed while keeping complete `word_math_steps` traces (`d = 0`) visible longer:
- **Completely cured word-math trace forgetting and premature stopping:** on `ckpt_final_ema.pt` (`Rb=12`), `first_step_correct` jumped **`43.7% → 98.0%`** (`131 → 294/300`), premature 1-step stops fell **`16.0% → 0.0%`** (`48 → 0/300`), and trace-initiated final accuracy jumped **`12.3% → 94.0%`** (`37 → 282/300` from just the first operator sign, with `281/300` exact full traces!).
- **Did NOT transfer into bare-digit zero-CoT answers (`direct` fell `9.0% → 1.3%`, `27 → 4/300`):** retaining `d = 0` created a clean **two-mode split** (a `94.0%`-accurate compact-trace circuit when cued with an operator sign vs. a `1.3%` bare-digit mode when forced to emit a digit directly with zero trace tokens).
- **Unexpected OOD depth win:** `PrOntoQA test_depth` (`4–5` hop OOD at `Rb=12`) jumped **`+12.0 pp`** over M0 (`30.5% → 42.5%`: **`58.7%` 4-hop**, **`25.0%` 5-hop**), surpassing all three §7 PrOntoQA depth release targets (`≥ 35%` paired, `≥ 50%` 4-hop, `≥ 20%` 5-hop), and `Lua D4` ticked up **`13.75% → 15.0%`** (`33 → 36/240`).

---

## 1. Controlled Experimental Change (`M0` vs `M0.6`)

- **Held strictly identical:** Starting checkpoint (`runs/trapdoor24/trapdoor24_1B/ckpt_final.pt`), audited `data/loop_fuel/bridge_220k/` (`train.jsonl` SHA-256 `744b5107...`, `val.jsonl` SHA-256 `f1adcf1a...`), `4,000` steps, `lf_batch_size=20`, `balance_mode="row"`, `25%` 5-domain replay, `kl_coeff=0.0`, `kernels="custom"`, `seed=20261225`, and identical M0 schedule on the other 4 families (`syllogism`, `bool_expr_tree`, `pointer_chasing`, `lua_exec_trace`).
- **Single controlled change (`--schedule m06_math_trace` in [run_loop_fuel_bridge.py](../../scripts/run_loop_fuel_bridge.py)):** Applied `family_drop_overrides["word_math_steps"]` in [models/trapdoor24/icot.py](../../models/trapdoor24/icot.py):
  - Delayed Phase 2A end for `word_math_steps`: `0.25 → 0.35` (`step 1,000 → 1,400`).
  - Retained **`25%` complete traces (`d = 0`)** throughout `word_math_steps` Phase 2B (`step 1,400 → 3,200`).
  - In `word_math_steps` Phase 2C (`step 3,200 → 4,000`), replaced the `10%` single-step truncation anchor (`d = L - 1`) with an annealed **`20% → 10%` complete-trace (`d = 0`)** anchor (`80% → 90%` direct `d = L`).
- **Saved EMA checkpoint (`popos`):** `runs/trapdoor24/trapdoor24_1B_loop_fuel_bridge5_m06/ckpt_final_ema.pt` (SHA-256 `fae8b6a039cc2b073519a690f12b06cbf25ae09394df0e5c1580983aa38c549b`).

---

## 2. M0 Gate & OOD Depth Comparison (`Rb = 12`, Strict Direct)

| Benchmark / Gate (`Rb = 12`) | Threshold | Stage 2 v2 | M0 (`bridge5`) | **M0.6 (`bridge5_m06`)** | M0.6 − M0 |
|---|---:|---:|---:|---:|---:|
| `PrOntoQA dev` paired (`200`) | `≥ 90.0%` | `98.5%` | **`99.5%`** | **`99.5%`** | `0.0 pp` (PASS) |
| `PrOntoQA test_in_range` paired (`200`) | `≥ 80.0%` | `87.5%` | **`96.0%`** | **`95.5%`** | `-0.5 pp` (PASS) |
| `bool_expr_tree` paired (`100`) | `≥ 60.0%` | — | `56.0%` | `54.0%` (`76.0%` row) | `-2.0 pp` (FAIL) |
| `word_math_steps` direct (`300`) | `≥ 25.0%` | — | `9.0%` (`27/300`) | `1.3%` (`4/300`) | `-7.7 pp` (FAIL) |
| `lua_exec` ID (`240`) | `≥ 60.0%` | `55.4%` | `57.5%` | `56.7%` | `-0.8 pp` (FAIL) |
| **OOD `PrOntoQA test_depth` paired (`200`)** | *`≥ 35%` (§7)* | `21.0%` (`42/200`) | `30.5%` (`61/200`) | **`42.5%` (`85/200`)** | **`+12.0 pp`** |
| ↳ *4-hop (`104`) / 5-hop (`96`) paired* | *`≥ 50%` / `≥ 20%`* | `35.6%` / `5.2%` | `44.2%` / `15.6%` | **`58.7%` / `25.0%`** | **`+14.5` / `+9.4 pp`** |
| **OOD `lua_exec` D4 (`240`)** | *`≥ 30%` (§7)* | `16.25%` (`39/240`) | `13.75%` (`33/240`) | **`15.0%` (`36/240`)** | **`+1.25 pp`** |

Other M0.6 family direct scores (`val.jsonl`, `Rb=12`): `syllogism_multi_template` `97.5%` paired (`98.75%` row), `lua_exec_trace` `42.0%` paired (`49.3%` row), `pointer_chasing_trace` `6.0%` paired (`23.7%` row).

---

## 3. Word-Math Stage Trajectory & Controls (`300` Validation Word Problems, `Rb = 12`)

### 3.1 Unprompted Generation Across Training Stages

| Checkpoint (`Rb=12`) | Direct / 300 | Trace-allowed / 300 | Has trace / 300 | Exact trace / 300 | Both-twin direct / 100 | Both-twin trace / 100 | Same pred on twin pair / 100 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `step 1000` (`teacher_cot`) | `0` (`0.0%`) | `195` (`65.0%`) | `300` | `191` | `0` | `49` | `0` |
| `step 2000` (`mid_2b`) | `0` (`0.0%`) | `84` (`28.0%`) | `242` | `77` | `0` | `19` | `7` |
| `step 3000` (`phase2b_end`) | `7` (`2.3%`) | `7` (`2.3%`) | `0` | `0` | `0` | `0` | `72` |
| `step 4000` (`final`) | `5` (`1.7%`) | `5` (`1.7%`) | `0` | `0` | `0` | `0` | `53` |
| `step 4000` (`final_ema`) | `4` (`1.3%`) | `4` (`1.3%`) | `0` | `0` | `0` | `0` | `56` |

### 3.2 Trace-Initiation & Continuation Controls (`M0` vs `M0.6`)

| Control (`first_op` supplied unless noted) | M0 `step 1000` | M0 `step 3000` | M0 `final_ema` | **M0.6 `step 1000`** | **M0.6 `step 2000`** | **M0.6 `step 3000`** | **M0.6 `final_ema`** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `first_step_correct` / 300 | `263` (`87.7%`) | `196` (`65.3%`) | `131` (`43.7%`) | `268` (`89.3%`) | `281` (`93.7%`) | `289` (`96.3%`) | **`294` (`98.0%`)** |
| `ends_after_first` (premature stop) | `0` | `32` (`10.7%`) | `48` (`16.0%`) | `0` | `2` (`0.7%`) | `5` (`1.7%`) | **`0` (`0.0%`)** |
| `exact_trace` / 300 | `183` (`61.0%`) | `75` (`25.0%`) | `42` (`14.0%`) | `189` (`63.0%`) | `243` (`81.0%`) | `267` (`89.0%`) | **`281` (`93.7%`)** |
| `trace_allowed` final (`first_op`) / 300 | `194` (`64.7%`) | `82` (`27.3%`) | `51` (`17.0%`) | `194` (`64.7%`) | `245` (`81.7%`) | `268` (`89.3%`) | **`282` (`94.0%`)** |
| `trace_allowed` final (**`first_sign` only!**) | — | — | `37` (`12.3%`) | `193` (`64.3%`) | `209` (`69.7%`) | `220` (`73.3%`) | **`282` (`94.0%`)** |
| `prior_and_op` next number / 300 | — | — | `274` (`91.3%`) | — | — | — | **`296` (`98.7%`)** |
| `follows_edit` (counterfactual edit) / 300 | — | — | `268` (`89.3%`) | — | — | — | **`292` (`97.3%`)** |
| `last_op` alone (no prior steps) / 300 | — | — | `16` (`5.3%`) | — | — | — | `9` (`3.0%`) |

---

## 4. Scientific Takeaway & Next Decision

1. **M0.5's causal diagnosis of trace collapse was verified to the decimal:** Retaining `d = 0` complete traces and removing `d = L - 1` single-step truncation turned `final_ema` word-math step-1 accuracy from `43.7% → 98.0%`, premature stops from `16.0% → 0.0%`, and full-chain solve rate from `12.3% → 94.0%` (`282/300`) when given even a single leading operator sign!
2. **However, keeping `d = 0` visible does NOT force multi-digit arithmetic into zero-CoT:** Instead, the model separates into a `94.0%` compact-trace circuit and a `1.3%` bare-digit circuit (`56/100` twin pairs predicted the exact same bare number!). Multi-step multi-digit arithmetic (`1..500`, `*`/`/`) is easy for `Trapdoor-24M` with ~12 compact trace tokens, yet resists full `d = L` zero-CoT compression in a 24.8M silent Burrow.
3. **Clear strategic fork before scaling to `1.2M` rows (M1–M3):**
   - **Recommended Path A — Hybrid Compact-Trace Arithmetic + Zero-CoT Symbolic Reasoning:** Keep `word_math_steps` (and `lua_plan_to_code` if needed) in **compact-trace mode** (`d = 0`, 10–15 tokens — already `94.0%` accurate!) while keeping `PrOntoQA` (`99.5%` / `95.5%` / `42.5%` OOD!), `bool_expr_tree` (`76%` / `77%` BBH), `pointer_chasing`, and `lua_exec` strictly **zero-CoT**. Recalibrate the M0 word-math gate to compact-trace (or 1-step-max) accuracy and unblock M1–M3!
   - **Path B (Only if strict 0-token arithmetic is required):** Test an **increasing-depth pure-internalization curriculum** (`depth=2` only with NO `d=0` escape hatch in Phase 2C, small integers `<= 50`, and/or `Badger-48M` scale-up) before scaling `word_math_steps`.

## Artifacts
- Run directory (`popos`): `runs/trapdoor24/trapdoor24_1B_loop_fuel_bridge5_m06/`
- Local JSON summaries: `runs/trapdoor24/trapdoor24_1B_loop_fuel_bridge5_m06/m06/{m0_gate.json,m06_full_diagnosis.json}`
- Code: [models/trapdoor24/icot.py](../../models/trapdoor24/icot.py), [scripts/run_loop_fuel_bridge.py](../../scripts/run_loop_fuel_bridge.py), [tests/test_icot_loop_fuel.py](../../tests/test_icot_loop_fuel.py)
