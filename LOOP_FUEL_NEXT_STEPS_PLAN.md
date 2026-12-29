# Project Hula — `hula_loop_fuel_v1` Release & Training Execution Plan

> **M1–M5 & Experiment 6B COMPLETE · 26 Dec 2026.** Executed Path A across the full audited `1.2M`-row, 10-family `data/loop_fuel/release_v1/` corpus (`training_cleared: true`, `overlaps: 0`, `558` reference bodies pinned, `372k` Lua WASM verifications): **Exp 6A** (`9.00%` `math_lua_v1`, `100%` valid MBPP-Lua + 1st `pass@1`, `100%` PrOntoQA dev, `85.5%` unseen syntax), **M5 Alignment SFT + Lua WASM RLOO** (`16.22%` `math_lua_v1`, `85%` GSM8K valid, `12/16` `lua_expression`, `32/96` diagnostics, RLOO sampled pass `67.0% → 74.8%`), and **Exp 6B** (`200M`-token WSD cooldown @ `35%` `loop_fuel_2048` → new records on `lua_exec` `64.6%` ID / `16.3%` D4, `word_math` `99.3%`, `order_constraints` `84.7%`, `state_automata` `83.0%`, `code_trace` `54.5%`, while showing `35%` cooldown over-specializes unseen PrOntoQA syntax `85.5% → 44.5%`). See [Exp 6A results](docs/results/loop_fuel_release_v1_exp6a_results.md) and [M5 & Exp 6B results](docs/results/m5_and_exp6b_results.md).
> **Parent Spec:** [LOOP_FUEL_DATA_PLAN.md](LOOP_FUEL_DATA_PLAN.md)  
> **Related Results:** [docs/reviews/loop_fuel_pilot_review.md](docs/reviews/loop_fuel_pilot_review.md) · [docs/results/trapdoor24_sft_v9_results.md](docs/results/trapdoor24_sft_v9_results.md) · [docs/results/trapdoor24_rloo_results.md](docs/results/trapdoor24_rloo_results.md)  
> **Target Hardware:** `popos` (`RTX 5070 Ti`, 16 GB VRAM, Blackwell `sm_120`, Ryzen 9 9950X 16-core, using verified `--kernels custom`)

---

## 1. Where We Stand & Exact Gaps to Close

### Completed Foundations (Already Verified & Cleared)
- **Data pipeline & fail-closed audit (`Phase 1`):** [scripts/loop_fuel/](scripts/loop_fuel/) (`schema.py`, `reasoning.py`, `lua.py`, `structure.py`, `overlap.py`, `pilot.py`), [scripts/generate_loop_fuel.py](scripts/generate_loop_fuel.py), [scripts/audit_loop_fuel.py](scripts/audit_loop_fuel.py), and [tests/test_loop_fuel.py](tests/test_loop_fuel.py).
- **Cleared 10k 5-family pilot (`data/loop_fuel/pilot_10k_v2/`):** `training_cleared: true`, `0` overlaps across pinned `Quick/Mid`, `math_lua_v1`, `instructions_v1`, sealed `PrOntoQA`, and `lua_eval_v1` (219 BBH Boolean trees + 14,178 renamed Lua programs).
- **Generalized Stage 2 trainer (`Phase 5`):** `LoopFuelBatchSampler`, static buckets `(128, 192, 288, 512)`, `kl_coeff=0.0`, `10%` 1-step Phase-2C anchor, and [tests/test_icot_loop_fuel.py](tests/test_icot_loop_fuel.py) in [models/trapdoor24/icot.py](models/trapdoor24/icot.py).
- **Pilot training validation (`trapdoor24_1B_loop_fuel_pilot5`, `22.5 min`):** `bool_expr_tree` internalized cleanly to **`73.3%` zero-CoT (`45.0%` strict paired)** from just 2,000 rows; `word_math_steps` lifted off `0%` (`26.2%` trace / `9.5%` zero-CoT).
- **Downstream post-training readiness:** Verified `trapdoor24` SFT ([shared/posttrain/sft.py](shared/posttrain/sft.py)) and verifiable WASM RLOO ([shared/posttrain/rloo.py](shared/posttrain/rloo.py)) are live and already unlocked `trapdoor24`'s first strict verified `120-dev` Lua WASM pass (`EV1-LUA-F-D01`).

### Four Concrete Bottlenecks This Plan Resolves
1. **10k diversity ceiling on binary syllogisms:** `pilot_10k_v2` had only `960` train syllogism pairs (`~80` per template across 12 templates), mastering Phase 2A (`99%` trace) but stalling at `5%` zero-CoT paired (vs. Stage 2 v2's `98.5%` on `50,000` pairs).
2. **Python WASM instrumentation throughput:** [scripts/loop_fuel/lua.py](scripts/loop_fuel/lua.py) wraps Rust-generated programs in Python and covers only a subset of builtins/table walks; scaling to `180k` rows requires native `--emit-trace` in [crates/hula-synth/src/lua_exec.rs](crates/hula-synth/src/lua_exec.rs).
3. **Five unbuilt families + missing `558`-body contamination index:** `entity_tracking_swaps`, `order_constraints`, `state_automata`, `lua_plan_to_code`, and `code_trace_to_output` remain to be built, and `lua_plan_to_code` is strictly blocked until all `558` `MBPP-Lua` (`397`) + `HumanEval-Lua` (`161`) reference bodies are indexed in [scripts/loop_fuel/overlap.py](scripts/loop_fuel/overlap.py).
4. **Token-share skew & post-SFT RL ceiling:** `pointer_chasing_trace` consumed `~45%` of pilot tokens despite `20%` row share, and our RLOO experiments showed that verifiable RL needs higher base `pass@8` (`lua_plan_to_code`) plus hard-frontier filtering (`greedy == 0 & pass@16 > 0`) for zero-CoT tasks.

---

## 2. Execution Roadmap

```mermaid
flowchart TD
    M0["M0: 220k 5-Family Bridge Run (Fast Validation)"]
    M1["M1: Rust lua_exec --emit-trace & PrOntoQA 84k Capacity"]
    M2["M2: Build Remaining 5 Families + 558-Body Index Gate"]
    M3["M3: Materialize & Audit 1.2M Release on popos"]
    M4["M4: Phase 6 Controlled Training (Stage 2 + Stage 1.5 WSD)"]
    M5["M5: SFT + Hard-Frontier Verifiable RLOO Reconnection"]

    M05["M0.5: Evaluate the bridge and diagnose word math"]
    M0 --> M05
    M05 -->|Review failed gates| M1
    M1 --> M2
    M2 --> M3
    M3 --> M4
    M4 --> M5
```

---

### Milestone 0 — 220k 5-Family Bridge Run (Fast De-Risking Gate)

**Goal:** Before writing 5 new builders, verify on `popos` (`~40 min` with `--kernels custom`) that scaling the **5 already-built, audited families** breaks the binary syllogism zero-CoT saddle *simultaneously* with `bool_expr_tree`, `word_math_steps`, `pointer_chasing_trace`, and `lua_exec_trace`.

- **Dataset (`data/loop_fuel/bridge_220k/`, train + dedicated `val.jsonl` of `200` groups/family):**
  - `syllogism_multi_template`: `96,000` rows (`48,000` pairs from the existing `50k` train pool, plus 200 validation pairs and 13 spares, leaving 1,787 unused)
  - `bool_expr_tree`: `40,000` rows (`10,000` pairs + `20,000` singles)
  - `word_math_steps`: `40,000` rows (`8,000` pairs + `24,000` singles)
  - `pointer_chasing_trace`: `24,000` rows (`6,000` pairs + `12,000` singles — lower row count so token share stays `~20%` instead of `45%`!)
  - `lua_exec_trace`: `20,000` rows (`4,000` pairs + `12,000` singles via existing `lua.py` batch WASM adapter)
- **Trainer check (`trapdoor24_1B_loop_fuel_bridge5`, `4,000` steps, `--kernels custom`):**
  - Launch from `runs/trapdoor24/trapdoor24_1B/ckpt_final.pt`.
  - Pass explicit `--loop-fuel-val-jsonl data/loop_fuel/bridge_220k/val.jsonl`.
  - Log **per-family row share AND token share** every `200` steps.
- **Go / No-Go Gate:**
  - `PrOntoQA dev` paired `>= 90%` AND `test_in_range` paired `>= 80%` (confirming multi-family iCoT matches Stage 2 v2 once syllogism diversity is restored).
  - `bool_expr_tree` zero-CoT paired `>= 60%`, `word_math_steps` zero-CoT `>= 25%`, `lua_exec` ID `>= 60%` (matching or beating base!).
  - If syllogisms still lag despite `48k` pairs, diagnose per-family drop rate / loss balance *now* before building 5 more families.

#### M0 execution record · 25 Dec 2026

The [generator](scripts/generate_loop_fuel.py) and [standalone audit](scripts/audit_loop_fuel.py) both cleared `data/loop_fuel/bridge_220k/` on `popos` with all pinned inputs present and zero detected overlaps. The training file has 144,000 groups, including 76,000 pairs. The audit checked 1,112,298 training renderings across all drop depths and replayed 20,354 Lua programs in WASM across train, validation and reserve. Training SHA-256 is `744b5107f07cc970790922dd6a486c2b43a3a4e148dd2d23f860187849f94f23`.

| Family | Train rows | Train pairs | Validation groups (pairs) | Full token share | Direct token share |
|---|---:|---:|---:|---:|---:|
| Syllogisms | 96,000 | 48,000 | 200 (200) | 46.3% | 50.5% |
| Boolean trees | 40,000 | 10,000 | 200 (100) | 14.3% | 8.7% |
| Word math | 40,000 | 8,000 | 200 (100) | 13.3% | 12.2% |
| Pointer chasing | 24,000 | 6,000 | 200 (100) | 19.0% | 21.7% |
| Lua execution | 20,000 | 4,000 | 200 (100) | 7.1% | 6.9% |

The bridge uses explicit positive conclusions such as `is red` to keep single-token properties within the 2–6 token rule. It draws 128, 256 and 448 token pointer prompts in a 12:3:1 ratio. Equal draws consumed 27.1% of full tokens and 31.2% of direct tokens. Lua selection allows up to 48 deterministic seeds and rejects renamed duplicates across all splits. Validation has 1,600 rows. The 83 spare groups (131 rows) remain outside training and validation.

The [M0 launcher](scripts/run_loop_fuel_bridge.py) rechecks the corpus before training. It passes the dedicated validation file to [iCoT](models/trapdoor24/icot.py) and uses row-proportional sampling, three 20-row batches plus one replay batch per step, custom kernels, zero KL and a 10% Phase 2C anchor. A CPU simulation of the 4,000 steps reached all 48,000 proof pairs and 219,995 distinct training rows. Whole-batch allocation left three Boolean and two Lua singles undrawn.

Every 200 steps, `metrics.jsonl` records each family's share of rows, rendered tokens including EOS, padded compute positions, mean fraction of trace steps dropped and mean microbatch cross-entropy. Replay is excluded from these family metrics. At step 200, the measured mix matched the simulation. Syllogisms accounted for 43.5% of rows and 46.0% of tokens. Pointers accounted for 11.0% of rows and 19.4% of tokens.

Interim evaluations sample 40 validation groups per family. The final gate uses `ckpt_final_ema.pt` at `Rb=12` on all 1,000 validation groups, the first 200 sorted PrOntoQA pairs per split and 240 stratified Lua ID programs. The 4,000-step run finished with `go=false` in `runs/trapdoor24/trapdoor24_1B_loop_fuel_bridge5/m0_gate.json`. PrOntoQA passed on dev (99.5%) and unseen syntax (96%). Boolean pairs (56% vs 60%), word math (9% vs 25%) and Lua ID (57.5% vs 60%) missed their thresholds.

To reproduce from the repository root on `popos`, use fresh output paths. The generator and launcher refuse to overwrite existing work.

```bash
source .venv/bin/activate
export CUDA_HOME=/usr/local/cuda-13.2 PATH=/usr/local/cuda-13.2/bin:$PATH
python scripts/generate_loop_fuel.py --profile bridge_220k --seed 20261225
python -u scripts/run_loop_fuel_bridge.py
```

For an independent audit, run `python scripts/audit_loop_fuel.py --root data/loop_fuel/bridge_220k`. To score an existing final EMA again, run `python scripts/run_loop_fuel_bridge.py --score-only`.

#### M0.5 evaluation and diagnosis · 25 Dec 2026

The [full results](docs/results/loop_fuel_bridge_m05_results.md) cover the eight-depth sweep, Quick (438 items), the `math_lua_v1` development pilot (596 items) and HumanEval-Lua (161 items). All evaluations used saved checkpoints. No training ran during M0.5.

- At 12 loops, the bridge solved 61/200 PrOntoQA depth pairs against 42/200 for the matched Stage 2 v2 rerun. Lua D4 fell to 33/240 from 39/240. Increasing depth to 32 recovered just one Lua program.
- On the same 300 word problems, the step-1,000 teacher got 194 final answers right with visible steps. The final EMA got 27 right directly. Supplying prior results and the last operation raised next-number accuracy to 274/300. Supplying just the last operation yielded 16/300.
- Keep 12 loops as the comparison setting. Before scaling, test whether a revised trace-removal schedule preserves the first calculation and carries intermediate results through later operations. Recheck the original five thresholds on the same holdouts.

#### M0.6 controlled word-math trace-retention run · 25 Dec 2026

Executed the exact compute- and data-matched follow-up (`trapdoor24_1B_loop_fuel_bridge5_m06`, `--schedule m06_math_trace`, `4,000` steps on audited `bridge_220k`, SHA-256 `fae8b6a0...`; [full results](docs/results/loop_fuel_bridge_m06_results.md)):

- **Trace circuit cured:** `word_math_steps` `first_step_correct` jumped `131 → 294/300` (`98.0%`), `ends_after_first` dropped `48 → 0/300`, `prior_and_op` hit `296/300` (`98.7%`), counterfactual `follows_edit` hit `292/300` (`97.3%`), and `first_sign` full-chain accuracy jumped `37 → 282/300` (**`94.0%`**, `281/300` exact traces).
- **Direct zero-CoT mode split:** Unprompted bare-digit accuracy dropped `27 → 4/300` (`1.3%`, M0 gate `2/5` passed: PrOntoQA dev `99.5%`, unseen syntax `95.5%`; Boolean pairs `54%`, Lua ID `56.7%`).
- **OOD depth breakthrough:** At `Rb=12`, `PrOntoQA test_depth` jumped `61 → 85/200` (**`42.5%`**: `58.7%` 4-hop, `25.0%` 5-hop — clearing all §7 targets!), and `Lua D4` rose `33 → 36/240` (`15.0%`).
- **Decision gate before M1:** Choose between **Path A** (allow compact 10–15 token traces for multi-step arithmetic while keeping logic/boolean/pointer/Lua zero-CoT) vs. **Path B** (drop `d=0` in Phase 2C and stage `depth=2` first if strict 0-token arithmetic is required).

---

### Milestone 1 — Native Rust `lua_exec_trace` & Capacity Scaling (Phases 2–3 Prep)

**Goal:** Remove the throughput, coverage, and combinatorial-capacity bottlenecks in the existing 5 families so they scale cleanly to their `1.2M`-row release quotas.

1. **Native `--emit-trace` in [crates/hula-synth/src/lua_exec.rs](crates/hula-synth/src/lua_exec.rs):**
   - Keep the default legacy RNG stream **100% bit-for-bit identical** when `--emit-trace` is unset (preserving `lua_eval_v1` hashes!).
   - When `--emit-trace` is passed, emit `"trace": [...]` directly from the Rust reference evaluator across **all 6 subfamilies** (`local_state`, `lua_truthiness`, `numeric_for`, `table_pointer`, `lua_builtins` including broader string/table ops & summed walks, `local_functions`), keeping each step `2–6` tokens and matching `D1–D3` train (`D4` strictly reserved).
   - **Verification gate:** Run `scripts/verify_lua_exec_wasm.py` on `10,000` generated `--emit-trace` programs (`>= 1,600` per subfamily), verifying **both** the final return value AND every intermediate trace value via `data/lua_sft/lua.wasm` (`10,000/10,000` exact pass).
   - Update [scripts/loop_fuel/lua.py](scripts/loop_fuel/lua.py) to consume native Rust `--emit-trace` records while preserving structural dedup (`lua_key`) and pair verification.

2. **Expand verified PrOntoQA training capacity (`50k → 84k+` distinct pairs):**
   - Audit [scripts/generate_prontoqa_pretrain.py](scripts/generate_prontoqa_pretrain.py) / [scripts/generate_prontoqa.py](scripts/generate_prontoqa.py) to expand the fictional ontology / entity vocabulary cleanly **without touching** any family IDs reserved by `data/prontoqa/100k_v1/full/{dev,test_in_range,test_depth}` (verified via [shared/posttrain/verifiers/prontoqa.py](shared/posttrain/verifiers/prontoqa.py)).
   - Assert `>= 90,000` unique verified 1–3 hop training pairs available before allocating `84,000` pairs (`168,000` rows) to `syllogism_multi_template`.

3. **Upgrade `word_math_steps` & `pointer_chasing_trace`:**
   - **`word_math_steps` (`120k` rows):** Add exact terminating decimals (`0.25`, `0.5`, `1.5`, `$12.50` pricing/rate problems) solved in `fractions.Fraction` with canonical formatting (rejecting repeating decimals and zero divisors).
   - **`pointer_chasing_trace` (`96k` rows):** Add long-context `512..1024` token prompts matching `Quick` `pointer_grid`, and update [scripts/loop_fuel/schema.py](scripts/loop_fuel/schema.py) so `lengths()` enforces `<= 512` for standard families and `<= 1024` specifically for `pointer_chasing_trace` long-context cells.

---

### Milestone 2 — Build the Remaining 5 Task Families + Reference-Body Gate (Phases 2–4)

Add clean, modular, solver-verified builders under `scripts/loop_fuel/` following the exact `schema.py` contract (`record()`, `group()`, `2–6` tok/step, single-edit counterfactual invariance, `<= 2` token twin length diff at every drop depth `0..L`):

| New Module | Family | Release Rows | Pairs | Trace Format & Verifier | Target Benchmarks |
|---|---|---:|---:|---|---|
| `scripts/loop_fuel/tracking.py` | `entity_tracking_swaps` | `96,000` | `24,000` (`50%`) | 2 subfamilies × 10 templates: (a) 3–5 person object swaps (`1–6` swaps + distractors, trace `["Alice:book", "Alice:pen"]`) and (b) bAbI room/object movement (`["apple@Mary", "Mary@kitchen"]`). Twin edits: swap order of 2 adjacent non-commutative swaps or change 1 destination room. Deterministic Python state-tracker replay. | `Quick bAbI`, `BBH tracking_shuffled`, `swap1`/`swap3` |
| `scripts/loop_fuel/constraints.py` | `order_constraints` | `120,000` | `30,000` (`50%`) | 3–5 entity total orders across 8 relation domains (shelf, race, age, height, price, weight, score, arrival) with shuffled pairwise clues + `(A)/(B)/(C)` & direct-name queries. Trace `["A<B", "B<C", "ord:A,B,C"]`. Twin edits: flip one constraint or shift queried rank so answer flips while unique solution holds. Deterministic topological/CSP solver asserting unique total order. | `BBH logical_deduction` |
| `scripts/loop_fuel/automata.py` | `state_automata` | `60,000` | `0` (`0%`) | `dyck_counter` (depth trace), `perm_s5` (intermediate permutation after each generator), `var_tracking` (per-assignment state), matching `hula-synth` syntax. Train depths `2–6`; holdout `7–10` OOD. Deterministic Python replay. | `Quick synth/id` & `synth/ood` (`dyck`, `perm_s5`, `var_tracking`) |
| `scripts/loop_fuel/code_plan.py` | `lua_plan_to_code` | `144,000` | `0` (`0%`) | Procedural Lua 5.4 function synthesis (array reductions, filters, maps, string transforms, table lookups, math helpers, small recursion/loops) in open-signature format (`-- spec\nfunction foo(a, b)\n`) + verified non-overlapping `lua_sft` train functions. Compact `2–4` step plan trace (`["init s=0", "for i=1,#a", "if even add", "return s"]`) dropped progressively to direct runnable Lua body. **100% executed in `data/lua_sft/lua.wasm` against `>= 3` assertions.** | `MBPP-Lua`, `HumanEval-Lua`, `instructions_v1` Lua |
| `scripts/loop_fuel/code_plan.py` | `code_trace_to_output` | `96,000` | `0` (`0%`) | Short 1-line Lua & Python expression evaluation and return-expression completion with compact intermediate reduction traces (`["3*4=12", "12+5=17"]` → `" 17"`). Lua verified in `lua.wasm`; Python evaluated via safe AST interpreter (no host `eval`/`exec`). | `math_lua_v1` `lua_literal`/`lua_expression`, `Quick` Python `expression` |

#### Mandatory Prerequisite Gate for `lua_plan_to_code` (§5 Fail-Closed Requirement)
Before generating or admitting a single `lua_plan_to_code` row:
1. Build a pinned, versioned **reference-body index** (`data/eval/math_lua_v1/reference_bodies_558.json` + SHA-256 recorded in [scripts/loop_fuel/overlap.py](scripts/loop_fuel/overlap.py)) containing normalized body hashes + identifier-renamed `lua_key` signatures for all **558** tasks (`397` `MBPP-Lua` + `161` `HumanEval-Lua`).
2. Wire `overlap.py` to **fail closed** if this index is missing, altered, or has `len != 558`, and screen every `lua_plan_to_code` and `code_trace_to_output` candidate against both prompt n-grams AND normalized/renamed body hashes.
3. Add comprehensive unit tests in [tests/test_loop_fuel.py](tests/test_loop_fuel.py) covering every new solver, counterfactual edit check, body-hash rejection, and `lua.wasm` execution check.

---

### Milestone 3 — Release Materialization & 10-Family Fail-Closed Audit (`1.2M` Rows)

**Goal:** Materialize the full, deterministic, zero-leakage `data/loop_fuel/release_v1/` corpus (`1,200,000` train rows + dedicated `val.jsonl` of `200` groups/family + `reserve.jsonl`) and clear the strict `popos` audit.

1. **Generalize [scripts/generate_loop_fuel.py](scripts/generate_loop_fuel.py):**
   - Add `--profile {pilot_10k,bridge_220k,release_1_2m}` (keeping `pilot_10k` and `--repair-from` 100% backward compatible).
   - Add streaming/sharded generation (`--workers 16` for parallel `lua.wasm` verification on `popos`'s Ryzen 9 9950X) and explicit pre-generation **combinatorial capacity assertions** per `(family, template, paired)` cell.
   - Write `train.jsonl` (or sharded `train_000..011.jsonl` + unified manifest), `val.jsonl` (strictly disjoint, balanced across all 10 families & depth buckets, plus OOD depth val slice), `reserve.jsonl`, `manifest.json`, and `audit.json`.

2. **Generalize [scripts/audit_loop_fuel.py](scripts/audit_loop_fuel.py) to all 10 families:**
   - Replay and verify every family's deterministic solver (and batched `lua.wasm` verification for `lua_exec_trace`, `lua_plan_to_code`, and Lua `code_trace_to_output` — full pass on all `lua_plan_to_code`, plus `100%` or stratified `50k` WASM replay on Rust-verified `lua_exec_trace`).
   - Run full fail-closed `Exclusions` on `popos` (with frozen `data/eval/quick_mid_2048_v1.json`, `math_lua_v1` + `558`-body index, `instructions_v1/{dev,test}`, sealed `PrOntoQA`, and `lua_eval_v1`).
   - Emit exact full-trace and zero-trace token counts, per-family token shares, bucket utilization across `(64, 96, 128, 160, 192, 288, 480, 512, 1024)`, and `"training_cleared": true`.

---

### Milestone 4 — Trainer Upgrades & Phase 6 Controlled Training on `popos`

#### Targeted Upgrades to [models/trapdoor24/icot.py](models/trapdoor24/icot.py)
1. **Token-balanced family sampling (`--balance-mode {row,token}`):** Prevent long families (`pointer_chasing_trace`) from dominating compute while guaranteeing `syllogism_multi_template`, `lua_exec_trace`, and `lua_plan_to_code` hit their planned step quotas.
2. **Long-context bucket + depth-20 Burrow sampling:** Add `1024` static bucket for long-context `pointer_chasing_trace` (small `microbatch_size` to stay `< 12 GiB` VRAM) and sample `R_burrow ∈ {8, 12, 16, 20}` on `depth >= 4` records to push OOD depth scaling past 5 hops.
3. **Custom Blackwell kernels (`--kernels custom`) by default on `popos`:** `+32%` compiled training speed (`93.6k tok/s`) with verified parity.
4. **Full 10-family eval hook:** Evaluate held-out `val.jsonl` at `Rb ∈ {0, 12, 16}` (both Phase 2A trace accuracy and Phase 2B/2C zero-CoT exact match + strict pair accuracy).

#### Controlled Experiments on `popos`
- **Experiment 6A — Stage 2 Multi-Primitive iCoT (from `trapdoor24_1B/ckpt_final.pt`):**
  - Run `8,000–12,000` steps (`~60–90 min` with `--kernels custom`), `25–30%` general replay (`prose`, `code`, `lua_oss`, `synth`), `kl_coeff=0.0`, `phase2c_anchor_prob=0.10`, `ModelEMA(0.995)`.
  - Evaluate against Base & Stage 2 v2 across the entire §7 scorecard (`PrOntoQA dev/test_in_range/test_depth`, `lua_exec` ID & OOD `D4`, `Quick` 438 items, and `math_lua_v1` `pilot` + `humaneval`).
- **Experiment 6B — Stage 1.5 `200M`-Token WSD Cooldown (branching from `trapdoor24_1B/ckpt_stable.pt` @ `800M`):**
  - Mix `40%` `hula_loop_fuel_v1` (progressive `d: 0 → L` synced to the `800M → 1.0B` WSD cosine decay) + `60%` general pretraining (`prose`, `code`, `science`, `lua_oss`, `synth`) for `200M` tokens (`~50 min` with `--kernels custom`).
  - Measure incremental lift over Experiment 6A on identical frozen suites to test whether baking silent looping into the WSD cooldown beats post-hoc Stage 2 iCoT.

---

### Milestone 5 — Reconnecting to SFT & Hard-Frontier Verifiable RLOO

Once Experiment 6A/6B produces a stronger Loop-Fuel base (`MBPP-Lua` valid/pass@1 up, `lua_exec` `>= 70%`, `BBH` & `PrOntoQA` strong):
1. **Gentle SFT (`v9` `ep1 @ 1e-5` and `ep3 @ 5e-5`)** via [shared/posttrain/sft.py](shared/posttrain/sft.py) (`--kernels custom`, ~2 min total) to align chat/instruction formatting while checking silent-loop retention (`PrOntoQA`, `lua_exec`, `Quick`).
2. **Upgrade [shared/posttrain/rloo.py](shared/posttrain/rloo.py) with hard-frontier filtering (`--hard-frontier-only`):**
   - Directly addressing our finding from [docs/results/trapdoor24_rloo_results.md](docs/results/trapdoor24_rloo_results.md) (unfiltered zero-CoT RLOO sharpened logits without lifting greedy `lua_exec`): add an offline/online filter keeping **only prompts where `greedy == 0` AND `pass@G > 0`**.
   - Run verifiable **Lua 5.4 WASM RLOO (`--task lua_sft`)** + **hard-frontier `lua_exec` RLOO** to convert the Loop-Fuel checkpoint's expanded `pass@k` envelope into verified `instructions_v1/dev` (`70` Lua WASM) and `MBPP-Lua` `pass@1` gains.
   - Keep `data/eval/instructions_v1/test` (240 blind items) **strictly sealed** until the `120-dev` gate clearly improves on verified passes.

---

## 3. Milestone Gates & Effort Summary

| Milestone | Key Deliverable | Primary Verification Gate | Est. `popos` GPU Time |
|---|---|---|---:|
| **M0** | `bridge_220k` 5-family scale check | `PrOntoQA dev >= 90%`, `test_in_range >= 80%`, `bool paired >= 60%`, `word math >= 25%`, `lua_exec >= 60%` | `~40 min` |
| **M0.5** | [Frozen bridge evaluation](docs/results/loop_fuel_bridge_m05_results.md) | Eight depths, Quick, `math_lua_v1` and matched word-math controls completed | Evaluation only |
| **M1** | Rust `--emit-trace` + `84k` PrOntoQA + decimals/1024-ptr | `10,000/10,000` `lua.wasm` trace+answer parity; `0` sealed family leaks | CPU (`~5 min`) |
| **M2** | 5 new builders + `558`-body hash index | `100%` solver + `lua.wasm` tests; `558/558` body index pinned in `overlap.py` | CPU (`~10 min`) |
| **M3** | `release_v1` (`1.2M` rows) + `val.jsonl` | Strict `popos` `audit_loop_fuel.py`: `overlaps == 0`, `training_cleared: true` | CPU (`~15–25 min`) |
| **M4** | Stage 2 iCoT (6A) + Stage 1.5 WSD Cooldown (6B) | Full §7 zero-CoT scorecard (`PrOntoQA`, `lua_exec`, `Quick`, `math_lua_v1`) | `~2.5 hours` total |
| **M5** | SFT + Hard-Frontier Verifiable RLOO | `instructions_v1/dev` verified Lua passes `> 1/70` + zero `Quick`/loop regression | `~30 min` |

---

## 4. Key Risks & Mitigations

| Risk | Concrete Mitigation |
|---|---|
| **Multi-family interference re-breaks binary syllogisms** | Run **M0 (`bridge_220k`) first** before spending time on 5 new builders; balance sampling by token share, not raw row count alone. |
| **Subtle MBPP-Lua / HumanEval-Lua leakage in `lua_plan_to_code`** | Hard-block builder & release audit until the `558`-body hash + `lua_key` structural index is pinned and verified in `overlap.py`. |
| **Long `1024`-token pointer batches cause VRAM spikes or compile thrashing** | Isolate `1024`-token records into a dedicated static bucket with halved `microbatch_size` (or grad-checkpointed Burrow) and assert static compiled shapes in `tests/test_icot_loop_fuel.py`. |
| **Zero-CoT RLOO sharpens entropy without flipping greedy answers** | Use `--hard-frontier-only` (`greedy == 0` and `pass@G > 0`) in M5 so existing greedy hits contribute zero gradient. |
| **Rust `hula-synth` changes shift legacy `lua_eval_v1` RNG** | Gate `--emit-trace` strictly behind an opt-in CLI flag and assert byte-identical `lua_eval_v1` SHA-256 hashes in CI/unit tests. |
