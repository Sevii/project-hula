# Project Hula — Loop-Fuel Dataset Plan (`hula_loop_fuel_v1`)

See the [Loop-Fuel v2 dataset expansion plan](LOOP_FUEL_EXPANSION_PLAN.md) for harder Lua tasks, Maze Loop Fuel and Maze Reuse v1 integration.

> **Status** v0.5 (25 Dec 2026) · [10,000-row pilot v2](#61-five-family-pilot) passed [independent review](docs/reviews/loop_fuel_pilot_review.md) AND **strict `popos` Quick/Mid audit (`overlaps: 0`, `training_cleared: true`)** · Stage 2 trainer generalized for Loop-Fuel pilot
>
> **Target Models:** `trapdoor24` (`TrapdoorSpider-24M`) and future deep-burrow looped models  
> **Related Docs:** [trapdoor24_concept.md](docs/model_concepts/trapdoor24_concept.md) · [TRAINING_FIXES_PLAN.md](TRAINING_FIXES_PLAN.md) · [POST_TRAINING_PLAN.md](POST_TRAINING_PLAN.md) · [EVALUATION_PLAN.md](EVALUATION_PLAN.md)

---

## 1. Motivation & Empirical Lessons Learned

Our `trapdoor24_1B` (`24.8M` params, `1.0B` tokens) and Stage 2 iCoT (`v1` & `v2`) experiments proved both the architecture and the core Loop-Fuel thesis:

1. **The looped architecture works out of the box—and Stage 2 v2 validated the core Loop-Fuel recipe:**
   - **Pretrained `trapdoor24_1B` Base:** achieved **`60.4%` zero-CoT exact match on `lua_exec`** (`0.4% @ Rb=0 → 43.3% @ Rb=4 → 59.2% @ Rb=8 → 60.4% @ Rb=12/16`, rock-solid `60.0%` at OOD `Rb=32`), **`89.1%` BLiMP**, **`28.0%` `Quick` `synth/id`** (`2.8×` `shrew16_1B`), and **`42.7%` BBH choice ranking** (`128/300`, beating both constant and chance baselines).
   - **Stage 2 iCoT v1 (single template `Every X is Y.`, `kl=0.5`, no `synth` replay):** broke the PrOntoQA 50/50 saddle point on `dev` (`0.0% → 72.0%` strict zero-CoT paired at `ckpt_phase2b_end.pt`), lifted zero-CoT `pointer_chasing` `6.7% → 23.3%`, and cut `Quick` `bAbI` answer loss `-1.72` nats (`5.24 → 3.52`). However, it failed (`0.0%`) on the unseen two-clause syntax in `test_in_range`/`test_depth`, dipped in Phase 2C (`72.0% → 58.5%`) under teacher KL, and dropped `Quick` `synth/id` from `28% → 14%`.
   - **Stage 2 iCoT v2 (5 non-leaking paraphrases + `kl=0.0` + `10%` 1-step Phase-2C anchor + `synth` replay, `28.6 min` on `popos`):** smashed every single v1 limitation under **strict zero-CoT asymmetric decoding**:
     - **Sealed `dev`** *(unseen families + unseen `Each` template)*: **`0.0%` (`Rb=0`) → `38.5%` (`Rb=4`) → `98.5%` (`Rb=8..32`, `99.2%` single: `100%` 1-hop, `100%` 2-hop, `95.6%` 3-hop)** — rock-solid fixed point out to `Rb=32`!
     - **Sealed `test_in_range`** *(unseen families + completely unseen two-clause `If someone is a X, then they are a Y.` syntax)*: jumped **`0.0% → 87.5%` complete pairs (`93.2%` single: `98.5%` 1-hop, `93.1%` 2-hop, `69.4%` 3-hop)** — beating 50M-param `gecko50_1B` *with full CoT* (`9.0%`) by **+78.5 pp** with zero CoT!
     - **Sealed `test_depth` (4–5 hop OOD depth + unseen two-clause syntax!):** climbed monotonically with test-time loop depth **`0.0%` (`Rb=0`) → `5.5%` (`Rb=4`) → `13.0%` (`Rb=8`) → `20.5%` (`Rb=12`) → `21.5%` (`Rb=16/32`, `33.7%` 4-hop paired, `8.3%` 5-hop paired)** — vs. `gecko50_1B`'s `0.0%` even *with* CoT!
     - **Positive cross-task transfer on `Quick`:** adding `synth` to `ReplayMixer` didn't just prevent forgetting—it pushed `Quick` `synth/id` to an all-time Hula record **`32.0%`** (`+4 pp` over base, `3.2×` `shrew16`, `2×` `probeloop50`), `synth/ood` to **`14.0%`** (`+4 pp`, tying 50M `probeloop50_2a`), and Python `test_fraction` `10.7% → 17.9%`!

2. **Five concrete design findings from Stage 2 v2 that directly shape `hula_loop_fuel_v1`:**
   - **Multi-template paraphrasing is mandatory for every natural-language family:** Adding just 5 structurally diverse non-leaking templates (single-clause + comma-separated conditionals + relative clauses + gerunds) turned `0.0%` OOD phrasing transfer into **`87.5%`** zero-CoT paired accuracy. Every NL family in `hula_loop_fuel_v1` (`word_math_steps`, `entity_tracking_swaps`, `order_constraints`, `syllogism_multi_template`) must ship with `8–15` structurally distinct templates.
   - **Phase-2C stability recipe is now locked (`kl=0.0` + `10%` 1-step anchor):** Removing noisy teacher KL (`kl_coeff=0.0`) and retaining a `10%` mix of `d = L - 1` anchor steps during Phase 2C completely eliminated Phase-2C drift (`98.5%` held cleanly through final EMA vs. v1's `72% → 58.5%` drop).
   - **`lua_exec_trace` must be a first-class iCoT training family, not passive replay:** In v2, diluting `lua_exec`'s replay share from `50% → 40%` (with direct-only replay and no traces) caused a mild dip (`60.4% → 55.4%` ID, `18.3% → 15.8%` OOD). Making `lua_exec_trace` a `15%` primary iCoT family with per-statement traces should lift it *above* base (`70%+` ID, `30%+` OOD) rather than trading off against PrOntoQA.
   - **Closing the 4-hop (`33.7%`) → 5-hop (`8.3%`) OOD depth cliff:** Stage 2 v2 proved real OOD depth extrapolation from `1–3` train hops to `4` hops (`33.7%`), but 5-hop dropped sharply (`8.3%`) and `Rb=16 → 24 → 32` plateaued at `21.5%`. Training across **depths `1..6` on non-PrOntoQA primitives** (`pointer_chasing_trace`, `entity_tracking_swaps`, `lua_exec_trace`, `bool_expr_tree`)—while keeping `syllogism_multi_template` capped at `1–3` hops when evaluating OOD `test_depth`—plus sampling up to `R_burrow=20` during Stage 2 should push depth-invariant looping well past 5 hops.
   - **Missing natural-language math, deduction, and code-planning fuel:** `trapdoor24_1B` ranked BBH above chance (`42.7%`) and emitted `33–43%` valid runnable Lua, yet scored `0%` strict GSM8K / BBH / MBPP-Lua. Applying the exact same v2 iCoT recipe (`compact traces + multi-template phrasing + counterfactual pairs`) to `word_math_steps`, `bool_expr_tree`, `order_constraints`, `entity_tracking_swaps`, and `lua_plan_to_code` directly targets those remaining zero-shot gaps.

**Goal of `hula_loop_fuel_v1`:** Scale the validated Stage 2 v2 recipe into a single, verified, contamination-audited, **step-droppable + counterfactual-paired** dataset spanning all four fundamental algorithmic loop primitives, usable both for **Stage 1.5 Mid-Training** (branching from `ckpt_stable.pt` @ `800M`) and **Stage 2 iCoT / Burrow-to-Strike** post-training.

---

## 2. Universal Record Schema & Step-Dropping Contract

Every example across all 10 task families uses one canonical JSONL schema (single or lockstep counterfactual pair):

```json
{
  "record_id": "sha256_prefix",
  "pair_id": "sha256_prefix_or_null",
  "family": "entity_tracking_swaps",
  "primitive": "memory_lookup",
  "depth": 4,
  "template_id": "narrative_swap_v3",
  "prompt": "Alice starts with the brass key. Bob starts with the silver coin. ...",
  "trace": ["key@Alice", "key@Bob", "key@Carol", "key@Dana"],
  "answer": " Dana",
  "verifier": "exact_python_v1",
  "split": "train"
}
```

For the pilot, `record_id` is the first 32 hexadecimal characters of SHA-256 over the sorted, compact UTF-8 JSON row without either ID. `pair_id` uses the same digest over the sorted list of record IDs. A pair repeats that ID inside both rows. `depth` measures the underlying task, and the drop schedule uses `len(trace)`. For example, a k-hop pointer trace contains k−1 intermediate nodes. A PrOntoQA trace contains the starting state followed by k deductions and stores `family_id` and the ordered `rule_templates` for replay.

### Mandatory Format Contracts
1. **Compact 2–6 token trace steps:** Measure each step in isolation with the frozen 8k tokenizer. Each element of `trace` represents **one compact state or atomic transition** (e.g., `x=11`, `jompus`, `key@Bob`, `A<B<C`, `*3=36`), never verbose prose paragraphs. Dropping 1 trace step maps cleanly onto ~1–2 Burrow iterations.
2. **Exact zero-CoT parity at `d = len(trace)`:** Using `render_icot_target(trace, answer, drop_steps)` from [scripts/prepare_icot_data.py](scripts/prepare_icot_data.py):
   - `d = 0`: `" s_1 -> s_2 -> ... -> s_L |" + answer`
   - `0 < d < L`: `" s_{d+1} -> ... -> s_L |" + answer`
   - `d >= L`: `answer` (**byte-for-byte identical to zero-CoT inference**, with exact `Answer:` or `=` or Lua function-body trigger!).
3. **Counterfactual twin-pair invariance (`pair_id != null`):**
   - Paired families emit lockstep `{"pair_id", "depth", "family", "a": {...}, "b": {...}}` records.
   - Twin A and Twin B **must share the exact same `template_id`, depth, trace length and `drop_steps` `d`**. Prompt lengths may differ by at most one whitespace-delimited word and two tokenizer tokens. Check the two-token tolerance on the complete sequence at every shared drop count from zero through the trace length, including EOS. Route both sides to the bucket that fits the longer twin. Require **1 minimal causal edit** (1 rule swap, 1 operator flip, 1 branch mutation, 1 swap change, 1 edge redirect) that flips `answer`.
   - Twin A and Twin B are always placed in **adjacent rows of the exact same microbatch** (never in the same sequence context).
4. **Length ceiling:** All Stage 2 records fit cleanly within `<= 512` tokens (`prompt + full_trace + answer + <|eos|>`), except optional long-context `pointer_chasing` (`512..1024` tokens) bucketed separately so right-padded microbatches maintain `>85%` compute density with static `torch.compile` shapes.

---

## 3. The 4 Loop Primitives & 10 Task Families

**Release budget** is 1,200,000 individual training rows. Family percentages are authoritative before replay. A twin group consumes two rows and one JSONL line. Pair rates are fractions of rows with a twin. Validation, test and unused capacity are outside the budget. Measure tokens after rendering and report full-trace and zero-trace totals separately. The original 160M / 110M estimates are planning figures.

| Family | Share | Rows | Rows in pairs | Pairs |
|---|---:|---:|---:|---:|
| `lua_exec_trace` | 15% | 180,000 | 40% | 36,000 |
| `word_math_steps` | 10% | 120,000 | 40% | 24,000 |
| `state_automata` | 5% | 60,000 | 0% | 0 |
| `syllogism_multi_template` | 14% | 168,000 | 100% | 84,000 |
| `entity_tracking_swaps` | 8% | 96,000 | 50% | 24,000 |
| `pointer_chasing_trace` | 8% | 96,000 | 50% | 24,000 |
| `bool_expr_tree` | 10% | 120,000 | 50% | 30,000 |
| `order_constraints` | 10% | 120,000 | 50% | 30,000 |
| `lua_plan_to_code` | 12% | 144,000 | 0% | 0 |
| `code_trace_to_output` | 8% | 96,000 | 0% | 0 |
| **Total** | **100%** | **1,200,000** | **42%** | **252,000** |

The pilot uses a separate balanced budget (see §6). Prove capacity before scaling. The existing 50,000 PrOntoQA pairs leave a gap of 34,000 distinct pairs if we require one puzzle per family. Expand the verified training pool before release and preserve the existing family partition.

| Primitive | Share | Task Families | Primary Loop Mechanism Exercised | Target Benchmarks Lifted |
|---|---:|---|---|---|
| **A. Iterative State Machines** | **30%** | `lua_exec_trace`, `word_math_steps`, `state_automata` | 4-lane register update & carry/accumulation across `R_burrow` steps | `lua_exec` ID/OOD `D4`, GSM8K, `sum2`/`sum5`, `synth` `arithmetic`/`dyck`/`perm_s5` |
| **B. Multi-Hop Memory Lookup** | **30%** | `syllogism_multi_template`, `entity_tracking_swaps`, `pointer_chasing_trace` | 50% Content-NoPE `Q_burrow → (K_mem, V_mem)` iterative associative fetch | PrOntoQA `dev`/`test_in_range`/`test_depth`, `bAbI`, `BBH tracking_shuffled`, `pointer_grid` |
| **C. Tree & Constraint Reduction** | **20%** | `bool_expr_tree`, `order_constraints` | Hierarchical reduction, negation propagation, elimination in 4-lane state | `BBH boolean_expressions`, `BBH logical_deduction`, `lua_truthiness` |
| **D. Silent Code Planning** | **20%** | `lua_plan_to_code`, `code_trace_to_output` | Hidden algorithm planning inside Burrow before direct code/value emission | `MBPP-Lua`, `HumanEval-Lua`, `lua_literal`, `lua_expression`, `Quick` Python |

---

### Primitive A — Iterative State Machines (30%)

#### 1. `lua_exec_trace` (`15%`, 180k rows, 40% counterfactual pairs)
- **Release implementation.** Extend [crates/hula-synth/src/lua_exec.rs](crates/hula-synth/src/lua_exec.rs) with `--emit-trace` to emit the compact intermediate state after each top-level statement / loop iteration across all 6 families (`local_state`, `lua_truthiness`, `numeric_for`, `table_pointer`, `lua_builtins`, `local_functions`):
  - Example (`local_state`): `trace: ["a=4", "b=9", "a=13", "b=22"]`, `answer: " 22"`
  - Example (`table_pointer`): `trace: ["p=3", "p=5", "p=2", "p=1"]`, `answer: " 1"`
- **Depth buckets** follow the [existing generator](crates/hula-synth/src/lua_exec.rs#L674). Train only on D1–D3 (1–2, 3–5, 6–8 operations, or 1, 2, 3 helper calls). Reserve D4 (9–14 operations or 4–5 calls). Count executed updates, loop iterations or calls separately from setup and trace length. The legacy builtins bucket is nominal, so also check actual update counts and exclude all sealed Lua programs across prompt wrappers. Report builtins separately when interpreting depth extrapolation.
- **Verification:** `100%` of answers AND final-state traces cross-checked against pinned `data/lua_sft/lua.wasm` (`scripts/verify_lua_exec_wasm.py`).
- **Expected impact:** Lifts `local_state` (`22.5% → 70%+`), `local_functions` (`37.5% → 70%+`), and `lua_exec_ood` `D4` (`18.3% → 45%+`).

#### 2. `word_math_steps` (`10%`, 120k rows, 40% counterfactual pairs)
- **Format:** Procedurally generated 2–5 step natural-language arithmetic word problems (shopping, rates, schedules, inventories, totals, differences, ratios, remainders) across **15 diverse story templates** and **3 answer trigger formats** (`Answer:`, `Final answer:`, `####`), keeping numbers realistic (`1..500`) and strictly integer/clean decimal.
- **Compact trace:** `["+5=17", "*3=51", "-9=42"]`, `answer: " 42"`.
- **Counterfactual twins:** Perturb 1 quantity or operator (`bought 3 more` vs `gave away 3`) so the model must read every clause carefully.
- **Verification:** Use `fractions.Fraction` and reject zero divisors. The pilot requires integral intermediate values. Add exact, terminating decimal formatting before expanding the domain.
- **Expected impact:** Directly bridges silent state computation to `math_lua_v1` `sum2`/`sum5` and GSM8K strict format compliance.

#### 3. `state_automata` (`5%`, 60k rows)
- **Families:** `dyck_counter` (stack depth trace), `perm_s5` (intermediate permutation after each generator `12345 -> 21345 -> ...`), and `var_tracking` (per-assignment variable state) matching [crates/hula-synth/src/main.rs](crates/hula-synth/src/main.rs) syntax.
- **Depth buckets:** Train `2–6` steps; holdout `7–10` steps OOD.

---

### Primitive B — Content-Addressable Multi-Hop Memory Lookup (30%)

#### 4. `syllogism_multi_template` (`14%`, 84k pairs = 168k rows)
- **Critical lesson from Stage 2 v1:** `train.jsonl` only had `Every X is a Y.`, failing to generalize to two-clause `"If someone is a X, then they are a Y."` in `test_in_range`/`test_depth`.
- **Template diversity (12 training templates, strictly excluding sealed eval templates!):**
  - The four single-clause forms are `Every X is P.`, `Any X is P.`, `Any member of kind X is P.` and `Anything in class X is P.`
  - *Two-clause conditionals & relatives (5):* `When an individual is a X, it is P.`, `Whoever is a X is also P.`, `Anything that is a X must be P.`, `Whenever an object is a X, that object is P.`, `Given a X, it is necessarily P.`
  - *Gerund / nominal / reversed-order (3):* `Being a X means being P.`, `To be a X is to be P.`, `A creature is P whenever it is a X.` (reversed antecedent/consequent order — forces true semantic parsing!)
  - **Strictly forbidden in training (sealed for eval):** `"Each "` (`dev`) and `"If someone "` / `", then they are "` (`test_in_range`, `test_depth`).
  - Also include **mixed-template puzzles** (20% of training pairs vary the template *across rules within the same puzzle*, using the exact same template assignment across Twin A and Twin B).
- **Train on 1–3 hops only.** The existing [family partition](shared/posttrain/verifiers/prontoqa.py#L34) assigns all 4–5 hop puzzles to `test_depth`. Validate every rendered rule by parsing the template back to the canonical rule, then replay the complete graph and verify the single swap. Preserve the strict original verifier for frozen data. Reject unknown templates, mismatched per-rule choices, sealed phrasing, and held-out families. Use other tasks for depth scaling.

#### 5. `entity_tracking_swaps` (`8%`, 96k rows, 50% counterfactual pairs)
- **Format:** Two sub-families across 10 natural-language narrative templates:
  1. **Object-swap tracking** (3–5 people, `1–6` pairwise swaps + distractors): *"Alice starts with the red book. Bob starts with the blue pen. ... First, Alice and Bob swap items. ... What does Alice have?"* → `trace: ["Alice:book", "Alice:pen", "Alice:watch"]`, `answer: " watch"`.
  2. **Location/room tracking** (bAbI-style): *"Mary picked up the apple. Mary went to the garden. John moved to the hallway. Mary walked to the kitchen. Where is the apple?"* → `trace: ["apple@Mary", "Mary@garden", "Mary@kitchen"]`, `answer: " kitchen"`.
- **Counterfactual twins:** Swap the order of 2 adjacent swap sentences (non-commutative!) or change 1 destination room so the final answer flips.
- **Expected impact:** Directly transfers to `Quick` `bAbI` (`qa1/qa2/qa3/qa6`) and `math_lua_v1` `BBH tracking_shuffled_objects` + `swap1`/`swap3`!

#### 6. `pointer_chasing_trace` (`8%`, 96k rows, 50% counterfactual pairs)
- **Format:** Exact `PTR: n012>n045; ... | START=n012 HOPS=k =` syntax from [crates/hula-synth/src/main.rs](crates/hula-synth/src/main.rs), expanded to:
  - **Hops:** `2, 3, 4, 5, 6` train (`7, 8, 9, 10` OOD holdout)
  - **Context lengths:** `128, 256, 512, 1024` tokens (matching `Quick` `pointer_grid`!)
  - **Counterfactual pairs:** Redirect 1 edge along the active chain at random `edit_pos ∈ [0, hops-1]` to a distinct distractor branch so Twin A and Twin B have identical prompt length & edge count but different terminal nodes!
- **Expected impact:** Directly lifts `Quick` `pointer_grid` (`5% → 30%+`) and `synth/ood/pointer_chasing`.

---

### Primitive C — Tree & Constraint Reduction (20%)

#### 7. `bool_expr_tree` (`10%`, 120k rows, 50% counterfactual pairs)
- **Format:** Nested Boolean & comparison expressions (`not (True and (False or (not True)))`, plus mixed numeric comparisons `(7 > 3) and not (4 == 5)`), depths `2–6` (train) / `7–8` (OOD).
- **Compact inside-out reduction trace:** `["!T=F", "F|F=F", "T&F=F", "!F=T"]`, `answer: " True"`.
- **Counterfactual twins:** Flip one leaf literal or toggle one `not` so the root truth value flips.
- **Expected impact:** Directly targets `BBH boolean_expressions` (strict + ranked) and `lua_truthiness`.

#### 8. `order_constraints` (`10%`, 120k rows, 50% counterfactual pairs)
- **Format:** 3–5 entity total-order deduction puzzles across 8 natural-language relation domains (left-to-right shelf, race finish order, oldest-to-youngest, tallest-to-shortest, cheapest-to-most-expensive) with shuffled pairwise constraints + multiple-choice `(A)/(B)/(C)` or direct-entity answer formats.
- **Compact trace:** `["A<B", "B<C", "order:A,B,C"]`, `answer: " (B)"` (or `" B"`).
- **Counterfactual twins:** Swap one pairwise constraint (or query "second from left" vs "rightmost") to flip the answer.
- **Expected impact:** Directly targets `BBH logical_deduction_three_objects` (where `trapdoor24_1B` already ranked `37%` vs `29%` constant!).

---

### Primitive D — Silent Code Planning → Direct Code Emission (20%)

#### 9. `lua_plan_to_code` (`12%`, 144k rows)
- **Format:** Verified Lua 5.4 function synthesis tasks (re-purposing verified `data/lua_sft/` training functions + new procedural Lua 5.4 function families: array reductions, filters, string transforms, table lookups, math formulas, recursion/loops), using the **exact open-signature prompt format** (`-- description\nlocal function foo(a, b)\n` or `function foo(a, b)\n`).
- **Compact plan trace (2–4 steps, dropped progressively to `d=L` so final checkpoint emits direct runnable Lua code!):**
  - `trace: ["init s=0", "for i=1,#a", "if a[i]%2==0 s=s+a[i]", "return s"]`
  - `answer: "  local s = 0\n  for i = 1, #a do\n    if a[i] % 2 == 0 then s = s + a[i] end\n  end\n  return s\nend"`
- **Verification:** `100%` of generated/curated Lua functions executed in pinned `data/lua_sft/lua.wasm` against `>= 3` unit assertions; zero syntax/runtime/timeout failures permitted.
- **Contamination gate:** Strict zero overlap (normalized function body, prompt hash, 12-word span) against `MBPP-Lua` (`397` items) and `HumanEval-Lua` (`161` items) in `data/eval/math_lua_v1/`!
- **Expected impact:** Turns `trapdoor24_1B`'s `33–43%` valid runnable Lua into non-zero strict `pass@1` on `MBPP-Lua` and `HumanEval-Lua`!

#### 10. `code_trace_to_output` (`8%`, 96k rows)
- **Format:** Short 1-line Lua & Python expression completion and literal evaluation tasks (strictly disjoint from `math_lua_v1` `lua_literal`/`lua_expression` and `Quick` `python`/`expression`/`body`), with compact intermediate evaluation traces (`["3*4=12", "12+5=17"]` → `" 17"`).
- **Expected impact:** Lifts `math_lua_v1` `lua_literal` / `lua_expression` diagnostics and `Quick` Python `expression` `pass@1`.

---

## 4. Training Integration & Replay Strategy

`hula_loop_fuel_v1` supports **two clean workflows** with zero architectural changes to `trapdoor24`:

### Workflow 1: Stage 2 Multi-Primitive iCoT (Fast — ~45–60 min on `popos` from `trapdoor24_1B/ckpt_final.pt`)
- Uses the **empirically validated Stage 2 v2 recipe** in [models/trapdoor24/icot.py](models/trapdoor24/icot.py), sampling across all 4 primitives (with `lua_exec_trace` promoted to a primary `15%` iCoT family!) + **25–30% general replay** (`prose`, `code`, `lua_oss`, `synth` from `trapdoor24_shards/`):
  - **Phase 2A (`0–25%`):** `d = 0` (full compact traces across all 10 families), `R_burrow ∈ {8, 12}` → verifies explicit-trace mastery (`>90%` across primitives) before dropping steps.
  - **Phase 2B (`25–75%`):** Smooth stochastic hop deletion `d: 0 → L` (lockstep across Twin A/B pairs), ramping `R_burrow ∈ {8, 12, 16}` (and optional `20` for 5–6 step examples to strengthen OOD depth scaling).
  - **Phase 2C (`75–100%`):** `90%` pure zero-CoT (`d = L`) + `10%` 1-step anchor (`d = L - 1`), **`kl_coeff = 0.0`** (validated in v2!), `ModelEMA(decay=0.995)`, `R_burrow ∈ {8, 12, 16}`.
- **Bucketed static shapes** for short examples (see §6.1), plus optional 1024 pointers and 2048 replay. Measure padding and compilation counts. Reject oversized groups before collation so one twin cannot silently become an empty row.

### Workflow 2: Stage 1.5 Mid-Training + WSD Cooldown (For Future 1B+ Runs or Branching from `ckpt_stable.pt` @ `800M`!)
- Because `trapdoor24_1B` already saved **`runs/trapdoor24/trapdoor24_1B/ckpt_stable.pt`** right at `800M` tokens (before the 20% WSD decay!), we can branch a **200M-token WSD cooldown** mixing `40%` `hula_loop_fuel_v1` (with progressive `d: 0 → L` synced to the `800M → 1.0B` decay!) + `60%` general pretraining (`prose`, `code`, `science`, `lua_oss`, `synth`) — baking silent looping into the base model itself in just **`~50 minutes`** on `popos`!

---

## 5. Verification, Capacity, and Contamination Gates

Before training, run [the audit](scripts/audit_loop_fuel.py) with all required inputs. Missing, altered or empty inputs fail the gate. An explicitly partial pilot report is useful for development only. It cannot clear training.

1. **Combinatorial capacity assertion:** Demonstrate more unique, eligible candidates than requested for each allocation before materializing the dataset. For the pilot, count a finite pool with spare candidates. For release, budget the full per-template pools after exclusions. Never cycle duplicates.
2. **100% deterministic verifier pass:**
   - Every Lua example (`lua_exec_trace`, `lua_plan_to_code`, `code_trace_to_output`) verified against pinned `data/lua_sft/lua.wasm` (all pilot Lua rows, plus a separate 10,000-case Rust parity run before release and 100% unit-test pass on synthesized functions).
   - Every non-Lua example verified by its deterministic Python solver (`prontoqa.solve`, `Fraction` math solver, graph walker, Boolean AST evaluator, constraint solver).
3. **Counterfactual pair integrity.** Require `a.answer != b.answer`, identical `template_id`, identical `depth`, equal trace lengths and a difference of at most two tokens at every drop count.
4. **Zero-leakage contamination audit (strict fail-closed):**
   - Exact SHA-256 prompt hash, normalized prompt string, and **12-word n-gram span check** against:
     - `data/eval/quick_mid_2048_v1.json`
     - `data/eval/math_lua_v1/{prompts,keys}.jsonl`
     - `data/prontoqa/100k_v1/full/{dev,test_in_range,test_depth}/`
     - `data/eval/instructions_v1/`
     - Lua execution `val_id`, `test_ood`, and both sides of `val_pairs` from the original seed and quotas
   - Apply the [structural checks](scripts/loop_fuel/structure.py) during candidate selection and again on disk for both train and reserve. Strip BBH wrappers and compare parsed Boolean trees with literals, operators and operand order intact. For the six generated Lua subfamilies, strip prompt frames and compare token sequences under consistent identifier renaming. Preserve builtins, literals and operators. Reject the entire pair if either side matches. Pin the evaluation inputs and check the index sizes.
   - Use the frozen Quick/Mid manifest on `popos`, including token-only inputs and edited prompt variants. Keep it private. The local math/Lua bundle has prompts and tests only for MBPP and HumanEval. Before admitting `lua_plan_to_code`, obtain a complete, versioned reference-body index keyed by the 558 task IDs. Verify normalized body hashes in addition to the prompt checks. An absent index blocks this family and the full release.
   - Explicit regex ban asserting **0 occurrences** of sealed PrOntoQA templates (`"Each "`, `"If someone "`, `", then they are "`) in `syllogism_multi_template` train records.

---

## 6. Phased Implementation Roadmap

### 6.1 Five-family pilot

**Pilot v2 on 25 Dec 2026.** The [builder](scripts/generate_loop_fuel.py) repaired the 205 rows flagged by the [v1 review](docs/reviews/loop_fuel_pilot_review.md) and kept 9,795 rows byte-for-byte unchanged. The allocation remains 10,000 training rows in 7,200 JSONL records, including 2,800 pairs and 4,400 singles. The [audit](scripts/audit_loop_fuel.py) replayed each prompt and checked every pair edit. Three Luna reviewers independently verified train and reserve. The [schema](scripts/loop_fuel/schema.py) and [tests](tests/test_loop_fuel.py) cover the shared Phase 1 contracts. The audit currently accepts only the five pilot families.

| Family | Rows | Twin pairs | Singles | Maximum tokens | Pilot coverage |
|---|---:|---:|---:|---:|---|
| `syllogism_multi_template` | 2,000 | 1,000 | 0 | 191 | 12 training templates, 200 mixed pairs, 1–3 hops |
| `pointer_chasing_trace` | 2,000 | 500 | 1,000 | 473 | 2–6 hops, nominal prompt lengths 128 / 256 / 448 with room for traces |
| `bool_expr_tree` | 2,000 | 500 | 1,000 | 272 | Depths 2–6, Boolean operators and integer comparisons |
| `word_math_steps` | 2,000 | 400 | 1,200 | 119 | 15 stories, 3 answer triggers, 2–5 integer steps |
| `lua_exec_trace` | 2,000 | 400 | 1,200 | 191 | Six Rust subfamilies, three prompt frames, D1–D3 |

The pilot balances rows for coverage. Pointer chasing accounts for about 45% of full-trace tokens. Track both row and token shares when integrating sampling. The pilot has 1,313,852 tokens with full traces and 1,099,032 with answers only, including EOS. Routing each group by its longer side at the current drop depth into `64, 96, 128, 160, 192, 288, 480, 512` estimates **89.0%** and **85.3%** token utilization at those endpoints. Check actual padding, throughput and compiled shapes during the trainer pilot.

**Evaluation budgets.** Use each split's measured `max_target_with_eos` for full traces. The pilot needs up to 166 generated tokens for Boolean expressions, 49 for Lua, 39 for math, 30 for pointers and 23 for syllogisms. Direct answers need at most five tokens including EOS. Report Boolean structural depth alongside `boolean_work` from the audit. A left-to-right short-circuit evaluator visits a shallower tree on 473 rows and uses only one operation on 93 rows. Training traces retain the complete reductions.

The [Lua adapter](scripts/loop_fuel/lua.py) instruments existing Rust-generated programs and checks both the original return value and every recorded update in pinned Lua WASM. All 2,000 pilot programs passed. A separate check matched 10,000 of 10,000 legacy Rust answers to WASM. The pilot covers table insert/remove with accumulation and plain table walks. Broader builtins, summed walks and native Rust trace emission remain in Phase 3.

**Audit boundary (cleared on `popos`).** The strict fail-closed audit on `popos` (`python scripts/audit_loop_fuel.py --root data/loop_fuel/pilot_10k_v2`) verified zero overlaps against **all** pinned evaluation bundles—including the frozen `data/eval/quick_mid_2048_v1.json` (`6493756dbe402d0b5815422fc57f8d660f5e479e1e7f48d9fed67e0e8e57b819`), `math_lua_v1`, `instructions_v1`, sealed PrOntoQA (`dev`/`test_in_range`/`test_depth`), and regenerated Lua execution splits (`val_id`/`test_ood`/`val_pairs`). The structural index covers 219 distinct BBH Boolean trees and 14,178 distinct Lua programs under identifier renaming. The cleared report (`data/loop_fuel/pilot_10k_v2/audit.json`) records `"missing": []`, `"overlaps": 0`, and **`"training_cleared": true`**.

**Artifacts.** The ignored `data/loop_fuel/pilot_10k_v2/` directory contains `train.jsonl`, `manifest.json`, `audit.json`, `reserve.jsonl` and a line-by-line record of repairs in `changes.jsonl`. The original `pilot_10k/` remains available for comparison. The reserve contains one extra eligible group for each of 83 family/template/pair allocations (131 rows total). Keep it out of training and evaluation. The v2 training file SHA-256 for this partial build is `26ffa6233acf22585d5aa78a53e64191a9e4e1162253856363f7075d3adffa84`.

#### Rebuild and verify

From the repository root, use the project Python environment, Node, the existing PrOntoQA release, the local evaluation bundles and the pinned tokenizer and WASM under `data/lua_sft/`. Create the separate Lua evaluation directory once on a fresh checkout. The Rust command writes its output directory directly.

```bash
cargo build --locked --release -p hula-synth
target/release/hula-synth --mode lua-exec --seed 20261222 --eval-per-task 1000 \
  --train-bytes 0 --out-dir data/loop_fuel/lua_eval_v1
python scripts/verify_lua_exec_wasm.py --limit 10000 --jsonl \
  data/loop_fuel/lua_eval_v1/eval/{val_id,test_ood}.jsonl
python -m pytest tests/test_loop_fuel.py
python scripts/generate_loop_fuel.py --repair-from data/loop_fuel/pilot_10k \
  --seed 20261230 --out data/loop_fuel/pilot_10k_v2
python scripts/audit_loop_fuel.py --root data/loop_fuel/pilot_10k_v2
```

The builder refuses to overwrite an existing output. For an exact local rebuild, use the pinned v1 files and a fresh output path. Without v1, omit `--repair-from` and its argument to sample a new pilot with the same quotas. To reproduce the local development run when Quick is absent, append `--allow-missing-quick` to both Python Loop-Fuel commands. This exception covers only a missing Quick file. The strict command checks the original [Quick/Mid digest](docs/results/shrew16_sft_v9_results.md) and fails on missing or altered inputs. Re-audit the existing pilot on `popos` without the exception. If Quick overlaps occur, build into a fresh directory with Quick present and rerun the strict audit.

**Pilot Stage 2 run (`trapdoor24_1B_loop_fuel_pilot5`, `2,000` steps, `22.5 min` on `popos`):** Launched from `trapdoor24_1B/ckpt_final.pt` with the generalized `LoopFuelBatchSampler` (`--kl-coeff 0.0 --phase2c-anchor-prob 0.1`, 4 static buckets `(128, 192, 288, 512)`, `25%` replay, `lf_pad_density = 74–86%`, `10.2 GiB` peak VRAM):

| Family / Benchmark (`Rb=12`) | Phase 2A (`step 500`, trace) | Phase 2B end (`step 1500`, zero-CoT) | Phase 2C `final_ema` (`step 2000`, zero-CoT) |
|---|---:|---:|---:|
| **`bool_expr_tree`** *(held-out 40 groups)* | **`80.0%`** (`80.0%` paired) | `66.7%` (`35.0%` paired) | **`73.3%`** (**`45.0%` paired**) |
| **`lua_exec_trace`** *(held-out 40 groups)* | `18.2%` (`6.7%` paired) | `36.4%` (`20.0%` paired) | **`36.4%`** (**`26.7%` paired**) |
| **`lua_exec` ID** *(60-item `val_id`)* | `36.7%` | `46.7%` | **`50.0%`** |
| **`pointer_chasing_trace`** *(held-out 40 groups)* | **`98.1%`** (`91.7%` paired) | `7.7%` (`0.0%` paired) | **`15.4%`** (`8.3%` paired) |
| **`ptr_val`** *(60-item `pointer_val`)* | **`100.0%`** | **`16.7%`** | `15.0%` |
| **`word_math_steps`** *(held-out 40 groups)* | `26.2%` | `4.8%` | **`9.5%`** *(from `0%` base)* |
| **`syllogism_multi_template`** *(40 dev / 100 `pq_dev`)* | **`96.3%`** / **`99.0%` paired** | `53.8%` / `1.0%` paired | `48.8%` / `5.0%` paired |

- **Takeaways for scaling to Phase 2–4 release (`1.2M` rows):**
  1. **Trainer & new primitives validated:** `bool_expr_tree` internalized cleanly to **`73.3%` row / `45.0%` strict counterfactual paired zero-CoT** from only 2,000 pilot rows (and `word_math_steps` lifted off `0%` to `26.2%` trace / `9.5%` zero-CoT) with zero compile thrashing and `74–86%` real token density.
  2. **10k pilot hits the diversity ceiling on binary syllogisms (`960` train pairs vs. v2's `50,000` pairs):** At `~80` pairs per template (`12` templates), the model mastered explicit traces (`99%`) in Phase 2A but lacked enough unique pairs across Phase 2B to break the 50/50 binary zero-CoT saddle (`5%` vs. v2's `98.5%`). Scaling `syllogism_multi_template` to the planned `84k` pairs (`168k` rows) and `word_math_steps`/`lua_exec_trace`/`pointer_chasing_trace` to `96k–180k` rows (Phases 2–4) is directly justified.

### 6.2 Release roadmap

| Phase | Deliverable | Scope & Verification | Est. Effort |
|---|---|---|---|
| **Phase 1** | `scripts/loop_fuel/` package + `schema.py` + `audit_loop_fuel.py` | Canonical schema, `render_icot_target`, counterfactual integrity checks, contamination gate against all 4 frozen eval bundles, unit tests | Small |
| **Phase 2** | Primitive B + C builders (`syllogism_multi_template`, `entity_tracking_swaps`, `pointer_chasing_trace`, `bool_expr_tree`, `order_constraints`) | Multi-template rules (12 templates, hard 3-hop ceiling), 1-edit counterfactual twins, 100% solver verified | Medium |
| **Phase 3** | Primitive A builders (`lua_exec_trace` in Rust `hula-synth`, `word_math_steps`, `state_automata`) | Add `--emit-trace` to `crates/hula-synth/src/lua_exec.rs` + `10k/10k` `lua.wasm` parity + 15-template word math solver | Medium |
| **Phase 4** | Primitive D builders (`lua_plan_to_code`, `code_trace_to_output`) | Plan-annotated Lua functions verified in `lua.wasm` + strict zero-overlap check vs MBPP-Lua & HumanEval-Lua | Medium |
| **Phase 5** | Generalize the Stage 2 sampler and evaluation | Pair-safe batches, v2 settings, replay, per-family trace metrics and a short Phase 2A check | Medium |
| **Phase 6** | Controlled experiments | Run Stage 2 from `ckpt_final.pt` first against base and v2. Then branch a separate 200M-token cooldown from `ckpt_stable.pt` and measure its incremental effect on the same suites. | Measure on `popos` |

---

## 7. Success Criteria (Zero-CoT Target Scorecard on `trapdoor24`)

Every target below is measured under **strict zero-CoT asymmetric decoding** (`R_burrow=0` prefill → `R_burrow ∈ {12, 16}` strike, `12.0 MiB` flat KV cache). Targets have been recalibrated upward after Stage 2 v2 surpassed all v0.1 PrOntoQA targets on its first try:

| Benchmark | `trapdoor24_1B` Base | Stage 2 v1 (`2B end`) | **Stage 2 v2 (`final_ema`)** | **`hula_loop_fuel_v1` Target** |
|---|---:|---:|---:|---:|
| **PrOntoQA `dev` paired** *(unseen families + `Each`)* | 0.0% | 72.0% | **98.5%** (`100/100/95.6%`) | **≥ 98%** |
| **PrOntoQA `test_in_range` paired** *(unseen `If someone...`)* | 0.0% | 0.0% | **87.5%** (`98.5/93.1/69.4%`) | **≥ 90%** |
| **PrOntoQA `test_depth` paired** *(4–5 hop OOD depth!)* | 0.0% | 0.0% | **21.5%** (`4h 33.7%`, `5h 8.3%`) | **≥ 35%** (`4h ≥ 50%`, `5h ≥ 20%`) |
| **`lua_exec` ID (`240` stratified)** | 60.4% | 59.6% | 55.4% | **≥ 70%** (`local_state ≥ 50%`) |
| **`lua_exec` OOD `D4` (`240` stratified)** | 18.3% | 17.9% | 15.8% | **≥ 30%** |
| **`Quick` `synth/id` / `synth/ood`** | 28.0% / 10.0% | 14.0% / 2.0% | **32.0% / 14.0%** | **≥ 38% / ≥ 20%** |
| **`Quick` `pointer_grid` / `python` `test_frac`** | 5.0% / 10.7% | — / 10.7% | — / **17.9%** | **≥ 25% / ≥ 25%** |
| **`Quick` `bAbI` `answer_loss` (↓) / `BLiMP`** | 5.24 / 89.1% | 3.52 / — | **3.80** / — | **≤ 3.0 / ≥ 87%** |
| **`math_lua_v1` `BBH` strict / ranked** | 0.3% / 42.7% | — | — | **≥ 25% strict / ≥ 48% ranked** |
| **`math_lua_v1` `MBPP-Lua` strict `pass@1`** | 0.0% (`33%` valid) | — | — | **≥ 5% `pass@1`** (`≥ 50%` valid) |
| **`math_lua_v1` `diagnostics` (`sum2`/`swap1`/`lua_expr`)** | 0 / 96 | — | — | **≥ 25 / 96** |
