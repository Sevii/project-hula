# Loop-Fuel v2 dataset expansion

**Proposal.** Expand the frozen [1.2M-row release](docs/results/loop_fuel_release_v1_exp6a_results.md) to **1.4M supervised training rows**. Start with a 12,618-row pilot drawn from the proposed 200,000-row addition. Package harder Lua and mazes separately so each can be audited and used independently. All new sizes are targets pending the pilot.

The deliverable is a versioned corpus with reproducible generators, private grading data, blind evaluation inputs, an overlap report and verified exports. Model training, sampling weights, optimizer schedules and reinforcement learning are outside this plan.

## 1. What to build

| New training family | Pilot rows | Release rows | What earns a row |
| --- | ---: | ---: | --- |
| `lua_exec_composed` | 4,800 | 96,000 | Execute a program that combines stateful operations |
| `lua_expr_tree` | 400 | 8,000 | Evaluate a branched Lua expression with 5–10 executed operators |
| `lua_synth_composed` | 1,200 | 24,000 | Implement a specification combining two or more operations |
| `lua_repair` | 1,200 | 24,000 | Fix an executable, demonstrably wrong implementation of that specification |
| **General Lua subtotal** | **7,600** | **152,000** | **24,000 release specifications shared by synthesis and repair** |
| `maze_navigation` | 1,200 | 12,000 | Answer the original [Maze Loop Fuel](maze_loop_fuel/README.md) prompt with one direction |
| `maze_trace` | 1,200 | 12,000 | Follow the explicit trace instruction, then give the move |
| `maze_execute` | 1,200 | 12,000 | Run the same Lua history query on both twins |
| `maze_synth` | 162 | 1,000 | Write a history query or movement rule |
| `maze_repair` | 162 | 1,000 | Repair the corresponding faulty rule |
| `maze_select` | 1,094 | 10,000 | Pick the unique winning strategy on each twin |
| **Maze subtotal** | **5,018** | **48,000** | **600 pilot pairs, scaling to 6,000 source pairs** |
| **Net addition** | **12,618** | **200,000** | **The pilot is a subset of the release** |

Count a twin group as two rows. The release addition has 47,000 twin groups and 106,000 singles, or 153,000 JSONL groups. Of the 48,000 maze rows, 14,000 also exercise Lua. Count them once under mazes. Validation, tests, reserve candidates, program fixtures, reward boards and the optional rollout extension are outside these totals.

**Why these tasks.** In the [matched pretraining runs](docs/results/kestrel25_1b_v2_results.md), Mantis-Turbo solved 138/200 familiar Lua programs and 35/200 deeper ones. Kestrel solved 113/200 and 31/200. In [Experiment 6A](docs/results/loop_fuel_release_v1_exp6a_results.md), Trapdoor passed 200/200 internal synthesis tasks and 1/100 MBPP-Lua tasks. These results motivate separate challenges for sustained execution and implementing unfamiliar combinations of rules.

## 2. Harder Lua

### Execution and expressions

Keep the [v1 Rust generator](crates/hula-synth/src/lua_exec.rs), its random stream and the [D1–D3 adapter](scripts/loop_fuel/lua.py) unchanged. Add a separate generator mode with a small typed program representation, an independent reference interpreter and a Lua renderer. The existing line-based trace instrumenter assumes specific program shapes and caps program length.

Use the same quota for each cell below. Within each cell put half the rows in answer-changing pairs and half in singles. That gives 2,000 pairs and 4,000 singles per release cell. The pilot uses 100 pairs and 200 singles per cell.

| Program composition | 6–8 updates | 9–12 updates | 13–16 updates |
| --- | ---: | ---: | ---: |
| State updates with branching, shadowing and Lua truthiness | 8,000 | 8,000 | 8,000 |
| Table walks with conditional accumulation or mutation | 8,000 | 8,000 | 8,000 |
| Bounded loops with local helper calls and dependent results | 8,000 | 8,000 | 8,000 |
| String or sequence transforms followed by a search or reduction | 8,000 | 8,000 | 8,000 |

**Worked pair from the 9–12 column.** Change the initial `p` from 1 to 2. The pointer walk determines which branch contributes to the sum. Both programs execute six iterations and twelve state updates.

```lua
local link = {3, 4, 2, 1}
local p, s = 1, 0
for i = 1, 6 do
  p = link[p]
  if p % 2 == 0 then s = s + p else s = s + 1 end
end
return s
```

| Initial pointer | Pointer after each iteration | Running sum | Answer |
| ---: | --- | --- | ---: |
| 1 | 3, 2, 4, 1, 3, 2 | 1, 3, 7, 8, 9, 11 | 11 |
| 2 | 4, 1, 3, 2, 4, 1 | 4, 5, 6, 8, 12, 13 | 13 |

The raw and instrumented programs matched the independent calculation in [pinned Lua WASM](scripts/verify_lua_exec_wasm.py). With the `Output:` frame, the full rows used 127 and 128 tokens including EOS. The difference stayed within one token across all 13 trace renderings. Keep this example as a regression fixture outside the release.

**Generation rules**

* **Measure actual work.** Count executed writes to tracked state, including table mutations. Exclude initialization, loop counters, logging and return framing. Record iterations, helper calls, branch outcomes, maximum nesting, live writes and longest dependency chain separately. Trace length is a rendering property. Require at least two constructs to influence the return value and at least 75% of counted writes on its dynamic dependency path. Reject padding, dead branches used to claim difficulty, unbounded loops, undefined iteration order and unsafe numeric ranges.
* **Test sensitivity.** Change one literal, threshold or table edge. Require identical templates, equal executed depth and trace length, and different verified answers. Keep the existing word and token tolerances at every drop point. Include cases where an early edit matters only after several iterations. Report how far the edit is from the return.
* **Grow expression depth separately.** The [current builder](scripts/loop_fuel/code_plan.py) uses 2–4 arithmetic operations. Split the new Lua-only rows evenly across 5–7 and 8–10 executed operators. Include left and right subtrees, precedence, signed floor division, modulo and short-circuit selection. Record actual visited nodes. Reject zero divisors and out-of-range results. Keep Python expression data unchanged.
* **Replay from disk.** Recompute answers and compact state traces independently. Run both raw and instrumented Lua in the pinned Lua 5.4 WASM runtime and compare every emitted state, the final result and the declared difficulty. Include negative tests for a wrong intermediate state with a correct final result.

### Synthesis and repair

Build 24,000 distinct executable contracts, 6,000 in each of four groups. Start with 300 per group in the pilot.

| Group | Example contract | Fault to catch |
| --- | --- | --- |
| Filter and reduce | Sum the first three positive values at even indices | Apply the limit before filtering |
| Running state | Return the earliest index of the largest prefix sum | Replace the earliest tie with the last |
| Tables and order | Return key counts in order of first appearance | Reset a count when a key recurs |
| String or sequence scanning | Count non-overlapping matches after trimming a prefix | Advance one character after a match |

Define the input domain, tie policy, empty case, return type and mutation policy before rendering a prompt. Derive one synthesis row and one repair row from each contract. Both target the correct function body including the closing `end`. The repair prompt supplies a runnable mutant. Keep its tests private.

Require a distinct canonical contract and reject renamed copies. Use a fixed, typed probe bank to detect equivalent behavior within each input domain. Find a distinguishing case or merge the contracts. Track skeleton counts and the largest share of any one skeleton. New names, comments and prompt wrappers earn no additional contracts.

For every contract, compare the reference Lua implementation to an independent Python oracle on at least 20 distinct valid inputs with multiple outputs. Cover boundaries, ties, repeated values and empty inputs where defined. Require the injected bug to fail on at least two training fixtures or five held-out fixtures. Check plausible neighboring rules as well as the injected bug. A different correct implementation must pass. If coverage or diversity runs short, report the deficient cell and add semantics before increasing volume.

### Preserve the meaning of the tests

Freeze all three files under `data/loop_fuel/lua_eval_v1/eval/` and the original D4 generation recipes. Never sample them for training. The new compositions overlap the old 9–14 operation range. For v2 consumers, label old D4 as a **legacy transfer comparison**. It can no longer establish unseen depth on its own.

Create these blind sets first, with disjoint program instances and specification IDs. Keep every variant and its mutants in the same split. Pin sorted manifests before generating training rows.

| New split | Execution | Expressions | Synthesis and repair | Purpose |
| --- | ---: | ---: | ---: | --- |
| `val` | 1,200 | 200 | 300 specs × 2 | Familiar constructs, new inputs and contracts |
| `test_depth` | 1,200 | 200 | — | 17–20 live-state updates or 11–14 executed expression operators, familiar recipes |
| `test_composition` | 1,200 | 200 | 300 specs × 2 | Unseen combinations at training depths |

For the depth set, use the same executed-write counter as training and require at least 17 writes that affect the result. Hold out whole recipe combinations for composition tests, including alternate renderings. Keep individual ingredients represented in training. Balance execution across the four groups and retain the 50% paired row share. Report answer distributions and lengths by cell so difficulty can be separated from output size.

## 3. Integrate Maze Loop Fuel and Maze Reuse v1

### One set of histories, six supervised views

Use the [audited pilot](maze_loop_fuel/corpus.py) for boards, histories, labels and compact traces. Use [Maze Reuse v1](maze_loop_fuel/reuse/README.md) for the six views and their grading rules. Every one of the 1,200 Reuse direct prompts and answers matches its original pilot row. Map those direct records to `maze_navigation` by source ID. Keep both original IDs in the lineage index. This yields **5,018 pilot rows**, including 3,818 additional views beyond the 1,200 navigation rows.

The pilot should reproduce the original supervised prompts and rendered targets byte for byte. Preserve the original navigation trace as reference metadata. Emit it as a training target only when the prompt explicitly asks for it. Keep the seventh use, playing a Lua policy, as a private training-only board roster. Rewards and hidden state never enter supervised text.

### Clean the source pairs before scaling

The [Reuse sampler](maze_loop_fuel/reuse/positions.py) protects goal-relative histories for its 600 pairs. Extending it to every pilot row without that check would expose some validation histories. A distinct layout can produce the same Lua input.

**Local preflight.** The source files matched both manifests, the parent link and the frozen tokenizer. The pilot train hash begins `6c7c0670df5d` and the Reuse manifest hash begins `f5e3fc6cd492`. The following inventory can be reproduced from those builds.

1. For each original prompt, reconstruct the chronological list of `[x−goal_x, y−goal_y, N, E, S, W]` rows exactly as in [the Lua input renderer](maze_loop_fuel/reuse/programs.py). Hash the entire list. The 12,000 training positions yield 11,032 distinct hashes.
2. Reserve the hashes of all 600 validation, 300 long-delay and 100 irrelevant-change positions. **72 distinct training hashes also occur in validation**, affecting 352 rows across 220 pairs. No training hash matched long-delay or control. These are projected-history matches, independent of the layout audit.
3. Admit all 600 Reuse training pairs first. They have 1,200 distinct histories and no held-out match. Scan the remaining pilot groups once in original file order. Accept a pair only if both histories are new. This keeps another 4,770 pairs. The 630 rejected pairs include the 220 held-out collisions.

| Source task | Original pairs | Keep | Replace with fresh pairs |
| --- | ---: | ---: | ---: |
| Forced exit | 500 | 283 | 217 |
| Visible goal | 500 | 135 | 365 |
| Memory, delay 2 or 4 | 3,000 | 2,952 | 25 at delay 2 and 23 at delay 4 |
| Backtracking | 1,600 | 1,600 | 0 |
| Nested backtracking | 400 | 400 | 0 |
| **Total** | **6,000** | **5,370** | **630** |

An in-memory capacity check using [the existing candidate generator](maze_loop_fuel/layouts.py), seed `20261228`, sorted task/depth order, the train partition and unique layouts and histories found all 630 replacements. Visible goals took 10,288 candidate draws for 365 pairs. This estimates supply only. The build still needs to verify the final prompts, labels, token limits, endpoint exclusions and shared contamination checks. Continue the deterministic stream for any additional rejects.

Freeze the original held-out layouts and the first 128 [fresh boards](maze_loop_fuel/evaluate.py) against the original pilot before making replacements. Reserve Tiny MazeEval, the demo boards, all original pilot layouts and all prior replacement layouts when generating new ones. Use `layout_id` across rotations, reflections and endpoint changes. Permit the shared layout of twins within a source pair. Keep each source pair with all its views, fixtures and replay data in one split.

### Expand each view

| View | Expansion rule and acceptance test |
| --- | --- |
| Navigation and trace | Use both on all 6,000 pairs. Derive the direction from visible history alone. Replay moves and independently check hidden route agreement, visit limits, shared suffixes, task depth and the finished branches in the trace. Reject ambiguous moves. |
| Execute Lua | Use one identical program on both histories, chosen independently of the answers. Compare Python and Lua on each input. Keep pairs even when the integer stays the same. Of the 600 pilot pairs, **436 have equal outputs and 164 change**. Report both groups separately. |
| Write and repair Lua | Preserve the 90 query and 72 movement specifications. Grow to 600 queries and 400 movement rules by combining operations such as counting since the last junction, filtering first visits, choosing among fresh exits and breaking ties by visible distance. Add 510 and 328 new contracts respectively. Test each on real histories from its own split. |
| Select strategy | Preserve the original 547 eligible pairs. Select another 4,453 eligible pairs by deterministic, stratified sampling. Run both opening orders on both histories with the same continuation. Require one winner per side, agreement with the observable direction and no return to the starting junction before success. Exclude forced exits and ties from this view alone. |

Never move the held-out Reuse predicates, direction orders or their variants into training, including inside execution snippets and repair prompts. Allocate fresh rule combinations to validation before filling training. Require every training position to appear in both a query suite and a movement suite. Specifications link to many source positions through a private fixture index. They create one row per task and contract, regardless of the number of fixtures.

### Strengthen grading without rewriting v1

Keep all **4,052 original Reuse questions** in their original splits, with 2,454 validation, 1,200 long-delay and 398 control questions. The original 1,000 navigation holdouts underlie those questions. Count each source pair once when measuring independent coverage. Long-delay and control stay navigation, trace, execution and selection tests. Add a separate blind set of 100 new maze contracts, 60 queries and 40 movement rules, with both synthesis and repair, using held-out fixtures only.

The local private diagnostic `maze_loop_fuel/outputs/reuse_v1_grader_audit.json` matches the Reuse manifest. It reports **23 of 54 validation specifications** accepting a different generated rule, including 18 accepting a training rule. An independent comparison against all other generated rules of the same type reproduced 46 incorrect matches. In a local WASM replay, the 30 proposed additional fixtures rejected all 46 alternatives and all 54 references still passed. This check covers the current rule bank. The original grader and data are unchanged.

Build a separately versioned v2 grader. Reproduce the rule comparison from the generator, regenerate the distinguishing fixtures from validation histories and replay them in WASM. Require every reference to pass and all 46 known wrong matches to fail. Repeat the comparison for the expanded bank against competing rules of the same type. Where two rules cannot be distinguished on valid inputs, merge or quarantine the ambiguous contract. Keep legacy scores reproducible. Publish only aggregate counts. Keys, tests, boards, program IDs and pair links stay private. Each blind question runs in an independent context because an execution question can contain another task's solution.

### Separate extension for full episodes

After the core audit, package [the rollout generator](maze_loop_fuel/rollout.py) as an optional train-only supplement. Target 16,000 general DFS and recovery decisions and 12,000 hard-fork decisions. Keep these streams separate because [the maze results](docs/results/mantis_turbo_maze_results.md) show different behavior on repeated forks and long delays. Preserve complete episode IDs, board seeds, actual versus recommended actions, stopping reasons and history prefixes. Exclude every core and reserved layout, then exclude general rollout boards from the hard-fork stream. Replay with wall-hit semantics and check projected holdout histories. Bound the full rendered row at 1,024 tokens, never cut a history, and report actual totals at episode boundaries.

## 4. Data contracts and exports

Keep [v1 validation](scripts/loop_fuel/schema.py) strict. Give v2 an explicit family registry and dispatch validation by rendering policy and pair relationship. The v1 validator assumes nonempty traces and different answers on every twin. Both assumptions would reject valid Reuse rows.

| Contract | Required behavior |
| --- | --- |
| `droppable` | General Lua execution, expressions and synthesis. Each compact trace step is 2–6 tokenizer tokens. Check all drop counts, strict shortening and exact answer parity at full removal. |
| `required_trace` | Only `maze_trace`. Preserve the explicit trace and final direction in every export. |
| `direct` | Navigation, maze execution, strategy selection, maze synthesis and both repair families. Emit only the answer. Allow an empty training trace and retain any audit trace privately. |
| `flip`, `same`, `observed` | Require changed answers for counterfactual Lua and changed decisions for navigation, trace and strategy training pairs. Require unchanged decisions on irrelevant-change controls. For maze execution, derive the relation from independent program replay. Preserve both twins regardless of result. |

* **Identity.** Retain the v1 group envelope. Hash canonical row content including split and version, then derive the task pair ID from its members. Keep immutable original IDs, source pair, history hash, layout, recipe, spec, mutant, verifier version, difficulty counters and private fixture references in a lineage index. A task pair ID identifies one view. A source pair ID connects views. Use split-independent content keys for deduplication.
* **Lengths.** Use the frozen 8k tokenizer and count segmented prompt, rendered trace, answer and EOS. Cap every new core row at 512 tokens, including repair prompts. Bucket twins by the longer side. Preserve prompt parity and check widths within two tokens at every permitted rendering. Never truncate, silently discard one side or invent intermediate steps to satisfy a validator.
* **Exclusions.** Extend [the shared checks](scripts/loop_fuel/overlap.py) to all new Lua fragments, including prompt code, corrected bodies, faulty bodies and helper definitions. Retain the pinned Quick/Mid, Math/Lua, instructions, PrOntoQA, 558 reference bodies and 14,178 canonical Lua evaluation programs. Check against v1 train, validation and reserves, plus all new held-out sources. Use a scope-aware Lua normalizer for new syntax alongside the old signatures. Compare maze layouts, projected histories and task content separately from fixed MazeEval instructions. Document intentional shared scaffolding. Keep the existing external overlap checks intact.
* **Packaging.** Write a new `data/loop_fuel/release_v2/` directory with a manifest referencing the exact v1 hashes, separate `lua/` and `maze/` training groups, a lineage index, blind `eval/<suite>/questions.jsonl`, restricted grader sidecars, count and token reports, and `audit.json`. Preserve the v1 files and original maze outputs. Export a combined training stream only after the three components pass the joint audit.
* **Packing.** Update [the packer](scripts/pack_loop_fuel_shards.py) through a v2 profile. It currently flattens and shuffles individual sides and renders only math with a trace. Respect the new policies, preserve v1 math, and keep twins and related views of the same history or contract out of one causal context. Retain a block-to-row index, role masks and 2,049-token stride. Decode and compare every packed document to its intended rendering. Pack training rows only. Keep blind questions and private grader data outside the shard tree.

**Volume estimate.** Scaling the six measured Reuse family means to the proposed row counts gives about 12.9M maze tokens including EOS before padding. The estimate assumes similar program lengths. For Lua, budget roughly 30.0M full-trace tokens using provisional means of 180, 65, 200 and 310 tokens per execution, expression, synthesis and repair row respectively. Replace both estimates with pilot measurements before scaling. Report full, direct where allowed, answer-only and padded counts by family, tier and split, plus p50, p95, maximum length and rejection rates. Row share alone understates the cost of long maze histories.

## 5. Build order and release gates

| Step | Work | Evidence required to advance |
| --- | --- | --- |
| 1. Freeze inputs | Pin the [v1 release](LOOP_FUEL_DATA_PLAN.md), tokenizer, WASM runtime, generators, source manifests, evaluation sets and seeds. Reserve held-out groups first. | Source checksums match. Reproduce the 5,370 retained pairs, 600 Reuse parents and 1,200 direct aliases. |
| 2. Implement new profiles | Extend [generation](scripts/generate_loop_fuel.py), [disk replay](scripts/audit_loop_fuel.py) and [Reuse construction](maze_loop_fuel/reuse/build.py) with isolated v2 adapters. | Unit tests reject a half-pair, mislabeled control, leaked rotated layout, translated duplicate history, held-out mutant, padded difficulty and a stripped required trace. Existing v1 fixtures still pass. |
| 3. Build the pilot twice | Generate the 7,600 Lua rows and import all six Reuse views. Rebuild in a fresh directory from the same pins. | Identical content hashes, 12,618 rows, all family quotas met, all references and traces replayed, all known wrong rules rejected by the new grader. Publish the capacity and token report. |
| 4. Scale each component | Freeze pilot IDs. Add 144,400 Lua and 42,982 maze rows. Fill the 630 source gaps and expand views only after source verification. | Exact quotas, 6,000 clean source pairs and 25,000 distinct programming contracts across both components. No unfilled cells or duplicate filler. |
| 5. Independently audit and export | Read the final files from disk, rebuild the overlap indexes, run all verifiers and round-trip the packed export. Write to a fresh staging directory and publish atomically. | 200,000 added rows, 153,000 added groups, 1,400,000 combined training rows, zero unexplained overlaps, zero missing inputs, zero replay or packing discrepancies. Only then set `training_cleared: true`. |

**First implementation milestone.** Reproduce the 600-pair Reuse import and the collision inventory, then build one 400-row execution cell with raw and instrumented replay. These checks exercise the two highest-risk changes before the larger generators are built. The local workspace has both maze builds and the Lua evaluation files. The full `release_v1` directory and `data/eval/quick_mid_2048_v1.json` are absent here. Run the joint clearance on the host with those pinned inputs. Local inventory and capacity checks alone provide no release clearance.
