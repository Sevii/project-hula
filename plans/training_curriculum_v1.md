# Hula training curriculum v1

**Proposal for the Mantis 50M models.** Keep the 1B base checkpoints fixed for the first experiments. Teach each skill with checked examples, then measure how much the model gains from acting in the environment. Start with Raptor on mazes, Prime on answer selection and Raptor on SQLite.

| Stage and name | What produces the training signal | Output |
|---|---|---|
| 1 · `pretrain_v1` · Foundation | Predict tokens in a fixed mixture of text, code and structured data | Raw base weights and a resumable training state |
| 2 · `sft_v1` · Verified demonstrations | Predict an answer, action or turn supplied by a solver or reviewed example | A supervised checkpoint for each experiment, including a combined model |
| 3 · `sandbox_v1` · Live sandbox post-training | The model acts, the environment changes or returns evidence, and the outcome determines the update | A policy checkpoint, replayable episodes and a comparison with its SFT parent |

A recorded SQL session or an expert maze route belongs in SFT, even if a real worker produced it. In the sandbox stage the **current model** chooses the query or move and must handle the result. Running the same environment with updates disabled is evaluation.

The [planning catalog](training_curriculum_v1.yaml) lists stage versions, suite membership, parent checkpoints and proposed budgets. It is separate from queue manifests. The thresholds below are pilot decisions to register before training. No new recipe has passed them yet.

The [implementation report](../docs/results/training_curriculum_v1.md) records the current pilots, results and remaining comparisons. The [audit](../docs/audits/training_curriculum_v1.json) pins the checkpoint and dataset hashes.

## First experiments

| Order | Run | What it decides |
|---|---|---|
| 1 | `sft_v1/maze` → `sandbox_v1/maze` | Does practicing full routes create enough successful play for RL to help? |
| 2 | `sft_v1/choices` | Does the answer follow the object when labels move or the deciding fact changes? |
| 3 | `sft_v1/tools` → `sandbox_v1/tools` | Can the model discover a schema, run a query, read the result and stop? Test SQLite first, then Lua and Bash on the same kinds of problems. |
| 4 | `sft_v1/mixed` → `sandbox_v1/mixed` | Can one model retain the individual skills? Introduce other Arcade games and dialogue one suite at a time. |
| 5 | Matched 100M pretraining pilots | Does better source data reduce the supervised practice needed to reach the same performance? |

Keep the experiments independent. For the combined run, rebuild the mix from the selected **data recipes** on one reasoning checkpoint. Do not merge the specialist weights. Budget the first desktop session for a single experiment. Measure tokens, peak memory, worker time and useful updates per minute before committing to the next size.

## 1. Pre-training · `pretrain_v1`

Use the [Mantis-50M data recipe](../models/mantis50/data.py) and [continuation schedule](../models/mantis50/continuation.py). The 100M pilot is included in the 1B total. Keep the 8,192-token vocabulary and 2,048-position rows. Register each existing raw 1B checkpoint by digest. Preserve its EMA separately.

| Suite | Data to keep | Quality check |
|---|---|---|
| `text_code_v1` | Prose, science, FineMath, general code, Lua source and documentation | Deduplicate before packing. Report source coverage, repeated documents and validation loss per domain. |
| `reasoning_v1` | PrOntoQA, synthetic tasks, Loop Fuel and worked reasoning | Group related proofs and variants. Report depth, template, trace length and answer distribution. |
| `lua_code_v1` | Executable programs and pairs with changed outputs | Verify execution, group renamed programs, keep deeper programs for transfer. |

**Release check.** Replay the actual loader from the pinned shard manifest. Account for scheduled positions, valid targets, padding, repeat exposures and effective loss weight per domain. Check both stable and cooldown phases, including domains smaller than one batch per update. Test resume against the uninterrupted next batches. Record overlap with later training stages separately from evaluation leakage. Some Loop Fuel material already appears in pretraining.

**Proposed `pretrain_v2` comparison.** In a fresh 100M Raptor pilot replace two percentage points of `synth` in both phases with one point of varied table, log and schema descriptions and one point of state transitions with independently checked outcomes. Use new training families. Keep total positions, initialization, depth, optimizer, tokenizer and cooldown fixed against a fresh v1 pilot. Compare the same short SFT learning curves at 0, 25, 50 and 100% of the budget. Advance to 1B only if the change improves held-out task performance at equal supervision without a retention failure. Test longer training separately.

## 2. SFT · `sft_v1`

### Reuse a common reasoning checkpoint

Register the [Loop Fuel Path A](../scripts/run_loop_fuel_release.py) EMA at update 10,000 as `sft_v1/reasoning` for each model. This is supervised reasoning practice with replay. Preserve compact math workings and the existing progressive removal of other intermediate steps for the control. Check scores with and without workings. If a skill deteriorates, test a slower transition for that family alone.

Keep the original [M5](../scripts/build_m5_sft_mix.py) run as a historical control. Its 6,600 rows taught answer syntax, while all three models lost [paired Lua accuracy](../docs/results/mantis50_1b_design_comparison.md). The maze experiment alone starts from **Raptor M5 EMA, step 413**, to connect directly to the failed RL pilot. It never starts from the failed RL child.

### Maze demonstrations and matched controls

The [Turbo experiment](../docs/results/mantis_turbo_maze_results.md) reached 289/300 paired decisions but only 1/36 complete fresh games after paired practice. Training on complete routes raised solves to 34/36. The [Raptor M5 pilot](../docs/results/mantis_raptor_1b_m5_maze_rl_pilot_v1.md) reached the goal in 0/120 sampled full games during direct RL. These are separate models and experiments.

1. **Pairs.** Use the [direct arm](../maze_loop_fuel/train.py) for 1,000 updates. The 6,000 training pairs supply 12,000 decisions. Keep the other Loop Fuel batches and pretraining replay. Save and evaluate the paired checkpoint.
2. **Routes.** Use the [rollout trainer](../maze_loop_fuel/rollout.py) for another 1,000 updates on [maze_rollouts_v3](../docs/reviews/maze_rollouts_v3.md). Its 16,000 decisions cover 746 complete routes, including backtracking and recovery after a blocked move. Alternate 20-row route and pair batches alongside two general batches and one replay batch. This draws 10,000 route rows and 10,000 paired rows. Log distinct boards, complete routes and consumed rows separately.
3. **Controls.** From the paired checkpoint run a second 1,000-update arm replacing route slots with paired practice. Match the optimizer and replay. Compare with the frozen M5 parent and, if the warm-up works, an equal-budget general continuation. Evaluate all arms on the same unseen development layouts. Preserve the warmed SFT parent for the live comparison.
4. **Recovery.** From the same route EMA compare two 300-update continuations. In one, replace half the maze slots with [adjacent goals, revisited forks and delayed histories](../maze_loop_fuel/recovery.py). In the other, continue routes and pairs. Measure both moves correct on adjacent-goal families and memory pairs alongside game completion, retention and cost. After training on delays 6 and 8, use delays 10 and 12 for transfer. Keep the older long set as a regression check.

Train on the action the teacher should take at the current observation. An injected mistake belongs in the history with its loss masked. The teacher can use visible passages and prior observations. Hidden paths are for verification.

### Answer selection

For Prime, hold the 5,400 other M5 rows fixed. Keep the same shuffle, 16-row batch, one epoch and 413 updates. Replace only the 600 ordering and 600 tracking targets. Compare original M5, independent balanced three-choice examples, and paired examples. The independent arm controls for the change from mixed option counts.

For each task generate 100 families × two facts with different correct objects × three cyclic option orders. This produces 600 rows with exactly 200 correct answers per letter. Verify the object with a separate solver before mapping it to a letter. Match templates, difficulty and label counts across the two new arms. Report the number of independent families since repeated views reduce diversity.

On new development families test **all six orders**, direct object answers, alternate labels, a decisive edit and an irrelevant edit. Compare with an options-only prompt. Record the letter logits after the common prefix, full-answer probabilities, valid output rate and the fraction correct in all six orders. Use the existing [permutation scorer](../shared/evaluation/math_lua/report.py) for the pilot regression check. A constant letter scores 400/1,200 on that roster. Keep the confirmation split sealed.

### Tool demonstrations

Generate 200 new training investigations, each with a base case, an answer-changing edit and a harmless edit. Render each through SQLite, Lua and Bash for **1,800 episodes**. Start with a one-table lookup. Add discovery, filtering, aggregation, joins, multi-file logs and recovery from empty or failed requests. Reserve different schemas, filenames and query structures for transfer. Never regenerate the [context trial](context_trial.md) as training data.

For example, a user asks how many blue parts are in warehouse 7. First demonstrate a query against `sqlite_schema`. Once the worker returns the table definition, the next two assistant turns might be:

```text
Assistant
RUN
SELECT SUM(qty) FROM stock WHERE warehouse=7 AND color='blue'
Tool
ok
| {"columns":["SUM(qty)"],"rows":[[14]],"truncated":false}
Assistant
FINAL
14
```

The worker must produce the actual observation for every saved example. Change a matching quantity so the answer becomes 17, then separately change an unrelated warehouse so it stays 14. The user request and query can stay identical. Train the final response to depend on the returned rows. Independently compute the expected answer from the source records.

Use one training row per target turn. Reconstruct the exact [runner prefix](../shared/evaluation/context/runner.py) and preserve tool output as masked context. Supervise the current assistant body including the header and EOS. Mask prior turns, tool observations, padding and deliberately injected errors. For single-key actions match the live policy's action set and decision position. Check token-for-token agreement between training and inference on a saved sample per interface. The [generic chat formatter](../shared/posttrain/format.py) accepts alternating user and assistant roles, so tool transcripts need a dedicated adapter.

### Arcade, reading and dialogue demonstrations

For Arcade, [score actions](../arcade/chance/assessment.py) from public information. Start with two Orchard scenarios that differ only in the familiar yield and have opposite optimal openings. Include later turns where evidence changes the choice. Accept tied optima by maximizing their combined probability. Exclude forced moves from decision loss. Keep the original key mapping for the baseline and test a remapped interface separately. For Expedition include return trips with cargo, even after a poor initial move. For puzzles verify that each proposed move still permits a win within budget.

For reading, create matched triples at increasing evidence distances. Ask for the value directly and by letter in separate prompts. For dialogue, supervise valid branches through completion, including an explicit correction and a later question about the corrected fact. Measure the first choice, the last response given a correct history and the entire live interaction separately.

### Combined SFT candidate

Once the specialist comparisons are useful, run a 4,800-row build and training smoke test before a 48,000-row pass. The [catalog](training_curriculum_v1.yaml) gives exact allocations. A row is one supervised decision or response, so a ten-turn demonstration can supply ten rows. Draw whole families into a split first, then sample within that split. Keep every variant needed for paired supervision together.

| Suite group | Target rows | Progression |
|---|---:|---|
| Reasoning and Lua code | 14,400 | Replay short and deep rules, pointer chains, compact math, Lua truthiness, loops and executable functions |
| Choices | 7,200 | Object answers, changed facts and rotated labels |
| Maze | 7,200 | Paired histories, complete routes, recovery |
| Arcade chance, puzzles and Expedition | 4,800 | One decision, short games, planning and returning with cargo |
| SQLite, Lua files and Bash | 10,800 | 3,600 turns per interface, from a valid first command through a final answer |
| Reading and dialogue | 3,600 | Evidence lookup, corrections, remembering a branch and stopping |

Use one third of the presentations for short tasks, one third for complete sequences and one third for varied wording, longer horizons and recovery. Keep the 30% reasoning and Lua replay share throughout. Log per-suite supervised tokens, decision counts and actual loss shares. Compare per-response average loss against the current token-weighted baseline if long code answers dominate. Never fill a shortfall by silently repeating examples. Save intermediate checkpoints at each boundary and measure earlier skills again.

## 3. Live post-training · `sandbox_v1`

Use a fresh environment per episode. The model receives only the current public observation or transcript. Execute the sampled action, append the observed result, and continue until termination or the budget expires. No reference correction enters the live transcript. Reconstruct each trajectory for training and verify the sampled action probabilities before applying gradients.

| Suite | Live environment and progression | Primary outcome |
|---|---|---|
| `maze_v1` | [MazeEnv](../maze_loop_fuel/rl/README.md), resumed histories and complete 4×4 to 6×6 games with all four moves available | Full solves. Report walls, loops, efficiency and both paired decisions separately. |
| `arcade_chance_v1` | [Two Orchards and Scout’s Fee](../arcade/chance/README.md) first, then Lantern, Ferry, Beacon and Towers | Native return averaged over worlds. Check expected regret and changed decisions, accepting tied optimal actions. |
| `arcade_puzzles_v1` | [ArcadeEnv](../arcade/rl/README.md), Shell Shuffle and Number Forge before Switchyard, Crate Escape and Codebreaker | Wins within the move budget on generated scenarios. Build train generators and solver checks before enabling each game. |
| `expedition_v1` | [Expedition](../arcade/rl/ROUTES.md), short return trips before longer routes | Banked supplies after fees. Track empty returns and failures to get home. |
| `sqlite_v1` | Fresh [SQLite worker](../shared/evaluation/context/worker/database.py), one read-only query per call | Correct final answer. Separately score successful queries and whether answers track changed rows. |
| `lua_files_v1` and `bash_v1` | [Isolated workers](../shared/evaluation/context/sandbox.py) over the same source records as SQL | Correct final answer, broken down by interface and investigation. |
| `dialogue_v1` | Deterministic user simulator, branch selection, edits and retry | Resolve every required turn. Score final-only accuracy separately. |

**Tool contract.** Preserve `RUN` or `FINAL` on its own line, body on the next line and EOS. Use the existing 2,028-position context budget, eight action attempts, 128-token action and observation limits, 64-token final-only limit, and termination after two consecutive malformed replies. Keep one fresh, unprivileged, network-disabled container per command with disposable fixtures and existing resource limits. Probe pinned images first. Worker infrastructure failures invalidate the batch. Model errors remain in the denominator. Score final answers as the evaluation runner does, including correct guesses without calls, and report those separately.

### When to start RL

1. **Probe without updates.** For each suite and tier, sample four trajectories at temperature 1 on each of 64 training starts. Use identical starts and hidden worlds within a group. Change worlds across groups. For binary tasks require at least 16 groups with both success and failure. For graded tasks require at least 16 varied groups and genuine terminal successes on at least eight distinct starts. For chance games check that different actions can change expected value. Exclude forced choices from decision metrics.
2. **Respond to failure.** If every sample fails, replay examples and shorten the task or add missing demonstrations. If all succeed, increase difficulty. If only partial progress varies and no game finishes, return to SFT. A probe passing on one tier does not qualify harder tiers.
3. **Measure the benefit of live experience.** For the first maze comparison, use the [30-group Raptor recipe](../docs/results/mantis_raptor_1b_m5_maze_rl_pilot_v1.md) from the warmed checkpoint. Match seed 1729, 15 game and 15 paired groups, two starts per group, four samples, nine cycles, AdamW at `3e-6` and the existing rewards. Compare with the frozen SFT parent. For a matched direct-RL control, rerun from M5 on the same new starts. Keep the historical result separate. For each new tool, start with 30 groups on fresh training fixtures. Give one point for a correct final answer and zero otherwise. Track syntax and successful execution separately.
4. **Update only on informative groups.** Use [leave-one-out advantages](../shared/posttrain/rloo.py) within each scenario. Sum policy log probabilities across sampled actions, including EOS when generated. Omit forced choices, supplied history and environment outputs. A tied group must leave optimizer state and weights unchanged. Validate simulator replay, sampling versus rescoring, finite gradients and deterministic resume before scaling.
5. **Expand cautiously.** Per qualifying suite, stop at 100 actual updates or 400 sampled groups, whichever comes first. Validate every 25 updates. Keep the best eligible checkpoint and its parent. For mixed training, choose the suite first, then a tier and scenario. Never compare raw rewards across games. Record group, episode, turn, token and optimizer counts separately.

Maze and Expedition already have training paths. Chance games expose [group sampling](../arcade/rl/policy.py) and [updates](../arcade/rl/train.py). The context workers and conversation runner support evaluation. They still need training-only fixtures, multi-turn sampling and gradient replay. Keep the original M5 trial’s checkpoint validation intact. Use a separate training adapter and the general evaluation path for new models.

## Data releases and evaluation

### Split by the underlying problem

- Assign `train`, `dev`, `test` or `transfer` **before** generating variants. Preserve existing split assignments. For new sources reserve unseen structures for transfer, then divide the rest 80/10/10 by family. Create extra dev and test families for small pilots. Use dev for selection. Treat previously inspected test results as regression history. Freeze new confirmation families before tuning and open them only after locking the recipe.
- A family includes every option order, edit and paraphrase, all translations of the same facts into SQL, Lua or files, and every continuation of a game. Canonicalize maze and island geometry across rotations and reflections. Split chance games using the [catalog family](../arcade/chance/catalog.py) before sampling worlds. Deduplicate normalized prompts and structural signatures against **all** protected rosters, including [Arcade v1](../arcade/benchmark/README.md), context, maze, math/Lua, instructions and rule tests. Keep all benchmark solutions and private state outside model inputs.
- Verify every target by execution, independent solving or deterministic replay. Reject contradictory labels for identical visible contexts, except explicit sets of valid actions. Audit label counts by suite, difficulty, template and option count. Include examples where changing one fact changes the decision and examples where it should stay fixed. Record raw frequencies and sampling weights separately. Evaluate on both a balanced diagnostic and the natural distribution.
- Save an immutable manifest with source and license, generator revision, seed, family assignment, split counts, tokenizer and renderer hashes, verifier or worker image, exclusions, rejected rows and effective sampling counts. Require all protected indices, no unresolved overlap, exact replay and a reproducible digest before releasing data. Keep public observations, supervision and private simulator records in separate fields with an allowlist for model inputs.

**Local inventory check.** Using the [pinned Arcade inputs](../arcade/benchmark/build.py), I found no shared families between Arcade dev/test and the 12,000 chance training scenarios, 416 Expedition training families or maze pilot layouts. The maze training targets were N 3,015, E 2,999, S 3,036 and W 2,950. On tier 1, familiar was optimal in 114/160 Orchard openings and buying information in 115/160 Scout openings. Sample both sides of the decision boundary during practice. Preserve the natural held-out frequencies.

The [online maze roster](../maze_loop_fuel/rl/boards.py) and v3 builders now share 12,089 protected layouts including all 50 Arcade maze cases. Filtering identical initial observations changes the procedural starts even at the same seed. See the [release audit](../docs/audits/maze_rollouts_v3.json) for both schedule identifiers and the retired datasets.

### What earns promotion

Use nine cycles and identical rendering, decoding, caps and starts for each parent and child. Keep raw versus EMA comparisons labeled. For new tasks use at least 100 independent development families where available. For small existing rosters report actual counts and uncertainty. Compare runs on paired families, with 2,000 bootstrap resamples over families, preserving all variants and worlds together.

| Decision | Proposed criterion on development data |
|---|---|
| Keep a choice recipe | Beat the balanced control on the fraction of families correct in all six orders for both the base and changed fact. Maintain irrelevant-edit accuracy. Reject a format-only gain. |
| Keep a maze or Arcade recipe | Improve completed games or expected native score over the parent and the best fixed-action control selected on separate calibration data. Report paired decisions, uniform play and the first-key baseline too. |
| Keep a tool or dialogue recipe | Improve end-to-end success and complete matched triples over the parent. For tools also beat a no-observation control on hidden-data tasks. |
| Preserve earlier capabilities | Flag a loss over two percentage points on any previously promoted skill, short rules, long rules or paired Lua, or a rise over 0.05 in original validation loss. Compare with both the immediate parent and the starting checkpoint of the experiment. Hold promotion and test more replay or an earlier checkpoint. |
| Expand a winning recipe | Require a positive lower bound on the paired 95% interval for the primary gain against the parent and a positive gain on a second training seed. Report seed variation separately. If uncertain, collect more development families. |

Track raw successes, invalid attempts, confidence, action histograms and the best fixed policy alongside the score. For Arcade, fit a simple predictor using only game and ordered legal keys on calibration inputs, then measure agreement on distinct unseen prompts with a real choice. A high score alongside high agreement calls for checking the paired examples.

### Naming and handoff

A stage version fixes its training contract. A suite version fixes its task, rendering, solver, sampling and reward rules. A profile selects a budget and a suite mixture. Freeze the exact combination by manifest digest. Bump the affected version when a released contract or mixture changes. Give each rerun a new run ID. Preserve the seed for reproduction and change it for replication. Keep legacy paths and never overwrite an existing run.

Example lineage for the first experiment:

```text
Raptor 50M · pretrain_v1/base · raw
  → sft_v1/reasoning · Path A EMA
  → legacy/raptor_m5_ema · step 413
  → sft_v1/maze · pairs then routes · EMA
  → sandbox_v1/maze · 30 sampled groups · raw
```

Store new runs under `runs/<model>/<stage>/<profile>/<run_id>/` with the exact parent path and digest, recipe and suite revisions, data and exclusion hashes, seed, optimizer, checkpoint type, validation report, replay index and promotion decision. Label each report with the full lineage. An evaluation run records its checkpoint and roster hashes and produces no training examples.

### First implementation checklist

- [x] Verify all nine base, Path A and M5 parents against the [checkpoint audit](../docs/audits/mantis50_1b_design_comparison_v1.json) on the training host.
- [x] Freeze protected indices and development families for recovery, answer selection and Two Orchards.
- [x] Rebuild and audit the maze route and hard-fork pools, protect online starts and verify the clean schedule.
- [x] Identify the paired-history parent. Raptor's 1,000-update direct EMA scored 291/300 validation pairs and 0/36 complete fresh games before route training.
- [x] Run and score the route and paired-only control arms. [Raptor solved 33/36 versus 0/36 fresh mazes](../docs/results/mantis_raptor_maze_routes_v3.md).
- [x] Probe the route checkpoint and replay all 1,280 episodes. All four tiers met the graded reward threshold. The [development check](../docs/results/training_curriculum_v1.md#maze-recovery) confirmed weaknesses on delayed decisions and visible goals.
- [x] Build and replay the [recovery supplement](../queues/maze_recovery_v1.yaml) and score both existing EMAs on its development families.
- [x] Add [two controlled choice arms](../scripts/choice_curriculum.py) to the M5 workflow, with per-decision metrics, intermediate saves and permutation checks.
- [x] Build [Two Orchards pairs](../scripts/orchard_curriculum.py) with opposite openings, later decisions and exact expected returns.
- [x] Build a separate [tool fixture generator and transcript adapter](../scripts/tool_curriculum.py). Verify a SQL investigation through demonstration, live execution, replay and a disposable update.
- [ ] Run the matched [Raptor recovery](../queues/mantis_raptor_maze_recovery_v1.yaml) and [Prime choice](../queues/mantis_prime_choices_v1.yaml) comparisons. Check retention and a second seed before expanding a winner.
- [ ] Compare the warmed maze policy with its frozen parent and the matched M5 control on the clean 30-group schedule. Re-probe any new parent.
- [ ] Extend tool coverage to 200 training investigations, freeze separate development and transfer families, and implement live policy sampling and gradient replay.
- [ ] Publish a comparison of each specialist with its parent, including regressions and cost. Build the mixed curriculum only from verified sources. Keep the individual checkpoints available for diagnosis.
