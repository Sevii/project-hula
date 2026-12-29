# Hula Training Curriculum v1 · Pilot results

**Prioritize the Raptor recovery comparison.** Route practice raised completed fresh mazes from 0/36 to 33/36. On new development walks, moving an adjacent goal changed Raptor’s decision on just 2 of 100 pairs. The model can traverse a maze while missing a decisive change in the observation. Keep both game completion and paired decisions in the selection criteria.

The [plan](../../plans/training_curriculum_v1.md) defines the stages. The [catalog](../../plans/training_curriculum_v1.yaml) identifies the recipes. The [audit](../audits/training_curriculum_v1.json) records digests, release statistics, baselines and experiment status.

| Stage | Completed | Still to measure |
|---|---|---|
| `pretrain_v1` | Verified the three raw 1B parents plus all six Path A and M5 EMAs against the [existing record](../audits/mantis50_1b_design_comparison_v1.json) on the desktop | Controlled pretraining changes remain separate experiments |
| `sft_v1` | Built the recovery, choice and Two Orchards datasets and reproduced each on two machines. Tested tool demonstrations locally. | Gains after full-size updates, costs, retention and replication |
| `sandbox_v1` | Sampled Raptor in the actual maze simulator with updates disabled | Compare the warmed and direct-RL policies with their parents. Tool policy sampling and gradient replay remain open. |

## Maze recovery

The [earlier comparison](mantis_raptor_maze_routes_v3.md) found two missed goals and one incorrect return move among the three failed games. We used those failure types to design new examples. None of the 36 inspected games entered training.

For each adjacent-goal pair, the player took the same walk and reached the same intersection. Only the goal changed. One goal lay through the first available exit in N, E, S, W order and the other lay through a different exit. The memory pairs changed earlier evidence and required a different move. The control pairs changed irrelevant history and required the same move.

| New development check | Paired-only EMA | Route EMA | Route gain in percentage points, 95% interval |
|---|---:|---:|---:|
| Both adjacent goals correct | 1/100 | 2/100 | +1 [−2, +4] |
| Correct when goal conflicts with first open exit | 37/100 | 16/100 | −21 [−31, −11] |
| Both delayed decisions correct | 75/100 | 63/100 | −12 [−21, −4] |
| Both irrelevant edits correct | 39/50 | 34/50 | −10 [−24, +4] |

The route EMA chose the first open exit on 170/200 adjacent-goal prompts. Both checkpoints changed their move on only 2/100 pairs. These greedy nine-cycle results use all four directions. The [comparison](../../scripts/compare_curriculum.py) resamples whole families 2,000 times with seed 1729. Intervals capture variation over development families at a single training seed.

The [recovery builder](../../maze_loop_fuel/recovery.py) supplies **3,000 actions** in 2,000 training families. It checks the original holdouts, the v3 pools, the probe and the planned 30-group schedule. It takes the fork examples from the verified hard training pool. The other families use new layouts. Canonical layout keys stay disjoint across splits.

| Decision | Rows | Check |
|---|---:|---|
| Adjacent goal | 500 | Opposite choices on the same walk |
| Return from an exhausted fork | 500 | All exits already visited |
| Explore the remaining branch | 500 | Exactly one unvisited exit |
| Changed history | 1,000 | Both sides of a pair at delays 6 or 8 |
| Irrelevant history | 500 | Same correct move on both sides |

Each of the first three categories has exactly 125 labels per compass direction. The verified rotations replay the walk, including wall hits. History is context. Only the current decision and end token are supervised. The older long test becomes an in-range regression check once a model practices delays 6 and 8. The new 100 transfer pairs at delays 10 and 12 remain unscored.

The [Raptor queue](../../queues/mantis_raptor_maze_recovery_v1.yaml) starts both arms from the successful route EMA. Each gets 300 updates with 20 maze decisions, two general batches and a pretraining replay batch per update. The first ten maze examples at each update are identical. In the other ten slots the targeted arm receives recovery examples. The control receives more routes and pairs. Both use the same depth schedule and learning-rate scale of 0.3.

| Arm | Routes | Original pair decisions | Recovery | Unpadded maze input tokens |
|---|---:|---:|---:|---:|
| Control | 3,000 | 3,000 | 0 | 1,664,085 |
| Targeted | 1,500 | 1,500 | 3,000 | 1,798,755 |

The targeted arm uses 8.1% more maze input tokens at equal decision counts. Report measured FLOPs and elapsed time for both. Keep the original fresh games for regression checks and collect more unseen development games before drawing conclusions about small solve-rate changes.

## Maze sandbox readiness

The [probe](../../maze_loop_fuel/rl/readiness.py) ran the frozen route EMA on CPU at nine cycles, sampling four candidates per training start at temperature 1. Procedural starts exclude the 6,369 v3 training layouts and the existing protected roster. Resumed pairs deliberately use training histories. These numbers measure whether live sampling can produce a learning signal. They do not estimate generalization.

| Training tier | Groups with different rewards / 64 | Starts with a successful candidate / 64 | Completely solved candidates / 256 | Wall hits / moves |
|---|---:|---:|---:|---:|
| 4×4 | 21 | 62 | 239 | 4 / 3,208 |
| 5×5 | 28 | 63 | 236 | 1 / 5,085 |
| 6×6 | 37 | 58 | 198 | 3 / 6,995 |
| Resumed pairs | 48 | 32 | 64 | 15 / 10,392 |

A paired candidate must finish both games. Across all 512 individual resumed games the model finished 238. The policy met the graded threshold of 16 varied groups and eight successful starts on every tier. The simpler binary criterion would give different results. Only 7, 10, 20 and 26 groups respectively contained both a success and a failure. Preserve graded rewards for the planned comparison.

The CPU run took about 45 minutes. Reconstructing the schedules and replaying all 1,280 episodes on a second machine reproduced every saved score and gate decision. The route EMA qualifies for the small 30-group sandbox comparison. A different parent needs its own probe. No policy updates ran.

## Prime answer selection

The [choice builder](../../scripts/choice_curriculum.py) starts from the exact M5 training file and preserves its other 5,400 rows in place. Each 6,600-row arm has 600 ordering and 600 tracking decisions, 200 per letter per task. Both have 137,760 supervised tokens, the same answer-letter sequence and the same shuffle.

- **Independent** uses 600 distinct families per task.
- **Paired** uses 100 families per task, two facts with different correct objects and three cyclic orders per fact. The six views reduce the number of distinct training problems.

The [Prime queue](../../queues/mantis_prime_choices_v1.yaml) compares the original M5 EMA with both alternatives trained from the same Path A EMA for 413 updates. It saves intermediate EMAs at updates 100, 200 and 300. The [development scorer](../../scripts/score_choice_curriculum.py) evaluates 45 views per family on 100 new families per task. It records exact greedy validity through EOS, candidate log probabilities and letter logits. It also tests an irrelevant edit, alternate labels, the object itself and options without the question. Require exact answers on all six ABC permutations of **both** decisive variants. A constant letter cannot pass this check. Confirmation families remain unscored.

## Two Orchards

The [original M5 benchmark](mantis_m5_context_arcade_v1.md) showed opposite fixed preferences. The [new pilot](../../scripts/orchard_curriculum.py) pairs two-day, tier-2 scenarios that differ only in familiar yield and have opposite optimal openings. Each side includes all three possible second-day observations, even when a greedy player would skip some. We checked exact expected action values against an independent two-day calculation. The 2,500 original Orchard catalog families and the reserved demo families are excluded.

Training has 200 paired families and 1,600 decisions, split evenly between familiar and unknown. A hit versus a miss changes the right second-day move on 250 of 400 scenarios. The other 150 teach when to stay with the same answer. Only the public Arcade prompt and legal keys reach the policy. The one-token loss uses the same action position and keys as live play.

| M5 checkpoint or policy | Familiar / 800 | Both openings correct | Both outcomes correct when evidence matters | Mean fruit |
|---|---:|---:|---:|---:|
| Hive and always familiar | 800 | 0/100 | 0/125 | 42.84 |
| Raptor and always unknown | 0 | 0/100 | 0/125 | 39.43 |
| Optimal | 400 | 100/100 | 125/125 | 45.68 |

Both models got 400/800 individual decisions correct. The [scorer](../../scripts/score_orchard_curriculum.py) integrates over outcomes reached by each policy to compute fruit. All 800 observations count for the decision diagnostics. These are deliberately balanced development problems. Keep the original benchmark frequencies for natural-distribution reporting. The separate confirmation set remains unscored.

## Tool demonstrations

The [tool pilot](../../scripts/tool_curriculum.py) runs a bin lookup and an aisle total through SQLite, Lua and Bash, each with a base case, a changed answer and a harmless edit. A scripted teacher uses the public transcript. Isolated Podman workers produced and replayed all 18 episodes. The adapter created 54 turns with 24 distinct prefixes. It masks the user text, previous replies, observations and padding. The current `RUN` or `FINAL` reply and EOS receive loss.

One disposable nine-cycle update on a reduced-width Raptor used all three turns of a SQLite investigation and 77 supervised tokens. This checked the data path. The 200-investigation pilot, development roster, broader schemas, joins, failed-call recovery and live policy updates remain outstanding.

## Reproduction and next decision

The data lives under `data/loop_fuel/`. Generated data and raw run outputs are local artifacts. The audit carries the release hashes and compact results. Run the following from the repository root with the pinned source data and Hula environment. For an absent release, use `build` in place of `audit`. Builders refuse to overwrite existing versions.

```sh
.venv/bin/python -m maze_loop_fuel.recovery audit
.venv/bin/python -m scripts.choice_curriculum audit
.venv/bin/python -m scripts.orchard_curriculum audit
.venv/bin/python -m maze_loop_fuel.rl.readiness --verify \
  --parent-sha256 e685e3d2a5ad7924424a502af8a18a7afef3dbce65e75e82bb54c9dfed484bd5 \
  --out runs/mantis_raptor/sandbox_v1/maze/route_v3_probe_01
base=runs/mantis_raptor/sft_v1/maze/recovery_baselines_01/dev.json
.venv/bin/python -m scripts.compare_curriculum "$base" "$base" --before-index 1
.venv/bin/hula-q submit queues/mantis_raptor_maze_recovery_v1.yaml --dry-run
.venv/bin/hula-q submit queues/mantis_prime_choices_v1.yaml --dry-run
```

Use `python -m scripts.tool_curriculum --runtime podman --out NEW_DIRECTORY` with the pinned worker images to regenerate the tool smoke test. The [maze](../../queues/maze_recovery_v1.yaml), [choices](../../queues/choices_v1.yaml), [Orchard](../../queues/orchard_pairs_v1.yaml) and [readiness](../../queues/mantis_raptor_maze_probe_v1.yaml) queue files describe the desktop builds and CPU checks. For future comparisons pass the control and candidate development reports to `scripts.compare_curriculum` in that order. Use the maze `dev.json` files or the choice `report.json` files with their adjacent decision logs.

All 122 focused tests passed with the worker integration enabled. Both full-size training queues passed dry runs only. We checked the full row schedules and ran small disposable CPU updates for both Raptor and Prime arms. No production weights changed. Keep the experiments separate until the paired gains, full-game outcomes, earlier capabilities and second training seed support a change. The mixed curriculum remains pending.
