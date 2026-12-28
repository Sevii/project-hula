# Maze rollouts v3

Use `maze_rollouts_v3` for the [SFT route comparison](../plans/training_curriculum_v1.md). Keep `maze_rollouts_v3_hard` separate for a later experiment on repeated visits to junctions. Both datasets were rebuilt locally and on `popos` (CPU jobs 149 and 150). The row files and manifests matched byte for byte. The [release audit](audits/maze_rollouts_v3.json) records the hashes, affected Arcade case IDs and online training schedules.

## What changed

The old filter covered Tiny, demonstrations, the paired pilot and 128 fresh games. It omitted [Arcade v1](../arcade/benchmark/README.md). Comparing maze geometry across rotations and reflections found the following overlap with its 10 development and 40 test cases.

| Training pool | Decisions | Distinct layouts | Dev matches | Test matches | Decisions on matching layouts |
|---|---:|---:|---:|---:|---:|
| `maze_rollouts_v1` | 16,000 | 834 | 4 | 14 | 169 |
| `maze_rollouts_v2_hard` | 12,000 | 5,690 | 0 | 1 | 1 |
| `maze_rollouts_v3` | 16,000 | 746 | 0 | 0 | 0 |
| `maze_rollouts_v3_hard` | 12,000 | 5,623 | 0 | 0 | 0 |

The two legacy pools touched 19 distinct Arcade layouts. Treat Arcade maze scores and aggregates containing them as potentially contaminated for checkpoints trained on those pools, including descendants. The original paired-history pilot had zero layout matches. The evaluation rosters, historical artifacts and scores are unchanged.

The [shared exclusions](../maze_loop_fuel/holdouts.py) cover 12,089 layouts. The route builders and online generator also skip 133 distinct initial observations from Tiny, fresh and Arcade. This catches different mazes that show the same goal, start and four sight distances. Every full-history prompt contains that first observation. The stricter filter left **4×4 through 6×6** boards in both releases. Tiny still evaluates transfer to smaller boards.

The 746 routes all end at the goal. The hard pool excludes those 746 layouts and contains 4,800 exhausted forks, 3,600 forks with an unexplored branch and 3,600 general decisions. Different training mazes can still yield identical prompts. The two pools share 440 distinct prompt strings, all with consistent answers. Neither pool had an exact prompt match in the paired validation, long or control sets.

## Direction bias

The route labels are fairly evenly distributed overall. The teacher still has a predictable opening preference. When the goal is out of sight, it chooses the first unvisited neighbor in N, E, S, W order. Of the 490 route openings with two exits, **252 allowed west and zero chose it**. The other legal move was always earlier in that order.

| Decisions | North | East | South | West |
|---|---:|---:|---:|---:|
| All route decisions | 4,317 | 3,623 | 4,248 | 3,812 |
| Route openings with two exits | 244 | 106 | 140 | 0 |
| Hard-pool openings with two exits | 62 | 16 | 32 | 0 |

Keep the deterministic teacher for the first controlled run. Compare against taking the first open direction, which agrees with 7,299 of 14,842 route decisions with multiple exits. Score complete games and choices after a return to a junction separately. Opening agreement alone cannot establish that a model uses history.

## Reproduce and verify

Use the audited pilot and pinned tokenizer. The [CPU queue](../queues/maze_rollouts_v3.yaml) records the release commands. The following local rebuild writes to new directories and refuses to replace existing data.

```sh
pilot=maze_loop_fuel/outputs/pilot
routes=data/loop_fuel/maze_rollouts_v3
hard=data/loop_fuel/maze_rollouts_v3_hard
.venv/bin/python -m maze_loop_fuel.rollout build --pilot "$pilot" --out-dir "$routes"
.venv/bin/python -m maze_loop_fuel.rollout build-hard --pilot "$pilot" --out-dir "$hard" \
  --extra-exclude "$routes/train_rollouts.jsonl"
```

For existing data, run only the audits from the repository root.

```sh
.venv/bin/python -m maze_loop_fuel.rollout audit --pilot maze_loop_fuel/outputs/pilot \
  --rollout-dir data/loop_fuel/maze_rollouts_v3
.venv/bin/python -m maze_loop_fuel.rollout audit --pilot maze_loop_fuel/outputs/pilot \
  --rollout-dir data/loop_fuel/maze_rollouts_v3_hard \
  --extra-exclude data/loop_fuel/maze_rollouts_v3/train_rollouts.jsonl
```

The audit regenerates each board from size, seed and rotation, checks the canonical layout, replays the observed actions including wall hits, verifies teacher answers and checks complete routes for missing turns. The trainer repeats the audit before loading weights. Board identifiers and generation metadata stay outside model inputs.

## Next comparison

Raptor's paired-history EMA solved 291/300 validation pairs and 0/36 fresh games before route training. The [matched Raptor queue](../queues/mantis_raptor_maze_routes_v3.yaml) pins that parent and the route manifest. Both arms take 1,000 updates with the same general batches and replay. One draws 10,000 route decisions and 10,000 paired decisions. The control draws 20,000 paired decisions. Report fresh solves and the actual rows, boards and complete routes sampled. The queue passed a dry run. There are no v3 training results in this release.

For the subsequent live comparison, filtering opening observations changed the seed-1729 training schedule. Run both the M5 and warmed arms on the new 30-group schedule `a9c2a1e385cb658ec5ef83f20f6895c4`. Keep the earlier direct RL pilot as historical context.
