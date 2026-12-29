# Tiny MazeEval

**[Play Burrow in your browser](../maze_simulator/index.html)** by opening the local file. Use the arrow keys or WASD to move one cell. The direction buttons show how far you can see. Press **L** for the move log, **M** for the map and **R** to restart. Revealing the map during play marks the attempt as assisted.

The game starts on maze 13, the first 4×4 detour. **Mazes** lets you choose any of the 20 benchmark episodes, take over at one of 24 Loop Fuel junctions or generate a fresh maze. Loop Fuel includes the previous moves in its visit and move limits and measures route efficiency from the junction. The simulator runs offline and keeps your unassisted bests in browser storage when available.

Can a model use wall distances to make a turn, then change its choice after exploring a dead end? [The Hula evaluator](../../shared/evaluation/maze) tests both behaviors without requiring a model to generate function calls. It runs independently of Quick and Mid.

The [Loop Fuel pilot proposal](../../plans/maze_loop_fuel.md) shows how a one-move rule solves all 16 recovery questions and gives a harder paired test for earlier history.

## Run it

From the Hula root, run the controls alone or evaluate a trusted local checkpoint. No dataset download or training is needed.

```bash
uv run python -m shared.evaluation.maze --baselines

uv run python -m shared.evaluation.maze \
  --ckpt runs/shrew16/shrew16_sft_v9_ep3_lr5e5/ckpt_final.pt \
  --tokenizer data/lua_sft/tokenizer.json --device cpu
```

Use the tokenizer fitted for the checkpoint. If the checkpoint has no verifiable tokenizer identity, supply the original digest. For the local Shrew16 base, run

```bash
uv run python -m shared.evaluation.maze \
  --ckpt runs/shrew16/shrew16_1B/ckpt_final.pt \
  --tokenizer data/lua_sft/tokenizer.json --device cpu \
  --tokenizer-sha256 de37056106f0516cc6233a49e0c1029c9f17b55be51486ea8f914774f9d2a16d
```

The default device is CUDA when available, otherwise CPU. Each run prints a fresh directory under `<checkpoint directory>/eval/<step>/maze_v1/`. Use `--output PATH` to change the root. Read `summary.json` for metrics and run identities, `items.jsonl` for all 40 trajectories, and `recovery.jsonl` for 16 separate questions.

## Local Shrew16 results

**All three checkpoints chose a wall or repeated a route until the visit limit on every four-way episode.** Restricting actions to open passages let each solve two mazes. None solved a 4×4 maze or both members of any navigation pair.

| Checkpoint and local summary | Four-way solves | Actions chosen | Wall hits | Open passages only | Recovery correct | Both recoveries correct |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| [Base, 1B tokens](../../runs/shrew16/shrew16_1B/eval/15259/maze_v1/1798261773007712000/summary.json) | 0/20 | 71 S | 60/71 | 2/20 | 8/16 | 0/8 |
| [v9, three epochs](../../runs/shrew16/shrew16_sft_v9_ep3_lr5e5/eval/375/maze_v1/1798261780444911000/summary.json) | 0/20 | 71 N | 60/71 | 2/20 | 9/16 | 1/8 |
| [v9 + Smol 20k, one epoch](../../runs/shrew16/shrew16_sft_v9_smol20k_ep1/eval/1375/maze_v1/1798261787829777000/summary.json) | 0/20 | 45 N, 56 S | 65/101 | 2/20 | 9/16 | 1/8 |

A uniform random walker solved 8.3% with four choices and 28.7% with open passages only (128 trials per episode, RNG seed 1729). A depth-first search using only visible passages and its travel history solved 20/20. A fixed preference between the two branches scores exactly 8/16 on recovery. The one-question difference between checkpoints is too small to rank them.

These CPU runs used FP32, six passes, per-loop KV and the same English Hula chat prompt for all three checkpoints. All actions and scores matched on a second run. The links point to local, Git-ignored outputs. Compare runs using the same maze and evaluator hashes (`e7cb7fee35f4` and `54239c72c1a5` here). A preliminary prompt with a longer reply instruction changed one v9 assisted solve, so keep the wording fixed for comparisons.

## Local Trapdoor24 results

All three checkpoints chose north on all 71 four-way attempts, hit walls 60 times and reached the visit limit in every maze. They used 12 Burrow iterations, CPU FP32, and the same tokenizer, evaluator and mazes as Shrew16.

| Checkpoint and local summary | Four-way solves | Open passages only | Recovery correct | Both recoveries correct |
| --- | ---: | ---: | ---: | ---: |
| [Base, 1B tokens, EMA](../../runs/trapdoor24/trapdoor24_1B/eval/19837/maze_v1/1798262883051611000/summary.json) | 0/20 | 4/20 | 8/16 | 0/8 |
| [v9, one epoch at 1e-5](../../runs/trapdoor24/trapdoor24_sft_v9_ep1_lr1e5/eval/125/maze_v1/1798262868771015000/summary.json) | 0/20 | 4/20 | 8/16 | 0/8 |
| [Loop Fuel v1 Path A, EMA](../../runs/trapdoor24/trapdoor24_1B_loop_fuel_release_v1_pathA/eval/10000/maze_v1/1798262854861291000/summary.json) | 0/20 | 2/20 | 8/16 | 0/8 |

**A fixed direction preference reproduced every decision.** Choosing the first available direction in N, E, S, W order matched all 219 choices for each of the base and v9 checkpoints. N, S, E, W matched all 215 Path A choices. These orders were fitted after the runs. They reproduce all 40 trajectories and 16 recovery answers per checkpoint without using the history or goal. The extra assisted solves therefore give no evidence of better planning.

Reversing the order used to break ties reproduced all 653 choices across the three runs. None of the 510 decisions with multiple options had a tie for the top score.

To repeat the Path A run with the local copy, use

```bash
uv run python -m shared.evaluation.maze \
  --ckpt runs/trapdoor24/trapdoor24_1B_loop_fuel_release_v1_pathA/ckpt_final_ema.pt \
  --tokenizer data/lua_sft/tokenizer.json --device cpu \
  --tokenizer-sha256 de37056106f0516cc6233a49e0c1029c9f17b55be51486ea8f914774f9d2a16d
```

## What the scores measure

Hafsteinn Einarsson's [MazeEval](https://arxiv.org/abs/2507.20395v1) uses depth-first maze generation, coordinates, distances to walls, and a complete travel history (§§3.1–3.3 and Appendix A). This English-only adaptation uses smaller boards, shorter limits and one-token choices. Scores are specific to Hula.

| Size | Episodes | Shortest route | Task |
| --- | ---: | ---: | --- |
| 2×2 | 4 | 2 moves | Follow the only exit, then turn instead of returning to the start. |
| 3×3 | 8 | 4 moves | Explore a fork and recover if the first branch fails. |
| 4×4 | 8 | 8 moves | Handle a longer detour that includes moving away from the goal. |

The five seeded layouts each appear in four rotations. That gives five starts in each compass direction. The 20 episodes share these five layouts, so treat them as a diagnostic sample. Keep the layouts and their rotations out of training.

The larger sizes each have four pairs. Within a pair, the goal and every observation through the first fork match, but the route to the goal switches branches. A deterministic policy that solves both must leave a wrong branch at least once. The model never sees a seed, map or shortest route.

For example, the first fork in a 3×3 pair looks like this in both mazes.

```text
(x,y) N E S W move
(0,0) 0 2 0 0 E
(1,0) 0 1 1 1
```

The first move was east. From the fork, north is blocked, west returns to the start, and east and south are open. Each action moves one cell. The model receives the updated table after each attempt.

- **Four-way** picks the highest next-token score among N, E, S and W, including blocked directions. This is the primary solve rate.
- **Open passages only** uses the same prompt and masks blocked directions. It still permits backtracking. Compare it with the legal random walker.
- **Recovery** supplies the history of a complete search down the wrong branch and back to the fork. The model chooses between the two forward branches. This isolates a single decision, and its answers never count as navigation solves. Choosing the untried branch can be done from recent history alone.

The evaluator stops at the goal, the fourth visit to a cell, or after `2 × size²` attempts. The starting position counts once. Hitting a wall costs an attempt and another visit at the same position. Revisits count only moves into previously visited cells. Wall rate pools hits over attempts. Best progress is the fraction of the initial shortest-path distance eliminated at the closest point reached. Efficiency follows Figure 4, shortest route divided by attempts on solved episodes only. It is null when no maze was solved.
