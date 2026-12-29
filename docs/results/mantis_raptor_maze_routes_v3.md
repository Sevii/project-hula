# Raptor solved 33 of 36 fresh mazes after route training

28 December 2026 · Mantis Raptor · `sft_v1/maze` · [Run audit and all 36 move logs](../audits/mantis_raptor_maze_routes_v3.json)

Replacing half of the paired-history practice with decisions from successful routes raised fresh solves from **0/36 to 33/36**. The route model completed all 682 moves without hitting a wall. The paired-only control hit walls on 108 of 213 moves and ended every game in a loop.

## Same boards, same parent

| Evaluation | Starting EMA | Another 1,000 paired-only updates | 1,000 mixed route and pair updates |
|---|---:|---:|---:|
| Fresh 4×4 | 0/12 | 0/12 | 12/12 |
| Fresh 5×5 | 0/12 | 0/12 | 11/12 |
| Fresh 6×6 | 0/12 | 0/12 | 10/12 |
| **Fresh total** | **0/36** | **0/36** | **33/36** |
| Fresh wall hits / moves | 106/215 | 108/213 | 0/682 |
| Tiny games | 2/20 | 4/20 | 19/20 |
| Validation pairs, both first moves correct | 291/300 | 296/300 | 294/300 |
| Long-delay pairs, both first moves correct | 106/150 | 108/150 | 87/150 |
| Control pairs, both first moves correct | 39/50 | 39/50 | 33/50 |

The route model won on 33 boards and tied on three. The gain was **91.7 percentage points** with a paired 95% bootstrap interval of +80.6 to +100 points across layouts (2,000 resamples, seed 1729). This is a single training seed. The interval describes variation across these boards only.

The control improved its paired first moves but repeated the parent's opening on every fresh board and the entire move sequence on 29. The route model also had a tradeoff. On long-delay pairs it lost 21 pairs against the control, even though it finished 94 of the 300 resumed games compared with the control's three. Keep both metrics when selecting a checkpoint.

## What the route model learned

On the 27 fresh boards with two opening exits, it always took the first available direction in N, E, S, W order, just like the teacher. Later in the games, on 331 decisions where the teacher preferred a different move, the model followed the teacher 301 times and picked the first open direction 26 times. A policy that always took the first open direction solved 0/36. Each fixed direction also scored 0/36. The depth-first teacher solved 36/36.

The first deviation from the teacher in each failed game was a move through the first open exit. Board and move numbers start at one.

| Board | Move | First deviation | Outcome |
|---|---:|---|---|
| 17 · 5×5 | 18 | Turned north at (3,4) with the goal one cell east | Move budget exhausted |
| 21 · 6×6 | 20 | Turned north on the third visit to (3,2) instead of backtracking east | Loop |
| 27 · 6×6 | 40 | Turned east at (1,0) with the goal one cell west | Loop |

For the next experiment, test new training boards where a visible goal or a required return move conflicts with the first open direction. Retain long-delay paired practice and check both outcomes before advancing the checkpoint. Keep these 36 boards out of training.

## Experiment record

Both continuations used the [same queue recipe](../../queues/mantis_raptor_maze_routes_v3.yaml), starting from the final EMA of Raptor M5 after 1,000 paired updates. They shared the optimizer settings, cycle schedule, two general batches per update, replay domains and seed 20261227. The control used 20,000 paired decisions. The route run used 10,000 paired decisions and 10,000 distinct [v3 route decisions](../reviews/maze_rollouts_v3.md) from all 746 training boards. Sampling shuffled individual rows covered every turn on one board. Neither run used the hard-fork pool or online RL.

The arms matched update counts and maze examples. Longer route prompts raised the route arm's estimated training FLOPs by 23.3% (10.49 vs 8.51 quadrillion). The successful training loops took 14.5 and 11.1 minutes respectively, excluding setup, evaluation and the interrupted attempt.

Jobs 153 and 154 trained and scored the paired control. The GPU watchdog stopped the first route attempt after 595 updates, before its first checkpoint. Jobs 155 and 156 restarted from the original parent in a new directory and scored the completed 1,000-update run. The first 595 update schedules and token totals matched the interrupted attempt. Only the successful run contributes to the comparison.

I checked the three checkpoint hashes on `popos`, verified the same held-out starts and replayed all 3,168 evaluation episodes across five splits. Evaluation used greedy nine-cycle inference with all four directions available. The [audit](../audits/mantis_raptor_maze_routes_v3.json) includes the full hashes, split scores, per-board actions and run directories.

| Final EMA on `popos` | Path relative to `~/Projects/hula/` |
|---|---|
| Routes and pairs | `runs/mantis_raptor/raptor_maze_routes_v3_retry1/ckpt_final_ema.pt` |
| Paired-only control | `runs/mantis_raptor/raptor_maze_pairs_control_v3/ckpt_final_ema.pt` |
