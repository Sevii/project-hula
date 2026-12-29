# Raptor M5 direct maze RL pilot

28 December 2026 · Pop!_OS · RTX 5070 Ti · 30 groups, 28 updates

**Raptor did not improve on full mazes.** The original M5 checkpoint and the RL checkpoint each selected east on all 223 greedy moves across 56 full games. Every game ended in a loop. On the 300 validation pairs, the trained model made the same first move on both variants in every pair, up from 275 pairs. It solved fewer paired decisions than its parent.

## Matched evaluation

| Held-out boards | M5 | M5 + direct RL |
|---|---:|---:|
| Fresh games solved | 0/36 | 0/36 |
| Tiny MazeEval games solved | 0/20 | 0/20 |
| Fresh moves that hit walls | 71.1% | 71.1% |
| Tiny moves that hit walls | 84.5% | 84.5% |
| Validation pairs, both first moves correct | 4/300 | 0/300 |
| Long-delay pairs, both first moves correct | 0/150 | 0/150 |
| Control pairs, both first moves correct | 10/50 | 7/50 |

Each paired episode begins from a supplied history. Validation first-move accuracy on the individual histories fell from 161/600 to 150/600. East accounted for 1,424 of 1,777 validation moves before training and 1,590 of 1,593 afterward. Both checkpoints played the same layouts in the same order. No training layout matched a held-out maze or a development or test Arcade maze under the layout symmetry check.

## What the optimizer saw

The [maze trainer](../../maze_loop_fuel/rl/README.md) alternated 15 full-game groups with 15 paired groups. Each group sampled four policies on two shared games or two shared pairs. Each policy chose one of the four compass directions at every turn, including moves into walls. Rewards differed in 14 groups of each type. The other two groups produced no optimizer update.

| Training starts | Episodes sampled | Reached goal | Ended in loop | Mean reward |
|---|---:|---:|---:|---:|
| Full 4×4 to 6×6 games | 120 | 0 | 120 | 0.0084 |
| Resumed paired games | 240 | 4 | 236 | 0.0752 |

Only the partial progress term distinguished full-game trajectories. The paired reward also credits correct first actions and reaching the goal efficiently. These training rewards have different meanings, so the held-out results above are the main comparison.

## Retention at nine cycles

I used the same [changed-input pairs](mantis50_1b_design_comparison.md) and scoring rules as the original Raptor comparison. The three counts moved by at most three pairs.

| Complete pairs | M5 | M5 + direct RL | Gained | Lost |
|---|---:|---:|---:|---:|
| Short rules | 195/200 | 194/200 | 0 | 1 |
| Long rules | 83/200 | 83/200 | 1 | 1 |
| Lua execution | 212/600 | 215/600 | 5 | 2 |

## Next experiment

Keep the original Raptor M5 as the starting point. Try a short supervised warm-up using paired histories and complete successful routes with wall recovery, following the [Turbo maze experiments](mantis_turbo_maze_results.md). Measure the warm-up by itself before repeating the same 30 RL groups. Check whether the model changes direction when the history changes and whether it samples some complete solves on training boards. This one pilot gives little support for extending the current recipe unchanged.

## Run record

The parent was the final Raptor 1B M5 EMA checkpoint at step 413. The pilot used nine cycles, seed 1729, mixed starts, temperature 1, microbatch 1 and AdamW at 3e-6 with a leave-one-out baseline. Sampling and gradient replay agreed on log probabilities. Training took about 100 seconds. The greedy evaluations used microbatch 8 on all five splits. I replayed 360 sampled training trajectories and 2,112 evaluation trajectories through the simulator and checked the checkpoint hashes and update counters.

The [audit](../audits/mantis_raptor_1b_m5_maze_rl_pilot_v1.json) records jobs 143–146, the training recipe, split scores and checkpoint paths. The original M5 file is unchanged. The new checkpoint is on Pop!_OS under `~/Projects/hula/runs/mantis_raptor/mantis_raptor_1b_m5_maze_rl_pilot_v1/direct/ckpt_final.pt`.
