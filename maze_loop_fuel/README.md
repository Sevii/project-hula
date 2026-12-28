# Maze Loop Fuel pilot

For full-route supervision use [maze_rollouts_v3](../docs/maze_rollouts_v3.md). Earlier route and hard-fork pools contain layouts later selected for Arcade v1. The original paired-history corpus remains separate.

For online training, see the [50M maze RL pilot](rl/README.md). It supports both direct actions and reusable Lua programs with the same simulator and training starts. The [Maze Reuse dataset](reuse/README.md) supplies the paired starts.

Can Trapdoor24 use an old observation to choose the only unfinished branch? This directory implements the [maze plan](../docs/maze_loop_fuel.md) as an isolated experiment. It imports Hula's prompt, sampler, renderer, model and optimizer. It leaves the shared family registry, release, checkpoints and trainers unchanged. All generated files live in the ignored `maze_loop_fuel/outputs/` directory.

**Status** — The full dataset, replay audit, sampler dry run, CPU baseline and one disposable CPU optimizer update passed. The three CUDA continuations and downstream transfer checks have not run. The full Path A release and replay shards are absent on this Mac.

## Reproduce from the Hula root

Use the existing Hula environment. A build creates a new directory and refuses to overwrite one. The local `pilot` build already exists. For a separate small build use `python -m maze_loop_fuel --name trial build --smoke`.

```sh
python -m maze_loop_fuel build
python -m maze_loop_fuel audit
python -m maze_loop_fuel schedule
python -m maze_loop_fuel score
python -m maze_loop_fuel smoke-update
python -m pytest -p no:cacheprovider maze_loop_fuel
```

The default seed is 1729. The full `train.jsonl` SHA-256 is `6c7c0670df5d767053a06cea8ba85485a55bad2958dadddd9ffc19ec793adb33`. The [manifest](outputs/pilot/manifest.json), [audit](outputs/pilot/audit.json), [schedule](outputs/pilot/schedule.json) and [baseline report](outputs/pilot/scores/1798265335253426000/report.json) are local artifacts. A fresh score writes a new timestamped subdirectory.

## What the model sees

Each row uses the exact [Tiny MazeEval prompt](../shared/evaluation/maze/runner.py). The training loader reads only the train split. A row contains a question, a compact trace and one bare direction. The separate `boards.jsonl` stores replay data in [Burrow's format](../docs/maze_simulator/boards.js). The direction letters are single tokens. Full examples including EOS span 109–457 tokens.

| Training task | Rows | What changes within each pair |
| --- | ---: | --- |
| Forced exit | 1,000 | Start at different leaves with different only exits |
| Visible goal | 1,000 | Change the goal and keep the observation fixed |
| Memory | 6,000 | Explore a different dead end before an identical final trip of 2 or 4 moves |
| Backtracking | 3,200 | Walk the same 16 moves. Switch the unfinished branch 1–4 visited edges away |
| Nested backtracking | 800 | Walk the same 22 moves including a side branch. Vary distance over 1–3 edges |

The 600 validation rows use the same tasks and new layouts. The 300 long-delay rows share the last 6 or 8 moves across twins. Another 100 control rows swap two irrelevant earlier trips while preserving the answer. These controls check whether a model changes its mind indiscriminately.

[The generator](layouts.py) connects the same explored paths to a hidden tree through different branches. Both members of a group stay together. A hash of the pair of orientation-independent layouts determines its partition before labeling. A global exclusion set blocks repeated layouts, even after changing the endpoints, rotating or reflecting a board. It reserves all 20 benchmark and 24 demo boards. Prompts must be unique. The audit counted 11,900 distinct layouts across the 13,000 rows.

[The labeler](observations.py) parses the prompt, distinguishes visited cells from visible ones and searches observed passages for the closest unvisited cell. It rejects ambiguous first moves and checks that a branch marked done has no unvisited exits. The [disk audit](corpus.py) replays every actual move, checks visit and move limits, re-derives the label and trace, checks the hidden shortest path independently and verifies token counts at every drop depth. All 13,000 decisions agreed with their hidden routes. This is a navigation-specific audit. The corpus has no shared release clearance.

## Baseline before training

Path A EMA, step 10,000, CPU FP32. The table counts pairs where both four-way choices were correct. Singleton accuracy alone can reward a direction preference. Controls have the same answer on both sides, so score them separately.

| Burrow iterations | Forced and visible / 50 | Memory, 2–4 / 150 | Memory, 6–8 / 150 | Both backtracking tasks / 100 |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | 0 | 0 |
| 4 | 0 | 0 | 0 | 0 |
| 8 | 0 | 0 | 0 | 1 |
| 12 | 0 | 0 | 0 | 2 |
| 16 | 0 | 0 | 0 | 3 |

At 12 iterations the model answered 154/600 memory rows correctly. Its four-way choices across all 1,000 full histories were N 742, S 246, E 12 and W 0. The highest-scoring token over the entire vocabulary was never a bare direction. It reproduced 0/100 full reference traces. The repeat run reproduced all direction scores and episode trajectories.

In 36 independent 4×4 to 6×6 episodes, Path A solved 0, hit walls on 76.1% of attempts and looped in all 36. The one-move baseline solved 20 and observable DFS solved 36. The scorer reports 95% Wilson intervals per independent pair or layout. It also reports changes of choice, suffix-only scores and a secondary two-choice score using the candidate branches. The suffix shows the shared trip for memory and only the current observation for backtracking. Identical suffixes with opposite labels necessarily yield zero complete pairs for a deterministic policy.

Trace checks compare every greedy next token along the reference, separately reporting the answer given the correct trace and the complete sequence including EOS. The default checks ten validation pairs per task at 12 iterations. Use `--trace-pairs 0` to skip them. Free runs also use 12 iterations independently of the decision sweep.

## Three continuations on a training host

Run each arm separately on an available CUDA host with the audited `release_v1`, the original Path A EMA and all five replay domains. The default paths follow the Hula release runner. Use `train --help` to override paths. Missing replay or a mismatched checkpoint stops training. The runner uses native PyTorch operations.

```sh
python -m maze_loop_fuel train continued
python -m maze_loop_fuel train direct
python -m maze_loop_fuel train drop
```

The [trainer](train.py) starts each arm from the same EMA with a fresh MuonAdamW optimizer. It uses 50 warmup steps, cosine decay, and EMA from step 750. Each update has three logical 20-row batches and one replay batch. General examples follow the final Path A mix with full math traces and a 10% anchor probability elsewhere. Each arm advances the same release stream even on replaced slots. Over 1,000 updates, 48,000 presentations are shared. The remaining 12,000 are release rows, direct maze answers or maze answers with shrinking traces.

The [sampler dry run](schedule.py) covered every training pair once in the same order in both maze arms. The step-dropping arm used 3,000 full traces, 6,000 progressively shortened examples, then 2,700 direct answers and 300 one-step anchors. Nonpadding maze inputs totaled 3,088,080 tokens for direct supervision and 3,204,940 for step dropping. Long release batches split into two halves with a common loss denominator. Logs include batch fingerprints, replay domain, Burrow depth, elapsed time and token totals.

Score each resulting checkpoint with `python -m maze_loop_fuel score --device cuda --ckpt PATH`. Compare the step-250 trace metrics, final direct choices on long delays, matched-length chain depths, control stability and fresh solves against both other arms. A gain on these constructed paths alone cannot establish general planning or transfer. Before considering the shared mix, compare entity tracking, pointer chasing, PrOntoQA depth and Lua execution on the existing held-out evaluations.
