# Maze RL pilot for Mantis-50M

The pilot trains two kinds of policies on the same maze starts. One chooses the next move at every turn. The other generates a Lua function once and reuses it on every board in its batch. The first verified architecture is **Mantis-Hive, 50,331,312 parameters**. Other architectures need a Hula checkpoint loader, tied vocabulary head, final hidden states and, for unrestricted Lua, compatible batched KV decoding.

## Run locally

The [curriculum readiness probe](readiness.py) samples four candidates on each of 64 starts per tier with no optimizer. The [Raptor recipe](../../queues/mantis_raptor_maze_probe_v1.yaml) pins the checkpoint. To audit a completed probe, replace `--ckpt PATH` with `--verify` and keep the same parent hash, inputs and output directory. The audit reconstructs the starts, replays the recorded moves and checks each score and tier decision. See the [curriculum report](../../docs/results/training_curriculum_v1.md) for the full results.

Use the Hula checkout and its virtual environment. The simulator itself needs only Python. Model training uses PyTorch and the project tokenizer. Lua uses Node on PATH and the project's pinned Lua 5.4 binary at `data/lua_sft/lua.wasm`. Neither machine needs Docker. No model download or trained checkpoint is required for the checks below.

From the Hula root, use the existing [pilot data](../README.md). If absent, run `python -m maze_loop_fuel build` then `python -m maze_loop_fuel audit` once with the default seed. Keep the audited data in place. The RL loader can rebuild the 600 training starts in memory when the [reuse files](../reuse/README.md) are absent.

```sh
.venv/bin/python -m maze_loop_fuel.rl audit
.venv/bin/python -m maze_loop_fuel.rl smoke
.venv/bin/python -m maze_loop_fuel.rl smoke --warm-lua
.venv/bin/python -m pytest -p no:cacheprovider maze_loop_fuel/rl
```

Use `--output PATH` after either smoke command to save a new JSON report. Both checks discard their weights. The full check takes more memory than the unit tests, which use a reduced-width Hive model.

## What the CPU run established

These are optimizer and simulator checks on **one 4×4 training board**. Each arm started from the same random seed, using four Hive cycles. No trained 50M checkpoint was used.

| Policy | Samples | Reached goal | Observed update |
| --- | ---: | ---: | --- |
| Direct actions | 4 | 0 | Different partial progress gave a nonzero gradient |
| Guided Lua | 4 | 3 | Sampling five program choices changed the weights |
| Unrestricted Lua, eight-token limit | 4 | 0 | All four had syntax errors. The optimizer correctly skipped the group |
| Unrestricted Lua after supervised warm-up, 64-token limit | 6 | 4 | Four programs reached the goal, two looped. The RL update changed the weights |

The [warm-up check](smoke.py) taught two simple first-open-direction functions, one preferring south and one preferring east. After 22 supervised updates, the model reproduced those two functions without a decoding constraint. The south-first function reached the goal in six moves. The east-first function looped. A fresh AdamW optimizer then applied one reinforcement learning update. The largest difference in summed log probability divided by sequence length between sampling and replay was below 1e-7. This exercise establishes that sampled code, game outcomes and gradients are connected. It cannot measure improvement or generalization.

Local reports are [random initialization](../outputs/rl_v1/hive_cpu.json) and [warm Lua](../outputs/rl_v1/hive_warm_lua_cpu.json). Like other pilot outputs, these files are ignored by Git.

## Environment contract

```python
from maze_loop_fuel.rl import MazeEnv

env = MazeEnv(size=5)
observation, info = env.reset(seed=1729, rotation=0)
observation, reward, terminated, truncated, info = env.step("E")
```

The step interface uses the Gymnasium return convention without a package dependency. Supply `MazeEnv(Start(board, prefix, paired=True))` to resume an audited twin. The prefix is replayed before training, preserving visits and the original step budget. A wall hit consumes a move and another visit to the same cell. Reaching the goal or visiting a cell four times terminates play. The budget truncates at twice the number of cells. Reset before taking another action.

The observation contains the goal and a copy of the history. Each turn contains the position, four wall distances and the previous action from that position if already taken. A policy never sees graph edges, the seed, a shortest path, the expected direction or intermediate distance feedback. Invalid Python actions raise an exception. Lua syntax, runtime, timeout and return-value failures receive zero for the affected episode. A missing runtime or mismatched WASM binary stops the job.

### Rewards

* **Full games** receive 0.70 for reaching the goal, plus 0.20 times path efficiency and 0.10 times best progress. Efficiency is shortest distance divided by actions taken on success and zero on failure. Progress measures the largest fractional reduction in distance during the episode. Only the evaluator knows these distances. All nonterminal rewards are zero.
* **Twins** reproduce the [v1 reward](../reuse/score.py). One quarter each comes from first-move accuracy, both first moves correct, goal rate and mean efficiency from the resumed positions. Each individual terminal result contains three terms. Pass adjacent complete pairs to `environment.summarize` for the joint term. Invalid programs lose credit even for earlier correct moves.

### Training and evaluation boundaries

The default `mixed` schedule alternates a batch of procedural games with a batch of complete training pairs. The game curriculum moves from 4×4 through 5×5 to 6×6. `--batch-size` counts games or whole pairs. Select `--source games` or `--source pairs` to isolate one task. The schedule is generated before sampling and has a fingerprint. Repeating the seed, number of groups, source and batch size gives matched starts across modes.

Procedural training rejects all 12,089 protected layouts, including symmetries of the original pilot, Tiny MazeEval, demo boards, the first 128 fresh boards and all 50 Arcade v1 dev/test mazes. It also rejects matching opening observations for Tiny, fresh and Arcade. This changes the [seed-1729 schedule](../../docs/reviews/maze_rollouts_v3.md). Twins come from the 600-pair checked training roster. Training has no evaluation split argument. The evaluation command uses one greedy policy on the chosen splits. It never updates weights or selects candidates. For Lua, the same generated program plays every evaluation split.

| Evaluation split | Unit | Main measurement |
| --- | ---: | --- |
| fresh | 36 unseen games | Solves, efficiency, wall hits, loop rate |
| tiny | 20 fixed games | Compatibility with Tiny MazeEval |
| val | 300 pairs | Both first moves correct |
| long | 150 pairs | Both correct after a longer delay |
| control | 50 pairs | Same first move and both correct after an irrelevant change |

The `--limit` flag counts complete games or pairs per split. Use unmodified splits for reported results. Keep evaluation output separate from training and choose recipes using training probes. The episode logs contain private boards and trajectories.

## Train from a checkpoint

Use a trusted Hula checkpoint with the pinned tokenizer. All output directories below are new. The examples use the desktop's planned 100M-position Hive pilot EMA. On CPU omit `--device cuda`. Set global options such as `--pilot`, `--reuse` and `--workers` before the subcommand.

```sh
parent=runs/mantis_hive/mantis_hive_pilot_100m_v1/ckpt_final_ema.pt
base=runs/mantis_hive/maze_rl_demo
python -m maze_loop_fuel.rl --device cuda probe lua --ckpt "$parent" --out "$base/probe" --steps 4 --batch-size 2
python -m maze_loop_fuel.rl --device cuda train direct --ckpt "$parent" --out "$base/direct" --steps 30 --batch-size 2 --microbatch 1
python -m maze_loop_fuel.rl --device cuda train guided --ckpt "$parent" --out "$base/guided" --steps 30 --batch-size 2 --microbatch 1
```

`direct` uses the exact MazeEval prompt and samples among all four letters, including blocked moves. `guided` samples two booleans controlling visible-goal behavior and unvisited-neighbor preference, then a permutation of directions. The host supplies the Lua control flow. Only the five sampled choices receive gradients. Keep guided results separate from full code synthesis results.

`lua` samples the entire body after `local function decide(h, gx, gy)` using the [existing policy prompt](../lua_policy/generate.py). It sees no board. The default cap is 640 tokens. Each move runs in a restricted Lua VM with a two-second process limit. Only the return value of the trusted observation call counts. Identical program and observation calls can reuse a cached result. Each candidate receives the same boards. Failed submissions have no fallback action.

Inspect `probe/summary.json` for groups with different rewards and check the generated functions in `rollouts.jsonl`. If every sample fails, build valid-program coverage with supervised Lua practice before spending a larger RL budget. A guided policy can still train independently. When free generation produces varied rewards, run the unrestricted arm from the same parent.

```sh
python -m maze_loop_fuel.rl --device cuda train lua --ckpt "$parent" --out "$base/lua" --steps 30 --batch-size 2 --microbatch 1
python -m maze_loop_fuel.rl --device cuda eval lua --ckpt "$base/lua/ckpt_final.pt" --out "$base/lua/eval" --splits fresh tiny val long control
python -m maze_loop_fuel.rl --device cuda eval direct --ckpt "$base/direct/ckpt_final.pt" --out "$base/direct/eval" --splits fresh tiny val long control
```

### Updates and recovery

The trainer uses the project's REINFORCE leave-one-out estimator. The default group contains four independent samples. A direct sample includes all of its actions on the selected starts. A program sample contains one completion, regardless of how many times the simulator runs it. The loss multiplies the sum of sampled log probabilities by the candidate's advantage, averaged across the group. Sampling and gradient replay use identical temperature and action support. The trainer checks replay probabilities, clips the gradient norm at 1 and uses AdamW at 3e-6 with zero weight decay. This pilot has no KL penalty or general-data replay. Compare retention separately before longer runs.

The trainer logs each group, skips tied rewards without advancing Adam and fails explicitly if the entire run receives no updates. Checkpoints store the model, optimizer, recipe, schedule digest, update counters and tokenizer identity. Resume from a saved intermediate checkpoint into a new directory using the original recipe and total step count.

```sh
python -m maze_loop_fuel.rl --device cuda train direct --resume --ckpt "$base/direct/step10.pt" --out "$base/direct_resumed" --steps 30 --batch-size 2 --microbatch 1
```

`--steps` counts sampled groups. Use `cumulative_updates` for actual optimizer steps. `train_inputs` and the checkpoint FLOP estimate cover gradient replay only. Shared starts do not imply equal training cost. Compare elapsed time and GPU memory as well as success and pair accuracy.

## Desktop queue

The [GPU checks](../../queues/mantis_hive_maze_rl_smoke.yaml) require the pilot boards, tokenizer and WASM binary. The [checkpoint pilot](../../queues/mantis_hive_maze_rl_pilot.yaml) also needs the [Hive 100M EMA](../../queues/mantis_hive_pilot_100m.yaml). It measures direct and guided baselines, probes unrestricted Lua, then trains and evaluates the direct and guided arms independently. Use the unrestricted training command above after checking validity and reward spread. The queue uses the existing desktop pilot directory because snapshots exclude generated maze files.

```sh
.venv/bin/hula-q doctor --json
.venv/bin/hula-q submit queues/mantis_hive_maze_rl_smoke.yaml --dry-run --json
.venv/bin/hula-q submit queues/mantis_hive_maze_rl_pilot.yaml --dry-run --json
```
