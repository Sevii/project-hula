# Hula Arcade RL on CPU

All 13 environments share `reset`, `step`, `observe` and `replay`. A model receives only `obs.text` and `obs.actions`. A native `DirectPolicy` can play greedily with `policy.act(obs.text, obs.actions)`. The training CLI targets Expedition. The [chance games](../chance/README.md) also support matched rollouts with `policy.chance_group` and optimizer steps with `reinforce`. See the [longer-route curriculum and paired training results](ROUTES.md), [game rules](../expedition/README.md) and [experiment plan](../RL_PLAN.md).

| Game ID | Difficulty | Reward |
|---|---|---|
| `crate`, `rail`, `code`, `shell`, `forge` | 1 warm-up, 2 Twin A, 3 Twin B | 1 for a win, 0 otherwise |
| `maze` | 1–8 selects a 2×2 through 9×9 maze | Native [maze reward](../../maze_loop_fuel/rl/README.md), including progress and efficiency |
| `expedition` | 1–5 selects Tiny through Expert | Banked supplies after fees, zero if late |
| `orchard`, `lantern`, `ferry`, `beacon`, `scout`, `towers` | 1–5 per game. Seeds 0 and 1 are public twins. Higher seeds generate scenarios | [Game-specific terminal score](../chance/README.md), including any information fees |

For example, use `ArcadeEnv("forge", difficulty=2)` to play the first Number Forge twin. Maze keeps all four directions available, including blocked moves. The original puzzles keep their existing action costs. These fifteen fixed rounds are public regression checks. Maze and puzzle replays use `arcade-rl-v1` for the Python replay reader. Chance games use `arcade-chance-v1` and accept an independent `world` in `reset`. The Expedition browser accepts Expedition records only.

## Play a trip

The environment, generation, replay and split audit use the Python standard library. Run from the Hula root.

```python
from arcade.rl import ArcadeEnv, replay

env = ArcadeEnv("expedition", difficulty=2)
obs, _ = env.reset(seed=1729)
while True:
    print(obs.text)
    action = obs.actions[0]  # Replace with choose(obs.text, obs.actions).
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        print(info)
        break

states = replay(env.replay())
assert states[-1] == obs.state
```

- `difficulty=1..5` generates islands from 3×3 through 7×7. `scenario="tiny"` selects a named demo. `scenario=entry.island` reuses an audited layout. Use `scenario=generate_route(3, 27)` with `generate_route` from `arcade.rl` for a longer practice trip. `reset(seed=...)` reproduces the layout and hidden events. Override only the latter with `reset(world=...)`.
- `obs.state` is immutable and public. A Lua callback accepts this state. `brief=True` omits the instructions from the text. The [shell protocol](../expedition/README.md) also works on generated maps.
- Home and late are terminal. An optional `max_steps` cutoff truncates unfinished trips, which the trainer rejects. An invalid action raises without spending time. Reset before stepping after either stop.
- A replay includes the private world. Keep it out of prompts. Each object in a rollout log's `episodes` array can be saved as JSON and loaded into the [offline player](../expedition/index.html). Generated trips use `expedition-v2` with an explicit deadline. The player still accepts `expedition-v1`.

## Reproduce the pilot

Use a fresh directory for each output. Existing results live under the Git-ignored `arcade/outputs/rl/` folder. Model commands use the local Hula environment, a trusted checkpoint, the pinned tokenizer and two CPU threads by default. No network or GPU is required.

```sh
base=arcade/outputs/rl/reproduction
data="$base/islands/manifest.json"
parent=runs/mantis_hive/mantis_hive_pilot_100m_h100_v1/recovered/ckpt_final_ema.pt

python3 -m arcade.rl build --out "$base/islands"
python3 -m arcade.rl audit "$data" --solve

.venv/bin/python -m arcade.rl probe "$data" --ckpt "$parent" --out "$base/frozen"
.venv/bin/python -m arcade.rl compare "$data" "$base/frozen" \
  --lua arcade/expedition/coast.lua --ckpt "$parent" --out "$base/comparison.json"
.venv/bin/python -m arcade.rl smoke "$data" --ckpt "$parent" --out "$base/smoke"
```

For a quicker probe, add `--tiers 1 --groups 4`. Omit both optional policies from `compare` to run only the standard-library checks. The Lua policy needs Node and the repository's pinned Lua WASM worker.

### Splits and difficulty

The seed-1729 manifest has digest `4c0053eee975237b5c89ecb445487463786aa0c1d5dfd6e8837480fcd0dd95ca`. Splits count distinct geometries. Each family includes every rotation, reflection, reward change, deadline and weather or site draw on that geometry. The five original islands are excluded. Use one frozen manifest throughout an experiment. Independently generated manifests can share families.

| Tier | Board | Ticks | Train | Validation | Test | Transfer |
|---|---|---|---:|---:|---:|---:|
| 1 | 3×3 | 4–6 | 8 | 2 | 4 | 0 |
| 2 | 4×4 | 6–8 | 112 | 30 | 60 | 0 |
| 3 | 5×5 | 8–12 | 136 | 32 | 64 | 0 |
| 4 | 6×6 | 12–16 | 0 | 0 | 0 | 32 |
| 5 | 7×7 | 16 | 0 | 0 | 0 | 32 |

The generator guarantees at least one bankable cache near home. A short route can therefore earn points even on large maps. Track value left behind and forecast decisions when interpreting scores. The generator caps exact planning at 12,000 cached states per opening. It rejected 70 over-budget candidates, 172 duplicates or reserved maps and five trivial maps. The cap biases the largest tiers toward cheaper planning problems.

The companion `analysis.json` contains exact public opening values and solver work. The trainer never reads it. On 61 paired islands a single changed cache reverses the unique best opening. On 197 control pairs the same kind of change preserves it. Twins are reserved for diagnostics. The current sampler uses base islands only. The full solver audit matched predicted and realized means over all 770 maps and 4,116 worlds.

## First CPU results

The local Mantis-Hive 50M EMA checkpoint used nine cycles, full prompts and temperature 1. Each tier had 64 groups of four sampled trips. Tier 1 reused its eight training families. Tiers 2 and 3 each used 64 distinct training families. These are measurements on training islands before optimization.

| Tier | Groups with different scores | Returned | Positive score | Sampled Hive | Greedy Hive | Uniform | First legal | Adjacent cache | Coast Lua | Solver |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 50/64 | 62.5% | 40.2% | 1.67 | 1.13 | 1.35 | 1.09 | 3.13 | 3.84 | 5.88 |
| 2 | 45/64 | 51.2% | 32.4% | 1.55 | 1.13 | 2.10 | 0.80 | 4.25 | 6.84 | 12.25 |
| 3 | 42/64 | 54.7% | 32.0% | 1.55 | 0.48 | 2.03 | 0.52 | 3.75 | 7.73 | 17.80 |

The last seven columns are mean banked scores on the same layout and hidden world per group. The uniform baseline averages over possible action sequences exactly. The solver makes decisions from public information and earns the realized score in the chosen world. The probe took about 4.5 minutes on two CPU threads.

All three tiers cleared the planned 16/64 variation threshold. The adjacent-cache policy beats frozen Hive on every tier with only two moves. This motivated a [second, disjoint set of islands](ROUTES.md) where all supplies require a longer route.

The separate tier-1 smoke test produced rewards of 0, 12, 0 and 13. The largest absolute difference in sampled and recomputed log probabilities was 0.00000167. One AdamW update ran successfully and the weights were discarded. Greedy score on the single validation family stayed at zero. This check establishes that the training path works. Learning and transfer remain unmeasured.

## Train from a checkpoint

`smoke` attempts one optimizer step on the lowest available training tier, evaluates one validation family and discards the weights. To retain checkpoints, use `train`. This short example assumes the shell variables above.

```sh
.venv/bin/python -m arcade.rl train "$data" --ckpt "$parent" --out "$base/train" \
  --tiers 1 2 3 --updates 3 --every 1 --validation-limit 1
```

Each group samples four independent trips on one training layout and world. The sampler cycles through the selected tiers and reshuffles each deck after exhausting it. Matching the world prevents a policy from changing unrelated random outcomes by taking more steps. Identical observations within a step can share logits. Each episode still draws its own action. Rollout logs contain the private map, world, actions, stop, reward, decision entropy, prompt-token count and sampling seed.

The trainer uses REINFORCE with a leave-one-out baseline. It replays the sampled choices under the same legal action set, checks log probabilities, clips the gradient norm to 1 and applies AdamW at `3e-6`. Forced moves contribute zero gradient. A tied group leaves Adam untouched. The default group cap is four times the requested updates. Hitting that cap before the target raises an error and writes a summary.

Greedy validation enumerates each selected family's worlds before training and at checkpoint time. Omit `--validation-limit` to evaluate all validation families for the selected tiers. Validation uses an exact public-information solver for regret only. Training uses realized terminal points. No model evaluation uses test or transfer families here.

To resume, pass the same settings, an intermediate `stepN.pt` as `--ckpt`, `--resume` and a fresh output directory. N counts sampled groups. The recipe preserves the original total update target. With a reduced-width Hive model, the resumed and uninterrupted CPU runs produced identical weights. Checkpoint files include optimizer state and may be large.

## Checks

```sh
.venv/bin/python -m pytest arcade -q
.venv/bin/ruff check arcade
.venv/bin/ruff format --check arcade
```

The [environment tests](test_environment.py) cover all 64 demo worlds, public information, cutoff handling, generated shell and browser replay, and split contamination. The [training tests](test_training.py) cover exact action masks, sampling reproducibility, probability replay, tied rewards, optimizer changes and resume.
