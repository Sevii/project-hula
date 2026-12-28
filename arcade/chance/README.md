# Six games of chance

[Open the offline player](index.html) or run `python3 -m arcade.chance orchard --seed 1` from the repository root. Type one of the letters on the last line. Level 1 of Two Orchards gives you one day in Twin A and two days in Twin B. With the extra day, learning the yield of the unknown tree becomes worthwhile.

## Games and difficulty

Each game has five tiers. These are design settings. How hard they are for a particular model still needs to be measured. The table describes the generated scenarios. The [worked examples](../CHANCE.md) sometimes vary the horizon within a tier to isolate a decision.

| ID and skill | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| `orchard` · exploration | One harvest | 2–3 days of noisy yields | 3–5 days | 6–8 days | 10–16 days with travel costs |
| `lantern` · optimal stopping | Bank or draw once | Find a key, then open a vault | Plan 3–5 turns | Two bags | Carry one shield across both bags |
| `ferry` · deadlines | One crossing | Adapt after the first delay | Four crossings | Infer fixed weather over six crossings | Eight crossings, one express pass |
| `beacon` · belief updates | One report | Buy another reading | Up to three more readings | Spot repeated sensor IDs before rescue | Track a moving boat, up to seven listens |
| `scout` · value of information | Buy a perfect report | Interpret a free clue first | Screen before a perfect inspection | Up to five noisy reports | Three independent prizes share a fee budget |
| `towers` · shared failures | Compare local and remote | Observe a neighbor first | Four sites share power | Allocate charges across six sites | Nine sites on two grids |

| Game | Legal commands when available | Terminal reward |
|---|---|---|
| Two Orchards | `F` familiar, `U` unknown | Total fruit |
| Last Lantern | `B` bank, `D` or `E` draw from a bag, `V` open vault | Banked crystals |
| Storm Ferry | `B` bridge, `F` ferry, `X` express | 1 on time, 0 late |
| Beacon Bay | `W` west, `E` east, `L` listen | 1 for a rescue on tiers 1 and 4. Other tiers pay 100 for a rescue and charge for every listen |
| Scout’s Fee | `R` red, `B` blue, `S` buy a report, `I` inspect | Prizes less all fees |
| Signal Towers | `P` local, `R` remote | Successful signals |

Rewards are zero until termination. A wrong guess can leave a negative net score after fees. A cutoff is a prefix that can be replayed. Compare returns and regret within a game and tier because units and stakes vary.

## Small model interface

`seed` selects the public scenario. Seeds 0 and 1 are Twin A and Twin B. All 30 pairs have opposite preferred openings. Seeds 2 and above generate practice scenarios. `world` controls hidden outcomes independently. Reusing a world keeps event draws indexed by their source and position. For example, harvesting the familiar tree leaves the next unknown harvest untouched.

The shell runner draws a fresh world by default. Python's `ArcadeEnv.reset` derives a repeatable default world from the scenario seed. Pass explicit worlds to compare models or repeat a scenario with different outcomes.

```sh
python3 -m arcade.chance ferry --level 2 --world 42
printf 'U\nF\n' | python3 -m arcade.chance orchard --seed 1 --world 3 --json
python3 -m arcade.chance scout --lua arcade/chance/scout.lua --world 3
python3 -m arcade.chance beacon --level 5 --oracle --world 17 --out arcade/outputs/rescue.json
python3 -m arcade.chance lantern --level 1 --values
```

Text and JSON modes accept one action per line. `--moves UF` supplies a fixed sequence or prefix. JSON emits one object per observation, including the terminal state. Lua implements `local function decide(s)` and returns one letter. Both formats expose `text`, `actions`, `done`, `score` and public game fields. Fractions are strings such as `"3/5"`. The [example Lua policy](scout.lua) handles tier 1 and uses the same bounded Node/WASM worker as Expedition. `--ckpt PATH` scores legal letters with a local Hula checkpoint on CPU by default.

Only give the model the public observation. Private replays include the world. The solver, rewards after the move and browser feedback stay outside the model input.

```python
from arcade.rl import ArcadeEnv, replay
from arcade.chance import optimal
from arcade.chance.assessment import grade, evaluate_twins

env = ArcadeEnv("ferry", difficulty=2)
obs, _ = env.reset(seed=0, world=42)
while True:
    print(obs.text)
    action = optimal(obs.state)  # Or policy.act(obs.text, obs.actions)
    obs, reward, done, cutoff, info = env.step(action)
    if done or cutoff:
        break

record = env.replay()
assert replay(record)[-1] == obs.state
print(grade(record))
print(evaluate_twins(optimal, "ferry", 2, worlds=range(32)))
```

## Decision quality and training

`action_values(state)` computes each action's expected terminal score as an exact fraction, assuming optimal choices after every possible observation. `grade(record)` reports the realized score and the value given up on each decision. Tied best actions have zero regret. `evaluate_twins` reports the fraction of matched worlds with both openings optimal, the optimal-action rate, mean decision regret and sampled mean score. Forced moves are excluded from the decision averages. The score depends on the sampled worlds. The expected values use the full probability tree.

The [RL package](../rl/README.md) supports matched direct-action rollouts. With an initialized `DirectPolicy` and optimizer, use a training row and choose a fresh private world per group.

```python
from arcade.chance.catalog import load
from arcade.rl.train import reinforce

rows = load("arcade/outputs/chance-v1.json")
row = next(r for r in rows if r["split"] == "train" and r["game"] == "scout")
paths = policy.chance_group(
    row["game"], row["difficulty"], row["seed"], world=42, samples=8, seed=7
)
report = reinforce(policy, optimizer, paths)
```

The policy seed controls action sampling. A group shares a scenario and hidden world. The optimizer uses realized rewards. Keep the solver and validation and test rows outside the training loop. The existing `arcade.rl train` command uses Expedition manifests.

## Reproducible practice catalog

```sh
python3 -m arcade.chance.catalog --out arcade/outputs/chance-v1.json
python3 -m arcade.chance.catalog --audit arcade/outputs/chance-v1.json
```

Generation writes a new file and refuses to overwrite an existing one. The JSON entries contain only game, difficulty, seed and split. Each scenario has a unique best opening. The generator reports action frequencies because some choices are optimal much more often than others. A fixed-action baseline is useful when comparing models.

| Tier | Per game | All six | Train | Validation | Test |
|---|---:|---:|---:|---:|---:|
| 1 | 200 | 1,200 | 960 | 120 | 120 |
| 2 | 500 | 3,000 | 2,400 | 300 | 300 |
| 3 | 1,000 | 6,000 | 4,800 | 600 | 600 |
| 4 | 500 | 3,000 | 2,400 | 300 | 300 |
| 5 | 300 | 1,800 | 1,440 | 180 | 180 |
| **Total** | **2,500** | **15,000** | **12,000** | **1,500** | **1,500** |

[Family checks](catalog.py) exclude the public twins and avoid reusing closely related setups across tiers and splits. For instance, two ferry routes differing only in deadline belong to the same family, as do orchard setups with proportional rewards and identical yield and travel rules. The audit checks those keys, distinct starting prompts and split sizes. This does not guarantee equal task difficulty or eliminate every possible shortcut.

## Offline demos

The player has two scenarios per game and tier, each with eight fixed sample worlds. **New deal** cycles through the worlds. **Replay deal** repeats exactly. Switching twins preserves the world number. **Model input** shows the prompt verbatim. Post-move values are rounded for display. The eight deals are for learning the rules and can have different frequencies from the underlying probabilities.

After changing rules or prompts, run `python3 -m arcade.chance.web` to rebuild `deck.js` from Python. The browser uses precomputed transitions, so it needs no server or dependencies. The regression suite compares the bundled deck to a fresh build.
