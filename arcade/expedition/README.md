# Expedition

[Play offline](index.html) · [Tiny Lua example](tiny.lua) · [All-island Lua example](coast.lua) · [Python environment](game.py)

Bring back as many supplies as possible before time runs out. Each turn the model sees the current map, clock, cargo, forecast fee, known weather and legal actions. Its entire reply is **one letter**. The interface stays the same from a 3×3 island through a 7×7 island.

Run the commands below from the Hula root.

```sh
python3 -m arcade.expedition
python3 -m arcade.expedition --level medium --brief
python3 -m arcade.expedition --lua arcade/expedition/tiny.lua --eval
```

### Text and shell control

The full prompt contains the rules. A controller that already knows them can use `--brief`. The first Tiny state looks like this.

```text
H~9
2##
?##
x=1 y=1 t=4 loot=0 fee=0 sky=?
E~ S2
Pick E S F
```

Here `E~` means a ford to the east and `S2` means two supplies to the south. Reply `F` for a forecast, `E` to enter the ford or `S` to take the supplies. The map is updated in place, so the model needs no transcript. With the local Lua SFT tokenizer, the five opening observations take 41–82 tokens in brief mode and 147–188 with the rules, before chat formatting.

| Symbol | Rule |
|---|---|
| `N E S W` | Step one tile. North goes up. Each land step takes one tick. |
| `H` | Camp. The first return ends the trip. Arriving exactly at zero ticks counts. |
| `F` | Buy the forecast once at camp before leaving. No ticks spent. Deduct one supply on return, even if the trip started with none. |
| `1`–`9` | Automatically gather the displayed supplies. The tile then becomes an empty path. |
| `?` | Each site independently contains 8 supplies or a rock with equal probability. Trying it costs one tick. A rock blocks entry, leaves you in place and remains visible. |
| `~` | Entering a ford costs one tick in sun or three in a storm. Weather is equally likely, fixed across the island and revealed by the forecast or first ford. |
| `.` and `#` | Empty path and impassable rock. |

Score is `max(0, loot - fee)` at home and zero if late. A trip with time left at camp ends immediately upon return. A move longer than the remaining budget times out at the departure square. Known walls and off-map moves are excluded from the action list.

For pipes, `--json` writes the initial public state and one updated state per input line. Send a plain letter followed by a newline. Check `status` for `home` or `late` before sending another action. Bad input leaves the state unchanged, prints a diagnostic on stderr and repeats the observation on stdout. This is a line protocol. Input is never executed as shell code.

```sh
printf 'F\nS\nS\nN\nN\n' | python3 -m arcade.expedition --seed 1 --json
python3 -m arcade.expedition --seed 1 --moves FS --brief
python3 -m arcade.expedition --level expert --oracle --seed 5 --out arcade/outputs/expert-trip.json
```

`--moves` runs a complete or partial prefix and exits. Use the same seed and variant to resume by replaying the prefix plus the next action. For interactive play, omit `--moves`. `--out` creates a new replay file. Use **Load replay** on the Expedition page. Replay files contain the private world identifier, so keep them outside model prompts.

### Lua control

Write one function. Return an available letter from `s.actions`. This example plays the original Tiny map.

```lua
local function decide(s)
    if s.actions:find("F") then return "F" end
    if s.sky == "sun" then
        if s.loot == 0 then return "E" end
        return "W"
    end
    if s.y == 1 or s.S == "?" then return "S" end
    return "N"
end
```

```sh
python3 -m arcade.expedition --lua - --eval < arcade/expedition/tiny.lua
python3 -m arcade.expedition --level hard --lua arcade/expedition/coast.lua --eval
```

The Lua table and shell JSON have the same fields.

| Fields | Meaning |
|---|---|
| `x y hx hy` | Current and home coordinates, one-based from the top left |
| `map` | Row strings. In Lua, `s.map[s.y]:sub(s.x, s.x)` reads the current tile. |
| `N E S W` | Neighbor symbols, including `#` at the edge |
| `t loot fee sky` | Remaining ticks, supplies held, amount owed and weather (`?`, `sun` or `storm`) |
| `actions` | Available letters as a string, empty after the trip |
| `status score` | `playing`, `home` or `late` and the banked score |

Lua uses Node and the repository's pinned `data/lua_sft/lua.wasm` via the [maze worker adapter](../../maze_loop_fuel/rl/lua.py). Each uncached call runs in a fresh, restricted Lua 5.4 VM with a two-second timeout and a 16 KiB source cap. Keep decisions stateless. Only the function's return value counts. Printing an action, returning an illegal action or failing to run stops evaluation. The adapter maps the legal choices to the worker's four output slots. At most four choices are available because the forecast is offered only at the corner camp.

### Python and checkpoints

```python
from arcade.expedition import Expedition, action_values

game = Expedition(level="tiny", seed=1)
print(game.state.brief())
print(action_values(game.state))  # evaluator only
state = game.step("F")
print(state.sky, state.actions)  # storm ES
for letter in "SSNN":
    state = game.step(letter)
assert state.score == 9
```

Use `play(choose, level="tiny")` for an existing arcade controller with signature `choose(prompt, choices)`. For structured observations, call `game.step(action)` and read `game.state.view()`. `evaluate(choose, level="hard")` takes a deterministic `State -> letter` callback and reuses its first decision at identical public states. `optimal` and `lua_policy(source)` both implement this callback. Keep the game object private. Pass only the public state to the decision function.

A trusted native Hula checkpoint can play directly. The runner uses the same greedy next-token scoring and tokenizer checks as the original arcade. Add `--brief` only for models familiar with the rules. Use `--eval` instead of `--seed` and `--out` to evaluate all outcomes.

```sh
.venv/bin/python -m arcade.expedition \
  --ckpt runs/shrew16/shrew16_sft_v9_ep3_lr5e5/ckpt_final.pt \
  --tokenizer data/lua_sft/tokenizer.json \
  --seed 1 --out arcade/outputs/shrew-trip.json

python3 -m arcade.expedition --seed 1 --lua arcade/expedition/tiny.lua
```

The offline player includes [these two recorded trips](recordings.js) under **Player**. Shrew16 v9 entered the storm ford and reached nine supplies with no time to get back. The Lua policy bought the forecast, took the southern route and banked nine points. **Restart** keeps the same hidden outcomes. **New trip** draws another world for the selected level.

### Scoring decisions across chance outcomes

A world fixes the weather and every unknown tile before the first move. `--seed` selects one world modulo the world count. With no seed the environment samples one uniformly. `--variant N` independently changes the orientation and cache values. Variant zero uses the original board. These are five handcrafted layouts with variations. More seeds change hidden outcomes without creating new topologies.

Use `--island-seed` to generate a new layout at the selected level. This works with text, shell JSON, Lua and checkpoints. The generated replay includes its deadline and can be opened in the same offline player. For training, use the [audited RL splits](../rl/README.md). Raw generated seeds can repeat a layout from another split.

```sh
python3 -m arcade.expedition --level medium --island-seed 27 --seed 1 --json
python3 -m arcade.expedition --level easy --island-seed 27 --seed 1 \
  --lua arcade/expedition/coast.lua --out arcade/outputs/coast-generated.json
```

For a [longer route](../rl/ROUTES.md), replace `--island-seed` with `--route-seed` at Easy through Expert. Every supply cache and unknown site requires a round trip of at least 4, 6, 8 or 10 moves respectively. A dry route always works even if every hidden site is a rock.

The reference solver averages the public possibilities for each action, then plans optimally from the resulting observations. It never reads the seed. `--eval` tests every world with equal weight. Regret is the optimal expected score minus the policy's mean score. A lucky or unlucky draw alone cannot determine this metric.

| Level | Map | Ticks | Worlds | Optimal mean | Coast Lua mean |
|---|---:|---:|---:|---:|---:|
| Tiny | 3×3 | 4 | 4 | 6.5 | 6.5 |
| Easy | 4×4 | 6 | 4 | 7 | 6.5 |
| Medium | 5×5 | 8 | 8 | 7 | 5 |
| Hard | 6×6 | 12 | 16 | 11 | 6 |
| Expert | 7×7 | 16 | 32 | 11.875 | 4 |

The table uses variant zero. [Coast](coast.lua) always buys information and considers straight out-and-back paths. It returned in all 64 worlds. On Easy, the safe route already gives seven supplies and buying the forecast reduces its value. On Tiny, starting east is worth 4.5, south is worth 6 and buying the forecast is worth 6.5. That makes always buying and never buying distinguishable strategies.

Run `.venv/bin/python -m pytest arcade -q` for Python, Lua, shell and browser parity checks. Node is needed for browser parity and the pinned WASM binary is needed for the Lua tests.
