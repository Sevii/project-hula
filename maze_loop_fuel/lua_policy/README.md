# One Lua policy, many mazes

The model completes `local function decide(h, gx, gy)` once, from a [fixed coding prompt](generate.py) without a board. The evaluator calls the same code at every turn. Only Lua receives the wall readings and coordinates. Each call runs in a fresh instance of the project's pinned [Lua 5.4 WASM worker](../../scripts/lua_worker.mjs) with a two-second limit.

`gx` and `gy` are numeric goal coordinates. `h` is a 1-indexed array of observations. For example, the following call asks for a single direction after moving east.

```lua
decide({
  {x=0, y=0, N=0, E=1, S=0, W=0, move="E"},
  {x=1, y=0, N=0, E=0, S=1, W=1}
}, 1, 1)  -- should return "S"
```

The code gets no map, shortest path, seed or expected answer. The host replays the audited histories and checks returned letters against the held-out labels. Full games use the same move, visit and wall rules as Tiny MazeEval. A wrong direction counts as a mistake. Syntax errors, runtime failures and malformed outputs stop the run. There is no fallback policy.

## First check

| Policy | Outcome |
| --- | --- |
| [Written reference](reference.lua) | 1,000/1,000 held-out decisions, 20/20 Tiny MazeEval games, 36/36 fresh games, zero wall hits |
| Trapdoor24 Path A EMA | Generated a 39-token completion including EOS. Valid syntax, then indexed the numeric goal as an array on the first call. |
| Shrew16 v9, three epochs | Hit the 640-token limit. Lua rejected the syntax on the first call. |

Each model received one greedy CPU code-completion attempt, without repair or examples. Mantis Turbo has a native generation path but no checkpoint was available locally. The reference was written to implement the same exploration rule as the labels. Its scores verify the interface, and do not measure learned ability.

## Run from the Hula root

Use the existing [pilot](../README.md) dataset and 36-episode baseline. Use a fresh output name for each generation. The default checkpoint is Trapdoor24 Path A. Pass `--ckpt PATH` for a different trusted local checkpoint using the same tokenizer.

```sh
python -m maze_loop_fuel.lua_policy.generate trial
python -m maze_loop_fuel.lua_policy trial
python -m maze_loop_fuel.lua_policy reference
python -m pytest maze_loop_fuel/lua_policy
```

Artifacts go to `maze_loop_fuel/outputs/lua_policy/NAME/`. The scorer uses the latest local pilot episode log unless `--baseline PATH` selects a particular score directory.

## Using the training data

The 12,000 training rows are inputs and expected outputs for testing candidate functions. They are not 12,000 independent programming specifications. Start with helpers for recognizing visible goals, checking whether a neighbor was visited, and finding the nearest unfinished branch. Give each helper a fixed interface and test it on many histories, including both members of a pair. Keep validation, long-delay, control and full-game results out of training rewards and program selection. Report policy generation separately from direct one-token navigation.
