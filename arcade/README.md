# Hula Arcade

**[Arcade Benchmark v1](benchmark/README.md)** evaluates a one-letter policy across all 13 games and five difficulty tiers. Run `python3 -m arcade.benchmark run --baseline random --split smoke` for a quick check. See the [CPU baseline results](benchmark/RESULTS.md).

**[Expedition](expedition/index.html)** combines navigation, exploration and weather on five islands. Use [one-letter text actions, Lua or a shell pipeline](expedition/README.md) to control a player. The original five games below keep their own replay format.

The [RL package](rl/README.md) shares a step API across all 13 games, including the five puzzles, Maze, six games of chance and Expedition. Expedition also has generated islands, matched rollouts and a direct-action CPU trainer. See the [longer routes and first training results](rl/ROUTES.md) and the [development plan](RL_PLAN.md).

[Open the arcade](index.html) in a browser. The five games run offline, with a warm-up and two related puzzles called **Twin A** and **Twin B** in each. The twins change a small part of the scenario to test whether the player adjusts its plan. Each game keeps your moves while you switch rounds in the same tab.

Choose **Shrew16 v9** under **Player** to watch a recorded checkpoint. Use **Step** or the slider to pause before a decision. **Model input** shows the user message at that point. The board, the replay controls, the separate move log, and the answer key are outside the message. Switch back to **You** to play. Press **R** to restart the round.

**[Play the six chance games](chance/index.html)** offline. Two Orchards, Last Lantern, Storm Ferry, Beacon Bay, Scout’s Fee and Signal Towers each have five difficulty tiers. Try the [15,000-scenario practice catalog and one-letter API](chance/README.md) or read the [worked examples](CHANCE.md).

## What the five games test

| Game | Action | Decision in the twins | How to increase difficulty |
|---|---|---|---|
| Crate Escape | `N E S W` move one cell and push any crate in the way | One wall moves. A tempting push traps the crate. The player must approach from above or below to leave a route to the dock. | Add a second crate and require a specific delivery order. Increase the minimum number of pushes independently of walking distance. |
| Switchyard | `A B` hold one train, `F` flips the exit, `G` lets both go | Both trains approach a shared junction with one flip and three ticks. The initial exit determines which train must wait. | Vary approach lengths, give trains different deadlines and add a second junction. |
| Codebreaker | `1 2 3 4 5` enter one digit per turn | The same two guesses have different feedback on the first row. A guess that cannot be correct can still distinguish every remaining possibility. | Increase code length, then permit repeated digits with feedback limited to each digit's multiplicity. |
| Shell Shuffle | `A B C D` pick a final position | The first swap changes, followed by seven identical swaps. Tracking the ball through the entire sequence changes the answer. | Hold the cup count fixed and vary the swap count. Compare relevant swaps with equally long distractor sequences. |
| Number Forge | `A` add 5, `B` subtract 3, `C` double, `D` halve | Starting at 10, a one-point change in target reverses the best opening. One solution starts by moving away from the target. | Vary the operation set, shortest solution length and need to move away from the target. |

Crate Escape and Number Forge charge a move for blocked or invalid actions. Both keep the current position or value on such attempts. In Switchyard the switch changes before both trains advance simultaneously. A train may enter the junction on the same tick another leaves it. In Codebreaker each guess has three distinct digits. The third digit submits it. Shell Shuffle shows the complete list of swaps and accepts one decision.

## Run a policy

From the Hula root, the random and first-choice controls use only Python's standard library. Pick a fresh path for each output.

```sh
python -m arcade --seed 1729 --out arcade/outputs/random.json
python -m arcade --first
```

To reproduce the [bundled Shrew16 v9 replay](shrew16.js), use the local Hula environment and the matching, trusted checkpoint.

```sh
.venv/bin/python -m arcade \
  --ckpt runs/shrew16/shrew16_sft_v9_ep3_lr5e5/ckpt_final.pt \
  --tokenizer data/lua_sft/tokenizer.json \
  --out arcade/outputs/shrew16-replay.json
```

The default is CPU and the model's normal evaluation depth. Use `--device cuda` or `--depth N` to change them. The checkpoint loader checks tokenizer identity. For older checkpoints lacking identity metadata, pass `--tokenizer-sha256` with the original digest. The policy greedily picks the highest-scoring allowed single token after Hula's chat prefix. It receives a fresh state each turn. Codebreaker includes earlier guesses and feedback. Shell Shuffle includes all swaps. Neither the seed nor the stage number is shown.

Choose **Load replay** in the browser and select the resulting JSON. The player checks that all 15 episodes are present and reproduce their recorded terminal result. It reads the file locally. Reloading the page clears imported runs and human progress.

To plug in a different policy, implement `choose(prompt, choices)` returning one character from the current choices. Stages 0, 1 and 2 are the warm-up, Twin A and Twin B.

```python
from arcade import observe, play

state = observe("forge", 1, "B")
print(state.prompt)
print(play("forge", 1, lambda prompt, choices: choices[0]))
```

### How to interpret a run

The runner reports total wins out of 15 and games where both twins were solved out of 5. **These are fixed public demonstrations.** One pair per game is too little to rank models or establish that a strategy generalizes. The included Shrew16 v9 run, recorded on CPU with six passes, solved the Shell Shuffle warm-up alone. It picked B on every Shell Shuffle round. A constant choice can get that first puzzle right.

For a larger evaluation, keep these examples out of training, split generated levels by layout or underlying task before relabeling, and balance the required first actions. Include twins where the right action stays unchanged. Report successful solves and excess steps per game. For Codebreaker also count how many candidates a guess leaves in the worst case. This gives credit for informative moves independently of lucky guesses.

### Verification

```sh
.venv/bin/python -m pytest arcade -q
.venv/bin/ruff check arcade
```

The [tests](test_arcade.py) replay winning trajectories, check invalid moves, explore the reachable decision states, and compare browser prompts and results to the Python implementation. The browser parity test needs Node.js. The player and Python evaluator work without Node. All additions live in this folder, separate from the shared benchmark registry.

<details>
<summary>Example solutions and why they work</summary>

| Game | Warm-up | Twin A | Twin B |
|---|---|---|---|
| Crate Escape | `EN` | `NESWSEEESEN` | `SENWNEEENES` |
| Switchyard | `GF` | `BGF` | `AGF` |
| Codebreaker | `124` | `342` then `532` | `412` then `413` |
| Shell Shuffle | `B` | `C` | `D` |
| Number Forge | `AC` | `BCAC` | `CBCA` |

- **Crate Escape** has an 11-move limit on each twin. Walking the wrong way first spends two moves that cannot be recovered. Immediately pushing east wedges the crate in a corner.
- **Switchyard** needs the train with the current exit to pass through first. Let both trains move on the second tick, then flip the exit just before the remaining train leaves the junction.
- **Codebreaker** has five possible secrets in Twin A. Each gives different feedback for `342`, even though `342` itself cannot be correct. No guess among the five remaining candidates separates all five. Twin B has four candidates. Several probes work, so scoring only one specific first digit would be misleading.
- **Shell Shuffle** changes only the first swap. Removing it leaves identical prompts and two distinct targets. A deterministic policy using only the remaining swaps cannot get both right.
- **Number Forge** follows `10 → 7 → 14 → 19 → 38` in A and `10 → 20 → 17 → 34 → 39` in B.

</details>
