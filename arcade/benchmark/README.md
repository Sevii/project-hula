# Arcade Benchmark v1

How well does a model play a new game from a short text description and one key per turn? This benchmark gives **13 games equal weight**. It measures full games, including how the player adapts after receiving feedback. The headline score ranges from 0 to 100. Each report also gives scores by game and difficulty, expected turns, and task-specific diagnostics.

[GPT-6 Luna development run](LUNA.md) · [CPU baseline results](RESULTS.md) · [Inspect the frozen cases](v1.json) · [See the scorer](runner.py)

## Run a benchmark

Run these commands from the repository root. The roster, two controls, solver checks and report tools use the standard library. Use fresh output paths. The runner refuses to overwrite existing files.

```sh
python3 -m arcade.benchmark audit
python3 -m arcade.benchmark run --baseline first --split smoke
python3 -m arcade.benchmark run --baseline random --split dev --out arcade/outputs/example/random.json
python3 -m arcade.benchmark run --baseline first --split dev --out arcade/outputs/example/first.json
python3 -m arcade.benchmark verify arcade/outputs/example/random.json
python3 -m arcade.benchmark compare arcade/outputs/example/first.json arcade/outputs/example/random.json
```

For a trusted Hula checkpoint the default is two CPU threads, its configured evaluation depth, the local Lua SFT tokenizer and greedy decoding over allowed one-token replies. The report records checkpoint and tokenizer digests, depth settings and CPU thread count. An incompatible tokenizer or a prompt beyond the checkpoint context aborts the run. No training or network access is needed.

```sh
.venv/bin/python -m arcade.benchmark run --split dev \
  --ckpt runs/mantis_hive/mantis_hive_pilot_100m_h100_v1/recovered/ckpt_final_ema.pt \
  --out arcade/outputs/example/hive.json
python3 -m arcade.benchmark compare arcade/outputs/example/random.json arcade/outputs/example/hive.json
```

Use `--game ferry` or another ID for a focused check. The runner labels single-game scores separately and rejects comparisons across different filters, splits or roster versions.

## Splits

| Split | Cases | Purpose |
|---|---:|---|
| `smoke` | 13 | First tier-1 development case per game. Checks the interface. |
| `dev` | 130 | Two examples per game and tier. Default for debugging, tuning and local comparisons. |
| `test` | 516 | Eight examples per game and tier, except four tier-1 Expedition layouts. Use for a frozen candidate. |

There are 646 distinct cases. The smoke check is a subset. All cases are visible in the repository, so this is a reproducible evaluation set with no secrecy guarantees. Keep it out of training, prompts and retrieval. Development and test use distinct scenario families under the definitions below. A maze may share its initial view with another layout.

**Maze training overlap.** The `maze_rollouts_v1` and `maze_rollouts_v2_hard` pools include Arcade layouts. Exclude checkpoints trained on these pools and their descendants from held-out maze and overall comparisons. The [maze release audit](../../docs/reviews/maze_rollouts_v3.md) lists affected cases and the replacement training pools.

| ID | Game | Skill | Progression across tiers 1–5 |
|---|---|---|---|
| `crate` | Crate Escape | Spatial planning | Shortest solutions of 2, 4, 6, 8, 10 moves |
| `rail` | Switchyard | Scheduling | Longest approach to the junction grows from 3–4 to 11–12 ticks. One flip. |
| `code` | Codebreaker | Deduction | 1–5 possible secrets after two clues. One guess at tier 1, two elsewhere. |
| `shell` | Shell Shuffle | Tracking | 3, 6, 10, 16, 24 swaps, four cup positions |
| `forge` | Number Forge | Arithmetic planning | Shortest solutions of 2–6 operations |
| `maze` | Maze | Navigation | 3×3 to 7×7 with partial observations, walls and visit limits |
| `orchard` | Two Orchards | Exploration | Fixed yield through noisy repeated harvests with switching costs |
| `lantern` | Last Lantern | Optimal stopping | One draw through two bags with keys, a shield and a vault |
| `ferry` | Storm Ferry | Deadline planning | One crossing through eight with persistent weather and limited express travel |
| `beacon` | Beacon Bay | Belief updates | One report through repeated sensor IDs and a moving target |
| `scout` | Scout’s Fee | Value of information | Perfect reports through imperfect inspections with a shared budget |
| `towers` | Signal Towers | Shared risk | One site through nine with two shared power grids |
| `expedition` | Expedition | Resource planning | 3×3 to 7×7 islands with weather, exploration, fees and a return deadline |

The tiers specify game parameters. Empirical difficulty can vary by model. The prompts contain public rules, state and available actions. They omit seeds, the case ID, the split, solver values and hidden outcomes. Blocked moves and unhelpful choices remain available whenever the rules allow them.

## Scoring

1. **Puzzles.** A win earns 100 and a loss earns 0. Codebreaker averages over every secret consistent with the public feedback, with equal probability. Each case has a strategy that guarantees a win within budget. The model must submit each digit individually.
2. **Maze.** The [native reward](../../maze_loop_fuel/rl/environment.py) gives 70 points for solving, up to 20 for shortest-path efficiency on a solve and up to 10 for progress toward the goal. A loop or budget exhaustion counts as a failure for the separate win rate.
3. **Chance and Expedition.** Evaluate every possible observation after the policy's chosen action, weighted by its conditional probability. Solve for both the best and worst achievable expected final reward with the same public information. The case score is `100 × (policy − worst) / (best − worst)`. For example, when banking is worth 6 and drawing is worth 6.75, drawing earns 100 for that decision even if a sampled game could end with zero. The scorer handles negative net rewards and verifies that the expected sum of decision regrets equals the gap to optimal play. It excludes forced moves and decisions where every action has equal value from the optimal-action rate.
4. **Aggregation.** Average cases within each tier, then tiers within each game, then the 13 games. A longer episode, a larger reward scale or more hidden outcomes cannot give a case extra weight. A score of 50 means halfway through the applicable scoring range. It is not a calibrated random baseline.

The `first` control always chooses the first listed key. `random` uses a seeded uniform choice per distinct prompt and action list, default seed 1729. Both use the same interface as a model. Compare against both. Averaging outcomes removes luck in the environment while leaving uncertainty about the finite selection of cases.

Each JSON report includes per-case metrics, aggregate scores, and the chosen key for each hashed public input. `verify` reconstructs the prompts and recomputes the entire result without weights. Model identity remains a claim of the run metadata. `compare` verifies both reports and returns after-minus-before changes in points, improved and declined case counts, and a paired percentile interval from 4,000 resamples within game and tier. All outcomes of a case stay together. The interval is descriptive on the small development split and omitted on smoke.

## Bring another controller

The policy is a deterministic function of the current text and available characters. Return exactly one allowed character. Repeated inputs share a decision, including across hidden outcomes. The runner can visit alternate continuations of the same position, so do not carry state across calls or infer episode order. Invalid replies abort the run before a score is written.

```python
from arcade.benchmark.runner import evaluate


def choose(text, actions):
    return actions[0]


report = evaluate(choose, split="dev", game="orchard")
print(report["summary"])
```

- **Shell** — `python3 -m arcade.benchmark run --stdio --split smoke` emits one JSON object with `text` and `actions` per line on stdout. Write one raw key and newline back on stdin. Progress and the final table go to stderr. Use `--out` to keep the report.
- **Lua** — `python3 -m arcade.benchmark run --lua arcade/benchmark/first.lua --split smoke` runs a bounded Lua 5.4 policy with the same two fields. Return a string, including for digits. Requires Node and the pinned WASM file. See [the minimal policy](first.lua).

## How v1 was frozen

The [builder](build.py) pins the original source digests. Normal evaluation reads only the bundled roster and repository game engines. The [audit](audit.py) checks the roster checksum, split counts, reserved examples, distinct families, puzzle budgets, reachability, informative openings and balanced Shell Shuffle test answers.

- Fresh puzzle families exclude the 15 public rounds. Crates use board symmetry, trains use relative positions after normalizing exit names, codes use the entire candidate set, cups use relabeling symmetry, and Forge uses the ordered start and target. Switchyard adds approach distances to the existing one-junction rules. Search verifies the tight move budgets. Codebreaker requires a guess that distinguishes all remaining answers.
- Maze excludes the simulator boards and the pinned pilot boards before sampling. Layout identity ignores orientation and endpoints.
- [Chance](../chance/README.md) uses validation and test scenarios from the 15,000-case catalog. The builder rotates among available best opening actions in a shuffled pool per game and tier. It never includes training rows or demonstration twins.
- [Expedition](../rl/README.md) uses validation and test layouts at tiers 1–3. From tier 2 it mixes standard islands and longer routes. Large development islands are new layouts outside both curricula. Large test islands come from the transfer splits. Layout identity ignores rotations, reflections, cache amounts and deadlines.

To regenerate with the exact original local catalogs, run `python3 -m arcade.benchmark.build --out arcade/outputs/rebuilt-v1.json`. Compare the printed digest to `python3 -m arcade.benchmark audit`. A changed roster or scoring rule needs a new benchmark version.
