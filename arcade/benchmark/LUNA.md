# GPT-6 Luna · Arcade Benchmark v1

**Luna scored 72.63/100 on the 130 development cases**, with 1,307 distinct public inputs. It scored 71.39 on the 13 tier-1 smoke cases. The development score counts those cases once. Luna did not play the 516 test cases.

Luna earned full credit on 67 cases. It averaged **90.40** across the six chance games. The mean across all games fell from **81.37** in tier 1 to **55.48** in tier 5. Codebreaker was the lowest-scoring game at **39.33**.

## How Luna played

One fresh GPT-6 Luna subagent used medium reasoning effort. It chose each key directly. It received public game text and legal actions, with no solution code, hidden outcomes, case identifiers, score feedback or training. The first 25 inputs were shown one at a time. The remaining 1,282 came in 127 batches of up to 24 prompts. Identical rules were printed once within a group. Repeated inputs reused the original answer. One batch had nine replies for twelve prompts. The interface rejected the batch before recording any answers and Luna resubmitted it with the required count.

Luna shared one conversation across decisions and could see multiple public positions together. Hive received one fresh prompt at a time and used greedy decoding over legal keys. The comparison describes these two ways of playing. A controlled model comparison would also match the context and reasoning budget.

## Scores by game

| Game | Skill | Luna | Hive 100M | Random | First key |
|---|---|---:|---:|---:|---:|
| Crate Escape | Spatial planning | 60.00 | 0.00 | 0.00 | 0.00 |
| Switchyard | Scheduling | 60.00 | 0.00 | 0.00 | 0.00 |
| Codebreaker | Deduction | 39.33 | 0.00 | 0.00 | 0.00 |
| Shell Shuffle | Tracking | 60.00 | 30.00 | 30.00 | 30.00 |
| Number Forge | Arithmetic planning | 80.00 | 0.00 | 0.00 | 0.00 |
| Maze | Navigation | 49.10 | 2.20 | 1.09 | 0.00 |
| Two Orchards | Exploration | 90.73 | 66.83 | 43.88 | 66.83 |
| Last Lantern | Optimal stopping | 90.59 | 11.29 | 56.25 | 63.27 |
| Storm Ferry | Deadline planning | 89.70 | 59.24 | 15.99 | 10.00 |
| Beacon Bay | Updating beliefs | 99.67 | 44.57 | 67.76 | 60.45 |
| Scout’s Fee | Value of information | 99.44 | 47.17 | 69.52 | 76.76 |
| Signal Towers | Shared risk | 72.28 | 41.56 | 61.67 | 55.45 |
| Expedition | Resource planning | 53.29 | 5.00 | 15.83 | 7.50 |
| **Overall** | | **72.63** | **23.68** | **27.85** | **28.48** |

## Results by difficulty

Each game has two scenarios at each tier. A cell averages the scores on the two scenarios. The benchmark gives each tier and each game equal weight.

| Game | Tier 1 | Tier 2 | Tier 3 | Tier 4 | Tier 5 |
|---|---:|---:|---:|---:|---:|
| Crate Escape | 100.00 | 100.00 | 100.00 | 0.00 | 0.00 |
| Switchyard | 50.00 | 100.00 | 50.00 | 50.00 | 50.00 |
| Codebreaker | 50.00 | 75.00 | 16.67 | 25.00 | 30.00 |
| Shell Shuffle | 50.00 | 50.00 | 50.00 | 100.00 | 50.00 |
| Number Forge | 100.00 | 100.00 | 100.00 | 100.00 | 0.00 |
| Maze | 100.00 | 1.25 | 45.50 | 50.00 | 48.75 |
| Two Orchards | 100.00 | 94.36 | 70.37 | 90.90 | 98.03 |
| Last Lantern | 100.00 | 100.00 | 74.59 | 100.00 | 78.36 |
| Storm Ferry | 100.00 | 100.00 | 86.40 | 83.49 | 78.60 |
| Beacon Bay | 100.00 | 100.00 | 99.32 | 100.00 | 99.01 |
| Scout’s Fee | 97.38 | 100.00 | 100.00 | 99.81 | 100.00 |
| Signal Towers | 50.00 | 50.00 | 100.00 | 89.22 | 72.20 |
| Expedition | 60.42 | 83.33 | 52.80 | 53.59 | 16.30 |
| **Mean** | **81.37** | **81.07** | **72.74** | **72.46** | **55.48** |

## What the scores mean

- **Crate Escape** · 6 wins in 10 games.
- **Switchyard** · 6 wins in 10 games.
- **Shell Shuffle** · 6 wins in 10 games.
- **Number Forge** · 8 wins in 10 games.
- **Maze** · 5 goals reached and 5 loops in 10 games. The native reward also measures efficiency and progress.
- **Codebreaker** · Luna solved 10 of 30 possible secrets across 10 clue sets. The scorer averages the success fraction within each clue set first. It gives each clue set equal weight.
- **Chance games and Expedition** · The scorer followed every positive-probability branch of the chosen moves. It normalized expected points between the worst and best policies that use the public information. It checked that total expected decision regret matched the gap to optimal play.

## Paired development differences

Positive values favor Luna. Intervals use 4,000 paired resamples within each game and tier. They describe variability across this small set of cases and do not capture variability across repeated model runs.

| Comparison | Change in points | 95% interval | Better | Worse | Same |
|---|---:|---:|---:|---:|---:|
| Hive 100M | +48.94 | +42.94 to +55.04 | 92 | 10 | 28 |
| Random, seed 1729 | +44.78 | +40.60 to +49.23 | 88 | 5 | 37 |
| First key | +44.14 | +37.59 to +51.07 | 88 | 7 | 35 |

## Verification

The [benchmark](README.md) replayed every decision and recomputed each score. The local run files are in the ignored output directory. From the repository root, use these commands to inspect the saved run.

```sh
base=arcade/outputs/benchmark-v1
python3 -m arcade.benchmark verify "$base/luna/smoke.json"
python3 -m arcade.benchmark verify "$base/dev/luna.json"
python3 -m arcade.benchmark compare "$base/dev/hive-100m.json" "$base/dev/luna.json"
```

Roster SHA-256 `173de41700ad16788bfe0db44e1ad20255c72df4d49a0c76d20fb849214fcaac`.
