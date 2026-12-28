# Longer routes and the first training run

**Result** — The original Hive model often collects supplies with enough time to score, then fails to get home. Three updates on the original islands did not produce a reliable score gain. On longer trips the terminal reward gets sparse quickly. Practice returning with cargo before increasing the horizon again.

## What changed

The first generator puts a visible cache next to camp. The second generator keeps an entire round trip between the player and the first possible reward. It places all digits and unknown sites at least two, three, four or five moves from camp. One shortest route to a visible cache always works, even in a storm with every unknown site blocked. The objective, one-letter controls, prompts, weather and fees stay the same.

| Tier | Size | Minimum moves to bank supplies | Train | Validation | Test | Transfer |
|---|---|---:|---:|---:|---:|---:|
| 2 | 4×4 | 4 | 64 | 24 | 32 | 0 |
| 3 | 5×5 | 6 | 96 | 24 | 32 | 0 |
| 4 | 6×6 | 8 | 0 | 0 | 0 | 16 |
| 5 | 7×7 | 10 | 0 | 0 | 0 | 16 |

The seed-1729 route manifest is `72cb7ce2fdd5fb6f1e200ae6a4458bad73b04663aef79a609e137f00a9690666`. All 304 geometries are disjoint from the first 512, including reflections and rotations. There are 43 pairs where changing a cache flips the optimal opening and 179 controls where the opening stays the same. The audit covered all 526 maps and 2,872 worlds. The solver's predicted mean matched its realized mean on every map. The generator excluded 17 candidates over the 12,000-state budget.

Use the practice generator with text, shell JSON or Lua. Its seeds are independent of the audited splits. For a specific benchmark family use `ArcadeEnv(scenario=entry.island)` with the saved manifest.

```sh
python3 -m arcade.expedition --level medium --route-seed 27 --seed 1 --brief
python3 -m arcade.expedition --level medium --route-seed 27 --seed 1 \
  --lua arcade/expedition/coast.lua --json
```

## Frozen Hive probe

The parent was the local Mantis-Hive 50M EMA checkpoint, at nine cycles with full prompts. Each group consisted of four independent samples on one training layout and hidden world. Each tier used 64 distinct training families. The score columns use the same worlds. Uniform averages the legal choices exactly. The solver sees public evidence only.

| Tier | Groups with different scores | Scored | Sampled mean | Uniform mean | Two-move mean | Solver mean |
|---|---:|---:|---:|---:|---:|---:|
| 2 | 20/64 | 23/256 | 0.504 | 0.811 | 0 | 11.594 |
| 3 | 3/64 | 3/256 | 0.125 | 0.276 | 0 | 15.813 |

Tier 2 clears the planned minimum of 16 varied groups. On tier 3, 61 of 64 groups would yield no update. The first and second generators also differ in geometry and cache values, so this is a comparison of task sets. It cannot isolate the effect of distance alone.

| Frozen trips | Tier 2 | Tier 3 |
|---|---:|---:|
| Banked points | 23 | 3 |
| Home with zero points | 114 | 114 |
| Late without a pickup | 3 | 24 |
| Late, scoring already impossible at first pickup | 23 | 22 |
| Late, scoring still possible at first pickup | 93 | 93 |

The last two rows use the best expected score from the public state immediately after collecting the first supplies. A positive value means that some continuation could still pay off. The outcome can depend on unrevealed hazards. The diagnosis never feeds into the sampled policy or its training reward.

## Three updates and paired validation

The direct-action run started from the same frozen parent and used only **original tier 2 training families**. Eight groups of four trips produced three AdamW updates and five ties. Training used 7,499 input tokens during gradient replay, a learning rate of 0.000003, temperature 1 and a gradient norm cap of 1. It took about 190 seconds on two CPU threads, including validation and checkpointing.

| Greedy validation | Families | Worlds | Parent | After 3 updates | Change, 95% interval | Improved / unchanged / declined |
|---|---:|---:|---:|---:|---:|---:|
| Original tier 2 | 30 | 120 | 0.133 | 0.133 | 0.000 [−0.300, 0.300] | 1 / 28 / 1 |
| Longer tier 2 | 24 | 96 | 0.000 | 0.083 | +0.083 [0.000, 0.250] | 1 / 23 / 0 |

The evaluator averages all hidden worlds inside each layout, then averages layouts. Intervals use 5,000 paired bootstrap samples of whole families. They describe uncertainty across layouts for this training seed. Both intervals include zero. On the longer set, neither checkpoint bought a forecast on any of the seven layouts where it strictly helped. Neither solved both openings on any of six pairs that required a switch. The two-move policy scored zero and the solver averaged 10 on those 24 validation layouts. No model was run on test or transfer families.

The next experiment should compare the frozen model to a supervised warm-up, then compare any subsequent RL updates to that warmed checkpoint. The exported training file contains 3,595 public decisions from optimal branches, with 513 rows accepting multiple best actions. Every row contains only `text`, `actions` and `optimal_actions`. Forced moves and all-tied decisions are excluded. This file has not been used to train a model.

## Reproduce on CPU

Use the [original setup](README.md#reproduce-the-pilot) first to define `base`, `data` and `parent` and create the original manifest. Choose fresh output directories.

```sh
routes="$base/routes/manifest.json"
python3 -m arcade.rl build --routes-from "$data" --out "$base/routes"
python3 -m arcade.rl audit "$routes" --against "$data" --solve
.venv/bin/python -m arcade.rl probe "$routes" --ckpt "$parent" --out "$base/routes-frozen"
python3 -m arcade.rl compare "$routes" "$base/routes-frozen"
python3 -m arcade.rl teacher "$routes" --out "$base/routes-teacher"

.venv/bin/python -m arcade.rl train "$data" --ckpt "$parent" --tiers 2 \
  --updates 3 --out "$base/three"
.venv/bin/python -m arcade.rl eval "$routes" --tiers 2 --parent "$parent" \
  --ckpt "$base/three/ckpt_final.pt" --out "$base/routes-validation.json"
```

The original comparison lives in `validation.jsonl` inside the training directory. The standalone `eval` command defaults to validation. Use `--baseline solver` or `--baseline adjacent` in place of checkpoint arguments for a model-free check. It reports score, regret, home and empty returns, forecast decisions, paired openings and optimal-action rate. The optimal-action metric excludes forced decisions and states where every action is tied. Every other tied optimum gets full credit. Use the separate `test` and `transfer` splits only after selecting a recipe.
