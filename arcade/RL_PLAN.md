# Building Hula Arcade for reinforcement learning

**First experiment** — Can a tiny Hula model learn to bring home more supplies on unseen Expedition islands by sampling one action at a time and receiving only its final score?

Start with [Expedition](expedition/README.md). It already has replayable chance events, short observations, a Lua baseline and an [exact solver](expedition/game.py) that uses only public information. That lets us measure how much value a decision gives up even when the player gets lucky. Use the [maze RL pilot](../maze_loop_fuel/rl/README.md) as the starting point for training.

**Status** — The [local RL package](rl/README.md) supports all 13 games. The [six chance games](chance/README.md) now have 15,000 generated scenarios across five tiers, exact decision grading and matched rollouts. Expedition now has two disjoint curricula, paired evaluation and an export of optimal training decisions. The [three-update CPU run](rl/ROUTES.md) showed no reliable validation gain. The 100-update pilot, held-out model tests and training across games remain open.

| Milestone | Deliverable | Decision it enables |
|---|---|---|
| 1. Environment | One Expedition adapter and replay tests | Can a policy play without seeing hidden state? |
| 2. Islands | Reproducible train, validation and test sets | Can we measure generalization to new layouts? |
| 3. Frozen probe | A reward and rollout report for a real checkpoint | Which difficulties can support learning? |
| 4. Training | A verified update, then a small direct-action run | Does terminal reward alone improve play? |
| 5. Evaluation | Paired results against the frozen parent | Is the gain large and reliable enough to scale? |
| 6. Expansion | More games, longer horizons and Lua policies | Does the learned behavior transfer? |

## 1. Make one episode reproducible

Build the first change entirely under `arcade/rl/`. Start with `environment.py`, `replay.py` and `test_environment.py`. Wrap the existing simulator so browser play, shell control, Lua and training keep the same rules.

The Python interface follows the [maze step convention](../maze_loop_fuel/rl/environment.py) and uses only the standard library.

```python
from arcade.rl import ArcadeEnv

env = ArcadeEnv("expedition", difficulty=1)
obs, info = env.reset(seed=1729)
while True:
    action = model.choose(obs.text, obs.actions)
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        break
```

- [x] Give the policy only a fresh public observation. Keep the current full prompt as the default and track `brief` as a separate setting. Expose the same public fields to Lua and shell JSON. Preserve one-character replies and check that each action round-trips as one token with the chosen tokenizer.
- [x] Support a fixed scenario and world for matched runs. For seeded resets, derive independent layout and world draws. The sampler owns a separate random stream for policy choices. Keep world IDs, unrevealed outcomes, split IDs, solver values and replay metadata outside model inputs.
- [x] Pay zero during play. On returning home, pay `max(0, loot - fee)`. Being late pays zero. Both are terminal game outcomes, including a successful return on the last tick. Reserve truncation for external cutoffs and exclude interrupted episodes from complete training groups. Reject invalid actions without advancing the state.
- [x] Save a private, versioned replay with the starting board, budget, world, actions, stop reason and score. Preserve the existing `expedition-v1` reader. Support generated boards with explicit budgets before exporting them to the browser.

**Pass when** every original island replays identically across all 64 worlds on fixed test policies. Compare prompts, action lists, ticks, loot and score after each step. Test that worlds with the same public history produce identical policy inputs, including after a forecast, a blocked exploration attempt and a ford crossing. Keep the existing Python, browser, Lua and shell tests green.

## 2. Generate islands and freeze the splits

Today `--seed` changes weather and unknown sites. `--variant` changes orientation and supply values. Neither provides a new route network. Add an explicit scenario containing the map and deadline, then derive the world count from that map.

- [x] Generate connected routes with a corner camp, visible supplies, alternative routes, fords and optional unknown sites. Keep at least one playable exit in every world. Vary deadline slack independently of map size. Reject unwinnable starts, forced openings in decision tests and maps with no meaningful choice.
- [x] Use public-state `action_values` to record the best expected score, opening action gaps, forecast value and the cost of simple strategies. Balance openings across directions and include examples where buying weather information helps, hurts or ties. Include paired maps where changing one fact flips the best action and controls where it stays the same.
- [x] Assign whole layout families to splits **before** sampling worlds or augmenting. Canonicalize the camp and traversable geometry across rotations and reflections, ignoring loot amounts and deadlines. Keep related twins, controls and all variants together even if a changed wall alters the geometry. Reserve the five public islands and their families for regression checks.
- [x] Write a versioned manifest with generation settings, family IDs, split, seed, difficulty, solver cost and rejection counts. Audit overlap and reproduce the same manifest digest from the same recipe. Keep solver labels in evaluator-side data.

| Proposed tier | Size | Ticks | First use |
|---|---|---|---|
| 1 | 3×3 | 4–6 | Learn collection and return, with a forecast decision |
| 2 | 4×4 | 6–8 | Choose between a reliable route and a risky shortcut |
| 3 | 5×5 | 8–12 | Recover after a blocked site or an expensive crossing |
| 4 | 6×6 | 12–16 | Test longer plans on unseen maps |
| 5 | 7×7 initially | 16 | Test several competing detours |

Start with **256 training, 64 validation and 128 test families total** across tiers 1–3. Reserve a separate transfer set of 32 families each for tiers 4 and 5. Report actual counts by tier. Small boards may have few distinct geometries. Allocate more families to larger boards if needed and never count rotated copies as new layouts.

**Pass when** the split audit finds zero overlap, the solver achieves zero expected regret on the exact suite, and generation reports per-tier solve time and memory. Start with at most four unknown sites (32 worlds). Cap solver work per map and report exclusions. A small world count alone does not bound the number of reachable states.

## 3. Measure the learning signal before training

For each group, start four independent policy samples on the **same layout and hidden world**. Buying a forecast or visiting sites in a different order must leave the assigned weather and site contents unchanged. Resample the world across groups. A group with four identical scores gives no leave-one-out learning signal.

An exact check of uniform random legal actions on the five original maps gives the following baseline. The last column is the chance that at least two of four scores differ.

| Map | Home | Positive score | Mean score | Four scores vary |
|---|---:|---:|---:|---:|
| Tiny | 75.0% | 50.0% | 1.771 | 91.9% |
| Easy | 65.5% | 33.4% | 1.014 | 80.1% |
| Medium | 64.3% | 9.0% | 0.218 | 31.4% |
| Hard | 72.8% | 3.5% | 0.184 | 13.2% |
| Expert | 77.8% | 21.3% | 0.799 | 61.4% |

To reproduce, propagate equal probability over the available actions to terminal scores for each fixed world. For that world's score distribution `p`, compute `1 - sum(p(score)**4)`, then average over worlds. Hard illustrates why home rate alone is misleading. A player can return empty-handed.

- [x] Add a batched direct-action sampler. Adapt [maze policy scoring](../maze_loop_fuel/rl/policy.py) to the arcade alphabets. Group live requests by action count, preserve the ordered choices per row and restore episode order when runs finish at different times. Cache deterministic evaluation decisions only. Sample every training decision independently.
- [x] Run a frozen checkpoint on 64 training groups per candidate tier, four samples per group. Prefer a compatible Mantis-Hive 50M checkpoint for the pilot. Verify the tokenizer, depth and context limit. Use the existing Shrew16 replay as a regression reference. Record the actual parent checkpoint digest.
- [x] Log score variation, positive scores, home rate, action entropy, forecast usage, failures, prompt tokens and episodes per second by tier. Compare uniform random, a fixed preference order, [Coast Lua](expedition/coast.lua), the frozen greedy policy and the public-information solver.

**Decision** — Begin with tiers where at least 16 of 64 groups show different scores. If few groups qualify, inspect collapsed actions and prompt errors, then try shorter routes or eight samples per group. If a supervised warm-up is needed, train on optimal actions from training families only and retain that warmed checkpoint as its own comparison baseline.

## 4. Verify one update, then run the pilot

- [x] Reuse [leave-one-out advantages](../shared/posttrain/rloo.py) and the [maze trainer's](../maze_loop_fuel/rl/train.py) probability replay checks. Replace the maze-specific outcome aggregation with each complete trip's banked score. Each sample's advantage is its score minus the mean of its peers. Weight the sum of its action log probabilities by that advantage.
- [x] Start with a small CPU model. Verify that a mixed-score group gives a finite gradient and changes weights. A tied group must leave weights, Adam state and update count untouched. Test variable action counts, forced moves, uneven episode lengths, identical sampling and replay distributions, and deterministic checkpoint resume.
- [x] Train three updates on the original tier 2 set. Compare the parent and resulting checkpoint on 30 original and 24 longer-route validation families, averaging all worlds within each family.
- [x] Remove the adjacent-cache shortcut in a separate manifest. Probe the parent on 64 four-sample groups each for tiers 2 and 3. Export optimal training decisions with all tied answers accepted.
- [ ] Run the direct-action pilot with four samples per group, temperature 1, AdamW at `3e-6`, zero weight decay and gradient norm clipping at 1. Target 100 actual optimizer updates, capped at 400 sampled groups. Validate at update 0 and every 25 updates. Log both counters. Stop and diagnose if the cap arrives first.
- [x] Under `arcade/outputs/rl/<run>/`, save the recipe, manifest digest, private rollout log, summary, checkpoints, optimizer state and per-group random seeds. Compare policies on the same starts and report wall time and tokens alongside updates.

The trainer currently supports terminal reward. Keep three experiments separately labeled. Run the first one before spending compute on the others.

| Experiment | Training signal | Question |
|---|---|---|
| Terminal reward | Actual banked supplies only | Can the model learn from experience? |
| Supervised imitation | All optimal actions at a public state, including ties | Can it represent the strategy? |
| Solver-assisted RL | Sum of `Q*(s,a) - V*(s)` over decisions | Does more frequent feedback help? |

The solver-assisted reward is zero for each optimal choice and negative for missed value. Never put the solver's advice into the player observation. Score every experiment using the original game rules.

Use [Arcade Benchmark v1](benchmark/README.md) for cross-game retention checks. Use development for iteration and keep test cases out of training and recipe selection.

## 5. Decide whether to scale

Select the recipe on validation families. Freeze it before testing. Compare the chosen policy and its parent greedily on exactly the same unseen islands and worlds. For small maps enumerate every world, average within each layout, then aggregate by family. Use paired confidence intervals resampling whole families. Report tiers 4–5 separately as transfer tests.

| Measurement | What it catches |
|---|---|
| **Primary** — mean banked score and paired change from parent | Improvement on the actual objective |
| Optimal expected score minus policy mean | Value still available on the same maps |
| Optimal-action rate and mean decision regret | Lucky outcomes hiding weak decisions. Accept tied optima and separate forced choices |
| Both twins correct, control stability, forecast use by forecast value | Always buying, always skipping or following a fixed direction |
| Home, late, empty returns and score distribution | Policies that turn back immediately or gamble every trip |
| Maze and original arcade checks, training cost | Lost capabilities and cost per improvement |

**Scale when** the paired 95% interval for the score gain on unseen tiers 1–3 is above zero and the gain repeats across training seeds. Check transfer and retention before expanding. If results are inconclusive, use validation replays to distinguish exploration failures, forecast misuse and late returns. Reserve fresh test families for any revised experiment.

## 6. Expand the arcade

1. **Shared interface completed.** The [adapters](rl/adapters.py) wrap [the five original games](games.py) and [MazeEnv](../maze_loop_fuel/rl/environment.py), preserving charged blocked moves, native maze rewards and stop conditions. Keep public examples for regression tests.
2. **Add generated tasks.** Start with Shell Shuffle and Number Forge for cheap exact checks, then Switchyard, Crate Escape and Codebreaker. Give each a generator, a reference solver, matched twins and a split audit. For Codebreaker, evaluate guesses from the remaining possible secrets.
3. **Six chance games implemented.** [Two Orchards, Storm Ferry, Scout’s Fee, Last Lantern, Beacon Bay and Signal Towers](chance/README.md) share the step API. Each has 2,000 training, 250 validation and 250 test scenarios. Measure fixed-action baselines and difficulty by tier before mixing their rewards in training.
4. **Try Lua policies.** Start with guided choices, then generate a complete `decide(s)` once per candidate. Evaluate the same function on a matched batch of islands in the existing restricted worker. Count generated tokens once, record invalid programs and timeouts, and compare against direct actions on the same starts.
5. **Scale the curriculum.** Target 10,000 distinct training families once generation throughput is known. Try 8×8 and 10×10 islands with longer deadlines. Keep an exact small suite and label sampled estimates on large maps. Mix games by sampling a game first and forming groups within it. Report gains by game so different score scales stay interpretable.

**Next experiment** — Compare a supervised warm-up on training-only optimal decisions with the frozen parent, especially on returning with cargo. Recheck four-sample variation on longer tier 3 routes before training there. Keep the warmed checkpoint as its own baseline for subsequent terminal-reward updates. Test and transfer families remain reserved.
