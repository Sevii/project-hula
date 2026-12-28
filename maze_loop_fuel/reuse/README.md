# Reusing a maze for Loop Fuel

The [maze RL pilot](../rl/README.md) uses these 600 training pairs for direct navigation and Lua policy learning. It also generates full games on separate layouts. The results below describe the original supervised build and offline reward checks.

**Pilot question.** If a small model learns to inspect, implement and repair rules over the same histories, does it navigate new mazes better with the same training budget?

The [local build](../outputs/reuse_v1/manifest.json) reuses 600 training pairs from the [maze pilot](../README.md). A pair contains two histories with a controlled difference. Keep both together when sampling or scoring. The six supervised tasks give 5,018 examples from 1,200 positions. A seventh use scores a Lua policy on those positions in the game. All generated files stay in the ignored `maze_loop_fuel/outputs/` tree.

## Try the same puzzle seven ways

In the [worked training pair](../outputs/reuse_v1/worked_example.json), both players face the same junction at (2,3), with the same goal at (3,0). Both arrived from the west and just finished the same trip north. Earlier, one explored east and the other explored south. A player who reads only the last few observations cannot distinguish the two.

| Use | What the model does | Result on these twins |
| --- | --- | --- |
| Direct | Return one direction | S on the first, E on the second |
| Trace | Mark the way back and finished branches before answering | `at(2,3) -> back=W -> done=E -> done=N \|S` on the first |
| Execute | Run a short Lua loop mentally and return an integer | Count readings with more room south than east. The answers are 5 and 4 |
| Synthesize | Complete a Lua function to count those readings or choose a fresh neighbor | The counter must pass 20 histories. The move rule must pass 22 |
| Repair | Correct a faulty implementation of each function | In the counter, replace `>=` with `>` to exclude ties |
| Select | Choose the winning opening order, A for SEWN or B for ESNW | A on the first, B on the second |
| Reward | Play both games from that junction using one program | The fresh-neighbor rule gets both first moves right, then loops in one game. The reference finishes both |

The counter is one possible completion of `local function scan(h)`. Each row contains the player's position relative to the goal followed by the four wall distances in NESW order.

```lua
local function scan(h)
  local n = 0
  for _, r in ipairs(h) do
    if r[5] > r[4] then n = n + 1 end
  end
  return n
end
```

## Data and grading

| Supervised task | Train | Validation | Longer delay | Irrelevant change |
| --- | ---: | ---: | ---: | ---: |
| Direction | 1,200 | 600 | 300 | 100 |
| Trace and direction | 1,200 | 600 | 300 | 100 |
| Execute Lua | 1,200 | 600 | 300 | 100 |
| Write Lua | 162 | 54 | – | – |
| Repair Lua | 162 | 54 | – | – |
| Select strategy | 1,094 | 546 | 300 | 98 |
| **Total** | **5,018** | **2,454** | **1,200** | **398** |

* **Partitions.** Seed 241226 takes 10% of each training stratum and keeps all 1,000 held-out positions. Layout checks include rotations and reflections. Reserve all held-out histories in goal-relative coordinates before picking training pairs. Each training position appears in a helper suite and a navigation suite.
* **Code.** The 162 training specifications comprise 90 history queries and 72 rules for choosing moves. Each gets a synthesis prompt and a repair prompt. Hold out whole query predicates and direction orders, including all their variants. The same programming patterns occur across splits. This measures generalization to new combinations. Lua execution can expose a helper's source within the evaluation set, so run each question in an independent context with no access to other questions or solutions.
* **Tests.** A Python implementation supplies each expected value. The pinned Lua 5.4 WASM runtime checks 4,749 fixtures across 216 specifications. Every suite has at least 20 cases with multiple distinct answers. All 216 mutations fail, with at least two witnesses in training and five in validation. The build rejects overlap between splits even for faulty code. A candidate passes by meeting every assertion in an isolated worker with a two-second limit. An alternative implementation can pass.
* **Strategy.** Each rule takes its first open direction and then follows the same visible-goal or nearest-unvisited policy. A win requires reaching the goal without revisiting the starting junction. The builder plays both orders on both twins and verifies the winner against the observable move. It drops 75 forced-exit pairs and six further pairs lacking a unique winner from this task alone.
* **Evaluation.** Generate from `questions.jsonl` only. Keep `keys.jsonl`, `tests.jsonl` and training boards private to the grader. Predictions are JSONL objects with `id` and `output` strings. Supply only the completion after the prompt, including the closing `end` for Lua. Grade exact text after trimming outside whitespace for the four nonprogramming tasks. Report trace final-move accuracy separately. Partial submissions must include both sides of any selected pair.
* **Reward.** Replay the original moves under the game's visit and step limits. The candidate receives only the goal and observation history, with a fresh Lua VM on each move. Average four equal terms over a training batch. They are first-move accuracy, fraction of pairs with both first moves correct, solve rate, and mean remaining shortest distance divided by moves used on successful runs with zero for failures. Invalid programs earn zero on that episode. The evaluator accepts a complete [decide function](../lua_policy/README.md) or a complete `scan(h)` move rule with `--scan`. No held-out split can supply rewards.

## Run from the Hula root

The current build and panel already exist. For a clean reproduction first build and audit the full [source pilot](../README.md), then run `python -m maze_loop_fuel.reuse build` and `python -m maze_loop_fuel.reuse panel`. Use a fresh `--name NAME` before each subcommand to work in another directory. The builder refuses to overwrite an existing dataset. Use the Hula virtual environment and Node with the project's pinned WASM binary.

```sh
python -m maze_loop_fuel.reuse audit
python -m maze_loop_fuel.reuse example
python -m maze_loop_fuel.reuse collate
python -m maze_loop_fuel.reuse smoke-update
python -m pytest -q -p no:cacheprovider maze_loop_fuel/reuse
```

The audit rebuilds all split files and compares checksums. The [collator run](../outputs/reuse_v1/collate.json) passed all 5,018 rows through Hula's Loop Fuel sampler and training collator, totaling 1,343,503 nonpadding input tokens. The largest example including EOS is 489 tokens. The [disposable CPU update](../outputs/reuse_v1/smoke-update.json) used the 12 worked examples in six equally weighted batches, verified a finite parameter change, then discarded the model.

```sh
python -m maze_loop_fuel.reuse predict trial
python -m maze_loop_fuel.reuse grade maze_loop_fuel/outputs/reuse_v1/trial.jsonl --partial
python -m maze_loop_fuel.reuse predict shrew_trial --ckpt runs/shrew16/shrew16_sft_v9_ep3_lr5e5/ckpt_final.pt
python -m maze_loop_fuel.reuse grade maze_loop_fuel/outputs/reuse_v1/shrew_trial.jsonl --partial
python -m maze_loop_fuel.reuse reward maze_loop_fuel/lua_policy/reference.lua --offset 10 --pairs 1
python -m maze_loop_fuel.reuse reward maze_loop_fuel/outputs/reuse_v1/example_picker.lua --scan --offset 10 --pairs 1
```

Prediction defaults to the 12 blind [panel prompts](../outputs/reuse_v1/panel.jsonl) tied to one validation pair. Use a new run name each time. For full evaluation pass the same `--split val`, `--split long` or `--split control` to both prediction and grading and omit `--partial`. Keep Lua grading separate from model inference. The example picker is the full `scan` function from the worked `pick_fresh_NWES` synthesis row.

## Initial checks

| Greedy CPU run, fresh context per prompt | Correct / 12 | Matched both twins | Write or repair |
| --- | ---: | ---: | ---: |
| [Trapdoor24 Path A EMA, 12 Burrow steps](../outputs/reuse_v1/trapdoor24_scores.json) | 1 | 0/4 | 0/4 |
| [Shrew16 v9, six passes](../outputs/reuse_v1/shrew16_scores.json) | 1 | 0/4 | 0/4 |

Trapdoor repeated the same integer and Shrew repeated the same strategy letter across twins with different answers. Direct and strategy predictions allow one unconstrained token, so these results include format failures. The panel checks the pipeline and is too small for ranking models. [Reference answers](../outputs/reuse_v1/reference_scores.json) passed all 4,052 held-out questions. Mantis Turbo had no checkpoint in the local runs directory.

For a broader [reward check](../outputs/reuse_v1/reward_checks.json), offset 195 spans one training pair of each maze type. The handwritten reference solved 10/10 with reward 0.946. The fresh-neighbor rule solved 3/10 with reward 0.400. Both previously generated whole-policy candidates failed to run and earned zero. These are training diagnostics. No reinforcement learning or saved continuation has run.

## Proposed first comparison

Start two runs from the same Trapdoor24 Path A weights. Use the same 600 training pairs, optimizer, replay stream, update count and maze token budget. Give the control only direct moves, repeated to match the budget. Give the other run all six families with full traces on the explicit trace prompts. Keep twins adjacent, randomize task order and normalize each batch's loss by its supervised weight. Log nonpadding tokens, answer tokens and exposure per family. Freeze this comparison before introducing episode rewards.

Use both-correct accuracy on long-delay twins as the primary endpoint. Check direction stability on irrelevant changes, success in fresh games, and Lua pass rates by helper and move rule. Count one independent observation per pair or program when estimating uncertainty. If the mixed run improves only at reproducing a format, repeat with the Lua families removed to isolate their contribution. The existing full maze trainer expects 6,000 pairs. This smaller pilot has its own sampler check and in-memory update and leaves the shared training schedule unchanged.
