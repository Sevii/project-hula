# Teaching Trapdoor24 to explore a maze

**Proposal.** Add a small, separate Loop Fuel pilot that teaches one decision per example. Give the model a partial travel history and ask for its next move. After training, let it control the whole episode. The main experiment is whether progressively removing the intermediate steps helps the model use an earlier observation on a new layout.

## What we can already measure

On [Tiny MazeEval](../docs/guides/maze_eval.md), a fixed ordering of directions reproduced all 653 Trapdoor24 decisions. I also tested a stronger shortcut. Take an open exit, avoid the previous cell when possible, and break ties in compass order. With N, E, S, W this solved 11/20 mazes and got 16/16 recovery questions right. Across all 24 direction orderings it solved 11 or 12 mazes and always got 16/16 recovery. A perfect recovery score here can come from remembering just one move.

Keep those 20 episodes frozen as a quick check. Use harder pairs to decide whether to scale training.

## A pair where the last move cannot help

Both examples start at (2,4) and aim for (2,0). After two moves north the model is at a four-way junction at (2,2). All four directions are open. South leads back to the entrance.

| History | First side trip | Shared final trip | Next move |
| --- | --- | --- | --- |
| A | West to a dead end, then east back to the junction | North to a dead end, then south back | **E** |
| B | East to a dead end, then west back to the junction | North to a dead end, then south back | **W** |

The goal, final coordinates, distances to walls, number of moves in each direction and last two moves all match. Only the earlier side trip distinguishes the two choices. Each input includes the wall readings at every step, so the model can tell which branches are exhausted. At a first fork with two equally plausible exits, either can be explored. Giving opposite labels to identical observations based on the hidden shortest path would create contradictory training data.

Use the existing [step-dropping renderer](../scripts/prepare_icot_data.py) and [paired sampler](../models/trapdoor24/icot.py). The example below shows A's target as the trainer removes the first few state updates. The full observation history stays in the prompt throughout.

```text
d=0   at(2,2) -> back=S -> done=W -> done=N |E
d=2   done=W -> done=N |E
d=4   E
```

Here `back` is the way to the parent cell and `done` marks a fully searched branch. A visit alone does not establish that a branch is exhausted. In B, `done=W` changes to `done=E` and the final answer flips. Drop the same number of steps on each side. Use the exact [maze prompt](../shared/evaluation/maze/runner.py) and bare single-letter answer so the direct target matches evaluation.

### Untrained example check

I built [12 illustrative pairs](../runs/maze_loop_fuel_demo/pairs.jsonl) with [separate replay boards](../runs/maze_loop_fuel_demo/boards.jsonl). Three common excursions of 2, 4 and 8 moves each appear in four rotations on 5×5, 6×6 and 8×8 grids. Full examples including EOS took 207, 237 and 297 tokens. I replayed the moves and checked the pair format and lengths at every drop level using a temporary family entry. These local files use the `demo` split. They have no training clearance.

| Frozen checkpoint, 12 Burrow iterations | Correct among all four directions | Correct among the two side branches | Both sides correct with two choices |
| --- | ---: | ---: | ---: |
| Base EMA | 6/24 | 12/24 | 0/12 |
| v9, one epoch | 6/24 | 12/24 | 0/12 |
| Loop Fuel Path A EMA | 6/24 | 14/24 | 2/12 |

These are single decisions on supplied histories. No checkpoint got both sides of a pair right with all four directions available. With two choices, independent uniform guesses average 3/12 complete pairs. The demo is too small and repetitive to establish a model difference.

## Proposed pilot

Start three short continuations from the same Path A weights. Keep the existing ten-family release intact. At 1,000 updates with three 20-row Loop Fuel microbatches per update, there are 60,000 row presentations, plus the usual general replay. Use 48,000 common presentations and vary the remaining 12,000.

| Arm | Remaining 12,000 presentations | Question |
| --- | --- | --- |
| Continued training | Current family mix | What does the extra training alone change? |
| Direct answers | Maze histories with one-letter targets | Is ordinary next-move supervision enough? |
| Step dropping | Same maze histories and order, initially with traces | Do the intermediate states improve direct answers? |

Keep replay, seed, optimizer and sampled Burrow depths matched. Report processed tokens and runtime because traces add work. Use full traces for the first quarter, drop progressively for the middle half, then use 90% direct answers and 10% one-step anchors. Check trace accuracy separately. [The M0.6 math experiment](../docs/results/loop_fuel_bridge_m06_results.md) showed that success with a trace can coexist with very poor direct answers.

| Proposed maze rows | Training signal |
| ---: | --- |
| 2,000 | Read wall distances, take a forced exit, or move toward a visible goal. Change the goal while holding the view fixed. |
| 6,000 | 3,000 paired examples like A/B. Vary junction position, entrance, delays and turns. Include similar side trips at other junctions to defeat a rule that remembers only the most recent east/west move. |
| 4,000 | Backtrack through nested dead ends. When all adjacent cells have been visited, use the observed passages to find the first move toward the nearest junction with an untried exit. Require a unique best move. |

The last task tests repeated computation. A longer history can still require only one lookup. Vary the number of known edges that must be followed while matching prompt length. Include pairs where two exits were both visited and only one leads to unfinished work.

## When to scale

- **Verify every label.** Rebuild the visible graph from the prompt and replay every action. Use the hidden board only to check consistency. Exclude ties from single-answer supervision. Before generation, split by layout including rotations and reflections. Reserve all Tiny MazeEval and demo boards. Remove duplicate or conflicting visible prompts across splits. Check capacity before fixing quotas.
- **Test earlier history.** Train on 2–4 shared moves and hold out 6–8. Compare both-correct accuracy on fresh pairs with full history versus only the common suffix. Include controls where changing an irrelevant earlier trip should leave the answer unchanged.
- **Test the loops.** Score the same questions at 0, 4, 8, 12 and 16 Burrow iterations. Look for larger gains on longer chains than on forced exits. Also score free-running solves, wall hits and loops on fresh layouts against the one-move rule and observable DFS. Report uncertainty by layout, grouping rotations together.
- **Check transfer.** Compare held-out entity tracking, pointer chasing, PrOntoQA depth and Lua execution against continued training. If only maze scores improve, keep this as a navigation exercise. Promote it to the shared mix if it helps other tasks without a material regression. Prefer direct supervision if the trace arm adds no benefit.
