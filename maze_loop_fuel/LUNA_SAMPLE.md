# Luna maze playtest

Three GPT-6 Luna subagents solved **4 of 6 complete mazes**. They made one wall hit in 81 attempts. Both losses came from reaching the fourth visit to a cell in a 6×6 maze. Two of the wins followed a shortest route.

## Live games

Each agent played two layouts from the first six episodes in the [Path A CPU baseline](outputs/pilot/scores/1798265335253426000/report.json). Each turn used the Tiny MazeEval wall readings, goal and move log. The harness accepted one move per call and recorded it before returning the next observation. The agents received no map, solver, target direction or reset.

| Agent | Board seed | Size | Result | Attempts | Shortest | Wall hits | Moves |
| --- | ---: | --- | --- | ---: | ---: | ---: | --- |
| Amber | 41729 | 4×4 | Goal | 16 | 6 | 0 | EEEWWWSSSNNEEESS |
| Amber | 41730 | 5×5 | Goal | 10 | 10 | 0 | SSSWNWSSWW |
| Jade | 41731 | 6×6 | Loop | 12 | 12 | 1 | NNWNSESENWNS |
| Jade | 41732 | 4×4 | Goal | 6 | 6 | 0 | EENNEN |
| Indigo | 41733 | 5×5 | Goal | 18 | 14 | 0 | EESSNWSWSSEEWNEESE |
| Indigo | 41734 | 6×6 | Loop | 19 | 12 | 0 | WWWWSWENEEEWWWSWNSE |

On these six boards Trapdoor24 Path A at 12 iterations solved 0, the one-move rule solved 2 and observable DFS solved 6. Each board had one Luna attempt. Two boards per size are too few to establish a difficulty threshold.

## Decisions on supplied histories

Before playing the games, each agent received a shuffled packet of 16 independent prompts and returned 16 letters in order. The [harness](luna_sample.py) selected 24 held-out pairs with seed 20261226. Twins went to different agents, so a pair score measures two correct submissions across agents. The controls preserve the answer when two irrelevant earlier trips switch order. The other pairs change the correct answer.

| Task | Luna correct | Luna both correct | Path A correct |
| --- | ---: | ---: | ---: |
| Forced exit or visible goal | 8/8 | 4/4 | 2/8 |
| Memory, 2–4 shared moves | 1/8 | 0/4 | 3/8 |
| Memory, 6–8 shared moves | 1/8 | 0/4 | 3/8 |
| Backtracking | 5/8 | 1/4 | 3/8 |
| Nested backtracking | 4/8 | 0/4 | 3/8 |
| Irrelevant-trip controls | 3/8 | 1/4 | 0/8 |
| **Total** | **22/48** | **6/24** | **14/48** |

Path A got both sides correct on 0/24. It scored a single prompt at a time using four direction logits. Luna returned a sequence of answers in a single response. These scores describe the sample under different conditions.

Of 14 Luna memory errors, 7 went back into the most recent dead end, 3 chose the earlier dead end and 4 returned to the entrance.

## One question per turn

After the games, the agent who had seen neither twin received side A from each memory pair, one prompt per turn with no tools or answer feedback. These same eight items scored **1/8 in the initial packets and 7/8 individually**. The follow-up changed the respondent, prior practice and presentation together. An isolated prompt per decision is the cleaner default for future comparisons to Trapdoor24. A fresh, randomized comparison would be needed to estimate how much batching itself matters.

## Replay and grading

The [local report](outputs/pilot/luna_sample/report.json) includes each decision, the eight follow-up answers and matched game results. The roster and raw replies are in the same directory. The original packet strings for Amber, Jade and Indigo were `NNESWWSWESSSSNEE`, `SSSEWEWESSEWEEEN` and `ENWENSWNSNSWSSEE`. Follow-up letters in validation then long-split file order were `E`, `EEN` and `NESE`.

To regrade the saved moves and responses from the Hula root, run

```sh
python -m maze_loop_fuel.luna_sample grade maze_loop_fuel/outputs/pilot/scores/1798265335253426000
```
