# Scaling the six chance games

The [maze progression](../docs/guides/maze_eval.md) goes from following a passage to recovering at a fork to taking a detour. The [chance games](CHANCE.md) can follow the same progression. Compare two choices, change course after an outcome, then sacrifice points now to improve a later decision.

Use **Two Orchards** to test how far ahead a model plans and **Storm Ferry** to test whether it changes its plan during play. Keep each response to one action token. The [implemented tiers and catalog](chance/README.md) use these reference calculations. The design targets below also describe possible extensions, including branching ferry maps and memory tests that hide earlier observations.

## What makes a level harder?

| Level | Typical size | What a successful player does | How to check the level |
|---|---|---|---|
| 1. Single choice | 1 turn, 2 actions | Compares possible outcomes using the stated objective | Change one probability or payoff so the preferred action reverses. |
| 2. Fork | 2–3 turns | Chooses a different next move after a favorable or unfavorable outcome | Find two reachable observations after the same opening with different best replies. |
| 3. Detour | 3–5 turns | Pays a cost, preserves a resource or explores for a later benefit | A player maximizing immediate payoff strictly prefers the wrong opening. |
| 4. Memory | 4–8 turns | Uses earlier evidence that the latest observation omits | Construct two histories with identical recent events and different best replies. |
| 5. Combined challenge | 8–12+ turns | Uses remembered evidence to make a costly decision and later revises the plan | Verify the memory and planning checks separately on the same scenario. |

These sizes are starting ranges. A long game can repeat one easy decision. A two-turn game can already require a detour. Tag each generated round with the checks it passes, and keep short, difficult rounds and long, easy rounds for comparison.

## How each game grows

| Game | Single choice | Fork | Detour | Memory | Combined challenge |
|---|---|---|---|---|---|
| Two Orchards | Known harvest odds | A single harvest reveals tree quality | Noisy harvests make exploration pay only over several turns | Reconstruct evidence from interleaved visits to different trees | Spend limited days traveling between orchards, sampling and harvesting |
| Last Lantern | Bank or draw once | Update the bag after a draw without replacement | Give up a turn to unlock a richer chamber | Remember which rewards and hazards were removed from each bag | Choose between chambers, carry one shield and decide when to bank |
| Storm Ferry | One crossing and a deadline | Replan the second crossing after a delay | Take a slower route to preserve a fuel token or reach a safer connection | Infer persistent weather from earlier crossings | Route through a branching island map with changing weather, limited fuel and a deadline |
| Beacon Bay | Interpret one report | Revise the rescue direction after a second report | Spend a turn positioning a sensor before dispatch | Distinguish independent reports from repeats of an old reading | Track a moving boat with imperfect sensors and limited search time |
| Scout's Fee | Buy a perfect clue or choose a chest | Decide whether to inspect again after a noisy clue | Buy a cheap screening test to reserve an expensive test for ambiguous cases | Remember prior inspections, source reliability and fees already paid | Allocate a shared scouting budget across several rooms with different prizes |
| Signal Towers | Compare independent and shared failures | Select a backup after observing a failure | Spend a turn testing a power source before committing repair parts | Remember which earlier failures shared a generator | Restore a small network with scarce parts, uncertain faults and several destinations |

Keep the controls stable. A larger map can still offer two outgoing routes at each port. A bigger orchard can still offer harvest, move or inspect. Increase the number of actions separately if that is the skill under test.

## A measurable size scale for Two Orchards

The original unknown tree reveals its quality after one harvest. Even a 50-turn episode can be solved by trying it once and repeating the better choice. Make individual harvests noisy while keeping the tree type fixed.

- The familiar tree always gives **7** fruit.
- The unknown tree is rich or poor with equal probability. It gives **12** fruit on success and **0** otherwise. Successes are independent given its type.
- The player knows both possible success rates. The player sees only the result of each harvest and seeks the largest expected total.

The unknown tree is worth 6 fruit on the first draw in every row. Only the success rates change. The last column gives the first horizon at which starting with the unknown tree strictly beats starting with the familiar one, assuming optimal decisions afterward.

| Poor tree | Rich tree | First horizon favoring exploration |
|---:|---:|---:|
| 0% | 100% | 2 turns |
| 20% | 80% | 3 turns |
| 25% | 75% | 4 turns |
| 30% | 70% | 7 turns |
| 1/3 | 2/3 | 13 turns |

For the 25% / 75% pair, compare two nearly identical openings.

| Harvests remaining | Familiar first | Unknown first | Optimal |
|---:|---:|---:|---|
| 3 | 21 | 20.6875 | Familiar |
| 4 | 28 | 28.125 | Unknown |

At four turns, a successful first harvest makes the unknown tree worth trying again. A failed first harvest makes switching to the familiar tree better. Both branches matter. A model that always explores when the horizon is four would still fail the 30% / 70% version.

The crossover measures when information becomes valuable enough to change a decision. It does not establish how many reasoning steps a model used. Include cases comfortably away from the crossover to separate planning errors from small numerical differences.

<details>
<summary>Reproduce the table with exact arithmetic in Python</summary>

The state consists of turns left and the number of successful minus failed unknown harvests. This difference is sufficient because the two success rates sum to one. A familiar harvest leaves the belief unchanged.

```python
from fractions import Fraction as Q
from functools import cache


def orchard(rich):
    poor = 1 - rich

    @cache
    def values(turns, evidence=0):
        if turns == 0:
            return Q(0), Q(0)
        if poor == 0:
            p = Q(1, 2) if evidence == 0 else Q(evidence > 0)
        else:
            odds = (rich / poor) ** evidence
            p = (odds * rich + poor) / (1 + odds)
        familiar = 7 + max(values(turns - 1, evidence))
        hit = 12 + max(values(turns - 1, evidence + 1))
        miss = max(values(turns - 1, evidence - 1))
        return familiar, p * hit + (1 - p) * miss

    return values


for rich in (Q(1), Q(4, 5), Q(3, 4), Q(7, 10), Q(2, 3)):
    values = orchard(rich)
    print(rich, next(t for t in range(1, 21) if values(t)[1] > values(t)[0]))
```

</details>

## Five more paired levels

### Storm Ferry · a plan that depends on the first crossing

Two consecutive crossings each offer a bridge taking three ticks. The first ferry takes one or four ticks with equal probability. The second takes one tick with probability 3/4 and five ticks otherwise. Ferry times are independent. Choose each crossing only when you reach it.

- **Five ticks available.** Take the first ferry. After a fast trip, use the bridge. After a slow trip, try the second ferry. This wins 7/8 of the time. The best route fixed before departure wins only 3/4.
- **Six ticks available.** Both bridges guarantee arrival. Starting by ferry still wins only 7/8 under optimal continuation.

Test the two second-crossing decisions directly as well as playing from the start. A lucky trip can hide a player that never replans.

### Last Lantern · unlocking a chamber

Hold six crystals. The bag contains two lights worth one each, a key and one smoke that ends the game with zero. Draw without replacement. The key adds nothing immediately but enables a separate action on the next turn to open a vault for eight extra crystals and finish. Banking ends play. The final haul banks automatically when time runs out.

With **one turn**, draw is worth 5 and bank is worth 6. With **two turns**, draw is worth 7. Bank after a light and open the vault after a key. The key creates a real reason to look ahead. With only lights of equal value and smoke, each successful draw would make the next gamble less attractive.

### Beacon Bay · source identity matters

Start with west three times as likely as east. Two reports both say east. Each sensor is correct with probability 2/3 on either side. When the second message is a repeat of the first, east has probability **2/5**. When the readings are independent given the boat's position, east has probability **4/7**. Change only the source of the earlier message and keep the last message identical. Insert unrelated radio traffic to vary the recall delay.

### Scout's Fee · deciding when a second opinion is useful

The red chest holds the ten-point prize with probability 3/5. An initial free report is correct on either color with probability 4/5. A perfect inspection costs two points, giving a guaranteed net value of 8. After a red report, picking red is worth **60/7**, so skip the inspection. After a blue report, picking blue is worth **80/11**, so pay for it. A policy that always buys or always trusts the first report loses on one twin.

### Signal Towers · learning from a neighboring failure

A local generator works with probability 90%. Each of its two transmitters independently works with probability 90% if powered. An independent remote transmitter succeeds with probability 70%. Pick the unused local transmitter or the remote one after seeing what happened to the neighboring local transmitter.

A neighboring success proves the generator works, so the local option has a **90%** success chance. A neighboring failure leaves only a 9/19 chance that the generator works. The local option then succeeds with probability **81/190**, about 43%. Switch to the remote transmitter. As a control, put the neighbor on an independent generator. Its result should then leave the local option at 81% in both cases.

## Generating and evaluating the curriculum

1. **Generate a public scenario before sampling its outcomes.** Specify the objective, rules, visible history, possible hidden states and action budget. Compute action values by working backward over observable outcomes. Use the same information as the player. An evaluator that knows the hidden tree type when choosing its next action would overvalue exploration.
2. **Filter with simple policies.** Compare immediate payoff, always-safe, fixed route, latest observation only and the optimal policy. Keep scenarios where a targeted shortcut fails. For a fork, check that both outcome branches have meaningful probability or explicitly test the rare branch as a separate decision.
3. **Create matched tests.** Change a deadline, signal source or earlier harvest so the best action flips. Create controls where an equally visible change leaves the answer alone. Randomize labels and group all relabelings, twins and outcome draws of a scenario into one split.
4. **Alternate full games with decisions from the middle.** Start with one to four turns. Hold out six to eight turns, then try twelve or more. Separately train with two to four intervening events and test six to eight, following the [maze history experiment](../plans/maze_loop_fuel.md). Test longer plans with short histories and longer histories with one decision left before combining them.
5. **Score choices before sampling luck.** Report the fraction of optimal decisions, both twins correct, control stability and mean regret by game and difficulty. Regret is the best expected value minus the chosen action's value with optimal continuation. Accept all tied optima. Keep actual returns and win rates separate. Evaluate the same starts at multiple model depths, grouping uncertainty by scenario rather than counting repeated draws as new puzzles.

For the first pilot, use the orchard table to generate pairs just below and above each crossover, plus pairs with equal horizons and different harvest odds. Use the ferry example to test recovery after delays. Keep the public examples here out of training.
