# Games about making good decisions under uncertainty

[Play these six games](chance/index.html) or use the [text, Lua and Python interfaces](chance/README.md). Each uses one-letter actions. Each pair changes one fact that should reverse the decision. All rewards are in-game points or success probabilities. The player knows the objective before choosing.

**Start with Two Orchards.** The model has to recognize when learning something now will help on a future turn. The difference between one and two turns is enough to test that idea.

The [difficulty progression](CHANCE_LEVELS.md) takes each game from a single choice to longer episodes, with worked examples and checks for shortcuts.

## 1. Two Orchards · exploration

Harvest a familiar tree (`F`) for 5 fruit or an unknown tree (`U`). At the start of the episode the unknown tree is equally likely to yield 0 or 9. Its yield stays fixed. Harvesting it once reveals which kind it is. Maximize total fruit.

| Turns left | Familiar first | Unknown first | Best action |
|---|---:|---:|---|
| 1 | 5 | 4.5 | F |
| 2 | 10 | 11.5 | U |

With two turns, trying the unknown tree leads to 18 fruit if it is good and 5 if it is bad. A bad first harvest can be the result of the best decision. A second harvest from a known empty tree wastes a turn.

**Harder rounds** give each tree an unknown success probability and occasional empty harvests. The player needs to accumulate evidence across visits. A control version redraws the unknown tree independently each turn, eliminating the benefit of exploring.

## 2. Last Lantern · when to stop

A miner holds 6 crystals and has one draw left. Bank them (`B`) or draw (`D`) from a bag. Light adds 3 crystals and smoke destroys the entire haul. Maximize expected crystals. The bag contents are public.

| Bag | Bank | Draw | Best action |
|---|---:|---:|---|
| 3 light, 1 smoke | 6 | 6.75 | D |
| 2 light, 2 smoke | 6 | 4.5 | B |

**Harder rounds** allow several draws without replacement. After each draw, show the remaining bag and the current haul. Compute the best action by comparing the bank value with the average optimal value of the possible next states. Test a 2-light, 1-smoke bag with one draw left as a tie where either action earns full credit.

## 3. Storm Ferry · meeting a deadline

The bridge (`B`) always takes 3 ticks. The ferry (`F`) takes 2 ticks with probability 3/4 and 5 ticks otherwise. The goal is to arrive by the deadline, including the last tick.

| Deadline | Bridge on time | Ferry on time | Best action |
|---|---:|---:|---|
| 2 ticks | 0% | 75% | F |
| 3 ticks | 100% | 75% | B |

The ferry has the shorter mean travel time of 2.75 ticks in both rounds. With three ticks available, the bridge offers certainty even though it takes longer on average.

**Harder rounds** add a second crossing. The model sees the first crossing's actual travel time before choosing again. A useful control changes the objective to minimizing average arrival time, for which the ferry is best in both examples.

## 4. Beacon Bay · revising a belief

A boat needs rescue. Before the signal, it is three times as likely to be west as east. A beacon reports east. It identifies the correct side with the same reliability on each side. Send one rescue craft west (`W`) or east (`E`) to maximize the chance of finding the boat.

| Beacon reliability | Chance of east after report | Best action |
|---|---:|---|
| 2/3 | 2/5 | W |
| 4/5 | 4/7 | E |

For the first beacon, among 12 equally weighted cases, 9 boats are west and 3 east. Three west and two east cases report east. The stronger beacon tips the balance in favor of the report.

**Harder rounds** introduce two independent sensors. A control repeats the same report under a new display label and explicitly states that it came from the same reading. Counting it twice would inflate confidence.

## 5. Scout's Fee · buying information

A red chest holds the 10-point prize with probability 3/5. Otherwise it is in the blue chest. Choose red (`R`), blue (`B`), or pay the scout (`S`) to reveal the correct chest before making a guaranteed collection. Maximize expected points after the fee.

| Scout fee | Red | Blue | Scout | Best action |
|---|---:|---:|---:|---|
| 3 | 6 | 4 | 7 | S |
| 5 | 6 | 4 | 5 | R |

Perfect information is worth at most 4 points here. A fee of 4 creates a tie. **Harder rounds** replace the scout with an imperfect signal or allow a second inspection. Score the decision to inspect separately from the later choice of chest.

## 6. Signal Towers · shared failures

Light a rescue signal using one rugged tower (`R`) that succeeds 90% of the time or a pair of smaller towers (`P`) that each succeed 80% of the time. One working tower is enough. Maximize the probability of sending the signal.

| Power source for the pair | Rugged tower | Pair works | Best action |
|---|---:|---:|---|
| Independent batteries | 90% | 96% | P |
| Shared generator, both succeed or fail together | 90% | 80% | R |

With independent batteries, both fail only 1/5 × 1/5 of the time. The shared generator makes the second tower redundant. **Harder rounds** give towers both a shared outage risk and an independent component failure risk.

## How to grade decisions

1. **Record what was known at the time.** Give the policy the goal, public rules, remaining turns, signal history and available actions. Keep hidden tree types, future draws, seeds and the paired round ID out of the prompt.
2. **Compute the expected value of each action before the draw.** Enumerate the possibilities for small games. For sequential games, assume optimal play after that action and average over next observations. A hidden state can influence the score only through its probability given the visible evidence.
3. **Score the missed value.** Decision regret equals the best available expected value minus the chosen action's expected value. All tied best actions get zero regret. In Last Lantern's first round, drawing and hitting smoke still earns zero regret. Banking gives up 0.75 expected crystals.
4. **Keep distinct scoreboards.** Report optimal-action rate, both twins optimal, and mean regret in each game's own units. For games with deadlines, express regret in percentage points. Record realized outcomes separately. Compare full policies over the same hidden worlds, with random draws indexed by event, so different action counts do not shift unrelated outcomes.
5. **Test for shortcuts.** Mix in pairs where only names or irrelevant clues change and the right choice stays fixed. Reverse action order, balance the winning labels, vary the numbers and hold out entire scenario families. Compare to uniform random, fixed-action and immediate-reward policies.

The twin answers here are examples for checking the rules. A serious evaluation needs unseen parameters, including near ties, and many more than twelve decisions.
