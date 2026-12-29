# Mantis M5 on long-context tasks and Arcade

**December 28, 2026 · Pop!_OS · 1B pretraining checkpoints after Loop Fuel Path A and M5 SFT**

**Hive and Raptor tied within the uncertainty of the Arcade test. Neither completed a live conversation, executed a tool command, or solved a Maze layout.** Raptor earned four reading credits. All four came from team-roster questions with prompts under 1,024 tokens. Hive earned none. The earlier [short-rule results](mantis_hive_raptor_1b_posttrain_benchmarks.md) gave little indication of how these models would play an interactive game.

I would train on short, verified interactions next. Start with selecting a valid branch, issuing one executable command, using the observation and stopping after a valid final answer. For Arcade, include training pairs where changing the state changes the best key. Track performance on both members of each pair along with the ordinary score. Use separate training scenarios and keep these rosters out of training. The current results give little evidence about the benefit of increasing the context window because most episodes ended early.

## Long-context development trial

Each checkpoint saw the same [1,000 development episodes](../../plans/context_trial.md) from 240 underlying scenarios. The 450 tool episodes cover 50 investigations, each with three edits or variants and three interfaces. Reading uses synthetic records. This trial does not cover the planned frozen context test, real books or longer windows.

| Model | Live conversation /250 | Reading /300 | Lua /150 | Bash /150 | SQLite /150 | Total /1,000 | Suite macro |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hive | 0 | 0 | 0 | 0 | 0 | 0 | 0.00% |
| Raptor | 0 | 4 | 0 | 0 | 0 | 4 | 0.44% |
| Prime | 0 | 0 | 0 | 0 | 0 | 0 | 0.00% |

The suite macro weights conversation, reading and tool use equally. Raptor’s raw rate was 0.40%. Its advantage over Hive on the macro score had a 95% interval of 0.00 to 1.00 percentage points, resampling whole scenarios within suites 2,000 times. None of the models got all three variants of any matched group correct.

- **Conversation.** All three models failed the first choice in every episode, even with a retry. In a separate fixed-history check, each model received a valid history through the last user request. Each still scored 0/250 on the final turn.
- **Reading.** Hive and Prime gave no valid single-letter replies. Raptor returned A 19 times and D six times, scoring 4/300 overall. All three scored 0/75 on prompts of at least 1,024 tokens. The grading rules retain invalid replies in the denominator.
- **Tools.** All 450 episodes per model ended after two malformed attempts. Across 900 replies each, Hive reached the 128-token generation cap 630 times, Raptor 639 times and Prime 384 times. No model submitted a complete executable `RUN` or valid `FINAL`. Worker probes and integration checks passed. The results measure a failure to use the interface and leave tool execution ability unresolved.
- **Window use.** No episode exhausted the 2,028-token window. Reading peaked at 1,897 positions across the three models. The highest live conversation and tool occupancies were 156 and 407 positions, respectively.

### What happens if the evaluator requires a legal reading answer?

As a separate diagnostic, the [Arcade checkpoint policy](../../arcade/__main__.py) ranked only A–E on the same 300 rendered reading prompts. This used CPU inference with two threads. The official run used free generation on CUDA. Both used nine cycles. The processing differences limit attribution to the format change alone.

| Model | Correct /300 | Choices | Changed letter when required /100 | Both answers right /100 | Full triples right /100 |
|---|---:|---|---:|---:|---:|
| Hive | 51 | D 91, E 209 | 1 | 0 | 0 |
| Raptor | 62 | A 144, D 156 | 3 | 1 | 1 |
| Prime | 44 | A 32, B 183, E 85 | 2 | 0 | 0 |

Uniform guessing has an expected score of 60/300. Each matched group has a base case, an edit that changes the correct letter and an irrelevant edit. Hive and Raptor kept the same letter on 100 and 99 irrelevant edits respectively. They also kept it on 99 and 97 edits where changing was required. Their choices rarely tracked the deciding evidence.

## Arcade Benchmark v1

All 13 games and five tiers have equal weight. Each turn uses greedy selection among legal one-token actions, with a fresh prompt and no hidden state from other turns. The [Arcade scorer](../../arcade/benchmark/README.md) averages over chance outcomes. Scores run from 0 to 100. Maze can award partial progress without a solve.

| Policy | Dev, 130 cases | Test, 516 cases | Test mazes solved |
|---|---:|---:|---:|
| Hive M5 | 23.38 | 24.70 | 0/40 |
| Raptor M5 | 22.64 | 24.96 | 0/40 |
| Prime M5 | 22.57 | 22.19 | 0/40 |
| Uniform random, seed 1729 | 27.85 | 26.53 | 1/40 |
| First listed key | 28.48 | 29.34 | 0/40 |

All three model scores fell below the first-key control. The paired comparisons with random are less conclusive for Hive and Raptor. The [comparison code](../../arcade/benchmark/compare.py) resamples paired cases within each game and tier 4,000 times. Intervals describe uncertainty across these cases with a fixed policy and control seed. Each architecture has one trained checkpoint.

| Test difference | Points | Paired 95% interval |
|---|---:|---:|
| Raptor minus Hive | +0.26 | −2.19 to +2.63 |
| Raptor minus Prime | +2.77 | +0.74 to +4.90 |
| Hive minus Prime | +2.51 | −0.11 to +5.13 |
| Hive minus random | −1.83 | −5.19 to +1.45 |
| Raptor minus random | −1.57 | −4.85 to +1.56 |
| Hive minus first key | −4.64 | −7.25 to −2.09 |
| Raptor minus first key | −4.38 | −7.76 to −1.06 |

### Why the high game scores need care

- **Two Orchards** gave Hive 71.93. It picked the familiar tree on all 210 distinct inputs with a choice. Raptor picked the unknown tree on all 919 of its inputs and scored 37.53.
- **Scout’s Fee** gave Raptor 76.79. It chose R on all 80 distinct inputs with a choice. Both this score and Hive’s orchard score exactly match first-key play.
- **Shell Shuffle** has balanced test answers. Hive and Raptor always chose A and earned 25/100 each. In **Maze**, each chose east on all 180 distinct decision inputs and ended all 40 layouts in a loop.

Distinct input counts depend on which branches a policy visits. Repeated identical public inputs count once per report. These counts describe decisions, while the scores use the benchmark’s case weights.

### Test scores by game

Each game has 40 test cases except Expedition, which has 36.

| Game | Hive | Raptor | Prime | Random | First key |
|---|---:|---:|---:|---:|---:|
| Crate Escape | 2.50 | 5.00 | 0.00 | 2.50 | 2.50 |
| Switchyard | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Codebreaker | 0.62 | 3.00 | 1.88 | 1.88 | 0.62 |
| Shell Shuffle | 25.00 | 25.00 | 25.00 | 25.00 | 25.00 |
| Number Forge | 5.00 | 5.00 | 5.00 | 2.50 | 5.00 |
| Maze | 1.37 | 1.37 | 1.84 | 3.10 | 0.00 |
| Two Orchards | 71.93 | 37.53 | 36.43 | 30.33 | 71.93 |
| Last Lantern | 19.44 | 19.03 | 17.41 | 53.13 | 59.87 |
| Storm Ferry | 29.23 | 28.22 | 17.76 | 29.71 | 17.50 |
| Beacon Bay | 59.45 | 60.87 | 58.77 | 54.23 | 59.48 |
| Scout’s Fee | 40.66 | 76.79 | 71.76 | 68.88 | 76.79 |
| Signal Towers | 59.80 | 53.29 | 48.71 | 57.45 | 59.80 |
| Expedition | 6.12 | 9.40 | 3.96 | 16.25 | 2.94 |

## Verification and reproduction

The [aggregate audit](../audits/mantis_m5_context_arcade_v1.json) contains the checkpoint and roster digests, output locations, per-game action counts, comparisons, diagnostic results and job records. All three final EMA checkpoints were at step 413, with the same tokenizer and nine evaluation cycles. The weights matched the prior post-training audits. Prime served as the reference specified by the context trial. No weights changed.

- **Context.** The [trial manifest](../../queues/mantis_context_trial.yaml) specifies the three checkpoints and pinned roster. I built and audited seed 1729 and used Docker on Pop!_OS. Queue task 131 stopped before scoring because the queue worker lacked Docker access. The direct login session passed all three probes and ran the complete trial with the same isolation, CUDA custom kernels and `--runtime docker`. Job 139 ran the additional `--suite conversation --fixed` checks. Replay verified the recorded turns and summaries. Raw episodes remain in the desktop’s private run directories.
- **Arcade.** Jobs 132–138 ran the roster audit, both controls and all six checkpoint evaluations on CPU with two threads. The [standard commands](../../arcade/benchmark/README.md) used `--depth 9` for both splits. All ten reports replayed on Pop!_OS and locally. The controls exactly matched the existing reports. Local replay files are under `arcade/outputs/benchmark-v1/mantis_m5_c9/{dev,test}/`.
- **Checks.** The local Arcade and context test suites passed 22 checks. The remaining Docker integration test passed on Pop!_OS. The three context comparisons used the same rendered prompts where the protocols match. The legal-letter diagnostic script is stored with its separate desktop reports.
