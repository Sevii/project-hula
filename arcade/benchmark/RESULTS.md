# Arcade Benchmark v1 · CPU baselines

**Mantis Hive 100M scored 23.68/100 on development.** It trailed the seeded random control by 4.16 points and the first-key control by 4.80 points. Both paired 95% intervals include zero. These 130 examples provide a starting point for training comparisons. With only two cases per game and tier, individual differences are uncertain.

**The clearest pattern was repeated actions.** Hive always chose the familiar tree in Two Orchards and always took the ferry in Storm Ferry, scoring 66.83 and 59.24 respectively. It chose A in all ten Shell Shuffle cases, moved only south in Maze and never banked voluntarily in Last Lantern. The high orchard and ferry scores are achievable without adapting to evidence.

## Scores out of 100

The development split has ten cases per game. The test split has 40 per game except Expedition, which has 36. Only the controls ran on test. Each score weights five tiers equally. See the [benchmark protocol](README.md) for normalization and exact outcome weighting.

| Game | Hive dev | First dev | Random dev | First test | Random test |
|---|---:|---:|---:|---:|---:|
| Crate Escape | 0.00 | 0.00 | 0.00 | 2.50 | 2.50 |
| Switchyard | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Codebreaker | 0.00 | 0.00 | 0.00 | 0.62 | 1.88 |
| Shell Shuffle | 30.00 | 30.00 | 30.00 | 25.00 | 25.00 |
| Number Forge | 0.00 | 0.00 | 0.00 | 5.00 | 2.50 |
| Maze | 2.20 | 0.00 | 1.09 | 0.00 | 3.10 |
| Two Orchards | 66.83 | 66.83 | 43.88 | 71.93 | 30.33 |
| Last Lantern | 11.29 | 63.27 | 56.25 | 59.87 | 53.13 |
| Storm Ferry | 59.24 | 10.00 | 15.99 | 17.50 | 29.71 |
| Beacon Bay | 44.57 | 60.45 | 67.76 | 59.48 | 54.23 |
| Scout’s Fee | 47.17 | 76.76 | 69.52 | 76.79 | 68.88 |
| Signal Towers | 41.56 | 55.45 | 61.67 | 59.80 | 57.45 |
| Expedition | 5.00 | 7.50 | 15.83 | 2.94 | 16.25 |
| **Macro score** | **23.68** | **28.48** | **27.85** | **29.34** | **26.53** |

## Development comparison

Positive changes favor Hive. Each resample keeps cases paired and keeps the same number of examples per game and difficulty. The intervals describe variability across these cases for a fixed policy and baseline seed.

| Control | Change | Paired 95% interval | Better | Worse | Same |
|---|---:|---:|---:|---:|---:|
| Random | -4.16 | -9.43 to +1.03 | 28 | 38 | 64 |
| First | -4.80 | -10.93 to +1.36 | 26 | 32 | 72 |

## Hive by difficulty

| Game | T1 | T2 | T3 | T4 | T5 |
|---|---:|---:|---:|---:|---:|
| Crate Escape | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Switchyard | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Codebreaker | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Shell Shuffle | 50.00 | 0.00 | 50.00 | 0.00 | 50.00 |
| Number Forge | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Maze | 2.50 | 0.62 | 2.50 | 3.21 | 2.14 |
| Two Orchards | 50.00 | 50.00 | 50.00 | 85.50 | 98.65 |
| Last Lantern | 50.00 | 0.52 | 0.00 | 0.00 | 5.94 |
| Storm Ferry | 50.00 | 79.50 | 68.46 | 62.64 | 35.59 |
| Beacon Bay | 50.00 | 57.17 | 54.40 | 50.00 | 11.29 |
| Scout’s Fee | 93.86 | 47.43 | 28.36 | 12.86 | 53.35 |
| Signal Towers | 50.00 | 50.00 | 37.20 | 45.78 | 24.83 |
| Expedition | 25.00 | 0.00 | 0.00 | 0.00 | 0.00 |

## Reproduction

Use the [benchmark commands](README.md#run-a-benchmark). The local run used the recovered EMA checkpoint from the 100M pilot at step 1,984, nine cycles, two CPU threads, and greedy one-token choices. No weights changed. The random control used seed 1729. All five final reports were replayed against the frozen roster.

The final development evaluation used 1,899 distinct public inputs. When the development Shell Shuffle positions were balanced across tiers, 1,895 identical inputs reused responses from the same checkpoint and four changed prompts were evaluated again. The solver recomputed scores on the final roster.

| Identifier | SHA-256 |
|---|---|
| Roster | `173de41700ad16788bfe0db44e1ad20255c72df4d49a0c76d20fb849214fcaac` |
| Checkpoint | `f6c57a4b5fd627e2d10e7d3e2dc22c66c5c6ffde1bf8f207288d5bfe1519ee8a` |
| Tokenizer | `de37056106f0516cc6233a49e0c1029c9f17b55be51486ea8f914774f9d2a16d` |
