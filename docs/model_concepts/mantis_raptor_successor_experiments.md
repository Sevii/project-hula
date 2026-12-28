# Four experiments for a Mantis-Raptor successor

**Start with separate lane writes.** This tests a specific constraint in [Raptor](mantis_raptor_concept.md) for 36 extra parameters. In parallel, a small predictor on the frozen checkpoint can test how much inference time we could save. Keep each change independent until it beats its own control.

These are proposals. The measurements below come from the [nine-checkpoint comparison](../mantis50_1b_design_comparison.md), the [depth sweep](../mantis_hive_raptor_1b_posttrain_benchmarks.md) and the [interactive evaluations](../mantis_m5_context_arcade_v1.md).

## Design files

Each concept changes one part of [Mantis-Raptor](mantis_raptor_concept.md). The starting point determines which comparisons are fair.

| Concept | Change | Starting point | Primary test |
|---|---|---|---|
| [Raptor-Split](mantis_raptor_split_concept.md) | Separate the dense and expert writes | Raw 1B weights | Paired Lua execution after Path A |
| [Raptor-Asymmetric](mantis_raptor_asymmetric_concept.md) | Redistribute the same 64 routed experts | Matched fresh pilots | Lua and long rule pairs after Path A |
| [Raptor-Adaptive](mantis_raptor_adaptive_concept.md) | Choose six or nine cycles per prediction | Frozen M5 weights | Generation latency at preserved accuracy |
| [Raptor-Memory](mantis_raptor_memory_concept.md) | Read the last 16 completed interactions | Path A EMA | Delayed decisions and complete maze solves |

## 1. Let the two Gear B updates write to different lanes

[Gear B](../../models/mantis_raptor/model.py) computes a dense update and an expert update, adds them and sends the sum to all four lanes. Each lane can scale or reverse the sum. A lane cannot accept one update and suppress the other. That might make it hard to preserve a value while computing its replacement.

| Version | Update to lane i |
|---|---|
| Current | `w[i] × (dense + expert)` |
| Proposed | `w[i] × dense + v[i] × expert` |

Reuse the [existing lane keys](../../models/mantis_turbo/kernels/reference.py) for a second 32-element write vector and four biases. Copy the current write parameters at initialization. The equations then agree in exact arithmetic. Verify FP32 and BF16 parity before training. Keep the expert count, routing and cache unchanged.

Fork the raw 1B checkpoint into two matched Path A continuations. Compare the existing and independent writes on paired Lua execution, especially table pointers and local state. Check five-hop rules separately. After training, temporarily tie the writes again to test reliance on the added freedom. Advance if the Lua gain repeats without a meaningful rule or latency regression. If the two write patterns stay identical, keep the simpler model.

## 2. Move experts between the two gears

Prime led on Lua and Raptor led on rules. Their designs differ in several ways. Test expert allocation inside Raptor while keeping both routing decisions.

| Gear A / Gear B | Question |
|---|---|
| 32 / 32 | Current baseline |
| 40 / 24 | Does more capacity when reading context improve Lua execution? |
| 24 / 40 | Does more capacity after lane comparison help longer rules? |

Keep two active experts in each gear and the shared A expert. Both banks use the same expert dimensions and router input width. All three variants therefore retain 50,068,592 trainable parameters and the same nominal active expert arithmetic. The [configuration](../../models/mantis_raptor/config.py) currently uses one bank size for both gears. Separate the counts and verify dispatch, load balancing and parameter totals.

This is the expensive test. Train from scratch on matched rows, starting with 100M-position pilots followed by the same reasoning curriculum. Check utilization and elapsed time. Confirm promising results at 1B. The raw 1B models all scored 0/200 long rule pairs, so pretraining loss alone is a poor selection criterion. Include [Prime top-4](../../queues/mantis_prime_top4_pilot_100m.yaml) to test whether a single routing decision can match two at comparable arithmetic.

## 3. Learn when three more cycles will help

At six cycles Raptor M5 solved 194/200 short pairs and 34/200 long pairs. At nine it solved 195 and 83. Cached decoding fell from 165 to 123 tokens/s. Twelve cycles scored 194 and 79 at 101 tokens/s.

Freeze M5. On training-only sequences, record the change in correct-token log probability from cycle six to nine. Fit a small predictor on the pooled cycle-six state to estimate the benefit of continuing. Decide before running the output head and reuse the first six cycles. Compare against fixed depths and random continuation at the same average cycle count.

Measure full generation with the predictor overhead included. A proposed target is at least 10% lower latency than fixed nine, with each rule split and paired Lua within two percentage points of nine or better. Reject a policy that saves time mainly by abandoning difficult examples.

## 4. Give Raptor a memory of completed actions

Hive relied on earlier token summaries. Its performance left open whether those summaries help with distant events. Try storing one summary per completed action and observation, using only the visible history. For example, two visits to the same junction can require opposite turns if a different branch was explored earlier.

Keep Raptor's original memory available on every cycle. Add a gated read from the last 16 completed turns, starting with the gate at zero. Build summaries from the existing contextual state at each turn boundary. Reset at episode and document boundaries. For Arcade, reconstruct them solely from the current public prompt so decisions remain independent across hidden branches.

First establish a trained baseline. Start from Path A, run 1,000 updates on paired maze decisions, then compare 1,000 more updates using only paired decisions versus a 50/50 mix of paired decisions and [rollout demonstrations](../../maze_loop_fuel/rollout.py) in the maze batches. Keep reasoning and replay batches fixed. Repeat the stronger recipe with the additional memory enabled from the start.

Require gains over the equally trained baseline on [long-delay pairs](../../maze_loop_fuel/README.md) and fresh episodes. Swap one relevant earlier summary and one irrelevant summary separately. A useful memory should respond more to the relevant swap. Check wall collisions, recovery, Lua retention and prompt latency. Report the dedicated maze suite separately from Arcade Maze.

## Selection

Use fresh development families for tuning. Match examples, update budgets and evaluation settings within each comparison. Report actual token counts, wall time and peak memory. Count a pair only when both answers are correct. Repeat the leading changes with a second seed and confirm them on untouched cases before combining them. Keep Path A and M5 comparisons separate since M5 reduced Raptor's paired Lua score from 258 to 212 out of 600.
