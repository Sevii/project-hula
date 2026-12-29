# Four experiments for a Mantis-Raptor successor

**Start with the offline Raptor-Adaptive oracle audit and Raptor-Split.** The Adaptive audit runs on frozen checkpoints in minutes to measure realistic early-exit headroom and sync overhead; Split tests a specific Gear B write constraint for 36–196 extra parameters. Next establish a working maze Raptor and test Raptor-Memory. Gate the expensive fresh Raptor-Asymmetric pilots on confirming 100M long-rule power and prioritizing `Prime top-4` vs `32/32`. Keep each change independent until it beats its own control.

These are proposals. The measurements below come from the [nine-checkpoint comparison](../results/mantis50_1b_design_comparison.md), the [depth sweep](../results/mantis_hive_raptor_1b_posttrain_benchmarks.md) and the [interactive evaluations](../results/mantis_m5_context_arcade_v1.md).

## Design files

Each concept changes one part of [Mantis-Raptor](mantis_raptor_concept.md). The starting point determines which comparisons are fair.

| Concept | Change | Starting point | Primary test |
|---|---|---|---|
| [Raptor-Split](mantis_raptor_split_concept.md) | Learn read/key-aware and per-expert lane write corrections | Raw 1B weights | Paired Lua execution after Path A |
| [Raptor-Asymmetric](mantis_raptor_asymmetric_concept.md) | Redistribute 64 experts (`48/16`, `16/48`) with scaled zero-centered balancing | Matched fresh pilots | Lua and long rule pairs after Path A |
| [Raptor-Adaptive](mantis_raptor_adaptive_concept.md) | Use cycle-`5→6` convergence, lane geometry and pooled state for 3-class exit control | Frozen M5 (and Path A check) | Generation latency at preserved accuracy |
| [Raptor-Memory](mantis_raptor_memory_concept.md) | Retrieve up to 64 actions/outcomes with 4 QK-normed heads and a null slot | Path A EMA | Delayed decisions and complete maze solves |

## 1. Let the Gear B updates write to different lanes

[Gear B](../../models/mantis_raptor/model.py) computes a dense update and two routed expert updates, adds them and sends the sum to all four lanes. Each lane can scale or reverse the sum. A lane cannot accept one update and suppress the others. That might make it hard to preserve a value while computing its replacement.

| Version | Update to lane i |
|---|---|
| Current | `w[i] × (D + π₁ F₁ + π₂ F₂)` |
| Key / QK Split | `w[i] × D + v[i] × (π₁ F₁ + π₂ F₂)` |
| Full Expert Split | `w[i] × D + π₁ v₁[i] × F₁ + π₂ v₂[i] × F₂` |

Keep the original write `w = tanh(z)`. Use the [existing lane queries and keys](../../models/mantis_turbo/kernels/reference.py) plus per-expert lane offsets to form `v_j = tanh(z + Q δa_q + K δa_k + δb + δb_exp[e_j])` (196 added parameters, or 36 for Key Split). All offsets start at zero, so Split initially reproduces the donor. Audit raw 1B `|z|` saturation and `b_update_cosine` first—noting that Raptor’s raw Lua gap vs Prime (`228` vs `266`) predated Path A—so zero-init gradients do not silently vanish. Verify FP32 and BF16 parity before training. Keep the expert count, routing and cache unchanged.

Fork the raw 1B checkpoint into matched Path A continuations. Compare the existing and corrected writes on paired Lua execution, especially table pointers and local state. Check five-hop rules separately. After training, tie `v₁ = v₂ = w` (and zero `δb_exp` separately) to test reliance on the added freedom. Match kernel backends for the 5% latency screen before extending the fused prep/writeback kernels. Advance if the Lua gain repeats without a meaningful rule or latency regression.

## 2. Move experts between the two gears

Prime led on Lua and Raptor led on rules. Their designs differ in several ways. Test a wider expert reallocation (`48/16` and `16/48`) inside Raptor while keeping both routing decisions.

| Gear A / Gear B | Question |
|---|---|
| 32 / 32 | Current baseline |
| 48 / 16 | Does more capacity when reading context improve Lua execution? |
| 16 / 48 | Does more capacity after lane comparison help longer rules? |

Keep two active experts in each gear and the shared A expert. Both banks use the same expert dimensions and router input width, and both 48 and 16 are multiples of 16 for clean grouped-GEMM alignment. All three variants retain 50,068,592 trainable parameters and the same nominal active expert arithmetic. The [configuration](../../models/mantis_raptor/config.py) currently uses one bank size for both gears. Add `n_compare_experts` and verify dispatch, load balancing and parameter totals.

Initialize a common set of 64 experts with their router rows, then partition it into two independent banks. Scale each bank’s balancing step by `sqrt(32/E)` for `E` experts and **zero-center** each bias vector after clamping so sign updates cannot drift into clamp saturation. Mixture weights still come from the original selected logits. Report relative peak load `E × max(n/T)` per bank.

This is the expensive test. Before launching all four fresh 100M pilots, confirm on an existing 100M + Path A checkpoint that pilot scale clears the floor on long rules; prioritize [Prime top-4](../../queues/mantis_prime_top4_pilot_100m.yaml) vs `32/32` to test whether a single routing decision matches two at equal arithmetic. Train matching arms from scratch on identical rows, run the same reasoning curriculum, and confirm promising results at 1B.

## 3. Learn when three more cycles will help

At six cycles Raptor M5 solved 194/200 short pairs and 34/200 long pairs. At nine it solved 195 and 83. Cached decoding fell from 165 to 123 tokens/s. Twelve cycles scored 194 and 79 at 101 tokens/s.

First run a fast **offline oracle audit** measuring exact `C=6` vs `C=9` argmax agreement and win/loss counts by task and position. Freeze M5 (and cross-check offline on frozen Path A EMA). Feed a 3-class controller—comparing a 1,566-parameter linear head and a 16,803-parameter 32-wide MLP—the pooled cycle-six state, four static lane signals, and five zero-cost cycle-`5 → 6` convergence signals (lane movement, pool cosine, Sync anchor cosine, and Gear A/B route-switch flags). Warm-start from log-probability gains, then refine with class-weighted 3-class cross-entropy on `(spoiled, tie, corrected)` using both 6-cycle and 9-cycle tail counterfactuals for multi-token Lua answers. Score tokens by `p₊₁ − λ p₋₁` (`λ ≥ 1`). Continue selected rows from cycle six and run the output head once.

Measure full generation with controller compute and **host-sync (`.item()`) overhead** explicitly separated. A proposed target is at least 10% lower latency than fixed nine, with each rule split and paired Lua within two percentage points of nine or better. Reject a policy that saves time mainly by abandoning difficult examples.

## 4. Give Raptor a memory of completed actions

Hive relied on earlier token summaries. Its performance left open whether those summaries help with distant events. Try storing one summary per completed action and observation, using only the visible history. For example, two visits to the same junction can require opposite turns if a different branch was explored earlier.

Keep Raptor’s original memory available on every cycle. Store the last **64** completed interactions (16 KiB BF16 per sequence, covering 22-move nested backtracks and full `5×5`/`6×6` DFS episodes without evicting the decisive visit). Four 16-wide QK-RMSNormed heads read the boundary context, the move made from a given location, its outcome and the move that led to a given view, plus a learned **null key** with fixed zero value so unvisited junctions return zero instead of hallucinating a past move. Give each head a smooth 2-parameter log-age recency bias (avoiding discrete delay overfitting on OOD 6–8 move pairs) and each active read cycle (`2, 5, 8`) a scalar gate initialized to zero. Vectorize training via masked `[B, T, E_seq]` attention over per-sequence events. Reset at episode and document boundaries, and reconstruct Arcade entries solely from the public prompt.

First establish a trained baseline. Start from Path A, run 1,000 updates on paired maze decisions, then compare 1,000 more updates using only paired decisions versus a 50/50 mix of paired decisions and [rollout demonstrations](../../maze_loop_fuel/rollout.py) in the maze batches. Keep reasoning and replay batches fixed. Repeat the stronger recipe with the additional memory enabled from the start.

Require gains over the equally trained baseline on [long-delay pairs](../../maze_loop_fuel/README.md) and fresh episodes. Swap one relevant earlier summary and one irrelevant summary separately. A useful memory should respond more to the relevant swap. Check wall collisions, recovery, Lua retention, prompt latency, and follow up with a generic delimiter check to separate architectural recall from MazeEval regex segmentation. Report the dedicated maze suite separately from Arcade Maze.

## Selection

Use fresh development families for tuning. Match examples, update budgets and evaluation settings within each comparison. Report actual token counts, wall time and peak memory. Count a pair only when both answers are correct. Repeat the leading changes with a second seed and confirm them on untouched cases before combining them. Keep Path A and M5 comparisons separate since M5 reduced Raptor's paired Lua score from 258 to 212 out of 600.
