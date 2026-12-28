# Mantis-Raptor-Memory

**Can Raptor remember which branch it explored when the same junction comes back into view?**

Keep [Raptor’s](mantis_raptor_concept.md) normal attention over every visible token. Add a small, separately gated attention head over the last 16 completed interactions. Each entry summarizes the visible history at the moment an action’s outcome became known. The first test is whether this helps the model choose different actions after different histories even when the last several moves look identical.

**Status** — Proposed continuation from the 1B Path A EMA. The interaction buffer, read head and boundary handling are new work. The [paired maze corpus](../../maze_loop_fuel/README.md) and [rollout trainer](../../maze_loop_fuel/rollout.py) provide a starting curriculum. [All successor concepts](mantis_raptor_successor_experiments.md)

| Design quantity | Raptor-Memory |
|---|---:|
| Stored parameters with one 64-wide head | 50,199,681 |
| BF16 weights alone | 95.75 MiB |
| Original BF16 KV cache at batch 1, length 2,048 | 12 MiB |
| Extra BF16 event keys and values at batch 1 | 4 KiB |
| Maximum completed interactions | 16 |
| Cycles for prompt prefix / default prediction | 0 / 9 |
| Additional reads at nine cycles | 2 |

## What should be remembered?

Imagine two histories ending at the same junction. In the first, the agent already explored the east branch and found a dead end. In the second, it explored the west branch instead. The last six moves, present view and destination are identical. If the only unfinished exit is west in the first case and east in the second, credit requires both choices. A second control changes the order of two irrelevant trips while preserving the correct move.

[Hive](mantis_hive_concept.md) publishes a cycle-three summary for every token. Restricting Hive to its own snapshot reduced its paired Lua score from 192/600 to zero in the [intervention study](../mantis50_1b_design_comparison.md). That establishes dependence on earlier states. It leaves open whether a small set of events helps Raptor use information across a delay.

Raptor M5 chose east on every distinct test Maze input and solved 0/40 [Arcade mazes](../mantis_m5_context_arcade_v1.md). It had received plain-prompt SFT. To measure the value of memory, train ordinary Raptor on the same interactive examples as the proposed variant.

## When to write an entry

Define an event by a completed **action and its ensuing public observation**. For the first implementation, derive boundaries from the [existing maze renderer](../../shared/evaluation/maze/runner.py). The entry becomes visible after the next row’s position and four view distances are available. That row’s next action is still unknown. The initial observation alone creates no entry.

```text
observed row 0   → choose a₀                         no entry yet
observed row 1   → publish summary of a₀ and row 1   → choose a₁
observed row 2   → publish summary of a₁ and row 2   → choose a₂
```

Use a deterministic parser of visible text. Map each completed boundary to a token offset and test it against incremental tokenization. A boundary must be recognizable from the prefix alone. If a tokenizer merge crosses the boundary, publish only once the full token is visible. Use the same rule in teacher forcing and generation. The parser must never inspect a future action, reward, solver, hidden board or benchmark ID. An incomplete record creates no entry.

For later tool tasks, use a completed public tool result paired with the preceding command. Keep this extension separate from the first maze experiment. An ordinary Lua or prose prompt with no recognized interaction has an empty buffer.

## Forward pass

Retain width 512, four independent Sync blocks, the 2,048-position window, four lanes and two banks of 32 experts with two selections each. Let `h[j]` be the final contextual Sync vector at the token completing an event. It already includes the preceding action and visible history. Project it once with two bias-free maps shared across depth.

```text
z[j] = RMS(h[j])
K[j] = Wk z[j]                     Wk, Wv are 64 × 512
V[j] = Wv z[j]
```

At position t, select up to 16 most recent completed entries in the same document and episode with `j ≤ t`. Age zero denotes the newest entry. On cycles 4, 7 and 10, when reached, read these entries from the pooled Gear A input `u_A`. Use the existing token attention on every cycle.

```text
q         = Wq RMS(u_A)                              Wq is 64 × 512
score[j]  = dot(q, K[j]) / 8 + age_bias[age(j)]
attention = softmax(score over eligible entries)
event     = Wo sum_j(attention[j] × V[j])             Wo is 512 × 64
fetch     = ordinary_fetch + tanh(g) × event
```

Pass the combined fetch into [Gear A’s existing scatter and combination step](../../models/trapdoor24/model.py). Gear B still compares lanes and routes two experts. Use FP32 score reductions and softmax. If no entry is eligible, skip the event read and return the ordinary fetch. Never apply softmax to an entirely masked row.

Initialize the four projections with Raptor’s usual nonzero initialization. Set the 16 age biases and the shared scalar gate `g` to zero. This preserves the donor’s function at initialization. The first backward pass can train the gate. Check projection gradients after the gate opens. Initializing the output projection to zero as well would block the first gate gradient.

## Cost and causal boundaries

| Added component | Parameters |
|---|---:|
| Query, key, value and output projections, 4 × 512 × 64 | 131,072 |
| Relative event-age biases | 16 |
| Scalar gate | 1 |
| **Total added** | **131,089** |

Use parameter-free RMS and share all new weights across cycles. The additional cache holds `16 × 2 × 64 × 2 = 4,096` bytes per sequence plus positions, validity bits and buffer metadata. A full read costs about 67,584 multiply-accumulates for the query, output and two attention products. Each event write costs another 65,536. Measure parsing, gather and launch costs separately. The buffer provides a second view of information inside the original window. It does not extend the 2,048-token limit.

| Operation | Required behavior |
|---|---|
| Zero-cycle prefill | Build entries from causal Sync states. Retain the last 16 eligible events for decoding. |
| Full training row | Gather the correct rolling 16 entries **per query**. Earlier queries cannot see the final buffer for the whole row. Preserve gradients through selected entries. |
| Chunked decoding | Carry parser state across chunks, append each entry once and evict the oldest on write 17. |
| Rewind or branching | Restore the corresponding parser state and entries, including evicted ones, or rebuild from the visible prefix. A length decrement alone is insufficient. |
| Independent examples | Reset on document and episode boundaries. Reuse no entries across unrelated rows. |
| [Arcade](../../arcade/benchmark/README.md) | Reconstruct solely from the current public prompt. Repeated inputs must give identical choices in any evaluation order. |

## Separate the training effect from the memory effect

On the dedicated maze suite, [Turbo](../mantis_turbo_maze_results.md) solved 289/300 paired decisions but only 1/36 fresh episodes after direct training. A further mixed rollout stage reached 34/36 fresh episodes. Run an equal-update control on Raptor before attributing any improvement to the new head.

1. **Learn the interface.** Start ordinary Raptor from `mantis_raptor_1b_stage2_pathA_v1/ckpt_final_ema.pt`. Use 1,000 [direct updates](../../maze_loop_fuel/train.py) on paired histories with reasoning and replay. Keep the common checkpoint.
2. **Choose a curriculum.** Fork two 1,000-update continuations from that checkpoint. Set `rollout_frac` to 0 or 0.5. In the mixed arm, alternate the maze batch between paired decisions and supervised actions from full trajectories including wall recovery. In both arms, retain two reasoning batches and one replay batch per update. Log actual token counts, peak memory and elapsed time. Use separate development layouts to select the recipe.
3. **Test memory.** Enable the new head from the original Path A starting point and repeat both stages of the selected recipe. Compare against ordinary Raptor receiving the same examples, order, learning rates and cycle draws. Check the longest update on the 16 GB desktop before scheduling a run. Keep the logical batch fixed if splitting backward passes.

## Verification and decision

- **Parity and isolation.** With the gate closed, match the donor’s logits. With it open, compare full forward, token-wise and uneven chunked execution. Cover empty, one, 16 and 17 events, packed rows, resets, rewinds and a suffix edit that must leave prior logits unchanged.
- **Causal intervention.** Exchange one relevant entry between aligned histories while retaining the recipient’s original token memory. Measure movement toward the paired action. Repeat with an irrelevant entry of the same age on matched controls. Compare with closing the gate entirely. Record how often the decisive event was already evicted.
- **Behavior.** Score both sides of the 150 long-delay pairs, the 50 irrelevant-edit controls, fresh episode solves, wall hits and recovery. Report Arcade Maze separately from the dedicated 36-board diagnostic. Exclude overlapping layouts before training and reserve new families for confirmation.

**Decision.** Advance only if the trained memory model improves both long-delay paired accuracy and unassisted fresh solves over equally trained Raptor, with a larger response to relevant than irrelevant swaps. Repeat on a second seed and inspect paired uncertainty by layout. Track Lua, short and long rule retention, first-token time and decode speed. If demonstrations account for the gain, keep the simpler backbone and adopt the curriculum.
