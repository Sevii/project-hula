# Mantis-Raptor-Memory

**Can Raptor remember which branch it explored when the same junction comes back into view?**

Keep [Raptor’s](mantis_raptor_concept.md) normal attention over every visible token. Add four small attention heads over the last 64 completed interactions, plus a learned "not found" null slot so unvisited junctions return zero. One slot binds the starting observation, action and outcome. A later visit to the same junction can retrieve the move taken there or the view it led to. Each active read cycle learns how strongly to use this memory.

**Status** — Proposed continuation from the 1B Path A EMA. The interaction buffer, read heads and boundary handling are new work. The [paired maze corpus](../../maze_loop_fuel/README.md) and [rollout trainer](../../maze_loop_fuel/rollout.py) provide a starting curriculum. [All successor concepts](mantis_raptor_successor_experiments.md)

| Design quantity | Raptor-Memory |
|---|---:|
| Stored parameters with four 16-wide heads | 50,199,771 |
| BF16 weights alone | 95.75 MiB |
| Original BF16 KV cache at batch 1, length 2,048 | 12 MiB |
| Extra BF16 event keys and values at batch 1 (`M = 64`) | 16 KiB |
| Pending span sums and origin key at batch 1 | 4 KiB + 32 bytes |
| Maximum completed interactions | 64 |
| Cycles for prompt prefix / default prediction | 0 / 9 |
| Additional reads at six / nine cycles | 2 / 3 |

## What should be remembered?

Imagine two histories ending at the same junction. In the first, the agent already explored the east branch and found a dead end. In the second, it explored the west branch instead. The last six moves, present view and destination are identical. If the only unfinished exit is west in the first case and east in the second, credit requires both choices. A second control changes the order of two irrelevant trips while preserving the correct move.

[Hive](mantis_hive_concept.md) publishes a cycle-three summary for every token. Restricting Hive to its own snapshot reduced its paired Lua score from 192/600 to zero in the [intervention study](../results/mantis50_1b_design_comparison.md). That establishes dependence on earlier states. It leaves open whether a small set of events helps Raptor use information across a delay.

Raptor M5 chose east on every distinct test Maze input and solved 0/40 [Arcade mazes](../results/mantis_m5_context_arcade_v1.md). It had received plain-prompt SFT. To measure the value of memory, train ordinary Raptor on the same interactive examples as the proposed variant.

## When to write an entry

Define an event by a completed **action and its ensuing public observation**. For the first implementation, derive boundaries from the [existing maze renderer](../../shared/evaluation/maze/runner.py). The entry becomes visible after the next row’s position and four view distances are available. That row’s next action is still unknown. The initial observation alone creates no entry.

```text
observed row 0   → choose a₀                         no entry yet
observed row 1   → publish (row 0, a₀, row 1)        → choose a₁
observed row 2   → publish (row 1, a₁, row 2)        → choose a₂
```

Use a deterministic parser of visible text. Map each completed boundary to a token offset and test it against incremental tokenization. A boundary must be recognizable from the prefix alone. If a tokenizer merge crosses the boundary, publish only once the full token is visible. Use the same rule in teacher forcing and generation. The parser must never inspect a future action, reward, solver, hidden board or benchmark ID. An incomplete record creates no entry.

For later tool tasks, use a completed public tool result paired with the preceding command. Keep this extension separate from the first maze experiment. An ordinary Lua or prose prompt with no recognized interaction has an empty buffer.

## One slot, four ways to retrieve it

Retain width 512, four independent Sync blocks, the 2,048-position window, four lanes and two banks of 32 experts with two selections each. Use the final contextual Sync states `h`. For a public text span `S`, form `summary(S) = RMS(mean(h[t] for t in S))`. Summarize the position and view before the move as `origin`, the move itself as `action` and the new position and view as `outcome`. Keep `boundary = RMS(h[j])` at the token completing the event for a view of the whole history.

| Head | Key source | Value source | What the head can retrieve |
|---|---|---|---|
| 1 | Boundary | Boundary | Context at a completed event |
| 2 | Origin | Action | Which way did I go from here? |
| 3 | Action | Outcome | What happened after that move in that context? |
| 4 | Outcome | Action | Which move brought me here? |

Each head owns a bias-free 16 × 512 key projection and a separate value projection of the same size. Store the four key/value pairs together. Every head sees the same eligible events, and eviction removes the whole interaction. The action state is contextual, so two east moves at different junctions can yield different keys.

**Writing incrementally.** Once an observation is complete, keep its projected origin key privately for the next interaction. Accumulate the following action and observation spans separately. When the outcome is visible, publish all four pairs together, then reuse that outcome as the next origin. The pending key never participates in attention. A partial action or outcome cannot displace a completed slot.

## Reading at different depths

At position `t`, select up to **64** most recent completed entries in the same document and episode with `j ≤ t`. Raising capacity from 16 to 64 avoids evicting the decisive first visit during 22-move nested backtracking and 30–55 move `5×5`/`6×6` DFS episodes, at a cost of only 16 KiB per sequence (0.13% of the 12 MiB token KV cache). Age zero denotes the newest entry.

On cycles `c = 2, 5, 8`, when reached, query from Gear A’s normalized fetch input `z_a = attn_norm(u_A)` (already computed for ordinary attention). Reading on `(2, 5, 8)` instead of `(4, 7, 10)` makes two reads available by cycle 6—where [Turbo maze accuracy already saturates](../results/mantis_turbo_maze_results.md)—and activates all three gates during default nine-cycle inference so early Gear B comparisons can act on retrieved history.

Apply `PerHeadRMSNorm(16)` to `q[m]` and `K[m, j]` (matching [`PrivateBurrowSlots`](../../models/trapdoor24/model.py)) to prevent `d_head = 16` softmax collapse during short fine-tunes. Append one learned **null key** `k_null[m] ∈ R^16` paired with a fixed **zero value** `v_null = 0`: when the agent arrives at an unvisited junction, unmatched queries can place weight on the null slot and return zero rather than hallucinating an action from a different cell.

Use a **smooth 2-parameter recency bias** `recency(m, age) = a[m] log(1 + age) + b[m] 1[age = 0]` instead of a discrete per-age lookup table. Because training `Memory` pairs span delays of 2–4 moves while held-out `OOD long` pairs span 6–8 moves, a discrete table risks overfitting training delay indices; a smooth log-age curve extrapolates cleanly across all 64 slots (and can be ablated to zero on content-retrieval Heads 2 and 4).

```text
q[m]        = q_norm(Wq[m] z_a)                           Wq[m] is 16 × 512
K_hat[m,j]  = k_norm(K[m,j])                              k_null[m] is 16
score[m,j]  = dot(q[m], K_hat[m,j]) / 4 + recency(m, age(j))
score_null  = dot(q[m], k_norm(k_null[m])) / 4
weight[m,:] = softmax([score[m, eligible], score_null])
read[m]     = sum_j(weight[m,j] × V[m,j])                 # null value is 0
event       = Wo concat(read[1], …, read[4])              Wo is 512 × 64
fetch       = ordinary_fetch + tanh(g[c]) × event
```

The cycle-two gate admits history early enough to guide the first lane comparisons and routing decisions; cycles five and eight refine or retrieve secondary branches. Pass the combined fetch into [Gear A’s existing scatter and combination step](../../models/trapdoor24/model.py). Gear B still compares lanes and routes two experts. Use FP32 score reductions and softmax. If no entry is eligible, skip the event read and return the ordinary fetch. Never apply softmax to an entirely masked row.

Initialize `Wq, Wk, Wv, Wo` and `k_null` with Raptor’s usual nonzero initialization, and `q_norm, k_norm` weights to ones. Set all recency parameters (`a, b`) and `g[2], g[5], g[8]` to zero. This preserves the donor’s function at initialization. Compute reads even with closed gates during training so the first backward pass trains each gate it reaches. Initializing `Wo` to zero as well would block the first gate gradient.

## Cost and causal boundaries

| Added component | Parameters |
|---|---:|
| Query, key, value and output projections, 4 × 512 × 64 | 131,072 |
| Per-head QK-RMSNorm (`q_norm`, `k_norm`, width 16) | 32 |
| Learned null keys (`4 × 16`, fixed zero value) | 64 |
| Smooth recency parameters (`4 × 2`: log-age slope and `age = 0` bias) | 8 |
| Scalar gates for cycles 2, 5 and 8 | 3 |
| **Total added** | **131,179** |

Share the projections, QK norms, null keys and recency parameters across cycles. The 64 completed slots hold `64 × 2 × 64 × 2 = 16,384` bytes (`16 KiB`) per sequence. During streaming, two 512-wide FP32 span sums take another 4 KiB and the pending 16-wide BF16 origin key takes 32 bytes. Counts, positions and parser metadata are additional. A full read over 64 entries plus the null key costs `73,792` multiply-accumulates (`32,768` query, `4,160` scores, `4,096` value sum, `32,768` output). The key and value projections cost 65,536 per interaction, plus one initial origin key (`8,192`) per episode. These figures exclude span pooling, softmax and parsing. The 2,048-token limit remains in force.

| Operation | Required behavior |
|---|---|
| Zero-cycle prefill | Build entries from causal Sync states. Retain the last 64 eligible events for decoding. |
| Full training row | Project the sequence’s `E_seq` completed events **once** into `[B, E_seq, 4, 16]` K/V and apply a vectorized causal rolling mask `(event_end_pos[j] ≤ t) & (j > latest_event[t] − 64)` (plus the always-visible null key). Avoid materializing per-token `[B, T, 64, 64]` gathers so 16 GB training stays compact while preserving exact gradients into `h_sync`. |
| Chunked decoding | Carry the parser, pending key, span sums and counts across chunks. Append each entry once and evict the oldest on write 65. |
| Rewind or branching | Restore the parser, pending span state and entries, including evicted ones, or rebuild from the visible prefix. A length decrement alone is insufficient. |
| Independent examples | Reset on document and episode boundaries. Reuse no entries across unrelated rows. |
| [Arcade](../../arcade/benchmark/README.md) | Reconstruct solely from the current public prompt. Repeated inputs must give identical choices in any evaluation order. |

## Separate the training effect from the memory effect

On the dedicated maze suite, [Turbo](../results/mantis_turbo_maze_results.md) solved 289/300 paired decisions but only 1/36 fresh episodes after direct training. A further mixed rollout stage reached 34/36 fresh episodes. Run an equal-update control on Raptor before attributing any improvement to the new heads.

1. **Learn the interface.** Start ordinary Raptor from `mantis_raptor_1b_stage2_pathA_v1/ckpt_final_ema.pt`. Use 1,000 [direct updates](../../maze_loop_fuel/train.py) on paired histories with reasoning and replay. Keep the common checkpoint.
2. **Choose a curriculum.** Fork two 1,000-update continuations from that checkpoint. Set `rollout_frac` to 0 or 0.5. In the mixed arm, alternate the maze batch between paired decisions and supervised actions from full trajectories including wall recovery. In both arms, retain two reasoning batches and one replay batch per update. Log actual token counts, peak memory and elapsed time. Use separate development layouts to select the recipe.
3. **Test memory.** Enable the new heads from the original Path A starting point and repeat both stages of the selected recipe. Compare against ordinary Raptor receiving the same examples, order, learning rates and cycle draws. Check the longest update on the 16 GB desktop before scheduling a run. Keep the logical batch fixed if splitting backward passes.

## Verification and decision

- **Parity and isolation.** With all gates closed, match the donor’s logits. With them open, compare full forward, token-wise and uneven chunked execution. Cover empty, one, 64 and 65 events, packed rows, resets, rewinds and a suffix edit that must leave prior logits unchanged. Verify that unvisited junctions place high attention mass on the null slot (`v_null = 0`).
- **Causal intervention.** Exchange one relevant entry between aligned histories while retaining the recipient’s original token memory. Measure movement toward the paired action. Repeat with an irrelevant entry of the same age on matched controls. Compare with closing all gates. Record how often the decisive event was already evicted (expected ~0% at `M = 64`).
- **Behavior and segmentation confound.** Score both sides of the 150 long-delay pairs, the 50 irrelevant-edit controls, fresh episode solves, wall hits and recovery. Report Arcade Maze separately from the dedicated 36-board diagnostic. Exclude overlapping layouts before training and reserve new families for confirmation. Note that the deterministic MazeEval parser supplies explicit `(origin, action, outcome)` chunk boundaries that ordinary Raptor does not receive; if Memory wins on mazes, follow up with a generic delimiter/turn-boundary check before generalizing to tools.

**Decision.** Advance only if the trained memory model improves both long-delay paired accuracy and unassisted fresh solves over equally trained Raptor, with a larger response to relevant than irrelevant swaps. Repeat on a second seed and inspect paired uncertainty by layout. Track Lua, short and long rule retention, first-token time and decode speed. If demonstrations account for the gain, keep the simpler backbone and adopt the curriculum.
