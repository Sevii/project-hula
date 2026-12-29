# Mantis-Hive

**Can a later token reuse an earlier token's intermediate reasoning?**

Hive gives [Mantis-Prime](mantis_prime_concept.md) a second causal key/value memory. Every position publishes a summary of its four lanes once, immediately after cycle three. Starting at cycle four, later positions can read those summaries. The first three cycles for the whole sequence can run in parallel across positions under the usual causal mask.

**Status** — The [model, trainer and GPU checks](../../models/mantis_hive/README.md) are implemented. Parameter and cache sizes are verified. The transfer experiments still require trained checkpoints.

| Design quantity | Hive |
| --- | ---: |
| Stored parameters | 50,331,312 |
| BF16 weights alone | 96.00 MiB |
| BF16 KV cache at batch 1, length 2,048 | 14 MiB |
| Cycles for prompt prefix / default prediction | 3 / 9 |
| Estimated training MFLOPs per position at 9 cycles | 377.91 |

## What information is missing today?

Turbo and Prime store contextualized representations from the Sync stack. Those already contain information about earlier tokens. The result of comparing four lanes during a reasoning cycle stays local to the position that computed it. Hive exposes one such result through a second memory.

Consider the [paired maze example](../../maze_loop_fuel/reuse/README.md). Two players arrive at the same junction from the west and finish the same trip north. Earlier, one explored east and the other explored south. The same local view now requires different moves. An earlier position might encode a completed branch in its third-cycle summary. A later query could retrieve that event. Measure how often the model solves both members of a pair as the delay grows.

The [Turbo rollout v1 results](../results/mantis_turbo_maze_results.md) give a useful reference. The model solved 295/300 ordinary pairs and 104/150 long-delay pairs. Its 34/36 successful fresh episodes show why success on entire games needs a separate measurement.

## Forward pass

Use vocabulary 8,192, context 2,048, width 512, eight query heads, four KV heads of width 64 and 32 rotary dimensions. The Prelude and four independently weighted Sync layers have width-1,536 FFNs. One shared anchor injects the Prelude output before Sync layers two through four.

```text
Once          Embedding → Prelude → four independent Sync layers → h
              h → original memory M₀ and four initial lanes

Cycles 1–3    A reads M₀ → B compares and updates → lanes L³
Snapshot      L³ → shared lane pool → second memory M₃

Cycles 4–C    Continue from L³ with the same gears
              A reads M₃ on even cycles and M₀ on odd cycles
              B compares and updates after each read

Exit          Pool lanes → normalized exit → Coda → final norm → tied logits
```

### First three cycles

Let `h[t]` be the final Sync output at position `t`. Form the original memory from `h` using [`TrapdoorMemoryLatch`](../../models/trapdoor24/model.py). Initialize each lane from `h[t]` plus its learned offset. Execute Prime's Gear A and Gear B three times.

Gear A queries one bank using the four-lane controller, runs one shared and two of 64 routed width-256 experts, mixes the lanes and anchors them to `h`. Gear B uses [rank-32 peer attention](../../models/mantis_turbo/model.py) and a dense signed-difference update. Share both gears across all cycles. Keep `h` as the anchor and router reference throughout.

### Publish once

Reuse the final readout's four score vectors and four biases. Normalize lanes only for scoring and pool the original vectors. The second latch has its own learned RMSNorm, key and value projections, and key normalization.

```text
sᵢ[t] = dot(RMS(L³ᵢ[t]), w_readoutᵢ) + b_readoutᵢ
a[t]  = softmax_over_lanes(s[t])
p₃[t] = Σᵢ aᵢ[t] L³ᵢ[t]
z[t]  = Norm₃(p₃[t])
K₃[t] = PartialRoPE(KeyNorm₃(Wk₃ z[t]), position=t)
V₃[t] = Wv₃ z[t]
```

Use the pooled state before the final exit's Sync injection and Coda. Keep the four individual lanes for cycle four. The pooled vector is a copy for memory. Backpropagate through both the direct lane path and the new memory path, including the shared readout. Keep this snapshot fixed for the rest of the forward pass.

### Alternate reads

| Cycle | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bank read by Gear A | M₀ | M₀ | M₀ | M₃ | M₀ | M₃ | M₀ | M₃ | M₀ | M₃ | M₀ | M₃ |

Use the same query and output projections for either bank. A cycle reads exactly one bank. At nine cycles this gives six original-memory reads and three new-memory reads. Gear B follows each read. At the requested exit, use `RMS(pool(Lᶜ)) + 0.1 RMS(h)`, the width-1,792 Coda, final norm and tied vocabulary projection.

**Causal boundary.** At query position `t`, allow keys at `j ≤ t` in the same document. Position `t` predicts token `t + 1`. Its own snapshot is legal because cycles one through three saw only inputs through `t`. Every summary at an earlier `j` depends only on inputs through `j`. The second bank never reads a state from a later cycle. This gives a parallel training schedule without a token-by-token recurrence through the final answer state.

## Cache contract

Allocate seven banks. Bank 0 holds Prelude KV, banks 1–4 hold the Sync layers, bank 5 holds M₀ and bank 6 holds M₃. Each key or value tensor has shape `[batch, 4, capacity, 64]`.

| Operation | Required behavior |
| --- | --- |
| Prefix prefill | Process all but the final prompt token through cycle three. Store both memories and skip the final Coda and logits. Skip this call on a one-token prompt. |
| First prediction and subsequent decoding | Append the current token to banks 0–5, compute its three-cycle summary, append bank 6, complete the requested cycles and emit logits. |
| Chunked prefill | Use the same starting position and RoPE offsets for both memories. Apply the offset causal mask inside each chunk. Advance the public cache length once all seven banks are ready. |
| Depth sweeps | Reuse a complete prefix for 6/9/12/15 cycles. Rewind every bank to the prefix boundary before evaluating the last position again. |
| Shallow diagnostics | Support 0–2 cycles without a cache. Reject short cached writes that would leave bank 6 incomplete. At three cycles a cached call can publish M₃ even though it has yet to read it. |
| Independent documents | Reset all banks between prompts. Apply the packed-document mask to the front end and both latch reads in training. |

The [maze evaluator](../../maze_loop_fuel/evaluate.py) reads the model’s `prefix_cycles` value and recomputes the Hive prefix for interventions that change cycles one through three. Reusing a clean prefix in those tests gives a different experiment, with the intervention confined to the final position.

## Cost of the second memory

| New component | Parameters |
| --- | ---: |
| Input RMSNorm | 512 |
| Key projection, 512 × 256 | 131,072 |
| Value projection, 512 × 256 | 131,072 |
| Key RMSNorm shared across four heads | 64 |
| **Second latch** | **262,720** |
| Prime including the shared readout | 50,068,592 |
| **Hive total** | **50,331,312** |

Each BF16 bank costs `2 × 4 × 64 × 2,048 × 2 bytes = 2 MiB` at batch one. The extra bank adds 2 MiB at that length and stays fixed as depth changes. Training also retains activations and gradients.

Using [Hula's arithmetic convention](../../models/trapdoor24/config.py), charge one extra latch per position, about 1.576 MFLOPs. The estimate omits the additional pooling reduction, cache writes and checkpoint recomputation.

| Training cycles | Prime MFLOPs per position | Hive MFLOPs per position |
| ---: | ---: | ---: |
| 6 | 308.06 | 309.63 |
| 9 | 376.33 | 377.91 |
| 12 | 444.61 | 446.18 |

The [100M pilot](../audits/mantis50_pilot_v1.json) averages 343.77 MFLOPs per position, about 34.38 PFLOPs. **Prompt latency is the main cost risk.** Prime skips all prefix cycles. Hive runs three. Time first-token latency separately from steady-state decode at prompt lengths 512 and 1,920, with 128 output tokens. Include short-answer maze decisions where prefill can dominate.

## Verification before training

1. **Prime equivalence.** Copy the common weights. In evaluation mode, match Prime through cycle three. Forcing every read to M₀ must reproduce Prime at all depths with the same numerical backend.
2. **Causal isolation.** Change the suffix and check every preceding snapshot and logit. Change a prior packed document and check the next document. Run both tests with dense and accelerated attention. Include a deliberately unmasked negative control.
3. **Cache parity.** Compare full-sequence, one-token and uneven chunked prefill at 3, 6, 9 and 12 cycles. Check all bank lengths, one-token prompts, rewinds and the final legal position. An incomplete prefix must fail explicitly.
4. **Gradient path.** At four cycles, verify that a loss at a later position reaches earlier M₃ values and both new projections. With M₃ restricted to the current position, that loss must have zero gradient to earlier M₃ entries. Check optimizer membership and count the shared readout once.
5. **Resource check.** Profile BF16 at 12 cycles and microbatches four and two. Record peak allocated and reserved memory. When checkpointing, preserve the gradient through the snapshot and count expert selections only once.

## Test whether information actually crosses positions

Use [the shared training plan](../../MANTIS50_TRAINING_PLAN.md) and seed 1729. Train six cycles to 65M positions, twelve to 80M, then 6/9/12 with 30/40/30% of cooldown updates. Use the same [Loop Fuel v1 Path A](../results/loop_fuel_release_v1_exp6a_results.md) and [maze rollout curriculum](../results/mantis_turbo_maze_results.md) as the other designs. Score identical examples at nine cycles.

| Comparison | Question |
| --- | --- |
| Prime | Does the second memory justify its prefill cost? |
| Hive with M₃ restricted to the current position | Does the trained model use earlier summaries beyond its own saved state? |
| Hive trained with a second latch on `h` instead of `p₃` | Would an additional projection of the original representation explain the gain? |
| Replace an earlier M₃ entry with the aligned entry from its paired history while keeping M₀ fixed | Does changing that specific remembered event move the answer toward the paired answer? |
| Permit M₃ only on the prompt, then only on generated positions | Is the benefit in interpreting the input or in reusing partial work during generation? |

For the last intervention, restrict **source** positions and fall back to M₀ when no eligible key exists. Record the fallback rate. Use aligned histories with identical position indices for swaps so rotary position changes cannot explain the result. Interpret interventions as dependence tests and separately trained controls as comparisons of learning.

**Decision.** Look for repeatable gains on long-delay pairs, object tracking and unseen multi-token Lua programs. Report complete maze solves, wall collisions and paired uncertainty alongside those gains. If improvements survive removing earlier summaries, the evidence favors local reuse. If they disappear and Hive also beats the second-`h` control, the results support sharing partial computations across positions. Compare against [Raptor](mantis_raptor_concept.md) at equal elapsed time before choosing a deployment model.
