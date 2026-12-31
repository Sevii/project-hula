# Osprey-50M · Long-context reasoning with Read Once, Loop Many

**Research question.** Can a small model follow a chain of evidence across a long document, write verifiable intermediate steps, and keep twelve reasoning cycles per token affordable?

**Status · Design and CPU reference.** The [reference checker](../../scripts/check_osprey50.py) exercises the proposed graph with random weights. Training, reliable recall at 32K, generation quality, GPU memory fit and speed remain open. The first experiment is an 8K pilot.

| Property | Proposed v1 |
|---|---|
| Stored parameters | **50,068,592** with the [Mantis-Raptor](mantis_raptor_concept.md) parameter layout |
| Total context | **32,768** positions, 16× Raptor's 2,048 |
| Longest reasoning example | 28,156 prompt positions + 4,096 work tokens + 512 answer tokens + 4 completion markers |
| Recurrent depth | 0 for prompt prefill, 6 / 9 / **12** cycles per prediction |
| Cross-token memory | Five local 1,024-position windows and one full-length causal KV bank |
| Approximation | [ROLM](https://github.com/ZhixuDu/ROLM) on eligible scratchpad predictions only. Exact training, direct answers and final answers |
| BF16 storage at 32K, batch one | 95.50 MiB weights, **37 MiB persistent KV**, about 261 KiB of temporary summaries per active request |

## The task that should justify the model

A question at the beginning of a file asks how many units of order 73 remain usable. Near token 1,000 a manifest links order 73 to shipment 418. Near token 14,000 the receiving log lists 84 units for that shipment. Near token 26,000 an amendment revises the damaged count from 9 to 12. Other shipments have similar numbers.

A training target can be a short machine-checkable chain of thought. The record identifiers below appear in the input.

```text
<work>
M17   shipment(73) = 418
R42   received(418) = 84
A09   damaged(418) = 12
usable = 84 - 12 = 72
</work>
<answer>72<EOS>
```

The verifier resolves each identifier against the source, checks the join, applies the latest valid amendment and recomputes the arithmetic. Changing 12 to 14 should change the answer to 70. Editing a different shipment should leave it at 72. Present all three independently. A model that copies the latest number, ignores the first record or writes a plausible but unsupported trace can now be identified.

**Why use both kinds of reasoning?** The recurrent core can revise a retrieval or calculation before emitting a token. Emitted work becomes ordinary history that later predictions can read. Only emitted tokens carry that work across positions. Four hidden lanes reset at each new input. Long scratchpads are a capacity limit, never a length target.

## One local encoder, one global memory, two recurrent gears

```mermaid
flowchart TD
    I["Prompt or one newly consumed token"] --> L["Prelude + four Sync blocks<br/>1,024-position causal windows"]
    L --> K["Append one global key and value per KV head"]
    L --> S["Initialize four lanes from the current Sync state"]
    K --> A
    S --> A
    subgraph Loop["Reuse the same two gears for 6, 9 or 12 cycles"]
      A["Gear A · read global memory<br/>shared expert + 2 of 32 routed experts"] --> B["Gear B · compare lanes<br/>dense update + 2 of 32 routed experts"]
      B -->|next cycle| A
    end
    B -->|last cycle| O["Pool lanes, add Sync residual, Coda, tied vocabulary head"]
    O -->|work or answer token| I
    O -->|EOS| E["Stop"]
```

The prompt prefix runs only through the front end and memory write. The last prompt token starts the first prediction. Thereafter each consumed token appends exactly one entry to each bank before Gear A runs. Recurrent updates never write KV. For a fixed token history this keeps future KV independent of depth and attention approximation. Free generation can still diverge as soon as one emitted token changes.

### Weight and position contract

Use the [Raptor core](../../models/mantis_raptor/model.py) at width 512, eight query heads and four KV heads of width 64. Keep RMSNorm, QK normalization, SwiGLU, four-lane mixing, partial RoPE and the tied Hula 8,192-token embedding. All five front-end blocks have separate weights. Each gear shares its weights across cycles.

| Component | Construction | Parameters |
|---|---|---:|
| Tied embedding and head | 8,192 × 512 | 4,194,304 |
| Prelude and four Sync blocks | Local attention, FFN width 1,536 | 15,734,400 |
| Shared Sync anchor | Bottleneck 64 before Sync blocks 2–4 | 98,816 |
| Global latch | RMSNorm, K and V projections, K norm | 262,720 |
| Gear A | Lane initialization, context query, mixing, one shared and 32 routed width-256 experts | 13,587,812 |
| Gear B | Rank-32 comparison, signed write, dense width 512 and 32 routed width-256 experts | 13,434,952 |
| Exit | Lane pooling, Coda width 1,792, final norm | 2,755,588 |
| **Total** | ROLM adds zero learned parameters | **50,068,592** |

Gear A reads one query per head from the lane mixture. Gear B routes on the context and signed difference **after** the fetch. Keep both learned expert selections live on every cycle. ROLM selects memory chunks independently of both expert routers. Exit through `RMS(pool(lanes)) + 0.1 × RMS(h_sync)` and the native token-wise Coda.

- **Local attention** at position `i` sees positions `max(doc_start, i−1023)…i`. Keep the [existing local RoPE convention](../../shared/blocks.py) for the first 16 channel pairs with frequency `10000^(−2j/64)`. Five such layers have a maximum receptive field of 5,116 tokens.
- **Global attention** sees all same-document positions through `i`. Build a separate FP32 table over the 32 rotated dimensions with frequency `1000000^(−2j/32)`, for `j = 0…15`. Use it for both latch keys and Gear A queries. Leave the other 32 channels unrotated. Slicing a 64-dimensional table would change the slowest frequencies. Train with these positions from initialization.
- **Cache** positions count from the document start and never wrap with local storage. Attend against the old tail plus the incoming chunk before evicting old entries. Keep all global KV. Serve one document per live row. Isolate packed examples during training and reset all banks at a new request. The stock [Trapdoor cache](../../models/trapdoor24/model.py) allocates every bank at full length, so the local banks need bounded storage.

## What ROLM does on a work token

The [upstream algorithm](https://github.com/ZhixuDu/ROLM/blob/main/rolm/reference.py) reuses information across cycles of **one prediction**. Osprey already has invariant memory before cycle 1. Use that memory directly. This would require a native Hula implementation because the [vLLM integration](https://github.com/ZhixuDu/ROLM#quick-start) assumes a last-loop cache and supports at most 16 initial sink tokens.

| Prediction phase | Global attention |
|---|---|
| Prompt prefix | Write memory, skip the loop |
| Predict the opening work marker, direct mode, or fewer than 2,048 live positions | Exact on every cycle |
| Inside work, 12 cycles | Full reads on **1, 3, 6, 10**. Route the other eight |
| Inside work, 9 cycles | Full reads on **1, 2, 4, 7**. Cycle 1 can skip saving summaries |
| Inside work, 6 cycles | Exact speed control |
| After consuming the closing work marker | Exact through the answer and EOS, with the same history |

The fourth full read is a conservative choice. In an exploratory CPU comparison on the **pretrained Raptor** checkpoint, adding cycle 7 to the upstream 1/2/4 schedule reduced mean next-token KL from 0.00273 to 0.00144 nats on 320 teacher-forced positions. That probe used the original short-context model and upstream protected spans. Test three versus four reads again on Osprey. Exact answer reads cannot undo errors already written into the scratchpad.

### Which positions are read exactly?

Put the question and task instructions first. Include BOS in a **128-token header**. Use exact decoding for requests that need more protected instruction tokens. At each work prediction protect the first 128 positions and the latest 256 positions including the current key. Both are reread exactly each cycle. The remaining middle includes older work once it leaves the recent window.

```text
[ header, 128 ][  distant evidence and older work, up to 128 chunks  ][ recent, 256 ]
    exact             updated chunk weights + best chunk reread            exact
```

These protected spans, the fourth read and the phase switch are Osprey design choices. The upstream defaults use four initial tokens and 60 previous tokens plus the current token. Exact token scores still compete against an approximate normalization denominator on routing cycles.

### Read and route equations

For live length `T`, split `[128, T−256)` into consecutive chunks of width `ceil((T−384)/128)`. Exclude padding and empty chunks. For each query head and chunk, a full read at query `q₀` computes

```text
sᵢ  = q₀ · kᵢ / 8
mⱼ  = logsumexp(sᵢ within chunk j)
pᵢ  = exp(sᵢ − mⱼ)
oⱼ  = Σ pᵢ vᵢ
gⱼ  = Σ pᵢ kᵢ / 8
```

On a routing cycle, estimate each chunk's log mass as `mⱼ + gⱼ · (q − q₀)`. Select the largest per query head. Recompute that chunk's mass and value average exactly at `q`, replacing both estimates for this cycle only. Apply one FP32 softmax over the protected tokens' exact logits and all chunk log masses. Mix the protected values and chunk averages with those weights. Preserve the original summaries until the next full read. Discard them at the next token.

Keep a native exact path for fallback, training, short contexts and numerical comparisons. If summary values become nonfinite, recompute the current position exactly from its initial lanes and existing latch without appending KV twice.

### What the traffic estimate includes

| Live positions | Persistent BF16 KV | Exact C12 | Four reads | Estimated reduction | Three reads |
|---:|---:|---:|---:|---:|---:|
| 8,192 | 13 MiB | 101 MiB | 45.03 MiB | 55% | 37.27 MiB |
| 16,384 | 21 MiB | 197 MiB | 78.03 MiB | 60% | 62.40 MiB |
| 32,768 | 37 MiB | 389 MiB | 144.03 MiB | 63% | 112.65 MiB |

The last four columns describe **logical KV and summary transfers per eligible work prediction**. They exclude weights, projection work, prefill, answer tokens, GPU cache hits and launch overhead. The earlier, more optimistic three-read estimate used a smaller protected region. Measure time to a correct answer separately.

Each bank uses 1 KiB per position in BF16. Persistent storage is `5 × min(T,1024) + T` KiB. For 12 cycles and four full reads, count `5 × 1024 + 4T + 8 × (384 + 2 × chunk_width) + 16 × 261` KiB at long lengths. The factor two allows different top chunks for the two query heads sharing a KV head. The 16 summary transfers cover four writes and twelve reads. The [upstream storage layout](https://github.com/ZhixuDu/ROLM/blob/main/rolm/kernels.py) gives 256 KiB for FP16 outputs and derivatives, 4 KiB for FP32 masses and 1 KiB for a BF16 anchor query. The CPU reference uses FP32 and materializes temporary tensors.

## Training an explicit scratchpad

Use the existing Hula [tokenizer contract](../guides/text_training_data_format.md). Assign reserved IDs 3–7 to `REASON`, `DIRECT`, `OPEN`, `CLOSE`, `ANSWER` in that order. BOS, EOS and PAD stay 0, 1 and 2. The markup in the example represents control IDs. Encode text separately, escape literal special strings, inject control IDs in the collator and parse IDs before stripping specials. Store the mapping and tokenizer hash in the run manifest.

```text
mode     supplied prompt                 generated completion
reason   BOS  question  evidence  REASON  OPEN  work  CLOSE  ANSWER  result  EOS
direct   BOS  question  evidence  DIRECT  ANSWER  result  EOS
```

The mode is supplied. The model emits all subsequent tokens. Keep positions and KV continuous across the whole row. Reject malformed traces, early EOS, missing answers and over-budget completions when scoring. Reserve space before accepting a request. Reduce the work budget explicitly or reject an oversized input instead of silently discarding evidence.

Use the [Trace-50M](trace50_cot_model_spec.md) idea of separate per-example means. Give the span from OPEN through CLOSE half the loss and ANSWER through EOS the other half. For direct examples use only the answer mean. Mask prompt, padding and cross-document targets. Train on verified transitions, bind intermediate values to evidence IDs, and accept equivalent valid programs in the verifier. Include paired direct and reasoning examples from the same task families so a mode tag never identifies the correct answer.

### Keep long rows affordable during training

Compute the local stack and latch for the entire row. For supervised examples gather only rows `i` with positive target weight at `i+1` before the recurrent core. This includes the final prompt position. Keep the original positions for RoPE and the mask `same_document(i,j) and j ≤ i`. A triangle based on the compacted query index would hide the prompt. Backpropagate through all visible K/V and the front end. Ordinary next-token pretraining still runs every supervised position.

Use the same selected rows for router statistics and auxiliary losses, with one count per real assignment. Apply balancing updates once per optimizer step. Preserve per-example normalization across gradient accumulation. Tile selected queries and the vocabulary projection, initially in groups of 256, and checkpoint the front-end blocks and recurrent cycles. Use block-sparse local attention and fused exact global attention. Avoid dense 32K masks or attention matrices. The reference uses tiny dense masks or short prefill chunks for clarity.

### First run and scale-up

**Pilot first.** Initialize from the raw 1B Raptor EMA, reset optimizer and training counters, install the local mask and new global frequencies, and train 1,526 updates of 65,536 scheduled input positions each, about 100M additional positions. Run 382 updates at 2K, 381 at 4K and 763 at 8K. Record the donor hash. This tests adaptation and the data pipeline. Changed masks and frequencies require continued training even with a strict weight load.

Use 60% of scheduled positions for grounded work examples, 20% for matched direct examples and 20% for short language and code replay. Generate shipment joins, pointer paths with edited edges, ledger corrections and short Lua state traces. Construct the world and verified trace before inserting unrelated records. Vary evidence distance independently of chain depth. Include short traces for long prompts and long computations on short prompts. Keep 512 work and 128 answer tokens available at 8K, leaving at most 7,548 prompt tokens. Start with 6 cycles at 2K, use 9 at 4K and sample 6/9/12 with probabilities 0.2/0.3/0.5 at 8K.

For the pilot, start at one quarter of the [Raptor optimizer peaks](../../models/mantis50/training.py) with AdamW at 0.0001 and Muon at 0.00075. Use a 75-update warmup, hold through update 1,220, then decay linearly to one tenth of peak. Keep the core multiplier 0.7, gradient clip 1.0 and EMA decay 0.995. Start with seed 1729. Track routing load in each bank and short-context regression at each length transition. These are starting values to test.

**Proposed from-scratch experiment if the pilot passes.** Use the [LoopLong curriculum](loop50_long_context_concept.md) as a length ladder. This is a separate run. Count scheduled positions, useful input tokens and supervised tokens independently.

| Total length | Updates | Microbatch × accumulation | Work / answer caps | Max reasoning prompt |
|---:|---:|---:|---:|---:|
| 2,048 | 10,681 | 4 × 8 | 256 / 64 | 1,724 |
| 8,192 | 1,526 | 1 × 8 | 512 / 128 | 7,548 |
| 16,384 | 1,526 | 1 × 4 | 2,048 / 256 | 14,076 |
| 32,768 | 1,526 | 1 × 2 | 4,096 / 512 | 28,156 |

The schedule totals 1,000,013,824 positions. Start the 2K stage with 80% general text, math and code drawn from Hula training sources, 15% verified work and 5% direct examples. Use the pilot mix for longer stages. Preserve full examples and include coherent long records. Use the [Mantis optimizer defaults](../../models/mantis50/training.py) for scratch, with a fresh warmup and lower learning rates for donor adaptation. Sample one depth per update. Keep paired examples together within an update.

The [current loader](../../models/mantis50/data.py) enforces 2K rows. Build a separate versioned loader with document offsets, segment weights and control IDs. Before promoting each length on the [16 GB reference GPU](../guides/hardware.md), measure 20 full updates including optimizer state, recomputation and the longest supervised span at 12 cycles. Aim for ≤12 GiB reserved and ≥2 GiB free. If a stage misses, reduce query tile size or increase checkpointing and remeasure. Report the last level that fits. ROLM cannot reduce this training cost.

## Evaluation and decision

Split source documents, program templates and latent worlds before generating variants. Keep every version of a world in the same split. Build a fresh length ladder using the [long-context benchmark plan](../../plans/long_context_benchmarks.md). Keep the existing [context trial](../../plans/context_trial.md) for short regression tests. It cannot certify 32K recall.

1. **Establish useful context with exact attention.** Evaluate at 2K, 8K, 16K and 32K total budgets. Move required evidence through the beginning, middle and end with reasoning difficulty fixed. Include a local-only control, an evidence-removed control and an oracle with only the relevant facts. Compare exact direct answers with exact generated work on identical worlds. The first gate is a benefit from reading distant evidence and writing work.
2. **Separate depth from approximation.** At the same checkpoint compare exact 6/9/12 cycles, C12 with three reads, C12 with four reads, and frozen distant reuse. Compare the 128/256 protected regions to the upstream defaults. Keep the answer phase exact. Select settings on development data only.
3. **Check error accumulation.** On identical teacher-forced histories, measure KL, top-token changes, query similarity and selected chunks by cycle. Then generate freely. Score final exact match, complete base/edit/control triples, validity of every transition, first invalid step, erroneous evidence citations and truncations. Count failures in the denominator. A trace can be invalid even when the result is right.
4. **Measure the real cost.** Compare matched native GPU kernels with the same precision, batch, graph and prompt lengths. Use batch 1 and 32 where memory permits. Report time to first token, median and p95 decode time, work and answer throughput separately, total latency including prefill, peak memory and total GPU seconds per correct completion. Include both fixed-length replay and natural stopping.

**Proposed decision thresholds.** Start at 8K with 200 development worlds per family. Require exact C12 work to beat direct C12 by at least five points on complete multi-step triples and beat the local-only control on distant evidence. If it fails, improve the data or core before investing in a fused router. For promotion, use at least 1,000 unseen worlds per target length and paired 95% bootstrap intervals clustered by world. Target a lower confidence bound above −1 percentage point for final accuracy and −2 points for complete triples relative to exact C12 work, plus at least 1.2× end-to-end throughput at the intended batch size. Treat wide intervals as inconclusive. Report the largest length that passes. Fall back to exact attention for unsupported lengths and workloads.

## Reproduce the design checks

```sh
.venv/bin/python -m scripts.check_osprey50 --long
.venv/bin/python -m pytest -q tests/test_osprey50_concept.py models/mantis_raptor/tests/test_model.py
```

The CPU run counted 50,068,592 parameters and matched freshly summarized attention to PyTorch SDPA within 2 × 10⁻⁷ maximum absolute error at seed 1729. On a small teacher-forced row it checked causality, local window rollover, compacted logits and gradients for four representative tensors. It streamed a supplied 32,768-token row in chunks, including 4,096 work tokens and 512 answer tokens, and exercised exact and routed predictions at the phase boundaries. It did not generate the trace. A trainer, verifier dataset, production ring buffer, native GPU router and trained Osprey checkpoint remain to be built.

The [independent numerical test](../../tests/test_osprey50_concept.py) expands the approximate distribution back to token scores and checks a changed query, partial last chunk and anchor reuse. The 17 Osprey and Raptor tests passed on CPU. Validate mixed precision, packed-document isolation, multi-request state and actual kernel speed separately before serving.
