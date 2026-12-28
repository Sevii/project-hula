# Mantis-Raptor-Adaptive

**Can Raptor predict which tokens will benefit from three more cycles?**

Run six complete A/B cycles for each prediction. A small linear head examines the pooled lane state. It can send that state to the existing output layers immediately or spend three more cycles refining it. A single answer may use both depths.

**Status** — Proposed experiment on the frozen [Raptor](mantis_raptor_concept.md) M5 EMA checkpoint. The first experiment trains only the controller. Fixed-depth inference remains available for comparison. [All successor concepts](mantis_raptor_successor_experiments.md)

| Design quantity | Raptor-Adaptive |
|---|---:|
| Frozen backbone parameters | 50,068,592 |
| Trainable controller parameters | 513 |
| Total stored parameters | 50,069,105 |
| BF16 weights alone | 95.50 MiB |
| BF16 KV cache at batch 1, length 2,048 | 12 MiB |
| Cycles for prompt prefix / prediction | 0 / 6 or 9 |
| Routed expert calls per prediction | 24 or 36 |

## What the depth sweep suggests

The [M5 depth sweep](../mantis_hive_raptor_1b_posttrain_benchmarks.md) produced very different returns from additional computation. Both answers must be correct for a rule pair to count.

| Cycles | Short pairs /200 | Long pairs /200 | Cached tokens/s |
|---:|---:|---:|---:|
| 6 | 194 | 34 | 165 |
| 9 | 195 | 83 | 123 |
| 12 | 194 | 79 | 101 |

Three additional cycles bought 49 net long pairs and one net short pair. The totals do not identify which individual answers changed in either direction. The first measurement should count six-only wins, nine-only wins and ties on the same training examples. If six and nine disagree only on cases the controller cannot distinguish, the apparent opportunity may disappear.

Consider the final letter in a rule question and the newline after it. Both are predictions. A fixed nine-cycle policy spends the same number of cycles on each. The controller should pay for extra computation only when it expects the next-token distribution to improve enough to justify the cost. Measure the first answer token and EOS separately so easy formatting tokens cannot dominate the result.

## Decision point and execution

Keep the four 512-wide lanes, both 32-expert banks, the four independent Sync blocks, the single causal memory and the original 8,192-token vocabulary. All six initial cycles perform both gears. Use the existing [weighted lane pool](../../models/mantis_turbo/model.py) and parameter-free RMS normalization.

```text
h, M        = front_end_and_latch(tokens)
L₆          = cycles_1_to_6(h, M)
p₆          = pool(L₆)
benefit     = dot(w, RMS(p₆)) + b

if benefit > threshold:
    L₉      = cycles_7_to_9(L₆, h, M)
    p       = pool(L₉)
else:
    p       = p₆

exit        = RMS(p) + 0.1 RMS(h)
logits      = tied_head(final_norm(Coda(exit)))
```

The head uses 512 weights and one bias. The threshold is a calibrated setting. Keep the raw lanes alive for continuation. Pooling is a read, and the normalized exit is used only after choosing the depth. Run the Coda and vocabulary projection once per emitted token. An always-nine path that evaluates six cycles and then starts another nine-cycle forward pass would invalidate the speed comparison.

**Cache contract.** Raptor’s six KV banks are filled before the loop. The four lanes stay local to the current token. Prefill all prompt positions except the last at zero cycles, then append each new position exactly once. Reuse the same position, rotary offsets, Sync state and memory if continuing. For a fixed input sequence, changing an earlier exit must leave later KV contents unchanged. In free generation a different emitted token can of course change the next input.

## Learning the value of continuing

Use the final step-413 M5 EMA from the [Raptor post-training run](../../queues/mantis_raptor_1b_stage2_m5.yaml). Freeze the model, both balancing biases and all load counters. Use training-only rule chains, Lua programs, arithmetic, prose and code. Keep both sides of a changed-input pair and all variants of its source in the same partition. Reserve separate development families for calibration. Exclude benchmark items and test histories.

For each selected position t, feed the same observed prefix to both exits under teacher forcing. Compute both output heads offline to obtain the target for the actual next token y.

```text
target(t) = log P₉(y | prefix) − log P₆(y | prefix)
loss      = mean Huber(benefit(t) − target(t))
```

Positive targets favor continuing. Preserve negative examples where extra cycles make the answer worse. Compute log probabilities in FP32 and detach the feature and target tensors. Fit the linear head on the features available at six cycles. Log results by task, answer position and target sign. Never give the predictor the correct token, task ID, hop count or nine-cycle features at inference.

Sweep a **single global threshold** on the development partition. Choose the lowest measured end-to-end latency satisfying the quality limits below and freeze it before confirmation. Teacher-forced improvement is a proxy. Run the [paired Lua grader](../../scripts/eval_mantis_lua_pairs.py) and [rule grader](../../models/mantis_turbo/eval.py) on freely generated answers for the actual decision.

## Cost and controls

If fraction p of predictions continue, average depth is `6 + 3p` and the average number of routed expert calls is `24 + 12p`. At p = 0.5 the model runs 7.5 cycles on average. Using the measured cached rates, a simple serial estimate is

```text
milliseconds/token ≈ (1 − p) × 1000/165 + p × 1000/123
                   + controller and scheduling overhead
```

At p = 0.5 this gives about 7.10 ms before overhead, versus 8.13 ms at nine. That leaves only about 0.22 ms per token for overhead to meet a 10% decode-latency target. Measure the actual cost of synchronization and branching. A lower average depth can still produce slower generation.

| Control | Purpose |
|---|---|
| Unmodified six and nine | Establish both quality and latency endpoints |
| Controller forced to stop or continue | Check numerical equivalence and measure controller overhead |
| Seeded random continuation with the same expected cycle budget | Test whether choosing the token matters |
| Offline choice of the better log probability | Estimate teacher-forced headroom only |

Start with batch one on the RTX 5070 Ti. Compare identical prefixes and fixed-length continuations after warmup. Record first-token latency, median and p95 decode time, realized depth and continuation rate. Then time complete free generations on a fixed workload, including prompts, EOS, malformed outputs and retries. Report answer lengths and coverage. For larger batches separately profile compacting active rows versus computing nine cycles for the whole batch.

## Verification and decision

1. Force each exit. Compare logits, emitted tokens and cache lengths against the corresponding fixed-depth path. Test alternating exits, chunked prefill, packed documents and the final legal position.
2. Instrument the loop. A continuing prediction executes nine A/B cycles, one cache append and one output head. Confirm that the backbone digest and routing biases remain unchanged after fitting.
3. Evaluate both exits and the controller on identical held-out families. Report paired gains and losses by hop count and Lua family, plus how often the controller stopped on a six-wrong, nine-right example.

**Decision.** Target at least 10% lower end-to-end generation latency than unmodified nine on a fixed request mix. Require each of short rules, long rules and paired Lua to stay within two percentage points of nine or improve. Against the historical M5 scores that means at least 191/200, 79/200 and 200/600 respectively. Recompute the margins against the matched run on fresh data. Repeat calibration with a second seed. If random continuation matches the learned policy at the same cost, keep fixed exits available and reconsider the controller.
