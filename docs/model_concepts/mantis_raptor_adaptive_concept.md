# Mantis-Raptor-Adaptive

**Can Raptor predict which tokens will benefit from three more cycles?**

Run six complete A/B cycles for each prediction. A small controller reads the pooled cycle-six state, lane geometry, and cycle-`5 → 6` convergence signals (lane movement, router switches, and anchor drift). It predicts a 3-class distribution over whether three more cycles will spoil, leave unchanged, or fix the answer. A single answer may use both depths.

**Status** — Proposed experiment on the frozen [Raptor](mantis_raptor_concept.md) M5 EMA checkpoint (with an offline cross-check on frozen Path A EMA). The first experiment trains only the controller. Fixed-depth inference remains available for comparison. [All successor concepts](mantis_raptor_successor_experiments.md)

| Design quantity | Raptor-Adaptive |
|---|---:|
| Frozen backbone parameters | 50,068,592 |
| Trainable controller parameters (linear / 32-wide MLP) | 1,566 / 16,803 |
| Total stored parameters (linear / 32-wide MLP) | 50,070,158 / 50,085,395 |
| BF16 weights alone | 95.50 / 95.53 MiB |
| BF16 KV cache at batch 1, length 2,048 | 12 MiB |
| Cycles for prompt prefix / prediction | 0 / 6 or 9 |
| Routed expert calls per prediction | 24 or 36 |

## What the depth sweep suggests

The [M5 depth sweep](../results/mantis_hive_raptor_1b_posttrain_benchmarks.md) produced very different returns from additional computation. Both answers must be correct for a rule pair to count.

| Cycles | Short pairs /200 | Long pairs /200 | Cached tokens/s |
|---:|---:|---:|---:|
| 6 | 194 | 34 | 165 |
| 9 | 195 | 83 | 123 |
| 12 | 194 | 79 | 101 |

Three additional cycles bought 49 net long pairs and one net short pair. Before writing runtime branching code, run a fast **offline oracle audit** on the development mix: measure exact `argmax(P₆) == argmax(P₉)` token-agreement rates, six-only wins, nine-only wins, and ties by task and token position (answer tokens vs formatting/EOS). If six and nine agree on 80–85% of tokens, realistic continuation rates are `p = 0.15–0.25` rather than `0.50`, widening theoretical savings before overhead from `1.03 ms/tok` to `~1.55–1.76 ms/tok`. Conversely, if six and nine disagree only on cases the controller cannot distinguish, stop early.

Consider the final letter in a rule question and the newline after it. Both are predictions. A fixed nine-cycle policy spends the same number of cycles on each. The controller should favor the letter if extra cycles can fix the answer, even when they would increase confidence in the newline by more. Measure the first answer token and EOS separately so easy formatting tokens cannot dominate the result.

## Decision point and execution

Keep the four 512-wide lanes, both 32-expert banks, the four independent Sync blocks, the single causal memory and the original 8,192-token vocabulary. All six initial cycles perform both gears. Use the existing [weighted lane pool](../../models/mantis_turbo/model.py) and parameter-free RMS normalization.

```text
h, M         = front_end_and_latch(tokens)
L₅, r₅       = cycles_1_to_5(h, M)
L₆, r₆       = cycle_6(L₅, h, M)
p₅, p₆, α    = pool(L₅), pool_and_weights(L₆)
s            = static_lane_features(L₆, α, p₆)              # 4 scalars
d            = convergence_features(L₅, L₆, p₅, p₆, h, r₅, r₆) # 5 scalars
p₋₁, p₀, p₊₁ = softmax(controller(concat(RMS(p₆), s, d)))
benefit      = p₊₁ − λ p₋₁                                  # λ ≥ 1 on dev

if benefit > threshold:
    L₉       = cycles_7_to_9(L₆, h, M)
    p        = pool(L₉)
else:
    p        = p₆

exit         = RMS(p) + 0.1 RMS(h)
logits       = tied_head(final_norm(Coda(exit)))
```

**Nine zero-exit-cost features.** The weighted pool already computes lane scales and four softmax weights `α`. Let `rᵢ² = mean(L₆[i]²) + ε`, `r̄ = mean(rᵢ)` and `p₆ = Σᵢ αᵢ L₆[i]`. Use FP32 reductions before casting the pool back to the model dtype.

| Feature | Computation | Information available before the exit |
|---|---|---|
| Scale | `log(r̄)` | Overall magnitude lost when normalizing the pool |
| Spread | `(max(rᵢ) − min(rᵢ)) / r̄` | How unevenly the lanes carry signal |
| Concentration | `Σᵢ αᵢ²` | Whether one lane dominates the readout |
| Disagreement | `1 − (mean(p₆²) + ε) / Σᵢ αᵢ rᵢ²` | Fraction of weighted lane energy lost in pooling |
| Lane movement | `‖L₆ − L₅‖_F / (‖L₆‖_F + ε)` | Whether the recurrent state is still changing on cycle six |
| Pool convergence | `cos(p₆, p₅)` | Directional stability of the pooled readout from cycle 5 to 6 |
| Anchor drift | `cos(p₆, h)` | Divergence from the Sync state used at the exit boundary |
| Gear A switch | `1[sorted(idx_A6) ≠ sorted(idx_A5)]` | Whether memory-fetch routing settled |
| Gear B switch | `1[sorted(idx_B6) ≠ sorted(idx_B5)]` | Whether comparison routing settled (critical for Lua) |

Two sets of lanes can produce the same static pooled state even when one contains opposing updates or is still actively switching experts. The five dynamical features (`5 → 6`) are already resident in memory and cost negligible arithmetic, yet directly expose convergence without running Coda or the vocabulary projection.

**Controller capacity.** Compare two heads on the exact same cached 521-dimensional features:
- **Linear 3-class head** (`521 → 3`, **1,566 parameters**): single hyperplane per outcome class.
- **Tiny 2-layer MLP** (`521 → 32 → 3` with SiLU, **16,803 parameters**, 0.03% of the backbone): captures multi-modal uncertainty across distinct tasks (e.g., Lua state vs 4-hop rules) at virtually identical launch-bound latency (<10 µs).

Also keep a 1-output linear regression head (`522` parameters) as an ablation baseline.

**Continuing a prediction.** Keep the raw lanes alive. A continuing row resumes at cycle seven. In a mixed batch, gather only continuing rows and their cache indices, run the remaining cycles and scatter the resulting pools back into the original order. Leave the KV banks in place. Apply the exit, Coda and vocabulary projection once to the assembled batch. Batch one needs only the stop or continue decision.

**Cache contract.** Raptor’s six KV banks are filled before the loop. The four lanes stay local to the current token. Prefill all prompt positions except the last at zero cycles, then append each new position exactly once. Reuse the same position, rotary offsets, Sync state and memory if continuing. For a fixed input sequence, changing an earlier exit must leave later KV contents unchanged. In free generation a different emitted token can of course change the next input.

## Learning the value of continuing

Use the final step-413 M5 EMA from the [Raptor post-training run](../../queues/mantis_raptor_1b_stage2_m5.yaml). Freeze the model, both balancing biases and all load counters. Also fit and inspect the controller offline on the frozen **Path A EMA** checkpoint (`258/600` Lua vs M5’s `212/600`) to verify that Lua difficulty signals are not distorted by M5 forgetting. Use training-only rule chains, Lua programs, arithmetic, prose and code. Keep both sides of a changed-input pair and all variants of its source in the same partition. Reserve separate development families for calibration. Exclude benchmark items and test histories.

**Stage 1: warm-start from token log-probability gains.** On reference prefixes, compute both exits offline from the same six-cycle state. For the observed next token `y`, form `gain = log P₉(y | prefix) − log P₆(y | prefix)` and pre-train the representation using 3-bin labels (`gain < −τ`, `|gain| ≤ τ`, `gain > τ`, e.g. `τ = 0.25`) or Huber regression on `clip(gain / 2, −1, 1)` for the scalar ablation.

**Stage 2: refine with 3-class cross-entropy on answer correctness.** Collect prefixes from the frozen six-cycle model’s own generations on training problems with a known answer, including prefixes containing mistakes. At a selected position, choose the next token greedily once at six cycles and once at nine.
- For single-token answers (rules), finish both branches with six cycles (`tail₆`) and label `y_cls = correct(step₉ + tail₆) − correct(step₆ + tail₆) ∈ {−1, 0, +1}`.
- For **multi-token answers** (Lua), finishing with `tail₆` alone under-credits an early position whenever a *later* token also needs nine cycles (`0 − 0 = 0`). Compute the **nine-cycle tail counterfactual** as well: `y_cls9 = correct(step₉ + tail₉) − correct(step₆ + tail₉)`, and assign `+1` when either tail shows a correction without spoiling the other (keeping `-1` if either spoils a correct answer).

Train the 3-class head `(p₋₁, p₀, p₊₁)` with class-weighted cross-entropy (preventing the 85–95% `0`-tie majority from squashing rare `+1` and `−1` signals). Score each token by expected risk-adjusted value `benefit = p₊₁ − λ p₋₁`, where `λ ≥ 1` penalizes spoiled answers. Compute log probabilities in FP32 and detach feature and target tensors. Log results by task, answer position and outcome class. Never give the predictor the correct token, task ID, hop count or nine-cycle features at inference.

Sweep a **single global threshold** (and `λ` for the 3-class head) on the development partition. Choose the lowest measured end-to-end latency satisfying the quality limits below and freeze both scalars before confirmation. Run the [paired Lua grader](../../scripts/eval_mantis_lua_pairs.py) and [rule grader](../../models/mantis_turbo/eval.py) on freely generated answers for the actual decision.

## Cost and controls

If fraction p of predictions continue, average depth is `6 + 3p` and the average number of routed expert calls is `24 + 12p`. Using the measured cached rates (`6.06 ms` at 6 cycles vs `8.13 ms` at 9):

```text
milliseconds/token ≈ (1 − p) × 1000/165 + p × 1000/123
                   + controller and host-sync overhead
```

At `p = 0.50` this gives `7.10 ms` before overhead (`0.22 ms` budget to clear 10%); at `p = 0.20` it gives `6.47 ms` before overhead (`0.84 ms` budget).

**Batch-1 host-sync hazard.** Evaluating `if benefit.item() > threshold:` in eager PyTorch after cycle six forces a full CPU–GPU stream synchronization on every generated token, which on an RTX 5070 Ti can consume `0.15–0.35 ms`—erasing savings at moderate `p`. Split the forced-continue control into **with** and **without** host sync (`.item()`) to isolate sync cost from controller compute. If host sync dominates batch-1 overhead, evaluate CUDA conditional graph nodes (device-side branching without host sync) or a first-token/per-sequence gating fallback.

| Control | Purpose |
|---|---|
| Unmodified six and nine | Establish both quality and latency endpoints |
| Offline argmax agreement & win/loss oracle | Measure theoretical `p` and latency ceiling before runtime work |
| Controller forced to stop or continue (with & without `.item()` sync) | Check numerical equivalence and separate head compute from host-sync overhead |
| Linear vs 32-wide MLP and static-only vs `+5→6` convergence features | Isolate which inputs and capacity drive selection quality |
| Seeded random continuation with the same expected cycle budget | Test whether choosing the token matters |
| Offline choice of the better log probability | Estimate teacher-forced headroom only |

Start with batch one on the RTX 5070 Ti. Compare identical prefixes and fixed-length continuations after warmup. Record first-token latency, median and p95 decode time, realized depth and continuation rate. Then time complete free generations on a fixed workload, including prompts, EOS, malformed outputs and retries. Report answer lengths and coverage. For larger batches separately profile compacting active rows versus computing nine cycles for the whole batch.

## Verification and decision

1. Force each exit. Compare logits, emitted tokens and cache lengths against the corresponding fixed-depth path. Test alternating exits, chunked prefill, packed documents and the final legal position.
2. Instrument the loop. A continuing prediction executes nine A/B cycles, one cache append and one output head. Confirm that the backbone digest and routing biases remain unchanged after fitting.
3. Evaluate both exits and the controller on identical held-out families. Report paired gains and losses by hop count and Lua family, plus how often the controller stopped on a six-wrong, nine-right example.

**Decision.** Target at least 10% lower end-to-end generation latency than unmodified nine on a fixed request mix. Require each of short rules, long rules and paired Lua to stay within two percentage points of nine or improve. Against the historical M5 scores that means at least 191/200, 79/200 and 200/600 respectively. Recompute the margins against the matched run on fresh data. Repeat calibration with a second seed. If random continuation matches the learned policy at the same cost, keep fixed exits available and reconsider the controller.
