# Mantis-Raptor-Asymmetric

**Where should Raptor spend its 64 routed experts?**

[Raptor](mantis_raptor_concept.md) assigns 32 experts to fetching information and 32 to comparing the resulting lane states. Asymmetric shifts 16 experts in either direction (`48/16` and `16/48`) while keeping two active selections in each gear. Each router scales and zero-centers its selection bias according to its bank size.

**Status** — Proposed fresh pretraining runs. The [current configuration](../../models/mantis_raptor/config.py) uses a common bank size. The new layouts require independent counts, fresh optimizer state and new checkpoints. [All successor concepts](mantis_raptor_successor_experiments.md)

| Design quantity | Raptor-A48 | Raptor-B48 |
|---|---:|---:|
| Gear A routed bank | 48 | 16 |
| Gear B routed bank | 16 | 48 |
| Shared experts in A / B | 1 / 0 | 1 / 0 |
| Stored parameters | 50,068,592 | 50,068,592 |
| BF16 weights alone | 95.50 MiB | 95.50 MiB |
| BF16 KV cache at batch 1, length 2,048 | 12 MiB | 12 MiB |
| Estimated training MFLOPs per position at nine cycles | 418.80 | 418.80 |

## Why test both directions?

After Loop Fuel Path A, [Prime](mantis_prime_concept.md) solved 293/600 paired Lua programs and Raptor solved 258. On longer rule chains the order reversed. Raptor solved 81/200 pairs and Prime solved 21. Prime has one bank of 64 and a dense comparison step. Raptor has two banks, two routing decisions and twice as many active routed experts. That comparison leaves several possible explanations for the gap.

Using `48/16` and `16/48` instead of a narrow `40/24` shift gives a wider capacity contrast for a 100M pilot: 16 experts with `top_k = 2` still provides 120 distinct expert pairs (12.5% active share per expert), 48 gives 75% of Prime’s Gear A bank, and both bank sizes are multiples of 16 for cleaner grouped-GEMM alignment.

**A48 hypothesis.** A larger bank at the first decision could help distinguish different uses of the same input. For example, a Lua table lookup and a local variable assignment can share most tokens while requiring different state updates. Look for gains on held-out table pointers, local functions and changed loop bounds.

**B48 hypothesis.** The second decision sees the result of the first. A larger pool of transformations here could help distinguish intermediate steps in a longer proof. Score pairs where one premise changes the answer. Separate four-hop and five-hop results so an improvement at four cannot hide a decline at five.

## Forward pass

```text
Once       8,192-token embedding → Prelude → four Sync blocks → h
           h → causal KV memory and four initial lanes
Cycle A    read memory → pooled state u
           router A on [MLPNorm(u), RMS(u − h)] → top two of E_A
           shared expert + weighted experts → mix and anchor lanes
Cycle B    compare post-A lanes → context s and signed difference d
           router B on [s, d] → top two of E_B
           dense update + weighted experts → one signed write
Exit       weighted lane pool → normalized exit → Coda → tied logits
```

Use width 512, 256-wide routed experts, the original 512-wide dense comparison and rank-32 peer attention. Keep the four-lane controller, normalized difference floor, six KV banks and zero-cycle prefix. Share each gear’s parameters across cycles. Each route is per token. Recompute both selections at every cycle.

Each [router](../../models/trapdoor24/model.py) projects 1,024 features into its own bank. Select two IDs using logits plus that bank’s load-balancing bias. Compute the two mixture weights from the selected original logits. Gear A has one additional shared expert. Gear B keeps separate gate and up inputs and shares its signed write coefficients across dense and routed terms.

## Building the two banks

Initialize 64 expert records in a fixed order. Each record owns its gate, up and down matrices and one 1,024-element router row. Derive each draw from the model seed, global expert ID and tensor name. Use Raptor’s existing initialization scales, including the residual scale for the down projection. Initialize the shared A expert and the rest of the backbone separately.

| Layout | Global IDs in A | Global IDs in B |
|---|---|---|
| 32 / 32 | 0–31 | 32–63 |
| A48 | 0–47 | 48–63 |
| B48 | 0–15 | 16–63 |

Pack the records into contiguous, independently trainable banks with local IDs starting at zero. The router row travels with its expert at initialization. The two gears feed different features to that row, so a trained A expert cannot be assumed to keep its specialization if moved into B. Save the partition with the checkpoint and keep it fixed throughout training.

## Balancing unequal banks

With two distinct selections per token, an expert in a bank of size `E` should appear on `2/E` of valid token visits under uniform routing. That is 12.50% for 16 experts, 6.25% for 32 and 4.17% for 48. Its share of **all assignments** is `1/E`. The larger bank gets fewer examples per expert, so its observed share fluctuates more relative to its target.

Keep Raptor’s [decaying step size](../../models/mantis50/training.py) and scale it separately for each bank in [`update_load_balance_biases`](../../models/mantis_raptor/model.py). Scale each bank by `sqrt(32 / E)` and **zero-center** the bias vector after clamping. Without zero-centering, a sign update (`sum(sign(1/E − n/T)) ≠ 0` whenever a few experts are overloaded and most are slightly underloaded) drifts the mean bias toward `+limit` until experts saturate at the clamp. Subtracting the mean is strictly invariant for `topk(logits + bias)` and keeps full control authority across all bank sizes.

```text
T       = sum(n)                                # skip this bank if T = 0
η_bank  = η(tokens_seen) × sqrt(32 / E)
bias[i] = clamp(bias[i] + η_bank × sign(1/E − n[i]/T), −limit, limit)
bias    = bias − mean(bias)
```

The 48-expert router takes about `0.82×` the original step and the 16-expert router takes about `1.41×` the step. This damps reactions to sparse counts while preserving the existing 32-expert step scale (apply zero-centering to 32/32 as well so balancing mechanics match across all arms). Each router uses its own counts, and both biases stay fixed at inference. The adjustment adds no learned parameters or decode operations.

## Accounting and utilization

Each routed expert has `3 × 512 × 256 = 393,216` weights. Its router row adds 1,024. Each expert moved between banks therefore moves 394,240 parameters. The fixed part of Raptor contains 24,837,232 parameters, including the shared A expert and dense B branch.

| Layout | A bank and router | B bank and router | Total with fixed weights |
|---|---:|---:|---:|
| Raptor 32 / 32 | 12,615,680 | 12,615,680 | 50,068,592 |
| A48 48 / 16 | 18,923,520 | 6,307,840 | 50,068,592 |
| B48 16 / 48 | 6,307,840 | 18,923,520 | 50,068,592 |

Every cycle still computes 64 router logits and executes four routed experts. Under the [training estimator](../../models/mantis_raptor/config.py), the six, nine and twelve-cycle costs remain 336.37, 418.80 and 501.23 MFLOPs per position at length 2,048. Sorting, padding and kernel utilization can change elapsed time.

Track inactive experts, tokens per expert, normalized entropy, **relative peak load** `E × max_i(n[i] / T)` (so uniform = `1.0` for any `E`; do not aggregate raw `max(a_load_max, b_load_max)` across unequal banks), bias mean/std/clamp fraction, and changes in selected IDs by cycle.

## Implementation and checks

1. **Configuration.** Keep `n_routed_experts` for A and add an explicit `n_compare_experts` for B (defaulting to 32 when reading legacy checkpoints). Serialize both counts, require a sum of 64 for this experiment and reject incompatible resumes. Update B’s parameter and FLOP estimates alongside its [bank constructor](../../models/mantis_raptor/model.py).
2. **Dispatch.** Compare each bank against an explicit expert loop for one token and packed batches. Exercise IDs 0, 15 and 47 where legal, skewed routing, empty experts and gradients to both B inputs. The [fused A decoder](../../models/trapdoor24/kernels/custom/micro_moe_decode_t24/micro_moe_decode_t24.cu) fast path checks `N=1, D=512, F_e=256, K=2` and indexes `idx[0], idx[1]` dynamically without hardcoding `E=32`, so it supports `E_A = 48` and `E_A = 16` directly; still verify boundary indices and add explicit bounds checks in tests. Establish a common Torch baseline before comparing optimized timings.
3. **Balancing.** Keep two independent zero-centered bias vectors and update each once per optimizer step. Mask padding and avoid double-counting checkpoint recomputation. Verify both bias vectors, expert order and stream cursors after a save and resume.
4. **Parity.** The new 32/32 configuration must reproduce the old checkpoint’s logits and selected IDs on the same backend. Test cached versus full forward passes, packed-document isolation, parameter totals and memory at twelve cycles.

## Training and decision

**Pre-pilot power check.** All three original raw 1B models scored 0/200 on long rule pairs, so before committing GPU hours to all four fresh pilots, verify on an existing 100M pilot + Path A checkpoint that 100M pretraining clears the floor on long rules and separates Prime from Raptor on Lua. If pilot power is tight, run **`Prime top-4` vs `Raptor 32/32`** first—isolating whether a second routing decision after comparison is needed at all—before launching `A48` and `B48`.

Run 32/32, A48 and B48 from scratch on identical rows from [mantis50_v1](../../MANTIS50_TRAINING_PLAN.md). Use seed 1729 first with the common 64-record initialization. Match optimizer, token weights, global batches and depth schedule. Include [Prime top-4](../../queues/mantis_prime_top4_pilot_100m.yaml) as a separate control for making all four selections before comparison.

Use the [100M pilot](../../queues/mantis_raptor_pilot_100m.yaml) as a screen. At step 1,984, branch a copy of each raw checkpoint into the same [Path A curriculum](../../queues/mantis_raptor_1b_stage2_m5.yaml). Preserve the pretraining state for the [1B continuation](../../models/mantis50/continuation.py). A tie at the pilot stage is inconclusive if the controls still score near zero after Path A.

**Decision.** Compare A48 against 32/32 primarily on paired Lua and B48 against 32/32 primarily on long rule pairs. Track short rules, original validation loss, peak memory and measured throughput for both. Use paired examples, report both gains and losses, and adjust for the two primary comparisons. Advance a layout that improves its target without giving up more than two percentage points on the other paired task. Confirm at 1B through Path A with a second matched seed and untouched families. If neither advantage repeats, retain 32/32.
