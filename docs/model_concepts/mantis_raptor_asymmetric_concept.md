# Mantis-Raptor-Asymmetric

**Where should Raptor spend its 64 routed experts?**

[Raptor](mantis_raptor_concept.md) assigns 32 experts to fetching information and 32 to comparing the resulting lane states. The two gears solve different problems. This experiment moves eight experts in either direction while keeping two active selections in each gear. Both proposed variants belong to one controlled experiment.

**Status** — Proposed fresh pretraining runs. The [current configuration](../../models/mantis_raptor/config.py) uses a common bank size. The new layouts require independent counts, fresh optimizer state and new checkpoints. [All successor concepts](mantis_raptor_successor_experiments.md)

| Design quantity | Raptor-A40 | Raptor-B40 |
|---|---:|---:|
| Gear A routed bank | 40 | 24 |
| Gear B routed bank | 24 | 40 |
| Shared experts in A / B | 1 / 0 | 1 / 0 |
| Stored parameters | 50,068,592 | 50,068,592 |
| BF16 weights alone | 95.50 MiB | 95.50 MiB |
| BF16 KV cache at batch 1, length 2,048 | 12 MiB | 12 MiB |
| Estimated training MFLOPs per position at nine cycles | 418.80 | 418.80 |

## Why test both directions?

After Loop Fuel Path A, [Prime](mantis_prime_concept.md) solved 293/600 paired Lua programs and Raptor solved 258. On longer rule chains the order reversed. Raptor solved 81/200 pairs and Prime solved 21. Prime has one bank of 64 and a dense comparison step. Raptor has two banks, two routing decisions and twice as many active routed experts. That comparison leaves several possible explanations for the gap.

**A40 hypothesis.** A larger bank at the first decision could help distinguish different uses of the same input. For example, a Lua table lookup and a local variable assignment can share most tokens while requiring different state updates. Look for gains on held-out table pointers, local functions and changed loop bounds.

**B40 hypothesis.** The second decision sees the result of the first. A larger pool of transformations here could help distinguish intermediate steps in a longer proof. Score pairs where one premise changes the answer. Separate four-hop and five-hop results so an improvement at four cannot hide a decline at five.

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

## Accounting and utilization

Each routed expert has `3 × 512 × 256 = 393,216` weights. Its router row adds 1,024. Each expert moved between banks therefore moves 394,240 parameters. The fixed part of Raptor contains 24,837,232 parameters, including the shared A expert and dense B branch.

| Layout | A bank and router | B bank and router | Total with fixed weights |
|---|---:|---:|---:|
| Raptor 32 / 32 | 12,615,680 | 12,615,680 | 50,068,592 |
| A40 40 / 24 | 15,769,600 | 9,461,760 | 50,068,592 |
| B40 24 / 40 | 9,461,760 | 15,769,600 | 50,068,592 |

Every cycle still computes 64 router logits and executes four routed experts. Under the [training estimator](../../models/mantis_raptor/config.py), the six, nine and twelve-cycle costs remain 336.37, 418.80 and 501.23 MFLOPs per position at length 2,048. Sorting, padding and kernel utilization can change elapsed time.

With balanced routing, each expert in a bank of size E receives `2/E` assignments per valid token per cycle. At 40 experts that is 5%, at 32 it is 6.25%, and at 24 it is 8.33%. The larger bank receives fewer examples per weight. Track inactive experts, tokens per expert, normalized entropy, peak load relative to the bank mean and changes in selected IDs by cycle. For a histogram normalized over assignments, the target share is `1/E`.

## Implementation and checks

1. **Configuration.** Keep `n_routed_experts` for A and add an explicit B count. Read a legacy 32/32 checkpoint with B defaulting to 32. Serialize both counts, require a sum of 64 for this experiment and reject incompatible resumes. Update B’s parameter and FLOP estimates alongside its [bank constructor](../../models/mantis_raptor/model.py).
2. **Dispatch.** Compare each bank against an explicit expert loop for one token and packed batches. Exercise IDs 0, 23 and 39 where legal, skewed routing, empty experts and gradients to both B inputs. Check the [fused A decoder](../../models/trapdoor24/kernels/custom/micro_moe_decode_t24/__init__.py) for assumptions about bank size. Establish a common Torch baseline before comparing optimized timings.
3. **Balancing.** Keep two independent bias vectors and update each once per optimizer step. Mask padding and avoid double-counting checkpoint recomputation. Verify both bias vectors, expert order and stream cursors after a save and resume.
4. **Parity.** The new 32/32 configuration must reproduce the old checkpoint’s logits and selected IDs on the same backend. Test cached versus full forward passes, packed-document isolation, parameter totals and memory at twelve cycles.

## Training and decision

Run 32/32, A40 and B40 from scratch on identical rows from [mantis50_v1](../../MANTIS50_TRAINING_PLAN.md). Use seed 1729 first. Initialize common tensors identically by name so differently sized banks do not shift the random draws for later layers. Match optimizer, token weights, global batches and depth schedule. Include [Prime top-4](../../queues/mantis_prime_top4_pilot_100m.yaml) as a separate control for making all four selections before comparison.

Use the [100M pilot](../../queues/mantis_raptor_pilot_100m.yaml) as a screen. At step 1,984, branch a copy of each raw checkpoint into the same [Path A curriculum](../../queues/mantis_raptor_1b_stage2_m5.yaml). Preserve the pretraining state for the [1B continuation](../../models/mantis50/continuation.py). All three original raw 1B models scored 0/200 on long rule pairs. A tie at the pilot stage is inconclusive if the controls still score near zero after Path A.

**Decision.** Compare A40 against 32/32 primarily on paired Lua and B40 against 32/32 primarily on long rule pairs. Track short rules, original validation loss, peak memory and measured throughput for both. Use paired examples, report both gains and losses, and adjust for the two primary comparisons. Advance a layout that improves its target without giving up more than two percentage points on the other paired task. Confirm at 1B through Path A with a second matched seed and untouched families. If neither advantage repeats, retain 32/32.
