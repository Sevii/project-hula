# Mantis-Prime

**Can a stronger representation of the prompt make the same nine reasoning cycles more useful?**

Prime is the single-memory baseline for the [Mantis-50M program](../../MANTIS50_TRAINING_PLAN.md). It gives each of four Sync layers its own weights, widens the dense feed-forward networks and lets Gear A choose from 64 experts. Every cycle still runs two routed experts and one shared expert. [Raptor](mantis_raptor_concept.md) tests where to spend the expert budget. [Hive](mantis_hive_concept.md) tests what information the loop can read.

**Status** — The [model and trainer](../../models/mantis_prime/README.md) are implemented. [GPU checks](../audits/mantis_prime_preflight_v1.json) covered the default top-2 model and the top-4 control for Raptor. Accuracy and transfer still require trained checkpoints.

| Design quantity | Prime |
| --- | ---: |
| Stored parameters | 50,068,592 |
| BF16 weights alone | 95.50 MiB |
| BF16 KV cache at batch 1, length 2,048 | 12 MiB |
| Cycles for prompt prefix / default prediction | 0 / 9 |
| Estimated training MFLOPs per position at 9 cycles | 376.33 |

## Why spend capacity before the loop?

In the [Turbo depth sweep](../results/mantis_turbo_technical_report.md), familiar Lua execution reached 69% at both nine and twelve cycles. After Stage 2, Turbo scored 71.25% on familiar programs and 17.1% on unfamiliar ones. These results leave two plausible explanations. The loop may start with a weak representation, or it may lack the operations needed to use a good one.

Prime tests the first explanation. Consider two Lua fragments that differ in a single operator.

```lua
local n = 0
for i = 1, 4 do
  if i < 3 then n = n + i end
end
return n
```

The answer is 3. Changing `<` to `<=` makes it 6. Hold the suffix fixed and vary names, layout and distractors. Test whether the model can answer **both** versions correctly when the changed token is far from the return. A lower code loss alone would leave that question open.

## One position through Prime

```text
Once          Embedding → Prelude → Sync 1 → Sync 2 → Sync 3 → Sync 4 → h
              h → causal key/value projections → fixed memory
              h + four learned offsets → four lanes

Repeat C      A   Read memory → select 2 of 64 experts → update lanes
              B   Compare lanes → write a signed difference update

Exit          Pool lanes → normalize and add Sync contribution
              Coda → final norm → tied logits
```

### Build the representation once

Use the existing 8,192-token tokenizer, width 512, context 2,048, eight query heads and four KV heads of width 64. Rotate 32 dimensions per head. Retain query/key RMS normalization, causal attention and document boundaries in packed rows.

Use five distinct [dense blocks](../../models/trapdoor24/model.py), each with a 1,536-wide SwiGLU. Let `e` be the Prelude output. Run `h₁ = Sync₁(e)`. For layers two through four, use the **same** width-64 anchor gate before each independent block.

```text
γᵢ = sigmoid(shared_gate(hᵢ₋₁, e))
hᵢ = Syncᵢ((1 − γᵢ) ⊙ hᵢ₋₁ + γᵢ ⊙ e)
h  = h₄
```

Initialize the gate near 0.10. Project `h` once through the memory latch. Each layer has its own attention cache. Turbo already cached four Sync passes separately, so untying their weights adds no KV banks.

### Run the two gears

Initialize `Lᵢ = h + pᵢ` for the four learned lane offsets. A lane is a 512-component state private to one position. Gear A can read earlier positions through the latch. Gear B acts within one position.

1. **Gear A.** Reuse [`BurrowMoECore.step_mhc`](../../models/trapdoor24/model.py). The controller produces lane read and write coefficients and a 4 × 4 mixing matrix via 12 Sinkhorn iterations. Query the fixed memory once. From the resulting pooled state `u`, concatenate `MLPNorm(u)` with `RMS(u − h)` for a 1,024-input router.
2. **Routing.** Select the two largest scores after adding the load-balancing bias. Weight those two expert outputs by a softmax over their original logits. Add the shared expert contribution. All 65 expert FFNs have width 256. Mix, anchor and update the lanes. Repeat selection each cycle.
3. **Gear B.** Reuse [`CompareLanes`](../../models/mantis_turbo/model.py). Rank-32 attention compares each normalized lane with its three peers. A bias-free SwiGLU takes the normalized signed difference as its gate input and pooled context as its up input. Four signed coefficients distribute the resulting vector across the lanes. Keep the 0.01 difference floor and FP32 reductions.

Use Turbo's weighted readout. Score normalized lanes, then pool the original lane vectors with the softmax weights. With parameter-free RMS normalization and `ε = 10⁻⁶`, the exit is

```text
x      = RMS(pool(L)) + 0.1 RMS(h)
y      = x + SwiGLU₁₇₉₂(CodaNorm(x))
logits = Embedding · FinalNorm(y)
```

For generation, prefill all prompt positions except the last with zero cycles and skip the Coda. The last prompt position runs the requested depth to predict the first answer token. Each new position gets fresh lanes. Reset KV state between independent documents.

## Parameter and compute accounting

| Component | Stored parameters |
| --- | ---: |
| Tied token embedding and output projection | 4,194,304 |
| Prelude | 3,146,880 |
| Four independent Sync blocks | 12,587,520 |
| Shared Sync anchor | 98,816 |
| One causal memory latch | 262,720 |
| Gear A attention, controller, lane offsets, norms and shared expert | 972,132 |
| 64 routed SwiGLU experts | 25,165,824 |
| Router, 1,024 × 64 | 65,536 |
| Dense Gear B including comparison controller | 819,272 |
| Lane readout and Coda | 2,755,076 |
| Final norm | 512 |
| **Total** | **50,068,592** |

The [Turbo estimator](../../models/mantis_turbo/config.py) counts four Sync executions even with shared parameters. For storage, add three copies of the widened Sync block to its tied count. For arithmetic, count the four executions once each. At context 2,048 the estimate is `171.507864 + 22.758120 × C` training MFLOPs per scheduled position.

| Cycles | Turbo | Prime | Increase |
| ---: | ---: | ---: | ---: |
| 6 | 278.57 | 308.06 | 10.6% |
| 9 | 346.25 | 376.33 | 8.7% |
| 12 | 413.93 | 444.61 | 7.4% |

The [pilot schedule](../audits/mantis50_pilot_v1.json) averages 342.19 MFLOPs per position, or about 34.22 PFLOPs. These estimates omit dispatch, memory traffic and activation recomputation. Each expert sees fewer routed examples on average than in Turbo if selections remain balanced. Log assignment counts and update norms by depth.

## Verification criteria

- Replace the single Sync module with four independently initialized modules. Test that every block has distinct storage and gradients. Copying one block into all four should reproduce the tied control's logits before training.
- Start with Turbo's residual initialization and optimizer groups. Use Muon for hidden projections and expert matrices, AdamW for routers, control parameters, norms and the tied embedding. Explicitly include all four Sync layers in the core learning-rate group. Verify that each parameter appears exactly once.
- Check full-sequence versus cached logits at 0, 6, 9 and 12 cycles. Perturb future tokens and the preceding packed document. Verify a 12 MiB cache and deterministic save/resume through the depth change.
- Compare the Torch reference with the [existing decode kernel](../../models/trapdoor24/kernels/custom/micro_moe_decode_t24/micro_moe_decode_t24.cu) using selected expert IDs 32 and 63. Measure training at 12 cycles and microbatches of four and two on the RTX 5070 Ti. Record peak reserved memory and first-token latency.

## The experiment that decides the design

Train the [shared recipe](../../models/mantis50/data.py) from scratch with seed 1729. Run six cycles through 65M positions, twelve through 80M, then shuffle exits 6/9/12 at 30/40/30% during cooldown. Use nine cycles for the primary comparison. Run the same short [Loop Fuel v1 Path A](../results/loop_fuel_release_v1_exp6a_results.md) curriculum across designs. Hold word math at compact traces. Compare exact outputs before and after post-training.

| Comparison | What it isolates |
| --- | --- |
| Turbo retrained on the identical stream | Net effect of the larger architecture |
| Prime with one tied Sync block, 40,627,952 parameters | Independent Sync weights at the same executed depth |
| Prime with 32 routed experts, 37,452,912 parameters | Extra expert capacity at fixed top-2 routing |
| Prime with both changes reverted, 28,012,272 parameters | Wider Prelude, Sync and Coda relative to Turbo |

Run all three pilots first. Use the smaller controls to explain an observed gain. Compare paired Lua execution, held-out rule wording, code and prose loss, then measure the [Math/Lua pilot](../results/math_lua_model_comparison.md) after identical alignment. Report valid syntax separately from unit-test passes. Repeat close outcomes with a second seed.

**Decision.** Favor Prime for a fresh 2B run if better held-out execution and rule following survive matched training time without a material prose regression. If the tied control performs equally well, reconsider the extra Sync storage. If familiar loss improves alone, test Raptor's local computation and Hive's cross-position memory before attributing the gap to model size.
