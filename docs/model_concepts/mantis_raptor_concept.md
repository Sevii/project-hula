# Mantis-Raptor

**Does choosing experts after comparing the lanes help a model correct an intermediate result?**

Raptor splits [Prime's](mantis_prime_concept.md) 64 experts into two banks of 32. Gear A selects two experts after reading the prompt. Gear B selects two more after seeing the updated lanes. A second decision can depend on what the first one just produced.

**Status** — [Raptor](../../models/mantis_raptor/README.md) passed its [GPU readiness checks](../audits/mantis_raptor_preflight_v1.json) and completed the 1B run, Loop Fuel Path A and M5. The [checkpoint comparison](../results/mantis50_1b_design_comparison.md) covers both routing interventions and the results against Prime and Hive. The [successor experiments](mantis_raptor_successor_experiments.md) describe four proposed follow-ups.

| Design quantity | Raptor |
| --- | ---: |
| Stored parameters | 50,068,592 |
| BF16 weights alone | 95.50 MiB |
| BF16 KV cache at batch 1, length 2,048 | 12 MiB |
| Cycles for prompt prefix / default prediction | 0 / 9 |
| Routed expert calls per position at 9 cycles | 36 |
| Estimated training MFLOPs per position at 9 cycles | 418.80 |

## Why give the second gear experts?

On the [Turbo maze rollout v1 checkpoint](../results/mantis_turbo_maze_results.md), reversing Gear B's signed difference reduced complete solves from 34 to 27 out of 36. Replacing learned peer attention with uniform weights reduced solves to 24. Yet on long-delay pairs, skipping Gear B improved the score from 104 to 113 out of 150. The effect depends on the task. Raptor gives the model a choice of transformations at this point.

A useful diagnostic is a pair of additions, `38 + 21` and `38 + 22`. The first produces 59. The second produces 60 and requires a carry. Change the operands, wording and digit length across held-out groups. Look for an increase in the fraction of pairs solved together. Routing differences alone cannot establish that an expert learned to carry.

## Architecture

```text
Once          Embedding → Prelude → four independent Sync layers → h
              h → fixed memory and four initial lanes

Repeat C      A   Read memory → 2 of 32 experts + shared expert → lanes
              B   Compare lanes → context u and signed difference d
                  ├─ dense SwiGLU(d, u) ──────────┐
                  └─ route 2 of 32 on [u, d] ─────┤
                                                  ▼
                                  sum updates → signed write to lanes

Exit          Pool lanes → normalized exit → Coda → final norm → tied logits
```

Use width 512, context 2,048, vocabulary 8,192, eight query heads and four KV heads of width 64, with half the dimensions rotated. Prelude and each Sync block use width-1,536 FFNs. Share one anchor gate before Sync layers two through four. Keep packed documents isolated. Both gears share their own weights across cycles.

Gear A retains [Turbo's fetch and lane mixing](../../models/trapdoor24/model.py). Its router sees the normalized pooled state after the fetch and the normalized change from `h`. It runs one shared width-256 expert plus two routed width-256 experts. The shared expert belongs to A only.

### Gear B selects one pair per token

Call the [existing comparison preparation](../../models/mantis_turbo/kernels/reference.py) on the **post-A** lanes. Let `U` contain their RMS-normalized rows. Rank-32 query/key attention gives a 4 × 4 peer matrix `P` with a masked diagonal. The controller supplies normalized read weights `a` and signed write coefficients `w`.

```text
u      = RMS(aᵀ U)
δ      = (a − Pᵀ a)ᵀ U
d      = δ / sqrt(mean(δ²) + 0.01 mean(U²) + 1e−6)
scores = Router_B(concat(u, d))
ids    = top2(scores + balance_bias_B)
π      = softmax(scores[ids])
```

The router has shape `[32, 1024]` and no learned bias. Apply the balancing bias only when selecting IDs. Compute normalization, comparison reductions and the selected-logit softmax in FP32. Use the same selected pair for all four lanes at a position.

### Keep the dense comparison and add the routed update

The proposed first implementation uses the same two inputs for the dense branch and each selected expert. The gate sees `d`. The up projection sees `u`.

```text
Fⱼ(d, u) = Downⱼ(SiLU(Gateⱼ(d)) ⊙ Upⱼ(u))
dense    = F_dense(d, u)                         hidden width 512
routed   = π₁ F_id₁(d, u) + π₂ F_id₂(d, u)      hidden width 256 each
update   = dense + routed
L_next[i] = L_after_A[i] + w[i] · update          i = 1 … 4
```

Start with unit gain on the routed branch. No additional trainable scale or lane-specific output matrix is included in the count. If the lanes are identical, the bias-free gate receives zero and the entire B update vanishes. Test this invariant in FP32. The two branches contribute to one write direction, and each lane can change its sign and magnitude.

At the exit, apply `RMS(pool(L)) + 0.1 RMS(h)`, a token-wise width-1,792 Coda, final RMSNorm and the tied vocabulary head. Neither expert bank writes a cache. Prefill all but the last prompt token at zero cycles. Use the requested depth for the last prompt token and each generated position.

## What fits in 50M

| Component | Stored parameters |
| --- | ---: |
| Embedding, front end, latch, Gear A excluding routed bank and router, Coda and final norm | 24,017,960 |
| A experts, 32 × 3 × 512 × 256 | 12,582,912 |
| A router | 32,768 |
| Existing dense Gear B and controller | 819,272 |
| B experts, 32 × 3 × 512 × 256 | 12,582,912 |
| B router | 32,768 |
| **Total** | **50,068,592** |

Two 32-way routers have the same total matrix size as Prime's single 64-way router. Raptor adds two active width-256 experts per cycle. The [Hula estimator](../../models/mantis_turbo/config.py) charges `6 × 2 × 3 × 512 × 256 = 4,718,592` additional training FLOPs per position per cycle.

| Cycles | Prime MFLOPs | Raptor MFLOPs | Raptor routed calls |
| ---: | ---: | ---: | ---: |
| 6 | 308.06 | 336.37 | 24 |
| 9 | 376.33 | 418.80 | 36 |
| 12 | 444.61 | 501.23 | 48 |

The [100M pilot](../audits/mantis50_pilot_v1.json) averages 377.58 MFLOPs per position at length 2,048, about 37.76 PFLOPs total. The estimate excludes the second dispatch, sorting, casts and recomputation. At nine cycles the arithmetic premium over Prime is about 11.3%. Measure wall time independently.

## Implementation and failure checks

- **Two routers.** Keep independent load counts, balancing biases and first-cycle ID snapshots. Update each bias once per optimizer step. Count real assignments once across gradient accumulation. Exclude padding and checkpoint recomputation. Save both bias vectors and restore them before the next selection.
- **Two expert inputs.** [Turbo's Gear A dispatch](../../models/trapdoor24/model.py) uses one input for both gate and up. For B, sort assignments once, gather both `d` and `u` in that order and project them separately. Check against a simple loop over the selected experts, including empty experts, repeated selections across tokens and a batch of one.
- **Kernel boundary.** Reuse comparison preparation and signed writeback separately. Turbo's fused single-token B kernel already finishes the dense write. Bypass it until a fused version can incorporate the routed term. Verify the full output and gradients before timing.
- **Optimization.** Keep the dense branch initialization. Use Turbo's residual scale for expert down projections, Muon for stacked expert matrices and AdamW for routers. Check that disabling only the routed B branch reproduces a dense-B control with the same 32-expert A weights. Log the RMS and cosine of dense and routed updates, inactive experts and route changes by cycle.
- **Cache and precision.** Verify cached decoding against a full forward pass at 6, 9 and 12 cycles, document isolation and deterministic recovery. Profile peak reserved memory at 12 cycles with microbatches four and two. Time the two routing stages separately.

## How to separate better routing from more computation

Use [`mantis50_v1`](../../models/mantis50/data.py), seed 1729 and identical packed rows. Train at six cycles through 65M positions, twelve through 80M, then mix 6/9/12 at 30/40/30% for cooldown. Use the same short [Path A curriculum](../results/loop_fuel_release_v1_exp6a_results.md) across designs. Keep the same arithmetic and Lua examples for every model.

| Test | Interpretation |
| --- | --- |
| Prime, top-2 of 64 in A | Cost and quality of the simpler baseline |
| Prime, top-4 of 64 in A, trained from scratch | Same stored parameters and active expert arithmetic as Raptor. All four selections happen before the comparison. |
| Raptor, top-2 in A and top-2 in B | Tests whether splitting the banks and routing after comparison improves transfer |
| Freeze B's first-cycle IDs, recompute their weights | Tests whether changing B's selection across depth helps |
| Disable only B's routed addition | Tests reliance on the added branch while preserving the dense comparison |
| Flip the signed difference with B's IDs and weights held at their unmodified values | Separates how experts use the difference from how it changes selection. Capture a baseline trace first. |

The top-4 control needs a working generic decode path. Compare quality at matched arithmetic and measure latency on comparable backends. Disabling a branch after training measures dependence. Use the separately trained controls to estimate the value of the design.

**Decision.** Prioritize paired carry problems, unfamiliar Lua execution and deeper programs. Break out syntax, runtime and assertion failures. Check long-delay maze pairs for regressions after identical rollout training. If Raptor beats top-2 Prime but ties top-4 Prime, the extra active expert work may explain the improvement. A repeatable gain over both controls at comparable time would support the separate B bank. Repeat close results with another seed before the [2B run](../../MANTIS50_TRAINING_PLAN.md).
