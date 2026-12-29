# Mantis-Turbo

**Can six prompt reads and six local comparisons match twelve full Trapdoor steps?**

Mantis-Turbo is a 25,652,976-parameter successor to [Trapdoor-24M](trapdoor24_concept.md). In each cycle, Gear A fetches evidence and selects experts. Gear B compares the token’s four private registers and writes a signed update to whichever registers need it. The next fetch can use that update. The same A/B pair repeats across depth.

The [CPU reference](../../scripts/check_mantis_turbo.py) runs both gears, the normalized exit and cached decoding. **Training quality, peak GPU memory and speed remain unmeasured.** Six cycles cost an estimated 278.57 training MFLOPs/token at context 2,048.

| Comparison | What would count as progress? |
|---|---|
| Trapdoor at 8 steps, 279.41 MFLOPs/token | Better reasoning at nearly identical compute |
| Trapdoor at 12 steps, 347.52 MFLOPs/token | Comparable quality with half the prompt reads and 19.84% less estimated training arithmetic |

## What the evidence supports

The [original Mantis proposal](trapdoor24_successors.md) combines two expert banks, six lanes, a decorrelation loss and learned halting. Turbo isolates the alternating cycle with one expert bank, four lanes and three explicitly trained exit depths. Each optimizer update trains one exit.

| Evidence | Design decision |
|---|---|
| In Trapdoor’s 1B run, freezing the first expert IDs at 12 steps raised final validation loss by 0.1756 nats/token. Mixing weights could still change. | Route again after each fetch. [Kestrel-25M](kestrel25_concept.md) separately tests selection once per token with training from scratch. |
| The 12-step advantage over four steps grew from 0.0050 nats/token at 781M tokens to 0.0802 at 1B. Both exits improved. Depth sampling, learning rate and data mix changed together. | Compare ordered growth with shuffled depths. Use the same mixed cooldown in both arms. Track absolute loss at every exit. |
| In the [220k bridge](../results/loop_fuel_bridge_m05_results.md), the entire net gain of 11 proof pairs from 8 to 12 steps came from four-hop examples. Five-hop accuracy never exceeded 15/96 through 32 steps. | Count solved and newly broken pairs by hop count. Treat extra inference cycles as diagnostic. |
| [Chen et al.](../papers/2609.19107v2.pdf), Table 4, report tied two-pass loss of 3.2704 with prelude injection before the Coda versus 3.2912 with normalization alone. | Test a normalized Sync injection separately on Trapdoor and Turbo. The paper uses full transformer blocks. Our A/B cycle, normalized source and mixed cooldown are adaptations. |

The [scaling review](../../output/pdf/trapdoor24-scaling-review.pdf) covers the paper’s compute comparisons. A single Hula pilot can test an architectural change. Estimating a scaling exponent requires multiple tuned budgets.

### Lane scale changes during training

These are snapshots from `runs/trapdoor24/trapdoor24_1B/metrics.jsonl`. The smallest and largest RMS values describe per-lane averages across the logged batch. The cosine is the mean across distinct lane pairs.

| Optimizer step | Burrow steps | Cosine | Min lane RMS | Max lane RMS |
|---:|---:|---:|---:|---:|
| 1 | 8 | 0.9922 | 0.085 | 0.109 |
| 9,921 | 16 | 0.8516 | 7.30 | 47.62 |
| 19,821 | 12 | 0.8125 | 7.00 | 33.51 |

The early lanes point in similar directions. Later the largest average magnitude can exceed the smallest by 6.5×. Subtracting raw lanes risks confusing amplitude with disagreement. The log does not measure the RMS of `h_sync` or the collapsed state. Measure those directly during the pilot.

## Architecture

```text
Every position    Prelude → Sync × 4 → h_sync → causal K,V latch
Active position   L[i] = h_sync + lane_offset[i] for i = 0…3

Repeat C times    A   Query the latch, choose experts, mix and anchor the lanes
                  B   Compare normalized lanes, write a signed local update

Exit              p = weighted collapse of L
                  x = RMSNorm(p) + α RMSNorm(h_sync)
                  token-wise Coda → final norm → tied vocabulary projection
```

Keep the 8,192 × 512 tied embedding, 2,048 context, 8 query and 4 KV heads of width 64, half rotary dimensions, QK normalization, packed-document mask, Prelude and shared Sync FFNs of width 1,024, and Coda FFN of width 1,280. Gear A and Gear B have distinct weights. Each gear shares its own weights across cycles.

### A · Fetch and route

Reuse [BurrowMoECore.step_mhc](../../models/trapdoor24/model.py) with slots off. The lanes query fixed causal KV memory. A delta-conditioned router selects two of 32 width-256 experts after the fetch. One shared expert also runs. The four-lane controller mixes the registers and anchors them to Sync. Count routing loads once per real selection on A, excluding padding and checkpoint recomputation.

### B · Compare and write

For each token, every lane chooses a weighted blend of its three peers. For example, a loop counter and a proposed next value might occupy different lanes. The model can compare them locally before the next fetch. It must learn any such roles.

```text
H          = RMSNorm(float32(L))                      # [4,512], per lane
Q, K       = split(H W_qkᵀ)                          # each [4,32]
P          = row_softmax(mask_diagonal(Q Kᵀ / √32, -∞))
a          = softmax(Q r + b_read)                    # [4]
w          = tanh(K v + b_write)                      # [4], independent signs

c          = a - Pᵀ a
context    = RMSNorm(aᵀ H)
diff       = cᵀ H
diff_norm  = diff / sqrt(mean(diff²) + 0.01 mean(H²) + 1e-6)

u          = W_down (SiLU(W_gate diff_norm) ⊙ W_up context)
L_next     = L + w uᵀ
```

All means in the difference scale are per token. Average `diff²` over features and `H²` over all four lanes and features. RMSNorm here is parameter-free with epsilon `1e-6`. Keep normalization, controller projections, attention scores, softmax, pooling and residual addition in FP32. The three dense FFN projections can use BF16 autocast. Round the resulting lanes back to their storage dtype.

**Why the difference enters SiLU.** With context fixed, sending the difference only through a bias-free linear branch forced the update to reverse sign exactly when the difference reversed. SiLU permits both sign-sensitive and magnitude-sensitive responses at the same parameter count. Identical lanes still give zero comparison in exact arithmetic. The block supplies a useful signal for learning comparisons. It does not implement an exact equality predicate.

**Why the floor matters.** With unit-RMS lanes the denominator stays near 0.1 for tiny differences. The local gain from normalizing a small difference is then about 10, versus up to 1,000 with epsilon alone. This is a bound on one normalization at that input scale. Other gradients may still grow. Measure the pre-normalization RMS, fraction below the floor and per-cycle gradient norms.

**Why four coefficients suffice.** Because each row of `P` sums to one, `aᵀ(D − P D) = (a − Pᵀa)ᵀ H` for `D = H − mean_lanes(H)`. Stack `a` and `c` into one 2 × 4 matrix and multiply by `H`. This avoids constructing centered lanes and a full matrix of peer differences. One [4, 2,048, 4, 512] BF16 tensor occupies 32 MiB. Actual peak savings depend on FP32 temporaries, autograd and fusion. Profile before quoting a VRAM reduction.

**Why writes can change the mean.** A signed write such as `[0, 0.5, 0, 0]` can change one lane while leaving the other three intact. The mean moves by `mean(w) u`, which the next A controller can see through its mean-minus-Sync signal. The old mean subtraction always erased that signal. Each coefficient is bounded by tanh, but the update magnitude still depends on `u`. Track the relative update norm per lane and mean drift. One cycle still writes a single direction. Consider two width-256 heads only if simultaneous independent writes become a measured limitation.

### Initialization and optimizer groups

Require exactly four lanes. Initialize `r,v` to zero, `b_read = [0.6, 0.2, -0.2, -0.6]` and `b_write = [-0.4, -0.2, 0.2, 0.6]`. The slight write asymmetry lets an initially uniform downstream read see some update. All four projections are bias-free. Use standard deviation 0.02 for QK, gate and up, and the donor residual scale `0.02 / √44` for down.

| Gear B tensors | Hybrid optimizer | AdamW-only |
|---|---|---|
| `compare.qk.weight` | Controller AdamW with decay | Decay |
| `compare.{gate,up,down}.weight` | Muon core with `core_lr_mult` and Muon decay | Decay |
| `read`, `write`, `read_bias`, `write_bias` | AdamW, zero decay | Zero decay |

The reference delegates unchanged parameters to Trapdoor’s `param_groups()` and checks unique coverage of every trainable tensor. Keep the gate and up matrices separate because they receive different inputs. A fused projection of a concatenated input would change the model and needs its own control.

### Exit and cached generation

Let `p` be Trapdoor’s weighted lane collapse. Feed `x = RMSNorm(p) + α RMSNorm(h_sync)` into both the residual and branch paths of `y = x + CodaFFN(CodaNorm(x))`. Normalizing both terms makes the coefficient interpretable even when their raw scales drift. Start with fixed `α = 0.1`. Screen `0.01, 0.03, 0.1` on development loss. Compare the original path, normalization alone, normalized Sync injection alone and both. Keep the original Sync and A anchors fixed.

Cache all prompt tokens except the last using zero cycles, skipping Coda and logits. The last prompt token executes the requested cycles to predict the first answer. Each subsequent position gets fresh lanes. Reset the cache between documents. The six BF16 KV banks occupy 12 MiB at batch one and context 2,048, independent of cycle count.

## Compute budget

| Component | Stored parameters | Uses in one B step per token |
|---|---:|---:|
| Complete slot-free Trapdoor | 24,833,704 | Outside B |
| Shared QK projection | 32,768 | 131,072 |
| Read/write vectors and lane biases | 72 | 264 |
| Dense gated FFN | 786,432 | 786,432 |
| **B increment** | **819,272** | **917,768** |
| **Mantis-Turbo total** | **25,652,976** | |

BF16 weights occupy 48.93 MiB. Under [Hula’s estimator](../../models/trapdoor24/config.py), B adds `6 × (917,768 + 4² × (32 + 1) + 2 × 4 × 512) = 5,534,352` training FLOPs/token per cycle. This counts the QK product, four-coefficient reduction and both pooled vectors. At context 2,048, fixed overhead costs 143.196 MFLOPs/token and A costs 17.027. Estimates omit routing overhead, most elementwise work, casts and recomputation.

| Turbo cycles | Turbo MFLOPs/token | Trapdoor steps | Trapdoor MFLOPs/token |
|---:|---:|---:|---:|
| 6 | 278.565 | 8 | 279.414 |
| 9 | 346.250 | 12 | 347.522 |
| 12 | 413.934 | 16 | 415.631 |

## Train every exit used to make a decision

**100M-token pilot.** Grow at 65M tokens. Leave the optimizer and peak learning rate intact, then begin the usual cooldown at 80M. Sample a single exit per update throughout cooldown. Apply loss only at that exit and backpropagate through all executed cycles. This gives the deeper path about 15M peak-rate tokens while preserving supervision at six and nine cycles.

| Phase | Turbo | Paired Trapdoor | Learning rate |
|---|---|---|---|
| 0–65M | 6 cycles | 8 steps | Existing warmup, then peak |
| 65–80M | 12 cycles | 16 steps | Peak |
| 80–100M | 6 / 9 / 12 at 30 / 40 / 30% | 8 / 12 / 16 at the same frequencies | Identical decay and EMA |

The [reference scheduler](../../scripts/check_mantis_turbo.py) uses the 0.1-scale pilot preset. Shuffle 65,536-token blocks, each covering two updates before the 30M batch ramp and one afterward. The full schedule has 1,984 updates. Growth leaves **229 peak-rate updates** before cooldown. In the last 305 updates, shuffle 92 six-cycle, 121 nine-cycle and 92 twelve-cycle exits. Map each draw to its paired Trapdoor depth. Save the depth sequence or its seed and cursor on resume.

**Control for timing.** Shuffle only the pre-cooldown blocks in the comparison arm. Match the number of tokens at each depth and use the exact same cooldown sequence. Run this comparison for each architecture. Keep the original sampled Trapdoor preset as a separate reference. The paper evaluates the final grown depth. Hula needs all three exits to stay useful.

Using nominal token shares of 71%, 8% and 21%, ordered and shuffled Turbo cost **312.408 MFLOPs/token** versus **313.468** for paired Trapdoor at 2,048, a difference of −0.34%. The original sampled preset averages about 310.010. At context 512 Turbo costs 4.42% more than the paired schedule. Log realized padded FLOPs, throughput and time for every phase, especially the shorter Loop-Fuel batches.

## Pilot and decision criteria

1. **Profile first.** Follow the [Trapdoor benchmark](../../models/trapdoor24/bench.py) on the 16 GB RTX 5070 Ti at the deepest setting. Use compiled BF16, matching attention backends and prefix skipping. Warm up and time 20 complete optimizer updates at 65,536 tokens/update with microbatches 2 and 4. Target at most 12 GiB reserved and at least 2 GiB free. If neither fits, try B checkpointing. Measure reduction kernels, saved activations and launch overhead. Defer [low-precision experiments](../../plans/blackwell_fp8_nvfp4_plan.md).
2. **Isolate the exit.** Select the Coda boundary on slot-free Trapdoor development loss. Use the same boundary on Turbo, and repeat the original-boundary control on Turbo. Match tokenizer, data order, initialization of shared tensors, batch sizes, optimizer family and learning-rate search budget.
3. **Isolate comparison.** Run ordered and shuffled training. Record validation loss at all exits just before growth, before cooldown and at the end. Compare six cycles with six Trapdoor reads, eight compute-matched steps and twelve full steps. Train a separate `MantisTurbo(context_only=True)` from scratch using context for both FFN branches. Changing the gate input on a trained checkpoint would confound input shift with comparison utility.
4. **Measure transfer.** Freeze the cleared 10-family `hula_loop_fuel_v1` (`data/loop_fuel/release_v1/`, `1.2M` rows) Path-A Stage 2 curriculum (`word_math_steps` held at `d=0` compact trace, all 9 symbolic/code families compressed to strict zero-CoT `d=L`, `1024`-token bucket) followed by the 1-epoch M5 plain-prompt alignment SFT (`data/loop_fuel/m5_sft_v1/`). Map Trapdoor's `{8, 12, 16}`-step draws to `{6, 9, 12}` Turbo cycles (evaluating `15` cycles as the OOD diagnostic). Score against the Exp 6A / M5 Trapdoor bar: `PrOntoQA dev`/`test_in_range`/`test_depth` (`100%` / `85.5%` / `21.5%`), `lua_exec` ID/D4 (`62.1%` / `13.8%`), `word_math_steps` compact trace (`98.7%`), `lua_plan_to_code` WASM (`100%`), and external `math_lua_v1` pilot (`9.00%` pre-SFT → `16.22%` post-M5-SFT, `100%` valid `mbpp-lua`). Keep Stage 1 cooldown synthetic `loop_fuel` capped at `<= 12%` (`v2_1b` mix: `59%` natural prose/FineMath/StarCoder-Lua/code + `12%` `loop_fuel` + `6%` `openfrontier`) since Exp 6B showed `35%` synthetic cooldown hurts unseen-syntax generalization (`PrOntoQA test_in_range 85.5% → 44.5%`). Keep sealed splits (`math_lua_v1 confirm`, `instructions_v1/test`) out of tuning.
5. **Scale-up path (1B base).** Once the `100M` ordered pilot (`65M → 80M → 100M`) clears throughput, memory (`<= 12 GiB`), and multi-exit validation loss checks on `v2_1b`, scale the exact same proportions `10×` (`650M → 800M → 1.0B`, saving reusable `ckpt_stable.pt` at `800M`) before Stage 2 Path A + M5 SFT.
6. **Time generation.** Test batches 1 and 32, prompts of 512 and 1,920 tokens, and 128 generated tokens. Report first-token latency and median and p95 milliseconds per output token, with matching graph capture. At short contexts the overhead of small operations can outweigh fewer memory reads.

**Speed criterion.** At six cycles, require at least 15% more training throughput or 15% lower batch-one median decode latency than twelve Trapdoor steps. Require held-out text loss within 0.03 nats/token and mean paired reasoning accuracy within two percentage points.

**Reasoning criterion.** Against eight Trapdoor steps, require at least three percentage points of improvement on combined four- and five-hop pairs with at most a two-point Lua D4 regression. Report both depths separately. Repeat across three seeds and bootstrap by twin group. Treat uncertain results as inconclusive.

If neither criterion passes, retain the better Trapdoor boundary and schedule. After a fixed-cycle win, test a halt head on frozen trajectories against the measured value of another cycle. Keep six lanes and [writable slots](../results/trapdoor24_slot_ablation_results.md) outside the first pilot.

## Reproduce the checks

```sh
uv run --no-sync python -m scripts.check_mantis_turbo
```

The CPU reference uses random weights. It checks the four-lane guard, optimizer coverage, schedule, parameter count, cache allocation, numerical and gradient agreement with explicit peer differences, BF16 input stress cases, single-lane writes, sign and magnitude responses, packed causality, and cached versus full logits at 6, 9 and 12 cycles. It also checks that a loss at the second cycle reaches the first cycle, router and latch.

| Same-checkpoint call | What it tests |
|---|---|
| `net(ids, 6, gear="skip", normalize=False, alpha=0)` | Recovery of six Trapdoor steps |
| `net(ids, 6, gear="skip")` | Exit boundary alone |
| `net(ids, 6, gear="uniform")` | Sensitivity to which peers are selected |
| `net(ids, 6, gear="flip_diff")` | Sensitivity to comparison sign |
| `net(ids, 6, gear="zero_diff")` | Zero input to the comparison gate must reproduce skipping B |
| `net(ids, 6, gear="skip_last")` | Contribution of the final comparison when no later fetch can use it |

The controls verify signal paths. Production training integration, GPU benchmarking and evidence of improved task accuracy remain future work.
