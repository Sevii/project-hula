# Kestrel-Mantis | 26.03M

**Can a model choose its specialists once and still change how it uses them after comparing evidence?**

Kestrel-Mantis runs [Kestrel’s FiLM step](kestrel25_concept.md) as Gear A and [Mantis-Turbo’s CompareLanes](mantis_turbo_concept.md) as Gear B. Both operate on the same four lanes. The model pays for expert selection once per active token. It can then revise the mixture of those experts’ outputs after every comparison.

**Status, 26 December 2026.** The [CPU reference](../../scripts/check_kestrel_mantis.py) runs the combined model at full width with random weights. We verified **26,029,824 parameters**, a **12 MiB BF16 KV cache** at batch one and context 2,048, and a path from Gear B into the next Gear A step. Hybrid training speed, memory under training and task quality remain unmeasured.

## Why try this combination?

Both desktop pilots trained on 100,007,936 tokens in 1,984 updates with the `v2_1b` mix and seed 1729. The comparison below uses their final exponential moving average (EMA) checkpoints. Lower loss is better. Lua execution scores measure the ability to predict a program’s output.

| Pilot measurement | Kestrel-25M, 12 steps | Mantis-Turbo, 9 cycles | What to test in the hybrid |
|---|---:|---:|---|
| Code validation loss, nats/token | 1.9149 | 2.0113 | Preserve Kestrel’s apparent 0.096 advantage |
| PrOntoQA validation loss, nats/token | 1.2325 | 1.0891 | Recover Mantis’s advantage on rule-based reasoning |
| Lua execution, familiar patterns | 26/200 | 23/200 | Check whether a small difference repeats |
| Lua execution, unfamiliar patterns | 17/200 | 7/200 | Check the ten additional solves behind the 2.43× ratio |

**Two reasons to rerun the comparison.** The standalone evaluators sample different validation batches, 12 × 4 sequences per domain for [Kestrel](../../models/kestrel25/eval.py) and 12 × 2 for [Mantis](../../models/mantis_turbo/eval.py). Rescore both on identical batches before treating the loss differences as model effects. The Lua evaluators use the same family sampling and strict output check, but the result depends on depth. Mantis got 9/200 at 12 cycles, reducing the ratio to 1.89×. Preserve individual predictions for paired comparisons.

**Speed.** The reported 1.47× Kestrel speedup is motivation for this experiment. At the final optimizer update the saved timers read 1,115 s for Kestrel and 1,660 s for Mantis, a ratio of 1.49×. Through the final EMA evaluation they imply roughly 20.5 and 28.8 minutes, a ratio of 1.41×. The jobs validated at different intervals, and the Kestrel pilot preceded the fused FiLM kernel. Benchmark all three implementations together before projecting a training time.

**Why Gear B might help.** Disabling FiLM conditioning in Kestrel raised loss by 0.1178 nats/token. Freezing the mixture at its first-step value cost only 0.00077. Kestrel uses specialist information, but the pilot gives little evidence that repeatedly changing the mixture helped. Gear B could make those later choices matter by changing which evidence Gear A reads next.

**Why it might fail.** Gear B cannot add a specialist that the first selection excluded. At six cycles in Mantis’s 100M pilot, freezing the initial expert IDs raised PrOntoQA loss from 1.111 to 1.394. Skipping Gear B gave 1.101. Dynamic expert selection could explain part of Mantis’s advantage. On the separately trained [Mantis maze v1 checkpoint](../results/mantis_turbo_maze_results.md), skipping Gear B reduced fresh solves from 34 to 30 of 36 but improved long-delay pairs from 104 to 113 of 150. Measure PrOntoQA, BBH and navigation separately.

Pilot sources on `popos` are `runs/kestrel25/pilot_kestrel25_100M_v2/` and `runs/mantis_turbo/pilot_mantis_ordered_100M_v2/`. The depth sweeps and interventions come from `eval_summary.json`. Timings use `metrics.jsonl` and `evals.jsonl`. See the [Kestrel evaluation](../../queues/kestrel25_pilot_100m_eval.yaml) and [Mantis pilot](../../queues/mantis_turbo_100m_v2.yaml) manifests.

## One token through the model

```text
Prompt and output tokens
    Embedding → Prelude → Sync × 4 → h_sync → causal K,V latch
                                       │
Active token only                      ├─ initialize four lanes from h_sync + lane offsets
                                       └─ choose 4 of 32 specialists and save their codes once

    Repeat C cycles
        A   Read the latch → mix specialist codes → FiLM FFN → lane update
        B   Compare the updated lanes → signed write to each lane
            The next A reads these updated lanes.

    Weighted lane readout → Kestrel Coda → final norm → tied vocabulary head
```

Use width 512, vocabulary 8,192, context 2,048, eight query heads, four KV heads of width 64, half rotary dimensions and packed-document masking. Keep Prelude and Sync FFNs at width 1,024 and Coda at 1,280. Share weights across cycles. A and B have separate parameters.

**The four specialists and four lanes serve different purposes.** A specialist emits a fixed vector for this token. A lane holds changing state. Every group in the dense feed-forward network can mix all four specialist vectors. There is no assignment of one specialist to one lane.

### Prepare once

Use [`Kestrel25FFN.prepare`](../../models/kestrel25/model.py) on `h_sync` when `C > 0`. Select four width-256 specialists using the router logits plus a balancing bias. Center the selected **unbiased** logits and bound the prior with `2 tanh(centered / 2)`. Each specialist emits a normalized, tanh-bounded 512-vector. For `N` tokens, retain codes `[N, 4, 8, 64]` and FP32 priors `[N, 4]`.

Keep the codes and priors connected to autograd outside the checkpointed loop. Count four assignments per active token once. Disable mid-loop refresh for the first design. Each generated token gets a fresh selection. Initialize the router and expert projections with standard deviation 0.02. Keep the balancing bias out of the mixture prior.

### Gear A runs a Kestrel step

Reuse `Kestrel25Transformer._burrow_step`. Its four-lane controller computes a Sinkhorn mixing matrix and attention weights. Query the latched context, distribute the attention result across lanes and form the FFN input. The 512-wide gate splits into eight groups of 64 channels. For one group `g` and specialist `j`, the update is

```text
score[j,g] = prior[j] + dot(RMSNorm(gate[g]), code[j,g]) / 8
p[:,g]     = softmax_over_specialists(score[:,g])
mix[g]     = sum_j p[j,g] * code[j,g]
gate'[g]   = gate[g] + gain_shift[g] * mix[g]
up'[g]     = up[g] * (1 + gain_scale[g] * mix[g])
ffn        = W_down (SiLU(gate') * up')
```

This shift and scale is feature-wise linear modulation (FiLM). Complete Kestrel’s lane mixing, Sync anchoring and writeback before invoking B.

### Gear B compares the resulting lanes

Call the existing [`CompareLanes`](../../models/mantis_turbo/model.py) once after every A, including the last one. Given normalized lanes `U[4,512]`, rank-32 attention forms a row-stochastic matrix `P` with a zero diagonal. The read weights `a` sum to one. Each write coefficient `w[i]` can be positive or negative.

```text
context = RMSNorm(aᵀ U)
d       = (a - Pᵀ a)ᵀ U
diff    = d / sqrt(mean(d²) + 0.01 mean(U²) + 1e-6)
update  = W_down (SiLU(W_gate diff) * W_up context)
L_next  = L_after_A + w updateᵀ
```

B makes no additional context read or expert selection. Its write changes the lanes used to form the next query and gate. For example, on a return to a maze junction, one cycle could retrieve a previous dead end. A comparison could then change which direction the next cycle examines. Test this with paired histories where changing the earlier trip reverses the correct answer.

### Exit and cache

Keep **Kestrel’s original readout** for the first comparison. This isolates the addition of Gear B. With B skipped, the same weights and depth recover Kestrel logits exactly. Test Mantis’s `RMSNorm(pool) + 0.1 RMSNorm(h_sync)` separately on both the hybrid and the no-B control using the [existing Coda](../../models/trapdoor24/model.py).

With `prefix_only=True` and `C=0`, populate the cache for every prompt token except the last. Skip specialist preparation, both gears, Coda and logits. The last prompt token and each answer token run the requested cycles. Ordinary `C=0` still produces logits. Six BF16 KV banks store 12 MiB at `B=1, T=2048` regardless of depth. Codes, priors and lanes are temporary and do not enter the cache.

## Cost and Blackwell reuse

| Parameter group | Stored parameters |
|---|---:|
| Retained Trapdoor front end, attention, lane controller, embedding and Coda | 11,824,808 |
| Kestrel router, specialist bank, dense FFN and gains | 13,385,744 |
| Mantis QK projection, read/write vectors and biases, three dense projections | 819,272 |
| **Total** | **26,029,824** |

That is 49.65 MiB of BF16 weights. The count uses the live modules and [Mantis configuration](../../models/mantis_turbo/config.py). The 819,272 Gear B parameters comprise 32,768 QK weights, 72 controller parameters and 786,432 FFN weights.

Estimated training MFLOPs per token at `T=2048` use the [Kestrel estimator](../../models/kestrel25/config.py) at the hybrid cycle count plus 5.534352 MFLOPs for each B step. The paired Kestrel depths spend a similar arithmetic budget on additional context reads.

| Kestrel steps | Mantis and hybrid cycles | Kestrel | Mantis | Hybrid |
|---:|---:|---:|---:|---:|
| 8 | 6 | 268.503 | 278.565 | 272.766 |
| 12 | 9 | 326.388 | 346.250 | 332.783 |
| 16 | 12 | 384.273 | 413.934 | 392.800 |
| **100M pilot** | **Token-weighted mean** | **297.445** | **312.408** | **302.775** |

The proposed schedule costs about 1.8% more arithmetic than Kestrel and 3.1% less than Mantis. At nine cycles the hybrid runs four specialist evaluations per token, compared with Mantis’s 18 routed and nine shared evaluations. The hybrid also runs a dense FFN every cycle. Real speed depends on memory traffic, kernel launches and batch size.

Use `KernelConfig(default="torch", overrides=...)` for the following seven operators. The [reference](../../scripts/check_kestrel_mantis.py) selects them with `custom=True`. Keep the existing CUDA implementations unchanged.

| Operation | Existing implementation |
|---|---|
| Lane controller and mixing | [`trapdoor_sinkhorn`, `trapdoor_mhc_scatter_combine`, `trapdoor_mhc_mix_writeback`](../../models/trapdoor24/kernels/) |
| FiLM and SwiGLU | [`kestrel_film_swiglu`](../../models/kestrel25/kernels/) |
| Gear B training and batched decoding | [`mantis_compare_prep` and `mantis_compare_writeback`](../../models/mantis_turbo/kernels/) |
| Gear B single-token decoding | [`mantis_compare_decode`](../../models/mantis_turbo/kernels/custom/compare_lanes/) |

Kestrel replaces the old per-step MoE, so `trapdoor_moe_decode` has no work here. Use Kestrel’s grouped matrix multiplies for batched setup and its selected batched matrix-vector products for one token. The fused B decode path requires one active token, no gradients, eager execution and diagnostics off. Collect mixture and comparison statistics in separate reference passes. Confirm dispatch with a profiler, since `freeze_p` and diagnostics can change which kernels run.

## First experiment

**Local check.** From the repository root run

```bash
uv run --no-sync python -m scripts.check_kestrel_mantis
```

The check covers Kestrel equivalence at zero cycles and with B skipped, the context-only control, frozen mixture weights, cached decoding, packed-document isolation, optimizer coverage, checkpointed gradients, router load counts and budget arithmetic. It checks operator registration on CPU.

With seed 1729, turning on B left the first mixture unchanged. At cycle two the mean absolute change in mixture weight was 1.96 × 10⁻⁵. This is a wiring check at random initialization. Only training can tell us whether the change is useful.

**1. Verify the combined GPU path.** On the RTX 5070 Ti, compare PyTorch and custom forward outputs, gradients and greedy tokens at 0, 6, 9 and 12 cycles. Test prefix caching and checkpointing both ways. Run memory checks on the fused paths. Measure peak allocated and reserved VRAM at microbatch four and context 2,048. Target at most 12 GiB reserved at the deepest training exit. Use one warmed-up harness for all three models, with identical optimizer updates, prefill lengths, and batch-one and batch-32 decode. Report compilation time separately.

**2. Run a 100M-token screen.** Train from scratch on the same packed `v2_1b` stream. Use the [Mantis ordered schedule](../../models/mantis_turbo/config.py) with `paired_trapdoor=False`, seed 1729, 3M warmup, 6 cycles through 65M tokens, 12 through 80M, then 30/40/30% of cooldown updates at 6/9/12 cycles. Start EMA at 80M. Use the same 32,768 to 65,536 token batch ramp at 30M. Initialize FiLM gains at 0.1 and use the donor residual scale `0.02 / √44`. Retain Mantis’s asymmetric comparison biases. Use Muon for the expert and dense matrices, AdamW for the router and QK, zero decay on gains and read/write vectors and biases.

| Arm | Question |
|---|---|
| Kestrel at 6/9/12 steps | What does adding B buy at the same number of context reads? |
| Kestrel at 8/12/16 steps | Is B worth trading away some context reads? |
| Mantis at 6/9/12 cycles | Does selecting experts once preserve reasoning and save time? |
| Hybrid at 6/9/12 cycles | Does the combination improve the speed and quality tradeoff? |
| Hybrid with `context_only=True` in the reference | Does signed comparison outperform the same parameter budget using context alone? |

Rescore the saved parents first. Use identical validation tensors, masks, loss weights and prompts. For the two new arms hold initialization and data order fixed. Match validation and checkpoint cadence when comparing elapsed time. Report equal-token quality and quality at matched measured latency separately.

**3. Test the interaction.** Run the trained hybrid with B on and off, each with dynamic and first-cycle-frozen `p`. Use the same reference backend for all four runs. At each cycle, fork from identical post-A lanes, apply or skip exactly one B step, then measure the next A step’s change in `p`. Also record lane cosine, comparison update size, FiLM gains, router balance and loss by domain. If the gain from B survives freezing `p`, look first at its effect on the context query and lane readout. Compare against `uniform_p`, disabled FiLM, flipped B difference and collapsed lanes separately.

**4. Decide whether to scale.** Proposed pilot targets are at least 15% higher training throughput than Mantis, code loss within 0.02 nats/token of Kestrel and recovery of at least half the remeasured PrOntoQA loss gap if Mantis still leads. Check strict Lua execution on the same unfamiliar examples with paired uncertainty. Repeat close results with a second seed. If comparison adds no benefit over context alone, keep the simpler Kestrel baseline for the next run.

For promising arms, apply identical [Loop-Fuel training](../results/loop_fuel_release_v1_exp6a_results.md), [maze supervision](../results/mantis_turbo_maze_results.md) and [M5 practice](../results/m5_and_exp6b_results.md). Score four- and five-hop PrOntoQA pairs, the three [BBH pilot tasks](../results/math_lua_model_comparison.md), 36 fresh maze solves and long-delay memory pairs at corresponding checkpoints. Keep the 1,966-item confirmation set sealed during development.

### Production handoff

The reference inherits Kestrel’s `r_burrow` argument for convenience. For production give `kestrel_mantis` its own serialized config, `cycles` and `cycles_answer` API, depth schedule and FLOP accounting. Register it in the [checkpoint loader](../../models/__init__.py) and [model API](../../shared/model_api.py). Route post-training load statistics to `kestrel_ffn`. Pass both gears’ intervention flags through the maze and benchmark runners. Verify a strict save/load round trip and one complete optimizer update before queueing training.
