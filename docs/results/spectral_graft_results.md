# Spectral graft results

## Experiment 1 — Raptor M5 cycle compression

**Decision on 2026-12-29 — stop this correction.** The rank-16 fit solved **42/200 long-rule pairs** at **160.3 tokens/s** on `popos`. It gained eight pairs over six cycles, closing 16% of the 49-pair gap to nine cycles. The [plan](../../plans/spectral_graft_experiments.md) required at least 59 long pairs. It cleared the other three requirements of 190 short pairs, 150 tokens/s and a higher long-rule count than the shuffled control. Keep nine cycles for long chains and the existing six-cycle option for speed.

[Aggregate results and artifact checksums](../audits/raptor_cycle_compression_v1.json) · [Published baselines](mantis_hive_raptor_1b_posttrain_benchmarks.md)

### Held-out results

Both original models reproduced the published pair counts exactly. Each long-rule pair appears in one of the two hop columns.

| Raptor M5 | Short / 200 | Long / 200 | 4 hops / 104 | 5 hops / 96 | Decode tokens/s | Median short / long answer (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Six cycles | 194 | 34 | 23 | 11 | 162.9 | 20.30 / 20.51 |
| Nine cycles | 195 | 83 | 65 | 18 | 124.1 | 26.00 / 25.85 |
| Six + fitted correction | 193 | 42 | 26 | 16 | 160.3 | 20.24 / 20.29 |
| Six + shuffled targets | 194 | 40 | 28 | 12 | 162.2 | 20.27 / 20.33 |

The correction kept 98.4% of six-cycle throughput. Each quick profile peaked at 336.4 MiB of allocated GPU memory with both sets of factors resident. The KV cache used 12 MiB in every arm. The complete experiment took 249 seconds on one RTX 5070 Ti.

### What changed on individual pairs

Gains and losses count pairs that changed correctness when switching from the comparison model to the fitted correction. Differences and paired 95% bootstrap intervals are in percentage points.

| Comparison model | Long gained / lost | Long difference [95% interval] | Short gained / lost | Short difference [95% interval] |
|---|---:|---:|---:|---:|
| Six cycles | 21 / 13 | +4.0 [−1.5, +9.5] | 0 / 1 | −0.5 [−1.5, 0.0] |
| Nine cycles | 12 / 53 | −20.5 [−27.5, −13.5] | 1 / 3 | −1.0 [−3.0, +1.0] |
| Shuffled targets | 14 / 12 | +1.0 [−4.0, +6.0] | 0 / 1 | −0.5 [−1.5, 0.0] |

**Did the fit recover the particular answers gained by running three more cycles?** In a follow-up count of the saved predictions, nine cycles solved 59 long pairs that six missed, while six solved 10 that nine missed. The fit recovered **13 of those 59** and the shuffled control recovered **12**. Eight of the fit's 21 gains came on pairs that both original models missed. The observed advantage over shuffled targets is too small to establish that matching each training example to its own cycle-nine update helped.

### Development and interpretation

The selected map adds 16,384 weights. It cut mean squared error against the nine-cycle pool by **85.2%** on development data, from 0.11775 to 0.01747. That error averages across the two answer tokens and EOS on one- to three-hop problems. It does not measure whether the correction changes the decisive token on four- and five-hop problems.

| Development variant | Three hops / 170 | Renamed / 170 | Combined / 340 | Mean squared error |
|---|---:|---:|---:|---:|
| Six cycles | 146 | 146 | 292 | 0.11775 |
| Selected rank 16, ridge multiplier 0.001 | 147 | 145 | 292 | 0.01747 |
| Lowest error, rank 64, multiplier 0.001 | 146 | 145 | 291 | 0.01358 |
| Shuffled rank 16, multiplier 0.001 | 146 | 145 | 291 | 0.05695 |

All nine fits scored either 291 or 292. Four tied for first, including all three rank-16 fits. The latency tie-break chose 0.001, so a fresh run may select another tied setting. Only the selected fit and its shuffled counterpart saw the test splits alongside the two baselines. This result applies to a single checkpoint, one fit seed and a linear correction trained on short chains.

## How the test worked

We froze the [audited Raptor M5 checkpoint](../audits/mantis50_1b_design_comparison_v1.json) at step 413. At the end of Gear B, we took the learned weighted pool over the four lanes and normalized it exactly as the exit does. Let `p6` and `p9` denote these states. The [fit](../../shared/spectral_graft/compression.py) predicts `p9 − p6` from `p6` with a bias-free reduced-rank ridge regression. At six cycles the decoder adds `(p6 @ A) @ B` before the existing Sync skip and Coda. The parent weights and KV cache layout stay unchanged.

- **Fit.** We used seed 1729 and sampled 4,096 PrOntoQA pairs from the original training file, balanced over one to three hops. We used the raw train and dev pair files so we could check family IDs and exclude duplicate prompts before tokenizing. All four- and five-hop families stayed in the test split. Each side contributed three causal prediction positions, one for each of the two answer tokens and one for EOS. A single nine-cycle pass produced both pools. We solved the regression in FP64 for ranks 16, 32 and 64 with ridge multipliers 0.001, 0.01 and 0.1 times the mean diagonal of the feature Gram matrix. The shuffled control permuted complete target sequences within each hop count and used the selected rank and regularization.
- **Selection.** We evaluated 512 held-out development pairs in equal-length batches of up to 32 examples. The selection score counts complete pairs on the 170 three-hop cases and a second version of those same cases with renamed entities. Those 340 scores include repeated problems. We broke ties by lower rank and then measured decode latency. We saved the selected factors before evaluating either test split.
- **Test.** We used the [existing first-word rule](../../models/mantis_turbo/eval.py) with greedy batch-one generation and a six-token cap. Both variants must be correct. The [scorer](../../shared/spectral_graft/rules.py) kept the original 200 pairs per split and resampled whole pairs within hop strata 10,000 times. Intervals cover sampling variation for this fixed checkpoint and suite. They exclude training-seed variation.
- **Timing.** Each arm ran five times in rotating order on the same RTX 5070 Ti using BF16 autocast and custom kernels. The [quick profiler](../../shared/bench.py) times the next token after a cached 1,024-token prefix, including the output projection and argmax. Each repetition times 64 steps after warmup. We convert the median of the five median step times to tokens per second. Complete-answer timings include prompt processing.
- **Checks.** A captured cycle-six pool matched a standalone six-cycle pool exactly on the GPU smoke case. A zero correction preserved final hidden states and generated tokens on the GPU. CPU tests also verified identical logits. Cached and full-sequence final hidden states had cosine similarity 0.99993. An instrumented decode with the selected factors executed exactly six Gear B calls.

## Reproduction

[Queue manifest](../../queues/raptor_cycle_compression_v1.yaml) · [Runner](../../scripts/run_raptor_compression.py) · [Tests](../../tests/test_raptor_compression.py) · [Experiment plan](../../plans/spectral_graft_experiments.md)

The original run used `popos` job 251 and snapshot `20261229_115641_raptor_cycle_compression_v1`. The directory `~/Projects/hula/runs/spectral_graft/v1/e1/` on that machine holds the frozen roster, source and input hashes, development sweep, `factors.pt`, per-pair predictions and summary. We verified all source, input, checkpoint and output hashes, checked that the four base rosters were disjoint and recounted each arm's paired outcomes. Only the aggregate summary was copied into this repository.

| Run detail | Value |
|---|---|
| Software | PyTorch 2.14.1+cu130, CUDA 13.0 |
| Manifest SHA-256 | `5982c0e1a165be4223b7f033b2367a080dc6d130708faa06ea90bdc8403ab01a` |
| Factors SHA-256 | `9b742ff19ccde1f9effd924f32c90815eb325629e51e254b8f59c8eb8c9aca48` |
| Summary SHA-256 | `faba73e0be225469c6287afe5affcc5f1f259aff497a394a494a489169e449e7` |

For a repeat on `popos`, run from the project root in the recorded snapshot and use a fresh output path. The runner refuses to overwrite an existing run.

```sh
.venv/bin/python -m scripts.run_raptor_compression --out runs/spectral_graft/v1/e1_repeat
```

## Experiment 2 — Kestrel-25M spectral initialization

**Decision for seed 1729 — stop the three-donor screen.** At 71,958,528 positions, the three-donor model scored **1.18099 bits per byte** against the embeddings-only target of **1.15979** at 80,019,456 positions. Lower is better. The three-donor model also trailed scratch and Raptor alone at the 72M check. It missed all three [screening criteria](../../plans/spectral_graft_experiments.md#experiment-2--initialize-kestrel-25m-from-three-50m-donors). No confirmation seeds were launched.

[Aggregate results, learning curves and checksums](../audits/kestrel25_spectral_v1.json) · [Initialization audit](../audits/kestrel25_spectral_v1_init.json) · [Queue](../../queues/kestrel25_spectral_v1.yaml)

### Training efficiency

All four models trained for 1,984 updates, or 100,007,936 positions. The primary metric uses raw weights at a fixed evaluation depth of 12. EMA denotes the exponential moving average of the weights. Weighted loss covers the full validation mix.

| Initialization | 72M BPB | 80M BPB | 100M BPB | 100M EMA BPB | 100M weighted loss, raw / EMA |
|---|---:|---:|---:|---:|---:|
| A · Scratch | 1.16912 | 1.16300 | 1.11993 | 1.11942 | 2.33536 / 2.33587 |
| B · Consensus embeddings | 1.17813 | **1.15979** | 1.11980 | 1.11912 | 2.31367 / 2.31407 |
| C · Raptor alone | **1.15766** | 1.15421 | **1.11001** | **1.11004** | 2.31237 / 2.31313 |
| D · Prime, Hive and Raptor | 1.18099 | 1.16746 | 1.11427 | 1.11363 | **2.31009 / 2.31055** |

**Raptor alone is the promising follow-up.** C had the lowest BPB at all nine deep-phase checks from 66M through 80M. It finished 0.87% below B on raw BPB. D finished 0.49% below B and had the lowest weighted validation loss. D was still above the target at 80M. C uses Raptor embeddings and front-end weights together, so this comparison cannot isolate the contribution of each component.

The first observed BPB at or below B's 80M score came at 66.06M for C, 76.02M for B and 78.05M for A. D never reached that score during the deep phase. C rose above the threshold again at 68.03M and 70.06M. The nine checks are repeated measurements of one run per arm. They do not establish a reproducible percentage saving. A follow-up should test C on independent seeds with a Raptor-embeddings-only control.

### Lua retention

Each checkpoint answered both variants of 600 changed-input pairs at depth 12. A pair counts only when both answers match exactly and terminate within 12 tokens. Gains, losses and 95% intervals compare each arm to B on the same pairs. Changes and intervals are in percentage points (pp). Intervals use 10,000 paired bootstrap resamples stratified by family. They describe evaluation variation for this seed.

| Arm | Raw / 600 | Raw gained / lost | Raw change, pp [95% interval] | EMA / 600 | EMA gained / lost | EMA change, pp [95% interval] |
|---|---:|---:|---:|---:|---:|---:|
| A | 3 | 2 / 6 | −0.7 [−1.7, 0.2] | 3 | 2 / 8 | −1.0 [−2.0, 0.0] |
| B | 7 | — | Reference | 9 | — | Reference |
| C | 7 | 5 / 5 | 0.0 [−1.0, 1.0] | 5 | 4 / 8 | −0.7 [−1.8, 0.5] |
| D | 6 | 3 / 4 | −0.2 [−1.0, 0.7] | 4 | 3 / 8 | −0.8 [−2.0, 0.2] |

Both intervals for D versus B include zero. With so few correct pairs, the test has limited ability to detect differences in Lua performance.

### Reproduction and cost

Jobs 252–257 used one RTX 5070 Ti on `popos` in snapshot `20261229_122439_kestrel25_spectral_v1`. All 15 raw measurements per arm matched on data-loader and schedule state. The fixed BPB cohort covered 74,643 scored UTF-8 bytes of prose, StarCoder Lua and PrOntoQA. It is smaller and has different domain weights than the full validation mix.

- The [runner](../../scripts/run_kestrel_graft.py) spent 94.9 seconds preparing and checking the models. Donor loading, capture and PCA took 2.8 seconds. Alignment took 1.1 seconds. The C and D fits each took 2.9 seconds to fit and save. Preparation included CUDA compilation and disposable optimizer steps.
- The four pilots took 72.02 minutes including validation and checkpointing, with 6.63 GiB peak allocation per pilot. The training steps alone took 829–830 seconds per arm. Elapsed time to the first observed match, including estimated per-arm setup, was 742 s for A, 723 s for B and 612 s for C. These times include intermediate evaluations and exclude the shared smoke checks.
- The [comparison](../../shared/spectral_graft/comparison.py) spent 4.81 minutes scoring eight checkpoints on Lua. The per-pair predictions and checkpoint files remain in `~/Projects/hula/runs/spectral_graft/v1/e2/1729/` on the workstation. The local aggregate summary has SHA-256 `6b0c84f3c6cb0bf11cd7195f35b18da31d20ed2fba4c845e76fc7feab3eca6a5`.
