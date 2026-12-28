# Kestrel-25M pretraining review

This report describes the original v2 snapshot. The [v3 changes and verification](../../models/kestrel25/README.md#v3-pretraining) apply to subsequent runs.

**Decision — let the current run finish as a matched v2 baseline.** Preserve the loader and the validation sample for this run. Flag the actual mix in any results. Before training another model on this recipe, correct the allocation and capacity problems, protect restarts and freeze a clean evaluation cohort. Correcting only the remaining steps would change the experiment mid-run.

The [queue](../../queues/kestrel25_1b_v2.yaml) trains 25,210,552 parameters from scratch toward **one billion token positions**. This review uses job 68 on popos, snapshot `20261226_234113_kestrel25_1b_v2`. Observations stop at step 10,000, or 355,336,192 positions. The [CPU replay](kestrel25_1b_replay.json) follows all 19,837 updates using the saved config and actual shards. Future exposures are projections assuming unchanged files and schedule. No live settings, artifacts or jobs were changed.

| Priority | Finding | Consequence |
| --- | --- | --- |
| High | Fixed per-update rounding eliminates Lua OSS and almost doubles Lua execution exposure | The configured mix cannot describe what the model learned from |
| High | Five training pools wrap, including 4.13 passes over easy paired Lua | The planned one-pass limit fails even before counting duplicate source examples |
| High | Kestrel writes checkpoints but has no trainer resume path | A same-name retry can combine multiple runs and overwrite earlier artifacts |
| Medium | Validation repeats rows, omits trace data and includes some matching source documents | Less coverage than expected and a small projected overlap |
| Medium | Primary depths differ between models and one intervention changes numerical backend | Default comparisons can exaggerate gaps or misattribute small effects |
| Medium | Shared data directories and evaluation inputs are incompletely pinned | Re-running the same queue file need not recreate the experiment |

## 1. What the model actually sees

The [configured probabilities](../../models/mantis_turbo/config.py#L30) are rounded to whole rows [once per batch shape and weight set](../../shared/data.py#L468). [Odd pair counts](../../shared/data.py#L78) then shift a row to or from the largest unpaired domain. [Shuffling](../../shared/data.py#L520) changes placement only. A 3% share of 16 rows is 0.48 rows. Paired Lua gets two rows **every update** until the ramp, or 12.5%. Lua OSS gets zero in every phase. At step 8,000 the saved Lua OSS and Loop Fuel cursors were both zero. By 10,000 they were zero and 844 respectively.

Each row spans 2,048 positions. Updates 1–6,104 use easy pools for three domains, then 6,105–9,156 use the full splits with the same counts. Updates 9,157–16,786 use 32 rows. Cooldown starts at 16,787. Target and replay totals are in millions of positions.

| Domain | Initial /16 | Stable /32 | Cooldown /32 | Target M | Replay M | Mean CE weight |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `prose_dclm` | 2 | 7 | 4 | 204 | 171.88 | 19.06% |
| `prose` | 2 | 4 | 3 | 112 | 118.75 | 14.39% |
| `finemath` | 2 | 5 | 6 | 148 | 153.12 | 17.43% |
| `science` | 1 | 2 | 1 | 56 | 56.25 | 6.92% |
| `code` | 2 | 4 | 3 | 112 | 118.75 | 14.39% |
| `lua_starcoder` | 1 | 2 | 2 | 72 | 62.50 | 7.47% |
| `lua_oss` | 0 | 0 | 0 | 14 | 0.00 | 0.00% |
| `prontoqa` | 2 | 2 | 2 | 92 | 81.25 | 4.29% |
| `synth` | 1 | 2 | 2 | 68 | 62.50 | 4.04% |
| `lua_exec` | 1 | 1 | 1 | 31 | 40.63 | 2.58% |
| `lua_exec_pairs` | 2 | 2 | 2 | 31 | 81.25 | 5.12% |
| `loop_fuel` | 0 | 1 | 4 | 48 | 40.62 | 3.28% |
| `openfrontier` | 0 | 0 | 2 | 12 | 12.50 | 1.02% |

Mean CE weight is the domain's fraction of each update's total cross-entropy weight, averaged equally over updates. Realized loss and gradients also depend on model predictions. Lua execution totals **121.88M versus 62M** and 7.71% of CE weight. Structured answer tokens across domains get 11.05%. [Reasoning prompt, answer and EOS weights](../../models/kestrel25/config.py#L249) are 0.25, 6 and 1. Trace answer weight is 1.5.

**The 300M jump has multiple causes.** At steps 9,000 and 9,500, R12 validation loss was 2.35717 and 2.19279. Loop Fuel first appears in training at the ramp, and its loss falls from 2.14435 to 0.94439. ProntoQA falls from 1.79651 to 1.03688. Their weighted gains explain 0.10436 of the 0.16438 aggregate change, about 63.5%. Batch size, domain shares and training time all change together. This comparison cannot isolate any of them.

**Correction.** Version the mixer. Carry fractional row deficits across updates, charge pairs two rows at a time, preserve twin adjacency and checkpoint all residuals and RNG state. Validate exact batch sizes and bounded cumulative error at every phase boundary. Fail the preflight if a positive-budget domain disappears or if demand exceeds its agreed repeat budget. Log actual rows, valid targets and weight shares by split.

## 2. Capacity and data integrity

The [v2 plan](../../MANTIS_TURBO_TRAINING_PLAN.md#L40) budgets at most one pass. [Streams wrap to the same permutation](../../shared/data.py#L204). The replay exceeds first-pass capacity by **32,532 rows or 66,625,536 positions** summed across splits. This is a lower bound on row reuse. Document duplication can be higher.

| Pool | Draws | Available rows | Passes |
| --- | ---: | ---: | ---: |
| ProntoQA easy | 12,208 | 7,252 | 1.68 |
| Lua execution easy | 6,104 | 5,541 | 1.10 |
| Paired Lua easy | 12,208 | 2,958 | 4.13 |
| Paired Lua full | 27,466 | 12,990 | 2.11 |
| OpenFrontier | 6,102 | 2,815 | 2.17 |

[ProntoQA easy examples come from the full pool](../../scripts/generate_prontoqa_pretrain.py#L273), with modulo reuse allowed. OpenFrontier's packed train manifest contains 5,767,935 raw tokens including row lookahead, well below the planned 25–35M. Even the intended 12M allocation would wrap. Repack or reduce demand based on measured usable capacity per split. If repetition is intentional, document it, reshuffle on each pass and track unique source IDs across curricula.

The replay yields **1,000,013,824 scheduled positions, 983,358,214 valid targets and 16,655,610 masked positions**. The 13,824-position overrun is final-step rounding. Training IDs were in range, targets shifted correctly and masked positions had zero weight. An independent scan of 611,466,678 packed entries across 19 role manifests found no out-of-range IDs, unknown roles or conflicts between role and pad/EOS IDs. One policy choice needs documenting. [EOS masking](../../shared/data.py#L601) applies only to binpack, so legacy streams score 374,110 EOS-to-next-document transitions. Either preserve that explicit convention across comparisons or apply the same exclusion to both formats in a new version.

## 3. Validation integrity and cost

[Fixed sampling](../../shared/data.py#L685) draws with replacement. Each depth scores 1,052,319 valid positions across 528 rows, **489 distinct** within domains. ProntoQA and Loop Fuel each contribute 36 distinct rows out of 48. [Validation weights](../../models/kestrel25/train.py#L145) stay at the original mix throughout cooldown, with [paired Lua folded into Lua execution](../../models/trapdoor24/train.py#L68). They give 1.5% to Lua OSS and zero to OpenFrontier, which has a validation split. Changing the training microbatch also changes the validation sample size.

**Exact overlap.** Comparing the sampled rows and 3,427 distinct complete documents wholly visible inside them found no exact matches in replayed training rows. A second scan joined stream edges and compared all resolved pools, including OpenFrontier validation. It counted 31,033 distinct complete validation documents summed by domain, requiring at least 16 tokens before EOS.

| Validation → training | Identical documents | Fully covered by projected draws | Touch fixed validation rows |
| --- | ---: | ---: | ---: |
| DCLM → DCLM | 77 | 16 | 2 |
| Prose → prose | 32 | 2 | 0 |
| FineMath → science | 9 | 0 | 0 |
| Science → FineMath | 5 | 2 | 1 |

Coverage means all pre-EOS positions occur in selected blocks, possibly on separate steps. The last two columns measure different properties. For the three documents touching fixed rows, a position-level check found zero shared target positions through step 10,000. The full schedule projects 500 from one DCLM document, about 0.048% of a validation pass. This measures exposure, without estimating loss bias. Partial matches between different documents, near-duplicates, semantic leakage and sealed tests remain outside the check.

**Next cohort.** Deduplicate across sources before splitting. Freeze distinct IDs without replacement independently of training microbatch size. Keep the historical score alongside a clean score, add held-out trace loss and report per-domain results. Use a fixed subset for quick checks. Keep final test sets separate from development decisions.

**Next cadence.** [Four complete depth passes](../../models/kestrel25/train.py#L45) every 500 steps cost about 22.9 seconds each round. Across steps 100–9,140 the median 20-step interval was 4.85 s normally (434 intervals) and 27.75 s after an evaluation (18 intervals). Timing includes coincident logging and occasional saves. At that rate 39 intermediate rounds cost about 15 minutes, excluding final raw and EMA evaluation. Use full checks near **30, 100, 200, 300, 400, 500, 600, 650, 700, 800, 900 and 1,000M** positions, just before transitions where applicable. Between them use two batches per domain at R12 and a short R8/R16 check after depth growth. Keep per-step finite checks and independent recovery saves.

## 4. Optimization, model and comparison

**The numerics look healthy through the cutoff.** All five periodic Kestrel checkpoints had finite model and optimizer tensors, and all replayed cursors agreed. The step-10,000 model and optimizer loaded on CPU. All 57 parameter tensors appeared exactly once, with 20,840,448 parameters on Muon and 4,370,104 on AdamW. [Parameter groups](../../models/kestrel25/model.py#L319) apply the 0.7 multiplier to the Kestrel Muon core, with peak LR 0.0021 there. Nominal peaks are 0.003 and 0.0004 respectively. [Global batch normalization](../../models/kestrel25/train.py#L248) divides weighted CE by the sum of weights and Z-loss by valid targets. The console shows weighted CE, the dashboard shows unweighted CE and neither includes the Z term.

Of 501 logged gradient norms, 54 exceeded the clip threshold of 1, including 46 of the first 51. Only one exceeded it after step 1,140. Post-ramp median routing entropy was 0.998 on a normalized scale. This indicates balanced expert usage. Specialization still needs the intervention results. A two-document CPU perturbation probe on the saved model had zero logits change from future tokens or earlier documents at R0/8/12/16. Removing document masking gave a nonzero control. This tests the dense path. The [CUDA training mask](../../models/kestrel25/model.py#L466) should also be compared against dense attention on real packed rows when the GPU is free.

The [schedule](../../models/kestrel25/config.py#L215) warms up over 30M positions, trains R8 through 650,051,584, then R16 until 800,063,488. The final phase shuffles depths, decays learning rates toward 1% of peak and uses [EMA](../../shared/optim.py#L121) with a ramp to 0.995, including floating buffers such as the router bias. Total replay exposure is 710.02M at R8, 80.02M at R12 and 209.98M at R16. R12 only trains during cooldown. [Depth planning](../../models/mantis_turbo/config.py#L267) expands the ramp into pairs of half-steps while the trainer checks elapsed positions. Both methods agree at 1B and 100M. The 100M pilot has 916 small updates and finishes at 100,007,936 positions.

### Paired losses at step 10,000

Kestrel and Mantis 1B have identical saved loader states at steps 2,000, 4,000, 6,000, 8,000 and 10,000. The two runs use the same validation settings. [Kestrel reports R12](../../models/kestrel25/train.py#L55) and [Mantis reports C6](../../models/mantis_turbo/train.py#L91), giving a misleading 0.09947 default gap. Use the schedule's paired depths and report compute separately.

| Paired depths | Kestrel | Mantis | Kestrel minus Mantis |
| --- | ---: | ---: | ---: |
| R8 / C6 | 2.11311 | 2.08185 | +0.03126 |
| R12 / C9 | 2.18132 | 2.11093 | +0.07039 |
| R16 / C12 | 2.28644 | 2.16809 | +0.11835 |

Lower is better. Mantis leads on this seed at 355.34M, when only the shallow depths have trained. Estimated cumulative compute differs too, 95.41 versus 98.98 PFLOP. Reassess after depth growth and compare raw and EMA at the end. Use paired corrected pilots before attributing a difference to the architecture.

## 5. Recovery and provenance

**Same-name retries can corrupt the record.** [Config fields](../../models/kestrel25/config.py#L212) for initialization and resume are unused. [Training](../../models/kestrel25/train.py#L189) starts at zero and the [logger](../../shared/telemetry.py#L126) overwrites config while appending metrics and evaluations. The Kestrel pilot metrics actually reset from 600 to 1 and 1,000 to 1. Segment them before analysis. The current run had no such resets through the cutoff.

[Periodic saves](../../models/kestrel25/train.py#L337) are [atomic](../../shared/optim.py#L308) and contain optimizer, RNG, loader, depth and applicable EMA state. Restoring the step-8,000 loader, advancing through the batch change and comparing to step 10,000 reproduced the state and the next ten batches exactly, including roles, masks and weights. Full training continuation remains untested. The [stable save](../../models/kestrel25/train.py#L212) precedes the mix switch and EMA creation. [Final exports](../../models/kestrel25/train.py#L355) omit continuation state and follow their evaluations. An evaluation failure can prevent an export.

Guard nonempty run directories. Implement explicit restoration with phase flags, step, token and FLOP counters, RNG, loader, optimizer, depth and EMA. Test uninterrupted versus resumed losses and weights immediately before and after every transition. Save a recoverable final state before evaluations. Keep the EMA export for inference.

**Snapshot limits.** Key local training, model, optimizer, loader and fused CUDA sources matched the running snapshot. The revision alone misses untracked work, and shards and run directories are shared. The top-level shard manifest omits Loop Fuel and the four newer sources. [Queue preflight](../../queues/kestrel25_1b_v2.yaml#L16) requires just four training manifests. The pack and Lua tokenizer hashes agreed with the [Math/Lua pin](../../queues/kestrel25_1b_v2.yaml#L78). Persist code and environment versions, tokenizer hash, actual split paths, shard and sidecar hashes, and validation IDs with every run.

[Standalone evaluation](../../models/kestrel25/eval.py#L111) reconstructs defaults and silently skips missing Lua files. Require the configured result keys and counts and use saved settings. The 200-item family-sampled Lua metrics with 12 generated tokens are diagnostics. [Freezing the mixture](../../models/kestrel25/model.py#L458) also switches FiLM to the Torch implementation, which rounds intermediates differently. Compare freeze against a Torch-FiLM baseline with all other backends held constant. Report the baseline backend delta separately.

## 6. Speed and verification

Across steps 9,200–10,000, the median logged R8 rate was 136.2k positions/s, GPU utilization 99%, temperature 82°C and power 285 W. Cumulative throughput through the pre-validation timestamp at step 10,000 was 112.5k positions/s including startup and earlier evaluations. The [step timer](../../models/kestrel25/train.py#L244) excludes loading and evaluation. No sustained speed loss is apparent. Check clock and throttle telemetry under R16 before spending on cooling.

[Prior GPU checks](../../models/kestrel25/README.md#L9) found zero memcheck errors, identical greedy choices at R12, maximum logit difference 0.015625, and maximum loss difference about 0.0000281 over ten synthetic compiled R8 updates. The isolated forward/backward improved about 3×. Separate model benchmarks improved 6.5% at R12 and 7.4% at R16, with 7.22 GiB peak reserved at R16. These support keeping fusion enabled. They do not establish long-run equivalence. Make [benchmark gate failures](../../models/kestrel25/bench.py#L148) exit nonzero.

After reducing validation overhead, profile [per-microbatch host synchronizations and separate FP32 CE/logsumexp work](../../shared/optim.py#L89). Test device-side metric accumulation and fused weighted CE plus Z-loss with gradient parity. With mid-refresh off, benchmark collecting all validation exits during one recurrent pass against four independent forwards. Measure end-to-end valid targets per wall second at fixed global batch and evaluation IDs. These savings are unmeasured.

## Reproduction and limits

Run the [audit script](../../scripts/audit_kestrel_pretrain.py) from the workspace against the matching popos snapshot. It reads all resolved pools with `--all-pools` and emits aggregate JSON. The [saved result](kestrel25_1b_replay.json) includes config and loader SHA-256 hashes. This script targets the fixed-template v2 loader. It does not train a model or reproduce the separate checkpoint, telemetry and raw sidecar probes.

```sh
ssh popos 'cd ~/Projects/hula_snapshots/20261226_234113_kestrel25_1b_v2 && ionice -c 3 nice -n 15 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -B - runs/kestrel25/kestrel25_1B_v2/config.json --all-pools' < scripts/audit_kestrel_pretrain.py
```

The scoped CPU suite passed 183 tests covering Kestrel, Mantis, Trapdoor, data, masking, optimizer, kernels, evaluation and queue behavior. Eight CUDA tests and three inapplicable intervention cases skipped. [Replay fixtures](../../tests/test_kestrel_pretrain_audit.py) also passed after the final overlap refinement. All nine offline Rust packer and generator tests passed. GPU verification uses earlier job results. Final training, EMA, intervention and Math/Lua outcomes were pending at review time.
