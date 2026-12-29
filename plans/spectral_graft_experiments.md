# Spectral graft experiments for Hula

**Status — [experiment 1 complete](../docs/results/spectral_graft_results.md).** Corrected Raptor solved 42/200 long pairs against a target of 59, so we kept the original six- and nine-cycle options. The [four-arm Kestrel screen](../queues/kestrel25_spectral_v1.yaml) is implemented. Experiment 3 remains proposed.

Start with Raptor's six-cycle exit. It tests a measurable speed and accuracy tradeoff without pretraining. Then test initialization on Kestrel-25M and skill transfer between Prime and Raptor. Each experiment has its own decision. A negative result in one leaves the others worth running.

| Order | Question | Primary comparison | Success target |
|---|---|---|---|
| 1 | Can Raptor predict what its last three cycles contribute? | Corrected six cycles vs. unmodified six and nine cycles on Raptor M5 | ≥59/200 long rules, ≥190/200 short rules and ≥150 tokens/s |
| 2 | Can three 50M models reduce Kestrel-25M pretraining cost? | Three-donor initialization vs. scratch, embeddings alone and one donor | Match the embedding-only 80M loss by 72M positions and beat both other controls |
| 3 | Can Raptor acquire Prime's Lua skill and keep its reasoning? | Standalone Raptor adapter vs. both Path A parents and ordinary distillation | ≥276/600 Lua pairs and ≥78/200 long rules with Raptor alone |

## Evidence and scope

The [Stage-0 release at 7f43906](https://github.com/danveloper/stage0-spectral-graft/tree/7f4390686418f4e49199425fee008ddbca986307) aligns donor activations on common text, identifies shared directions and fits selected weights with ridge regression. Its [150M results](https://github.com/danveloper/stage0-spectral-graft/blob/7f4390686418f4e49199425fee008ddbca986307/results/small_model_gate_analysis.json#L278-L351) report a fitted 1.479× token-efficiency factor at rank 160. The higher headline figure also changes the optimizer. Experiment 2 tests the initialization idea at Hula scale. Experiments 1 and 3 adapt the same mathematics to frozen checkpoints.

The local CPU probe used raw Prime, Hive and Raptor trained for 1B positions. It fit one alignment per model across depths on 113 passages, retained 64 of 128 directions, and scored 1,108 tokens from 19 held-out passages. It excluded position zero and capped passages at 64 tokens.

| Mean pairwise cosine | Trained | Untrained with the same seed |
|---|---:|---:|
| Final Sync state | 0.796 | 0.649 |
| Cycle 6 pooled state | 0.834 | 0.681 |
| Cycle 9 pooled state | 0.833 | 0.685 |
| Cycle 8→9 change projected into the state basis | 0.184 | 0.672 |

Shared initialization already produces substantial alignment. The projection was selected for states, so the last row leaves open whether a separately fitted basis could capture shared updates. Use task accuracy and training curves to judge transfer. The local `outputs/spectral_graft/` directory contains `probe.py` and `probe.json`. Git ignores both files.

## Phase 0 — lock inputs and build the shared evaluation path

### Checkpoint inventory

Use the following keys in the [audited checkpoint registry](../docs/audits/mantis50_1b_design_comparison_v1.json). Its `checkpoints` object supplies the full paths and SHA-256 values. Verify every selected file before capture.

| Experiment | Audit keys | Weight selection |
|---|---|---|
| 1 | `raptor_m5` | M5 final EMA, step 413 |
| 2 | `prime_raw`, `hive_raw`, `raptor_raw` | Raw 1B final weights, before Path A |
| 3 | `prime_pathA`, `raptor_pathA` | Path A final EMA, step 10,000, before M5 |

- [ ] On the [GPU workstation](../docs/guides/queue.md), check the six checkpoint hashes, rule rosters, Lua data and v3 shards. The three raw files are present in the local checkout. The M5 and Path A files are absent at their audited local paths. Verify them on `popos` before scheduling the affected jobs.
- [ ] Pin `data/lua_sft/tokenizer.json` to SHA-256 `de37056106f0516cc6233a49e0c1029c9f17b55be51486ea8f914774f9d2a16d`. Pin `~/Projects/hula_shards/shards_8k_kestrel_v3/MANIFEST.json` to `2f623c4b590c17b8656b3f6cccf2d336e96b12e90d7a77c3a6449ac9d0a8832d`. Keep the [next-generation scratch runs](nextgen_1b_pretrain_plan.md) separate.
- [ ] Create a manifest per experiment under `runs/spectral_graft/v1/e{1,2,3}/`. Follow the [provenance standard](versioning_and_provenance_v1.md). Include all donor hashes, exact input IDs, source revision, split hashes, seeds, backend, precision and settings. Cache activations by these inputs. Keep parents immutable.

### Calibration and scoring

1. **Prepare independent fit and development rosters.** For experiments 1 and 3, start with 4,096 rule pairs for fitting and 512 for development. Balance one to three hops. For experiment 3 also sample 600 fitting and 100 development Lua pairs per family. Use training sources from the [v3 data builder](../scripts/prepare_kestrel_data.py). Verify nonempty rows before sampling. The local `lua_eval_v1/train_full/pairs.jsonl.zst` decompresses to zero rows. Use the verified v3 training data or generate fresh pairs with the same renderer and grader.
2. **Prevent leakage.** Split rule families and Lua program templates before selecting rows. Keep both sides of each pair together. Exclude the frozen evaluation roster and duplicates by canonicalized content, including both Lua programs without their prompt wrappers. The [PrOntoQA partition](../shared/posttrain/verifiers/prontoqa.py) reserves **every four- and five-hop family for testing**. Use three-hop development cases and renamed entities to select settings. Preserve the original long-rule test for the final comparison.
3. **Capture causal states.** Add opt-in capture and intervention hooks around [lane pooling and the exit boundary](../models/mantis_turbo/model.py). With evaluation mode enabled, use identical token prefixes for both sides of each regression. Start at the last prompt token and predict the next token. Later prefixes may include earlier answer tokens only. Weight each example equally across its answer positions. Fit means, scales, PCA, rotations and regressions on fit data only.
4. **Freeze the test protocol.** Use the first 200 pairs from each of `prontoqa_test_in_range_pairs.jsonl` and `prontoqa_test_depth_pairs.jsonl` under `~/Projects/trainingdata/trapdoor24_icot/`. Apply the [six-token first-word grader](../models/mantis_turbo/eval.py). Select 100 pairs per family from `data/loop_fuel/lua_eval_v1/eval/val_pairs.jsonl` with the [existing selector and strict grader](../scripts/eval_mantis_lua_pairs.py). Require exact one-line output and EOS within 12 tokens. Verify roster hashes against the audit's `evaluation` entry.
5. **Report paired outcomes.** Generate greedily from each model's own predictions. Count a pair only when both answers are correct. Save IDs, predictions, EOS flags, gains and losses relative to each control. Report 95% paired bootstrap intervals over whole pairs, stratified by hop or Lua family, using 10,000 resamples. Show training-seed variation separately. Publish uncertainty even when a count clears a target.

### Shared implementation checks

- [ ] Add capture, alignment, reduced-rank ridge and scoring helpers under a proposed `shared/spectral_graft/` package. Use native Hula models. Avoid the upstream compiler CLI, whose [default purge flag](https://github.com/danveloper/stage0-spectral-graft/blob/7f4390686418f4e49199425fee008ddbca986307/scripts/compile_stage0.py#L103) invokes [whole-cache deletion](https://github.com/danveloper/stage0-spectral-graft/blob/7f4390686418f4e49199425fee008ddbca986307/stage0_graft/compiler.py#L65-L72).
- [ ] Test recovery on synthetic rotated states and known low-rank updates. Perturb held-out rows and confirm fitted tensors remain unchanged. Reject nonfinite tensors, incorrect tokenizer IDs, mismatched shapes and overlapping splits.
- [ ] Verify that a disabled hook and a zero correction recover baseline logits and greedy outputs. Compare cached decoding with full forward passes. Confirm normal prefix-only prefill, unchanged KV allocation and consistent CPU FP32 and CUDA BF16 results within documented tolerances.
- [ ] Extend the scorers to emit per-pair records. Replay untouched controls on the same code snapshot. Investigate differences from the [published scores](../docs/results/mantis_hive_raptor_1b_posttrain_benchmarks.md) before interpreting gains.

## Experiment 1 — predict Raptor's final three cycles

**Hypothesis.** The state after six cycles contains enough information for a small linear correction to recover at least half the long-rule gap to nine cycles.

| Raptor M5 | Short pairs | Long pairs | Decode on RTX 5070 Ti |
|---|---:|---:|---:|
| Six cycles | 194/200 | 34/200 | 165 tokens/s |
| Nine cycles | 195/200 | 83/200 | 123 tokens/s |
| Corrected six-cycle target | ≥190/200 | ≥59/200 | ≥150 tokens/s |

1. Freeze Raptor M5. Capture the learned weighted pool after Gear B at cycles 6 and 9 in a single nine-cycle pass. Apply the model's parameter-free RMS normalization to each pool to obtain `p6` and `p9`. Check that the intermediate `p6` agrees with a six-cycle run.
2. Fit `p6 A B ≈ p9 − p6` by reduced-rank ridge regression. Try ranks 16, 32 and 64 with regularization multipliers 0.001, 0.01 and 0.1 times the mean diagonal of the feature Gram matrix. Use FP64 for the small solves. A bias-free rank-32 map adds 32,768 weights.
3. At inference run six cycles. Send `p6 + p6 A B + 0.1 × RMS(h_sync)` to the existing Coda. Apply the correction once per generated position. Keep the existing skip connection, normalization convention, tied head and cache behavior. Assert that no cycle-seven work executes.
4. Compare unmodified C6, unmodified C9, corrected C6 and a same-rank C6 fit with shuffled targets. Shuffle by whole example within hop and answer position. Select by three-hop development pair accuracy, then lower rank and lower latency. Freeze the choice before scoring long rules.
5. Time five interleaved repetitions of each arm using the [quick profiler](../shared/bench.py), batch one, a cached 1,024-token prefix, BF16 and the same custom kernels. Include the correction and readout in timed decoding. Record median throughput, per-answer latency, peak memory and separate four- and five-hop counts.

**Decision.** Advance only if corrected C6 clears all three targets and beats the shuffled control on long rules. If hidden-state error falls without a task gain, record the failed prediction of useful computation. Preserve the existing C6 and C9 options.

**Deliverables** — fitted factors, development sweep, per-pair results, latency measurements and `e1/summary.json`.

## Experiment 2 — initialize Kestrel-25M from three 50M donors

**Hypothesis.** A shared front end reduces the number of training positions needed to reach a fixed validation quality beyond what transferred vocabulary weights provide.

| Arm | Tied token table | Prelude and shared Sync |
|---|---|---|
| A · Scratch | Standard seeded initialization | Standard seeded initialization |
| B · Embeddings | Three-donor consensus | Same as A |
| C · Single donor | Raptor projection | Raptor targets |
| D · Three donors | Identical to B | Prime, Hive and Raptor consensus |

### Build the initialization

1. Sample 65,536 valid training positions split roughly equally across prose, Lua and rules. Reserve a separate 8,192 positions from different training documents for checking reconstruction. Exclude padding and document starts from the alignment fit. Record the extra donor passes and any overlap with the student training stream.
2. Capture embeddings, Prelude output and each of four Sync outputs. Normalize, center and scale per depth using fit statistics. Fit a common 128-dimensional PCA basis across depths **within each donor**, then align donors by generalized orthogonal Procrustes. Retain the leading 64 consensus directions. Use the same PCA and truncation procedure for C with Raptor alone.
3. Project all 8,192 embedding rows into 64 of Kestrel's 512 columns. Match seeded embedding RMS on the fitting sample. Keep the other 448 columns identical across arms. Preserve the single tied input/output table. Omit the upstream independent head and constant bias column.
4. In C and D, fit the first 64 output rows of `wo` and `w_down` in the [dense blocks](../models/trapdoor24/model.py). Fit attention to the desired residual, recompute MLP features and fit the remainder. Use student activations and scale targets to the student residual RMS. Kestrel [reuses one Sync block four times](../models/kestrel25/model.py). Stack the four calls into one solve per matrix, including the actual anchor-gated input. Replay all passes after each solve and record per-pass reconstruction error on held-out documents.
5. Verify that the latch, FiLM specialists, recurrent weights, Coda and all unselected entries match A for that seed. Check the 25,210,552 parameter count, finite step-zero loss, gradient norms and router utilization. Save a tensor-difference inventory and detached initialization artifact per arm.

### Run the matched pilots

- [x] Add an explicit `--spectral-init` option to [Kestrel training](../models/kestrel25/train.py). Apply the validated tensor changes after seeded construction and before compilation or optimizer creation. Start at step zero with fresh optimizer, loader, schedule and EMA state. On [resume](../models/kestrel25/recovery.py), restore normally without reapplying the graft. [Test uninterrupted versus resumed training](../tests/test_kestrel_graft.py).
- [x] Use the [100M v3 recipe](../queues/kestrel25_pilot_100m_v3.yaml) in a [separate experiment queue](../queues/kestrel25_spectral_v1.yaml). Use `v3_1b`, pilot scale 0.1, Muon, BF16, custom kernels, microbatch 4 and the original ordered depth schedule. Pair the seed, random complement, loader order, depth sequence and optimizer settings across A–D. Isolate fitting RNG from training RNG. Verify equal loader cursors at every comparison.
- [ ] Screen all four arms with seed 1729. Repeat all four with seeds 1730 and 1731 for confirmation if D clears the screen. Report the screening seed separately. Keep one immutable run directory per seed and arm.

### Measure the saving

Use raw weights at fixed depth `r_burrow=12`. Add an unweighted bits-per-byte (BPB) evaluation over a fixed, hashed cohort of complete held-out text spans from the v3 validation data. Compute `sum(next-token NLL) / (ln(2) × scored UTF-8 bytes)`. Exclude padding, special tokens and unscored boundaries from both totals. Verify byte counts by round-trip decoding. Keep the trainer's weighted validation loss as a separate metric.

| Milestone | Completed updates | Actual positions | Purpose |
|---|---:|---:|---|
| Last update at or below 72M | 1,556 | 71,958,528 | Direct check of the saving |
| Start of cooldown | 1,679 | 80,019,456 | Arm B reference from `ckpt_stable.pt` |
| Final | 1,984 | 100,007,936 | Raw and EMA retention |

Add BPB measurements at step zero, the existing full validations, and every 2M positions from 66M through 80M. Explicitly include update 1,556, which the default [validation schedule](../models/kestrel25/data.py) misses. Use the observed positions for every comparison. Estimate crossings only between adjacent measured points within the same depth phase.

**Decision.** For each seed require D's BPB at update 1,556 to be at most B's BPB at 1,679 and below A and C at 1,556. Confirm the result on both additional seeds. Report capture, fitting, training and evaluation time separately, including wall time to equal quality. Treat existing donor training as a sunk cost.

**Retention check.** Compare final raw and EMA BPB, weighted loss and paired Lua against B. Use Kestrel's `r_burrow_answer=12` with the frozen Lua selector and scorer. Report all regressions. Defer a longer run if D loses its mean final raw BPB advantage over B or the paired 95% interval for D minus B on Lua lies entirely below zero. Report the Lua interval for each seed.

### Running and auditing seed 1729

On 2026-12-29 the [runner](../scripts/run_kestrel_graft.py) started on `popos` in snapshot `20261229_122439_kestrel25_spectral_v1` after the next-generation dataset build finished. Job 252 prepared the initializations, jobs 253–256 train A–D in order, and job 257 compares their results. Each training job starts in its own process. A failed job blocks its dependents.

The [initialization audit](../docs/audits/kestrel25_spectral_v1_init.json) records a successful disposable optimizer update for every arm. Preparation took 94.9 seconds and peaked at 4.0 GiB allocated. A matched the seeded model exactly. B and D share the same 524,288 transferred embedding entries. C and D each changed 720,896 entries across five tensors. These checks establish which weights changed. The training curves determine whether the initialization saves positions.

The [sampler](../shared/spectral_graft/cohorts.py) excludes calibration blocks used by any of the three planned student seeds. It uses prose, StarCoder Lua and the first member of PrOntoQA pairs. Validation uses complete documents from the pinned blocks, totaling 25,345 scored tokens and 74,643 scored bytes. The full-domain validation loss remains a separate series. The [fit](../shared/spectral_graft/initialization.py) uses a fixed ridge multiplier of 0.01 times the mean Gram diagonal. The [comparison](../shared/spectral_graft/comparison.py) checks matching loader and depth schedule hashes before calculating the decision.

Outputs on `popos` live under `~/Projects/hula/runs/spectral_graft/v1/e2/1729/`. The `init/` directory contains a roster and manifest with per-arm checksums, the tensor changes, reconstruction errors, smoke checks and timing. Each arm writes `evals.jsonl`, checkpoints and Lua results in its own directory. The final `summary.json` in the seed directory includes 15 raw BPB measurements per arm, final EMA scores, timings and the decision. Use `screen_passed` to decide whether to repeat with seeds 1730 and 1731. The queue runs only the screening seed.

## Experiment 3 — transfer Prime's Lua behavior into Raptor

**Hypothesis.** A small component of Prime's final state improves Raptor's execution of changed-input Lua programs while retaining Raptor's rule accuracy.

| Nine-cycle Path A model | Lua pairs | Long rules |
|---|---:|---:|
| Prime | 293/600 | 21/200 |
| Raptor | 258/600 | 81/200 |
| Standalone Raptor target | ≥276/600 | ≥78/200 |

### A. Test whether the donor state helps

1. Freeze both Path A checkpoints. Fit a **new** alignment on normalized cycle-nine pools from identical training prefixes. Balance Lua and rule examples. Save model-specific fit means and orthonormal projections `U_P` and `U_R` into shared coordinates. Start at rank 32.
2. Let `z_P` and `z_R` be the centered pools projected into that basis. Add `α (z_P − z_R) U_Rᵀ` to Raptor's normalized pool before its Sync skip and Coda. Sweep `α ∈ {0.25, 0.5, 1}` on development only. During live generation feed both models exactly the prefix chosen by the patched decoder. Keep their caches separate.
3. Compare untouched parents, the aligned patch, a shuffled donor, a random subspace matched for perturbation norm, and equal-weight logit averaging. Run every arm on both Lua and rules. Include the compute of both models in live timings.
4. Advance to B if a patch beats Raptor and both negative controls on development Lua with a rule drop of at most two percentage points. Choose the highest Lua score meeting that constraint, breaking ties toward lower α. If none passes, record the result and stop this experiment before fitting a standalone map.

### B. Remove the donor at inference

1. Fit one rank-32 residual map from Raptor's own normalized nine-cycle pool to the selected patch on Lua training prefixes. Give rule examples a zero-correction target and equal total weight. Keep all parent weights frozen. Apply the map on every task without a task label.
2. Train a second rank-32 adapter on the same prefixes using next-token distribution matching to Prime on Lua and unchanged Raptor on rules. Match parameter count, examples and development selection budget. Track fitting cost for both.
3. Reload Raptor with only the saved adapter. Verify that decoding works without Prime loaded. Score the frozen suites once, including truthiness, numeric loops, local state, four-hop and five-hop breakdowns. Report latency and peak memory.

**Decision.** Require ≥276 Lua pairs and ≥78 long rules in the standalone model. Claim an advantage for spectral transfer only if it also beats the matched logit adapter on Lua at comparable rule retention. Report live-only improvements separately.

**Deliverables** — fitted projections, live control results, standalone adapters if justified, paired transfer and retention counts, and `e3/summary.json`.

## Execution and closeout

1. Build Phase 0 and run a small smoke test on every path before scheduling full jobs. Include one Kestrel optimizer update and checkpoint restore per arm. Use [snapshot-isolated queue jobs](../docs/guides/queue.md) with unique output paths and explicit input checks.
2. Run experiment 1, pilot experiment 2, then run experiment 3. Queue confirmation seeds separately. The Kestrel recipe estimates 16 minutes of training per pilot, about **64 minutes for the four-arm screen** or **192 minutes for all twelve runs**. These estimates exclude added scoring, capture, fitting and experiments 1 and 3. Replace estimates with observed times after the first pilot.
3. Publish `docs/results/spectral_graft_results.md` and a machine-readable audit under `docs/audits/`. For each experiment include the exact comparison, observed effects and uncertainty, failed controls, compute cost, artifact hashes and a decision to adopt, revisit or stop. Preserve negative results and any deviations from this plan.
