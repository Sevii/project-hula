# Mantis-Prime pretraining

Prime is the **50,068,592-parameter** baseline for [Raptor](../mantis_raptor/README.md) and [Hive](../mantis_hive/README.md). It gives each of four Sync passes independent weights, builds a single causal memory and runs two gears per cycle. Gear A selects two of 64 experts plus one shared expert. Gear B compares four lanes and writes a signed update. The [design](../../docs/model_concepts/mantis_prime_concept.md) gives the parameter breakdown and the reasoning experiments.

## Launch the 100M pilot

Run the following checks from the repository root on the Mac. They leave the training queue unchanged.

```sh
.venv/bin/python -m pytest -q models/mantis_prime/tests tests/test_mantis50_data.py
.venv/bin/hula-q doctor --json
.venv/bin/hula-q submit queues/mantis_prime_pilot_100m.yaml --submitted-by agent --dry-run --json
```

This command **starts the pilot** from a snapshot on the training desktop.

```sh
.venv/bin/hula-q submit queues/mantis_prime_pilot_100m.yaml --submitted-by agent --json
```

| Job | Positions | Updates | Raw checkpoint interval | Purpose |
| --- | ---: | ---: | ---: | --- |
| [Pilot](../../queues/mantis_prime_pilot_100m.yaml) | 100,007,936 | 1,984 | 250 | Standard top-2 baseline |
| [Top-4 pilot](../../queues/mantis_prime_top4_pilot_100m.yaml) | 100,007,936 | 1,984 | 250 | Match Raptor's active arithmetic with a single router |
| [1B continuation](../../queues/mantis_prime_continue_1b.yaml) | 1,000,013,824 | 15,717 | 1,000 | Extend the top-2 pilot by 13,733 updates |
| [Full run](../../queues/mantis_prime_full_2b.yaml) | 2,000,027,648 | 39,674 | 2,000 | Fresh top-2 initialization after pilot review |

The [shared schedule](../../MANTIS50_TRAINING_PLAN.md) uses seed 1729, the pinned v3 shards and tokenizer, context 2,048, BF16 autocast and Muon with AdamW for the embedding, norms, router and controllers. The global batch grows from 32,768 to 65,536 positions. The pilot runs six cycles until 65M positions, twelve until 80M, then shuffles 6/9/12 exits in a 30/40/30 ratio during cooldown. Evaluate at nine cycles by default.

### Continue the completed pilot to 1B

The [continuation job](../../queues/mantis_prime_continue_1b.yaml) uses `--continue-from-pilot` with the raw `ckpt_final.pt`. It writes to a separate run directory. The totals above include the pilot. The trainer verifies the original schedule and data quotas through update 1,984, then restores the weights, optimizer, router bias, RNG and stream cursors. It keeps the 65,536-position batch and full difficulty splits.

The first new update uses the pilot's last learning rates. Both rates rise linearly to their original peaks over 3% of the remaining positions (about 27M). Training returns to the base mixture and six cycles, switches to twelve at 650M, then starts a new EMA, cooldown mixture and shuffled 6/9/12 depths at 800M. The pilot's own cooldown remains in the training history. Account for it when comparing against fresh runs.

Use `--resume-from` with a raw checkpoint from the continuation for subsequent recovery. The first recovery file is `ckpt_step_2000.pt`, sixteen updates into the extension.

The [1B benchmark report](../../docs/mantis_prime_1b_benchmarks.md) compares raw Prime and Turbo at six, nine and twelve cycles. The [evaluation queue](../../queues/mantis_prime_1b_benchmarks.yaml) reproduces the depth sweep, shared validation, paired Lua tests and nine-cycle math, logic and Lua pilot.

### Post-training and supervised fine-tuning

The [Prime post-training results and recommendations](../../docs/mantis_prime_1b_posttraining_results.md) follow the model from the 1B base through Loop Fuel and M5. They include the training-time probes, comparisons with Hive and Turbo, and the proposed M5.1 experiment.

The [two-stage queue](../../queues/mantis_prime_1b_stage2_m5.yaml) starts from the raw 1B checkpoint used for the [Prime and Hive comparison](../../docs/mantis_prime_vs_hive_1b.md). Both stages write to separate directories under `runs/mantis_prime/`.

1. `mantis_prime_1b_stage2_pathA_v1` runs 10,000 Loop Fuel Path A updates with three 20-row reasoning batches and one replay batch per update. It uses custom kernels and eager model execution. Batches over 6,144 padded positions split into smaller backward passes with the original loss denominators. Phase checkpoints are saved at steps 2,500, 5,000 and 7,500.
2. `mantis_prime_1b_m5_align_sft_v1` starts after the first job succeeds. It initializes from the Path A `ckpt_final_ema.pt` and runs one epoch of M5 plain-prompt SFT on 6,600 examples at nine or twelve cycles. The batch size is 16 and the peak learning rate is 3e-5.

Each stage produces `ckpt_final.pt` and `ckpt_final_ema.pt`. Path A logs step metrics in `metrics.jsonl` and evaluations in `evals.jsonl`. M5 reports progress in the queue log.

### Recovery

The pilot writes to `runs/mantis_prime/mantis_prime_pilot_100m_v1/` on the desktop. To resume in the same directory, use a trusted raw checkpoint in a recovery job. A fresh run name branches from that checkpoint.

```sh
python -m models.mantis_prime.train --run-name mantis_prime_pilot_100m_v1 \
  --resume-from runs/mantis_prime/mantis_prime_pilot_100m_v1/ckpt_step_500.pt
```

Resume inherits the architecture, data, kernels and schedule. The [trainer](../mantis50/training.py) checks the manifest and available rows, saves the pre-cooldown state to `ckpt_stable.pt` and preserves the optimizer, router bias, loader, RNG, depth cursor and EMA in the raw final checkpoint. Use `ckpt_final_ema.pt` for evaluation only.

### Capacity controls

On a fresh pilot use a unique run name and add one of these options to the training command. The tied control still executes four passes and keeps four separate Sync cache banks.

| Options | Stored parameters | Change |
| --- | ---: | --- |
| Default | 50,068,592 | Independent Sync and top-2 of 64 |
| `--tie-sync` | 40,627,952 | Reuse a single Sync block |
| `--n-routed-experts 32` | 37,452,912 | Halve the routed bank |
| Both options | 28,012,272 | Retain the wider dense layers |
| `--top-k 4` | 50,068,592 | Increase active routed experts from two to four |

## GPU readiness

The [preflight](../../queues/mantis_prime_preflight.yaml) discarded weights after each trial. The [RTX 5070 Ti report](../../docs/audits/mantis_prime_preflight_v1.json) measures one 32,768-position update per depth after a kernel warmup, with EMA and optimizer buffers resident. Throughput excludes data loading, validation and checkpoint writes.

| Experts selected | Rows per microbatch | Activation checkpointing | C6 positions/s | C9 positions/s | C12 positions/s | C12 allocated / reserved MiB |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| **2** | **4** | **Off** | **56,625** | **44,698** | **36,130** | **12,430 / 12,598** |
| 2 | 2 | Off | 52,139 | 40,570 | 32,924 | 6,957 / 7,090 |
| 2 | 4 | On | 46,924 | 37,051 | 29,517 | 4,962 / 5,086 |
| 2 | 2 | On | 43,289 | 33,081 | 26,235 | 2,938 / 3,074 |
| 4 | 4 | Off | 53,186 | 41,303 | 33,187 | 13,782 / 13,946 |

Four rows without activation checkpointing gave the highest measured throughput at every depth for both routing settings. For a new run with less free memory, `--micro-batch-size 2` preserves the global batch and adjacent example pairs. Recovery checkpoints remain enabled in both configurations.

### Inference

Use zero cycles for the prefix and run the requested depth on the last prompt token and each generated token. Reset the cache between documents. Six BF16 cache banks occupy 12 MiB at batch one and length 2,048. The fused top-2 kernel differed from the Torch reference by 0.50% in relative output norm with expert IDs 32 and 63. Top-4 uses the general dispatch path. CPU tests independently check the four selected experts and cached predictions at 0, 6, 9 and 12 cycles.

| Routing | Prompt tokens | Time to first token including prefill | Subsequent tokens/s | Max cached vs full logit error |
| --- | ---: | ---: | ---: | ---: |
| Top-2 | 512 | 14.36 ms | 166.6 | 0.015625 |
| Top-2 | 1,920 | 8.95 ms | 166.8 | 0.0078125 |
| Top-4 | 512 | 9.81 ms | 138.2 | 0.015625 |
| Top-4 | 1,920 | 10.24 ms | 137.6 | 0.015625 |

These are single samples at nine cycles. First-token times include setup variability. Each steady decode measurement covers 127 tokens.

### Monitor routing

**Expert use remained uneven through normal warmup.** A separate [warmup check](../../queues/mantis_prime_warmup_check.yaml) used the standard top-2 pilot settings through the first peak-rate update. All [93 updates](../../docs/audits/mantis_prime_warmup_check_v1.json) had finite loss and gradient norms. The busiest expert received 7.0% of assignments at step four. Across the final ten updates, the largest share averaged 26.7% and an average of 9.3 out of 64 experts received no assignments per update. These counts do not establish that the same experts went unused throughout.

Keep the matched pilot settings for the first comparison. Review concentration after warmup and at the cycle change before committing to the full run. If the imbalance persists, compare a separate pilot with a stronger balancing update and check held-out loss and execution accuracy.

The four-update stress test applied peak learning rates immediately. On update four at twelve cycles the busiest expert took 42.6% of assignments with top-2 and 23.5% with top-4. The stress test uses a different depth and learning-rate schedule from the pilot.

Inspect `load_entropy`, `load_max`, `load_min` and `inactive_experts` in `metrics.jsonl`, especially at the depth change. Full validations in `evals.jsonl` report domain losses at 6, 9 and 12 cycles. On a fixed validation batch, `routing.by_cycle` contains each expert's assignment count, Gear A expert output RMS and Gear B lane update RMS for all twelve cycles. Confirm that counts sum to the valid position count times the number of selections per cycle.

To rerun a readiness job, give its artifact and output argument a fresh matching filename. The checks save metrics only.
