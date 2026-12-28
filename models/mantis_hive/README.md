# Mantis-Hive pretraining

Hive has **50,331,312 trainable parameters**. It uses four independently weighted Sync blocks, 64 routed experts, a shared expert, four lanes and two causal memories. See the [architecture](../../docs/model_concepts/mantis_hive_concept.md) and [matched data plan](../../MANTIS50_TRAINING_PLAN.md). The GPU checks discard their weights. They measure feasibility and do not evaluate a trained model.

## Run the pilot

For a single H100, see the [Modal launch and recovery guide](../../docs/modal_hive.md).
It also covers continuing the completed pilot to 1B total positions from the
raw checkpoint in a separate run directory.

Use the snapshot queue on the Mac. The training desktop holds the audited v3 shards and tokenizer. The first three commands run local tests and check the queue without submitting a run.

```sh
.venv/bin/python -m pytest -q models/mantis_hive/tests tests/test_mantis50_data.py
.venv/bin/hula-q doctor --json
.venv/bin/hula-q submit queues/mantis_hive_pilot_100m.yaml --submitted-by agent --dry-run --json
```

The following command **starts the 100M pilot**. It uses one GPU and writes to `runs/mantis_hive/mantis_hive_pilot_100m_v1/` on the desktop.

```sh
.venv/bin/hula-q submit queues/mantis_hive_pilot_100m.yaml --submitted-by agent --json
```

The [2B launch file](../../queues/mantis_hive_full_2b.yaml) is a separate, fresh run. It starts at the beginning of the same shuffled pools, with a new warmup and growth schedule. Queue it separately after reviewing the pilot. Keep the runs separate when counting unique training examples.

| Recipe | Pilot | Full |
| --- | ---: | ---: |
| Optimizer updates | 1,984 | 39,674 |
| Scheduled positions | 100,007,936 | 2,000,027,648 |
| Warmup ends | 3M | 60M |
| Switch easy reasoning splits to full | 20M | 400M |
| Double batch to 65,536 positions | 30,015,488 | 600,047,616 |
| Grow from 6 cycles to 12 | 65M | 1.3B |
| Start cooldown and EMA | 80M | 1.6B |
| Periodic raw checkpoint interval | 250 steps | 2,000 steps |

The [shared trainer](../mantis50/training.py) checks the manifest and tokenizer hashes and plans every physical pool before allocating the model. It samples `mantis50_v1` with seed 1729. No split wraps. At four 2,048-position rows per microbatch, a step accumulates four microbatches before the ramp and eight after it. The loss uses a global sum of role weights for cross-entropy and a global valid-token count for the 0.0001 logit penalty. Masked targets do not vote in expert balancing.

The optimizer follows Turbo's Muon and AdamW defaults. Peak rates are 0.003 and 0.0004, with a 0.7 multiplier on core Muon weights. Clip the global gradient norm at 1. Cooldown shuffles 6, 9 and 12 cycles in a 30/40/30 split and maintains a 0.995 EMA. The model uses BF16 autocast, FP32 parameters and the CUDA lane and comparison kernels. Both launches use four rows per microbatch with activation checkpointing off. Use `--grad-ckpt` on a more constrained GPU. File checkpoints are independent of this setting.

## Review and recover a run

- `config.json` records the model, recipe, hashes, row budgets and starting step. `metrics.jsonl` tracks weighted and unweighted loss, throughput, gradient norm, expert utilization and GPU memory.
- `evals.jsonl` separates quick checks from the full fixed cohort. Compare per-domain losses at 6, 9 and 12 cycles. The primary loss is at 9 cycles. OpenFrontier is recorded separately with zero aggregate weight.
- `ckpt_stable.pt` captures the last state before cooldown. `ckpt_step_*.pt` and `ckpt_final.pt` also contain the raw model, optimizer, curriculum, loader, depth cursor, RNG states and active EMA. Use `ckpt_final_ema.pt` for evaluation. A completed run has a `summary.json`.
- For a trusted raw checkpoint, resume with the same run name to recover interrupted work or a fresh name to branch. Resume inherits the training settings. A run lock protects existing output, and recovery verifies the schedule, dataset, sampler and step before continuing.

Example for the command field of a recovery job, using the same code snapshot and shared runs directory on the desktop.

```sh
python -m models.mantis_hive.train --run-name mantis_hive_pilot_100m_v1 \
  --resume-from runs/mantis_hive/mantis_hive_pilot_100m_v1/ckpt_step_500.pt
```

## Post-training on Pop!_OS

The [Hive post-training queue](../../queues/mantis_hive_1b_stage2_m5.yaml) uses the raw 1B checkpoint from the [Prime and Hive comparison](../../docs/mantis_prime_vs_hive_1b.md). The input is `runs/mantis_hive/mantis_hive_continue_1b_h100_v1/ckpt_final.pt` on the desktop. Both stages use the local GPU and write separate directories under `runs/mantis_hive/`.

1. `mantis_hive_1b_stage2_pathA_v1` runs the same 10,000 Loop Fuel updates as Prime with three reasoning batches and one replay batch per update. Monitor `metrics.jsonl` and `evals.jsonl`. The zero-cycle control recomputes its prefix without a cache because Hive publishes its second memory at cycle three.
2. After Path A succeeds, `mantis_hive_1b_m5_align_sft_v1` starts from its `ckpt_final_ema.pt` and runs one epoch on 6,600 M5 examples. Both stages save raw and averaged final weights.

## Model interface

`load_model_from_ckpt` recognizes `mantis_hive`. Default evaluation uses nine cycles. For a single document, `model.generate_asymmetric(prompt_ids, max_new_tokens=32)` runs the prefix through cycle three, then processes the last prompt token and subsequent predictions at the requested depth. A seven-bank BF16 cache costs 14 MiB at batch one and length 2,048. Set `cache.seq_len = 0` between independent prompts. A depth below three requires an uncached call.

For controls, `MantisHiveModelConfig.memory_mode` selects normal alternation (`hive`), all reads from the original memory (`original`), diagonal snapshot reads (`self`) or a second projection of the Sync output (`sync`). The `sync` control needs its own training run with `--memory-mode sync` and a distinct run name. Rebuild the prompt cache when an intervention changes any of the first three cycles.

## GPU check

The [preflight job](../../queues/mantis_hive_preflight.yaml) verifies both data budgets and exercises complete 32,768-position updates at each depth with EMA present, a short validation sample, causal isolation, and 128-token generation at prompt lengths 512 and 1,920. Its peak-rate updates deliberately skip warmup. For another measurement, give the output argument and queue artifact the same unused filename.

The [initial eager run](../../docs/audits/mantis_hive_preflight_eager_v1.json) on the 16 GB RTX 5070 Ti passed both microbatch sizes. At twelve cycles, four rows used 7,319 MiB allocated and 7,478 MiB reserved at 7,555 positions/s. Two rows used 4,170 MiB allocated and 4,336 MiB reserved at 6,800 positions/s. Unfused attention materialized the score matrix. The first timed step also included kernel builds.

The [compiled FlexAttention comparison](../../docs/audits/mantis_hive_preflight_fused_v1.json) used an extra six-cycle update for kernel warmup. These are single-update measurements on the RTX 5070 Ti, excluding validation, data loading and file writes. Each trial used the same starting weights and rows. All four finished, and both new projections received gradients.

| Rows per microbatch | Activation checkpointing | C6 positions/s | C9 positions/s | C12 positions/s | C12 allocated / reserved MiB |
| ---: | --- | ---: | ---: | ---: | ---: |
| **4** | **Off** | **55,129** | **43,432** | **35,303** | **12,650 / 12,818** |
| 2 | Off | 50,641 | 39,682 | 32,417 | 7,074 / 7,204 |
| 4 | On | 45,485 | 36,031 | 29,056 | 5,184 / 5,312 |
| 2 | On | 42,213 | 32,463 | 25,828 | 3,050 / 3,190 |

The compiled check also passed packed-document and future-token isolation. Cached generation at nine cycles reached about 159 tokens/s after the first token. The 512 and 1,920 token prompts took 19.5 and 14.3 ms to the first token in single samples. Repeat these measurements on trained weights before drawing latency conclusions.

**Watch expert balance during warmup.** The stress test started immediately at the peak learning rates. By its fourth update, the busiest expert took 43.7% of the two routing selections per position and cycle in the selected configuration. The pilot ramps the rates over 3M positions. Inspect `load_max`, `load_entropy`, gradient norm and per-domain validation at that boundary before committing to 2B. The first ten updates log routing statistics individually.
