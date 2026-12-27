# Kestrel-25M

Kestrel has 25,210,552 parameters. The [v3 pilot](../../queues/kestrel25_pilot_100m_v3.yaml) and [1B run](../../queues/kestrel25_1b_v3.yaml) each train from scratch. The [v2 audit](../../docs/audits/kestrel25_1b_pretraining.md) describes the historical baseline.

## V2 post-training

The [Loop Fuel and M5 queue](../../queues/kestrel25_stage2_m5.yaml) starts from the [completed v2 run](../../docs/kestrel25_1b_v2_results.md) at `runs/kestrel25/kestrel25_1B_v2/ckpt_final_ema.pt`. Both jobs use the custom FiLM and SwiGLU kernel.

1. **Loop Fuel** runs 10,000 Path A updates on `release_v1`. Each update averages three Loop Fuel microbatches and one replay microbatch. Trace removal begins after step 2,500. At step 7,500 the trainer starts EMA and switches to direct answers with occasional one-step hints. Word math keeps its compact traces. Validation runs every 2,000 updates, at phase boundaries and on both final checkpoints. The queue uses `--train-only` to skip the separate release scoring pass.
2. **M5 SFT** starts on success from `kestrel25_1B_v2_stage2_pathA_static/ckpt_final_ema.pt`. It trains on completions and EOS for one epoch of `m5_sft_v1` at R12 or R16 with peak LR `3e-5`. It checks that the router balance bias stays frozen. The final model is `runs/kestrel25/kestrel25_1B_v2_m5_align_sft/ckpt_final_ema.pt`.

## V3 pretraining

Use `--mix v3_1b` (the Kestrel default) for a new run. V1 and v2 remain available for reproducing existing experiments. Only v3 selects cumulative sampling, the single-pass limit, cleaned validation and token-based checks. The data root on popos is `~/Projects/hula_shards/shards_8k_kestrel_v3`.

### Data and verification

The [full CPU replay](../../docs/audits/kestrel25_v3_replay.json) drew 488,288 rows over 19,837 updates, totaling 1,000,013,824 positions and 986,593,676 valid targets. It matched the preflight allocation across all 16 pools without wrapping. The [sampler](../../shared/data.py) carries fractional row balances across updates and transitions and charges each adjacent twin pair two rows. Use even training microbatches. Both the preflight and the loader reject reuse beyond one shuffled pass per physical split. This limit counts rows. Different source documents can still contain similar text.

| Pool | V3 rows drawn | Available |
| --- | ---: | ---: |
| Lua OSS | 6,836 | 7,153 |
| Easy paired Lua | 2,930 | 5,912 |
| Full paired Lua | 12,206 | 25,774 |
| Easy ProntoQA | 8,790 | 10,622 |
| Full ProntoQA | 36,132 | 43,172 |
| OpenFrontier | 5,858 | 34,062 |

The [expansion job](../../queues/kestrel25_v3_expand.yaml) generated 130,000 reserved easy ProntoQA pairs and 458,000 disjoint full pairs. The easy set has 16,000 one-hop, 90,000 two-hop and 24,000 three-hop pairs. Lua programs are deduplicated across splits, frames and pair sides, with 9,000 samples checked in WASM. The trace packer retains 5,382 overlength OpenFrontier examples. Consecutive windows share one lookahead token, train each target once and use EOS only at the real end. Attention resets at each window and windows shuffle separately.

The [cleanup job](../../queues/kestrel25_v3_clean.yaml) checks complete tokenized documents across domains and shards. It removes exact train matches and repeat validation documents, dropping the whole affected packed block and its twin if needed. The [audit job](../../queues/kestrel25_v3_audit.yaml) found zero exact matches of 16 or more tokens in the new pools. Near-duplicates and semantic overlap remain possible. A manifest pins the tokenizer, split file hashes and 48 distinct validation rows per domain. Training startup, recovery and standalone evaluation verify it. Existing training pools use symlinks, so keep both the original pool and `~/Projects/hula_shards/kestrel_v3_train` intact.

All three data jobs have completed on popos. To provision another host with the same source assets and Rust release binaries, submit expansion, cleanup and audit in that order. Wait for the prior artifact before submitting each job. Use fresh paths when changing a dataset. The builders refuse to replace published directories.

### Validation and recovery

Full checks on the 1B schedule run at 30, 100, 200, 300, 400, 500, 600, 650, 700, 800, 900 and 1,000M positions. The 100M pilot uses 3, 20, 30, 65, 80 and 100M. Between checks the trainer evaluates R12 on eight fixed rows per domain, with an extra R8/R16 probe after growth. Quick losses have separate metric names. OpenFrontier has a separate loss and zero aggregate weight. The validation cohort changed, so rescore older models on a common cohort before comparing scores. Final raw and EMA evaluation include interventions.

The trainer saves a raw recovery state every 2,000 updates (1,000 on the pilot), at the stable boundary and before final evaluation. Use the latest trusted raw checkpoint. A same-directory resume backs up the previous logs and removes stale entries after the restored step. A fresh `--run-name` branches without modifying the old run. Completed runs reject in-place continuation. Use the EMA export for inference. Old v2 periodic and stable saves with complete loader and RNG state remain usable under v2.

```sh
.venv/bin/hula-q add --name kestrel25_v3_resume --group gpu --est-min 120 --json \
  --run-dir runs/kestrel25/kestrel25_1B_v3 \
  --artifact runs/kestrel25/kestrel25_1B_v3/summary.json \
  -- python -m models.kestrel25.train \
  --resume-from runs/kestrel25/kestrel25_1B_v3/ckpt_step_10000.pt
```

The example assumes a failed job and an existing step-10,000 checkpoint. Replace the path with the latest recovery state. A separate recovery job does not retarget old downstream queue dependencies. After recovery, resubmitting the original manifest skips completed artifacts and schedules missing evaluations.

## Fused conditioning

The [CUDA kernel](kernels/custom/film_swiglu/film_swiglu.cu) reads the two halves of a 1,024-wide projection directly using their row strides. Each warp handles one 64-channel group. It normalizes the gate, scores four specialists, mixes their codes and applies FiLM and SwiGLU. The backward pass recomputes those intermediates. Both passes launch on the current PyTorch CUDA stream.

The [reference](kernels/reference.py) uses FP32 intermediates for conditioning and casts once at the output. The original model path rounds some intermediates earlier. Freezing the first mixture or collecting diagnostics requires that original path because the fused op only returns activations. The disabled and uniform modes have no gradient through the specialist prior.

## RTX 5070 Ti results

The isolated compiled BF16 forward and backward benchmark at 8,192 rows took 556.8 µs with fusion and 1,672.7 µs with the compiled reference. The R=12 model check produced identical greedy choices and a maximum absolute logit difference of 0.015625. Compute Sanitizer reported zero memory errors.

With the same seed and synthetic batches, the largest absolute loss difference across ten compiled R=8 Muon warmup updates was 0.0000281. Only the FiLM backend changed between those runs. The mixed-precision backward check and CUDA Graph replay with changing inputs also passed.

The table compares separate Kestrel benchmark runs on popos, queue jobs 45 and 65. Training used Muon, a microbatch of four sequences of length 2,048, 65,536 tokens per update and no activation checkpointing. Decode used R=12 at a fixed cache position of 511.

| Measurement | Earlier Kestrel | Fused Kestrel |
| --- | ---: | ---: |
| R=12 training, tokens/s | 119,742 | 127,576 |
| R=16 training, tokens/s | 101,034 | 108,499 |
| R=16 peak reserved, GiB | 7.80 | 7.22 |
| B=1 CUDA Graph decode, ms/token | 2.356 | 2.093 |
| B=32 eager decode, tokens/s | 3,522 | 4,255 |

## Reproduction

Use the [queue guide](../../docs/queue.md) for snapshot and artifact handling. Existing summaries cause the queue to skip completed jobs. When testing changed kernel code, use fresh artifact paths or explicitly rerun verification with `--force` after checking for active jobs.

```sh
.venv/bin/hula-q doctor --json
.venv/bin/hula-q submit queues/kestrel25_kernel_verify.yaml --json
.venv/bin/hula-q status --json
```

Check parity, memcheck and the R=16 memory result before training. The training manifest queues the EMA depth sweep, interventions and Math/Lua pilot after the corresponding upstream artifacts exist.

```sh
.venv/bin/hula-q submit queues/kestrel25_1b_v3.yaml --dry-run --json
.venv/bin/hula-q submit queues/kestrel25_1b_v3.yaml --json
```

The trainer writes to `runs/kestrel25/kestrel25_1B_v3/` on popos. The console prints weighted cross-entropy. The dashboard uses unweighted training cross-entropy and the R=12 validation loss. The target checkpoint is `ckpt_final_ema.pt`.
