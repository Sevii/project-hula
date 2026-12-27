# Kestrel-25M

Kestrel has 25,210,552 parameters. The [1B run](../../queues/kestrel25_1b_v2.yaml) trains from scratch for one billion tokens on the v2 mix. The earlier 100M pilot is a separate run.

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
.venv/bin/hula-q submit queues/kestrel25_1b_v2.yaml --dry-run --json
.venv/bin/hula-q submit queues/kestrel25_1b_v2.yaml --json
```

The trainer writes to `runs/kestrel25/kestrel25_1B_v2/` on popos. The console prints weighted cross-entropy. The dashboard uses unweighted training cross-entropy and the R=12 validation loss. The target checkpoint is `ckpt_final_ema.pt`.
