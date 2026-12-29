# Mantis-Hive on one Modal H100

The [launcher](../../scripts/modal_hive.py) runs the [100M pilot](../../models/mantis_hive/README.md)
or continues it to 1B using the Linux dependencies in `uv.lock`. Launch from
the repo root. Modal snapshots the selected source files and the local
`data/lua_sft/tokenizer.json` when the app starts.

## First use in a workspace

Check the active Modal profile. Only stage the data in a workspace approved to
hold the training corpus. Skip staging if the pinned volume is already complete.

```sh
uv run modal profile current
uv run python scripts/stage_hive_data.py
uv run modal run scripts/modal_hive.py::check_image
```

Staging uses SSH and rsync to read the files listed in the pinned v3 manifest
from `popos`. It checks each file before uploading, skips previously uploaded
paths, and writes `MANIFEST.json` last. The training worker mounts
`hula-kestrel-v3-2f623c4b` read-only, copies the shards to local scratch and
verifies the hashes again. The image check uses CPU only.

## Start and monitor the pilot

```sh
uv run modal run --detach scripts/modal_hive.py
uv run modal app list
uv run modal app logs <app-id> --follow
```

The first command starts a billable job. It requests exactly one H100, two
physical CPU cores and 16 GiB of host RAM. The timeout is two hours per attempt.
The default run name is `mantis_hive_pilot_100m_h100_v1`. Use a distinct
`--run-name` for an independent pilot. Keep one writer per run directory.

Training uses BF16, four 2,048-position rows per microbatch and custom CUDA
kernels. Before training, the worker compares the PyTorch and CUDA Sinkhorn
outputs and gradients with an FP64 reference on nearly empty rows and columns,
fully underflowed entries and tied maxima. Compilation slows the first update.
Check expert balance and the 6/9/12-cycle validation losses at the end of
warmup, step 92.

## Continue the pilot to 1B total positions

After the default pilot completes, launch the continuation once with

```sh
uv run modal run --detach scripts/modal_hive.py --continue-to-1b
```

The continuation uses one H100 with a six-hour timeout per attempt. It reads
the pilot's raw `ckpt_final.pt` and writes to a separate directory on
`hula-hive-runs` named `/mantis_hive/mantis_hive_continue_1b_h100_v1`.
The 1B budget includes the pilot's 100,007,936 positions. The first new
update is 1,985. After 13,733 additional updates of 65,536 positions, step
15,717 ends at 1,000,013,824 positions.

Hive restores the optimizer, model, router biases, RNG and data cursors.
The loader keeps the full difficulty splits and returns to the base mixture.
Learning rates rise from the pilot's last rates to the original peaks over
about 27M positions. Training uses six cycles until 650M and twelve until
800M. The final 200M use shuffled depths, a fresh EMA and the cooldown mix.
The trainer saves raw checkpoints at step 2,000 and every 1,000 steps after.

## Checkpoints and recovery

Modal periodically persists the runs volume. The wrapper also commits it on exit.
On preemption the worker picks the latest raw checkpoint. Before the first save,
it keeps any interrupted logs separately. A pilot restarts at zero and a
continuation restarts from the completed pilot.

For a stopped run, use the same source snapshot and name to resume manually.
Check for a stopped app first to avoid concurrent writes. An explicit
`--resume` requires a raw checkpoint and will fail if none exists. The trainer
backs up the old logs in a `before-resume-*` directory and resumes the optimizer,
data loader and depth schedule at the saved step.

```sh
uv run modal run --detach scripts/modal_hive.py --resume
```

For the 1B continuation, include both `--continue-to-1b` and `--resume`.

The first H100 pilot failed on update 549. Replaying that batch traced the NaN
to the 4×4 Sinkhorn backward pass. Repeated division by tiny row or column
sums can overflow even in FP32. The CUDA and PyTorch implementations now
carry each probability times its gradient through the backward pass. This
keeps the forward calculation unchanged. Use the corrected kernels when
resuming an older checkpoint.

The Modal launcher enables a numerical retry before the optimizer step. If loss
or gradient norm is nonfinite, the trainer reports the affected parameters
when available and replays the same batch with PyTorch anomaly detection.
It discards those gradients and routing counts, restores the random state, and
tries the entire batch once in FP32 using PyTorch kernels and a dense document
mask. Both precision paths enforce finite gradients. A second failure stops
the run. Successful retries are marked with `fp32_retry` and `diagnostic` in
`metrics.jsonl`. The next batch uses the original BF16 configuration.

Inspect files or retrieve the final EMA checkpoint for evaluation with

```sh
run=mantis_hive_pilot_100m_h100_v1
uv run modal volume ls hula-hive-runs "/mantis_hive/$run"
uv run modal volume get hula-hive-runs "/mantis_hive/$run/summary.json" -
uv run modal volume get hula-hive-runs "/mantis_hive/$run/ckpt_final_ema.pt" "./$run-ema.pt"
```

The raw `ckpt_final.pt` supports recovery. The EMA checkpoint is for evaluation.
The trainer writes `summary.json` after final validation.

## First H100 pilot results

`mantis_hive_pilot_100m_h100_v1` resumed at step 500 with the corrected
Sinkhorn backward pass. It completed all 1,984 updates and 100,007,936
positions with zero FP32 retries. The final row counts matched the
[pilot audit](../audits/mantis50_pilot_v1.json) in all 16 pools.

| Fixed validation cohort | 6 cycles | 9 cycles (primary) | 12 cycles |
| --- | ---: | ---: | ---: |
| Warmup, 3M | 5.0185 | 5.0247 | 5.0415 |
| 20M | 3.3578 | 3.6021 | 3.6638 |
| 30M | 2.8012 | 3.1198 | 3.0795 |
| 65M | 2.4750 | 2.8930 | 2.7159 |
| 80M | 2.5411 | 2.7870 | 2.4227 |
| Final raw, 100M | 2.3367 | 2.3286 | 2.3291 |
| Final EMA, 100M | 2.3378 | 2.3300 | 2.3305 |

With 65,536 positions per update, the median logged training rate was
104,054 positions/s at six cycles and 67,653 at twelve cycles before
cooldown. These rates exclude validation and checkpoint writes. Peak
allocated memory reported after recovery was 12,673 MiB on one H100 80GB.
