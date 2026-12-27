# Mantis-Hive on one Modal H100

The [launcher](../scripts/modal_hive.py) runs the [100M pilot](../models/mantis_hive/README.md)
from the current checkout with the Linux dependencies in `uv.lock`. Launch from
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
kernels. Compilation slows the first update. Check expert balance and the
6/9/12-cycle validation losses at the end of warmup, step 92.

## Checkpoints and recovery

Modal periodically persists the runs volume. The wrapper also commits it on exit.
On preemption the worker picks the latest raw checkpoint. Before the first save,
it keeps any interrupted logs separately and restarts at step zero.

For a stopped run, use the same source snapshot and name to resume manually.
Check for a stopped app first to avoid concurrent writes. An explicit
`--resume` requires a raw checkpoint and will fail if none exists. The trainer
backs up the old logs in a `before-resume-*` directory and resumes the optimizer,
data loader and depth schedule at the saved step.

```sh
uv run modal run --detach scripts/modal_hive.py --resume
```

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
