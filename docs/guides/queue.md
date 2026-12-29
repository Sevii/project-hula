# Project Hula Job Queue (`hula-q` + `pueue`)

Queue GPU training, evaluation, and CPU data-prep jobs on `popos` (RTX 5070 Ti) from your Mac—for both humans and coding agents—without risking concurrent GPU jobs, desktop sleep, or mid-run `rsync` mutations.

## One-Time `popos` Setup

Install `pueue`, configure the `gpu` (`parallel=1`) and `cpu` (`parallel=2`) groups, and register user `systemd` services (`pueued.service` + `hula-dashboard.service`):

```bash
ssh popos 'bash -s' < scripts/setup_popos_queue.sh
```

> If an older manual `nohup` dashboard is already listening on port `8787`, the script leaves it untouched and prints the cutover command. You can also pass `--skip-dashboard-start` explicitly.

Verify health from your Mac:

```bash
uv run hula-q doctor
```

---

## Core Concepts

- **Two resource lanes (`pueue` groups):**
  - `gpu` (`parallel=1`): training, eval, bench, X-Ray inspection, post-training. Also guarded by `runs/.gpu_queue.lock`.
  - `cpu` (`parallel=2`): shard packing (`prepare_*_data.py`), corpus builds, Rust `hula-pack` / `hula-synth`, checks.
- **Snapshot isolation (default):** `hula-q submit` and `hula-q add` sync your Mac workspace into `popos:~/Projects/hula_snapshots/.latest/` and hardlink-clone an immutable `~/Projects/hula_snapshots/<batch_id>/` (with `runs`, `data`, `.venv`, `target`, and `secrets.env` symlinked to `~/Projects/hula/`). Subsequent edits or `sync_to_popos.sh` runs never mutate queued or active jobs.
  - Opt out with `--no-sync` (run directly in `~/Projects/hula`) or `--sync-live` (run `scripts/sync_to_popos.sh` first).
- **Immediate start (default):** Submitted jobs start executing as soon as their lane and dependencies are ready. Pass `--paused` if you want to stash a job/batch for manual start later.
- **Artifact idempotency & verification:** If `artifact` already exists and is non-empty (and `--force` is not passed), the job is skipped cleanly. If a job exits `0` without producing its declared `artifact`, it is marked failed (`rc=2`) so downstream `--after` jobs do not run on missing outputs.
- **Sleep inhibition:** Every job runs under `systemd-inhibit --what=sleep` on `popos`.

---

## Common Commands (Mac → `popos`)

```bash
# Check SSH, pueued, dashboard, GPU, disk, and .venv
uv run hula-q doctor --json

# Preview a YAML batch (checks remote paths, free disk, existing artifacts, duplicates)
uv run hula-q submit queues/examples/smoke_test.yaml --dry-run

# Submit a YAML batch (creates snapshot + starts immediately)
uv run hula-q submit queues/examples/smoke_test.yaml --json

# Enqueue a single ad-hoc job
uv run hula-q add \
  --name mantis_bench \
  --group gpu \
  --est-min 2 \
  -- python -m models.mantis_turbo.bench --mode train --cycles 12 --kernels custom

# Chain a follow-up job after an existing task ID or job name
uv run hula-q add \
  --name mantis_eval \
  --group gpu \
  --after mantis_pilot_100M \
  --run-dir runs/mantis_turbo/pilot_mantis_ordered_100M \
  --artifact runs/mantis_turbo/pilot_mantis_ordered_100M/eval_summary.json \
  -- python -m models.mantis_turbo.eval --ckpt runs/mantis_turbo/pilot_mantis_ordered_100M/ckpt_final.pt

# Inspect queue status, GPU telemetry, and linked training step/loss/ETA
uv run hula-q status
uv run hula-q status --json

# Inspect or follow stdout/stderr logs
uv run hula-q logs 12 --tail 100
uv run hula-q logs mantis_pilot_100M --follow

# Control queue groups or individual tasks
uv run hula-q pause gpu          # finishes current GPU job, holds queued ones
uv run hula-q resume gpu         # resumes GPU group
uv run hula-q resume 12          # enqueues a stashed (--paused) task
uv run hula-q cancel 12          # kills running or removes queued task
uv run hula-q restart 12         # restarts failed/finished task in-place

# Clean old unreferenced snapshots (>7 days)
uv run hula-q gc --days 7 --dry-run
uv run hula-q gc --days 7 --clean-tasks
```

---

## Agent Runbook

When a coding agent on Mac queues work on `popos`:

1. Always pass `--json` to parse structured responses reliably.
2. Set `HULA_SUBMITTED_BY=agent` (or pass `--submitted-by agent`) so the Dashboard clearly labels agent-submitted jobs.
3. Run preflight first (`hula-q doctor --json`, then `hula-q submit <file> --dry-run --json`) before submitting multi-hour runs.
4. Always provide `artifact` and (for training runs) `run_dir` so duplicate submissions are blocked and the Dashboard links the queue task directly to live training curves.
5. Do not block waiting on multi-hour runs—return the submitted `pueue_id` list and check progress later via `hula-q status --json` and `hula-q logs <id> --tail 100 --json`.

---

## Dashboard (SSH Tunnel)

Check the dashboard service and open the SSH tunnel to `http://localhost:8787`:

```bash
uv run hula-q dashboard status
ssh -N -L 8787:127.0.0.1:8787 popos
```

**Runs** opens on active work. When the queue is idle it shows one recent run with telemetry. Expand **Run history** to browse older runs, or search across the full history. Selecting a run turns off **Follow live** until you turn it back on.

- Choose **Post-training** to see SFT, diagnostics, RLOO, probes, iCoT and Loop Fuel. Use the filter button to narrow the list by model, method or state. Jobs submitted through the queue can appear before the first step.
- RLOO opens on mean reward. SFT shows supervised token counts and throughput. Probes show their saved results. A final checkpoint can establish completion even if step metrics were never written.
- Use **Compare** to select additional curves. **Run details** contains configuration and saved summaries. Diagnostics and evaluations appear when the run has logged them.
- Open the host menu in the header for GPU, memory, disk and queue estimates. The **Queue** tab has CPU and GPU lanes, job dependencies, logs and job controls. **X-Ray** opens the model inspector and side-by-side report comparison.
