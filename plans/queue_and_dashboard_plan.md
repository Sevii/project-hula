# Plan: `pueue` + `hula-q` Job Queue & Integrated Dashboard

## 1. Goals & Locked Decisions

1. **Reliable unattended execution on `popos`** (Pop!_OS 22.04, RTX 5070 Ti 16 GB, Ryzen 9 9950X, 64 GB RAM):
   - Never double-book the GPU (`gpu` lane: `parallel=1`), while allowing CPU/IO data prep (`cpu` lane: `parallel=2`) to run concurrently.
   - Survive SSH disconnects, prevent desktop auto-suspend during active jobs, and support live pause/resume/cancel/restart.
   - **Snapshot isolation by default (`--snapshot`):** Protect queued and running overnight jobs from subsequent code edits or `sync_to_popos.sh` (`rsync --delete`) runs.
2. **Agent-first ergonomics from Mac:**
   - Coding agents (and humans) on Mac can preflight, snapshot-sync, submit single jobs or YAML DAG batches, inspect status, and tail logs via one deterministic CLI (`hula-q`) with `--json` output on every subcommand.
   - **Immediate execution by default:** Agent and human submissions start running immediately without requiring manual approval (`--paused` remains available as an opt-in flag when staging manually).
   - Built-in safety rails: preflight validation, duplicate in-flight artifact guard, idempotent skip-if-done, and post-run artifact verification.
3. **Integrated, maintainable Dashboard (over existing SSH tunnel):**
   - Keep the current **`127.0.0.1:8787` + SSH tunnel** (`ssh -N -L 8787:127.0.0.1:8787 popos`) access model—no external webhooks, push notifications, or public/Tailscale bind required.
   - Refactor the monolithic 1,180-line `shared/dashboard.py` into a modular `shared/dashboard/` package with real static HTML/CSS/JS files (preserving zero CDN / zero Node build step).
   - Add a **Queue** view with live GPU/CPU host telemetry, job dependency status, overnight ETA rollup, live log drawer, safe pause/resume/cancel/restart controls, and direct Job ↔ Run deep links.
   - Generalize the **Runs** view beyond Loop30 so Mantis-Turbo, Trapdoor-24M, Gecko-50M, Shrew-16M, and future models work first-class.

---

## 2. System Architecture

```mermaid
flowchart LR
    subgraph Mac["Mac (Human & Coding Agents)"]
        CLI["hula-q CLI (--json)"]
        YAML["queues/*.yaml"]
        Browser["Browser (localhost:8787 via SSH tunnel)"]
        YAML --> CLI
    end

    subgraph PopOS["popos Desktop (RTX 5070 Ti, systemd --user linger)"]
        Snap["~/Projects/hula_snapshots/<batch_id>/ (hardlinked src, shared .venv/runs/data)"]
        Pueue["pueued.service (gpu:1, cpu:2)"]
        Runner["shared.queue.runner (systemd-inhibit + artifact guard + meta)"]
        Meta["runs/queue/meta/<job_uid>.json"]
        Runs["runs/<arch>/<run>/ (config/metrics/evals)"]
        Dash["hula-dashboard.service (shared.dashboard 127.0.0.1:8787)"]

        Pueue --> Runner
        Runner --> Snap
        Runner --> Meta
        Runner --> Runs
        Dash --> Pueue
        Dash --> Meta
        Dash --> Runs
    end

    CLI -- "SSH + rsync snapshot" --> Snap
    CLI -- "SSH pueue add / status / log" --> Pueue
    Browser -- "ssh -N -L 8787:127.0.0.1:8787 popos" --> Dash
```

### Why `pueue` + thin wrapper (instead of a custom daemon)?
- `pueued` is a battle-tested Rust daemon that handles process groups, clean `SIGTERM`/`SIGKILL` tree termination, group concurrency limits, `--after` DAGs, pause/resume, persistent state across restarts, and per-job log capture.
- `shared/queue/` stays compact (~400–500 LOC across CLI, manifest parser, snapshot sync, and remote job wrapper) and owns Hula's ML-specific needs: preflight checks, artifact idempotency, snapshot isolation, GPU telemetry, and Run ↔ Job linkage.

---

## 3. Core Components

### A. `popos` Host Services (`systemd --user`)
Enable user lingering (`loginctl enable-linger $USER`) so services start on boot and stay alive across SSH disconnects:

1. **`pueued.service`** — `pueue` daemon with:
   - `gpu` group: `parallel = 1` (training, eval, bench, X-Ray inspection, post-training).
   - `cpu` group: `parallel = 2` (shard packing, corpus builds, Rust `hula-pack`/`hula-synth`, SFT checks).
2. **`hula-dashboard.service`** — keeps `uv run python -m shared.dashboard --runs-dir runs --host 127.0.0.1 --port 8787` always running (replacing manual `nohup ... &` launches), with `Restart=on-failure`.

Setup is automated via an idempotent `scripts/setup_popos_queue.sh` script.

---

### B. Snapshot Isolation (Default for `submit`, Opt-in/Default-Safe for `add`)
Running `scripts/sync_to_popos.sh` (`rsync --delete`) into `~/Projects/hula/` while overnight jobs are queued or running can mutate Python files under active runs.

**Snapshot flow (default for `hula-q submit` and `hula-q add`, opt-out via `--no-sync` or `--sync-live`):**
1. Sync current Mac workspace into a staging copy on `popos` (`~/Projects/hula_snapshots/.latest/`, excluding `.venv/`, `target/`, `runs/`, `data/`, `outputs/`, `secrets.env`, caches—matching `sync_to_popos.sh`).
2. Create an immutable snapshot `~/Projects/hula_snapshots/<batch_id>/` via `cp -al` (hardlinks: takes `<0.2s`, near-zero extra disk space).
3. Symlink shared persistent/heavy directories inside the snapshot:
   - `runs` → `~/Projects/hula/runs` (Dashboard and checkpoints stay unified)
   - `data` → `~/Projects/hula/data`
   - `.venv` → `~/Projects/hula/.venv`
   - `target` → `~/Projects/hula/target`
   - `secrets.env` → `~/Projects/hula/secrets.env` (if present)
4. Every job in the batch executes with `cwd=~/Projects/hula_snapshots/<batch_id>` and `PYTHONPATH=<snapshot_dir>` using `~/Projects/hula/.venv/bin/python`.
5. `hula-q gc` prunes snapshots older than 7 days that are not referenced by any queued/running `pueue` task.

For quick dev iterations against the live checkout, `--no-sync` (uses `~/Projects/hula` as-is) and `--sync-live` (runs `sync_to_popos.sh` first) remain available.

---

### C. Remote Job Wrapper (`shared/queue/runner.py`)
Every `pueue` task invokes `~/Projects/hula/.venv/bin/python -m shared.queue.runner --meta runs/queue/meta/<job_uid>.json`. The wrapper:
1. **Prevents desktop sleep:** wraps execution in `systemd-inhibit --what=sleep --who=hula-q --why="Hula job <name>"`.
2. **Enforces GPU exclusivity:** acquires `runs/.gpu_queue.lock` (`fcntl.flock`) for `gpu` group jobs as a belt-and-suspenders guard against stray manual `tmux` runs.
3. **Checks artifact idempotency at runtime:** if `artifact` already exists and is non-empty (and `--force` is false), exits `0` immediately and marks `status="skipped_exists"`.
4. **Records structured sidecar metadata (`runs/queue/meta/<job_uid>.json`):**
   - `job_uid`, `pueue_id`, `batch_id`, `name`, `group`, `cmd`, `cwd` (snapshot dir), `git_rev`, `submitted_by` (`human` / `agent`), `submitted_at`, `est_min`, `run_dir`, `artifact`, `depends_on`, `started_at`, `finished_at`, `elapsed_s`, `returncode`, `gpu_before`, `gpu_after`, `status`.
5. **Verifies expected artifact after exit:** if `returncode == 0` but `artifact` is missing/empty, marks the job failed (`rc=2`) so downstream `--after` dependents don't run against missing checkpoints.

---

### D. Declarative Manifest Format (`queues/*.yaml`)
Replaces hardcoded presets in `scripts/train_queue.py` with declarative YAML (or JSON) manifests:

```yaml
batch: mantis_turbo_overnight
defaults:
  group: gpu
  snapshot: true
  min_free_disk_gb: 25

jobs:
  - name: pack_1b_shards
    group: cpu
    est_min: 15
    cmd: ["python", "scripts/prepare_mantis_1b_data.py"]
    artifact: "~/Projects/hula_shards/shards_8k/finemath/val/manifest.json"
    requires_paths:
      - "~/Projects/trainingdata/dclm_edu"
      - "~/Projects/trainingdata/finemath/finemath-4plus"

  - name: mantis_pilot_a003
    est_min: 12
    run_dir: "runs/mantis_turbo/pilot_a003"
    artifact: "runs/mantis_turbo/pilot_a003/ckpt_final.pt"
    cmd:
      - python
      - -m
      - models.mantis_turbo.train
      - --stage
      - mantis_turbo
      - --pilot-scale
      - "0.1"
      - --exit-alpha
      - "0.03"
      - --kernels
      - custom
      - --run-name
      - pilot_a003

  - name: mantis_1b_v2
    depends_on: [pack_1b_shards, mantis_pilot_a003]
    est_min: 120
    run_dir: "runs/mantis_turbo/mantis_turbo_1B_v2"
    artifact: "runs/mantis_turbo/mantis_turbo_1B_v2/ckpt_final.pt"
    cmd:
      - python
      - -m
      - models.mantis_turbo.train
      - --stage
      - mantis_turbo
      - --pilot-scale
      - "1.0"
      - --mix
      - v2_1b
      - --schedule
      - ordered
      - --kernels
      - custom
      - --run-name
      - mantis_turbo_1B_v2
```

*(Note: `"python"` in `cmd[0]` resolves to `~/Projects/hula/.venv/bin/python` on `popos` automatically; shell commands like `uv`, `pytest`, or `cargo` also work.)*

---

### E. Agent-First CLI (`hula-q`)
Registered in `pyproject.toml` as `[project.scripts] hula-q = "shared.queue.cli:main"`, usable as `uv run hula-q ...` or `uv run python -m shared.queue ...`. Runs locally on Mac (talking to `popos` over SSH, configurable via `--host` / `HULA_QUEUE_HOST=popos`) OR directly on `popos` (`--local` auto-detected when on the Linux host).

| Command | Purpose | Agent-friendly behavior |
|---|---|---|
| `hula-q doctor [--json]` | Verify SSH, `pueued`, `hula-dashboard`, GPU health, NVMe free space, `.venv` | Non-zero exit if any critical check fails |
| `hula-q status [--group gpu\|cpu] [--json]` | Unified queue table + live GPU/host stats + linked run progress (`step`, `loss`, `eta_sec`) | Machine-readable JSON with every task's state, deps, `run_dir`, ETA |
| `hula-q submit <file.yaml> [--dry-run] [--paused] [--force] [--no-sync\|--sync-live] [--json]` | Validate DAG & remote prereqs, snapshot code, enqueue into `pueue` (starts immediately unless `--paused`) | `--dry-run` checks paths, disk, duplicates, and skips without mutating state |
| `hula-q add --name N [--group gpu\|cpu] [--after ID\|NAME]... [--run-dir P] [--artifact P] [--est-min M] [--no-sync\|--sync-live] [--paused] [--json] -- <cmd...>` | Enqueue a single ad-hoc job (defaults to `--snapshot`, starts immediately) | Prevents duplicate in-flight `artifact` paths unless `--force` |
| `hula-q logs <id\|name> [--tail 100] [--follow] [--json]` | Fetch or stream stdout/stderr of any job | Clean plain text or JSON payload for agent failure triage |
| `hula-q pause\|resume [gpu\|cpu\|all] [--json]` | Pause (finish current, hold next) or resume a queue group | Safe non-destructive control |
| `hula-q cancel <id\|name> [--json]` | Kill running or remove queued task | Returns cancelled IDs + affected downstream dependents |
| `hula-q restart <id\|name> [--json]` | Re-run a failed/stopped task | Preserves metadata & links |
| `hula-q gc [--days 7] [--dry-run]` | Prune unreferenced old code snapshots & clean finished `pueue` entries | Never deletes snapshots used by queued/running jobs |
| `hula-q dashboard [status\|tunnel]` | Check `hula-dashboard.service` on `popos` and print/launch the `localhost:8787` SSH tunnel | One-command setup |

**Agent runbook (`docs/guides/queue.md`):**
- Documents the standard non-interactive agent workflow: `hula-q doctor --json` → `hula-q submit ... --dry-run --json` → `hula-q submit ... --json`, plus checking results via `hula-q status --json` and `hula-q logs <id> --tail 100`.
- Supports `--submitted-by` / `HULA_SUBMITTED_BY` tagging so the Dashboard distinguishes agent-submitted vs. human-submitted jobs.

---

### F. Dashboard Modularization & Integration (`shared/dashboard/`)

Currently `shared/dashboard.py` is a single 1,180-line Python file with embedded HTML/CSS/JS, read-only endpoints, and Loop30-specific charts/titles.

#### 1. Package Layout (Zero External Frontend Dependencies Preserved)
Keep `hula/dashboard.py` as a compatibility shim and replace `shared/dashboard.py` with `shared/dashboard/`:

```text
shared/dashboard/
├── __init__.py          # Re-exports main, make_handler, list_runs, etc. (backward compat)
├── __main__.py          # python -m shared.dashboard
├── server.py            # ThreadingHTTPServer, static asset serving, GET + POST routing
├── runs_api.py          # runs/ discovery, telemetry, evals, X-Ray reports (multi-arch aware)
├── queue_api.py         # pueue status/log reader + meta join + safe POST queue actions
├── system_api.py        # Live host telemetry (pynvml/nvidia-smi, /proc CPU/RAM, disk free, systemd health)
└── static/
    ├── index.html       # Unified nav shell: Mission Control (Runs) | Queue | X-Ray
    ├── style.css        # Shared dark theme (extracted from current dashboard)
    ├── app.js           # Top live host/GPU strip, tab switching, polling loop, API helpers
    ├── queue.js         # Queue table/DAG view, ETA rollup, live log drawer, control buttons
    └── runs.js          # Multi-run charts & scoreboard (upgraded for all Hula architectures)
```

#### 2. New Dashboard API Endpoints
- `GET /api/system` — Live RTX 5070 Ti metrics (VRAM used/total, GPU util%, temp°C, power/limit W), Ryzen 9950X load, RAM used/total, NVMe `/` free GB, `pueued` reachable flag.
- `GET /api/queue` — Merged view of `pueue status --json` + `runs/queue/meta/*.json` + live progress pulled from any linked `run_dir/metrics.jsonl` (so a running training job shows `step 4,210 / 15,258 (27.6%) · val 2.41 · ETA 38m` right in the Queue view).
- `GET /api/queue/<pueue_id>/log?tail=200` — Returns tail of stdout/stderr for the live log drawer.
- `POST /api/queue/pause` `{group}` · `POST /api/queue/resume` `{group}` · `POST /api/queue/cancel` `{id}` · `POST /api/queue/restart` `{id}` · `POST /api/queue/clean`
  - **Safety:** Server stays bound to `127.0.0.1:8787` (accessed via SSH tunnel); all POST endpoints require `Content-Type: application/json` + `X-Hula-Action: 1` header (CSRF guard) and strictly invoke whitelisted `pueue` subcommands with validated integer IDs / allowed group names (zero shell interpolation).

#### 3. Queue UI Features (First-Class Tab + Top Bar)
- **Persistent System & Queue Strip (top of every page):** Always displays RTX 5070 Ti VRAM / Temp / Power, `/` Disk Free, and Queue summary pill (`GPU: 1 running · 3 queued · ~3h 15m remaining | CPU: idle`), even when no training script is active.
- **Queue Tab:**
  - Group headers for `gpu` (`parallel=1`) and `cpu` (`parallel=2`) with one-click **Pause / Resume** toggles.
  - Job list showing: `#id`, job name, batch badge, `submitted_by` badge (`agent` / `human`), status pill (`Running`, `Queued`, `Paused`, `Done`, `Skipped`, `Failed`), dependency chips (`after #12`), live training progress bar (when linked to `run_dir`), elapsed / estimated duration, and **Logs** / **Open Run** / **Cancel** / **Restart** buttons.
  - **Slide-out Live Log Drawer:** Auto-refreshing monospace tail of `pueue` stdout/stderr with ANSI stripping and copy button.
  - **Deep Links:** Clicking **Open Run** on a training job switches directly to the Runs tab with that run selected as Primary.

#### 4. Generalizing the Runs Tab for Modern Hula Models
While modularizing `runs.js`, address current dashboard limitations:
- Rename header from *"Loop30 Mission Control"* → **"Project Hula — Mission Control"**.
- Add **Architecture Filter Pills** (`All`, `mantis_turbo`, `trapdoor24`, `gecko50`, `shrew16`, `probeloop50`, `loop30`) so the scoreboard stays navigable as runs grow.
- **Dynamic Loss & Domain Metric Selector:** Populate the loss dropdown from keys actually present in the selected runs' `metrics.jsonl` (e.g., `val_loss_c6`, `val_loss_c9`, `val_loss_c12`, `val_loss_c0`, `val_loss_finemath`, `val_loss_loop_fuel`, `val_loss_prontoqa`) instead of only `prose/code/synth`.
- **Conditional Diagnostics Cards:** Auto-hide Loop30-only cards (16-Gate Openness, Pass-2 Local Attention Mass) when viewing runs that don't log them, and show a **Multi-Exit / Intervention** card when Mantis-Turbo / Trapdoor-24M exit keys (`val_loss_c*`, `val_gain_*`) are present.

---

## 4. Phased Implementation Plan

### Phase 1 — `popos` Daemon Setup (`pueue` + `systemd --user`)
- Write `scripts/setup_popos_queue.sh` to install `pueue` (if missing), enable `loginctl enable-linger`, configure `gpu` (`parallel=1`) and `cpu` (`parallel=2`) groups, install `pueued.service` and `hula-dashboard.service`, and verify health.
- **Verify:** Run a dummy `cpu` → `gpu` chained job over SSH, disconnect, verify completion and persistence.

### Phase 2 — `shared/queue/` & Agent-Ready `hula-q` CLI
- Add `pyyaml>=6.0` and `[project.scripts] hula-q = "shared.queue.cli:main"` to `pyproject.toml`.
- Implement `shared/queue/`:
  - `manifest.py`: YAML/JSON loader, schema & DAG validation, artifact/path checks.
  - `snapshot.py`: fast hardlinked snapshot sync to `popos:~/Projects/hula_snapshots/<batch_id>/` + `gc`.
  - `runner.py`: remote wrapper (`systemd-inhibit`, `flock`, runtime artifact skip/verify, metadata sidecar).
  - `pueue_client.py`: local & SSH `pueue --json` bridge.
  - `cli.py`: `doctor`, `status`, `submit`, `add`, `logs`, `pause`, `resume`, `cancel`, `restart`, `gc`, `dashboard`.
- Add `queues/examples/` (migrating `scripts/train_queue.py` presets + a ready-to-use Mantis-Turbo pilot template) and `docs/guides/queue.md` (concise human + agent reference).
- Add unit tests in `tests/test_queue.py` (DAG resolution, cycle detection, duplicate artifact guard, dry-run output, `runner.py` artifact verification, `pueue` JSON parsing).

### Phase 3 — Modular Dashboard Refactor & Queue Integration
- Split `shared/dashboard.py` into `shared/dashboard/` (`server.py`, `runs_api.py`, `queue_api.py`, `system_api.py`, `static/*`).
- Keep `python -m hula.dashboard` and `python -m shared.dashboard` fully compatible.
- Build the live top host/GPU bar, **Queue** tab, live log drawer, Job ↔ Run deep links, and safe POST controls.
- Add unit tests in `tests/test_dashboard.py` covering existing endpoints (`/api/runs`, `/api/run/<id>`, `/api/inspections`) plus new `/api/system`, `/api/queue`, `/api/queue/<id>/log`, and CSRF-checked POST endpoints using mocked `pueue` fixtures.

### Phase 4 — Runs Tab Improvements & End-to-End Verification
- Add architecture filter pills, dynamic metric/domain dropdowns, and Mantis-Turbo / Trapdoor multi-exit cards in `static/runs.js`.
- End-to-end smoke test from Mac → `popos`:
  1. `uv run hula-q doctor --json`
  2. `uv run hula-q submit queues/examples/smoke_test.yaml --dry-run --json`
  3. Submit a real 2-step (`cpu` → `gpu`) smoke job via `--snapshot`
  4. Verify live status, log tail, pause/resume, and Run ↔ Job link in `http://localhost:8787` over the SSH tunnel.
