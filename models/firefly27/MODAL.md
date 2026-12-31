# Training Firefly-27M to 1B on a Modal H100

Launcher: [scripts/modal_firefly27.py](../../scripts/modal_firefly27.py) · Data stager: [scripts/stage_nextgen_data.py](../../scripts/stage_nextgen_data.py) · Shared runtime: [scripts/modal_mantis.py](../../scripts/modal_mantis.py)

All commands run from the Hula repository root using `.venv/bin/modal`. The pinned `nextgen_1b_v1` 17-domain shard volume (`hula-nextgen-v1-97093144`, `9.88 GiB`, `166` audited files) is mounted read-only and verified against `MANIFEST.json` before step 0; checkpoints and telemetry persist to `hula-firefly27-runs`.

---

## 1. Prerequisites (One-Time Data Staging)

Stage `shards_8k_nextgen_v1/` from `popos` into private Modal Volume `hula-nextgen-v1-97093144` (verifies every file's SHA-256 and writes `MANIFEST.json` last; safe to re-run):

```sh
.venv/bin/python -m scripts.stage_nextgen_data
```

Confirm both volumes exist:

```sh
.venv/bin/modal volume list
```

---

## 2. Pre-Flight Checks

### A. CPU-only image & config check (zero GPU cost)
Builds the CUDA 13.2 / Hopper `sm_90` container image and verifies `Firefly27TrainConfig` (`27,144,888` params, `19,837` 1B updates, `17` domains), tokenizer SHA-256, and volume locking:

```sh
.venv/bin/modal run scripts/modal_firefly27.py --check-image-only
```

### B. Bounded H100 kernel parity, VRAM & 1B ETA gate (~2–3 min on 1× H100)
Compiles all 8 `firefly27` Kuramoto CUDA ops + `trapdoor24` Sinkhorn/MoE ops for `sm_90`, checks FP32/BF16 forward & backward parity, verifies all three phase kill-switches (`zero_nope_phase`, `uncoupled`, `scramble_theta`), checks full BF16 gradients, and benchmarks the exact training path at `C = 6, 9, 12` (`micro_batch_size = 4`, `flex_attention`) to compute the 1B wall-clock ETA:

```sh
.venv/bin/modal run scripts/modal_firefly27.py --run-preflight
```

Saves `firefly27/preflight_h100_v1.json` in `hula-firefly27-runs`.

---

## 3. Fresh 1B Training (`1,000,013,824` Positions · `19,837` Updates)

Matches [plans/nextgen_1b_pretrain_plan.md](../../plans/nextgen_1b_pretrain_plan.md) (`--data-recipe nextgen_1b_v1`, `--pretrain-v2` progressive `C6 -> 6/9 -> 6/9/12`, `micro_batch_size = 4`, `--no-grad-ckpt`, `--no-ckpt-c12-only`, custom `sm_90` CUDA kernels, `MuonAdamW`, seed `1729`):

- Saves **`ckpt_pre_growth.pt`** at `400M` (step `10,682`), **`ckpt_stable.pt`** at `800M` (step `16,786`, clean 2B branch point), periodic checkpoints every `2,000` steps, plus **`ckpt_final.pt`**, **`ckpt_final_ema.pt`**, and **`summary.json`** at `1B`.

```sh
.venv/bin/modal run --detach scripts/modal_firefly27.py --fresh-1b
```

If preempted or stopped, resume cleanly from the latest raw checkpoint on `hula-firefly27-runs`:

```sh
.venv/bin/modal run --detach scripts/modal_firefly27.py --fresh-1b --resume
```

---

## 4. Optional 100M Pilot & 2B Extension

```sh
# Optional 100M pilot first
.venv/bin/modal run --detach scripts/modal_firefly27.py

# Branch a finished fresh 1B run's 800M ckpt_stable.pt -> 2.0B (+1.2B, zero repeated rows)
.venv/bin/modal run --detach scripts/modal_firefly27.py --extend-to-2b
```

---

## 5. Monitor & Download Checkpoints

```sh
.venv/bin/modal app list
.venv/bin/modal app logs hula-firefly27 --follow

run=firefly27_1b_h100_v1
.venv/bin/modal volume ls hula-firefly27-runs "/firefly27/$run"
.venv/bin/modal volume get hula-firefly27-runs "/firefly27/$run/summary.json" "runs/firefly27/$run/summary.json"
.venv/bin/modal volume get hula-firefly27-runs "/firefly27/$run/ckpt_final_ema.pt" "runs/firefly27/$run/ckpt_final_ema.pt"
```
