# Training Kestrel-50M on Modal H100s

Launcher: [scripts/modal_kestrel50.py](../../scripts/modal_kestrel50.py) · Shared Modal runtime: [scripts/modal_mantis.py](../../scripts/modal_mantis.py)

All commands run from the Hula repository root using the project virtualenv's Modal CLI (`.venv/bin/modal`). The `hula-kestrel-v3-2f623c4b` dataset volume is mounted read-only and verified against the pinned `mantis50_v1` manifest before step 0; checkpoints and logs persist to the `hula-kestrel50-runs` Modal Volume.

---

## 1. Prerequisites (one-time)

Confirm Modal authentication and that the v3 shard volume is staged:

```sh
.venv/bin/modal volume list
```

You should see `hula-kestrel-v3-2f623c4b`. If not, stage it from `popos` once:

```sh
.venv/bin/python -m scripts.stage_hive_data
```

---

## 2. Pre-flight checks

### A. CPU-only image & volume check (no GPU rented)
Builds the CUDA 13.2 / `sm_90` container image, verifies `Kestrel50TrainConfig` (`50,461,840` params), `shared.provenance`, `grouped_mm`, tokenizer digest, and checkpoint volume locking:

```sh
.venv/bin/modal run scripts/modal_kestrel50.py --check-image-only
```

### B. H100 CUDA kernel & VRAM gate (~2–3 min on 1× H100)
Compiles and checks all 7 `kestrel_film_swiglu` CUDA modes (FP32 & BF16), Gear B parity, exact zero-difference invariant, dual-input BF16 `grouped_mm`, full BF16 gradients, and a 12-cycle `micro_batch_size=4` VRAM/timing probe:

```sh
.venv/bin/modal run scripts/modal_kestrel50.py --run-preflight
```

Saves `kestrel50/preflight_h100_v1.json` inside `hula-kestrel50-runs`.

---

## 3. 100M Pilot (recommended first run)

Matches [queues/kestrel50_pilot_100m.yaml](../../queues/kestrel50_pilot_100m.yaml) (`--pretrain-v2`, progressive `C6 -> 6/9 -> 6/9/12`, `micro_batch_size=4`, custom `sm_90` kernels, seed `1729`, 1,984 updates):

```sh
# Primary arm (1x Cycle-1 post-fetch specialist prep) — detached
.venv/bin/modal run --detach scripts/modal_kestrel50.py

# Optional H100 speed flag (disables C=12 activation checkpointing since H100 has 80 GB VRAM)
.venv/bin/modal run --detach scripts/modal_kestrel50.py --no-ckpt-c12-only

# Optional second arm: mid-loop refresh at cycle = C//2 + 1
.venv/bin/modal run --detach scripts/modal_kestrel50.py --mid-refresh
```

If preempted, resume from the latest raw checkpoint on the volume:

```sh
.venv/bin/modal run --detach scripts/modal_kestrel50.py --resume
```

---

## 4. Fresh 1B → Branch at 800M to 2B (Recommended Path to 2B)

Full rationale and budget: [plans/kestrel50_2b_plan.md](../../plans/kestrel50_2b_plan.md).

### Step A: Fresh `0 → 1B` run (saves `ckpt_stable.pt` at 800M + finishes 1B cooldown)
Uses `easy_split_end_tokens=200M` so a later 2B extension stays strictly single-pass (`<94%` of every v3 pool, zero repeated rows):

```sh
.venv/bin/modal run --detach scripts/modal_kestrel50.py --fresh-1b --no-ckpt-c12-only
```

### Step B: Branch 800M `ckpt_stable.pt` → `2.0B` (+1.2B tokens, zero cooldown shock)
After downloading and benchmarking the 1B checkpoint (Path A on `popos`), if 1B earns the extra compute:

```sh
.venv/bin/modal run --detach scripts/modal_kestrel50.py --extend-to-2b

# Or for a custom 1B run name (e.g., mid-refresh arm):
.venv/bin/modal run --detach scripts/modal_kestrel50.py \
  --extend-to-2b \
  --base-1b-run-name kestrel50_1b_midref_h100_v1 \
  --run-name kestrel50_extend_2b_midref_h100_v1
```

---

## 5. Alternative Continuation & Fresh 2B Options

### Continue completed 100M pilot to 1B (`1,000,013,824` positions)

```sh
# Option A: Branch from ckpt_pre_growth.pt (avoids pilot cooldown shock)
.venv/bin/modal run --detach scripts/modal_kestrel50.py --continue-to-1b --from-pre-growth

# Option B: Continue from completed pilot ckpt_final.pt (matches Hive/Raptor 1B continuation schedule)
.venv/bin/modal run --detach scripts/modal_kestrel50.py --continue-to-1b
```

### Fresh 2B full run (`2,000,027,648` positions)

```sh
.venv/bin/modal run --detach scripts/modal_kestrel50.py --full-2b --no-ckpt-c12-only
```

---

## 6. Monitor, Download & Inspect Provenance

```sh
# Watch running apps & logs
.venv/bin/modal app list
.venv/bin/modal app logs hula-kestrel50

# List artifacts on the Modal runs volume
.venv/bin/modal volume ls hula-kestrel50-runs kestrel50/

# Pull completed run locally (or onto popos)
mkdir -p runs/kestrel50
.venv/bin/modal volume get hula-kestrel50-runs kestrel50/kestrel50_pilot_100m_h100_v1 runs/kestrel50/

# Inspect checkpoint provenance & lineage
.venv/bin/python -m shared.provenance inspect runs/kestrel50/kestrel50_pilot_100m_h100_v1/ckpt_final_ema.pt
```
