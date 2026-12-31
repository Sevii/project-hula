# Training Weaver-29M to 1B on a Modal H100

Launcher: [scripts/modal_weaver29.py](../../scripts/modal_weaver29.py) · Data stager: [scripts/stage_nextgen_data.py](../../scripts/stage_nextgen_data.py) · Shared runtime: [scripts/modal_mantis.py](../../scripts/modal_mantis.py)

All commands run from the Hula repository root using `.venv/bin/modal`. The shared, audited `nextgen_1b_v1` 17-domain shard volume (`hula-nextgen-v1-97093144`, `9.88 GiB`, `166` files, already staged for Firefly-27M) is mounted read-only and verified against `MANIFEST.json` before step 0; checkpoints and telemetry persist to `hula-weaver29-runs`.

---

## 1. Prerequisites (Shared `nextgen_1b_v1` Volume)

If `hula-nextgen-v1-97093144` is not yet staged, run once (safe to re-run):

```sh
.venv/bin/python -m scripts.stage_nextgen_data
```

---

## 2. Pre-Flight Checks

### A. CPU-only image & config check (zero GPU cost)
Builds the CUDA 13.2 / Hopper `sm_90` container image and verifies `Weaver29TrainConfig` (`28,344,556` params, `use_ctc_bridge=False`, `19,837` 1B updates, `17` domains), tokenizer SHA-256, and volume locking:

```sh
.venv/bin/modal run scripts/modal_weaver29.py --check-image-only
```

### B. Bounded H100 kernel parity, VRAM & 1B ETA gate (~2–3 min on 1× H100)
Compiles all 6 `weaver29` FSQ/Tape CUDA ops + 4 `trapdoor24` Sinkhorn/MoE ops for `sm_90`, checks FP32/BF16 forward & backward parity, verifies both FSQ kill-switches (`continuous_bypass`, `corrupt_tape_step`), checks full BF16 gradients (including all 32 Fourier `e_step` rows), and benchmarks the exact training path at `C = 6, 9, 12` (`micro_batch_size = 4`, `flex_attention`) to compute the 1B wall-clock ETA:

```sh
.venv/bin/modal run scripts/modal_weaver29.py --run-preflight
```

Saves `weaver29/preflight_h100_v1.json` in `hula-weaver29-runs`.

---

## 3. Fresh 1B Training (`1,000,013,824` Positions · `19,837` Updates)

Matches [plans/nextgen_1b_pretrain_plan.md](../../plans/nextgen_1b_pretrain_plan.md) (`--data-recipe nextgen_1b_v1`, `--pretrain-v2` progressive `C6 -> 6/9 -> 6/9/12`, `micro_batch_size = 4`, `--no-grad-ckpt`, `--no-ckpt-c12-only`, custom `sm_90` CUDA kernels, `MuonAdamW`, seed `1729`):

- Saves **`ckpt_pre_growth.pt`** at `400M` (step `10,682`), **`ckpt_stable.pt`** at `800M` (step `16,786`, clean 2B branch point), periodic checkpoints every `1,000` steps, plus **`ckpt_final.pt`**, **`ckpt_final_ema.pt`**, and **`summary.json`** at `1B`.

```sh
.venv/bin/modal run --detach scripts/modal_weaver29.py --fresh-1b
```

If preempted or stopped, resume cleanly from the latest raw checkpoint on `hula-weaver29-runs`:

```sh
.venv/bin/modal run --detach scripts/modal_weaver29.py --fresh-1b --resume
```

---

## 4. Optional 100M Pilot & 2B Extension

```sh
# Optional 100M pilot first
.venv/bin/modal run --detach scripts/modal_weaver29.py

# Branch a finished fresh 1B run's 800M ckpt_stable.pt -> 2.0B (+1.2B, zero repeated rows)
.venv/bin/modal run --detach scripts/modal_weaver29.py --extend-to-2b
```

---

## 5. Monitor & Download Checkpoints

```sh
.venv/bin/modal app list
.venv/bin/modal app logs hula-weaver29 --follow

run=weaver29_1b_h100_v1
.venv/bin/modal volume ls hula-weaver29-runs "/weaver29/$run"
.venv/bin/modal volume get hula-weaver29-runs "/weaver29/$run/summary.json" "runs/weaver29/$run/summary.json"
.venv/bin/modal volume get hula-weaver29-runs "/weaver29/$run/ckpt_final_ema.pt" "runs/weaver29/$run/ckpt_final_ema.pt"
```
