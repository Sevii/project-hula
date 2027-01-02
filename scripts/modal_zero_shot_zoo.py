"""Modal 1x H100 runner for Zero-Training ('From Zero') Spectral Grafting across the Hula Model Zoo.

Cleanly executes Phase 1 (250K zero-leakage Bundle A & B capture + 20M Scratch ref curve)
and Phase 2 (8-Model Hula Zoo Step-0 compilation, controls, depth sweeps & generation gallery):

  # 1. Stage local 1B Mantis-Raptor EMA checkpoint onto the donor bundle volume once (~5s):
  .venv/bin/modal volume put hula-stage0-donor-bundles \
      runs/mantis_raptor/mantis_raptor_continue_1b_l40s_v1/ckpt_final_ema.pt \
      /hula1b_teachers/mantis_raptor_1b_ema.pt

  # 2. Run Phase 1A (240K zero-leakage anchors + strict causal Cross-Lab Bundle A + Gemma-48M F):
  .venv/bin/modal run scripts/modal_zero_shot_zoo.py --mode phase1a

  # 3. Run Phase 1B (Exact-8K-vocab Hula-1B Bundle B + 0M->20M Scratch equivalence curve):
  .venv/bin/modal run scripts/modal_zero_shot_zoo.py --mode phase1b

  # 4. Run Phase 2 (Full 8-Model Hula Zoo Step-0 Benchmark & download JSON audit locally):
  .venv/bin/modal run scripts/modal_zero_shot_zoo.py --mode phase2
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import modal

from scripts.modal_mantis import gpu_options, training_image

BUNDLE_TAG = "zero_shot_v2_g16_r512_causal"
DONOR_VOL_NAME = "hula-stage0-donor-bundles"
RUNS_VOL_NAME = "hula-loop30-stage0-screen"
DATA_VOL_NAME = "hula-kestrel-v3-2f623c4b"

app = modal.App("hula-zero-shot-spectral-graft-zoo")
data_vol = modal.Volume.from_name(DATA_VOL_NAME)
bundle_vol = modal.Volume.from_name(DONOR_VOL_NAME, create_if_missing=True, version=2)
runs_vol = modal.Volume.from_name(RUNS_VOL_NAME, create_if_missing=True, version=2)

# All 8 model families + shared spectral_graft + zero_shot compiler stack!
EXTRA_MODEL_DIRS = (
    "models/shrew16",
    "models/probeloop50",
    "models/chameleon38",
    "models/mantis_raptor",
    "models/firefly27",
    "models/gemma48",
)

COMMON_FILES = (
    "scripts/loop30_stage0_worker.py",
    "scripts/zero_shot_zoo_worker.py",
    "data/loop_fuel/lua_eval_v1/eval/val_pairs.jsonl",
    "tmp/followup_panels/lua_1200_confirmation.json",
    "tmp/followup_panels/pointer_stress_1200.json",
    "shared/evaluation/__init__.py",
    "shared/evaluation/manifest.py",
    "shared/evaluation/python_tasks.py",
    "shared/evaluation/lua_exec.py",
    "shared/posttrain/__init__.py",
    "shared/posttrain/verifiers/__init__.py",
    "shared/posttrain/verifiers/prontoqa.py",
)

# 1. Zoo training/compilation/eval image (extends cached `training_image('loop30', '9.0')`)
zoo_img = training_image("loop30", "9.0")
for pkg in EXTRA_MODEL_DIRS:
    zoo_img = zoo_img.add_local_dir(
        pkg,
        f"/root/{pkg}",
        ignore=lambda p: (p.suffix not in {".py", ".cu", ".cuh"} or "tests" in p.parts),
    )
zoo_img = zoo_img.add_local_dir(
    "shared/spectral_graft",
    "/root/shared/spectral_graft",
    ignore=lambda p: (p.suffix not in {".py"} or "tests" in p.parts),
)
for rel in COMMON_FILES:
    if Path(rel).is_file():
        zoo_img = zoo_img.add_local_file(rel, f"/root/{rel}")

# 2. Dedicated HF donor capture image (transformers>=5.0.0 for Gemma-4-E2B & Qwen3.5-4B)
capture_img = (
    modal.Image.from_registry("nvidia/cuda:13.2.0-devel-ubuntu24.04", add_python="3.12")
    .entrypoint([])
    .pip_install(
        "torch",
        "numpy",
        "tokenizers>=0.20.0,<0.23.0",
        "huggingface_hub>=0.26.0",
        "transformers>=5.0.0",
        "safetensors",
        "accelerate",
        "sentencepiece",
        "zstandard>=0.23.0",
        "pyyaml>=6.0",
        "pyarrow>=17.0.0",
        "rich>=13.9.0",
    )
    .env(
        {
            "HF_XET_HIGH_PERFORMANCE": "1",
            "HF_HUB_DISABLE_PROGRESS_BARS": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "TRANSFORMERS_NO_TORCHVISION": "1",
        }
    )
    .workdir("/root")
)
for rel in (
    "scripts/modal_mantis.py",
    "data/lua_sft/tokenizer.json",
    "models/__init__.py",
    "shared/__init__.py",
    "shared/blocks.py",
    "shared/data.py",
    "shared/model_api.py",
    "shared/provenance.py",
    "shared/optim.py",
    "shared/muon.py",
    "shared/telemetry.py",
    *COMMON_FILES,
):
    if Path(rel).is_file():
        capture_img = capture_img.add_local_file(rel, f"/root/{rel}")
for pkg in (
    "shared/kernels",
    "shared/spectral_graft",
    "models/loop30",
    "models/kestrel25",
    "models/trapdoor24",
    "models/mantis_turbo",
    "models/mantis50",
    *EXTRA_MODEL_DIRS,
):
    capture_img = capture_img.add_local_dir(
        pkg,
        f"/root/{pkg}",
        ignore=lambda p: (p.suffix not in {".py"} or "tests" in p.parts),
    )


def _stage_shards() -> Path:
    dest = Path("/tmp/shards_8k_kestrel_v3")
    if not dest.exists():
        shutil.copytree("/shards", dest, copy_function=shutil.copyfile)
    return dest


@app.function(
    image=capture_img,
    gpu="H100!",
    cpu=4,
    memory=32768,
    max_containers=1,
    single_use_containers=True,
    volumes={
        "/shards": data_vol.with_mount_options(read_only=True),
        "/bundles": bundle_vol,
    },
    timeout=2400,
    retries=0,
)
def run_phase1a_remote(bundle_tag: str = BUNDLE_TAG, n_grid: int = 16, r_fit: int = 512):
    t0 = time.time()
    data_dir = _stage_shards()
    b_dir = Path("/bundles") / bundle_tag
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "scripts.zero_shot_zoo_worker",
        "--mode",
        "phase1a",
        "--data-dir",
        str(data_dir),
        "--bundles-dir",
        str(b_dir),
        "--out-dir",
        str(b_dir),
        "--n-grid",
        str(n_grid),
        "--r-fit",
        str(r_fit),
    ]
    proc = subprocess.run(cmd, check=True)
    bundle_vol.commit()
    manifest = json.loads((b_dir / "crosslab" / "donors_manifest.json").read_text())
    return {
        "returncode": proc.returncode,
        "elapsed_s": round(time.time() - t0, 1),
        "anchor_meta": manifest["anchor_meta"],
        "donors": manifest["donors"],
    }


zoo_opts = gpu_options(zoo_img, "H100!", data_vol, runs_vol)
zoo_opts["cpu"] = 4
zoo_opts["memory"] = 32768
zoo_opts["volumes"]["/bundles"] = bundle_vol


@app.function(**zoo_opts, timeout=3600, retries=0)
def run_phase1b_remote(bundle_tag: str = BUNDLE_TAG, n_grid: int = 16, r_fit: int = 512):
    t0 = time.time()
    data_dir = _stage_shards()
    b_dir = Path("/bundles") / bundle_tag
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "scripts.zero_shot_zoo_worker",
        "--mode",
        "phase1b",
        "--data-dir",
        str(data_dir),
        "--bundles-dir",
        str(b_dir),
        "--out-dir",
        str(b_dir),
        "--n-grid",
        str(n_grid),
        "--r-fit",
        str(r_fit),
    ]
    subprocess.run(cmd, check=True)
    bundle_vol.commit()
    curve = json.loads((b_dir / "scratch_ref_curve_20m.json").read_text())
    return {"elapsed_s": round(time.time() - t0, 1), "scratch_curve": curve}


@app.function(**zoo_opts, timeout=5400, retries=0)
def run_phase2_remote(
    run_id: str,
    bundle_tag: str = BUNDLE_TAG,
    n_grid: int = 16,
    r_fit: int = 512,
    models: str = "",
):
    t0 = time.time()
    data_dir = _stage_shards()
    b_dir = Path("/bundles") / bundle_tag
    out_dir = Path("/root/runs") / f"zero_shot_zoo_{run_id}"
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "scripts.zero_shot_zoo_worker",
        "--mode",
        "phase2",
        "--data-dir",
        str(data_dir),
        "--bundles-dir",
        str(b_dir),
        "--out-dir",
        str(out_dir),
        "--n-grid",
        str(n_grid),
        "--r-fit",
        str(r_fit),
    ]
    if models:
        cmd.extend(["--models", models])
    subprocess.run(cmd, check=True)
    runs_vol.commit()
    res = json.loads((out_dir / "zoo_results.json").read_text())
    return {"elapsed_s": round(time.time() - t0, 1), "run_dir": str(out_dir), "results": res}


@app.local_entrypoint()
def main(
    mode: str = "phase1a",
    bundle_tag: str = BUNDLE_TAG,
    run_id: str = "v1",
    n_grid: int = 16,
    r_fit: int = 512,
    models: str = "",
):
    if mode == "phase1a":
        out = run_phase1a_remote.remote(bundle_tag=bundle_tag, n_grid=n_grid, r_fit=r_fit)
        print(json.dumps(out, indent=2))
    elif mode == "phase1b":
        out = run_phase1b_remote.remote(bundle_tag=bundle_tag, n_grid=n_grid, r_fit=r_fit)
        print(json.dumps(out, indent=2))
    elif mode == "phase2":
        out = run_phase2_remote.remote(
            run_id=run_id, bundle_tag=bundle_tag, n_grid=n_grid, r_fit=r_fit, models=models
        )
        local_audit = Path("docs/audits/zero_training_spectral_graft_zoo_v1.json")
        local_audit.parent.mkdir(parents=True, exist_ok=True)
        local_audit.write_text(json.dumps(out["results"], indent=2) + "\n")
        print(f"Downloaded full audited zoo results to {local_audit} (elapsed={out['elapsed_s']}s)")
    else:
        raise ValueError(f"Unknown mode={mode!r}; expected phase1a, phase1b, or phase2")
