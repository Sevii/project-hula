"""Shared Modal staging, kernel checks and checkpoint handling for Mantis pilots."""

import json
from pathlib import Path

import modal


def training_image(model, arch):
    # Only mount the training sources and the matching tokenizer. Never send the
    # checkout root, other local datasets, credentials, or existing runs.
    image = (
        modal.Image.from_registry(
            "nvidia/cuda:13.2.0-devel-ubuntu24.04", add_python="3.12"
        )
        .entrypoint([])
        .apt_install("build-essential")
        .uv_sync(extra_options="--no-dev")
        .env({"MAX_JOBS": "2", "TORCH_CUDA_ARCH_LIST": arch})
        .workdir("/root")
    )
    for source in (
        "models/__init__.py",
        "shared/__init__.py",
        "shared/blocks.py",
        "shared/model_api.py",
        "scripts/modal_mantis.py",
        "shared/data.py",
        "shared/muon.py",
        "shared/optim.py",
        "shared/provenance.py",
        "shared/telemetry.py",
        "data/lua_sft/tokenizer.json",
    ):
        image = image.add_local_file(source, f"/root/{source}")
    packages = (
        "shared/kernels",
        "models/kestrel25",
        "models/trapdoor24",
        "models/mantis_turbo",
        "models/mantis50",
        f"models/{model}",
    )
    for package in dict.fromkeys(packages):
        image = image.add_local_dir(
            package,
            f"/root/{package}",
            ignore=lambda p: (
                p.suffix not in {".py", ".cu", ".cuh"} or "tests" in p.parts
            ),
        )
    return image


def gpu_options(image, gpu, data, runs):
    return {
        "image": image,
        "gpu": gpu,
        "cpu": 2,
        "memory": 16384,
        "max_containers": 1,
        "single_use_containers": True,
        "volumes": {
            "/shards": data.with_mount_options(read_only=True),
            "/root/runs": runs,
        },
    }


def latest_raw(directory, cooldown_step, pre_growth_step=None):
    """Order checkpoints by training step. EMA checkpoints cannot be resumed."""
    final = directory / "ckpt_final.pt"
    if final.exists():
        return final
    candidates = {
        int(path.stem.removeprefix("ckpt_step_")): path
        for path in directory.glob("ckpt_step_*.pt")
    }
    pre_growth = directory / "ckpt_pre_growth.pt"
    if pre_growth_step is not None and pre_growth.exists():
        candidates[pre_growth_step] = pre_growth
    stable = directory / "ckpt_stable.pt"
    if stable.exists():
        candidates[cooldown_step] = stable
    return candidates[max(candidates)] if candidates else None


def should_launch(
    model,
    run_name,
    resume,
    data,
    runs,
    *,
    stage_hint="scripts/stage_hive_data.py",
):
    if not run_name or Path(run_name).name != run_name or run_name == "..":
        raise ValueError("Choose a run name without path components")
    # The staging script publishes the manifest last. Check before renting a GPU.
    if "MANIFEST.json" not in {f.path.lstrip("/") for f in data.listdir("/")}:
        raise FileNotFoundError(f"Finish {stage_hint} before training")
    prefix = f"{model}/{run_name}/"
    files = {f.path.lstrip("/") for f in runs.listdir("/", recursive=True)}
    if prefix + "summary.json" in files:
        print(f"Already complete: {prefix}summary.json")
        return False
    if not resume and any(path.startswith(prefix) for path in files):
        raise FileExistsError("Run already started. Use --resume only after it stops.")
    return True


def train_worker(
    run_name,
    resume,
    *,
    model_cls,
    parse_args,
    expected_gpu,
    runs,
    pilot=None,
    pre_growth=None,
    stable_1b=None,
    stage=None,
    extra_args=None,
    check_model=None,
    local_shards_dir="/tmp/shards_8k_kestrel_v3",
    micro_batch_size=4,
):
    import shutil
    import time

    import torch

    from models.mantis50.training import run_training
    from models.trapdoor24.kernels.verify import verify_sinkhorn_extremes

    sources = sum(x is not None for x in (pilot, pre_growth, stable_1b))
    if sources > 1:
        raise ValueError("Choose at most one continuation source (pilot, pre_growth, or stable_1b)")
    if stage is None:
        if stable_1b is not None:
            stage = "continue_2b"
        elif pilot is not None or pre_growth is not None:
            stage = "continue_1b"
        else:
            stage = "pilot"
    gpu = torch.cuda.get_device_name()
    print(
        f"{gpu} | torch {torch.__version__} | {modal.current_function_call_id()}",
        flush=True,
    )
    if (
        torch.cuda.device_count() != 1
        or expected_gpu not in gpu
        or not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError(f"Expected one BF16-capable {expected_gpu}")

    # Keep the memmapped shuffled reads on local disk. The trainer verifies
    # every copied file against the pinned manifest before the first update.
    local = str(local_shards_dir)
    directory = Path("runs") / model_cls.ARCH / run_name
    summary = directory / "summary.json"
    if summary.exists():
        return str(summary)
    args = ["--run-name", run_name]
    if stable_1b is not None:
        cfg = parse_args([*args, "--continue-from-1b-stable", str(stable_1b)])
    elif pre_growth is not None:
        cfg = parse_args(
            [*args, "--continue-from-pre-growth", str(pre_growth), "--target-stage", stage]
        )
    elif pilot is not None:
        cfg = parse_args([*args, "--continue-from-pilot", str(pilot)])
    else:
        cfg = parse_args(
            [
                *args,
                "--stage",
                stage,
                "--data-dir",
                local,
                "--micro-batch-size",
                str(int(micro_batch_size)),
                "--no-grad-ckpt",
                "--kernels",
                "custom",
                *(list(extra_args) if extra_args else []),
            ]
        )
    schedule = cfg.build_depth_schedule()
    raw = latest_raw(
        directory,
        schedule.cooldown_step,
        pre_growth_step=getattr(schedule, "pre_growth_step", None),
    )
    if raw:
        print(f"Resuming {raw}", flush=True)
        cfg = parse_args([*args, "--resume-from", str(raw)])
    elif resume:
        raise FileNotFoundError(f"No resumable checkpoint for {run_name}")
    elif directory.exists() and any(directory.iterdir()):
        # A preemption during compilation/warmup may leave only partial logs.
        backup = directory.with_name(f"{run_name}.before-first-save-{time.time_ns()}")
        directory.rename(backup)
        print(f"Kept interrupted logs in {backup}", flush=True)

    if (
        cfg.stage != stage
        or cfg.data_dir != local
        or Path(cfg.runs_dir) / run_name != directory
    ):
        raise ValueError("Checkpoint does not belong to this training stage")
    print(
        f"Training {stage} to {cfg.total_tokens:,} positions from {cfg.resume_from}",
        flush=True,
    )
    print(f"Checking Sinkhorn gradients on the {gpu}", flush=True)
    verify_sinkhorn_extremes(torch.device("cuda"))
    if check_model is not None:
        check_model(cfg)
    print(f"Copying {Path(local).name} pools to local scratch and checking hashes", flush=True)
    shutil.copytree("/shards", local, copy_function=shutil.copyfile)
    try:
        run_training(cfg, model_cls, retry_nonfinite=True)
    finally:
        # Modal also commits periodically during the run.
        runs.commit()
    results = json.loads(summary.read_text())
    print(
        f"Complete: {results['tokens_seen']:,} positions, EMA loss {results['ema_final_val']['val_loss']:.4f}"
    )
    return str(summary)
