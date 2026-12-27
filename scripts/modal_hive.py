"""Single-H100 Mantis-Hive pilot and continuation. Run from the Hula repo root."""

import json
from pathlib import Path

import modal

app = modal.App("hula-mantis-hive")
data = modal.Volume.from_name("hula-kestrel-v3-2f623c4b")
runs = modal.Volume.from_name("hula-hive-runs", create_if_missing=True, version=2)
RUN_NAME = "mantis_hive_pilot_100m_h100_v1"
CONTINUATION = "mantis_hive_continue_1b_h100_v1"
PILOT_DIR = Path("runs/mantis_hive") / RUN_NAME

# Only mount the training sources and the matching tokenizer. Never send the
# checkout root, other local datasets, credentials, or existing runs.
image = (
    modal.Image.from_registry("nvidia/cuda:13.2.0-devel-ubuntu24.04", add_python="3.12")
    .entrypoint([])
    .apt_install("build-essential")
    .uv_sync(extra_options="--no-dev")
    .env({"MAX_JOBS": "2", "TORCH_CUDA_ARCH_LIST": "9.0"})
    .workdir("/root")
)
for source in (
    "models/__init__.py",
    "shared/__init__.py",
    "shared/blocks.py",
    "shared/data.py",
    "shared/muon.py",
    "shared/optim.py",
    "shared/telemetry.py",
    "data/lua_sft/tokenizer.json",
):
    image = image.add_local_file(source, f"/root/{source}")
for package in (
    "shared/kernels",
    "models/kestrel25",
    "models/trapdoor24",
    "models/mantis_turbo",
    "models/mantis50",
    "models/mantis_hive",
):
    image = image.add_local_dir(
        package,
        f"/root/{package}",
        ignore=lambda p: p.suffix not in {".py", ".cu", ".cuh"} or "tests" in p.parts,
    )


@app.function(image=image, volumes={"/root/runs": runs}, timeout=300)
def check_image():
    """Check the Linux environment and checkpoint mount before allocating an H100."""
    import subprocess
    import tempfile
    from dataclasses import replace

    import torch

    from models.kestrel25.recovery import locked_run
    from models.mantis_hive.train import parse_args

    subprocess.run(["nvcc", "--version"], check=True)
    subprocess.run(["ninja", "--version"], check=True)
    cfg = parse_args(["--stage", "pilot", "--run-name", "check"])
    print("torch", torch.__version__, "parameters", cfg.model.expected_param_count())
    if not Path("data/lua_sft/tokenizer.json").is_file() or not hasattr(
        torch.nn.functional, "grouped_mm"
    ):
        raise RuntimeError("Missing tokenizer or grouped_mm")
    with (
        tempfile.TemporaryDirectory(dir="runs") as temp,
        locked_run(replace(cfg, runs_dir=temp)) as out,
    ):
        torch.save({"step": 1}, out / "probe.tmp")
        (out / "probe.tmp").replace(out / "probe.pt")
        assert torch.load(out / "probe.pt", mmap=True)["step"] == 1
    print("Hive imports, CUDA toolkit, run lock and checkpoint round-trip passed.")


def latest_raw(directory, cooldown_step):
    """Order checkpoints by training step. EMA checkpoints cannot be resumed."""
    final = directory / "ckpt_final.pt"
    if final.exists():
        return final
    candidates = {
        int(path.stem.removeprefix("ckpt_step_")): path
        for path in directory.glob("ckpt_step_*.pt")
    }
    stable = directory / "ckpt_stable.pt"
    if stable.exists():
        candidates[cooldown_step] = stable
    return candidates[max(candidates)] if candidates else None


GPU_OPTIONS = {
    "image": image,
    "gpu": "H100!",
    "cpu": 2,
    "memory": 16384,
    "max_containers": 1,
    "single_use_containers": True,
    "volumes": {
        "/shards": data.with_mount_options(read_only=True),
        "/root/runs": runs,
    },
}


@app.function(**GPU_OPTIONS, timeout=7200)
def train(run_name: str, resume: bool = False):
    return _train(run_name, resume, "pilot")


@app.function(**GPU_OPTIONS, timeout=6 * 3600)
def continue_hive(run_name: str, resume: bool = False):
    return _train(run_name, resume, "continue_1b")


def _train(run_name: str, resume: bool, stage: str):
    import shutil
    import time

    import torch

    from models.mantis50.training import run_training
    from models.mantis_hive.model import MantisHiveTransformer
    from models.mantis_hive.train import parse_args
    from models.trapdoor24.kernels.verify import verify_sinkhorn_extremes

    gpu = torch.cuda.get_device_name()
    print(
        f"{gpu} | torch {torch.__version__} | {modal.current_function_call_id()}",
        flush=True,
    )
    if (
        torch.cuda.device_count() != 1
        or "H100" not in gpu
        or not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError("Expected one BF16-capable H100")

    # Keep the memmapped shuffled reads on local disk. The trainer verifies
    # every copied file against the pinned manifest before the first update.
    local = "/tmp/shards_8k_kestrel_v3"
    directory = PILOT_DIR.parent / run_name
    summary = directory / "summary.json"
    if summary.exists():
        return str(summary)
    args = ["--run-name", run_name]
    if stage == "continue_1b":
        pilot = PILOT_DIR / "ckpt_final.pt"
        cfg = parse_args([*args, "--continue-from-pilot", str(pilot)])
    else:
        cfg = parse_args(
            [
                *args,
                "--stage",
                "pilot",
                "--data-dir",
                local,
                "--micro-batch-size",
                "4",
                "--no-grad-ckpt",
                "--kernels",
                "custom",
            ]
        )
    raw = latest_raw(directory, cfg.build_depth_schedule().cooldown_step)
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
        raise ValueError("Checkpoint does not belong to this Hive training stage")
    print(
        f"Training {stage} to {cfg.total_tokens:,} positions from {cfg.resume_from}",
        flush=True,
    )
    print("Checking Sinkhorn gradients on the H100", flush=True)
    verify_sinkhorn_extremes(torch.device("cuda"))
    print("Copying v3 pools to local scratch and checking hashes", flush=True)
    shutil.copytree("/shards", local, copy_function=shutil.copyfile)
    try:
        run_training(cfg, MantisHiveTransformer, retry_nonfinite=True)
    finally:
        # Modal also commits periodically during the run.
        runs.commit()
    results = json.loads(summary.read_text())
    print(
        f"Complete: {results['tokens_seen']:,} positions, EMA loss {results['ema_final_val']['val_loss']:.4f}"
    )
    return str(summary)


@app.local_entrypoint()
def main(run_name: str = "", resume: bool = False, continue_to_1b: bool = False):
    run_name = run_name or (CONTINUATION if continue_to_1b else RUN_NAME)
    if run_name == (RUN_NAME if continue_to_1b else CONTINUATION):
        raise ValueError("The pilot and continuation require separate run names")
    if not run_name or Path(run_name).name != run_name or run_name == "..":
        raise ValueError("Choose a run name without path components")
    # The staging script publishes the manifest last. Check before renting a GPU.
    if "MANIFEST.json" not in {f.path.lstrip("/") for f in data.listdir("/")}:
        raise FileNotFoundError("Finish scripts/stage_hive_data.py before training")
    prefix = f"mantis_hive/{run_name}/"
    files = {f.path.lstrip("/") for f in runs.listdir("/", recursive=True)}
    if prefix + "summary.json" in files:
        print(f"Already complete: {prefix}summary.json")
        return
    if not resume and any(path.startswith(prefix) for path in files):
        raise FileExistsError("Run already started. Use --resume only after it stops.")
    if continue_to_1b:
        source = f"mantis_hive/{RUN_NAME}/"
        if not {source + "ckpt_final.pt", source + "summary.json"} <= files:
            raise FileNotFoundError(
                "The 1B extension requires the completed raw Hive pilot"
            )
        print(continue_hive.remote(run_name, resume))
    else:
        print(train.remote(run_name, resume))
