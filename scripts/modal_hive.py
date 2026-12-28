"""Single-H100 Mantis-Hive pilot and continuation. Run from the Hula repo root."""

from pathlib import Path

import modal

from scripts.modal_mantis import (
    gpu_options,
    should_launch,
    train_worker,
    training_image,
)

app = modal.App("hula-mantis-hive")
data = modal.Volume.from_name("hula-kestrel-v3-2f623c4b")
runs = modal.Volume.from_name("hula-hive-runs", create_if_missing=True, version=2)
RUN_NAME = "mantis_hive_pilot_100m_h100_v1"
CONTINUATION = "mantis_hive_continue_1b_h100_v1"
PILOT_DIR = Path("runs/mantis_hive") / RUN_NAME

image = training_image("mantis_hive", "9.0")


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


GPU_OPTIONS = gpu_options(image, "H100!", data, runs)


@app.function(**GPU_OPTIONS, timeout=7200)
def train(run_name: str, resume: bool = False):
    return _train(run_name, resume)


@app.function(**GPU_OPTIONS, timeout=6 * 3600)
def continue_hive(run_name: str, resume: bool = False):
    return _train(run_name, resume, pilot=PILOT_DIR / "ckpt_final.pt")


def _train(run_name, resume, pilot=None):
    from models.mantis_hive.model import MantisHiveTransformer
    from models.mantis_hive.train import parse_args

    return train_worker(
        run_name,
        resume,
        model_cls=MantisHiveTransformer,
        parse_args=parse_args,
        expected_gpu="H100",
        runs=runs,
        pilot=pilot,
    )


@app.local_entrypoint()
def main(run_name: str = "", resume: bool = False, continue_to_1b: bool = False):
    run_name = run_name or (CONTINUATION if continue_to_1b else RUN_NAME)
    if run_name == (RUN_NAME if continue_to_1b else CONTINUATION):
        raise ValueError("The pilot and continuation require separate run names")
    if not should_launch("mantis_hive", run_name, resume, data, runs):
        return
    if continue_to_1b:
        files = {f.path.lstrip("/") for f in runs.listdir("/", recursive=True)}
        source = f"mantis_hive/{RUN_NAME}/"
        if not {source + "ckpt_final.pt", source + "summary.json"} <= files:
            raise FileNotFoundError(
                "The 1B extension requires the completed raw Hive pilot"
            )
        print(continue_hive.remote(run_name, resume))
    else:
        print(train.remote(run_name, resume))
