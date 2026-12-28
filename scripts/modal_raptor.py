"""Run or recover the Mantis-Raptor pilot and 1B continuation on one L40S."""

from pathlib import Path

import modal

from scripts.modal_mantis import (
    gpu_options,
    should_launch,
    train_worker,
    training_image,
)

app = modal.App("hula-mantis-raptor")
data = modal.Volume.from_name("hula-kestrel-v3-2f623c4b")
runs = modal.Volume.from_name("hula-raptor-runs", create_if_missing=True, version=2)
RUN_NAME = "mantis_raptor_pilot_100m_l40s_v1"
CONTINUATION = "mantis_raptor_continue_1b_l40s_v1"
PILOT_DIR = Path("runs/mantis_raptor") / RUN_NAME
image = training_image("mantis_raptor", "8.9")
GPU_OPTIONS = gpu_options(image, "L40S", data, runs)


def check_raptor(cfg):
    """Check both expert banks on the actual device before copying the corpus."""
    import torch

    from models.mantis_raptor.model import MantisRaptorTransformer
    from models.mantis_raptor.preflight import check_gradients, check_kernels

    torch.manual_seed(cfg.seed)
    print("Checking Gear B and BF16 grouped dispatch", flush=True)
    print(check_kernels(cfg), flush=True)
    model = MantisRaptorTransformer(cfg.model, cfg.kernels).cuda()
    ids = torch.randint(2, cfg.model.vocab_size, (2, 128), device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(ids, cycles=6, use_flex_mask=False)[0]
    logits.float().square().mean().backward()
    check_gradients(model)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    print("[PASS] Raptor A and B expert gradients on L40S", flush=True)


@app.function(**GPU_OPTIONS, timeout=3 * 3600)
def train(run_name: str, resume: bool = False):
    return _train(run_name, resume)


@app.function(**GPU_OPTIONS, timeout=10 * 3600)
def continue_raptor(run_name: str, resume: bool = False):
    return _train(run_name, resume, pilot=PILOT_DIR / "ckpt_final.pt")


def _train(run_name, resume, pilot=None):
    from models.mantis_raptor.model import MantisRaptorTransformer
    from models.mantis_raptor.train import parse_args

    return train_worker(
        run_name,
        resume,
        model_cls=MantisRaptorTransformer,
        parse_args=parse_args,
        expected_gpu="L40S",
        runs=runs,
        pilot=pilot,
        check_model=check_raptor,
    )


@app.local_entrypoint()
def main(run_name: str = "", resume: bool = False, continue_to_1b: bool = False):
    run_name = run_name or (CONTINUATION if continue_to_1b else RUN_NAME)
    if run_name == (RUN_NAME if continue_to_1b else CONTINUATION):
        raise ValueError("The pilot and continuation require separate run names")
    if not should_launch("mantis_raptor", run_name, resume, data, runs):
        return
    if continue_to_1b:
        files = {f.path.lstrip("/") for f in runs.listdir("/", recursive=True)}
        source = f"mantis_raptor/{RUN_NAME}/"
        if not {source + "ckpt_final.pt", source + "summary.json"} <= files:
            raise FileNotFoundError(
                "The 1B extension requires the completed raw Raptor pilot"
            )
        print(continue_raptor.remote(run_name, resume))
    else:
        print(train.remote(run_name, resume))
