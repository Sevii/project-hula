"""Single-H100 Kestrel-50M preflight, 100M pilot, 1B continuation, and 2B full training on Modal.

Run from the Hula repository root with the Modal CLI:
  .venv/bin/modal run scripts/modal_kestrel50.py --check-image-only
  .venv/bin/modal run scripts/modal_kestrel50.py --run-preflight
  .venv/bin/modal run --detach scripts/modal_kestrel50.py
  .venv/bin/modal run --detach scripts/modal_kestrel50.py --fresh-1b --no-ckpt-c12-only
  .venv/bin/modal run --detach scripts/modal_kestrel50.py --extend-to-2b
  .venv/bin/modal run --detach scripts/modal_kestrel50.py --continue-to-1b --from-pre-growth
  .venv/bin/modal run --detach scripts/modal_kestrel50.py --full-2b

See models/kestrel50/MODAL.md for the full CLI runbook.
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

from scripts.modal_mantis import (
    gpu_options,
    should_launch,
    train_worker,
    training_image,
)

app = modal.App("hula-kestrel50")
data = modal.Volume.from_name("hula-kestrel-v3-2f623c4b")
runs = modal.Volume.from_name("hula-kestrel50-runs", create_if_missing=True, version=2)

RUN_NAME = "kestrel50_pilot_100m_h100_v1"
MIDREF_RUN_NAME = "kestrel50_pilot_100m_midref_h100_v1"
RUN_1B = "kestrel50_1b_h100_v1"
MIDREF_RUN_1B = "kestrel50_1b_midref_h100_v1"
CONTINUATION = "kestrel50_continue_1b_h100_v1"
EXTEND_2B = "kestrel50_extend_2b_h100_v1"
FULL_2B = "kestrel50_full_2b_h100_v1"

# Hopper H100 architecture (sm_90).
image = training_image("kestrel50", "9.0")
GPU_OPTIONS = gpu_options(image, "H100!", data, runs)


def _pilot_extra_args(
    *,
    pretrain_v2: bool = True,
    mid_refresh: bool = False,
    ckpt_c12_only: bool = True,
) -> list[str]:
    extra: list[str] = []
    if pretrain_v2:
        extra.append("--pretrain-v2")
    if mid_refresh:
        extra.append("--mid-refresh")
    if not ckpt_c12_only:
        extra.append("--no-ckpt-c12-only")
    return extra


def check_kestrel50(cfg) -> dict:
    """Verify all 7 FiLM-SwiGLU CUDA modes, Gear B zero-diff invariant, and BF16 gradients on H100."""
    import torch

    from models.kestrel50.model import Kestrel50Transformer
    from models.kestrel50.preflight import check_gradients, check_kernels

    torch.manual_seed(cfg.seed)
    print("Checking Kestrel-50M FiLM-SwiGLU kernels, Gear B parity, and grouped_mm on H100", flush=True)
    kernel_report = check_kernels(cfg)
    print(
        f"  gear_b_max_out_err={kernel_report['gear_b_max_out_err']:.2e} "
        f"gear_b_max_grad_err={kernel_report['gear_b_max_grad_err']:.2e} "
        f"grouped_mm_rel_err={kernel_report['dual_input_grouped_mm_rel_err']:.4f}",
        flush=True,
    )
    model = Kestrel50Transformer(cfg.model, cfg.kernels).cuda()
    ids = torch.randint(2, cfg.model.vocab_size, (2, 128), device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(ids, cycles=6, use_flex_mask=False)[0]
    logits.float().square().mean().backward()
    check_gradients(model)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    print("[PASS] Kestrel-50M Gear A + Gear B FiLM kernels and BF16 gradients on H100", flush=True)
    return kernel_report


@app.function(image=image, volumes={"/root/runs": runs}, timeout=300)
def check_image() -> str:
    """Verify Linux container, CUDA 13.2 toolkit, Kestrel-50M imports, provenance, and volume lock (CPU-only)."""
    import subprocess
    import tempfile
    from dataclasses import replace

    import torch

    from models.kestrel25.recovery import locked_run
    from models.kestrel50.config import KESTREL50_EXACT_PARAMS
    from models.kestrel50.train import parse_args
    from shared.provenance import CKPT_SCHEMA_VERSION, sha256_file

    subprocess.run(["nvcc", "--version"], check=True)
    subprocess.run(["ninja", "--version"], check=True)
    cfg = parse_args(["--stage", "pilot", "--run-name", "check", "--pretrain-v2", "--kernels", "custom"])
    params = cfg.model.expected_param_count()
    if params != KESTREL50_EXACT_PARAMS:
        raise RuntimeError(f"Expected {KESTREL50_EXACT_PARAMS:,} params, got {params:,}")
    tok = Path("data/lua_sft/tokenizer.json")
    if not tok.is_file() or not hasattr(torch.nn.functional, "grouped_mm"):
        raise RuntimeError("Missing tokenizer or torch.nn.functional.grouped_mm")
    with (
        tempfile.TemporaryDirectory(dir="runs") as temp,
        locked_run(replace(cfg, runs_dir=temp)) as out,
    ):
        probe = out / "probe.pt"
        torch.save({"step": 1, "ckpt_schema_version": CKPT_SCHEMA_VERSION}, out / "probe.tmp")
        (out / "probe.tmp").replace(probe)
        assert torch.load(probe, mmap=True)["step"] == 1
    msg = (
        f"Kestrel-50M image OK | torch={torch.__version__} | params={params:,} | "
        f"tokenizer={sha256_file(tok)[:12]} | schema=v{CKPT_SCHEMA_VERSION}"
    )
    print(msg, flush=True)
    return msg


@app.function(**GPU_OPTIONS, timeout=900)
def preflight(mid_refresh: bool = False) -> str:
    """Run bounded H100 kernel parity, zero-diff invariant, BF16 gradient, and 12-cycle VRAM check."""
    import time

    import torch

    from models.kestrel50.model import Kestrel50Transformer
    from models.kestrel50.train import parse_args
    from models.trapdoor24.kernels.verify import verify_sinkhorn_extremes

    gpu = torch.cuda.get_device_name()
    if torch.cuda.device_count() != 1 or "H100" not in gpu or not torch.cuda.is_bf16_supported():
        raise RuntimeError(f"Expected one BF16-capable H100, got {gpu}")
    extra = _pilot_extra_args(pretrain_v2=True, mid_refresh=mid_refresh, ckpt_c12_only=False)
    cfg = parse_args(
        [
            "--stage",
            "pilot",
            "--run-name",
            "preflight_h100",
            "--data-dir",
            "/tmp/shards_8k_kestrel_v3",
            "--micro-batch-size",
            "4",
            "--no-grad-ckpt",
            "--kernels",
            "custom",
            *extra,
        ]
    )
    verify_sinkhorn_extremes(torch.device("cuda"))
    kernel_report = check_kestrel50(cfg)

    # Bounded 12-cycle microbatch-4 VRAM + step-time probe on H100 (no data copy needed).
    model = Kestrel50Transformer(cfg.model, cfg.kernels).cuda()
    ids = torch.randint(2, cfg.model.vocab_size, (4, 2048), device="cuda")
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(ids, cycles=12, use_flex_mask=False)[0]
    logits.float().square().mean().backward()
    torch.cuda.synchronize()
    step_ms = (time.perf_counter() - t0) * 1000.0
    peak_mib = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)

    out_path = Path("runs/kestrel50/preflight_h100_v1.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "gpu": gpu,
        "torch": str(torch.__version__),
        "arch": model.ARCH,
        "params": model.count_parameters(),
        "mid_refresh": mid_refresh,
        "c12_mbs4_step_ms": round(step_ms, 2),
        "c12_mbs4_peak_allocated_mib": round(peak_mib, 1),
        "kernels": kernel_report,
    }
    try:
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    finally:
        runs.commit()
    print(
        f"[PASS] H100 preflight | C12 mbs=4 step={step_ms:.1f} ms | peak_alloc={peak_mib:.1f} MiB -> {out_path}",
        flush=True,
    )
    return str(out_path)


def _train(
    run_name: str,
    resume: bool,
    *,
    pilot: Path | None = None,
    pre_growth: Path | None = None,
    stable_1b: Path | None = None,
    stage: str | None = None,
    extra_args: list[str] | None = None,
) -> str:
    from models.kestrel50.model import Kestrel50Transformer
    from models.kestrel50.train import parse_args

    return train_worker(
        run_name,
        resume,
        model_cls=Kestrel50Transformer,
        parse_args=parse_args,
        expected_gpu="H100",
        runs=runs,
        pilot=pilot,
        pre_growth=pre_growth,
        stable_1b=stable_1b,
        stage=stage,
        extra_args=extra_args,
        check_model=check_kestrel50,
    )


@app.function(**GPU_OPTIONS, timeout=2 * 3600)
def train_pilot(
    run_name: str,
    resume: bool = False,
    pretrain_v2: bool = True,
    mid_refresh: bool = False,
    ckpt_c12_only: bool = True,
) -> str:
    return _train(
        run_name,
        resume,
        stage="pilot",
        extra_args=_pilot_extra_args(
            pretrain_v2=pretrain_v2,
            mid_refresh=mid_refresh,
            ckpt_c12_only=ckpt_c12_only,
        ),
    )


@app.function(**GPU_OPTIONS, timeout=6 * 3600)
def train_1b(
    run_name: str,
    resume: bool = False,
    pretrain_v2: bool = True,
    mid_refresh: bool = False,
    ckpt_c12_only: bool = True,
) -> str:
    """Fresh 0 -> 1B run (saves 800M ckpt_stable.pt for clean zero-repeat 2B branching)."""
    return _train(
        run_name,
        resume,
        stage="1b",
        extra_args=_pilot_extra_args(
            pretrain_v2=pretrain_v2,
            mid_refresh=mid_refresh,
            ckpt_c12_only=ckpt_c12_only,
        ),
    )


@app.function(**GPU_OPTIONS, timeout=8 * 3600)
def extend_1b_to_2b(
    run_name: str,
    resume: bool = False,
    base_1b_run_name: str = RUN_1B,
) -> str:
    """Branch a fresh 1B run's 800M ckpt_stable.pt to 2B total tokens (+1.2B, zero repeats)."""
    base_dir = Path("runs/kestrel50") / base_1b_run_name
    return _train(
        run_name,
        resume,
        stable_1b=base_dir / "ckpt_stable.pt",
        stage="continue_2b",
    )


@app.function(**GPU_OPTIONS, timeout=6 * 3600)
def continue_1b(
    run_name: str,
    resume: bool = False,
    pilot_run_name: str = RUN_NAME,
    from_pre_growth: bool = False,
) -> str:
    pilot_dir = Path("runs/kestrel50") / pilot_run_name
    if from_pre_growth:
        return _train(
            run_name,
            resume,
            pre_growth=pilot_dir / "ckpt_pre_growth.pt",
            stage="continue_1b",
        )
    return _train(
        run_name,
        resume,
        pilot=pilot_dir / "ckpt_final.pt",
        stage="continue_1b",
    )


@app.function(**GPU_OPTIONS, timeout=12 * 3600)
def train_2b(
    run_name: str,
    resume: bool = False,
    pretrain_v2: bool = True,
    mid_refresh: bool = False,
    ckpt_c12_only: bool = True,
) -> str:
    return _train(
        run_name,
        resume,
        stage="full",
        extra_args=_pilot_extra_args(
            pretrain_v2=pretrain_v2,
            mid_refresh=mid_refresh,
            ckpt_c12_only=ckpt_c12_only,
        ),
    )


@app.local_entrypoint()
def main(
    run_name: str = "",
    resume: bool = False,
    check_image_only: bool = False,
    run_preflight: bool = False,
    fresh_1b: bool = False,
    continue_to_1b: bool = False,
    extend_to_2b: bool = False,
    from_pre_growth: bool = False,
    pilot_run_name: str = "",
    base_1b_run_name: str = "",
    full_2b: bool = False,
    pretrain_v2: bool = True,
    mid_refresh: bool = False,
    ckpt_c12_only: bool = True,
) -> None:
    if check_image_only:
        print(check_image.remote())
        return
    if run_preflight:
        print(preflight.remote(mid_refresh=mid_refresh))
        return
    modes = sum(bool(x) for x in (fresh_1b, continue_to_1b, extend_to_2b, full_2b))
    if modes > 1:
        raise ValueError(
            "Choose at most one of --fresh-1b, --continue-to-1b, --extend-to-2b, or --full-2b"
        )

    default_pilot = MIDREF_RUN_NAME if mid_refresh else RUN_NAME
    default_1b = MIDREF_RUN_1B if mid_refresh else RUN_1B

    if fresh_1b:
        target_name = run_name or default_1b
        if target_name in (default_pilot, EXTEND_2B, FULL_2B):
            raise ValueError("Fresh 1B run requires a distinct run name")
        if not should_launch("kestrel50", target_name, resume, data, runs):
            return
        print(
            train_1b.remote(
                target_name,
                resume,
                pretrain_v2,
                mid_refresh,
                ckpt_c12_only,
            )
        )
        return

    if extend_to_2b:
        source_1b = base_1b_run_name or default_1b
        target_name = run_name or EXTEND_2B
        if target_name == source_1b:
            raise ValueError("The 1B base and 2B extension require separate run names")
        if not should_launch("kestrel50", target_name, resume, data, runs):
            return
        files = {f.path.lstrip("/") for f in runs.listdir("/", recursive=True)}
        needed = f"kestrel50/{source_1b}/ckpt_stable.pt"
        if needed not in files:
            raise FileNotFoundError(
                f"2B extension requires the 800M pre-cooldown checkpoint: {needed}"
            )
        print(extend_1b_to_2b.remote(target_name, resume, source_1b))
        return
    if continue_to_1b:
        source_pilot = pilot_run_name or default_pilot
        target_name = run_name or CONTINUATION
        if target_name == source_pilot:
            raise ValueError("The pilot and 1B continuation require separate run names")
        if not should_launch("kestrel50", target_name, resume, data, runs):
            return
        files = {f.path.lstrip("/") for f in runs.listdir("/", recursive=True)}
        source = f"kestrel50/{source_pilot}/"
        needed = (
            {source + "ckpt_pre_growth.pt"}
            if from_pre_growth
            else {source + "ckpt_final.pt", source + "summary.json"}
        )
        if not needed <= files:
            missing = sorted(needed - files)
            raise FileNotFoundError(
                f"1B continuation requires completed Kestrel-50M pilot files: {missing}"
            )
        print(
            continue_1b.remote(
                target_name,
                resume,
                source_pilot,
                from_pre_growth,
            )
        )
        return

    if full_2b:
        target_name = run_name or FULL_2B
        if not should_launch("kestrel50", target_name, resume, data, runs):
            return
        print(
            train_2b.remote(
                target_name,
                resume,
                pretrain_v2,
                mid_refresh,
                ckpt_c12_only,
            )
        )
        return

    target_name = run_name or default_pilot
    if target_name in (CONTINUATION, FULL_2B):
        raise ValueError("Pilot and 1B/2B runs require separate run names")
    if not should_launch("kestrel50", target_name, resume, data, runs):
        return
    print(
        train_pilot.remote(
            target_name,
            resume,
            pretrain_v2,
            mid_refresh,
            ckpt_c12_only,
        )
    )
