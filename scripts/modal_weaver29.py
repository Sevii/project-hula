"""Single-H100 Weaver-29M preflight, 100M pilot, fresh 1B, and 2B extension on Modal.

Trains Weaver-29M (`28,344,556` params, Snap-to-Grid FSQ Discrete Micro-Opcode Loop)
on the audited `nextgen_1b_v1` 17-domain shard pool (`hula-nextgen-v1-97093144`).

Run from the Hula repository root with the Modal CLI:
  .venv/bin/python -m scripts.stage_nextgen_data        # one-time (shared across nextgen models)
  .venv/bin/modal run scripts/modal_weaver29.py --check-image-only
  .venv/bin/modal run scripts/modal_weaver29.py --run-preflight
  .venv/bin/modal run --detach scripts/modal_weaver29.py --fresh-1b
  .venv/bin/modal run --detach scripts/modal_weaver29.py --fresh-1b --resume
  .venv/bin/modal run --detach scripts/modal_weaver29.py --extend-to-2b

See models/weaver29/MODAL.md for the full CLI runbook.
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

NEXTGEN_MANIFEST_PREFIX = "97093144"
DATA_VOLUME = f"hula-nextgen-v1-{NEXTGEN_MANIFEST_PREFIX}"
RUNS_VOLUME = "hula-weaver29-runs"
LOCAL_SHARDS_DIR = "/tmp/shards_8k_nextgen_v1"

app = modal.App("hula-weaver29")
data = modal.Volume.from_name(DATA_VOLUME)
runs = modal.Volume.from_name(RUNS_VOLUME, create_if_missing=True, version=2)

RUN_PILOT = "weaver29_pilot_100m_h100_v1"
RUN_1B = "weaver29_1b_h100_v1"
CONTINUATION_1B = "weaver29_continue_1b_h100_v1"
EXTEND_2B = "weaver29_extend_2b_h100_v1"
FULL_2B = "weaver29_full_2b_h100_v1"

# Hopper H100 architecture (sm_90).
image = training_image("weaver29", "9.0")
GPU_OPTIONS = {
    **gpu_options(image, "H100!", data, runs),
    "cpu": 4,
    "memory": 24576,
}


def _train_extra_args(
    *,
    pretrain_v2: bool = True,
    ckpt_c12_only: bool = False,
) -> list[str]:
    extra = ["--data-recipe", "nextgen_1b_v1"]
    if pretrain_v2:
        extra.append("--pretrain-v2")
    if not ckpt_c12_only:
        extra.append("--no-ckpt-c12-only")
    return extra


def check_weaver29(cfg) -> dict:
    """Verify all 6 Weaver-29M FSQ/Tape CUDA ops, end-to-end FP32/BF16 parity, kill-switches & grads on H100."""
    import torch

    from models.weaver29.kernels.verify import OPS as WEAVER_KERNEL_OPS
    from models.weaver29.model import Weaver29Transformer
    from models.weaver29.preflight import check_gradients, check_kernels

    torch.manual_seed(cfg.seed)
    print("Checking all 6 Weaver-29M FSQ/Tape CUDA ops (FP32 & BF16 fwd+bwd) on H100...", flush=True)
    for op_name, verify_fn in WEAVER_KERNEL_OPS.items():
        verify_fn("custom", bench=False)
        print(f"  [ok] {op_name}", flush=True)

    print("Checking end-to-end Weaver-29M custom vs torch parity & FSQ kill-switches...", flush=True)
    kernel_report = check_kernels(cfg)
    print(
        f"  fp32_max_err={kernel_report['custom_vs_torch_fp32_max_err']:.2e} "
        f"bf16_max_err={kernel_report['custom_vs_torch_bf16_max_err']:.2e} "
        f"bf16_free_mean_err={kernel_report['custom_vs_torch_bf16_free_mean_err']:.2e}",
        flush=True,
    )

    model = Weaver29Transformer(cfg.model, cfg.kernels).cuda()
    ids = torch.randint(2, cfg.model.vocab_size, (2, 128), device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(ids, cycles=6, use_flex_mask=False)[0]
    logits.float().square().mean().backward()
    check_gradients(model)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    print("[PASS] Weaver-29M FSQ/Tape CUDA kernels, kill-switches & BF16 gradients on H100", flush=True)
    return kernel_report


@app.function(image=image, volumes={"/root/runs": runs}, timeout=300)
def check_image() -> str:
    """Verify Linux container, CUDA 13.2 toolkit, Weaver-29M 1B config, tokenizer & volume lock (CPU-only)."""
    import subprocess
    import tempfile
    from dataclasses import replace

    import torch

    from models.kestrel25.recovery import locked_run
    from models.weaver29.config import WEAVER29_EXACT_PARAMS
    from models.weaver29.train import parse_args
    from shared.provenance import CKPT_SCHEMA_VERSION, sha256_file

    subprocess.run(["nvcc", "--version"], check=True)
    subprocess.run(["ninja", "--version"], check=True)

    cfg = parse_args(
        [
            "--stage",
            "1b",
            "--run-name",
            "check_1b",
            "--data-recipe",
            "nextgen_1b_v1",
            "--data-dir",
            LOCAL_SHARDS_DIR,
            "--pretrain-v2",
            "--micro-batch-size",
            "4",
            "--no-grad-ckpt",
            "--no-ckpt-c12-only",
            "--kernels",
            "custom",
        ]
    )
    params = cfg.model.expected_param_count()
    if params != WEAVER29_EXACT_PARAMS:
        raise RuntimeError(f"Expected {WEAVER29_EXACT_PARAMS:,} params, got {params:,}")
    if cfg.model.use_ctc_bridge:
        raise RuntimeError("use_ctc_bridge must be False during pretraining")
    sched = cfg.build_depth_schedule()
    if len(sched) != 19_837 or len(cfg.domain_weights) != 17:
        raise RuntimeError(f"Unexpected 1B schedule/mix: updates={len(sched)}, domains={len(cfg.domain_weights)}")
    tok = Path("data/lua_sft/tokenizer.json")
    if not tok.is_file():
        raise RuntimeError("Missing tokenizer data/lua_sft/tokenizer.json")

    with (
        tempfile.TemporaryDirectory(dir="runs") as temp,
        locked_run(replace(cfg, runs_dir=temp)) as out,
    ):
        probe = out / "probe.pt"
        torch.save({"step": 1, "ckpt_schema_version": CKPT_SCHEMA_VERSION}, out / "probe.tmp")
        (out / "probe.tmp").replace(probe)
        assert torch.load(probe, mmap=True)["step"] == 1

    msg = (
        f"Weaver-29M image OK | torch={torch.__version__} | params={params:,} | "
        f"1b_updates={len(sched)} (pre_growth={sched.pre_growth_step}, stable={sched.cooldown_step}) | "
        f"domains={len(cfg.domain_weights)} | tokenizer={sha256_file(tok)[:12]} | schema=v{CKPT_SCHEMA_VERSION}"
    )
    print(msg, flush=True)
    return msg


@app.function(**GPU_OPTIONS, timeout=1200)
def preflight(micro_batch_size: int = 4, ckpt_c12_only: bool = False) -> str:
    """Run bounded H100 sm_90 kernel parity, VRAM, and C=6/9/12 throughput gate with 1B ETA estimate."""
    import time

    import torch

    from models.trapdoor24.kernels.verify import verify_sinkhorn_extremes
    from models.weaver29.model import Weaver29Transformer
    from models.weaver29.train import parse_args
    from shared.optim import weighted_cross_entropy_sum_and_z_loss

    gpu = torch.cuda.get_device_name()
    if torch.cuda.device_count() != 1 or "H100" not in gpu or not torch.cuda.is_bf16_supported():
        raise RuntimeError(f"Expected one BF16-capable H100, got {gpu}")

    cfg = parse_args(
        [
            "--stage",
            "1b",
            "--run-name",
            "preflight_h100",
            "--data-dir",
            LOCAL_SHARDS_DIR,
            "--micro-batch-size",
            str(int(micro_batch_size)),
            "--no-grad-ckpt",
            "--kernels",
            "custom",
            *_train_extra_args(pretrain_v2=True, ckpt_c12_only=ckpt_c12_only),
        ]
    )
    verify_sinkhorn_extremes(torch.device("cuda"))
    kernel_report = check_weaver29(cfg)

    # Probe exact training-path microbatch fwd+bwd latency & peak VRAM at C=6, C=9, C=12 on H100.
    model = Weaver29Transformer(cfg.model, cfg.kernels).cuda()
    ids = torch.randint(2, cfg.model.vocab_size, (micro_batch_size, 2048), device="cuda")
    targets = torch.randint(2, cfg.model.vocab_size, (micro_batch_size, 2048), device="cuda")
    tw = torch.ones((micro_batch_size, 2048), device="cuda", dtype=torch.float32)
    vm = torch.ones((micro_batch_size, 2048), device="cuda", dtype=torch.bool)
    weights_sum = float(tw.sum().item())
    valid_sum = float(vm.sum().item())

    depth_bench: dict[str, dict[str, float]] = {}
    for cyc in (6, 9, 12):
        # Warmup (includes flex_attention compilation for each depth)
        for _ in range(2):
            model.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, _, _ = model(
                    ids,
                    cycles=cyc,
                    intra_doc_mask=True,
                    use_flex_mask=True,
                    track_load=True,
                    active_mask=vm,
                )
            ce, _, _, z = weighted_cross_entropy_sum_and_z_loss(
                logits, targets, tw, valid_mask=vm, z_loss_coeff=cfg.z_loss_coeff
            )
            (ce / weights_sum + z / valid_sum).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip, error_if_nonfinite=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        n_iters = 6
        t0 = time.perf_counter()
        for _ in range(n_iters):
            model.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, _, _ = model(
                    ids,
                    cycles=cyc,
                    intra_doc_mask=True,
                    use_flex_mask=True,
                    track_load=True,
                    active_mask=vm,
                )
            ce, _, _, z = weighted_cross_entropy_sum_and_z_loss(
                logits, targets, tw, valid_mask=vm, z_loss_coeff=cfg.z_loss_coeff
            )
            (ce / weights_sum + z / valid_sum).backward()
        torch.cuda.synchronize()
        mb_ms = (time.perf_counter() - t0) * 1000.0 / n_iters
        tok_per_s = (micro_batch_size * 2048) / (mb_ms / 1000.0)
        peak_alloc_mib = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
        peak_res_mib = torch.cuda.max_memory_reserved() / (1024.0 * 1024.0)
        depth_bench[f"c{cyc}"] = {
            "mb_ms": round(mb_ms, 2),
            "tok_per_s": round(tok_per_s, 1),
            "peak_alloc_mib": round(peak_alloc_mib, 1),
            "peak_reserved_mib": round(peak_res_mib, 1),
        }
        print(
            f"  [C={cyc:2d} mb={micro_batch_size}] {mb_ms:6.1f} ms/mb | {tok_per_s:8,.0f} tok/s | "
            f"peak_alloc={peak_alloc_mib:,.0f} MiB (reserved={peak_res_mib:,.0f} MiB)",
            flush=True,
        )

    # Exact progressive-depth 1B token share: 62.25% C6 / 27.25% C9 / 10.50% C12 (+ ~15% overhead for opt/val/ckpts)
    est_compute_s = (
        622_500_000 / depth_bench["c6"]["tok_per_s"]
        + 272_500_000 / depth_bench["c9"]["tok_per_s"]
        + 105_000_000 / depth_bench["c12"]["tok_per_s"]
    )
    est_wall_hours = (est_compute_s * 1.15) / 3600.0

    out_path = Path("runs/weaver29/preflight_h100_v1.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "gpu": gpu,
        "torch": str(torch.__version__),
        "arch": model.ARCH,
        "params": model.count_parameters(),
        "data_recipe": "nextgen_1b_v1",
        "micro_batch_size": micro_batch_size,
        "ckpt_c12_only": ckpt_c12_only,
        "depth_bench": depth_bench,
        "est_1b_wall_hours": round(est_wall_hours, 2),
        "kernels": kernel_report,
    }
    try:
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    finally:
        runs.commit()
    print(
        f"[PASS] Weaver-29M H100 preflight | est 1B wall time ≈ {est_wall_hours:.2f}h -> {out_path}",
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
    micro_batch_size: int = 4,
) -> str:
    from models.weaver29.model import Weaver29Transformer
    from models.weaver29.train import parse_args

    return train_worker(
        run_name,
        resume,
        model_cls=Weaver29Transformer,
        parse_args=parse_args,
        expected_gpu="H100",
        runs=runs,
        pilot=pilot,
        pre_growth=pre_growth,
        stable_1b=stable_1b,
        stage=stage,
        extra_args=extra_args,
        check_model=check_weaver29,
        local_shards_dir=LOCAL_SHARDS_DIR,
        micro_batch_size=micro_batch_size,
    )


@app.function(**GPU_OPTIONS, timeout=2 * 3600)
def train_pilot(
    run_name: str,
    resume: bool = False,
    pretrain_v2: bool = True,
    ckpt_c12_only: bool = False,
    micro_batch_size: int = 4,
) -> str:
    return _train(
        run_name,
        resume,
        stage="pilot",
        extra_args=_train_extra_args(pretrain_v2=pretrain_v2, ckpt_c12_only=ckpt_c12_only),
        micro_batch_size=micro_batch_size,
    )


@app.function(**GPU_OPTIONS, timeout=8 * 3600)
def train_1b(
    run_name: str,
    resume: bool = False,
    pretrain_v2: bool = True,
    ckpt_c12_only: bool = False,
    micro_batch_size: int = 4,
) -> str:
    """Fresh 0 -> 1B Weaver-29M run on nextgen_1b_v1 (saves 400M pre-growth & 800M stable ckpts)."""
    return _train(
        run_name,
        resume,
        stage="1b",
        extra_args=_train_extra_args(pretrain_v2=pretrain_v2, ckpt_c12_only=ckpt_c12_only),
        micro_batch_size=micro_batch_size,
    )


@app.function(**GPU_OPTIONS, timeout=10 * 3600)
def extend_1b_to_2b(
    run_name: str,
    resume: bool = False,
    base_1b_run_name: str = RUN_1B,
) -> str:
    """Branch a fresh 1B run's 800M ckpt_stable.pt to 2B total tokens (+1.2B, zero repeats)."""
    base_dir = Path("runs/weaver29") / base_1b_run_name
    return _train(
        run_name,
        resume,
        stable_1b=base_dir / "ckpt_stable.pt",
        stage="continue_2b",
    )


@app.function(**GPU_OPTIONS, timeout=8 * 3600)
def continue_1b(
    run_name: str,
    resume: bool = False,
    pilot_run_name: str = RUN_PILOT,
    from_pre_growth: bool = False,
) -> str:
    pilot_dir = Path("runs/weaver29") / pilot_run_name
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
    pretrain_v2: bool = True,
    ckpt_c12_only: bool = False,
    micro_batch_size: int = 4,
) -> None:
    if check_image_only:
        print(check_image.remote())
        return
    if run_preflight:
        print(preflight.remote(micro_batch_size=micro_batch_size, ckpt_c12_only=ckpt_c12_only))
        return

    modes = sum(bool(x) for x in (fresh_1b, continue_to_1b, extend_to_2b))
    if modes > 1:
        raise ValueError("Choose at most one of --fresh-1b, --continue-to-1b, or --extend-to-2b")

    if fresh_1b:
        target_name = run_name or RUN_1B
        if target_name in (RUN_PILOT, EXTEND_2B, FULL_2B):
            raise ValueError("Fresh 1B run requires a distinct run name")
        if not should_launch(
            "weaver29", target_name, resume, data, runs, stage_hint="scripts/stage_nextgen_data.py"
        ):
            return
        print(
            train_1b.remote(
                target_name,
                resume,
                pretrain_v2,
                ckpt_c12_only,
                micro_batch_size,
            )
        )
        return

    if extend_to_2b:
        source_1b = base_1b_run_name or RUN_1B
        target_name = run_name or EXTEND_2B
        if target_name == source_1b:
            raise ValueError("The 1B base and 2B extension require separate run names")
        if not should_launch(
            "weaver29", target_name, resume, data, runs, stage_hint="scripts/stage_nextgen_data.py"
        ):
            return
        files = {f.path.lstrip("/") for f in runs.listdir("/", recursive=True)}
        needed = f"weaver29/{source_1b}/ckpt_stable.pt"
        if needed not in files:
            raise FileNotFoundError(f"2B extension requires the 800M pre-cooldown checkpoint: {needed}")
        print(extend_1b_to_2b.remote(target_name, resume, source_1b))
        return

    if continue_to_1b:
        source_pilot = pilot_run_name or RUN_PILOT
        target_name = run_name or CONTINUATION_1B
        if target_name == source_pilot:
            raise ValueError("The pilot and 1B continuation require separate run names")
        if not should_launch(
            "weaver29", target_name, resume, data, runs, stage_hint="scripts/stage_nextgen_data.py"
        ):
            return
        files = {f.path.lstrip("/") for f in runs.listdir("/", recursive=True)}
        source = f"weaver29/{source_pilot}/"
        needed = (
            {source + "ckpt_pre_growth.pt"}
            if from_pre_growth
            else {source + "ckpt_final.pt", source + "summary.json"}
        )
        if not needed <= files:
            missing = sorted(needed - files)
            raise FileNotFoundError(f"1B continuation requires completed Weaver-29M pilot files: {missing}")
        print(continue_1b.remote(target_name, resume, source_pilot, from_pre_growth))
        return

    target_name = run_name or RUN_PILOT
    if target_name in (RUN_1B, CONTINUATION_1B, EXTEND_2B, FULL_2B):
        raise ValueError("Pilot and 1B/2B runs require separate run names")
    if not should_launch(
        "weaver29", target_name, resume, data, runs, stage_hint="scripts/stage_nextgen_data.py"
    ):
        return
    print(
        train_pilot.remote(
            target_name,
            resume,
            pretrain_v2,
            ckpt_c12_only,
            micro_batch_size,
        )
    )
