"""Capture one Portia expert workload, then compare BF16 grouped and per-expert GEMMs."""

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F

from shared.kernels.torch_ops import swiglu_torch

ORDER = ("grouped", "loop", "loop", "grouped")
BLOCK = 256
TOLERANCE = 0.02  # Relative L2, independently for each output and gradient.


def write_json(path, record):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def per_expert(x, w, sizes):
    # Unbind once so backward avoids constructing a full weight gradient per slice.
    return torch.cat(
        [part @ weight for part, weight in zip(x.split(sizes), w.unbind(), strict=True)]
    )


def project(backend, x, w, sizes, offsets):
    if backend == "grouped":
        return F.grouped_mm(x, w, offs=offsets)
    if backend == "loop":
        return per_expert(x, w, sizes)
    raise ValueError(backend)


def replay(backend, case, weights):
    x, dy, sizes, offsets = case
    gu, down = weights
    gate, up = project(backend, x, gu, sizes, offsets).chunk(2, dim=-1)
    y = project(backend, swiglu_torch(gate, up), down, sizes, offsets)
    dx, dgu, dd = torch.autograd.grad(y, (x, gu, down), dy)
    return {"output": y.detach(), "dx": dx, "dgate_up": dgu, "ddown": dd}


def capture(checkpoint, directory):
    from models.mantis50 import training as tr
    from models.portia28.train import Portia28Transformer, parse_args

    cfg = parse_args(
        ["--run-name", checkpoint.parent.name, "--resume-from", str(checkpoint)]
    )
    state = tr.load_checkpoint(checkpoint, arch=Portia28Transformer.ARCH)
    if state["step"] != 16000 or cfg.model.n_routed_experts != 32:
        raise ValueError("Expected Portia at 16,000 with 32 routed experts")
    loader = tr.training_loader(cfg, tr.build_role_weights_for_cfg(cfg))
    schedule = cfg.build_depth_schedule()
    model = Portia28Transformer(cfg.model, cfg.kernels).cuda().train()
    opt = tr.build_optimizer(cfg, model)
    device = torch.device("cuda")
    cfg.restore_checkpoint(state, model, opt, loader, schedule, device)
    seen = state["tokens_seen"]
    # Replay the input stream only. No optimizer updates or training log writes.
    for step in range(16001, 16232):
        batch = tr.next_batch(
            cfg, loader, seen, device if step == 16231 else torch.device("cpu")
        )
        cycles = schedule.next_depth()
        seen += cfg.current_batch_tokens(seen)
    if cycles != 6 or batch.global_valid_tokens != 64231:
        raise ValueError("Unexpected data or depth at step 16,231")
    model.cfg.grad_checkpoint_burrow = False  # C6 has no activation recomputation.
    native = F.grouped_mm
    records = []
    weights = {}

    def capture_projection(x, w, *, offs):
        out = native(x, w, offs=offs)
        if x.shape[1] == cfg.model.d_model:
            records.append({"x": x.detach(), "offsets": offs.detach()})
            weights["gate_up"] = w.detach()
        elif x.shape[1] == cfg.model.d_expert:
            row = records[-1]
            weights["down"] = w.detach()

            def record_grad(grad):
                row["dy"] = grad.detach()

            out.register_hook(record_grad)
        else:
            raise ValueError(f"Unexpected expert input shape {x.shape}")
        return out

    # This patch exists only in the standalone capture process.
    with patch.object(F, "grouped_mm", capture_projection):
        tr._gradients(
            cfg, model, opt, replace(batch, microbatches=batch.microbatches[:1]), cycles
        )
    if len(records) != cycles or any("dy" not in r for r in records):
        raise RuntimeError("Incomplete capture of the routed projections")
    samples = []
    for row in records:
        samples.append({key: val.cpu().contiguous() for key, val in row.items()})
    payload = {
        "samples": samples,
        **{k: v.transpose(1, 2).contiguous().cpu() for k, v in weights.items()},
    }
    if any(not r["dy"].count_nonzero() for r in samples):
        raise ValueError("Captured a zero upstream gradient")
    torch.save(payload, directory / "inputs.pt")
    print(f"Captured {len(samples)} cycles at fixed step-16000 weights", flush=True)


def cases_for(payload, device):
    weights = tuple(
        payload[key].to(device).transpose(1, 2).requires_grad_()
        for key in ("gate_up", "down")
    )
    groups = weights[0].shape[0]
    cases = {}

    def add(name, x, dy, sizes):
        if (
            len(sizes) != groups
            or min(sizes) < 0
            or sum(sizes) != x.shape[0]
            or dy.shape != x.shape
        ):
            raise ValueError(f"Invalid routing for {name}")
        offsets = torch.tensor(sizes, device=device).cumsum(0, dtype=torch.int32)
        cases[name] = (x, dy, sizes, offsets)

    for i, sample in enumerate(payload["samples"]):
        x = sample["x"].to(device).requires_grad_()
        dy = sample["dy"].to(device)
        sizes = (
            sample["offsets"].diff(prepend=torch.zeros(1, dtype=torch.int32)).tolist()
        )
        add(f"cycle_{i + 1}", x, dy, sizes)

    # Change only the segment boundaries on the final real pair. Top-2 routing
    # limits the busiest expert to half of the assignments.
    def spread(total, n):
        return [total // n + int(i < total % n) for i in range(n)]

    rows = x.shape[0]
    add("balanced", x, dy, spread(rows, groups))
    add("empty", x, dy, [v for n in spread(rows, groups // 2) for v in (0, n)])
    add("skew", x, dy, [rows // 2, *spread(rows - rows // 2, groups - 1)])
    return cases, weights


def compare(a, b):
    metrics = {}
    for key, ref in a.items():
        actual = b[key]
        if actual.shape != ref.shape or actual.dtype != ref.dtype:
            raise ValueError(f"Incompatible tensors for {key}")
        diff = actual.float() - ref.float()
        rel = (diff.norm() / ref.float().norm().clamp_min(1e-30)).item()
        metrics[key] = {"relative_l2": rel, "max_abs": diff.abs().max().item()}
    return metrics


def check(cases, weights, directory):
    results = {}
    for name, case in cases.items():
        print(f"Checking {name}", flush=True)
        ref = replay("loop", case, weights)
        candidate = replay("grouped", case, weights)
        results[name] = compare(ref, candidate)
        write_json(directory / "parity.json", results)
    if any(
        m["relative_l2"] > TOLERANCE for row in results.values() for m in row.values()
    ):
        raise ValueError(f"Relative L2 exceeded {TOLERANCE}")


def stress(backend, cases, weights, blocks, directory):
    names = list(cases)
    times = []
    for name in names:
        replay(backend, cases[name], weights)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    with (directory / "progress.jsonl").open("w") as log:
        for block in range(blocks):
            start = time.perf_counter()
            for i in range(block * BLOCK, (block + 1) * BLOCK):
                name = names[i % len(names)]
                try:
                    result = replay(backend, cases[name], weights)
                except Exception:
                    print(
                        f"Error surfaced at {backend} iteration {i}, case {name}",
                        flush=True,
                    )
                    raise
            torch.cuda.synchronize()
            seconds = time.perf_counter() - start
            times.append(seconds)
            if not all(t.isfinite().all().item() for t in result.values()):
                raise FloatingPointError(f"Nonfinite {backend} sample at block {block}")
            row = {
                "ts": time.time(),
                "completed": (block + 1) * BLOCK,
                "seconds": seconds,
                "last_case": name,
            }
            print(json.dumps(row), file=log, flush=True)
            if block % 8 == 0:
                print(backend, row, flush=True)
    return {
        "iterations": blocks * BLOCK,
        "seconds": sum(times),
        "median_ms_per_iteration": statistics.median(times) * 1000 / BLOCK,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
    }


def worker(args):
    out = args.out / args.worker
    out.mkdir()
    phase = args.worker.split("_")[-1]
    print(f"{phase} pid={os.getpid()} time={time.time()}", flush=True)
    torch.set_num_threads(2)
    if not torch.cuda.is_bf16_supported() or not hasattr(F, "grouped_mm"):
        raise RuntimeError("Requires CUDA BF16 and torch.nn.functional.grouped_mm")
    if phase == "capture":
        capture(args.checkpoint, out)
        return
    payload = torch.load(
        args.out / "capture/inputs.pt", map_location="cpu", weights_only=True
    )
    cases, weights = cases_for(payload, "cuda")
    if any(
        t.dtype != torch.bfloat16
        for t in (*weights, *(v for c in cases.values() for v in c[:2]))
    ):
        raise ValueError("Expected all BF16 inputs, weights and upstream gradients")
    write_json(out / "cases.json", {k: v[2] for k, v in cases.items()})
    if phase == "check":
        check(cases, weights, out)
    else:
        write_json(out / "timing.json", stress(phase, cases, weights, args.blocks, out))


def watchdog_events(start):
    """Collect only NVIDIA stall records for this worker's time window."""
    try:
        result = subprocess.run(
            [
                "journalctl",
                "-k",
                "-b",
                "--since",
                f"@{int(start)}",
                "--no-pager",
                "-o",
                "short-precise",
                "-g",
                "NVRM: (Xid|krcWatchdog)",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode not in (0, 1) or result.stderr:
        return None
    return [line for line in result.stdout.splitlines() if "NVRM:" in line]


def run(args):
    from shared.provenance import sha256_file

    args.out.mkdir(parents=True, exist_ok=True)
    root = args.out
    args.out = root / str(time.time_ns())
    args.out.mkdir()
    print(f"Results: {args.out}", flush=True)
    report = {
        "directory": str(args.out),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "checkpoint": str(args.checkpoint),
        "sha256": sha256_file(args.checkpoint),
        "input_step": 16231,
        "microbatch": 0,
        "fixed_weights_step": 16000,
        "relative_l2_limit": TOLERANCE,
        "iterations_per_trial": args.blocks * BLOCK,
        "order": ORDER,
        "phases": [],
    }
    report["gpu"] = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version,power.limit", "--format=csv"],
        text=True,
    ).strip()
    phases = ["capture", "check", *(f"{i}_{arm}" for i, arm in enumerate(ORDER))]
    failed = set()
    for name in phases:
        arm = name.split("_")[-1]
        if arm in failed:
            continue
        row = {"name": name, "start": time.time()}
        report["phases"].append(row)
        write_json(args.out / "report.json", report)
        cmd = [
            sys.executable,
            "-m",
            "scripts.portia_grouped_mm",
            "--checkpoint",
            str(args.checkpoint),
            "--out",
            str(args.out),
            "--blocks",
            str(args.blocks),
            "--worker",
            name,
        ]
        # A poisoned CUDA context must not carry over to the other arm.
        with (args.out / f"{name}.log").open("w") as log:
            try:
                rc = subprocess.run(
                    cmd, check=False, stdout=log, stderr=subprocess.STDOUT, timeout=900
                ).returncode
            except subprocess.TimeoutExpired:
                rc = 124
        row.update(
            returncode=rc, end=time.time(), watchdog=watchdog_events(row["start"])
        )
        if name == "capture" and rc == 0:
            report["fixture_sha256"] = sha256_file(args.out / "capture/inputs.pt")
        print(name, row, flush=True)
        for key in ("timing", "parity"):
            path = args.out / name / f"{key}.json"
            if path.exists():
                row[key] = json.loads(path.read_text())
        if rc:
            failed.add(arm)
            tail = (args.out / f"{name}.log").read_text()[-2000:]
            print(tail, flush=True)
            row["error"] = tail
        write_json(args.out / "report.json", report)
        if rc and name in ("capture", "check"):
            break
    if failed:
        raise SystemExit(f"Failed: {sorted(failed)}. See {args.out}/report.json")
    medians = {
        arm: statistics.mean(
            r["timing"]["median_ms_per_iteration"]
            for r in report["phases"]
            if r["name"].endswith("_" + arm)
        )
        for arm in set(ORDER)
    }
    report["mean_trial_medians_ms"] = medians
    report["loop_over_grouped_time"] = medians["loop"] / medians["grouped"]
    write_json(args.out / "report.json", report)
    write_json(root / "summary.json", report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--blocks", type=int, default=72)
    p.add_argument("--worker", help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.blocks < 1:
        p.error("blocks must be positive")
    if args.worker:
        worker(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
