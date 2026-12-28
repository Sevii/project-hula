"""Benchmark training throughput (tok/s, real non-pad tok/s, peak VRAM) across all four
Mantis-Raptor-Next models + ordinary Raptor under padded vs packed Loop-Fuel batches,
4096 vs 8192 microbatch budgets, and eager vs compiled inner Gear B cycle body.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import torch

from models.mantis_raptor import MantisRaptorModelConfig, MantisRaptorTransformer
from models.mantis_raptor_adaptive import (
    MantisRaptorAdaptiveModelConfig,
    MantisRaptorAdaptiveTransformer,
)
from models.mantis_raptor_asymmetric import (
    MantisRaptorAsymmetricModelConfig,
    MantisRaptorAsymmetricTransformer,
)
from models.mantis_raptor_memory import (
    MantisRaptorMemoryModelConfig,
    MantisRaptorMemoryTransformer,
)
from models.mantis_raptor_memory.parser import EventSpan
from models.mantis_raptor_split import (
    MantisRaptorSplitModelConfig,
    MantisRaptorSplitTransformer,
)
from shared.kernels.registry import KernelConfig


def _build_model(
    name: str, *, tiny: bool, device: torch.device, kernels: KernelConfig
) -> torch.nn.Module:
    base_kw: dict[str, Any] = {}
    if tiny:
        base_kw = {
            "vocab_size": 256,
            "d_model": 64,
            "n_q_heads": 4,
            "n_kv_heads": 2,
            "head_dim": 16,
            "d_ff_prelude": 128,
            "d_ff_sync": 128,
            "d_ff_coda": 128,
            "n_routed_experts": 4,
            "d_expert": 32,
            "mhc_sig_dim": 4,
            "mhc_delta_dim": 8,
            "mhc_hidden_dim": 8,
            "anchor_bottleneck": 8,
            "compare_rank": 8,
            "max_seq_len": 1024,
            "sinkhorn_iters": 3,
        }
    if name == "raptor_32_32":
        return MantisRaptorTransformer(MantisRaptorModelConfig(**base_kw), kernels).to(device)
    if name == "raptor_split_full":
        return MantisRaptorSplitTransformer(
            MantisRaptorSplitModelConfig(**base_kw, split_form="full"), kernels
        ).to(device)
    if name == "raptor_asym_a48":
        kw = {**base_kw, "n_routed_experts": 6 if tiny else 48, "n_compare_experts": 2 if tiny else 16}
        return MantisRaptorAsymmetricTransformer(
            MantisRaptorAsymmetricModelConfig(**kw), kernels
        ).to(device)
    if name == "raptor_asym_b48":
        kw = {**base_kw, "n_routed_experts": 2 if tiny else 16, "n_compare_experts": 6 if tiny else 48}
        return MantisRaptorAsymmetricTransformer(
            MantisRaptorAsymmetricModelConfig(**kw), kernels
        ).to(device)
    if name == "raptor_adaptive":
        return MantisRaptorAdaptiveTransformer(
            MantisRaptorAdaptiveModelConfig(**base_kw), kernels
        ).to(device)
    if name == "raptor_memory":
        return MantisRaptorMemoryTransformer(
            MantisRaptorMemoryModelConfig(**base_kw), kernels
        ).to(device)
    raise ValueError(f"Unknown model preset: {name!r}")


def _make_synthetic_events(batch_size: int, seq_len: int, n_events: int = 8) -> list[list[EventSpan]]:
    stride = max(12, seq_len // max(1, n_events + 1))
    events: list[EventSpan] = []
    pos = 4
    while len(events) < n_events and pos + 10 < seq_len:
        events.append(
            EventSpan(
                origin_start=pos,
                origin_end=pos + 3,
                action_start=pos + 3,
                action_end=pos + 5,
                outcome_start=pos + 5,
                outcome_end=pos + 8,
                boundary_pos=pos + 8,
                doc_id=0,
            )
        )
        pos += stride
    return [list(events) for _ in range(batch_size)]


def _bench_train_step(
    model: torch.nn.Module,
    *,
    batch_size: int,
    seq_len: int,
    cycles: int,
    intra_doc_mask: bool,
    pad_density: float,
    device: torch.device,
    warmup: int,
    repeats: int,
    with_events: bool = False,
) -> dict[str, float]:
    model.train()
    vocab = model.cfg.vocab_size
    eos_id = model.cfg.eos_id
    x = torch.randint(3, vocab, (batch_size, seq_len), device=device)
    if intra_doc_mask:
        # Insert realistic EOS doc boundaries (~every 256 tokens)
        step = max(64, seq_len // 4)
        for p in range(step - 1, seq_len - 1, step):
            x[:, p] = eos_id
    y = torch.randint(3, vocab, (batch_size, seq_len), device=device)
    active_mask = torch.ones((batch_size, seq_len), dtype=torch.bool, device=device)
    if pad_density < 1.0:
        keep = max(1, int(seq_len * pad_density))
        active_mask[:, keep:] = False

    extra_kw: dict[str, Any] = {}
    if with_events:
        extra_kw["events"] = _make_synthetic_events(batch_size, seq_len)

    use_bf16 = device.type == "cuda"

    def _sync() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def _step() -> None:
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            _, loss, _ = model(
                x,
                targets=y,
                cycles=cycles,
                intra_doc_mask=intra_doc_mask,
                use_flex_mask=intra_doc_mask,
                track_load=True,
                active_mask=active_mask,
                **extra_kw,
            )
        assert loss is not None
        loss.backward()

    for _ in range(warmup):
        _step()
    _sync()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    times: list[float] = []
    for _ in range(repeats):
        _sync()
        t0 = time.perf_counter()
        _step()
        _sync()
        times.append(time.perf_counter() - t0)

    med_s = statistics.median(times)
    total_toks = batch_size * seq_len
    real_toks = int(active_mask.sum().item())
    peak_mib = (
        torch.cuda.max_memory_allocated(device) / (1024 * 1024)
        if device.type == "cuda"
        else 0.0
    )
    return {
        "median_ms": med_s * 1000.0,
        "total_tok_s": total_toks / max(1e-9, med_s),
        "real_tok_s": real_toks / max(1e-9, med_s),
        "peak_vram_mib": peak_mib,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        nargs="+",
        default=[
            "raptor_32_32",
            "raptor_split_full",
            "raptor_asym_a48",
            "raptor_asym_b48",
            "raptor_adaptive",
            "raptor_memory",
        ],
    )
    parser.add_argument("--cycles", type=int, nargs="+", default=[6, 9, 12])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--kernels", choices=("torch", "custom"), default="custom")
    parser.add_argument("--compile-cycle", action="store_true")
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    device = torch.device(args.device)
    k_mode = args.kernels if device.type == "cuda" else "torch"
    kernels = KernelConfig(default=k_mode, overrides={"mantis_compare_decode": "torch"})

    scenarios = (
        [
            ("padded_4k", 4, 32, False, 0.62),
            ("packed_4k", 4, 32, True, 0.96),
        ]
        if args.tiny
        else [
            ("padded_4k", 8, 512, False, 0.62),
            ("packed_4k", 4, 1024, True, 0.96),
            ("packed_8k", 8, 1024, True, 0.96),
        ]
    )

    report: dict[str, Any] = {
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "kernels": k_mode,
        "compile_cycle": bool(args.compile_cycle),
        "models": {},
    }

    for name in args.models:
        torch.manual_seed(1729)
        model = _build_model(name, tiny=args.tiny, device=device, kernels=kernels)
        if args.compile_cycle and device.type == "cuda" and hasattr(model, "compile_cycle_body"):
            model.compile_cycle_body(dynamic=True)
        results: dict[str, Any] = {"params": sum(p.numel() for p in model.parameters()), "runs": {}}
        with_events = name == "raptor_memory"
        for scen_name, bs, sl, intra, density in scenarios:
            for cyc in args.cycles:
                key = f"{scen_name}_c{cyc}"
                stats = _bench_train_step(
                    model,
                    batch_size=bs,
                    seq_len=sl,
                    cycles=cyc,
                    intra_doc_mask=intra,
                    pad_density=density,
                    device=device,
                    warmup=args.warmup,
                    repeats=args.repeats,
                    with_events=with_events,
                )
                results["runs"][key] = stats
                print(
                    f"{name:18s} {key:14s} | total={stats['total_tok_s']:8,.0f} tok/s | "
                    f"real={stats['real_tok_s']:8,.0f} tok/s | vram={stats['peak_vram_mib']:6.0f} MiB",
                    flush=True,
                )
        report["models"][name] = results
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    args.out.expanduser().parent.mkdir(parents=True, exist_ok=True)
    args.out.expanduser().write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
