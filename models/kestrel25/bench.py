"""Step 3 RTX 5070 Ti VRAM & throughput gate for Kestrel-25M vs Trapdoor-24M.

Pass bars (docs/model_concepts/kestrel25_concept.md):
  - Memory gate at R=16 (65,536 tok/update, B_micro in {2, 4}): peak_reserved <= 12.0 GiB, free >= 2.0 GiB
  - Apples-to-apples compiled training tok/s at R=12 and R=16 vs Trapdoor-24M (custom kernels)
  - Prefill (T=512, 2048) + B=1 / B=32 decode (eager + CUDA-graphed) at R=12
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

import models.trapdoor24.kernels  # noqa: F401
from models.kestrel25.config import Kestrel25ModelConfig, Kestrel25TrainConfig
from models.kestrel25.model import Kestrel25Transformer
from models.trapdoor24.config import Trapdoor24ModelConfig, Trapdoor24TrainConfig
from models.trapdoor24.model import Trapdoor24KVCache, Trapdoor24Transformer
from shared.kernels.registry import KernelConfig
from shared.muon import MuonAdamW
from shared.optim import weighted_cross_entropy_sum_and_z_loss


def _kestrel_kernels(backend: str) -> KernelConfig:
    if backend == "custom":
        return KernelConfig(
            default="torch",
            overrides={
                "trapdoor_sinkhorn": "custom",
                "trapdoor_mhc_scatter_combine": "custom",
                "trapdoor_mhc_mix_writeback": "custom",
                "kestrel_film_swiglu": "custom",
            },
        )
    return KernelConfig(default="torch")


def _trapdoor_kernels(backend: str) -> KernelConfig:
    if backend == "custom":
        return KernelConfig(
            default="torch",
            overrides={
                "trapdoor_sinkhorn": "custom",
                "trapdoor_mhc_scatter_combine": "custom",
                "trapdoor_mhc_mix_writeback": "custom",
                "trapdoor_moe_decode": "custom",
            },
        )
    return KernelConfig(default="torch")


def _bench_train_one(
    arch: str,
    *,
    r_burrow: int,
    b_micro: int,
    seq_len: int,
    batch_tokens: int,
    optimizer_kind: str,
    kernels_backend: str,
    grad_ckpt: bool,
    n_warmup: int,
    n_steps: int,
    device: torch.device,
) -> dict:
    accum = max(1, batch_tokens // (b_micro * seq_len))
    if arch == "kestrel25":
        tcfg = Kestrel25TrainConfig()
        tcfg.model.max_seq_len = seq_len
        tcfg.model.grad_checkpoint_burrow = grad_ckpt
        raw: torch.nn.Module = Kestrel25Transformer(tcfg.model, _kestrel_kernels(kernels_backend)).to(device)
        assert raw.count_parameters() == tcfg.model.expected_param_count()
        flops_tok = tcfg.model.training_flops_per_token(seq_len, r_burrow=r_burrow)
    else:
        tcfg = Trapdoor24TrainConfig.for_stage("trapdoor24")
        tcfg.model.max_seq_len = seq_len
        tcfg.model.grad_checkpoint_burrow = grad_ckpt
        raw = Trapdoor24Transformer(tcfg.model, _trapdoor_kernels(kernels_backend)).to(device)
        assert raw.count_parameters() == tcfg.model.expected_param_count()
        flops_tok = tcfg.model.training_flops_per_token(seq_len, r_burrow=r_burrow)

    model = torch.compile(raw) if device.type == "cuda" else raw
    if optimizer_kind == "muon":
        opt: torch.optim.Optimizer = MuonAdamW(
            raw.param_groups(tcfg.weight_decay, use_muon=True, muon_weight_decay=tcfg.muon_weight_decay, core_lr_mult=0.7),
            muon_lr=tcfg.muon_lr,
            adam_lr=tcfg.peak_lr,
        )
    else:
        opt = torch.optim.AdamW(
            raw.param_groups(tcfg.weight_decay, use_muon=False),
            lr=tcfg.peak_lr,
            betas=(tcfg.beta1, tcfg.beta2),
            eps=tcfg.adam_eps,
            fused=(device.type == "cuda"),
        )

    x = torch.randint(2, tcfg.model.vocab_size, (b_micro, seq_len), device=device)
    x[:, 83::84] = tcfg.model.eos_id
    y = torch.randint(2, tcfg.model.vocab_size, (b_micro, seq_len), device=device)
    w = torch.ones((b_micro, seq_len), dtype=torch.float32, device=device)
    w[x == tcfg.model.eos_id] = 0.0
    g_w = float(w.sum().item()) * accum
    g_v = int((w > 0).sum().item()) * accum

    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize()

    t0 = 0.0
    for step in range(n_warmup + n_steps):
        if step == n_warmup:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        for _ in range(accum):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, _, _ = model(x, targets=None, r_burrow=r_burrow, track_load=True)
            ce_sum, _, _, z_sum = weighted_cross_entropy_sum_and_z_loss(logits, y, w, z_loss_coeff=tcfg.z_loss_coeff)
            (ce_sum / g_w + z_sum / max(1, g_v)).backward()
        torch.nn.utils.clip_grad_norm_(raw.parameters(), 1.0)
        opt.step()
        raw.update_load_balance_biases(tcfg.load_balance_eta)

    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    tok_s = (n_steps * batch_tokens) / max(dt, 1e-6)
    tf_s = (tok_s * flops_tok) / 1e12
    alloc_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
    res_gib = torch.cuda.max_memory_reserved(device) / (1024**3)
    free_b, total_b = torch.cuda.mem_get_info(device)
    free_gib = free_b / (1024**3)
    passed = (res_gib <= 12.0) and (free_gib >= 2.0)
    res = {
        "arch": arch,
        "r_burrow": r_burrow,
        "b_micro": b_micro,
        "grad_ckpt": grad_ckpt,
        "tok_s": round(tok_s, 1),
        "tflops": round(tf_s, 2),
        "alloc_gib": round(alloc_gib, 2),
        "res_gib": round(res_gib, 2),
        "free_gib": round(free_gib, 2),
        "total_gib": round(total_b / (1024**3), 1),
        "gate_pass": passed,
    }
    print(
        f"  [{arch:10s} R={r_burrow:2d} B={b_micro} ckpt={int(grad_ckpt)}] "
        f"{tok_s/1e3:6.1f}k tok/s ({tf_s:5.1f} TF/s) | alloc={alloc_gib:5.2f} res={res_gib:5.2f} free={free_gib:5.2f} GiB | "
        f"{'PASS' if passed else 'FAIL'}",
        flush=True,
    )
    del model, raw, opt
    torch.cuda.empty_cache()
    return res


@torch.inference_mode()
def _bench_decode_one(arch: str, *, r_burrow: int, kernels_backend: str, device: torch.device) -> dict:
    if arch == "kestrel25":
        cfg = Kestrel25ModelConfig()
        model = Kestrel25Transformer(cfg, _kestrel_kernels(kernels_backend)).to(device).eval()
    else:
        cfg = Trapdoor24ModelConfig()
        model = Trapdoor24Transformer(cfg, _trapdoor_kernels(kernels_backend)).to(device).eval()

    out: dict = {"arch": arch, "r_burrow": r_burrow}
    for plen in (512, 2048):
        cache = model.make_cache(batch_size=1, max_seq_len=cfg.max_seq_len, dtype=torch.bfloat16, device=device)
        prompt = torch.randint(2, cfg.vocab_size, (1, plen), device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for _ in range(3):
                cache.seq_len = 0
                if arch == "kestrel25":
                    model(prompt[:, :-1], r_burrow=0, cache=cache, prefix_only=True)
                else:
                    model(prompt[:, :-1], r_burrow=0, cache=cache)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        n_rep = 12
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for _ in range(n_rep):
                cache.seq_len = 0
                if arch == "kestrel25":
                    model(prompt[:, :-1], r_burrow=0, cache=cache, prefix_only=True)
                else:
                    model(prompt[:, :-1], r_burrow=0, cache=cache)
        torch.cuda.synchronize()
        out[f"prefill_{plen}_ms"] = round((time.perf_counter() - t0) * 1000.0 / n_rep, 2)

    # B=1 decode (eager + CUDA Graph) at T=512
    cache = model.make_cache(batch_size=1, max_seq_len=cfg.max_seq_len, dtype=torch.bfloat16, device=device)
    prompt = torch.randint(2, cfg.vocab_size, (1, 512), device=device)
    trigger = prompt[:, -1:]
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        model(prompt[:, :-1], r_burrow=0, cache=cache)
        for _ in range(8):
            cache.seq_len = 511
            model(trigger, r_burrow=r_burrow, cache=cache)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(40):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            cache.seq_len = 511
            model(trigger, r_burrow=r_burrow, cache=cache)
    torch.cuda.synchronize()
    out["b1_eager_ms"] = round((time.perf_counter() - t0) * 1000.0 / 40.0, 3)

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(5):
            cache.seq_len = 511
            model(trigger, r_burrow=r_burrow, cache=cache)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    cache.seq_len = 511
    with torch.cuda.graph(g), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _o = model(trigger, r_burrow=r_burrow, cache=cache)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(200):
        g.replay()
    torch.cuda.synchronize()
    out["b1_graph_ms"] = round((time.perf_counter() - t0) * 1000.0 / 200.0, 3)
    out["b1_graph_tok_s"] = round(1000.0 / out["b1_graph_ms"], 1)

    # B=32 batched decode at T=512
    cache32 = model.make_cache(batch_size=32, max_seq_len=cfg.max_seq_len, dtype=torch.bfloat16, device=device)
    prompt32 = torch.randint(2, cfg.vocab_size, (32, 512), device=device)
    trig32 = prompt32[:, -1:]
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        model(prompt32[:, :-1], r_burrow=0, cache=cache32)
        for _ in range(5):
            cache32.seq_len = 511
            model(trig32, r_burrow=r_burrow, cache=cache32)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(30):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            cache32.seq_len = 511
            model(trig32, r_burrow=r_burrow, cache=cache32)
    torch.cuda.synchronize()
    ms32 = (time.perf_counter() - t0) * 1000.0 / 30.0
    out["b32_eager_ms"] = round(ms32, 3)
    out["b32_tok_s"] = round(32000.0 / ms32, 1)

    print(
        f"  [{arch:10s} decode R={r_burrow:2d}] prefill512={out['prefill_512_ms']}ms prefill2048={out['prefill_2048_ms']}ms "
        f"| B1 graph={out['b1_graph_ms']}ms ({out['b1_graph_tok_s']} tok/s) eager={out['b1_eager_ms']}ms "
        f"| B32={out['b32_eager_ms']}ms ({out['b32_tok_s']} tok/s)",
        flush=True,
    )
    del model, cache, cache32
    torch.cuda.empty_cache()
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--optimizer", default="muon", choices=("adamw", "muon"))
    p.add_argument("--kernels", default="custom", choices=("torch", "custom"))
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--out-json", type=Path, default=None)
    args = p.parse_args()

    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    train_rows = []
    print("=== Compiled Training Head-to-Head (B_micro=4, T=2048, 65,536 tok/update) ===", flush=True)
    for r in (12, 16):
        for arch in ("trapdoor24", "kestrel25"):
            train_rows.append(
                _bench_train_one(
                    arch,
                    r_burrow=r,
                    b_micro=4,
                    seq_len=2048,
                    batch_tokens=65_536,
                    optimizer_kind=args.optimizer,
                    kernels_backend=args.kernels,
                    grad_ckpt=(r == 16),
                    n_warmup=3,
                    n_steps=args.steps,
                    device=device,
                )
            )
    # Also test Kestrel R=16 without grad_ckpt to see if it fits natively under 12 GiB!
    train_rows.append(
        _bench_train_one(
            "kestrel25",
            r_burrow=16,
            b_micro=4,
            seq_len=2048,
            batch_tokens=65_536,
            optimizer_kind=args.optimizer,
            kernels_backend=args.kernels,
            grad_ckpt=False,
            n_warmup=3,
            n_steps=args.steps,
            device=device,
        )
    )

    print("\n=== Decode Head-to-Head (R=12, T=512 & 2048) ===", flush=True)
    decode_rows = [
        _bench_decode_one(arch, r_burrow=12, kernels_backend=args.kernels, device=device)
        for arch in ("trapdoor24", "kestrel25")
    ]

    summary = {"train": train_rows, "decode": decode_rows}
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2) + "\n")
        print(f"\nSaved -> {args.out_json}")


if __name__ == "__main__":
    main()
