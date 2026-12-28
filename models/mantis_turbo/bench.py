"""Mantis-Turbo RTX 5070 Ti VRAM & throughput gate (Pilot Step 1) + generation latency bench (Pilot Step 5).

Training gate pass bar (matching Hula hardware discipline):
  - 20 warmed-up worst-case `cycles=12` full-BPTT updates at `batch_tokens = 65,536`, `T = 2,048`
  - `peak_reserved <= 12.0 GiB` AND `free_device_mem >= 2.0 GiB`
  - Optional `--grad-ckpt-compare` / `--grad-ckpt-burrow` if full BPTT exceeds 12 GiB

Generation latency bench (Pilot Step 5):
  - Batches 1 and 32, prompts 512 and 1,920, 128 generated tokens
  - Reports TTFT (first-token latency), median ms/tok, p95 ms/tok, and tok/s across cycles (6, 9, 12)
"""

from __future__ import annotations

import argparse
import statistics
import time

import torch

from models.mantis_turbo.config import MantisTurboModelConfig, MantisTurboTrainConfig
from models.mantis_turbo.model import MantisTurboTransformer
from models.trapdoor24.config import Trapdoor24ModelConfig, Trapdoor24TrainConfig
from models.trapdoor24.model import Trapdoor24Transformer
from shared.kernels.registry import KernelConfig
from shared.muon import MuonAdamW
from shared.optim import weighted_cross_entropy_sum_and_z_loss

CUSTOM_OVERRIDES = {
    "trapdoor_sinkhorn": "custom",
    "trapdoor_mhc_scatter_combine": "custom",
    "trapdoor_mhc_mix_writeback": "custom",
    "trapdoor_moe_decode": "custom",
    "mantis_compare_prep": "custom",
    "mantis_compare_writeback": "custom",
    "mantis_compare_decode": "custom",
}


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def _resolve_device(dev: str | None) -> torch.device:
    if dev:
        return torch.device(dev)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def bench_training_gate(
    *,
    optimizer_kind: str = "muon",
    micro_batches: tuple[int, ...] = (2, 4),
    seq_len: int = 2048,
    batch_tokens: int = 65_536,
    cycles: int = 12,
    compile_model: bool = True,
    grad_ckpt_compare: bool = False,
    grad_ckpt_burrow: bool = False,
    kernels_mode: str = "custom",
    intra_doc_mask: bool = True,
    n_warmup: int = 3,
    n_steps: int = 20,
    compare_trapdoor: bool = False,
    device_str: str | None = None,
) -> None:
    device = _resolve_device(device_str)
    use_bf16 = device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        torch._dynamo.config.cache_size_limit = 32

    kcfg = KernelConfig(default="torch", overrides=dict(CUSTOM_OVERRIDES) if kernels_mode == "custom" else {})

    print(
        f"[mantis_turbo.bench] TRAIN GATE | opt={optimizer_kind} T={seq_len} cycles={cycles} "
        f"compile={compile_model} ckpt_B={grad_ckpt_compare} ckpt_AB={grad_ckpt_burrow} "
        f"kernels={kernels_mode} intra_doc={intra_doc_mask} device={device}"
    )

    arms: list[tuple[str, int]] = [("mantis_turbo", cycles)]
    if compare_trapdoor:
        paired_rb = {6: 8, 9: 12, 12: 16}.get(cycles, cycles)
        arms.append(("trapdoor24", paired_rb))

    for arm_name, depth in arms:
        print(f"\n--- Arm: {arm_name} (depth={depth}) ---")
        for b_micro in micro_batches:
            accum = batch_tokens // (b_micro * seq_len)
            if accum < 1:
                continue

            if arm_name == "mantis_turbo":
                tcfg = MantisTurboTrainConfig.for_stage("mantis_turbo")
                tcfg.model.max_seq_len = seq_len
                tcfg.model.grad_checkpoint_compare = grad_ckpt_compare
                tcfg.model.grad_checkpoint_burrow = grad_ckpt_burrow
                tcfg.model.intra_doc_mask = intra_doc_mask
                raw: torch.nn.Module = MantisTurboTransformer(tcfg.model, kcfg).to(device)
                assert raw.count_parameters() == tcfg.model.expected_param_count()
                flops_tok = tcfg.model.training_flops_per_token(seq_len, cycles=depth)
                vocab_size = tcfg.model.vocab_size
                eos_id = tcfg.model.eos_id
                z_coeff = tcfg.z_loss_coeff
                lb_eta = tcfg.load_balance_eta
                wd, mwd, mlr, plr, clm = tcfg.weight_decay, tcfg.muon_weight_decay, tcfg.muon_lr, tcfg.peak_lr, tcfg.core_lr_mult
            else:
                tcfg_td = Trapdoor24TrainConfig.for_stage("trapdoor24")
                tcfg_td.model.max_seq_len = seq_len
                tcfg_td.model.grad_checkpoint_burrow = grad_ckpt_burrow
                tcfg_td.model.intra_doc_mask = intra_doc_mask
                raw = Trapdoor24Transformer(tcfg_td.model, kcfg).to(device)
                assert raw.count_parameters() == tcfg_td.model.expected_param_count()
                flops_tok = tcfg_td.model.training_flops_per_token(seq_len, r_burrow=depth)
                vocab_size = tcfg_td.model.vocab_size
                eos_id = tcfg_td.model.eos_id
                z_coeff = tcfg_td.z_loss_coeff
                lb_eta = tcfg_td.load_balance_eta
                wd, mwd, mlr, plr, clm = tcfg_td.weight_decay, 0.05, tcfg_td.muon_lr, tcfg_td.peak_lr, 0.7

            model = torch.compile(raw) if (compile_model and device.type == "cuda") else raw
            if optimizer_kind == "muon":
                opt: torch.optim.Optimizer = MuonAdamW(
                    raw.param_groups(wd, use_muon=True, muon_weight_decay=mwd, core_lr_mult=clm),
                    muon_lr=mlr,
                    adam_lr=plr,
                    muon_weight_decay=mwd,
                    adam_weight_decay=wd,
                )
            else:
                opt = torch.optim.AdamW(
                    raw.param_groups(wd, use_muon=False),
                    lr=plr,
                    betas=(0.9, 0.95),
                    eps=1e-8,
                    fused=(device.type == "cuda"),
                )

            x = torch.randint(2, vocab_size, (b_micro, seq_len), device=device)
            x[:, 83::84] = eos_id
            y = torch.randint(2, vocab_size, (b_micro, seq_len), device=device)
            w = torch.ones((b_micro, seq_len), dtype=torch.float32, device=device)
            w[x == eos_id] = 0.0
            g_w = float(w.sum().item()) * accum
            g_v = int((w > 0).sum().item()) * accum

            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            _sync(device)

            t0 = 0.0
            for step in range(n_warmup + n_steps):
                if step == n_warmup:
                    _sync(device)
                    t0 = time.perf_counter()
                opt.zero_grad(set_to_none=True)
                raw.reset_load_stats()
                for _ in range(accum):
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        if arm_name == "mantis_turbo":
                            logits, _, _ = model(x, targets=None, cycles=depth, track_load=True)
                        else:
                            logits, _, _ = model(x, targets=None, r_burrow=depth, track_load=True)
                    ce_sum, _, _, z_sum = weighted_cross_entropy_sum_and_z_loss(logits, y, w, z_loss_coeff=z_coeff)
                    (ce_sum / g_w + z_sum / max(1, g_v)).backward()
                torch.nn.utils.clip_grad_norm_(raw.parameters(), 1.0)
                opt.step()
                raw.update_load_balance_biases(lb_eta)

            _sync(device)
            dt = time.perf_counter() - t0
            tok_s = (n_steps * batch_tokens) / max(dt, 1e-6)
            tf_s = (tok_s * flops_tok) / 1e12
            ms_step = dt * 1000.0 / max(1, n_steps)

            if device.type == "cuda":
                alloc_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
                res_gib = torch.cuda.max_memory_reserved(device) / (1024**3)
                free_b, total_b = torch.cuda.mem_get_info(device)
                free_gib = free_b / (1024**3)
                ok = (res_gib <= 12.0) and (free_gib >= 2.0)
                gate = "PASS" if ok else "FAIL"
                print(
                    f"  B_micro={b_micro} accum={accum:2d} | {ms_step:6.1f} ms/step | alloc={alloc_gib:5.2f} GiB "
                    f"res={res_gib:5.2f} GiB free={free_gib:5.2f}/{total_b/(1024**3):.1f} GiB | "
                    f"{tok_s/1e3:6.1f}k tok/s ({tf_s:5.1f} TF/s) | {gate}"
                )
            else:
                print(
                    f"  B_micro={b_micro} accum={accum:2d} | {ms_step:6.1f} ms/step | "
                    f"{tok_s/1e3:6.1f}k tok/s ({tf_s:5.1f} TF/s)"
                )

            del model, raw, opt
            if device.type == "cuda":
                torch.cuda.empty_cache()


@torch.no_grad()
def bench_generation(
    *,
    batches: tuple[int, ...] = (1, 32),
    prompts: tuple[int, ...] = (512, 1920),
    gen_tokens: int = 128,
    cycles_list: tuple[int, ...] = (6, 9, 12),
    kernels_mode: str = "custom",
    compare_trapdoor: bool = True,
    device_str: str | None = None,
    dtype_str: str = "auto",
) -> None:
    device = _resolve_device(device_str)
    if dtype_str == "auto":
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    else:
        dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[dtype_str]

    kcfg = KernelConfig(default="torch", overrides=dict(CUSTOM_OVERRIDES) if kernels_mode == "custom" else {})
    mt_cfg = MantisTurboModelConfig()
    mt = MantisTurboTransformer(mt_cfg, kcfg).to(device=device, dtype=dtype).eval()

    td: Trapdoor24Transformer | None = None
    if compare_trapdoor:
        td = Trapdoor24Transformer(Trapdoor24ModelConfig(), kcfg).to(device=device, dtype=dtype).eval()

    print(
        f"\n[mantis_turbo.bench] GENERATION | device={device} dtype={dtype} kernels={kernels_mode} "
        f"gen_tokens={gen_tokens}"
    )

    def _time_one(model: torch.nn.Module, is_mt: bool, b: int, p_len: int, depth: int) -> tuple[float, float, float]:
        max_len = p_len + gen_tokens + 2
        cache = model.make_cache(batch_size=b, max_seq_len=max_len, dtype=dtype, device=device)
        prompt = torch.randint(2, mt_cfg.vocab_size, (b, p_len), device=device)
        tok = torch.randint(2, mt_cfg.vocab_size, (b, 1), device=device)

        # Warmup
        cache.seq_len = 0
        if is_mt:
            model(prompt[:, :-1], cycles=0, cache=cache, prefix_only=True)
            model(prompt[:, -1:], cycles=depth, cache=cache)
            for _ in range(3):
                model(tok, cycles=depth, cache=cache)
        else:
            model(prompt[:, :-1], r_burrow=0, cache=cache)
            model(prompt[:, -1:], r_burrow=depth, cache=cache)
            for _ in range(3):
                model(tok, r_burrow=depth, cache=cache)
        _sync(device)

        # Timed run: TTFT (prefill + first token) + per-step decode latencies
        cache.seq_len = 0
        t_pref0 = time.perf_counter()
        if is_mt:
            model(prompt[:, :-1], cycles=0, cache=cache, prefix_only=True)
            model(prompt[:, -1:], cycles=depth, cache=cache)
        else:
            model(prompt[:, :-1], r_burrow=0, cache=cache)
            model(prompt[:, -1:], r_burrow=depth, cache=cache)
        _sync(device)
        ttft_ms = (time.perf_counter() - t_pref0) * 1000.0

        step_ms: list[float] = []
        for _ in range(gen_tokens - 1):
            t0 = time.perf_counter()
            if is_mt:
                model(tok, cycles=depth, cache=cache)
            else:
                model(tok, r_burrow=depth, cache=cache)
            _sync(device)
            step_ms.append((time.perf_counter() - t0) * 1000.0)

        step_ms.sort()
        med = statistics.median(step_ms)
        p95 = step_ms[min(len(step_ms) - 1, int(0.95 * len(step_ms)))]
        return ttft_ms, med, p95

    for b in batches:
        for p_len in prompts:
            if p_len + gen_tokens + 2 > mt_cfg.max_seq_len:
                continue
            print(f"\n  Batch={b}, Prompt={p_len}, Gen={gen_tokens}:")
            for c in cycles_list:
                ttft, med, p95 = _time_one(mt, True, b, p_len, c)
                print(
                    f"    Mantis-Turbo C={c:2d} | TTFT={ttft:6.2f} ms | "
                    f"med={med:5.2f} ms/tok ({b*1000/med:6.1f} tok/s) | p95={p95:5.2f} ms"
                )
            if td is not None:
                for rb in (8, 12):
                    ttft, med, p95 = _time_one(td, False, b, p_len, rb)
                    print(
                        f"    Trapdoor-24  R={rb:2d} | TTFT={ttft:6.2f} ms | "
                        f"med={med:5.2f} ms/tok ({b*1000/med:6.1f} tok/s) | p95={p95:5.2f} ms"
                    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["train", "decode", "both"], default="both")
    parser.add_argument("--optimizer", choices=["muon", "adamw"], default="muon")
    parser.add_argument("--cycles", type=int, default=12)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--micro-batches", type=str, default="2,4")
    parser.add_argument("--n-steps", type=int, default=20)
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--grad-ckpt-compare", action="store_true")
    parser.add_argument("--grad-ckpt-burrow", action="store_true")
    parser.add_argument("--kernels", choices=["torch", "custom"], default="custom")
    parser.add_argument("--compare-trapdoor", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--dtype", choices=["auto", "fp32", "fp16", "bf16"], default="auto")
    parser.add_argument("--batches", type=str, default="1,32")
    parser.add_argument("--prompts", type=str, default="512,1920")
    parser.add_argument("--gen-tokens", type=int, default=128)
    args = parser.parse_args()

    if args.mode in ("train", "both"):
        mbs = tuple(int(x) for x in args.micro_batches.split(",") if x.strip())
        bench_training_gate(
            optimizer_kind=args.optimizer,
            micro_batches=mbs,
            seq_len=args.seq_len,
            cycles=args.cycles,
            compile_model=not args.no_compile,
            grad_ckpt_compare=args.grad_ckpt_compare,
            grad_ckpt_burrow=args.grad_ckpt_burrow,
            kernels_mode=args.kernels,
            n_steps=args.n_steps,
            compare_trapdoor=args.compare_trapdoor,
            device_str=args.device,
        )
    if args.mode in ("decode", "both"):
        batches = tuple(int(x) for x in args.batches.split(",") if x.strip())
        prompts = tuple(int(x) for x in args.prompts.split(",") if x.strip())
        bench_generation(
            batches=batches,
            prompts=prompts,
            gen_tokens=args.gen_tokens,
            kernels_mode=args.kernels,
            compare_trapdoor=True,
            device_str=args.device,
            dtype_str=args.dtype,
        )


if __name__ == "__main__":
    main()
