"""Mandatory pre-run RTX 5070 Ti VRAM & throughput gate (`R = 4 + 16 = 20`) + asymmetric decode bench.

Pass bar (matching Hula hardware discipline):
  - 20 warmed-up worst-case `R = 4 + 16 = 20` full-BPTT updates at `batch_tokens = 65,536`
  - `peak_reserved <= 12.0 GiB` AND `free_device_mem >= 2.0 GiB`
"""

from __future__ import annotations

import argparse
import time

import torch

from models.trapdoor24.config import Trapdoor24ModelConfig, Trapdoor24TrainConfig
from models.trapdoor24.model import Trapdoor24KVCache, Trapdoor24Transformer
from shared.muon import MuonAdamW
from shared.optim import weighted_cross_entropy_sum_and_z_loss


def bench_training_gate(
    *,
    stage: str = "trapdoor24",
    optimizer_kind: str = "adamw",
    micro_batches: tuple[int, ...] = (2, 4),
    seq_len: int = 2048,
    batch_tokens: int = 65_536,
    r_burrow: int = 16,
    compile_model: bool = True,
    grad_ckpt: bool = False,
    intra_doc_mask: bool = True,
    n_warmup: int = 3,
    n_steps: int = 20,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    print(
        f"[trapdoor24.bench] stage={stage} opt={optimizer_kind} T={seq_len} R_burrow={r_burrow} "
        f"compile={compile_model} grad_ckpt={grad_ckpt} intra_doc={intra_doc_mask} device={device}"
    )

    for b_micro in micro_batches:
        accum = batch_tokens // (b_micro * seq_len)
        if accum < 1:
            continue
        tcfg = Trapdoor24TrainConfig.for_stage(stage)
        tcfg.model.max_seq_len = seq_len
        tcfg.model.grad_checkpoint_burrow = grad_ckpt
        tcfg.model.intra_doc_mask = intra_doc_mask

        raw = Trapdoor24Transformer(tcfg.model).to(device)
        assert raw.count_parameters() == tcfg.model.expected_param_count()
        model = torch.compile(raw) if (compile_model and device.type == "cuda") else raw

        if optimizer_kind == "muon":
            opt: torch.optim.Optimizer = MuonAdamW(
                raw.param_groups(tcfg.weight_decay, use_muon=True, muon_weight_decay=tcfg.muon_weight_decay),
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

        # Synthetic packed sequence with realistic ~84-tok document boundaries
        x = torch.randint(2, tcfg.model.vocab_size, (b_micro, seq_len), device=device)
        x[:, 83::84] = tcfg.model.eos_id
        y = torch.randint(2, tcfg.model.vocab_size, (b_micro, seq_len), device=device)
        w = torch.ones((b_micro, seq_len), dtype=torch.float32, device=device)
        w[x == tcfg.model.eos_id] = 0.0
        g_w = float(w.sum().item()) * accum
        g_v = int((w > 0).sum().item()) * accum

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize()

        t0 = 0.0
        for step in range(n_warmup + n_steps):
            if step == n_warmup:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            for _ in range(accum):
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    logits, _, _ = model(x, targets=None, r_burrow=r_burrow, track_load=True)
                ce_sum, _, _, z_sum = weighted_cross_entropy_sum_and_z_loss(
                    logits, y, w, z_loss_coeff=tcfg.z_loss_coeff
                )
                (ce_sum / g_w + z_sum / max(1, g_v)).backward()
            torch.nn.utils.clip_grad_norm_(raw.parameters(), 1.0)
            opt.step()
            raw.update_load_balance_biases(tcfg.load_balance_eta)

        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        tok_s = (n_steps * batch_tokens) / max(dt, 1e-6)
        flops_tok = tcfg.model.training_flops_per_token(seq_len, r_burrow=r_burrow)
        tf_s = (tok_s * flops_tok) / 1e12
        # Estimate 1B WSD curriculum time (310.01 PF) from achieved TFLOP/s
        est_1b_hr = (310.01e3 / max(tf_s, 1e-3)) / 3600.0

        if device.type == "cuda":
            alloc_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
            res_gib = torch.cuda.max_memory_reserved(device) / (1024**3)
            free_b, total_b = torch.cuda.mem_get_info(device)
            free_gib = free_b / (1024**3)
            ok = (res_gib <= 12.0) and (free_gib >= 2.0)
            gate = "PASS" if ok else "FAIL"
            print(
                f"  B_micro={b_micro} accum={accum:2d} | alloc={alloc_gib:5.2f} GiB res={res_gib:5.2f} GiB "
                f"free={free_gib:5.2f}/{total_b/(1024**3):.1f} GiB | {tok_s/1e3:6.1f}k tok/s ({tf_s:5.1f} TF/s) "
                f"| est 1B={est_1b_hr:.2f} hr | {gate}"
            )
        else:
            print(f"  B_micro={b_micro} accum={accum:2d} | {tok_s/1e3:6.1f}k tok/s ({tf_s:5.1f} TF/s)")

        del model, raw, opt
        if device.type == "cuda":
            torch.cuda.empty_cache()


@torch.no_grad()
def bench_asymmetric_decode(prompt_len: int = 512, burrow_depths: tuple[int, ...] = (0, 4, 8, 12, 16, 24)) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    cfg = Trapdoor24ModelConfig()
    model = Trapdoor24Transformer(cfg).to(device).eval()
    prompt = torch.randint(2, cfg.vocab_size, (1, prompt_len), device=device)

    cache = Trapdoor24KVCache(cfg, batch_size=1, max_seq_len=cfg.max_seq_len, dtype=dtype, device=device)
    kv_mib = cache.persistent_bytes() / (1024**2)

    # Time R_burrow=0 prompt prefill
    for _ in range(3):
        cache.seq_len = 0
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            model(prompt[:, :-1], r_burrow=0, cache=cache)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        cache.seq_len = 0
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            model(prompt[:, :-1], r_burrow=0, cache=cache)
    if device.type == "cuda":
        torch.cuda.synchronize()
    prefill_ms = (time.perf_counter() - t0) * 1000.0 / 10.0
    print(f"\n[Asymmetric Decode] KV(T=2048)={kv_mib:.1f} MiB (O(1) in R_burrow) | Prefill({prompt_len}, Rb=0)={prefill_ms:.2f} ms")

    trigger = prompt[:, -1:]
    for rb in burrow_depths:
        for _ in range(3):
            cache.seq_len = prompt_len - 1
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                model(trigger, r_burrow=rb, cache=cache)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        n_rep = 20
        for _ in range(n_rep):
            cache.seq_len = prompt_len - 1
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                model(trigger, r_burrow=rb, cache=cache)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0 / n_rep
        print(f"  Strike token R=4+{rb:2d}={4+rb:2d}: {ms:6.2f} ms/tok ({1000.0/max(ms,1e-6):6.1f} tok/s)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", default="trapdoor24", choices=["trapdoor24", "ctrl_single_lane", "ctrl_dense_1pass"])
    parser.add_argument("--optimizer", default="adamw", choices=["adamw", "muon"])
    parser.add_argument("--r-burrow", type=int, default=16)
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--grad-ckpt", action="store_true")
    parser.add_argument("--no-intra-doc", action="store_true")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--decode-only", action="store_true")
    args = parser.parse_args()

    if not args.decode_only:
        bench_training_gate(
            stage=args.stage,
            optimizer_kind=args.optimizer,
            r_burrow=args.r_burrow,
            compile_model=not args.no_compile,
            grad_ckpt=args.grad_ckpt,
            intra_doc_mask=not args.no_intra_doc,
            n_steps=args.steps,
        )
    bench_asymmetric_decode()


if __name__ == "__main__":
    main()
