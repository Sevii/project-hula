#!/usr/bin/env python3
"""Run M5 Part 1: Lightweight plain-prompt alignment SFT on `Exp 6A` (`ckpt_final_ema.pt`).

Trains ONLY on completion tokens + `<|eos|>` with gentle cosine AdamW LR (`peak_lr=3e-5`),
frozen MoE load-balance biases, and `R_burrow in {12, 16}` so `Exp 6A`'s zero-CoT Burrow
circuits stay intact while unlocking GSM8K `####`, MC `Options: (A)... A:`, and richer Lua 5.4.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models import load_model_from_ckpt
from shared.model_api import MANTIS_ARCHES
from shared.optim import (
    ModelEMA,
    cosine_lr_at_step,
    save_checkpoint,
    weighted_cross_entropy_sum_and_z_loss,
)
from shared.posttrain.sft import (
    _assert_load_balance_unchanged,
    _snapshot_load_balance_buffers,
)


def _encode_pair(tok: Tokenizer, prompt: str, completion: str, eos_id: int, max_len: int):
    p_ids = tok.encode(prompt, add_special_tokens=False).ids
    c_ids = tok.encode(completion, add_special_tokens=False).ids
    full = p_ids + c_ids + [eos_id]
    if not p_ids or not c_ids or len(full) > max_len + 1:
        return None
    x = full[:-1]
    y = full[1:]
    n = len(x)
    w = [0.0] * n
    v = [False] * n
    start = len(p_ids) - 1
    for pos in range(start, n):
        w[pos] = 1.0
        v[pos] = True
    return x, y, w, v


def _collate(batch, pad_id: int, device: torch.device):
    max_l = max(len(x) for x, _, _, _ in batch)
    # Round up to multiple of 32 for clean kernel/compile alignment
    pad_l = ((max_l + 31) // 32) * 32
    b = len(batch)
    xs = torch.full((b, pad_l), pad_id, dtype=torch.long)
    ys = torch.full((b, pad_l), pad_id, dtype=torch.long)
    ws = torch.zeros((b, pad_l), dtype=torch.float32)
    vm = torch.zeros((b, pad_l), dtype=torch.bool)
    for i, (x, y, w, v) in enumerate(batch):
        L = len(x)
        xs[i, :L] = torch.tensor(x, dtype=torch.long)
        ys[i, :L] = torch.tensor(y, dtype=torch.long)
        ws[i, :L] = torch.tensor(w, dtype=torch.float32)
        vm[i, :L] = torch.tensor(v, dtype=torch.bool)
    return xs.to(device), ys.to(device), ws.to(device), vm.to(device)


def run_m5_sft(
    init_from: Path,
    sft_jsonl: Path,
    tokenizer_path: Path,
    run_dir: Path,
    *,
    epochs: int = 1,
    batch_size: int = 16,
    micro_batch_size: int = 8,
    peak_lr: float = 3e-5,
    min_lr_ratio: float = 0.1,
    warmup_steps: int = 20,
    weight_decay: float = 0.01,
    max_len: int = 512,
    seed: int = 20261226,
    kernels: str = "custom",
) -> Path:
    rng = random.Random(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda"
    run_dir.mkdir(parents=True, exist_ok=True)

    tok = Tokenizer.from_file(str(tokenizer_path))
    eos_id = tok.token_to_id("<|eos|>")
    pad_id = tok.token_to_id("<|pad|>")
    assert eos_id is not None and pad_id is not None

    rows = [json.loads(line) for line in sft_jsonl.open(encoding="utf-8") if line.strip()]
    encoded = []
    for r in rows:
        enc = _encode_pair(tok, r["prompt"], r["completion"], eos_id, max_len)
        if enc is not None:
            encoded.append(enc)
    print(f"Loaded {len(encoded)}/{len(rows)} encoded SFT examples from {sft_jsonl}", flush=True)

    model, _ = load_model_from_ckpt(init_from, device, kernel_backend=kernels)
    arch_name = getattr(model, "ARCH", "trapdoor24")
    # M5 uses full-sequence forwards. Hive also takes cycles despite its nonzero prefix.
    is_mantis = arch_name in MANTIS_ARCHES
    model.train()
    lb_snap = _snapshot_load_balance_buffers(model)

    optimizer = torch.optim.AdamW(
        model.param_groups(weight_decay, use_muon=False),
        lr=peak_lr,
        betas=(0.9, 0.95),
        fused=(device.type == "cuda"),
    )
    ema = ModelEMA(model, decay=0.99)

    order: list[int] = []
    for _ in range(epochs):
        idx = list(range(len(encoded)))
        rng.shuffle(idx)
        order.extend(idx)

    if not order:
        raise ValueError("No SFT training examples to process")
    total_steps = math.ceil(len(order) / batch_size)
    t0 = time.perf_counter()
    tokens_seen = 0

    for step in range(total_steps):
        lr = cosine_lr_at_step(step, warmup_steps, total_steps, peak_lr, min_lr_ratio)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        batch_idx = order[step * batch_size : (step + 1) * batch_size]
        accum = math.ceil(len(batch_idx) / micro_batch_size)
        if is_mantis:
            depth = 9 if rng.random() < 0.7 else 12
            depth_kw = {"cycles": depth}
        else:
            depth = 12 if rng.random() < 0.7 else 16
            depth_kw = {"r_burrow": depth}
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for mb_i in range(accum):
            sub = [encoded[k] for k in batch_idx[mb_i * micro_batch_size : (mb_i + 1) * micro_batch_size]]
            if not sub:
                continue
            xs, ys, ws, vm = _collate(sub, pad_id, device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits, _, _ = model(
                    xs, targets=None, **depth_kw, intra_doc_mask=False, use_flex_mask=False, track_load=False
                )
            ce_sum, unwt_sum, v_cnt, z_sum = weighted_cross_entropy_sum_and_z_loss(
                logits, ys, ws, valid_mask=vm, z_loss_coeff=1e-4
            )
            w_sum = max(float(ws.sum().item()), 1e-6)
            vc = max(1, int(v_cnt))
            loss = (ce_sum / w_sum + z_sum / vc) / float(accum)
            loss.backward()
            step_loss += float((unwt_sum.detach() / vc).item()) / float(accum)
            tokens_seen += int(xs.numel())

        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        if not math.isfinite(grad_norm):
            raise RuntimeError(f"Nonfinite grad_norm at step {step}")
        optimizer.step()
        ema.update(model)

        if (step + 1) % 50 == 0 or (step + 1) == total_steps:
            elapsed = time.perf_counter() - t0
            print(
                f"[M5-SFT step {step + 1:4d}/{total_steps}] loss={step_loss:.4f} lr={lr:.2e} "
                f"gnorm={grad_norm:.2f} depth={depth} elapsed={elapsed:.1f}s",
                flush=True,
            )

    _assert_load_balance_unchanged(model, lb_snap)
    import hashlib
    tok_sha = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    ckpt_cfg = {
        "model": model.cfg.to_dict(),
        "train": {
            "stage": "m5_alignment_sft",
            "init_from": str(init_from),
            "sft_jsonl": str(sft_jsonl),
            "tokenizer_path": str(tokenizer_path),
            "tokenizer_sha256": tok_sha,
            "steps": total_steps,
            "peak_lr": peak_lr,
            "epochs": epochs,
        },
    }
    final_path = run_dir / "ckpt_final.pt"
    save_checkpoint(final_path, model, optimizer, ckpt_cfg, total_steps, tokens_seen, 0.0, arch=arch_name)
    ema_path = run_dir / "ckpt_final_ema.pt"
    with ema.apply_to(model):
        save_checkpoint(
            ema_path, model, optimizer, ckpt_cfg, total_steps, tokens_seen, 0.0, arch=arch_name, extra_payload={"is_ema": True}
        )
    print(f"Saved M5-SFT checkpoints -> {final_path} and {ema_path} ({time.perf_counter() - t0:.1f}s)", flush=True)
    return ema_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--init-from",
        type=Path,
        default=Path("runs/trapdoor24/trapdoor24_1B_loop_fuel_release_v1_pathA/ckpt_final_ema.pt"),
    )
    ap.add_argument("--sft-jsonl", type=Path, default=Path("data/loop_fuel/m5_sft_v1/sft_train.jsonl"))
    ap.add_argument("--tokenizer", type=Path, default=Path("data/lua_sft/tokenizer.json"))
    ap.add_argument("--run-dir", type=Path, default=Path("runs/trapdoor24/trapdoor24_1B_m5_align_sft"))
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--micro-batch-size", type=int, default=8)
    ap.add_argument("--peak-lr", type=float, default=3e-5)
    ap.add_argument("--kernels", choices=("torch", "custom"), default="custom")
    ap.add_argument("--seed", type=int, default=20261226)
    args = ap.parse_args()
    run_m5_sft(
        args.init_from,
        args.sft_jsonl,
        args.tokenizer,
        args.run_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        micro_batch_size=args.micro_batch_size,
        peak_lr=args.peak_lr,
        kernels=args.kernels,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
