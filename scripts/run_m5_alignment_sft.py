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
from scripts.loop_fuel.schema import check, digest, fingerprint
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
from shared.provenance import build_provenance, verify_parent_tokenizer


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


def verify_choices(sft_jsonl, tokenizer_path, init_from, manifest_sha256, parent_sha256):
    manifest = sft_jsonl.parent / "manifest.json"
    check(digest(manifest) == manifest_sha256, "wrong choice manifest")
    data = json.loads(manifest.read_text())
    check(data["version"] == "choices_v1" and sft_jsonl.name in ("paired.jsonl", "independent.jsonl"),
          "expected a training arm")
    check(digest(sft_jsonl) == data["files"][sft_jsonl.name], "changed choice data")
    check(digest(tokenizer_path) == data["tokenizer_sha256"], "wrong choice tokenizer")
    check(parent_sha256 and digest(init_from) == parent_sha256, "wrong Path A parent")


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
    choice_manifest_sha256: str | None = None,
    parent_sha256: str | None = None,
) -> Path:
    if choice_manifest_sha256 is not None or parent_sha256 is not None:
        verify_choices(sft_jsonl, tokenizer_path, init_from, choice_manifest_sha256, parent_sha256)
        check((epochs, batch_size, micro_batch_size, seed) == (1, 16, 8, 20261226),
              "unexpected choice schedule")
        check(not run_dir.exists() or not any(run_dir.iterdir()), "existing choice run")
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
    if choice_manifest_sha256:
        check(len(encoded) == len(rows) == 6600, "choice schedule dropped rows")

    model, donor_ckpt = load_model_from_ckpt(init_from, device, kernel_backend=kernels)
    tok_sha = verify_parent_tokenizer(
        donor_ckpt, tokenizer_path, vocab_size=tok.get_vocab_size()
    )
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
    sft_manifest = sft_jsonl.parent / "manifest.json"
    data_manifests: dict[str, dict[str, str]] = {
        "sft": {
            "id": sft_jsonl.parent.name,
            "file_sha256": digest(sft_jsonl),
            **(
                {"manifest_sha256": digest(sft_manifest)}
                if sft_manifest.is_file()
                else {}
            ),
        }
    }
    stage_name = "sft_v1/choices" if choice_manifest_sha256 else "m5_alignment_sft"
    provenance = build_provenance(
        arch=arch_name,
        stage=stage_name,
        recipe=sft_jsonl.parent.name,
        run_id=run_dir.name,
        tokenizer_path=tokenizer_path,
        tokenizer_sha256=tok_sha,
        data_manifests=data_manifests,
        parent_path=init_from,
        parent_state=donor_ckpt,
        parent_sha256=parent_sha256,
    )
    del donor_ckpt
    ckpt_cfg = {
        "model": model.cfg.to_dict(),
        "train": {
            "stage": stage_name,
            "init_from": str(init_from),
            "sft_jsonl": str(sft_jsonl),
            "tokenizer_path": str(tokenizer_path),
            "tokenizer_sha256": tok_sha or digest(tokenizer_path),
            "steps": total_steps,
            "peak_lr": peak_lr,
            "epochs": epochs,
        },
        "provenance": provenance,
    }
    if choice_manifest_sha256:
        ckpt_cfg["train"].update(
            stage="sft_v1/choices", arm=sft_jsonl.stem, parent_sha256=parent_sha256,
            manifest_sha256=choice_manifest_sha256, rows_sha256=digest(sft_jsonl),
            seed=seed, schedule=fingerprint(order), batch_size=batch_size, micro_batch_size=micro_batch_size,
        )
        (run_dir / "config.json").write_text(json.dumps(ckpt_cfg, indent=2) + "\n")
    t0 = time.perf_counter()
    tokens_seen = 0

    for step in range(total_steps):
        lr = cosine_lr_at_step(step, warmup_steps, total_steps, peak_lr, min_lr_ratio)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        batch_idx = order[step * batch_size : (step + 1) * batch_size]
        batch_examples = [encoded[k] for k in batch_idx]
        global_weight_sum = sum(
            float(w_pos)
            for _, _, w, v in batch_examples
            for w_pos, flag in zip(w, v, strict=True)
            if flag
        )
        global_valid_tokens = sum(1 for _, _, _, v in batch_examples for flag in v if flag)
        if global_weight_sum <= 0.0 or global_valid_tokens <= 0:
            raise ValueError(f"Empty supervised M5 SFT batch at step {step}")
        accum = math.ceil(len(batch_examples) / micro_batch_size)
        if is_mantis:
            base_d = int(getattr(model.cfg, "default_eval_cycles", 9))
            deep_d = max(base_d, int(getattr(model.cfg, "max_train_cycles", 12)))
            depth = base_d if rng.random() < 0.7 else deep_d
            depth_kw = {"cycles": depth}
        else:
            depth = 12 if rng.random() < 0.7 else 16
            depth_kw = {"r_burrow": depth}
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for mb_i in range(accum):
            sub = batch_examples[mb_i * micro_batch_size : (mb_i + 1) * micro_batch_size]
            if not sub:
                continue
            xs, ys, ws, vm = _collate(sub, pad_id, device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits, _, _ = model(
                    xs, targets=None, **depth_kw, intra_doc_mask=False, use_flex_mask=False, track_load=False
                )
            ce_sum, unwt_sum, _, z_sum = weighted_cross_entropy_sum_and_z_loss(
                logits, ys, ws, valid_mask=vm, z_loss_coeff=1e-4
            )
            loss = ce_sum / global_weight_sum + z_sum / global_valid_tokens
            loss.backward()
            step_loss += float(unwt_sum.detach().item()) / float(global_valid_tokens)
            tokens_seen += int(xs.numel())

        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        if not math.isfinite(grad_norm):
            raise RuntimeError(f"Nonfinite grad_norm at step {step}")
        optimizer.step()
        ema.update(model)
        if choice_manifest_sha256 and step + 1 in (100, 200, 300):
            with ema.apply_to(model):
                save_checkpoint(
                    run_dir / f"step{step + 1}_ema.pt", model, optimizer, ckpt_cfg,
                    step + 1, tokens_seen, 0.0, arch=arch_name, extra_payload={"is_ema": True},
                    provenance=provenance,
                )

        if (step + 1) % 50 == 0 or (step + 1) == total_steps:
            elapsed = time.perf_counter() - t0
            print(
                f"[M5-SFT step {step + 1:4d}/{total_steps}] loss={step_loss:.4f} lr={lr:.2e} "
                f"gnorm={grad_norm:.2f} depth={depth} elapsed={elapsed:.1f}s",
                flush=True,
            )

    _assert_load_balance_unchanged(model, lb_snap)
    final_path = run_dir / "ckpt_final.pt"
    save_checkpoint(
        final_path, model, optimizer, ckpt_cfg, total_steps, tokens_seen, 0.0,
        arch=arch_name, provenance=provenance,
    )
    ema_path = run_dir / "ckpt_final_ema.pt"
    with ema.apply_to(model):
        save_checkpoint(
            ema_path, model, optimizer, ckpt_cfg, total_steps, tokens_seen, 0.0,
            arch=arch_name, extra_payload={"is_ema": True}, provenance=provenance,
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
    ap.add_argument("--choice-manifest-sha256")
    ap.add_argument("--parent-sha256")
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
        choice_manifest_sha256=args.choice_manifest_sha256,
        parent_sha256=args.parent_sha256,
    )


if __name__ == "__main__":
    main()
