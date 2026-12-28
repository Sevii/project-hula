"""Controlled Trapdoor-24M Writable-Slots Ablation Trainer, Evaluator & Paired Bootstrap Analyzer.

Trains arms from the exact same 1B Trapdoor checkpoint with identical data order, token budget,
optimizer schedule, and stochastic Burrow depth schedule:
  - `none`     : no slots (vanilla Trapdoor24)
  - `readonly` : 8 private initialized slots (read-only)
  - `writable` : 8 private initialized slots + rank-1 DeltaNet writeback
  - `mlp_ctrl` : parameter/compute-matched residual SwiGLU MLP control (no slots)

Evaluates at Burrow depths {1, 4, 8, 12, 16} using `generate_asymmetric` (prefix @ r_burrow=0,
last prompt token + generated tokens @ r_burrow=rb), including the `reset_slot_v_before_read`
inference intervention on `writable`, plus paired twin-group bootstrap 95% CIs and cost metrics.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import defaultdict
from dataclasses import fields
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from models.trapdoor24.config import Trapdoor24ModelConfig, Trapdoor24SlotMode
from models.trapdoor24.model import Trapdoor24Transformer
from scripts.loop_fuel.live_state_twins import LIVE_LEVELS, UPDATE_LEVELS, grade_prediction
from shared.kernels.registry import KernelConfig

EVAL_DEPTHS = (1, 4, 8, 12, 16)
TRAIN_DEPTHS = (4, 8, 12, 16)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_model_from_1b(
    ckpt_path: Path,
    slot_mode: Trapdoor24SlotMode,
    device: torch.device,
    kernels_mode: str = "custom",
) -> tuple[Trapdoor24Transformer, dict[str, Any]]:
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw_cfg = dict(state.get("model_cfg") or state.get("config", {}).get("model", {}))
    valid_keys = {f.name for f in fields(Trapdoor24ModelConfig)}
    filtered = {k: v for k, v in raw_cfg.items() if k in valid_keys}
    filtered["slot_mode"] = slot_mode
    filtered["grad_checkpoint_burrow"] = False
    cfg = Trapdoor24ModelConfig(**filtered)
    if kernels_mode == "custom":
        kcfg = KernelConfig(
            default="torch",
            overrides={
                "trapdoor_sinkhorn": "custom",
                "trapdoor_mhc_scatter_combine": "custom",
                "trapdoor_mhc_mix_writeback": "custom",
                "trapdoor_moe_decode": "custom",
            },
        )
    else:
        kcfg = KernelConfig(default=kernels_mode)  # type: ignore[arg-type]
    model = Trapdoor24Transformer(cfg, kernels=kcfg).to(device)

    sd = state["model"] if "model" in state else state["model_state_dict"]
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected keys when loading {ckpt_path} into {slot_mode}: {unexpected}")
    if slot_mode == "none" and missing:
        raise RuntimeError(f"Missing keys for slot_mode=none: {missing}")
    if slot_mode in ("readonly", "writable"):
        bad = [k for k in missing if not k.startswith("burrow_core.slots.")]
        if bad:
            raise RuntimeError(f"Unexpected missing keys for {slot_mode}: {bad}")
    if slot_mode == "mlp_ctrl":
        bad = [k for k in missing if not k.startswith("burrow_core.ctrl_mlp.")]
        if bad:
            raise RuntimeError(f"Unexpected missing keys for mlp_ctrl: {bad}")

    info = {
        "slot_mode": slot_mode,
        "total_params": model.count_parameters(),
        "extra_params": cfg.extra_slot_params(),
        "missing_keys_loaded": len(missing),
    }
    return model, info


def encode_pair_batches(
    rows: list[dict[str, Any]],
    tok: Tokenizer,
    eos_id: int,
    max_len: int,
) -> tuple[list[tuple[list[int], int]], int]:
    """Encode rows as (full_ids, prompt_len) keeping twin pairs adjacent."""
    tok.no_truncation()
    tok.no_padding()
    by_pair: dict[str, list[dict[str, Any]]] = defaultdict(list)
    order: list[str] = []
    for r in rows:
        pid = r["pair_id"]
        if pid not in by_pair:
            order.append(pid)
        by_pair[pid].append(r)

    encoded_pairs: list[tuple[list[int], int]] = []
    actual_max = 0
    for pid in order:
        pair = sorted(by_pair[pid], key=lambda x: x["twin_side"])
        assert len(pair) == 2
        for r in pair:
            p_ids = tok.encode(r["prompt"], add_special_tokens=False).ids
            a_ids = tok.encode(" " + r["answer"], add_special_tokens=False).ids + [eos_id]
            full = p_ids + a_ids
            if len(full) > max_len:
                raise ValueError(f"Row {r['id']} len={len(full)} > max_len={max_len}")
            actual_max = max(actual_max, len(full))
            encoded_pairs.append((full, len(p_ids)))
    return encoded_pairs, actual_max


def make_batch_tensors(
    items: list[tuple[list[int], int]],
    pad_len: int,
    eos_id: int,
    prompt_weight: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Build (input_ids, targets, token_weights, real_token_count) padded to `pad_len`."""
    bsz = len(items)
    inp = torch.full((bsz, pad_len), eos_id, dtype=torch.long)
    tgt = torch.full((bsz, pad_len), -100, dtype=torch.long)
    wt = torch.zeros((bsz, pad_len), dtype=torch.float32)
    real_tokens = 0
    for i, (full, p_len) in enumerate(items):
        n = len(full)
        real_tokens += n - 1
        inp[i, : n - 1] = torch.tensor(full[:-1], dtype=torch.long)
        tgt[i, : n - 1] = torch.tensor(full[1:], dtype=torch.long)
        # Positions [0 .. p_len-2] predict prompt tokens; [p_len-1 .. n-2] predict answer + EOS
        if p_len > 1 and prompt_weight > 0.0:
            wt[i, : p_len - 1] = prompt_weight
        wt[i, p_len - 1 : n - 1] = 1.0
    return inp.to(device), tgt.to(device), wt.to(device), real_tokens


def train_arm(
    *,
    arm_name: str,
    slot_mode: Trapdoor24SlotMode,
    ckpt_path: Path,
    train_rows: list[dict[str, Any]],
    tok: Tokenizer,
    out_dir: Path,
    steps: int,
    batch_pairs: int,
    peak_lr: float,
    min_lr: float,
    warmup_steps: int,
    prompt_weight: float,
    new_param_lr_mult: float,
    seed: int,
    device: torch.device,
    kernels_mode: str,
) -> tuple[Trapdoor24Transformer, dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    # Fix torch seed identically before building model so init of new slot/MLP weights is reproducible
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    model, model_info = build_model_from_1b(ckpt_path, slot_mode, device, kernels_mode=kernels_mode)
    eos_id = model.cfg.eos_id
    encoded, actual_max = encode_pair_batches(train_rows, tok, eos_id, max_len=256)
    pad_len = ((actual_max + 15) // 16) * 16
    n_pairs = len(encoded) // 2

    # Deterministic pre-computed pair order and per-step Burrow depth schedule (IDENTICAL across arms!)
    data_rng = random.Random(seed + 1000)
    depth_rng = random.Random(seed + 9999)
    pair_schedule: list[list[int]] = []
    pool: list[int] = []
    for _ in range(steps):
        while len(pool) < batch_pairs:
            epoch_idx = list(range(n_pairs))
            data_rng.shuffle(epoch_idx)
            pool.extend(epoch_idx)
        pair_schedule.append(pool[:batch_pairs])
        pool = pool[batch_pairs:]
    depth_schedule = [depth_rng.choice(TRAIN_DEPTHS) for _ in range(steps)]

    decay_base, nodecay_base, decay_new, nodecay_new = [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_new = ("burrow_core.slots." in name) or ("burrow_core.ctrl_mlp." in name)
        no_wd = p.ndim < 2 or "tok_emb" in name or "norm" in name or "p_lane" in name or "p_slot" in name or "bias" in name
        if is_new:
            (nodecay_new if no_wd else decay_new).append(p)
        else:
            (nodecay_base if no_wd else decay_base).append(p)
    groups: list[dict[str, Any]] = [
        {"params": decay_base, "weight_decay": 0.01, "lr_mult": 1.0},
        {"params": nodecay_base, "weight_decay": 0.0, "lr_mult": 1.0},
    ]
    if decay_new:
        groups.append({"params": decay_new, "weight_decay": 0.01, "lr_mult": new_param_lr_mult})
    if nodecay_new:
        groups.append({"params": nodecay_new, "weight_decay": 0.0, "lr_mult": new_param_lr_mult})

    opt = torch.optim.AdamW(groups, lr=peak_lr, betas=(0.9, 0.95), eps=1e-8)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    model.train()
    use_bf16 = device.type == "cuda"
    t0 = time.perf_counter()
    total_real_tokens = 0
    loss_log: list[dict[str, Any]] = []

    for step in range(1, steps + 1):
        # Cosine LR with linear warmup
        if step <= warmup_steps:
            lr = peak_lr * (step / max(1, warmup_steps))
        else:
            prog = (step - warmup_steps) / max(1, steps - warmup_steps)
            lr = min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * prog))
        for g in opt.param_groups:
            g["lr"] = lr * float(g.get("lr_mult", 1.0))

        p_idxs = pair_schedule[step - 1]
        batch_items = []
        for pi in p_idxs:
            batch_items.append(encoded[2 * pi])
            batch_items.append(encoded[2 * pi + 1])
        inp, tgt, wt, real_toks = make_batch_tensors(batch_items, pad_len, eos_id, prompt_weight, device)
        total_real_tokens += real_toks
        rb = depth_schedule[step - 1]

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            logits, _, _ = model(inp, r_burrow=rb, intra_doc_mask=False, track_load=False)
            per_tok = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=-100, reduction="none")
            w_flat = wt.reshape(-1)
            loss = (per_tok * w_flat).sum() / w_flat.sum().clamp_min(1.0)

        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        opt.step()

        if step == 1 or step % 150 == 0 or step == steps:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - t0
            rec = {
                "step": step,
                "lr": round(lr, 7),
                "r_burrow": rb,
                "loss": round(float(loss.item()), 5),
                "grad_norm": round(grad_norm, 3),
                "tok_per_s": round(total_real_tokens / max(1e-6, elapsed), 1),
            }
            loss_log.append(rec)
            print(f"[{arm_name} seed={seed}] step {step:4d}/{steps} | loss={rec['loss']:.4f} | gnorm={rec['grad_norm']:.2f} | {rec['tok_per_s']:.0f} tok/s", flush=True)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    train_s = time.perf_counter() - t0
    peak_vram_mib = (torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if device.type == "cuda" else 0.0

    ckpt_out = out_dir / "ckpt_final.pt"
    torch.save(
        {
            "arch": "trapdoor24",
            "step": steps,
            "model_cfg": model.cfg.to_dict(),
            "model": model.state_dict(),
            "seed": seed,
            "arm_name": arm_name,
        },
        ckpt_out,
    )

    stats = {
        **model_info,
        "arm_name": arm_name,
        "seed": seed,
        "steps": steps,
        "batch_size": batch_pairs * 2,
        "pad_len": pad_len,
        "total_real_tokens": total_real_tokens,
        "train_elapsed_s": round(train_s, 2),
        "train_tokens_per_s": round(total_real_tokens / max(1e-6, train_s), 1),
        "peak_train_vram_mib": round(peak_vram_mib, 1),
        "final_loss": loss_log[-1]["loss"],
        "loss_log": loss_log,
        "ckpt_path": str(ckpt_out),
    }
    (out_dir / "train_stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return model, stats


@torch.no_grad()
def evaluate_split(
    model: Trapdoor24Transformer,
    rows: list[dict[str, Any]],
    tok: Tokenizer,
    device: torch.device,
    *,
    depths: tuple[int, ...] = EVAL_DEPTHS,
    reset_slot_v_before_read: bool = False,
    measure_latency_depth: int = 12,
    latency_n: int = 64,
) -> dict[str, Any]:
    """Evaluate all rows at each Burrow depth via `generate_asymmetric` (exact prefix@0 -> answer@rb)."""
    model.eval()
    eos_id = model.cfg.eos_id
    tok.no_truncation()
    tok.no_padding()

    # Pre-encode prompts once
    encoded_prompts = [
        torch.tensor([tok.encode(r["prompt"], add_special_tokens=False).ids], dtype=torch.long, device=device)
        for r in rows
    ]

    results_by_depth: dict[str, Any] = {}
    decode_latency_ms_per_tok: float | None = None

    for rb in depths:
        items_out: list[dict[str, Any]] = []
        lat_tokens = 0
        lat_s = 0.0

        for idx, (r, p_tensor) in enumerate(zip(rows, encoded_prompts, strict=True)):
            timed = (rb == measure_latency_depth) and (idx < latency_n)
            if timed and device.type == "cuda":
                torch.cuda.synchronize(device)
                t_start = time.perf_counter()
            gen = model.generate_asymmetric(
                p_tensor,
                max_new_tokens=8,
                r_burrow_answer=rb,
                eos_id=eos_id,
                reset_slot_v_before_read=reset_slot_v_before_read,
            )
            if timed:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                lat_s += time.perf_counter() - t_start
                lat_tokens += int(gen.shape[1])

            gen_ids = gen[0].tolist()
            if eos_id in gen_ids:
                gen_ids = gen_ids[: gen_ids.index(eos_id)]
            pred_text = tok.decode(gen_ids, skip_special_tokens=True)
            g = grade_prediction(pred_text, r["answer"])
            items_out.append(
                {
                    "id": r["id"],
                    "pair_id": r["pair_id"],
                    "live_vars": r["live_vars"],
                    "causal_live_vars": r["causal_live_vars"],
                    "updates": r["updates"],
                    "template": r["template"],
                    "flip_kind": r["flip_kind"],
                    "gold": r["answer"],
                    "pred": pred_text,
                    "valid": g["valid"],
                    "strict_ok": g["strict_ok"],
                }
            )

        if rb == measure_latency_depth and lat_tokens > 0:
            decode_latency_ms_per_tok = round((lat_s * 1000.0) / lat_tokens, 3)

        summary = summarize_items(items_out)
        results_by_depth[str(rb)] = {
            "summary": summary,
            "items": items_out,
        }

    return {
        "reset_slot_v_before_read": reset_slot_v_before_read,
        "decode_latency_ms_per_tok_rb12": decode_latency_ms_per_tok,
        "depths": results_by_depth,
    }


def summarize_items(items: list[dict[str, Any]]) -> dict[str, Any]:
    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        by_pair: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for it in sub:
            by_pair[it["pair_id"]].append(it)
        n_pairs = len(by_pair)
        both_hits = sum(1 for pair in by_pair.values() if all(x["strict_ok"] for x in pair))
        strict_hits = sum(1 for x in sub if x["strict_ok"])
        valid_hits = sum(1 for x in sub if x["valid"])
        return {
            "n_items": len(sub),
            "n_pairs": n_pairs,
            "both_ok": round(both_hits / max(1, n_pairs), 4),
            "strict_ok": round(strict_hits / max(1, len(sub)), 4),
            "valid": round(valid_hits / max(1, len(sub)), 4),
        }

    out: dict[str, Any] = {"overall": _agg(items), "by_live_vars": {}, "by_updates": {}}
    for lv in LIVE_LEVELS:
        sub = [x for x in items if x["live_vars"] == lv]
        if sub:
            out["by_live_vars"][str(lv)] = _agg(sub)
    for u in UPDATE_LEVELS:
        sub = [x for x in items if x["updates"] == u]
        if sub:
            out["by_updates"][str(u)] = _agg(sub)
    return out


def paired_twin_bootstrap(
    cand_items: list[dict[str, Any]],
    base_items: list[dict[str, Any]],
    *,
    n_boot: int = 2000,
    seed: int = 12345,
) -> dict[str, Any]:
    """Paired bootstrap over twin groups (`pair_id`) for both_ok and strict_ok (in pp)."""
    c_pairs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    b_pairs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in cand_items:
        c_pairs[it["pair_id"]].append(it)
    for it in base_items:
        b_pairs[it["pair_id"]].append(it)
    pids = sorted(c_pairs.keys())
    assert pids == sorted(b_pairs.keys())

    both_diffs = [
        (1.0 if all(x["strict_ok"] for x in c_pairs[p]) else 0.0)
        - (1.0 if all(x["strict_ok"] for x in b_pairs[p]) else 0.0)
        for p in pids
    ]
    strict_diffs = [
        (sum(1.0 for x in c_pairs[p] if x["strict_ok"]) - sum(1.0 for x in b_pairs[p] if x["strict_ok"])) / 2.0
        for p in pids
    ]
    n = len(pids)
    rng = random.Random(seed)

    def _ci(diffs: list[float]) -> dict[str, Any]:
        mean_pp = 100.0 * sum(diffs) / max(1, n)
        wins = sum(1 for d in diffs if d > 0)
        losses = sum(1 for d in diffs if d < 0)
        ties = n - wins - losses
        draws = []
        for _ in range(n_boot):
            s = 0.0
            for _ in range(n):
                s += diffs[rng.randrange(n)]
            draws.append(100.0 * s / n)
        draws.sort()
        lo = draws[int(0.025 * n_boot)]
        hi = draws[int(0.975 * n_boot)]
        return {
            "delta_pp": round(mean_pp, 2),
            "ci95_pp": [round(lo, 2), round(hi, 2)],
            "wins": wins,
            "losses": losses,
            "ties": ties,
        }

    return {"both_ok": _ci(both_diffs), "strict_ok": _ci(strict_diffs)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, default=Path("runs/trapdoor24/trapdoor24_1B/ckpt_final_ema.pt"))
    ap.add_argument("--tokenizer", type=Path, default=Path("/home/nsledgianowski/Projects/trainingdata/loop30_tokenizer/tokenizer.json"))
    ap.add_argument("--data-dir", type=Path, default=Path("data/loop_fuel/live_state_twins_v1"))
    ap.add_argument("--out-root", type=Path, default=Path("runs/trapdoor24/slot_ablation_v1"))
    ap.add_argument("--arms", nargs="+", default=["none", "readonly", "writable", "mlp_ctrl"], choices=["none", "readonly", "writable", "mlp_ctrl"])
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch-pairs", type=int, default=16)
    ap.add_argument("--peak-lr", type=float, default=1.5e-4)
    ap.add_argument("--min-lr", type=float, default=1.5e-5)
    ap.add_argument("--warmup-steps", type=int, default=100)
    ap.add_argument("--prompt-weight", type=float, default=0.05)
    ap.add_argument("--new-param-lr-mult", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1729)
    ap.add_argument("--kernels", type=str, default="custom")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    device = torch.device(args.device)
    tok = Tokenizer.from_file(str(args.tokenizer))
    train_rows = load_jsonl(args.data_dir / "train.jsonl")
    val_rows = load_jsonl(args.data_dir / "val_id.jsonl")
    test_rows = load_jsonl(args.data_dir / "test_heldout.jsonl")

    seed_dir = args.out_root / f"seed_{args.seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    all_eval: dict[str, Any] = {}
    all_train: dict[str, Any] = {}

    for arm in args.arms:
        arm_dir = seed_dir / arm
        if args.eval_only:
            ckpt = arm_dir / "ckpt_final.pt"
            model, info = build_model_from_1b(ckpt, arm, device, kernels_mode=args.kernels)
            all_train[arm] = json.loads((arm_dir / "train_stats.json").read_text()) if (arm_dir / "train_stats.json").exists() else info
        else:
            model, tstats = train_arm(
                arm_name=arm,
                slot_mode=arm,  # type: ignore[arg-type]
                ckpt_path=args.ckpt,
                train_rows=train_rows,
                tok=tok,
                out_dir=arm_dir,
                steps=args.steps,
                batch_pairs=args.batch_pairs,
                peak_lr=args.peak_lr,
                min_lr=args.min_lr,
                warmup_steps=args.warmup_steps,
                prompt_weight=args.prompt_weight,
                new_param_lr_mult=args.new_param_lr_mult,
                seed=args.seed,
                device=device,
                kernels_mode=args.kernels,
            )
            all_train[arm] = tstats

        print(f"=== Evaluating {arm} (seed={args.seed}) on test_heldout & val_id across depths {EVAL_DEPTHS} ===", flush=True)
        ev_test = evaluate_split(model, test_rows, tok, device, depths=EVAL_DEPTHS, reset_slot_v_before_read=False)
        ev_val = evaluate_split(model, val_rows, tok, device, depths=(12,), reset_slot_v_before_read=False, measure_latency_depth=-1)
        (arm_dir / "eval_test_heldout.json").write_text(json.dumps(ev_test, indent=2) + "\n", encoding="utf-8")
        (arm_dir / "eval_val_id.json").write_text(json.dumps(ev_val, indent=2) + "\n", encoding="utf-8")
        all_eval[arm] = {"test_heldout": ev_test, "val_id": ev_val}

        if arm == "writable":
            print(f"=== Evaluating writable + RESET-V INTERVENTION (seed={args.seed}) across depths {EVAL_DEPTHS} ===", flush=True)
            ev_reset = evaluate_split(model, test_rows, tok, device, depths=EVAL_DEPTHS, reset_slot_v_before_read=True)
            ev_val_reset = evaluate_split(model, val_rows, tok, device, depths=(12,), reset_slot_v_before_read=True, measure_latency_depth=-1)
            (arm_dir / "eval_test_heldout_reset_v.json").write_text(json.dumps(ev_reset, indent=2) + "\n", encoding="utf-8")
            (arm_dir / "eval_val_id_reset_v.json").write_text(json.dumps(ev_val_reset, indent=2) + "\n", encoding="utf-8")
            all_eval["writable_reset_v"] = {"test_heldout": ev_reset, "val_id": ev_val_reset}

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Compute paired twin-group bootstrap comparisons on test_heldout
    comparisons: dict[str, Any] = {}
    pair_specs = [
        ("writable", "none"),
        ("writable", "readonly"),
        ("writable", "writable_reset_v"),
        ("writable", "mlp_ctrl"),
        ("readonly", "none"),
        ("mlp_ctrl", "none"),
    ]
    for cand, base in pair_specs:
        if cand not in all_eval or base not in all_eval:
            continue
        key = f"{cand}_minus_{base}"
        comparisons[key] = {}
        for rb in EVAL_DEPTHS:
            c_items = all_eval[cand]["test_heldout"]["depths"][str(rb)]["items"]
            b_items = all_eval[base]["test_heldout"]["depths"][str(rb)]["items"]
            by_l = {}
            for lv in LIVE_LEVELS:
                ci = [x for x in c_items if x["live_vars"] == lv]
                bi = [x for x in b_items if x["live_vars"] == lv]
                by_l[str(lv)] = paired_twin_bootstrap(ci, bi)
            comparisons[key][str(rb)] = {
                "overall": paired_twin_bootstrap(c_items, b_items),
                "by_live_vars": by_l,
            }

    report = {
        "seed": args.seed,
        "steps": args.steps,
        "arms": list(all_eval.keys()),
        "train_stats": {k: {kk: vv for kk, vv in v.items() if kk != "loss_log"} for k, v in all_train.items()},
        "test_heldout_summary": {
            arm: {
                "decode_latency_ms_per_tok_rb12": ev["test_heldout"]["decode_latency_ms_per_tok_rb12"],
                "depths": {d: ev["test_heldout"]["depths"][d]["summary"] for d in ev["test_heldout"]["depths"]},
            }
            for arm, ev in all_eval.items()
        },
        "val_id_rb12": {
            arm: ev["val_id"]["depths"]["12"]["summary"]
            for arm, ev in all_eval.items()
        },
        "paired_comparisons": comparisons,
    }
    (seed_dir / "ablation_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"=== COMPLETE: saved {seed_dir / 'ablation_report.json'} ===", flush=True)


if __name__ == "__main__":
    main()
