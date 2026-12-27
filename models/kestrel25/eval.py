"""Kestrel-25M evaluation: depth sweep (0/4/8/12/16), lua_exec ID/OOD, and Step 2 causal interventions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from tokenizers import Tokenizer

from models import load_model_from_ckpt
from models.kestrel25.config import Kestrel25TrainConfig
from models.kestrel25.data import file_sha, validation_data, verify_manifest
from models.kestrel25.model import Kestrel25Transformer
from shared.evaluation.lua_exec import check_lua_exec
from shared.optim import evaluate_val_losses


@torch.no_grad()
def eval_lua_exec(
    model: Kestrel25Transformer,
    tokenizer: Tokenizer,
    eval_jsonl: Path,
    *,
    r_burrow: int,
    disable_conditioning: bool = False,
    freeze_p: bool = False,
    uniform_p: bool = False,
    max_items: int = 200,
    device: torch.device,
) -> dict[str, Any]:
    eos_id = tokenizer.token_to_id("<|eos|>")
    all_rows = [json.loads(l) for l in eval_jsonl.open("r", encoding="utf-8") if l.strip()]
    if max_items > 0 and len(all_rows) > max_items:
        grouped: dict[str, list[dict[str, Any]]] = {}
        for row in all_rows:
            grouped.setdefault(str(row.get("family", "all")), []).append(row)
        fam_keys = sorted(grouped.keys())
        rows: list[dict[str, Any]] = []
        idx = 0
        while len(rows) < max_items:
            added = False
            for k in fam_keys:
                b = grouped[k]
                if idx < len(b):
                    rows.append(b[idx])
                    added = True
                    if len(rows) >= max_items:
                        break
            if not added:
                break
            idx += 1
    else:
        rows = all_rows

    hits = 0
    depth_hits: list[int] = []
    by_fam: dict[str, list[int]] = {}
    for row in rows:
        ids = tokenizer.encode(row["prompt"], add_special_tokens=False).ids
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        gen = model.generate_asymmetric(
            inp,
            max_new_tokens=12,
            r_burrow_answer=r_burrow,
            eos_id=eos_id,
            disable_conditioning=disable_conditioning,
            freeze_p=freeze_p,
            uniform_p=uniform_p,
        )
        tokens = gen[0].tolist()
        eos_hit = bool(tokens and tokens[-1] == eos_id)
        raw = tokenizer.decode(tokens[:-1] if eos_hit else tokens, skip_special_tokens=False)
        ok = int(check_lua_exec(row["answer"], raw, eos_hit) == "exact_match")
        hits += ok
        fam = str(row.get("family", "all"))
        by_fam.setdefault(fam, []).append(ok)
        if row.get("bucket") == "D4" and 9 <= row.get("ops", 0) <= 14 and (fam != "lua_builtins" or row.get("depth_version") == 2):
            depth_hits.append(ok)
    return {
        "n_items": len(rows),
        "exact_match": hits / max(1, len(rows)),
        "d4_depth_items": len(depth_hits),
        "d4_depth_exact_match": sum(depth_hits) / len(depth_hits) if depth_hits else None,
        "by_family": {f: sum(v) / max(1, len(v)) for f, v in sorted(by_fam.items())},
    }


def validation_config(state, pretrain_ckpt: Path | None):
    """Use the base validation cohort for post-training without replacing model weights."""
    source = state
    if pretrain_ckpt is not None:
        if "data_mix" in state["train_config"]:
            raise ValueError("Pretrained checkpoints already define their validation mix")
        source = torch.load(pretrain_ckpt, map_location="cpu", weights_only=True, mmap=True)
        if source["arch"] != state["arch"] or source["model_config"] != state["model_config"]:
            raise ValueError("Pretraining and evaluation model configs differ")
    if "data_mix" not in source["train_config"]:
        raise ValueError("Post-training evaluation requires --pretrain-ckpt with the original data mix")
    return Kestrel25TrainConfig.from_checkpoint(source), source.get("manifest_sha256")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--pretrain-ckpt", type=Path, help="Original base checkpoint for validation settings after post-training")
    p.add_argument("--tokenizer", type=Path, default=Path("data/lua_sft/tokenizer.json"))
    p.add_argument("--data-dir", type=Path)
    p.add_argument("--mix", choices=("v1", "v2_1b", "v3_1b"))
    p.add_argument("--lua-exec-id", type=Path, default=Path("data/loop_fuel/lua_eval_v1/eval/val_id.jsonl"))
    p.add_argument("--lua-exec-ood", type=Path, default=Path("data/loop_fuel/lua_eval_v1/eval/test_ood.jsonl"))
    p.add_argument("--depths", type=str, default="0,4,8,12,16")
    p.add_argument("--kernels", choices=("torch", "custom"), default="custom")
    p.add_argument("--out-json", type=Path, required=True)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda"
    model, state = load_model_from_ckpt(args.ckpt, device, kernel_backend=args.kernels if use_bf16 else "torch")
    assert isinstance(model, Kestrel25Transformer)
    tok = Tokenizer.from_file(str(args.tokenizer))

    tcfg, expected_digest = validation_config(state, args.pretrain_ckpt)
    tokenizer_sha = file_sha(args.tokenizer)
    if state["train_config"].get("tokenizer_sha256", tokenizer_sha) != tokenizer_sha:
        raise ValueError("Tokenizer differs from the evaluation checkpoint")
    if args.mix and args.mix != tcfg.data_mix:
        p.error("Evaluation mix must match the checkpoint")
    if args.data_dir:
        tcfg.data_dir = str(args.data_dir)
    digest = verify_manifest(tcfg, args.tokenizer)
    if expected_digest != digest:
        raise ValueError("Evaluation manifest differs from training")
    val_mix, _, val_batches = validation_data(tcfg, device)

    depths = [int(x) for x in args.depths.split(",") if x.strip()]
    report: dict[str, Any] = {
        "ckpt": str(args.ckpt),
        "checkpoint_sha256": file_sha(args.ckpt),
        "pretrain_ckpt": str(args.pretrain_ckpt) if args.pretrain_ckpt else None,
        "data_mix": tcfg.data_mix,
        "tokenizer_sha256": tokenizer_sha,
        "step": state.get("step", 0),
        "tokens_seen": state.get("tokens_seen", 0),
        "arch": model.ARCH,
        "params": model.count_parameters(),
        "manifest_sha256": digest,
        "depth_sweep": {},
        "interventions_r12": {},
        "diagnostics_r12": {},
    }

    for r in depths:
        v = evaluate_val_losses(model, val_batches, val_mix, use_bf16, device.type, forward_kwargs={"r_burrow": r, "use_flex_mask": False})
        slot = {"val_loss": v["val_loss"], "by_domain": {k: val for k, val in v.items() if k.startswith("val_") and k != "val_loss"}}
        if r in (8, 12, 16) and args.lua_exec_id.is_file():
            slot["lua_exec_id"] = eval_lua_exec(model, tok, args.lua_exec_id, r_burrow=r, max_items=200, device=device)
        if r == 12 and args.lua_exec_ood.is_file():
            slot["lua_exec_ood"] = eval_lua_exec(model, tok, args.lua_exec_ood, r_burrow=r, max_items=200, device=device)
        report["depth_sweep"][str(r)] = slot
        lid = slot.get("lua_exec_id", {}).get("exact_match")
        print(f"R={r:2d} | val={v['val_loss']:.4f}" + (f" | lua_id={100*lid:.1f}%" if lid is not None else ""), flush=True)

    # Step 2 causal interventions at R=12
    base_val = report["depth_sweep"]["12"]["val_loss"]
    for name, kw in (
        ("disable_conditioning", {"disable_conditioning": True}),
        ("freeze_p", {"freeze_p": True}),
        ("uniform_p", {"uniform_p": True}),
        ("collapse_lanes", {"collapse_lanes": True}),
    ):
        vi = evaluate_val_losses(model, val_batches, val_mix, use_bf16, device.type, forward_kwargs={"r_burrow": 12, "use_flex_mask": False, **kw})
        iv_entry: dict[str, Any] = {"val_loss": vi["val_loss"], "delta": vi["val_loss"] - base_val}
        if name != "collapse_lanes" and args.lua_exec_id.is_file():
            iv_entry["lua_exec_id"] = eval_lua_exec(model, tok, args.lua_exec_id, r_burrow=12, max_items=200, device=device, **kw)
        report["interventions_r12"][name] = iv_entry
        lid = iv_entry.get("lua_exec_id", {}).get("exact_match")
        print(
            f"[INTERVENTION R=12 {name:20s}] val={vi['val_loss']:.4f} (delta={vi['val_loss']-base_val:+.4f})"
            + (f" | lua_id={100*lid:.1f}%" if lid is not None else ""),
            flush=True,
        )

    # Telemetry snapshot at R=12
    sample_x = next(iter(val_batches.values()))[0][0]
    with torch.no_grad(), torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
        _, _, diag = model(sample_x, r_burrow=12, return_diagnostics=True, use_flex_mask=False)
    report["diagnostics_r12"] = diag or {}
    report["gain_shift"] = model.kestrel_ffn.gain_shift.detach().float().tolist()
    report["gain_scale"] = model.kestrel_ffn.gain_scale.detach().float().tolist()

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved -> {args.out_json}")


if __name__ == "__main__":
    main()
