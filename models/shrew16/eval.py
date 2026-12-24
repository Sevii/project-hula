"""Multi-depth evaluation, kill-switch routing ablation, and self-speculative drafting for Shrew-16M."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
from tokenizers import Tokenizer

from models import load_model_from_ckpt
from models.shrew16.model import Shrew16Transformer
from shared.data import MultiDomainDataLoader
from shared.eval_harness import eval_exact_match_file
from shared.optim import evaluate_val_losses


@torch.no_grad()
def self_speculative_generate(
    model: Shrew16Transformer,
    prompt_ids: list[int],
    max_new_tokens: int,
    eos_id: int,
    device: torch.device,
    draft_passes: int = 1,
    verify_passes: int = 6,
    gamma: int = 4,
) -> tuple[list[int], dict[str, float]]:
    """Lossless greedy self-speculative decoding: draft `gamma` tokens at shallow R, verify in parallel at deep R."""
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    max_len = min(model.cfg.max_seq_len, len(prompt_ids) + max_new_tokens + gamma + 4)

    draft_cache = model.make_cache(batch_size=1, max_seq_len=max_len, dtype=dtype, device=device, n_passes=draft_passes)
    verify_cache = model.make_cache(batch_size=1, max_seq_len=max_len, dtype=dtype, device=device, n_passes=verify_passes)

    x_prompt = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        d_logits, _, _ = model(x_prompt, n_passes=draft_passes, cache=draft_cache)
        v_logits, _, _ = model(x_prompt, n_passes=verify_passes, cache=verify_cache)
    assert d_logits is not None and v_logits is not None

    # Exact first generated token from target (verify) model
    next_tok = int(v_logits[0, -1].argmax().item())
    generated: list[int] = []
    total_drafted = 0
    total_accepted = 0
    verify_calls = 0

    while len(generated) < max_new_tokens:
        if next_tok == eos_id:
            break
        generated.append(next_tok)
        if len(generated) >= max_new_tokens or verify_cache.seq_len + 1 >= max_len:
            break

        # Draft `k` speculative tokens starting from `next_tok` using shallow loop count
        k = min(gamma, max_new_tokens - len(generated), max_len - verify_cache.seq_len - 1)
        if k <= 0:
            break

        draft_tokens: list[int] = []
        cur = next_tok
        draft_start_len = draft_cache.seq_len
        for _ in range(k):
            t_in = torch.tensor([[cur]], dtype=torch.long, device=device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                dl, _, _ = model(t_in, n_passes=draft_passes, cache=draft_cache)
            assert dl is not None
            cur = int(dl[0, -1].argmax().item())
            draft_tokens.append(cur)

        # Verify [next_tok, draft_0, ..., draft_{k-1}] in one parallel forward at `verify_passes`
        verify_seq = [next_tok, *draft_tokens]
        v_in = torch.tensor([verify_seq], dtype=torch.long, device=device)
        verify_start_len = verify_cache.seq_len
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            vl, _, _ = model(v_in, n_passes=verify_passes, cache=verify_cache)
        assert vl is not None
        verify_calls += 1
        total_drafted += k

        target_preds = vl[0].argmax(dim=-1).tolist()  # length k+1
        accepted = 0
        for i in range(k):
            if draft_tokens[i] == target_preds[i]:
                accepted += 1
                if draft_tokens[i] == eos_id:
                    next_tok = eos_id
                    break
                generated.append(draft_tokens[i])
                if len(generated) >= max_new_tokens:
                    break
            else:
                next_tok = int(target_preds[i])
                break
        else:
            # All k draft tokens matched; bonus token comes from position k!
            next_tok = int(target_preds[k])

        total_accepted += accepted
        # Rewind both KV caches cleanly to the exact committed sequence length
        committed_len = verify_start_len + 1 + accepted
        verify_cache.seq_len = committed_len
        if accepted == k:
            # Draft cache only ran up to draft_tokens[k-2]; sync draft_tokens[k-1] so seq_len == committed_len
            draft_cache.seq_len = draft_start_len + k
            sync_in = torch.tensor([[draft_tokens[k - 1]]], dtype=torch.long, device=device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                model(sync_in, n_passes=draft_passes, cache=draft_cache)
            assert draft_cache.seq_len == committed_len
        else:
            draft_cache.seq_len = committed_len

        if next_tok == eos_id:
            break

    stats = {
        "draft_passes": float(draft_passes),
        "verify_passes": float(verify_passes),
        "gamma": float(gamma),
        "tokens_generated": float(len(generated)),
        "total_drafted": float(total_drafted),
        "total_accepted": float(total_accepted),
        "acceptance_rate": total_accepted / max(1.0, float(total_drafted)),
        "tokens_per_verify": len(generated) / max(1.0, float(verify_calls)),
    }
    return generated, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Shrew-16M across depths, routing ablations, and KV policies")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--synth-eval-dir", type=str, default=None)
    parser.add_argument("--passes", type=int, nargs="+", default=[1, 2, 4, 6, 8, 12])
    parser.add_argument("--max-synth", type=int, default=200)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    device = torch.device(args.device)
    model, ckpt = load_model_from_ckpt(args.ckpt, device)
    tokenizer = Tokenizer.from_file(args.tokenizer)
    use_bf16 = device.type == "cuda"

    results: dict[str, Any] = {
        "ckpt": args.ckpt,
        "arch": getattr(model, "ARCH", "shrew16"),
        "mode": model.cfg.mode,
        "step": ckpt.get("step", 0),
        "tokens_seen": ckpt.get("tokens_seen", 0),
        "by_passes": {},
        "ablations": {},
    }

    val_batches = None
    mix = None
    if args.data_dir:
        base_mix = {"prose": 0.60, "code": 0.30, "synth": 0.10}
        present_mix = {d: w for d, w in base_mix.items() if (Path(args.data_dir) / d / "val" / "manifest.json").exists()}
        val_loader = MultiDomainDataLoader(
            args.data_dir, seq_len=model.cfg.max_seq_len, micro_batch_size=8, global_batch_seqs=32, weights=present_mix, split="val"
        )
        val_batches = {d: val_loader.domain_val_batches(d, num_batches=16, batch_size=8, device=device) for d in present_mix}
        mix = present_mix

    for p in args.passes:
        if model.cfg.mode == "ctrl_dense_1pass" and p != 1:
            continue
        p_res: dict[str, Any] = {}
        if val_batches is not None and mix is not None:
            p_res["val"] = evaluate_val_losses(model, val_batches, mix, use_bf16, device.type, forward_kwargs={"n_passes": p})
            dom_s = " ".join(f"{d}={p_res['val'][f'val_loss_{d}']:.4f}" for d in mix)
            print(f"[R={p:2d}] val_loss={p_res['val']['val_loss']:.4f} | {dom_s}")

            with torch.no_grad():
                diag_x = next(iter(val_batches.values()))[0][0][:4]
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    _, _, diag = model.forward_hidden(diag_x, n_passes=p, collect_diagnostics=True)
            if diag is not None:
                p_res["diagnostics"] = diag

        if args.synth_eval_dir:
            s_root = Path(args.synth_eval_dir)
            p_res["synth"] = {}
            for fname in ("val_id.jsonl", "val_ood.jsonl", "pointer_grid.jsonl"):
                fp = s_root / fname
                if fp.exists():
                    p_res["synth"][fname] = eval_exact_match_file(
                        model, tokenizer, fp, device, max_examples=args.max_synth, forward_kwargs={"n_passes": p}
                    )
                    print(f"  [R={p:2d}] {fname}: EM={p_res['synth'][fname]['overall_em']*100:.1f}%")

        results["by_passes"][str(p)] = p_res

    # Kill-switch routing ablation & Loop-1 Shared KV ablation at primary depth
    primary_p = model.cfg.default_eval_passes
    if val_batches is not None and mix is not None and model.cfg.mode != "ctrl_dense_1pass":
        if model.cfg.uses_moe:
            frozen = evaluate_val_losses(
                model, val_batches, mix, use_bf16, device.type, forward_kwargs={"n_passes": primary_p, "freeze_loop1_routing": True}
            )
            results["ablations"]["frozen_loop1_routing"] = frozen
            base_v = results["by_passes"].get(str(primary_p), {}).get("val", {}).get("val_loss", 0.0)
            print(f"[Ablation R={primary_p} frozen_loop1_routing] val_loss={frozen['val_loss']:.4f} (Δ={frozen['val_loss']-base_v:+.4f})")

        shared_kv = evaluate_val_losses(
            model, val_batches, mix, use_bf16, device.type, forward_kwargs={"n_passes": primary_p, "kv_policy": "loop1_shared"}
        )
        results["ablations"]["loop1_shared_kv"] = shared_kv
        base_v = results["by_passes"].get(str(primary_p), {}).get("val", {}).get("val_loss", 0.0)
        print(f"[Ablation R={primary_p} loop1_shared_kv]      val_loss={shared_kv['val_loss']:.4f} (Δ={shared_kv['val_loss']-base_v:+.4f})")

        # Quick self-speculative acceptance benchmark on a validation prompt slice
        eos_id = tokenizer.token_to_id("<|eos|>") or 2
        prompt_ids = next(iter(val_batches.values()))[0][0][0, :128].tolist()
        t0 = time.perf_counter()
        _, spec_stats = self_speculative_generate(
            model, prompt_ids, max_new_tokens=64, eos_id=eos_id, device=device, draft_passes=1, verify_passes=primary_p, gamma=4
        )
        spec_stats["wall_ms"] = (time.perf_counter() - t0) * 1000.0
        results["ablations"]["self_speculative_r1_to_r6"] = spec_stats
        print(
            f"[Self-Spec R=1->R={primary_p}] accept={spec_stats['acceptance_rate']*100:.1f}% | "
            f"tok/verify={spec_stats['tokens_per_verify']:.2f} | {spec_stats['wall_ms']:.1f} ms"
        )

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=2) + "\n")
        print(f"Saved evaluation report to {out_p}")


if __name__ == "__main__":
    main()
