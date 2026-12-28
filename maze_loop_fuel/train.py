"""Local entry point for the three continuations. All shared imports are read-only."""

import json
import math
import time
from collections import Counter
from functools import cache
from pathlib import Path

import torch
from tokenizers import Tokenizer

from models import load_model_from_ckpt
from models.trapdoor24.icot import (
    LoopFuelBatchSampler,
    ReplayMixer,
    _bucket_for_len,
    collate_icot_batch,
)
from scripts.loop_fuel.schema import (
    MATH,
    RELEASE_FAMILIES,
    check,
    digest,
    fingerprint,
    sides,
)
from shared.model_api import MANTIS_ARCHES, RAPTOR_ARCHES
from shared.muon import MuonAdamW
from shared.optim import (
    ModelEMA,
    cosine_lr_at_step,
    save_checkpoint,
    weighted_cross_entropy_sum_and_z_loss,
)

from . import PATH_A, PATH_A_SHA, TOKENIZER, TOKENIZER_SHA
from .corpus import load
from .schedule import DROP_END, FULL_END, SEED, STEPS, direct, schedule, widths


def _is_mantis(model):
    return getattr(model, "ARCH", "") in MANTIS_ARCHES


@cache
def _pad_id():
    # Maze examples and the replay stream share the pinned tokenizer.
    pad = Tokenizer.from_file(str(TOKENIZER)).token_to_id("<|pad|>")
    check(pad is not None, "maze tokenizer is missing its pad token")
    return pad


@cache
def _token_decoder():
    tok = Tokenizer.from_file(str(TOKENIZER))
    vocab = tok.get_vocab_size()
    pieces = [tok.decode([i], skip_special_tokens=False) for i in range(vocab)]
    eos_id = tok.token_to_id("<|eos|>")
    check(eos_id is not None, "maze tokenizer is missing its eos token")
    return pieces.__getitem__, int(eos_id)


def initialize(ckpt, device, *, kernels="torch", expected_sha=None):
    ckpt = Path(ckpt)
    check(digest(TOKENIZER) == TOKENIZER_SHA, "wrong tokenizer")
    if expected_sha is not None:
        check(digest(ckpt) == expected_sha, "checkpoint sha256 mismatch")
    elif ckpt.resolve() == PATH_A.resolve():
        check(digest(ckpt) == PATH_A_SHA, "expected original Path A EMA")
    torch.manual_seed(SEED)
    model, _ = load_model_from_ckpt(ckpt, device, kernel_backend=kernels)
    model.train()
    tok = Tokenizer.from_file(str(TOKENIZER))
    opt = MuonAdamW(
        model.param_groups(
            0.05, use_muon=True, muon_weight_decay=0.05, core_lr_mult=0.7
        ),
        muon_lr=6e-4,
        adam_lr=1e-4,
        adam_weight_decay=0.05,
        muon_weight_decay=0.05,
    )
    return model, tok, opt


def batch(tok, items, device):
    sizes = widths(tok, items)
    check(max(sizes) <= 1024, "overlong row")
    x, y, w, v, _, lens = collate_icot_batch(
        tok,
        items,
        max_len=_bucket_for_len(max(sizes) + 1),
        eos_id=tok.token_to_id("<|eos|>"),
        pad_id=tok.token_to_id("<|pad|>"),
        w_trace=1.0,
        w_answer=4.0,
        w_eos=1.0,
        device=device,
    )
    check(all(lens), "collator skipped a row")
    return x, y, w, v, False, sum(sizes)


def update(model, opt, step, r, batches):
    lr = cosine_lr_at_step(step, 50, STEPS, 1.0, 0.05)
    return _update_at_lr(model, opt, r, batches, lr)


def _update_at_lr(model, opt, r, batches, lr, *, decode_token=None, eos_id=None):
    opt.set_lrs(adam_lr=lr * 1e-4, muon_lr=lr * 6e-4)
    model.reset_load_stats()
    opt.zero_grad(set_to_none=True)
    is_mantis = _is_mantis(model)
    arch = getattr(model, "ARCH", None)
    depth_kw = {"cycles": r} if is_mantis else {"r_burrow": r}
    # At up to 15 cycles, use Raptor's Path A budget for its two expert banks.
    max_positions = 4096 if arch in RAPTOR_ARCHES else 8192
    parse_events = None
    if arch == "mantis_raptor_memory":
        from models.mantis_raptor_memory.parser import parse_maze_events

        parse_events = parse_maze_events
        if decode_token is None:
            decode_token, default_eos = _token_decoder()
            if eos_id is None:
                eos_id = default_eos
        elif eos_id is None:
            eos_id = int(getattr(model.cfg, "eos_id", 1))
    loss = 0.0
    for x, y, w, v, intra, _ in batches:
        # Split wide batches without changing their total weight relative
        # to the other logical batches and the replay batch.
        if is_mantis:
            width = max(1, min(len(x), max_positions // max(1, int(x.shape[1]))))
        else:
            width = 10 if x.shape[1] > 512 else 20
        w_sum, n = w.sum(), v.sum()
        check(w_sum.item() > 0 and n.item() > 0, "empty batch")
        for start in range(0, len(x), width):
            s = slice(start, start + width)
            # The loss mask also excludes prompt tokens, which still use the routers.
            load_kw = {"active_mask": x[s].ne(_pad_id())} if is_mantis else {}
            mem_kw = {}
            if parse_events is not None:
                rows_cpu = x[s].detach().cpu().tolist()
                mem_kw["events"] = [
                    parse_events(row, decode_token, eos_id=eos_id) for row in rows_cpu
                ]
            with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
                logits, _, _ = model(
                    x[s],
                    targets=None,
                    track_load=True,
                    intra_doc_mask=intra,
                    use_flex_mask=intra,
                    **depth_kw,
                    **load_kw,
                    **mem_kw,
                )
            ce, _, _, z = weighted_cross_entropy_sum_and_z_loss(
                logits, y[s], w[s], valid_mask=v[s]
            )
            part = (ce / w_sum + z / n) / len(batches)
            part.backward()
            loss += part.detach().item()
            del logits, part, ce, z
    grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
    check(math.isfinite(grad) and math.isfinite(loss), "nonfinite update")
    opt.step()
    model.update_load_balance_biases(5e-4)
    return {"loss": loss, "grad_norm": grad}


def smoke(folder, ckpt):
    """One disposable CPU update on a real twin pair, testing both target formats."""
    torch.set_num_threads(2)
    device = torch.device("cpu")
    groups = load(folder, "train")
    twin = next(g for g in groups if g["a"]["template_id"] == "memory")
    items = [(s["prompt"], s["trace"], s["answer"], 0) for s in sides(twin)]
    model, tok, opt = initialize(ckpt, device)
    before = model.tok_emb.weight.detach().clone()
    smoke_depth = 6 if _is_mantis(model) else 8
    result = update(
        model,
        opt,
        0,
        smoke_depth,
        [batch(tok, items, device), batch(tok, direct(items), device)],
    )
    delta = (before - model.tok_emb.weight.detach()).norm().item()
    check(delta > 0 and math.isfinite(delta), "no parameter change")
    return {
        **result,
        "embedding_delta_norm": delta,
        "pair": twin["pair_id"],
        "saved": False,
    }


def inputs(root, shards, tok):
    from scripts.run_loop_fuel_release import verify_cleared_manifest

    verify_cleared_manifest(root)
    replay = ReplayMixer(shards, 2048, 2, SEED + 13)
    check(
        {s[0] for s in replay.streams}
        == {"lua_exec_pairs", "lua_exec", "synth", "prose", "code"},
        "need all five replay domains",
    )
    with (root / "train.jsonl").open() as f:
        groups = [json.loads(line) for line in f]
    # The existing sampler halves its target count in the 1024 bucket.
    # Use two draws of ten and re-bucket the twenty examples after rendering.
    source = LoopFuelBatchSampler(
        groups, tok, max_len=1024, buckets=(1024,), seed=SEED + 202, balance_mode="row"
    )
    check(
        not source.rejected_count
        and set(source.families) == set(RELEASE_FAMILIES)
        and sum(source.bucket_rows.values()) == 1200000,
        "wrong release mix",
    )
    return source, replay


def draw(source):
    items = []
    for _ in range(2):
        rows, _, family, _ = source.sample_microbatch(
            20,
            STEPS - 1,
            FULL_END,
            DROP_END,
            phase2c_anchor_prob=0.1,
            total_steps=STEPS,
            family_drop_overrides={MATH: {"phase2a_frac": 1.0}},
        )
        check(
            len(rows) == 10 and (family != MATH or all(d == 0 for *_, d in rows)),
            "Path A draw failed",
        )
        items.extend(rows)
    return items


def logical_batches(source, step, arm):
    for slot in range(3):
        # Always advance the reference stream, even on a replaced slot.
        rows = draw(source)
        if slot == step.slot and arm != "continued":
            rows = direct(step.items) if arm == "direct" else step.items
        yield rows


def train(folder, arm, ckpt, root, shards, *, out_dir=None, kernels="torch"):
    check(torch.cuda.is_available(), "full pilot needs a CUDA host")
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)
    ckpt = Path(ckpt)
    initial_sha = digest(ckpt)
    model, tok, opt = initialize(ckpt, device, kernels=kernels)
    is_mantis = _is_mantis(model)
    arch = getattr(model, "ARCH", "trapdoor24")
    source, replay = inputs(root, shards, tok)
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        log_mode = "w"
    else:
        out = folder / "runs" / f"{arm}_{time.time_ns()}"
        out.mkdir(parents=True, exist_ok=False)
        log_mode = "x"
    cfg = {
        "model": model.cfg.to_dict(),
        "train": {
            "arch": arch,
            "kernels": kernels,
            "arm": arm,
            "seed": SEED,
            "tokenizer_sha256": TOKENIZER_SHA,
            "initial_ckpt": str(ckpt),
            "initial": initial_sha,
            "corpus": digest(folder / "manifest.json"),
            "release": digest(root / "manifest.json"),
            "replay": str(shards),
            "steps": STEPS,
        },
    }
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    ema = None
    total = Counter()
    start = time.monotonic()
    with (out / "updates.jsonl").open(log_mode) as log:
        for step in schedule(folder, tok, is_mantis=is_mantis):
            if step.index == DROP_END:
                ema = ModelEMA(model)
            rows = list(logical_batches(source, step, arm))
            batches = [batch(tok, items, device) for items in rows]
            x, y, w, v, intra, domain = replay.next_microbatch(device)
            batches.append(
                (x, y, w, v, intra, int((x != tok.token_to_id("<|pad|>")).sum()))
            )
            metrics = update(model, opt, step.index, step.r, batches)
            if ema:
                ema.update(model)
            flops_kw = {"cycles": step.r} if is_mantis else {"r_burrow": step.r}
            total.update(
                inputs=sum(b[-1] for b in batches),
                padded=sum(b[0].numel() for b in batches),
                flops=sum(
                    model.cfg.training_flops_per_token(b[0].shape[1], **flops_kw)
                    * b[0].numel()
                    for b in batches
                ),
            )
            count = step.index + 1
            print(
                json.dumps(
                    {
                        "step": count,
                        "r": step.r,
                        "seconds": time.monotonic() - start,
                        "slot": step.slot,
                        "replay": domain,
                        "batches": [fingerprint(items) for items in rows],
                        "totals": total,
                        **metrics,
                    }
                ),
                file=log,
                flush=True,
            )
            if count % 50 == 0:
                print(count, metrics, total["inputs"], flush=True)
            if count in (FULL_END, DROP_END, STEPS):
                save_checkpoint(
                    out / f"step{count}.pt",
                    model,
                    opt,
                    cfg,
                    count,
                    total["padded"],
                    total["flops"],
                    arch=arch,
                    extra_payload={"tokenizer_sha256": TOKENIZER_SHA},
                )
    with ema.apply_to(model):
        save_checkpoint(
            out / "ckpt_final_ema.pt",
            model,
            opt,
            cfg,
            STEPS,
            total["padded"],
            total["flops"],
            arch=arch,
            extra_payload={"is_ema": True, "tokenizer_sha256": TOKENIZER_SHA},
        )
    summary = {
        "run": str(out),
        "arch": arch,
        "arm": arm,
        "kernels": kernels,
        "seconds": time.monotonic() - start,
        "tokens": total["inputs"],
        "peak_vram_bytes": int(torch.cuda.max_memory_allocated(device)),
        "final_ema_ckpt": str(out / "ckpt_final_ema.pt"),
    }
    (out / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
