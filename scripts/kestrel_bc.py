"""Kestrel B/C worker. All budgets start from the same untrained model."""

import argparse
import copy
import json
import math
import shutil
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import torch
from tokenizers import Tokenizer

from models.kestrel25.config import KESTREL25_EXACT_PARAMS
from models.kestrel25.data import budget_plan, validation_kind, verify_manifest
from models.kestrel25.model import Kestrel25Transformer
from models.kestrel25.recovery import load_checkpoint
from models.kestrel25.train import run_training
from scripts import kestrel_starter as original
from shared.data import DomainShardStream, resolve_domain_dir
from shared.evaluation.lua_exec import check_lua_exec
from shared.evaluation.manifest import digest, fingerprint
from shared.spectral_graft.cohorts import (
    DOMAINS,
    bits_per_byte,
    build_cohorts,
    documents,
    measure_at,
    pack,
    scored_bytes,
)
from shared.spectral_graft.comparison import read_curve
from shared.spectral_graft.pilot import (
    BC_FORMAT,
    BC_RANKS,
    FFN_ARMS,
    FFN_FORMAT,
    FFN_RANKS,
    FFN_WEIGHTS,
    GEMMA_FORMAT,
    GEMMA_RANKS,
    WIDTH_FORMAT,
    WIDTH_RANKS,
    Pilot,
    make_patch,
    tensor_hash,
)
from shared.spectral_graft.rules import paired_effect

BASELINE = Path("docs/audits/kestrel25_h100_graft_starter_v1.json")
PRIMARY = ("S", "Q", "Qs")
BUDGETS = (100, 90, 80, 70, 50, 20)
LONG_BUDGETS = (300, 270)
# Frozen at the screening run, before any confirmation scores were available.
RESERVED_SHA256 = "6023be23e478e9a3b6636af524d8c354818c8cf1a3fbba10cbbb854e16733ae9"
write = original.write


def read(path):
    return json.loads(path.read_text())


def recipe(data, budget, seed=1729):
    if budget not in BUDGETS + LONG_BUDGETS or seed not in (1729, 1730, 1731):
        raise ValueError("Invalid pilot")
    cfg = original.Kestrel25TrainConfig(
        seed=seed, kernels=original._kestrel_kernels("custom")
    )
    cfg.apply_data_mix("v3_1b")
    cfg.apply_pilot_scale(budget / 1000)
    # The depth schedule rounds the ramp to full blocks. At 70M only, the
    # half-block loader would otherwise exceed the trainer's final-batch bound.
    if budget == 70:
        cfg.batch_ramp_tokens = (
            math.ceil(cfg.batch_ramp_tokens / cfg.batch_tokens) * cfg.batch_tokens
        )
    cfg.ckpt_every = 1000
    cfg.data_dir = str(data)
    return cfg


def milestones(cfg):
    seen = 0
    result = {0: 0}
    last = len(cfg.build_depth_schedule())
    for step in range(1, last + 1):
        end = seen + cfg.current_batch_tokens(seen)
        kind = validation_kind(cfg, step, last, seen, end)
        if measure_at(step, seen, end, kind, total=cfg.total_tokens):
            result[step] = end
        seen = end
    if (
        last not in result
        or not cfg.total_tokens <= seen < cfg.total_tokens + cfg.batch_tokens
    ):
        raise ValueError("Incomplete schedule")
    return result


def synthetic(rows, seed):
    """Use the same random singular vectors, varying only the singular values."""
    gen = torch.Generator().manual_seed(seed + 73001)
    noise = torch.randn(rows.shape, dtype=torch.float64, generator=gen)
    target = rows.double()
    noise *= target.norm() / noise.norm()
    u, _, vh = torch.linalg.svd(noise, full_matrices=False)
    values = torch.linalg.svdvals(target)
    matched = ((u * values) @ vh).float()
    torch.testing.assert_close(
        torch.linalg.svdvals(matched.double()), values, rtol=2e-6, atol=1e-8
    )
    return noise.float(), matched


def tables(base, q, seed):
    ids, perm, fit = q["ids"], q["perm"], q["fit"]
    aligned, sham = original.qwen_pair(base, ids, q["qwen"], perm, fit)
    # torch.linalg.eigh in initialization.pca returns ascending eigenvalues.
    q64, s64 = original.qwen_pair(base, ids, q["qwen"][:, -64:], perm, fit)
    random_rows, spectral_rows = synthetic(aligned[ids], seed)
    random = base[:, :128].clone()
    spec = random.clone()
    random[ids] = random_rows
    spec[ids] = spectral_rows
    return {
        "Q": aligned,
        "Qs": sham,
        "RMS": random,
        "Spec": spec,
        "Q64": q64,
        "Qs64": s64,
    }


def cohorts(cfg, tok, audit):
    """Always derive the original cohort from the full 100M reference schedule."""
    packed, info = build_cohorts(cfg, tok)
    x, mask = packed["val"]
    if (
        fingerprint([tensor_hash(x), tensor_hash(mask), info["bytes"]])
        != audit["cohort_hash"]
    ):
        raise ValueError("Original evaluation cohort changed")
    cohorts = {"all": {"tokens": x, "mask": mask, "bytes": info["bytes"]}}
    start = 0
    ix = mask.nonzero()
    for d in DOMAINS:
        count = info["counts"][d]["val"]
        selected = ix[start : start + count]
        m = torch.zeros_like(mask)
        m[selected[:, 0], selected[:, 1]] = True
        cohorts[d] = {"tokens": x, "mask": m, "bytes": info["counts"][d]["bytes"]}
        start += count
    if start != len(ix) or sum(cohorts[d]["bytes"] for d in DOMAINS) != info["bytes"]:
        raise ValueError("BPB domain accounting mismatch")
    # Lock independent held-out documents now. Only confirmation seeds may score them.
    blocked = {r[-1] for rows in info["roster"].values() for r in rows}
    special = set(tok.get_added_tokens_decoder())
    reserved, roster = [], []
    total = 0
    for d in DOMAINS:
        folder = resolve_domain_dir(
            Path(cfg.data_dir), d, cfg.seq_len, prefer_binpack=True
        )
        path = folder / "val"
        if (path / "paired_manifest.json").exists():
            path /= read(path / "paired_manifest.json").get("twin_a", "twin_a")
        stream = DomainShardStream(path, cfg.seq_len)
        used = {r[1] for r in info["roster"]["val"] if r[0] == d}
        if stream.pack_mode != "binpack":
            used.update(j + offset for j in list(used) for offset in (-1, 1))
        n = 0
        blocks = (b for b in reversed(range(stream.num_blocks)) if b not in used)
        for loc, seq in documents(stream, blocks):
            if len(seq) >= cfg.seq_len or special.intersection(seq):
                continue
            checksum = fingerprint(seq)
            size = scored_bytes(tok, seq)
            if not size or checksum in blocked:
                continue
            blocked.add(checksum)
            roster.append([d, *loc, checksum])
            reserved.append((seq, len(seq) - 1))
            total += size
            n += len(seq) - 1
            if n >= 8192:
                break
        if n < 8192:
            raise ValueError(f"Insufficient second validation documents for {d}")
    x, mask = pack(reserved, cfg.seq_len)
    cohorts["reserved"] = {"tokens": x, "mask": mask, "bytes": total}
    return cohorts, roster


def verify_stage():
    stage = read(Path("stage.json"))
    baseline = read(BASELINE)
    if (
        stage["base"] != baseline["git_commit"]
        # Modal auto-mounts the launcher under its own module name. The client pins it.
        or any(
            digest(Path(name)) != v
            for name, v in stage["files"].items()
            if name != "scripts/modal_kestrel_bc.py"
        )
        or digest(Path("qwen.pt")) != baseline["donor_inputs_sha256"]["qwen.pt"]
    ):
        raise ValueError("Worker source or input mismatch")
    return baseline


def projected_tables(base, ids, wide, fit, ranks, *, precise_scale=False):
    """PCA eigenvalues are ascending. Each width retains the leading components."""
    if wide.shape != (len(ids), 512) or base.shape[1] != 512:
        raise ValueError("Unexpected projection size")
    result = {}
    for arm, rank in ranks.items():
        if arm == "S":
            continue
        rows = original.aligned_table(
            base, ids, wide[:, -rank:], fit, precise_scale=precise_scale
        )
        changed = (rows != base[:, :rank]).any(dim=1).nonzero().flatten()
        if not torch.equal(changed, ids.sort().values):
            raise ValueError("Embedding mask changed")
        result[arm] = rows
    return result


def width_tables(base, original_q, wide):
    ids = original_q["ids"]
    if (
        wide.shape != (len(ids), 512)
        or not torch.equal(wide[:, -128:], original_q["qwen"])
        or base.shape[1] != 512
    ):
        raise ValueError("Projection does not extend the original Qwen basis")
    return projected_tables(base, ids, wide, original_q["fit"], WIDTH_RANKS)


def gemma_tables(base, q, gemma, pin):
    ids, wide, fit = gemma["ids"], gemma["wide"], gemma["fit"]
    mask = torch.isin(q["ids"], ids)
    if (
        pin["donor"] != "google/gemma-4-E2B"
        or pin["fit"] != fit
        or fit != 5365
        or pin["check"] != 1337
        or len(ids) != fit + pin["check"]
        or not torch.equal(q["ids"][mask], ids)
        or int(mask[: q["fit"]].sum()) != fit
        or tensor_hash(ids) != pin["hula_ids_sha256"]
        or tensor_hash(wide) != pin["projection_sha256"]
    ):
        raise ValueError("Wrong Gemma donor, token order, split or projection")
    return projected_tables(base, ids, wide, fit, GEMMA_RANKS, precise_scale=True)


@torch.no_grad()
def ffn_tables(base, payload, pin):
    """Preserve each FFN's internal neuron pairing. Shuffle only residual coordinates."""
    perm, matrices = payload["perm"], payload["matrices"]
    order = torch.arange(512)
    if (
        set(matrices) != set(FFN_WEIGHTS)
        or perm.dtype != torch.long
        or not torch.equal(perm.sort().values, order)
        or (perm == order).any()
        or tensor_hash(perm) != pin["permutation_sha256"]
    ):
        raise ValueError("Invalid FFN layout or permutation")
    original_weights = dict(base.named_parameters())
    aligned, shuffled = {}, {}
    for name in FFN_WEIGHTS:
        target, source = original_weights[name], matrices[name]
        if (
            source.shape != target.shape
            or source.dtype != target.dtype
            or not source.isfinite().all()
            or source.norm() < 1e-9
            or tensor_hash(source) != pin["matrices"][name]
        ):
            raise ValueError(f"Invalid FFN source {name}")
        ratio = target.double().square().mean() / source.double().square().mean()
        w = source * ratio.sqrt().float()
        aligned[name] = w
        shuffled[name] = w[perm] if name.endswith(".w_down.weight") else w[:, perm]
        if torch.equal(w, shuffled[name]) or torch.equal(w, target):
            raise ValueError("Degenerate FFN arm")
    return {
        "GP": {n: aligned[n] for n in FFN_WEIGHTS[:3]},
        "GPS": aligned,
        "GPSs": shuffled,
    }


@torch.no_grad()
def prepare(
    root,
    data,
    *,
    cpu=False,
    seed=1729,
    reference_budget=100,
    wide=None,
    gemma=None,
    ffn=None,
):
    if ffn is not None and gemma is None:
        raise ValueError("FFN screen requires Gemma 512")
    if reference_budget not in (100, 300) or (reference_budget == 300 and seed == 1729):
        raise ValueError("Use a fresh confirmation seed for the 300M comparison")
    baseline = verify_stage()
    cfg = recipe(data, 100, seed)
    audit = read(original.AUDIT)
    tok = Tokenizer.from_file(str(original.TOKENIZER))
    if (
        verify_manifest(cfg) != baseline["manifest_sha256"]
        or digest(original.TOKENIZER) != audit["evaluation"]["tokenizer"]
        or cfg.to_dict() != dict(original.recipe(data).to_dict(), seed=seed)
    ):
        raise ValueError("Training data, tokenizer or recipe changed")
    sets, roster = cohorts(cfg, tok, audit)
    if fingerprint(roster) != RESERVED_SHA256:
        raise ValueError("Reserved validation documents changed")
    init = root / "init"
    init.mkdir(parents=True, exist_ok=False)
    write(init / "reserved.json", roster)
    torch.save(sets, init / "cohorts.pt")
    q = torch.load("qwen.pt", map_location="cpu", weights_only=True)
    ids = q["ids"]
    lengths = torch.tensor([min(8, len(tok.id_to_token(i))) for i in ids.tolist()])
    if (
        tensor_hash(ids) != read(original.SCREEN)["protocol"]["usable_ids_sha256"]
        or not torch.equal(lengths, lengths[q["perm"]])
        or q["fit"] != 5480
    ):
        raise ValueError("Qwen mask or shuffle changed")
    torch.manual_seed(seed)
    base = Kestrel25Transformer(cfg.model, cfg.kernels).eval()
    start = time.monotonic()
    blocks = {}
    if wide is not None or gemma is not None:
        if seed != 1729 or reference_budget != 100:
            raise ValueError("Width screen requires the original 100M recipe")
        budgets = (100,)
        if gemma is not None:
            if wide is not None:
                raise ValueError("Expected exactly one donor")
            fmt, ranks = GEMMA_FORMAT, GEMMA_RANKS
            values = gemma_tables(
                base.tok_emb.weight, q, gemma, read(Path("stage.json"))["gemma"]
            )
            if ffn is not None:
                fmt, ranks = FFN_FORMAT, FFN_RANKS
                blocks = ffn_tables(base, ffn, read(Path("stage.json"))["ffn"])
                values.update(dict.fromkeys(FFN_ARMS, values["G512"]))
        else:
            fmt, ranks = WIDTH_FORMAT, WIDTH_RANKS
            values = width_tables(base.tok_emb.weight, q, wide)
    else:
        fmt, ranks = BC_FORMAT, BC_RANKS
        budgets = LONG_BUDGETS if reference_budget == 300 else BUDGETS
        values = tables(base.tok_emb.weight, q, seed)
    common = {
        "format": fmt,
        "seed": seed,
        "manifest_sha256": baseline["manifest_sha256"],
        "cohort_hash": baseline["cohort_sha256"],
    }
    meta = {
        **common,
        "reference_budget": reference_budget,
        "pilot_params": KESTREL25_EXACT_PARAMS,
        "cpu_check": cpu,
        "stage": read(Path("stage.json")),
        "torch": str(torch.__version__),
        "arms": {},
        "controls_seconds": time.monotonic() - start,
        "cohorts_sha256": digest(init / "cohorts.pt"),
        "reserved_sha256": fingerprint(roster),
        "schedules": {},
    }
    for b in budgets:
        active = recipe(data, b, seed)
        meta["schedules"][str(b)] = {
            "config": active.to_dict(),
            "milestones": milestones(active),
            "pools": budget_plan(active),
        }
    for arm, rank in ranks.items():
        student = copy.deepcopy(base)
        if arm != "S":
            student.tok_emb.weight[:, :rank].copy_(values[arm])
        for name, value in blocks.get(arm, {}).items():
            student.get_parameter(name).copy_(value)
        patch = make_patch(student, base, arm, rank)
        if (
            seed == 1729
            and arm in PRIMARY
            and patch["result_hash"] != baseline["arms"][arm]["initial_weights_sha256"]
        ):
            raise ValueError(f"Initial weights differ for {arm}")
        path = init / f"{arm}.pt"
        torch.save({**common, **patch, "cohort": sets["all"]}, path)
        trial = copy.deepcopy(cfg)
        trial.run_name = arm
        trial.spectral_init = str(path)
        check = copy.deepcopy(base)
        Pilot(trial, check, common["manifest_sha256"])
        if not cpu:
            check = check.cuda()
        ids0 = sets["all"]["tokens"][:1, :64].to(check.tok_emb.weight.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=not cpu):
            logits = check(ids0, r_burrow=12, use_flex_mask=False)[0]
        if not torch.isfinite(logits).all():
            raise ValueError(f"Nonfinite {arm} logits")
        meta["arms"][arm] = {
            "sha256": digest(path),
            "result_hash": patch["result_hash"],
        }
        print("Verified", arm, patch["result_hash"][:12], flush=True)
    if len({x["result_hash"] for x in meta["arms"].values()}) != len(ranks):
        raise ValueError("Duplicate arm weights")
    write(init / "manifest.json", meta)
    return meta


@torch.inference_mode()
def score_lua(model, tok):
    """Batch only equal prompt lengths. Stop scoring at the first EOS in each row."""
    pairs = read(Path("lua.json"))
    if (
        len(pairs) != 600
        or fingerprint([p["pair_id"] for p in pairs])
        != read(original.AUDIT)["evaluation"]["lua_sample"]
    ):
        raise ValueError("Lua cohort changed")
    result = [{k: p[k] for k in ("pair_id", "hops")} for p in pairs]
    by_length = defaultdict(list)
    for i, p in enumerate(pairs):
        for side in ("a", "b"):
            prompt, answer = p[side]
            by_length[len(prompt)].append((i, side, prompt, answer))
    eos = tok.token_to_id("<|eos|>")
    for grouped in by_length.values():
        for start in range(0, len(grouped), 64):
            batch = grouped[start : start + 64]
            x = torch.tensor(
                [row[2] for row in batch], device=model.tok_emb.weight.device
            )
            y = model.generate_asymmetric(
                x, 12, r_burrow_answer=12, eos_id=eos
            ).tolist()
            for (i, side, _, answer), ids in zip(batch, y, strict=True):
                ended = eos in ids
                text = tok.decode(
                    ids[: ids.index(eos)] if ended else ids, skip_special_tokens=False
                )
                result[i][side] = check_lua_exec(answer, text, ended) == "exact_match"
    for r in result:
        r["both"] = r["a"] and r["b"]
    return result


def check_pair(row, reference):
    def trace(x):
        return [
            (r["tokens_seen"], r["last_depth"], r["cursor_hash"])
            for _, r in sorted(x["curve"].items(), key=lambda p: int(p[0]))
        ]

    if trace(row) != trace(reference) or row["rows"] != reference["rows"]:
        raise ValueError("Unpaired data stream or depth schedule")


def assess(root, folder, meta, cfg, arm, curve, patch_hash, *, reference=False):
    """Re-score raw checkpoints with the same tokenizer, domains and decoding."""
    started = time.monotonic()
    checkpoint = folder / "ckpt_final.pt"
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "final.pt"
        shutil.copyfile(checkpoint, path)
        state = load_checkpoint(path)
        last = max(map(int, curve["curve"]))
        if (
            state["train_config"]["spectral_sha256"] != patch_hash
            or state["manifest_sha256"] != meta["manifest_sha256"]
            or state["train_config"]["seed"] != meta["seed"]
            or state["step"] != last
            or state["tokens_seen"] != curve["curve"][str(last)]["tokens_seen"]
        ):
            raise ValueError("Wrong final checkpoint")
        model = Kestrel25Transformer(cfg.model, cfg.kernels)
        model.load_state_dict(state["model_state_dict"], strict=True)
        del state
        model = model.cuda().eval()
    path = root / "init/cohorts.pt"
    if digest(path) != meta["cohorts_sha256"]:
        raise ValueError("Scoring cohort changed")
    sets = torch.load(path, weights_only=True, map_location="cpu")
    bpb = curve["curve"][str(last)]["bits_per_byte"]
    width_screen = meta.get("format") in (WIDTH_FORMAT, GEMMA_FORMAT, FFN_FORMAT)
    docs = {d: [] for d in DOMAINS}
    scores = {
        d: bits_per_byte(
            model, sets[d], document_bits=docs[d] if width_screen else None
        )
        for d in DOMAINS
    }
    combined = sum(scores[d] * sets[d]["bytes"] for d in DOMAINS) / sets["all"]["bytes"]
    if not math.isclose(combined, bpb, abs_tol=0.0002):
        raise ValueError(f"Domain BPB mismatch {combined} vs {bpb}")
    out = {
        "raw_bpb": bpb,
        "ema_bpb": curve["ema"]["bits_per_byte"],
        "weighted_loss": curve["weighted_final"]["raw"],
        "domain_bpb": scores,
        "positions": curve["curve"][str(last)]["tokens_seen"],
        "training_steps_s": curve["curve"][str(last)]["training_steps_s"],
    }
    if meta["seed"] != 1729:
        out["reserved_bpb"] = bits_per_byte(model, sets["reserved"])
    if width_screen:
        out["document_bits"] = docs
    if reference or arm == "Q" or meta["seed"] != 1729 or width_screen:
        stats = score_lua(model, Tokenizer.from_file(str(original.TOKENIZER)))
        out["lua_correct_pairs"] = sum(x["both"] for x in stats)
        if reference:
            write(root / "reference_lua.json", stats)
        else:
            write(folder / "lua.json", stats)
            out["lua_vs_reference"] = paired_effect(
                stats, read(root / "reference_lua.json"), meta["seed"]
            )
    out["scoring_seconds"] = time.monotonic() - started
    return out


def reference(root, data, meta, old):
    audit = read(BASELINE)
    src = old / audit["batch_id"]
    if digest(src / "comparison.json") != audit["source_sha256"]["comparison.json"]:
        raise ValueError("Previous results changed")
    ref = read(src / "comparison.json")["curves"]
    prev = read(src / "init/manifest.json")
    for a in PRIMARY:
        if (
            prev["arms"][a]["result_hash"] != meta["arms"][a]["result_hash"]
            or ref[a]["curve"]["1984"]["bits_per_byte"]
            != audit["arms"][a]["raw_bpb"][-1]
        ):
            raise ValueError("Original controls changed")
    write(root / "controls100.json", {a: ref[a] for a in PRIMARY})
    scores = assess(
        root,
        src / "S",
        meta,
        recipe(data, 100),
        "S",
        ref["S"],
        prev["arms"]["S"]["sha256"],
        reference=True,
    )
    print("Re-scored S100", scores, flush=True)
    write(root / "reference.json", scores)


def screen(scores, ref, *, reference_budget=100):
    q = scores["Q"]
    flags = []
    if q["weighted_loss"] > 1.005 * ref["weighted_loss"]:
        flags.append("weighted_loss")
    for d in DOMAINS:
        if q["domain_bpb"][d] > 1.01 * ref["domain_bpb"][d]:
            flags.append(d)
    if q["lua_vs_reference"]["ci95_pp"][1] < 0:
        flags.append("lua")
    fields = ["raw_bpb"]
    if "reserved_bpb" in ref:
        fields.append("reserved_bpb")
    hits = {
        field: {a: scores[a][field] <= ref[field] for a in PRIMARY} for field in fields
    }
    better = all(
        q[field] < min(scores[a][field] for a in ("S", "Qs")) for field in fields
    )
    passes = all(hits[field]["Q"] for field in fields) and not flags
    return {
        f"matches_S{reference_budget}": hits["raw_bpb"],
        "matches_by_cohort": hits,
        "q_vs_reference_pct": {f: 100 * (q[f] / ref[f] - 1) for f in fields},
        "flags": flags,
        "advance": passes,
        "beats_both_controls": better,
        "candidate": passes and better and all(not hits[f]["S"] for f in fields),
        "reduction": 1 - q["positions"] / ref["positions"],
    }


def train(root, data, budget, arm):
    meta = read(root / "init/manifest.json")
    if meta.get("format") == FFN_FORMAT and (budget != 100 or arm not in FFN_ARMS):
        raise ValueError("Only the three Gemma FFN arms may train at 100M")
    if meta.get("format") == GEMMA_FORMAT and (
        budget != 100 or arm not in ("G128", "G512")
    ):
        raise ValueError("Only the two 100M Gemma arms may train")
    if meta.get("format") == WIDTH_FORMAT and (
        budget != 100 or arm not in ("Q256", "Q512")
    ):
        raise ValueError("Only the two wider arms may train")
    full = meta.get("reference_budget", 100)
    if budget > full or (
        full == 300
        and (
            budget not in LONG_BUDGETS
            or arm not in PRIMARY
            or (budget == full and arm == "Qs")
        )
    ):
        raise ValueError("Unplanned comparison")
    cfg = recipe(data, budget, meta["seed"])
    plan = meta["schedules"][str(budget)]
    if meta["cpu_check"] or cfg.to_dict() != plan["config"]:
        raise ValueError("Unverified recipe")
    parent = root / f"{budget}M"
    cfg.runs_dir = str(parent)
    cfg.run_name = arm
    cfg.spectral_init = str(root / "init" / f"{arm}.pt")
    cfg.spectral_sha256 = meta["arms"][arm]["sha256"]
    run_training(cfg)
    target = parent / arm
    result = read_curve(target, arm, meta, milestones=milestones(cfg))
    result["curve"] = {str(s): v for s, v in result["curve"].items()}
    if not all(
        math.isfinite(r["bits_per_byte"])
        for r in [*result["curve"].values(), result["ema"]]
    ) or not all(math.isfinite(v) for v in result["weighted_final"].values()):
        raise ValueError("Invalid values")
    if budget == 100 and meta["seed"] == 1729:
        check_pair(result, read(root / "controls100.json")["S"])
    elif arm != "S":
        check_pair(result, read(parent / "S/curve.json"))
    write(target / "curve.json", result)
    baseline = budget == full and arm == "S"
    metrics = assess(
        root, target, meta, cfg, arm, result, cfg.spectral_sha256, reference=baseline
    )
    if baseline:
        write(root / "reference.json", metrics)
    write(target / "metrics.json", metrics)
    print("Final", arm, budget, metrics, flush=True)
    if budget < full and arm == "Qs":
        scores = {a: read(parent / a / "metrics.json") for a in PRIMARY}
        ref = read(root / "reference.json")
        decision = screen(scores, ref, reference_budget=full)
        if meta["seed"] != 1729:
            decision["full_budget_q_vs_s_pct"] = {
                field: 100
                * (read(root / f"{full}M/Q/metrics.json")[field] / ref[field] - 1)
                for field in ("raw_bpb", "reserved_bpb", "weighted_loss")
            }
        write(parent / "decision.json", decision)
        print("Decision", budget, decision, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["cpu-check", "prepare", "train"])
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("/tmp/shards_8k_kestrel_v3"))
    p.add_argument("--old", type=Path, default=Path("/starter"))
    p.add_argument("--budget", type=int, choices=BUDGETS + LONG_BUDGETS)
    p.add_argument("--reference-budget", type=int, choices=(100, 300), default=100)
    p.add_argument("--arm", choices=BC_RANKS)
    p.add_argument("--seed", type=int, default=1729)
    args = p.parse_args()
    torch.set_num_threads(2)
    if args.action == "train":
        train(args.root, args.data, args.budget, args.arm)
    else:
        if args.action == "prepare":
            original.check_gpu()
        meta = prepare(
            args.root,
            args.data,
            cpu=args.action == "cpu-check",
            seed=args.seed,
            reference_budget=args.reference_budget,
        )
        if args.action == "prepare" and args.seed == 1729:
            reference(args.root, args.data, meta, args.old)
