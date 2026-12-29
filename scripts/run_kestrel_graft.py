"""Kestrel 25M spectral initialization, matched v3 screen. No donor training."""

import argparse
import copy
import json
import os
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

from models import load_model_from_ckpt
from models.kestrel25.bench import _kestrel_kernels
from models.kestrel25.config import KESTREL25_EXACT_PARAMS, Kestrel25TrainConfig
from models.kestrel25.data import verify_manifest
from models.kestrel25.model import Kestrel25Transformer
from models.kestrel25.train import build_optimizer, run_training
from scripts.eval_mantis_lua_pairs import select_pairs
from shared.evaluation.manifest import digest, fingerprint
from shared.evaluation.runner import check_tokenizer
from shared.spectral_graft.cohorts import build_cohorts
from shared.spectral_graft.initialization import (
    batches,
    capture,
    consensus,
    fit_blocks,
    pca,
    scaled_table,
)
from shared.spectral_graft.pilot import ARMS, EMB, Pilot, make_patch, tensor_hash

AUDIT = Path("docs/audits/mantis50_1b_design_comparison_v1.json")
TOKENIZER = Path("data/lua_sft/tokenizer.json")
LUA = Path("data/loop_fuel/lua_eval_v1/eval/val_pairs.jsonl")
RANK = 64
RIDGE = 0.01


def save_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def sources():
    files = [
        AUDIT,
        Path("scripts/run_kestrel_graft.py"),
        Path("scripts/eval_mantis_lua_pairs.py"),
        Path("models/kestrel25/bench.py"),
        *(
            Path("models") / name / "model.py"
            for name in (
                "mantis_prime",
                "mantis_raptor",
                "mantis_hive",
                "mantis50",
                "mantis_turbo",
            )
        ),
        *sorted(Path("shared/spectral_graft").glob("*.py")),
        *(
            Path("models/kestrel25") / f"{stem}.py"
            for stem in ("train", "model", "config", "data", "recovery")
        ),
        Path("shared/data.py"),
        Path("shared/muon.py"),
        Path("models/trapdoor24/model.py"),
    ]
    return {str(p): digest(p) for p in files}


def inputs():
    audit = json.loads(AUDIT.read_text())
    ev = audit["evaluation"]
    if digest(TOKENIZER) != ev["tokenizer"] or digest(LUA) != ev["lua_source"]:
        raise ValueError("Input hash mismatch")
    tok = Tokenizer.from_file(str(TOKENIZER))
    tok.no_truncation()
    tok.no_padding()
    rows = select_pairs(LUA, 100)
    if (
        len(rows) != 600
        or fingerprint([r["pair_id"] for r in rows]) != ev["lua_sample"]
    ):
        raise ValueError("Wrong Lua roster")
    return audit, tok, rows


def config(seed):
    cfg = Kestrel25TrainConfig(seed=seed, kernels=_kestrel_kernels("custom"))
    cfg.apply_data_mix("v3_1b")
    cfg.apply_pilot_scale(0.1)
    cfg.ckpt_every = 1000
    if len(cfg.build_depth_schedule()) != 1984:
        raise ValueError("Pilot budget has changed")
    return cfg


@torch.no_grad()
def donors(audit, tok, stream, n_fit, meta):
    projections = []
    for name in ("prime", "hive", "raptor"):
        started = time.perf_counter()
        key = name + "_raw"
        entry = audit["checkpoints"][key]
        if digest(entry["path"]) != entry["sha256"]:
            raise ValueError(f"Wrong donor: {key}")
        model, state = load_model_from_ckpt(
            entry["path"], torch.device("cuda"), kernel_backend="torch"
        )
        check_tokenizer(model.cfg, state, audit["evaluation"]["tokenizer"], tok)
        if (
            model.ARCH != "mantis_" + name
            or state.get("is_ema")
            or state["tokens_seen"] != audit["training"]["positions"]
            or state["manifest_sha256"] != meta["manifest_sha256"]
        ):
            raise ValueError(f"Wrong donor training state: {name}")
        del state
        states = capture(model.eval(), stream)[0]
        torch.cuda.synchronize()
        captured = time.perf_counter()
        projections.append(pca(states, model.tok_emb.weight, n_fit))
        torch.cuda.synchronize()
        meta["donors"][name] = {k: entry[k] for k in ("path", "sha256")}
        meta["donors"][name].update(
            load_capture_s=captured - started, pca_s=time.perf_counter() - captured
        )
        print(f"Captured {name} {tuple(states.shape)}", flush=True)
        del model, states
    return projections


def student(cfg):
    torch.manual_seed(cfg.seed)
    model = Kestrel25Transformer(cfg.model, cfg.kernels).cuda()
    if model.count_parameters() != KESTREL25_EXACT_PARAMS:
        raise ValueError("Unexpected student size")
    return model


def smoke(path, cfg, manifest_sha, ids):
    """Exercise the same initialization, forward, backward, router and optimizer on a throwaway model."""
    model = student(cfg)
    cfg = copy.deepcopy(cfg)
    cfg.spectral_init = str(path)
    Pilot(cfg, model, manifest_sha)
    optimizer = build_optimizer(cfg, model, torch.device("cuda"))
    ids = ids[:1, :512].cuda()
    mask = (ids[:, 1:] != 2) & (ids[:, :-1] != 1)
    model.reset_load_stats()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(
            ids[:, :-1],
            r_burrow=8,
            track_load=True,
            active_mask=mask,
            use_flex_mask=False,
        )[0]
        loss = F.cross_entropy(logits[mask], ids[:, 1:][mask])
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), cfg.grad_clip, error_if_nonfinite=True
    )
    optimizer.step()
    stats = model.update_load_balance_biases(0)
    if (
        not torch.isfinite(loss)
        or not all(p.isfinite().all() for p in model.parameters())
        or not stats["load_max"] > 0
    ):
        raise ValueError("Unstable student")
    return {"loss": loss.item(), "grad_norm": norm.item(), **stats}


def prepare(root, cfg):
    out = root / "init"
    out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    audit, tok, _ = inputs()
    manifest = verify_manifest(cfg)
    if manifest != audit["training"]["manifest_sha256"]:
        raise ValueError("Wrong v3 data")
    packed, info = build_cohorts(cfg, tok)
    save_json(out / "roster.json", info)
    tokens, mask = packed["val"]
    cohort = {"tokens": tokens, "mask": mask, "bytes": info["bytes"]}
    common = {
        "format": "kestrel-spectral-v1",
        "seed": cfg.seed,
        "manifest_sha256": manifest,
        "cohort_hash": fingerprint(
            [tensor_hash(tokens), tensor_hash(mask), info["bytes"]]
        ),
    }
    meta = {
        **common,
        "snapshot": Path.cwd().name,
        "queue_uid": os.getenv("HULA_QUEUE_JOB_UID"),
        "sources": sources(),
        "donors": {},
        "arms": {},
        "rank": RANK,
        "ridge_multiplier": RIDGE,
        "principal_components": 128,
        "alignment_iterations": 12,
        "counts": info["counts"],
        "roster_sha256": digest(out / "roster.json"),
        "evaluation": audit["evaluation"],
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(),
        "precision": "BF16 forward, FP32 projections, FP64 ridge",
        "recipe": cfg.to_dict(),
        "pilot_params": KESTREL25_EXACT_PARAMS,
    }
    stream = batches(packed)
    ids, keep = packed["fit"]
    fit_tokens = ids[keep].cuda()
    n_fit = fit_tokens.numel()
    if n_fit != 65536 or int(packed["check"][1].sum()) != 8192:
        raise ValueError("Wrong cohort size")
    print("Frozen positions", info["counts"], flush=True)
    t = time.perf_counter()
    projections = donors(audit, tok, stream, n_fit, meta)
    torch.cuda.synchronize()
    meta["donor_capture_pca_s"] = time.perf_counter() - t
    t = time.perf_counter()
    targets = {}
    meta["projection_s"] = {}
    for arm, donors_used in (("C", projections[-1:]), ("D", projections)):
        started = time.perf_counter()
        targets[arm] = consensus(donors_used, n_fit)
        torch.cuda.synchronize()
        meta["projection_s"][arm] = time.perf_counter() - started
    del donors_used
    del projections
    base = student(cfg).eval().requires_grad_(False)
    tables = {
        k: scaled_table(v, base.tok_emb.weight, fit_tokens) for k, v in targets.items()
    }
    torch.cuda.synchronize()
    meta["alignment_s"] = time.perf_counter() - t
    for arm in ARMS:
        t = time.perf_counter()
        m = copy.deepcopy(base)
        if arm != "A":
            m.tok_emb.weight[:, :RANK].copy_(tables["C" if arm == "C" else "D"])
        errors = (
            fit_blocks(m, stream, targets[arm].states, n_fit, ridge=RIDGE)
            if arm in targets
            else {}
        )
        artifact = {**common, **make_patch(m, base, arm, RANK), "cohort": cohort}
        path = out / f"{arm}.pt"
        torch.save(artifact, path)
        data = {
            "sha256": digest(path),
            "base_hash": artifact["base_hash"],
            "result_hash": artifact["result_hash"],
            "changes": {
                k: {"shape": list(v.shape), "sha256": tensor_hash(v)}
                for k, v in artifact["patch"].items()
            },
            "held_out_mse_by_depth": errors,
            "fit_and_save_s": time.perf_counter() - t,
        }
        del m
        data["smoke"] = smoke(path, cfg, manifest, ids)
        print("Arm", arm, data["smoke"], flush=True)
        meta["arms"][arm] = data
    meta["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
    if meta["arms"]["B"]["changes"][EMB] != meta["arms"]["D"]["changes"][EMB]:
        raise ValueError("B and D must start with identical embeddings")
    meta["elapsed_s"] = time.perf_counter() - start
    save_json(out / "manifest.json", meta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "train", "compare"])
    parser.add_argument("--root", type=Path, default=Path("runs/spectral_graft/v1/e2"))
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--arm", choices=list(ARMS))
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Use the popos GPU queue")
    torch.set_num_threads(4)
    cfg = config(args.seed)
    root = args.root / str(cfg.seed)
    if args.action == "prepare":
        prepare(root, cfg)
        return
    meta = json.loads((root / "init/manifest.json").read_text())
    if meta["sources"] != sources() or meta["recipe"] != cfg.to_dict():
        raise ValueError("Source or training configuration changed since fitting")
    if args.action == "train":
        if not args.arm:
            parser.error("Training requires an arm")
        cfg.spectral_init = str(root / "init" / f"{args.arm}.pt")
        cfg.spectral_sha256 = meta["arms"][args.arm]["sha256"]
        cfg.runs_dir = str(root)
        cfg.run_name = args.arm
        run_training(cfg)
    else:
        from shared.spectral_graft.comparison import compare

        _, tok, rows = inputs()
        compare(root, meta, tok, rows)


if __name__ == "__main__":
    main()
