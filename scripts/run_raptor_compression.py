"""Run the preregistered Raptor M5 six-cycle compression test on one CUDA GPU."""

import argparse
import json
import os
import time
from pathlib import Path
from statistics import median

import torch
from tokenizers import Tokenizer

from models import load_model_from_ckpt
from shared.bench import profile_model
from shared.evaluation.manifest import digest, fingerprint
from shared.evaluation.runner import check_tokenizer
from shared.spectral_graft.compression import (
    Correction,
    capture_batch,
    corrected_exit,
    cycle_pools,
    reduced_rank_ridge,
    shuffled_targets,
)
from shared.spectral_graft.rules import (
    batches,
    check_disjoint,
    evaluate,
    examples,
    paired_effect,
    roster,
)

SEED = 1729
RANKS = (16, 32, 64)
RIDGE = (0.001, 0.01, 0.1)
SIZES = {"train": 4096, "dev": 512, "test_in_range": 200, "test_depth": 200}
FIT_DIGESTS = {
    "train": "45af2f23e5ebffb03405ee9b35dd8d316620e2a5c6572c62b07e1a1854b59891",
    "dev": "30b6fdb98695b287e1242c9891af8ece7e6ee8b1a861b41d5df84d5b36a58549",
}
THRESHOLDS = {"test_depth": 59, "test_in_range": 190, "tokens_per_s": 150}
TESTS = ("test_in_range", "test_depth")
AUDIT = Path("docs/audits/mantis50_1b_design_comparison_v1.json")


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def inputs(root, out):
    audit = json.loads(AUDIT.read_text())
    parent = audit["checkpoints"]["raptor_m5"]
    checkpoint = Path(parent["path"])
    tok_file = Path("data/lua_sft/tokenizer.json")
    checks = {checkpoint: parent["sha256"], tok_file: audit["evaluation"]["tokenizer"]}
    paths = {s: root / f"prontoqa_{s}_pairs.jsonl" for s in SIZES}
    for s, p in paths.items():
        checks[p] = (
            FIT_DIGESTS[s] if s in FIT_DIGESTS else audit["evaluation"]["rules"][p.name]
        )
    for p, expected in checks.items():
        if digest(p) != expected:
            raise ValueError(f"Unverified input {p}")
    tok = Tokenizer.from_file(str(tok_file))
    tok.no_padding()
    tok.no_truncation()
    rows = {s: roster(paths[s], s, n, SEED) for s, n in SIZES.items()}
    check_disjoint(rows)
    rows["renamed"] = [r for r in rows["dev"] if r["hops"] == 3]
    items = {s: examples(rs, tok, rename=s == "renamed") for s, rs in rows.items()}
    files = [
        Path(__file__),
        Path("models/mantis_turbo/model.py"),
        Path("models/mantis_raptor/model.py"),
        *sorted(Path("shared/spectral_graft").glob("*.py")),
    ]
    meta = {
        "queue_job_uid": os.getenv("HULA_QUEUE_JOB_UID"),
        "snapshot": Path.cwd().name,
        "sources": {
            str(p.relative_to(Path.cwd()) if p.is_absolute() else p): digest(p)
            for p in files
        },
        "checksums": {str(k): v for k, v in checks.items()},
        "seed": SEED,
        "ranks": RANKS,
        "ridge": RIDGE,
        "thresholds": THRESHOLDS,
        "torch": str(torch.__version__),
        "device": torch.cuda.get_device_name(),
        "cuda": torch.version.cuda,
        "kernels": "custom",
        "dtype": "bf16 autocast",
        "roster": {s: [r["pair_id"] for r in rs] for s, rs in rows.items()},
        "token_hashes": {s: fingerprint(v) for s, v in items.items()},
        "selection": "maximize original + renamed 3-hop dev pairs, then minimize rank and decode ms",
    }
    out.mkdir(parents=True, exist_ok=False)
    save(out / "manifest.json", meta)
    model, state = load_model_from_ckpt(
        checkpoint, torch.device("cuda"), kernel_backend="custom"
    )
    check_tokenizer(model.cfg, state, checks[tok_file], tok)
    if (
        model.ARCH != "mantis_raptor"
        or state["step"] != 413
        or model.cfg.d_model != 512
        or not model.cfg.exit_normalize
        or model.cfg.exit_sync_alpha != 0.1
        or model.cfg.eos_id != tok.token_to_id("<|eos|>")
    ):
        raise ValueError("Unexpected Raptor checkpoint configuration")
    return model.eval().requires_grad_(False), tok, rows, items


def smoke(model, items):
    device = model.tok_emb.weight.device
    prompt, answer, _ = items[0]
    x = torch.tensor([prompt], device=device)
    y = torch.tensor([answer], device=device)
    capture_batch(model, x, y, check=True)
    zero = Correction(
        torch.zeros(512, 16, device=device), torch.zeros(16, 512, device=device)
    )
    with torch.autocast("cuda", dtype=torch.bfloat16):
        ref = model.forward_hidden(x, cycles=6)[0][:, -1:]
        cache = model.make_cache(batch_size=1, device=device)
        with corrected_exit(model, zero):
            torch.testing.assert_close(
                model.forward_hidden(x, cycles=6)[0][:, -1:], ref, rtol=0, atol=0
            )
            model.forward_hidden(x[:, :-1], cycles=0, prefix_only=True, cache=cache)
            with cycle_pools(model, (6,)):
                cached = model.forward_hidden(x[:, -1:], cycles=6, cache=cache)[0]
        cos = torch.nn.functional.cosine_similarity(
            cached.float(), ref.float(), dim=-1
        ).item()
        # BF16 single-token expert dispatch can differ from full-sequence routing.
        if not cos > 0.98:
            raise ValueError(f"Unexpected cached/full C6 cosine {cos}")
    baseline = model.generate_asymmetric(x, 6, cycles_answer=6, eos_id=model.cfg.eos_id)
    with corrected_exit(model, zero):
        actual = model.generate_asymmetric(
            x, 6, cycles_answer=6, eos_id=model.cfg.eos_id
        )
    torch.testing.assert_close(actual, baseline, rtol=0, atol=0)
    return {
        "zero_parity": True,
        "six_cycles_verified": True,
        "c6_in_c9_exact": True,
        "cached_full_cosine": cos,
        "kv_bytes": cache.persistent_bytes(),
    }


def collect(model, items):
    device = model.tok_emb.weight.device
    pools, changes, hops = [], [], []
    for idx in batches(items, 48):
        prompts = torch.tensor([items[i][0] for i in idx], device=device)
        answers = torch.tensor([items[i][1] for i in idx], device=device)
        x, y = capture_batch(model, prompts, answers)
        pools.append(x.cpu())
        changes.append(y.cpu())
        hops.extend(items[i][2] for i in idx)
    x, y = torch.cat(pools), torch.cat(changes)
    if not (torch.isfinite(x).all() and torch.isfinite(y).all()):
        raise ValueError("Nonfinite activations")
    return x, y, torch.tensor(hops)


def profile(model, depth):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        p = profile_model(model, model.tok_emb.weight.device, "quick", depth=depth)
    return {
        "ms": p["decode_ms"]["1024"],
        "peak_mib": p["peak_mib"],
        "kv_mib": p["kv_mib"],
    }


def select(model, tok, rows, items, out):
    x, y, hops = collect(model, items["train"])
    dx, dy, _ = collect(model, items["dev"])
    print(
        f"Captured {x.size(0)} fit and {dx.size(0)} dev examples, {x.size(1)} positions each",
        flush=True,
    )
    # All answer spans have two tokens plus EOS, so flat rows weight each example equally.
    train_x = x.flatten(0, 1)
    candidates = []

    def score(correction, rank, ridge):
        mse = (
            float((dy - correction(dx)).square().mean())
            if correction
            else float(dy.square().mean())
        )
        gpu = correction.to("cuda") if correction else None
        with corrected_exit(model, gpu):
            result = {
                s: evaluate(model, tok, rows[s], items[s], 6, batch_size=32)[0]
                for s in ("dev", "renamed")
            }
            # Use only the latency of this actual map when breaking ties within a rank.
            ms = profile(model, 6)["ms"]
        hits = result["dev"]["by_hop"]["3"]["both"] + result["renamed"]["both"]
        result.update(rank=rank, ridge=ridge, mse=mse, hits=hits, decode_ms=ms)
        print(
            f"Dev rank={rank} ridge={ridge} 3-hop + renamed={hits} mse={mse:.6f} ms={ms:.3f}",
            flush=True,
        )
        return result

    baseline = score(None, 0, None)
    for ridge in RIDGE:
        fits = reduced_rank_ridge(train_x, y.flatten(0, 1), ridge, RANKS)
        for rank, fit in fits.items():
            candidates.append((score(fit, rank, ridge), fit))
    best, chosen = min(
        candidates, key=lambda v: (-v[0]["hits"], v[0]["rank"], v[0]["decode_ms"])
    )
    rank = best["rank"]
    shuffled = shuffled_targets(y, hops, SEED)
    null = reduced_rank_ridge(train_x, shuffled.flatten(0, 1), best["ridge"], [rank])[
        rank
    ]
    sweep = {
        "baseline": baseline,
        "candidates": [v[0] for v in candidates],
        "selected": best,
        "shuffled": score(null, rank, best["ridge"]),
    }
    save(out / "selection.json", sweep)
    factors = out / "factors.pt"
    torch.save(
        {
            "corrected": chosen.tensors(),
            "shuffled": null.tensors(),
            "manifest_sha256": digest(out / "manifest.json"),
            "rank": rank,
            "ridge": best["ridge"],
        },
        factors,
    )
    saved = torch.load(factors, weights_only=True, map_location="cpu")
    print(f"Locked rank={rank} ridge={best['ridge']} before test", flush=True)
    return sweep, {
        key: Correction(**saved[key]).to("cuda") for key in ("corrected", "shuffled")
    }


def benchmark(model, tok, rows, items, maps, out):
    arms = {
        "c6": (6, None),
        "c9": (9, None),
        "corrected": (6, maps["corrected"]),
        "shuffled": (6, maps["shuffled"]),
    }
    results = {k: {"profiles": []} for k in arms}
    keys = list(arms)
    for repeat in range(5):
        start = repeat % len(keys)
        for name in keys[start:] + keys[:start]:
            depth, corr = arms[name]
            with corrected_exit(model, corr):
                results[name]["profiles"].append(profile(model, depth))
    records = {}
    for name, (depth, corr) in arms.items():
        result = results[name]
        result["tokens_per_s"] = 1000 / median(p["ms"] for p in result["profiles"])
        records[name] = {}
        with corrected_exit(model, corr):
            for split in TESTS:
                result[split], details = evaluate(
                    model, tok, rows[split], items[split], depth
                )
                records[name][split] = details
                save(out / f"{name}_{split}.json", details)
                print(
                    f"{name} {split} {result[split]['both']}/{len(details)} "
                    f"{result['tokens_per_s']:.2f} tok/s",
                    flush=True,
                )
    for name, group in records.items():
        results[name]["vs"] = {
            control: {s: paired_effect(group[s], base[s], SEED) for s in TESTS}
            for control, base in records.items()
            if control != name
        }
    return results


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--pairs",
        type=Path,
        default=Path.home() / "Projects/trainingdata/trapdoor24_icot",
    )
    args = parser.parse_args()
    out = args.out
    started = time.perf_counter()
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    model, tok, rows, items = inputs(args.pairs.expanduser(), out)
    checks = smoke(model, items["train"])
    print("GPU parity checks passed", checks, flush=True)
    selection, maps = select(model, tok, rows, items, out)
    # Instrument one actual corrected decode outside timed regions.
    x = torch.tensor([items["dev"][0][0]], device="cuda")
    with corrected_exit(model, maps["corrected"]), cycle_pools(model, (6,)):
        model.generate_asymmetric(x, 1, cycles_answer=6)
    results = benchmark(model, tok, rows, items, maps, out)
    real = results["corrected"]
    gates = {s: real[s]["both"] >= THRESHOLDS[s] for s in TESTS}
    gates["speed"] = real["tokens_per_s"] >= THRESHOLDS["tokens_per_s"]
    gates["beats_shuffled"] = (
        real["test_depth"]["both"] > results["shuffled"]["test_depth"]["both"]
    )
    reproduced = all(
        [results[k][s]["both"] for s in TESTS] == ref
        for k, ref in (("c6", [194, 34]), ("c9", [195, 83]))
    )
    summary = {
        "elapsed_s": time.perf_counter() - started,
        "smoke": checks,
        "selection": selection,
        "arms": results,
        "thresholds": THRESHOLDS,
        "gates": gates,
        "baselines_replayed": reproduced,
        "decision": ("advance" if all(gates.values()) else "stop")
        if reproduced
        else "check_baselines",
        "artifact_hashes": {
            p.name: digest(p) for p in sorted(out.iterdir()) if p.is_file()
        },
    }
    save(out / "summary.json", summary)
    print("Decision", summary["decision"], gates, flush=True)


if __name__ == "__main__":
    main()
