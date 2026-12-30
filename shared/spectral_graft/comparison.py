"""Compare four matched Kestrel pilots on fixed-depth BPB and paired Lua."""

import json
import time

import torch

from models import load_model_from_ckpt
from shared.evaluation.lua_exec import check_lua_exec
from shared.evaluation.manifest import digest
from shared.spectral_graft.pilot import ARMS
from shared.spectral_graft.rules import paired_effect

STEPS = {0: 0, 1556: 71_958_528, 1679: 80_019_456, 1984: 100_007_936}


def read_curve(folder, arm, meta, *, milestones=None):
    expected = STEPS if milestones is None else milestones
    final_step = max(expected)
    config = json.loads((folder / "config.json").read_text())
    summary = json.loads((folder / "summary.json").read_text())
    if (
        config["spectral_sha256"] != meta["arms"][arm]["sha256"]
        or config["seed"] != meta["seed"]
        or summary["manifest_sha256"] != meta["manifest_sha256"]
        or summary["params"] != meta["pilot_params"]
        or summary["tokens_seen"] != expected[final_step]
        or (milestones is not None and summary["updates"] != final_step)
    ):
        raise ValueError(f"Incompatible {arm} checkpoint")
    raw, ema, weighted = {}, None, {}
    for line in (folder / "evals.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r.get("validation") == "spectral_bpb":
            if r["arm"] != arm or r["cohort_hash"] != meta["cohort_hash"]:
                raise ValueError("Mismatched BPB cohort")
            if r["is_ema"]:
                ema = r
            else:
                if r["step"] in raw:
                    raise ValueError("Duplicate measurement")
                raw[r["step"]] = r
        # The stock trainer writes final EMA losses with is_ema but no validation tag.
        elif r["step"] == final_step and "val_loss_rb12" in r:
            weighted["ema" if r.get("is_ema") else "raw"] = r["val_loss_rb12"]
    if (
        (milestones is not None and set(raw) != set(expected))
        or any(raw[step]["tokens_seen"] != seen for step, seen in expected.items())
        or not ema
        or ema["step"] != final_step
        or len(weighted) != 2
    ):
        raise ValueError("Missing final or milestone measurements")
    return {
        "curve": raw,
        "ema": ema,
        "weighted_final": weighted,
        "train_and_validation_min": summary["minutes"],
        "peak_gib": summary["peak_alloc_gib"],
        "rows": summary["rows_by_pool"],
    }


def crossing(curve, target):
    """First observed match, with interpolation only between adjacent deep-phase checks."""
    previous = None
    for step, record in sorted(curve.items()):
        if record["last_depth"] != 16 or step > 1679:
            previous = None
            continue
        if record["bits_per_byte"] <= target:
            match = {
                "step": step,
                "positions": record["tokens_seen"],
                "elapsed_s": record["elapsed_s"],
            }
            if previous:
                fraction = (previous["bits_per_byte"] - target) / (
                    previous["bits_per_byte"] - record["bits_per_byte"]
                )
                match["interpolated_positions"] = round(
                    previous["tokens_seen"]
                    + fraction * (record["tokens_seen"] - previous["tokens_seen"])
                )
            return match
        previous = record
    return None


def setup_cost(arm, meta):
    """Standalone capture, projection and fit time. B and D each incur the shared preparation."""
    cost = meta["arms"][arm]["fit_and_save_s"]
    if arm == "A":
        return cost
    names = ["raptor"] if arm == "C" else meta["donors"]
    return (
        cost
        + meta["projection_s"]["C" if arm == "C" else "D"]
        + sum(
            meta["donors"][k]["load_capture_s"] + meta["donors"][k]["pca_s"]
            for k in names
        )
    )


def gate(results):
    def cursors(result):
        return {
            step: (r["cursor_hash"], r["tokens_seen"])
            for step, r in result["curve"].items()
        }

    if any(
        cursors(r) != cursors(results["A"]) or r["rows"] != results["A"]["rows"]
        for r in results.values()
    ):
        raise ValueError("Unpaired loader or schedule states")
    fixed = {a: r["curve"][1556]["bits_per_byte"] for a, r in results.items()}
    reference = results["B"]["curve"][1679]["bits_per_byte"]
    return {
        "D_at_72M_le_B_at_80M": fixed["D"] <= reference,
        "D_beats_A_at_72M": fixed["D"] < fixed["A"],
        "D_beats_C_at_72M": fixed["D"] < fixed["C"],
    }


@torch.inference_mode()
def lua(model, tok, rows):
    eos = tok.token_to_id("<|eos|>")
    records = []
    for row in rows:
        result = {"pair_id": row["pair_id"], "family": row["family"]}
        for side in ("a", "b"):
            item = row[side]
            prompt = torch.tensor(
                [tok.encode(item["prompt"], add_special_tokens=False).ids],
                device=model.tok_emb.weight.device,
            )
            ids = model.generate_asymmetric(prompt, 12, r_burrow_answer=12, eos_id=eos)[
                0
            ].tolist()
            ended = bool(ids and ids[-1] == eos)
            output = tok.decode(ids[:-1] if ended else ids, skip_special_tokens=False)
            result[side] = {
                "prediction": output,
                "eos": ended,
                "ok": check_lua_exec(item["answer"], output, ended) == "exact_match",
            }
        result["both"] = result["a"]["ok"] and result["b"]["ok"]
        records.append(result)
    return records


def compare(root, meta, tok, rows):
    final = root / "summary.json"
    if final.exists():
        raise FileExistsError(final)
    results = {a: read_curve(root / a, a, meta) for a in ARMS}
    criteria = gate(results)
    reference = results["B"]["curve"][1679]["bits_per_byte"]
    hashes = {"init/manifest.json": digest(root / "init/manifest.json")}
    paired = {}
    for a, result in results.items():
        result["standalone_setup_s"] = setup_cost(a, meta)
        match = crossing(result["curve"], reference)
        if match is not None:
            match["wall_s_including_setup"] = (
                match["elapsed_s"] + result["standalone_setup_s"]
            )
        result["first_deep_match_to_B80"] = match
        result["lua"] = {}
        for kind, suffix in (("raw", ""), ("ema", "_ema")):
            ckpt = root / a / f"ckpt_final{suffix}.pt"
            hashes[str(ckpt.relative_to(root))] = digest(ckpt)
            f = root / a / f"lua_{kind}.json"
            start = time.perf_counter()
            model, state = load_model_from_ckpt(
                ckpt, torch.device("cuda"), kernel_backend="custom"
            )
            if (
                state["train_config"]["spectral_sha256"] != meta["arms"][a]["sha256"]
                or state["step"] != 1984
            ):
                raise ValueError("Checkpoint provenance mismatch")
            del state
            records = lua(model.eval(), tok, rows)
            del model
            f.write_text(json.dumps(records) + "\n")
            hashes[str(f.relative_to(root))] = digest(f)
            paired[a, kind] = [
                {"hops": r["family"], "both": r["both"], "pair_id": r["pair_id"]}
                for r in records
            ]
            result["lua"][kind] = {
                "both": sum(r["both"] for r in records),
                "total": len(records),
                "elapsed_s": time.perf_counter() - start,
            }
            print(a, kind, result["lua"][kind], flush=True)
    for a, result in results.items():
        for kind in ("raw", "ema"):
            result["lua"][kind]["vs_B"] = paired_effect(
                paired[a, kind], paired["B", kind], meta["seed"]
            )
    retention = {
        "raw_D_beats_B": results["D"]["curve"][1984]["bits_per_byte"]
        < results["B"]["curve"][1984]["bits_per_byte"],
        "lua_regression": any(
            results["D"]["lua"][kind]["vs_B"]["ci95_pp"][1] < 0
            for kind in ("raw", "ema")
        ),
    }
    report = {
        "seed": meta["seed"],
        "arms": results,
        "hashes": hashes,
        "screen": criteria,
        "retention": retention,
        "screen_passed": all(criteria.values()),
        "initialization_s": meta["elapsed_s"],
        "donor_capture_pca_s": meta["donor_capture_pca_s"],
        "alignment_s": meta["alignment_s"],
        "fit_and_save_s": {a: m["fit_and_save_s"] for a, m in meta["arms"].items()},
    }
    tmp = final.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(final)
    print("Screen", criteria, "Retention", retention, flush=True)
