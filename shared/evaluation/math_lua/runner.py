"""Write run artifacts, grade saved answers and combine compatible splits."""

import json
import time
from pathlib import Path

from ..manifest import digest, fingerprint, records
from .grading import grade
from .lua import Sandbox
from .report import compatible, load_result, summarize
from .suite import CORE, LUA, VERSION, line, load_keys, load_prompts, write_rows


def output_dir(parent, meta):
    folder = parent / "eval" / str(meta["step"]) / VERSION / meta["split"] / str(time.time_ns())
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    return folder


def save_generations(folder, meta, gens):
    write_rows(folder / "generations.jsonl", gens)
    meta["generations_hash"] = digest(folder / "generations.jsonl")
    (folder / "run.json").write_text(line(meta))


def describe(prompts):
    return {
        "n_items": len(prompts),
        "ids_hash": fingerprint([p["id"] for p in prompts]),
        "prompt_hash": fingerprint(prompts),
    }


def finish(out, meta, graders, rows, grading_s, *, args_output=None):
    write_rows(out / "items.jsonl", rows)
    here = Path(__file__).parent
    summary = dict(
        **meta,
        grading_hash=fingerprint(
            {
                name: digest(here / name)
                for name in ("runner.py", "report.py", "grading.py", "lua.py", "worker.lua")
            }
        ),
        run_hash=digest(out / "run.json"),
        graders=graders,
        items_hash=digest(out / "items.jsonl"),
        grading_s=grading_s,
        elapsed_s=meta["inference_elapsed_s"] + grading_s,
        **summarize(rows),
    )
    summary_text = line(summary)
    (out / "summary.json").write_text(summary_text)
    if args_output is not None:
        args_output.mkdir(parents=True, exist_ok=True)
        (args_output / "latest_summary.json").write_text(summary_text)
    for task, part in summary["tasks"].items():
        print(f"{task}: {part.get('hits', 'unavailable')}/{part['n']}")
    print("Domain scores", summary["domains"])
    print(out)
    return out


def grade_run(args, meta, out, prompts, keys, gens):
    started = time.perf_counter()
    unit = args.bundle / "luaunit.lua"
    tasks = {p["task"] for p in prompts}
    backend = args.lua
    if args.image and backend != "docker":
        raise ValueError("--image requires --lua docker")
    main = (
        Sandbox(unit, backend=backend, image=args.image, wasm=args.wasm)
        if tasks.intersection(LUA)
        else None
    )
    diag = None
    if "lua_expression" in tasks:
        diag = main if main and backend == "wasm" else Sandbox(unit, backend="wasm", wasm=args.wasm)
    graders = {name: engine.info for name, engine in (("public", main), ("expression", diag)) if engine}
    rows = []
    for p, g in zip(prompts, gens, strict=True):
        if p["id"] != g["id"]:
            raise ValueError("Generation IDs or order changed")
        t = time.perf_counter()
        engine = diag if p["task"] == "lua_expression" else main
        outcome = grade(
            p,
            keys[p["id"]],
            g,
            sandbox=engine,
            three_shot=meta["split"] == "bbh3",
            strip_thinking=bool(meta.get("strip_think", False)),
        )
        fields = {
            k: g[k]
            for k in (
                "prompt_tokens",
                "new_tokens",
                "stop",
                "prefill_s",
                "decode_s",
                "target_nll",
                "target_tokens",
            )
            if k in g
        }
        rows.append(
            dict(
                id=p["id"],
                group=p["group"],
                task=p["task"],
                **fields,
                **outcome,
                grade_s=time.perf_counter() - t,
                diagnostic_s=g.get("diagnostic_s", 0.0),
            )
        )
    return finish(out, meta, graders, rows, time.perf_counter() - started, args_output=getattr(args, "output", None))


def regrade(args):
    meta = json.loads((args.run / "run.json").read_text())
    manifest, prompts = load_prompts(args.bundle, meta["split"], seed=meta.get("choice_seed", 1729))
    if (
        meta["manifest_hash"] != digest(args.bundle / "manifest.json")
        or meta["generations_hash"] != digest(args.run / "generations.jsonl")
        or any(meta[k] != v for k, v in describe(prompts).items())
    ):
        raise ValueError("Mismatched manifest or predictions")
    gens = list(records(args.run / "generations.jsonl"))
    out = output_dir(args.output or args.run.resolve().parents[3], meta)
    meta["regraded_from"] = str(args.run)
    save_generations(out, meta, gens)
    return grade_run(args, meta, out, prompts, load_keys(args.bundle, manifest, prompts), gens)


def merge(args):
    """Combine one locked pilot and confirmation without double-counting diagnostics."""
    a, left, ga = load_result(args.pilot)
    b, right, gb = load_result(args.confirm)
    if a["split"] != "pilot" or b["split"] != "confirm" or a["chat"] or b["chat"]:
        raise ValueError("Merge requires plain pilot and confirm")
    compatible(a, b, "merge")
    _, prompts = load_prompts(args.bundle, "full")
    if digest(args.bundle / "manifest.json") != a["manifest_hash"]:
        raise ValueError("Mismatched merge bundle")
    paired = [(r, g) for r, g in zip(left + right, ga + gb, strict=True) if r["task"] in CORE]
    rows, gens = map(list, zip(*paired, strict=True))
    if [r["id"] for r in rows] != [p["id"] for p in prompts]:
        raise ValueError("Incomplete full split")
    meta = json.loads((args.pilot / "run.json").read_text())
    meta.update(
        split="full",
        generation_id=fingerprint([a["generation_id"], b["generation_id"]]),
        combined_from=[str(args.pilot), str(args.confirm)],
        **describe(prompts),
    )
    meta["peak_vram_bytes"] = max(a["peak_vram_bytes"] or 0, b["peak_vram_bytes"] or 0) or None
    meta["generation_s"] = sum(r["prefill_s"] + r["decode_s"] for r in rows)
    meta["inference_elapsed_s"] = meta["generation_s"] + sum(r["diagnostic_s"] for r in rows)
    out = output_dir(args.output or args.pilot.resolve().parents[3], meta)
    save_generations(out, meta, gens)
    return finish(out, meta, b["graders"], rows, sum(r["grade_s"] for r in rows))
