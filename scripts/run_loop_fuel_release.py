#!/usr/bin/env python3
"""Run Experiment 6A: Path-A 10-family Stage 2 iCoT on `release_v1` (1.2M rows), then run full §7 scoring.

Path A contract:
  - `word_math_steps` stays in compact-trace mode (`d=0`, ~10-15 tokens) throughout training & eval.
  - All 9 symbolic / state-machine / code-planning families compress cleanly to strict zero-CoT (`d=L`).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models import load_model_from_ckpt
from models.mantis_turbo.eval import eval_lua_exec as eval_lua_exec_mantis
from models.trapdoor24.eval import eval_lua_exec
from models.trapdoor24.icot import (
    LOOP_FUEL_TRACE_MAX_TOKS,
    ReplayMixer,
    Trapdoor24ICoTConfig,
    _gen_asym,
    _is_mantis,
    eval_loop_fuel_families,
    eval_prontoqa_icot,
    run_icot,
)
from scripts.audit_loop_fuel import audit
from scripts.loop_fuel import lua as lua_mod
from scripts.loop_fuel.overlap import tokenizer
from scripts.loop_fuel.schema import (
    CODE_PLAN,
    LUA_EVAL,
    MATH,
    PROFILE_PATHS,
    PRONTO,
    RELEASE,
    ROOT,
    TOKENIZER,
    check,
    digest,
)
from scripts.prepare_icot_data import export_prontoqa_split

DEFAULT_RUN = "trapdoor24_1B_loop_fuel_release_v1_pathA"
PATH_A_OVERRIDES = {
    MATH: {
        "phase2a_frac": 1.0,
    }
}


def verify_cleared_manifest(corpus: Path) -> dict:
    """Fast cryptographic verification against a previously audited corpus manifest."""
    manifest = json.loads((corpus / "manifest.json").read_text(encoding="utf-8"))
    report = json.loads((corpus / "audit.json").read_text(encoding="utf-8"))
    check(report.get("scope") == RELEASE, f"unexpected scope: {report.get('scope')}")
    check(report.get("training_cleared") is True, "corpus audit not training_cleared")
    check(report.get("overlaps") == 0, f"nonzero overlaps: {report.get('overlaps')}")
    check(report.get("files") == manifest.get("files"), "manifest/audit file mismatch")
    for fname, meta in manifest["files"].items():
        path = corpus / fname
        check(path.is_file(), f"missing {path}")
        check(digest(path) == meta["sha256"], f"sha256 mismatch for {path}")
    return report


@torch.no_grad()
def eval_lua_plan_wasm(
    model,
    tok,
    records: list[dict],
    *,
    r_burrow: int,
    device: torch.device,
) -> dict[str, float]:
    """Generate zero-CoT Lua bodies for `lua_plan_to_code` val items and score pass@1 in pinned `lua.wasm`."""
    eos_id = tok.token_to_id("<|eos|>")
    max_toks = LOOP_FUEL_TRACE_MAX_TOKS[CODE_PLAN]
    exact_ok = 0
    wasm_ok = 0
    zero_cot_clean = 0
    harnesses: list[tuple[int, str]] = []
    for idx, rec in enumerate(records):
        ids = tok.encode(rec["prompt"], add_special_tokens=False).ids
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        gen = _gen_asym(model, inp, max_toks, r_burrow, eos_id)
        raw = tok.decode(gen[0].tolist(), skip_special_tokens=True)
        body = raw.strip()
        if "->" in body or "|" in body:
            continue
        zero_cot_clean += 1
        if body == rec["answer"].strip():
            exact_ok += 1
        tests = rec.get("tests") or []
        if tests:
            harness = f"{rec['prompt']}{body}\n" + "\n".join(tests) + "\nreturn 1"
            harnesses.append((idx, harness))

    if harnesses:
        # Run each candidate in lua.wasm without aborting the batch on individual syntax/assert failures.
        import subprocess

        jobs = [{"code": h, "expected": "1"} for _, h in harnesses]
        proc = subprocess.run(
            [
                "node",
                "--input-type=module",
                "-e",
                lua_mod.BATCH_NODE_SCRIPT,
                "--",
                str(lua_mod.WASM_PATH),
            ],
            input=json.dumps(jobs),
            text=True,
            capture_output=True,
            check=False,
            timeout=60,
        )
        if proc.returncode == 0:
            res = json.loads(proc.stdout)
            wasm_ok = int(res.get("passed", 0))

    n = max(1, len(records))
    return {
        "n_items": float(len(records)),
        "zero_cot_format_rate": zero_cot_clean / n,
        "exact_match": exact_ok / n,
        "wasm_pass_at_1": wasm_ok / n,
    }


def score(checkpoint: Path, corpus: Path) -> dict:
    device = torch.device("cuda")
    model, _ = load_model_from_ckpt(checkpoint, device, kernel_backend="custom")
    tok = tokenizer()

    val: dict[str, list[dict]] = {}
    with (corpus / "val.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            grp = json.loads(line)
            val.setdefault(grp["family"], []).append(grp)

    is_mantis = _is_mantis(model)
    use_nine_cycle = is_mantis and int(getattr(model.cfg, "default_eval_cycles", 9)) == 9
    eval_depth = 9 if use_nine_cycle else 12
    pronto_depths = (9, 12, 15) if use_nine_cycle else (12, 16, 20)
    lua_depths = (9, 12) if use_nine_cycle else (12, 16)
    depth_prefix = "c" if is_mantis else "rb"

    # 1. All 10 families zero-CoT + Path-A compact-trace word_math_steps
    families_0cot = eval_loop_fuel_families(
        model, tok, val, r_burrow=eval_depth, max_per_family=200, device=device, allow_trace=False
    )
    math_trace = eval_loop_fuel_families(
        model,
        tok,
        {MATH: val[MATH]},
        r_burrow=eval_depth,
        max_per_family=200,
        device=device,
        allow_trace=True,
    )[MATH]
    lua_plan_wasm = eval_lua_plan_wasm(
        model, tok, val[CODE_PLAN][:200], r_burrow=eval_depth, device=device
    )

    # 2. PrOntoQA sealed splits (`dev`, `test_in_range`, `test_depth`)
    pronto: dict[str, dict] = {}
    with TemporaryDirectory() as temp:
        for split in ("dev", "test_in_range", "test_depth"):
            path = Path(temp) / f"{split}.jsonl"
            export_prontoqa_split(
                path,
                prompts_jsonl=PRONTO / split / "prompts.jsonl",
                keys_jsonl=PRONTO / split / "keys.jsonl",
                max_pairs=200,
            )
            pairs = [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]
            pronto[split] = {}
            for rb in pronto_depths:
                pronto[split][f"{depth_prefix}{rb}"] = eval_prontoqa_icot(
                    model,
                    tok,
                    pairs,
                    r_burrow=rb,
                    max_pairs=200,
                    device=device,
                    allow_trace=False,
                )

    # 3. Lua execution val_id (240) and test_ood D4 (240)
    lua_scores: dict[str, dict] = {}
    for split_name in ("val_id", "test_ood"):
        lua_scores[split_name] = {}
        for rb in lua_depths:
            if is_mantis:
                lua_scores[split_name][f"{depth_prefix}{rb}"] = eval_lua_exec_mantis(
                    model,
                    tok,
                    LUA_EVAL / f"{split_name}.jsonl",
                    device=device,
                    cycles=rb,
                    max_items=240,
                )
            else:
                lua_scores[split_name][f"{depth_prefix}{rb}"] = eval_lua_exec(
                    model,
                    tok,
                    LUA_EVAL / f"{split_name}.jsonl",
                    device=device,
                    r_burrow=rb,
                    max_items=240,
                )

    report = {
        "checkpoint": checkpoint.name,
        "checkpoint_sha256": digest(checkpoint),
        "corpus": str(corpus),
        "train_sha256": digest(corpus / "train.jsonl"),
        "val_sha256": digest(corpus / "val.jsonl"),
        "path": "path_a_math_compact_trace",
        "word_math_steps_compact_trace_rb12": math_trace,
        "lua_plan_to_code_wasm_rb12": lua_plan_wasm,
        "families_zerocot_rb12": families_0cot,
        "prontoqa_zerocot": pronto,
        "lua_exec": lua_scores,
    }
    out_path = checkpoint.parent / "release_v1_eval.json"
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return report


def main() -> None:
    projects = Path.home() / "Projects"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PROFILE_PATHS[RELEASE])
    parser.add_argument(
        "--init-from",
        type=Path,
        default=ROOT / "runs/trapdoor24/trapdoor24_1B/ckpt_final.pt",
    )
    parser.add_argument(
        "--icot-data-dir", type=Path, default=projects / "trainingdata/trapdoor24_icot"
    )
    parser.add_argument(
        "--replay-shards-dir", type=Path, default=projects / "hula_shards/shards_8k"
    )
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs/trapdoor24")
    parser.add_argument("--run-name", type=str, default=DEFAULT_RUN)
    parser.add_argument("--total-steps", type=int, default=10_000)
    parser.add_argument("--eval-every", type=int, default=2_000)
    parser.add_argument("--lf-batch-size", type=int, default=20)
    parser.add_argument("--lf-microbatch-tokens", type=int, help="Limit padded positions per Loop Fuel backward pass")
    parser.add_argument("--pack-lf-batches", action="store_true", help="Pack Loop Fuel rows with intra-doc EOS masks to cut padding waste")
    parser.add_argument("--compile-cycle", action="store_true", help="Compile inner Gear B cycle body (no cycle-count recompilation)")
    parser.add_argument("--no-compile", action="store_true", help="Use eager training with custom CUDA kernels")
    parser.add_argument("--save-mid-phase2b-ckpt", action="store_true")
    parser.add_argument("--muon-lr", type=float, default=6e-4)
    parser.add_argument("--adam-lr", type=float, default=1e-4)
    parser.add_argument(
        "--verify-sha-only",
        action="store_true",
        help="Verify cleared audit.json + disk SHA-256 digests instead of re-running full disk replay.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--score-only", action="store_true")
    mode.add_argument("--train-only", action="store_true", help="Keep training validation but skip standalone scoring.")
    parser.add_argument("--checkpoint", type=Path, default=None)
    args = parser.parse_args()

    run_dir = args.runs_dir / args.run_name
    checkpoint = args.checkpoint or (run_dir / "ckpt_final_ema.pt")
    if args.score_only:
        check(checkpoint.is_file(), f"missing {checkpoint}")
    else:
        check(not run_dir.exists(), f"refusing to overwrite {run_dir}")
    check(torch.cuda.is_available(), "release Stage 2 requires CUDA")

    if args.verify_sha_only:
        print("Verifying cleared release_v1 manifest & SHA-256 digests...", flush=True)
        report = verify_cleared_manifest(args.root)
    else:
        print("Running full disk replay audit on release_v1...", flush=True)
        report = audit(args.root)
        check(
            report["scope"] == RELEASE
            and report["training_cleared"]
            and report["overlaps"] == 0,
            "release_v1 not cleared",
        )
    print("release_v1 audit cleared:", report["files"], flush=True)

    if not args.score_only:
        for family, info in report["validation"].items():
            check(
                info["max_target_with_eos"] <= LOOP_FUEL_TRACE_MAX_TOKS[family],
                f"short trace budget for {family}: {info['max_target_with_eos']} > {LOOP_FUEL_TRACE_MAX_TOKS[family]}",
            )
        cfg = Trapdoor24ICoTConfig(
            init_from=str(args.init_from),
            tokenizer_path=str(TOKENIZER),
            icot_data_dir=str(args.icot_data_dir),
            loop_fuel_jsonl=str(args.root / "train.jsonl"),
            loop_fuel_val_jsonl=str(args.root / "val.jsonl"),
            lua_exec_val_jsonl=str(LUA_EVAL / "val_id.jsonl"),
            replay_shards_dir=str(args.replay_shards_dir),
            run_name=args.run_name,
            runs_dir=str(args.runs_dir),
            total_steps=args.total_steps,
            warmup_steps=200,
            eval_every=args.eval_every,
            kernels="custom",
            compile_model=not args.no_compile,
            compile_cycle_body=args.compile_cycle,
            pack_lf_batches=args.pack_lf_batches,
            save_mid_phase2b_ckpt=args.save_mid_phase2b_ckpt,
            lf_batch_size=args.lf_batch_size,
            lf_microbatch_tokens=args.lf_microbatch_tokens,
            lf_mbs_per_step=3,
            lf_max_len=1024,
            balance_mode="row",
            kl_coeff=0.0,
            phase2c_anchor_prob=0.10,
            muon_lr=args.muon_lr,
            adam_lr=args.adam_lr,
            family_drop_overrides=PATH_A_OVERRIDES,
            r_burrow_max_20=True,
        )
        check(
            (args.icot_data_dir / "prontoqa_dev_pairs.jsonl").is_file(),
            "missing PrOntoQA dev pairs",
        )
        mixer = ReplayMixer(
            args.replay_shards_dir,
            cfg.replay_seq_len,
            cfg.replay_batch_size,
            cfg.seed + 13,
        )
        domains = {name for name, *_ in mixer.streams}
        check(
            domains == {"lua_exec_pairs", "lua_exec", "synth", "prose", "code"},
            f"incomplete replay: {domains}",
        )
        del mixer
        run_icot(cfg)

    if not args.train_only:
        score(checkpoint, args.root)


if __name__ == "__main__":
    main()
