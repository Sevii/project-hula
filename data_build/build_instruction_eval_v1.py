"""Build, self-verify, overlap-audit, and freeze the v1 instruction evaluation panels.

Produces:
  data/eval/instructions_v1/dev/{prompts.jsonl,keys.jsonl,manifest.json}   (70 Lua + 50 Assistant = 120)
  data/eval/instructions_v1/test/{prompts.jsonl,keys.jsonl,manifest.json}  (140 Lua + 100 Assistant = 240)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_build.instructions_v1.assistant_items import build_assistant_eval_items
from data_build.instructions_v1.lua_items import build_lua_eval_items
from scripts import audit_sft_diversity as diversity
from shared.evaluation.instructions import (
    DEFAULT_LUA_WASM,
    DEFAULT_LUA_WORKER,
    GENERATION_CAPS,
    GRADING_VERSION,
    _run_lua_code_with_tests,
    generation_cap_for_intent,
    grade_item,
    run_lua_wasm,
    sha256_file,
)
from shared.posttrain.format import encode_prompt_prefix, render_conversation

PANEL_VERSION = "instructions-eval-v1"
DEFAULT_OUT = ROOT / "data" / "eval" / "instructions_v1"
DEFAULT_TOKENIZER = ROOT / "data" / "lua_sft" / "tokenizer.json"
DEFAULT_V9_ROOT = ROOT / "data" / "sft_reviewed_v9"


def _verify_all_items(
    items: list[dict[str, Any]],
    tokenizer: Tokenizer,
    wasm_path: Path,
) -> list[dict[str, Any]]:
    """Verify tokenization, generation-cap fit, and reference self-grading on every item."""
    failures: list[str] = []
    verified: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_families: set[str] = set()

    for item in items:
        pid = item["id"]
        fid = item["family_id"]
        if pid in seen_ids:
            failures.append(f"Duplicate id: {pid}")
        seen_ids.add(pid)
        if fid in seen_families:
            failures.append(f"Duplicate family_id: {fid}")
        seen_families.add(fid)

        # 1. Verify exact renderer & tokenizer round-trip + cap fit
        full_messages = [*item["messages"], {"role": "assistant", "content": item["reference_answer"]}]
        try:
            _, prompt_ids = encode_prompt_prefix(pid, item["messages"], tokenizer)
            rendered = render_conversation(
                pid,
                full_messages,
                tokenizer,
                dataset=item["dataset"],
                primary_intent=item["primary_intent"],
                family_id=fid,
                max_tokens=1024,
            )
        except (ValueError, TypeError) as exc:
            failures.append(f"{pid}: render failed: {exc}")
            continue

        cap = generation_cap_for_intent(item["primary_intent"])
        if rendered.supervised_tokens > cap:
            failures.append(f"{pid}: reference target+EOS ({rendered.supervised_tokens}) exceeds cap {cap}")
        if len(prompt_ids) + cap > 2048:
            failures.append(f"{pid}: prompt ({len(prompt_ids)}) + cap ({cap}) exceeds 2048")

        # 2. Verify reference answer passes its own grader
        prompt_obj = {
            "id": pid,
            "dataset": item["dataset"],
            "split": item["split"],
            "primary_intent": item["primary_intent"],
            "messages": item["messages"],
            "max_new_tokens": cap,
        }
        key_obj = {k: v for k, v in item.items() if k != "messages"}
        fake_gen = {
            "id": pid,
            "raw_text": item["reference_answer"],
            "eos": True,
            "stop": "eos",
            "new_tokens": rendered.supervised_tokens,
        }
        grade = grade_item(prompt_obj, key_obj, fake_gen, wasm_path=wasm_path, worker_path=DEFAULT_LUA_WORKER)
        expected_status = (
            "rubric_pending"
            if (item["dataset"] == "lua" and item["primary_intent"] in ("explain", "clarify"))
            or item.get("grading_mode") == "blinded_rubric"
            else "machine_graded"
        )
        if grade["grading_status"] != expected_status:
            failures.append(f"{pid}: expected status {expected_status}, got {grade}")
        if expected_status == "machine_graded" and grade["passed"] is not True:
            failures.append(f"{pid}: reference failed grader: {grade}")

        # 3. Extra Lua negative checks (buggy/original must fail tests; predict must match live Lua stdout)
        if item["dataset"] == "lua":
            intent = item["primary_intent"]
            if intent == "predict":
                st, out = run_lua_wasm(item["program"], wasm_path)
                if st != "ok" or out != item["expected_stdout"]:
                    failures.append(f"{pid}: predict program output {st}/{out!r} != {item['expected_stdout']!r}")
            elif intent == "fix":
                st, _ = _run_lua_code_with_tests(
                    item["buggy_code"], item["entry_name"], item["tests"], wasm_path, DEFAULT_LUA_WORKER, 2.0
                )
                if st == "ok":
                    failures.append(f"{pid}: buggy_code unexpectedly passed tests")
            elif intent == "edit":
                st, _ = _run_lua_code_with_tests(
                    item["original_code"], item["entry_name"], item["tests"], wasm_path, DEFAULT_LUA_WORKER, 2.0
                )
                if st == "ok":
                    failures.append(f"{pid}: original_code unexpectedly passed edited tests")

        verified.append(
            {
                "prompt": prompt_obj,
                "key": key_obj,
                "audit_row": {
                    "id": pid,
                    "dataset": item["dataset"],
                    "split": item["split"],
                    "family_id": fid,
                    "primary_intent": item["primary_intent"],
                    "output_format": item.get("output_format"),
                    "messages": full_messages,
                },
            }
        )

    if failures:
        raise RuntimeError(f"Panel verification failed ({len(failures)} issues):\n" + "\n".join(failures[:30]))
    return verified


def _run_overlap_audit(
    eval_audit_rows: list[dict[str, Any]],
    v9_root: Path,
) -> dict[str, Any]:
    """Run scripts/audit_sft_diversity.py across train (2,000) + dev (120) + test (240)."""
    train_rows = diversity.load(v9_root)
    for r in train_rows:
        r["split"] = "train"
    train_families = {(r["dataset"], r["family_id"]) for r in train_rows}

    for r in eval_audit_rows:
        if (r["dataset"], r["family_id"]) in train_families:
            raise RuntimeError(f"Family collision with train: {(r['dataset'], r['family_id'])}")

    combined = train_rows + eval_audit_rows
    items = list(map(diversity.features, combined))
    matrices = diversity.similarities(items)
    pairs = diversity.find_pairs(combined, items, matrices)

    split_by_id = {r["id"]: r["split"] for r in combined}
    hard_reasons = {
        "identical_context",
        "renamed_solution",
        "changed_literals",
        "similar_solution",
        "similar_input_code",
        "similar_prompt",
        "similar_answer",
    }

    def is_hard(pair: dict[str, Any]) -> bool:
        return bool(set(pair["reasons"].split()) & hard_reasons)

    cross_split = [p for p in pairs if split_by_id[p["left"]] != split_by_id[p["right"]]]
    cross_split_hard = [p for p in cross_split if is_hard(p)]
    eval_internal = [
        p
        for p in pairs
        if split_by_id[p["left"]] != "train" and split_by_id[p["right"]] != "train"
    ]
    eval_internal_hard = [p for p in eval_internal if is_hard(p)]
    return {
        "train_rows": len(train_rows),
        "eval_rows": len(eval_audit_rows),
        "total_compared": len(combined),
        "cross_split_hard_pairs": len(cross_split_hard),
        "cross_split_weak_theme_pairs": len(cross_split) - len(cross_split_hard),
        "eval_internal_hard_pairs": len(eval_internal_hard),
        "cross_split_hard_examples": cross_split_hard[:20],
        "eval_internal_hard_examples": eval_internal_hard[:20],
    }


def _write_split(
    out_dir: Path,
    split: str,
    entries: list[dict[str, Any]],
    *,
    tokenizer_sha: str,
    wasm_sha: str,
    overlap_summary: dict[str, Any],
) -> dict[str, Any]:
    split_dir = out_dir / split
    split_dir.mkdir(parents=True, exist_ok=True)
    prompts_path = split_dir / "prompts.jsonl"
    keys_path = split_dir / "keys.jsonl"

    prompts_text = "".join(json.dumps(e["prompt"], ensure_ascii=False) + "\n" for e in entries)
    keys_text = "".join(json.dumps(e["key"], ensure_ascii=False) + "\n" for e in entries)
    prompts_path.write_text(prompts_text, encoding="utf-8")
    keys_path.write_text(keys_text, encoding="utf-8")

    by_ds: dict[str, dict[str, int]] = {}
    for ds in ("lua", "assistant"):
        sub = [e["prompt"] for e in entries if e["prompt"]["dataset"] == ds]
        by_ds[ds] = dict(sorted(Counter(p["primary_intent"] for p in sub).items()))

    manifest = {
        "version": PANEL_VERSION,
        "grading_version": GRADING_VERSION,
        "split": split,
        "count": len(entries),
        "counts_by_dataset": {ds: sum(c.values()) for ds, c in by_ds.items()},
        "counts_by_intent": by_ds,
        "generation_caps": {**GENERATION_CAPS, "default": 640},
        "tokenizer_sha256": tokenizer_sha,
        "lua_wasm_sha256": wasm_sha,
        "family_ids": [e["key"]["family_id"] for e in entries],
        "sha256": {
            "prompts.jsonl": hashlib.sha256(prompts_text.encode("utf-8")).hexdigest(),
            "keys.jsonl": hashlib.sha256(keys_text.encode("utf-8")).hexdigest(),
        },
        "overlap_audit": {
            "train_rows": overlap_summary["train_rows"],
            "eval_rows": overlap_summary["eval_rows"],
            "cross_split_hard_pairs": overlap_summary["cross_split_hard_pairs"],
            "cross_split_weak_theme_pairs": overlap_summary["cross_split_weak_theme_pairs"],
            "eval_internal_hard_pairs": overlap_summary["eval_internal_hard_pairs"],
        },
        "pretraining_exposure": "unknown (authored independently of repository; general web pretraining exposure unverified)",
    }
    manifest_path = split_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--wasm", type=Path, default=DEFAULT_LUA_WASM)
    parser.add_argument("--v9-root", type=Path, default=DEFAULT_V9_ROOT)
    parser.add_argument("--allow-overlap", action="store_true", help="Report overlaps without failing")
    args = parser.parse_args()

    tok = Tokenizer.from_file(str(args.tokenizer))
    items = build_lua_eval_items() + build_assistant_eval_items()
    verified = _verify_all_items(items, tok, args.wasm)

    overlap = _run_overlap_audit([e["audit_row"] for e in verified], args.v9_root)
    print(json.dumps({"overlap_audit": overlap}, indent=2))
    if not args.allow_overlap and (
        overlap["cross_split_hard_pairs"] > 0 or overlap["eval_internal_hard_pairs"] > 0
    ):
        raise SystemExit(
            f"Unresolved hard overlap pairs: cross_split_hard={overlap['cross_split_hard_pairs']}, eval_internal_hard={overlap['eval_internal_hard_pairs']}"
        )

    tok_sha = sha256_file(args.tokenizer)
    wasm_sha = sha256_file(args.wasm)
    dev_entries = [e for e in verified if e["prompt"]["split"] == "dev"]
    test_entries = [e for e in verified if e["prompt"]["split"] == "test"]
    assert len(dev_entries) == 120
    assert len(test_entries) == 240

    dev_m = _write_split(args.out, "dev", dev_entries, tokenizer_sha=tok_sha, wasm_sha=wasm_sha, overlap_summary=overlap)
    test_m = _write_split(args.out, "test", test_entries, tokenizer_sha=tok_sha, wasm_sha=wasm_sha, overlap_summary=overlap)
    print(
        json.dumps(
            {
                "dev": {"count": dev_m["count"], "sha256": dev_m["sha256"]},
                "test": {"count": test_m["count"], "sha256": test_m["sha256"]},
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
