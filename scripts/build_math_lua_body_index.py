#!/usr/bin/env python3
"""Build the pinned 558-task reference-body contamination index for math_lua_v1.

Reads canonical solutions from the local MultiPL-E checkout (397 MBPP-Lua + 161 HumanEval-Lua)
and persists ONLY normalized & identifier-renamed cryptographic hashes + function names into
`data/eval/math_lua_v1/reference_bodies_558.json` (never writing raw reference bodies).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from scripts.loop_fuel.structure import lua_key


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _norm(text: str) -> str:
    return " ".join(text.casefold().split())


def _extract_func_name(lua_prompt: str) -> str:
    m = re.search(r"local\s+function\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", lua_prompt)
    if not m:
        m = re.search(r"function\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", lua_prompt)
    return m.group(1) if m else ""


def _extract_humaneval_body(py_text: str) -> str:
    marker = "### Canonical solution below ###"
    end_marker = "### Unit tests below ###"
    i = py_text.find(marker)
    j = py_text.find(end_marker)
    if i < 0 or j < 0 or j <= i:
        raise ValueError("Missing canonical solution markers in HumanEval source")
    return py_text[i + len(marker) : j].strip()


def _extract_mbpp_body(code: str) -> str:
    lines = code.splitlines()
    for idx, line in enumerate(lines):
        if line.lstrip().startswith("def "):
            body = "\n".join(lines[idx + 1 :]).strip()
            if body:
                return body
    return code.strip()


def build_index(multipl_e: Path, math_lua_dir: Path, out_path: Path) -> dict:
    sanitized = json.loads((multipl_e / "datasets/sanitized-mbpp.json").read_text(encoding="utf-8"))
    mbpp_by_num = {int(row["task_id"]): row["code"] for row in sanitized}

    he_dir = multipl_e / "datasets/originals-with-cleaned-doctests"
    he_by_id = {p.stem: p for p in he_dir.glob("*.py")}

    prompts = [json.loads(line) for line in (math_lua_dir / "prompts.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    lua_prompts = [r for r in prompts if r["task"] in ("mbpp-lua", "humaneval-lua")]
    if len(lua_prompts) != 558:
        raise ValueError(f"Expected 558 Lua tasks, got {len(lua_prompts)}")

    entries = {}
    for r in lua_prompts:
        tid = r["id"]
        task = r["task"]
        if task == "mbpp-lua":
            num = int(tid.split("_")[1])
            raw_code = mbpp_by_num.get(num)
            if not raw_code:
                raise KeyError(f"Missing sanitized MBPP body for {tid} (num={num})")
            body = _extract_mbpp_body(raw_code)
        else:
            src = he_by_id.get(tid)
            if src is None:
                raise KeyError(f"Missing HumanEval source for {tid}")
            body = _extract_humaneval_body(src.read_text(encoding="utf-8"))
        if not body:
            raise ValueError(f"Empty canonical body for {tid}")
        entries[tid] = {
            "task": task,
            "func_name": _extract_func_name(r["prompt"]),
            "body_norm_sha256": _sha(_norm(body)),
            "body_struct_sha256": _sha(json.dumps(lua_key(body), separators=(",", ":"))),
        }

    if len(entries) != 558:
        raise ValueError(f"Incomplete index: {len(entries)} != 558")

    payload = {
        "version": "reference_bodies_558_v1",
        "count": len(entries),
        "mbpp_count": sum(1 for v in entries.values() if v["task"] == "mbpp-lua"),
        "humaneval_count": sum(1 for v in entries.values() if v["task"] == "humaneval-lua"),
        "math_lua_manifest_sha256": hashlib.sha256((math_lua_dir / "manifest.json").read_bytes()).hexdigest(),
        "entries": entries,
    }
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--multipl-e", type=Path, default=ROOT.parent / "llms/mathandlua/MultiPL-E")
    ap.add_argument("--math-lua", type=Path, default=ROOT / "data/eval/math_lua_v1")
    ap.add_argument("--out", type=Path, default=ROOT / "data/eval/math_lua_v1/reference_bodies_558.json")
    args = ap.parse_args()
    payload = build_index(args.multipl_e, args.math_lua, args.out)
    sha = hashlib.sha256(args.out.read_bytes()).hexdigest()
    print(json.dumps({"out": str(args.out), "count": payload["count"], "mbpp": payload["mbpp_count"], "humaneval": payload["humaneval_count"], "sha256": sha}, indent=2))


if __name__ == "__main__":
    main()
