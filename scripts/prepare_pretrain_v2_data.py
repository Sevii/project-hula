"""Phase 2 pretrain_v2 data preparation: Lua 5.4 dialect audit, Loop Fuel disjointness, and v2 mixes."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

# Proposed pretrain_v2 pilot mixes (first 80% stable, final 20% cooldown).
# Keep mantis50_v1 frozen; test these in matched 100M pilots first.
PRETRAIN_V2_MIXES: dict[str, dict[str, tuple[float, float]]] = {
    # Addendum Gate 2 baseline: replace 2pp of synth with 1pp schemas/tables/logs + 1pp state transitions.
    "pretrain_v2_pilot": {
        "prose_dclm": (20.0, 12.0),
        "prose": (12.0, 8.0),
        "finemath": (18.0, 20.0),
        "science": (6.0, 4.0),
        "code": (14.0, 9.0),
        "lua_starcoder": (9.0, 7.5),
        "lua_oss": (0.5, 0.5),
        "prontoqa": (4.5, 5.0),
        "synth": (5.5, 5.0),
        "schema_tables_logs": (1.0, 1.0),
        "state_transitions": (1.0, 1.0),
        "lua_exec": (3.5, 4.5),
        "lua_exec_pairs": (2.5, 3.5),
        "loop_fuel": (2.5, 12.0),
        "openfrontier": (0.0, 7.0),
    },
    # Expanded shift (4pp from synth) + raised clean Lua 5.4 pool once lua_oss is expanded.
    "pretrain_v2_expanded": {
        "prose_dclm": (19.5, 12.0),
        "prose": (12.0, 8.0),
        "finemath": (18.0, 20.0),
        "science": (6.0, 4.0),
        "code": (13.0, 8.5),
        "lua_starcoder": (8.0, 6.5),
        "lua_oss": (2.5, 2.0),
        "prontoqa": (4.5, 5.0),
        "synth": (3.5, 3.0),
        "schema_tables_logs": (1.5, 1.5),
        "state_transitions": (1.5, 1.5),
        "lua_exec": (3.5, 4.5),
        "lua_exec_pairs": (2.5, 3.5),
        "loop_fuel": (2.5, 12.0),
        "openfrontier": (1.5, 8.0),
    },
    # Ablation: introduce 1.5pp of OpenFrontier during stable phase instead of cooldown-only 0 -> 7%.
    "pretrain_v2_openfrontier_stable": {
        "prose_dclm": (19.0, 12.0),
        "prose": (12.0, 8.0),
        "finemath": (18.0, 20.0),
        "science": (6.0, 4.0),
        "code": (13.5, 9.0),
        "lua_starcoder": (9.0, 7.5),
        "lua_oss": (0.5, 0.5),
        "prontoqa": (4.5, 5.0),
        "synth": (5.5, 5.0),
        "schema_tables_logs": (1.0, 1.0),
        "state_transitions": (1.0, 1.0),
        "lua_exec": (3.5, 4.5),
        "lua_exec_pairs": (2.5, 3.5),
        "loop_fuel": (2.5, 12.0),
        "openfrontier": (1.5, 7.0),
    },
}


def validate_pretrain_mix(mix: dict[str, tuple[float, float]]) -> None:
    for phase_idx, label in ((0, "stable"), (1, "cooldown")):
        vals = [pair[phase_idx] for pair in mix.values()]
        if any(v < 0 for v in vals):
            raise ValueError(f"Negative weight in {label} phase")
        total = math.fsum(vals)
        if abs(total - 100.0) > 1e-9:
            raise ValueError(f"{label} weights sum to {total}, expected 100.0")


# Dialect heuristics to separate clean Lua 5.4 from Roblox/Luau, WoW addons, Neovim configs, and LuaJIT FFI.
_DIALECT_PATTERNS: dict[str, re.Pattern[str]] = {
    "luau_roblox": re.compile(
        r"\b(?:game:GetService|Instance\.new|script\.Parent|ReplicatedStorage|Workspace\b|export\s+type\s+\w+\s*=|\blocal\s+\w+\s*:\s*(?:number|string|boolean|any|table)\b)"
    ),
    "wow_addon": re.compile(
        r"\b(?:CreateFrame|UnitName|GetSpellInfo|C_Timer|Interface\\\\AddOns|SlashCmdList|UIParent)\b"
    ),
    "neovim_config": re.compile(
        r"\b(?:vim\.api|vim\.opt|vim\.keymap|vim\.g\.|vim\.cmd|vim\.fn|require\(['\"]lazy['\"]\)|require\(['\"]packer['\"]\))"
    ),
    "luajit_ffi": re.compile(r"\b(?:ffi\.cdef|ffi\.new|ffi\.cast|ffi\.load|require\(['\"]ffi['\"]\))"),
}
_LUA_FUNC_RE = re.compile(r"\bfunction\b")
_LUA_ASSERT_RE = re.compile(r"\bassert\s*\(")


def classify_lua_source(code: str) -> dict[str, Any]:
    """Classify a Lua source file for dialect contamination and clean Lua 5.4 function/test signal."""
    dialects = [name for name, pat in _DIALECT_PATTERNS.items() if pat.search(code)]
    has_function = bool(_LUA_FUNC_RE.search(code))
    has_assert = bool(_LUA_ASSERT_RE.search(code))
    return {
        "clean_lua54": len(dialects) == 0,
        "dialects": dialects,
        "has_function": has_function,
        "has_assert": has_assert,
        "utf8_bytes": len(code.encode("utf-8")),
    }


def audit_lua_54_jsonl(
    input_jsonl: Path,
    *,
    clean_out_jsonl: Path | None = None,
    text_field: str = "text",
) -> dict[str, Any]:
    """Audit a Lua JSONL corpus for non-5.4 dialects and optionally emit clean Lua 5.4 rows."""
    total = 0
    clean = 0
    with_func = 0
    with_assert = 0
    dialect_counts: Counter[str] = Counter()
    clean_bytes = 0
    total_bytes = 0

    out_fh = None
    if clean_out_jsonl is not None:
        clean_out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        out_fh = clean_out_jsonl.open("w", encoding="utf-8")

    try:
        with input_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                code = str(row.get(text_field, ""))
                info = classify_lua_source(code)
                total += 1
                total_bytes += info["utf8_bytes"]
                for d in info["dialects"]:
                    dialect_counts[d] += 1
                if info["clean_lua54"]:
                    clean += 1
                    clean_bytes += info["utf8_bytes"]
                    if info["has_function"]:
                        with_func += 1
                    if info["has_assert"]:
                        with_assert += 1
                    if out_fh is not None:
                        out_fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    finally:
        if out_fh is not None:
            out_fh.close()

    return {
        "input": str(input_jsonl),
        "total_docs": total,
        "clean_lua54_docs": clean,
        "clean_lua54_frac": clean / max(1, total),
        "clean_with_function": with_func,
        "clean_with_assert": with_assert,
        "total_utf8_bytes": total_bytes,
        "clean_utf8_bytes": clean_bytes,
        "dialect_hits": dict(sorted(dialect_counts.items())),
        "clean_output": None if clean_out_jsonl is None else str(clean_out_jsonl),
    }


def _norm_prompt_digest(text: str) -> str:
    return hashlib.sha256(" ".join(text.split()).encode("utf-8")).hexdigest()


def _extract_prompts(jsonl_path: Path) -> set[str]:
    digests: set[str] = set()
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            item = json.loads(line)
            if "sides" in item and isinstance(item["sides"], list):
                for side in item["sides"]:
                    if "prompt" in side:
                        digests.add(_norm_prompt_digest(str(side["prompt"])))
            elif "a" in item and "b" in item:
                for key in ("a", "b"):
                    if isinstance(item[key], dict) and "prompt" in item[key]:
                        digests.add(_norm_prompt_digest(str(item[key]["prompt"])))
            elif "prompt" in item:
                digests.add(_norm_prompt_digest(str(item["prompt"])))
    return digests


def verify_loop_fuel_disjointness(
    pretrain_jsonl: Path, stage2_jsonl: Path
) -> dict[str, Any]:
    """Verify zero normalized prompt overlap between pretraining Loop Fuel and Stage-2 Path A."""
    pre = _extract_prompts(pretrain_jsonl)
    s2 = _extract_prompts(stage2_jsonl)
    overlap = pre & s2
    return {
        "pretrain_prompts": len(pre),
        "stage2_prompts": len(s2),
        "overlap_count": len(overlap),
        "disjoint": len(overlap) == 0,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_mix = sub.add_parser("check-mixes", help="Validate all pretrain_v2 mix definitions")
    p_mix.add_argument("--json", action="store_true")

    p_lua = sub.add_parser("audit-lua", help="Audit Lua JSONL for non-5.4 dialects")
    p_lua.add_argument("--input", type=Path, required=True)
    p_lua.add_argument("--clean-out", type=Path, default=None)
    p_lua.add_argument("--text-field", default="text")

    p_lf = sub.add_parser(
        "check-loop-fuel-disjoint",
        help="Verify zero overlap between pretraining and Stage-2 Loop Fuel JSONLs",
    )
    p_lf.add_argument("--pretrain", type=Path, required=True)
    p_lf.add_argument("--stage2", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.cmd == "check-mixes":
        for mix in PRETRAIN_V2_MIXES.values():
            validate_pretrain_mix(mix)
        print(json.dumps({"validated": sorted(PRETRAIN_V2_MIXES)}, indent=2))
    elif args.cmd == "audit-lua":
        report = audit_lua_54_jsonl(
            args.input, clean_out_jsonl=args.clean_out, text_field=args.text_field
        )
        print(json.dumps(report, indent=2, sort_keys=True))
    elif args.cmd == "check-loop-fuel-disjoint":
        report = verify_loop_fuel_disjointness(args.pretrain, args.stage2)
        print(json.dumps(report, indent=2, sort_keys=True))
        if not report["disjoint"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
