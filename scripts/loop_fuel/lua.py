"""Adapt hula-synth D1–D3 programs without changing its frozen Rust RNG stream."""

import json
import re
import subprocess
import tempfile
from pathlib import Path

from scripts.prepare_trapdoor_data import _iter_jsonl
from scripts.verify_lua_exec_wasm import BATCH_NODE_SCRIPT, WASM_PATH

from .schema import LUA, check, record, sides, with_split

KINDS = (
    "local_state",
    "lua_truthiness",
    "numeric_for",
    "table_pointer",
    "lua_builtins",
    "local_functions",
)
FRAMES = (
    ("", "\nOutput:"),
    ("-- Predict Lua 5.4 return value\n", "\n-- Output:"),
    ("Lua:\n", "\nResult:"),
)


def unwrap(prompt):
    for i, (header, footer) in enumerate(FRAMES):
        if prompt.startswith(header) and prompt.endswith(footer):
            return i, prompt[len(header) : -len(footer)]
    raise ValueError("unknown Lua frame")


def instrument(code):
    """Log actual updates after each statement/iteration in the pilot subset."""
    lines = code.splitlines()
    check(
        lines and lines[0].startswith("local ") and lines[-1].startswith("return "),
        "invalid program",
    )
    check(
        len(lines) <= 18 and not re.search(r"\b(while|repeat|goto|load|debug)\b", code),
        "invalid loop",
    )
    out = ["local _trace = {}"]

    def log(var, expr=None):
        out.append(f'table.insert(_trace, "{var}=" .. tostring({expr or var}))')

    def local(i):
        return lines[i].split()[1]

    if lines[1].startswith("for "):
        family = "numeric_for"
        check(len(lines) == 5 and lines[3] == "end", "invalid numeric loop")
        out.extend(lines[:3])
        log(local(0))
        out.append("end")
    elif lines[1].startswith("table.insert"):
        family = "lua_builtins"
        check(
            len(lines) in (6, 7)
            and lines[2].startswith("table.remove")
            and "ipairs(" in lines[-2],
            "unsupported table operations",
        )
        out.extend(lines[:2])
        log("#" + local(0))
        out.append(lines[2])
        log("#" + local(0))
        idx_acc = 3
        if len(lines) == 7:
            check(lines[3].startswith("table.insert"), "expected second table.insert")
            out.append(lines[3])
            log("#" + local(0))
            idx_acc = 4
        out.extend((lines[idx_acc], lines[idx_acc + 1].removesuffix(" end")))
        log(local(idx_acc))
        out.append("end")
    elif "string.sub(" in lines[1]:
        family = "lua_builtins"
        out.append(lines[0])
        log("#" + local(0))
        out.append(lines[1])
        log("#" + local(1))
        var = local(1)
        for step, line in enumerate(lines[2:-1], 2):
            check(
                line == f"{var} = string.sub({var}, 2) .. string.char(97 + (string.byte({var}) + {step}) % 26)",
                "invalid Lua string update",
            )
            out.append(line)
            log(var, f"string.byte({var})")
    elif "{" in lines[0]:
        family = "table_pointer"
        if len(lines) == 6 and lines[2].startswith("for ") and lines[4] == "end":
            out.extend(lines[:4])
            log(local(1))
            out.append("end")
        elif (
            len(lines) == 8
            and lines[2] == "local total = 0"
            and lines[3].startswith("for ")
            and lines[6] == "end"
        ):
            out.extend(lines[:6])
            log("total")
            out.append("end")
        else:
            raise ValueError("unsupported table loop")
    else:
        check(
            len(lines) >= 5 and "for " not in code, "unsupported straight-line program"
        )
        if lines[1].startswith("local function"):
            family = "local_functions"
        elif " and " in code or " or " in code:
            family = "lua_truthiness"
        else:
            family = "local_state"
        out.extend(lines[:3])
        for line in lines[3:-1]:
            out.append(line)
            log(local(2) if line.startswith(("do ", "if ")) else line.split()[0])
    out.append(
        'return table.concat(_trace, "|") .. "|" .. tostring(' + lines[-1][7:] + ")"
    )
    return family, "\n".join(out)


def run_batch(items):
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", BATCH_NODE_SCRIPT, "--", str(WASM_PATH)],
        input=json.dumps(items),
        text=True,
        capture_output=True,
        check=False,
        timeout=45,
    )
    check(proc.returncode == 0, f"WASM failed: {proc.stderr[:400]}")
    report = json.loads(proc.stdout)
    check(
        report["total"] == report["passed"] == len(items),
        f"Lua mismatch: {report['failures'][:1]}",
    )
    return report.get("captured", [])


def edit(codes, family):
    tokens = [re.findall(r'-?\d+|[a-z_]+|"[^"]*"|\S', code) for code in codes]
    changes = [(a, b) for a, b in zip(*tokens, strict=True) if a != b]
    if family == "table_pointer":
        check(
            len(changes) == 2
            and changes[0] == changes[1][::-1]
            and codes[0].splitlines()[1:] == codes[1].splitlines()[1:],
            "invalid table swap",
        )
    else:
        check(
            len(changes) == 1
            and all(re.fullmatch(r'-?\d+|false|nil|"[^"]*"', v) for v in changes[0]),
            "expected one Lua literal edit",
        )


def from_trace(prompt, family, trace, answer):
    depth = len(trace)
    frame, _ = unwrap(prompt)
    check(1 <= depth <= (3 if family == "local_functions" else 8), "reserved Lua depth")
    return record(LUA, depth, f"{family}_{frame}", prompt, trace, answer)


def verify_lua(groups, *, split="train"):
    # Re-execute raw and instrumented versions independently of stored traces.
    jobs = []
    for item in groups:
        codes = []
        for row in sides(item):
            _, code = unwrap(row["prompt"])
            codes.append(code)
            family, probe = instrument(code)
            expected = from_trace(row["prompt"], family, row["trace"], row["answer"])
            check(
                dict(row, pair_id=None) == with_split(expected, split),
                "invalid Lua metadata",
            )
            if family == "lua_builtins" and "string.sub(" in code:
                check(re.fullmatch(r" [A-Za-z0-9_:-]+", row["answer"]), "invalid Lua string answer")
            else:
                check(re.fullmatch(r" -?\d+", row["answer"]), "invalid Lua answer")
            jobs.extend(
                [
                    {"code": code, "expected": row["answer"][1:]},
                    {
                        "code": probe,
                        "expected": "|".join([*row["trace"], row["answer"][1:]]),
                    },
                ]
            )
        if len(codes) == 2:
            edit(codes, family)
    check(jobs, "missing Lua records")
    run_batch(jobs)
    return len(jobs) // 2


def candidates(binary, seed, *, pairs_only=False):
    """Use a different training seed and exclude the original eval independently."""
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(
            [
                str(binary),
                "--mode",
                "lua-exec",
                "--legacy-lua-builtins",
                "--out-dir",
                tmp,
                "--train-bytes",
                "72000000",
                "--eval-per-task",
                "0",
                "--seed",
                str(seed),
            ],
            check=True,
        )
        root = Path(tmp) / "train_full"
        for paired, path in [
            (True, root / "pairs.jsonl.zst"),
            (False, root / "single_0000.jsonl.zst"),
        ]:
            if pairs_only and not paired:
                continue
            for raw in _iter_jsonl(path):
                family = (raw if paired else raw["meta"])["family"]
                rows = sides(raw)
                frame, _ = unwrap(rows[0]["prompt"])
                header, footer = FRAMES[frame]
                codes = [unwrap(r["prompt"])[1] for r in rows]
                if family == "lua_builtins" and (
                    "table.insert" not in codes[0] or len(codes[0].splitlines()) != 6
                ):
                    continue
                if family == "table_pointer" and len(codes[0].splitlines()) != 6:
                    continue
                yield (
                    family,
                    paired,
                    [
                        (header + code + footer, row["answer"])
                        for code, row in zip(codes, rows)
                    ],
                )


def candidates_native(binary, seed, *, train_bytes=72_000_000, pairs_only=False):
    """Consume native Rust `--emit-trace` records across all 6 Lua subfamilies (D1-D3)."""
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(
            [
                str(binary),
                "--mode",
                "lua-exec",
                "--emit-trace",
                "--out-dir",
                tmp,
                "--train-bytes",
                str(train_bytes),
                "--eval-per-task",
                "0",
                "--seed",
                str(seed),
            ],
            check=True,
        )
        root = Path(tmp) / "train_full"
        files = [(True, root / "pairs.jsonl.zst")]
        if not pairs_only:
            files.extend((False, p) for p in sorted(root.glob("single_*.jsonl.zst")))
        for paired, path in files:
            if not path.is_file():
                continue
            for raw in _iter_jsonl(path):
                family = (raw if paired else raw["meta"])["family"]
                rows = sides(raw)
                frame, _ = unwrap(rows[0]["prompt"])
                header, footer = FRAMES[frame]
                codes = [unwrap(r["prompt"])[1] for r in rows]
                out_rows = []
                ok = True
                for code, row in zip(codes, rows):
                    tr = row.get("trace")
                    if not tr or not (1 <= len(tr) <= (3 if family == "local_functions" else 8)):
                        ok = False
                        break
                    out_rows.append(from_trace(header + code + footer, family, tr, row["answer"]))
                if ok:
                    yield family, paired, out_rows


def capture(inputs):
    jobs = []
    for family, _, prompts in inputs:
        for prompt, _ in prompts:
            kind, probe = instrument(unwrap(prompt)[1])
            check(kind == family, "Rust family mismatch")
            jobs.append({"code": probe, "capture": True})
    results = iter(run_batch(jobs))
    for family, paired, prompts in inputs:
        rows = []
        for prompt, answer in prompts:
            *trace, got = next(results).split("|")
            check(" " + got == answer, "Rust/WASM output mismatch")
            rows.append(from_trace(prompt, family, trace, answer))
        yield family, paired, rows
