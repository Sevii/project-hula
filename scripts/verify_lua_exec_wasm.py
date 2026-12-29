#!/usr/bin/env python3
"""Verify procedural Rust `lua_exec` snippets against the pinned Lua 5.4 WASM binary (`lua.wasm`)
and run decontamination checks against `math_lua_v1`, `instructions_v1`, and `sft_reviewed_v9/lua_sft`.

Runs thousands of snippets in a single persistent Node/WASM batch process (< 2 seconds for 10,000 items!).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WASM_PATH = ROOT / "data/lua_sft/lua.wasm"

BATCH_NODE_SCRIPT = r"""
import { readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';

const wasmPath = process.argv[2] || process.argv[1];
const binary = readFileSync(wasmPath);
if (createHash("sha256").update(binary).digest("hex") !==
    "95f3f19ddb740125883bc41d5ec670cd0828e7b58c8bdad385323cbff497b55c") {
  throw Error("Expected wasmoon@1.16.0 dist/glue.wasm");
}
const module = new WebAssembly.Module(binary);
const imports = {env:{}, wasi_snapshot_preview1:{}};
for (const {module: namespace, name} of WebAssembly.Module.imports(module)) {
  imports[namespace][name] = () => {throw Error("Disabled host import " + name)};
}
imports.wasi_snapshot_preview1.environ_sizes_get = () => 0;
imports.wasi_snapshot_preview1.environ_get = () => 0;
const jump = Symbol();
Object.assign(imports.env, {
  emscripten_date_now: () => 0,
  emscripten_resize_heap: () => 0,
  _emscripten_throw_longjmp: () => {throw jump},
  invoke_vii(fn, a, b) {
    const stack = lua.stackSave();
    try {
      lua.__indirect_function_table.get(fn)(a,b);
    } catch(e) {
      lua.stackRestore(stack);
      if (e !== jump) throw e;
      lua.setThrew(1,0);
    }
  }
});
const lua = new WebAssembly.Instance(module, imports).exports;
lua.emscripten_stack_init();
lua.__wasm_call_ctors();
const state = lua.luaL_newstate();
lua.luaL_openlibs(state);

function push(s) {
  const bytes = Buffer.from(s);
  const ptr = lua.malloc(bytes.length + 1);
  if (!ptr) throw Error("memory limit");
  new Uint8Array(lua.memory.buffer).set(bytes, ptr);
  lua.lua_pushlstring(state, ptr, bytes.length);
  lua.free(ptr);
}
function result(idx) {
  const p = lua.lua_tolstring(state, idx, 0);
  if (!p) return "";
  const bytes = Buffer.from(lua.memory.buffer, p);
  return bytes.subarray(0, Math.min(8192, bytes.indexOf(0))).toString();
}

const runner = `
local function copy_table(t)
  local out = {}
  for k, v in pairs(t) do
    out[k] = type(v) == "table" and copy_table(v) or v
  end
  return out
end
local base_env = {}
local lib_snapshots = {}
for name in ("_VERSION assert error ipairs pairs next pcall xpcall select math table string tostring tonumber type"):gmatch("%S+") do
  local v = _G[name]
  if type(v) == "table" then
    lib_snapshots[name] = copy_table(v)
  else
    base_env[name] = v
  end
end
local function make_env()
  local env = {}
  for k, v in pairs(base_env) do
    env[k] = v
  end
  for name, snap in pairs(lib_snapshots) do
    env[name] = copy_table(snap)
  end
  return env
end
return function(src)
  local env = make_env()
  local fn, err = load(src, "@cand", "t", env)
  if not fn then return "syntax", tostring(err) end
  local ok, val = pcall(fn)
  if not ok then return "error", tostring(val) end
  return "ok", tostring(val)
end
`;
push(runner);
if (lua.luaL_loadstring(state, lua.lua_tolstring(state, -1, 0))) throw Error(result(-1));
if (lua.lua_pcallk(state, 0, 1, 0, 0, 0)) throw Error(result(-1));
// Stack top (-1) holds the reusable runner function!

const items = JSON.parse(readFileSync(0, "utf8"));
let passed = 0;
const failures = [];
const captured = [];
for (let i = 0; i < items.length; i++) {
  const { code, expected, family } = items[i];
  lua.lua_pushvalue(state, -1);
  push(code);
  if (lua.lua_pcallk(state, 1, 2, 0, 0, 0)) {
    failures.push({ i, family, expected, status: "pcall_err", got: result(-1) });
    lua.lua_settop(state, 2);
    continue;
  }
  const status = result(-2);
  const got = result(-1);
  lua.lua_settop(state, 2);
  if (status === "ok" && items[i].capture === true) {
    captured.push(got);
    passed++;
  } else if (status === "ok" && got === expected) {
    passed++;
  } else if (failures.length < 20) {
    failures.push({ i, family, expected, status, got, code });
  }
}
const report = { total: items.length, passed, failed: items.length - passed, failures };
if (captured.length) report.captured = captured;
console.log(JSON.stringify(report));
"""


def _norm(s: str) -> str:
    return " ".join(s.strip().split())


def collect_eval_hashes() -> set[str]:
    hashes: set[str] = set()
    for p in [
        ROOT / "data/eval/math_lua_v1",
        ROOT / "data/eval/instructions_v1",
        ROOT / "data/sft_reviewed_v9/lua_sft",
    ]:
        if not p.exists():
            continue
        for jf in p.rglob("*.jsonl"):
            for line in jf.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                for key in ("prompt", "code", "question"):
                    if isinstance(row.get(key), str):
                        hashes.add(hashlib.sha256(_norm(row[key]).encode()).hexdigest())
    return hashes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jsonl", type=Path, nargs="+", required=True)
    parser.add_argument("--limit", type=int, default=10_000)
    parser.add_argument(
        "--verify-traces",
        action="store_true",
        help="Also instrument each program and verify Rust-emitted trace + answer in WASM",
    )
    args = parser.parse_args()

    items: list[dict[str, str]] = []
    eval_hashes = collect_eval_hashes()
    overlaps = 0

    for p in args.jsonl:
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                code = row.get("code")
                if not code:
                    continue
                if hashlib.sha256(_norm(code).encode()).hexdigest() in eval_hashes:
                    overlaps += 1
                items.append(
                    {
                        "code": code,
                        "expected": str(row["answer"]).strip(),
                        "family": str(row.get("family", "")),
                    }
                )
                if args.verify_traces:
                    from scripts.loop_fuel.lua import instrument

                    fam, probe = instrument(code)
                    tr = row.get("trace")
                    if not isinstance(tr, list) or not tr:
                        raise ValueError(f"Missing trace in row: {row.get('family')}")
                    items.append(
                        {
                            "code": probe,
                            "expected": "|".join([*tr, str(row["answer"]).strip()]),
                            "family": f"{fam}:trace",
                        }
                    )
                if len(items) >= (args.limit * (2 if args.verify_traces else 1)):
                    break
        if len(items) >= (args.limit * (2 if args.verify_traces else 1)):
            break

    proc = subprocess.run(
        ["node", "--input-type=module", "-e", BATCH_NODE_SCRIPT, "--", str(WASM_PATH)],
        input=json.dumps(items),
        text=True,
        capture_output=True,
    )
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr)
        sys.exit(proc.returncode)
    report = json.loads(proc.stdout)
    report["eval_overlaps"] = overlaps
    print(json.dumps(report, indent=2))
    if report["failed"] > 0 or overlaps > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
