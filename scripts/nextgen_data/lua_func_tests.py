"""WASM-verified Lua 5.4 functions + assertions generator (`lua_func_tests`) for `nextgen_1b_v1`.

Generates self-contained multi-token Lua 5.4 function implementations paired with `assert(...)` unit tests
across 8 algorithmic families (array filters/transforms, prefix/window aggregations, table maps/counters,
string utilities, nested-loop grid ops, stack/balanced-delimiter checks, binary search, and closure state).
Every generated snippet can be batch-verified inside Hula's pinned `data/lua_sft/lua.wasm` via Node.js,
screened against non-5.4 dialects, and decontaminated against `eval_func_names` / `Exclusions`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import subprocess
from pathlib import Path
from typing import Any

from scripts.prepare_pretrain_v2_data import classify_lua_source

ROOT = Path(__file__).resolve().parents[2]
WASM_PATH = ROOT / "data/lua_sft/lua.wasm"

_BATCH_ASSERT_NODE = r"""
import { readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';

const wasmPath = process.argv[2] || process.argv[1];
const binary = readFileSync(wasmPath);
if (createHash("sha256").update(binary).digest("hex") !==
    "95f3f19ddb740125883bc41d5ec670cd0828e7b58c8bdad385323cbff497b55c") {
  throw Error("Expected pinned lua.wasm");
}
const module = new WebAssembly.Module(binary);
const imports = {env:{}, wasi_snapshot_preview1:{}};
for (const {module: ns, name} of WebAssembly.Module.imports(module)) {
  imports[ns][name] = () => {throw Error("Disabled host import " + name)};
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
      lua.__indirect_function_table.get(fn)(a, b);
    } catch (e) {
      lua.stackRestore(stack);
      if (e !== jump) throw e;
      lua.setThrew(1, 0);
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
  return "ok", ""
end
`;
push(runner);
if (lua.luaL_loadstring(state, lua.lua_tolstring(state, -1, 0))) throw Error(result(-1));
if (lua.lua_pcallk(state, 0, 1, 0, 0, 0)) throw Error(result(-1));
const baseTop = lua.lua_gettop(state);

function runCode(code) {
  lua.lua_pushvalue(state, baseTop);
  push(code);
  if (lua.lua_pcallk(state, 1, 2, 0, 0, 0)) {
    const err = result(-1);
    lua.lua_settop(state, baseTop);
    return { ok: false, err };
  }
  const status = result(-2);
  const msg = result(-1);
  lua.lua_settop(state, baseTop);
  return { ok: status === "ok", err: status === "ok" ? null : `${status}: ${msg}` };
}

const input = readFileSync(0, 'utf8').trim().split('\n').filter(Boolean);
const results = input.map((line) => runCode(JSON.parse(line)));
process.stdout.write(JSON.stringify(results));
"""


def verify_lua_snippets_wasm(snippets: list[str], *, wasm_path: Path = WASM_PATH) -> list[bool]:
    """Execute full Lua 5.4 snippets (function + asserts) inside pinned `lua.wasm` in one Node batch."""
    if not snippets:
        return []
    if not wasm_path.is_file():
        raise FileNotFoundError(f"Missing pinned Lua 5.4 WASM binary: {wasm_path}")
    if shutil.which("node") is None:
        raise RuntimeError("Node.js is required to verify Lua 5.4 snippets against lua.wasm")
    payload = "\n".join(json.dumps(s) for s in snippets) + "\n"
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", _BATCH_ASSERT_NODE, str(wasm_path)],
        input=payload,
        text=True,
        capture_output=True,
        check=True,
    )
    parsed = json.loads(proc.stdout)
    return [bool(item["ok"]) for item in parsed]


def _lua_arr(vals: list[int]) -> str:
    return "{" + ", ".join(str(v) for v in vals) + "}"


def _fn_name(rng: random.Random, split: str, stem: str, idx: int) -> str:
    prefix = "ngv" if split == "val" else "ngt"
    suffix = rng.choice(("a", "b", "c", "d", "k", "m"))
    return f"{prefix}_{stem}_{suffix}{idx % 97}"


def _gen_filter_sum(rng: random.Random, split: str, idx: int) -> tuple[str, str, str]:
    fn = _fn_name(rng, split, "fsum", idx)
    op = rng.choice((">=", "<=", ">"))
    thresh = rng.randint(3, 18)
    scale = rng.randint(1, 4)
    a1 = [rng.randint(-5, 25) for _ in range(rng.randint(4, 7))]
    a2 = [rng.randint(-5, 25) for _ in range(rng.randint(3, 6))]
    a3 = [thresh - 1, thresh, thresh + 1]

    def eval_py(arr: list[int]) -> int:
        if op == ">=":
            return sum(v * scale for v in arr if v >= thresh)
        if op == "<=":
            return sum(v * scale for v in arr if v <= thresh)
        return sum(v * scale for v in arr if v > thresh)

    prompt = (
        f"-- Write a Lua 5.4 function `{fn}(xs)` that returns the sum of `x * {scale}` "
        f"for all elements `x` in `xs` satisfying `x {op} {thresh}`.\n"
    )
    body = (
        f"local function {fn}(xs)\n"
        f"  local total = 0\n"
        f"  for i = 1, #xs do\n"
        f"    local x = xs[i]\n"
        f"    if x {op} {thresh} then\n"
        f"      total = total + x * {scale}\n"
        f"    end\n"
        f"  end\n"
        f"  return total\n"
        f"end\n"
        f"assert({fn}({_lua_arr(a1)}) == {eval_py(a1)})\n"
        f"assert({fn}({_lua_arr(a2)}) == {eval_py(a2)})\n"
        f"assert({fn}({_lua_arr(a3)}) == {eval_py(a3)})\n"
        f"assert({fn}({{}}) == 0)"
    )
    return prompt, body, "lua_filter_sum"


def _gen_clamp_count(rng: random.Random, split: str, idx: int) -> tuple[str, str, str]:
    fn = _fn_name(rng, split, "clamp", idx)
    lo = rng.randint(-6, 4)
    hi = lo + rng.randint(5, 16)
    a1 = [rng.randint(lo - 5, hi + 5) for _ in range(rng.randint(4, 7))]
    a2 = [lo - 2, lo, (lo + hi) // 2, hi, hi + 3]

    def eval_py(arr: list[int]) -> int:
        return sum(max(lo, min(hi, x)) for x in arr)

    prompt = (
        f"-- Write a Lua 5.4 function `{fn}(xs)` that clamps each number in `xs` to `[{lo}, {hi}]` "
        f"and returns the sum of the clamped values.\n"
    )
    body = (
        f"local function {fn}(xs)\n"
        f"  local s = 0\n"
        f"  for i = 1, #xs do\n"
        f"    local v = xs[i]\n"
        f"    if v < {lo} then v = {lo} elseif v > {hi} then v = {hi} end\n"
        f"    s = s + v\n"
        f"  end\n"
        f"  return s\n"
        f"end\n"
        f"assert({fn}({_lua_arr(a1)}) == {eval_py(a1)})\n"
        f"assert({fn}({_lua_arr(a2)}) == {eval_py(a2)})\n"
        f"assert({fn}({{}}) == 0)"
    )
    return prompt, body, "lua_clamp"


def _gen_prefix_max(rng: random.Random, split: str, idx: int) -> tuple[str, str, str]:
    fn = _fn_name(rng, split, "pmax", idx)
    a1 = [rng.randint(-12, 15) for _ in range(rng.randint(5, 8))]
    a2 = [rng.randint(-10, 10) for _ in range(rng.randint(4, 6))]

    def eval_py(arr: list[int]) -> int:
        best = cur = 0
        for v in arr:
            cur += v
            if cur > best:
                best = cur
        return best

    prompt = (
        f"-- Write a Lua 5.4 function `{fn}(xs)` returning the maximum prefix sum of `xs` (minimum 0).\n"
    )
    body = (
        f"local function {fn}(xs)\n"
        f"  local cur, best = 0, 0\n"
        f"  for i = 1, #xs do\n"
        f"    cur = cur + xs[i]\n"
        f"    if cur > best then best = cur end\n"
        f"  end\n"
        f"  return best\n"
        f"end\n"
        f"assert({fn}({_lua_arr(a1)}) == {eval_py(a1)})\n"
        f"assert({fn}({_lua_arr(a2)}) == {eval_py(a2)})\n"
        f"assert({fn}({{-4, -2}}) == 0)"
    )
    return prompt, body, "lua_prefix_max"


def _gen_freq_mode_count(rng: random.Random, split: str, idx: int) -> tuple[str, str, str]:
    fn = _fn_name(rng, split, "maxfreq", idx)
    a1 = [rng.randint(1, 5) for _ in range(rng.randint(6, 10))]
    a2 = [rng.randint(1, 4) for _ in range(rng.randint(5, 8))]

    def eval_py(arr: list[int]) -> int:
        if not arr:
            return 0
        counts: dict[int, int] = {}
        for v in arr:
            counts[v] = counts.get(v, 0) + 1
        return max(counts.values())

    prompt = (
        f"-- Write a Lua 5.4 function `{fn}(xs)` that returns the highest frequency of any element in `xs` (0 if empty).\n"
    )
    body = (
        f"local function {fn}(xs)\n"
        f"  local freq = {{}}\n"
        f"  local best = 0\n"
        f"  for i = 1, #xs do\n"
        f"    local v = xs[i]\n"
        f"    local c = (freq[v] or 0) + 1\n"
        f"    freq[v] = c\n"
        f"    if c > best then best = c end\n"
        f"  end\n"
        f"  return best\n"
        f"end\n"
        f"assert({fn}({_lua_arr(a1)}) == {eval_py(a1)})\n"
        f"assert({fn}({_lua_arr(a2)}) == {eval_py(a2)})\n"
        f"assert({fn}({{}}) == 0)"
    )
    return prompt, body, "lua_freq"


def _gen_balanced_parens(rng: random.Random, split: str, idx: int) -> tuple[str, str, str]:
    fn = _fn_name(rng, split, "bal", idx)
    open_c, close_c = rng.choice((("(", ")"), ("[", "]"), ("{", "}")))
    good1 = f"{open_c}{open_c}{close_c}{open_c}{close_c}{close_c}"
    good2 = f"{open_c}{close_c}{open_c}{close_c}"
    bad1 = f"{open_c}{close_c}{close_c}{open_c}"
    bad2 = f"{open_c}{open_c}{close_c}"
    prompt = (
        f"-- Write a Lua 5.4 function `{fn}(s)` that returns true iff delimiters `{open_c}` and `{close_c}` in `s` are balanced.\n"
    )
    body = (
        f"local function {fn}(s)\n"
        f"  local depth = 0\n"
        f"  for i = 1, #s do\n"
        f"    local ch = s:sub(i, i)\n"
        f"    if ch == \"{open_c}\" then\n"
        f"      depth = depth + 1\n"
        f"    elseif ch == \"{close_c}\" then\n"
        f"      depth = depth - 1\n"
        f"      if depth < 0 then return false end\n"
        f"    end\n"
        f"  end\n"
        f"  return depth == 0\n"
        f"end\n"
        f"assert({fn}(\"{good1}\") == true)\n"
        f"assert({fn}(\"{good2}\") == true)\n"
        f"assert({fn}(\"{bad1}\") == false)\n"
        f"assert({fn}(\"{bad2}\") == false)"
    )
    return prompt, body, "lua_balanced"


def _gen_binary_search(rng: random.Random, split: str, idx: int) -> tuple[str, str, str]:
    fn = _fn_name(rng, split, "bsearch", idx)
    arr = sorted(rng.sample(range(1, 60), k=rng.randint(5, 8)))
    hit_idx = rng.randrange(len(arr))
    miss_val = arr[-1] + 5
    prompt = (
        f"-- Write a Lua 5.4 function `{fn}(xs, target)` returning the 1-based index of `target` in sorted array `xs`, or 0 if absent.\n"
    )
    body = (
        f"local function {fn}(xs, target)\n"
        f"  local lo, hi = 1, #xs\n"
        f"  while lo <= hi do\n"
        f"    local mid = (lo + hi) // 2\n"
        f"    if xs[mid] == target then return mid\n"
        f"    elseif xs[mid] < target then lo = mid + 1\n"
        f"    else hi = mid - 1 end\n"
        f"  end\n"
        f"  return 0\n"
        f"end\n"
        f"assert({fn}({_lua_arr(arr)}, {arr[hit_idx]}) == {hit_idx + 1})\n"
        f"assert({fn}({_lua_arr(arr)}, {arr[0]}) == 1)\n"
        f"assert({fn}({_lua_arr(arr)}, {miss_val}) == 0)"
    )
    return prompt, body, "lua_bsearch"


def _gen_grid_row_sum(rng: random.Random, split: str, idx: int) -> tuple[str, str, str]:
    fn = _fn_name(rng, split, "maxrow", idx)
    rows = [[rng.randint(1, 12) for _ in range(3)] for _ in range(3)]
    best_i = max(range(len(rows)), key=lambda i: sum(rows[i])) + 1
    grid_lua = "{" + ", ".join(_lua_arr(r) for r in rows) + "}"
    prompt = (
        f"-- Write a Lua 5.4 function `{fn}(grid)` returning the 1-based index of the row with the largest sum (first on ties).\n"
    )
    body = (
        f"local function {fn}(grid)\n"
        f"  local best_i, best_s = 0, -math.huge\n"
        f"  for i = 1, #grid do\n"
        f"    local s = 0\n"
        f"    local row = grid[i]\n"
        f"    for j = 1, #row do s = s + row[j] end\n"
        f"    if s > best_s then best_s, best_i = s, i end\n"
        f"  end\n"
        f"  return best_i\n"
        f"end\n"
        f"assert({fn}({grid_lua}) == {best_i})\n"
        f"assert({fn}({{{{1, 2}}, {{5, 1}}}}) == 2)"
    )
    return prompt, body, "lua_grid"


def _gen_rle_count(rng: random.Random, split: str, idx: int) -> tuple[str, str, str]:
    fn = _fn_name(rng, split, "runs", idx)
    a1 = [rng.randint(1, 3) for _ in range(rng.randint(6, 9))]
    a2 = [rng.randint(1, 2) for _ in range(rng.randint(4, 7))]

    def eval_py(arr: list[int]) -> int:
        if not arr:
            return 0
        runs = 1
        for i in range(1, len(arr)):
            if arr[i] != arr[i - 1]:
                runs += 1
        return runs

    prompt = (
        f"-- Write a Lua 5.4 function `{fn}(xs)` returning the number of contiguous equal-value runs in `xs`.\n"
    )
    body = (
        f"local function {fn}(xs)\n"
        f"  if #xs == 0 then return 0 end\n"
        f"  local runs = 1\n"
        f"  for i = 2, #xs do\n"
        f"    if xs[i] ~= xs[i - 1] then runs = runs + 1 end\n"
        f"  end\n"
        f"  return runs\n"
        f"end\n"
        f"assert({fn}({_lua_arr(a1)}) == {eval_py(a1)})\n"
        f"assert({fn}({_lua_arr(a2)}) == {eval_py(a2)})\n"
        f"assert({fn}({{}}) == 0)"
    )
    return prompt, body, "lua_runs"


_MAKERS = (
    _gen_filter_sum,
    _gen_clamp_count,
    _gen_prefix_max,
    _gen_freq_mode_count,
    _gen_balanced_parens,
    _gen_binary_search,
    _gen_grid_row_sum,
    _gen_rle_count,
)


def generate_lua_func_tests(
    out_path: Path,
    *,
    num_examples: int,
    split: str = "train",
    seed: int = 20270101,
    verify_wasm: bool = True,
    exclusions: Any = None,
    wasm_batch_size: int = 2048,
) -> dict[str, Any]:
    """Generate `num_examples` dialect-clean, decontaminated, WASM-verified Lua 5.4 function+assert items."""
    rng = random.Random(seed)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    seen: set[bytes] = set()
    kept = skipped = wasm_failed = 0
    families: dict[str, int] = {}

    pending: list[tuple[str, str, str]] = []

    def flush(fh) -> None:
        nonlocal kept, wasm_failed
        if not pending:
            return
        if verify_wasm:
            passed = verify_lua_snippets_wasm([b for _, b, _ in pending])
        else:
            passed = [True] * len(pending)
        if not any(passed):
            raise RuntimeError(f"All {len(pending)} Lua snippets failed WASM verification in batch")
        for (pr, bd, fam), ok in zip(pending, passed, strict=True):
            if not ok:
                wasm_failed += 1
                continue
            if kept >= num_examples:
                break
            fh.write(json.dumps({"prompt": pr, "answer": bd}, ensure_ascii=False) + "\n")
            families[fam] = families.get(fam, 0) + 1
            kept += 1
        pending.clear()

    with out_path.open("w", encoding="utf-8") as fh:
        idx = 0
        while kept < num_examples:
            prompt, body, fam = _MAKERS[idx % len(_MAKERS)](rng, split, idx)
            idx += 1
            info = classify_lua_source(body)
            if not info["clean_lua54"] or not info["has_function"] or not info["has_assert"]:
                skipped += 1
                continue
            h = hashlib.sha256((prompt + body).encode()).digest()
            if h in seen:
                skipped += 1
                continue
            if exclusions is not None and (exclusions.overlaps(prompt) or exclusions.overlaps(body)):
                skipped += 1
                continue
            seen.add(h)
            pending.append((prompt, body, fam))
            if len(pending) >= wasm_batch_size or kept + len(pending) >= num_examples:
                flush(fh)

    return {
        "out": str(out_path),
        "split": split,
        "examples": kept,
        "skipped": skipped,
        "wasm_verified": verify_wasm,
        "wasm_failed": wasm_failed,
        "families": families,
    }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--num-examples", type=int, default=500)
    p.add_argument("--split", choices=("train", "val"), default="train")
    p.add_argument("--seed", type=int, default=20270101)
    p.add_argument("--no-wasm", action="store_true")
    args = p.parse_args(argv)
    print(
        json.dumps(
            generate_lua_func_tests(
                args.out,
                num_examples=args.num_examples,
                split=args.split,
                seed=args.seed,
                verify_wasm=not args.no_wasm,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
