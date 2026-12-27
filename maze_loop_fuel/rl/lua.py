"""Isolated, bounded Lua 5.4 policy execution. No host or Docker API in submissions."""

import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

from .. import ROOT
from ..lua_policy.__main__ import row_text
from .environment import MazeEnv

WORKER = ROOT / "scripts/lua_worker.mjs"
WASM = ROOT / "data/lua_sft/lua.wasm"


@lru_cache(maxsize=4096)
def _call(source, call):
    # No environment inherited by Lua. The worker checks the binary digest,
    # runs a fresh VM and compiles the two chunks in disjoint environments.
    args = ["maze", source, call, "", "decide", "", ""]
    try:
        proc = subprocess.run(
            ["node", WORKER, WASM, "--instructions"],
            input=json.dumps(args),
            capture_output=True,
            text=True,
            env={"PATH": os.environ["PATH"]},
            check=True,
            timeout=2,
        )
    except subprocess.TimeoutExpired:
        return "timeout", ""
    status, value = json.loads(proc.stdout)
    if status not in {"ok", "timeout", "error", "syntax", "invalid_action"}:
        raise RuntimeError(f"Lua infrastructure failure: {status} {value[:120]}")
    return status, value


def decide(source, observation):
    if not source.strip() or len(source.encode()) > 16384:
        return "invalid_source", ""
    gx, gy = observation["goal"]
    rows = ",".join(map(row_text, observation["history"]))
    return _call(source, f"return decide({{{rows}}},{gx},{gy})")


def preflight():
    obs = {
        "goal": (1, 0),
        "history": [{"position": (0, 0), "view": {"N": 0, "E": 1, "S": 0, "W": 0}}],
    }
    if decide('local function decide() return "E" end', obs) != ("ok", "E"):
        raise RuntimeError("Lua 5.4 WASM preflight failed")


def play(source, start):
    env = MazeEnv(start)
    obs, _ = env.reset()
    while True:
        status, action = decide(source, obs)
        if status != "ok":
            return env.result(failure=status)
        obs, _, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            return info


def evaluate_programs(sources, starts, workers):
    """Each generated function is fixed across all games in the group."""
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            source: [executor.submit(play, source, s) for s in starts]
            for source in dict.fromkeys(sources)
        }
        return [[f.result() for f in futures[source]] for source in sources]
