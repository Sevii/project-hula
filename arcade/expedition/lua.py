"""Adapter for Hula's bounded Lua 5.4 WASM policy worker."""

import json

from .game import State


def _literal(value):
    # Only engine-provided observations are serialized into the trusted call.
    if isinstance(value, list):
        return "{" + ",".join(map(_literal, value)) + "}"
    if isinstance(value, dict):
        return "{" + ",".join(f"{k}={_literal(v)}" for k, v in value.items()) + "}"
    return json.dumps(value)


def lua_policy(source: str):
    """Each uncached decision gets a fresh sandbox."""
    from maze_loop_fuel.rl.lua import _call

    if not source.strip() or len(source.encode()) > 16384:
        raise ValueError("Expected a nonempty Lua policy up to 16 KiB")

    def choose(state: State):
        # The existing worker transports four result symbols. F is available only
        # at the corner camp, so at most four actions are legal at any state.
        actions = state.actions
        codes = "NESW"
        if not 1 <= len(actions) <= len(codes):
            raise ValueError("Expected 1 to 4 available actions")
        encode = dict(zip(actions, codes[: len(actions)], strict=True))
        call = f"local a = decide({_literal(state.view())})\nreturn ({_literal(encode)})[a]"
        status, value = _call(source, call)
        if status != "ok":
            raise ValueError(f"Lua {status}: {value[:150]}")
        return actions[codes.index(value)]

    return choose
