"""Offline tests for the Lua pilot generator. Never use the user's credentials."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

with pytest.MonkeyPatch.context() as imports:
    imports.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts import generate_lua_sft as gen

WASM = gen.OUTPUT.parent / "lua.wasm"


def test_pilot():
    tasks = gen.briefs()
    assert list(tasks)[:10] == gen.FIRST
    assert len(tasks) == 100
    assert all(len(v) == 2 for v in tasks.values())


def test_api_request_and_error_redaction(monkeypatch):
    calls = []

    class MockConnection:
        def __init__(self, host, timeout):
            assert host == "opencode.ai"

        def request(self, method, path, body, headers):
            assert method == "POST" and path == "/inference/openai/v1/chat/completions"
            assert headers["Authorization"] == "Bearer fake-credential"
            assert "fake-credential" not in body
            calls.append(json.loads(body))

        def getresponse(self):
            return SimpleNamespace(status=401, read=lambda: b"fake-credential")

        def close(self):
            pass

    monkeypatch.setattr(gen.http.client, "HTTPSConnection", MockConnection)
    with pytest.raises(RuntimeError, match="^OpenCode HTTP 401$"):
        gen.complete("fake-credential", "write a function")
    assert calls[0]["model"] == "deepseek-v4.1-flash"


def test_retry_resume_and_private_checks(monkeypatch, tmp_path):
    row = {
        "topic": "missing unit",
        "difficulty": "easy",
        "user": "Convert this timestamp.",
        "assistant": "Seconds or milliseconds?",
        "rubric": "Ask for units.",
    }
    calls = []

    def simulate(token, text):
        calls.append(text)
        return (row if len(calls) > 1 else {}, {})

    monkeypatch.setitem(gen.generate.__globals__, "complete", simulate)
    cache = tmp_path / "cache"
    cache.mkdir()
    task = gen.briefs()["C02"]
    for _ in range(2):
        gen.generate("C02", task, cache, "fake", None, 2)
    assert len(calls) == 2
    gen.export(tmp_path, {"C02": task}, None, None)
    result = json.loads((tmp_path / "candidates.jsonl").read_text())
    assert result == {
        "id": "C02",
        "messages": [
            {"role": role, "content": row[role]} for role in ("user", "assistant")
        ],
    }
    assert "rubric" in json.loads((tmp_path / "checks.jsonl").read_text())
    with pytest.raises(ValueError, match="changed"):
        gen.generate("C02", ("changed", "task"), cache, "fake", None, 2)


@pytest.mark.skipif(
    not WASM.exists(), reason="optional pinned Lua worker not installed"
)
def test_lua_checks():
    assert gen.run_lua("print(_VERSION,io,os,require,debug,load)", WASM) == [
        "ok",
        "Lua 5.4\tnil\tnil\tnil\tnil\tnil",
    ]
    code = "function f(x) return x+1 end"
    row = {
        "user": "```lua\nfunction f(x) return x end\n```",
        "assistant": code,
        "tests": "assert(f(1)==2)",
    }
    assert gen.verify("F01", row, WASM) == "passed"
    with pytest.raises(gen.Retry, match="without the answer"):
        gen.verify("F01", {**row, "tests": "assert(true)"}, WASM)
    with pytest.raises(gen.Retry, match="original"):
        gen.verify("F01", {**row, "tests": "assert(f(1)>0)"}, WASM)
    with pytest.raises(gen.Retry, match="stdout"):
        gen.verify("P01", {"user": "```lua\nprint(2)\n```", "assistant": "3"}, WASM)
