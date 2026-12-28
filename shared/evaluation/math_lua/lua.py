"""Execute translated Lua assertions with pinned LuaUnit and a fresh sandbox per attempt."""

import json
import re
import subprocess
from pathlib import Path

from ..manifest import digest

ROOT = Path(__file__).resolve().parents[3]
WORKER = Path(__file__).with_name("worker.lua")
NODE = ROOT / "scripts/lua_worker.mjs"
WASM = ROOT / "data/lua_sft/lua.wasm"
UNIT_SHA = "a0167c67ab7c0f127480cf847920b032cc305cd67a4ecdfd1e342c66aa52ace2"
DOCKER = ["docker", "--host", "unix:///var/run/docker.sock"]
TIMEOUT = 8


def lua_checks(name, cases):
    """Produce the same test envelope as MultiPL-E for original diagnostic problems."""
    checks = [f"    lu.assertEquals(candidate({arg}), {want})" for arg, want in cases]
    return "\n".join(
        [
            "lu = require('luaunit')",
            "",
            "function test_humaneval()",
            "local candidate = " + name,
            *checks,
            "end",
            "",
            "os.exit(lu.LuaUnit.run())",
        ]
    )


def container_command(image):
    # No shell, downloads, host mounts or inherited environment inside the container.
    wrapper = (
        "local function evaluate(...)\n"
        + WORKER.read_text()
        + ('\nend\nlocal status,n=evaluate(io.read("*a")); io.write(status," ",n)')
    )
    return DOCKER + [
        "run",
        "--rm",
        "--pull=never",
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--user=65534:65534",
        "--cpus=1",
        "--memory=128m",
        "--memory-swap=128m",
        "--pids-limit=8",
        "--ulimit",
        "cpu=1:2",
        "--ulimit",
        "fsize=0:0",
        "--log-driver=none",
        "-i",
        "--entrypoint=lua5.3",
        image,
        "-E",
        "-e",
        wrapper,
    ]


class Sandbox:
    """A failed probe or infrastructure error invalidates the affected task score."""

    def __init__(self, unit_path, *, backend, image=None, wasm=WASM):
        if digest(unit_path) != UNIT_SHA:
            raise ValueError("Unexpected LuaUnit module")
        self.unit = unit_path.read_bytes()
        self.backend = backend
        self.command = None
        self.info = {
            "backend": backend,
            "luaunit": "3.4",
            "unit_sha256": UNIT_SHA,
            "worker": digest(WORKER),
        }
        try:
            if backend == "wasm":
                self.command = ["node", str(NODE), str(wasm), "--math-lua"]
                self.info.update(
                    lua="5.4",
                    wasm=digest(wasm),
                    bridge=digest(NODE),
                    node=subprocess.check_output(["node", "--version"], timeout=4, text=True).strip(),
                )
            elif backend == "docker":
                if not image:
                    raise ValueError("Specify a local Docker image with --image")
                image_id = subprocess.check_output(
                    DOCKER + ["image", "inspect", "--format", "{{.Id}}", "--", image],
                    text=True,
                    stderr=subprocess.PIPE,
                    timeout=TIMEOUT,
                ).strip()
                if not re.fullmatch(r"sha256:[a-f0-9]{64}", image_id):
                    raise ValueError("Invalid Docker image ID")
                self.info.update(lua="5.3", image=image_id)
                self.command = container_command(image_id)
            elif backend != "none":
                raise ValueError("Unknown Lua backend")
        except (OSError, subprocess.SubprocessError) as exc:
            self.command = None
            self.info["error"] = type(exc).__name__
        self.info["available"] = False
        if self.command:
            self.info["available"] = self.probe()
            if not self.info["available"]:
                self.info["error"] = "probe_failed"

    def _run(self, source, key, timeout=TIMEOUT):
        data = source.encode()
        count = key["assertions"]
        header = f"{len(self.unit)} {len(data)} {key['entry']} {count}\n".encode()
        try:
            done = subprocess.run(
                self.command,
                input=header + self.unit + data + key["tests"].encode(),
                capture_output=True,
                timeout=timeout,
                check=False,
            )
            if done.returncode in (137, 152, -9, -24):
                return "timeout", 0
            if done.returncode or len(done.stdout) > 128:
                return "unavailable", 0
            status, n = json.loads(done.stdout) if self.backend == "wasm" else done.stdout.decode().split()
            passed = int(n)
            if status in {"syntax", "assertion", "runtime"} and 0 <= passed <= count:
                return status, passed
            if status == "pass" and passed == count and count > 0:
                return status, passed
        except subprocess.TimeoutExpired:
            return "timeout", 0
        except (ValueError, TypeError, OSError):
            pass
        return "unavailable", 0

    def probe(self, *, extended=False):
        key = {
            "entry": "identity",
            "assertions": 4,
            "tests": lua_checks("identity", [(i, i) for i in range(4)]),
        }
        checks = [
            ("return x", ("pass", 4)),
            ("return x == 3 and 0 or x", ("assertion", 3)),
        ]
        if extended:
            checks.extend(
                [
                    ("return +", ("syntax", 0)),
                    ("os.exit(0)", ("runtime", 0)),
                    ("return -1", ("assertion", 0)),
                    ("while true do end", ("timeout", 0)),
                ]
            )
        for body, expected in checks:
            source = f"local function identity(x)\n{body}\nend"
            timeout = 1 if expected[0] == "timeout" and self.backend == "wasm" else TIMEOUT
            if self._run(source, key, timeout) != expected:
                return False
        return True

    def evaluate(self, source, key):
        if not self.info["available"]:
            return "unavailable", 0
        status, passed = self._run(source, key)
        if status == "unavailable":
            self.info.update(available=False, error="worker_failed")
        return status, passed
