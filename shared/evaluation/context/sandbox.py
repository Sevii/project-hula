"""Only execute candidate actions in an explicit, isolated local container runtime."""

import json
import os
import selectors
import subprocess
import time
import uuid

from .worlds import INTERFACES, payload

LIMIT = 16384


class Runtime:
    def __init__(self, runtime):
        if runtime not in ("podman", "docker"):
            raise ValueError("Select a container runtime")
        self.runtime = runtime
        self.images = {}
        for name in INTERFACES:
            image = f"localhost/hula-{name}:v1"
            self.images[name] = subprocess.check_output(
                [runtime, "image", "inspect", image, "--format", "{{.Id}}"],
                text=True,
                timeout=20,
            ).strip()

    def execute(self, case, source):
        label = "hula-" + uuid.uuid4().hex
        options = [
            "--rm",
            "-i",
            "--name",
            label,
            "--pull=never",
            "--network=none",
            "--read-only",
            "--user=65534:65534",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--pids-limit=32",
            "--cpus=1",
            "--memory=256m",
            "--ulimit",
            "cpu=2:3",
            "--tmpfs=/work:rw,noexec,nosuid,nodev,size=2m,mode=1777",
            "--log-driver=none",
        ]
        if self.runtime == "podman":
            options += ["--read-only-tmpfs=false", "--timeout=7"]
        args = [self.runtime, "run", *options, self.images[case["track"]]]
        data = payload(case) + source.encode()
        with subprocess.Popen(
            args,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        ) as proc:
            try:
                with selectors.DefaultSelector() as sel:
                    os.set_blocking(proc.stdin.fileno(), False)
                    sel.register(proc.stdin, selectors.EVENT_WRITE)
                    sel.register(proc.stdout, selectors.EVENT_READ)
                    deadline = time.monotonic() + 12
                    result = bytearray()
                    while True:
                        events = sel.select(max(0, deadline - time.monotonic()))
                        if not events or time.monotonic() > deadline:
                            raise TimeoutError("Container transport timed out")
                        done = False
                        for key, _ in events:
                            if key.fileobj is proc.stdin:
                                try:
                                    data = data[os.write(proc.stdin.fileno(), data) :]
                                except BrokenPipeError:
                                    data = b""
                                if not data:
                                    sel.unregister(proc.stdin)
                                    proc.stdin.close()
                            else:
                                part = os.read(proc.stdout.fileno(), 4096)
                                if not part:
                                    done = True
                                    break
                                result.extend(part)
                                if len(result) > LIMIT:
                                    return "output_limit", ""
                        if done:
                            break
                status = proc.wait(timeout=3)
                text = result.decode(errors="replace").strip()
                if status in (125, 126, 127) and (
                    "Error:" in text or "docker:" in text or not text
                ):
                    raise RuntimeError(f"Worker launch failed: {text[:300]}")
                if status < 0:
                    raise RuntimeError("Container client terminated")
                return ("ok" if status == 0 else f"exit={status}"), text
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
                    subprocess.run(
                        [self.runtime, "rm", "-f", label],
                        check=False,
                        timeout=15,
                        capture_output=True,
                    )

    def observe(self, case, body):
        status, text = self.execute(case, body)
        return status + "\n" + "\n".join("| " + line for line in text.splitlines())

    def probe(self, cases):
        """Verify the transport and data export with fixed programs only."""
        for name in INTERFACES:
            sample = next(
                c for c in cases if c["track"] == name and c["family"] == "retries"
            )
            service = next(iter(sample["tables"]))
            code = {
                "bash": "cat logs/*.log",
                "lua": "for _,f in ipairs(ls()) do print(read(f)) end",
                "sqlite": f"SELECT count(distinct request) FROM {service} a WHERE status='timeout' AND EXISTS(SELECT 1 FROM {service} b WHERE b.request=a.request AND b.minute>a.minute AND b.status='ok')",
            }
            status, text = self.execute(sample, code[name])
            if status != "ok":
                raise RuntimeError(f"{name} probe error {status}: {text[:300]}")
            if name == "sqlite":
                count = json.loads(text)["rows"][0][0]
            else:
                rows = [
                    line.split()
                    for line in text.splitlines()
                    if line and not line.startswith("request ")
                ]
                seen = set()
                recovered = set()
                for k, t, s in sorted(rows, key=lambda r: int(r[1])):
                    if s == "timeout":
                        seen.add(k)
                    elif k in seen:
                        recovered.add(k)
                count = len(recovered)
            if str(count) != sample["answer"]:
                raise RuntimeError(f"{name} fixture mismatch")
        return self.images
