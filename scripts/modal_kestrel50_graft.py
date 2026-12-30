"""One sequential Kestrel-50M pair. Launch only from a staged copy."""

import json
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

import modal

from scripts.modal_mantis import gpu_options, training_image
from scripts.stage_kestrel50_graft import AUDIT, EXTRA, LAUNCHER, sha

app = modal.App("hula-kestrel50-qwen-300m")
VOLUME = "hula-kestrel50-graft"
data = modal.Volume.from_name("hula-kestrel-v3-2f623c4b")
runs = modal.Volume.from_name(VOLUME, create_if_missing=True, version=2)
image = training_image("kestrel50", "9.0")
for name in (*EXTRA, "stage.json", "qwen.pt", "lua.json"):
    image = image.add_local_file(name, f"/root/{name}")
options = gpu_options(image, "H100!", data, runs)
LIMIT = 170 * 60
JOBS = (
    ("first", "S"),
    ("first", "Q"),
    ("finish", "S"),
    ("finish", "Q"),
    ("evaluate", "S"),
    ("evaluate", "Q"),
    ("compare", ""),
)


def load(path):
    return json.loads(Path(path).read_text())


def stage_data(pin):
    if sha("stage.json") != pin:
        raise ValueError("Inconsistent launch snapshot")
    dest = Path("/tmp/shards_8k_kestrel_v3")
    if not dest.exists():
        shutil.copytree("/shards", dest, copy_function=shutil.copyfile)
    if sha(dest / "MANIFEST.json") != load(AUDIT)["manifest_sha256"]:
        raise ValueError("Training volume mismatch")


def invoke(root, action, arm="", timeout=900):
    cmd = [sys.executable, "-u", "-m", "scripts.kestrel50_graft", action, str(root)]
    if arm:
        cmd += ["--arm", arm]
    subprocess.run(cmd, check=True, timeout=timeout)


@app.function(
    image=image,
    cpu=2,
    memory=16384,
    volumes={"/shards": data.with_mount_options(read_only=True)},
    timeout=900,
    retries=0,
)
def check(pin: str):
    stage_data(pin)
    with tempfile.TemporaryDirectory() as tmp:
        invoke(Path(tmp), "prepare")
        return load(Path(tmp) / "manifest.json")


@app.function(**options, timeout=LIMIT, retries=0)
def run(batch: str, pin: str, checked: dict):
    if uuid.UUID(batch).hex != batch:
        raise ValueError("Invalid batch")
    root = Path("/root/runs") / batch
    root.mkdir(exist_ok=False)
    state = {"batch": batch, "stage": pin, "started": time.time(), "completed": []}

    def publish(status, active=None):
        state.update(
            status=status, active=active, elapsed_s=time.time() - state["started"]
        )
        temp = root / "status.tmp"
        temp.write_text(json.dumps(state, indent=2))
        temp.replace(root / "status.json")
        runs.commit()

    try:
        publish("running", "prepare")
        stage_data(pin)
        invoke(root, "prepare")
        live = load(root / "manifest.json")
        for k in ("data_sha256", "initial", "validation", "pools", "milestones"):
            if live[k] != checked[k]:
                raise ValueError(f"CPU and GPU preflight differ on {k}")
        for action, arm in JOBS:
            task = f"{action} {arm}".strip()
            publish("running", task)
            remaining = LIMIT - 60 - (time.time() - state["started"])
            if remaining <= 0:
                raise TimeoutError("Pair reached its time limit")
            invoke(root, action, arm, timeout=remaining)
            state["completed"].append(task)
        report = load(root / "comparison.json")
        state.update(
            decision=report["decision"], gains=report["gains"], flags=report["flags"]
        )
        publish("complete")
    except Exception as exc:
        state["error"] = str(exc)
        publish("failed", state.get("active"))
        raise
    return state


@app.local_entrypoint()
def main(check_only: bool = False):
    pin = sha("stage.json")
    meta = load("stage.json")
    if (
        sha(LAUNCHER) != meta["launcher"]
        or sha("uv.lock") != meta["lock"]
        or any(sha(f) != digest for f, digest in meta["files"].items())
    ):
        raise ValueError("Stage changed, rebuild the snapshot")
    path = Path("cpu_check.json")
    if check_only:
        result = check.remote(pin)
        path.write_text(json.dumps(result, indent=2))
        print("Verified CPU preparation", result["initial"], result["validation"])
        return
    checked = load(path)
    if checked["stage"] != meta:
        raise ValueError("CPU check does not match stage")
    batch = uuid.uuid4().hex
    with Path("launch.json").open("x") as out:
        json.dump({"batch": batch, "volume": VOLUME, "pin": pin}, out, indent=2)
    print(f"One H100 | {VOLUME}/{batch} | {LIMIT // 60} min limit", flush=True)
    print(json.dumps(run.remote(batch, pin, checked), indent=2))
