"""Run a staged width or Gemma FFN experiment on a single H100."""

import json
import tempfile
import time
import uuid
from pathlib import Path

import modal

from scripts import modal_kestrel_bc as bc
from scripts.modal_mantis import gpu_options

GEMMA = Path("gemma512.pt").is_file()
FFN = Path("gemma_ffn.pt").is_file()
VOLUME = "hula-kestrel25-gemma-base" if GEMMA else "hula-kestrel25-graft-width"
if FFN:
    VOLUME = "hula-kestrel25-gemma-ffn"
app = modal.App(VOLUME if GEMMA else "hula-kestrel25-qwen-width")
runs = modal.Volume.from_name(VOLUME, create_if_missing=True, version=2)
image = bc.image
for source in (
    "scripts/modal_kestrel_bc.py",
    "gemma512.pt" if GEMMA else "qwen512.pt",
    "scripts/kestrel_width.py",
    "docs/audits/kestrel25_h100_bc_v1.json",
):
    image = image.add_local_file(source, f"/root/{source}")
if FFN:
    for source in (
        "gemma_ffn.pt",
        "ffn_lua.json",
        "scripts/kestrel_ffn.py",
        "docs/audits/kestrel25_gemma_base_width_v1.json",
    ):
        image = image.add_local_file(source, f"/root/{source}")
options = gpu_options(image, "H100!", bc.data, runs)
options["volumes"]["/starter"] = bc.old.with_mount_options(read_only=True)
LIMIT = (55 if FFN else 40) * 60
WORKER = "scripts.kestrel_ffn" if FFN else "scripts.kestrel_width"
FFN_ACTIONS = ("prepare", "GP", "GPS", "GPSs", "compare")
GEMMA_ACTIONS = ("prepare", "G128", "G512", "compare")
ACTIONS = GEMMA_ACTIONS if GEMMA else ("prepare", "Q256", "Q512", "compare")
if FFN:
    ACTIONS = FFN_ACTIONS


def stage_data(pin):
    import shutil

    if bc.sha(Path("stage.json")) != pin:
        raise ValueError("Worker stage mismatch")
    if FFN != ("ffn" in bc.read(Path("stage.json"))):
        raise ValueError("Wrong FFN experiment")
    dest = Path("/tmp/shards_8k_kestrel_v3")
    if not dest.exists():
        shutil.copytree("/shards", dest, copy_function=shutil.copyfile)


def invoke(root, action, timeout):
    import subprocess
    import sys

    if timeout < 1:
        raise TimeoutError("Width comparison reached the worker limit")
    subprocess.run(
        [sys.executable, "-u", "-m", WORKER, action, str(root)],
        check=True,
        timeout=timeout,
    )


def fingerprint(root):
    meta = bc.read(root / "init/manifest.json")
    return {
        "initial": {a: p["result_hash"] for a, p in meta["arms"].items()},
        "data": meta["manifest_sha256"],
        "validation": meta["cohort_hash"],
        "schedule": meta["schedules"]["100"],
        "stage": bc.sha(Path("stage.json")),
    }


@app.function(
    image=image,
    cpu=2,
    memory=16384,
    volumes={
        "/shards": bc.data.with_mount_options(read_only=True),
        "/starter": bc.old.with_mount_options(read_only=True),
    },
    timeout=900,
    retries=0,
)
def check(pin: str):
    stage_data(pin)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        invoke(root, "check", 800)
        return fingerprint(root)


@app.function(**options, timeout=LIMIT, retries=0)
def run(batch: str, checked: dict):
    if uuid.UUID(batch).hex != batch:
        raise ValueError("Invalid batch")
    root = Path("/root/runs") / batch
    root.mkdir(exist_ok=False)
    started = time.time()
    state = {
        "batch": batch,
        "stage": checked["stage"],
        "started": started,
        "completed": {},
    }

    def publish(status, active=None):
        state.update(status=status, active=active, elapsed_s=time.time() - started)
        bc.save(root / "status.json", state)
        runs.commit()

    try:
        publish("running", "stage")
        stage_data(checked["stage"])
        if GEMMA != ("gemma" in bc.read(Path("stage.json"))):
            raise ValueError("Donor mismatch")
        for action in ACTIONS:
            publish("running", action)
            t = time.time()
            invoke(root, action, LIMIT - 60 - (t - started))
            if action == "prepare" and fingerprint(root) != checked:
                raise ValueError("GPU preparation differs from the CPU preflight")
            if action == "compare":
                state["decision"] = bc.read(root / "comparison.json")["decision"]
            state["completed"][action] = time.time() - t
        publish("complete")
    except Exception as exc:
        state["error"] = str(exc)
        publish("failed", state.get("active"))
        raise
    return state


@app.local_entrypoint()
def main(check_only: bool = False):
    pin = bc.preflight()
    if GEMMA != ("gemma" in bc.read(Path("stage.json"))):
        raise ValueError("Wrong staged donor")
    if (
        bc.sha(Path("scripts/modal_kestrel_width.py"))
        != bc.read(Path("stage.json"))["launcher"]
    ):
        raise ValueError("Launcher changed")
    path = Path("width_cpu_check.json")
    if check_only:
        meta = check.remote(pin)
        bc.save(path, meta)
        print("Verified weights", meta["initial"])
        return
    checked = bc.read(path)
    if pin != checked["stage"]:
        raise ValueError("CPU check is stale")
    batch = uuid.uuid4().hex
    with Path("width_launch.json").open("x") as out:
        json.dump({"volume": VOLUME, "batch": batch, "stage": pin}, out, indent=2)
    print(
        f"One H100 | {VOLUME}/{batch} | {LIMIT // 60}-minute worker limit", flush=True
    )
    print(json.dumps(run.remote(batch, checked), indent=2))
