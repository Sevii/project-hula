"""One serial H100 worker. Run from Hula root after preparing the two local projections."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

import modal

from scripts.modal_mantis import gpu_options, training_image

DATA_VOLUME = "hula-kestrel-v3-2f623c4b"
RESULTS_VOLUME = "hula-kestrel25-graft-starter"
BUNDLE = Path("outputs/spectral_graft/h100_starter_v1")
SHARDS = "2f623c4b590c17b8656b3f6cccf2d336e96b12e90d7a77c3a6449ac9d0a8832d"
GROUPS = (("S",), ("Q", "Qs"), ("RE",), ("RF",), ("ME",))
FILES = ("qwen.pt", "raptor.pt")
EXTRA = (
    "scripts/kestrel_starter.py",
    "docs/audits/kestrel25_spectral_v1_init.json",
    "docs/audits/external_graft_screen_v1.json",
    "shared/evaluation/__init__.py",
    "shared/evaluation/manifest.py",
    "shared/evaluation/python_tasks.py",
    "shared/evaluation/lua_exec.py",
    "shared/posttrain/__init__.py",
    "shared/posttrain/verifiers/__init__.py",
    "shared/posttrain/verifiers/prontoqa.py",
    *(
        f"shared/spectral_graft/{name}.py"
        for name in (
            "__init__",
            "cohorts",
            "comparison",
            "initialization",
            "pilot",
            "rules",
        )
    ),
)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checked_bundle(folder):
    report = json.loads((folder / "linux-preflight.json").read_text())
    arms = [arm for group in GROUPS for arm in group]
    if (
        not report["cpu_check"]
        or report["seed"] != 1729
        or report["manifest_sha256"] != SHARDS
        or set(report["arms"]) != set(arms)
        or {name: sha(folder / name) for name in FILES} != report["input_hashes"]
    ):
        raise ValueError("Projection bundle differs from the Linux preflight")
    return {
        "inputs": report["input_hashes"],
        "weights": {a: report["arms"][a]["result_hash"] for a in arms},
    }


def verify_data():
    manifest = b"".join(data.read_file("/MANIFEST.json"))
    if hashlib.sha256(manifest).hexdigest() != SHARDS:
        raise ValueError("Modal v3 data manifest differs from the pinned pilot")


def can_start(group, remaining, times):
    # Admit Q + Qs together. Include measured setup, evaluation and saves in arm times.
    estimate = max(times) * 1.10 if times else 18 * 60
    return remaining >= 120 + estimate * len(group)


def check_minutes(minutes):
    if not 60 <= minutes <= 120:
        raise ValueError("Choose 60 to 120 minutes")


app = modal.App("hula-kestrel25-graft-starter")
data = modal.Volume.from_name(DATA_VOLUME)
runs = modal.Volume.from_name(RESULTS_VOLUME, create_if_missing=True, version=2)
image = training_image("kestrel25", "9.0")
for source in EXTRA:
    image = image.add_local_file(source, f"/root/{source}")
for filename in FILES:
    image = image.add_local_file(BUNDLE / filename, f"/root/projections/{filename}")


def supervise(root, deadline, pins, commit, *, stage, invoke, now=time.time):
    """Commit every result. Never replay a paid batch if the same input is rescheduled."""
    root.mkdir(parents=True, exist_ok=False)
    stamp = root / "status.json"
    status = {
        "deadline_utc_seconds": deadline,
        "pins": pins,
        "completed": {},
        "state": "preparing",
    }

    def save():
        temp = stamp.with_suffix(".tmp")
        temp.write_text(json.dumps(status, indent=2, allow_nan=False) + "\n")
        temp.replace(stamp)
        commit()

    save()

    def launch(action):
        remaining = deadline - now() - 60
        if remaining <= 0:
            raise subprocess.TimeoutExpired(action, 0)
        invoke(action, remaining)

    try:
        if not can_start(GROUPS[0], deadline - now(), []):
            status["state"] = "budget_stop"
            return status
        stage()
        launch("prepare")
        meta = json.loads((root / "init/manifest.json").read_text())
        if (
            meta["input_hashes"] != pins["inputs"]
            or {a: r["result_hash"] for a, r in meta["arms"].items()} != pins["weights"]
        ):
            raise ValueError("Worker initializations differ from Linux CPU preflight")
        status["state"] = "training"
        save()
        for group in GROUPS:
            times = [x["seconds"] for x in status["completed"].values()]
            if not can_start(group, deadline - now(), times):
                if len(group) == 2:
                    # A slow cold start may leave room for RE against scratch.
                    status["skipped_pair"] = list(group)
                    continue
                status["state"] = "budget_stop"
                break
            for arm in group:
                status["active"] = arm
                save()
                started = now()
                launch(arm)
                metrics = json.loads((root / "comparison.json").read_text())
                raw = metrics["curves"][arm]["curve"]["1984"]["bits_per_byte"]
                status["completed"][arm] = {"seconds": now() - started, "raw_bpb": raw}
                status.pop("active")
                save()
        else:
            status["state"] = "budget_stop" if "skipped_pair" in status else "complete"
    except subprocess.TimeoutExpired:
        status["state"] = "interrupted_at_deadline"
    except Exception as exc:
        status["state"] = "failed"
        status["error"] = str(exc)
        raise
    finally:
        save()
    return status


@app.function(**gpu_options(image, "H100!", data, runs), timeout=7200, retries=0)
def screen(batch: str, deadline: float, pins: dict) -> dict:
    if (
        not math.isfinite(deadline)
        or deadline > time.time() + 7200
        or uuid.UUID(batch).hex != batch
    ):
        raise ValueError("Invalid deadline or batch ID")
    root = Path("/root/runs") / batch
    if root.exists():
        raise RuntimeError(
            f"Existing batch {batch}. Inspect saved status before any new launch."
        )

    def stage():
        if {name: sha(Path("/root/projections") / name) for name in FILES} != pins[
            "inputs"
        ]:
            raise ValueError("Unexpected projection files")
        shutil.copytree(
            "/shards", "/tmp/shards_8k_kestrel_v3", copy_function=shutil.copyfile
        )

    def invoke(action, remaining):
        subprocess.run(
            [
                sys.executable,
                "-u",
                "-m",
                "scripts.kestrel_starter",
                action,
                "--root",
                str(root),
            ],
            check=True,
            timeout=remaining,
        )

    return supervise(root, deadline, pins, runs.commit, stage=stage, invoke=invoke)


@app.local_entrypoint()
def main(minutes: int = 115):
    check_minutes(minutes)
    pins = checked_bundle(BUNDLE)
    verify_data()
    batch = uuid.uuid4().hex
    print(f"Batch {batch} | {minutes} minutes | {RESULTS_VOLUME}/{batch}", flush=True)
    result = screen.remote(batch, time.time() + minutes * 60, pins)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    # Read-only readiness check. No app deployment, GPU scheduling or remote writes.
    checked_bundle(BUNDLE)
    verify_data()
    print("Verified local projection files and Modal v3 data manifest.")
