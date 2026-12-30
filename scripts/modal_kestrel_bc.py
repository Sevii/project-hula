"""Run only from a directory prepared by scripts.stage_kestrel_bc."""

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

BASELINE = "docs/audits/kestrel25_h100_graft_starter_v1.json"
VOLUME = "hula-kestrel25-graft-bc"
FILES = (
    "stage.json",
    "lua.json",
    "qwen.pt",
    BASELINE,
    "scripts/kestrel_bc.py",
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
        f"shared/spectral_graft/{x}.py"
        for x in (
            "__init__",
            "cohorts",
            "comparison",
            "initialization",
            "pilot",
            "rules",
        )
    ),
)
app = modal.App("hula-kestrel25-graft-bc")
data = modal.Volume.from_name("hula-kestrel-v3-2f623c4b")
old = modal.Volume.from_name("hula-kestrel25-graft-starter")
runs = modal.Volume.from_name(VOLUME, create_if_missing=True, version=2)
image = training_image("kestrel25", "9.0")
for path in FILES:
    image = image.add_local_file(path, f"/root/{path}")
options = gpu_options(image, "H100!", data, runs)
options["volumes"]["/starter"] = old.with_mount_options(read_only=True)


def read(path):
    return json.loads(path.read_text())


def save(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def preflight():
    pin = read(Path("stage.json"))
    audit = read(Path(BASELINE))
    if pin["base"] != audit["git_commit"] or any(
        sha(Path(f)) != v for f, v in pin["files"].items()
    ):
        raise ValueError("Inconsistent staged inputs")

    def check(volume, path, expected):
        if hashlib.sha256(b"".join(volume.read_file(path))).hexdigest() != expected:
            raise ValueError(f"Wrong volume data for {path}")

    check(data, "/MANIFEST.json", audit["manifest_sha256"])
    check(
        old,
        "/" + audit["batch_id"] + "/comparison.json",
        audit["source_sha256"]["comparison.json"],
    )
    return sha(Path("stage.json"))


def validate_request(minutes, confirm, seed):
    if confirm == 270:
        if seed not in (1730, 1731) or not 120 <= minutes <= 145:
            raise ValueError(
                "270M requires --seed 1730 or 1731 and --minutes 120 to 145"
            )
    elif (
        confirm not in (0, 90, 80, 70, 50, 20)
        or not 60 <= minutes <= 120
        or seed not in ((0, 1730, 1731) if confirm else (0,))
    ):
        raise ValueError("Invalid minutes, confirmation budget or seed")


def supervise(root, deadline, invoke, commit, *, now=time.time, confirm=0, only_seed=0):
    """Start each arm once. Admit complete groups and always budget for synthetic controls."""
    root.mkdir(parents=True, exist_ok=False)
    full = 300 if confirm == 270 else 100
    state = {
        "deadline": deadline,
        "state": "preparing",
        "completed": {},
        "decisions": {},
        "skipped": [],
        "confirm_budget": confirm,
        "reference_budget": full,
        "only_seed": only_seed,
    }

    def publish():
        save(root / "status.json", state)
        commit()

    def call(seed, action, budget=0, arm=""):
        label = f"{seed}/{budget}M/{arm}" if arm else f"{seed}/prepare"
        state["active"] = label
        publish()
        remaining = deadline - now() - 60
        if remaining <= 0:
            raise subprocess.TimeoutExpired(label, 0)
        t0 = now()
        directory = root / str(seed)
        invoke(directory, seed, action, budget, arm, remaining)
        if arm:
            scores = read(directory / f"{budget}M" / arm / "metrics.json")
            state["completed"][label] = {**scores, "seconds": now() - t0}
            if arm == "Qs" and budget < full:
                state["decisions"][f"{seed}/{budget}M"] = read(
                    directory / f"{budget}M/decision.json"
                )
        if (directory / "reference.json").exists():
            state.setdefault("references", {})[str(seed)] = read(
                directory / "reference.json"
            )
        state.pop("active")
        state["state"] = "running"
        publish()

    def fits(seconds):
        return deadline - now() >= seconds + 135

    def group(seed, budget, arms, estimate, reserve=0):
        if not fits(estimate + reserve):
            state["skipped"].append(
                {"seed": seed, "budget": budget, "arms": list(arms), "reason": "time"}
            )
            return False
        for arm in arms:
            call(seed, "train", budget, arm)
        return True

    def trio(budget, reserve, seed=1729):
        # 132s overhead, ~363s per 100M, one additional Lua test, plus margin.
        if not group(
            seed, budget, ("S", "Q", "Qs"), 3 * (150 + 4 * budget) + 75, reserve
        ):
            return None
        return state["decisions"][f"{seed}/{budget}M"]["advance"]

    try:
        if confirm:
            # The two longer seeds have independent deadlines and directories.
            # Budget for the full five runs, including Lua scoring on every arm.
            for seed in (only_seed,) if only_seed else (1730, 1731):
                expected = 5 * 230 + (2 * full + 3 * confirm) * 3.6
                if not fits(expected + 480):
                    state["skipped"].append({"seed": seed, "reason": "time"})
                    break
                call(seed, "prepare")
                for budget, arms in ((full, ("S", "Q")), (confirm, ("S", "Q", "Qs"))):
                    if not group(seed, budget, arms, len(arms) * (230 + 3.6 * budget)):
                        break
        else:
            call(1729, "prepare")
            ok90 = trio(90, 1100)
            ok80 = trio(80, 1100) if ok90 else None
            group(1729, 100, ("RMS", "Spec"), 1100)
            ok50 = trio(50, 0) if ok80 else None
            group(1729, 100, ("Q64", "Qs64"), 1100)
            if ok50 is not None:
                trio(20 if ok50 else 70, 0)
        state["state"] = "budget_stop" if state["skipped"] else "complete"
    except subprocess.TimeoutExpired:
        state["state"] = "interrupted_at_deadline"
    except Exception as exc:
        state.update(state="failed", error=str(exc))
        raise
    finally:
        publish()
    return state


@app.function(**options, timeout=8700, retries=0)
def run(batch: str, deadline: float, pin: str, confirm: int, seed: int, minutes: int):
    validate_request(minutes, confirm, seed)
    if (
        uuid.UUID(batch).hex != batch
        or not math.isfinite(deadline)
        or deadline > time.time() + minutes * 60
        or sha(Path("stage.json")) != pin
    ):
        raise ValueError("Invalid batch or source pin")
    root = Path("/root/runs") / batch

    def invoke(directory, run_seed, action, budget, arm, remaining):
        copy_start = time.time()
        if action == "prepare" and not Path("/tmp/shards_8k_kestrel_v3").exists():
            shutil.copytree(
                "/shards", "/tmp/shards_8k_kestrel_v3", copy_function=shutil.copyfile
            )
        command = [
            sys.executable,
            "-u",
            "-m",
            "scripts.kestrel_bc",
            action,
            "--root",
            str(directory),
            "--seed",
            str(run_seed),
            "--reference-budget",
            "300" if confirm == 270 else "100",
        ]
        if arm:
            command += ["--arm", arm, "--budget", str(budget)]
        subprocess.run(
            command, timeout=max(0, remaining - (time.time() - copy_start)), check=True
        )

    return supervise(
        root, deadline, invoke, runs.commit, confirm=confirm, only_seed=seed
    )


@app.local_entrypoint()
def main(minutes: int = 115, confirm: int = 0, seed: int = 0):
    validate_request(minutes, confirm, seed)
    pin = preflight()
    batch = uuid.uuid4().hex
    deadline = time.time() + minutes * 60
    save(
        Path(f"launch-{confirm}-{seed}.json") if seed else Path("launch.json"),
        {
            "batch": batch,
            "volume": VOLUME,
            "deadline": deadline,
            "minutes": minutes,
            "confirm": confirm,
            "seed": seed,
            "stage_sha256": pin,
        },
    )
    print(f"Batch {batch} | {minutes} minutes | {VOLUME}/{batch}", flush=True)
    print(
        json.dumps(run.remote(batch, deadline, pin, confirm, seed, minutes), indent=2)
    )


if __name__ == "__main__":
    print("Verified staged files and read-only Modal inputs", preflight())
