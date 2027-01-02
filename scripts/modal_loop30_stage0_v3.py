"""Modal 1x H100 runner for Loop30 Stage-0 v3 Phase 1 (8-arm 100M mechanism + compiler screen)
and Phase 2 (3-arm 300M fresh-seed 1730 confirmation of the G_v3 winner).

Usage:
  # Phase 1 (~55 min on 1x H100, cached donor bundles, 8 arms x 100M + 250-step SFT probes)
  .venv/bin/modal run scripts/modal_loop30_stage0_v3.py --phase phase1

  # Phase 2 (~48 min on 1x H100, fresh seed 1730, S_rsmuon vs G_v2_wide vs G_v3_best @ 300M + 500-step SFT)
  .venv/bin/modal run scripts/modal_loop30_stage0_v3.py --phase phase2 \
      --v3-rank 128 --v3-readout-mode dual_tied --v3-attn-mode multi_horizon_induction \
      --v3-n-proto 512 --v3-rail-freeze-steps -1
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

import modal

from scripts.modal_mantis import gpu_options, training_image

BUNDLE_TAG = "hula_anchors_v1_g8_r384_t192"
DONOR_VOL_NAME = "hula-stage0-donor-bundles"
RUNS_VOL_NAME = "hula-loop30-stage0-screen"
DATA_VOL_NAME = "hula-kestrel-v3-2f623c4b"

PHASE1_ARMS = (
    "G_v2_wide",
    "G_same_tok_shuf",
    "G_lin_interp",
    "G_unfreeze_20m",
    "G_r128_dual",
    "G_r160_shared",
    "G_v3_attn_induct",
    "E512_dual_emb",
)
PHASE2_ARMS = ("S_rsmuon", "G_v2_wide", "G_v3_best")

app = modal.App("hula-loop30-stage0-v3")
data_vol = modal.Volume.from_name(DATA_VOL_NAME)
bundle_vol = modal.Volume.from_name(DONOR_VOL_NAME, version=2)
runs_vol = modal.Volume.from_name(RUNS_VOL_NAME, version=2)

img = training_image("loop30", "9.0")
for rel in (
    "scripts/loop30_stage0_worker.py",
    "scripts/loop30_stage0_followup_worker.py",
    "scripts/loop30_stage0_v3_worker.py",
    "scripts/audit_loop30_transfer.py",
    "scripts/stage_kestrel_bc.py",
    "scripts/verify_lua_exec_wasm.py",
    "scripts/prepare_trapdoor_data.py",
    "scripts/prepare_icot_data.py",
    "scripts/loop_fuel/__init__.py",
    "scripts/loop_fuel/lua.py",
    "scripts/loop_fuel/schema.py",
    "scripts/loop_fuel/structure.py",
    "data/loop_fuel/lua_eval_v1/eval/val_pairs.jsonl",
    "data/loop_fuel/bridge_220k/val.jsonl",
    "docs/audits/kestrel25_spectral_v1_init.json",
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
            "diagnostics",
            "hula_anchors",
            "initialization",
            "lua_panels",
            "pilot",
            "prontoqa",
            "rail_safe_muon",
            "recipient_eval",
            "rules",
            "stage0_loop30",
        )
    ),
    "tmp/followup_panels/lua_1200_confirmation.json",
    "tmp/followup_panels/pointer_stress_1200.json",
    "tmp/followup_panels/bridge_sft_16k_pairs.jsonl",
    "tmp/followup_panels/staging_manifest.json",
):
    img = img.add_local_file(rel, f"/root/{rel}")

opts = gpu_options(img, "H100!", data_vol, runs_vol)
opts["volumes"]["/bundles"] = bundle_vol.with_mount_options(read_only=True)


def _stage_local_data_and_lua600() -> Path:
    dest = Path("/tmp/shards_8k_kestrel_v3")
    if not dest.exists():
        shutil.copytree("/shards", dest, copy_function=shutil.copyfile)
    lua600_out = Path("/tmp/lua600.json")
    if not lua600_out.exists():
        from scripts.stage_kestrel_bc import lua_inputs

        lua600_out.write_text(json.dumps(lua_inputs()))
    return lua600_out


@app.function(**opts, timeout=6600, retries=0)
def run_v3_screen(
    run_id: str,
    phase: str,
    seed: int,
    budget_m: int,
    arms: list[str],
    sft_steps: int,
    v3_rank: int = 128,
    v3_readout_mode: str = "dual_tied",
    v3_attn_mode: str = "multi_horizon_induction",
    v3_n_proto: int = 512,
    v3_rail_freeze_steps: int = -1,
    minutes_limit: int = 105,
):
    root = Path("/root/runs") / f"v3_{phase}_{run_id}"
    root.mkdir(parents=True, exist_ok=False)
    started = time.time()
    deadline = started + minutes_limit * 60
    state: dict = {
        "run_id": run_id,
        "phase": phase,
        "seed": seed,
        "budget_m": budget_m,
        "arms": arms,
        "sft_steps": sft_steps,
        "v3_recipe": {
            "rank": v3_rank,
            "readout_mode": v3_readout_mode,
            "attn_mode": v3_attn_mode,
            "n_proto": v3_n_proto,
            "rail_freeze_steps": None if v3_rail_freeze_steps < 0 else v3_rail_freeze_steps,
        },
        "status": "running",
        "completed": {},
    }

    def publish(status: str, active: str | None = None):
        state.update(status=status, active=active, elapsed_s=round(time.time() - started, 1))
        (root / "status.json").write_text(json.dumps(state, indent=2) + "\n")
        runs_vol.commit()

    def invoke(cmd: list[str], label: str):
        remaining = deadline - time.time() - 60
        if remaining <= 30:
            raise TimeoutError(f"Insufficient time remaining for {label}")
        t0 = time.time()
        subprocess.run(
            [sys.executable, "-u", "-m", "scripts.loop30_stage0_v3_worker", *cmd],
            check=True,
            timeout=remaining,
        )
        state["completed"][label] = round(time.time() - t0, 1)

    try:
        publish("running", "stage_data")
        lua600_path = _stage_local_data_and_lua600()
        bundles = f"/bundles/{BUNDLE_TAG}"

        publish("running", "prepare")
        invoke(
            [
                "prepare",
                "--root",
                str(root),
                "--bundles",
                bundles,
                "--data",
                "/tmp/shards_8k_kestrel_v3",
                "--phase",
                phase,
                "--seed",
                str(seed),
                "--budget",
                str(budget_m),
                "--v3-rank",
                str(v3_rank),
                "--v3-readout-mode",
                v3_readout_mode,
                "--v3-attn-mode",
                v3_attn_mode,
                "--v3-n-proto",
                str(v3_n_proto),
                "--v3-rail-freeze-steps",
                str(v3_rail_freeze_steps),
                "--arms",
                *arms,
            ],
            "prepare",
        )
        runs_vol.commit()

        for arm in arms:
            publish("running", arm)
            invoke(
                [
                    "train",
                    "--root",
                    str(root),
                    "--data",
                    "/tmp/shards_8k_kestrel_v3",
                    "--lua600",
                    str(lua600_path),
                    "--arm",
                    arm,
                    "--sft-steps",
                    str(sft_steps),
                ],
                arm,
            )
            runs_vol.commit()

        publish("running", "compare")
        invoke(["compare", "--root", str(root)], "compare")
        state["comparison"] = json.loads((root / "comparison.json").read_text())
        publish("complete")
    except Exception as exc:
        state["error"] = str(exc)
        publish("failed", state.get("active"))
        raise
    return {
        "run_id": run_id,
        "out_dir": f"{RUNS_VOL_NAME}/v3_{phase}_{run_id}",
        "status": state["status"],
        "elapsed_s": state["elapsed_s"],
        "completed": state["completed"],
    }


@app.local_entrypoint()
def main(
    phase: str = "phase1",
    seed: int = -1,
    budget_m: int = -1,
    sft_steps: int = -1,
    v3_rank: int = 128,
    v3_readout_mode: str = "dual_tied",
    v3_attn_mode: str = "multi_horizon_induction",
    v3_n_proto: int = 512,
    v3_rail_freeze_steps: int = -1,
):
    if phase == "phase1":
        arms = list(PHASE1_ARMS)
        seed_use = 1729 if seed < 0 else seed
        budget_use = 100 if budget_m < 0 else budget_m
        sft_use = 250 if sft_steps < 0 else sft_steps
    elif phase == "phase2":
        arms = list(PHASE2_ARMS)
        seed_use = 1730 if seed < 0 else seed
        budget_use = 300 if budget_m < 0 else budget_m
        sft_use = 500 if sft_steps < 0 else sft_steps
    else:
        raise ValueError(f"Unknown phase={phase!r}")

    run_id = uuid.uuid4().hex[:12]
    print(
        f"Launching 1x H100 Loop30 Stage-0 v3 {phase} | {RUNS_VOL_NAME}/v3_{phase}_{run_id} | "
        f"seed={seed_use} budget={budget_use}M sft_steps={sft_use} arms={arms}",
        flush=True,
    )
    res = run_v3_screen.remote(
        run_id=run_id,
        phase=phase,
        seed=seed_use,
        budget_m=budget_use,
        arms=arms,
        sft_steps=sft_use,
        v3_rank=v3_rank,
        v3_readout_mode=v3_readout_mode,
        v3_attn_mode=v3_attn_mode,
        v3_n_proto=v3_n_proto,
        v3_rail_freeze_steps=v3_rail_freeze_steps,
    )
    print("Finished:", json.dumps(res, indent=2))
