"""Modal 1x H100 runner for the saved 300M Loop30 Stage-0 v2 follow-up suite:
  1. Zero-training evaluation: v3 shard contamination audit + 1,200-pair disjoint Lua confirmation
     + 1,200-pair identical-first-lookup pointer stress test + bridge_220k val baseline.
  2. Plasticity Fork A: 4-arm matched zero-CoT reasoning & Lua SFT (`S`, `E384`, `G_adamw`, `G_rail_safe`).
  3. Plasticity Fork B: 6-arm FLOP-matched Loop30 Stage-2 recurrence (`{S, E384, G} x {2-pass 50M, 1-pass 73.6M}`).

Before launching on Modal, generate and Lua-5.4-WASM-verify the local staging bundle once:
    .venv/bin/python -m scripts.modal_loop30_stage0_followup --stage-only

Then run on 1x H100:
    .venv/bin/modal run scripts/modal_loop30_stage0_followup.py
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess
import sys
import time
import uuid
from collections import defaultdict
from pathlib import Path

from shared.evaluation.manifest import digest

SOURCE_BATCH = "5d68ddee79e54c2d910ca4f213d9bfdf"
RUNS_VOL_NAME = "hula-loop30-stage0-screen"
DATA_VOL_NAME = "hula-kestrel-v3-2f623c4b"
STAGING_DIR = Path("tmp/followup_panels")
SFT_FAMILIES = (
    "lua_exec_trace",
    "pointer_chasing_trace",
    "syllogism_multi_template",
    "bool_expr_tree",
)


def stage_local_panels(
    out_dir: Path = STAGING_DIR,
    *,
    pairs_per_family: int = 4000,
    seed: int = 1729,
    ptr_seed: int = 20261231,
) -> dict:
    """Build & Lua-5.4-WASM-verify both 1,200-pair panels and slice the 16K paired SFT file."""
    from tokenizers import Tokenizer

    from shared.spectral_graft.lua_panels import (
        build_lua_1200_confirmation_panel,
        build_pointer_stress_panel,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file("data/lua_sft/tokenizer.json")

    lua1200_pairs, lua1200_meta = build_lua_1200_confirmation_panel(tok, verify_wasm=True)
    lua1200_path = out_dir / "lua_1200_confirmation.json"
    lua1200_path.write_text(json.dumps({"meta": lua1200_meta, "pairs": lua1200_pairs}) + "\n")

    ptr_pairs, ptr_meta = build_pointer_stress_panel(
        tok, pairs_per_cell=100, seed=ptr_seed, verify_wasm=True
    )
    ptr_path = out_dir / "pointer_stress_1200.json"
    ptr_path.write_text(json.dumps({"meta": ptr_meta, "pairs": ptr_pairs}) + "\n")

    # Verify bridge_220k manifest SHA-256 before slicing the deterministic 16K-pair SFT file.
    bridge_dir = Path("data/loop_fuel/bridge_220k")
    manifest = json.loads((bridge_dir / "manifest.json").read_text(encoding="utf-8"))
    train_path = bridge_dir / "train.jsonl"
    val_path = bridge_dir / "val.jsonl"
    if digest(train_path) != manifest["files"]["train.jsonl"]["sha256"]:
        raise ValueError("bridge_220k/train.jsonl SHA-256 mismatch")
    if digest(val_path) != manifest["files"]["val.jsonl"]["sha256"]:
        raise ValueError("bridge_220k/val.jsonl SHA-256 mismatch")

    by_fam: dict[str, list[str]] = defaultdict(list)
    with train_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            fam = row.get("family")
            if fam in SFT_FAMILIES and "a" in row and "b" in row:
                by_fam[fam].append(line)

    rng = random.Random(seed)
    selected_lines: list[str] = []
    for fam in SFT_FAMILIES:
        pool = by_fam[fam]
        if len(pool) < pairs_per_family:
            raise ValueError(f"Insufficient pairs for {fam}: {len(pool)} < {pairs_per_family}")
        rng.shuffle(pool)
        selected_lines.extend(pool[:pairs_per_family])

    sft_slice_path = out_dir / "bridge_sft_16k_pairs.jsonl"
    sft_slice_path.write_text("".join(selected_lines), encoding="utf-8")

    summary = {
        "lua_1200_confirmation": {"path": str(lua1200_path), "sha256": digest(lua1200_path), "meta": lua1200_meta},
        "pointer_stress_1200": {"path": str(ptr_path), "sha256": digest(ptr_path), "meta": {k: v for k, v in ptr_meta.items() if k != "cells"}},
        "bridge_sft_16k_pairs": {
            "path": str(sft_slice_path),
            "sha256": digest(sft_slice_path),
            "lines": len(selected_lines),
            "source_train_sha256": manifest["files"]["train.jsonl"]["sha256"],
        },
        "bridge_val_sha256": manifest["files"]["val.jsonl"]["sha256"],
    }
    (out_dir / "staging_manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


# Only import Modal and construct the Modal App when invoked via Modal (or not --stage-only).
if "--stage-only" not in sys.argv:
    import modal

    from scripts.modal_mantis import gpu_options, training_image

    app = modal.App("hula-loop30-stage0-followup")
    data_vol = modal.Volume.from_name(DATA_VOL_NAME)
    runs_vol = modal.Volume.from_name(RUNS_VOL_NAME, version=2)

    img = training_image("loop30", "9.0")
    for rel in (
        "scripts/loop30_stage0_worker.py",
        "scripts/loop30_stage0_followup_worker.py",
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

    def _stage_local_data_and_lua600() -> Path:
        dest = Path("/tmp/shards_8k_kestrel_v3")
        if not dest.exists():
            shutil.copytree("/shards", dest, copy_function=shutil.copyfile)
        lua600_out = Path("/tmp/lua600.json")
        if not lua600_out.exists():
            from scripts.stage_kestrel_bc import lua_inputs

            lua600_out.write_text(json.dumps(lua_inputs()))
        return lua600_out

    @app.function(**opts, timeout=5400, retries=0)
    def run_followup(
        run_id: str,
        source_batch: str = SOURCE_BATCH,
        phases: list[str] | None = None,
        sft_pairs_per_family: int = 4000,
        sft_lr: float = 1e-4,
        stage2_tokens_2pass: int = 50_000_000,
        minutes_limit: int = 85,
    ):
        phase_list = phases or ["eval-raw", "sft", "stage2"]
        source_root = Path("/root/runs") / source_batch
        out_root = Path("/root/runs") / f"followup_{run_id}"
        out_root.mkdir(parents=True, exist_ok=False)

        started = time.time()
        deadline = started + minutes_limit * 60
        state: dict = {
            "run_id": run_id,
            "source_batch": source_batch,
            "phases": phase_list,
            "status": "running",
            "completed": {},
        }

        def publish(status: str, active: str | None = None):
            state.update(status=status, active=active, elapsed_s=round(time.time() - started, 1))
            (out_root / "status.json").write_text(json.dumps(state, indent=2) + "\n")
            runs_vol.commit()

        def invoke(cmd: list[str], label: str):
            remaining = deadline - time.time() - 60
            if remaining <= 30:
                raise TimeoutError(f"Insufficient time remaining for {label}")
            t0 = time.time()
            subprocess.run(
                [sys.executable, "-u", "-m", "scripts.loop30_stage0_followup_worker", *cmd],
                check=True,
                timeout=remaining,
            )
            state["completed"][label] = round(time.time() - t0, 1)

        try:
            publish("running", "stage_data")
            lua600_path = _stage_local_data_and_lua600()
            common = [
                "--source-root",
                str(source_root),
                "--out-root",
                str(out_root),
                "--data",
                "/tmp/shards_8k_kestrel_v3",
                "--lua600",
                str(lua600_path),
                "--lua1200",
                "/root/tmp/followup_panels/lua_1200_confirmation.json",
                "--ptr-stress",
                "/root/tmp/followup_panels/pointer_stress_1200.json",
                "--bridge-train",
                "/root/tmp/followup_panels/bridge_sft_16k_pairs.jsonl",
                "--bridge-val",
                "/root/data/loop_fuel/bridge_220k/val.jsonl",
            ]

            if "eval-raw" in phase_list:
                publish("running", "eval-raw")
                invoke(["eval-raw", *common], "eval-raw")
                state["eval_raw_summary"] = json.loads((out_root / "eval_raw/summary.json").read_text())
                runs_vol.commit()

            if "sft" in phase_list:
                publish("running", "sft")
                invoke(
                    [
                        "sft",
                        *common,
                        "--sft-pairs-per-family",
                        str(sft_pairs_per_family),
                        "--sft-lr",
                        str(sft_lr),
                    ],
                    "sft",
                )
                state["sft_summary"] = json.loads((out_root / "sft_fork/summary.json").read_text())
                runs_vol.commit()

            if "stage2" in phase_list:
                publish("running", "stage2")
                invoke(
                    [
                        "stage2",
                        *common,
                        "--stage2-tokens-2pass",
                        str(stage2_tokens_2pass),
                    ],
                    "stage2",
                )
                state["stage2_summary"] = json.loads((out_root / "stage2_fork/summary.json").read_text())
                runs_vol.commit()

            publish("complete")
        except Exception as exc:
            state["error"] = str(exc)
            publish("failed", state.get("active"))
            raise
        return {
            "run_id": run_id,
            "out_dir": f"{RUNS_VOL_NAME}/followup_{run_id}",
            "status": state["status"],
            "elapsed_s": state["elapsed_s"],
            "completed": state["completed"],
        }

    @app.local_entrypoint()
    def main(
        phases: str = "eval-raw,sft,stage2",
        sft_pairs_per_family: int = 4000,
        sft_lr: float = 1e-4,
        stage2_tokens_2pass: int = 50_000_000,
        minutes_limit: int = 85,
    ):
        phase_list = [p.strip() for p in phases.split(",") if p.strip()]
        run_id = uuid.uuid4().hex[:12]
        print(
            f"Launching 1x H100 Loop30 300M Follow-Up | {RUNS_VOL_NAME}/followup_{run_id} | phases={phase_list}",
            flush=True,
        )
        res = run_followup.remote(
            run_id=run_id,
            phases=phase_list,
            sft_pairs_per_family=sft_pairs_per_family,
            sft_lr=sft_lr,
            stage2_tokens_2pass=stage2_tokens_2pass,
            minutes_limit=minutes_limit,
        )
        print("Follow-up finished:", json.dumps(res, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Stage local WASM-verified panels for Modal follow-up")
    ap.add_argument("--stage-only", action="store_true")
    ap.add_argument("--pairs-per-family", type=int, default=4000)
    args = ap.parse_args()
    if args.stage_only:
        res = stage_local_panels(pairs_per_family=args.pairs_per_family)
        print(json.dumps(res, indent=2))
