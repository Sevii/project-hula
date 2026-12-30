"""Modal H100 runner for reusable multi-donor capture + Loop30 Stage-1 100M Stage-0 screen.

Workflow (two cleanly decoupled steps):
  1. Capture & cache reusable external base donor PCA bundles once (~2-3 min on 1 H100):
       .venv/bin/modal run scripts/modal_loop30_stage0.py --mode capture
  2. Run CPU preflight check (verifies data manifest, Step-0 BPB drop, and weight hashes):
       .venv/bin/modal run scripts/modal_loop30_stage0.py --mode check
  3. Launch the matched 100M 6-arm Loop30 H100 screen (~25-35 min on 1 H100):
       .venv/bin/modal run --detach scripts/modal_loop30_stage0.py --mode train

No paid GPU jobs are launched on import or without explicitly running this script.
"""

from __future__ import annotations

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

# Pinned ungated native-transformers external donors across 3 distinct labs & architectures.
EXTERNAL_DONORS = [
    {
        "key": "smollm3_3b_base",
        "repo": "HuggingFaceTB/SmolLM3-3B-Base",
        "revision": None,
        "family": "NoPE+RoPE Dense 3B Base",
    },
    {
        "key": "gemma4_e2b_base",
        "repo": "google/gemma-4-E2B",
        "revision": "433813a669639fd7eaa83155828e9000ed357d53",
        "family": "Gemma4 SWA+Global 2B Base",
    },
    {
        "key": "qwen35_4b",
        "repo": "Qwen/Qwen3.5-4B",
        "revision": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
        "family": "GatedDeltaNet+RoPE 4B",
    },
]

BUNDLE_TAG = "hula_anchors_v1_g8_r384_t192"
DONOR_VOL_NAME = "hula-stage0-donor-bundles"
RUNS_VOL_NAME = "hula-loop30-stage0-screen"
DATA_VOL_NAME = "hula-kestrel-v3-2f623c4b"
DEFAULT_ARMS = ("S_adamw", "E_adamw", "G_adamw", "S_rsmuon", "G_rsmuon", "Gs_rsmuon")
V2_ARMS = ("S_rsmuon", "E384_rsmuon", "G_v2_rsmuon", "G_v2_wide_rsmuon", "Gs_v2_wide_rsmuon")
V2_300M_ARMS = ("S_rsmuon", "E384_rsmuon", "G_v2_wide_rsmuon")

app = modal.App("hula-loop30-stage0-screen")
data_vol = modal.Volume.from_name(DATA_VOL_NAME)
bundle_vol = modal.Volume.from_name(DONOR_VOL_NAME, create_if_missing=True, version=2)
runs_vol = modal.Volume.from_name(RUNS_VOL_NAME, create_if_missing=True, version=2)

# Lean training image reusing Hula's standard uv_sync image + Loop30 & Stage-0 helpers.
train_img = training_image("loop30", "9.0")
for rel in (
    "scripts/loop30_stage0_worker.py",
    "scripts/stage_kestrel_bc.py",
    "data/loop_fuel/lua_eval_v1/eval/val_pairs.jsonl",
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
            "pilot",
            "prontoqa",
            "rail_safe_muon",
            "recipient_eval",
            "rules",
            "stage0_loop30",
        )
    ),
):
    train_img = train_img.add_local_file(rel, f"/root/{rel}")

# Dedicated donor-capture image with latest transformers + accelerate + safetensors.
capture_img = (
    modal.Image.from_registry("nvidia/cuda:13.2.0-devel-ubuntu24.04", add_python="3.12")
    .entrypoint([])
    .pip_install(
        "torch",
        "numpy",
        "tokenizers>=0.20.0,<0.23.0",
        "huggingface_hub>=0.26.0",
        "transformers>=5.0.0",
        "safetensors",
        "accelerate",
        "sentencepiece",
    )
    .env(
        {
            "HF_XET_HIGH_PERFORMANCE": "1",
            "HF_HUB_DISABLE_PROGRESS_BARS": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "TRANSFORMERS_NO_TORCHVISION": "1",
        }
    )
    .workdir("/root")
)
for rel in (
    "scripts/modal_mantis.py",
    "data/lua_sft/tokenizer.json",
    "models/__init__.py",
    "models/loop30/__init__.py",
    "models/loop30/config.py",
    "models/loop30/model.py",
    "shared/__init__.py",
    "shared/blocks.py",
    "shared/model_api.py",
    "shared/provenance.py",
    "shared/optim.py",
    "shared/muon.py",
    "shared/spectral_graft/__init__.py",
    "shared/spectral_graft/hula_anchors.py",
    "shared/spectral_graft/stage0_loop30.py",
    "shared/spectral_graft/diagnostics.py",
    "shared/spectral_graft/rail_safe_muon.py",
):
    capture_img = capture_img.add_local_file(rel, f"/root/{rel}")
capture_img = capture_img.add_local_dir(
    "shared/kernels",
    "/root/shared/kernels",
    ignore=lambda p: p.suffix not in {".py"} or "tests" in p.parts,
)
capture_img = capture_img.add_local_dir(
    "models/loop30/kernels",
    "/root/models/loop30/kernels",
    ignore=lambda p: p.suffix not in {".py"} or "tests" in p.parts,
)

train_opts = gpu_options(train_img, "H100!", data_vol, runs_vol)
train_opts["volumes"]["/bundles"] = bundle_vol.with_mount_options(read_only=True)


def _stage_local_data_and_lua() -> Path:
    dest = Path("/tmp/shards_8k_kestrel_v3")
    if not dest.exists():
        shutil.copytree("/shards", dest, copy_function=shutil.copyfile)
    lua_out = Path("/tmp/lua.json")
    if not lua_out.exists():
        from scripts.stage_kestrel_bc import lua_inputs

        lua_out.write_text(json.dumps(lua_inputs()))
    return lua_out


@app.function(
    image=capture_img,
    gpu="H100!",
    cpu=4,
    memory=32768,
    max_containers=1,
    single_use_containers=True,
    volumes={"/bundles": bundle_vol},
    timeout=1800,
    retries=0,
)
def capture_donors(r_fit: int = 384, rank: int = 96, max_anchor_tokens: int = 192, bundle_tag: str = BUNDLE_TAG):
    """Capture external base donors once on 1 H100, cache compact .npz bundles, and verify Step-0 BPB."""
    sys.modules["kernels"] = None
    import numpy as np
    import torch
    from tokenizers import Tokenizer

    from models.loop30.config import Loop30ModelConfig
    from shared.spectral_graft.hula_anchors import anchor_suite_sha256, get_hula_anchors
    from shared.spectral_graft.stage0_loop30 import (
        build_fitwide_consensus,
        capture_hf_donor,
        compile_loop30_stage0,
        evaluate_step0_passages,
    )

    device = torch.device("cuda")
    tok = Tokenizer.from_file("/root/data/lua_sft/tokenizer.json")
    tagged = get_hula_anchors()
    anchor_texts = [txt for _, txt in tagged]
    t_ids_list = [tok.encode(txt, add_special_tokens=False).ids[:max_anchor_tokens] for txt in anchor_texts]
    # Re-decode truncated anchor texts so donor tokenization spans match truncated Hula token spans cleanly.
    trunc_texts = [tok.decode(ids, skip_special_tokens=False) for ids in t_ids_list]
    t_ids_list = [tok.encode(txt, add_special_tokens=False).ids for txt in trunc_texts]

    val_idx = set(range(5, len(t_ids_list), 7))
    fit_mask = np.concatenate(
        [np.full(len(t_ids_list[i]), i not in val_idx, dtype=bool) for i in range(len(t_ids_list))]
    )
    sink_free = np.concatenate([np.arange(len(ids)) >= 1 for ids in t_ids_list])
    fit_sf = fit_mask & sink_free

    out_dir = Path("/bundles") / bundle_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    n_layers = 8

    captured = {}
    manifest_donors = []
    t0 = time.time()
    for spec in EXTERNAL_DONORS:
        key = spec["key"]
        cpath = out_dir / f"{key}.npz"
        t_d = time.time()
        print(f"Capturing {key} ({spec['repo']})...", flush=True)
        bundle = capture_hf_donor(
            spec["repo"],
            trunc_texts,
            tok,
            fit_sf,
            fit_mask,
            n_grid=n_layers,
            r_fit=r_fit,
            device=device,
            revision=spec["revision"],
            cache_path=cpath,
            purge_hf_cache=True,  # Ephemeral Modal container disk hygiene only
        )
        captured[key] = bundle
        manifest_donors.append(
            {
                "key": key,
                "repo": spec["repo"],
                "revision": spec["revision"],
                "family": spec["family"],
                "file": cpath.name,
                "d_model": bundle["d_model"],
                "n_layers_raw": bundle["n_layers_raw"],
                "lg_cos": round(bundle["lg_cos"], 5),
                "vocab_stats": bundle["vocab_stats"],
                "seconds": round(time.time() - t_d, 1),
            }
        )
        bundle_vol.commit()
        print(f"  Captured {key} in {time.time() - t_d:.1f}s | vocab={bundle['vocab_stats']}", flush=True)

    # Verify Step-0 compilation & BPB drop immediately on the captured external consensus!
    donor_keys = [d["key"] for d in manifest_donors]
    cons = build_fitwide_consensus(donor_keys, captured, t_ids_list, n_layers, r_fit, rank, device)
    cfg = Loop30ModelConfig(mode="one_pass", max_seq_len=2048, intra_doc_mask=True)
    model, layout, lms = compile_loop30_stage0(cfg, cons, t_ids_list, rank=rank, device=device, readout_mode="dual_tied")
    val_list = sorted(val_idx)
    val_fp32 = evaluate_step0_passages(model, t_ids_list, val_list, tok, device)
    val_bf16 = evaluate_step0_passages(model.to(torch.bfloat16), t_ids_list, val_list, tok, device)

    manifest = {
        "bundle_tag": bundle_tag,
        "anchor_suite_sha256": anchor_suite_sha256(),
        "n_anchors": len(t_ids_list),
        "n_tokens": int(sum(len(x) for x in t_ids_list)),
        "max_anchor_tokens": max_anchor_tokens,
        "t_ids_list": t_ids_list,
        "n_layers": n_layers,
        "r_fit": r_fit,
        "verify_rank": rank,
        "shared_var_pct": cons["shared_var_pct"],
        "ceiling_ppl": cons["ceiling_ppl"],
        "ceiling_shared_ppl": cons["ceiling_shared_ppl"],
        "step0_val_fp32": val_fp32,
        "step0_val_bf16": val_bf16,
        "layer_metrics": lms,
        "donors": manifest_donors,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_dir / "donors_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    bundle_vol.commit()
    print(json.dumps(manifest, indent=2), flush=True)
    return manifest


@app.function(
    image=train_img,
    cpu=4,
    memory=16384,
    volumes={
        "/shards": data_vol.with_mount_options(read_only=True),
        "/bundles": bundle_vol.with_mount_options(read_only=True),
    },
    timeout=900,
    retries=0,
)
def cpu_check(
    bundle_tag: str = BUNDLE_TAG,
    rank: int = 96,
    r_fit: int = 384,
    readout_mode: str = "dual_tied",
    seed: int = 1729,
    arms: list[str] | None = None,
):
    """Cheap CPU preflight verifying data hashes, Step-0 BPB drop, and weight digests."""
    _stage_local_data_and_lua()
    arm_list = arms or list(DEFAULT_ARMS)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(
            [
                sys.executable,
                "-u",
                "-m",
                "scripts.loop30_stage0_worker",
                "cpu-check",
                "--root",
                str(root),
                "--bundles",
                f"/bundles/{bundle_tag}",
                "--rank",
                str(rank),
                "--r-fit",
                str(r_fit),
                "--readout-mode",
                readout_mode,
                "--seed",
                str(seed),
                "--arms",
                *arm_list,
            ],
            check=True,
        )
        return json.loads((root / "init/manifest.json").read_text())


@app.function(**train_opts, timeout=6300, retries=0)
def run_screen(
    batch: str,
    bundle_tag: str = BUNDLE_TAG,
    rank: int = 96,
    r_fit: int = 384,
    readout_mode: str = "dual_tied",
    seed: int = 1729,
    budget_m: int = 100,
    arms: list[str] | None = None,
    rail_freeze_steps: int | None = None,
    minutes_limit: int = 95,
):
    """Execute the complete matched Loop30 Stage-1 100M screen sequentially on one H100."""
    if uuid.UUID(batch).hex != batch:
        raise ValueError("Invalid batch ID")
    arm_list = arms or list(DEFAULT_ARMS)
    root = Path("/root/runs") / batch
    root.mkdir(parents=True, exist_ok=False)
    started = time.time()
    deadline = started + minutes_limit * 60
    state: dict = {
        "batch": batch,
        "bundle_tag": bundle_tag,
        "rank": rank,
        "r_fit": r_fit,
        "readout_mode": readout_mode,
        "seed": seed,
        "budget_m": budget_m,
        "arms": arm_list,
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
        subprocess.run([sys.executable, "-u", "-m", "scripts.loop30_stage0_worker", *cmd], check=True, timeout=remaining)
        state["completed"][label] = round(time.time() - t0, 1)

    try:
        publish("running", "stage_data")
        lua_path = _stage_local_data_and_lua()

        publish("running", "prepare")
        invoke(
            [
                "prepare",
                "--root",
                str(root),
                "--bundles",
                f"/bundles/{bundle_tag}",
                "--rank",
                str(rank),
                "--r-fit",
                str(r_fit),
                "--readout-mode",
                readout_mode,
                "--seed",
                str(seed),
                "--budget",
                str(budget_m),
                "--arms",
                *arm_list,
            ],
            "prepare",
        )
        runs_vol.commit()

        for arm in arm_list:
            publish("running", arm)
            train_cmd = [
                "train",
                "--root",
                str(root),
                "--data",
                "/tmp/shards_8k_kestrel_v3",
                "--lua",
                str(lua_path),
                "--arm",
                arm,
            ]
            if rail_freeze_steps is not None:
                train_cmd.extend(["--rail-freeze-steps", str(rail_freeze_steps)])
            invoke(train_cmd, arm)
            runs_vol.commit()

        publish("running", "compare")
        invoke(["compare", "--root", str(root)], "compare")
        state["comparison"] = json.loads((root / "comparison.json").read_text())
        publish("complete")
    except Exception as exc:
        state["error"] = str(exc)
        publish("failed", state.get("active"))
        raise
    return state


@app.local_entrypoint()
def main(
    mode: str = "check",
    bundle_tag: str = BUNDLE_TAG,
    rank: int = 96,
    r_fit: int = 384,
    readout_mode: str = "dual_tied",
    seed: int = 1729,
    budget_m: int = 100,
    arms: str = ",".join(DEFAULT_ARMS),
    preset: str = "",
    rail_freeze_steps: int = -1,
    minutes_limit: int = 95,
):
    if preset == "v2":
        arm_list = list(V2_ARMS)
    elif preset == "v2_300m":
        arm_list = list(V2_300M_ARMS)
        budget_m = 300
    else:
        arm_list = [a.strip() for a in arms.split(",") if a.strip()]
    rfs = None if rail_freeze_steps < 0 else int(rail_freeze_steps)
    if mode == "capture":
        res = capture_donors.remote(r_fit=r_fit, rank=rank, bundle_tag=bundle_tag)
        print("Capture complete:", json.dumps(res, indent=2))
    elif mode == "check":
        res = cpu_check.remote(
            bundle_tag=bundle_tag,
            rank=rank,
            r_fit=r_fit,
            readout_mode=readout_mode,
            seed=seed,
            arms=arm_list,
        )
        print("CPU preflight verified:", json.dumps(res["step0"], indent=2))
    elif mode == "train":
        batch = uuid.uuid4().hex
        print(f"Launching 1x H100 Loop30 Stage-0 screen | {RUNS_VOL_NAME}/{batch} | arms={arm_list}", flush=True)
        res = run_screen.remote(
            batch=batch,
            bundle_tag=bundle_tag,
            rank=rank,
            r_fit=r_fit,
            readout_mode=readout_mode,
            seed=seed,
            budget_m=budget_m,
            arms=arm_list,
            rail_freeze_steps=rfs,
            minutes_limit=minutes_limit,
        )
        print("Screen finished:", res.get("status"), f"{RUNS_VOL_NAME}/{batch}")
    else:
        raise ValueError(f"Unknown mode={mode!r}; expected 'capture', 'check', or 'train'")
