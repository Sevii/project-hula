#!/usr/bin/env python3
"""Run Experiment 6B: Stage 1.5 200M-token WSD Cooldown from `trapdoor24_1B/ckpt_stable.pt` mixing
35% `loop_fuel_2048` into the cooldown, then Stage 2 Path A (`10,000` steps) + full §7 scoring.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.trapdoor24.config import Trapdoor24TrainConfig
from models.trapdoor24.train import REASONING_DOMAINS, run_training


def main() -> None:
    projects = Path.home() / "Projects"
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--stable-ckpt",
        type=Path,
        default=Path("runs/trapdoor24/trapdoor24_1B/ckpt_stable.pt"),
    )
    ap.add_argument(
        "--data-dir",
        type=Path,
        default=projects / "hula_shards/shards_8k",
    )
    ap.add_argument("--run-name", type=str, default="trapdoor24_1B_exp6b_wsd_cooldown")
    ap.add_argument("--runs-dir", type=Path, default=Path("runs/trapdoor24"))
    ap.add_argument("--kernels", choices=("torch", "custom"), default="custom")
    ap.add_argument("--seed", type=int, default=20261226)
    args = ap.parse_args()

    # Register `loop_fuel` as a reasoning domain so answer tokens receive Trapdoor's 6.0x role weight!
    REASONING_DOMAINS.add("loop_fuel")

    cfg = Trapdoor24TrainConfig.for_stage("trapdoor24", pilot_scale=1.0)
    cfg.run_name = args.run_name
    cfg.runs_dir = str(args.runs_dir)
    cfg.data_dir = str(args.data_dir)
    cfg.optimizer = "muon"
    cfg.core_lr_mult = 0.7
    cfg.seed = args.seed
    cfg.resume_from = str(args.stable_ckpt)
    if args.kernels == "custom":
        cfg.kernels.overrides.update(
            {
                "trapdoor_sinkhorn": "custom",
                "trapdoor_mhc_scatter_combine": "custom",
                "trapdoor_mhc_mix_writeback": "custom",
                "trapdoor_moe_decode": "custom",
            }
        )

    # Ensure `loop_fuel` is present in domain_weights (0.0 pre-cooldown) and 35% during the 800M->1B cooldown!
    cfg.domain_weights = {
        **cfg.domain_weights,
        "loop_fuel": 0.01,
    }
    cfg.cooldown_domain_weights = {
        "loop_fuel": 0.35,
        "prose": 0.19,
        "code": 0.14,
        "lua_oss": 0.08,
        "lua_exec_pairs": 0.08,
        "lua_exec": 0.06,
        "synth": 0.05,
        "science": 0.03,
        "prontoqa": 0.02,
    }
    print(
        json.dumps(
            {
                "experiment": "6B_stage15_wsd_cooldown",
                "resume_from": cfg.resume_from,
                "cooldown_domain_weights": cfg.cooldown_domain_weights,
                "run_name": cfg.run_name,
            },
            indent=2,
        ),
        flush=True,
    )
    run_training(cfg)


if __name__ == "__main__":
    main()
