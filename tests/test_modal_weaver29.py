"""CPU unit tests for Weaver-29M Modal H100 preparation and nextgen_1b_v1 config."""

from __future__ import annotations

import scripts.modal_weaver29 as modal_w29
import scripts.stage_nextgen_data as stage_ng
from models.weaver29.config import WEAVER29_EXACT_PARAMS
from models.weaver29.train import parse_args


def test_weaver29_modal_volume_matches_staged_nextgen():
    assert modal_w29.DATA_VOLUME == stage_ng.DATA_VOLUME == "hula-nextgen-v1-97093144"
    assert modal_w29.RUNS_VOLUME == "hula-weaver29-runs"
    assert modal_w29.LOCAL_SHARDS_DIR == "/tmp/shards_8k_nextgen_v1"


def test_weaver29_modal_1b_config_and_schedule():
    extra = modal_w29._train_extra_args(pretrain_v2=True, ckpt_c12_only=False)
    cfg = parse_args(
        [
            "--stage",
            "1b",
            "--run-name",
            modal_w29.RUN_1B,
            "--data-dir",
            modal_w29.LOCAL_SHARDS_DIR,
            "--micro-batch-size",
            "4",
            "--no-grad-ckpt",
            "--kernels",
            "custom",
            *extra,
        ]
    )
    assert cfg.model.expected_param_count() == WEAVER29_EXACT_PARAMS == 28_344_556
    assert cfg.model.use_ctc_bridge is False
    assert cfg.data_recipe == "nextgen_1b_v1"
    assert cfg.data_dir == "/tmp/shards_8k_nextgen_v1"
    assert cfg.total_tokens == 1_000_000_000
    assert cfg.micro_batch_size == 4
    assert cfg.ckpt_c12_only is False
    assert cfg.save_pre_growth_ckpt is True
    assert cfg.mask_all_eos_transitions is True
    assert cfg.zero_center_balance_bias is True
    assert cfg.horizon_scaled_ema is True
    assert cfg.retry_nonfinite is True
    assert len(cfg.domain_weights) == 17
    assert len(cfg.cooldown_domain_weights) == 17

    sched = cfg.build_depth_schedule()
    assert len(sched) == 19_837
    assert sched.pre_growth_step == 10_682
    assert sched.cooldown_step == 16_786
    assert cfg.depth_triple == (6, 9, 12)
    assert len(cfg.kernels.overrides) == 10
    assert "weaver_tape_attn" in cfg.kernels.overrides
    assert "weaver_fsq_quant" in cfg.kernels.overrides
    assert "trapdoor_sinkhorn" in cfg.kernels.overrides
