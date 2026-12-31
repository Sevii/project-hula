"""CPU unit tests for Firefly-27M Modal H100 preparation and nextgen_1b_v1 staging config."""

from __future__ import annotations

import inspect

import scripts.modal_firefly27 as modal_ff
import scripts.modal_kestrel50 as modal_k50
import scripts.modal_mantis as modal_mantis
import scripts.stage_nextgen_data as stage_ng
from models.firefly27.config import FIREFLY27_EXACT_PARAMS
from models.firefly27.train import parse_args


def test_stage_nextgen_data_constants_match_plan():
    assert stage_ng.MANIFEST == "97093144932edf69b9050c823ce53a6c81234c9a3062b0f2e51eee80fdc10b17"
    assert stage_ng.DATA_VOLUME == "hula-nextgen-v1-97093144"
    assert modal_ff.DATA_VOLUME == stage_ng.DATA_VOLUME
    assert stage_ng.TOKENIZER_PATH.is_file()


def test_firefly27_modal_1b_config_and_schedule():
    extra = modal_ff._train_extra_args(pretrain_v2=True, ckpt_c12_only=False)
    cfg = parse_args(
        [
            "--stage",
            "1b",
            "--run-name",
            modal_ff.RUN_1B,
            "--data-dir",
            modal_ff.LOCAL_SHARDS_DIR,
            "--micro-batch-size",
            "4",
            "--no-grad-ckpt",
            "--kernels",
            "custom",
            *extra,
        ]
    )
    assert cfg.model.expected_param_count() == FIREFLY27_EXACT_PARAMS == 27_144_888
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
    assert len(cfg.kernels.overrides) == 12
    assert "firefly_kuramoto_step" in cfg.kernels.overrides
    assert "trapdoor_sinkhorn" in cfg.kernels.overrides


def test_modal_mantis_backward_compatibility():
    sig = inspect.signature(modal_mantis.train_worker)
    assert sig.parameters["local_shards_dir"].default == "/tmp/shards_8k_kestrel_v3"
    assert sig.parameters["micro_batch_size"].default == 4
    assert modal_k50.RUN_1B == "kestrel50_1b_h100_v1"
