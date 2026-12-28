"""Verify Phase 1 pretrain_v2 features: progressive depth, MoE balance, WSD branch, EMA, C12 ckpt, EOS masking."""

from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from models.mantis50.data import Mantis50DataConfig
from models.mantis50.tests.fixtures import tiny_recipe
from models.mantis50.training import train_step, validate
from models.mantis_raptor import (
    MantisRaptorModelConfig,
    MantisRaptorTrainConfig,
    MantisRaptorTransformer,
)
from models.mantis_raptor.train import parse_args, run_training
from shared.data import MultiDomainDataLoader
from shared.queue.manifest import load_manifest


def tiny_raptor(**kwargs):
    return MantisRaptorModelConfig(
        vocab_size=64,
        d_model=32,
        n_q_heads=4,
        n_kv_heads=2,
        head_dim=8,
        d_ff_prelude=64,
        d_ff_sync=64,
        d_ff_coda=80,
        n_routed_experts=4,
        d_expert=16,
        mhc_sig_dim=4,
        mhc_delta_dim=8,
        mhc_hidden_dim=8,
        anchor_bottleneck=8,
        compare_rank=8,
        max_seq_len=10,
        sinkhorn_iters=3,
        **kwargs,
    )


def test_progressive_depth_schedule_exposure_and_flops():
    v1 = Mantis50DataConfig(stage="full", depth_schedule_mode="ordered")
    v2 = Mantis50DataConfig(stage="full", depth_schedule_mode="progressive")
    s1 = v1.build_depth_schedule()
    s2 = v2.build_depth_schedule()
    assert len(s1) == len(s2) == 39_674

    def slot_shares(cfg, sched):
        seen = 0
        counts: Counter[int] = Counter()
        for d in sched.depths:
            sz = cfg.current_batch_tokens(seen)
            counts[d] += sz
            seen += sz
        return {k: v / seen for k, v in counts.items()}, sum(
            k * v for k, v in counts.items()
        ) / seen

    sh1, avg1 = slot_shares(v1, s1)
    sh2, avg2 = slot_shares(v2, s2)
    # v1 gives C=9 only 8.0%; v2 raises C=9 to ~27.25% at slightly lower average cycles!
    assert sh1[9] == pytest.approx(0.08, abs=0.005)
    assert sh2[9] == pytest.approx(0.2725, abs=0.01)
    assert sh2[6] == pytest.approx(0.6225, abs=0.01)
    assert sh2[12] == pytest.approx(0.105, abs=0.01)
    assert avg2 < avg1
    assert s2.pre_growth_step < s2.growth_step < s2.cooldown_step
    assert set(s2.depths[: s2.pre_growth_step]) == {6}
    assert set(s2.depths[s2.pre_growth_step : s2.growth_step]) == {6, 9}
    assert set(s2.depths[s2.growth_step : s2.cooldown_step]) == {6, 9, 12}


def test_warmup_boosted_balance_eta_horizon_ema_and_cli():
    cfg_p = parse_args(["--stage", "pilot", "--run-name", "p_v2", "--pretrain-v2"])
    cfg_f = parse_args(["--stage", "full", "--run-name", "f_v2", "--pretrain-v2"])
    assert cfg_p.depth_schedule_mode == "progressive"
    assert cfg_p.load_balance_warmup_eta == pytest.approx(5e-3)
    assert cfg_p.zero_center_balance_bias is True
    assert cfg_p.horizon_scaled_ema is True
    assert cfg_p.ckpt_c12_only is True
    assert cfg_p.save_pre_growth_ckpt is True
    assert cfg_p.mask_all_eos_transitions is True
    assert cfg_p.retry_nonfinite is True

    # Warmup boost: 5e-3 during 0-3%, linear anneal to 1e-3 by 10%, hold to 90%, decay to 0.
    assert cfg_p.balance_eta(0) == pytest.approx(5e-3)
    assert cfg_p.balance_eta(cfg_p.warmup_tokens - 1) == pytest.approx(5e-3)
    mid = (cfg_p.warmup_tokens + cfg_p.total_tokens // 10) // 2
    assert 1e-3 < cfg_p.balance_eta(mid) < 5e-3
    assert cfg_p.balance_eta(cfg_p.total_tokens // 10) == pytest.approx(1e-3)
    assert cfg_p.balance_eta(cfg_p.total_tokens * 9 // 10) == pytest.approx(1e-3)
    assert cfg_p.balance_eta(cfg_p.total_tokens) == pytest.approx(0.0)

    # Horizon-scaled EMA grows smoothly with cooldown steps.
    ema_pilot = cfg_p.effective_ema_decay(cfg_p.build_depth_schedule())
    ema_full = cfg_f.effective_ema_decay(cfg_f.build_depth_schedule())
    assert 0.96 <= ema_pilot <= 0.985
    assert 0.997 <= ema_full <= 0.999


def test_c12_only_checkpointing_zero_center_and_multidomain_validation(tmp_path, monkeypatch):
    gen = tiny_recipe(tmp_path, monkeypatch, MantisRaptorTrainConfig, tiny_raptor())
    base = next(gen)
    try:
        cfg = replace(
            base,
            depth_schedule_mode="progressive",
            load_balance_warmup_eta=5e-3,
            zero_center_balance_bias=True,
            horizon_scaled_ema=True,
            ckpt_c12_only=True,
            save_pre_growth_ckpt=True,
            retry_nonfinite=True,
        )
        run = run_training(cfg)
        assert (run / "ckpt_pre_growth.pt").is_file()

        # Verify zero-centered biases and relative peak load telemetry were logged.
        step_logs = [
            line for line in (run / "metrics.jsonl").read_text().splitlines() if line.strip()
        ]
        assert len(step_logs) >= 1
        import json

        first = json.loads(step_logs[0])
        assert abs(first["a_bias_mean"]) < 1e-6 and abs(first["b_bias_mean"]) < 1e-6
        assert first["rel_load_max"] == max(first["a_rel_load_max"], first["b_rel_load_max"])

        # Verify multi-domain validation routing diagnostics cover prose + prontoqa + lua_exec.
        model = MantisRaptorTransformer(tiny_raptor())
        x = torch.tensor([[3, 4, 5, 6]])
        val_batches = {
            "prose_dclm": [(x, x, x > 0)],
            "lua_exec": [(x, x, x > 0)],
            "prontoqa": [(x, x, x > 0)],
        }
        res = validate(
            model,
            ({"prose_dclm": 0.5, "lua_exec": 0.25, "prontoqa": 0.25}, None, val_batches),
            "full",
            torch.device("cpu"),
        )
        assert set(res["routing_by_domain"].keys()) == {"prose_dclm", "lua_exec", "prontoqa"}
        assert res["routing"] == res["routing_by_domain"]["prose_dclm"]

        # Verify ckpt_c12_only activates checkpointing only at C>=12 and restores flag after step.
        assert model.cfg.grad_checkpoint_burrow is False
        from models.kestrel25.data import training_loader
        from models.mantis50.data import next_batch
        from models.mantis50.training import build_optimizer
        from models.mantis_turbo.train import _build_role_weights

        opt = build_optimizer(cfg, model)
        loader = training_loader(cfg, _build_role_weights(cfg))
        seen_flags = []
        orig_fwd = model.forward

        def spy_fwd(*a, **kw):
            seen_flags.append(model.cfg.grad_checkpoint_burrow)
            return orig_fwd(*a, **kw)

        monkeypatch.setattr(model, "forward", spy_fwd)
        train_step(cfg, model, opt, next_batch(cfg, loader, 0, "cpu"), 0, 6)
        assert seen_flags[-1] is False and model.cfg.grad_checkpoint_burrow is False
        train_step(cfg, model, opt, next_batch(cfg, loader, 32, "cpu"), 32, 12)
        assert seen_flags[-1] is True and model.cfg.grad_checkpoint_burrow is False
    finally:
        gen.close()


def test_pre_growth_wsd_branch_continuation(tmp_path, monkeypatch):
    gen = tiny_recipe(tmp_path, monkeypatch, MantisRaptorTrainConfig, tiny_raptor())
    base = next(gen)
    try:
        cls = type(base)
        monkeypatch.setitem(cls.horizons, "pilot", 630)
        monkeypatch.setitem(cls.horizons, "continue_1b", 1000)
        pilot_cfg = replace(
            base,
            stage="pilot",
            depth_schedule_mode="progressive",
            save_pre_growth_ckpt=True,
            zero_center_balance_bias=True,
            load_balance_warmup_eta=5e-3,
        )
        pilot_dir = run_training(pilot_cfg)
        pre_ckpt = pilot_dir / "ckpt_pre_growth.pt"
        assert pre_ckpt.is_file()

        branch_cfg = cls.continue_from_pre_growth(pre_ckpt, "branched_1b")
        assert branch_cfg.pre_growth_branch is True
        # No LR re-warmup dip at the pre-growth branch point!
        pre_state = torch.load(pre_ckpt, weights_only=False)
        adam_lr, muon_lr = branch_cfg.learning_rates(pre_state["tokens_seen"])
        assert adam_lr == pytest.approx(branch_cfg.peak_lr)
        assert muon_lr == pytest.approx(branch_cfg.muon_lr)
        branch_dir = run_training(branch_cfg)
        assert (branch_dir / "ckpt_final_ema.pt").is_file()
    finally:
        gen.close()


def test_mask_all_eos_transitions_on_continuous_stream(tmp_path):
    # Create a continuous (pack_mode="stream") shard containing EOS=1 tokens.
    prose_dir = tmp_path / "prose" / "train"
    prose_dir.mkdir(parents=True)
    # 16 rows of stride 9 (seq_len=8 + 1) with EOS=1 at index 3 of every row.
    arr = np.full((16, 9), 7, dtype=np.uint16)
    arr[:, 3] = 1
    arr.reshape(-1).tofile(prose_dir / "ids.bin")
    (prose_dir / "manifest.json").write_text(
        '{"shards": [{"file": "ids.bin", "tokens": 144}], "eos_id": 1}'
    )

    loader_v1 = MultiDomainDataLoader(
        tmp_path,
        seq_len=8,
        micro_batch_size=2,
        global_batch_seqs=2,
        weights={"prose": 1.0},
        mask_eos_transitions=True,
        mask_all_eos_transitions=False,
    )
    loader_v2 = MultiDomainDataLoader(
        tmp_path,
        seq_len=8,
        micro_batch_size=2,
        global_batch_seqs=2,
        weights={"prose": 1.0},
        mask_eos_transitions=True,
        mask_all_eos_transitions=True,
    )
    b1 = loader_v1.next_step_batch(device="cpu").microbatches[0]
    b2 = loader_v2.next_step_batch(device="cpu").microbatches[0]
    # v1 scores x==1 on continuous stream; v2 masks x==1 cleanly!
    eos_positions = b2.input_ids == 1
    assert eos_positions.any()
    assert b1.valid_mask[b1.input_ids == 1].all()
    assert not b2.valid_mask[eos_positions].any()
    assert (b2.token_weights[eos_positions] == 0.0).all()


def test_phase1_phase2_queue_manifests():
    root = Path(__file__).parents[3] / "queues"
    warmup = load_manifest(root / "mantis_raptor_v2_warmup_check.yaml")
    assert len(warmup.jobs) == 1 and warmup.jobs[0].group == "gpu"

    pilot = load_manifest(root / "mantis_raptor_pretrain_v2_pilot_100m.yaml")
    assert len(pilot.jobs) == 2
    v1_cfg = parse_args(pilot.jobs[0].cmd[3:])
    v2_cfg = parse_args(pilot.jobs[1].cmd[3:])
    assert v1_cfg.depth_schedule_mode == "ordered" and not v1_cfg.zero_center_balance_bias
    assert v2_cfg.depth_schedule_mode == "progressive" and v2_cfg.zero_center_balance_bias

    tok_build = load_manifest(root / "mantis_raptor_tokenizer_v2_build.yaml")
    assert len(tok_build.jobs) == 1 and tok_build.jobs[0].group == "cpu"
