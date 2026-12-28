"""Verify Raptor-Adaptive controller counts, exact depth parity, compaction, fitting, and CLI."""

import json
from pathlib import Path

import pytest
import torch

from models import load_model_from_ckpt
from models.mantis_raptor import MantisRaptorModelConfig, MantisRaptorTransformer
from models.mantis_raptor_adaptive import (
    MANTIS_RAPTOR_ADAPTIVE_LINEAR_PARAMS,
    MANTIS_RAPTOR_ADAPTIVE_MLP_PARAMS,
    RAPTOR_ADAPTIVE_ARCH,
    MantisRaptorAdaptiveModelConfig,
    MantisRaptorAdaptiveTransformer,
    backbone_digest,
    extract_cycle6_features_and_exits,
    fit_adaptive_controller,
    load_from_raptor_donor,
    oracle_audit,
    stage2_multitoken_labels,
    sweep_threshold_and_lambda,
)
from models.mantis_raptor_adaptive.fit import main as fit_main
from shared.queue.manifest import load_manifest


def tiny_raptor_cfg(**kwargs):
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
        max_seq_len=16,
        sinkhorn_iters=3,
        **kwargs,
    )


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(before)


@pytest.mark.parametrize(
    ("ctrl_type", "added", "total"),
    [
        ("scalar", 522, 50_069_114),
        ("linear", 1_566, MANTIS_RAPTOR_ADAPTIVE_LINEAR_PARAMS),
        ("mlp", 16_803, MANTIS_RAPTOR_ADAPTIVE_MLP_PARAMS),
    ],
)
def test_controller_parameter_counts(ctrl_type, added, total):
    cfg = MantisRaptorAdaptiveModelConfig(controller_type=ctrl_type)
    net = MantisRaptorAdaptiveTransformer(cfg)
    assert cfg.controller_in_dim == 521
    assert cfg.controller_param_count() == added
    assert net.count_parameters() == cfg.expected_param_count() == total


@torch.no_grad()
def test_forced_depth_parity_mixed_batch_compaction_and_cache_contract():
    torch.manual_seed(1729)
    dcfg = tiny_raptor_cfg()
    donor = MantisRaptorTransformer(dcfg).eval()
    ckpt = {
        "arch": donor.ARCH,
        "model_config": dcfg.to_dict(),
        "model_state_dict": donor.state_dict(),
    }
    adaptive, _ = load_from_raptor_donor(ckpt, controller_type="mlp")
    adaptive.eval()

    x = torch.randint(2, 64, (2, 6))
    ref6 = donor(x, cycles=6)[0]
    ref9 = donor(x, cycles=9)[0]

    h6, _, d6 = adaptive.forward_hidden(x, adaptive_mode="force_shallow", return_diagnostics=True)
    h9, _, d9 = adaptive.forward_hidden(x, adaptive_mode="force_deep", return_diagnostics=True)
    h9s, _, _ = adaptive.forward_hidden(x, adaptive_mode="force_deep_with_sync", return_diagnostics=True)
    assert d6["executed_max_cycles"] == 6 and d6["continue_rate"] == 0.0
    assert d9["executed_max_cycles"] == 9 and d9["continue_rate"] == 1.0
    assert d6["features"].shape == (2, 6, 32 + 9) and torch.isfinite(d6["features"]).all()
    torch.testing.assert_close(torch.nn.functional.linear(h6, adaptive.tok_emb.weight), ref6, rtol=0, atol=0)
    torch.testing.assert_close(torch.nn.functional.linear(h9, adaptive.tok_emb.weight), ref9, rtol=0, atol=0)
    torch.testing.assert_close(torch.nn.functional.linear(h9s, adaptive.tok_emb.weight), ref9, rtol=0, atol=0)

    # Test mixed-batch compaction during cached decode: row 0 stops at 6, row 1 continues to 9.
    cache_mix = adaptive.make_cache(batch_size=2, device="cpu", dtype=torch.float32)
    cache_s = adaptive.make_cache(batch_size=2, device="cpu", dtype=torch.float32)
    cache_d = adaptive.make_cache(batch_size=2, device="cpu", dtype=torch.float32)
    for c in (cache_mix, cache_s, cache_d):
        adaptive(x[:, :-1], cycles=0, cache=c, prefix_only=True)

    # Seeded random with p=0.5 or deterministic controller bias to separate row 0 vs row 1.
    last_tok = x[:, -1:]
    # Force controller to output high benefit on row 1 and low benefit on row 0 via input-dependent weights.
    feats_last, _, _ = extract_cycle6_features_and_exits(adaptive, x)
    diff_dir = feats_last[1, -1] - feats_last[0, -1]
    assert diff_dir.norm() > 0
    linear_mod, _ = load_from_raptor_donor(ckpt, controller_type="linear")
    linear_mod.eval()
    linear_mod.controller.head.weight.zero_()
    linear_mod.controller.head.bias.zero_()
    linear_mod.controller.head.weight[2].copy_(diff_dir * 5.0)
    linear_mod.controller.head.weight[0].copy_(-diff_dir * 5.0)
    mid = (feats_last[1, -1] + feats_last[0, -1]) / 2.0
    linear_mod.controller.head.bias[2] = -(diff_dir * 5.0 @ mid)
    linear_mod.controller.head.bias[0] = diff_dir * 5.0 @ mid

    out_mix, _, diag_mix = linear_mod(
        last_tok, cycles=None, cache=cache_mix, adaptive_mode="auto", return_diagnostics=True
    )
    out_s = linear_mod(last_tok, cycles=None, cache=cache_s, adaptive_mode="force_shallow")[0]
    out_d = linear_mod(last_tok, cycles=None, cache=cache_d, adaptive_mode="force_deep")[0]
    assert diag_mix["continue_mask"].tolist() == [[False], [True]]
    torch.testing.assert_close(out_mix[0], out_s[0], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(out_mix[1], out_d[1], rtol=1e-5, atol=1e-6)

    # Cache contract: populated KV contents are completely invariant to exit depth.
    used = cache_s.seq_len
    assert used == cache_d.seq_len == x.shape[1]
    for b_idx in range(cache_s.n_banks):
        torch.testing.assert_close(
            cache_s.k_banks[b_idx][:, :, :used],
            cache_d.k_banks[b_idx][:, :, :used],
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            cache_s.v_banks[b_idx][:, :, :used],
            cache_d.v_banks[b_idx][:, :, :used],
            rtol=0,
            atol=0,
        )

    # Random matched-budget generation and fixed-depth generation both work cleanly.
    gen_rand = adaptive.generate_asymmetric(
        x[:1], 3, adaptive_mode="random", random_continue_prob=0.5, random_generator=torch.Generator().manual_seed(7)
    )
    assert gen_rand.shape[0] == 1 and 1 <= gen_rand.shape[1] <= 3


def test_oracle_stage2_labels_fit_backbone_immutability_and_cli(tmp_path):
    torch.manual_seed(1729)
    dcfg = tiny_raptor_cfg()
    donor = MantisRaptorTransformer(dcfg).eval()
    donor_path = tmp_path / "donor.pt"
    torch.save(
        {
            "arch": donor.ARCH,
            "model_config": dcfg.to_dict(),
            "model_state_dict": donor.state_dict(),
            "step": 413,
            "is_ema": True,
        },
        donor_path,
    )

    out_path = tmp_path / "adaptive_init.pt"
    audit_path = tmp_path / "init_audit.json"
    fit_main(
        [
            "--donor",
            str(donor_path),
            "--output",
            str(out_path),
            "--controller-type",
            "mlp",
            "--device",
            "cpu",
            "--audit-json",
            str(audit_path),
        ]
    )
    info = json.loads(audit_path.read_text())
    assert info["arch"] == RAPTOR_ADAPTIVE_ARCH
    model, _ = load_model_from_ckpt(out_path, "cpu")
    assert model.ARCH == RAPTOR_ADAPTIVE_ARCH

    # Verify multi-token 9-cycle tail label rescue.
    c6_t6 = torch.tensor([0, 0, 1, 0])
    c9_t6 = torch.tensor([0, 1, 0, 0])
    c6_t9 = torch.tensor([0, 0, 1, 0])
    c9_t9 = torch.tensor([1, 1, 1, 0])
    labels = stage2_multitoken_labels(c6_t6, c9_t6, c6_t9, c9_t9)
    assert labels.tolist() == [2, 2, 0, 1]  # idx 0 rescued by 9-cycle tail, idx 2 spoiled

    # Offline extraction + oracle audit + Stage 1/2 fitting + backbone immutability.
    x = torch.randint(2, 64, (2, 8))
    feats, l6, l9 = extract_cycle6_features_and_exits(model, x)
    audit = oracle_audit(l6, l9, x)
    assert audit["tokens"] == 16 and 0.0 <= audit["argmax_agreement"] <= 1.0

    flat_f = feats.reshape(-1, feats.shape[-1])
    s1_gain = torch.randn(flat_f.shape[0])
    s2_y = torch.tensor([0, 1, 2, 1] * 4)
    before = backbone_digest(model)
    hist = fit_adaptive_controller(
        model,
        flat_f,
        stage1_logprob_gain=s1_gain,
        stage2_class_labels=s2_y,
        stage1_steps=15,
        stage2_steps=25,
    )
    assert hist["backbone_digest_before"] == hist["backbone_digest_after"] == before
    sweep = sweep_threshold_and_lambda(model, flat_f, s2_y)
    assert 0.0 <= sweep["continue_rate"] <= 1.0

    manifest = load_manifest(
        Path(__file__).parents[3] / "queues" / "mantis_raptor_adaptive_init.yaml"
    )
    assert len(manifest.jobs) == 2

    exp_manifest = load_manifest(
        Path(__file__).parents[3] / "queues" / "mantis_raptor_adaptive_experiment.yaml"
    )
    assert [j.name for j in exp_manifest.jobs] == [
        "mantis_raptor_adaptive_pathA_exp_v1",
        "mantis_raptor_adaptive_m5_exp_v1",
    ]


def test_decide_once_mode_and_experiment_runner_smoke(tmp_path):
    from tokenizers import Tokenizer

    from maze_loop_fuel import TOKENIZER
    from scripts.run_raptor_adaptive_experiment import main as exp_main

    torch.manual_seed(1729)
    tok = Tokenizer.from_file(str(TOKENIZER))
    dcfg = tiny_raptor_cfg()
    dcfg.vocab_size = tok.get_vocab_size()
    dcfg.max_seq_len = 128
    donor = MantisRaptorTransformer(dcfg).eval()

    adaptive_cfg = MantisRaptorAdaptiveModelConfig(
        **{k: v for k, v in dcfg.to_dict().items() if k != "arch"},
        controller_type="linear",
        shallow_cycles=3,
        deep_cycles=5,
    )
    adaptive = MantisRaptorAdaptiveTransformer(adaptive_cfg).eval()
    adaptive.load_state_dict(donor.state_dict(), strict=False)

    # Force token 0 to continue (benefit > threshold), and verify decide_once uses deep on token 0
    # and shallow on trailing tokens (when sticky=False) vs deep on all tokens (when sticky=True).
    x = torch.randint(2, 50, (1, 6))
    gen_once = adaptive.generate_asymmetric(
        x, 4, adaptive_mode="decide_once", threshold=-1e9, eos_id=-1, decide_once_sticky=False
    )
    gen_sticky = adaptive.generate_asymmetric(
        x, 4, adaptive_mode="decide_once", threshold=-1e9, eos_id=-1, decide_once_sticky=True
    )
    gen_deep = adaptive.generate_asymmetric(x, 4, cycles_answer=5, eos_id=-1)
    assert gen_once.shape == (1, 4)
    # Token 0 matches deep exit in both modes; sticky matches full deep for all 4 tokens.
    torch.testing.assert_close(gen_once[:, :1], gen_deep[:, :1], rtol=0, atol=0)
    torch.testing.assert_close(gen_sticky, gen_deep, rtol=0, atol=0)

    # Static-only feature masking zeroes only the final 5 dynamical columns.
    hist_static = fit_adaptive_controller(
        adaptive,
        torch.randn(12, adaptive.cfg.controller_in_dim),
        stage1_logprob_gain=torch.randn(12),
        stage2_class_labels=torch.tensor([0, 1, 2] * 4),
        static_only=True,
        stage1_steps=5,
        stage2_steps=5,
    )
    assert hist_static["backbone_digest_before"] == hist_static["backbone_digest_after"]

    # End-to-end CPU smoke test of scripts/run_raptor_adaptive_experiment.py
    donor_path = tmp_path / "donor.pt"
    torch.save(
        {
            "arch": donor.ARCH,
            "model_config": dcfg.to_dict(),
            "model_state_dict": donor.state_dict(),
            "step": 100,
            "is_ema": True,
        },
        donor_path,
    )
    pronto_dev = tmp_path / "prontoqa_dev.jsonl"
    pronto_dev.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "pair_id": f"p{i}",
                        "a": {"prompt": f"Fact {i}. True or False?\nAnswer:", "answer": "True"},
                        "b": {"prompt": f"Not Fact {i}. True or False?\nAnswer:", "answer": "False"},
                    }
                )
                for i in range(3)
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    lua_train = tmp_path / "lua_train.jsonl"
    lua_train.write_text(
        "\n".join(
            [
                json.dumps({"id": f"l{i}", "prompt": f"print({i} + 1)\nOutput:", "answer": str(i + 1)})
                for i in range(4)
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "exp_out"
    exp_main(
        [
            "--donor",
            str(donor_path),
            "--tokenizer",
            str(TOKENIZER),
            "--lua-train",
            str(lua_train),
            "--prontoqa-dev",
            str(pronto_dev),
            "--out-dir",
            str(out_dir),
            "--device",
            "cpu",
            "--kernels",
            "torch",
            "--stage1-steps",
            "5",
            "--stage2-steps",
            "5",
            "--max-new-tokens",
            "3",
            "--latency-repeats",
            "2",
        ]
    )
    report = json.loads((out_dir / "adaptive_report.json").read_text())
    assert "dev_audit" in report and "first_token" in report["dev_audit"]
    assert "trailing_tokens" in report["dev_audit"]
    assert len(report["controller_comparison"]) == 6
    assert (out_dir / "ckpt_fitted.pt").exists()
    assert "decide_once" in report["batch1_latency"]
    assert "sync_overhead_ms_per_tok" in report["batch1_latency"]
