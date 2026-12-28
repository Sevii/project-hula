"""Unit tests for Project Hula's model-agnostic X-Ray inspection suite (Loop30 + ProbeLoop-50M)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers

from models.loop30.config import Loop30ModelConfig, TrainConfig as Loop30TrainConfig
from models.loop30.model import Loop30Transformer
from models.probeloop50.config import ProbeLoop50ModelConfig, ProbeLoop50TrainConfig
from models.probeloop50.model import ProbeLoop50Transformer
from shared.dashboard import list_inspections, load_inspection_report
from shared.inspection.adapter import ModelAdapter
from shared.inspection.dead_units import analyze_dead_units
from shared.inspection.runner import run_inspection
from shared.inspection.spectral import analyze_core_jacobian, analyze_weight_spectra
from shared.optim import save_checkpoint


def _make_byte_tokenizer(tmp_path: Path) -> tuple[Tokenizer, Path]:
    vocab = {s: i for i, s in enumerate(["<|eos|>"] + sorted(pre_tokenizers.ByteLevel.alphabet()))}
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    p = tmp_path / "tokenizer.json"
    tok.save(str(p))
    return tok, p


def _tiny_loop30(vocab_size: int) -> Loop30Transformer:
    torch.manual_seed(11)
    cfg = Loop30ModelConfig(
        vocab_size=vocab_size,
        d_model=16,
        d_ff=32,
        n_q_heads=2,
        n_kv_heads=1,
        head_dim=8,
        n_input_blocks=1,
        n_core_blocks=2,
        n_output_blocks=1,
        max_seq_len=256,
        mode="two_pass_gated",
    )
    return Loop30Transformer(cfg).eval()


def _tiny_probeloop50(vocab_size: int) -> ProbeLoop50Transformer:
    torch.manual_seed(22)
    cfg = ProbeLoop50ModelConfig(
        vocab_size=vocab_size,
        d_model=16,
        d_ff=32,
        n_q_heads=2,
        n_kv_heads=1,
        head_dim=8,
        n_input_blocks=1,
        n_core_blocks=2,
        n_output_blocks=1,
        max_seq_len=256,
        probe_bottleneck=4,
        update_bottleneck=8,
        mode="probe",
        eval_rounds=2,
        strict_fp32_core=True,
    )
    m = ProbeLoop50Transformer(cfg).eval()
    with torch.no_grad():
        m.update_controller.fc2.weight.normal_(0.0, 0.05)  # type: ignore[union-attr]
    return m


def test_dead_neuron_detector_catches_zeroed_neuron(tmp_path: Path):
    """Zeroing a SwiGLU neuron's w_down column must yield 0 Taylor score & be classified dead."""
    tok, _ = _make_byte_tokenizer(tmp_path)
    model = _tiny_probeloop50(tok.get_vocab_size())
    with torch.no_grad():
        # Kill neurons 0..3 in core0 by zeroing their w_down columns and w_up rows
        model.core_blocks[0].w_down.weight[:, :4].zero_()
        model.core_blocks[0].w_up.weight[:4, :].zero_()

    adapter = ModelAdapter(model)
    x = torch.randint(0, tok.get_vocab_size(), (1, 32))
    y = torch.randint(0, tok.get_vocab_size(), (1, 32))
    res = analyze_dead_units(adapter, [(x, y)], run_pruning_curve=True, prune_fracs=(0.05, 0.25))
    assert res["mlp_blocks"]["core0"]["counts"]["dead"] >= 4
    assert len(res["pruning_curve"]) == 3
    # Pruning the dead 5% shouldn't explode loss
    assert abs(res["pruning_curve"][1]["delta_loss"]) < 0.05


def test_core_jacobian_and_delta_weight_svd(tmp_path: Path):
    """Exact jacrev Jacobian and ΔW SVD work cleanly on both Loop30 and ProbeLoop-50M."""
    tok, _ = _make_byte_tokenizer(tmp_path)
    for model in (_tiny_loop30(tok.get_vocab_size()), _tiny_probeloop50(tok.get_vocab_size())):
        adapter = ModelAdapter(model)
        base_sd = {k: v.clone() for k, v in model.state_dict().items()}
        with torch.no_grad():
            model.core_blocks[0].wq.weight.add_(0.05)
        spec = analyze_weight_spectra(adapter, base_state_dict=base_sd, include_ov_qk=True)
        assert "delta_weights" in spec
        assert spec["delta_weights"]["core_blocks.0.wq.weight"]["rel_fro_change"] > 0.0
        assert "core0" in spec["ov_qk_circuits"]

        seq = torch.randint(0, tok.get_vocab_size(), (1, 20))
        jac = analyze_core_jacobian(adapter, [seq], positions_per_seq=1)
        assert jac["mean_spectral_radius"] > 0.0
        assert len(jac["eigenvalue_scatter"]) == 16
        if adapter.arch == "probeloop50":
            assert "mean_probe_rayleigh_gain" in jac


@pytest.mark.parametrize("arch", ["loop30", "probeloop50"])
def test_end_to_end_runner_html_export_and_dashboard_discovery(tmp_path: Path, arch: str):
    """Full CLI runner -> report.json + report.html + dashboard list_inspections works for both models."""
    tok, tok_path = _make_byte_tokenizer(tmp_path)
    runs_dir = tmp_path / "runs"
    run_dir = runs_dir / arch / "test_run"
    run_dir.mkdir(parents=True)
    ckpt_path = run_dir / "ckpt_final.pt"

    if arch == "loop30":
        model = _tiny_loop30(tok.get_vocab_size())
        tcfg = Loop30TrainConfig(model=model.cfg)
    else:
        model = _tiny_probeloop50(tok.get_vocab_size())
        tcfg = ProbeLoop50TrainConfig(model=model.cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    save_checkpoint(ckpt_path, model, opt, tcfg, step=50, tokens_seen=4096, cumulative_flops=1e9, arch=arch)

    report = run_inspection(
        ckpt_path=ckpt_path,
        tokenizer_path=tok_path,
        tier="deep",
        device_str="cpu",
        export_html=True,
    )
    assert report["meta"]["arch"] == arch
    assert len(report["logit_lens"]["probes"]) == 12
    assert (run_dir / "inspect" / "50" / "deep" / "report.json").exists()
    assert (run_dir / "inspect" / "50" / "deep" / "report.html").exists()

    # Dashboard discovery
    items = list_inspections(runs_dir)
    assert len(items) == 1
    assert items[0]["arch"] == arch and items[0]["tier"] == "deep"
    loaded = load_inspection_report(runs_dir, items[0]["id"])
    assert loaded is not None and loaded["meta"]["arch"] == arch


@pytest.mark.parametrize("factory", [_tiny_loop30, _tiny_probeloop50])
def test_research_repeated_hooks(factory):
    from shared.inspection.research.sites import collect, sites

    model = factory(257)
    tokens = torch.randint(0, 257, (2, 13))
    registry, kwargs, depth = sites(model)
    assert depth == 2
    observed = []
    block = model.core_blocks[0].w_down
    handle = block.register_forward_pre_hook(lambda _, inputs: observed.append(inputs[0].detach().clone()))
    with torch.inference_mode():
        baseline = model.forward_hidden(tokens, **kwargs)[0]
    handle.remove()
    saved = collect(model, tokens, registry, registry, kwargs)
    assert not block._forward_pre_hooks
    for i, tensor in enumerate(observed):
        prefix = f"core0.r{i+1}"
        if factory is _tiny_loop30:
            torch.testing.assert_close(torch.from_numpy(saved[prefix + ".mlp_hidden"]), tensor)
        else:
            for suffix, batch in zip(("pos", "neg"), tensor.chunk(2), strict=True):
                torch.testing.assert_close(torch.from_numpy(saved[f"{prefix}.{suffix}.mlp_hidden"]), batch)
    with torch.inference_mode():
        torch.testing.assert_close(model.forward_hidden(tokens, **kwargs)[0], baseline)
    with pytest.raises(ValueError):
        collect(model, tokens.repeat(1, 30), registry, registry, kwargs)
    assert not block._forward_pre_hooks
