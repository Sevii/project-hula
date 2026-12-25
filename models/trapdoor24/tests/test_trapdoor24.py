"""Comprehensive unit tests for Trapdoor Spider (`trapdoor24`).

Verifies:
  1. Exact parameter counts across all 3 modes (24,833,704 / 24,876,928 / 24,651,264).
  2. Strict causality (`j <= t`) AND zero cross-document leakage under `intra_doc_mask=True`.
  3. Flagship Trapdoor Invariant: bit-near-identical asymmetric burrow decoupling
     (`prompt R_burrow=0` + `trigger R_burrow=B` via O(1) KV cache == full-seq `R_burrow=B`).
  4. O(1)-in-R_burrow KV cache footprint (exact 12.0 MiB at T=2,048, B=1, BF16).
  5. Lane symmetry breaking at step 0 + `collapse_lanes` / `freeze_burrow1_routing` kill-switches.
  6. Forward/backward + MuonAdamW + checkpoint load round-trip via `models.load_model_from_ckpt`.
"""

from __future__ import annotations

from pathlib import Path

import torch

from models import load_model_from_ckpt
from models.trapdoor24.config import (
    TRAPDOOR24_CTRL_1PASS_PARAMS,
    TRAPDOOR24_CTRL_SINGLE_LANE_PARAMS,
    TRAPDOOR24_EXACT_PARAMS,
    Trapdoor24ModelConfig,
    Trapdoor24TrainConfig,
)
from models.trapdoor24.model import Trapdoor24KVCache, Trapdoor24Transformer
from shared.muon import MuonAdamW
from shared.optim import save_checkpoint, weighted_cross_entropy_sum_and_z_loss


def _tiny_cfg(mode: str = "trapdoor24", k_lanes: int = 4) -> Trapdoor24ModelConfig:
    return Trapdoor24ModelConfig(
        vocab_size=128,
        d_model=64,
        n_q_heads=4,
        n_kv_heads=2,
        head_dim=16,
        d_ff_prelude=128,
        d_ff_sync=128,
        d_ff_coda=128,
        anchor_bottleneck=16,
        n_routed_experts=8,
        n_shared_experts=1,
        d_expert=32,
        top_k=2,
        k_lanes=k_lanes,
        mhc_sig_dim=8,
        mhc_delta_dim=16,
        mhc_hidden_dim=16,
        r_sync=2,
        default_eval_burrow=4,
        max_train_burrow=6,
        max_seq_len=64,
        mode=mode,  # type: ignore[arg-type]
    )


def test_exact_parameter_counts_and_kv_footprint() -> None:
    # Full spec models on meta device or CPU (only ~24M params -> instant on CPU!)
    for mode, expected in [
        ("trapdoor24", TRAPDOOR24_EXACT_PARAMS),
        ("ctrl_single_lane", TRAPDOOR24_CTRL_SINGLE_LANE_PARAMS),
        ("ctrl_dense_1pass", TRAPDOOR24_CTRL_1PASS_PARAMS),
    ]:
        cfg = Trapdoor24ModelConfig(mode=mode)  # type: ignore[arg-type]
        assert cfg.expected_param_count() == expected
        m = Trapdoor24Transformer(cfg)
        assert m.count_parameters() == expected, f"{mode}: {m.count_parameters():,} != {expected:,}"

    # Verify exact 12.0 MiB O(1) KV cache at T=2,048, B=1, BF16
    cfg = Trapdoor24ModelConfig()
    cache = Trapdoor24KVCache(cfg, batch_size=1, max_seq_len=2048, dtype=torch.bfloat16, device="cpu")
    assert cache.n_banks == 6
    assert cache.persistent_bytes() == 12 * 1024 * 1024


def test_strict_causality_and_zero_cross_doc_leakage() -> None:
    torch.manual_seed(0)
    cfg = _tiny_cfg()
    model = Trapdoor24Transformer(cfg).eval()

    x = torch.randint(2, 128, (2, 16))
    x[:, 7] = cfg.eos_id  # Doc 0 = [0..7], Doc 1 = [8..15]
    logits1, _, _ = model(x, r_burrow=4, intra_doc_mask=True)

    # 1. Perturb future token 14 -> tokens 0..13 must be bit-identical
    x_fut = x.clone()
    x_fut[:, 14] = (x_fut[:, 14] + 1) % 120 + 2
    logits_fut, _, _ = model(x_fut, r_burrow=4, intra_doc_mask=True)
    assert (logits1[:, :14, :] - logits_fut[:, :14, :]).abs().max().item() < 1e-6

    # 2. Perturb Document 0 (token 2) -> Document 1 (tokens 8..15) must have zero cross-doc leakage (<= 1e-5 FP32 ULP)
    x_doc0 = x.clone()
    x_doc0[:, 2] = (x_doc0[:, 2] + 5) % 120 + 2
    logits_doc0, _, _ = model(x_doc0, r_burrow=4, intra_doc_mask=True)
    doc1_diff = (logits1[:, 8:, :] - logits_doc0[:, 8:, :]).abs().max().item()
    assert doc1_diff < 1e-5, f"Cross-document leakage in Trapdoor24: {doc1_diff}"


def test_asymmetric_burrow_decoupling_and_kv_parity() -> None:
    """Flagship Trapdoor invariant:
    Prompt tokens run R_burrow=0 (fast 5-block prefill) + answer trigger runs R_burrow=6
    MUST produce identical logits at the trigger position to running R_burrow=6 on EVERY token!
    """
    torch.manual_seed(123)
    cfg = _tiny_cfg()
    model = Trapdoor24Transformer(cfg).eval()
    prompt = torch.randint(2, 128, (1, 12))

    # 1. Full uncached forward running R_burrow=6 on ALL 12 tokens
    full_logits, _, _ = model(prompt, r_burrow=6, intra_doc_mask=False)
    ref_last = full_logits[:, -1, :]

    # 2. Asymmetric cached forward: prefix [0..10] runs R_burrow=0; trigger [11] runs R_burrow=6!
    cache = Trapdoor24KVCache(cfg, batch_size=1, max_seq_len=32, dtype=torch.float32, device="cpu")
    model(prompt[:, :-1], r_burrow=0, cache=cache)
    asym_logits, _, _ = model(prompt[:, -1:], r_burrow=6, cache=cache)
    got_last = asym_logits[:, -1, :]

    max_diff = (ref_last - got_last).abs().max().item()
    assert max_diff < 1e-5, f"Asymmetric burrow parity violated: max_diff={max_diff}"

    # 3. Also verify multi-token greedy parity between generate_asymmetric and step-by-step full R_burrow=6
    gen_asym = model.generate_asymmetric(prompt, max_new_tokens=4, r_burrow_answer=6)
    seq = prompt.clone()
    ref_gen = []
    for _ in range(4):
        lg, _, _ = model(seq, r_burrow=6, intra_doc_mask=False)
        nxt = lg[:, -1, :].argmax(dim=-1, keepdim=True)
        ref_gen.append(nxt)
        seq = torch.cat((seq, nxt), dim=1)
        if int(nxt.item()) == cfg.eos_id:
            break
    assert torch.equal(gen_asym, torch.cat(ref_gen, dim=1))


def test_diagnostics_kill_switches_muon_step_and_ckpt_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(7)
    cfg = _tiny_cfg()
    model = Trapdoor24Transformer(cfg)
    x = torch.randint(2, 128, (2, 12))
    y = torch.randint(2, 128, (2, 12))

    # Diagnostics + lane symmetry breaking (off-diag cosine < 0.9999) + early burrow readout
    logits, _, diag = model(x, r_burrow=6, return_diagnostics=True, return_early_burrow_at=4, track_load=True)
    assert diag is not None
    assert diag["r_burrow_executed"] == 6
    assert "early_logits" in diag and diag["early_logits"].shape == logits.shape
    assert diag["lane_mean_offdiag_cos"] < 0.999

    # Kill-switches run cleanly and change output distribution
    logits_col, _, _ = model(x, r_burrow=6, collapse_lanes=True)
    logits_frz, _, _ = model(x, r_burrow=6, freeze_burrow1_routing=True)
    assert (logits - logits_col).abs().max().item() > 1e-5
    assert logits_frz.shape == logits.shape

    # MuonAdamW backward + step + load-balance update
    opt = MuonAdamW(
        model.param_groups(0.1, use_muon=True, core_lr_mult=0.7),
        muon_lr=0.02,
        adam_lr=4e-4,
    )
    ce_sum, _, valid_cnt, z_sum = weighted_cross_entropy_sum_and_z_loss(logits, y)
    (ce_sum / max(1, valid_cnt) + z_sum / max(1, valid_cnt)).backward()
    opt.step()
    lb = model.update_load_balance_biases(1e-3)
    assert 0.0 <= lb["load_entropy"] <= 1.0001

    # Save & reload via models.load_model_from_ckpt
    tcfg = Trapdoor24TrainConfig(model=cfg)
    ckpt_p = tmp_path / "ckpt.pt"
    save_checkpoint(ckpt_p, model, opt, tcfg, step=1, tokens_seen=24, cumulative_flops=1e6, arch="trapdoor24")
    reloaded, ckpt = load_model_from_ckpt(ckpt_p, "cpu")
    assert isinstance(reloaded, Trapdoor24Transformer)
    assert ckpt["arch"] == "trapdoor24"
    model.eval()
    with torch.no_grad():
        l1, _, _ = model(x, r_burrow=4)
        l2, _, _ = reloaded(x, r_burrow=4)
    assert torch.allclose(l1, l2, atol=1e-6)
