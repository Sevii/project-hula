"""CPU unit tests for Stage-0 v3 compiler upgrades, mechanism controls, and E512_dual_emb."""

from __future__ import annotations

import numpy as np
import torch

from models.loop30.config import Loop30ModelConfig
from shared.spectral_graft.pilot import tensor_hash
from shared.spectral_graft.stage0_loop30 import (
    build_fitwide_consensus,
    compile_loop30_emb512_dual,
    compile_loop30_stage0,
    copy_shared_free_init_from_ref,
    linear_interp_consensus,
    same_token_shuffle_consensus,
)


def _synthetic_donor_setup(vocab: int = 128, d_m: int = 64, n_layers: int = 4, r_fit: int = 48):
    rng = np.random.default_rng(123)
    # 14 passages of length 24 (passages 5 and 12 are val under range(5, n, 7)).
    t_ids = [rng.integers(3, vocab, size=24).tolist() for _ in range(14)]
    n_tok = sum(len(x) for x in t_ids)
    donors = {}
    for k in ("d1", "d2"):
        z = [rng.normal(0, 1.0, size=(n_tok, r_fit)).astype(np.float32) for _ in range(n_layers + 1)]
        donors[k] = {
            "Z_pca": z,
            "emb_pca": rng.normal(0, 1.0, size=(vocab, r_fit)).astype(np.float32),
            "H_last_svd_u": rng.normal(0, 1.0, size=(n_tok, r_fit)).astype(np.float32),
            "head_last_svd": rng.normal(0, 1.0, size=(vocab, r_fit)).astype(np.float32),
        }
    cfg = Loop30ModelConfig(
        vocab_size=vocab,
        d_model=d_m,
        d_ff=256,
        n_q_heads=4,
        n_kv_heads=2,
        head_dim=d_m // 4,
        n_input_blocks=1,
        n_core_blocks=2,
        n_output_blocks=1,
        max_seq_len=128,
        mode="one_pass",
        intra_doc_mask=True,
    )
    return cfg, ["d1", "d2"], donors, t_ids, n_layers, r_fit


def test_mechanism_controls_preserve_endpoints_and_shared_hashes() -> None:
    cfg, dkeys, ddata, t_ids, n_layers, r_fit = _synthetic_donor_setup()
    device = torch.device("cpu")
    cons = build_fitwide_consensus(dkeys, ddata, t_ids, n_layers, r_fit, rank=16, device=device)
    cons_wide = build_fitwide_consensus(dkeys, ddata, t_ids, n_layers, r_fit, rank=48, device=device)

    v2_kw = dict(
        b0=5.0,
        univ_scale_end=4.0,
        dial_emb_std=0.05,
        out_emb_std=None,
        bias_emb_std=None,
        equalize_final_norm=True,
        free_out_std=0.005,
        n_proto=32,
        seed=1729,
    )
    m_ref, lay, lms_ref = compile_loop30_stage0(
        cfg, cons, t_ids, rank=16, device=device, readout_mode="dual_tied", wide_tok_emb_u=cons_wide["tok_emb_u"], **v2_kw
    )

    cons_sts, stats = same_token_shuffle_consensus(cons, t_ids, seed=1729 + 303)
    assert stats["moved_positions"] > 0
    assert np.array_equal(cons_sts["H_cons"][0], cons["H_cons"][0])
    assert np.array_equal(cons_sts["H_cons"][-1], cons["H_cons"][-1])
    # Validation tokens must remain untouched at intermediate layers too.
    for s in range(1, n_layers):
        assert np.array_equal(cons_sts["H_cons"][s][cons["val_mask"]], cons["H_cons"][s][cons["val_mask"]])

    m_sts, _, _ = compile_loop30_stage0(
        cfg,
        cons_sts,
        t_ids,
        rank=16,
        device=device,
        readout_mode="dual_tied",
        wide_tok_emb_u=cons_wide["tok_emb_u"],
        override_final_norm=m_ref.final_norm.weight.detach().numpy(),
        **v2_kw,
    )
    copy_shared_free_init_from_ref(m_sts, m_ref, lay, cur_ends=[x["cur_end"] for x in lms_ref])
    assert tensor_hash(m_sts.tok_emb.weight) == tensor_hash(m_ref.tok_emb.weight)
    assert tensor_hash(m_sts.final_norm.weight) == tensor_hash(m_ref.final_norm.weight)
    # Spine weights must differ!
    assert tensor_hash(m_sts.all_blocks()[0].wo.weight) != tensor_hash(m_ref.all_blocks()[0].wo.weight)

    cons_lin = linear_interp_consensus(cons, t_ids)
    assert np.array_equal(cons_lin["H_cons"][0], cons["H_cons"][0])
    assert np.array_equal(cons_lin["H_cons"][-1], cons["H_cons"][-1])
    fit_sf = cons["fit_mask"] & np.concatenate([np.arange(len(ids)) >= 1 for ids in t_ids])
    for s in range(1, n_layers):
        r_orig = np.sqrt(np.mean(np.sum(cons["H_cons"][s][fit_sf] ** 2, axis=1)))
        r_lin = np.sqrt(np.mean(np.sum(cons_lin["H_cons"][s][fit_sf] ** 2, axis=1)))
        assert abs(r_orig - r_lin) < 1e-4

    m_lin, _, _ = compile_loop30_stage0(
        cfg,
        cons_lin,
        t_ids,
        rank=16,
        device=device,
        readout_mode="dual_tied",
        wide_tok_emb_u=cons_wide["tok_emb_u"],
        override_final_norm=m_ref.final_norm.weight.detach().numpy(),
        **v2_kw,
    )
    copy_shared_free_init_from_ref(m_lin, m_ref, lay, cur_ends=[x["cur_end"] for x in lms_ref])
    assert tensor_hash(m_lin.tok_emb.weight) == tensor_hash(m_ref.tok_emb.weight)
    assert tensor_hash(m_lin.final_norm.weight) == tensor_hash(m_ref.final_norm.weight)


def test_multi_horizon_induction_is_strictly_val_invariant() -> None:
    cfg, dkeys, ddata, t_ids, n_layers, r_fit = _synthetic_donor_setup()
    device = torch.device("cpu")
    cons1 = build_fitwide_consensus(dkeys, ddata, t_ids, n_layers, r_fit, rank=16, device=device)

    # Mutate validation-passage states drastically in donor data and verify identical compiled weights!
    ddata2 = {
        k: {
            "Z_pca": [z.copy() for z in v["Z_pca"]],
            "emb_pca": v["emb_pca"].copy(),
            "H_last_svd_u": v["H_last_svd_u"].copy(),
            "head_last_svd": v["head_last_svd"].copy(),
        }
        for k, v in ddata.items()
    }
    vm = cons1["val_mask"]
    for k in dkeys:
        for s in range(n_layers + 1):
            ddata2[k]["Z_pca"][s][vm] *= -7.5
        ddata2[k]["H_last_svd_u"][vm] += 13.0
    cons2 = build_fitwide_consensus(dkeys, ddata2, t_ids, n_layers, r_fit, rank=16, device=device)

    kw = dict(
        rank=16,
        device=device,
        readout_mode="dual_tied",
        attn_mode="multi_horizon_induction",
        b0=5.0,
        univ_scale_end=4.0,
        dial_emb_std=0.05,
        out_emb_std=None,
        bias_emb_std=None,
        equalize_final_norm=True,
        free_out_std=0.005,
        n_proto=40,
        seed=1729,
    )
    m1, _, _ = compile_loop30_stage0(cfg, cons1, t_ids, **kw)
    m2, _, _ = compile_loop30_stage0(cfg, cons2, t_ids, **kw)
    for (n1, p1), (n2, p2) in zip(m1.named_parameters(), m2.named_parameters(), strict=True):
        assert n1 == n2
        assert torch.allclose(p1, p2, atol=1e-5), f"Val mutation leaked into {n1}"


def test_shared_tied_equalize_and_emb512_dual() -> None:
    cfg, dkeys, ddata, t_ids, n_layers, r_fit = _synthetic_donor_setup(d_m=64, r_fit=48)
    device = torch.device("cpu")
    cons = build_fitwide_consensus(dkeys, ddata, t_ids, n_layers, r_fit, rank=24, device=device)
    m_sh, lay_sh, _ = compile_loop30_stage0(
        cfg,
        cons,
        t_ids,
        rank=24,
        device=device,
        readout_mode="shared_tied",
        b0=5.0,
        univ_scale_end=4.0,
        dial_emb_std=0.05,
        out_emb_std=None,
        bias_emb_std=None,
        equalize_final_norm=True,
        free_out_std=0.005,
        n_proto=32,
        seed=1729,
    )
    fn_ro = float(m_sh.final_norm.weight[lay_sh.readout_slice].mean())
    fn_fr = float(m_sh.final_norm.weight[lay_sh.free_slice].mean())
    assert abs(fn_ro - fn_fr) < 1e-5

    m_e512 = compile_loop30_emb512_dual(cfg, dkeys, ddata, seed=1729)
    w = m_e512.tok_emb.weight.detach().numpy()
    assert w.shape == (cfg.vocab_size, cfg.d_model)
    assert np.isfinite(w).all()
    assert abs(float(np.sqrt(np.mean(w ** 2))) - cfg.init_std) < 1e-4
    # First 48 cols (emb) and last 16 cols (orthogonalized head) must be orthogonal across vocab rows!
    cross = np.abs(w[:, :48].T @ w[:, 48:]).max()
    assert cross < 1e-4, f"Expected orthogonal emb/head blocks, got max inner prod {cross}"
