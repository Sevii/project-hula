"""Shared Step-0 Front-End + Latch + Exit-Boundary + Coda Compiler for the Trapdoor/Mantis Family.

Handles every Trapdoor-descended architecture cleanly without altering a single parameter count:
  - Untied 4-Sync front end (`sync_blocks = 4`): Chameleon-38M, Mantis-Raptor, Osprey-50M, Mantis-50M
  - Tied 1-Sync front end (`sync_blocks = 1`):   Kestrel-25M, Firefly-27M, Trapdoor-24M, Mantis-Turbo, Nautilus-24M, Weaver-29M
  - Paired 2-Sync front end (`sync_blocks = 2`): Cuttlefish-31M

Crucial verified architectural details handled natively:
  1. 50% Partial RoPE (`rotary_dim = 32`) + Content-NoPE (`[32:64)`) + Per-Head QK-RMSNorm!
  2. Exact `ConvexAnchorGate` (`sync_anchor`) closed-loop forward replay between Sync passes!
  3. Exact `TrapdoorMemoryLatch` (`wk, wv, k_norm`) compiling associative `(K_mem, V_mem)` ONCE after `h_sync`!
  4. Exact `exit_boundary` (`RMS(pool) + alpha * RMS(h_sync)`) handling BEFORE `Coda` SwiGLU so the
     token-wise Coda FFN + `final_norm` are calibrated on exact post-exit_boundary residual states!
"""

from __future__ import annotations

import math
from typing import Any, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.trapdoor24.model import apply_partial_rope_single, parameter_free_rms
from shared.blocks import build_rope_cache
from shared.spectral_graft.stage0_loop30 import Stage0Layout
from shared.spectral_graft.zero_shot.adapters.dense_seq import (
    _install_final_norm_initial,
    build_tied_embedding_matrix,
    calibrate_final_norm_2d,
)
from shared.spectral_graft.zero_shot.core import (
    ZeroShotConfig,
    compile_attention_qkv,
    compile_swiglu_matrix,
    fit_ridge_auto,
    make_zero_shot_layout,
)


def _get_trapdoor_base(model: nn.Module):
    return model.base if hasattr(model, "base") else model


def _get_sync_blocks(base) -> list[nn.Module]:
    sc = base.sync_core
    if isinstance(sc, nn.ModuleList):
        return list(sc)
    return [sc]


def resample_h_cons(cons: dict[str, Any], n_layers: int) -> dict[str, Any]:
    """Resample `cons['H_cons']` cleanly onto `n_layers + 1` uniform depths."""
    h_orig = cons["H_cons"]
    if len(h_orig) == n_layers + 1:
        return cons
    n_src = len(h_orig) - 1
    out_h = []
    for s in range(n_layers + 1):
        f = s * n_src / float(max(1, n_layers))
        l0 = int(math.floor(f))
        l1 = min(n_src, l0 + 1)
        a = f - l0
        out_h.append(
            h_orig[l1 if s == n_layers else l0]
            if (s == n_layers or l0 == l1)
            else ((1.0 - a) * h_orig[l0] + a * h_orig[l1]).astype(np.float32)
        )
    out = dict(cons)
    out["H_cons"] = out_h
    return out


def _compile_partial_rope_dense_block(
    blk,
    *,
    depth_idx: int,
    x_in_seq: list[np.ndarray],
    x_in_pool: np.ndarray,
    y_target_pool: np.ndarray,
    fit_pool: np.ndarray,
    n_pool_copies: int,
    h0_cat: np.ndarray,
    t_ids_list: Sequence[Sequence[int]],
    fit_mask: np.ndarray,
    val_idx: set[int],
    layout: Stage0Layout,
    zcfg: ZeroShotConfig,
    rope_base: float,
    rmsnorm_eps: float,
    device: torch.device,
) -> dict[str, Any]:
    """Compile one `DensePartialRoPEBlock` (supports single-depth untied OR multi-step pooled tied Sync)."""
    d_m = blk.wq.in_features
    h_q = blk.n_q_heads
    h_kv = blk.n_kv_heads
    d_h = blk.head_dim
    r_dim = blk.rotary_dim
    d_ff = blk.w_gate.out_features
    rank = layout.rank

    x_first = np.concatenate(x_in_seq, axis=0)
    wq, wk, wv, qnw, knw = compile_attention_qkv(
        layer_idx=depth_idx,
        d_model=d_m,
        n_q_heads=h_q,
        n_kv_heads=h_kv,
        head_dim=d_h,
        rope_base=rope_base,
        rope_type="partial_nope",
        rotary_dim=r_dim,
        layout=layout,
        x_in_cat=x_first,
        h0_cat=h0_cat,
        t_ids_list=t_ids_list,
        fit_mask=fit_mask,
        val_idx=val_idx,
        rmsnorm_eps=rmsnorm_eps,
        attn_strength=zcfg.attn_strength,
        induction_strength=zcfg.induction_strength,
        use_true_prev_induction=zcfg.use_true_prev_induction,
        has_qk_norm=True,
    )
    with torch.no_grad():
        blk.attn_norm.weight.fill_(1.0)
        blk.mlp_norm.weight.fill_(1.0)
        blk.wq.weight.copy_(torch.from_numpy(wq))
        blk.wk.weight.copy_(torch.from_numpy(wk))
        blk.wv.weight.copy_(torch.from_numpy(wv))
        assert qnw is not None and knw is not None
        blk.q_norm.weight.copy_(torch.from_numpy(qnw))
        blk.k_norm.weight.copy_(torch.from_numpy(knw))

    # Exact Partial-RoPE + QK-Norm attention context across all pooled copies!
    offs = np.concatenate([[0], np.cumsum([len(x) for x in t_ids_list])])
    n_tok = int(offs[-1])
    ctx_chunks = []
    with torch.no_grad():
        for copy_i in range(n_pool_copies):
            x_c = x_in_pool[copy_i * n_tok : (copy_i + 1) * n_tok]
            for p_idx in range(len(t_ids_list)):
                xs = x_c[int(offs[p_idx]) : int(offs[p_idx + 1])]
                tl = xs.shape[0]
                cos_t, sin_t = build_rope_cache(tl, d_h, rope_base, device)
                z = blk.attn_norm(torch.from_numpy(xs[None]).to(device), "torch")
                q = blk.wq(z).view(1, tl, h_q, d_h).transpose(1, 2)
                k = blk.wk(z).view(1, tl, h_kv, d_h).transpose(1, 2)
                v = blk.wv(z).view(1, tl, h_kv, d_h).transpose(1, 2)
                q = apply_partial_rope_single(blk.q_norm(q), cos_t, sin_t, r_dim)
                k = apply_partial_rope_single(blk.k_norm(k), cos_t, sin_t, r_dim)
                ao = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=(h_q != h_kv))
                ctx_chunks.append(ao.transpose(1, 2).contiguous().view(tl, h_q * d_h).cpu().numpy())

    c_pool = np.concatenate(ctx_chunks, axis=0)
    y_a_pool = y_target_pool - x_in_pool[:, :rank]
    wo = np.zeros((d_m, h_q * d_h), dtype=np.float32)
    wo_u, lam_a = fit_ridge_auto(c_pool[fit_pool], y_a_pool[fit_pool], auto=zcfg.auto_ridge, fixed_ridge=zcfg.ridge_attn_fixed)
    wo[:rank, :] = wo_u.T
    with torch.no_grad():
        blk.wo.weight.copy_(torch.from_numpy(wo))

    xpa_pool = x_in_pool + (c_pool @ wo.T)
    y_m_pool = y_target_pool - xpa_pool[:, :rank]

    g, u, d, mlp_info = compile_swiglu_matrix(
        x_in_cat=xpa_pool,
        y_target=y_m_pool,
        fit_mask=fit_pool,
        d_model=d_m,
        d_ff=d_ff,
        layout=layout,
        rmsnorm_eps=rmsnorm_eps,
        use_kmeans=zcfg.use_kmeans_prototypes,
        use_bilinear=zcfg.use_bilinear_channels,
        auto_ridge=zcfg.auto_ridge,
        fixed_ridge=zcfg.ridge_mlp_fixed,
        seed=zcfg.seed + 53 * depth_idx,
    )
    with torch.no_grad():
        blk.w_gate.weight.copy_(torch.from_numpy(g))
        blk.w_up.weight.copy_(torch.from_numpy(u))
        blk.w_down.weight.copy_(torch.from_numpy(d))

    return {"ridge_attn": lam_a, "ridge_mlp": mlp_info["ridge_mlp"], "cur_end": mlp_info["cur_end"]}


@torch.no_grad()
def compile_trapdoor_frontend_and_latch(
    model: nn.Module,
    cons: dict[str, Any],
    t_ids_list: Sequence[Sequence[int]],
    zcfg: ZeroShotConfig,
    device: torch.device,
    *,
    n_burrow_depths: int = 0,
) -> dict[str, Any]:
    """Compile `tok_emb`, `Prelude`, `Sync x 4` (tied or untied), and `MemoryLatch` for any Trapdoor model.

    Allocates depths `0..5` (`1 Prelude + 4 Sync`) plus `n_burrow_depths` for the Burrow core
    plus `1` final depth for `Coda` (total `n_total = 6 + n_burrow_depths` depths!).
    Returns exact propagated `h_sync_seq`, `k_mem_list`, `v_mem_list`, `layout`, `emb_meta`, `cons_use`.
    """
    base = _get_trapdoor_base(model)
    cfg = model.cfg
    d_m = int(cfg.d_model)
    d_h = int(cfg.head_dim)
    r_sync = int(cfg.r_sync)
    n_total = 1 + r_sync + int(n_burrow_depths) + 1  # Prelude + Sync x r_sync + Burrow + Coda

    cons_use = resample_h_cons(cons, n_total)
    layout = make_zero_shot_layout(d_m, zcfg.rank, zcfg.readout_mode, b0=zcfg.b0)
    rank = layout.rank
    rng = np.random.default_rng(zcfg.seed + 13)

    emb_meta = build_tied_embedding_matrix(
        vocab_size=int(cfg.vocab_size),
        d_model=d_m,
        layout=layout,
        cons=cons_use,
        zcfg=zcfg,
        n_layers=n_total,
        rmsnorm_eps=float(cfg.rmsnorm_eps),
        rng=rng,
    )
    tok_emb = emb_meta["tok_emb"]
    h_cons = emb_meta["h_cons"]
    fit_mask = cons_use["fit_mask"]
    val_mask = cons_use["val_mask"]
    val_idx = cons_use["val_idx"]

    with torch.no_grad():
        base.tok_emb.weight.copy_(torch.from_numpy(tok_emb).to(device))

    x_clean = [tok_emb[np.array(ids, dtype=np.int64)].copy() for ids in t_ids_list]
    h0_cat = np.concatenate(x_clean, axis=0)[:, :rank].copy()
    layer_metrics: list[dict[str, Any]] = []

    def _run_block_seq(blk, seqs: list[np.ndarray]) -> list[np.ndarray]:
        out_s = []
        for xs in seqs:
            tl = xs.shape[0]
            cos_t, sin_t = build_rope_cache(tl, d_h, float(cfg.rope_base), device)
            xt = torch.from_numpy(xs[None]).to(device)
            yt = blk(xt, cos_t, sin_t, rmsnorm_backend="torch", swiglu_backend="torch")
            out_s.append(yt[0].cpu().numpy())
        return out_s

    # 1. Prelude (depth 0 -> 1)
    x0_cat = np.concatenate(x_clean, axis=0)
    p_info = _compile_partial_rope_dense_block(
        base.prelude,
        depth_idx=0,
        x_in_seq=x_clean,
        x_in_pool=x0_cat,
        y_target_pool=h_cons[1],
        fit_pool=fit_mask,
        n_pool_copies=1,
        h0_cat=h0_cat,
        t_ids_list=t_ids_list,
        fit_mask=fit_mask,
        val_idx=val_idx,
        layout=layout,
        zcfg=zcfg,
        rope_base=float(cfg.rope_base),
        rmsnorm_eps=float(cfg.rmsnorm_eps),
        device=device,
    )
    e_seq = _run_block_seq(base.prelude, x_clean)
    e_cat = np.concatenate(e_seq, axis=0)
    vc = float(np.sum(e_cat[val_mask, :rank] * h_cons[1][val_mask]) / (np.linalg.norm(e_cat[val_mask, :rank]) * np.linalg.norm(h_cons[1][val_mask]) + 1e-9))
    layer_metrics.append({"stage": "prelude", "depth": 0, "val_cos": round(vc, 4), **p_info})

    # 2. Sync x 4 (handles untied sync_blocks == 4, paired sync_blocks == 2, OR tied sync_blocks == 1!)
    sync_blks = _get_sync_blocks(base)
    n_sync_blks = len(sync_blks)
    h_sync_seq = [xs.copy() for xs in e_seq]

    if n_sync_blks == r_sync:
        # Untied: compile each Sync block sequentially with exact closed-loop SyncAnchor replay!
        for r in range(r_sync):
            if r > 0:
                h_anc = []
                for hs, es in zip(h_sync_seq, e_seq, strict=True):
                    out_a, _ = base.sync_anchor(
                        torch.from_numpy(hs[None]).to(device), torch.from_numpy(es[None]).to(device)
                    )
                    h_anc.append(out_a[0].cpu().numpy())
                h_sync_seq = h_anc
            hs_cat = np.concatenate(h_sync_seq, axis=0)
            s_info = _compile_partial_rope_dense_block(
                sync_blks[r],
                depth_idx=1 + r,
                x_in_seq=h_sync_seq,
                x_in_pool=hs_cat,
                y_target_pool=h_cons[2 + r],
                fit_pool=fit_mask,
                n_pool_copies=1,
                h0_cat=h0_cat,
                t_ids_list=t_ids_list,
                fit_mask=fit_mask,
                val_idx=val_idx,
                layout=layout,
                zcfg=zcfg,
                rope_base=float(cfg.rope_base),
                rmsnorm_eps=float(cfg.rmsnorm_eps),
                device=device,
            )
            h_sync_seq = _run_block_seq(sync_blks[r], h_sync_seq)
            ho = np.concatenate(h_sync_seq, axis=0)
            vc = float(np.sum(ho[val_mask, :rank] * h_cons[2 + r][val_mask]) / (np.linalg.norm(ho[val_mask, :rank]) * np.linalg.norm(h_cons[2 + r][val_mask]) + 1e-9))
            layer_metrics.append({"stage": f"sync_{r}", "depth": 1 + r, "val_cos": round(vc, 4), **s_info})
    else:
        # Tied (1 block x 4) or Paired (2 blocks x 2): compile each distinct Sync block on its pooled passes!
        for b_i in range(n_sync_blks):
            passes_for_b = [r for r in range(r_sync) if (r % n_sync_blks) == b_i]
            x_in_l, y_tgt_l = [], []
            for r in passes_for_b:
                if r == 0:
                    xp = e_cat.copy()
                else:
                    xp = e_cat.copy()
                    xp[:, :rank] = h_cons[1 + r]
                    out_a, _ = base.sync_anchor(
                        torch.from_numpy(xp[None]).to(device), torch.from_numpy(e_cat[None]).to(device)
                    )
                    xp = out_a[0].cpu().numpy()
                x_in_l.append(xp)
                y_tgt_l.append(h_cons[2 + r])
            x_pool = np.concatenate(x_in_l, axis=0)
            y_pool = np.concatenate(y_tgt_l, axis=0)
            fit_pool = np.tile(fit_mask, len(passes_for_b))
            _compile_partial_rope_dense_block(
                sync_blks[b_i],
                depth_idx=1 + b_i,
                x_in_seq=e_seq,
                x_in_pool=x_pool,
                y_target_pool=y_pool,
                fit_pool=fit_pool,
                n_pool_copies=len(passes_for_b),
                h0_cat=h0_cat,
                t_ids_list=t_ids_list,
                fit_mask=fit_mask,
                val_idx=val_idx,
                layout=layout,
                zcfg=zcfg,
                rope_base=float(cfg.rope_base),
                rmsnorm_eps=float(cfg.rmsnorm_eps),
                device=device,
            )
        # Replay exact 4-step tied Sync loop with SyncAnchor!
        h_sync_seq = [xs.copy() for xs in e_seq]
        for r in range(r_sync):
            if r > 0:
                h_anc = []
                for hs, es in zip(h_sync_seq, e_seq, strict=True):
                    out_a, _ = base.sync_anchor(
                        torch.from_numpy(hs[None]).to(device), torch.from_numpy(es[None]).to(device)
                    )
                    h_anc.append(out_a[0].cpu().numpy())
                h_sync_seq = h_anc
            h_sync_seq = _run_block_seq(sync_blks[r % n_sync_blks], h_sync_seq)
            ho = np.concatenate(h_sync_seq, axis=0)
            vc = float(np.sum(ho[val_mask, :rank] * h_cons[2 + r][val_mask]) / (np.linalg.norm(ho[val_mask, :rank]) * np.linalg.norm(h_cons[2 + r][val_mask]) + 1e-9))
            layer_metrics.append({"stage": f"sync_tied_{r}", "depth": 1 + r, "val_cos": round(vc, 4)})

    # 3. Compile TrapdoorMemoryLatch (K_mem, V_mem) from exact `h_sync_seq`!
    hs_final_cat = np.concatenate(h_sync_seq, axis=0)
    _, wk_l, wv_l, _, knw_l = compile_attention_qkv(
        layer_idx=1 + r_sync,  # odd depth => puts induction/content keys in NoPE half!
        d_model=d_m,
        n_q_heads=int(cfg.n_q_heads),
        n_kv_heads=int(cfg.n_kv_heads),
        head_dim=d_h,
        rope_base=float(cfg.rope_base),
        rope_type="partial_nope",
        rotary_dim=int(cfg.rotary_dim),
        layout=layout,
        x_in_cat=hs_final_cat,
        h0_cat=h0_cat,
        t_ids_list=t_ids_list,
        fit_mask=fit_mask,
        val_idx=val_idx,
        rmsnorm_eps=float(cfg.rmsnorm_eps),
        attn_strength=zcfg.attn_strength,
        induction_strength=zcfg.induction_strength,
        use_true_prev_induction=zcfg.use_true_prev_induction,
        has_qk_norm=True,
    )
    with torch.no_grad():
        base.latch.norm.weight.fill_(1.0)
        base.latch.wk.weight.copy_(torch.from_numpy(wk_l).to(device))
        base.latch.wv.weight.copy_(torch.from_numpy(wv_l).to(device))
        assert knw_l is not None
        base.latch.k_norm.weight.copy_(torch.from_numpy(knw_l).to(device))

    # Materialize exact `(k_mem, v_mem)` per anchor passage for Burrow core compilation!
    k_mem_list, v_mem_list = [], []
    for hs in h_sync_seq:
        tl = hs.shape[0]
        cos_t, sin_t = build_rope_cache(tl, d_h, float(cfg.rope_base), device)
        km, vm = base.latch(torch.from_numpy(hs[None]).to(device), cos_t, sin_t, rmsnorm_backend="torch")
        k_mem_list.append(km)
        v_mem_list.append(vm)

    return {
        "layout": layout,
        "emb_meta": emb_meta,
        "cons_use": cons_use,
        "n_total": n_total,
        "h0_cat": h0_cat,
        "e_seq": e_seq,
        "h_sync_seq": h_sync_seq,
        "k_mem_list": k_mem_list,
        "v_mem_list": v_mem_list,
        "layer_metrics": layer_metrics,
    }


@torch.no_grad()
def compile_trapdoor_coda_and_finalize(
    model: nn.Module,
    fe: dict[str, Any],
    post_burrow_seq: list[np.ndarray],
    t_ids_list: Sequence[Sequence[int]],
    zcfg: ZeroShotConfig,
    device: torch.device,
    *,
    forward_kwargs: dict[str, Any] | None = None,
    use_exit_boundary: bool = True,
    exit_alpha: float = 0.1,
) -> dict[str, Any]:
    """Compile Trapdoor `Coda` SwiGLU (handling exact `exit_boundary` scale!) and calibrate `final_norm`.

    CRITICAL DETAIL:
      When `use_exit_boundary=True` (Mantis-Turbo/Raptor/Chameleon/Firefly/Nautilus/Cuttlefish/Weaver),
      the model computes `h_in = RMS(pool) + alpha * RMS(h_sync)` right before `Coda`!
      Notice `RMS(pool)` has `d_star` normalized to `b0 / rms_pool` (~0.25–0.9), NOT raw `b0 = 5.0`!
      By compiling `Coda` directly on the exact post-`exit_boundary` tensor `h_coda_in`, `Coda` learns
      the exact `H_cons[L]` readout + `c_bias_target` bias rail cleanly with zero norm mismatch!
    """
    base = _get_trapdoor_base(model)
    cfg = model.cfg
    d_m = int(cfg.d_model)
    coda = base.coda
    layout: Stage0Layout = fe["layout"]
    emb_meta = fe["emb_meta"]
    cons_use = fe["cons_use"]
    h_cons = emb_meta["h_cons"]
    h_readout_shared_use = emb_meta["h_readout_shared_use"]
    fit_mask = cons_use["fit_mask"]
    val_mask = cons_use["val_mask"]
    val_idx = cons_use["val_idx"]
    rank = layout.rank
    eps = float(cfg.rmsnorm_eps)

    # Set clean uniform lane readout (or identity if single-lane) so pooling preserves the spine cleanly
    if coda.w_ro is not None and coda.b_ro is not None:
        coda.w_ro.zero_()
        coda.b_ro.zero_()

    # Apply exact exit_boundary to `post_burrow_seq` so `h_coda_in` matches forward() bit-for-bit!
    h_coda_in_seq: list[np.ndarray] = []
    for pb, hs in zip(post_burrow_seq, fe["h_sync_seq"], strict=True):
        if use_exit_boundary:
            p_t = torch.from_numpy(pb).float()
            h_t = torch.from_numpy(hs).float()
            res = parameter_free_rms(p_t, eps)
            if exit_alpha != 0.0:
                res = res + float(exit_alpha) * parameter_free_rms(h_t, eps)
            h_coda_in_seq.append(res.numpy().astype(np.float32))
        else:
            h_coda_in_seq.append(pb.astype(np.float32, copy=True))

    hc_cat = np.concatenate(h_coda_in_seq, axis=0)
    # Effective ballast rail value inside `hc_cat[:, d_star]` (exact mean on fit tokens!)
    eff_b0 = float(np.mean(hc_cat[fit_mask, layout.d_star]))
    coda_layout = Stage0Layout(
        d_model=layout.d_model,
        rank=layout.rank,
        readout_mode=layout.readout_mode,
        d_bias=layout.d_bias,
        d_star=layout.d_star,
        b0=eff_b0,
    )

    is_dual = layout.readout_mode == "dual_tied"
    # Note: Coda is residual: `h_out = h_coda_in + w_down(swiglu(w_gate(norm(h_coda_in)), w_up(norm(h_coda_in))))`
    # For dual_tied: we want `h_out[:, rank:2*rank] ≈ h_cons[-1]` AND `h_out[:, d_bias] ≈ c_bias_target`.
    # Target delta for `rank:2*rank` is `h_cons[-1] - hc_cat[:, rank:2*rank]`!
    # Target delta for `d_bias` is `c_bias_target - hc_cat[:, d_bias]`!
    # We achieve BOTH directly by regressing `y_full_target` onto `[0:rank]` + `[rank:2*rank]` + `[d_bias]`!
    # Wait: even cleaner — in `compile_swiglu_matrix`, reserve `1 + rank` cancel rows (if `eff_b0 > 1e-3`)
    # OR solve `y_dual_delta = h_cons[-1] - hc_cat[:, rank:2*rank]` directly so ZERO cancel rows are wasted
    # when `d_ff_coda = 1280`! Let's check: does `hc_cat[:, rank:2*rank]` need explicit cancel rows?
    # Wait: `hc_cat[:, rank:2*rank]` is the initial readout embedding `E_out[tok_i]` normalized by RMS!
    # If we reserve cancel rows when `d_ff_coda >= 1 + 2*rank + 256`, exact cancellation removes 100% of
    # `E_out[tok_i]` (eliminating ANY residual self-token echo!).
    d_ff_coda = int(coda.w_gate.out_features)
    can_cancel = (eff_b0 > 1e-3) and (d_ff_coda >= (1 + rank + (rank + 1 if is_dual else 1) + 128))
    reserve_cancel = ((rank + 1) if is_dual else 1) if can_cancel else 0

    y_spine = (h_readout_shared_use - hc_cat[:, :rank]) if (not is_dual) else (h_cons[-1] - hc_cat[:, :rank])
    if is_dual:
        extra_tgt = h_cons[-1] if can_cancel else (h_cons[-1] - hc_cat[:, rank : 2 * rank])
        extra_sl = slice(rank, 2 * rank)
    else:
        extra_tgt = None
        extra_sl = None

    g, u, d, mlp_info = compile_swiglu_matrix(
        x_in_cat=hc_cat,
        y_target=y_spine,
        fit_mask=fit_mask,
        d_model=d_m,
        d_ff=d_ff_coda,
        layout=coda_layout,
        rmsnorm_eps=eps,
        use_kmeans=zcfg.use_kmeans_prototypes,
        use_bilinear=zcfg.use_bilinear_channels,
        auto_ridge=zcfg.auto_ridge,
        fixed_ridge=zcfg.ridge_mlp_fixed,
        reserve_rows=reserve_cancel,
        extra_target=extra_tgt,
        extra_out_slice=extra_sl,
        seed=zcfg.seed + 777,
    )

    cur_end = int(mlp_info["cur_end"])
    c_bias_tgt = float(emb_meta["c_bias_target"])
    rms_c_fit = np.sqrt(np.mean(hc_cat[fit_mask] ** 2, axis=1) + eps)
    rms_c_mean = float(np.mean(rms_c_fit))
    z_rail_c = float(np.mean(eff_b0 / rms_c_fit))
    s_lin = 3.0
    c_lin = s_lin / (1.0 + math.exp(-s_lin))

    if can_cancel and z_rail_c > 1e-4:
        # Exact cancel of `hc_cat[:, d_bias]` + write exact `c_bias_tgt`
        g[cur_end, layout.d_star] = s_lin / z_rail_c
        u[cur_end, layout.d_bias] = 1.0 / c_lin
        d[layout.d_bias, cur_end] = -rms_c_mean
        d[layout.d_bias, 0] = c_bias_tgt
        cur_end += 1
        if is_dual:
            for j in range(rank):
                row = cur_end + j
                g[row, layout.d_star] = s_lin / z_rail_c
                u[row, rank + j] = 1.0 / c_lin
                d[rank + j, row] = -rms_c_mean
            cur_end += rank
    elif z_rail_c > 1e-4:
        # Still write constant bias target cleanly on row 0 (and cancel bias if 1 row available)
        if cur_end < d_ff_coda:
            g[cur_end, layout.d_star] = s_lin / z_rail_c
            u[cur_end, layout.d_bias] = 1.0 / c_lin
            d[layout.d_bias, cur_end] = -rms_c_mean
        d[layout.d_bias, 0] = c_bias_tgt

    with torch.no_grad():
        coda.coda_norm.weight.fill_(1.0)
        coda.w_gate.weight.copy_(torch.from_numpy(g).to(device))
        coda.w_up.weight.copy_(torch.from_numpy(u).to(device))
        coda.w_down.weight.copy_(torch.from_numpy(d).to(device))

    # Propagate exact Coda forward to obtain `x_fin_fit` for initial `final_norm`
    x_fin_l = []
    for hc in h_coda_in_seq:
        ht = torch.from_numpy(hc[None]).to(device)
        zt = coda.coda_norm(ht, "torch")
        out_t = ht + coda.w_down(F.silu(coda.w_gate(zt)) * coda.w_up(zt))
        x_fin_l.append(out_t[0].cpu().numpy())
    x_fin_cat = np.concatenate(x_fin_l, axis=0)
    ev = x_fin_cat[:, rank : 2 * rank] if is_dual else x_fin_cat[:, :rank]
    tg = h_cons[-1] if is_dual else h_readout_shared_use
    vc = float(np.sum(ev[val_mask] * tg[val_mask]) / (np.linalg.norm(ev[val_mask]) * np.linalg.norm(tg[val_mask]) + 1e-9))
    fe["layer_metrics"].append({"stage": "coda", "val_cos": round(vc, 4), "can_cancel": can_cancel, **mlp_info})

    _install_final_norm_initial(model, layout, x_fin_cat[fit_mask], emb_meta, rmsnorm_eps=eps)
    cal_info = calibrate_final_norm_2d(
        model, layout, t_ids_list, val_idx, device, forward_kwargs=forward_kwargs
    )
    return {
        "layers": fe["layer_metrics"],
        "calibration": cal_info,
        "layout": layout.to_dict(),
    }
