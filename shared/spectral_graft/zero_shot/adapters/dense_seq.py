"""Step-0 ('from zero') spectral graft compilers for Dense Sequential & Cross-Attn Loop models:
  1. Loop30 Stage 1 (one_pass, 8 untied blocks, d=512, d_ff=1536)
  2. Loop30 Stage 2 (two_pass_gated, 2 in + 4 core x 2 + 2 out, 12 effective blocks)
  3. ProbeLoop-50M (warmstart & probeloop, d=640, d_ff=2240, 2 in + 4 cross-attn core + 2 out)
  4. Universal Embedding-Only Control (`compile_emb_only_universal`) for any architecture width.
"""

from __future__ import annotations

import math
from typing import Any, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.loop30.config import LOOP30_STAGE1_EXACT_PARAMS, LOOP30_STAGE2_EXACT_PARAMS, Loop30ModelConfig
from models.loop30.model import Loop30Transformer
from models.probeloop50.config import PROBELOOP50_EXACT_PARAMS, PROBELOOP50_WARMSTART_EXACT_PARAMS, ProbeLoop50ModelConfig
from models.probeloop50.model import ProbeLoop50Transformer
from shared.blocks import build_rope_cache
from shared.spectral_graft.stage0_loop30 import (
    Stage0Layout,
    golden_section_min,
    orthogonal_procrustes_np,
    rms_np,
)
from shared.spectral_graft.zero_shot.core import (
    ZeroShotConfig,
    compile_attention_qkv,
    compile_swiglu_matrix,
    fit_ridge_auto,
    make_zero_shot_layout,
)
from shared.spectral_graft.zero_shot.eval_suite import get_final_norm_module, get_tok_emb, model_logits


def build_tied_embedding_matrix(
    *,
    vocab_size: int,
    d_model: int,
    layout: Stage0Layout,
    cons: dict[str, Any],
    zcfg: ZeroShotConfig,
    n_layers: int,
    rmsnorm_eps: float = 1e-6,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Build strictly tied `[V, d_model]` embedding matrix & readout scaling parameters."""
    rank = layout.rank
    d_bias, d_star = layout.d_bias, layout.d_star
    b0_val = layout.b0
    free_lo, free_hi = layout.free_slice.start, layout.free_slice.stop
    n_free = free_hi - free_lo

    h_cons_orig = cons["H_cons"]
    orig_end = float(np.sqrt(np.mean(np.sum(h_cons_orig[-1][cons["fit_mask"]] ** 2, axis=1)))) + 1e-8
    orig_start = float(np.sqrt(np.mean(np.sum(h_cons_orig[0][cons["fit_mask"]] ** 2, axis=1)))) + 1e-8
    new_scales = np.linspace(1.0, float(zcfg.univ_scale_end), n_layers + 1)
    h_cons: list[np.ndarray] = []
    for s in range(n_layers + 1):
        cur_rms = float(np.sqrt(np.mean(np.sum(h_cons_orig[s][cons["fit_mask"]] ** 2, axis=1)))) + 1e-8
        h_cons.append((h_cons_orig[s] * float(new_scales[s] / cur_rms)).astype(np.float32))

    # Rescale tok_emb_u to match h_cons[0] norm
    tok_emb_u = cons["tok_emb_u"].astype(np.float32) * float(1.0 / orig_start)
    lm_head_u = cons["lm_head_u"].astype(np.float32)
    lm_bias_u = cons["lm_bias_u"].astype(np.float32)
    lm_head_rms = float(np.sqrt(np.mean(lm_head_u * lm_head_u))) + 1e-8
    lm_bias_rms = float(np.sqrt(np.mean(lm_bias_u * lm_bias_u))) + 1e-8

    c_bias_target = min(4.0, 0.25 * b0_val)
    is_dual = layout.readout_mode == "dual_tied"
    rg_init = float(cons["readout_gain"]) if is_dual else float(cons["readout_gain_shared"])

    h_readout_shared_use = cons["H_readout_shared"].astype(np.float32)
    shared_readout_scale = 1.0
    if not is_dual:
        h_sh_rms = float(np.sqrt(np.mean(np.sum(h_readout_shared_use[cons["fit_mask"]] ** 2, axis=1)))) + 1e-6
        shared_readout_scale = h_sh_rms / max(1e-6, float(zcfg.univ_scale_end))
        h_readout_shared_use = (h_readout_shared_use / shared_readout_scale).astype(np.float32)

    est_fin_sq = (
        (2.0 if is_dual else 1.0) * (float(zcfg.univ_scale_end) ** 2)
        + b0_val ** 2
        + c_bias_target ** 2
        + n_free * (float(zcfg.dial_emb_std) ** 2)
    )
    est_rms_d = math.sqrt(est_fin_sq / float(d_model) + rmsnorm_eps)
    est_rms_r = float(zcfg.univ_scale_end) / math.sqrt(float(rank))

    if is_dual:
        out_std_use = float(np.clip(rg_init * lm_head_rms * (est_rms_d / max(1e-6, est_rms_r)), 0.04, 0.30))
        bias_std_use = float(np.clip(rg_init * lm_bias_rms * (est_rms_d / max(1e-6, c_bias_target)), 0.05, 0.45))
    else:
        out_std_use = 0.10
        bias_std_use = float(np.clip(lm_bias_rms / max(1e-6, c_bias_target * shared_readout_scale), 0.05, 0.45))

    tok_emb = np.zeros((vocab_size, d_model), dtype=np.float32)
    tok_emb[:, :rank] = tok_emb_u

    bias_scale = lm_bias_rms / bias_std_use
    tok_emb[:, d_bias] = lm_bias_u / bias_scale

    out_emb_scale = 1.0
    if is_dual:
        out_emb_scale = lm_head_rms / out_std_use
        tok_emb[:, rank : 2 * rank] = lm_head_u / out_emb_scale

    if n_free > 0 and zcfg.dial_emb_std > 0.0:
        tok_emb[:, free_lo:free_hi] = rng.normal(
            0.0, float(zcfg.dial_emb_std), size=(vocab_size, n_free)
        ).astype(np.float32)

    tok_emb[:, d_star] = b0_val

    return {
        "tok_emb": tok_emb,
        "h_cons": h_cons,
        "h_readout_shared_use": h_readout_shared_use,
        "shared_readout_scale": shared_readout_scale,
        "out_emb_scale": out_emb_scale,
        "bias_scale": bias_scale,
        "c_bias_target": c_bias_target,
        "rg_init": rg_init,
    }


@torch.no_grad()
def calibrate_final_norm_2d(
    model: nn.Module,
    layout: Stage0Layout,
    t_ids_list: Sequence[Sequence[int]],
    val_idx: set[int],
    device: torch.device,
    *,
    forward_kwargs: dict[str, Any] | None = None,
    max_fit_tokens: int = 3072,
    is_gemma48: bool = False,
) -> dict[str, float]:
    """Fit-only 2-scalar `(alpha_readout, alpha_bias)` calibration on actual compiled hidden states!

    Because compiled layers slightly attenuate contextual readout relative to the exact constant
    unigram bias rail, independently tuning these 2 scalars (strictly on fit passages) yields a
    clean, zero-overfitting Step-0 BPB reduction across all architectures.
    """
    norm_mod = get_final_norm_module(model)
    emb_w = get_tok_emb(model).weight
    assert norm_mod is not None and norm_mod.weight is not None

    was_training = model.training
    model.eval()
    captured: list[torch.Tensor] = []
    hook = norm_mod.register_forward_pre_hook(lambda _m, args: captured.append(args[0][0].detach().float()))

    pre_h_list: list[torch.Tensor] = []
    y_list: list[torch.Tensor] = []
    tot = 0
    try:
        for i, ids in enumerate(t_ids_list):
            if i in val_idx or len(ids) < 2:
                continue
            captured.clear()
            t_in = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
            model_logits(model, t_in, forward_kwargs=forward_kwargs, intra_doc_mask=False)
            if captured:
                pre_h_list.append(captured[-1])
                y_list.append(torch.tensor(ids[1:], dtype=torch.long, device=device))
                tot += len(ids) - 1
            if tot >= max_fit_tokens:
                break
    finally:
        hook.remove()
        model.train(was_training)

    if not pre_h_list:
        return {"alpha_readout": 1.0, "alpha_bias": 1.0}

    x_pre = torch.cat(pre_h_list, dim=0)  # [N, D]
    y_cat = torch.cat(y_list, dim=0)
    eps = float(getattr(norm_mod, "eps", 1e-6))
    x_rms = x_pre * torch.rsqrt(x_pre.pow(2).mean(dim=-1, keepdim=True) + eps)

    w_cur = norm_mod.weight.detach().float()
    d_m = w_cur.shape[0]
    m_ro = torch.zeros(d_m, device=device, dtype=torch.float32)
    m_ro[layout.readout_slice] = 1.0
    m_bi = torch.zeros(d_m, device=device, dtype=torch.float32)
    m_bi[layout.d_bias] = 1.0
    m_other = (1.0 - m_ro - m_bi).clamp_min(0.0)

    e_f = emb_w.detach().float()
    lg_ro = (x_rms * (w_cur * m_ro)[None, :]) @ e_f.T
    lg_bi = (x_rms * (w_cur * m_bi)[None, :]) @ e_f.T
    lg_ot = (x_rms * (w_cur * m_other)[None, :]) @ e_f.T

    if is_gemma48:
        log_sc = float(model.logit_log_scale.detach().item())
        cap = float(model.cfg.logit_softcap)
        base_s = math.exp(log_sc)

        def _ce_2d(gr: float, gb: float) -> float:
            raw = base_s * (gr * lg_ro + gb * lg_bi + lg_ot)
            capped = cap * torch.tanh(raw / cap)
            return float(F.cross_entropy(capped, y_cat).item())
    else:
        def _ce_2d(gr: float, gb: float) -> float:
            return float(F.cross_entropy(gr * lg_ro + gb * lg_bi + lg_ot, y_cat).item())

    # 3 rounds of alternating golden-section search (exact, deterministic, ~50 ms).
    gr, gb = 1.0, 1.0
    for _ in range(3):
        gr = golden_section_min(lambda g: _ce_2d(g, gb), lo=0.1, hi=5.0, iters=24)
        gb = golden_section_min(lambda g: _ce_2d(gr, g), lo=0.05, hi=4.0, iters=24)

    norm_mod.weight[layout.readout_slice].mul_(gr)
    norm_mod.weight[layout.d_bias].mul_(gb)
    return {"alpha_readout": round(gr, 4), "alpha_bias": round(gb, 4), "fit_ce": round(_ce_2d(gr, gb), 4)}


def _install_final_norm_initial(
    model: nn.Module,
    layout: Stage0Layout,
    x_fin_fit: np.ndarray,
    emb_meta: dict[str, Any],
    rmsnorm_eps: float = 1e-6,
) -> None:
    """Set analytical initial `final_norm.weight` before 2D fit-only fine calibration."""
    d_m = layout.d_model
    rank = layout.rank
    d_bias, d_star = layout.d_bias, layout.d_star
    rms_d_mean = float(np.mean(np.sqrt(np.mean(x_fin_fit ** 2, axis=1) + rmsnorm_eps)))

    norm_final = np.zeros((d_m,), dtype=np.float32)
    norm_final[d_star] = 0.0
    if layout.readout_mode == "dual_tied":
        rg = float(emb_meta["rg_init"])
        rms_r_mean = float(np.mean(np.sqrt(np.mean(x_fin_fit[:, rank : 2 * rank] ** 2, axis=1) + 1e-6)))
        norm_final[:rank] = 0.0
        norm_final[rank : 2 * rank] = rg * float(emb_meta["out_emb_scale"]) * (rms_d_mean / rms_r_mean)
        norm_final[d_bias] = rg * float(emb_meta["bias_scale"]) * (rms_d_mean / float(emb_meta["c_bias_target"]))
    else:
        rg = float(emb_meta["rg_init"])
        norm_final[:rank] = rg * float(emb_meta["shared_readout_scale"]) * rms_d_mean
        norm_final[d_bias] = rg * float(emb_meta["bias_scale"]) * (rms_d_mean / float(emb_meta["c_bias_target"]))
    # Zero free dims at readout for pure Step-0 quality (zero dead random logit noise!)
    norm_final[layout.free_slice] = 0.0

    norm_mod = get_final_norm_module(model)
    assert norm_mod is not None and norm_mod.weight is not None
    with torch.no_grad():
        norm_mod.weight.copy_(torch.from_numpy(norm_final).to(norm_mod.weight.device, dtype=norm_mod.weight.dtype))


def _apply_last_layer_cancel_rows(
    gate: np.ndarray,
    up: np.ndarray,
    down: np.ndarray,
    cur_end: int,
    *,
    xpa_cat: np.ndarray,
    fit_mask: np.ndarray,
    layout: Stage0Layout,
    c_bias_target: float,
    rmsnorm_eps: float = 1e-6,
) -> int:
    """Write exact cancellation rows for initial `D_BIAS` and (in `dual_tied`) initial readout slice."""
    d_bias, d_star = layout.d_bias, layout.d_star
    b0_val = layout.b0
    rms_pa_fit = np.sqrt(np.mean(xpa_cat[fit_mask] ** 2, axis=1) + rmsnorm_eps)
    rms_pa_mean = float(np.mean(rms_pa_fit))
    z_rail_pa = float(np.mean(b0_val / rms_pa_fit))
    if abs(z_rail_pa) < 1e-4:
        return cur_end

    s_lin = 3.0
    c_lin = s_lin / (1.0 + math.exp(-s_lin))

    # Cancel x_0[:, d_bias] and write constant `c_bias_target`
    gate[cur_end, d_star] = s_lin / z_rail_pa
    up[cur_end, d_bias] = 1.0 / c_lin
    down[d_bias, cur_end] = -rms_pa_mean
    down[d_bias, 0] = c_bias_target
    cur_end += 1

    if layout.readout_mode == "dual_tied":
        rank = layout.rank
        for j in range(rank):
            row = cur_end + j
            if row >= gate.shape[0]:
                break
            gate[row, d_star] = s_lin / z_rail_pa
            up[row, rank + j] = 1.0 / c_lin
            down[rank + j, row] = -rms_pa_mean
        cur_end += rank
    return cur_end


@torch.no_grad()
def compile_loop30_zero_shot(
    cfg: Loop30ModelConfig,
    cons: dict[str, Any],
    t_ids_list: Sequence[Sequence[int]],
    zcfg: ZeroShotConfig,
    device: torch.device = torch.device("cpu"),
    *,
    induction_scratchpad_dim: int = 0,
) -> Tuple[Loop30Transformer, Stage0Layout, dict[str, Any]]:
    """Compile a pure-Step-0 Loop30 Stage-1 (`one_pass`) model maximizing immediate performance.

    Optional `induction_scratchpad_dim` (e.g., 32 when `free_dims >= 32`): reserves a clean
    previous-token scratchpad written by Layer 0's `delta=1` head and read by Layer 1+'s
    induction heads so `[A B ... A -> B]` fires cleanly at Step 0 across arbitrary lags!
    """
    if cfg.mode != "one_pass":
        raise ValueError("Use compile_loop30_twopass_zero_shot for mode='two_pass_gated'")

    layout = make_zero_shot_layout(cfg.d_model, zcfg.rank, zcfg.readout_mode, b0=zcfg.b0)
    d_m, d_h = cfg.d_model, cfg.head_dim
    h_q, h_kv = cfg.n_q_heads, cfg.n_kv_heads
    n_layers = cfg.n_distinct_blocks
    rank = layout.rank

    torch.manual_seed(zcfg.seed)
    model = Loop30Transformer(cfg).to(device).float()
    if cfg.vocab_size == 8192 and cfg.d_model == 512 and cfg.d_ff == 1536 and n_layers == 8:
        assert model.count_parameters() == LOOP30_STAGE1_EXACT_PARAMS

    rng = np.random.default_rng(zcfg.seed + 42)
    emb_meta = build_tied_embedding_matrix(
        vocab_size=cfg.vocab_size,
        d_model=d_m,
        layout=layout,
        cons=cons,
        zcfg=zcfg,
        n_layers=n_layers,
        rmsnorm_eps=cfg.rmsnorm_eps,
        rng=rng,
    )
    tok_emb = emb_meta["tok_emb"]
    h_cons = emb_meta["h_cons"]
    h_readout_shared_use = emb_meta["h_readout_shared_use"]

    # Optional dedicated induction scratchpad slice inside free dims (if space exists)
    n_free = layout.free_slice.stop - layout.free_slice.start
    sp_dim = min(int(induction_scratchpad_dim), n_free, rank, d_h // 2)
    sp_lo = layout.free_slice.start
    sp_hi = sp_lo + sp_dim

    x_clean: list[np.ndarray] = [tok_emb[np.array(ids, dtype=np.int64)].copy() for ids in t_ids_list]
    h0_cat = np.concatenate(x_clean, axis=0)[:, :rank].copy()
    fit_mask = cons["fit_mask"]
    val_mask = cons["val_mask"]
    val_idx = cons["val_idx"]

    blocks = model.all_blocks()
    layer_metrics: list[dict[str, Any]] = []

    for n, blk in enumerate(blocks):
        is_last = n == (n_layers - 1)
        x_in_cat = np.concatenate(x_clean, axis=0)
        xu = x_in_cat[:, :rank]

        wq, wk, wv, _, _ = compile_attention_qkv(
            layer_idx=n,
            d_model=d_m,
            n_q_heads=h_q,
            n_kv_heads=h_kv,
            head_dim=d_h,
            rope_base=cfg.rope_base,
            rope_type="full",
            rotary_dim=None,
            layout=layout,
            x_in_cat=x_in_cat,
            h0_cat=h0_cat,
            t_ids_list=t_ids_list,
            fit_mask=fit_mask,
            val_idx=val_idx,
            rmsnorm_eps=cfg.rmsnorm_eps,
            attn_strength=zcfg.attn_strength,
            induction_strength=zcfg.induction_strength,
            use_true_prev_induction=zcfg.use_true_prev_induction,
            has_qk_norm=False,
        )

        # If exact induction scratchpad is enabled:
        #   - On odd layers (`n >= 1`), point induction KV head 0's content key directly at `[sp_lo:sp_hi)`
        #     (which holds exact `h0[s-1, :sp_dim]` written by Layer 0!) and Q head 1 directly at `h0[t, :sp_dim]`!
        if sp_dim > 0 and n % 2 == 1:
            rms_in_mean = float(np.mean(np.sqrt(np.mean(x_in_cat[fit_mask] ** 2, axis=1) + cfg.rmsnorm_eps)))
            pos_dim = d_h // 2
            sp_rms = float(np.sqrt(np.mean((x_in_cat[fit_mask, sp_lo:sp_hi] / rms_in_mean) ** 2))) + 1e-6
            h0_rms = float(np.sqrt(np.mean((x_in_cat[fit_mask, :sp_dim] / rms_in_mean) ** 2))) + 1e-6
            k_sc = math.sqrt(zcfg.induction_strength * math.sqrt(float(d_h)) / float(sp_dim)) / sp_rms
            q_sc = math.sqrt(zcfg.induction_strength * math.sqrt(float(d_h)) / float(sp_dim)) / h0_rms
            # KV head 0 content key reads exact prev-token scratchpad `[sp_lo:sp_hi)`
            wk[pos_dim : pos_dim + sp_dim, :] = 0.0
            wk[pos_dim : pos_dim + sp_dim, sp_lo:sp_hi] = np.eye(sp_dim, dtype=np.float32) * k_sc
            # Q head 1 content query reads current token's `h0[:sp_dim]` via clean ridge extraction
            # (or direct `:sp_dim` at Layer 1 where `x_in` is close to `h0`)
            wq[d_h + pos_dim : d_h + pos_dim + sp_dim, :] = 0.0
            m_cur_sp, _ = fit_ridge_auto(
                x_in_cat[fit_mask, :rank] / rms_in_mean,
                h0_cat[fit_mask, :sp_dim],
                auto=True,
                fixed_ridge=10.0,
            )
            pred_q_rms = float(np.sqrt(np.mean(((x_in_cat[fit_mask, :rank] / rms_in_mean) @ m_cur_sp) ** 2))) + 1e-6
            q_sc_m = math.sqrt(zcfg.induction_strength * math.sqrt(float(d_h)) / float(sp_dim)) / pred_q_rms
            wq[d_h + pos_dim : d_h + pos_dim + sp_dim, :rank] = (m_cur_sp.T * q_sc_m).astype(np.float32)

        with torch.no_grad():
            blk.attn_norm.weight.fill_(1.0)
            blk.mlp_norm.weight.fill_(1.0)
            blk.wq.weight.copy_(torch.from_numpy(wq))
            blk.wk.weight.copy_(torch.from_numpy(wk))
            blk.wv.weight.copy_(torch.from_numpy(wv))

        # Exact attention forward on anchor passages
        ctx_list: list[np.ndarray] = []
        with torch.no_grad():
            for x_s in x_clean:
                t_len = x_s.shape[0]
                cos_t, sin_t = build_rope_cache(t_len, d_h, cfg.rope_base, device)
                x_t = torch.from_numpy(x_s[None]).to(device)
                z_t = blk.attn_norm(x_t, backend="torch")
                q, k, v = blk.project_qkv(z_t, cos_t, sin_t, "torch")
                attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
                ctx_list.append(attn_out.transpose(1, 2).contiguous().view(t_len, h_q * d_h).cpu().numpy())

        c_cat = np.concatenate(ctx_list, axis=0)
        y_attn_tgt = (h_readout_shared_use - xu) if (is_last and layout.readout_mode == "shared_tied") else (h_cons[n + 1] - xu)

        wo = np.zeros((d_m, h_q * d_h), dtype=np.float32)
        wo_u, lam_a = fit_ridge_auto(
            c_cat[fit_mask], y_attn_tgt[fit_mask], auto=zcfg.auto_ridge, fixed_ridge=zcfg.ridge_attn_fixed
        )
        wo[:rank, :] = wo_u.T

        # Layer 0 writes exact `h0[s-1, :sp_dim]` into scratchpad `[sp_lo:sp_hi)` using Q head 0 (delta=1)!
        if sp_dim > 0 and n == 0:
            # Head 0 reads KV head 0's value channels `[0:sp_dim)` which equal `v_scale * h0[s-1, :sp_dim] / rms_in`
            wo[sp_lo:sp_hi, :sp_dim] = np.eye(sp_dim, dtype=np.float32)

        with torch.no_grad():
            blk.wo.weight.copy_(torch.from_numpy(wo))

        # Post-attention residual stream
        x_pa = [x_s + (c_s @ wo.T) for x_s, c_s in zip(x_clean, ctx_list, strict=True)]
        xpa_cat = np.concatenate(x_pa, axis=0)
        u_pa = xpa_cat[:, :rank]
        y_mlp = (h_readout_shared_use - u_pa) if (is_last and layout.readout_mode == "shared_tied") else (h_cons[n + 1] - u_pa)

        reserve_cancel = (rank + 1) if (is_last and layout.readout_mode == "dual_tied") else (1 if is_last else 0)
        extra_tgt = h_cons[n + 1] if (is_last and layout.readout_mode == "dual_tied") else None
        extra_sl = slice(rank, 2 * rank) if (is_last and layout.readout_mode == "dual_tied") else None

        gate, up, down, mlp_info = compile_swiglu_matrix(
            x_in_cat=xpa_cat,
            y_target=y_mlp,
            fit_mask=fit_mask,
            d_model=d_m,
            d_ff=cfg.d_ff if zcfg.fill_full_dff else min(cfg.d_ff, 1 + rank + 512 + reserve_cancel),
            layout=layout,
            rmsnorm_eps=cfg.rmsnorm_eps,
            use_kmeans=zcfg.use_kmeans_prototypes,
            use_bilinear=zcfg.use_bilinear_channels,
            auto_ridge=zcfg.auto_ridge,
            fixed_ridge=zcfg.ridge_mlp_fixed,
            reserve_rows=reserve_cancel,
            extra_target=extra_tgt,
            extra_out_slice=extra_sl,
            seed=zcfg.seed + 31 * n,
        )

        # Pad back to full cfg.d_ff if fill_full_dff=False
        if gate.shape[0] < cfg.d_ff:
            g_full = np.zeros((cfg.d_ff, d_m), dtype=np.float32)
            u_full = np.zeros((cfg.d_ff, d_m), dtype=np.float32)
            d_full = np.zeros((d_m, cfg.d_ff), dtype=np.float32)
            k_used = gate.shape[0]
            g_full[:k_used] = gate
            u_full[:k_used] = up
            d_full[:, :k_used] = down
            gate, up, down = g_full, u_full, d_full

        cur_end = int(mlp_info["cur_end"])
        if is_last:
            cur_end = _apply_last_layer_cancel_rows(
                gate,
                up,
                down,
                cur_end,
                xpa_cat=xpa_cat,
                fit_mask=fit_mask,
                layout=layout,
                c_bias_target=float(emb_meta["c_bias_target"]),
                rmsnorm_eps=cfg.rmsnorm_eps,
            )

        with torch.no_grad():
            blk.w_gate.weight.copy_(torch.from_numpy(gate))
            blk.w_up.weight.copy_(torch.from_numpy(up))
            blk.w_down.weight.copy_(torch.from_numpy(down))

        # Exact closed-loop propagation through compiled block `n`
        x_next: list[np.ndarray] = []
        with torch.no_grad():
            for x_s in x_clean:
                t_len = x_s.shape[0]
                cos_t, sin_t = build_rope_cache(t_len, d_h, cfg.rope_base, device)
                x_t = torch.from_numpy(x_s[None]).to(device)
                out_t, _ = model._causal_block_forward(blk, x_t, cos_t, sin_t, global_layer_idx=n)
                x_next.append(out_t[0].cpu().numpy())
        x_clean = x_next

        xo_cat = np.concatenate(x_clean, axis=0)
        if is_last and layout.readout_mode == "dual_tied":
            xo_eval, tgt = xo_cat[:, rank : 2 * rank], h_cons[n + 1]
        elif is_last and layout.readout_mode == "shared_tied":
            xo_eval, tgt = xo_cat[:, :rank], h_readout_shared_use
        else:
            xo_eval, tgt = xo_cat[:, :rank], h_cons[n + 1]

        vc = float(np.sum(xo_eval[val_mask] * tgt[val_mask]) / (np.linalg.norm(xo_eval[val_mask]) * np.linalg.norm(tgt[val_mask]) + 1e-9))
        fc = float(np.sum(xo_eval[fit_mask] * tgt[fit_mask]) / (np.linalg.norm(xo_eval[fit_mask]) * np.linalg.norm(tgt[fit_mask]) + 1e-9))
        layer_metrics.append(
            {
                "layer": n,
                "fit_cos": round(fc, 4),
                "val_cos": round(vc, 4),
                "ridge_attn": lam_a,
                "ridge_mlp": mlp_info["ridge_mlp"],
                "cur_end": cur_end,
            }
        )

    # Install tok_emb & initial final_norm, then run 2-scalar fit-only fine calibration.
    with torch.no_grad():
        model.tok_emb.weight.copy_(torch.from_numpy(tok_emb))
    x_fin_fit = np.concatenate(x_clean, axis=0)[fit_mask]
    _install_final_norm_initial(model, layout, x_fin_fit, emb_meta, rmsnorm_eps=cfg.rmsnorm_eps)
    cal_info = calibrate_final_norm_2d(model, layout, t_ids_list, val_idx, device)

    return model, layout, {
        "layers": layer_metrics,
        "calibration": cal_info,
        "induction_scratchpad_dim": sp_dim,
        "layout": layout.to_dict(),
    }


@torch.no_grad()
def compile_loop30_twopass_zero_shot(
    cfg: Loop30ModelConfig,
    cons_12: dict[str, Any],
    t_ids_list: Sequence[Sequence[int]],
    zcfg: ZeroShotConfig,
    device: torch.device = torch.device("cpu"),
) -> Tuple[Loop30Transformer, Stage0Layout, dict[str, Any]]:
    """Compile a 12-depth donor trajectory into Loop30 Stage 2 (`two_pass_gated`: 2 in + 4 core x 2 + 2 out).

    Core blocks `0..3` are compiled as pooled 2-pass operators (simultaneously fitting Pass-1 depth `2+j`
    and Pass-2 depth `6+j`, with unshared `core_pass2_*_norms` and `core_gates` calibrated cleanly!).
    """
    if cfg.mode != "two_pass_gated":
        raise ValueError("Expected Loop30ModelConfig(mode='two_pass_gated')")

    layout = make_zero_shot_layout(cfg.d_model, zcfg.rank, zcfg.readout_mode, b0=zcfg.b0)
    d_m, d_h = cfg.d_model, cfg.head_dim
    h_q, h_kv = cfg.n_q_heads, cfg.n_kv_heads
    rank = layout.rank
    n_eff = cfg.n_input_blocks + 2 * cfg.n_core_blocks + cfg.n_output_blocks  # 12
    assert len(cons_12["H_cons"]) == n_eff + 1, f"Expected {n_eff + 1} depths, got {len(cons_12['H_cons'])}"

    torch.manual_seed(zcfg.seed)
    model = Loop30Transformer(cfg).to(device).float()
    model.kernels.overrides["pass2_attn"] = "ref"
    if cfg.vocab_size == 8192 and cfg.d_model == 512 and cfg.d_ff == 1536:
        assert model.count_parameters() == LOOP30_STAGE2_EXACT_PARAMS

    rng = np.random.default_rng(zcfg.seed + 77)
    emb_meta = build_tied_embedding_matrix(
        vocab_size=cfg.vocab_size,
        d_model=d_m,
        layout=layout,
        cons=cons_12,
        zcfg=zcfg,
        n_layers=n_eff,
        rmsnorm_eps=cfg.rmsnorm_eps,
        rng=rng,
    )
    tok_emb = emb_meta["tok_emb"]
    h_cons = emb_meta["h_cons"]
    h_readout_shared_use = emb_meta["h_readout_shared_use"]

    fit_mask = cons_12["fit_mask"]
    val_mask = cons_12["val_mask"]
    val_idx = cons_12["val_idx"]
    x_clean: list[np.ndarray] = [tok_emb[np.array(ids, dtype=np.int64)].copy() for ids in t_ids_list]
    h0_cat = np.concatenate(x_clean, axis=0)[:, :rank].copy()
    layer_metrics: list[dict[str, Any]] = []

    def _compile_single_dense(blk, depth_idx: int, x_seq: list[np.ndarray], is_last: bool) -> list[np.ndarray]:
        x_in = np.concatenate(x_seq, axis=0)
        xu = x_in[:, :rank]
        wq, wk, wv, _, _ = compile_attention_qkv(
            layer_idx=depth_idx,
            d_model=d_m,
            n_q_heads=h_q,
            n_kv_heads=h_kv,
            head_dim=d_h,
            rope_base=cfg.rope_base,
            rope_type="full",
            rotary_dim=None,
            layout=layout,
            x_in_cat=x_in,
            h0_cat=h0_cat,
            t_ids_list=t_ids_list,
            fit_mask=fit_mask,
            val_idx=val_idx,
            rmsnorm_eps=cfg.rmsnorm_eps,
            attn_strength=zcfg.attn_strength,
            induction_strength=zcfg.induction_strength,
            use_true_prev_induction=zcfg.use_true_prev_induction,
        )
        with torch.no_grad():
            blk.attn_norm.weight.fill_(1.0)
            blk.mlp_norm.weight.fill_(1.0)
            blk.wq.weight.copy_(torch.from_numpy(wq))
            blk.wk.weight.copy_(torch.from_numpy(wk))
            blk.wv.weight.copy_(torch.from_numpy(wv))

        ctx_l = []
        with torch.no_grad():
            for xs in x_seq:
                tl = xs.shape[0]
                cos_t, sin_t = build_rope_cache(tl, d_h, cfg.rope_base, device)
                z_t = blk.attn_norm(torch.from_numpy(xs[None]).to(device), backend="torch")
                q, k, v = blk.project_qkv(z_t, cos_t, sin_t, "torch")
                ao = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
                ctx_l.append(ao.transpose(1, 2).contiguous().view(tl, h_q * d_h).cpu().numpy())
        c_cat = np.concatenate(ctx_l, axis=0)
        y_a = (h_readout_shared_use - xu) if (is_last and layout.readout_mode == "shared_tied") else (h_cons[depth_idx + 1] - xu)
        wo = np.zeros((d_m, h_q * d_h), dtype=np.float32)
        wo_u, _ = fit_ridge_auto(c_cat[fit_mask], y_a[fit_mask], auto=zcfg.auto_ridge, fixed_ridge=zcfg.ridge_attn_fixed)
        wo[:rank, :] = wo_u.T
        with torch.no_grad():
            blk.wo.weight.copy_(torch.from_numpy(wo))

        x_pa = [xs + (cs @ wo.T) for xs, cs in zip(x_seq, ctx_l, strict=True)]
        xpa_cat = np.concatenate(x_pa, axis=0)
        y_m = (h_readout_shared_use - xpa_cat[:, :rank]) if (is_last and layout.readout_mode == "shared_tied") else (h_cons[depth_idx + 1] - xpa_cat[:, :rank])
        res_c = (rank + 1) if (is_last and layout.readout_mode == "dual_tied") else (1 if is_last else 0)
        ex_t = h_cons[depth_idx + 1] if (is_last and layout.readout_mode == "dual_tied") else None
        ex_sl = slice(rank, 2 * rank) if (is_last and layout.readout_mode == "dual_tied") else None
        g, u, d, mi = compile_swiglu_matrix(
            x_in_cat=xpa_cat,
            y_target=y_m,
            fit_mask=fit_mask,
            d_model=d_m,
            d_ff=cfg.d_ff,
            layout=layout,
            rmsnorm_eps=cfg.rmsnorm_eps,
            use_kmeans=zcfg.use_kmeans_prototypes,
            use_bilinear=zcfg.use_bilinear_channels,
            auto_ridge=zcfg.auto_ridge,
            fixed_ridge=zcfg.ridge_mlp_fixed,
            reserve_rows=res_c,
            extra_target=ex_t,
            extra_out_slice=ex_sl,
            seed=zcfg.seed + 37 * depth_idx,
        )
        if is_last:
            _apply_last_layer_cancel_rows(g, u, d, int(mi["cur_end"]), xpa_cat=xpa_cat, fit_mask=fit_mask, layout=layout, c_bias_target=float(emb_meta["c_bias_target"]), rmsnorm_eps=cfg.rmsnorm_eps)
        with torch.no_grad():
            blk.w_gate.weight.copy_(torch.from_numpy(g))
            blk.w_up.weight.copy_(torch.from_numpy(u))
            blk.w_down.weight.copy_(torch.from_numpy(d))

        x_out = []
        with torch.no_grad():
            for xs in x_seq:
                tl = xs.shape[0]
                cos_t, sin_t = build_rope_cache(tl, d_h, cfg.rope_base, device)
                ot, _ = model._causal_block_forward(blk, torch.from_numpy(xs[None]).to(device), cos_t, sin_t, global_layer_idx=depth_idx)
                x_out.append(ot[0].cpu().numpy())
        xo = np.concatenate(x_out, axis=0)
        ev = xo[:, rank : 2 * rank] if (is_last and layout.readout_mode == "dual_tied") else xo[:, :rank]
        tg = h_readout_shared_use if (is_last and layout.readout_mode == "shared_tied") else h_cons[depth_idx + 1]
        vc = float(np.sum(ev[val_mask] * tg[val_mask]) / (np.linalg.norm(ev[val_mask]) * np.linalg.norm(tg[val_mask]) + 1e-9))
        layer_metrics.append({"depth": depth_idx, "val_cos": round(vc, 4)})
        return x_out

    # 1. Input blocks 0..1 (depths 0, 1)
    for i, blk in enumerate(model.input_blocks):
        x_clean = _compile_single_dense(blk, i, x_clean, is_last=False)

    # 2. Core blocks 0..3 compiled jointly for Pass 1 (depths 2..5) AND Pass 2 (depths 6..9)!
    #    Configure ScalarGates cleanly (weight=0, bias=3.0 => g = sigmoid(3.0) ≈ 0.9526 on both passes)
    #    and unit-init any unshared Pass-2 norms.
    from shared.kernels.registry import get_op

    pass2_fn = get_op("pass2_attn", "ref")
    with torch.no_grad():
        for g_mod in model.core_gates.values():
            g_mod.weight.zero_()
            g_mod.bias.fill_(3.0)
        for nm in model.core_p2_norms.values():
            nm.weight.fill_(1.0)
        if model.local_kv_head_bias is not None:
            model.local_kv_head_bias.zero_()

    gate_val = float(torch.sigmoid(torch.tensor(3.0)).item())

    # First pass estimates Pass-1 inputs `x_p1[j]` and Pass-2 inputs `x_p2_est[j]` from `h_cons[6+j]`,
    # then solves each shared core block `j` on the pooled `(Pass-1, Pass-2)` transitions!
    x_p1_cur = x_clean
    p1_kv_caches: list[list[Tuple[torch.Tensor, torch.Tensor]]] = []
    for j, blk in enumerate(model.core_blocks):
        d1 = 2 + j
        d2 = 6 + j
        x1_cat = np.concatenate(x_p1_cur, axis=0)
        x2_cat = x1_cat.copy()
        x2_cat[:, :rank] = h_cons[d2]
        fit_pool = np.concatenate([fit_mask, fit_mask], axis=0)

        wq, wk, wv, _, _ = compile_attention_qkv(
            layer_idx=d1,
            d_model=d_m,
            n_q_heads=h_q,
            n_kv_heads=h_kv,
            head_dim=d_h,
            rope_base=cfg.rope_base,
            rope_type="full",
            rotary_dim=None,
            layout=layout,
            x_in_cat=x1_cat,
            h0_cat=h0_cat,
            t_ids_list=t_ids_list,
            fit_mask=fit_mask,
            val_idx=val_idx,
            rmsnorm_eps=cfg.rmsnorm_eps,
            attn_strength=zcfg.attn_strength,
            induction_strength=zcfg.induction_strength,
            use_true_prev_induction=zcfg.use_true_prev_induction,
        )
        with torch.no_grad():
            blk.attn_norm.weight.fill_(1.0)
            blk.mlp_norm.weight.fill_(1.0)
            blk.wq.weight.copy_(torch.from_numpy(wq))
            blk.wk.weight.copy_(torch.from_numpy(wk))
            blk.wv.weight.copy_(torch.from_numpy(wv))

        ctx1_l, ctx2_l = [], []
        offs = np.concatenate([[0], np.cumsum([len(x) for x in t_ids_list])])
        p2_anorm = model.core_p2_norms[f"c{j}_attn"] if (cfg.unshare_pass2_norms and f"c{j}_attn" in model.core_p2_norms) else blk.attn_norm
        bias_vec = model.local_kv_head_bias[j] if model.local_kv_head_bias is not None else None
        with torch.no_grad():
            for p_idx, xs1 in enumerate(x_p1_cur):
                tl = xs1.shape[0]
                cos_t, sin_t = build_rope_cache(tl, d_h, cfg.rope_base, device)
                z1 = blk.attn_norm(torch.from_numpy(xs1[None]).to(device), backend="torch")
                q1, k1, v1 = blk.project_qkv(z1, cos_t, sin_t, "torch")
                ao1 = F.scaled_dot_product_attention(q1, k1, v1, is_causal=True, enable_gqa=True)
                ctx1_l.append(ao1.transpose(1, 2).contiguous().view(tl, h_q * d_h).cpu().numpy())

                xs2 = x2_cat[int(offs[p_idx]) : int(offs[p_idx + 1])]
                z2 = p2_anorm(torch.from_numpy(xs2[None]).to(device), backend="torch")
                q2, k2, v2 = blk.project_qkv(z2, cos_t, sin_t, "torch")
                ao2 = pass2_fn(q2, k1, v1, k2, v2, window=cfg.local_window, local_head_bias=bias_vec)
                ctx2_l.append(ao2.transpose(1, 2).contiguous().view(tl, h_q * d_h).cpu().numpy())

        c1_cat = np.concatenate(ctx1_l, axis=0)
        c2_cat = np.concatenate(ctx2_l, axis=0)
        y1_a = (h_cons[d1 + 1] - x1_cat[:, :rank]) / max(1e-4, gate_val)
        y2_a = (h_cons[d2 + 1] - x2_cat[:, :rank]) / max(1e-4, gate_val)
        c_pool = np.concatenate([c1_cat, c2_cat], axis=0)
        y_a_pool = np.concatenate([y1_a, y2_a], axis=0)
        wo = np.zeros((d_m, h_q * d_h), dtype=np.float32)
        wo_u, _ = fit_ridge_auto(c_pool[fit_pool], y_a_pool[fit_pool], auto=zcfg.auto_ridge, fixed_ridge=zcfg.ridge_attn_fixed)
        wo[:rank, :] = wo_u.T
        with torch.no_grad():
            blk.wo.weight.copy_(torch.from_numpy(wo))

        x1_pa = x1_cat + gate_val * (c1_cat @ wo.T)
        x2_pa = x2_cat + gate_val * (c2_cat @ wo.T)
        y1_m = (h_cons[d1 + 1] - x1_pa[:, :rank]) / max(1e-4, gate_val)
        y2_m = (h_cons[d2 + 1] - x2_pa[:, :rank]) / max(1e-4, gate_val)
        xpa_pool = np.concatenate([x1_pa, x2_pa], axis=0)
        y_m_pool = np.concatenate([y1_m, y2_m], axis=0)

        g, u, d, _ = compile_swiglu_matrix(
            x_in_cat=xpa_pool,
            y_target=y_m_pool,
            fit_mask=fit_pool,
            d_model=d_m,
            d_ff=cfg.d_ff,
            layout=layout,
            rmsnorm_eps=cfg.rmsnorm_eps,
            use_kmeans=zcfg.use_kmeans_prototypes,
            use_bilinear=zcfg.use_bilinear_channels,
            auto_ridge=zcfg.auto_ridge,
            fixed_ridge=zcfg.ridge_mlp_fixed,
            seed=zcfg.seed + 101 * j,
        )
        with torch.no_grad():
            blk.w_gate.weight.copy_(torch.from_numpy(g))
            blk.w_up.weight.copy_(torch.from_numpy(u))
            blk.w_down.weight.copy_(torch.from_numpy(d))

        # Exact Pass-1 propagation via `_core_gated_forward(j, 1)` + store Pass-1 KV
        x_p1_next = []
        kv_j = []
        with torch.no_grad():
            for xs1 in x_p1_cur:
                tl = xs1.shape[0]
                cos_t, sin_t = build_rope_cache(tl, d_h, cfg.rope_base, device)
                out1, kv1 = model._core_gated_forward(j, 1, torch.from_numpy(xs1[None]).to(device), cos_t, sin_t)
                x_p1_next.append(out1[0].cpu().numpy())
                assert kv1 is not None
                kv_j.append(kv1)
        x_p1_cur = x_p1_next
        p1_kv_caches.append(kv_j)

    # Propagate exact Pass-2 through the 4 compiled core blocks to get exact input to output_blocks[0..1]!
    x_p2_cur = x_p1_cur
    for j in range(len(model.core_blocks)):
        x_p2_next = []
        with torch.no_grad():
            for p_idx, xs2 in enumerate(x_p2_cur):
                tl = xs2.shape[0]
                cos_t, sin_t = build_rope_cache(tl, d_h, cfg.rope_base, device)
                out2, _ = model._core_gated_forward(
                    j, 2, torch.from_numpy(xs2[None]).to(device), cos_t, sin_t, p1_kv=p1_kv_caches[j][p_idx]
                )
                x_p2_next.append(out2[0].cpu().numpy())
        x_p2_cur = x_p2_next
        xo = np.concatenate(x_p2_cur, axis=0)[:, :rank]
        tg = h_cons[7 + j]
        vc = float(np.sum(xo[val_mask] * tg[val_mask]) / (np.linalg.norm(xo[val_mask]) * np.linalg.norm(tg[val_mask]) + 1e-9))
        layer_metrics.append({"depth": 6 + j, "core_pass2_idx": j, "val_cos": round(vc, 4)})

    # 3. Output blocks 0..1 (depths 10, 11)
    x_clean = x_p2_cur
    for o_i, blk in enumerate(model.output_blocks):
        x_clean = _compile_single_dense(blk, 10 + o_i, x_clean, is_last=(o_i == len(model.output_blocks) - 1))

    with torch.no_grad():
        model.tok_emb.weight.copy_(torch.from_numpy(tok_emb))
    x_fin_fit = np.concatenate(x_clean, axis=0)[fit_mask]
    _install_final_norm_initial(model, layout, x_fin_fit, emb_meta, rmsnorm_eps=cfg.rmsnorm_eps)
    cal_info = calibrate_final_norm_2d(model, layout, t_ids_list, val_idx, device)

    return model, layout, {"layers": layer_metrics, "calibration": cal_info, "layout": layout.to_dict()}


@torch.no_grad()
def compile_probeloop50_zero_shot(
    cfg: ProbeLoop50ModelConfig,
    cons: dict[str, Any],
    t_ids_list: Sequence[Sequence[int]],
    zcfg: ZeroShotConfig,
    device: torch.device = torch.device("cpu"),
) -> Tuple[ProbeLoop50Transformer, Stage0Layout, dict[str, Any]]:
    """Compile ProbeLoop-50M (`d=640`, `d_ff=2240`, `10Q/5KV`, 2 in + 4 cross-attn core + 2 out).

    Respects ProbeLoop-50M's exact frozen-memory cross-attention architecture:
      `C = mem_norm(E)` provides `(K, V)` to all 4 core blocks ONCE, while evolving `z` projects `Q`!
    """
    layout = make_zero_shot_layout(cfg.d_model, zcfg.rank, zcfg.readout_mode, b0=zcfg.b0)
    d_m, d_h = cfg.d_model, cfg.head_dim
    h_q, h_kv = cfg.n_q_heads, cfg.n_kv_heads
    n_layers = cfg.n_distinct_blocks  # 8
    rank = layout.rank

    torch.manual_seed(zcfg.seed)
    model = ProbeLoop50Transformer(cfg).to(device).float()
    if cfg.d_model == 640 and cfg.d_ff == 2240:
        expected = PROBELOOP50_WARMSTART_EXACT_PARAMS if cfg.mode == "warmstart" else PROBELOOP50_EXACT_PARAMS
        assert model.count_parameters() == expected

    rng = np.random.default_rng(zcfg.seed + 55)
    emb_meta = build_tied_embedding_matrix(
        vocab_size=cfg.vocab_size,
        d_model=d_m,
        layout=layout,
        cons=cons,
        zcfg=zcfg,
        n_layers=n_layers,
        rmsnorm_eps=cfg.rmsnorm_eps,
        rng=rng,
    )
    tok_emb = emb_meta["tok_emb"]
    h_cons = emb_meta["h_cons"]
    h_readout_shared_use = emb_meta["h_readout_shared_use"]

    fit_mask = cons["fit_mask"]
    val_mask = cons["val_mask"]
    val_idx = cons["val_idx"]
    x_clean: list[np.ndarray] = [tok_emb[np.array(ids, dtype=np.int64)].copy() for ids in t_ids_list]
    h0_cat = np.concatenate(x_clean, axis=0)[:, :rank].copy()
    layer_metrics: list[dict[str, Any]] = []

    with torch.no_grad():
        model.mem_norm.weight.fill_(1.0)
        if model.update_controller is not None:
            model.update_controller.fc2.weight.zero_()

    e_mem_list: list[np.ndarray] | None = None
    e_mem_cat: np.ndarray | None = None
    c_mem_tensors: list[torch.Tensor] | None = None

    all_blocks = [
        *[("in", i, blk) for i, blk in enumerate(model.input_blocks)],
        *[("core", i, blk) for i, blk in enumerate(model.core_blocks)],
        *[("out", i, blk) for i, blk in enumerate(model.output_blocks)],
    ]

    for n, (stage, sub_idx, blk) in enumerate(all_blocks):
        is_last = n == (n_layers - 1)
        if stage == "core" and sub_idx == 0:
            # Freeze C = mem_norm(E) once after the 2 input blocks!
            e_mem_list = [xs.copy() for xs in x_clean]
            e_mem_cat = np.concatenate(e_mem_list, axis=0)
            c_mem_tensors = [
                model.mem_norm(torch.from_numpy(xs[None]).to(device), backend="torch") for xs in e_mem_list
            ]

        x_in_cat = np.concatenate(x_clean, axis=0)
        xu = x_in_cat[:, :rank]
        # Core blocks project K, V from frozen C = mem_norm(E) (note: RMSNorm(E) already normalized!)
        kv_src = None if stage != "core" else e_mem_cat
        wq, wk, wv, _, _ = compile_attention_qkv(
            layer_idx=n,
            d_model=d_m,
            n_q_heads=h_q,
            n_kv_heads=h_kv,
            head_dim=d_h,
            rope_base=cfg.rope_base,
            rope_type="full",
            rotary_dim=None,
            layout=layout,
            x_in_cat=x_in_cat,
            kv_x_in_cat=kv_src,
            h0_cat=h0_cat,
            t_ids_list=t_ids_list,
            fit_mask=fit_mask,
            val_idx=val_idx,
            rmsnorm_eps=cfg.rmsnorm_eps,
            attn_strength=zcfg.attn_strength,
            induction_strength=zcfg.induction_strength,
            use_true_prev_induction=zcfg.use_true_prev_induction,
        )
        with torch.no_grad():
            blk.attn_norm.weight.fill_(1.0)
            blk.mlp_norm.weight.fill_(1.0)
            blk.wq.weight.copy_(torch.from_numpy(wq))
            blk.wk.weight.copy_(torch.from_numpy(wk))
            blk.wv.weight.copy_(torch.from_numpy(wv))

        ctx_list: list[np.ndarray] = []
        with torch.no_grad():
            for p_idx, x_s in enumerate(x_clean):
                tl = x_s.shape[0]
                cos_t, sin_t = build_rope_cache(tl, d_h, cfg.rope_base, device)
                x_t = torch.from_numpy(x_s[None]).to(device)
                z_a = blk.attn_norm(x_t, backend="torch")
                if stage == "core":
                    assert c_mem_tensors is not None
                    q = blk.project_q(z_a, cos_t, sin_t, "torch")
                    k, v = blk.project_kv(c_mem_tensors[p_idx], cos_t, sin_t, "torch")
                else:
                    q, k, v = blk.project_qkv(z_a, cos_t, sin_t, "torch")
                ao = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
                ctx_list.append(ao.transpose(1, 2).contiguous().view(tl, h_q * d_h).cpu().numpy())

        c_cat = np.concatenate(ctx_list, axis=0)
        y_attn_tgt = (h_readout_shared_use - xu) if (is_last and layout.readout_mode == "shared_tied") else (h_cons[n + 1] - xu)
        wo = np.zeros((d_m, h_q * d_h), dtype=np.float32)
        wo_u, lam_a = fit_ridge_auto(c_cat[fit_mask], y_attn_tgt[fit_mask], auto=zcfg.auto_ridge, fixed_ridge=zcfg.ridge_attn_fixed)
        wo[:rank, :] = wo_u.T
        with torch.no_grad():
            blk.wo.weight.copy_(torch.from_numpy(wo))

        x_pa = [x_s + (c_s @ wo.T) for x_s, c_s in zip(x_clean, ctx_list, strict=True)]
        xpa_cat = np.concatenate(x_pa, axis=0)
        y_mlp = (h_readout_shared_use - xpa_cat[:, :rank]) if (is_last and layout.readout_mode == "shared_tied") else (h_cons[n + 1] - xpa_cat[:, :rank])

        reserve_cancel = (rank + 1) if (is_last and layout.readout_mode == "dual_tied") else (1 if is_last else 0)
        extra_tgt = h_cons[n + 1] if (is_last and layout.readout_mode == "dual_tied") else None
        extra_sl = slice(rank, 2 * rank) if (is_last and layout.readout_mode == "dual_tied") else None

        gate, up, down, mlp_info = compile_swiglu_matrix(
            x_in_cat=xpa_cat,
            y_target=y_mlp,
            fit_mask=fit_mask,
            d_model=d_m,
            d_ff=cfg.d_ff,
            layout=layout,
            rmsnorm_eps=cfg.rmsnorm_eps,
            use_kmeans=zcfg.use_kmeans_prototypes,
            use_bilinear=zcfg.use_bilinear_channels,
            auto_ridge=zcfg.auto_ridge,
            fixed_ridge=zcfg.ridge_mlp_fixed,
            reserve_rows=reserve_cancel,
            extra_target=extra_tgt,
            extra_out_slice=extra_sl,
            seed=zcfg.seed + 43 * n,
        )
        cur_end = int(mlp_info["cur_end"])
        if is_last:
            cur_end = _apply_last_layer_cancel_rows(
                gate, up, down, cur_end, xpa_cat=xpa_cat, fit_mask=fit_mask, layout=layout,
                c_bias_target=float(emb_meta["c_bias_target"]), rmsnorm_eps=cfg.rmsnorm_eps,
            )
        with torch.no_grad():
            blk.w_gate.weight.copy_(torch.from_numpy(gate))
            blk.w_up.weight.copy_(torch.from_numpy(up))
            blk.w_down.weight.copy_(torch.from_numpy(down))

        # Exact closed-loop propagation through compiled block `n`
        x_next = []
        with torch.no_grad():
            for p_idx, x_s in enumerate(x_clean):
                tl = x_s.shape[0]
                cos_t, sin_t = build_rope_cache(tl, d_h, cfg.rope_base, device)
                x_t = torch.from_numpy(x_s[None]).to(device)
                if stage == "core":
                    assert c_mem_tensors is not None
                    k, v = blk.project_kv(c_mem_tensors[p_idx], cos_t, sin_t, "torch")
                    z_a = blk.attn_norm(x_t, backend="torch")
                    q = blk.project_q(z_a, cos_t, sin_t, "torch")
                    ao = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
                    x_t = x_t + blk.attn_out_proj(ao)
                    z_m = blk.mlp_norm(x_t, backend="torch")
                    x_t = x_t + blk.mlp(z_m, "torch")
                else:
                    x_t = model._causal_self_block(blk, x_t, cos_t, sin_t, cache=None, is_input=(stage == "in"), block_idx=sub_idx, start_pos=0)
                x_next.append(x_t[0].cpu().numpy())
        x_clean = x_next

        xo = np.concatenate(x_clean, axis=0)
        ev = xo[:, rank : 2 * rank] if (is_last and layout.readout_mode == "dual_tied") else xo[:, :rank]
        tg = h_readout_shared_use if (is_last and layout.readout_mode == "shared_tied") else h_cons[n + 1]
        vc = float(np.sum(ev[val_mask] * tg[val_mask]) / (np.linalg.norm(ev[val_mask]) * np.linalg.norm(tg[val_mask]) + 1e-9))
        layer_metrics.append({"layer": n, "stage": stage, "val_cos": round(vc, 4), "ridge_attn": lam_a, "ridge_mlp": mlp_info["ridge_mlp"]})

    with torch.no_grad():
        model.tok_emb.weight.copy_(torch.from_numpy(tok_emb))
    x_fin_fit = np.concatenate(x_clean, axis=0)[fit_mask]
    _install_final_norm_initial(model, layout, x_fin_fit, emb_meta, rmsnorm_eps=cfg.rmsnorm_eps)
    cal_info = calibrate_final_norm_2d(model, layout, t_ids_list, val_idx, device)

    return model, layout, {"layers": layer_metrics, "calibration": cal_info, "layout": layout.to_dict()}


@torch.no_grad()
def compile_emb_only_universal(
    model: nn.Module,
    donor_keys: Sequence[str],
    data: dict[str, dict[str, Any]],
    *,
    gpa_iters: int = 12,
    init_std: float = 0.02,
) -> nn.Module:
    """Universal full-width Embedding-Only control (`E-full`) working for ANY model width `d_model`."""
    donor_keys = list(donor_keys)
    emb = get_tok_emb(model)
    v_size, d_m = emb.weight.shape

    def _pure_table_gpa(field: str) -> np.ndarray:
        k = min(*(int(data[mk][field].shape[1]) for mk in donor_keys))
        mats = {}
        for mk in donor_keys:
            x = data[mk][field][:, :k].astype(np.float64)
            x = x - x.mean(axis=0, keepdims=True)
            rms = float(np.sqrt(np.mean(x * x))) + 1e-12
            mats[mk] = x / rms
        cons_m = mats[donor_keys[0]].copy()
        if len(donor_keys) > 1:
            for _ in range(gpa_iters):
                aligned = []
                for mk in donor_keys:
                    rm = orthogonal_procrustes_np(mats[mk], cons_m)
                    aligned.append(mats[mk] @ rm)
                cons_m = np.mean(aligned, axis=0)
        cov = (cons_m.T @ cons_m) / float(v_size)
        _, evecs = np.linalg.eigh(cov)
        return (cons_m @ evecs[:, ::-1]).astype(np.float64)

    e_in = _pure_table_gpa("emb_pca")
    k_in = min(d_m, e_in.shape[1])
    full = np.zeros((v_size, d_m), dtype=np.float64)
    in_rms = float(np.sqrt(np.mean(e_in[:, :k_in] ** 2))) + 1e-12
    full[:, :k_in] = e_in[:, :k_in] * (init_std / in_rms)

    rem = d_m - k_in
    if rem > 0:
        h_out = _pure_table_gpa("head_last_svd")
        q_in, _ = np.linalg.qr(e_in[:, :k_in], mode="reduced")
        h_perp = h_out - q_in @ (q_in.T @ h_out)
        cov_p = (h_perp.T @ h_perp) / float(v_size)
        _, ev_p = np.linalg.eigh(cov_p)
        k_ex = min(rem, ev_p.shape[1])
        h_extra = (h_perp @ ev_p[:, ::-1])[:, :k_ex]
        ex_rms = float(np.sqrt(np.mean(h_extra ** 2))) + 1e-12
        full[:, k_in : k_in + k_ex] = h_extra * (init_std / ex_rms)

    emb.weight.copy_(torch.from_numpy(full.astype(np.float32)).to(emb.weight.device, dtype=emb.weight.dtype))
    return model
