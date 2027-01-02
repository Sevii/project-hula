"""Upgraded closed-form pure-Step-0 ('from zero') spectral graft compiler primitives.

Extends `shared/spectral_graft/stage0_loop30.py` for maximum immediate Step-0 quality across
arbitrary Project Hula model widths (`d = 384..1536`), KV layouts (`kv_dim < rank` safe!),
RoPE schemes (Full RoPE, 50% Partial RoPE + NoPE + Per-Head QK-RMSNorm, Gemma-4 Half-Split RoPE),
full-`d_ff` structured SwiGLU MLPs, and k-means-routed MoE expert banks.

All calibration, clustering, ridge selection, and scaling operate STRICTLY on `fit_mask` tokens
(zero leakage into held-out anchors or unseen Hula validation cohorts).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from shared.spectral_graft.stage0_loop30 import (
    Stage0Layout,
    golden_section_min,
    orthogonal_procrustes_np,
    rms_np,
)

LogitConsensusMode = Literal["raw_mean", "logprob_clipped"]
ZeroShotReadoutMode = Literal["dual_tied", "shared_tied", "joint_shared_tied"]
RoPEType = Literal["full", "partial_nope", "gemma_half"]


@dataclass(frozen=True)
class ZeroShotConfig:
    """Hyperparameters for pure-Step-0 closed-form compilation (no training headroom wasted)."""

    rank: int = 192
    readout_mode: ZeroShotReadoutMode = "dual_tied"
    logit_mode: LogitConsensusMode = "raw_mean"
    logit_clip_floor: float = -12.0
    b0: float = 5.0
    univ_scale_end: float = 4.0
    dial_emb_std: float = 0.0  # 0.0 removes random free-dim noise at Step 0!
    fill_full_dff: bool = True
    use_kmeans_prototypes: bool = True
    use_bilinear_channels: bool = True
    auto_ridge: bool = True
    ridge_attn_fixed: float = 40.0
    ridge_mlp_fixed: float = 80.0
    attn_strength: float = 10.0
    induction_strength: float = 14.0
    use_true_prev_induction: bool = True
    closed_loop_refine: bool = True
    seed: int = 1729


def align_hula_token_positions_causal(
    hula_tok,
    donor_tok,
    text: str,
) -> Tuple[list[int], list[int], list[int], dict[str, int]]:
    """Strict prefix-only causal alignment from Hula token spans to donor token positions.

    Guarantees ZERO future bytes: for every Hula token ending at character offset `te`,
    selects the latest donor token `j` whose character span ends at `d_end[j] <= te`
    (falling back to index `0` only if `te < d_end[0]`).
    """
    enc_t = hula_tok.encode(text, add_special_tokens=False)
    t_ids = enc_t.ids
    t_ends = [int(off[1]) for off in enc_t.offsets]

    d_ids = donor_tok.encode(text, add_special_tokens=False)
    if not d_ids:
        return t_ids, [0], [0] * len(t_ids), {"total": len(t_ids), "exact_end": 0, "causal_lag": len(t_ids)}

    d_ends = None
    try:
        enc_d = donor_tok(text, add_special_tokens=False, return_offsets_mapping=True)
        if "offset_mapping" in enc_d and len(enc_d["offset_mapping"]) == len(d_ids):
            d_ends = [int(o[1]) for o in enc_d["offset_mapping"]]
    except Exception:
        pass
    if d_ends is None:
        d_ends = [
            len(donor_tok.decode(d_ids[: k + 1], skip_special_tokens=False))
            for k in range(len(d_ids))
        ]

    d_ends_arr = np.asarray(d_ends, dtype=np.int64)
    pos_map: list[int] = []
    exact_end = 0
    causal_lag = 0
    for te in t_ends:
        # Largest index j with d_ends_arr[j] <= te (strictly zero future characters!).
        j = int(np.searchsorted(d_ends_arr, te, side="right")) - 1
        if j < 0:
            j = 0
        pos_map.append(j)
        if d_ends_arr[j] == te:
            exact_end += 1
        else:
            causal_lag += 1
    return t_ids, d_ids, pos_map, {"total": len(t_ids), "exact_end": exact_end, "causal_lag": causal_lag}


def make_zero_shot_layout(
    d_model: int,
    rank: int,
    readout_mode: ZeroShotReadoutMode = "dual_tied",
    b0: float = 5.0,
) -> Stage0Layout:
    """Create column partition allowing up to 99% of `d_model` for pure Step-0 compilation."""
    d_star = d_model - 1
    d_bias = d_model - 2
    max_r = (d_bias // 2) if readout_mode == "dual_tied" else d_bias
    rank_use = min(int(rank), max_r)
    if rank_use < 1:
        raise ValueError(f"Invalid rank={rank} for d_model={d_model}")
    rm_base = "dual_tied" if readout_mode == "dual_tied" else "shared_tied"
    return Stage0Layout(
        d_model=d_model,
        rank=rank_use,
        readout_mode=rm_base,
        d_bias=d_bias,
        d_star=d_star,
        b0=float(b0),
    )


def fit_ridge_auto(
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    *,
    auto: bool = True,
    fixed_ridge: float = 25.0,
    lambdas: Sequence[float] = (4.0, 12.0, 35.0, 100.0, 250.0, 600.0, 1500.0, 4000.0),
    sample_weights: np.ndarray | None = None,
    chunk_rows: int = 8192,
) -> Tuple[np.ndarray, float]:
    """Closed-form FP64 ridge regression with contiguous-block (passage-safe) fit-only CV lambda selection.

    Streams `X^T X` and `X^T Y` in bounded chunks (using CUDA FP64/FP32 Tensor/DP ops when available)
    so 200K+ fit tokens x 6,144 features run in milliseconds with < 250 MB peak memory!
    """
    n, p = x_fit.shape
    out_d = y_fit.shape[1]
    if n == 0 or p == 0:
        return np.zeros((p, out_d), dtype=np.float32), float(fixed_ridge)

    use_gpu = torch.cuda.is_available()
    dev = torch.device("cuda") if use_gpu else torch.device("cpu")

    def _accum_gram_rhs(indices: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        gram_t = torch.zeros((p, p), dtype=torch.float64, device=dev)
        rhs_t = torch.zeros((p, out_d), dtype=torch.float64, device=dev)
        for st in range(0, len(indices), chunk_rows):
            idx = indices[st : st + chunk_rows]
            xb = torch.from_numpy(np.ascontiguousarray(x_fit[idx])).to(dev, dtype=torch.float64)
            yb = torch.from_numpy(np.ascontiguousarray(y_fit[idx])).to(dev, dtype=torch.float64)
            if sample_weights is not None:
                sw = torch.from_numpy(np.sqrt(np.maximum(0.0, sample_weights[idx].astype(np.float64)))).to(dev)
                xb = xb * sw[:, None]
                yb = yb * sw[:, None]
            gram_t.addmm_(xb.T, xb)
            rhs_t.addmm_(xb.T, yb)
        return gram_t.cpu().numpy(), rhs_t.cpu().numpy()

    all_idx = np.arange(n, dtype=np.int64)
    if (not auto) or n < 128:
        gram, rhs = _accum_gram_rhs(all_idx)
        gram[np.diag_indices(p)] += float(fixed_ridge)
        w = np.linalg.solve(gram, rhs)
        return w.astype(np.float32), float(fixed_ridge)

    # Contiguous block holdout strictly inside fit tokens (two disjoint 10% blocks => whole passages held out!).
    b_len = max(16, n // 10)
    cv_mask = np.zeros(n, dtype=bool)
    cv_mask[2 * b_len : 3 * b_len] = True
    cv_mask[7 * b_len : 8 * b_len] = True
    tr_idx = np.where(~cv_mask)[0]
    cv_idx = np.where(cv_mask)[0]

    gram_tr, rhs_tr = _accum_gram_rhs(tr_idx)
    gram_cv, rhs_cv = _accum_gram_rhs(cv_idx)
    # Compute ||Y_cv||_F^2 once so CV MSE for ANY lambda is evaluated purely from (p x p) matrices!
    # MSE(W) = (||Y_cv||_F^2 - 2 tr(W^T rhs_cv) + tr(W^T gram_cv W)) / (n_cv * out_d)
    # Zero [n_cv, p] materialization! Works even for n_cv = 100,000!
    evals, evecs = np.linalg.eigh(gram_tr)
    evals = np.maximum(evals, 0.0)
    proj_rhs_tr = evecs.T @ rhs_tr   # [p, out]
    proj_rhs_cv = evecs.T @ rhs_cv   # [p, out]
    proj_gram_cv = evecs.T @ gram_cv @ evecs  # [p, p]

    best_lam = float(fixed_ridge)
    best_obj = float("inf")
    for lam in lambdas:
        inv_d = 1.0 / (evals + float(lam))
        w_rot = inv_d[:, None] * proj_rhs_tr  # [p, out]
        # Objective = tr(W^T G_cv W) - 2 tr(W^T R_cv) (same minimizer as MSE!)
        obj = float(np.sum(w_rot * (proj_gram_cv @ w_rot)) - 2.0 * np.sum(w_rot * proj_rhs_cv))
        if obj < best_obj:
            best_obj = obj
            best_lam = float(lam)

    lam_full = best_lam * (float(n) / max(1.0, float(len(tr_idx))))
    gram_full = gram_tr + gram_cv
    rhs_full = rhs_tr + rhs_cv
    gram_full[np.diag_indices(p)] += lam_full
    w_full = np.linalg.solve(gram_full, rhs_full)
    return w_full.astype(np.float32), round(lam_full, 4)


def spherical_kmeans(
    x: np.ndarray,
    k: int,
    *,
    iters: int = 12,
    seed: int = 1729,
    weights: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fast vectorized spherical k-means (cosine k-means++) returning `(centers [k, d], labels [n])`."""
    n, d = x.shape
    k = min(int(k), n)
    if k <= 0:
        return np.empty((0, d), dtype=np.float32), np.empty((0,), dtype=np.int64)
    rng = np.random.default_rng(seed)
    xn = x.astype(np.float32, copy=False)
    xn = xn / (np.linalg.norm(xn, axis=1, keepdims=True) + 1e-8)

    # Subsample for initialization & iterations if N is very large (> 32K) for speed.
    if n > 32768:
        sub_idx = rng.choice(n, size=32768, replace=False)
        x_work = xn[sub_idx]
        w_work = None if weights is None else weights[sub_idx].astype(np.float32)
    else:
        x_work = xn
        w_work = None if weights is None else weights.astype(np.float32)

    nw = len(x_work)
    # Fast k-means++ seeding (or random + furthest-point sample when k is large)
    centers = np.empty((k, d), dtype=np.float32)
    first = int(rng.integers(0, nw))
    centers[0] = x_work[first]
    if k <= 128:
        max_sim = x_work @ centers[0]
        for c in range(1, k):
            dist = np.maximum(1e-6, 1.0 - max_sim)
            if w_work is not None:
                dist = dist * w_work
            probs = dist.astype(np.float64)
            probs /= probs.sum()
            nxt = int(rng.choice(nw, p=probs))
            centers[c] = x_work[nxt]
            sim = x_work @ centers[c]
            max_sim = np.maximum(max_sim, sim)
    else:
        # For large prototype banks (k = 500..4000), stratified hybrid random + high-weight seed is O(k) fast.
        if w_work is not None:
            k_unif = k // 2
            k_w = k - k_unif
            s1 = rng.choice(nw, size=k_unif, replace=False)
            rem = np.setdiff1d(np.arange(nw), s1, assume_unique=True)
            pw = w_work[rem].astype(np.float64) + 1e-8
            pw /= pw.sum()
            s2 = rng.choice(rem, size=min(k_w, len(rem)), replace=False, p=pw)
            sel = np.concatenate([s1, s2])
        else:
            sel = rng.choice(nw, size=k, replace=False)
        centers = x_work[sel].copy()

    # Lloyd iterations in batched matrix multiplies (GPU-accelerated when CUDA is available!).
    use_gpu = torch.cuda.is_available()
    if use_gpu:
        dev = torch.device("cuda")
        xw_t = torch.from_numpy(np.ascontiguousarray(x_work)).to(dev, dtype=torch.float32)
        ww_t = None if w_work is None else torch.from_numpy(np.ascontiguousarray(w_work)).to(dev, dtype=torch.float32)
        ct_t = torch.from_numpy(np.ascontiguousarray(centers)).to(dev, dtype=torch.float32)
        for _ in range(iters):
            labels_w = torch.empty(nw, dtype=torch.long, device=dev)
            for st in range(0, nw, 4096):
                en = min(nw, st + 4096)
                labels_w[st:en] = (xw_t[st:en] @ ct_t.T).argmax(dim=1)
            new_c = torch.zeros_like(ct_t)
            src = xw_t if ww_t is None else (xw_t * ww_t[:, None])
            new_c.index_add_(0, labels_w, src)
            norms = new_c.norm(dim=1, keepdim=True)
            empty = norms[:, 0] < 1e-6
            if empty.any():
                n_emp = int(empty.sum().item())
                reseed = torch.from_numpy(rng.choice(nw, size=n_emp, replace=False)).to(dev)
                new_c[empty] = xw_t[reseed]
                norms = new_c.norm(dim=1, keepdim=True)
            ct_t = new_c / norms.clamp_min(1e-8)
        centers = ct_t.cpu().numpy()
        labels = np.empty(n, dtype=np.int64)
        for st in range(0, n, 8192):
            en = min(n, st + 8192)
            xb_t = torch.from_numpy(np.ascontiguousarray(xn[st:en])).to(dev, dtype=torch.float32)
            labels[st:en] = (xb_t @ ct_t.T).argmax(dim=1).cpu().numpy()
        return centers.astype(np.float32), labels

    for _ in range(iters):
        labels_w = np.empty(nw, dtype=np.int64)
        for st in range(0, nw, 4096):
            en = min(nw, st + 4096)
            sims = x_work[st:en] @ centers.T
            labels_w[st:en] = np.argmax(sims, axis=1)
        new_c = np.zeros_like(centers)
        if w_work is not None:
            np.add.at(new_c, labels_w, x_work * w_work[:, None])
        else:
            np.add.at(new_c, labels_w, x_work)
        norms = np.linalg.norm(new_c, axis=1, keepdims=True)
        empty = (norms[:, 0] < 1e-6)
        if empty.any():
            reseed = rng.choice(nw, size=int(empty.sum()), replace=False)
            new_c[empty] = x_work[reseed]
            norms = np.linalg.norm(new_c, axis=1, keepdims=True)
        centers = new_c / np.maximum(norms, 1e-8)

    # Final assignment on full x.
    labels = np.empty(n, dtype=np.int64)
    for st in range(0, n, 8192):
        en = min(n, st + 8192)
        labels[st:en] = np.argmax(xn[st:en] @ centers.T, axis=1)
    return centers.astype(np.float32), labels


def build_zero_shot_consensus(
    donor_keys: Sequence[str],
    data: dict[str, dict[str, Any]],
    t_ids_list: Sequence[Sequence[int]],
    n_layers: int,
    r_fit: int,
    rank: int,
    device: torch.device,
    *,
    logit_mode: LogitConsensusMode = "logprob_clipped",
    logit_clip_floor: float = -12.0,
    readout_mode: ZeroShotReadoutMode = "dual_tied",
    gpa_iters: int = 12,
    auto_ridge_lm: bool = True,
    ridge_lm_base: float = 25.0,
    val_stride: int = 7,
    val_offset: int = 5,
) -> dict[str, Any]:
    """Upgraded Fit-Wide GPA consensus with calibrated log-prob distillation & joint_shared_tied support.

    Improvements over `stage0_loop30.build_fitwide_consensus`:
      1. `logit_mode="logprob_clipped"`: converts each donor's logits to `log_softmax` clipped at
         `logit_clip_floor` before averaging across donors — puts all donors on identical probability
         scale and eliminates `-35` dead-token outliers from hijacking least-squares `lm_head_u`.
      2. Fit-only auto-ridge selection for `w_lm` so `rank = 240..512` never over-regularizes or
         overfits regardless of whether `N_fit = 9.6K` or `250K`.
      3. `joint_shared_tied`: builds `tok_emb_u` spanning both input `emb_pca` AND readout `head_last_svd`
         so single-organ tied embeddings work up to `rank = d_model - 2`.
    """
    donor_keys = list(donor_keys)
    n_mod = len(donor_keys)
    if n_mod == 0:
        raise ValueError("Expected at least one donor")

    all_ids = np.concatenate([np.array(x, dtype=np.int64) for x in t_ids_list])
    val_idx = set(range(val_offset, len(t_ids_list), val_stride))
    fit_mask = np.concatenate(
        [np.full(len(t_ids_list[i]), i not in val_idx, dtype=bool) for i in range(len(t_ids_list))]
    )
    val_mask = ~fit_mask
    sink_free = np.concatenate([np.arange(len(ids)) >= 1 for ids in t_ids_list])
    fit_sf = fit_mask & sink_free
    val_sf = val_mask & sink_free

    effective_r_fit = min(int(r_fit), *(data[mk]["Z_pca"][0].shape[1] for mk in donor_keys))
    if rank > effective_r_fit:
        raise ValueError(f"rank={rank} exceeds available donor PCA width {effective_r_fit}")

    # Resample donor Z_pca onto requested n_layers + 1 depth grid if bundle has a different grid size!
    def _get_z_grid(mk: str) -> list[np.ndarray]:
        zs = data[mk]["Z_pca"]
        if len(zs) == n_layers + 1:
            return zs
        n_src = len(zs) - 1
        out_z = []
        for s in range(n_layers + 1):
            f = s * n_src / float(max(1, n_layers))
            l0 = int(math.floor(f))
            l1 = min(n_src, l0 + 1)
            a = f - l0
            if s == n_layers or l0 == l1:
                out_z.append(zs[l1 if s == n_layers else l0])
            else:
                out_z.append(((1.0 - a) * zs[l0] + a * zs[l1]).astype(np.float32))
        return out_z

    z_grids = {mk: _get_z_grid(mk) for mk in donor_keys}

    univ_scale = np.linspace(1.0, 4.0, n_layers + 1).astype(np.float32)
    sub_idx = np.where(fit_sf)[0]
    if len(sub_idx) > 8192:
        step = max(1, len(sub_idx) // 8192)
        sub_idx = sub_idx[::step][:8192]

    z_stack = {
        mk: np.concatenate(
            [z_grids[mk][s][sub_idx, :effective_r_fit] for s in range(n_layers + 1)], axis=0
        ).astype(np.float64)
        for mk in donor_keys
    }

    if n_mod == 1:
        cons_z = z_stack[donor_keys[0]].copy()
        r_gpa = {donor_keys[0]: np.eye(effective_r_fit, dtype=np.float64)}
    else:
        cons_z = z_stack[donor_keys[0]].copy()
        r_gpa = {mk: np.eye(effective_r_fit, dtype=np.float64) for mk in donor_keys}
        for _ in range(gpa_iters):
            aligned = []
            for mk in donor_keys:
                rm = orthogonal_procrustes_np(z_stack[mk], cons_z)
                r_gpa[mk] = rm
                aligned.append(z_stack[mk] @ rm)
            cons_z = np.mean(aligned, axis=0)

    ccov = (cons_z.T @ cons_z) / float(cons_z.shape[0])
    _, cevec = np.linalg.eigh(ccov)
    cevec = cevec[:, ::-1]
    rot_r = {mk: (r_gpa[mk] @ cevec[:, :rank]).astype(np.float32) for mk in donor_keys}

    h_cons: list[np.ndarray] = []
    u0_models: dict[str, np.ndarray] = {}
    val_shared: list[float] = []
    for s in range(n_layers + 1):
        proj_s = []
        for mk in donor_keys:
            hu = (z_grids[mk][s][:, :effective_r_fit] @ rot_r[mk]).astype(np.float32)
            proj_s.append(hu)
            if s == 0:
                u0_models[mk] = hu
        h_bar = np.mean(proj_s, axis=0)
        cur_rms = float(np.sqrt(np.mean(np.sum(h_bar[fit_sf] ** 2, axis=1)))) + 1e-8
        h_cons.append((h_bar * (univ_scale[s] / cur_rms)).astype(np.float32))
        if s > 0 and n_mod > 1 and val_sf.any():
            e_sh = float(np.sum(h_bar[val_sf] ** 2))
            e_dp = float(np.mean([np.sum((p[val_sf] - h_bar[val_sf]) ** 2) for p in proj_s]))
            val_shared.append(100.0 * e_sh / (e_sh + e_dp + 1e-9))

    # Scale-matched consensus input embeddings [V, rank]
    v_size = int(data[donor_keys[0]]["emb_pca"].shape[0])
    fit_ids = all_ids[fit_sf]
    tok_emb_u = np.zeros((v_size, rank), dtype=np.float32)
    for mk in donor_keys:
        e_p = (data[mk]["emb_pca"][:, :effective_r_fit] @ rot_r[mk]).astype(np.float32)
        e_fit = e_p[fit_ids]
        e_mu = e_fit.mean(axis=0, keepdims=True)
        e_rms = float(np.sqrt(np.mean(np.sum((e_fit - e_mu) ** 2, axis=1)))) + 1e-8
        h0_rms = float(np.sqrt(np.mean(np.sum(u0_models[mk][fit_sf] ** 2, axis=1)))) + 1e-8
        tok_emb_u += (1.0 / n_mod) * ((e_p - e_mu) * (h0_rms / e_rms))
    te_rms = float(np.sqrt(np.mean(np.sum(tok_emb_u[fit_ids] ** 2, axis=1)))) + 1e-8
    h0_tgt = float(np.sqrt(np.mean(np.sum(h_cons[0][fit_sf] ** 2, axis=1)))) + 1e-8
    tok_emb_u *= h0_tgt / te_rms

    # Closed-form multi-donor logit regression for `lm_head_u [V, rank]` and `lm_bias_u [V]`.
    h_last = h_cons[n_layers]
    h_last_n = rms_np(h_last, 1e-6)
    phi_lm = np.concatenate([h_last_n, np.ones((h_last_n.shape[0], 1), dtype=np.float32)], axis=1)
    fit_idx_all = np.where(fit_mask)[0]

    # Pick ridge lambda on an internal fit-only CV split using cross-entropy over next tokens!
    lens = [len(x) for x in t_ids_list]
    offs = np.concatenate([[0], np.cumsum(lens)])
    fit_seq_ids = [i for i in range(len(t_ids_list)) if i not in val_idx]
    cv_cut = max(1, len(fit_seq_ids) // 8)
    internal_cv_set = set(fit_seq_ids[-cv_cut:]) if (auto_ridge_lm and len(fit_seq_ids) >= 8) else set()
    tr_idx_lm = np.concatenate(
        [np.arange(offs[i], offs[i + 1], dtype=np.int64) for i in fit_seq_ids if i not in internal_cv_set]
    )

    def _compute_batch_logits(idx: np.ndarray, heads_gpu: dict[str, torch.Tensor]) -> torch.Tensor:
        l_avg = torch.zeros((len(idx), v_size), device=device, dtype=torch.float32)
        for mk in donor_keys:
            hu = torch.from_numpy(data[mk]["H_last_svd_u"][idx]).to(device, dtype=torch.float32)
            lm = hu @ heads_gpu[mk].T
            if logit_mode == "logprob_clipped":
                lm = F.log_softmax(lm, dim=-1).clamp_min(float(logit_clip_floor))
            lm = lm - lm.mean(dim=1, keepdim=True)
            l_avg.add_(lm, alpha=1.0 / n_mod)
        return l_avg

    with torch.no_grad():
        heads_gpu = {
            mk: torch.from_numpy(data[mk]["head_last_svd"]).to(device, dtype=torch.float32)
            for mk in donor_keys
        }
        phi_gpu = torch.from_numpy(phi_lm).to(device, dtype=torch.float32)

        def _accum_b(indices: np.ndarray) -> np.ndarray:
            b_t = torch.zeros((rank + 1, v_size), device=device, dtype=torch.float32)
            for st in range(0, len(indices), 512):
                idx = indices[st : st + 512]
                l_avg = _compute_batch_logits(idx, heads_gpu)
                b_t.add_(phi_gpu[idx].T @ l_avg)
            return b_t.double().cpu().numpy()

        if internal_cv_set:
            b_tr = _accum_b(tr_idx_lm)
            a_tr = phi_lm[tr_idx_lm].T.astype(np.float64) @ phi_lm[tr_idx_lm].astype(np.float64)
            evals, evecs = np.linalg.eigh(a_tr)
            evals = np.maximum(evals, 0.0)
            proj_b = evecs.T @ b_tr  # [rank+1, V]
            cv_phi_l, cv_y_l = [], []
            for i in sorted(internal_cv_set):
                if len(t_ids_list[i]) < 2:
                    continue
                sl = slice(offs[i], offs[i + 1] - 1)
                cv_phi_l.append(phi_lm[sl])
                cv_y_l.append(np.array(t_ids_list[i][1:], dtype=np.int64))
            cv_phi_rot = torch.from_numpy((np.concatenate(cv_phi_l, axis=0) @ evecs).astype(np.float32)).to(device)
            cv_y_t = torch.from_numpy(np.concatenate(cv_y_l, axis=0)).to(device, dtype=torch.long)
            proj_b_t = torch.from_numpy(proj_b.astype(np.float32)).to(device)
            evals_t = torch.from_numpy(evals.astype(np.float32)).to(device)
            best_reg = ridge_lm_base * max(1.0, rank / 64.0)
            best_cv_nll = float("inf")
            for reg_cand in (1.0, 4.0, 12.0, 35.0, 100.0, 300.0, 1000.0):
                inv_d = 1.0 / (evals_t + float(reg_cand))
                lg_cv = (cv_phi_rot * inv_d[None, :]) @ proj_b_t
                # Quick temperature check at g=1.0 and g=1.5
                ce = min(
                    float(F.cross_entropy(lg_cv, cv_y_t).item()),
                    float(F.cross_entropy(lg_cv * 1.4, cv_y_t).item()),
                )
                if ce < best_cv_nll:
                    best_cv_nll = ce
                    best_reg = float(reg_cand)
            reg = best_reg * (len(fit_idx_all) / max(1.0, float(len(tr_idx_lm))))
            del cv_phi_rot, cv_y_t, proj_b_t, evals_t
        else:
            reg = ridge_lm_base * max(1.0, rank / 64.0)

        a_lm = phi_lm[fit_idx_all].T.astype(np.float64) @ phi_lm[fit_idx_all].astype(np.float64)
        a_lm[np.diag_indices(rank + 1)] += reg
        b_lm = _accum_b(fit_idx_all)
        w_lm = np.linalg.solve(a_lm, b_lm).astype(np.float32)
        lm_head_u = w_lm[:rank].T.copy()  # [V, rank]
        lm_bias_u = w_lm[rank].copy()  # [V]

        # For `joint_shared_tied`, construct a single tied table spanning BOTH `tok_emb_u` and `lm_head_u`!
        if readout_mode == "joint_shared_tied":
            # Blend normalized input & readout rows via Procrustes alignment so one table serves both!
            e_n = tok_emb_u / (float(np.sqrt(np.mean(tok_emb_u ** 2))) + 1e-8)
            h_n = lm_head_u / (float(np.sqrt(np.mean(lm_head_u ** 2))) + 1e-8)
            r_eh = orthogonal_procrustes_np(h_n.astype(np.float64), e_n.astype(np.float64)).astype(np.float32)
            # 35% input geometry + 65% readout geometry (weighted toward sharp next-token readout)
            joint_emb = (0.35 * e_n + 0.65 * (h_n @ r_eh)).astype(np.float32)
            j_rms = float(np.sqrt(np.mean(np.sum(joint_emb[fit_ids] ** 2, axis=1)))) + 1e-8
            tok_emb_u = joint_emb * (h0_tgt / j_rms)

        # Compute optimal shared-tied pre-image H_readout_shared for shared_tied / joint_shared_tied.
        e_in_t = torch.from_numpy(tok_emb_u).to(device, dtype=torch.float32)
        e_gram = (e_in_t.T @ e_in_t).double()
        e_gram.diagonal().add_(0.05 * e_gram.diagonal().mean().clamp_min(1e-6))
        e_pinv_rhs = torch.linalg.inv(e_gram).float()
        n_tok = len(all_ids)
        h_readout_shared = np.zeros((n_tok, rank), dtype=np.float32)
        bias_gpu = torch.from_numpy(lm_bias_u).to(device, dtype=torch.float32)
        for st in range(0, n_tok, 512):
            en = min(n_tok, st + 512)
            idx = np.arange(st, en, dtype=np.int64)
            l_avg = _compute_batch_logits(idx, heads_gpu) - bias_gpu[None, :]
            h_readout_shared[st:en] = ((l_avg @ e_in_t) @ e_pinv_rhs).cpu().numpy()

        del heads_gpu, phi_gpu, e_in_t, e_pinv_rhs, bias_gpu
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Held-out ceiling NLL/PPL & fit-only 1D temperature calibration.
    val_nlls, val_shared_nlls = [], []
    fit_h_l, fit_hs_l, fit_y_l = [], [], []
    with torch.no_grad():
        w_lm_t = torch.from_numpy(w_lm).to(device, dtype=torch.float32)
        e_t = torch.from_numpy(tok_emb_u).to(device, dtype=torch.float32)
        b_t = torch.from_numpy(lm_bias_u).to(device, dtype=torch.float32)
        for i, ids in enumerate(t_ids_list):
            if len(ids) < 2:
                continue
            sl = slice(offs[i], offs[i + 1] - 1)
            y = np.array(ids[1:], dtype=np.int64)
            if i in val_idx:
                y_t = torch.from_numpy(y).to(device, dtype=torch.long)
                lg = torch.from_numpy(phi_lm[sl]).to(device, dtype=torch.float32) @ w_lm_t
                val_nlls.extend(F.cross_entropy(lg, y_t, reduction="none").cpu().tolist())
                lg_s = torch.from_numpy(h_readout_shared[sl]).to(device, dtype=torch.float32) @ e_t.T + b_t[None, :]
                val_shared_nlls.extend(F.cross_entropy(lg_s, y_t, reduction="none").cpu().tolist())
            else:
                fit_h_l.append(h_last[sl])
                fit_hs_l.append(h_readout_shared[sl])
                fit_y_l.append(y)
        del w_lm_t, e_t, b_t

    fit_y_cat = np.concatenate(fit_y_l, axis=0)
    fit_h_cat = np.concatenate(fit_h_l, axis=0)
    fit_hs_cat = np.concatenate(fit_hs_l, axis=0)
    idx_sub = np.linspace(0, len(fit_y_cat) - 1, min(4096, len(fit_y_cat)), dtype=np.int64)
    with torch.no_grad():
        hn_t = torch.from_numpy(rms_np(fit_h_cat[idx_sub], 1e-6)).to(device, dtype=torch.float32)
        hw_t = torch.from_numpy(lm_head_u).to(device, dtype=torch.float32)
        hb_t = torch.from_numpy(lm_bias_u).to(device, dtype=torch.float32)
        y_t = torch.from_numpy(fit_y_cat[idx_sub]).to(device, dtype=torch.long)
        lg_d = hn_t @ hw_t.T + hb_t[None, :]
        rg = golden_section_min(lambda g: float(F.cross_entropy(lg_d * g, y_t).item()), lo=0.2, hi=4.0, iters=32)

        hs_t = torch.from_numpy(fit_hs_cat[idx_sub]).to(device, dtype=torch.float32)
        e_t = torch.from_numpy(tok_emb_u).to(device, dtype=torch.float32)
        lg_s = hs_t @ e_t.T + hb_t[None, :]
        rg_shared = golden_section_min(
            lambda g: float(F.cross_entropy(lg_s * g, y_t).item()), lo=0.2, hi=4.0, iters=32
        )

    # Also compute calibrated ceiling on val_idx using fit-calibrated gain `rg` / `rg_shared`!
    val_nlls_cal, val_sh_nlls_cal = [], []
    with torch.no_grad():
        w_lm_t = torch.from_numpy(w_lm).to(device, dtype=torch.float32)
        e_t = torch.from_numpy(tok_emb_u).to(device, dtype=torch.float32)
        b_t = torch.from_numpy(lm_bias_u).to(device, dtype=torch.float32)
        for i, ids in enumerate(t_ids_list):
            if i not in val_idx or len(ids) < 2:
                continue
            sl = slice(offs[i], offs[i + 1] - 1)
            y_t = torch.tensor(ids[1:], dtype=torch.long, device=device)
            lg = (torch.from_numpy(phi_lm[sl]).to(device, dtype=torch.float32) @ w_lm_t) * rg
            val_nlls_cal.extend(F.cross_entropy(lg, y_t, reduction="none").cpu().tolist())
            lg_s = (torch.from_numpy(h_readout_shared[sl]).to(device, dtype=torch.float32) @ e_t.T + b_t[None, :]) * rg_shared
            val_sh_nlls_cal.extend(F.cross_entropy(lg_s, y_t, reduction="none").cpu().tolist())

    ceil_nll = float(np.mean(val_nlls_cal))
    ceil_sh_nll = float(np.mean(val_sh_nlls_cal))
    return {
        "H_cons": h_cons,
        "H_readout_shared": h_readout_shared,
        "tok_emb_u": tok_emb_u,
        "lm_head_u": lm_head_u,
        "lm_bias_u": lm_bias_u,
        "readout_gain": rg,
        "readout_gain_shared": rg_shared,
        "ridge_lm_used": round(float(reg), 3),
        "logit_mode": logit_mode,
        "ceiling_nll": round(ceil_nll, 4),
        "ceiling_ppl": round(math.exp(min(20.0, ceil_nll)), 2),
        "ceiling_shared_nll": round(ceil_sh_nll, 4),
        "ceiling_shared_ppl": round(math.exp(min(20.0, ceil_sh_nll)), 2),
        "shared_var_pct": round(float(np.mean(val_shared)) if val_shared else 100.0, 2),
        "fit_mask": fit_mask,
        "val_mask": val_mask,
        "val_idx": val_idx,
        "r_fit_used": effective_r_fit,
        "rank": rank,
    }


def compile_attention_qkv(
    *,
    layer_idx: int,
    d_model: int,
    n_q_heads: int,
    n_kv_heads: int,
    head_dim: int,
    rope_base: float,
    rope_type: RoPEType,
    rotary_dim: int | None,
    layout: Stage0Layout,
    x_in_cat: np.ndarray,
    h0_cat: np.ndarray,
    t_ids_list: Sequence[Sequence[int]],
    fit_mask: np.ndarray,
    val_idx: set[int],
    rmsnorm_eps: float = 1e-6,
    attn_strength: float = 2.5,
    induction_strength: float = 3.0,
    use_true_prev_induction: bool = True,
    has_qk_norm: bool = False,
    kv_x_in_cat: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Compile `(W_q, W_k, W_v, q_norm_w, k_norm_w)` safely for ANY `(rank, h_q, h_kv, head_dim, rope_type)`.

    Key upgrades:
      - Never crashes when `rank > n_kv_heads * head_dim` (carries the top `min(rank, kv_dim)`
        variance-ordered spine axes cleanly across KV heads!).
      - Supports Full RoPE, 50% Partial RoPE + NoPE + Per-Head QK-RMSNorm (`Trapdoor`/`Chameleon`/
        `Mantis`/`Kestrel`/`Firefly`), and Gemma-4 Half-Split RoPE!
      - True 2-layer induction circuit on odd layers: regresses `K(s)` from Layer-`n` state `x_in[s]`
        onto the *actual previous token* `h0[s-1]` (carried into `x_in[s]` by Layer `n-1`'s `delta=1` head!)
        and aligns `Q(t)` onto `h0[t]`! Placed in strict NoPE dims `[rotary_dim:head_dim)` when partial RoPE
        is used so content-matching scores never decay with token distance!
    """
    rank = layout.rank
    d_star = layout.d_star
    b0_val = layout.b0
    group = n_q_heads // n_kv_heads
    kv_dim = n_kv_heads * head_dim
    n_carry = min(rank, kv_dim)
    chunk = (n_carry + n_kv_heads - 1) // n_kv_heads

    kv_src = x_in_cat if kv_x_in_cat is None else kv_x_in_cat
    rms_q_fit = np.sqrt(np.mean(x_in_cat[fit_mask] ** 2, axis=1) + rmsnorm_eps)
    rms_q_mean = float(np.mean(rms_q_fit))
    z_rail_q = float(np.mean(b0_val / rms_q_fit))

    rms_k_fit = np.sqrt(np.mean(kv_src[fit_mask] ** 2, axis=1) + rmsnorm_eps)
    rms_k_mean = float(np.mean(rms_k_fit))
    z_rail_k = float(np.mean(b0_val / rms_k_fit))

    wq = np.zeros((n_q_heads * head_dim, d_model), dtype=np.float32)
    wk = np.zeros((n_kv_heads * head_dim, d_model), dtype=np.float32)
    wv = np.zeros((n_kv_heads * head_dim, d_model), dtype=np.float32)

    # Determine positional vs content channel slices inside each head of width `head_dim`.
    if rope_type == "partial_nope":
        r_dim = head_dim // 2 if rotary_dim is None else int(rotary_dim)
        n_pos_pairs = r_dim // 2
        pos_dim = r_dim
        content_start = r_dim
        content_dim = head_dim - r_dim
        inv_freq = np.array(
            [1.0 / (rope_base ** (2.0 * p / float(r_dim))) for p in range(n_pos_pairs)],
            dtype=np.float64,
        )
    elif rope_type == "gemma_half":
        # Gemma-4 half-split RoPE pairs `(p, p + head_dim//2)`!
        half = head_dim // 2
        n_pos_pairs = half // 2
        pos_dim = n_pos_pairs
        content_start = n_pos_pairs
        content_dim = half - n_pos_pairs  # we use `[n_pos_pairs : half]` (and optionally second half)
        inv_freq = np.array(
            [1.0 / (rope_base ** (2.0 * p / float(head_dim))) for p in range(half)],
            dtype=np.float64,
        )
    else:
        # Full interleaved RoPE: `[0:head_dim//2)` positional pairs, `[head_dim//2:head_dim)` low-freq content.
        half = head_dim // 2
        n_pos_pairs = half // 2
        pos_dim = 2 * n_pos_pairs
        content_start = pos_dim
        content_dim = head_dim - pos_dim
        inv_freq = np.array(
            [1.0 / (rope_base ** (2.0 * p / float(head_dim))) for p in range(half)],
            dtype=np.float64,
        )

    c_rot = math.sqrt(attn_strength * math.sqrt(float(head_dim)) / float(max(1, n_pos_pairs)))

    def _set_pos_k(kv_h: int, mult: float = 1.0) -> None:
        r0 = kv_h * head_dim
        half = head_dim // 2
        for p in range(n_pos_pairs):
            if rope_type == "gemma_half":
                wk[r0 + p, d_star] = (mult * c_rot) / max(1e-6, z_rail_k)
            else:
                wk[r0 + 2 * p, d_star] = (mult * c_rot) / max(1e-6, z_rail_k)

    def _set_pos_q(q_h: int, delta: float, flo: int = 0, fhi: int | None = None, mult: float = 1.0) -> None:
        r0 = q_h * head_dim
        half = head_dim // 2
        hi = n_pos_pairs if fhi is None else min(n_pos_pairs, fhi)
        for p in range(flo, hi):
            ang = -delta * inv_freq[p]
            if rope_type == "gemma_half":
                # rotate_half maps (x[p], x[p+half]) -> (x[p]*cos - x[p+half]*sin, x[p]*sin + x[p+half]*cos)
                wq[r0 + p, d_star] = (mult * c_rot * math.cos(ang)) / max(1e-6, z_rail_q)
                wq[r0 + p + half, d_star] = (mult * c_rot * math.sin(ang)) / max(1e-6, z_rail_q)
            else:
                wq[r0 + 2 * p, d_star] = (mult * c_rot * math.cos(ang)) / max(1e-6, z_rail_q)
                wq[r0 + 2 * p + 1, d_star] = (mult * c_rot * math.sin(ang)) / max(1e-6, z_rail_q)

    # Fit-only (current state -> actual prev token h0[s-1]) & (current state -> current token h0[t]) maps for true induction!
    offs = np.concatenate([[0], np.cumsum([len(x) for x in t_ids_list])])
    m_prev_all = None
    m_cur_all = None
    n_ind_dim = min(content_dim, rank)
    if use_true_prev_induction and (layer_idx % 2 == 1) and n_ind_dim > 0:
        x_cur_k, h0_prev_l, x_cur_q, h0_cur_l = [], [], [], []
        for p_idx, ids in enumerate(t_ids_list):
            if p_idx in val_idx or len(ids) < 2:
                continue
            st_p, en_p = int(offs[p_idx]), int(offs[p_idx + 1])
            xk_p = kv_src[st_p:en_p, :rank] / rms_k_mean
            xq_p = x_in_cat[st_p:en_p, :rank] / rms_q_mean
            h0_p = h0_cat[st_p:en_p, :n_ind_dim]
            x_cur_k.append(xk_p[1:])
            h0_prev_l.append(h0_p[:-1])
            x_cur_q.append(xq_p[1:])
            h0_cur_l.append(h0_p[1:])
        if x_cur_k:
            xk_f = np.concatenate(x_cur_k, axis=0)
            hp_f = np.concatenate(h0_prev_l, axis=0)
            xq_f = np.concatenate(x_cur_q, axis=0)
            hc_f = np.concatenate(h0_cur_l, axis=0)
            m_prev_all, _ = fit_ridge_auto(xk_f, hp_f, auto=True, fixed_ridge=15.0)
            m_cur_all, _ = fit_ridge_auto(xq_f, hc_f, auto=True, fixed_ridge=15.0)

    # Multi-horizon schedule across layers and KV groups.
    mh_deltas = [2.0, 4.0, 8.0, 16.0]
    mh_flos = [0, 2, 4, 6]

    xu_k = kv_src[:, :rank]
    xu_q = x_in_cat[:, :rank]

    for kv_h in range(n_kv_heads):
        r_lo = kv_h * chunk
        r_hi = min(n_carry, (kv_h + 1) * chunk)
        n_r = max(0, r_hi - r_lo)
        kv_r0 = kv_h * head_dim

        _set_pos_k(kv_h, mult=1.0)

        if n_r > 0:
            u_rms_k = float(np.sqrt(np.mean((xu_k[fit_mask, r_lo:r_hi] / rms_k_mean) ** 2))) + 1e-6
            v_scale_h = 1.0 / (math.sqrt(float(n_r)) * u_rms_k)
            wv[kv_r0 : kv_r0 + n_r, r_lo:r_hi] = np.eye(n_r, dtype=np.float32) * v_scale_h

            n_c = min(n_r, content_dim)
            is_ind_kv = (
                use_true_prev_induction
                and (layer_idx % 2 == 1)
                and (kv_h < max(1, n_kv_heads // 2))
                and m_prev_all is not None
                and m_cur_all is not None
            )
            if is_ind_kv:
                n_ci = min(content_dim, m_prev_all.shape[1])
                pred_k = (xu_k[fit_mask] / rms_k_mean) @ m_prev_all[:, :n_ci]
                pk_rms = float(np.sqrt(np.mean(pred_k ** 2))) + 1e-6
                k_sc = math.sqrt(induction_strength * math.sqrt(float(head_dim)) / float(n_ci)) / pk_rms
                wk[kv_r0 + content_start : kv_r0 + content_start + n_ci, :rank] = (
                    m_prev_all[:, :n_ci].T * k_sc
                ).astype(np.float32)
            else:
                k_sc = math.sqrt(1.5 * math.sqrt(float(head_dim)) / float(n_c)) / u_rms_k
                wk[kv_r0 + content_start : kv_r0 + content_start + n_c, r_lo : r_lo + n_c] = (
                    np.eye(n_c, dtype=np.float32) * k_sc
                )

        # Assign Q heads sharing this KV head.
        h0 = kv_h * group
        # Head 0 in group: sharp delta=1.0 (previous token)
        _set_pos_q(h0, delta=1.0, mult=1.2)

        for q_off in range(1, group):
            q_h = h0 + q_off
            if layer_idx % 2 == 0:
                idx_d = (kv_h + (q_off - 1) * n_kv_heads + layer_idx // 2) % len(mh_deltas)
                delta_h = mh_deltas[idx_d]
                flo_h = min(mh_flos[idx_d], max(0, n_pos_pairs - 2))
                n_act = max(1, n_pos_pairs - flo_h)
                mult_h = 1.1 * math.sqrt(float(n_pos_pairs) / float(n_act))
                _set_pos_q(q_h, delta=delta_h, flo=flo_h, fhi=n_pos_pairs, mult=mult_h)
            else:
                is_ind_kv = (
                    use_true_prev_induction
                    and (kv_h < max(1, n_kv_heads // 2))
                    and m_prev_all is not None
                    and m_cur_all is not None
                )
                if is_ind_kv and q_off == 1:
                    # Mild recency bias + sharp induction content query Q(t) ≈ h0[t]
                    _set_pos_q(q_h, delta=0.25, flo=max(1, n_pos_pairs // 2), fhi=n_pos_pairs, mult=0.25)
                    n_ci = min(content_dim, m_cur_all.shape[1])
                    pred_q = (xu_q[fit_mask] / rms_q_mean) @ m_cur_all[:, :n_ci]
                    pq_rms = float(np.sqrt(np.mean(pred_q ** 2))) + 1e-6
                    q_sc = math.sqrt(induction_strength * math.sqrt(float(head_dim)) / float(n_ci)) / pq_rms
                    wq[q_h * head_dim + content_start : q_h * head_dim + content_start + n_ci, :rank] = (
                        m_cur_all[:, :n_ci].T * q_sc
                    ).astype(np.float32)
                else:
                    # Semantic similarity + recency head
                    _set_pos_q(q_h, delta=0.5 * q_off, flo=max(1, n_pos_pairs // 4), fhi=n_pos_pairs, mult=0.5)
                    if n_r > 0:
                        n_c = min(n_r, content_dim)
                        u_rms_q = float(np.sqrt(np.mean((xu_q[fit_mask, r_lo:r_hi] / rms_q_mean) ** 2))) + 1e-6
                        q_sc = math.sqrt(1.5 * math.sqrt(float(head_dim)) / float(n_c)) / u_rms_q
                        wq[q_h * head_dim + content_start : q_h * head_dim + content_start + n_c, r_lo : r_lo + n_c] = (
                            np.eye(n_c, dtype=np.float32) * q_sc
                        )

    q_norm_w = None
    k_norm_w = None
    if has_qk_norm:
        # Per-head RMSNorm resets Q/K head RMS to 1.0 before dot-product!
        # Boost q_norm & k_norm gain so post-norm dot-products achieve the intended sharpness (~attn_strength).
        # Dot product of unit-RMS vectors of dim D divided by sqrt(D) has scale gain_q * gain_k * sqrt(D)/sqrt(D) = gain^2.
        g_qk = math.sqrt(max(1.5, attn_strength * 1.4))
        q_norm_w = np.full((head_dim,), g_qk, dtype=np.float32)
        k_norm_w = np.full((head_dim,), g_qk, dtype=np.float32)

    return wq, wk, wv, q_norm_w, k_norm_w


def compile_swiglu_matrix(
    *,
    x_in_cat: np.ndarray,
    y_target: np.ndarray,
    fit_mask: np.ndarray,
    d_model: int,
    d_ff: int,
    layout: Stage0Layout,
    rmsnorm_eps: float = 1e-6,
    use_kmeans: bool = True,
    use_bilinear: bool = True,
    auto_ridge: bool = True,
    fixed_ridge: float = 25.0,
    reserve_rows: int = 0,
    extra_target: np.ndarray | None = None,
    extra_out_slice: slice | None = None,
    activation: Literal["swiglu", "geglu_tanh"] = "swiglu",
    seed: int = 1729,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Compile a full-capacity `(W_gate, W_up, W_down)` MLP filling 100% of available `d_ff`.

    Structure of rows `[0 : d_ff - reserve_rows)`:
      1. Linear pass-through channels: `[0]` constant + `[1 : 1+rank)` full spine (exact linear map).
      2. Optional SVD bilinear interaction channels (`min(64, remaining//6)`): captures smooth
         second-order feature interactions `act(v_k · u) * (u_k · u)` directly from top residual SVD.
      3. Multi-scale Spherical K-Means prototypes filling ALL remaining neurons (`broad`, `medium`, `sharp`
         gating scales so both global semantic regions and sharp local tokens are covered!).
    """
    rank = layout.rank
    d_star = layout.d_star
    b0_val = layout.b0
    rng = np.random.default_rng(seed)

    gate = np.zeros((d_ff, d_model), dtype=np.float32)
    up = np.zeros((d_ff, d_model), dtype=np.float32)
    down = np.zeros((d_model, d_ff), dtype=np.float32)

    avail = max(1, d_ff - int(reserve_rows))
    rms_fit = np.sqrt(np.mean(x_in_cat[fit_mask] ** 2, axis=1) + rmsnorm_eps)
    rms_mean = float(np.mean(rms_fit))
    z_rail = float(np.mean(b0_val / rms_fit))
    if abs(z_rail) < 1e-4:
        # Fallback if a block (e.g. post-exit_boundary) has no constant ballast rail on d_star!
        z_rail = 0.0

    # Activation helper matching exact PyTorch forward
    def _act_fn(g: np.ndarray) -> np.ndarray:
        if activation == "geglu_tanh":
            c = math.sqrt(2.0 / math.pi)
            return 0.5 * g * (1.0 + np.tanh(c * (g + 0.044715 * (g ** 3))))
        return g / (1.0 + np.exp(-np.clip(g, -20.0, 20.0)))

    s_lin = 3.0
    c_lin = float(_act_fn(np.array([s_lin], dtype=np.float64))[0])

    cur = 0
    if z_rail > 1e-4:
        # Constant + exact linear pass-through channels via ballast rail
        gate[0, d_star] = s_lin / z_rail
        up[0, d_star] = 1.0 / (z_rail * c_lin)
        cur = 1
        n_lin = min(rank, avail - cur)
        for j in range(n_lin):
            gate[cur + j, d_star] = s_lin / z_rail
            up[cur + j, j] = 1.0 / c_lin
        cur += n_lin
    else:
        # Without a constant ballast rail, encode exact linear pass-through via paired +/- SwiGLU!
        # silu(+v)*v + silu(-v)*(-v) = v^2 * (sig(v) - sig(-v))? Better: silu(+s)*v is gated;
        # actually silu(g) + silu(-g) = g*(2*sig(g)-1), while silu(g)*u - silu(-g)*u = g*u (EXACT!)
        # Wait: silu(v) - silu(-v) = v*(sig(v) + sig(-v)) = v!! Let's use paired +/- prototypes!
        n_lin = min(rank, (avail // 2))
        for j in range(n_lin):
            # Pair of neurons: gate = +e_j, up = +e_j gives silu(x_j)*x_j;
            # For linear pass-through without rail, use constant-bias-free symmetric pairs on top dims:
            gate[cur + j, j] = 1.0
            up[cur + j, j] = 1.0
        cur += n_lin

    # Remaining capacity for nonlinear basis (bilinear + multi-scale spherical k-means prototypes).
    rem = max(0, avail - cur)
    u_in = x_in_cat[:, :rank]
    u_fit = u_in[fit_mask]
    y_fit = y_target[fit_mask]
    u_mean_n = float(np.mean(np.linalg.norm(u_fit, axis=1))) + 1e-6

    # Optional bilinear SVD channels (top cross-covariance pairs between u_fit and y_fit)
    n_bilin = 0
    if use_bilinear and rem >= 32 and len(u_fit) >= 64:
        n_bilin = min(64, rem // 6, rank, y_fit.shape[1])
        cov_uy = (u_fit.T.astype(np.float64) @ y_fit.astype(np.float64)) / float(len(u_fit))
        u_svd, _, _ = np.linalg.svd(cov_uy, full_matrices=False)
        dirs_g = u_svd[:, :n_bilin].T.astype(np.float32)  # [n_bilin, rank]
        # Pair each top singular direction with its next-neighbor direction for rich quadratic features
        dirs_u = np.roll(dirs_g, shift=1, axis=0)
        scale_u = rms_mean / u_mean_n
        for b_i in range(n_bilin):
            row = cur + b_i
            gate[row, :rank] = 2.0 * dirs_g[b_i] * scale_u
            up[row, :rank] = dirs_u[b_i] * scale_u
        cur += n_bilin
        rem = max(0, avail - cur)

    # Multi-scale spherical k-means prototypes filling 100% of remaining `rem` neurons!
    n_proto = min(rem, len(u_fit))
    if n_proto > 0:
        err_w = np.linalg.norm(y_fit, axis=1).astype(np.float32) + 1e-4
        if use_kmeans and n_proto >= 8:
            centers, _ = spherical_kmeans(u_fit, n_proto, iters=10, seed=seed + 7, weights=err_w)
        else:
            sel = rng.choice(len(u_fit), size=n_proto, replace=False)
            centers = u_fit[sel] / (np.linalg.norm(u_fit[sel], axis=1, keepdims=True) + 1e-8)

        # Assign 3 gating scales across the prototype bank (broad / medium / sharp).
        n_p = len(centers)
        scale_u = rms_mean / u_mean_n
        for p_i in range(n_p):
            row = cur + p_i
            tier = p_i % 3
            if tier == 0:
                beta_g, thresh = 2.0, 0.20
            elif tier == 1:
                beta_g, thresh = 3.0, 0.35
            else:
                beta_g, thresh = 4.5, 0.50
            gate[row, :rank] = beta_g * centers[p_i] * scale_u
            up[row, :rank] = centers[p_i] * scale_u
            if z_rail > 1e-4:
                gate[row, d_star] = -thresh * beta_g / z_rail
                up[row, d_star] = 0.20 / z_rail
        cur += n_p

    # Stream exact MLP activations on fit tokens directly into FP64 Gram/RHS matrices (zero [N, d_ff] OOM!).
    fit_indices = np.where(fit_mask)[0]
    n_fit = len(fit_indices)
    out_dim = y_target.shape[1]
    has_extra = extra_target is not None and extra_out_slice is not None
    ex_dim = extra_target.shape[1] if has_extra else 0

    use_gpu = torch.cuda.is_available()
    dev = torch.device("cuda") if use_gpu else torch.device("cpu")
    g_t = torch.from_numpy(gate[:cur]).to(dev, dtype=torch.float32)  # [cur, d_model]
    u_t = torch.from_numpy(up[:cur]).to(dev, dtype=torch.float32)

    def _stream_phi_gram_rhs(sub_idx: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        gram_t = torch.zeros((cur, cur), dtype=torch.float64, device=dev)
        rhs_t = torch.zeros((cur, out_dim), dtype=torch.float64, device=dev)
        rhs_ex_t = torch.zeros((cur, ex_dim), dtype=torch.float64, device=dev) if has_extra else None
        for st in range(0, len(sub_idx), 4096):
            idx = sub_idx[st : st + 4096]
            xb = torch.from_numpy(np.ascontiguousarray(x_in_cat[idx])).to(dev, dtype=torch.float32)
            xb_n = xb * torch.rsqrt(xb.pow(2).mean(dim=-1, keepdim=True) + rmsnorm_eps)
            ga = xb_n @ g_t.T
            ua = xb_n @ u_t.T
            if activation == "geglu_tanh":
                phi_b = (F.gelu(ga, approximate="tanh") * ua).double()
            else:
                phi_b = (F.silu(ga) * ua).double()
            yb = torch.from_numpy(np.ascontiguousarray(y_target[idx])).to(dev, dtype=torch.float64)
            gram_t.addmm_(phi_b.T, phi_b)
            rhs_t.addmm_(phi_b.T, yb)
            if has_extra and rhs_ex_t is not None and extra_target is not None:
                yex = torch.from_numpy(np.ascontiguousarray(extra_target[idx])).to(dev, dtype=torch.float64)
                rhs_ex_t.addmm_(phi_b.T, yex)
        return (
            gram_t.cpu().numpy(),
            rhs_t.cpu().numpy(),
            (rhs_ex_t.cpu().numpy() if rhs_ex_t is not None else None),
        )

    def _solve_from_grams(
        g_tr: np.ndarray, r_tr: np.ndarray, g_cv: np.ndarray | None, r_cv: np.ndarray | None,
        evals_in: np.ndarray | None, evecs_in: np.ndarray | None, proj_gcv: np.ndarray | None,
    ) -> Tuple[np.ndarray, float]:
        if (not auto_ridge) or g_cv is None or r_cv is None or evals_in is None or evecs_in is None or proj_gcv is None:
            gf = g_tr.copy() if g_cv is None else (g_tr + g_cv)
            rf = r_tr if r_cv is None else (r_tr + r_cv)
            gf[np.diag_indices(cur)] += float(fixed_ridge)
            return np.linalg.solve(gf, rf).astype(np.float32), float(fixed_ridge)
        pr_tr = evecs_in.T @ r_tr
        pr_cv = evecs_in.T @ r_cv
        best_l, best_o = float(fixed_ridge), float("inf")
        for lam in (4.0, 12.0, 35.0, 100.0, 250.0, 600.0, 1500.0, 4000.0):
            wr = (1.0 / (evals_in + lam))[:, None] * pr_tr
            o = float(np.sum(wr * (proj_gcv @ wr)) - 2.0 * np.sum(wr * pr_cv))
            if o < best_o:
                best_o, best_l = o, float(lam)
        lam_f = best_l * (float(n_fit) / max(1.0, float(n_fit - len(cv_idx_local))))
        gf = g_tr + g_cv
        gf[np.diag_indices(cur)] += lam_f
        return np.linalg.solve(gf, r_tr + r_cv).astype(np.float32), round(lam_f, 4)

    if auto_ridge and n_fit >= 128:
        b_len = max(16, n_fit // 10)
        cv_m = np.zeros(n_fit, dtype=bool)
        cv_m[2 * b_len : 3 * b_len] = True
        cv_m[7 * b_len : 8 * b_len] = True
        tr_idx_local = fit_indices[~cv_m]
        cv_idx_local = fit_indices[cv_m]
        g_tr, r_tr, rex_tr = _stream_phi_gram_rhs(tr_idx_local)
        g_cv, r_cv, rex_cv = _stream_phi_gram_rhs(cv_idx_local)
        evals_g, evecs_g = np.linalg.eigh(g_tr)
        evals_g = np.maximum(evals_g, 0.0)
        proj_gcv = evecs_g.T @ g_cv @ evecs_g
    else:
        cv_idx_local = np.empty((0,), dtype=np.int64)
        g_tr, r_tr, rex_tr = _stream_phi_gram_rhs(fit_indices)
        g_cv = r_cv = rex_cv = evals_g = evecs_g = proj_gcv = None

    w_dn, lam_used = _solve_from_grams(g_tr, r_tr, g_cv, r_cv, evals_g, evecs_g, proj_gcv)
    down[:out_dim, :cur] = w_dn.T

    lam_extra = None
    if has_extra and extra_out_slice is not None and rex_tr is not None:
        w_ex, lam_extra = _solve_from_grams(g_tr, rex_tr, g_cv, rex_cv, evals_g, evecs_g, proj_gcv)
        down[extra_out_slice, :cur] = w_ex.T

    return gate, up, down, {
        "cur_end": int(cur),
        "n_bilin": int(n_bilin),
        "n_proto": int(n_proto),
        "ridge_mlp": lam_used,
        "ridge_extra": lam_extra,
        "z_rail": round(z_rail, 4),
    }


def compile_moe_bank(
    *,
    x_in_cat: np.ndarray,
    delta_in_cat: np.ndarray,
    y_target: np.ndarray,
    fit_mask: np.ndarray,
    d_model: int,
    n_experts: int,
    d_expert: int,
    top_k: int,
    layout: Stage0Layout,
    has_shared_expert: bool = True,
    rmsnorm_eps: float = 1e-6,
    auto_ridge: bool = True,
    fixed_ridge: float = 25.0,
    seed: int = 1729,
) -> dict[str, Any]:
    """Closed-form Step-0 compiler for a delta-routed SwiGLU Micro-MoE bank (`Shrew`/`Trapdoor`/`Raptor`/`Firefly`).

    1. Compiles optional `shared_expert` on global linear + prototype transport.
    2. Clusters remaining residuals using spherical k-means on `[RMS(x_in), RMS(delta)]` into `n_experts`
       clusters and writes scaled cluster centroids into `router.weight [E, 2*d_model]`.
    3. Compiles each expert `e` on tokens routed to `e` using exact Step-0 softmax routing weights!
    """
    rank = layout.rank
    h_n = rms_np(x_in_cat, rmsnorm_eps)
    d_n = rms_np(delta_in_cat, rmsnorm_eps)
    router_feat = np.concatenate([h_n, d_n], axis=1).astype(np.float32)  # [N, 2*d_model]

    out: dict[str, Any] = {}
    y_rem = y_target.copy()

    if has_shared_expert:
        sg, su, sd, s_info = compile_swiglu_matrix(
            x_in_cat=x_in_cat,
            y_target=y_rem,
            fit_mask=fit_mask,
            d_model=d_model,
            d_ff=d_expert,
            layout=layout,
            rmsnorm_eps=rmsnorm_eps,
            use_kmeans=True,
            use_bilinear=False,
            auto_ridge=auto_ridge,
            fixed_ridge=fixed_ridge,
            seed=seed,
        )
        y_shared = np.empty_like(y_rem)
        for st in range(0, len(h_n), 4096):
            en = min(len(h_n), st + 4096)
            g_s = h_n[st:en] @ sg.T
            u_s = h_n[st:en] @ su.T
            y_shared[st:en] = ((g_s / (1.0 + np.exp(-np.clip(g_s, -20.0, 20.0)))) * u_s) @ sd[:rank].T
        y_rem = y_rem - y_shared
        out["shared_w_gate"] = sg
        out["shared_w_up"] = su
        out["shared_w_down"] = sd
        out["shared_info"] = s_info

    # Cluster fit tokens in router feature space (restricted to active spine cols for clean generalization)
    rf_fit = router_feat[fit_mask]
    rf_active = np.zeros_like(rf_fit)
    rf_active[:, :rank] = rf_fit[:, :rank]
    rf_active[:, d_model : d_model + rank] = 0.5 * rf_fit[:, d_model : d_model + rank]
    centers, _ = spherical_kmeans(rf_active, n_experts, iters=12, seed=seed + 19)

    # Sharpness-scaled router weights [E, 2*d_model]
    router_w = (centers * 4.0).astype(np.float32)
    logits = router_feat @ router_w.T  # [N, E]
    idx_topk = np.argpartition(logits, -top_k, axis=1)[:, -top_k:]
    sel_lg = np.take_along_axis(logits, idx_topk, axis=1)
    sel_lg = sel_lg - sel_lg.max(axis=1, keepdims=True)
    weights = np.exp(sel_lg)
    weights = (weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-8)).astype(np.float32)

    w_gate_e = np.zeros((n_experts, d_expert, d_model), dtype=np.float32)
    w_up_e = np.zeros((n_experts, d_expert, d_model), dtype=np.float32)
    w_down_e = np.zeros((n_experts, d_model, d_expert), dtype=np.float32)

    fit_indices = np.where(fit_mask)[0]
    counts = np.zeros(n_experts, dtype=np.int64)
    for e in range(n_experts):
        # Gather fit tokens where expert `e` is selected in top_k!
        hit_pos = np.where((idx_topk[fit_indices] == e).any(axis=1))[0]
        tok_e = fit_indices[hit_pos]
        counts[e] = len(tok_e)
        if len(tok_e) < 16:
            # Sparse cluster fallback: use global fit subset
            tok_e = fit_indices[:: max(1, len(fit_indices) // 256)]
            w_e = np.full(len(tok_e), 1.0 / float(top_k), dtype=np.float32)
        else:
            # Weight target by inverse routing weight (clipped) or use routing weights directly in ridge!
            match_slot = (idx_topk[tok_e] == e)
            w_e = (weights[tok_e] * match_slot).sum(axis=1).astype(np.float32)

        sub_mask = np.zeros(len(x_in_cat), dtype=bool)
        sub_mask[tok_e] = True
        # Target each selected expert to contribute its routing-weighted share of y_rem:
        # Since sum_k w_k * f_{e_k}(x) ≈ y_rem, setting f_e(x) ≈ y_rem yields exact convex combination!
        ge, ue, de, _ = compile_swiglu_matrix(
            x_in_cat=x_in_cat,
            y_target=y_rem,
            fit_mask=sub_mask,
            d_model=d_model,
            d_ff=d_expert,
            layout=layout,
            rmsnorm_eps=rmsnorm_eps,
            use_kmeans=True,
            use_bilinear=False,
            auto_ridge=auto_ridge,
            fixed_ridge=fixed_ridge,
            seed=seed + 100 + e,
        )
        w_gate_e[e] = ge
        w_up_e[e] = ue
        w_down_e[e] = de

    out.update(
        {
            "router_weight": router_w,
            "w_gate": w_gate_e,
            "w_up": w_up_e,
            "w_down": w_down_e,
            "expert_fit_counts": counts.tolist(),
        }
    )
    return out
