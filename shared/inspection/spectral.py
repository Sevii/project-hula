"""Spectral decomposition (SVD(W), SVD(ΔW), OV/QK circuits, activation PCA, and exact Core Jacobian J_F(h))."""

from __future__ import annotations

import math
from typing import Any

import torch

from shared.inspection.adapter import ModelAdapter


def _svd_metrics(mat: torch.Tensor, init_std: float = 0.02) -> dict[str, Any]:
    """Compute Roy-Vetterli effective rank, energy ranks, condition number, and MP edge ratio."""
    w = mat.detach().float()
    if w.ndim != 2 or min(w.shape) == 0:
        return {}
    s = torch.linalg.svdvals(w)
    m, n = w.shape
    k = int(s.numel())
    s_sum = float(s.sum().item())
    if s_sum <= 1e-12:
        return {
            "shape": [m, n],
            "effective_rank": 0.0,
            "rel_rank": 0.0,
            "rank_90": 0,
            "rank_99": 0,
            "sigma_max": 0.0,
            "top1_energy": 0.0,
            "mp_edge_ratio": 0.0,
            "top_sv": [0.0] * min(16, k),
        }

    p = (s / s_sum).clamp(min=1e-12)
    eff_rank = float(torch.exp(-(p * p.log()).sum()).item())
    energy = s.pow(2)
    cum_e = torch.cumsum(energy, dim=0) / energy.sum().clamp(min=1e-12)
    rank_90 = int((cum_e < 0.90).sum().item()) + 1
    rank_99 = int((cum_e < 0.99).sum().item()) + 1
    mp_edge = init_std * (math.sqrt(m) + math.sqrt(n))

    return {
        "shape": [m, n],
        "effective_rank": eff_rank,
        "rel_rank": eff_rank / float(k),
        "rank_90": min(rank_90, k),
        "rank_99": min(rank_99, k),
        "sigma_max": float(s[0].item()),
        "sigma_min": float(s[-1].item()),
        "top1_energy": float((energy[0] / energy.sum().clamp(min=1e-12)).item()),
        "mp_edge_ratio": float(s[0].item()) / max(1e-8, mp_edge),
        "top_sv": [float(v) for v in s[: min(16, k)].tolist()],
    }


@torch.no_grad()
def analyze_weight_spectra(
    adapter: ModelAdapter,
    base_state_dict: dict[str, torch.Tensor] | None = None,
    include_ov_qk: bool = False,
) -> dict[str, Any]:
    """Compute full SVD metrics on all 2D model weights (and ΔW = W - W_base when provided)."""
    init_std = float(getattr(adapter.cfg, "init_std", 0.02))
    weights_out: dict[str, Any] = {}
    delta_out: dict[str, Any] = {}

    for name, w in adapter.iter_weight_matrices():
        weights_out[name] = _svd_metrics(w, init_std=init_std)
        if base_state_dict is not None and name in base_state_dict:
            wb = base_state_dict[name].to(w.device, dtype=torch.float32)
            if wb.shape == w.shape:
                dw = w.float() - wb
                m_dw = _svd_metrics(dw, init_std=init_std)
                m_dw["rel_fro_change"] = float(dw.norm().item() / max(1e-8, wb.norm().item()))
                delta_out[name] = m_dw

    out: dict[str, Any] = {"weights": weights_out}
    if delta_out:
        out["delta_weights"] = delta_out

    if include_ov_qk:
        ov_qk: dict[str, Any] = {}
        for bname, blk in adapter.iter_blocks():
            wq = blk.wq.weight.detach().float()  # [Hq*Dh, D]
            wk = blk.wk.weight.detach().float()  # [Hkv*Dh, D]
            wv = blk.wv.weight.detach().float()  # [Hkv*Dh, D]
            wo = blk.wo.weight.detach().float()  # [D, Hq*Dh]
            hd = blk.head_dim
            n_rep = blk.n_q_heads // blk.n_kv_heads
            ov_ranks: list[float] = []
            qk_ranks: list[float] = []
            for h in range(blk.n_q_heads):
                kvh = h // n_rep
                w_qh = wq[h * hd : (h + 1) * hd, :]       # [Dh, D]
                w_kh = wk[kvh * hd : (kvh + 1) * hd, :]   # [Dh, D]
                w_vh = wv[kvh * hd : (kvh + 1) * hd, :]   # [Dh, D]
                w_oh = wo[:, h * hd : (h + 1) * hd]       # [D, Dh]
                # Singular values of W_oh @ W_vh equal singular values of small Dh x Dh Gram via QR,
                # or direct D x D SVD (at D <= 640 takes < 2 ms)
                ov_s = torch.linalg.svdvals(w_oh @ w_vh)[:hd]
                qk_s = torch.linalg.svdvals(w_qh.T @ w_kh)[:hd]
                for sv, dst in ((ov_s, ov_ranks), (qk_s, qk_ranks)):
                    p = (sv / sv.sum().clamp(min=1e-12)).clamp(min=1e-12)
                    dst.append(float(torch.exp(-(p * p.log()).sum()).item()))
            ov_qk[bname] = {"ov_eff_rank": ov_ranks, "qk_eff_rank": qk_ranks}
        out["ov_qk_circuits"] = ov_qk

    return out


@torch.no_grad()
def analyze_activation_pca(
    adapter: ModelAdapter,
    input_ids_list: list[torch.Tensor],
    max_tokens_per_stage: int = 2048,
) -> dict[str, Any]:
    """Compute residual stream PCA effective rank, participation ratio, and step-size contraction across stages."""
    stage_vecs: dict[str, list[torch.Tensor]] = {}
    stage_order: list[str] = []
    loop_names: list[str] = []

    for ids in input_ids_list:
        trace = adapter.trace_forward(ids, capture_attn=False)
        if not stage_order:
            stage_order = [name for name, _ in trace.stages]
            loop_names = [trace.stages[i][0] for i in trace.loop_stage_indices]
        for name, h in trace.stages:
            flat = h.detach().float().reshape(-1, h.shape[-1])
            stage_vecs.setdefault(name, []).append(flat)

    stages_out: list[dict[str, Any]] = []
    prev_h: torch.Tensor | None = None
    for name in stage_order:
        mat = torch.cat(stage_vecs[name], dim=0)
        if mat.shape[0] > max_tokens_per_stage:
            mat = mat[:max_tokens_per_stage]
        centered = mat - mat.mean(dim=0, keepdim=True)
        s = torch.linalg.svdvals(centered)
        eigs = s.pow(2)
        e_sum = float(eigs.sum().item())
        if e_sum > 1e-12:
            p = (eigs / e_sum).clamp(min=1e-12)
            eff_rank = float(torch.exp(-(p * p.log()).sum()).item())
            part_ratio = float((e_sum * e_sum) / max(1e-12, float(eigs.pow(2).sum().item())))
            top1_var = float(eigs[0].item() / e_sum)
        else:
            eff_rank = part_ratio = top1_var = 0.0

        rms_val = float(mat.pow(2).mean().sqrt().item())
        step_rel = None
        if prev_h is not None and prev_h.shape == mat.shape:
            step_rel = float((mat - prev_h).pow(2).mean().sqrt().item() / max(1e-8, float(prev_h.pow(2).mean().sqrt().item())))
        prev_h = mat
        stages_out.append(
            {
                "stage": name,
                "is_loop_checkpoint": name in loop_names,
                "rms": rms_val,
                "eff_rank": eff_rank,
                "participation_ratio": part_ratio,
                "top1_var_frac": top1_var,
                "rel_step_from_prev": step_rel,
            }
        )

    return {"stages": stages_out, "loop_stages": loop_names}


def analyze_core_jacobian(
    adapter: ModelAdapter,
    sample_sequences: list[torch.Tensor],
    positions_per_seq: int = 2,
) -> dict[str, Any]:
    """Compute exact d x d Core Jacobian J_F(h) = dF(h, C)/dh eigenvalues, spectral radius, and probe alignment."""
    samples_out: list[dict[str, Any]] = []
    scatter_eigs: list[list[float]] = []

    for s_idx, ids in enumerate(sample_sequences):
        t = ids.shape[1]
        if t < 4:
            continue
        # Sample positions near middle and end of prompt
        if positions_per_seq == 1:
            positions = [t - 1]
        else:
            step = max(1, (t - 2) // positions_per_seq)
            positions = [min(t - 1, max(1, (k + 1) * step)) for k in range(positions_per_seq)]
            positions[-1] = t - 1

        for pos in positions:
            h_init, step_fn, probe_u = adapter.build_core_jacobian_fn(ids[:1], token_pos=pos)
            # Exact D x D Jacobian in FP32
            jac = torch.func.jacrev(step_fn)(h_init).detach().float()  # [D, D]
            d = jac.shape[0]
            eigs = torch.linalg.eigvals(jac.cpu())  # complex64 on CPU (reliable across CUDA/MPS/CPU)
            mags = eigs.abs()
            spec_radius = float(mags.max().item())
            expansive_frac = float((mags > 1.05).float().mean().item())
            neutral_frac = float(((mags >= 0.95) & (mags <= 1.05)).float().mean().item())
            contractive_frac = float((mags < 0.95).float().mean().item())

            # Residual update operator (J_F - I) singular values & ProbeLoop probe alignment
            eye = torch.eye(d, device=jac.device, dtype=torch.float32)
            j_res = (jac - eye).cpu()
            _, sv_res, vh_res = torch.linalg.svd(j_res)
            top_sv = [float(v) for v in sv_res[: min(16, d)].tolist()]

            entry: dict[str, Any] = {
                "seq_idx": s_idx,
                "token_pos": int(pos),
                "spectral_radius": spec_radius,
                "median_eig_mag": float(mags.median().item()),
                "expansive_frac": expansive_frac,
                "neutral_frac": neutral_frac,
                "contractive_frac": contractive_frac,
                "res_top_sv": top_sv,
            }

            if probe_u is not None:
                u_cpu = probe_u.cpu().float()
                u_unit = u_cpu / u_cpu.norm().clamp(min=1e-8)
                top5_v = vh_res[: min(5, d), :]  # [5, D] right singular vectors
                cos_top5 = [float(abs(torch.dot(u_unit, top5_v[i]).item())) for i in range(top5_v.shape[0])]
                j_u_norm = float((j_res @ u_unit).norm().item())
                rms_sv = float(sv_res.pow(2).mean().sqrt().item())
                entry["probe_top5_sv_cos"] = cos_top5
                entry["probe_rayleigh_gain"] = j_u_norm / max(1e-8, rms_sv)

            samples_out.append(entry)
            # Keep the first sample's full complex eigenvalue scatter (capped to 256 points) for unit-circle plot
            if not scatter_eigs:
                order = torch.argsort(mags, descending=True)[: min(256, d)]
                sel = eigs[order]
                scatter_eigs = [[round(float(z.real), 4), round(float(z.imag), 4)] for z in sel]

    mean_rho = sum(s["spectral_radius"] for s in samples_out) / max(1, len(samples_out))
    mean_exp = sum(s["expansive_frac"] for s in samples_out) / max(1, len(samples_out))
    mean_con = sum(s["contractive_frac"] for s in samples_out) / max(1, len(samples_out))
    out: dict[str, Any] = {
        "mean_spectral_radius": mean_rho,
        "mean_expansive_frac": mean_exp,
        "mean_contractive_frac": mean_con,
        "samples": samples_out,
        "eigenvalue_scatter": scatter_eigs,
    }
    if samples_out and "probe_rayleigh_gain" in samples_out[0]:
        out["mean_probe_rayleigh_gain"] = sum(s["probe_rayleigh_gain"] for s in samples_out) / len(samples_out)
    return out
