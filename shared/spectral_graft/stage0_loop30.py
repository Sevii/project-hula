"""Closed-form Step-0 Spectral Graft compiler for tied-embedding Loop30 Stage 1.

Adapts and extends `danveloper/stage0-spectral-graft` for Project Hula:
  - Pure PyTorch + NumPy (no SciPy dependency).
  - Strict fit-only moment estimation (zero train/val leakage).
  - 100% vocabulary mapping for external tokenizers via byte-exact matching plus
    subword piece averaging for non-exact tokens.
  - Strictly tied embeddings (`29,368,832` exact params) with ballast rail (`D_STAR`)
    and unigram log-bias rail (`D_BIAS`), supporting both `dual_tied` and `shared_tied`
    readout layouts.
  - Built-in local Hula donor capture (CPU/GPU), external HF donor capture (GPU),
    emb-only baseline, and shuffled-target compiled control.
"""

from __future__ import annotations

import gc
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from models.loop30.config import LOOP30_STAGE1_EXACT_PARAMS, Loop30ModelConfig
from models.loop30.model import Loop30Transformer
from shared.blocks import build_rope_cache

ReadoutMode = Literal["dual_tied", "shared_tied"]
AttnCompileMode = Literal["v2_local", "multi_horizon_induction"]


@dataclass(frozen=True)
class Stage0Layout:
    """Column partition of the Loop30 residual stream for Stage-0 grafting."""

    d_model: int
    rank: int
    readout_mode: ReadoutMode
    d_bias: int
    d_star: int
    b0: float

    @property
    def spine_slice(self) -> slice:
        return slice(0, self.rank)

    @property
    def readout_slice(self) -> slice:
        if self.readout_mode == "dual_tied":
            return slice(self.rank, 2 * self.rank)
        return slice(0, self.rank)

    @property
    def free_slice(self) -> slice:
        start = 2 * self.rank if self.readout_mode == "dual_tied" else self.rank
        return slice(start, self.d_bias)

    @property
    def rail_start(self) -> int:
        return self.d_bias

    def to_dict(self) -> dict[str, Any]:
        return {
            "d_model": self.d_model,
            "rank": self.rank,
            "readout_mode": self.readout_mode,
            "d_bias": self.d_bias,
            "d_star": self.d_star,
            "b0": self.b0,
            "spine_range": [self.spine_slice.start, self.spine_slice.stop],
            "readout_range": [self.readout_slice.start, self.readout_slice.stop],
            "free_range": [self.free_slice.start, self.free_slice.stop],
            "free_fraction": (self.free_slice.stop - self.free_slice.start) / float(self.d_model),
        }


def make_layout(
    d_model: int = 512,
    rank: int = 96,
    readout_mode: ReadoutMode = "dual_tied",
    b0: float | None = None,
) -> Stage0Layout:
    d_star = d_model - 1
    d_bias = d_model - 2
    min_needed = (2 * rank + 2) if readout_mode == "dual_tied" else (rank + 2)
    if rank <= 0 or min_needed >= d_model:
        raise ValueError(f"Invalid rank={rank} for d_model={d_model}, readout_mode={readout_mode}")
    return Stage0Layout(
        d_model=d_model,
        rank=rank,
        readout_mode=readout_mode,
        d_bias=d_bias,
        d_star=d_star,
        b0=math.sqrt(float(d_model)) if b0 is None else float(b0),
    )


def rms_np(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """RMS-normalize along the trailing feature axis."""
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)


def orthogonal_procrustes_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact minimizer of ||A R - B||_F over orthogonal R (no SciPy required)."""
    u, _, vt = np.linalg.svd(a.T @ b, full_matrices=False)
    return u @ vt


def golden_section_min(fn, lo: float = 0.25, hi: float = 3.0, iters: int = 32) -> float:
    """Deterministic 1D bounded minimization via golden-section search."""
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    a, b = float(lo), float(hi)
    c = b - phi * (b - a)
    d = a + phi * (b - a)
    fc, fd = float(fn(c)), float(fn(d))
    for _ in range(iters):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc = float(fn(c))
        else:
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd = float(fn(d))
    return 0.5 * (a + b)


def byte_level_decoder() -> dict[str, int]:
    """Exact inverse of GPT-2 / Hugging Face ByteLevel BPE character mapping."""
    visible = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    mapping = {chr(b): b for b in visible}
    for i, b in enumerate(sorted(set(range(256)) - visible)):
        mapping[chr(256 + i)] = b
    return mapping


def decode_hula_vocab(hula_tok) -> Tuple[List[str], List[bytes], set[int]]:
    """Decode every Hula token to exact UTF-8/raw bytes and identify special token IDs."""
    vocab_size = hula_tok.get_vocab_size()
    added = set(hula_tok.get_added_tokens_decoder().keys())
    byte_map = byte_level_decoder()
    strings: List[str] = []
    raw_bytes: List[bytes] = []
    for tid in range(vocab_size):
        piece = hula_tok.id_to_token(tid)
        if tid in added or piece is None:
            s = piece or ""
            strings.append(s)
            raw_bytes.append(s.encode("utf-8", errors="ignore"))
            continue
        try:
            b = bytes(byte_map[c] for c in piece)
            s = b.decode("utf-8")
        except (KeyError, UnicodeDecodeError):
            s = hula_tok.decode([tid], skip_special_tokens=False)
            b = s.encode("utf-8", errors="ignore")
        strings.append(s)
        raw_bytes.append(b)
    return strings, raw_bytes, added


def map_hula_vocab_to_donor(
    hula_tok,
    donor_tok,
    emb_w: np.ndarray,
    head_w: np.ndarray,
    *,
    is_exact_vocab: bool = False,
) -> Tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Map 100% of Hula's vocabulary onto a donor's input & output tables.

    Single-token exact matches copy directly; multi-subword Hula pieces average the
    constituent donor rows (`0.85` damping on readout rows, matching `stage0-spectral-graft`),
    eliminating random-init embedding holes.
    """
    v_hula = hula_tok.get_vocab_size()
    v_donor, d_m = emb_w.shape
    emb_out = np.zeros((v_hula, d_m), dtype=np.float32)
    head_out = np.zeros((v_hula, d_m), dtype=np.float32)

    if is_exact_vocab:
        if v_donor < v_hula:
            raise ValueError(f"Donor vocab {v_donor} < Hula vocab {v_hula}")
        emb_out[:] = emb_w[:v_hula]
        head_out[:] = head_w[:v_hula]
        return emb_out, head_out, {
            "total": v_hula,
            "exact": v_hula,
            "subword_avg": 0,
            "special": 0,
            "fallback": 0,
        }

    strings, raw_bytes, added = decode_hula_vocab(hula_tok)

    # Build direct byte lookup over donor's ordinary vocabulary for exact single-token hits.
    donor_added = set(getattr(donor_tok, "all_special_ids", []) or [])
    donor_vocab = donor_tok.get_vocab()
    byte_map = byte_level_decoder()
    donor_by_bytes: dict[bytes, int | None] = {}
    for piece, idx in donor_vocab.items():
        if idx in donor_added or not (0 <= idx < v_donor):
            continue
        if piece.startswith("<0x") and piece.endswith(">") and len(piece) == 6:
            try:
                key = bytes([int(piece[3:5], 16)])
            except ValueError:
                continue
        elif "▁" in piece:
            key = piece.replace("▁", " ").encode("utf-8")
        else:
            try:
                key = bytes(byte_map[c] for c in piece)
            except KeyError:
                key = piece.encode("utf-8")
        if key not in donor_by_bytes:
            donor_by_bytes[key] = idx
        else:
            donor_by_bytes[key] = None  # ambiguous; fall back to tokenizer encode

    eos_d = donor_tok.eos_token_id if donor_tok.eos_token_id is not None else 0
    bos_d = donor_tok.bos_token_id if donor_tok.bos_token_id is not None else eos_d
    pad_d = donor_tok.pad_token_id if donor_tok.pad_token_id is not None else eos_d
    mean_emb = emb_w.mean(axis=0).astype(np.float32)

    # Batch-encode non-exact pieces with the donor tokenizer.
    pending_ids: List[int] = []
    pending_texts: List[str] = []
    stats = {"total": v_hula, "exact": 0, "subword_avg": 0, "special": 0, "fallback": 0}

    for tid in range(v_hula):
        if tid in added:
            tok_name = strings[tid].lower()
            if "bos" in tok_name:
                did = bos_d
            elif "pad" in tok_name:
                did = pad_d
            else:
                did = eos_d
            did = did if 0 <= did < v_donor else 0
            emb_out[tid] = emb_w[did]
            head_out[tid] = head_w[did]
            stats["special"] += 1
            continue

        direct = donor_by_bytes.get(raw_bytes[tid])
        if direct is not None and 0 <= direct < v_donor:
            emb_out[tid] = emb_w[direct]
            head_out[tid] = head_w[direct]
            stats["exact"] += 1
        else:
            pending_ids.append(tid)
            pending_texts.append(strings[tid])

    if pending_texts:
        enc_all = donor_tok(pending_texts, add_special_tokens=False)["input_ids"]
        for tid, sub_ids in zip(pending_ids, enc_all, strict=True):
            valid_ids = [i for i in sub_ids if 0 <= i < v_donor]
            if len(valid_ids) == 1:
                emb_out[tid] = emb_w[valid_ids[0]]
                head_out[tid] = head_w[valid_ids[0]]
                stats["exact"] += 1
            elif len(valid_ids) > 1:
                emb_out[tid] = emb_w[valid_ids].mean(axis=0)
                head_out[tid] = 0.85 * head_w[valid_ids].mean(axis=0)
                stats["subword_avg"] += 1
            else:
                emb_out[tid] = mean_emb
                head_out[tid] = 0.0
                stats["fallback"] += 1

    return emb_out, head_out, stats


def align_hula_token_positions(hula_tok, donor_tok, text: str) -> Tuple[List[int], List[int], List[int]]:
    """Map every Hula token span end to the closest donor token character offset."""
    enc_t = hula_tok.encode(text, add_special_tokens=False)
    t_ids = enc_t.ids
    t_ends = [off[1] for off in enc_t.offsets]

    d_ids = donor_tok.encode(text, add_special_tokens=False)
    if not d_ids:
        return t_ids, [0], [0] * len(t_ids)
    d_ends = None
    try:
        enc_d = donor_tok(text, add_special_tokens=False, return_offsets_mapping=True)
        if "offset_mapping" in enc_d and len(enc_d["offset_mapping"]) == len(d_ids):
            d_ends = [o[1] for o in enc_d["offset_mapping"]]
    except Exception:
        pass
    if d_ends is None:
        d_ends = [
            len(donor_tok.decode(d_ids[: k + 1], skip_special_tokens=False))
            for k in range(len(d_ids))
        ]
    d_ends_arr = np.array(d_ends, dtype=np.int64)
    pos_map = [int(np.argmin(np.abs(d_ends_arr - te))) for te in t_ends]
    return t_ids, d_ids, pos_map


def compress_donor_bundle(
    h_cat: Sequence[np.ndarray],
    emb_mapped: np.ndarray,
    head_mapped: np.ndarray,
    fit_sf: np.ndarray,
    fit_mask: np.ndarray,
    r_fit: int,
    device: torch.device,
) -> dict[str, Any]:
    """Compress raw donor depth trajectories + tables into compact Fit-Wide PCA + logit SVD."""
    n_depths = len(h_cat)
    d_m = int(h_cat[0].shape[-1])
    sub_idx = np.where(fit_sf)[0]
    if len(sub_idx) > 4096:
        sub_idx = sub_idx[::2]

    h_std_all: List[np.ndarray] = []
    blocks: List[np.ndarray] = []
    for s in range(n_depths):
        x = h_cat[s].astype(np.float32, copy=False)
        xn = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)
        mu = xn[fit_sf].mean(axis=0, keepdims=True)
        xc = xn - mu
        rms = float(np.sqrt(np.mean(np.sum(xc[fit_sf] ** 2, axis=1)))) + 1e-8
        h_std = (xc / rms).astype(np.float32)
        h_std_all.append(h_std)
        blocks.append(h_std[sub_idx])

    stacked = np.concatenate(blocks, axis=0)
    k_pca = min(int(r_fit), d_m)
    st_t = torch.from_numpy(stacked).to(device, dtype=torch.float32)
    cov_t = (st_t.T @ st_t) / float(stacked.shape[0])
    _, evecs_t = torch.linalg.eigh(cov_t.double())
    v_k = evecs_t[:, -k_pca:].flip(1).float().cpu().numpy()
    del st_t, cov_t, evecs_t

    z_pca = [np.matmul(h_std_all[s], v_k).astype(np.float32) for s in range(n_depths)]
    en = emb_mapped.astype(np.float32, copy=False)
    en = en / (np.linalg.norm(en, axis=1, keepdims=True) + 1e-8)
    emb_pca = np.matmul(en, v_k).astype(np.float32)

    # Compact final-layer SVD factorization for multi-donor ensemble logit regression.
    k_lg = min(int(r_fit), d_m)
    h_last = h_cat[-1].astype(np.float32, copy=False)
    hlt = torch.from_numpy(h_last).to(device, dtype=torch.float32)
    cov_l = (hlt[fit_mask].T @ hlt[fit_mask]) / float(max(1, int(fit_mask.sum())))
    _, el_t = torch.linalg.eigh(cov_l.double())
    v_last = el_t[:, -k_lg:].flip(1).float()
    h_last_svd_u = (hlt @ v_last).cpu().numpy().astype(np.float32)
    head_last_svd = np.empty((head_mapped.shape[0], k_lg), dtype=np.float32)
    for st in range(0, head_mapped.shape[0], 4096):
        ht = torch.from_numpy(head_mapped[st : st + 4096]).to(device, dtype=torch.float32)
        head_last_svd[st : st + 4096] = (ht @ v_last).cpu().numpy().astype(np.float32)
    del hlt, cov_l, el_t, v_last

    return {
        "Z_pca": z_pca,
        "emb_pca": emb_pca,
        "H_last_svd_u": h_last_svd_u,
        "head_last_svd": head_last_svd,
        "d_model": d_m,
        "k_pca": k_pca,
    }


def interpolate_depth_grid(states_list: Sequence[np.ndarray], n_grid: int) -> List[np.ndarray]:
    """Resample an arbitrary donor depth sequence `[0..n_L]` onto `n_grid + 1` uniform depths."""
    n_l = len(states_list) - 1
    out: List[np.ndarray] = []
    for s in range(n_grid + 1):
        f = s * n_l / float(n_grid)
        l0 = int(math.floor(f))
        l1 = min(n_l, l0 + 1)
        a = f - l0
        if s == n_grid or l0 == l1:
            out.append(states_list[l1 if s == n_grid else l0].astype(np.float32, copy=False))
        else:
            out.append(((1.0 - a) * states_list[l0] + a * states_list[l1]).astype(np.float32))
    return out


def calibrate_readout_gain(
    h_last: np.ndarray,
    y: np.ndarray,
    lm_head_u: np.ndarray,
    lm_bias_u: np.ndarray,
    device: torch.device,
) -> float:
    """Fit-only 1D scalar gain calibration for Step-0 readout logits."""
    hn = rms_np(h_last, 1e-6)
    if len(y) > 2048:
        idx = np.linspace(0, len(y) - 1, 2048, dtype=np.int64)
        hn, y = hn[idx], y[idx]
    with torch.no_grad():
        hn_t = torch.from_numpy(hn).to(device, dtype=torch.float32)
        hw_t = torch.from_numpy(lm_head_u).to(device, dtype=torch.float32)
        hb_t = torch.from_numpy(lm_bias_u).to(device, dtype=torch.float32)
        y_t = torch.from_numpy(y).to(device, dtype=torch.long)
        lg_base = hn_t @ hw_t.T + hb_t[None, :]

        def loss_fn(g: float) -> float:
            return float(F.cross_entropy(lg_base * g, y_t).item())

        return golden_section_min(loss_fn, lo=0.25, hi=3.0, iters=32)


def build_fitwide_consensus(
    donor_keys: Sequence[str],
    data: Dict[str, dict],
    t_ids_list: Sequence[Sequence[int]],
    n_layers: int,
    r_fit: int,
    rank: int,
    device: torch.device,
    *,
    gpa_iters: int = 12,
    ridge_lm_base: float = 25.0,
) -> dict[str, Any]:
    """Fit-Wide GPA (`r_fit -> rank`) with strict passage-level train/val separation."""
    donor_keys = list(donor_keys)
    n_mod = len(donor_keys)
    if n_mod == 0:
        raise ValueError("Expected at least one donor")
    all_ids = np.concatenate([np.array(x, dtype=np.int64) for x in t_ids_list])
    val_idx = set(range(5, len(t_ids_list), 7))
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

    univ_scale = np.linspace(1.0, 8.0, n_layers + 1).astype(np.float32)
    sub_idx = np.where(fit_sf)[0]
    if len(sub_idx) > 4096:
        sub_idx = sub_idx[::2]

    z_stack = {
        mk: np.concatenate(
            [data[mk]["Z_pca"][s][sub_idx, :effective_r_fit] for s in range(n_layers + 1)], axis=0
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

    h_cons: List[np.ndarray] = []
    u0_models: Dict[str, np.ndarray] = {}
    val_shared: List[float] = []
    for s in range(n_layers + 1):
        proj_s = []
        for mk in donor_keys:
            hu = (data[mk]["Z_pca"][s][:, :effective_r_fit] @ rot_r[mk]).astype(np.float32)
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

    # Closed-form ridge ensemble readout [rank + 1, V] AND shared-tied readout target H_readout_shared.
    h_last = h_cons[n_layers]
    h_last_n = rms_np(h_last, 1e-6)
    phi_lm = np.concatenate([h_last_n, np.ones((h_last_n.shape[0], 1), dtype=np.float32)], axis=1)
    fit_idx_all = np.where(fit_mask)[0]
    reg = ridge_lm_base * max(1.0, rank / 64.0)

    a_lm = phi_lm[fit_idx_all].T.astype(np.float64) @ phi_lm[fit_idx_all].astype(np.float64)
    a_lm[np.diag_indices(rank + 1)] += reg

    # Pre-project donor heads onto tok_emb_u for shared_tied target computation in O(N * K * R).
    e_in_t = torch.from_numpy(tok_emb_u).to(device, dtype=torch.float32)
    e_gram = (e_in_t.T @ e_in_t).double()
    e_gram.diagonal().add_(0.05 * e_gram.diagonal().mean().clamp_min(1e-6))
    e_pinv_rhs = torch.linalg.inv(e_gram).float()  # [R, R]

    n_tok = len(all_ids)
    h_readout_shared = np.zeros((n_tok, rank), dtype=np.float32)
    with torch.no_grad():
        b_lm_t = torch.zeros((rank + 1, v_size), device=device, dtype=torch.float32)
        heads_gpu = {
            mk: torch.from_numpy(data[mk]["head_last_svd"]).to(device, dtype=torch.float32)
            for mk in donor_keys
        }
        phi_gpu = torch.from_numpy(phi_lm).to(device, dtype=torch.float32)
        for st in range(0, len(fit_idx_all), 512):
            idx = fit_idx_all[st : st + 512]
            l_avg = torch.zeros((len(idx), v_size), device=device, dtype=torch.float32)
            for mk in donor_keys:
                hu = torch.from_numpy(data[mk]["H_last_svd_u"][idx]).to(device, dtype=torch.float32)
                lm = hu @ heads_gpu[mk].T
                lm = lm - lm.mean(dim=1, keepdim=True)
                l_avg.add_(lm, alpha=1.0 / n_mod)
            b_lm_t.add_(phi_gpu[idx].T @ l_avg)
        b_lm = b_lm_t.double().cpu().numpy()
        del b_lm_t, phi_gpu

        w_lm = np.linalg.solve(a_lm, b_lm).astype(np.float32)
        lm_head_u = w_lm[:rank].T.copy()  # [V, rank]
        lm_bias_u = w_lm[rank].copy()  # [V]

        # Compute optimal shared-tied pre-image H_readout_shared[i] such that H_readout_shared @ E_in^T + lm_bias_u ≈ L_avg.
        bias_gpu = torch.from_numpy(lm_bias_u).to(device, dtype=torch.float32)
        bias_proj = bias_gpu @ e_in_t  # [R]
        head_to_e = {mk: heads_gpu[mk].T @ e_in_t for mk in donor_keys}  # [K, R]
        head_mean = {mk: heads_gpu[mk].mean(dim=0) for mk in donor_keys}  # [K]
        e_sum = e_in_t.sum(dim=0)  # [R]
        for st in range(0, n_tok, 1024):
            en = min(n_tok, st + 1024)
            le = torch.zeros((en - st, rank), device=device, dtype=torch.float32)
            for mk in donor_keys:
                hu = torch.from_numpy(data[mk]["H_last_svd_u"][st:en]).to(device, dtype=torch.float32)
                # (hu @ head^T - mean_v(hu @ head^T)) @ E_in = hu @ (head^T @ E_in) - (hu @ head_mean)[:, None] * e_sum
                term = hu @ head_to_e[mk] - (hu @ head_mean[mk])[:, None] * e_sum[None, :]
                le.add_(term, alpha=1.0 / n_mod)
            le.sub_(bias_proj[None, :])
            h_readout_shared[st:en] = (le @ e_pinv_rhs).cpu().numpy()
        del heads_gpu, head_to_e, head_mean, bias_gpu, e_in_t, e_pinv_rhs
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Held-out ceiling NLL/PPL & fit-only 1D gain calibration (dual_tied & shared_tied).
    lens = [len(x) for x in t_ids_list]
    offs = np.concatenate([[0], np.cumsum(lens)])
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
    rg = calibrate_readout_gain(np.concatenate(fit_h_l, axis=0), fit_y_cat, lm_head_u, lm_bias_u, device)

    # Fit-only gain calibration for shared_tied ceiling too.
    fit_hs_cat = np.concatenate(fit_hs_l, axis=0)
    with torch.no_grad():
        idx_sub = np.linspace(0, len(fit_y_cat) - 1, min(2048, len(fit_y_cat)), dtype=np.int64)
        hs_t = torch.from_numpy(fit_hs_cat[idx_sub]).to(device, dtype=torch.float32)
        e_t = torch.from_numpy(tok_emb_u).to(device, dtype=torch.float32)
        b_t = torch.from_numpy(lm_bias_u).to(device, dtype=torch.float32)
        y_t = torch.from_numpy(fit_y_cat[idx_sub]).to(device, dtype=torch.long)
        lg_sh_base = hs_t @ e_t.T + b_t[None, :]
        rg_shared = golden_section_min(
            lambda g: float(F.cross_entropy(lg_sh_base * g, y_t).item()),
            lo=0.25,
            hi=3.0,
            iters=32,
        )

    ceil_nll = float(np.mean(val_nlls))
    ceil_shared_nll = float(np.mean(val_shared_nlls))
    sh_mean = float(np.mean(val_shared)) if val_shared else 100.0
    return {
        "H_cons": h_cons,
        "H_readout_shared": h_readout_shared,
        "tok_emb_u": tok_emb_u,
        "lm_head_u": lm_head_u,
        "lm_bias_u": lm_bias_u,
        "readout_gain": rg,
        "readout_gain_shared": rg_shared,
        "ceiling_nll": round(ceil_nll, 4),
        "ceiling_ppl": round(math.exp(min(20.0, ceil_nll)), 2),
        "ceiling_shared_nll": round(ceil_shared_nll, 4),
        "ceiling_shared_ppl": round(math.exp(min(20.0, ceil_shared_nll)), 2),
        "shared_var_pct": round(sh_mean, 2),
        "fit_mask": fit_mask,
        "val_mask": val_mask,
        "val_idx": val_idx,
        "r_fit_used": effective_r_fit,
        "rank": rank,
    }


def _length_matched_vocab_perm(hula_tok, seed: int) -> np.ndarray:
    """No-fixed-point permutation within byte-length buckets (pooling lengths >= 8)."""
    v = hula_tok.get_vocab_size()
    added = set(hula_tok.get_added_tokens_decoder().keys())
    rng = np.random.default_rng(seed)
    perm = np.arange(v, dtype=np.int64)
    buckets: dict[int, List[int]] = {}
    for tid in range(v):
        if tid in added:
            continue
        piece = hula_tok.id_to_token(tid) or ""
        buckets.setdefault(min(8, len(piece)), []).append(tid)
    for ids in buckets.values():
        if len(ids) < 2:
            continue
        arr = np.array(ids, dtype=np.int64)
        shuffled = rng.permutation(arr)
        # Deterministic derangement via cyclic shift on shuffled order.
        perm[shuffled] = np.roll(shuffled, 1)
    return perm


def shuffle_consensus_targets(
    cons: dict[str, Any],
    t_ids_list: Sequence[Sequence[int]],
    hula_tok=None,
    seed: int = 1729 + 901,
) -> dict[str, Any]:
    """Build a matched shuffled-target consensus preserving spectra, norms & geometry."""
    rng = np.random.default_rng(seed)
    v = cons["tok_emb_u"].shape[0]
    if hula_tok is not None:
        v_perm = _length_matched_vocab_perm(hula_tok, seed)
    else:
        order = rng.permutation(v)
        v_perm = np.empty(v, dtype=np.int64)
        v_perm[order] = np.roll(order, 1)

    # Permute token trajectories strictly within fit and within val passages.
    n_tok = len(cons["fit_mask"])
    t_perm = np.arange(n_tok, dtype=np.int64)
    for mask in (cons["fit_mask"], cons["val_mask"]):
        idx = np.where(mask)[0]
        if len(idx) >= 2:
            sh = rng.permutation(idx)
            t_perm[sh] = np.roll(sh, 1)

    out = dict(cons)
    out["tok_emb_u"] = cons["tok_emb_u"][v_perm].copy()
    out["lm_head_u"] = cons["lm_head_u"][v_perm].copy()
    out["lm_bias_u"] = cons["lm_bias_u"][v_perm].copy()
    out["H_cons"] = [h[t_perm].copy() for h in cons["H_cons"]]
    out["H_readout_shared"] = cons["H_readout_shared"][t_perm].copy()
    out["v_perm"] = v_perm.copy()
    out["t_perm"] = t_perm.copy()
    out["shuffled"] = True
    return out


def same_token_shuffle_consensus(
    cons: dict[str, Any],
    t_ids_list: Sequence[Sequence[int]],
    *,
    seed: int = 1729 + 303,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Shuffle ONLY intermediate donor targets (depths 1..L-1) across occurrences of the SAME Hula token.

    Preserves depth 0, depth L, `tok_emb_u`, `lm_head_u`, `lm_bias_u`, `H_readout_shared`,
    passage starts (`pos == 0`), unmatched singleton tokens, and all validation positions.
    """
    rng = np.random.default_rng(seed)
    all_ids = np.concatenate([np.array(x, dtype=np.int64) for x in t_ids_list])
    fit_mask = cons["fit_mask"]
    sink_free = np.concatenate([np.arange(len(ids)) >= 1 for ids in t_ids_list])
    fit_sf = fit_mask & sink_free

    by_tid: dict[int, list[int]] = {}
    for idx in np.where(fit_sf)[0].tolist():
        by_tid.setdefault(int(all_ids[idx]), []).append(idx)

    perm = np.arange(len(all_ids), dtype=np.int64)
    moved = 0
    for idxs in by_tid.values():
        if len(idxs) < 2:
            continue
        arr = np.array(idxs, dtype=np.int64)
        sh = rng.permutation(arr)
        perm[sh] = np.roll(sh, 1)
        moved += len(idxs)

    n_depths = len(cons["H_cons"])
    h_new = [cons["H_cons"][0].copy()]
    for s in range(1, n_depths - 1):
        h_new.append(cons["H_cons"][s][perm].copy())
    h_new.append(cons["H_cons"][-1].copy())

    out = dict(cons)
    out["H_cons"] = h_new
    out["same_token_perm"] = perm
    total_fit_sf = int(fit_sf.sum())
    stats = {
        "moved_positions": moved,
        "total_fit_noninitial": total_fit_sf,
        "moved_fraction": round(moved / max(1, total_fit_sf), 4),
        "seed": seed,
    }
    return out, stats


def linear_interp_consensus(
    cons: dict[str, Any],
    t_ids_list: Sequence[Sequence[int]],
) -> dict[str, Any]:
    """Replace ONLY intermediate donor targets (depths 1..L-1) by linear interpolation from depth 0 to L,
    matching each intermediate layer's exact fit RMS.
    """
    fit_mask = cons["fit_mask"]
    sink_free = np.concatenate([np.arange(len(ids)) >= 1 for ids in t_ids_list])
    fit_sf = fit_mask & sink_free

    h_orig = cons["H_cons"]
    n_layers = len(h_orig) - 1
    h0 = h_orig[0].astype(np.float64)
    hL = h_orig[-1].astype(np.float64)
    rms0 = float(np.sqrt(np.mean(np.sum(h0[fit_sf] ** 2, axis=1)))) + 1e-8
    rmsL = float(np.sqrt(np.mean(np.sum(hL[fit_sf] ** 2, axis=1)))) + 1e-8
    u0 = h0 / rms0
    uL = hL / rmsL

    h_new = [h_orig[0].copy()]
    for s in range(1, n_layers):
        alpha = s / float(n_layers)
        hl = (1.0 - alpha) * u0 + alpha * uL
        cur_rms = float(np.sqrt(np.mean(np.sum(hl[fit_sf] ** 2, axis=1)))) + 1e-8
        tgt_rms = float(np.sqrt(np.mean(np.sum(h_orig[s][fit_sf].astype(np.float64) ** 2, axis=1)))) + 1e-8
        h_new.append((hl * (tgt_rms / cur_rms)).astype(np.float32))
    h_new.append(h_orig[-1].copy())

    out = dict(cons)
    out["H_cons"] = h_new
    return out


def copy_shared_free_init_from_ref(
    model: Loop30Transformer,
    ref_model: Loop30Transformer,
    layout: Stage0Layout,
    *,
    cur_ends: Sequence[int] | None = None,
) -> None:
    """Copy exact shared `tok_emb`, `final_norm`, and free-complement init slices from `ref_model`.

    Used by intermediate-trajectory mechanism controls (`G_same_tok_shuf`, `G_lin_interp`) so
    literally ONLY the compiled spine weights (layers 0..7) differ from `G_v2_wide`.
    """
    with torch.no_grad():
        model.tok_emb.weight.copy_(ref_model.tok_emb.weight)
        model.final_norm.weight.copy_(ref_model.final_norm.weight)
        f_lo, f_hi = layout.free_slice.start, layout.free_slice.stop
        h_kv = model.cfg.n_kv_heads
        d_h = model.cfg.head_dim
        group = model.cfg.n_q_heads // h_kv
        chunk = (layout.rank + h_kv - 1) // h_kv
        for idx, (blk, rblk) in enumerate(zip(model.all_blocks(), ref_model.all_blocks(), strict=True)):
            free_v_cols: list[int] = []
            for kv_h in range(h_kv):
                r_lo = kv_h * chunk
                r_hi = min(layout.rank, (kv_h + 1) * chunk)
                n_r = max(0, r_hi - r_lo)
                kv_r0 = kv_h * d_h
                if n_r < d_h:
                    blk.wv.weight[kv_r0 + n_r : kv_r0 + d_h, f_lo:f_hi].copy_(
                        rblk.wv.weight[kv_r0 + n_r : kv_r0 + d_h, f_lo:f_hi]
                    )
                    for q_off in range(group):
                        q_h = kv_h * group + q_off
                        free_v_cols.extend(range(q_h * d_h + n_r, q_h * d_h + d_h))
            if free_v_cols:
                blk.wo.weight[f_lo:f_hi, free_v_cols].copy_(rblk.wo.weight[f_lo:f_hi, free_v_cols])
            if cur_ends is not None and idx < len(cur_ends):
                ce = int(cur_ends[idx])
                if ce < model.cfg.d_ff:
                    blk.w_gate.weight[ce:, : layout.d_bias].copy_(rblk.w_gate.weight[ce:, : layout.d_bias])
                    blk.w_up.weight[ce:, : layout.d_bias].copy_(rblk.w_up.weight[ce:, : layout.d_bias])
                    blk.w_down.weight[f_lo:f_hi, ce:].copy_(rblk.w_down.weight[f_lo:f_hi, ce:])


def _fit_ridge(features: np.ndarray, targets: np.ndarray, ridge: float) -> np.ndarray:
    """Solve (X^T X + ridge * I) W = X^T Y in FP64, returning FP32 W [F, out]."""
    xf = features.astype(np.float64, copy=False)
    yf = targets.astype(np.float64, copy=False)
    gram = xf.T @ xf
    gram[np.diag_indices(gram.shape[0])] += float(ridge)
    w = np.linalg.solve(gram, xf.T @ yf)
    return w.astype(np.float32)


def _select_prototypes(
    u_norm: np.ndarray,
    residual_err: np.ndarray,
    fit_idx: np.ndarray,
    n_proto: int,
    rng: np.random.Generator,
    *,
    mode: Literal["error_weighted", "random"] = "error_weighted",
) -> np.ndarray:
    """Select SwiGLU prototype centers from fit tokens (error-weighted or uniform)."""
    k = min(int(n_proto), len(fit_idx))
    if k <= 0:
        return np.empty((0, u_norm.shape[1]), dtype=np.float32)
    if mode == "error_weighted":
        # Sample half uniformly for broad coverage and half weighted by post-attention residual norm.
        k_unif = k // 2
        k_err = k - k_unif
        sel_unif = rng.choice(fit_idx, size=k_unif, replace=False)
        remaining = np.setdiff1d(fit_idx, sel_unif, assume_unique=True)
        if len(remaining) <= k_err:
            sel_err = remaining
        else:
            err_mag = np.linalg.norm(residual_err[remaining], axis=1).astype(np.float64) + 1e-6
            probs = err_mag / err_mag.sum()
            sel_err = rng.choice(remaining, size=k_err, replace=False, p=probs)
        chosen = np.concatenate([sel_unif, sel_err])
    else:
        chosen = rng.choice(fit_idx, size=k, replace=False)
    return u_norm[chosen].astype(np.float32)


def compile_loop30_stage0(
    cfg: Loop30ModelConfig,
    cons: dict[str, Any],
    t_ids_list: Sequence[Sequence[int]],
    rank: int = 96,
    device: torch.device = torch.device("cpu"),
    *,
    readout_mode: ReadoutMode = "dual_tied",
    attn_mode: AttnCompileMode = "v2_local",
    b0: float | None = None,
    univ_scale_end: float = 8.0,
    dial_emb_std: float = 0.02,
    out_emb_std: float | None = 0.10,
    bias_emb_std: float | None = 0.25,
    equalize_final_norm: bool = False,
    free_final_norm_scale: float = 0.05,
    free_out_std: float = 0.0,
    wide_tok_emb_u: np.ndarray | None = None,
    override_final_norm: np.ndarray | None = None,
    n_proto: int = 384,
    attn_strength: float = 2.0,
    ridge_attn: float = 40.0,
    ridge_mlp: float = 25.0,
    prototype_mode: Literal["error_weighted", "random"] = "error_weighted",
    seed: int = 1729,
) -> Tuple[Loop30Transformer, Stage0Layout, List[dict[str, Any]]]:
    """Compile multi-donor consensus trajectories into a strictly tied Loop30 Stage-1 model."""
    if cfg.mode != "one_pass":
        raise ValueError("Stage-0 compiler targets Loop30 Stage 1 (mode='one_pass')")

    layout = make_layout(cfg.d_model, rank, readout_mode, b0=b0)
    d_m, d_h = cfg.d_model, cfg.head_dim
    h_q, h_kv = cfg.n_q_heads, cfg.n_kv_heads
    n_layers = cfg.n_distinct_blocks
    group = h_q // h_kv
    chunk = (rank + h_kv - 1) // h_kv
    if chunk > d_h:
        raise ValueError(f"rank={rank} exceeds kv_dim={h_kv * d_h}")

    torch.manual_seed(seed)
    model = Loop30Transformer(cfg).to(device).float()
    if model.count_parameters() != LOOP30_STAGE1_EXACT_PARAMS and (
        cfg.vocab_size == 8192 and cfg.d_model == 512 and cfg.d_ff == 1536 and n_layers == 8
    ):
        raise ValueError("Unexpected Loop30 Stage-1 parameter count")

    rng = np.random.default_rng(seed + 42)
    b0_val = layout.b0
    d_bias, d_star = layout.d_bias, layout.d_star
    free_lo, free_hi = layout.free_slice.start, layout.free_slice.stop
    n_free = free_hi - free_lo

    # Optionally rescale consensus trajectory target norms (`linspace(1.0, univ_scale_end)`).
    h_cons_orig = cons["H_cons"]
    if abs(float(univ_scale_end) - 8.0) > 1e-6:
        orig_scales = np.linspace(1.0, 8.0, n_layers + 1)
        new_scales = np.linspace(1.0, float(univ_scale_end), n_layers + 1)
        h_cons = [h_cons_orig[s] * float(new_scales[s] / orig_scales[s]) for s in range(n_layers + 1)]
    else:
        h_cons = h_cons_orig

    # Keep unigram bias rail proportional to b0 so it does not crowd RMSNorm when b0 is small.
    c_bias_target = min(4.0, 0.25 * b0_val) if (b0 is not None or equalize_final_norm) else 4.0

    lm_head_u = cons["lm_head_u"]
    lm_bias_u = cons["lm_bias_u"]
    lm_head_rms = float(np.sqrt(np.mean(lm_head_u * lm_head_u))) + 1e-8
    lm_bias_rms = float(np.sqrt(np.mean(lm_bias_u * lm_bias_u))) + 1e-8
    rg_init = float(cons["readout_gain"]) if readout_mode == "dual_tied" else float(cons["readout_gain_shared"])

    # For `shared_tied` with `equalize_final_norm=True`, rescale `H_readout_shared` to match
    # `univ_scale_end` so Layer 7 never has to make an 8x norm jump, absorbing `shared_readout_scale`
    # cleanly into `final_norm[:rank]` (~1.0-1.5, equalized with `final_norm[free]` and `final_norm[d_bias]`).
    h_readout_shared_use = cons["H_readout_shared"]
    shared_readout_scale = 1.0
    if equalize_final_norm and readout_mode == "shared_tied":
        h_sh_rms = (
            float(np.sqrt(np.mean(np.sum(cons["H_readout_shared"][cons["fit_mask"]] ** 2, axis=1))))
            + 1e-6
        )
        shared_readout_scale = h_sh_rms / max(1e-6, float(univ_scale_end))
        h_readout_shared_use = (cons["H_readout_shared"] / shared_readout_scale).astype(np.float32)

    # Pre-estimate Layer-7 RMS so `equalize_final_norm=True` picks `out_emb_std` & `bias_emb_std`
    # yielding `final_norm[readout] ≈ 1.0` naturally BEFORE compiling Layers 0..7.
    if equalize_final_norm and readout_mode == "dual_tied":
        est_fin_sq = (
            2.0 * (float(univ_scale_end) ** 2)
            + b0_val ** 2
            + c_bias_target ** 2
            + n_free * (float(dial_emb_std) ** 2)
        )
        est_rms_d = math.sqrt(est_fin_sq / float(d_m) + cfg.rmsnorm_eps)
        est_rms_r = float(univ_scale_end) / math.sqrt(float(rank))
        out_std_use = (
            float(np.clip(rg_init * lm_head_rms * (est_rms_d / max(1e-6, est_rms_r)), 0.04, 0.25))
            if out_emb_std is None
            else float(out_emb_std)
        )
        bias_std_use = (
            float(np.clip(rg_init * lm_bias_rms * (est_rms_d / max(1e-6, c_bias_target)), 0.05, 0.40))
            if bias_emb_std is None
            else float(bias_emb_std)
        )
    elif equalize_final_norm and readout_mode == "shared_tied":
        est_fin_sq = (
            float(univ_scale_end) ** 2
            + b0_val ** 2
            + c_bias_target ** 2
            + n_free * (float(dial_emb_std) ** 2)
        )
        est_rms_d = math.sqrt(est_fin_sq / float(d_m) + cfg.rmsnorm_eps)
        out_std_use = 0.10 if out_emb_std is None else float(out_emb_std)
        # Match bias column scale so final_norm[d_bias] equals final_norm[:rank] = rg_init * shared_readout_scale * est_rms_d.
        bias_std_use = (
            float(np.clip(lm_bias_rms / max(1e-6, c_bias_target * shared_readout_scale), 0.05, 0.40))
            if bias_emb_std is None
            else float(bias_emb_std)
        )
    else:
        out_std_use = 0.10 if out_emb_std is None else float(out_emb_std)
        bias_std_use = 0.25 if bias_emb_std is None else float(bias_emb_std)

    # 1. Build strictly tied token embedding matrix [V, d_model].
    tok_emb = np.zeros((cfg.vocab_size, d_m), dtype=np.float32)
    tok_emb[:, :rank] = cons["tok_emb_u"]

    bias_scale = lm_bias_rms / bias_std_use
    tok_emb[:, d_bias] = lm_bias_u / bias_scale

    out_emb_scale = 1.0
    if readout_mode == "dual_tied":
        out_emb_scale = lm_head_rms / out_std_use
        tok_emb[:, rank : 2 * rank] = lm_head_u / out_emb_scale

    tok_emb[:, free_lo:free_hi] = rng.normal(
        0.0, dial_emb_std, size=(cfg.vocab_size, n_free)
    ).astype(np.float32)
    if wide_tok_emb_u is not None and wide_tok_emb_u.shape[1] > rank and n_free > 0:
        extra = wide_tok_emb_u[:, rank:].astype(np.float32, copy=True)
        n_use = min(n_free, extra.shape[1])
        extra = extra[:, :n_use]
        extra -= extra.mean(axis=0, keepdims=True)
        # Row-normalize so every token has uniform L2 norm across free consensus dims (zero self-norm logit bias).
        row_rms = np.sqrt(np.mean(extra * extra, axis=1, keepdims=True) + 1e-12)
        extra *= float(dial_emb_std) / row_rms
        tok_emb[:, free_lo : free_lo + n_use] = extra

    tok_emb[:, d_star] = b0_val

    # Clean stream carries exact full initial embedding in v2 (`equalize_final_norm` / `free_out_std` / `wide_tok_emb_u`)
    # so every layer's RMSNorm matches inference exactly; preserves exact v1 zero-free stream otherwise.
    propagate_full_stream = bool(equalize_final_norm or free_out_std > 0.0 or wide_tok_emb_u is not None or b0 is not None)
    x_clean: List[np.ndarray] = []
    for ids in t_ids_list:
        arr_ids = np.array(ids, dtype=np.int64)
        if propagate_full_stream:
            xs = tok_emb[arr_ids].copy()
        else:
            xs = np.zeros((len(ids), d_m), dtype=np.float32)
            xs[:, :rank] = tok_emb[arr_ids, :rank]
            if readout_mode == "dual_tied":
                xs[:, rank : 2 * rank] = tok_emb[arr_ids, rank : 2 * rank]
            xs[:, d_bias] = tok_emb[arr_ids, d_bias]
            xs[:, d_star] = b0_val
        x_clean.append(xs)

    fit_mask = cons["fit_mask"]
    val_mask = cons["val_mask"]
    fit_idx = np.where(fit_mask)[0]

    # Precompute RoPE frequencies matching shared/blocks.py (`1 / base^(2p / head_dim)`).
    half_r = d_h // 2
    inv_freq = np.array(
        [1.0 / (cfg.rope_base ** (2.0 * p / float(d_h))) for p in range(half_r)],
        dtype=np.float64,
    )
    # Split each 64-dim head key into:
    #   [0:32)  (16 high/mid-freq rotary pairs): relative-position beacon from ballast rail
    #   [32:64) (16 low-freq rotary pairs): content key carrying spine slice [r_lo:r_hi)
    n_pos_pairs = half_r // 2  # 16
    pos_dim = 2 * n_pos_pairs  # 32
    content_dim = d_h - pos_dim  # 32

    # Precompute strictly fit-only sequence offsets for induction-head (t -> t-1) regression.
    fit_pass_offsets = np.concatenate([[0], np.cumsum([len(x) for x in t_ids_list])])

    blocks = model.all_blocks()
    layer_metrics: List[dict[str, Any]] = []

    for n, blk in enumerate(blocks):
        is_last = n == (n_layers - 1)
        x_in_cat = np.concatenate(x_clean, axis=0)
        xu = x_in_cat[:, :rank]

        # Strictly fit-only input RMS & ballast rail post-RMSNorm value.
        rms_in_fit = np.sqrt(np.mean(x_in_cat[fit_mask] ** 2, axis=1) + cfg.rmsnorm_eps)
        rms_in_mean = float(np.mean(rms_in_fit))
        z_rail_in = float(np.mean(b0_val / rms_in_fit))

        # For `multi_horizon_induction` on odd layers, build strictly fit-only (u_t -> u_{t-1}) pairs
        # so asymmetric induction heads match current Q(u_t) against preceding K(M_prev u_s) ≈ u_{s-1}.
        u_cur_ind_fit = None
        u_prev_ind_fit = None
        if attn_mode == "multi_horizon_induction" and (n % 2 == 1):
            cur_list, prev_list = [], []
            for p_idx, ids in enumerate(t_ids_list):
                if p_idx in cons["val_idx"] or len(ids) < 2:
                    continue
                st_p, en_p = int(fit_pass_offsets[p_idx]), int(fit_pass_offsets[p_idx + 1])
                u_p = xu[st_p:en_p] / rms_in_mean
                cur_list.append(u_p[1:])
                prev_list.append(u_p[:-1])
            if cur_list:
                u_cur_ind_fit = np.concatenate(cur_list, axis=0)
                u_prev_ind_fit = np.concatenate(prev_list, axis=0)

        wq = np.zeros((h_q * d_h, d_m), dtype=np.float32)
        wk = np.zeros((h_kv * d_h, d_m), dtype=np.float32)
        wv = np.zeros((h_kv * d_h, d_m), dtype=np.float32)

        # Peak attention logit across `n_pos_pairs` pairs = (n_pos_pairs * c_rot * s_rot) / sqrt(d_h).
        c_rot = math.sqrt(attn_strength * math.sqrt(float(d_h)) / float(n_pos_pairs))

        def set_rope_q(head_idx: int, delta: float, flo: int = 0, fhi: int = n_pos_pairs, mult: float = 1.0):
            r0 = head_idx * d_h
            for p in range(flo, fhi):
                ang = -delta * inv_freq[p]
                wq[r0 + 2 * p, d_star] = (mult * c_rot * math.cos(ang)) / max(1e-6, z_rail_in)
                wq[r0 + 2 * p + 1, d_star] = (mult * c_rot * math.sin(ang)) / max(1e-6, z_rail_in)

        # Multi-horizon even-layer lookback schedule (zero RoPE phase aliasing: delta * inv_freq[flo] < pi).
        mh_even_schedule = {
            0: (2.0, 0),
            2: (4.0, 2),
            4: (8.0, 4),
            6: (16.0, 6),
        }

        free_v_cols: List[int] = []
        for kv_h in range(h_kv):
            r_lo = kv_h * chunk
            r_hi = min(rank, (kv_h + 1) * chunk)
            n_r = max(0, r_hi - r_lo)
            kv_r0 = kv_h * d_h

            # Key positional beacon in channels [0 : pos_dim)
            for p in range(n_pos_pairs):
                wk[kv_r0 + 2 * p, d_star] = c_rot / max(1e-6, z_rail_in)

            if n_r > 0:
                # Fit-only RMS of spine chunk after RMSNorm.
                u_rms_h = float(np.sqrt(np.mean((xu[fit_mask, r_lo:r_hi] / rms_in_mean) ** 2))) + 1e-6
                v_scale_h = 1.0 / (math.sqrt(float(n_r)) * u_rms_h)
                wv[kv_r0 : kv_r0 + n_r, r_lo:r_hi] = np.eye(n_r, dtype=np.float32) * v_scale_h

                # Content key in low-frequency channels [pos_dim : pos_dim + n_c)
                n_c = min(n_r, content_dim)
                k_scale_h = math.sqrt(1.5 * math.sqrt(float(d_h)) / float(n_c)) / u_rms_h
                use_induction_key = (
                    attn_mode == "multi_horizon_induction"
                    and (n % 2 == 1)
                    and (kv_h < max(1, h_kv // 2))
                    and u_cur_ind_fit is not None
                    and u_prev_ind_fit is not None
                )
                if use_induction_key:
                    # Closed-form asymmetric induction key: K(s) ≈ u_{s-1,[r_lo:r_lo+n_c]} predicted from u_s!
                    m_prev = _fit_ridge(
                        u_cur_ind_fit, u_prev_ind_fit[:, r_lo : r_lo + n_c], ridge=15.0
                    )  # [rank, n_c]
                    pred_rms = float(np.sqrt(np.mean((u_cur_ind_fit @ m_prev) ** 2))) + 1e-6
                    m_prev_scaled = m_prev * (u_rms_h / pred_rms)
                    wk[kv_r0 + pos_dim : kv_r0 + pos_dim + n_c, :rank] = (m_prev_scaled.T * k_scale_h).astype(
                        np.float32
                    )
                else:
                    wk[kv_r0 + pos_dim : kv_r0 + pos_dim + n_c, r_lo : r_lo + n_c] = (
                        np.eye(n_c, dtype=np.float32) * k_scale_h
                    )

            # Free complement random initialization in unused value channels.
            if n_r < d_h and free_hi > free_lo:
                wv[kv_r0 + n_r : kv_r0 + d_h, free_lo:free_hi] = rng.normal(
                    0.0, cfg.init_std, size=(d_h - n_r, free_hi - free_lo)
                ).astype(np.float32)
                for q_off in range(group):
                    q_h = kv_h * group + q_off
                    free_v_cols.extend(range(q_h * d_h + n_r, q_h * d_h + d_h))

            # Query head 0: sharp delta=1.0 (previous token across all 4 KV heads => full spine h_{t-1}).
            h0 = kv_h * group
            set_rope_q(h0, delta=1.0, mult=1.2)

            # Query head 1: multi-horizon ladder (even) + induction/content (odd) in v3, or v2 local default.
            if group >= 2:
                if n % 2 == 0:
                    if attn_mode == "multi_horizon_induction":
                        delta_h, flo_h = mh_even_schedule.get(n, (2.0, 0))
                        n_act = max(1, n_pos_pairs - flo_h)
                        mult_h = 1.1 * math.sqrt(float(n_pos_pairs) / float(n_act))
                        set_rope_q(h0 + 1, delta=delta_h, flo=flo_h, fhi=n_pos_pairs, mult=mult_h)
                    else:
                        set_rope_q(h0 + 1, delta=2.0, mult=1.1)
                else:
                    rec_mult = 0.45 if attn_mode == "multi_horizon_induction" else 0.6
                    set_rope_q(h0 + 1, delta=0.5, flo=max(1, n_pos_pairs // 4), fhi=n_pos_pairs, mult=rec_mult)
                    if n_r > 0:
                        n_c = min(n_r, content_dim)
                        q_scale_h = math.sqrt(1.5 * math.sqrt(float(d_h)) / float(n_c)) / u_rms_h
                        wq[(h0 + 1) * d_h + pos_dim : (h0 + 1) * d_h + pos_dim + n_c, r_lo : r_lo + n_c] = (
                            np.eye(n_c, dtype=np.float32) * q_scale_h
                        )

        with torch.no_grad():
            blk.attn_norm.weight.fill_(1.0)
            blk.mlp_norm.weight.fill_(1.0)
            blk.wq.weight.copy_(torch.from_numpy(wq))
            blk.wk.weight.copy_(torch.from_numpy(wk))
            blk.wv.weight.copy_(torch.from_numpy(wv))

        # Run exact Loop30 attention context on each anchor passage.
        ctx_list: List[np.ndarray] = []
        with torch.no_grad():
            for x_s in x_clean:
                t_len = x_s.shape[0]
                cos_t, sin_t = build_rope_cache(t_len, d_h, cfg.rope_base, device)
                x_t = torch.from_numpy(x_s[None]).to(device)
                z_t = blk.attn_norm(x_t, backend="torch")
                q, k, v = blk.project_qkv(z_t, cos_t, sin_t, "torch")
                attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
                ctx = attn_out.transpose(1, 2).contiguous().view(t_len, h_q * d_h).cpu().numpy()
                ctx_list.append(ctx)

        c_cat = np.concatenate(ctx_list, axis=0)
        if is_last and readout_mode == "shared_tied":
            y_attn_tgt = h_readout_shared_use - xu
        else:
            y_attn_tgt = h_cons[n + 1] - xu

        wo = np.zeros((d_m, h_q * d_h), dtype=np.float32)
        if propagate_full_stream and free_v_cols:
            # Regress spine rows strictly onto spine value channels so random free channels don't leak into ridge fit.
            free_set = set(free_v_cols)
            spine_v_cols = [c for c in range(h_q * d_h) if c not in free_set]
            wo_u = _fit_ridge(c_cat[fit_mask][:, spine_v_cols], y_attn_tgt[fit_mask], ridge=ridge_attn)
            wo[:rank, spine_v_cols] = wo_u.T
            if free_out_std > 0.0:
                wo[free_lo:free_hi, free_v_cols] = rng.normal(
                    0.0, free_out_std, size=(n_free, len(free_v_cols))
                ).astype(np.float32)
        else:
            wo_u = _fit_ridge(c_cat[fit_mask], y_attn_tgt[fit_mask], ridge=ridge_attn)
            wo[:rank, :] = wo_u.T
        with torch.no_grad():
            blk.wo.weight.copy_(torch.from_numpy(wo))

        # Post-attention residual stream.
        x_pa = [x_s + (c_s @ wo.T) for x_s, c_s in zip(x_clean, ctx_list, strict=True)]
        xpa_cat = np.concatenate(x_pa, axis=0)
        u_pa = xpa_cat[:, :rank]

        if is_last and readout_mode == "shared_tied":
            y_mlp = h_readout_shared_use - u_pa
        else:
            y_mlp = h_cons[n + 1] - u_pa

        # SwiGLU MLP compilation (strictly fit-only moments).
        gate = np.zeros((cfg.d_ff, d_m), dtype=np.float32)
        up = np.zeros((cfg.d_ff, d_m), dtype=np.float32)
        down = np.zeros((d_m, cfg.d_ff), dtype=np.float32)

        rms_pa_fit = np.sqrt(np.mean(xpa_cat[fit_mask] ** 2, axis=1) + cfg.rmsnorm_eps)
        rms_pa_mean = float(np.mean(rms_pa_fit))
        z_rail_pa = float(np.mean(b0_val / rms_pa_fit))

        # Linear pass-through block: [0]=constant, [1 : 1+rank]=spine [0:rank)
        # Use s_lin=3.0 (c_lin = silu(3.0) ≈ 2.858) rather than 10.0 to keep w_up
        # ballast-column gradients ~3.5x better conditioned at Step 1.
        s_lin = 3.0
        c_lin = s_lin / (1.0 + math.exp(-s_lin))
        gate[0, d_star] = s_lin / max(1e-6, z_rail_pa)
        up[0, d_star] = 1.0 / (max(1e-6, z_rail_pa) * c_lin)
        for j in range(rank):
            gate[1 + j, d_star] = s_lin / max(1e-6, z_rail_pa)
            up[1 + j, j] = 1.0 / c_lin

        # Prototype SwiGLU neurons on [0:rank)
        u_norm_f = u_pa / (np.linalg.norm(u_pa, axis=1, keepdims=True) + 1e-6)
        u_mean_n = float(np.mean(np.linalg.norm(u_pa[fit_mask], axis=1))) + 1e-6
        reserve_cancel = (rank + 1) if (is_last and readout_mode == "dual_tied") else (1 if is_last else 0)
        max_proto = max(0, cfg.d_ff - (1 + rank + reserve_cancel + 64))
        n_p = min(n_proto, max_proto, len(fit_idx))
        c_p = _select_prototypes(u_norm_f, y_mlp, fit_idx, n_p, rng, mode=prototype_mode)
        n_p_act = len(c_p)
        beta_g = 3.0
        for p in range(n_p_act):
            row = 1 + rank + p
            gate[row, :rank] = beta_g * c_p[p] * (rms_pa_mean / u_mean_n)
            gate[row, d_star] = -0.35 * beta_g / max(1e-6, z_rail_pa)
            up[row, :rank] = c_p[p] * (rms_pa_mean / u_mean_n)
            up[row, d_star] = 0.20 / max(1e-6, z_rail_pa)

        p_spine_end = 1 + rank + n_p_act

        # Solve active spine+prototype neurons via fit-only ridge regression.
        h_pa_n = rms_np(xpa_cat, cfg.rmsnorm_eps)
        g_act = h_pa_n @ gate[:p_spine_end].T
        u_act = h_pa_n @ up[:p_spine_end].T
        phi_m = (g_act / (1.0 + np.exp(-np.clip(g_act, -20.0, 20.0)))) * u_act

        w_dn_spine = _fit_ridge(phi_m[fit_mask], y_mlp[fit_mask], ridge=ridge_mlp)
        down[:rank, :p_spine_end] = w_dn_spine.T

        cur_end = p_spine_end
        if is_last:
            # Final layer writes constant `c_bias_target` into D_BIAS while cancelling x_0[:, D_BIAS].
            cancel_bias_row = cur_end
            gate[cancel_bias_row, d_star] = s_lin / max(1e-6, z_rail_pa)
            up[cancel_bias_row, d_bias] = 1.0 / c_lin
            down[d_bias, cancel_bias_row] = -rms_pa_mean
            down[d_bias, 0] = c_bias_target
            cur_end += 1

            if readout_mode == "dual_tied":
                # Also write exact target h_cons[n_layers] into [rank : 2*rank) while cancelling x_0[:, rank:2*rank).
                y_dual_total = h_cons[n + 1]
                w_dn_dual = _fit_ridge(phi_m[fit_mask], y_dual_total[fit_mask], ridge=ridge_mlp)
                down[rank : 2 * rank, :p_spine_end] = w_dn_dual.T
                for j in range(rank):
                    row = cur_end + j
                    gate[row, d_star] = s_lin / max(1e-6, z_rail_pa)
                    up[row, rank + j] = 1.0 / c_lin
                    down[rank + j, row] = -rms_pa_mean
                cur_end += rank

        # Fresh random Gaussian weights on remaining (>60%) unused MLP neurons (only on free/spine inputs, zero on ballast).
        if cur_end < cfg.d_ff:
            gate[cur_end:, :d_bias] = rng.normal(0.0, cfg.init_std, size=(cfg.d_ff - cur_end, d_bias)).astype(
                np.float32
            )
            up[cur_end:, :d_bias] = rng.normal(0.0, cfg.init_std, size=(cfg.d_ff - cur_end, d_bias)).astype(
                np.float32
            )
            if free_out_std > 0.0 and n_free > 0:
                down[free_lo:free_hi, cur_end:] = rng.normal(
                    0.0, free_out_std, size=(n_free, cfg.d_ff - cur_end)
                ).astype(np.float32)

        with torch.no_grad():
            blk.w_gate.weight.copy_(torch.from_numpy(gate))
            blk.w_up.weight.copy_(torch.from_numpy(up))
            blk.w_down.weight.copy_(torch.from_numpy(down))

        # Propagate clean stream through the compiled block.
        x_next: List[np.ndarray] = []
        with torch.no_grad():
            for x_s in x_clean:
                t_len = x_s.shape[0]
                cos_t, sin_t = build_rope_cache(t_len, d_h, cfg.rope_base, device)
                x_t = torch.from_numpy(x_s[None]).to(device)
                out_t, _ = model._causal_block_forward(blk, x_t, cos_t, sin_t, global_layer_idx=n)
                x_next.append(out_t[0].cpu().numpy())
        x_clean = x_next

        xo_cat = np.concatenate(x_clean, axis=0)
        if is_last and readout_mode == "dual_tied":
            xo_eval = xo_cat[:, rank : 2 * rank]
            tgt = h_cons[n + 1]
        elif is_last and readout_mode == "shared_tied":
            xo_eval = xo_cat[:, :rank]
            tgt = h_readout_shared_use
        else:
            xo_eval = xo_cat[:, :rank]
            tgt = h_cons[n + 1]

        vc = float(
            np.sum(xo_eval[val_mask] * tgt[val_mask])
            / (np.linalg.norm(xo_eval[val_mask]) * np.linalg.norm(tgt[val_mask]) + 1e-9)
        )
        fc = float(
            np.sum(xo_eval[fit_mask] * tgt[fit_mask])
            / (np.linalg.norm(xo_eval[fit_mask]) * np.linalg.norm(tgt[fit_mask]) + 1e-9)
        )
        layer_metrics.append({"layer": n, "fit_cos": round(fc, 4), "val_cos": round(vc, 4), "cur_end": int(cur_end)})

    # 2. Exact fit-only final_norm calibration for strictly tied readout.
    x_fin_fit = np.concatenate(x_clean, axis=0)[fit_mask]
    if propagate_full_stream:
        rms_d_mean = float(np.mean(np.sqrt(np.mean(x_fin_fit ** 2, axis=1) + cfg.rmsnorm_eps)))
    else:
        dial_var_est = n_free * (dial_emb_std ** 2)
        rms_d_mean = float(
            np.mean(np.sqrt((np.sum(x_fin_fit ** 2, axis=1) + dial_var_est) / float(d_m) + cfg.rmsnorm_eps))
        )

    norm_final = np.zeros((d_m,), dtype=np.float32)
    norm_final[d_star] = 0.0  # Zeroes constant ballast rail at readout => zero Z-loss / softmax shift!

    if readout_mode == "dual_tied":
        rg = float(cons["readout_gain"])
        rms_r_mean = float(np.mean(np.sqrt(np.mean(x_fin_fit[:, rank : 2 * rank] ** 2, axis=1) + 1e-6)))
        norm_final[:rank] = 0.0  # Eliminates Step-0 input-copy bias from input spine.
        norm_final[rank : 2 * rank] = rg * out_emb_scale * (rms_d_mean / rms_r_mean)
        norm_final[d_bias] = rg * bias_scale * (rms_d_mean / c_bias_target)
    else:
        rg = float(cons["readout_gain_shared"])
        norm_final[:rank] = rg * shared_readout_scale * rms_d_mean
        norm_final[d_bias] = rg * bias_scale * (rms_d_mean / c_bias_target)

    norm_final[free_lo:free_hi] = (
        float(norm_final[layout.readout_slice].mean()) if equalize_final_norm else float(free_final_norm_scale)
    )

    with torch.no_grad():
        model.tok_emb.weight.copy_(torch.from_numpy(tok_emb))
        if override_final_norm is not None:
            model.final_norm.weight.copy_(torch.from_numpy(override_final_norm.astype(np.float32)))
        else:
            model.final_norm.weight.copy_(torch.from_numpy(norm_final))

            # Fit-only fine 1D calibration of final_norm readout + bias gain against actual compiled hidden states!
            # Uses strictly fit passages so the exact compiled hidden norm (not ceiling) is optimal.
            fit_passages = [t_ids_list[i] for i in range(len(t_ids_list)) if i not in cons["val_idx"]]
            h_fit_list, y_fit_list = [], []
            tot = 0
            for ids in fit_passages:
                if len(ids) < 2:
                    continue
                t_in = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
                h_out, _ = model.forward_hidden(t_in, intra_doc_mask=False, use_flex_mask=False)
                h_fit_list.append(h_out[0])
                y_fit_list.append(torch.tensor(ids[1:], dtype=torch.long, device=device))
                tot += len(ids) - 1
                if tot >= 2048:
                    break
            if h_fit_list:
                h_cat_f = torch.cat(h_fit_list, dim=0)
                y_cat_f = torch.cat(y_fit_list, dim=0)
                if equalize_final_norm:
                    mask_rb = torch.zeros(d_m, device=device)
                    mask_rb[layout.readout_slice] = 1.0
                    mask_rb[d_bias] = 1.0
                    lg_rb = F.linear(h_cat_f * mask_rb[None, :], model.tok_emb.weight)
                    lg_free = F.linear(h_cat_f * (1.0 - mask_rb)[None, :], model.tok_emb.weight)
                    alpha = golden_section_min(
                        lambda g: float(F.cross_entropy(lg_rb * g + lg_free, y_cat_f).item()),
                        lo=0.25,
                        hi=2.5,
                        iters=28,
                    )
                    model.final_norm.weight[layout.readout_slice].mul_(alpha)
                    model.final_norm.weight[d_bias].mul_(alpha)
                    fn_r = float(model.final_norm.weight[layout.readout_slice].mean().item())
                    model.final_norm.weight[layout.free_slice].fill_(fn_r)
                else:
                    lg_base = F.linear(h_cat_f, model.tok_emb.weight)
                    alpha = golden_section_min(
                        lambda g: float(F.cross_entropy(lg_base * g, y_cat_f).item()),
                        lo=0.25,
                        hi=2.5,
                        iters=28,
                    )
                    model.final_norm.weight[layout.readout_slice].mul_(alpha)
                    model.final_norm.weight[d_bias].mul_(alpha)

    return model, layout, layer_metrics


@torch.no_grad()
def compile_loop30_emb512_dual(
    cfg: Loop30ModelConfig,
    donor_keys: Sequence[str],
    data: Dict[str, dict],
    *,
    gpa_iters: int = 12,
    seed: int = 1729,
) -> Loop30Transformer:
    """Strongest rail-free 512d Embedding-Only baseline (`E512_dual_emb`) using cached 384d donor bundles.

    Fills all 512 tied embedding columns with zero body compilation and zero rails:
      - `[0 : k_in)` (384 dims): pure-embedding 3-donor GPA over `emb_pca` (vocab-direct alignment).
      - `[k_in : d_model)` (128 dims): top residual orthogonal directions of 3-donor GPA over
        `head_last_svd` (output-head geometry orthogonalized against `[0 : k_in)`).
    Each block is RMS-matched to Loop30's scratch `tok_emb` std (`cfg.init_std`).
    """
    donor_keys = list(donor_keys)
    torch.manual_seed(seed)
    model = Loop30Transformer(cfg).float()
    d_m = int(cfg.d_model)
    v_size = int(cfg.vocab_size)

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
        # Rotate to consensus principal axes (descending variance)
        cov = (cons_m.T @ cons_m) / float(v_size)
        _, evecs = np.linalg.eigh(cov)
        evecs = evecs[:, ::-1]
        return (cons_m @ evecs).astype(np.float64)

    e_in = _pure_table_gpa("emb_pca")  # [V, 384]
    k_in = min(d_m, e_in.shape[1])
    e_in_use = e_in[:, :k_in]

    full = np.zeros((v_size, d_m), dtype=np.float64)
    in_rms = float(np.sqrt(np.mean(e_in_use * e_in_use))) + 1e-12
    full[:, :k_in] = e_in_use * (float(cfg.init_std) / in_rms)

    rem = d_m - k_in
    if rem > 0:
        h_out = _pure_table_gpa("head_last_svd")  # [V, 384]
        # Orthogonalize output-head consensus against input-embedding column span so the remaining
        # 128 columns add strictly complementary readout geometry!
        q_in, _ = np.linalg.qr(e_in_use, mode="reduced")  # [V, k_in]
        h_perp = h_out - q_in @ (q_in.T @ h_out)
        cov_p = (h_perp.T @ h_perp) / float(v_size)
        _, ev_p = np.linalg.eigh(cov_p)
        ev_p = ev_p[:, ::-1]
        h_extra = (h_perp @ ev_p)[:, :rem]
        ex_rms = float(np.sqrt(np.mean(h_extra * h_extra))) + 1e-12
        full[:, k_in : k_in + rem] = h_extra * (float(cfg.init_std) / ex_rms)

    model.tok_emb.weight.copy_(torch.from_numpy(full.astype(np.float32)))
    return model


@torch.no_grad()
def compile_loop30_emb_only(
    cfg: Loop30ModelConfig,
    cons: dict[str, Any],
    rank: int = 96,
    *,
    seed: int = 1729,
) -> Loop30Transformer:
    """Emb-Only control: RMS-matched consensus input embeddings on `[0:rank)`, scratch body."""
    torch.manual_seed(seed)
    model = Loop30Transformer(cfg).float()
    emb_u = torch.from_numpy(cons["tok_emb_u"]).float()
    target = model.tok_emb.weight[:, :rank]
    # Fit-only RMS scaling over active rows using tok_emb_u RMS.
    scale = (target.double().square().mean() / emb_u.double().square().mean().clamp_min(1e-20)).sqrt().float()
    model.tok_emb.weight[:, :rank].copy_(emb_u * scale)
    return model


@torch.no_grad()
def evaluate_step0_passages(
    model: Loop30Transformer,
    t_ids_list: Sequence[Sequence[int]],
    indices: Sequence[int],
    hula_tok,
    device: torch.device,
) -> dict[str, float]:
    """Compute exact held-out NLL, PPL, and bits per byte on passage sequences."""
    was_training = model.training
    model.eval()
    tot_ce = 0.0
    tot_tok = 0
    tot_bytes = 0
    try:
        for i in indices:
            ids = list(t_ids_list[i])
            if len(ids) < 2:
                continue
            t_in = torch.tensor([ids], dtype=torch.long, device=device)
            logits, _, _ = model(t_in[:, :-1], intra_doc_mask=False, use_flex_mask=False)
            assert logits is not None
            ce = float(F.cross_entropy(logits[0].float(), t_in[0, 1:], reduction="sum").item())
            tot_ce += ce
            tot_tok += len(ids) - 1
            if hula_tok is not None:
                rest = hula_tok.decode(ids[1:], skip_special_tokens=False)
                tot_bytes += max(1, len(rest.encode("utf-8")))
    finally:
        model.train(was_training)
    nll = tot_ce / max(1, tot_tok)
    out = {
        "nll": round(nll, 4),
        "ppl": round(math.exp(min(20.0, nll)), 2),
        "tokens": tot_tok,
    }
    if tot_bytes > 0:
        out["bpb"] = round(tot_ce / (math.log(2.0) * tot_bytes), 4)
        out["bytes"] = tot_bytes
    return out


@torch.inference_mode()
def capture_local_hula_donor(
    run_dir: Path,
    t_ids_list: Sequence[Sequence[int]],
    fit_sf: np.ndarray,
    fit_mask: np.ndarray,
    n_grid: int,
    r_fit: int,
    device: torch.device,
) -> dict[str, Any]:
    """Capture depth trajectories + tied table from a local trained Hula checkpoint (CPU/GPU)."""
    from models import load_model_from_ckpt

    ckpt_path = run_dir / "ckpt_final.pt"
    model, _ = load_model_from_ckpt(ckpt_path, device)
    model.eval()

    arch = getattr(model, "ARCH", "")
    # Extract sequential depth representations matching each Hula family's forward path.
    per_seq: List[List[np.ndarray]] = []
    for ids in t_ids_list:
        t_in = torch.tensor([ids], dtype=torch.long, device=device)
        captured: List[np.ndarray] = []
        hooks = []
        if arch in ("mantis_prime", "mantis_hive", "mantis_raptor"):
            sync = model.base.sync_core
            mods = [model.tok_emb, model.base.prelude, *(list(sync) if isinstance(sync, torch.nn.ModuleList) else [sync])]
            hooks.extend(m.register_forward_hook(lambda _m, _i, o: captured.append(o[0].detach().float().cpu().numpy())) for m in mods)
            hooks.append(
                model.compare.register_forward_hook(
                    lambda _m, _i, o: captured.append(model._pool_lanes(o[0])[0].detach().float().cpu().numpy())
                )
            )
            try:
                h_out = model.forward_hidden(t_in, cycles=9, use_flex_mask=False, intra_doc_mask=False)[0]
                captured.append(h_out[0].detach().float().cpu().numpy())
            finally:
                for h in hooks:
                    h.remove()
        elif arch in ("kestrel25", "kestrel50"):
            sync = model.base.sync_core
            mods = [model.tok_emb, model.base.prelude, *(list(sync) if isinstance(sync, torch.nn.ModuleList) else [sync])]
            hooks.extend(m.register_forward_hook(lambda _m, _i, o: captured.append(o[0].detach().float().cpu().numpy())) for m in mods)
            try:
                h_out = model.forward_hidden(t_in, r_burrow=12, use_flex_mask=False, intra_doc_mask=False)[0]
                captured.append(h_out[0].detach().float().cpu().numpy())
            finally:
                for h in hooks:
                    h.remove()
        elif arch == "loop30":
            x_cur = model.tok_emb(t_in)
            captured.append(x_cur[0].detach().float().cpu().numpy())
            t_len = t_in.shape[1]
            cos_t = model.rope_cos[:, :, :t_len, :]
            sin_t = model.rope_sin[:, :, :t_len, :]
            for idx_b, blk in enumerate(model.all_blocks()):
                x_cur, _ = model._causal_block_forward(blk, x_cur, cos_t, sin_t, global_layer_idx=idx_b)
                captured.append(x_cur[0].detach().float().cpu().numpy())
            captured[-1] = model.final_norm(x_cur, backend="torch")[0].detach().float().cpu().numpy()
        else:
            raise ValueError(f"Unsupported local donor architecture: {arch!r}")
        per_seq.append(interpolate_depth_grid(captured, n_grid))

    h_cat = [np.concatenate([seq[s] for seq in per_seq], axis=0) for s in range(n_grid + 1)]
    emb_w = model.tok_emb.weight.detach().float().cpu().numpy()
    # Tied embeddings in Hula: head_w == emb_w.
    bundle = compress_donor_bundle(h_cat, emb_w, emb_w, fit_sf, fit_mask, r_fit, device)
    bundle["arch"] = arch
    bundle["source"] = str(ckpt_path)
    del model
    gc.collect()
    return bundle


def capture_hf_donor(
    repo_id: str,
    anchor_texts: Sequence[str],
    hula_tok,
    fit_sf: np.ndarray,
    fit_mask: np.ndarray,
    n_grid: int,
    r_fit: int,
    device: torch.device,
    *,
    revision: str | None = None,
    cache_path: Path | None = None,
    purge_hf_cache: bool = False,
) -> dict[str, Any]:
    """Capture an external Hugging Face base donor on GPU into a compact reusable bundle.

    NOTE: `purge_hf_cache` defaults to False so local developer caches are never deleted.
    """
    if cache_path is not None and cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as z:
            return {
                "Z_pca": [z[f"Z_{s}"].astype(np.float32) for s in range(n_grid + 1)],
                "emb_pca": z["emb_pca"].astype(np.float32),
                "H_last_svd_u": z["H_last_svd_u"].astype(np.float32),
                "head_last_svd": z["head_last_svd"].astype(np.float32),
                "d_model": int(z["d_model"]),
                "n_layers_raw": int(z["n_layers_raw"]),
                "lg_cos": float(z["lg_cos"]),
                "vocab_stats": json.loads(str(z["vocab_stats"])),
                "repo_id": repo_id,
            }

    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    dtok = AutoTokenizer.from_pretrained(repo_id, revision=revision, trust_remote_code=False)
    hf_cfg = AutoConfig.from_pretrained(repo_id, revision=revision, trust_remote_code=False)
    arch_str = " ".join(getattr(hf_cfg, "architectures", None) or [])
    load_kw: dict[str, Any] = {
        "dtype": torch.bfloat16 if device.type == "cuda" else torch.float32,
        "low_cpu_mem_usage": True,
        "trust_remote_code": False,
    }
    if revision is not None:
        load_kw["revision"] = revision
    if device.type == "cuda":
        load_kw["device_map"] = {"": device.index or 0}

    loader_cls = (
        AutoModelForImageTextToText
        if ("ConditionalGeneration" in arch_str or "ImageTextToText" in arch_str)
        else AutoModelForCausalLM
    )
    try:
        model = loader_cls.from_pretrained(repo_id, use_kernels=False, **load_kw)
    except TypeError:
        try:
            model = loader_cls.from_pretrained(repo_id, **load_kw)
        except TypeError:
            load_kw["torch_dtype"] = load_kw.pop("dtype")
            model = loader_cls.from_pretrained(repo_id, **load_kw)
    for attr in ("vision_tower", "visual", "vision_model", "audio_tower", "multi_modal_projector"):
        for obj in (model, getattr(model, "model", None)):
            if obj is not None and hasattr(obj, attr):
                try:
                    delattr(obj, attr)
                except Exception:
                    pass
    model.eval()
    first_dev = next(model.parameters()).device

    def forward_hs(t_in: torch.Tensor, t_am: torch.Tensor):
        with torch.no_grad():
            try:
                out = model(input_ids=t_in, attention_mask=t_am, output_hidden_states=True, use_cache=False)
            except Exception:
                lm = getattr(model, "language_model", None) or getattr(
                    getattr(model, "model", None), "language_model", None
                )
                if lm is not None:
                    out = lm(input_ids=t_in, attention_mask=t_am, output_hidden_states=True, use_cache=False)
                else:
                    out = model(input_ids=t_in, output_hidden_states=True, use_cache=False)
        hs = getattr(out, "hidden_states", None)
        if hs is None:
            hs = getattr(out, "decoder_hidden_states", None)
        return out.logits, list(hs)

    try:
        emb_w = model.get_input_embeddings().weight.detach().float().cpu().numpy()
        out_emb = model.get_output_embeddings()
        head_w = (
            out_emb.weight if out_emb is not None else model.get_input_embeddings().weight
        ).detach().float().cpu().numpy()

        # Least-squares logit scale calibration (handles Gemma tanh softcap / scaled embeddings cleanly).
        probe_ids = dtok.encode(anchor_texts[0], add_special_tokens=False)[:24]
        t_pr = torch.tensor([probe_ids], dtype=torch.long, device=first_dev)
        lg_p, hs_p = forward_hs(t_pr, torch.ones_like(t_pr))
        h_last_p = hs_p[-1][0].float().cpu().numpy()
        lg_true = lg_p[0].float().cpu().numpy()
        n_l = len(hs_p) - 1
        d_m = int(h_last_p.shape[-1])
        lg_raw = h_last_p @ head_w[: lg_true.shape[-1]].T
        lg_tc = lg_true - lg_true.mean(axis=1, keepdims=True)
        lg_rc = lg_raw - lg_raw.mean(axis=1, keepdims=True)
        lg_scale = float(np.sum(lg_rc * lg_tc) / (np.sum(lg_rc ** 2) + 1e-12))
        lg_cos = float(
            np.sum((lg_rc * lg_scale) * lg_tc)
            / (np.linalg.norm(lg_rc * lg_scale) * np.linalg.norm(lg_tc) + 1e-12)
        )
        head_w = head_w * lg_scale
        del lg_p, hs_p

        emb_hula, head_hula, vocab_stats = map_hula_vocab_to_donor(hula_tok, dtok, emb_w, head_w)
        del emb_w, head_w

        mapped = [align_hula_token_positions(hula_tok, dtok, txt) for txt in anchor_texts]
        pad_id = dtok.pad_token_id if dtok.pad_token_id is not None else (dtok.eos_token_id or 0)
        order = sorted(range(len(anchor_texts)), key=lambda i: len(mapped[i][1]))
        h_per_anc: List[List[np.ndarray | None]] = [[None] * len(anchor_texts) for _ in range(n_grid + 1)]

        b_cap = 4 if d_m <= 2688 else 2
        for bi in range(0, len(order), b_cap):
            idxs = order[bi : bi + b_cap]
            max_len = max(len(mapped[i][1]) for i in idxs)
            inp = np.full((len(idxs), max_len), pad_id, dtype=np.int64)
            attn_m = np.zeros((len(idxs), max_len), dtype=np.int64)
            for r, i in enumerate(idxs):
                d_ids = mapped[i][1]
                inp[r, : len(d_ids)] = d_ids
                attn_m[r, : len(d_ids)] = 1
            t_in = torch.tensor(inp, dtype=torch.long, device=first_dev)
            t_am = torch.tensor(attn_m, dtype=torch.long, device=first_dev)
            _, hs_t = forward_hs(t_in, t_am)
            hs_np = [h.detach().float().cpu().numpy() for h in hs_t]
            hs_grid = interpolate_depth_grid(hs_np, n_grid)
            del hs_t, hs_np
            for r, i in enumerate(idxs):
                m_map = np.array(mapped[i][2], dtype=np.int64)
                for s in range(n_grid + 1):
                    h_per_anc[s][i] = hs_grid[s][r, m_map]
            del hs_grid

        h_cat = [np.concatenate(h_per_anc[s], axis=0).astype(np.float32) for s in range(n_grid + 1)]
        del h_per_anc, model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        bundle = compress_donor_bundle(h_cat, emb_hula, head_hula, fit_sf, fit_mask, r_fit, device)
        bundle.update(
            {
                "n_layers_raw": n_l,
                "lg_cos": lg_cos,
                "vocab_stats": vocab_stats,
                "repo_id": repo_id,
            }
        )
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            save_d: dict[str, Any] = {
                "emb_pca": bundle["emb_pca"].astype(np.float16),
                "H_last_svd_u": bundle["H_last_svd_u"].astype(np.float16),
                "head_last_svd": bundle["head_last_svd"].astype(np.float16),
                "d_model": np.array(bundle["d_model"], dtype=np.int32),
                "n_layers_raw": np.array(n_l, dtype=np.int32),
                "lg_cos": np.array(lg_cos, dtype=np.float32),
                "vocab_stats": np.array(json.dumps(vocab_stats)),
            }
            for s in range(n_grid + 1):
                save_d[f"Z_{s}"] = bundle["Z_pca"][s].astype(np.float16)
            np.savez(cache_path, **save_d)
        return bundle
    finally:
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if purge_hf_cache:
            import os
            import shutil

            hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
            for sub in ("hub", "xet"):
                p = hf_home / sub
                if p.exists():
                    shutil.rmtree(p, ignore_errors=True)
