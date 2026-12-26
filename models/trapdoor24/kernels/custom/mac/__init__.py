"""Apple Silicon (Metal 3 GPU + ARM64 NEON/Accelerate CPU) kernels for Trapdoor Spider (`trapdoor24`).

Accelerates all 4 Trapdoor24 custom operators on macOS:
  1. `trapdoor_sinkhorn`: Register-only 4x4 Sinkhorn-Knopp (replaces 76 PyTorch ops/step)
  2. `trapdoor_mhc_scatter_combine`: Fused 4-lane scatter + weighted combine
  3. `trapdoor_mhc_mix_writeback`: Fused 4x4 lane shuffle + sync anchor + MoE writeback
  4. `trapdoor_moe_decode`: Zero-SMEM 2-stage SIMD-group Metal 3 / ARM64 NEON+GCD micro-MoE decode

Supports:
  - Metal GPU (`device="mps"`): FP32, FP16, BF16, and mixed FP16xFP32 / BF16xFP32
  - Apple Silicon CPU (`device="cpu"` on macOS): FP32 via native NEON/Accelerate/GCD C++ extension
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from models.trapdoor24.kernels.torch_ops import (
    mhc_mix_writeback_torch,
    mhc_scatter_combine_torch,
    sinkhorn_4x4_torch,
    trapdoor_moe_decode_torch,
)

_DIR = Path(__file__).resolve().parent
_METAL_SRC = _DIR / "trapdoor24_mac.metal"
_CPU_SRC = _DIR / "trapdoor24_mac_cpu.cpp"

_METAL_LIB = None
_METAL_SINKHORN = None
_METAL_MHC_FNS: dict[str, tuple] = {}
_METAL_MOE_FNS: dict[str, tuple] = {}
_CPU_EXT = None
_CPU_SINKHORN = None
_CPU_SCATTER = None
_CPU_MIX = None
_CPU_MOE = None
_MPS_ACT_CACHE: dict[tuple[int, int, int], torch.Tensor] = {}


def _get_metal_lib():
    global _METAL_LIB, _METAL_SINKHORN
    if _METAL_LIB is None:
        src = _METAL_SRC.read_text(encoding="utf-8")
        _METAL_LIB = torch.mps.compile_shader(src)
        _METAL_SINKHORN = _METAL_LIB.sinkhorn_4x4_fwd
    return _METAL_LIB


def _get_metal_mhc_fns(suffix: str):
    fns = _METAL_MHC_FNS.get(suffix)
    if fns is None:
        lib = _get_metal_lib()
        fns = (
            getattr(lib, f"mhc_scatter_combine_vec4_{suffix}"),
            getattr(lib, f"mhc_scatter_combine_scalar_{suffix}"),
            getattr(lib, f"mhc_mix_writeback_vec4_{suffix}"),
            getattr(lib, f"mhc_mix_writeback_scalar_{suffix}"),
        )
        _METAL_MHC_FNS[suffix] = fns
    return fns


def _get_metal_moe_fns(suffix: str):
    fns = _METAL_MOE_FNS.get(suffix)
    if fns is None:
        lib = _get_metal_lib()
        fns = (
            getattr(lib, f"moe_stage1_fast512_{suffix}"),
            getattr(lib, f"moe_stage1_generic_{suffix}"),
            getattr(lib, f"moe_stage2_fast256_{suffix}"),
            getattr(lib, f"moe_stage2_generic_{suffix}"),
        )
        _METAL_MOE_FNS[suffix] = fns
    return fns


def _cpu_build_dir() -> Path:
    env_dir = os.environ.get("HULA_MAC_EXT_CACHE")
    if env_dir:
        p = Path(env_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p
    for base in (Path.home() / ".cache" / "hula_mac_ext", Path("/tmp") / "hula_mac_ext"):
        try:
            p = base / "hula_trapdoor24_mac_cpu"
            p.mkdir(parents=True, exist_ok=True)
            probe = p / ".write_probe"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink(missing_ok=True)
            return p
        except OSError:
            continue
    raise RuntimeError("Could not find a writable build directory for Trapdoor24 Mac CPU extension")


def _get_cpu_ext():
    global _CPU_EXT, _CPU_SINKHORN, _CPU_SCATTER, _CPU_MIX, _CPU_MOE
    if _CPU_EXT is None:
        from torch.utils.cpp_extension import load

        build_dir = _cpu_build_dir()
        extra_cflags = ["-O3", "-ffast-math"]
        extra_ldflags: list[str] = []
        if sys.platform == "darwin":
            extra_cflags.extend(["-mcpu=native", "-DACCELERATE_NEW_LAPACK"])
            extra_ldflags.extend(["-framework", "Accelerate"])

        _CPU_EXT = load(
            name="hula_trapdoor24_mac_cpu",
            sources=[str(_CPU_SRC)],
            extra_cflags=extra_cflags,
            extra_ldflags=extra_ldflags,
            build_directory=str(build_dir),
            verbose=False,
        )
        _CPU_SINKHORN = _CPU_EXT.sinkhorn_4x4_fwd
        _CPU_SCATTER = _CPU_EXT.mhc_scatter_combine_fwd
        _CPU_MIX = _CPU_EXT.mhc_mix_writeback_fwd
        _CPU_MOE = _CPU_EXT.moe_decode_fwd
    return _CPU_EXT


def _get_mps_act_buf(n_tok: int, kp1: int, f_e: int, device: torch.device) -> torch.Tensor:
    key = (n_tok, kp1, f_e)
    buf = _MPS_ACT_CACHE.get(key)
    if buf is None or buf.device != device:
        buf = torch.empty((n_tok, kp1, f_e), dtype=torch.float32, device=device)
        if len(_MPS_ACT_CACHE) < 32:
            _MPS_ACT_CACHE[key] = buf
    return buf


def _dtype_suffix(dt: torch.dtype) -> str | None:
    if dt is torch.float32:
        return "f32"
    if dt is torch.float16:
        return "f16"
    if dt is torch.bfloat16:
        return "bf16"
    return None


# =============================================================================
# Op 1: trapdoor_sinkhorn (4x4 Sinkhorn-Knopp)
# =============================================================================

def _sinkhorn_mac_fwd_raw(logits: torch.Tensor, iters: int) -> torch.Tensor:
    xf = logits if logits.dtype is torch.float32 else logits.float()
    if not xf.is_contiguous():
        xf = xf.contiguous()
    if xf.device.type == "mps":
        n = xf.numel() // 16
        out = torch.empty_like(xf)
        if n > 0:
            fn = _METAL_SINKHORN
            if fn is None:
                _get_metal_lib()
                fn = _METAL_SINKHORN
            fn(xf, out, n, int(iters), threads=(n,), group_size=(min(n, 64),))
        return out
    if xf.device.type == "cpu" and sys.platform == "darwin":
        fn = _CPU_SINKHORN
        if fn is None:
            _get_cpu_ext()
            fn = _CPU_SINKHORN
        return fn(xf, int(iters))
    return sinkhorn_4x4_torch(logits, iters=iters)


def sinkhorn_4x4_mac_custom(logits: torch.Tensor, iters: int = 12) -> torch.Tensor:
    """Apple Silicon Metal GPU / CPU register-only 4x4 Sinkhorn-Knopp."""
    if (
        logits.ndim < 2
        or logits.shape[-1] != 4
        or logits.shape[-2] != 4
        or iters < 1
        or iters > 32
    ):
        return sinkhorn_4x4_torch(logits, iters=iters)
    if torch.is_grad_enabled():
        return sinkhorn_4x4_torch(logits, iters=iters)
    return _sinkhorn_mac_fwd_raw(logits, int(iters))


# =============================================================================
# Op 2: trapdoor_mhc_scatter_combine
# =============================================================================

def _mhc_scatter_combine_mac_raw(
    lanes: torch.Tensor,
    d_attn: torch.Tensor,
    beta_a: torch.Tensor,
    alpha_m: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    dt = lanes.dtype
    da = d_attn if d_attn.dtype is dt else d_attn.to(dt)
    ba = beta_a if beta_a.dtype is torch.float32 else beta_a.float()
    am = alpha_m if alpha_m.dtype is torch.float32 else alpha_m.float()

    dev_type = lanes.device.type
    if dev_type == "mps":
        suffix = _dtype_suffix(dt)
        if suffix is None:
            return mhc_scatter_combine_torch(lanes, d_attn, beta_a, alpha_m)
        if not lanes.is_contiguous():
            lanes = lanes.contiguous()
        if not da.is_contiguous():
            da = da.contiguous()
        if not ba.is_contiguous():
            ba = ba.contiguous()
        if not am.is_contiguous():
            am = am.contiguous()
        d = lanes.shape[-1]
        n = lanes.numel() // (4 * d)
        sc_vec4, sc_scalar, _, _ = _get_metal_mhc_fns(suffix)
        lanes_mid = torch.empty_like(lanes)
        u_m = torch.empty_like(da)
        if n > 0 and d > 0:
            if (d & 3) == 0:
                n4 = d >> 2
                sc_vec4(lanes, da, ba, am, lanes_mid, u_m, n, d, threads=(n4, n), group_size=(min(n4, 128), 1))
            else:
                sc_scalar(lanes, da, ba, am, lanes_mid, u_m, n, d, threads=(d, n), group_size=(min(d, 128), 1))
        return lanes_mid, u_m

    if dev_type == "cpu" and sys.platform == "darwin" and dt is torch.float32:
        fn = _CPU_SCATTER
        if fn is None:
            _get_cpu_ext()
            fn = _CPU_SCATTER
        lm, um = fn(lanes, da, ba, am)
        return lm, um

    return mhc_scatter_combine_torch(lanes, d_attn, beta_a, alpha_m)


def mhc_scatter_combine_mac_custom(
    lanes: torch.Tensor,
    d_attn: torch.Tensor,
    beta_a: torch.Tensor,
    alpha_m: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apple Silicon Metal GPU / NEON CPU fused 4-lane mHC scatter + combine."""
    if lanes.shape[-2] != 4:
        return mhc_scatter_combine_torch(lanes, d_attn, beta_a, alpha_m)
    if torch.is_grad_enabled():
        return mhc_scatter_combine_torch(lanes, d_attn, beta_a, alpha_m)
    if lanes.device.type == "mps" and torch.is_autocast_enabled("mps"):
        ac_dt = torch.get_autocast_dtype("mps")
        if ac_dt in (torch.float16, torch.bfloat16) and lanes.dtype is torch.float32:
            lanes = lanes.to(ac_dt)
    return _mhc_scatter_combine_mac_raw(lanes, d_attn, beta_a, alpha_m)


# =============================================================================
# Op 3: trapdoor_mhc_mix_writeback
# =============================================================================

def _mhc_mix_writeback_mac_raw(
    lanes_mid: torch.Tensor,
    m_mat: torch.Tensor,
    h_sync: torch.Tensor,
    d_moe: torch.Tensor,
    gamma: torch.Tensor,
    beta_m: torch.Tensor,
) -> torch.Tensor:
    dt = lanes_mid.dtype
    m3 = m_mat if m_mat.dtype is torch.float32 else m_mat.float()
    hs = h_sync if h_sync.dtype is dt else h_sync.to(dt)
    dm = d_moe if d_moe.dtype is dt else d_moe.to(dt)
    g = gamma if gamma.dtype is torch.float32 else gamma.float()
    bm = beta_m if beta_m.dtype is torch.float32 else beta_m.float()

    dev_type = lanes_mid.device.type
    if dev_type == "mps":
        suffix = _dtype_suffix(dt)
        if suffix is None:
            return mhc_mix_writeback_torch(lanes_mid, m_mat, h_sync, d_moe, gamma, beta_m)
        if not lanes_mid.is_contiguous():
            lanes_mid = lanes_mid.contiguous()
        if not m3.is_contiguous():
            m3 = m3.contiguous()
        if not hs.is_contiguous():
            hs = hs.contiguous()
        if not dm.is_contiguous():
            dm = dm.contiguous()
        if not g.is_contiguous():
            g = g.contiguous()
        if not bm.is_contiguous():
            bm = bm.contiguous()
        d = lanes_mid.shape[-1]
        n = lanes_mid.numel() // (4 * d)
        _, _, mw_vec4, mw_scalar = _get_metal_mhc_fns(suffix)
        l_next = torch.empty_like(lanes_mid)
        if n > 0 and d > 0:
            if (d & 3) == 0:
                n4 = d >> 2
                mw_vec4(lanes_mid, m3, hs, dm, g, bm, l_next, n, d, threads=(n4, n), group_size=(min(n4, 128), 1))
            else:
                mw_scalar(lanes_mid, m3, hs, dm, g, bm, l_next, n, d, threads=(d, n), group_size=(min(d, 128), 1))
        return l_next

    if dev_type == "cpu" and sys.platform == "darwin" and dt is torch.float32:
        fn = _CPU_MIX
        if fn is None:
            _get_cpu_ext()
            fn = _CPU_MIX
        return fn(lanes_mid, m3, hs, dm, g, bm)

    return mhc_mix_writeback_torch(lanes_mid, m_mat, h_sync, d_moe, gamma, beta_m)


def mhc_mix_writeback_mac_custom(
    lanes_mid: torch.Tensor,
    m_mat: torch.Tensor,
    h_sync: torch.Tensor,
    d_moe: torch.Tensor,
    gamma: torch.Tensor,
    beta_m: torch.Tensor,
) -> torch.Tensor:
    """Apple Silicon Metal GPU / NEON CPU fused 4-lane mHC mix + anchor + writeback."""
    if lanes_mid.shape[-2] != 4:
        return mhc_mix_writeback_torch(lanes_mid, m_mat, h_sync, d_moe, gamma, beta_m)
    if torch.is_grad_enabled():
        return mhc_mix_writeback_torch(lanes_mid, m_mat, h_sync, d_moe, gamma, beta_m)
    if lanes_mid.device.type == "mps" and torch.is_autocast_enabled("mps"):
        ac_dt = torch.get_autocast_dtype("mps")
        if ac_dt in (torch.float16, torch.bfloat16) and lanes_mid.dtype is torch.float32:
            lanes_mid = lanes_mid.to(ac_dt)
    return _mhc_mix_writeback_mac_raw(lanes_mid, m_mat, h_sync, d_moe, gamma, beta_m)


# =============================================================================
# Op 4: trapdoor_moe_decode (1 shared + top-K routed SwiGLU micro-MoE)
# =============================================================================

def _mps_moe_fwd(
    z: torch.Tensor,
    idx: torch.Tensor,
    weights: torch.Tensor,
    sh_gate: torch.Tensor,
    sh_up: torch.Tensor,
    sh_down: torch.Tensor,
    r_gate: torch.Tensor,
    r_up: torch.Tensor,
    r_down: torch.Tensor,
) -> torch.Tensor:
    z_dt = z.dtype
    w_dt = sh_gate.dtype
    if r_gate.dtype != w_dt or sh_up.dtype != w_dt or sh_down.dtype != w_dt or r_up.dtype != w_dt or r_down.dtype != w_dt:
        return trapdoor_moe_decode_torch(z, idx, weights, sh_gate, sh_up, sh_down, r_gate, r_up, r_down)

    if z_dt is torch.float16 and w_dt is torch.float16:
        suffix = "f16"
    elif z_dt is torch.bfloat16 and w_dt is torch.bfloat16:
        suffix = "bf16"
    elif z_dt is torch.float32 and w_dt is torch.float32:
        suffix = "f32"
    elif z_dt is torch.float16 and w_dt is torch.float32:
        suffix = "f16_w32"
    elif z_dt is torch.bfloat16 and w_dt is torch.float32:
        suffix = "bf16_w32"
    else:
        return trapdoor_moe_decode_torch(z, idx, weights, sh_gate, sh_up, sh_down, r_gate, r_up, r_down)

    if not z.is_contiguous():
        z = z.contiguous()
    if idx.dtype is not torch.int64 or not idx.is_contiguous():
        idx = idx.to(torch.int64).contiguous()
    if weights.dtype is not torch.float32 or not weights.is_contiguous():
        weights = weights.to(torch.float32).contiguous()
    if not sh_gate.is_contiguous():
        sh_gate = sh_gate.contiguous()
    if not sh_up.is_contiguous():
        sh_up = sh_up.contiguous()
    if not sh_down.is_contiguous():
        sh_down = sh_down.contiguous()
    if not r_gate.is_contiguous():
        r_gate = r_gate.contiguous()
    if not r_up.is_contiguous():
        r_up = r_up.contiguous()
    if not r_down.is_contiguous():
        r_down = r_down.contiguous()

    n_tok, d = z.shape
    k = idx.shape[1]
    f_e = sh_gate.shape[0]
    kp1 = k + 1

    s1_fast, s1_gen, s2_fast, s2_gen = _get_metal_moe_fns(suffix)
    act = _get_mps_act_buf(n_tok, kp1, f_e, z.device)
    y = torch.empty((n_tok, d), dtype=z_dt, device=z.device)

    # Stage 1: Gate + Up + SiLU * scale -> act[N, K+1, F_e] (SG_PER_TG = 4 -> 128 threads/TG)
    if d == 512 and (f_e & 1) == 0:
        tg_x1 = (f_e + 7) // 8
        s1_fast(
            z, idx, weights, sh_gate, sh_up, r_gate, r_up, act,
            n_tok, f_e, k,
            threads=(tg_x1 * 128, n_tok * kp1),
            group_size=(128, 1),
        )
    else:
        tg_x1 = (f_e + 3) // 4
        s1_gen(
            z, idx, weights, sh_gate, sh_up, r_gate, r_up, act,
            n_tok, d, f_e, k,
            threads=(tg_x1 * 128, n_tok * kp1),
            group_size=(128, 1),
        )

    # Stage 2: Down-projection + expert reduction -> y[N, D]
    if f_e == 256:
        tg_x2 = (d + 7) // 8
        s2_fast(
            act, idx, sh_down, r_down, y,
            n_tok, d, k,
            threads=(tg_x2 * 128, n_tok),
            group_size=(128, 1),
        )
    else:
        tg_x2 = (d + 3) // 4
        s2_gen(
            act, idx, sh_down, r_down, y,
            n_tok, d, f_e, k,
            threads=(tg_x2 * 128, n_tok),
            group_size=(128, 1),
        )

    return y


def _cpu_moe_fwd(
    z: torch.Tensor,
    idx: torch.Tensor,
    weights: torch.Tensor,
    sh_gate: torch.Tensor,
    sh_up: torch.Tensor,
    sh_down: torch.Tensor,
    r_gate: torch.Tensor,
    r_up: torch.Tensor,
    r_down: torch.Tensor,
) -> torch.Tensor:
    if z.dtype is not torch.float32 or sh_gate.dtype is not torch.float32 or r_gate.dtype is not torch.float32:
        return trapdoor_moe_decode_torch(z, idx, weights, sh_gate, sh_up, sh_down, r_gate, r_up, r_down)
    fn = _CPU_MOE
    if fn is None:
        _get_cpu_ext()
        fn = _CPU_MOE
    if idx.dtype is not torch.int64:
        idx = idx.long()
    if weights.dtype is not torch.float32:
        weights = weights.float()
    return fn(z, idx, weights, sh_gate, sh_up, sh_down, r_gate, r_up, r_down)


def _mac_moe_fwd_raw(
    z: torch.Tensor,
    idx: torch.Tensor,
    weights: torch.Tensor,
    sh_gate: torch.Tensor,
    sh_up: torch.Tensor,
    sh_down: torch.Tensor,
    r_gate: torch.Tensor,
    r_up: torch.Tensor,
    r_down: torch.Tensor,
) -> torch.Tensor:
    if z.device.type == "mps":
        return _mps_moe_fwd(z, idx, weights, sh_gate, sh_up, sh_down, r_gate, r_up, r_down)
    if z.device.type == "cpu" and sys.platform == "darwin":
        return _cpu_moe_fwd(z, idx, weights, sh_gate, sh_up, sh_down, r_gate, r_up, r_down)
    return trapdoor_moe_decode_torch(z, idx, weights, sh_gate, sh_up, sh_down, r_gate, r_up, r_down)


class _TrapdoorMoEDecodeMacFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, idx, weights, sh_gate, sh_up, sh_down, r_gate, r_up, r_down):
        y = _mac_moe_fwd_raw(z, idx, weights, sh_gate, sh_up, sh_down, r_gate, r_up, r_down)
        ctx.save_for_backward(z, idx, weights, sh_gate, sh_up, sh_down, r_gate, r_up, r_down)
        return y

    @staticmethod
    def backward(ctx, dy):
        z, idx, weights, sh_gate, sh_up, sh_down, r_gate, r_up, r_down = ctx.saved_tensors
        if dy is None:
            return (None,) * 9

        n_tok, d = z.shape
        k = idx.shape[1]
        e_total, f_e, _ = r_gate.shape
        z_dtype = z.dtype
        w_dtype = sh_gate.dtype

        zf = z.float()
        dyf = dy.float()
        sh_gf, sh_uf, sh_df = sh_gate.float(), sh_up.float(), sh_down.float()
        r_gf, r_uf, r_df = r_gate.float(), r_up.float(), r_down.float()

        g_s = F.linear(zf, sh_gf)
        u_s = F.linear(zf, sh_uf)
        sig_s = torch.sigmoid(g_s)
        silu_s = g_s * sig_s
        act_s = silu_s * u_s
        dact_s = F.linear(dyf, sh_df.transpose(0, 1))
        dsh_down = (dyf.transpose(0, 1) @ act_s).to(w_dtype)
        du_s = dact_s * silu_s
        dg_s = (dact_s * u_s) * (sig_s * (1.0 + g_s * (1.0 - sig_s)))
        dsh_gate = (dg_s.transpose(0, 1) @ zf).to(w_dtype)
        dsh_up = (du_s.transpose(0, 1) @ zf).to(w_dtype)
        dz = F.linear(dg_s, sh_gf.transpose(0, 1)) + F.linear(du_s, sh_uf.transpose(0, 1))

        flat_idx = idx.reshape(-1)
        z_rep = zf.unsqueeze(1).expand(n_tok, k, d).reshape(n_tok * k, d)
        dy_rep = dyf.unsqueeze(1).expand(n_tok, k, d).reshape(n_tok * k, d)
        w_flat = weights.reshape(-1, 1).float()

        wg = r_gf.index_select(0, flat_idx)
        wu = r_uf.index_select(0, flat_idx)
        wd = r_df.index_select(0, flat_idx)

        g_r = torch.bmm(wg, z_rep.unsqueeze(-1)).squeeze(-1)
        u_r = torch.bmm(wu, z_rep.unsqueeze(-1)).squeeze(-1)
        sig_r = torch.sigmoid(g_r)
        silu_r = g_r * sig_r
        act_r = silu_r * u_r
        out_r = torch.bmm(wd, act_r.unsqueeze(-1)).squeeze(-1)

        dweights = (dy_rep * out_r).sum(dim=-1).view(n_tok, k).to(weights.dtype)
        dout_r = dy_rep * w_flat
        dact_r = torch.bmm(wd.transpose(1, 2), dout_r.unsqueeze(-1)).squeeze(-1)
        du_r = dact_r * silu_r
        dg_r = (dact_r * u_r) * (sig_r * (1.0 + g_r * (1.0 - sig_r)))
        dz_r = (
            torch.bmm(wg.transpose(1, 2), dg_r.unsqueeze(-1)).squeeze(-1)
            + torch.bmm(wu.transpose(1, 2), du_r.unsqueeze(-1)).squeeze(-1)
        ).view(n_tok, k, d).sum(dim=1)
        dz = (dz + dz_r).to(z_dtype)

        dr_down = torch.zeros((e_total, d, f_e), dtype=torch.float32, device=z.device).index_add(
            0, flat_idx, dout_r.unsqueeze(-1) * act_r.unsqueeze(1)
        ).to(w_dtype)
        dr_gate = torch.zeros((e_total, f_e, d), dtype=torch.float32, device=z.device).index_add(
            0, flat_idx, dg_r.unsqueeze(-1) * z_rep.unsqueeze(1)
        ).to(w_dtype)
        dr_up = torch.zeros((e_total, f_e, d), dtype=torch.float32, device=z.device).index_add(
            0, flat_idx, du_r.unsqueeze(-1) * z_rep.unsqueeze(1)
        ).to(w_dtype)
        return dz, None, dweights, dsh_gate, dsh_up, dsh_down, dr_gate, dr_up, dr_down


def trapdoor_moe_decode_mac_custom(
    z: torch.Tensor,
    idx: torch.Tensor,
    weights: torch.Tensor,
    sh_gate: torch.Tensor,
    sh_up: torch.Tensor,
    sh_down: torch.Tensor,
    r_gate: torch.Tensor,
    r_up: torch.Tensor,
    r_down: torch.Tensor,
) -> torch.Tensor:
    """Apple Silicon Metal GPU (MPS) and ARM64 NEON/Accelerate CPU Trapdoor24 micro-MoE decode."""
    if sh_gate.shape[0] != r_gate.shape[1]:
        return trapdoor_moe_decode_torch(z, idx, weights, sh_gate, sh_up, sh_down, r_gate, r_up, r_down)

    dev_type = z.device.type
    if dev_type == "mps":
        if torch.is_autocast_enabled("mps"):
            ac_dt = torch.get_autocast_dtype("mps")
            if ac_dt in (torch.float16, torch.bfloat16) and z.dtype is torch.float32:
                z = z.to(ac_dt)
        if not torch.is_grad_enabled():
            return _mps_moe_fwd(z, idx, weights, sh_gate, sh_up, sh_down, r_gate, r_up, r_down)
        return _TrapdoorMoEDecodeMacFn.apply(z, idx, weights, sh_gate, sh_up, sh_down, r_gate, r_up, r_down)

    if dev_type == "cpu" and sys.platform == "darwin":
        if z.dtype is not torch.float32 or sh_gate.dtype is not torch.float32:
            return trapdoor_moe_decode_torch(z, idx, weights, sh_gate, sh_up, sh_down, r_gate, r_up, r_down)
        if not torch.is_grad_enabled():
            return _cpu_moe_fwd(z, idx, weights, sh_gate, sh_up, sh_down, r_gate, r_up, r_down)
        return _TrapdoorMoEDecodeMacFn.apply(z, idx, weights, sh_gate, sh_up, sh_down, r_gate, r_up, r_down)

    return trapdoor_moe_decode_torch(z, idx, weights, sh_gate, sh_up, sh_down, r_gate, r_up, r_down)
