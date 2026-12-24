"""Apple Silicon (Metal GPU + ARM64 NEON/Accelerate CPU) kernel for Shrew-16M micro-MoE decode.

Supports:
  - Metal GPU (`device="mps"`): Zero-SMEM, zero-atomic, zero-sync 2-stage SIMD-group Metal 3
    shader compiled via `torch.mps.compile_shader`, supporting FP16, FP32, and mixed FP16xFP32.
  - Apple Silicon CPU (`device="cpu"` on macOS): Native C++ extension using ARM64 NEON 4-row
    fused matvec + Grand Central Dispatch expert-level parallelism (+ Apple Accelerate AMX BLAS).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from models.shrew16.kernels.torch_ops import micro_moe_decode_torch
from shared.kernels.registry import register_custom_kernel

_DIR = Path(__file__).resolve().parent
_METAL_SRC = _DIR / "micro_moe_decode_mac.metal"
_CPU_SRC = _DIR / "micro_moe_decode_cpu.cpp"

_METAL_LIB = None
_METAL_FNS: dict[str, tuple] = {}
_CPU_EXT = None
_CPU_FWD = None
_MPS_ACT_CACHE: dict[tuple[int, int, int], torch.Tensor] = {}


def _get_metal_fns(suffix: str):
    fns = _METAL_FNS.get(suffix)
    if fns is None:
        global _METAL_LIB
        if _METAL_LIB is None:
            src = _METAL_SRC.read_text(encoding="utf-8")
            _METAL_LIB = torch.mps.compile_shader(src)
        lib = _METAL_LIB
        fns = (
            getattr(lib, f"stage1_fast384_{suffix}"),
            getattr(lib, f"stage1_generic_{suffix}"),
            getattr(lib, f"stage2_fast256_{suffix}"),
            getattr(lib, f"stage2_generic_{suffix}"),
        )
        _METAL_FNS[suffix] = fns
    return fns


def _cpu_build_dir() -> Path:
    env_dir = os.environ.get("HULA_MAC_EXT_CACHE")
    if env_dir:
        p = Path(env_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p
    for base in (Path.home() / ".cache" / "hula_mac_ext", Path("/tmp") / "hula_mac_ext"):
        try:
            p = base / "hula_shrew16_micro_moe_decode_mac_cpu"
            p.mkdir(parents=True, exist_ok=True)
            probe = p / ".write_probe"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink(missing_ok=True)
            return p
        except OSError:
            continue
    raise RuntimeError("Could not find a writable build directory for Mac CPU extension")


def _get_cpu_ext():
    global _CPU_EXT, _CPU_FWD
    if _CPU_EXT is None:
        from torch.utils.cpp_extension import load

        build_dir = _cpu_build_dir()
        extra_cflags = ["-O3", "-ffast-math"]
        extra_ldflags: list[str] = []
        if sys.platform == "darwin":
            extra_cflags.extend(["-mcpu=native", "-DACCELERATE_NEW_LAPACK"])
            extra_ldflags.extend(["-framework", "Accelerate"])

        _CPU_EXT = load(
            name="hula_shrew16_micro_moe_decode_mac_cpu",
            sources=[str(_CPU_SRC)],
            extra_cflags=extra_cflags,
            extra_ldflags=extra_ldflags,
            build_directory=str(build_dir),
            verbose=False,
        )
        _CPU_FWD = _CPU_EXT.fwd
    return _CPU_EXT


def _get_mps_act_buf(n_tok: int, kp1: int, f_e: int, device: torch.device) -> torch.Tensor:
    key = (n_tok, kp1, f_e)
    buf = _MPS_ACT_CACHE.get(key)
    if buf is None or buf.device != device:
        buf = torch.empty((n_tok, kp1, f_e), dtype=torch.float32, device=device)
        if len(_MPS_ACT_CACHE) < 32:
            _MPS_ACT_CACHE[key] = buf
    return buf


def _mps_fwd(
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
    if z_dt is torch.float16 and w_dt is torch.float16:
        suffix = "f16"
    elif z_dt is torch.float32 and w_dt is torch.float32:
        suffix = "f32"
    elif z_dt is torch.float16 and w_dt is torch.float32:
        suffix = "f16_w32"
    else:
        return micro_moe_decode_torch(z, idx, weights, sh_gate, sh_up, sh_down, r_gate, r_up, r_down)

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

    s1_fast, s1_gen, s2_fast, s2_gen = _get_metal_fns(suffix)
    act = _get_mps_act_buf(n_tok, kp1, f_e, z.device)
    y = torch.empty((n_tok, d), dtype=z_dt, device=z.device)

    # Stage 1: Gate + Up + SiLU * scale -> act[N, K+1, F_e] (SG_PER_TG = 4 -> 128 threads/TG)
    if d == 384 and (f_e & 1) == 0:
        tg_x1 = (f_e + 7) // 8  # 4 simdgroups x 2 rows = 8 rows/TG
        s1_fast(
            z,
            idx,
            weights,
            sh_gate,
            sh_up,
            r_gate,
            r_up,
            act,
            n_tok,
            f_e,
            k,
            threads=(tg_x1 * 128, n_tok * kp1),
            group_size=(128, 1),
        )
    else:
        tg_x1 = (f_e + 3) // 4  # 4 simdgroups x 1 row = 4 rows/TG
        s1_gen(
            z,
            idx,
            weights,
            sh_gate,
            sh_up,
            r_gate,
            r_up,
            act,
            n_tok,
            d,
            f_e,
            k,
            threads=(tg_x1 * 128, n_tok * kp1),
            group_size=(128, 1),
        )

    # Stage 2: Down-projection + expert reduction -> y[N, D]
    if f_e == 256:
        tg_x2 = (d + 7) // 8  # 4 simdgroups x 2 rows = 8 rows/TG
        s2_fast(
            act,
            idx,
            sh_down,
            r_down,
            y,
            n_tok,
            d,
            k,
            threads=(tg_x2 * 128, n_tok),
            group_size=(128, 1),
        )
    else:
        tg_x2 = (d + 3) // 4  # 4 simdgroups x 1 row = 4 rows/TG
        s2_gen(
            act,
            idx,
            sh_down,
            r_down,
            y,
            n_tok,
            d,
            f_e,
            k,
            threads=(tg_x2 * 128, n_tok),
            group_size=(128, 1),
        )

    return y


def _cpu_fwd(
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
    if z.dtype is not torch.float32 or sh_gate.dtype is not torch.float32:
        return micro_moe_decode_torch(z, idx, weights, sh_gate, sh_up, sh_down, r_gate, r_up, r_down)
    fn = _CPU_FWD
    if fn is None:
        _get_cpu_ext()
        fn = _CPU_FWD
    if idx.dtype is not torch.int64:
        idx = idx.long()
    if weights.dtype is not torch.float32:
        weights = weights.float()
    return fn(z, idx, weights, sh_gate, sh_up, sh_down, r_gate, r_up, r_down)


def _mac_fwd_raw(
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
        return _mps_fwd(z, idx, weights, sh_gate, sh_up, sh_down, r_gate, r_up, r_down)
    if z.device.type == "cpu" and sys.platform == "darwin":
        return _cpu_fwd(z, idx, weights, sh_gate, sh_up, sh_down, r_gate, r_up, r_down)
    return micro_moe_decode_torch(z, idx, weights, sh_gate, sh_up, sh_down, r_gate, r_up, r_down)


class _MicroMoEDecodeMacFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, idx, weights, sh_gate, sh_up, sh_down, r_gate, r_up, r_down):
        y = _mac_fwd_raw(z, idx, weights, sh_gate, sh_up, sh_down, r_gate, r_up, r_down)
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
        dsilu_s = dact_s * u_s
        dg_s = dsilu_s * (sig_s * (1.0 + g_s * (1.0 - sig_s)))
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

        dr_down_sel = dout_r.unsqueeze(-1) * act_r.unsqueeze(1)
        dr_gate_sel = dg_r.unsqueeze(-1) * z_rep.unsqueeze(1)
        dr_up_sel = du_r.unsqueeze(-1) * z_rep.unsqueeze(1)

        dr_down = torch.zeros((e_total, d, f_e), dtype=torch.float32, device=z.device).index_add(0, flat_idx, dr_down_sel).to(w_dtype)
        dr_gate = torch.zeros((e_total, f_e, d), dtype=torch.float32, device=z.device).index_add(0, flat_idx, dr_gate_sel).to(w_dtype)
        dr_up = torch.zeros((e_total, f_e, d), dtype=torch.float32, device=z.device).index_add(0, flat_idx, dr_up_sel).to(w_dtype)

        return dz, None, dweights, dsh_gate, dsh_up, dsh_down, dr_gate, dr_up, dr_down


def micro_moe_decode_mac_custom(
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
    """Apple Silicon Metal GPU (MPS) and ARM64 NEON/Accelerate CPU micro-MoE SwiGLU decode."""
    if sh_gate.shape[0] != r_gate.shape[1]:
        return micro_moe_decode_torch(z, idx, weights, sh_gate, sh_up, sh_down, r_gate, r_up, r_down)

    dev_type = z.device.type
    if dev_type == "mps":
        # Handle torch.amp.autocast(device_type="mps", dtype=torch.float16) without casting weights!
        if (
            torch.is_autocast_enabled("mps")
            and torch.get_autocast_dtype("mps") is torch.float16
            and z.dtype is torch.float32
        ):
            z = z.to(torch.float16)
        if not torch.is_grad_enabled():
            return _mps_fwd(z, idx, weights, sh_gate, sh_up, sh_down, r_gate, r_up, r_down)
        return _MicroMoEDecodeMacFn.apply(z, idx, weights, sh_gate, sh_up, sh_down, r_gate, r_up, r_down)

    if dev_type == "cpu" and sys.platform == "darwin":
        if z.dtype is not torch.float32 or sh_gate.dtype is not torch.float32:
            return micro_moe_decode_torch(z, idx, weights, sh_gate, sh_up, sh_down, r_gate, r_up, r_down)
        if not torch.is_grad_enabled():
            return _cpu_fwd(z, idx, weights, sh_gate, sh_up, sh_down, r_gate, r_up, r_down)
        return _MicroMoEDecodeMacFn.apply(z, idx, weights, sh_gate, sh_up, sh_down, r_gate, r_up, r_down)

    return micro_moe_decode_torch(z, idx, weights, sh_gate, sh_up, sh_down, r_gate, r_up, r_down)


register_custom_kernel("micro_moe_decode_mac", micro_moe_decode_mac_custom)
