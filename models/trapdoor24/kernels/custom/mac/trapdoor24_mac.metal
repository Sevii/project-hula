// Apple Silicon Metal 3 fused kernels for Trapdoor Spider (`trapdoor24`).
//
// Implements all 4 Trapdoor24 custom operators in one shader library:
//   1. sinkhorn_4x4_fwd: Register-only 4x4 Sinkhorn-Knopp (replaces 76 PyTorch MPS ops/step)
//   2. mhc_scatter_combine_fwd_{f32,f16,bf16}: Fused 4-lane scatter + weighted combine
//   3. mhc_mix_writeback_fwd_{f32,f16,bf16}: Fused 4x4 lane shuffle + sync anchor + MoE writeback
//   4. moe_stage1 / moe_stage2_{f32,f16,bf16,f16_w32,bf16_w32}:
//      Zero-SMEM, zero-atomic, zero-sync 2-stage SIMD-group micro-MoE SwiGLU decode
//      specialized for Trapdoor24 (D=512 = 4x vec4/SG, F_e=256 = 2x vec4/SG, K=2, E=32)
//      plus arbitrary-shape generic fallbacks.

#include <metal_stdlib>
using namespace metal;

constant uint SIMD_W = 32;
constant uint SG_PER_TG = 4;
constant float SINKHORN_EPS = 1e-8f;

inline float silu_f32(float x) {
    return x / (1.0f + exp(-x));
}

// =============================================================================
// Op 1: Register-Only 4x4 Sinkhorn-Knopp Forward (FP32)
// =============================================================================

kernel void sinkhorn_4x4_fwd(
    device const float* logits [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint& N [[buffer(2)]],
    constant uint& iters [[buffer(3)]],
    uint n [[thread_position_in_grid]]
) {
    if (n >= N) return;

    device const float4* src4 = reinterpret_cast<device const float4*>(logits + ulong(n) * 16);
    float4 r0 = src4[0];
    float4 r1 = src4[1];
    float4 r2 = src4[2];
    float4 r3 = src4[3];

    const float4 vmax01 = max(r0, r1);
    const float4 vmax23 = max(r2, r3);
    const float4 vmax = max(vmax01, vmax23);
    const float m = max(max(vmax.x, vmax.y), max(vmax.z, vmax.w));

    r0 = exp(r0 - m);
    r1 = exp(r1 - m);
    r2 = exp(r2 - m);
    r3 = exp(r3 - m);

    for (uint it = 0; it < iters; ++it) {
        // Row normalization
        r0 *= 1.0f / ((r0.x + r0.y) + (r0.z + r0.w) + SINKHORN_EPS);
        r1 *= 1.0f / ((r1.x + r1.y) + (r1.z + r1.w) + SINKHORN_EPS);
        r2 *= 1.0f / ((r2.x + r2.y) + (r2.z + r2.w) + SINKHORN_EPS);
        r3 *= 1.0f / ((r3.x + r3.y) + (r3.z + r3.w) + SINKHORN_EPS);

        // Column normalization (vectorized across all 4 columns!)
        const float4 csum = (r0 + r1) + (r2 + r3) + SINKHORN_EPS;
        const float4 cinv = 1.0f / csum;
        r0 *= cinv;
        r1 *= cinv;
        r2 *= cinv;
        r3 *= cinv;
    }

    device float4* dst4 = reinterpret_cast<device float4*>(out + ulong(n) * 16);
    dst4[0] = r0;
    dst4[1] = r1;
    dst4[2] = r2;
    dst4[3] = r3;
}

// =============================================================================
// Op 2: Fused 4-Lane mHC Scatter + Combine
//   lanes_mid[n, k, d] = lanes[n, k, d] + beta_a[n, k] * d_attn[n, d]
//   u_m[n, d]          = sum_{k=0..3} alpha_m[n, k] * lanes_mid[n, k, d]
// =============================================================================

template <typename T, typename T4>
inline void mhc_scatter_combine_vec4_impl(
    device const T* lanes,
    device const T* d_attn,
    device const float* beta_a,
    device const float* alpha_m,
    device T* lanes_mid,
    device T* u_m,
    uint N,
    uint D,
    uint2 gid
) {
    const uint n4 = D >> 2;
    const uint v = gid.x;
    const uint n = gid.y;
    if (n >= N || v >= n4) return;

    const float4 ba = reinterpret_cast<device const float4*>(beta_a)[n];
    const float4 am = reinterpret_cast<device const float4*>(alpha_m)[n];

    const ulong base1 = ulong(n) * n4;
    const ulong base4 = ulong(n) * 4 * n4;

    device const T4* l4 = reinterpret_cast<device const T4*>(lanes);
    device const T4* da4 = reinterpret_cast<device const T4*>(d_attn);
    device T4* lm4 = reinterpret_cast<device T4*>(lanes_mid);
    device T4* um4 = reinterpret_cast<device T4*>(u_m);

    const float4 da = float4(da4[base1 + v]);
    const float4 lm0 = fma(float4(ba.x), da, float4(l4[base4 + 0 * n4 + v]));
    const float4 lm1 = fma(float4(ba.y), da, float4(l4[base4 + 1 * n4 + v]));
    const float4 lm2 = fma(float4(ba.z), da, float4(l4[base4 + 2 * n4 + v]));
    const float4 lm3 = fma(float4(ba.w), da, float4(l4[base4 + 3 * n4 + v]));

    lm4[base4 + 0 * n4 + v] = T4(lm0);
    lm4[base4 + 1 * n4 + v] = T4(lm1);
    lm4[base4 + 2 * n4 + v] = T4(lm2);
    lm4[base4 + 3 * n4 + v] = T4(lm3);

    float4 um = float4(am.x) * lm0;
    um = fma(float4(am.y), lm1, um);
    um = fma(float4(am.z), lm2, um);
    um = fma(float4(am.w), lm3, um);
    um4[base1 + v] = T4(um);
}

template <typename T>
inline void mhc_scatter_combine_scalar_impl(
    device const T* lanes,
    device const T* d_attn,
    device const float* beta_a,
    device const float* alpha_m,
    device T* lanes_mid,
    device T* u_m,
    uint N,
    uint D,
    uint2 gid
) {
    const uint d = gid.x;
    const uint n = gid.y;
    if (n >= N || d >= D) return;

    const float4 ba = reinterpret_cast<device const float4*>(beta_a)[n];
    const float4 am = reinterpret_cast<device const float4*>(alpha_m)[n];

    const ulong base1 = ulong(n) * D;
    const ulong base4 = ulong(n) * 4 * D;

    const float da = float(d_attn[base1 + d]);
    const float lm0 = fma(ba.x, da, float(lanes[base4 + 0 * D + d]));
    const float lm1 = fma(ba.y, da, float(lanes[base4 + 1 * D + d]));
    const float lm2 = fma(ba.z, da, float(lanes[base4 + 2 * D + d]));
    const float lm3 = fma(ba.w, da, float(lanes[base4 + 3 * D + d]));

    lanes_mid[base4 + 0 * D + d] = T(lm0);
    lanes_mid[base4 + 1 * D + d] = T(lm1);
    lanes_mid[base4 + 2 * D + d] = T(lm2);
    lanes_mid[base4 + 3 * D + d] = T(lm3);

    const float um = am.x * lm0 + am.y * lm1 + am.z * lm2 + am.w * lm3;
    u_m[base1 + d] = T(um);
}

// =============================================================================
// Op 3: Fused 4-Lane mHC Mix + Sync Anchor + MoE Writeback
//   l_mix[n, i, d]  = sum_{j=0..3} M[n, i, j] * lanes_mid[n, j, d]
//   l_next[n, i, d] = (1 - gamma[n, i]) * l_mix[n, i, d]
//                   + gamma[n, i] * h_sync[n, d]
//                   + beta_m[n, i] * d_moe[n, d]
// =============================================================================

template <typename T, typename T4>
inline void mhc_mix_writeback_vec4_impl(
    device const T* lanes_mid,
    device const float* m_mat,
    device const T* h_sync,
    device const T* d_moe,
    device const float* gamma,
    device const float* beta_m,
    device T* l_next,
    uint N,
    uint D,
    uint2 gid
) {
    const uint n4 = D >> 2;
    const uint v = gid.x;
    const uint n = gid.y;
    if (n >= N || v >= n4) return;

    device const float4* m4 = reinterpret_cast<device const float4*>(m_mat + ulong(n) * 16);
    const float4 mr0 = m4[0];
    const float4 mr1 = m4[1];
    const float4 mr2 = m4[2];
    const float4 mr3 = m4[3];

    const float4 g = reinterpret_cast<device const float4*>(gamma)[n];
    const float4 bm = reinterpret_cast<device const float4*>(beta_m)[n];

    const ulong base1 = ulong(n) * n4;
    const ulong base4 = ulong(n) * 4 * n4;

    device const T4* lm4 = reinterpret_cast<device const T4*>(lanes_mid);
    device const T4* hs4 = reinterpret_cast<device const T4*>(h_sync);
    device const T4* dm4 = reinterpret_cast<device const T4*>(d_moe);
    device T4* out4 = reinterpret_cast<device T4*>(l_next);

    const float4 lm0 = float4(lm4[base4 + 0 * n4 + v]);
    const float4 lm1 = float4(lm4[base4 + 1 * n4 + v]);
    const float4 lm2 = float4(lm4[base4 + 2 * n4 + v]);
    const float4 lm3 = float4(lm4[base4 + 3 * n4 + v]);
    const float4 hs = float4(hs4[base1 + v]);
    const float4 dm = float4(dm4[base1 + v]);

    const float4 mix0 = fma(float4(mr0.w), lm3, fma(float4(mr0.z), lm2, fma(float4(mr0.y), lm1, float4(mr0.x) * lm0)));
    const float4 mix1 = fma(float4(mr1.w), lm3, fma(float4(mr1.z), lm2, fma(float4(mr1.y), lm1, float4(mr1.x) * lm0)));
    const float4 mix2 = fma(float4(mr2.w), lm3, fma(float4(mr2.z), lm2, fma(float4(mr2.y), lm1, float4(mr2.x) * lm0)));
    const float4 mix3 = fma(float4(mr3.w), lm3, fma(float4(mr3.z), lm2, fma(float4(mr3.y), lm1, float4(mr3.x) * lm0)));

    out4[base4 + 0 * n4 + v] = T4(fma(float4(bm.x), dm, fma(float4(g.x), hs, float4(1.0f - g.x) * mix0)));
    out4[base4 + 1 * n4 + v] = T4(fma(float4(bm.y), dm, fma(float4(g.y), hs, float4(1.0f - g.y) * mix1)));
    out4[base4 + 2 * n4 + v] = T4(fma(float4(bm.z), dm, fma(float4(g.z), hs, float4(1.0f - g.z) * mix2)));
    out4[base4 + 3 * n4 + v] = T4(fma(float4(bm.w), dm, fma(float4(g.w), hs, float4(1.0f - g.w) * mix3)));
}

template <typename T>
inline void mhc_mix_writeback_scalar_impl(
    device const T* lanes_mid,
    device const float* m_mat,
    device const T* h_sync,
    device const T* d_moe,
    device const float* gamma,
    device const float* beta_m,
    device T* l_next,
    uint N,
    uint D,
    uint2 gid
) {
    const uint d = gid.x;
    const uint n = gid.y;
    if (n >= N || d >= D) return;

    device const float4* m4 = reinterpret_cast<device const float4*>(m_mat + ulong(n) * 16);
    const float4 mr0 = m4[0];
    const float4 mr1 = m4[1];
    const float4 mr2 = m4[2];
    const float4 mr3 = m4[3];

    const float4 g = reinterpret_cast<device const float4*>(gamma)[n];
    const float4 bm = reinterpret_cast<device const float4*>(beta_m)[n];

    const ulong base1 = ulong(n) * D;
    const ulong base4 = ulong(n) * 4 * D;

    const float lm0 = float(lanes_mid[base4 + 0 * D + d]);
    const float lm1 = float(lanes_mid[base4 + 1 * D + d]);
    const float lm2 = float(lanes_mid[base4 + 2 * D + d]);
    const float lm3 = float(lanes_mid[base4 + 3 * D + d]);
    const float hs = float(h_sync[base1 + d]);
    const float dm = float(d_moe[base1 + d]);

    const float mix0 = mr0.x * lm0 + mr0.y * lm1 + mr0.z * lm2 + mr0.w * lm3;
    const float mix1 = mr1.x * lm0 + mr1.y * lm1 + mr1.z * lm2 + mr1.w * lm3;
    const float mix2 = mr2.x * lm0 + mr2.y * lm1 + mr2.z * lm2 + mr2.w * lm3;
    const float mix3 = mr3.x * lm0 + mr3.y * lm1 + mr3.z * lm2 + mr3.w * lm3;

    l_next[base4 + 0 * D + d] = T((1.0f - g.x) * mix0 + g.x * hs + bm.x * dm);
    l_next[base4 + 1 * D + d] = T((1.0f - g.y) * mix1 + g.y * hs + bm.y * dm);
    l_next[base4 + 2 * D + d] = T((1.0f - g.z) * mix2 + g.z * hs + bm.z * dm);
    l_next[base4 + 3 * D + d] = T((1.0f - g.w) * mix3 + g.w * hs + bm.w * dm);
}

#define DEFINE_MHC_KERNELS(SUFFIX, T, T4)                                              \
kernel void mhc_scatter_combine_vec4_##SUFFIX(                                         \
    device const T* lanes [[buffer(0)]],                                               \
    device const T* d_attn [[buffer(1)]],                                              \
    device const float* beta_a [[buffer(2)]],                                          \
    device const float* alpha_m [[buffer(3)]],                                         \
    device T* lanes_mid [[buffer(4)]],                                                 \
    device T* u_m [[buffer(5)]],                                                       \
    constant uint& N [[buffer(6)]],                                                    \
    constant uint& D [[buffer(7)]],                                                    \
    uint2 gid [[thread_position_in_grid]]                                              \
) {                                                                                    \
    mhc_scatter_combine_vec4_impl<T, T4>(                                              \
        lanes, d_attn, beta_a, alpha_m, lanes_mid, u_m, N, D, gid                      \
    );                                                                                 \
}                                                                                      \
kernel void mhc_scatter_combine_scalar_##SUFFIX(                                       \
    device const T* lanes [[buffer(0)]],                                               \
    device const T* d_attn [[buffer(1)]],                                              \
    device const float* beta_a [[buffer(2)]],                                          \
    device const float* alpha_m [[buffer(3)]],                                         \
    device T* lanes_mid [[buffer(4)]],                                                 \
    device T* u_m [[buffer(5)]],                                                       \
    constant uint& N [[buffer(6)]],                                                    \
    constant uint& D [[buffer(7)]],                                                    \
    uint2 gid [[thread_position_in_grid]]                                              \
) {                                                                                    \
    mhc_scatter_combine_scalar_impl<T>(                                                \
        lanes, d_attn, beta_a, alpha_m, lanes_mid, u_m, N, D, gid                      \
    );                                                                                 \
}                                                                                      \
kernel void mhc_mix_writeback_vec4_##SUFFIX(                                           \
    device const T* lanes_mid [[buffer(0)]],                                           \
    device const float* m_mat [[buffer(1)]],                                           \
    device const T* h_sync [[buffer(2)]],                                              \
    device const T* d_moe [[buffer(3)]],                                               \
    device const float* gamma [[buffer(4)]],                                           \
    device const float* beta_m [[buffer(5)]],                                          \
    device T* l_next [[buffer(6)]],                                                    \
    constant uint& N [[buffer(7)]],                                                    \
    constant uint& D [[buffer(8)]],                                                    \
    uint2 gid [[thread_position_in_grid]]                                              \
) {                                                                                    \
    mhc_mix_writeback_vec4_impl<T, T4>(                                                \
        lanes_mid, m_mat, h_sync, d_moe, gamma, beta_m, l_next, N, D, gid              \
    );                                                                                 \
}                                                                                      \
kernel void mhc_mix_writeback_scalar_##SUFFIX(                                         \
    device const T* lanes_mid [[buffer(0)]],                                           \
    device const float* m_mat [[buffer(1)]],                                           \
    device const T* h_sync [[buffer(2)]],                                              \
    device const T* d_moe [[buffer(3)]],                                               \
    device const float* gamma [[buffer(4)]],                                           \
    device const float* beta_m [[buffer(5)]],                                          \
    device T* l_next [[buffer(6)]],                                                    \
    constant uint& N [[buffer(7)]],                                                    \
    constant uint& D [[buffer(8)]],                                                    \
    uint2 gid [[thread_position_in_grid]]                                              \
) {                                                                                    \
    mhc_mix_writeback_scalar_impl<T>(                                                  \
        lanes_mid, m_mat, h_sync, d_moe, gamma, beta_m, l_next, N, D, gid              \
    );                                                                                 \
}

DEFINE_MHC_KERNELS(f32, float, float4)
DEFINE_MHC_KERNELS(f16, half, half4)
DEFINE_MHC_KERNELS(bf16, bfloat, bfloat4)

// =============================================================================
// Op 4: Zero-SMEM 2-Stage SIMD-Group Micro-MoE SwiGLU Decode
//   Trapdoor24 fast path: D == 512 (4x vec4 / 32-lane SG), F_e == 256 (2x vec4 / SG)
// =============================================================================

template <typename ZT, typename Z4, typename WT, typename W4>
inline void moe_stage1_fast512_impl(
    device const ZT* z,
    device const long* idx,
    device const float* weights,
    device const WT* sh_gate,
    device const WT* sh_up,
    device const WT* r_gate,
    device const WT* r_up,
    device float* act,
    uint N,
    uint F_e,
    uint K,
    uint2 tgp,
    uint sg,
    uint lane
) {
    constexpr uint D = 512;
    const uint kp1 = K + 1;
    const uint slot_tok = tgp.y;
    const uint tok = slot_tok / kp1;
    const uint slot = slot_tok % kp1;
    if (tok >= N) return;

    const uint f0 = (tgp.x * SG_PER_TG + sg) * 2;
    if (f0 >= F_e) return;
    const uint f1 = f0 + 1;

    device const WT* wg_base;
    device const WT* wu_base;
    float scale;
    if (slot == 0) {
        wg_base = sh_gate;
        wu_base = sh_up;
        scale = 1.0f;
    } else {
        const uint rk = tok * K + (slot - 1);
        const long e = idx[rk];
        const ulong expert_off = ulong(e) * ulong(F_e) * ulong(D);
        wg_base = r_gate + expert_off;
        wu_base = r_up + expert_off;
        scale = weights[rk];
    }

    // Load z[tok, 0..511] once into 4 float4 registers (100% coalesced across 32 lanes)
    device const Z4* zv = reinterpret_cast<device const Z4*>(z + ulong(tok) * D);
    const float4 z0 = float4(zv[lane]);
    const float4 z1 = float4(zv[lane + 32]);
    const float4 z2 = float4(zv[lane + 64]);
    const float4 z3 = float4(zv[lane + 96]);

    // Row f0: gate + up
    device const W4* wg0 = reinterpret_cast<device const W4*>(wg_base + ulong(f0) * D);
    device const W4* wu0 = reinterpret_cast<device const W4*>(wu_base + ulong(f0) * D);
    float4 g0 = float4(wg0[lane]) * z0;
    float4 u0 = float4(wu0[lane]) * z0;
    g0 = fma(float4(wg0[lane + 32]), z1, g0);
    u0 = fma(float4(wu0[lane + 32]), z1, u0);
    g0 = fma(float4(wg0[lane + 64]), z2, g0);
    u0 = fma(float4(wu0[lane + 64]), z2, u0);
    g0 = fma(float4(wg0[lane + 96]), z3, g0);
    u0 = fma(float4(wu0[lane + 96]), z3, u0);

    const float g0_sum = simd_sum((g0.x + g0.y) + (g0.z + g0.w));
    const float u0_sum = simd_sum((u0.x + u0.y) + (u0.z + u0.w));
    const ulong act_base = ulong(slot_tok) * ulong(F_e);
    if (lane == 0) {
        act[act_base + f0] = silu_f32(g0_sum) * u0_sum * scale;
    }

    // Row f1: gate + up (reuses z0..z3 in registers!)
    if (f1 < F_e) {
        device const W4* wg1 = reinterpret_cast<device const W4*>(wg_base + ulong(f1) * D);
        device const W4* wu1 = reinterpret_cast<device const W4*>(wu_base + ulong(f1) * D);
        float4 g1 = float4(wg1[lane]) * z0;
        float4 u1 = float4(wu1[lane]) * z0;
        g1 = fma(float4(wg1[lane + 32]), z1, g1);
        u1 = fma(float4(wu1[lane + 32]), z1, u1);
        g1 = fma(float4(wg1[lane + 64]), z2, g1);
        u1 = fma(float4(wu1[lane + 64]), z2, u1);
        g1 = fma(float4(wg1[lane + 96]), z3, g1);
        u1 = fma(float4(wu1[lane + 96]), z3, u1);

        const float g1_sum = simd_sum((g1.x + g1.y) + (g1.z + g1.w));
        const float u1_sum = simd_sum((u1.x + u1.y) + (u1.z + u1.w));
        if (lane == 0) {
            act[act_base + f1] = silu_f32(g1_sum) * u1_sum * scale;
        }
    }
}

template <typename ZT, typename Z4, typename WT, typename W4>
inline void moe_stage1_generic_impl(
    device const ZT* z,
    device const long* idx,
    device const float* weights,
    device const WT* sh_gate,
    device const WT* sh_up,
    device const WT* r_gate,
    device const WT* r_up,
    device float* act,
    uint N,
    uint D,
    uint F_e,
    uint K,
    uint2 tgp,
    uint sg,
    uint lane
) {
    const uint kp1 = K + 1;
    const uint slot_tok = tgp.y;
    const uint tok = slot_tok / kp1;
    const uint slot = slot_tok % kp1;
    if (tok >= N) return;

    const uint f = tgp.x * SG_PER_TG + sg;
    if (f >= F_e) return;

    device const WT* wg_row;
    device const WT* wu_row;
    float scale;
    if (slot == 0) {
        wg_row = sh_gate + ulong(f) * D;
        wu_row = sh_up + ulong(f) * D;
        scale = 1.0f;
    } else {
        const uint rk = tok * K + (slot - 1);
        const long e = idx[rk];
        const ulong expert_off = (ulong(e) * ulong(F_e) + ulong(f)) * ulong(D);
        wg_row = r_gate + expert_off;
        wu_row = r_up + expert_off;
        scale = weights[rk];
    }

    device const ZT* z_row = z + ulong(tok) * D;
    float g_acc = 0.0f;
    float u_acc = 0.0f;

    if ((D & 3u) == 0u) {
        const uint n4 = D >> 2;
        device const Z4* zv = reinterpret_cast<device const Z4*>(z_row);
        device const W4* wgv = reinterpret_cast<device const W4*>(wg_row);
        device const W4* wuv = reinterpret_cast<device const W4*>(wu_row);
        float4 ga = float4(0.0f);
        float4 ua = float4(0.0f);
        for (uint v = lane; v < n4; v += SIMD_W) {
            const float4 zval = float4(zv[v]);
            ga = fma(float4(wgv[v]), zval, ga);
            ua = fma(float4(wuv[v]), zval, ua);
        }
        g_acc = (ga.x + ga.y) + (ga.z + ga.w);
        u_acc = (ua.x + ua.y) + (ua.z + ua.w);
    } else {
        for (uint c = lane; c < D; c += SIMD_W) {
            const float zval = float(z_row[c]);
            g_acc = fma(float(wg_row[c]), zval, g_acc);
            u_acc = fma(float(wu_row[c]), zval, u_acc);
        }
    }

    const float g_sum = simd_sum(g_acc);
    const float u_sum = simd_sum(u_acc);
    if (lane == 0) {
        act[ulong(slot_tok) * ulong(F_e) + f] = silu_f32(g_sum) * u_sum * scale;
    }
}

template <typename ZT, typename WT, typename W4>
inline void moe_stage2_fast256_impl(
    device const float* act,
    device const long* idx,
    device const WT* sh_down,
    device const WT* r_down,
    device ZT* y,
    uint N,
    uint D,
    uint K,
    uint2 tgp,
    uint sg,
    uint lane
) {
    constexpr uint F_e = 256;
    const uint tok = tgp.y;
    if (tok >= N) return;
    const uint d0 = (tgp.x * SG_PER_TG + sg) * 2;
    if (d0 >= D) return;
    const uint d1 = d0 + 1;
    const bool has_d1 = (d1 < D);

    const uint kp1 = K + 1;
    const ulong act_tok_base = ulong(tok) * ulong(kp1) * ulong(F_e);

    // Shared expert (slot 0)
    device const float4* a0 = reinterpret_cast<device const float4*>(act + act_tok_base);
    const float4 a0_lo = a0[lane];
    const float4 a0_hi = a0[lane + 32];

    device const W4* wd0_0 = reinterpret_cast<device const W4*>(sh_down + ulong(d0) * F_e);
    float4 acc0 = float4(wd0_0[lane]) * a0_lo;
    acc0 = fma(float4(wd0_0[lane + 32]), a0_hi, acc0);

    float4 acc1 = float4(0.0f);
    if (has_d1) {
        device const W4* wd0_1 = reinterpret_cast<device const W4*>(sh_down + ulong(d1) * F_e);
        acc1 = float4(wd0_1[lane]) * a0_lo;
        acc1 = fma(float4(wd0_1[lane + 32]), a0_hi, acc1);
    }

    // Routed experts (slot 1..K)
    const ulong expert_stride = ulong(D) * ulong(F_e);
    for (uint r = 0; r < K; ++r) {
        const long e = idx[tok * K + r];
        device const float4* ar = reinterpret_cast<device const float4*>(act + act_tok_base + ulong(r + 1) * F_e);
        const float4 ar_lo = ar[lane];
        const float4 ar_hi = ar[lane + 32];

        const ulong e_base = ulong(e) * expert_stride;
        device const W4* wdr0 = reinterpret_cast<device const W4*>(r_down + e_base + ulong(d0) * F_e);
        acc0 = fma(float4(wdr0[lane]), ar_lo, acc0);
        acc0 = fma(float4(wdr0[lane + 32]), ar_hi, acc0);

        if (has_d1) {
            device const W4* wdr1 = reinterpret_cast<device const W4*>(r_down + e_base + ulong(d1) * F_e);
            acc1 = fma(float4(wdr1[lane]), ar_lo, acc1);
            acc1 = fma(float4(wdr1[lane + 32]), ar_hi, acc1);
        }
    }

    const float total0 = simd_sum((acc0.x + acc0.y) + (acc0.z + acc0.w));
    if (lane == 0) {
        y[ulong(tok) * D + d0] = ZT(total0);
    }
    if (has_d1) {
        const float total1 = simd_sum((acc1.x + acc1.y) + (acc1.z + acc1.w));
        if (lane == 0) {
            y[ulong(tok) * D + d1] = ZT(total1);
        }
    }
}

template <typename ZT, typename WT, typename W4>
inline void moe_stage2_generic_impl(
    device const float* act,
    device const long* idx,
    device const WT* sh_down,
    device const WT* r_down,
    device ZT* y,
    uint N,
    uint D,
    uint F_e,
    uint K,
    uint2 tgp,
    uint sg,
    uint lane
) {
    const uint tok = tgp.y;
    if (tok >= N) return;
    const uint d = tgp.x * SG_PER_TG + sg;
    if (d >= D) return;

    const uint kp1 = K + 1;
    const ulong act_tok_base = ulong(tok) * ulong(kp1) * ulong(F_e);
    const ulong expert_stride = ulong(D) * ulong(F_e);

    float total_lane = 0.0f;
    if ((F_e & 3u) == 0u) {
        const uint n4 = F_e >> 2;
        float4 acc = float4(0.0f);
        device const float4* a0 = reinterpret_cast<device const float4*>(act + act_tok_base);
        device const W4* wd0 = reinterpret_cast<device const W4*>(sh_down + ulong(d) * F_e);
        for (uint v = lane; v < n4; v += SIMD_W) {
            acc = fma(float4(wd0[v]), a0[v], acc);
        }
        for (uint r = 0; r < K; ++r) {
            const long e = idx[tok * K + r];
            device const float4* ar = reinterpret_cast<device const float4*>(act + act_tok_base + ulong(r + 1) * F_e);
            device const W4* wdr = reinterpret_cast<device const W4*>(r_down + ulong(e) * expert_stride + ulong(d) * F_e);
            for (uint v = lane; v < n4; v += SIMD_W) {
                acc = fma(float4(wdr[v]), ar[v], acc);
            }
        }
        total_lane = (acc.x + acc.y) + (acc.z + acc.w);
    } else {
        device const float* a0 = act + act_tok_base;
        device const WT* wd0 = sh_down + ulong(d) * F_e;
        for (uint c = lane; c < F_e; c += SIMD_W) {
            total_lane = fma(float(wd0[c]), a0[c], total_lane);
        }
        for (uint r = 0; r < K; ++r) {
            const long e = idx[tok * K + r];
            device const float* ar = act + act_tok_base + ulong(r + 1) * F_e;
            device const WT* wdr = r_down + ulong(e) * expert_stride + ulong(d) * F_e;
            for (uint c = lane; c < F_e; c += SIMD_W) {
                total_lane = fma(float(wdr[c]), ar[c], total_lane);
            }
        }
    }

    const float total = simd_sum(total_lane);
    if (lane == 0) {
        y[ulong(tok) * D + d] = ZT(total);
    }
}

#define DEFINE_MOE_KERNELS(SUFFIX, ZT, Z4, WT, W4)                                          \
kernel void moe_stage1_fast512_##SUFFIX(                                                    \
    device const ZT* z [[buffer(0)]],                                                       \
    device const long* idx [[buffer(1)]],                                                   \
    device const float* weights [[buffer(2)]],                                              \
    device const WT* sh_gate [[buffer(3)]],                                                 \
    device const WT* sh_up [[buffer(4)]],                                                   \
    device const WT* r_gate [[buffer(5)]],                                                  \
    device const WT* r_up [[buffer(6)]],                                                    \
    device float* act [[buffer(7)]],                                                        \
    constant uint& N [[buffer(8)]],                                                         \
    constant uint& F_e [[buffer(9)]],                                                       \
    constant uint& K [[buffer(10)]],                                                        \
    uint2 tgp [[threadgroup_position_in_grid]],                                             \
    uint sg [[simdgroup_index_in_threadgroup]],                                             \
    uint lane [[thread_index_in_simdgroup]]                                                 \
) {                                                                                         \
    moe_stage1_fast512_impl<ZT, Z4, WT, W4>(                                                \
        z, idx, weights, sh_gate, sh_up, r_gate, r_up, act, N, F_e, K, tgp, sg, lane        \
    );                                                                                      \
}                                                                                           \
kernel void moe_stage1_generic_##SUFFIX(                                                    \
    device const ZT* z [[buffer(0)]],                                                       \
    device const long* idx [[buffer(1)]],                                                   \
    device const float* weights [[buffer(2)]],                                              \
    device const WT* sh_gate [[buffer(3)]],                                                 \
    device const WT* sh_up [[buffer(4)]],                                                   \
    device const WT* r_gate [[buffer(5)]],                                                  \
    device const WT* r_up [[buffer(6)]],                                                    \
    device float* act [[buffer(7)]],                                                        \
    constant uint& N [[buffer(8)]],                                                         \
    constant uint& D [[buffer(9)]],                                                         \
    constant uint& F_e [[buffer(10)]],                                                      \
    constant uint& K [[buffer(11)]],                                                        \
    uint2 tgp [[threadgroup_position_in_grid]],                                             \
    uint sg [[simdgroup_index_in_threadgroup]],                                             \
    uint lane [[thread_index_in_simdgroup]]                                                 \
) {                                                                                         \
    moe_stage1_generic_impl<ZT, Z4, WT, W4>(                                                \
        z, idx, weights, sh_gate, sh_up, r_gate, r_up, act, N, D, F_e, K, tgp, sg, lane     \
    );                                                                                      \
}                                                                                           \
kernel void moe_stage2_fast256_##SUFFIX(                                                    \
    device const float* act [[buffer(0)]],                                                  \
    device const long* idx [[buffer(1)]],                                                   \
    device const WT* sh_down [[buffer(2)]],                                                 \
    device const WT* r_down [[buffer(3)]],                                                  \
    device ZT* y [[buffer(4)]],                                                             \
    constant uint& N [[buffer(5)]],                                                         \
    constant uint& D [[buffer(6)]],                                                         \
    constant uint& K [[buffer(7)]],                                                         \
    uint2 tgp [[threadgroup_position_in_grid]],                                             \
    uint sg [[simdgroup_index_in_threadgroup]],                                             \
    uint lane [[thread_index_in_simdgroup]]                                                 \
) {                                                                                         \
    moe_stage2_fast256_impl<ZT, WT, W4>(                                                    \
        act, idx, sh_down, r_down, y, N, D, K, tgp, sg, lane                                \
    );                                                                                      \
}                                                                                           \
kernel void moe_stage2_generic_##SUFFIX(                                                    \
    device const float* act [[buffer(0)]],                                                  \
    device const long* idx [[buffer(1)]],                                                   \
    device const WT* sh_down [[buffer(2)]],                                                 \
    device const WT* r_down [[buffer(3)]],                                                  \
    device ZT* y [[buffer(4)]],                                                             \
    constant uint& N [[buffer(5)]],                                                         \
    constant uint& D [[buffer(6)]],                                                         \
    constant uint& F_e [[buffer(7)]],                                                       \
    constant uint& K [[buffer(8)]],                                                         \
    uint2 tgp [[threadgroup_position_in_grid]],                                             \
    uint sg [[simdgroup_index_in_threadgroup]],                                             \
    uint lane [[thread_index_in_simdgroup]]                                                 \
) {                                                                                         \
    moe_stage2_generic_impl<ZT, WT, W4>(                                                    \
        act, idx, sh_down, r_down, y, N, D, F_e, K, tgp, sg, lane                           \
    );                                                                                      \
}

DEFINE_MOE_KERNELS(f32, float, float4, float, float4)
DEFINE_MOE_KERNELS(f16, half, half4, half, half4)
DEFINE_MOE_KERNELS(bf16, bfloat, bfloat4, bfloat, bfloat4)
DEFINE_MOE_KERNELS(f16_w32, half, half4, float, float4)
DEFINE_MOE_KERNELS(bf16_w32, bfloat, bfloat4, float, float4)
