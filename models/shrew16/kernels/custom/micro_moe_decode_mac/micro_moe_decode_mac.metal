// Apple Silicon Metal 3 fused micro-MoE SwiGLU decode kernel for Shrew-16M.
//
// Two back-to-back zero-shared-memory, zero-atomic, zero-sync SIMD-group kernels:
//   1. stage1_gate_up_silu: computes act[tok, slot, f] = silu(gate · z) * (up · z) * scale
//      for slot=0 (shared, scale=1.0) and slot=1..K (routed, scale=weights[tok, slot-1]).
//      Fast path (D==384, F_e even): 2 rows/simdgroup, 3x coalesced vec4 loads of z reused
//      across 4 dot products (gate0, up0, gate1, up1), 1-cycle simd_sum reduction.
//   2. stage2_down_reduce: computes y[tok, d] = sum_{slot=0..K} down[slot, d, :] · act[tok, slot, :]
//      with 1 simdgroup per output dim d, 2x coalesced vec4 loads (F_e==256 fast path),
//      single final simd_sum reduction, direct write (zero atomics, zero barriers).
//
// Supports:
//   - FP16  (half z, half weights)            -> peak M3 GPU bandwidth (1.77 MB / call)
//   - FP32  (float z, float weights)          -> exact FP32 parity
//   - Mixed (half z, float weights)           -> zero-copy torch.amp.autocast(mps, fp16)

#include <metal_stdlib>
using namespace metal;

constant uint SIMD_W = 32;
constant uint SG_PER_TG = 4;

inline float silu_f32(float x) {
    return x / (1.0f + exp(-x));
}

// =============================================================================
// Stage 1: Gate + Up + SiLU * scale -> act[N, K+1, F_e] (FP32)
// =============================================================================

// Fast path: D == 384 (exact 3 x vec4 per 32-lane simdgroup), F_e even, 2 rows / simdgroup.
template <typename ZT, typename Z4, typename WT, typename W4>
inline void stage1_fast384_impl(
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
    constexpr uint D = 384;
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

    // Load z[tok, 0..383] once into 3 float4 registers (100% coalesced across 32 lanes)
    device const Z4* zv = reinterpret_cast<device const Z4*>(z + ulong(tok) * D);
    const float4 z0 = float4(zv[lane]);
    const float4 z1 = float4(zv[lane + 32]);
    const float4 z2 = float4(zv[lane + 64]);

    // Row f0: gate + up
    device const W4* wg0 = reinterpret_cast<device const W4*>(wg_base + ulong(f0) * D);
    device const W4* wu0 = reinterpret_cast<device const W4*>(wu_base + ulong(f0) * D);
    float4 g0 = float4(wg0[lane]) * z0;
    float4 u0 = float4(wu0[lane]) * z0;
    g0 = fma(float4(wg0[lane + 32]), z1, g0);
    u0 = fma(float4(wu0[lane + 32]), z1, u0);
    g0 = fma(float4(wg0[lane + 64]), z2, g0);
    u0 = fma(float4(wu0[lane + 64]), z2, u0);

    const float g0_sum = simd_sum((g0.x + g0.y) + (g0.z + g0.w));
    const float u0_sum = simd_sum((u0.x + u0.y) + (u0.z + u0.w));
    const ulong act_base = ulong(slot_tok) * ulong(F_e);
    if (lane == 0) {
        act[act_base + f0] = silu_f32(g0_sum) * u0_sum * scale;
    }

    // Row f1: gate + up (reuses z0, z1, z2 in registers!)
    if (f1 < F_e) {
        device const W4* wg1 = reinterpret_cast<device const W4*>(wg_base + ulong(f1) * D);
        device const W4* wu1 = reinterpret_cast<device const W4*>(wu_base + ulong(f1) * D);
        float4 g1 = float4(wg1[lane]) * z0;
        float4 u1 = float4(wu1[lane]) * z0;
        g1 = fma(float4(wg1[lane + 32]), z1, g1);
        u1 = fma(float4(wu1[lane + 32]), z1, u1);
        g1 = fma(float4(wg1[lane + 64]), z2, g1);
        u1 = fma(float4(wu1[lane + 64]), z2, u1);

        const float g1_sum = simd_sum((g1.x + g1.y) + (g1.z + g1.w));
        const float u1_sum = simd_sum((u1.x + u1.y) + (u1.z + u1.w));
        if (lane == 0) {
            act[act_base + f1] = silu_f32(g1_sum) * u1_sum * scale;
        }
    }
}

// General path: arbitrary D, F_e, K, N (1 row / simdgroup).
template <typename ZT, typename Z4, typename WT, typename W4>
inline void stage1_generic_impl(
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

// =============================================================================
// Stage 2: Down-projection + Expert Reduction -> y[N, D]
// =============================================================================

// Fast path: F_e == 256 (exact 2 x vec4 per 32-lane simdgroup), 2 rows / simdgroup
// (reuses act[tok, slot, :] in registers across d0 and d1).
template <typename ZT, typename WT, typename W4>
inline void stage2_fast256_impl(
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

// General path: arbitrary D, F_e, K, N (1 row / simdgroup).
template <typename ZT, typename WT, typename W4>
inline void stage2_generic_impl(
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

// =============================================================================
// Exported Metal Kernel Entry Points
// =============================================================================

#define DEFINE_MOE_KERNELS(SUFFIX, ZT, Z4, WT, W4)                                      \
kernel void stage1_fast384_##SUFFIX(                                                    \
    device const ZT* z [[buffer(0)]],                                                   \
    device const long* idx [[buffer(1)]],                                               \
    device const float* weights [[buffer(2)]],                                          \
    device const WT* sh_gate [[buffer(3)]],                                             \
    device const WT* sh_up [[buffer(4)]],                                               \
    device const WT* r_gate [[buffer(5)]],                                              \
    device const WT* r_up [[buffer(6)]],                                                \
    device float* act [[buffer(7)]],                                                    \
    constant uint& N [[buffer(8)]],                                                     \
    constant uint& F_e [[buffer(9)]],                                                   \
    constant uint& K [[buffer(10)]],                                                    \
    uint2 tgp [[threadgroup_position_in_grid]],                                         \
    uint sg [[simdgroup_index_in_threadgroup]],                                         \
    uint lane [[thread_index_in_simdgroup]]                                             \
) {                                                                                     \
    stage1_fast384_impl<ZT, Z4, WT, W4>(                                                \
        z, idx, weights, sh_gate, sh_up, r_gate, r_up, act, N, F_e, K, tgp, sg, lane    \
    );                                                                                  \
}                                                                                       \
kernel void stage1_generic_##SUFFIX(                                                    \
    device const ZT* z [[buffer(0)]],                                                   \
    device const long* idx [[buffer(1)]],                                               \
    device const float* weights [[buffer(2)]],                                          \
    device const WT* sh_gate [[buffer(3)]],                                             \
    device const WT* sh_up [[buffer(4)]],                                               \
    device const WT* r_gate [[buffer(5)]],                                              \
    device const WT* r_up [[buffer(6)]],                                                \
    device float* act [[buffer(7)]],                                                    \
    constant uint& N [[buffer(8)]],                                                     \
    constant uint& D [[buffer(9)]],                                                     \
    constant uint& F_e [[buffer(10)]],                                                  \
    constant uint& K [[buffer(11)]],                                                    \
    uint2 tgp [[threadgroup_position_in_grid]],                                         \
    uint sg [[simdgroup_index_in_threadgroup]],                                         \
    uint lane [[thread_index_in_simdgroup]]                                             \
) {                                                                                     \
    stage1_generic_impl<ZT, Z4, WT, W4>(                                                \
        z, idx, weights, sh_gate, sh_up, r_gate, r_up, act, N, D, F_e, K, tgp, sg, lane \
    );                                                                                  \
}                                                                                       \
kernel void stage2_fast256_##SUFFIX(                                                    \
    device const float* act [[buffer(0)]],                                              \
    device const long* idx [[buffer(1)]],                                               \
    device const WT* sh_down [[buffer(2)]],                                             \
    device const WT* r_down [[buffer(3)]],                                              \
    device ZT* y [[buffer(4)]],                                                         \
    constant uint& N [[buffer(5)]],                                                     \
    constant uint& D [[buffer(6)]],                                                     \
    constant uint& K [[buffer(7)]],                                                     \
    uint2 tgp [[threadgroup_position_in_grid]],                                         \
    uint sg [[simdgroup_index_in_threadgroup]],                                         \
    uint lane [[thread_index_in_simdgroup]]                                             \
) {                                                                                     \
    stage2_fast256_impl<ZT, WT, W4>(                                                    \
        act, idx, sh_down, r_down, y, N, D, K, tgp, sg, lane                            \
    );                                                                                  \
}                                                                                       \
kernel void stage2_generic_##SUFFIX(                                                    \
    device const float* act [[buffer(0)]],                                              \
    device const long* idx [[buffer(1)]],                                               \
    device const WT* sh_down [[buffer(2)]],                                             \
    device const WT* r_down [[buffer(3)]],                                              \
    device ZT* y [[buffer(4)]],                                                         \
    constant uint& N [[buffer(5)]],                                                     \
    constant uint& D [[buffer(6)]],                                                     \
    constant uint& F_e [[buffer(7)]],                                                   \
    constant uint& K [[buffer(8)]],                                                     \
    uint2 tgp [[threadgroup_position_in_grid]],                                         \
    uint sg [[simdgroup_index_in_threadgroup]],                                         \
    uint lane [[thread_index_in_simdgroup]]                                             \
) {                                                                                     \
    stage2_generic_impl<ZT, WT, W4>(                                                    \
        act, idx, sh_down, r_down, y, N, D, F_e, K, tgp, sg, lane                       \
    );                                                                                  \
}

DEFINE_MOE_KERNELS(f16, half, half4, half, half4)
DEFINE_MOE_KERNELS(f32, float, float4, float, float4)
DEFINE_MOE_KERNELS(f16_w32, half, half4, float, float4)
