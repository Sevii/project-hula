// Apple Silicon native CPU extension for Trapdoor Spider (`trapdoor24`) operators:
//   1. sinkhorn_4x4_fwd: Register-only FP32 4x4 Sinkhorn-Knopp
//   2. mhc_scatter_combine_fwd: Fused ARM64 NEON 4-lane scatter + weighted combine
//   3. mhc_mix_writeback_fwd: Fused ARM64 NEON 4x4 lane shuffle + sync anchor + MoE writeback
//   4. moe_decode_fwd: Fused ARM64 NEON Gate+Up+SiLU + 4-row Down-proj + GCD expert parallelism
//      (plus Apple Accelerate AMX BLAS selectable via moe_decode_fwd_mode for benchmarking)

#include <torch/extension.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#endif

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace {

constexpr float SINKHORN_EPS = 1e-8f;

inline float silu_f32(float x) {
    return x / (1.0f + std::exp(-x));
}

// =============================================================================
// Op 1: Register-Only 4x4 Sinkhorn-Knopp Forward (FP32)
// =============================================================================

torch::Tensor sinkhorn_4x4_fwd(const torch::Tensor& logits_in, int64_t iters) {
    TORCH_CHECK(logits_in.device().is_cpu(), "logits must be CPU");
    TORCH_CHECK(logits_in.scalar_type() == torch::kFloat32, "logits must be float32");
    TORCH_CHECK(logits_in.dim() >= 2 && logits_in.size(-1) == 4 && logits_in.size(-2) == 4, "expected [..., 4, 4]");
    TORCH_CHECK(iters >= 1 && iters <= 32, "iters must be in [1, 32]");

    const auto x = logits_in.is_contiguous() ? logits_in : logits_in.contiguous();
    auto out = torch::empty_like(x);
    const int64_t N = x.numel() / 16;
    if (N == 0) return out;

    const float* __restrict__ src = x.data_ptr<float>();
    float* __restrict__ dst = out.data_ptr<float>();

    for (int64_t n = 0; n < N; ++n) {
        const float* s = src + n * 16;
        float* d = dst + n * 16;

        float p[4][4];
        float m = s[0];
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) {
                const float v = s[r * 4 + c];
                p[r][c] = v;
                if (v > m) m = v;
            }
        }
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) {
                p[r][c] = std::exp(p[r][c] - m);
            }
        }

        for (int64_t it = 0; it < iters; ++it) {
            for (int r = 0; r < 4; ++r) {
                const float inv = 1.0f / ((p[r][0] + p[r][1]) + (p[r][2] + p[r][3]) + SINKHORN_EPS);
                p[r][0] *= inv;
                p[r][1] *= inv;
                p[r][2] *= inv;
                p[r][3] *= inv;
            }
            for (int c = 0; c < 4; ++c) {
                const float inv = 1.0f / ((p[0][c] + p[1][c]) + (p[2][c] + p[3][c]) + SINKHORN_EPS);
                p[0][c] *= inv;
                p[1][c] *= inv;
                p[2][c] *= inv;
                p[3][c] *= inv;
            }
        }

        for (int r = 0; r < 4; ++r) {
            d[r * 4 + 0] = p[r][0];
            d[r * 4 + 1] = p[r][1];
            d[r * 4 + 2] = p[r][2];
            d[r * 4 + 3] = p[r][3];
        }
    }
    return out;
}

// =============================================================================
// Op 2: Fused 4-Lane mHC Scatter + Combine (ARM64 NEON FP32)
// =============================================================================

std::vector<torch::Tensor> mhc_scatter_combine_fwd(
    const torch::Tensor& lanes_in,
    const torch::Tensor& d_attn_in,
    const torch::Tensor& beta_a_in,
    const torch::Tensor& alpha_m_in
) {
    const auto lanes = lanes_in.is_contiguous() ? lanes_in : lanes_in.contiguous();
    const auto d_attn = d_attn_in.is_contiguous() ? d_attn_in : d_attn_in.contiguous();
    const auto beta_a = beta_a_in.is_contiguous() ? beta_a_in : beta_a_in.contiguous();
    const auto alpha_m = alpha_m_in.is_contiguous() ? alpha_m_in : alpha_m_in.contiguous();

    const int64_t D = lanes.size(-1);
    const int64_t N = lanes.numel() / (4 * D);

    auto lanes_mid = torch::empty_like(lanes);
    auto u_m = torch::empty_like(d_attn);

    const float* __restrict__ l_ptr = lanes.data_ptr<float>();
    const float* __restrict__ da_ptr = d_attn.data_ptr<float>();
    const float* __restrict__ ba_ptr = beta_a.data_ptr<float>();
    const float* __restrict__ am_ptr = alpha_m.data_ptr<float>();
    float* __restrict__ lm_ptr = lanes_mid.data_ptr<float>();
    float* __restrict__ um_ptr = u_m.data_ptr<float>();

    for (int64_t n = 0; n < N; ++n) {
        const float ba0 = ba_ptr[n * 4 + 0];
        const float ba1 = ba_ptr[n * 4 + 1];
        const float ba2 = ba_ptr[n * 4 + 2];
        const float ba3 = ba_ptr[n * 4 + 3];
        const float am0 = am_ptr[n * 4 + 0];
        const float am1 = am_ptr[n * 4 + 1];
        const float am2 = am_ptr[n * 4 + 2];
        const float am3 = am_ptr[n * 4 + 3];

        const float* l0 = l_ptr + (n * 4 + 0) * D;
        const float* l1 = l_ptr + (n * 4 + 1) * D;
        const float* l2 = l_ptr + (n * 4 + 2) * D;
        const float* l3 = l_ptr + (n * 4 + 3) * D;
        const float* da = da_ptr + n * D;

        float* m0 = lm_ptr + (n * 4 + 0) * D;
        float* m1 = lm_ptr + (n * 4 + 1) * D;
        float* m2 = lm_ptr + (n * 4 + 2) * D;
        float* m3 = lm_ptr + (n * 4 + 3) * D;
        float* um = um_ptr + n * D;

        int64_t d = 0;
#if defined(__aarch64__) || defined(__ARM_NEON)
        const float32x4_t vba0 = vdupq_n_f32(ba0);
        const float32x4_t vba1 = vdupq_n_f32(ba1);
        const float32x4_t vba2 = vdupq_n_f32(ba2);
        const float32x4_t vba3 = vdupq_n_f32(ba3);
        const float32x4_t vam0 = vdupq_n_f32(am0);
        const float32x4_t vam1 = vdupq_n_f32(am1);
        const float32x4_t vam2 = vdupq_n_f32(am2);
        const float32x4_t vam3 = vdupq_n_f32(am3);

        for (; d + 3 < D; d += 4) {
            const float32x4_t vda = vld1q_f32(da + d);
            const float32x4_t vm0 = vfmaq_f32(vld1q_f32(l0 + d), vba0, vda);
            const float32x4_t vm1 = vfmaq_f32(vld1q_f32(l1 + d), vba1, vda);
            const float32x4_t vm2 = vfmaq_f32(vld1q_f32(l2 + d), vba2, vda);
            const float32x4_t vm3 = vfmaq_f32(vld1q_f32(l3 + d), vba3, vda);

            vst1q_f32(m0 + d, vm0);
            vst1q_f32(m1 + d, vm1);
            vst1q_f32(m2 + d, vm2);
            vst1q_f32(m3 + d, vm3);

            float32x4_t vum = vmulq_f32(vam0, vm0);
            vum = vfmaq_f32(vum, vam1, vm1);
            vum = vfmaq_f32(vum, vam2, vm2);
            vum = vfmaq_f32(vum, vam3, vm3);
            vst1q_f32(um + d, vum);
        }
#endif
        for (; d < D; ++d) {
            const float vda = da[d];
            const float vm0 = l0[d] + ba0 * vda;
            const float vm1 = l1[d] + ba1 * vda;
            const float vm2 = l2[d] + ba2 * vda;
            const float vm3 = l3[d] + ba3 * vda;
            m0[d] = vm0;
            m1[d] = vm1;
            m2[d] = vm2;
            m3[d] = vm3;
            um[d] = am0 * vm0 + am1 * vm1 + am2 * vm2 + am3 * vm3;
        }
    }
    return {lanes_mid, u_m};
}

// =============================================================================
// Op 3: Fused 4-Lane mHC Mix + Sync Anchor + MoE Writeback (ARM64 NEON FP32)
// =============================================================================

torch::Tensor mhc_mix_writeback_fwd(
    const torch::Tensor& lanes_mid_in,
    const torch::Tensor& m_mat_in,
    const torch::Tensor& h_sync_in,
    const torch::Tensor& d_moe_in,
    const torch::Tensor& gamma_in,
    const torch::Tensor& beta_m_in
) {
    const auto lanes_mid = lanes_mid_in.is_contiguous() ? lanes_mid_in : lanes_mid_in.contiguous();
    const auto m_mat = m_mat_in.is_contiguous() ? m_mat_in : m_mat_in.contiguous();
    const auto h_sync = h_sync_in.is_contiguous() ? h_sync_in : h_sync_in.contiguous();
    const auto d_moe = d_moe_in.is_contiguous() ? d_moe_in : d_moe_in.contiguous();
    const auto gamma = gamma_in.is_contiguous() ? gamma_in : gamma_in.contiguous();
    const auto beta_m = beta_m_in.is_contiguous() ? beta_m_in : beta_m_in.contiguous();

    const int64_t D = lanes_mid.size(-1);
    const int64_t N = lanes_mid.numel() / (4 * D);

    auto l_next = torch::empty_like(lanes_mid);

    const float* __restrict__ lm_ptr = lanes_mid.data_ptr<float>();
    const float* __restrict__ m_ptr = m_mat.data_ptr<float>();
    const float* __restrict__ hs_ptr = h_sync.data_ptr<float>();
    const float* __restrict__ dm_ptr = d_moe.data_ptr<float>();
    const float* __restrict__ g_ptr = gamma.data_ptr<float>();
    const float* __restrict__ bm_ptr = beta_m.data_ptr<float>();
    float* __restrict__ out_ptr = l_next.data_ptr<float>();

    for (int64_t n = 0; n < N; ++n) {
        const float* M = m_ptr + n * 16;
        const float g0 = g_ptr[n * 4 + 0], g1 = g_ptr[n * 4 + 1], g2 = g_ptr[n * 4 + 2], g3 = g_ptr[n * 4 + 3];
        const float om0 = 1.0f - g0, om1 = 1.0f - g1, om2 = 1.0f - g2, om3 = 1.0f - g3;
        const float bm0 = bm_ptr[n * 4 + 0], bm1 = bm_ptr[n * 4 + 1], bm2 = bm_ptr[n * 4 + 2], bm3 = bm_ptr[n * 4 + 3];

        const float* lm0 = lm_ptr + (n * 4 + 0) * D;
        const float* lm1 = lm_ptr + (n * 4 + 1) * D;
        const float* lm2 = lm_ptr + (n * 4 + 2) * D;
        const float* lm3 = lm_ptr + (n * 4 + 3) * D;
        const float* hs = hs_ptr + n * D;
        const float* dm = dm_ptr + n * D;

        float* o0 = out_ptr + (n * 4 + 0) * D;
        float* o1 = out_ptr + (n * 4 + 1) * D;
        float* o2 = out_ptr + (n * 4 + 2) * D;
        float* o3 = out_ptr + (n * 4 + 3) * D;

        int64_t d = 0;
#if defined(__aarch64__) || defined(__ARM_NEON)
        // Pre-scale M[i][j] by (1 - gamma[i]) to save 4 multiplies per vec4!
        const float32x4_t w00 = vdupq_n_f32(om0 * M[0]),  w01 = vdupq_n_f32(om0 * M[1]),  w02 = vdupq_n_f32(om0 * M[2]),  w03 = vdupq_n_f32(om0 * M[3]);
        const float32x4_t w10 = vdupq_n_f32(om1 * M[4]),  w11 = vdupq_n_f32(om1 * M[5]),  w12 = vdupq_n_f32(om1 * M[6]),  w13 = vdupq_n_f32(om1 * M[7]);
        const float32x4_t w20 = vdupq_n_f32(om2 * M[8]),  w21 = vdupq_n_f32(om2 * M[9]),  w22 = vdupq_n_f32(om2 * M[10]), w23 = vdupq_n_f32(om2 * M[11]);
        const float32x4_t w30 = vdupq_n_f32(om3 * M[12]), w31 = vdupq_n_f32(om3 * M[13]), w32 = vdupq_n_f32(om3 * M[14]), w33 = vdupq_n_f32(om3 * M[15]);

        const float32x4_t vg0 = vdupq_n_f32(g0), vg1 = vdupq_n_f32(g1), vg2 = vdupq_n_f32(g2), vg3 = vdupq_n_f32(g3);
        const float32x4_t vbm0 = vdupq_n_f32(bm0), vbm1 = vdupq_n_f32(bm1), vbm2 = vdupq_n_f32(bm2), vbm3 = vdupq_n_f32(bm3);

        for (; d + 3 < D; d += 4) {
            const float32x4_t v0 = vld1q_f32(lm0 + d);
            const float32x4_t v1 = vld1q_f32(lm1 + d);
            const float32x4_t v2 = vld1q_f32(lm2 + d);
            const float32x4_t v3 = vld1q_f32(lm3 + d);
            const float32x4_t vhs = vld1q_f32(hs + d);
            const float32x4_t vdm = vld1q_f32(dm + d);

            float32x4_t r0 = vfmaq_f32(vmulq_f32(vg0, vhs), vbm0, vdm);
            r0 = vfmaq_f32(r0, w00, v0); r0 = vfmaq_f32(r0, w01, v1); r0 = vfmaq_f32(r0, w02, v2); r0 = vfmaq_f32(r0, w03, v3);
            vst1q_f32(o0 + d, r0);

            float32x4_t r1 = vfmaq_f32(vmulq_f32(vg1, vhs), vbm1, vdm);
            r1 = vfmaq_f32(r1, w10, v0); r1 = vfmaq_f32(r1, w11, v1); r1 = vfmaq_f32(r1, w12, v2); r1 = vfmaq_f32(r1, w13, v3);
            vst1q_f32(o1 + d, r1);

            float32x4_t r2 = vfmaq_f32(vmulq_f32(vg2, vhs), vbm2, vdm);
            r2 = vfmaq_f32(r2, w20, v0); r2 = vfmaq_f32(r2, w21, v1); r2 = vfmaq_f32(r2, w22, v2); r2 = vfmaq_f32(r2, w23, v3);
            vst1q_f32(o2 + d, r2);

            float32x4_t r3 = vfmaq_f32(vmulq_f32(vg3, vhs), vbm3, vdm);
            r3 = vfmaq_f32(r3, w30, v0); r3 = vfmaq_f32(r3, w31, v1); r3 = vfmaq_f32(r3, w32, v2); r3 = vfmaq_f32(r3, w33, v3);
            vst1q_f32(o3 + d, r3);
        }
#endif
        for (; d < D; ++d) {
            const float v0 = lm0[d], v1 = lm1[d], v2 = lm2[d], v3 = lm3[d];
            const float vhs = hs[d], vdm = dm[d];
            o0[d] = om0 * (M[0] * v0 + M[1] * v1 + M[2] * v2 + M[3] * v3) + g0 * vhs + bm0 * vdm;
            o1[d] = om1 * (M[4] * v0 + M[5] * v1 + M[6] * v2 + M[7] * v3) + g1 * vhs + bm1 * vdm;
            o2[d] = om2 * (M[8] * v0 + M[9] * v1 + M[10] * v2 + M[11] * v3) + g2 * vhs + bm2 * vdm;
            o3[d] = om3 * (M[12] * v0 + M[13] * v1 + M[14] * v2 + M[15] * v3) + g3 * vhs + bm3 * vdm;
        }
    }
    return l_next;
}

// =============================================================================
// Op 4: Micro-MoE SwiGLU Decode (ARM64 NEON + GCD / Accelerate AMX)
// =============================================================================

#if defined(__aarch64__) || defined(__ARM_NEON)

inline void neon_gate_up_silu(
    const float* __restrict__ z,
    const float* __restrict__ wg,
    const float* __restrict__ wu,
    float* __restrict__ act,
    int64_t F_e,
    int64_t D,
    float scale
) {
    const int64_t d_vec = D & ~int64_t(7);
    int64_t f = 0;
    for (; f + 1 < F_e; f += 2) {
        const float* wg0 = wg + f * D;
        const float* wg1 = wg0 + D;
        const float* wu0 = wu + f * D;
        const float* wu1 = wu0 + D;

        float32x4_t g0_a = vdupq_n_f32(0.0f), g0_b = vdupq_n_f32(0.0f);
        float32x4_t g1_a = vdupq_n_f32(0.0f), g1_b = vdupq_n_f32(0.0f);
        float32x4_t u0_a = vdupq_n_f32(0.0f), u0_b = vdupq_n_f32(0.0f);
        float32x4_t u1_a = vdupq_n_f32(0.0f), u1_b = vdupq_n_f32(0.0f);

        for (int64_t c = 0; c < d_vec; c += 8) {
            const float32x4_t zv0 = vld1q_f32(z + c);
            const float32x4_t zv1 = vld1q_f32(z + c + 4);

            g0_a = vfmaq_f32(g0_a, vld1q_f32(wg0 + c), zv0);
            g0_b = vfmaq_f32(g0_b, vld1q_f32(wg0 + c + 4), zv1);
            g1_a = vfmaq_f32(g1_a, vld1q_f32(wg1 + c), zv0);
            g1_b = vfmaq_f32(g1_b, vld1q_f32(wg1 + c + 4), zv1);

            u0_a = vfmaq_f32(u0_a, vld1q_f32(wu0 + c), zv0);
            u0_b = vfmaq_f32(u0_b, vld1q_f32(wu0 + c + 4), zv1);
            u1_a = vfmaq_f32(u1_a, vld1q_f32(wu1 + c), zv0);
            u1_b = vfmaq_f32(u1_b, vld1q_f32(wu1 + c + 4), zv1);
        }

        float g0 = vaddvq_f32(vaddq_f32(g0_a, g0_b));
        float g1 = vaddvq_f32(vaddq_f32(g1_a, g1_b));
        float u0 = vaddvq_f32(vaddq_f32(u0_a, u0_b));
        float u1 = vaddvq_f32(vaddq_f32(u1_a, u1_b));

        for (int64_t c = d_vec; c < D; ++c) {
            const float zv = z[c];
            g0 += wg0[c] * zv;
            g1 += wg1[c] * zv;
            u0 += wu0[c] * zv;
            u1 += wu1[c] * zv;
        }

        act[f] = silu_f32(g0) * u0 * scale;
        act[f + 1] = silu_f32(g1) * u1 * scale;
    }

    for (; f < F_e; ++f) {
        const float* wg0 = wg + f * D;
        const float* wu0 = wu + f * D;
        float32x4_t ga = vdupq_n_f32(0.0f);
        float32x4_t ua = vdupq_n_f32(0.0f);
        int64_t c = 0;
        for (; c + 3 < D; c += 4) {
            const float32x4_t zv = vld1q_f32(z + c);
            ga = vfmaq_f32(ga, vld1q_f32(wg0 + c), zv);
            ua = vfmaq_f32(ua, vld1q_f32(wu0 + c), zv);
        }
        float g = vaddvq_f32(ga);
        float u = vaddvq_f32(ua);
        for (; c < D; ++c) {
            g += wg0[c] * z[c];
            u += wu0[c] * z[c];
        }
        act[f] = silu_f32(g) * u * scale;
    }
}

inline void neon_down_proj(
    const float* __restrict__ act,
    const float* __restrict__ wd,
    float* __restrict__ out,
    int64_t D,
    int64_t F_e
) {
    const int64_t f_vec = F_e & ~int64_t(7);
    int64_t d = 0;
    for (; d + 3 < D; d += 4) {
        const float* w0 = wd + d * F_e;
        const float* w1 = w0 + F_e;
        const float* w2 = w1 + F_e;
        const float* w3 = w2 + F_e;

        float32x4_t a0_a = vdupq_n_f32(0.0f), a0_b = vdupq_n_f32(0.0f);
        float32x4_t a1_a = vdupq_n_f32(0.0f), a1_b = vdupq_n_f32(0.0f);
        float32x4_t a2_a = vdupq_n_f32(0.0f), a2_b = vdupq_n_f32(0.0f);
        float32x4_t a3_a = vdupq_n_f32(0.0f), a3_b = vdupq_n_f32(0.0f);

        for (int64_t c = 0; c < f_vec; c += 8) {
            const float32x4_t av0 = vld1q_f32(act + c);
            const float32x4_t av1 = vld1q_f32(act + c + 4);

            a0_a = vfmaq_f32(a0_a, vld1q_f32(w0 + c), av0);
            a0_b = vfmaq_f32(a0_b, vld1q_f32(w0 + c + 4), av1);
            a1_a = vfmaq_f32(a1_a, vld1q_f32(w1 + c), av0);
            a1_b = vfmaq_f32(a1_b, vld1q_f32(w1 + c + 4), av1);
            a2_a = vfmaq_f32(a2_a, vld1q_f32(w2 + c), av0);
            a2_b = vfmaq_f32(a2_b, vld1q_f32(w2 + c + 4), av1);
            a3_a = vfmaq_f32(a3_a, vld1q_f32(w3 + c), av0);
            a3_b = vfmaq_f32(a3_b, vld1q_f32(w3 + c + 4), av1);
        }

        float s0 = vaddvq_f32(vaddq_f32(a0_a, a0_b));
        float s1 = vaddvq_f32(vaddq_f32(a1_a, a1_b));
        float s2 = vaddvq_f32(vaddq_f32(a2_a, a2_b));
        float s3 = vaddvq_f32(vaddq_f32(a3_a, a3_b));

        for (int64_t c = f_vec; c < F_e; ++c) {
            const float av = act[c];
            s0 += w0[c] * av;
            s1 += w1[c] * av;
            s2 += w2[c] * av;
            s3 += w3[c] * av;
        }

        out[d] = s0;
        out[d + 1] = s1;
        out[d + 2] = s2;
        out[d + 3] = s3;
    }

    for (; d < D; ++d) {
        const float* w0 = wd + d * F_e;
        float32x4_t acc = vdupq_n_f32(0.0f);
        int64_t c = 0;
        for (; c + 3 < F_e; c += 4) {
            acc = vfmaq_f32(acc, vld1q_f32(w0 + c), vld1q_f32(act + c));
        }
        float s = vaddvq_f32(acc);
        for (; c < F_e; ++c) {
            s += w0[c] * act[c];
        }
        out[d] = s;
    }
}

#endif  // __aarch64__ || __ARM_NEON

inline void run_one_expert_accelerate(
    const float* __restrict__ z,
    const float* __restrict__ wg,
    const float* __restrict__ wu,
    const float* __restrict__ wd,
    float* __restrict__ out,
    int64_t D,
    int64_t F_e,
    float scale,
    float beta
) {
    float stack_g[1024];
    float stack_u[1024];
    std::vector<float> heap_g, heap_u;
    float* g_buf = stack_g;
    float* u_buf = stack_u;
    if (F_e > 1024) {
        heap_g.resize(static_cast<size_t>(F_e));
        heap_u.resize(static_cast<size_t>(F_e));
        g_buf = heap_g.data();
        u_buf = heap_u.data();
    }

#ifdef __APPLE__
    cblas_sgemv(
        CblasRowMajor, CblasNoTrans,
        static_cast<int>(F_e), static_cast<int>(D),
        1.0f, wg, static_cast<int>(D), z, 1,
        0.0f, g_buf, 1
    );
    cblas_sgemv(
        CblasRowMajor, CblasNoTrans,
        static_cast<int>(F_e), static_cast<int>(D),
        1.0f, wu, static_cast<int>(D), z, 1,
        0.0f, u_buf, 1
    );
    for (int64_t f = 0; f < F_e; ++f) {
        g_buf[f] = silu_f32(g_buf[f]) * u_buf[f] * scale;
    }
    cblas_sgemv(
        CblasRowMajor, CblasNoTrans,
        static_cast<int>(D), static_cast<int>(F_e),
        1.0f, wd, static_cast<int>(F_e), g_buf, 1,
        beta, out, 1
    );
#else
    for (int64_t f = 0; f < F_e; ++f) {
        float g = 0.0f, u = 0.0f;
        const float* wgr = wg + f * D;
        const float* wur = wu + f * D;
        for (int64_t c = 0; c < D; ++c) {
            g += wgr[c] * z[c];
            u += wur[c] * z[c];
        }
        g_buf[f] = silu_f32(g) * u * scale;
    }
    for (int64_t d = 0; d < D; ++d) {
        float s = (beta == 0.0f) ? 0.0f : out[d] * beta;
        const float* wdr = wd + d * F_e;
        for (int64_t f = 0; f < F_e; ++f) {
            s += wdr[f] * g_buf[f];
        }
        out[d] = s;
    }
#endif
}

inline void run_one_expert_neon(
    const float* __restrict__ z,
    const float* __restrict__ wg,
    const float* __restrict__ wu,
    const float* __restrict__ wd,
    float* __restrict__ out,
    int64_t D,
    int64_t F_e,
    float scale
) {
    float stack_act[1024];
    std::vector<float> heap_act;
    float* act = stack_act;
    if (F_e > 1024) {
        heap_act.resize(static_cast<size_t>(F_e));
        act = heap_act.data();
    }
#if defined(__aarch64__) || defined(__ARM_NEON)
    neon_gate_up_silu(z, wg, wu, act, F_e, D, scale);
    neon_down_proj(act, wd, out, D, F_e);
#else
    run_one_expert_accelerate(z, wg, wu, wd, out, D, F_e, scale, 0.0f);
#endif
}

// mode:
//   0 = Accelerate cblas_sgemv sequential (AMX)
//   1 = Accelerate cblas_sgemv + GCD parallel over experts
//   2 = ARM64 NEON fused + GCD parallel over experts
//   3 = ARM64 NEON fused sequential
torch::Tensor moe_decode_fwd_mode(
    const torch::Tensor& z_in,
    const torch::Tensor& idx_in,
    const torch::Tensor& weights_in,
    const torch::Tensor& sh_gate_in,
    const torch::Tensor& sh_up_in,
    const torch::Tensor& sh_down_in,
    const torch::Tensor& r_gate_in,
    const torch::Tensor& r_up_in,
    const torch::Tensor& r_down_in,
    int64_t mode
) {
    const auto z = z_in.contiguous();
    const auto idx = idx_in.contiguous();
    const auto weights = weights_in.contiguous();
    const auto sh_gate = sh_gate_in.contiguous();
    const auto sh_up = sh_up_in.contiguous();
    const auto sh_down = sh_down_in.contiguous();
    const auto r_gate = r_gate_in.contiguous();
    const auto r_up = r_up_in.contiguous();
    const auto r_down = r_down_in.contiguous();

    const int64_t N = z.size(0);
    const int64_t D = z.size(1);
    const int64_t K = idx.size(1);
    const int64_t F_e = sh_gate.size(0);
    const int64_t expert_stride = F_e * D;

    auto y = torch::empty({N, D}, z.options());

    const float* z_ptr = z.data_ptr<float>();
    const int64_t* idx_ptr = idx.data_ptr<int64_t>();
    const float* w_ptr = weights.data_ptr<float>();
    const float* sh_g_ptr = sh_gate.data_ptr<float>();
    const float* sh_u_ptr = sh_up.data_ptr<float>();
    const float* sh_d_ptr = sh_down.data_ptr<float>();
    const float* r_g_ptr = r_gate.data_ptr<float>();
    const float* r_u_ptr = r_up.data_ptr<float>();
    const float* r_d_ptr = r_down.data_ptr<float>();
    float* y_ptr = y.data_ptr<float>();

    const bool use_gcd = (mode == 1 || mode == 2) && (D * F_e >= 32768);
    const int64_t kp1 = K + 1;

    if (mode == 0 || (!use_gcd && mode == 1)) {
        for (int64_t t = 0; t < N; ++t) {
            const float* zt = z_ptr + t * D;
            float* yt = y_ptr + t * D;
            run_one_expert_accelerate(zt, sh_g_ptr, sh_u_ptr, sh_d_ptr, yt, D, F_e, 1.0f, 0.0f);
            for (int64_t r = 0; r < K; ++r) {
                const int64_t e = idx_ptr[t * K + r];
                const float sc = w_ptr[t * K + r];
                run_one_expert_accelerate(
                    zt,
                    r_g_ptr + e * expert_stride,
                    r_u_ptr + e * expert_stride,
                    r_d_ptr + e * expert_stride,
                    yt, D, F_e, sc, 1.0f
                );
            }
        }
        return y;
    }

    if (!use_gcd) {
        float stack_partial[1024];
        std::vector<float> heap_partial;
        float* tmp = stack_partial;
        if (D > 1024) {
            heap_partial.resize(static_cast<size_t>(D));
            tmp = heap_partial.data();
        }
        for (int64_t t = 0; t < N; ++t) {
            const float* zt = z_ptr + t * D;
            float* yt = y_ptr + t * D;
            run_one_expert_neon(zt, sh_g_ptr, sh_u_ptr, sh_d_ptr, yt, D, F_e, 1.0f);
            for (int64_t r = 0; r < K; ++r) {
                const int64_t e = idx_ptr[t * K + r];
                const float sc = w_ptr[t * K + r];
                run_one_expert_neon(
                    zt,
                    r_g_ptr + e * expert_stride,
                    r_u_ptr + e * expert_stride,
                    r_d_ptr + e * expert_stride,
                    tmp, D, F_e, sc
                );
                for (int64_t d = 0; d < D; ++d) {
                    yt[d] += tmp[d];
                }
            }
        }
        return y;
    }

#ifdef __APPLE__
    const int64_t total_jobs = N * kp1;
    float stack_partials[8 * 4 * 512];
    std::vector<float> heap_partials;
    float* partials = stack_partials;
    if (total_jobs * D > static_cast<int64_t>(sizeof(stack_partials) / sizeof(float))) {
        heap_partials.resize(static_cast<size_t>(total_jobs * D));
        partials = heap_partials.data();
    }

    const bool use_neon = (mode == 2);
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply(static_cast<size_t>(total_jobs), q, ^(size_t job) {
        const int64_t t = static_cast<int64_t>(job) / kp1;
        const int64_t slot = static_cast<int64_t>(job) % kp1;
        const float* zt = z_ptr + t * D;
        float* out = partials + static_cast<int64_t>(job) * D;
        const float* wg;
        const float* wu;
        const float* wd;
        float sc;
        if (slot == 0) {
            wg = sh_g_ptr;
            wu = sh_u_ptr;
            wd = sh_d_ptr;
            sc = 1.0f;
        } else {
            const int64_t rk = t * K + (slot - 1);
            const int64_t e = idx_ptr[rk];
            const int64_t off = e * expert_stride;
            wg = r_g_ptr + off;
            wu = r_u_ptr + off;
            wd = r_d_ptr + off;
            sc = w_ptr[rk];
        }
        if (use_neon) {
            run_one_expert_neon(zt, wg, wu, wd, out, D, F_e, sc);
        } else {
            run_one_expert_accelerate(zt, wg, wu, wd, out, D, F_e, sc, 0.0f);
        }
    });

    for (int64_t t = 0; t < N; ++t) {
        float* yt = y_ptr + t * D;
        const float* p0 = partials + (t * kp1) * D;
        std::memcpy(yt, p0, static_cast<size_t>(D) * sizeof(float));
        for (int64_t slot = 1; slot < kp1; ++slot) {
            const float* ps = partials + (t * kp1 + slot) * D;
            int64_t d = 0;
#if defined(__aarch64__) || defined(__ARM_NEON)
            for (; d + 3 < D; d += 4) {
                vst1q_f32(yt + d, vaddq_f32(vld1q_f32(yt + d), vld1q_f32(ps + d)));
            }
#endif
            for (; d < D; ++d) {
                yt[d] += ps[d];
            }
        }
    }
#endif

    return y;
}

torch::Tensor moe_decode_fwd(
    const torch::Tensor& z,
    const torch::Tensor& idx,
    const torch::Tensor& weights,
    const torch::Tensor& sh_gate,
    const torch::Tensor& sh_up,
    const torch::Tensor& sh_down,
    const torch::Tensor& r_gate,
    const torch::Tensor& r_up,
    const torch::Tensor& r_down
) {
    return moe_decode_fwd_mode(z, idx, weights, sh_gate, sh_up, sh_down, r_gate, r_up, r_down, 1);
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("sinkhorn_4x4_fwd", &sinkhorn_4x4_fwd, "4x4 Sinkhorn-Knopp forward (FP32 register-only CPU)");
    m.def("mhc_scatter_combine_fwd", &mhc_scatter_combine_fwd, "Fused 4-lane mHC scatter+combine forward (NEON)");
    m.def("mhc_mix_writeback_fwd", &mhc_mix_writeback_fwd, "Fused 4-lane mHC mix+writeback forward (NEON)");
    m.def("moe_decode_fwd", &moe_decode_fwd, "Trapdoor24 micro-MoE SwiGLU decode forward (NEON + GCD)");
    m.def("moe_decode_fwd_mode", &moe_decode_fwd_mode, "Trapdoor24 micro-MoE decode with explicit mode (0..3)");
}
