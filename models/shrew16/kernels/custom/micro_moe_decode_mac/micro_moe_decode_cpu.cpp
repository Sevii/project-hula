// Apple Silicon native CPU kernel for Shrew-16M micro-MoE SwiGLU decode.
//
// Zero weight copies, zero heap allocations (stack L1-resident scratch for F_e <= 1024),
// combining:
//   - Apple Accelerate BLAS (`cblas_sgemv` on Apple AMX coprocessor)
//   - Hand-unrolled 4-row ARM64 NEON (`vfmaq_f32`) matvec with fused Gate+Up+SiLU
//   - Grand Central Dispatch (`dispatch_apply`) expert-level parallelism across M3 P-cores
//
// Supports arbitrary (N, D, F_e, E, K) for FP32 tensors (and contiguous layout).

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

inline float silu_f32(float x) {
    return x / (1.0f + std::exp(-x));
}

#if defined(__aarch64__) || defined(__ARM_NEON)

// 2-row fused Gate + Up + SiLU * scale using ARM64 NEON 4-way FMA.
// Reads z[0..D-1] ONCE per 2 rows -> computes 4 dot products (g0, u0, g1, u1) simultaneously.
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

// 4-row unrolled ARM64 NEON matvec: y[0..D-1] = wd[D, F_e] · act[0..F_e-1]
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

// Single-expert SwiGLU via Apple Accelerate BLAS (AMX) or NEON.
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
//   2 = ARM64 NEON fused + GCD parallel over experts (default best for M3 P-cores)
//   3 = ARM64 NEON fused sequential
torch::Tensor micro_moe_decode_cpu_impl(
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

    // For tiny shapes (e.g. unit tests with D=64, F_e=32), skip GCD thread wakeup overhead.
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
        // Sequential NEON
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
    // Parallelize across all N * (K + 1) active expert evaluations via GCD.
    const int64_t total_jobs = N * kp1;
    // Stack buffer covers up to 8 tokens * 4 slots * 512 dims = 64 KB (fits cleanly on stack).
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

    // Reduce partials into y[N, D]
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

torch::Tensor fwd(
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
    return micro_moe_decode_cpu_impl(
        z, idx, weights, sh_gate, sh_up, sh_down, r_gate, r_up, r_down, /*mode=*/1
    );
}

torch::Tensor fwd_mode(
    const torch::Tensor& z,
    const torch::Tensor& idx,
    const torch::Tensor& weights,
    const torch::Tensor& sh_gate,
    const torch::Tensor& sh_up,
    const torch::Tensor& sh_down,
    const torch::Tensor& r_gate,
    const torch::Tensor& r_up,
    const torch::Tensor& r_down,
    int64_t mode
) {
    return micro_moe_decode_cpu_impl(
        z, idx, weights, sh_gate, sh_up, sh_down, r_gate, r_up, r_down, mode
    );
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fwd", &fwd, "Apple Silicon fused micro-MoE SwiGLU decode (CPU)");
    m.def("fwd_mode", &fwd_mode, "Apple Silicon micro-MoE decode with selectable mode (0..3)");
}
