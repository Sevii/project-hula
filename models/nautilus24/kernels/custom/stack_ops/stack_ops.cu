// Fused Blackwell (sm_120) CUDA Kernels for Nautilus-24M (Chambered Dual-Stack Pushdown Burrow).
//
// Zero-atomic, 100% deterministic forward & backward kernels supporting BF16 and FP32 with FP32 internal math:
//   1. nautilus_stack_read_top          : Fused FP32 Top-of-Stack read directly from BF16/FP32 chambers (zero FP32 copy)
//   2. nautilus_stack_update            : Fused O(D) pointer shift + live occupancy + STE + chamber write (all 4 stack_modes)
//   3. nautilus_moe_decode              : Fused decode kernel for E=32, S=0, d_expert=240, top_k=3 Micro-MoE (M <= 8)
//   4. nautilus_qnorm_partial_rope_pack : Fused transpose(1,2) + PerHeadRMSNorm(64) + 50% partial RoPE
//   5. nautilus_dual_rms_cat            : Fused concat(rms_free(a), rms_free(b)) with independent input/output dtypes
//   6. nautilus_convex_anchor_blend     : Fused (1 - sigmoid(g)) * h + sigmoid(g) * anchor
//   7. nautilus_rms_free                : Vectorized parameter-free RMSNorm with optional dtype cast

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cmath>
#include <vector>

namespace {

constexpr int MAX_DEPTH = 32;

__device__ __forceinline__ float load_f(const float* p, size_t i) { return p[i]; }
__device__ __forceinline__ float load_f(const __nv_bfloat16* p, size_t i) { return __bfloat162float(p[i]); }
__device__ __forceinline__ void store_f(float* p, size_t i, float v) { p[i] = v; }
__device__ __forceinline__ void store_f(__nv_bfloat16* p, size_t i, float v) { p[i] = __float2bfloat16(v); }

__device__ __forceinline__ float2 load_pair(const float* p, size_t pair_idx) {
    return reinterpret_cast<const float2*>(p)[pair_idx];
}
__device__ __forceinline__ float2 load_pair(const __nv_bfloat16* p, size_t pair_idx) {
    return __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(p)[pair_idx]);
}
__device__ __forceinline__ void store_pair(float* p, size_t pair_idx, float a, float b) {
    reinterpret_cast<float2*>(p)[pair_idx] = make_float2(a, b);
}
__device__ __forceinline__ void store_pair(__nv_bfloat16* p, size_t pair_idx, float a, float b) {
    reinterpret_cast<__nv_bfloat162*>(p)[pair_idx] = __floats2bfloat162_rn(a, b);
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffff, v, off);
    }
    return v;
}

template <int WARPS>
__device__ __forceinline__ float block_sum(float v, float* smem_warp) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) smem_warp[wid] = v;
    __syncthreads();
    if (wid == 0) {
        float out = (lane < WARPS) ? smem_warp[lane] : 0.0f;
        out = warp_sum(out);
        if (lane == 0) smem_warp[0] = out;
    }
    __syncthreads();
    const float res = smem_warp[0];
    __syncthreads();
    return res;
}

__global__ void reduce_rows_kernel(
    const float* __restrict__ partial, // [G, M]
    float* __restrict__ out,           // [M]
    int G,
    int M
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M) return;
    float acc = 0.0f;
    for (int g = 0; g < G; ++g) {
        acc += partial[(size_t)g * M + idx];
    }
    out[idx] = acc;
}

// ============================================================================
// Op 1: nautilus_stack_read_top (chambers [NS, D, ds], alpha [NS, D] -> top [NS, ds] FP32)
// ============================================================================

template <typename T>
__global__ void stack_read_top_fwd_kernel(
    const T* __restrict__ chambers, // [NS, D, ds]
    const float* __restrict__ alpha,// [NS, D]
    float* __restrict__ top_out,    // [NS, ds]
    int D,
    int ds
) {
    const int ns = blockIdx.x;
    const int tid = threadIdx.x;
    const int P = ds >> 1;

    __shared__ float s_alpha[MAX_DEPTH];
    if (tid < D) s_alpha[tid] = alpha[(size_t)ns * D + tid];
    __syncthreads();

    const size_t base_ch = (size_t)ns * D * P;
    const size_t base_out = (size_t)ns * P;

    for (int p = tid; p < P; p += blockDim.x) {
        float ax = 0.0f, ay = 0.0f;
        for (int d = 0; d < D; ++d) {
            const float a = s_alpha[d];
            if (a != 0.0f) {
                const float2 c = load_pair(chambers, base_ch + (size_t)d * P + p);
                ax = fmaf(a, c.x, ax);
                ay = fmaf(a, c.y, ay);
            }
        }
        store_pair(top_out, base_out + p, ax, ay);
    }
}

template <typename T>
__global__ void stack_read_top_bwd_kernel(
    const T* __restrict__ chambers,  // [NS, D, ds]
    const float* __restrict__ alpha, // [NS, D]
    const float* __restrict__ g_top, // [NS, ds]
    T* __restrict__ d_chambers,      // [NS, D, ds]
    float* __restrict__ d_alpha,     // [NS, D]
    int D,
    int ds
) {
    const int ns = blockIdx.x;
    const int tid = threadIdx.x;
    const int P = ds >> 1;

    __shared__ float s_alpha[MAX_DEPTH];
    __shared__ float s_warp[4]; // 128 threads = 4 warps
    if (tid < D) s_alpha[tid] = alpha[(size_t)ns * D + tid];
    __syncthreads();

    const size_t base_ch = (size_t)ns * D * P;
    const size_t base_top = (size_t)ns * P;

    for (int d = 0; d < D; ++d) {
        const float a = s_alpha[d];
        float dot = 0.0f;
        for (int p = tid; p < P; p += blockDim.x) {
            const float2 gt = load_pair(g_top, base_top + p);
            const float2 c = load_pair(chambers, base_ch + (size_t)d * P + p);
            dot = fmaf(gt.x, c.x, fmaf(gt.y, c.y, dot));
            store_pair(d_chambers, base_ch + (size_t)d * P + p, a * gt.x, a * gt.y);
        }
        const float s = block_sum<4>(dot, s_warp);
        if (tid == 0) {
            d_alpha[(size_t)ns * D + d] = s;
        }
    }
}

// ============================================================================
// Op 2: nautilus_stack_update (Fused O(D) pointer transition + occupancy write)
// ============================================================================

__device__ __forceinline__ void compute_pointer_fwd(
    const float* alpha_in,
    const float* logits_in,
    float tau_val,
    int D,
    int mode_id,
    bool use_ste,
    float* p_soft_out,   // [4]
    float* p_eff_out,    // [4]
    float* alpha_up,     // [D]
    float* alpha_pop,    // [D]
    float* alpha_raw,    // [D]
    float* alpha_next,   // [D]
    float* occ_next,     // [D]
    float* w_addr_u,     // [D]
    float* w_addr,       // [D]
    float* ratio_out,    // [D]
    float* w_eff_out,    // [D]
    float& sum_raw_out
) {
    float lg[4] = {logits_in[0], logits_in[1], logits_in[2], logits_in[3]};
    if (mode_id == 1) {
        lg[0] = -1e9f;
        lg[1] = -1e9f;
    }
    const float t = fmaxf(tau_val, 1e-3f);
    const float inv_t = 1.0f / t;
    float s0 = lg[0] * inv_t, s1 = lg[1] * inv_t, s2 = lg[2] * inv_t, s3 = lg[3] * inv_t;
    const float mx = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
    float e0 = expf(s0 - mx), e1 = expf(s1 - mx), e2 = expf(s2 - mx), e3 = expf(s3 - mx);
    const float inv_es = 1.0f / (e0 + e1 + e2 + e3);
    p_soft_out[0] = e0 * inv_es;
    p_soft_out[1] = e1 * inv_es;
    p_soft_out[2] = e2 * inv_es;
    p_soft_out[3] = e3 * inv_es;

    if (use_ste) {
        int argm = 0;
        float best = p_soft_out[0];
        for (int j = 1; j < 4; ++j) {
            if (p_soft_out[j] > best) {
                best = p_soft_out[j];
                argm = j;
            }
        }
        for (int j = 0; j < 4; ++j) p_eff_out[j] = (j == argm) ? 1.0f : 0.0f;
    } else {
        for (int j = 0; j < 4; ++j) p_eff_out[j] = p_soft_out[j];
    }

    const float p_push = p_eff_out[0];
    const float p_pop = p_eff_out[1];
    const float p_rep = p_eff_out[2];
    const float p_noop = p_eff_out[3];

    const int max_idx = (mode_id == 3) ? 1 : (D - 1);
    alpha_up[0] = 0.0f;
    for (int d = 1; d < D; ++d) {
        alpha_up[d] = (d <= max_idx) ? alpha_in[d - 1] : 0.0f;
    }
    float overflow = 0.0f;
    for (int k = max_idx; k < D; ++k) overflow += alpha_in[k];
    alpha_up[max_idx] += overflow;

    if (mode_id == 2) {
        alpha_pop[0] = 1.0f;
        for (int d = 1; d < D; ++d) alpha_pop[d] = 0.0f;
    } else {
        alpha_pop[0] = alpha_in[0] + alpha_in[1];
        for (int d = 1; d < D - 1; ++d) alpha_pop[d] = alpha_in[d + 1];
        alpha_pop[D - 1] = 0.0f;
    }

    float sum_raw = 0.0f;
    for (int d = 0; d < D; ++d) {
        const float ar = p_push * alpha_up[d] + p_pop * alpha_pop[d] + (p_rep + p_noop) * alpha_in[d];
        alpha_raw[d] = ar;
        sum_raw += ar;
    }
    sum_raw_out = sum_raw;
    const float inv_denom = 1.0f / fmaxf(sum_raw, 1e-8f);
    for (int d = 0; d < D; ++d) {
        alpha_next[d] = alpha_raw[d] * inv_denom;
    }

    // Reverse suffix sum for live occupancy
    float run = 0.0f;
    for (int d = D - 1; d >= 0; --d) {
        run += alpha_raw[d];
        occ_next[d] = run;
    }

    for (int d = 0; d < D; ++d) {
        const float wu = p_push * alpha_up[d] + p_rep * alpha_in[d];
        w_addr_u[d] = wu;
        const float wa = fmaxf(wu, 0.0f);
        w_addr[d] = wa;
        if (occ_next[d] > 0.0f) {
            const float rat = (wa >= occ_next[d]) ? 1.0f : (wa / fmaxf(occ_next[d], 1e-12f));
            ratio_out[d] = rat;
            w_eff_out[d] = fminf(fmaxf(rat, 0.0f), 1.0f);
        } else {
            ratio_out[d] = 0.0f;
            w_eff_out[d] = 0.0f;
        }
    }
}

template <typename T>
__global__ void stack_update_fwd_kernel(
    const T* __restrict__ chambers,    // [NS, D, ds]
    const float* __restrict__ alpha,   // [NS, D]
    const float* __restrict__ logits,  // [NS, 4]
    const T* __restrict__ v_new,       // [NS, ds]
    const float* __restrict__ tau_ptr, // [1]
    T* __restrict__ chambers_next,     // [NS, D, ds]
    float* __restrict__ alpha_next,    // [NS, D]
    float* __restrict__ probs_out,     // [NS, 4]
    float* __restrict__ w_eff_saved,   // [NS, D] or nullptr
    int D,
    int ds,
    int mode_id,
    bool use_ste
) {
    const int ns = blockIdx.x;
    const int tid = threadIdx.x;
    const int P = ds >> 1;

    __shared__ float s_weff[MAX_DEPTH];

    if (tid == 0) {
        float al_in[MAX_DEPTH];
        for (int d = 0; d < D; ++d) al_in[d] = alpha[(size_t)ns * D + d];
        const float lg_in[4] = {
            logits[(size_t)ns * 4 + 0],
            logits[(size_t)ns * 4 + 1],
            logits[(size_t)ns * 4 + 2],
            logits[(size_t)ns * 4 + 3],
        };
        float p_soft[4], p_eff[4];
        float a_up[MAX_DEPTH], a_pop[MAX_DEPTH], a_raw[MAX_DEPTH], a_next[MAX_DEPTH];
        float occ[MAX_DEPTH], wu[MAX_DEPTH], wa[MAX_DEPTH], rat[MAX_DEPTH], weff[MAX_DEPTH];
        float sum_raw = 0.0f;
        compute_pointer_fwd(
            al_in, lg_in, tau_ptr[0], D, mode_id, use_ste,
            p_soft, p_eff, a_up, a_pop, a_raw, a_next, occ, wu, wa, rat, weff, sum_raw
        );
        for (int j = 0; j < 4; ++j) probs_out[(size_t)ns * 4 + j] = p_eff[j];
        for (int d = 0; d < D; ++d) {
            alpha_next[(size_t)ns * D + d] = a_next[d];
            s_weff[d] = weff[d];
            if (w_eff_saved != nullptr) w_eff_saved[(size_t)ns * D + d] = weff[d];
        }
    }
    __syncthreads();

    const size_t base_ch = (size_t)ns * D * P;
    const size_t base_v = (size_t)ns * P;

    for (int p = tid; p < P; p += blockDim.x) {
        const float2 vn = load_pair(v_new, base_v + p);
        for (int d = 0; d < D; ++d) {
            const float w = s_weff[d];
            const size_t off = base_ch + (size_t)d * P + p;
            const float2 ch = load_pair(chambers, off);
            if (w == 0.0f) {
                store_pair(chambers_next, off, ch.x, ch.y);
            } else {
                const float omw = 1.0f - w;
                store_pair(chambers_next, off, fmaf(omw, ch.x, w * vn.x), fmaf(omw, ch.y, w * vn.y));
            }
        }
    }
}

template <typename T>
__global__ void stack_update_bwd_kernel(
    const T* __restrict__ chambers,       // [NS, D, ds]
    const float* __restrict__ alpha,      // [NS, D]
    const float* __restrict__ logits,     // [NS, 4]
    const T* __restrict__ v_new,          // [NS, ds]
    const float* __restrict__ tau_ptr,    // [1]
    const float* __restrict__ w_eff_in,   // [NS, D]
    const T* __restrict__ g_chambers_n,   // [NS, D, ds] or nullptr
    const float* __restrict__ g_alpha_n,  // [NS, D] or nullptr
    const float* __restrict__ g_probs,    // [NS, 4] or nullptr
    T* __restrict__ d_chambers,           // [NS, D, ds]
    float* __restrict__ d_alpha,          // [NS, D]
    float* __restrict__ d_logits,         // [NS, 4]
    T* __restrict__ d_v_new,              // [NS, ds]
    int D,
    int ds,
    int mode_id,
    bool use_ste
) {
    const int ns = blockIdx.x;
    const int tid = threadIdx.x;
    const int P = ds >> 1;

    __shared__ float s_weff[MAX_DEPTH];
    __shared__ float s_gweff[MAX_DEPTH];
    __shared__ float s_warp[4];

    if (tid < D) {
        s_weff[tid] = w_eff_in[(size_t)ns * D + tid];
        s_gweff[tid] = 0.0f;
    }
    __syncthreads();

    const size_t base_ch = (size_t)ns * D * P;
    const size_t base_v = (size_t)ns * P;

    // 1. Chamber & v_new backward + per-depth dot product for g_weff[d]
    if (g_chambers_n != nullptr) {
        // First loop: compute g_weff[d] and d_chambers[d]
        for (int d = 0; d < D; ++d) {
            const float w = s_weff[d];
            const float omw = 1.0f - w;
            float dot = 0.0f;
            for (int p = tid; p < P; p += blockDim.x) {
                const size_t off = base_ch + (size_t)d * P + p;
                const float2 gc = load_pair(g_chambers_n, off);
                const float2 ch = load_pair(chambers, off);
                const float2 vn = load_pair(v_new, base_v + p);
                store_pair(d_chambers, off, omw * gc.x, omw * gc.y);
                dot = fmaf(gc.x, vn.x - ch.x, fmaf(gc.y, vn.y - ch.y, dot));
            }
            const float s = block_sum<4>(dot, s_warp);
            if (tid == 0) s_gweff[d] = s;
        }
        // Second loop: accumulate d_v_new across d
        for (int p = tid; p < P; p += blockDim.x) {
            float gvx = 0.0f, gvy = 0.0f;
            for (int d = 0; d < D; ++d) {
                const float w = s_weff[d];
                if (w != 0.0f) {
                    const float2 gc = load_pair(g_chambers_n, base_ch + (size_t)d * P + p);
                    gvx = fmaf(w, gc.x, gvx);
                    gvy = fmaf(w, gc.y, gvy);
                }
            }
            store_pair(d_v_new, base_v + p, gvx, gvy);
        }
    } else {
        for (int p = tid; p < P; p += blockDim.x) {
            store_pair(d_v_new, base_v + p, 0.0f, 0.0f);
            for (int d = 0; d < D; ++d) {
                store_pair(d_chambers, base_ch + (size_t)d * P + p, 0.0f, 0.0f);
            }
        }
    }
    __syncthreads();

    // 2. Exact reverse-mode AD through the O(D) pointer transition graph on thread 0
    if (tid == 0) {
        float al_in[MAX_DEPTH];
        for (int d = 0; d < D; ++d) al_in[d] = alpha[(size_t)ns * D + d];
        const float lg_in[4] = {
            logits[(size_t)ns * 4 + 0],
            logits[(size_t)ns * 4 + 1],
            logits[(size_t)ns * 4 + 2],
            logits[(size_t)ns * 4 + 3],
        };
        const float t = fmaxf(tau_ptr[0], 1e-3f);
        float p_soft[4], p_eff[4];
        float a_up[MAX_DEPTH], a_pop[MAX_DEPTH], a_raw[MAX_DEPTH], a_next[MAX_DEPTH];
        float occ[MAX_DEPTH], wu[MAX_DEPTH], wa[MAX_DEPTH], rat[MAX_DEPTH], weff[MAX_DEPTH];
        float sum_raw = 0.0f;
        compute_pointer_fwd(
            al_in, lg_in, t, D, mode_id, use_ste,
            p_soft, p_eff, a_up, a_pop, a_raw, a_next, occ, wu, wa, rat, weff, sum_raw
        );

        float g_wa_u[MAX_DEPTH];
        float g_occ[MAX_DEPTH];
        for (int d = 0; d < D; ++d) {
            float gwa = 0.0f;
            float go = 0.0f;
            if (occ[d] > 0.0f && rat[d] > 0.0f && rat[d] < 1.0f) {
                const float denom_occ = fmaxf(occ[d], 1e-12f);
                const float gw = s_gweff[d];
                gwa = gw / denom_occ;
                if (occ[d] > 1e-12f) {
                    go = -gw * wa[d] / (denom_occ * denom_occ);
                }
            }
            g_wa_u[d] = (wu[d] > 0.0f) ? gwa : 0.0f;
            g_occ[d] = go;
        }

        // Adjoint of suffix sum occ[d] = sum_{k>=d} alpha_raw[k] is prefix sum
        float g_ar_occ[MAX_DEPTH];
        float pref = 0.0f;
        for (int k = 0; k < D; ++k) {
            pref += g_occ[k];
            g_ar_occ[k] = pref;
        }

        // Adjoint of alpha_next = alpha_raw / max(sum_raw, 1e-8)
        float gan[MAX_DEPTH];
        float dot_an = 0.0f;
        for (int d = 0; d < D; ++d) {
            gan[d] = (g_alpha_n != nullptr) ? g_alpha_n[(size_t)ns * D + d] : 0.0f;
            dot_an += gan[d] * a_raw[d];
        }
        const float denom = fmaxf(sum_raw, 1e-8f);
        const float inv_denom = 1.0f / denom;
        const float g_denom = (sum_raw > 1e-8f) ? (-dot_an * inv_denom * inv_denom) : 0.0f;

        float g_ar[MAX_DEPTH];
        for (int d = 0; d < D; ++d) {
            g_ar[d] = gan[d] * inv_denom + g_denom + g_ar_occ[d];
        }

        // Adjoint into p_eff[0..3], alpha_up, alpha_pop, alpha_in
        float gp[4] = {
            (g_probs != nullptr) ? g_probs[(size_t)ns * 4 + 0] : 0.0f,
            (g_probs != nullptr) ? g_probs[(size_t)ns * 4 + 1] : 0.0f,
            (g_probs != nullptr) ? g_probs[(size_t)ns * 4 + 2] : 0.0f,
            (g_probs != nullptr) ? g_probs[(size_t)ns * 4 + 3] : 0.0f,
        };
        float g_aup[MAX_DEPTH], g_apop[MAX_DEPTH], g_al[MAX_DEPTH];
        const float p_push = p_eff[0];
        const float p_pop = p_eff[1];
        const float p_rep = p_eff[2];
        const float p_noop = p_eff[3];

        for (int d = 0; d < D; ++d) {
            const float gar = g_ar[d];
            const float gwu = g_wa_u[d];
            gp[0] += (gar + gwu) * a_up[d];
            gp[1] += gar * a_pop[d];
            gp[2] += (gar + gwu) * al_in[d];
            gp[3] += gar * al_in[d];
            g_aup[d] = (gar + gwu) * p_push;
            g_apop[d] = gar * p_pop;
            g_al[d] = gar * (p_rep + p_noop) + gwu * p_rep;
        }

        // Adjoint of alpha_up
        const int max_idx = (mode_id == 3) ? 1 : (D - 1);
        for (int d = 1; d <= max_idx; ++d) {
            g_al[d - 1] += g_aup[d];
        }
        for (int k = max_idx; k < D; ++k) {
            g_al[k] += g_aup[max_idx];
        }

        // Adjoint of alpha_pop (constant for fifo_corrupt mode_id==2)
        if (mode_id != 2) {
            g_al[0] += g_apop[0];
            for (int d = 0; d < D - 1; ++d) {
                g_al[d + 1] += g_apop[d];
            }
        }

        for (int d = 0; d < D; ++d) {
            d_alpha[(size_t)ns * D + d] = g_al[d];
        }

        // Adjoint through STE (straight-through) + softmax(logits / t)
        const float dot_p = gp[0] * p_soft[0] + gp[1] * p_soft[1] + gp[2] * p_soft[2] + gp[3] * p_soft[3];
        const float inv_t = 1.0f / t;
        float gl[4];
        for (int j = 0; j < 4; ++j) {
            gl[j] = p_soft[j] * (gp[j] - dot_p) * inv_t;
        }
        if (mode_id == 1) {
            gl[0] = 0.0f;
            gl[1] = 0.0f;
        }
        for (int j = 0; j < 4; ++j) {
            d_logits[(size_t)ns * 4 + j] = gl[j];
        }
    }
}

// ============================================================================
// Op 3: nautilus_moe_decode (E=32, S=0, d_expert=240, top_k=3, M <= 8 decode)
// ============================================================================

template <typename TZ, typename TW>
__global__ void moe_decode_gate_up_kernel(
    const TZ* __restrict__ z,       // [M, D]
    const int64_t* __restrict__ idx,// [M, K]
    const TW* __restrict__ r_gate,  // [E, DE, D]
    const TW* __restrict__ r_up,    // [E, DE, D]
    float* __restrict__ act_out,    // [M, K, DE]
    int M,
    int K,
    int DE,
    int D
) {
    // 1 warp per (m, k, row), 4 warps per block
    const int warp_global = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int total_warps = M * K * DE;
    if (warp_global >= total_warps) return;
    const int lane = threadIdx.x & 31;

    const int row = warp_global % DE;
    const int mk = warp_global / DE;
    const int m = mk / K;
    const int e = (int)idx[mk];

    const size_t z_off = (size_t)m * D;
    const size_t w_off = ((size_t)e * DE + row) * D;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int d = lane * 2; d < D; d += 64) {
        const float2 zv = load_pair(z, (z_off + d) >> 1);
        const float2 gv = load_pair(r_gate, (w_off + d) >> 1);
        const float2 uv = load_pair(r_up, (w_off + d) >> 1);
        acc_g = fmaf(zv.x, gv.x, fmaf(zv.y, gv.y, acc_g));
        acc_u = fmaf(zv.x, uv.x, fmaf(zv.y, uv.y, acc_u));
    }
    acc_g = warp_sum(acc_g);
    acc_u = warp_sum(acc_u);
    if (lane == 0) {
        const float silu_g = acc_g / (1.0f + expf(-acc_g));
        act_out[(size_t)mk * DE + row] = silu_g * acc_u;
    }
}

template <typename TZ, typename TW>
__global__ void moe_decode_down_kernel(
    const float* __restrict__ act,   // [M, K, DE]
    const int64_t* __restrict__ idx, // [M, K]
    const float* __restrict__ wts,   // [M, K]
    const TW* __restrict__ r_down,   // [E, D, DE]
    TZ* __restrict__ y_out,          // [M, D]
    int M,
    int K,
    int DE,
    int D
) {
    // 1 warp per (m, d), sums across all k=0..K-1 with zero atomics!
    const int warp_global = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int total_warps = M * D;
    if (warp_global >= total_warps) return;
    const int lane = threadIdx.x & 31;

    const int d = warp_global % D;
    const int m = warp_global / D;

    float total = 0.0f;
    for (int k = 0; k < K; ++k) {
        const int e = (int)idx[(size_t)m * K + k];
        const float wk = wts[(size_t)m * K + k];
        const size_t a_off = ((size_t)m * K + k) * DE;
        const size_t w_off = ((size_t)e * D + d) * DE;
        float acc = 0.0f;
        for (int r = lane * 2; r < DE; r += 64) {
            const float2 av = load_pair(act, (a_off + r) >> 1);
            const float2 dv = load_pair(r_down, (w_off + r) >> 1);
            acc = fmaf(av.x, dv.x, fmaf(av.y, dv.y, acc));
        }
        acc = warp_sum(acc);
        if (lane == 0) total = fmaf(wk, acc, total);
    }
    if (lane == 0) {
        store_f(y_out, (size_t)m * D + d, total);
    }
}

// ============================================================================
// Op 4: nautilus_qnorm_partial_rope_pack (head_dim=64, rotary_dim=32; 1 warp/head)
// ============================================================================

template <typename T, typename TW>
__global__ void qnorm_partial_rope_fwd_kernel(
    const T* __restrict__ q_in,      // [B, T, H, 64]
    const TW* __restrict__ norm_w,   // [64]
    const float* __restrict__ cos_p, // [T, 16]
    const float* __restrict__ sin_p, // [T, 16]
    T* __restrict__ out,             // [B, H, T, 64]
    float* __restrict__ rstd_out,    // [B*T*H] or nullptr
    int B,
    int T_len,
    int H,
    float eps
) {
    const int wg = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int total = B * T_len * H;
    if (wg >= total) return;
    const int lane = threadIdx.x & 31;

    const int h = wg % H;
    const int tmp = wg / H;
    const int t = tmp % T_len;
    const int b = tmp / T_len;

    const float2 xv = load_pair(q_in, (size_t)wg * 32 + lane);
    const float sq = warp_sum(xv.x * xv.x + xv.y * xv.y);
    const float rstd = __shfl_sync(0xffffffff, rsqrtf(sq * (1.0f / 64.0f) + eps), 0);
    if (lane == 0 && rstd_out != nullptr) rstd_out[wg] = rstd;

    const float xe = xv.x * rstd * load_f(norm_w, 2 * lane);
    const float xo = xv.y * rstd * load_f(norm_w, 2 * lane + 1);

    float ye = xe, yo = xo;
    if (lane < 16) {
        const float c = cos_p[(size_t)t * 16 + lane];
        const float s = sin_p[(size_t)t * 16 + lane];
        ye = xe * c - xo * s;
        yo = xe * s + xo * c;
    }
    const size_t out_head = ((size_t)b * H + h) * T_len + t;
    store_pair(out, out_head * 32 + lane, ye, yo);
}

template <typename T, typename TW>
__global__ void qnorm_partial_rope_bwd_kernel(
    const T* __restrict__ q_in,
    const TW* __restrict__ norm_w,
    const float* __restrict__ cos_p,
    const float* __restrict__ sin_p,
    const float* __restrict__ rstd_b,
    const T* __restrict__ grad_out,
    T* __restrict__ d_q_in,
    float* __restrict__ part_w, // [G, 64]
    int B,
    int T_len,
    int H
) {
    constexpr int WPB = 4;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int total = B * T_len * H;
    const int step = gridDim.x * WPB;

    const float we = load_f(norm_w, 2 * lane);
    const float wo = load_f(norm_w, 2 * lane + 1);
    float acc_we = 0.0f, acc_wo = 0.0f;

    for (int wg = blockIdx.x * WPB + wid; wg < total; wg += step) {
        const int h = wg % H;
        const int tmp = wg / H;
        const int t = tmp % T_len;
        const int b = tmp / T_len;

        const float2 xv = load_pair(q_in, (size_t)wg * 32 + lane);
        const size_t out_head = ((size_t)b * H + h) * T_len + t;
        const float2 gv = load_pair(grad_out, out_head * 32 + lane);
        const float rstd = rstd_b[wg];

        float gxe = gv.x, gxo = gv.y;
        if (lane < 16) {
            const float c = cos_p[(size_t)t * 16 + lane];
            const float s = sin_p[(size_t)t * 16 + lane];
            gxe = gv.x * c + gv.y * s;
            gxo = -gv.x * s + gv.y * c;
        }
        acc_we += gxe * (xv.x * rstd);
        acc_wo += gxo * (xv.y * rstd);

        const float gxne = gxe * we;
        const float gxno = gxo * wo;
        const float dot = warp_sum(gxne * xv.x + gxno * xv.y);
        const float coeff = __shfl_sync(0xffffffff, dot * (rstd * rstd) * (1.0f / 64.0f), 0);
        store_pair(d_q_in, (size_t)wg * 32 + lane, rstd * (gxne - coeff * xv.x), rstd * (gxno - coeff * xv.y));
    }

    __shared__ float s_we[WPB][32];
    __shared__ float s_wo[WPB][32];
    s_we[wid][lane] = acc_we;
    s_wo[wid][lane] = acc_wo;
    __syncthreads();
    if (wid == 0) {
        float se = 0.0f, so = 0.0f;
        #pragma unroll
        for (int w = 0; w < WPB; ++w) {
            se += s_we[w][lane];
            so += s_wo[w][lane];
        }
        part_w[(size_t)blockIdx.x * 64 + 2 * lane] = se;
        part_w[(size_t)blockIdx.x * 64 + 2 * lane + 1] = so;
    }
}

// ============================================================================
// Op 5: nautilus_dual_rms_cat (concat(rms_free(a), rms_free(b)))
// ============================================================================

template <typename TA, typename TB, typename TO>
__global__ void dual_rms_cat_fwd_kernel(
    const TA* __restrict__ a,
    const TB* __restrict__ b,
    TO* __restrict__ out,
    float* __restrict__ rstd_a_out,
    float* __restrict__ rstd_b_out,
    int D,
    float eps
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int P = D >> 1;
    const size_t base_p = (size_t)row * P;
    const size_t out_p = (size_t)row * (2 * P);

    __shared__ float s_warp[8];
    float sq_a = 0.0f, sq_b = 0.0f;
    for (int p = tid; p < P; p += blockDim.x) {
        const float2 va = load_pair(a, base_p + p);
        const float2 vb = load_pair(b, base_p + p);
        sq_a += va.x * va.x + va.y * va.y;
        sq_b += vb.x * vb.x + vb.y * vb.y;
    }
    const float ra = rsqrtf(block_sum<8>(sq_a, s_warp) / (float)D + eps);
    const float rb = rsqrtf(block_sum<8>(sq_b, s_warp) / (float)D + eps);
    if (tid == 0) {
        if (rstd_a_out != nullptr) rstd_a_out[row] = ra;
        if (rstd_b_out != nullptr) rstd_b_out[row] = rb;
    }

    for (int p = tid; p < P; p += blockDim.x) {
        const float2 va = load_pair(a, base_p + p);
        const float2 vb = load_pair(b, base_p + p);
        store_pair(out, out_p + p, va.x * ra, va.y * ra);
        store_pair(out, out_p + P + p, vb.x * rb, vb.y * rb);
    }
}

template <typename TA, typename TB, typename TO>
__global__ void dual_rms_cat_bwd_kernel(
    const TA* __restrict__ a,
    const TB* __restrict__ b,
    const float* __restrict__ rstd_a,
    const float* __restrict__ rstd_b,
    const TO* __restrict__ dout,
    TA* __restrict__ da,
    TB* __restrict__ db,
    int D
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int P = D >> 1;
    const size_t base_p = (size_t)row * P;
    const size_t out_p = (size_t)row * (2 * P);

    __shared__ float s_warp[8];
    float dot_a = 0.0f, dot_b = 0.0f;
    for (int p = tid; p < P; p += blockDim.x) {
        const float2 va = load_pair(a, base_p + p);
        const float2 vb = load_pair(b, base_p + p);
        const float2 ga = load_pair(dout, out_p + p);
        const float2 gb = load_pair(dout, out_p + P + p);
        dot_a += va.x * ga.x + va.y * ga.y;
        dot_b += vb.x * gb.x + vb.y * gb.y;
    }
    const float ra = rstd_a[row];
    const float rb = rstd_b[row];
    const float ca = block_sum<8>(dot_a, s_warp) * (ra * ra) / (float)D;
    const float cb = block_sum<8>(dot_b, s_warp) * (rb * rb) / (float)D;

    for (int p = tid; p < P; p += blockDim.x) {
        const float2 va = load_pair(a, base_p + p);
        const float2 vb = load_pair(b, base_p + p);
        const float2 ga = load_pair(dout, out_p + p);
        const float2 gb = load_pair(dout, out_p + P + p);
        store_pair(da, base_p + p, ra * (ga.x - ca * va.x), ra * (ga.y - ca * va.y));
        store_pair(db, base_p + p, rb * (gb.x - cb * vb.x), rb * (gb.y - cb * vb.y));
    }
}

// ============================================================================
// Op 6: nautilus_convex_anchor_blend ((1 - sig(g)) * h + sig(g) * anchor)
// ============================================================================

template <typename T>
__global__ void convex_anchor_blend_fwd_kernel(
    const T* __restrict__ h,
    const T* __restrict__ anchor,
    const T* __restrict__ g_logits,
    T* __restrict__ out,
    size_t n_pairs
) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_pairs) return;
    const float2 hv = load_pair(h, i);
    const float2 av = load_pair(anchor, i);
    const float2 lv = load_pair(g_logits, i);
    const float g0 = 1.0f / (1.0f + __expf(-lv.x));
    const float g1 = 1.0f / (1.0f + __expf(-lv.y));
    store_pair(out, i, fmaf(1.0f - g0, hv.x, g0 * av.x), fmaf(1.0f - g1, hv.y, g1 * av.y));
}

template <typename T>
__global__ void convex_anchor_blend_bwd_kernel(
    const T* __restrict__ h,
    const T* __restrict__ anchor,
    const T* __restrict__ g_logits,
    const T* __restrict__ dout,
    T* __restrict__ dh,
    T* __restrict__ danchor,
    T* __restrict__ dg_logits,
    size_t n_pairs
) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_pairs) return;
    const float2 hv = load_pair(h, i);
    const float2 av = load_pair(anchor, i);
    const float2 lv = load_pair(g_logits, i);
    const float2 dv = load_pair(dout, i);
    const float g0 = 1.0f / (1.0f + __expf(-lv.x));
    const float g1 = 1.0f / (1.0f + __expf(-lv.y));
    store_pair(dh, i, dv.x * (1.0f - g0), dv.y * (1.0f - g1));
    store_pair(danchor, i, dv.x * g0, dv.y * g1);
    store_pair(
        dg_logits,
        i,
        dv.x * (av.x - hv.x) * g0 * (1.0f - g0),
        dv.y * (av.y - hv.y) * g1 * (1.0f - g1)
    );
}

// ============================================================================
// Op 7: nautilus_rms_free (supports independent input/output dtype)
// ============================================================================

template <typename TI, typename TO>
__global__ void rms_free_fwd_kernel(
    const TI* __restrict__ x,
    TO* __restrict__ y,
    float* __restrict__ rstd_out,
    int D,
    float eps
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int P = D >> 1;
    const size_t base_p = (size_t)row * P;

    __shared__ float s_warp[8];
    float sq = 0.0f;
    for (int p = tid; p < P; p += blockDim.x) {
        const float2 v = load_pair(x, base_p + p);
        sq += v.x * v.x + v.y * v.y;
    }
    const float rstd = rsqrtf(block_sum<8>(sq, s_warp) / (float)D + eps);
    if (tid == 0 && rstd_out != nullptr) rstd_out[row] = rstd;

    for (int p = tid; p < P; p += blockDim.x) {
        const float2 v = load_pair(x, base_p + p);
        store_pair(y, base_p + p, v.x * rstd, v.y * rstd);
    }
}

template <typename TI, typename TO>
__global__ void rms_free_bwd_kernel(
    const TI* __restrict__ x,
    const TO* __restrict__ dy,
    const float* __restrict__ rstd,
    TI* __restrict__ dx,
    int D
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int P = D >> 1;
    const size_t base_p = (size_t)row * P;

    __shared__ float s_warp[8];
    float dot = 0.0f;
    for (int p = tid; p < P; p += blockDim.x) {
        const float2 xv = load_pair(x, base_p + p);
        const float2 gv = load_pair(dy, base_p + p);
        dot += xv.x * gv.x + xv.y * gv.y;
    }
    const float r = rstd[row];
    const float coeff = block_sum<8>(dot, s_warp) * (r * r) / (float)D;
    for (int p = tid; p < P; p += blockDim.x) {
        const float2 xv = load_pair(x, base_p + p);
        const float2 gv = load_pair(dy, base_p + p);
        store_pair(dx, base_p + p, r * (gv.x - coeff * xv.x), r * (gv.y - coeff * xv.y));
    }
}

} // namespace

// ============================================================================
// C++ PyTorch Entry Points
// ============================================================================

torch::Tensor stack_read_top_fwd(torch::Tensor chambers, torch::Tensor alpha) {
    auto ch_c = chambers.contiguous();
    auto al_c = alpha.contiguous();
    const int NS = (int)ch_c.size(0);
    const int D = (int)ch_c.size(1);
    const int ds = (int)ch_c.size(2);
    TORCH_CHECK(D <= MAX_DEPTH && (ds % 2 == 0), "Invalid chamber depth or odd ds");
    auto out = torch::empty({NS, ds}, al_c.options().dtype(torch::kFloat32));
    if (NS == 0) return out;
    auto stream = at::cuda::getCurrentCUDAStream();
    if (ch_c.scalar_type() == torch::kBFloat16) {
        stack_read_top_fwd_kernel<__nv_bfloat16><<<NS, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(ch_c.data_ptr<at::BFloat16>()),
            al_c.data_ptr<float>(), out.data_ptr<float>(), D, ds
        );
    } else {
        stack_read_top_fwd_kernel<float><<<NS, 128, 0, stream>>>(
            ch_c.data_ptr<float>(), al_c.data_ptr<float>(), out.data_ptr<float>(), D, ds
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::vector<torch::Tensor> stack_read_top_bwd(
    torch::Tensor chambers, torch::Tensor alpha, torch::Tensor g_top
) {
    auto ch_c = chambers.contiguous();
    auto al_c = alpha.contiguous();
    auto gt_c = g_top.contiguous();
    const int NS = (int)ch_c.size(0);
    const int D = (int)ch_c.size(1);
    const int ds = (int)ch_c.size(2);
    auto d_ch = torch::empty_like(ch_c);
    auto d_al = torch::empty_like(al_c, al_c.options().dtype(torch::kFloat32));
    if (NS == 0) return {d_ch, d_al};
    auto stream = at::cuda::getCurrentCUDAStream();
    if (ch_c.scalar_type() == torch::kBFloat16) {
        stack_read_top_bwd_kernel<__nv_bfloat16><<<NS, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(ch_c.data_ptr<at::BFloat16>()),
            al_c.data_ptr<float>(), gt_c.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(d_ch.data_ptr<at::BFloat16>()),
            d_al.data_ptr<float>(), D, ds
        );
    } else {
        stack_read_top_bwd_kernel<float><<<NS, 128, 0, stream>>>(
            ch_c.data_ptr<float>(), al_c.data_ptr<float>(), gt_c.data_ptr<float>(),
            d_ch.data_ptr<float>(), d_al.data_ptr<float>(), D, ds
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {d_ch, d_al};
}

std::vector<torch::Tensor> stack_update_fwd(
    torch::Tensor chambers,
    torch::Tensor alpha,
    torch::Tensor logits,
    torch::Tensor v_new,
    torch::Tensor tau,
    int64_t mode_id,
    bool use_ste,
    bool need_saved
) {
    auto ch_c = chambers.contiguous();
    auto al_c = alpha.contiguous();
    auto lg_c = logits.contiguous();
    auto vn_c = v_new.contiguous();
    auto tau_c = tau.contiguous();

    const int NS = (int)ch_c.size(0);
    const int D = (int)ch_c.size(1);
    const int ds = (int)ch_c.size(2);
    TORCH_CHECK(D <= MAX_DEPTH && (ds % 2 == 0), "Invalid depth or ds");

    auto f32_opts = al_c.options().dtype(torch::kFloat32);
    auto ch_n = torch::empty_like(ch_c);
    auto al_n = torch::empty_like(al_c, f32_opts);
    auto probs = torch::empty({NS, 4}, f32_opts);
    auto weff = need_saved ? torch::empty({NS, D}, f32_opts) : torch::empty({0}, f32_opts);
    if (NS == 0) return {ch_n, al_n, probs, weff};

    auto stream = at::cuda::getCurrentCUDAStream();
    float* weff_ptr = need_saved ? weff.data_ptr<float>() : nullptr;
    if (ch_c.scalar_type() == torch::kBFloat16) {
        stack_update_fwd_kernel<__nv_bfloat16><<<NS, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(ch_c.data_ptr<at::BFloat16>()),
            al_c.data_ptr<float>(), lg_c.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(vn_c.data_ptr<at::BFloat16>()),
            tau_c.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(ch_n.data_ptr<at::BFloat16>()),
            al_n.data_ptr<float>(), probs.data_ptr<float>(), weff_ptr,
            D, ds, (int)mode_id, use_ste
        );
    } else {
        stack_update_fwd_kernel<float><<<NS, 128, 0, stream>>>(
            ch_c.data_ptr<float>(), al_c.data_ptr<float>(), lg_c.data_ptr<float>(),
            vn_c.data_ptr<float>(), tau_c.data_ptr<float>(),
            ch_n.data_ptr<float>(), al_n.data_ptr<float>(), probs.data_ptr<float>(), weff_ptr,
            D, ds, (int)mode_id, use_ste
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {ch_n, al_n, probs, weff};
}

std::vector<torch::Tensor> stack_update_bwd(
    torch::Tensor chambers,
    torch::Tensor alpha,
    torch::Tensor logits,
    torch::Tensor v_new,
    torch::Tensor tau,
    torch::Tensor w_eff,
    torch::Tensor g_chambers_n,
    torch::Tensor g_alpha_n,
    torch::Tensor g_probs,
    int64_t mode_id,
    bool use_ste
) {
    auto ch_c = chambers.contiguous();
    auto al_c = alpha.contiguous();
    auto lg_c = logits.contiguous();
    auto vn_c = v_new.contiguous();
    auto tau_c = tau.contiguous();
    auto we_c = w_eff.contiguous();
    auto gch_c = g_chambers_n.numel() > 0 ? g_chambers_n.contiguous() : g_chambers_n;
    auto gal_c = g_alpha_n.numel() > 0 ? g_alpha_n.contiguous() : g_alpha_n;
    auto gpr_c = g_probs.numel() > 0 ? g_probs.contiguous() : g_probs;

    const int NS = (int)ch_c.size(0);
    const int D = (int)ch_c.size(1);
    const int ds = (int)ch_c.size(2);
    auto f32_opts = al_c.options().dtype(torch::kFloat32);

    auto d_ch = torch::empty_like(ch_c);
    auto d_al = torch::empty_like(al_c, f32_opts);
    auto d_lg = torch::empty_like(lg_c, f32_opts);
    auto d_vn = torch::empty_like(vn_c);
    if (NS == 0) return {d_ch, d_al, d_lg, d_vn};

    auto stream = at::cuda::getCurrentCUDAStream();
    const float* gal_ptr = gal_c.numel() > 0 ? gal_c.data_ptr<float>() : nullptr;
    const float* gpr_ptr = gpr_c.numel() > 0 ? gpr_c.data_ptr<float>() : nullptr;

    if (ch_c.scalar_type() == torch::kBFloat16) {
        const __nv_bfloat16* gch_ptr = gch_c.numel() > 0
            ? reinterpret_cast<const __nv_bfloat16*>(gch_c.data_ptr<at::BFloat16>())
            : nullptr;
        stack_update_bwd_kernel<__nv_bfloat16><<<NS, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(ch_c.data_ptr<at::BFloat16>()),
            al_c.data_ptr<float>(), lg_c.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(vn_c.data_ptr<at::BFloat16>()),
            tau_c.data_ptr<float>(), we_c.data_ptr<float>(),
            gch_ptr, gal_ptr, gpr_ptr,
            reinterpret_cast<__nv_bfloat16*>(d_ch.data_ptr<at::BFloat16>()),
            d_al.data_ptr<float>(), d_lg.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(d_vn.data_ptr<at::BFloat16>()),
            D, ds, (int)mode_id, use_ste
        );
    } else {
        const float* gch_ptr = gch_c.numel() > 0 ? gch_c.data_ptr<float>() : nullptr;
        stack_update_bwd_kernel<float><<<NS, 128, 0, stream>>>(
            ch_c.data_ptr<float>(), al_c.data_ptr<float>(), lg_c.data_ptr<float>(),
            vn_c.data_ptr<float>(), tau_c.data_ptr<float>(), we_c.data_ptr<float>(),
            gch_ptr, gal_ptr, gpr_ptr,
            d_ch.data_ptr<float>(), d_al.data_ptr<float>(), d_lg.data_ptr<float>(),
            d_vn.data_ptr<float>(), D, ds, (int)mode_id, use_ste
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {d_ch, d_al, d_lg, d_vn};
}

torch::Tensor moe_decode_fwd(
    torch::Tensor z,
    torch::Tensor idx,
    torch::Tensor weights,
    torch::Tensor r_gate,
    torch::Tensor r_up,
    torch::Tensor r_down
) {
    auto z_c = z.contiguous();
    auto i_c = idx.to(torch::kInt64).contiguous();
    auto w_c = weights.to(torch::kFloat32).contiguous();
    auto rg_c = r_gate.contiguous();
    auto ru_c = r_up.contiguous();
    auto rd_c = r_down.contiguous();

    const int M = (int)z_c.size(0);
    const int D = (int)z_c.size(1);
    const int K = (int)i_c.size(1);
    const int DE = (int)rg_c.size(1);
    auto out = torch::empty_like(z_c);
    if (M == 0) return out;

    auto act = torch::empty({M, K, DE}, z_c.options().dtype(torch::kFloat32));
    auto stream = at::cuda::getCurrentCUDAStream();
    constexpr int WPB = 4;
    const int blks1 = (M * K * DE + WPB - 1) / WPB;
    const int blks2 = (M * D + WPB - 1) / WPB;

    auto launch = [&](auto* z_ptr, auto* y_ptr) {
        using TZ = std::remove_const_t<std::remove_pointer_t<decltype(z_ptr)>>;
        if (rg_c.scalar_type() == torch::kBFloat16) {
            moe_decode_gate_up_kernel<TZ, __nv_bfloat16><<<blks1, WPB * 32, 0, stream>>>(
                z_ptr, i_c.data_ptr<int64_t>(),
                reinterpret_cast<const __nv_bfloat16*>(rg_c.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(ru_c.data_ptr<at::BFloat16>()),
                act.data_ptr<float>(), M, K, DE, D
            );
            moe_decode_down_kernel<TZ, __nv_bfloat16><<<blks2, WPB * 32, 0, stream>>>(
                act.data_ptr<float>(), i_c.data_ptr<int64_t>(), w_c.data_ptr<float>(),
                reinterpret_cast<const __nv_bfloat16*>(rd_c.data_ptr<at::BFloat16>()),
                y_ptr, M, K, DE, D
            );
        } else {
            moe_decode_gate_up_kernel<TZ, float><<<blks1, WPB * 32, 0, stream>>>(
                z_ptr, i_c.data_ptr<int64_t>(),
                rg_c.data_ptr<float>(), ru_c.data_ptr<float>(),
                act.data_ptr<float>(), M, K, DE, D
            );
            moe_decode_down_kernel<TZ, float><<<blks2, WPB * 32, 0, stream>>>(
                act.data_ptr<float>(), i_c.data_ptr<int64_t>(), w_c.data_ptr<float>(),
                rd_c.data_ptr<float>(), y_ptr, M, K, DE, D
            );
        }
    };
    if (z_c.scalar_type() == torch::kBFloat16) {
        launch(
            reinterpret_cast<const __nv_bfloat16*>(z_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>())
        );
    } else {
        launch(z_c.data_ptr<float>(), out.data_ptr<float>());
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::vector<torch::Tensor> qnorm_partial_rope_fwd(
    torch::Tensor q_in, torch::Tensor norm_w, torch::Tensor cos_p, torch::Tensor sin_p,
    double eps, bool need_saved
) {
    auto q_c = q_in.contiguous();
    auto w_c = norm_w.contiguous();
    auto c_c = cos_p.contiguous();
    auto s_c = sin_p.contiguous();
    const int B = (int)q_c.size(0);
    const int T_len = (int)q_c.size(1);
    const int H = (int)q_c.size(2);
    auto out = torch::empty({B, H, T_len, 64}, q_c.options());
    const int total = B * T_len * H;
    auto rstd = need_saved
        ? torch::empty({total}, q_c.options().dtype(torch::kFloat32))
        : torch::empty({0}, q_c.options().dtype(torch::kFloat32));
    if (total == 0) return {out, rstd};

    auto stream = at::cuda::getCurrentCUDAStream();
    constexpr int WPB = 4;
    const int blocks = (total + WPB - 1) / WPB;
    float* r_ptr = need_saved ? rstd.data_ptr<float>() : nullptr;

    auto dispatch = [&](auto* q_ptr, auto* o_ptr) {
        using TQ = std::remove_const_t<std::remove_pointer_t<decltype(q_ptr)>>;
        if (w_c.scalar_type() == torch::kBFloat16) {
            qnorm_partial_rope_fwd_kernel<TQ, __nv_bfloat16><<<blocks, WPB * 32, 0, stream>>>(
                q_ptr, reinterpret_cast<const __nv_bfloat16*>(w_c.data_ptr<at::BFloat16>()),
                c_c.data_ptr<float>(), s_c.data_ptr<float>(), o_ptr, r_ptr, B, T_len, H, (float)eps
            );
        } else {
            qnorm_partial_rope_fwd_kernel<TQ, float><<<blocks, WPB * 32, 0, stream>>>(
                q_ptr, w_c.data_ptr<float>(),
                c_c.data_ptr<float>(), s_c.data_ptr<float>(), o_ptr, r_ptr, B, T_len, H, (float)eps
            );
        }
    };
    if (q_c.scalar_type() == torch::kBFloat16) {
        dispatch(
            reinterpret_cast<const __nv_bfloat16*>(q_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>())
        );
    } else {
        dispatch(q_c.data_ptr<float>(), out.data_ptr<float>());
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out, rstd};
}

std::vector<torch::Tensor> qnorm_partial_rope_bwd(
    torch::Tensor q_in, torch::Tensor norm_w, torch::Tensor cos_p, torch::Tensor sin_p,
    torch::Tensor rstd, torch::Tensor grad_out
) {
    auto q_c = q_in.contiguous();
    auto w_c = norm_w.contiguous();
    auto c_c = cos_p.contiguous();
    auto s_c = sin_p.contiguous();
    auto r_c = rstd.contiguous();
    auto go_c = grad_out.contiguous();
    const int B = (int)q_c.size(0);
    const int T_len = (int)q_c.size(1);
    const int H = (int)q_c.size(2);
    const int total = B * T_len * H;

    auto f32_opts = q_c.options().dtype(torch::kFloat32);
    auto d_q = torch::empty_like(q_c);
    auto d_w = torch::zeros({64}, f32_opts);
    if (total == 0) return {d_q, d_w.to(w_c.dtype())};

    constexpr int WPB = 4;
    const int G = std::min((total + WPB - 1) / WPB, 140);
    auto part_w = torch::empty({G, 64}, f32_opts);
    auto stream = at::cuda::getCurrentCUDAStream();

    auto dispatch = [&](auto* q_ptr, auto* go_ptr, auto* dq_ptr) {
        using TQ = std::remove_const_t<std::remove_pointer_t<decltype(q_ptr)>>;
        if (w_c.scalar_type() == torch::kBFloat16) {
            qnorm_partial_rope_bwd_kernel<TQ, __nv_bfloat16><<<G, WPB * 32, 0, stream>>>(
                q_ptr, reinterpret_cast<const __nv_bfloat16*>(w_c.data_ptr<at::BFloat16>()),
                c_c.data_ptr<float>(), s_c.data_ptr<float>(), r_c.data_ptr<float>(),
                go_ptr, dq_ptr, part_w.data_ptr<float>(), B, T_len, H
            );
        } else {
            qnorm_partial_rope_bwd_kernel<TQ, float><<<G, WPB * 32, 0, stream>>>(
                q_ptr, w_c.data_ptr<float>(),
                c_c.data_ptr<float>(), s_c.data_ptr<float>(), r_c.data_ptr<float>(),
                go_ptr, dq_ptr, part_w.data_ptr<float>(), B, T_len, H
            );
        }
    };
    if (q_c.scalar_type() == torch::kBFloat16) {
        dispatch(
            reinterpret_cast<const __nv_bfloat16*>(q_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(go_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(d_q.data_ptr<at::BFloat16>())
        );
    } else {
        dispatch(q_c.data_ptr<float>(), go_c.data_ptr<float>(), d_q.data_ptr<float>());
    }
    reduce_rows_kernel<<<1, 64, 0, stream>>>(part_w.data_ptr<float>(), d_w.data_ptr<float>(), G, 64);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {d_q, d_w.to(w_c.dtype())};
}

std::vector<torch::Tensor> dual_rms_cat_fwd(
    torch::Tensor a, torch::Tensor b, double eps, bool out_bf16, bool need_saved
) {
    auto a_c = a.contiguous();
    auto b_c = b.contiguous();
    const int N = (int)a_c.size(0);
    const int D = (int)a_c.size(1);
    auto f32_opts = a_c.options().dtype(torch::kFloat32);
    auto out = torch::empty({N, 2 * D}, a_c.options().dtype(out_bf16 ? torch::kBFloat16 : torch::kFloat32));
    auto ra = need_saved ? torch::empty({N}, f32_opts) : torch::empty({0}, f32_opts);
    auto rb = need_saved ? torch::empty({N}, f32_opts) : torch::empty({0}, f32_opts);
    if (N == 0) return {out, ra, rb};

    auto stream = at::cuda::getCurrentCUDAStream();
    float* ra_ptr = need_saved ? ra.data_ptr<float>() : nullptr;
    float* rb_ptr = need_saved ? rb.data_ptr<float>() : nullptr;

    auto d_a = [&](auto* ap) {
        using TA = std::remove_const_t<std::remove_pointer_t<decltype(ap)>>;
        auto d_b = [&](auto* bp) {
            using TB = std::remove_const_t<std::remove_pointer_t<decltype(bp)>>;
            if (out_bf16) {
                dual_rms_cat_fwd_kernel<TA, TB, __nv_bfloat16><<<N, 256, 0, stream>>>(
                    ap, bp, reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
                    ra_ptr, rb_ptr, D, (float)eps
                );
            } else {
                dual_rms_cat_fwd_kernel<TA, TB, float><<<N, 256, 0, stream>>>(
                    ap, bp, out.data_ptr<float>(), ra_ptr, rb_ptr, D, (float)eps
                );
            }
        };
        if (b_c.scalar_type() == torch::kBFloat16) {
            d_b(reinterpret_cast<const __nv_bfloat16*>(b_c.data_ptr<at::BFloat16>()));
        } else {
            d_b(b_c.data_ptr<float>());
        }
    };
    if (a_c.scalar_type() == torch::kBFloat16) {
        d_a(reinterpret_cast<const __nv_bfloat16*>(a_c.data_ptr<at::BFloat16>()));
    } else {
        d_a(a_c.data_ptr<float>());
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out, ra, rb};
}

std::vector<torch::Tensor> dual_rms_cat_bwd(
    torch::Tensor a, torch::Tensor b, torch::Tensor rstd_a, torch::Tensor rstd_b, torch::Tensor dout
) {
    auto a_c = a.contiguous();
    auto b_c = b.contiguous();
    auto ra_c = rstd_a.contiguous();
    auto rb_c = rstd_b.contiguous();
    auto do_c = dout.contiguous();
    const int N = (int)a_c.size(0);
    const int D = (int)a_c.size(1);
    auto da = torch::empty_like(a_c);
    auto db = torch::empty_like(b_c);
    if (N == 0) return {da, db};

    auto stream = at::cuda::getCurrentCUDAStream();
    auto d_a = [&](auto* ap, auto* dap) {
        using TA = std::remove_const_t<std::remove_pointer_t<decltype(ap)>>;
        auto d_b = [&](auto* bp, auto* dbp) {
            using TB = std::remove_const_t<std::remove_pointer_t<decltype(bp)>>;
            if (do_c.scalar_type() == torch::kBFloat16) {
                dual_rms_cat_bwd_kernel<TA, TB, __nv_bfloat16><<<N, 256, 0, stream>>>(
                    ap, bp, ra_c.data_ptr<float>(), rb_c.data_ptr<float>(),
                    reinterpret_cast<const __nv_bfloat16*>(do_c.data_ptr<at::BFloat16>()),
                    dap, dbp, D
                );
            } else {
                dual_rms_cat_bwd_kernel<TA, TB, float><<<N, 256, 0, stream>>>(
                    ap, bp, ra_c.data_ptr<float>(), rb_c.data_ptr<float>(),
                    do_c.data_ptr<float>(), dap, dbp, D
                );
            }
        };
        if (b_c.scalar_type() == torch::kBFloat16) {
            d_b(
                reinterpret_cast<const __nv_bfloat16*>(b_c.data_ptr<at::BFloat16>()),
                reinterpret_cast<__nv_bfloat16*>(db.data_ptr<at::BFloat16>())
            );
        } else {
            d_b(b_c.data_ptr<float>(), db.data_ptr<float>());
        }
    };
    if (a_c.scalar_type() == torch::kBFloat16) {
        d_a(
            reinterpret_cast<const __nv_bfloat16*>(a_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(da.data_ptr<at::BFloat16>())
        );
    } else {
        d_a(a_c.data_ptr<float>(), da.data_ptr<float>());
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {da, db};
}

torch::Tensor convex_anchor_blend_fwd(torch::Tensor h, torch::Tensor anchor, torch::Tensor g_logits) {
    auto h_c = h.contiguous();
    auto a_c = anchor.contiguous();
    auto g_c = g_logits.contiguous();
    auto out = torch::empty_like(h_c);
    const size_t n_pairs = (size_t)h_c.numel() >> 1;
    if (n_pairs == 0) return out;
    auto stream = at::cuda::getCurrentCUDAStream();
    const int blocks = (int)((n_pairs + 255) / 256);
    if (h_c.scalar_type() == torch::kBFloat16) {
        convex_anchor_blend_fwd_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(h_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(a_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(g_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            n_pairs
        );
    } else {
        convex_anchor_blend_fwd_kernel<float><<<blocks, 256, 0, stream>>>(
            h_c.data_ptr<float>(), a_c.data_ptr<float>(), g_c.data_ptr<float>(),
            out.data_ptr<float>(), n_pairs
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::vector<torch::Tensor> convex_anchor_blend_bwd(
    torch::Tensor h, torch::Tensor anchor, torch::Tensor g_logits, torch::Tensor dout
) {
    auto h_c = h.contiguous();
    auto a_c = anchor.contiguous();
    auto g_c = g_logits.contiguous();
    auto d_c = dout.contiguous();
    auto dh = torch::empty_like(h_c);
    auto da = torch::empty_like(a_c);
    auto dg = torch::empty_like(g_c);
    const size_t n_pairs = (size_t)h_c.numel() >> 1;
    if (n_pairs == 0) return {dh, da, dg};
    auto stream = at::cuda::getCurrentCUDAStream();
    const int blocks = (int)((n_pairs + 255) / 256);
    if (h_c.scalar_type() == torch::kBFloat16) {
        convex_anchor_blend_bwd_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(h_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(a_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(g_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(d_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(dh.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(da.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(dg.data_ptr<at::BFloat16>()),
            n_pairs
        );
    } else {
        convex_anchor_blend_bwd_kernel<float><<<blocks, 256, 0, stream>>>(
            h_c.data_ptr<float>(), a_c.data_ptr<float>(), g_c.data_ptr<float>(), d_c.data_ptr<float>(),
            dh.data_ptr<float>(), da.data_ptr<float>(), dg.data_ptr<float>(), n_pairs
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dh, da, dg};
}

std::vector<torch::Tensor> rms_free_fwd(torch::Tensor x, double eps, bool out_bf16, bool need_saved) {
    auto x_c = x.contiguous();
    const int N = (int)x_c.size(0);
    const int D = (int)x_c.size(1);
    auto y = torch::empty({N, D}, x_c.options().dtype(out_bf16 ? torch::kBFloat16 : torch::kFloat32));
    auto rstd = need_saved
        ? torch::empty({N}, x_c.options().dtype(torch::kFloat32))
        : torch::empty({0}, x_c.options().dtype(torch::kFloat32));
    if (N == 0) return {y, rstd};
    auto stream = at::cuda::getCurrentCUDAStream();
    float* r_ptr = need_saved ? rstd.data_ptr<float>() : nullptr;
    auto dispatch = [&](auto* xp) {
        using TI = std::remove_const_t<std::remove_pointer_t<decltype(xp)>>;
        if (out_bf16) {
            rms_free_fwd_kernel<TI, __nv_bfloat16><<<N, 256, 0, stream>>>(
                xp, reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>()), r_ptr, D, (float)eps
            );
        } else {
            rms_free_fwd_kernel<TI, float><<<N, 256, 0, stream>>>(
                xp, y.data_ptr<float>(), r_ptr, D, (float)eps
            );
        }
    };
    if (x_c.scalar_type() == torch::kBFloat16) {
        dispatch(reinterpret_cast<const __nv_bfloat16*>(x_c.data_ptr<at::BFloat16>()));
    } else {
        dispatch(x_c.data_ptr<float>());
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {y, rstd};
}

torch::Tensor rms_free_bwd(torch::Tensor x, torch::Tensor dy, torch::Tensor rstd) {
    auto x_c = x.contiguous();
    auto dy_c = dy.contiguous();
    auto r_c = rstd.contiguous();
    const int N = (int)x_c.size(0);
    const int D = (int)x_c.size(1);
    auto dx = torch::empty_like(x_c);
    if (N == 0) return dx;
    auto stream = at::cuda::getCurrentCUDAStream();
    auto dispatch = [&](auto* xp, auto* dxp) {
        using TI = std::remove_const_t<std::remove_pointer_t<decltype(xp)>>;
        if (dy_c.scalar_type() == torch::kBFloat16) {
            rms_free_bwd_kernel<TI, __nv_bfloat16><<<N, 256, 0, stream>>>(
                xp, reinterpret_cast<const __nv_bfloat16*>(dy_c.data_ptr<at::BFloat16>()),
                r_c.data_ptr<float>(), dxp, D
            );
        } else {
            rms_free_bwd_kernel<TI, float><<<N, 256, 0, stream>>>(
                xp, dy_c.data_ptr<float>(), r_c.data_ptr<float>(), dxp, D
            );
        }
    };
    if (x_c.scalar_type() == torch::kBFloat16) {
        dispatch(
            reinterpret_cast<const __nv_bfloat16*>(x_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(dx.data_ptr<at::BFloat16>())
        );
    } else {
        dispatch(x_c.data_ptr<float>(), dx.data_ptr<float>());
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return dx;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("stack_read_top_fwd", &stack_read_top_fwd);
    m.def("stack_read_top_bwd", &stack_read_top_bwd);
    m.def("stack_update_fwd", &stack_update_fwd);
    m.def("stack_update_bwd", &stack_update_bwd);
    m.def("moe_decode_fwd", &moe_decode_fwd);
    m.def("qnorm_partial_rope_fwd", &qnorm_partial_rope_fwd);
    m.def("qnorm_partial_rope_bwd", &qnorm_partial_rope_bwd);
    m.def("dual_rms_cat_fwd", &dual_rms_cat_fwd);
    m.def("dual_rms_cat_bwd", &dual_rms_cat_bwd);
    m.def("convex_anchor_blend_fwd", &convex_anchor_blend_fwd);
    m.def("convex_anchor_blend_bwd", &convex_anchor_blend_bwd);
    m.def("rms_free_fwd", &rms_free_fwd);
    m.def("rms_free_bwd", &rms_free_bwd);
}
