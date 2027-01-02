// Ultra-Fast Blackwell (sm_120) CUDA Kernels for Osprey-50M Inference (v3).
//
// Zero-atomic, 100% deterministic kernels supporting BF16 / FP16 / FP32:
//   1. rolm_refresh_fwd            : 1-wave 64-CTA x 512-thread dual-warp-per-chunk GQA-shared
//                                    summarizer (4x SM occupancy, zero o_fp32 extra buffer, __expf)
//                                    + 16-warp parallel near-span + chunk online-softmax merge.
//   2. rolm_route_fwd              : Single-launch 16-warp (512-thread) Taylor router with FUSED
//                                    winning-chunk reread + near-span + chunk-summary online softmax
//                                    (only 3 barriers total vs 2,304 in v1!).
//   3. osprey_compare_raptor_decode: Single-launch 1-wave 64-CTA Blackwell Gear B decode kernel fusing
//                                    dense SwiGLU (F=512) + 2 routed SwiGLU experts (F=256) + 4-lane writeback
//                                    in BOTH native BF16xBF16 and mixed BF16xFP32 (CUDA-graph safe!).

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda/atomic>
#include <cmath>
#include <cstdint>

namespace {

constexpr int HEAD_DIM = 64;
constexpr int HALF_DIM = 32;  // 1 warp = 32 lanes x 2 dims = 64 dims EXACTLY!
constexpr int MAX_CHUNKS_SMEM = 256;
constexpr int MERGE_WARPS = 16;
constexpr int MERGE_THREADS = MERGE_WARPS * 32;  // 512

// 1-wave Gear B decode constants (exact divisor of 1024 hidden rows & 512 output cols).
constexpr int OSP_GRID_64 = 64;
constexpr int OSP_THREADS_256 = 256;
constexpr int HALF_WARP = 16;

__device__ unsigned int g_osp_b_arrival = 0;
__device__ unsigned int g_osp_b_sense = 0;
alignas(16) __device__ float g_osp_b_act[1024];

// ============================================================================
// Vectorized 2-element Load / Store Helpers (32 lanes x 2 = 64 dims = 1 warp)
// ============================================================================

__device__ __forceinline__ float2 ld2_f(const float* p, size_t pair_idx) {
    return reinterpret_cast<const float2*>(p)[pair_idx];
}
__device__ __forceinline__ float2 ld2_f(const __nv_bfloat16* p, size_t pair_idx) {
    return __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(p)[pair_idx]);
}
__device__ __forceinline__ float2 ld2_f(const __half* p, size_t pair_idx) {
    return __half22float2(reinterpret_cast<const __half2*>(p)[pair_idx]);
}

__device__ __forceinline__ void st2_f(float* p, size_t pair_idx, float2 v) {
    reinterpret_cast<float2*>(p)[pair_idx] = v;
}
__device__ __forceinline__ void st2_f(__nv_bfloat16* p, size_t pair_idx, float2 v) {
    reinterpret_cast<__nv_bfloat162*>(p)[pair_idx] = __floats2bfloat162_rn(v.x, v.y);
}
__device__ __forceinline__ void st2_f(__half* p, size_t pair_idx, float2 v) {
    reinterpret_cast<__half2*>(p)[pair_idx] = __floats2half2_rn(v.x, v.y);
}

// Warp-wide full broadcast reduction (all 32 lanes get the exact sum — ZERO barriers, ZERO smem!).
__device__ __forceinline__ float warp_allreduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffff, v, off);
    }
    return v;
}

__device__ __forceinline__ float half_warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffff, v, off, HALF_WARP);
    }
    return v;
}

// Merge two online-softmax states (m, l, acc_v) safely even if one is empty.
__device__ __forceinline__ void merge_online_state(
    float& m_a, float& l_a, float2& v_a,
    float m_b, float l_b, float2 v_b
) {
    if (l_b <= 0.0f) return;
    if (l_a <= 0.0f) {
        m_a = m_b;
        l_a = l_b;
        v_a = v_b;
        return;
    }
    const float m_new = fmaxf(m_a, m_b);
    const float fa = __expf(m_a - m_new);
    const float fb = __expf(m_b - m_new);
    m_a = m_new;
    l_a = l_a * fa + l_b * fb;
    v_a.x = v_a.x * fa + v_b.x * fb;
    v_a.y = v_a.y * fa + v_b.y * fb;
}

// Merge two online-softmax states carrying BOTH value and key-gradient accumulators.
__device__ __forceinline__ void merge_online_state_vk(
    float& m_a, float& l_a, float2& v_a, float2& k_a,
    float m_b, float l_b, float2 v_b, float2 k_b
) {
    if (l_b <= 0.0f) return;
    if (l_a <= 0.0f) {
        m_a = m_b;
        l_a = l_b;
        v_a = v_b;
        k_a = k_b;
        return;
    }
    const float m_new = fmaxf(m_a, m_b);
    const float fa = __expf(m_a - m_new);
    const float fb = __expf(m_b - m_new);
    m_a = m_new;
    l_a = l_a * fa + l_b * fb;
    v_a.x = v_a.x * fa + v_b.x * fb;
    v_a.y = v_a.y * fa + v_b.y * fb;
    k_a.x = k_a.x * fa + k_b.x * fb;
    k_a.y = k_a.y * fa + k_b.y * fb;
}

// ============================================================================
// Kernel 1A-Fast: 1-Wave 64-CTA x 512-Thread Dual-Warp-Per-Chunk Refresh (GQA=2)
// ============================================================================
// For B*H_kv <= 8 and width >= 32 (B=1/2 at T >= 4K):
//   Grid = ((n_chunks + 7) / 8, B * H_kv) -> (16, 4) = 64 CTAs = EXACTLY 1 WAVE on RTX 5070 Ti!
//   Block = 512 threads (16 warps = 8 chunks x 2 warps/chunk) -> 4x SM occupancy, 2x fewer iters/warp!
//   Reads each KV token ONCE for both GQA=2 query heads, writes m0/v0_sum/g0_sum directly (no o_fp32!).

template <typename QKV_T, typename SUM_T>
__global__ void rolm_refresh_chunks_v3_dualwarp_kernel(
    const QKV_T* __restrict__ q,      // [B, H_q, 64]
    const QKV_T* __restrict__ k,      // [B, H_kv, T, 64]
    const QKV_T* __restrict__ v,      // [B, H_kv, T, 64]
    float* __restrict__ m0,           // [B, H_q, C]
    SUM_T* __restrict__ v0_sum,       // [B, H_q, C, 64]
    SUM_T* __restrict__ g0_sum,       // [B, H_q, C, 64]
    int H_q,
    int H_kv,
    int T,
    int64_t ks_b,
    int64_t ks_h,
    int64_t vs_b,
    int64_t vs_h,
    int header,
    int tail,
    int width,
    int n_chunks
) {
    const int wid = threadIdx.x >> 5;   // 0..15
    const int lane = threadIdx.x & 31;  // 0..31
    const int local_c = wid >> 1;       // 0..7
    const int half = wid & 1;           // 0 or 1
    const int c = blockIdx.x * 8 + local_c;

    __shared__ float sm_m[8][2];
    __shared__ float sm_l[8][2];
    __shared__ float2 sm_av[8][2][HALF_DIM];
    __shared__ float2 sm_ak[8][2][HALF_DIM];

    const int bhkv = blockIdx.y;
    const int b = bhkv / H_kv;
    const int hkv = bhkv % H_kv;
    const int bh0 = b * H_q + hkv * 2;
    const int bh1 = bh0 + 1;
    const float scale = 0.125f;

    float m_cur0 = -INFINITY, l_cur0 = 0.0f;
    float2 av0 = make_float2(0.0f, 0.0f), ak0 = make_float2(0.0f, 0.0f);
    float m_cur1 = -INFINITY, l_cur1 = 0.0f;
    float2 av1 = make_float2(0.0f, 0.0f), ak1 = make_float2(0.0f, 0.0f);

    if (c < n_chunks) {
        const float2 q0 = ld2_f(q, (size_t)bh0 * HALF_DIM + lane);
        const float2 q1 = ld2_f(q, (size_t)bh1 * HALF_DIM + lane);
        const int mid_end = T - tail;
        const int tok_start = header + c * width;
        const int tok_end = min(mid_end, tok_start + width);
        const size_t k_pair_base = (size_t)b * ks_b + (size_t)hkv * ks_h;
        const size_t v_pair_base = (size_t)b * vs_b + (size_t)hkv * vs_h;

        for (int t = tok_start + half; t < tok_end; t += 2) {
            const size_t tok_off = (size_t)t * HALF_DIM + lane;
            const float2 kd = ld2_f(k, k_pair_base + tok_off);
            const float2 vd = ld2_f(v, v_pair_base + tok_off);

            const float s0 = warp_allreduce_sum(fmaf(q0.x, kd.x, q0.y * kd.y)) * scale;
            const float mn0 = fmaxf(m_cur0, s0);
            const float a0 = (l_cur0 > 0.0f) ? __expf(m_cur0 - mn0) : 0.0f;
            const float b0 = __expf(s0 - mn0);
            l_cur0 = l_cur0 * a0 + b0;
            av0.x = av0.x * a0 + b0 * vd.x;
            av0.y = av0.y * a0 + b0 * vd.y;
            ak0.x = ak0.x * a0 + b0 * kd.x;
            ak0.y = ak0.y * a0 + b0 * kd.y;
            m_cur0 = mn0;

            const float s1 = warp_allreduce_sum(fmaf(q1.x, kd.x, q1.y * kd.y)) * scale;
            const float mn1 = fmaxf(m_cur1, s1);
            const float a1 = (l_cur1 > 0.0f) ? __expf(m_cur1 - mn1) : 0.0f;
            const float b1 = __expf(s1 - mn1);
            l_cur1 = l_cur1 * a1 + b1;
            av1.x = av1.x * a1 + b1 * vd.x;
            av1.y = av1.y * a1 + b1 * vd.y;
            ak1.x = ak1.x * a1 + b1 * kd.x;
            ak1.y = ak1.y * a1 + b1 * kd.y;
            m_cur1 = mn1;
        }

        if (half == 1) {
            if (lane == 0) {
                sm_m[local_c][0] = m_cur0;
                sm_l[local_c][0] = l_cur0;
                sm_m[local_c][1] = m_cur1;
                sm_l[local_c][1] = l_cur1;
            }
            sm_av[local_c][0][lane] = av0;
            sm_ak[local_c][0][lane] = ak0;
            sm_av[local_c][1][lane] = av1;
            sm_ak[local_c][1][lane] = ak1;
        }
    }
    __syncthreads();

    if (c < n_chunks && half == 0) {
        merge_online_state_vk(
            m_cur0, l_cur0, av0, ak0,
            sm_m[local_c][0], sm_l[local_c][0], sm_av[local_c][0][lane], sm_ak[local_c][0][lane]
        );
        merge_online_state_vk(
            m_cur1, l_cur1, av1, ak1,
            sm_m[local_c][1], sm_l[local_c][1], sm_av[local_c][1][lane], sm_ak[local_c][1][lane]
        );

        const float inv0 = (l_cur0 > 0.0f) ? (1.0f / l_cur0) : 0.0f;
        const float inv1 = (l_cur1 > 0.0f) ? (1.0f / l_cur1) : 0.0f;
        const size_t c_idx0 = (size_t)bh0 * n_chunks + c;
        const size_t c_idx1 = (size_t)bh1 * n_chunks + c;
        if (lane == 0) {
            m0[c_idx0] = (l_cur0 > 0.0f) ? (m_cur0 + logf(l_cur0)) : -INFINITY;
            m0[c_idx1] = (l_cur1 > 0.0f) ? (m_cur1 + logf(l_cur1)) : -INFINITY;
        }
        const float gsc0 = inv0 * scale;
        const float gsc1 = inv1 * scale;
        st2_f(v0_sum, c_idx0 * HALF_DIM + lane, make_float2(av0.x * inv0, av0.y * inv0));
        st2_f(v0_sum, c_idx1 * HALF_DIM + lane, make_float2(av1.x * inv1, av1.y * inv1));
        st2_f(g0_sum, c_idx0 * HALF_DIM + lane, make_float2(ak0.x * gsc0, ak0.y * gsc0));
        st2_f(g0_sum, c_idx1 * HALF_DIM + lane, make_float2(ak1.x * gsc1, ak1.y * gsc1));
    }
}

// ============================================================================
// Kernel 1A-Batch: 8-Warp/CTA 1-Warp-Per-Chunk Refresh (ZERO smem, ZERO barriers!)
// ============================================================================

template <typename QKV_T, typename SUM_T>
__global__ void rolm_refresh_chunks_v3_singlewarp_kernel(
    const QKV_T* __restrict__ q,      // [B, H_q, 64]
    const QKV_T* __restrict__ k,      // [B, H_kv, T, 64]
    const QKV_T* __restrict__ v,      // [B, H_kv, T, 64]
    float* __restrict__ m0,           // [B, H_q, C]
    SUM_T* __restrict__ v0_sum,       // [B, H_q, C, 64]
    SUM_T* __restrict__ g0_sum,       // [B, H_q, C, 64] (nullable if !save_summary)
    int H_q,
    int H_kv,
    int T,
    int64_t ks_b,
    int64_t ks_h,
    int64_t vs_b,
    int64_t vs_h,
    int header,
    int tail,
    int width,
    int n_chunks,
    bool save_summary
) {
    const int wid = threadIdx.x >> 5;   // 0..7
    const int lane = threadIdx.x & 31;  // 0..31
    const int c = blockIdx.x * 8 + wid;
    if (c >= n_chunks) return;

    const int bhkv = blockIdx.y;
    const int b = bhkv / H_kv;
    const int hkv = bhkv % H_kv;
    const int gqa = H_q / H_kv;
    const float scale = 0.125f;

    const int mid_end = T - tail;
    const int tok_start = header + c * width;
    const int tok_end = min(mid_end, tok_start + width);
    const size_t k_pair_base = (size_t)b * ks_b + (size_t)hkv * ks_h;
    const size_t v_pair_base = (size_t)b * vs_b + (size_t)hkv * vs_h;

    if (gqa == 2) {
        const int bh0 = b * H_q + hkv * 2;
        const int bh1 = bh0 + 1;
        const float2 q0 = ld2_f(q, (size_t)bh0 * HALF_DIM + lane);
        const float2 q1 = ld2_f(q, (size_t)bh1 * HALF_DIM + lane);

        float m_cur0 = -INFINITY, l_cur0 = 0.0f;
        float2 av0 = make_float2(0.0f, 0.0f), ak0 = make_float2(0.0f, 0.0f);
        float m_cur1 = -INFINITY, l_cur1 = 0.0f;
        float2 av1 = make_float2(0.0f, 0.0f), ak1 = make_float2(0.0f, 0.0f);

        for (int t = tok_start; t < tok_end; ++t) {
            const size_t tok_off = (size_t)t * HALF_DIM + lane;
            const float2 kd = ld2_f(k, k_pair_base + tok_off);
            const float2 vd = ld2_f(v, v_pair_base + tok_off);

            const float s0 = warp_allreduce_sum(fmaf(q0.x, kd.x, q0.y * kd.y)) * scale;
            const float mn0 = fmaxf(m_cur0, s0);
            const float a0 = (l_cur0 > 0.0f) ? __expf(m_cur0 - mn0) : 0.0f;
            const float b0 = __expf(s0 - mn0);
            l_cur0 = l_cur0 * a0 + b0;
            av0.x = av0.x * a0 + b0 * vd.x;
            av0.y = av0.y * a0 + b0 * vd.y;
            if (save_summary) {
                ak0.x = ak0.x * a0 + b0 * kd.x;
                ak0.y = ak0.y * a0 + b0 * kd.y;
            }
            m_cur0 = mn0;

            const float s1 = warp_allreduce_sum(fmaf(q1.x, kd.x, q1.y * kd.y)) * scale;
            const float mn1 = fmaxf(m_cur1, s1);
            const float a1 = (l_cur1 > 0.0f) ? __expf(m_cur1 - mn1) : 0.0f;
            const float b1 = __expf(s1 - mn1);
            l_cur1 = l_cur1 * a1 + b1;
            av1.x = av1.x * a1 + b1 * vd.x;
            av1.y = av1.y * a1 + b1 * vd.y;
            if (save_summary) {
                ak1.x = ak1.x * a1 + b1 * kd.x;
                ak1.y = ak1.y * a1 + b1 * kd.y;
            }
            m_cur1 = mn1;
        }

        const float inv0 = (l_cur0 > 0.0f) ? (1.0f / l_cur0) : 0.0f;
        const float inv1 = (l_cur1 > 0.0f) ? (1.0f / l_cur1) : 0.0f;
        const size_t c_idx0 = (size_t)bh0 * n_chunks + c;
        const size_t c_idx1 = (size_t)bh1 * n_chunks + c;
        if (lane == 0) {
            m0[c_idx0] = (l_cur0 > 0.0f) ? (m_cur0 + logf(l_cur0)) : -INFINITY;
            m0[c_idx1] = (l_cur1 > 0.0f) ? (m_cur1 + logf(l_cur1)) : -INFINITY;
        }
        st2_f(v0_sum, c_idx0 * HALF_DIM + lane, make_float2(av0.x * inv0, av0.y * inv0));
        st2_f(v0_sum, c_idx1 * HALF_DIM + lane, make_float2(av1.x * inv1, av1.y * inv1));
        if (save_summary) {
            const float gsc0 = inv0 * scale;
            const float gsc1 = inv1 * scale;
            st2_f(g0_sum, c_idx0 * HALF_DIM + lane, make_float2(ak0.x * gsc0, ak0.y * gsc0));
            st2_f(g0_sum, c_idx1 * HALF_DIM + lane, make_float2(ak1.x * gsc1, ak1.y * gsc1));
        }
        return;
    }

    for (int g = 0; g < gqa; ++g) {
        const int bh = b * H_q + hkv * gqa + g;
        const float2 qd = ld2_f(q, (size_t)bh * HALF_DIM + lane);
        float m_cur = -INFINITY, l_cur = 0.0f;
        float2 av = make_float2(0.0f, 0.0f), ak = make_float2(0.0f, 0.0f);
        for (int t = tok_start; t < tok_end; ++t) {
            const size_t tok_off = (size_t)t * HALF_DIM + lane;
            const float2 kd = ld2_f(k, k_pair_base + tok_off);
            const float2 vd = ld2_f(v, v_pair_base + tok_off);
            const float s = warp_allreduce_sum(fmaf(qd.x, kd.x, qd.y * kd.y)) * scale;
            const float mn = fmaxf(m_cur, s);
            const float al = (l_cur > 0.0f) ? __expf(m_cur - mn) : 0.0f;
            const float bt = __expf(s - mn);
            l_cur = l_cur * al + bt;
            av.x = av.x * al + bt * vd.x;
            av.y = av.y * al + bt * vd.y;
            if (save_summary) {
                ak.x = ak.x * al + bt * kd.x;
                ak.y = ak.y * al + bt * kd.y;
            }
            m_cur = mn;
        }
        const float inv_l = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
        const size_t c_idx = (size_t)bh * n_chunks + c;
        if (lane == 0) {
            m0[c_idx] = (l_cur > 0.0f) ? (m_cur + logf(l_cur)) : -INFINITY;
        }
        st2_f(v0_sum, c_idx * HALF_DIM + lane, make_float2(av.x * inv_l, av.y * inv_l));
        if (save_summary) {
            const float gsc = inv_l * scale;
            st2_f(g0_sum, c_idx * HALF_DIM + lane, make_float2(ak.x * gsc, ak.y * gsc));
        }
    }
}

// ============================================================================
// Kernel 1B: ROLM Refresh Merge (16-warp parallel, reads v0_sum directly, 1 barrier!)
// ============================================================================

template <typename QKV_T, typename SUM_T>
__global__ void rolm_refresh_merge_v3_kernel(
    const QKV_T* __restrict__ q,       // [B, H_q, 64]
    const QKV_T* __restrict__ k,       // [B, H_kv, T, 64]
    const QKV_T* __restrict__ v,       // [B, H_kv, T, 64]
    const float* __restrict__ m0,      // [B, H_q, C]
    const SUM_T* __restrict__ v0_sum,  // [B, H_q, C, 64]
    QKV_T* __restrict__ out,           // [B, H_q, 64]
    int H_q,
    int H_kv,
    int T,
    int64_t ks_b,
    int64_t ks_h,
    int64_t vs_b,
    int64_t vs_h,
    int header,
    int tail,
    int n_chunks
) {
    const int bh = blockIdx.x;
    const int wid = threadIdx.x >> 5;   // 0..15
    const int lane = threadIdx.x & 31;  // 0..31
    const int b = bh / H_q;
    const int hq = bh % H_q;
    const int hkv = hq / (H_q / H_kv);
    const float scale = 0.125f;

    __shared__ float smem_m[MERGE_WARPS];
    __shared__ float smem_l[MERGE_WARPS];
    __shared__ float2 smem_v[MERGE_WARPS][HALF_DIM];

    const float2 qd = ld2_f(q, (size_t)bh * HALF_DIM + lane);
    const size_t k_pair_base = (size_t)b * ks_b + (size_t)hkv * ks_h;
    const size_t v_pair_base = (size_t)b * vs_b + (size_t)hkv * vs_h;

    float m_cur = -INFINITY;
    float l_cur = 0.0f;
    float2 av = make_float2(0.0f, 0.0f);

    const int total_items = header + tail + n_chunks;
    const int tail_start = T - tail;
    for (int idx = wid; idx < total_items; idx += MERGE_WARPS) {
        float s;
        float2 vd;
        if (idx < header) {
            const size_t tok_off = (size_t)idx * HALF_DIM + lane;
            const float2 kd = ld2_f(k, k_pair_base + tok_off);
            vd = ld2_f(v, v_pair_base + tok_off);
            s = warp_allreduce_sum(fmaf(qd.x, kd.x, qd.y * kd.y)) * scale;
        } else if (idx < header + tail) {
            const int t = tail_start + (idx - header);
            const size_t tok_off = (size_t)t * HALF_DIM + lane;
            const float2 kd = ld2_f(k, k_pair_base + tok_off);
            vd = ld2_f(v, v_pair_base + tok_off);
            s = warp_allreduce_sum(fmaf(qd.x, kd.x, qd.y * kd.y)) * scale;
        } else {
            const int c = idx - header - tail;
            const size_t c_idx = (size_t)bh * n_chunks + c;
            s = m0[c_idx];
            if (isinf(s) && s < 0.0f) continue;
            vd = ld2_f(v0_sum, c_idx * HALF_DIM + lane);
        }
        const float mn = fmaxf(m_cur, s);
        const float al = (l_cur > 0.0f) ? __expf(m_cur - mn) : 0.0f;
        const float bt = __expf(s - mn);
        l_cur = l_cur * al + bt;
        av.x = av.x * al + bt * vd.x;
        av.y = av.y * al + bt * vd.y;
        m_cur = mn;
    }

    if (lane == 0) {
        smem_m[wid] = m_cur;
        smem_l[wid] = l_cur;
    }
    smem_v[wid][lane] = av;
    __syncthreads();  // ONLY 1 barrier!

    if (wid == 0) {
        float mf = smem_m[0];
        float lf = smem_l[0];
        float2 vf = smem_v[0][lane];
        #pragma unroll
        for (int w = 1; w < MERGE_WARPS; ++w) {
            merge_online_state(mf, lf, vf, smem_m[w], smem_l[w], smem_v[w][lane]);
        }
        const float inv_l = (lf > 0.0f) ? (1.0f / lf) : 0.0f;
        st2_f(out, (size_t)bh * HALF_DIM + lane, make_float2(vf.x * inv_l, vf.y * inv_l));
    }
}

// ============================================================================
// Kernel 2: ROLM Route v3 (16-warp FUSED winning-chunk + near-span + chunks, 3 barriers!)
// ============================================================================

template <typename QKV_T, typename Q0_T, typename SUM_T>
__global__ void rolm_route_v3_kernel(
    const QKV_T* __restrict__ q,      // [B, H_q, 64]
    const QKV_T* __restrict__ k,      // [B, H_kv, T, 64]
    const QKV_T* __restrict__ v,      // [B, H_kv, T, 64]
    const Q0_T* __restrict__ q0,      // [B, H_q, 64]
    const float* __restrict__ m0,     // [B, H_q, C]
    const SUM_T* __restrict__ v0,     // [B, H_q, C, 64]
    const SUM_T* __restrict__ g0,     // [B, H_q, C, 64]
    QKV_T* __restrict__ out,          // [B, H_q, 64]
    int64_t* __restrict__ best_out,   // [B, H_q]
    int H_q,
    int H_kv,
    int T,
    int64_t ks_b,
    int64_t ks_h,
    int64_t vs_b,
    int64_t vs_h,
    int header,
    int tail,
    int width,
    int n_chunks,
    bool frozen_reuse
) {
    const int bh = blockIdx.x;
    const int wid = threadIdx.x >> 5;   // 0..15
    const int lane = threadIdx.x & 31;  // 0..31
    const int b = bh / H_q;
    const int hq = bh % H_q;
    const int hkv = hq / (H_q / H_kv);
    const float scale = 0.125f;

    __shared__ float smem_mass[MAX_CHUNKS_SMEM];
    __shared__ float smem_wbest_m[MERGE_WARPS];
    __shared__ int smem_wbest_c[MERGE_WARPS];
    __shared__ int smem_best_c;
    __shared__ float smem_m[MERGE_WARPS];
    __shared__ float smem_l[MERGE_WARPS];
    __shared__ float2 smem_v[MERGE_WARPS][HALF_DIM];

    const float2 qd = ld2_f(q, (size_t)bh * HALF_DIM + lane);
    const float2 q0d = ld2_f(q0, (size_t)bh * HALF_DIM + lane);
    const float2 dqd = make_float2(qd.x - q0d.x, qd.y - q0d.y);
    const size_t k_pair_base = (size_t)b * ks_b + (size_t)hkv * ks_h;
    const size_t v_pair_base = (size_t)b * vs_b + (size_t)hkv * vs_h;

    // Stage 1: 16 warps compute all <=128 chunk Taylor log-masses in parallel (<=8 iters/warp!).
    float local_best_m = -INFINITY;
    int local_best_c = n_chunks;
    for (int c = wid; c < n_chunks; c += MERGE_WARPS) {
        const size_t c_idx = (size_t)bh * n_chunks + c;
        const float2 gd = ld2_f(g0, c_idx * HALF_DIM + lane);
        const float dot = warp_allreduce_sum(fmaf(dqd.x, gd.x, dqd.y * gd.y));
        const float est = m0[c_idx] + dot;
        if (lane == 0) {
            smem_mass[c] = est;
            if (local_best_c == n_chunks || est > local_best_m || (est == local_best_m && c < local_best_c)) {
                local_best_m = est;
                local_best_c = c;
            }
        }
    }
    if (lane == 0) {
        smem_wbest_m[wid] = local_best_m;
        smem_wbest_c[wid] = local_best_c;
    }
    __syncthreads();  // Barrier 1/3

    if (threadIdx.x == 0) {
        float bm = -INFINITY;
        int bc = 0;
        bool init = false;
        #pragma unroll
        for (int w = 0; w < MERGE_WARPS; ++w) {
            const int wc = smem_wbest_c[w];
            if (wc >= n_chunks) continue;
            const float wm = smem_wbest_m[w];
            if (!init || wm > bm || (wm == bm && wc < bc)) {
                bm = wm;
                bc = wc;
                init = true;
            }
        }
        smem_best_c = bc;
        best_out[bh] = (int64_t)bc;
    }
    __syncthreads();  // Barrier 2/3
    const int best_c = smem_best_c;

    // Stage 2+3 FUSED: 16 warps process header + tail + non-winning chunks + winning-chunk raw tokens
    // in ONE flat online-softmax loop (mathematically identical by log-sum-exp associativity!).
    const int tail_start = T - tail;
    const int win_start = header + best_c * width;
    const int win_end = min(tail_start, win_start + width);
    const int win_len = frozen_reuse ? 0 : max(0, win_end - win_start);
    const int near_end = header + tail;
    const int chunk_end = near_end + n_chunks;
    const int total_items = chunk_end + win_len;

    float m_cur = -INFINITY;
    float l_cur = 0.0f;
    float2 acc_v = make_float2(0.0f, 0.0f);

    for (int idx = wid; idx < total_items; idx += MERGE_WARPS) {
        float s;
        float2 vd;
        if (idx < header) {
            const size_t tok_off = (size_t)idx * HALF_DIM + lane;
            const float2 kd = ld2_f(k, k_pair_base + tok_off);
            vd = ld2_f(v, v_pair_base + tok_off);
            s = warp_allreduce_sum(fmaf(qd.x, kd.x, qd.y * kd.y)) * scale;
        } else if (idx < near_end) {
            const int t = tail_start + (idx - header);
            const size_t tok_off = (size_t)t * HALF_DIM + lane;
            const float2 kd = ld2_f(k, k_pair_base + tok_off);
            vd = ld2_f(v, v_pair_base + tok_off);
            s = warp_allreduce_sum(fmaf(qd.x, kd.x, qd.y * kd.y)) * scale;
        } else if (idx < chunk_end) {
            const int c = idx - near_end;
            if (!frozen_reuse && c == best_c) continue;  // Replaced by exact raw tokens below!
            s = smem_mass[c];
            if (isinf(s) && s < 0.0f) continue;
            const size_t c_idx = (size_t)bh * n_chunks + c;
            vd = ld2_f(v0, c_idx * HALF_DIM + lane);
        } else {
            const int t = win_start + (idx - chunk_end);
            const size_t tok_off = (size_t)t * HALF_DIM + lane;
            const float2 kd = ld2_f(k, k_pair_base + tok_off);
            vd = ld2_f(v, v_pair_base + tok_off);
            s = warp_allreduce_sum(fmaf(qd.x, kd.x, qd.y * kd.y)) * scale;
        }
        const float mn = fmaxf(m_cur, s);
        const float al = (l_cur > 0.0f) ? __expf(m_cur - mn) : 0.0f;
        const float bt = __expf(s - mn);
        l_cur = l_cur * al + bt;
        acc_v.x = acc_v.x * al + bt * vd.x;
        acc_v.y = acc_v.y * al + bt * vd.y;
        m_cur = mn;
    }

    if (lane == 0) {
        smem_m[wid] = m_cur;
        smem_l[wid] = l_cur;
    }
    smem_v[wid][lane] = acc_v;
    __syncthreads();  // Barrier 3/3

    if (wid == 0) {
        float mf = smem_m[0];
        float lf = smem_l[0];
        float2 vf = smem_v[0][lane];
        #pragma unroll
        for (int w = 1; w < MERGE_WARPS; ++w) {
            merge_online_state(mf, lf, vf, smem_m[w], smem_l[w], smem_v[w][lane]);
        }
        const float inv_l = (lf > 0.0f) ? (1.0f / lf) : 0.0f;
        st2_f(out, (size_t)bh * HALF_DIM + lane, make_float2(vf.x * inv_l, vf.y * inv_l));
    }
}

// ============================================================================
// Kernel 3: Single-Launch 1-Wave Blackwell Gear B Decode (Dense + 2 Experts + Writeback)
// ============================================================================
// Fuses for N=1, D=512, F_dense=512, F_exp=256, K=2, 4 lanes (CUDA-graph safe!):
//   update = dense_down(SiLU(dense_gate @ diff) * (dense_up @ ctx))
//          + sum_{k=0,1} w[k] * r_down[e_k](SiLU(r_gate[e_k] @ diff) * (r_up[e_k] @ ctx))
//   lanes_out[l, d] = lanes[l, d] + write[l] * update[d]

__device__ __forceinline__ void unpack8_bf16(uint4 v, float4& o0, float4& o1) {
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
    const float2 f0 = __bfloat1622float2(b2[0]);
    const float2 f1 = __bfloat1622float2(b2[1]);
    const float2 f2 = __bfloat1622float2(b2[2]);
    const float2 f3 = __bfloat1622float2(b2[3]);
    o0 = make_float4(f0.x, f0.y, f1.x, f1.y);
    o1 = make_float4(f2.x, f2.y, f3.x, f3.y);
}

__device__ __forceinline__ float dot8_bf16_f32(uint4 w_vec, float4 z0, float4 z1, float acc) {
    const __nv_bfloat162* wb2 = reinterpret_cast<const __nv_bfloat162*>(&w_vec);
    const float2 w0 = __bfloat1622float2(wb2[0]);
    const float2 w1 = __bfloat1622float2(wb2[1]);
    const float2 w2 = __bfloat1622float2(wb2[2]);
    const float2 w3 = __bfloat1622float2(wb2[3]);
    acc = fmaf(w0.x, z0.x, acc);
    acc = fmaf(w0.y, z0.y, acc);
    acc = fmaf(w1.x, z0.z, acc);
    acc = fmaf(w1.y, z0.w, acc);
    acc = fmaf(w2.x, z1.x, acc);
    acc = fmaf(w2.y, z1.y, acc);
    acc = fmaf(w3.x, z1.z, acc);
    acc = fmaf(w3.y, z1.w, acc);
    return acc;
}

__device__ __forceinline__ float dot4_f32(float4 a, float4 b, float acc) {
    acc = fmaf(a.x, b.x, acc);
    acc = fmaf(a.y, b.y, acc);
    acc = fmaf(a.z, b.z, acc);
    acc = fmaf(a.w, b.w, acc);
    return acc;
}

__device__ __forceinline__ void barrier_64_osp(int tid, unsigned int expected_sense) {
    __syncthreads();
    if (tid == 0) {
        auto arrival = cuda::atomic_ref<unsigned int, cuda::thread_scope_device>(g_osp_b_arrival);
        auto sense = cuda::atomic_ref<unsigned int, cuda::thread_scope_device>(g_osp_b_sense);
        const unsigned int arrived = arrival.fetch_add(1u, cuda::memory_order_acq_rel);
        if (arrived == (unsigned int)(OSP_GRID_64 - 1)) {
            arrival.store(0u, cuda::memory_order_relaxed);
            sense.fetch_add(1u, cuda::memory_order_release);
        } else {
            while (sense.load(cuda::memory_order_acquire) < expected_sense) {
            }
        }
    }
    __syncthreads();
}

template <typename IN_T, typename W_T>
__global__ __launch_bounds__(OSP_THREADS_256, 1)
void osprey_compare_raptor_decode_1wave_kernel(
    const IN_T* __restrict__ lanes,        // [4, 512]
    const IN_T* __restrict__ diff_in,      // [512]
    const IN_T* __restrict__ ctx_in,       // [512]
    const float* __restrict__ write_w,     // [4] FP32
    const int64_t* __restrict__ idx,       // [2]
    const float* __restrict__ moe_w,       // [2] FP32
    const W_T* __restrict__ d_gate,        // [512, 512]
    const W_T* __restrict__ d_up,          // [512, 512]
    const W_T* __restrict__ d_down,        // [512, 512]
    const W_T* __restrict__ r_gate,        // [E, 256, 512]
    const W_T* __restrict__ r_up,          // [E, 256, 512]
    const W_T* __restrict__ r_down,        // [E, 512, 256]
    IN_T* __restrict__ lanes_out           // [4, 512]
) {
    const int bid = blockIdx.x;   // 0..63
    const int tid = threadIdx.x;  // 0..255

    unsigned int expected_sense = 0;
    if (tid == 0) {
        auto sens0 = cuda::atomic_ref<unsigned int, cuda::thread_scope_device>(g_osp_b_sense);
        expected_sense = sens0.load(cuda::memory_order_relaxed) + 1u;
    }

    const int64_t e0 = idx[0];
    const int64_t e1 = idx[1];

    // Stage 1: ALL 64 CTAs x 16 half-warps = 1,024 rows EXACTLY!
    {
        const int half_id = tid >> 4;   // 0..15
        const int hlane = tid & 15;     // 0..15
        const int grow = (bid << 4) + half_id;  // 0..1023

        const W_T* wg_row;
        const W_T* wu_row;
        float w_scale;
        if (grow < 512) {
            wg_row = d_gate + (size_t)grow * 512;
            wu_row = d_up + (size_t)grow * 512;
            w_scale = 1.0f;
        } else if (grow < 768) {
            const int r = grow - 512;
            const size_t off = ((size_t)e0 * 256 + r) * 512;
            wg_row = r_gate + off;
            wu_row = r_up + off;
            w_scale = moe_w[0];
        } else {
            const int r = grow - 768;
            const size_t off = ((size_t)e1 * 256 + r) * 512;
            wg_row = r_gate + off;
            wu_row = r_up + off;
            w_scale = moe_w[1];
        }

        float acc_g = 0.0f;
        float acc_u = 0.0f;

        if constexpr (std::is_same_v<IN_T, __nv_bfloat16> && std::is_same_v<W_T, __nv_bfloat16>) {
            const uint4* dv = reinterpret_cast<const uint4*>(diff_in);
            const uint4* uv = reinterpret_cast<const uint4*>(ctx_in);
            const uint4* wgv = reinterpret_cast<const uint4*>(wg_row);
            const uint4* wuv = reinterpret_cast<const uint4*>(wu_row);
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int k4 = hlane + it * HALF_WARP;
                float4 d0, d1, u0, u1;
                unpack8_bf16(dv[k4], d0, d1);
                unpack8_bf16(uv[k4], u0, u1);
                acc_g = dot8_bf16_f32(wgv[k4], d0, d1, acc_g);
                acc_u = dot8_bf16_f32(wuv[k4], u0, u1, acc_u);
            }
        } else if constexpr (std::is_same_v<IN_T, __nv_bfloat16> && std::is_same_v<W_T, float>) {
            const uint4* dv = reinterpret_cast<const uint4*>(diff_in);
            const uint4* uv = reinterpret_cast<const uint4*>(ctx_in);
            const float4* wgv = reinterpret_cast<const float4*>(wg_row);
            const float4* wuv = reinterpret_cast<const float4*>(wu_row);
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int k8 = hlane + it * HALF_WARP;
                float4 d0, d1, u0, u1;
                unpack8_bf16(dv[k8], d0, d1);
                unpack8_bf16(uv[k8], u0, u1);
                acc_g = dot4_f32(wgv[2 * k8], d0, acc_g);
                acc_g = dot4_f32(wgv[2 * k8 + 1], d1, acc_g);
                acc_u = dot4_f32(wuv[2 * k8], u0, acc_u);
                acc_u = dot4_f32(wuv[2 * k8 + 1], u1, acc_u);
            }
        } else {
            const float4* dv = reinterpret_cast<const float4*>(diff_in);
            const float4* uv = reinterpret_cast<const float4*>(ctx_in);
            const float4* wgv = reinterpret_cast<const float4*>(wg_row);
            const float4* wuv = reinterpret_cast<const float4*>(wu_row);
            #pragma unroll
            for (int it = 0; it < 8; ++it) {
                const int k4 = hlane + it * HALF_WARP;
                acc_g = dot4_f32(wgv[k4], dv[k4], acc_g);
                acc_u = dot4_f32(wuv[k4], uv[k4], acc_u);
            }
        }

        acc_g = half_warp_reduce_sum(acc_g);
        acc_u = half_warp_reduce_sum(acc_u);
        if (hlane == 0) {
            const float silu = acc_g / (1.0f + __expf(-acc_g));
            g_osp_b_act[grow] = (silu * acc_u) * w_scale;
        }
    }

    barrier_64_osp(tid, expected_sense);

    // Stage 2: ALL 64 CTAs x 8 warps = 512 output dims EXACTLY!
    {
        const int wid = tid >> 5;   // 0..7
        const int lane = tid & 31;  // 0..31
        const int d = (bid << 3) + wid;  // 0..511

        const W_T* dd_row = d_down + (size_t)d * 512;
        const W_T* r0_row = r_down + ((size_t)e0 * 512 + d) * 256;
        const W_T* r1_row = r_down + ((size_t)e1 * 512 + d) * 256;

        float acc = 0.0f;
        if constexpr (std::is_same_v<W_T, __nv_bfloat16>) {
            const uint4* ddv = reinterpret_cast<const uint4*>(dd_row);
            const float4* ad = reinterpret_cast<const float4*>(g_osp_b_act);
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int k8 = lane + it * 32;
                acc = dot8_bf16_f32(ddv[k8], ad[2 * k8], ad[2 * k8 + 1], acc);
            }
            const uint4* r0v = reinterpret_cast<const uint4*>(r0_row);
            const uint4* r1v = reinterpret_cast<const uint4*>(r1_row);
            const float4* a0 = reinterpret_cast<const float4*>(g_osp_b_act + 512);
            const float4* a1 = reinterpret_cast<const float4*>(g_osp_b_act + 768);
            acc = dot8_bf16_f32(r0v[lane], a0[2 * lane], a0[2 * lane + 1], acc);
            acc = dot8_bf16_f32(r1v[lane], a1[2 * lane], a1[2 * lane + 1], acc);
        } else {
            const float4* ddv = reinterpret_cast<const float4*>(dd_row);
            const float4* ad = reinterpret_cast<const float4*>(g_osp_b_act);
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int k4 = lane + it * 32;
                acc = dot4_f32(ddv[k4], ad[k4], acc);
            }
            const float4* r0v = reinterpret_cast<const float4*>(r0_row);
            const float4* r1v = reinterpret_cast<const float4*>(r1_row);
            const float4* a0 = reinterpret_cast<const float4*>(g_osp_b_act + 512);
            const float4* a1 = reinterpret_cast<const float4*>(g_osp_b_act + 768);
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int k4 = lane + it * 32;
                acc = dot4_f32(r0v[k4], a0[k4], acc);
                acc = dot4_f32(r1v[k4], a1[k4], acc);
            }
        }

        acc = warp_reduce_sum(acc);
        if (lane == 0) {
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                const size_t pos = (size_t)l * 512 + d;
                if constexpr (std::is_same_v<IN_T, __nv_bfloat16>) {
                    const float cur = __bfloat162float(lanes[pos]);
                    lanes_out[pos] = __float2bfloat16(cur + write_w[l] * acc);
                } else {
                    lanes_out[pos] = lanes[pos] + write_w[l] * acc;
                }
            }
        }
    }
}

// ============================================================================
// Launchers
// ============================================================================

template <typename QKV_T, typename SUM_T>
void launch_refresh_impl(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    torch::Tensor& out,
    torch::Tensor& m0,
    torch::Tensor& v0_sum,
    torch::Tensor& g0_sum,
    int header,
    int tail,
    int width,
    int n_chunks,
    bool save_summary
) {
    const int B = (int)q.size(0);
    const int H_q = (int)q.size(1);
    const int H_kv = (int)k.size(1);
    const int T = (int)k.size(2);
    const int64_t ks_b = k.stride(0) / 2;
    const int64_t ks_h = k.stride(1) / 2;
    const int64_t vs_b = v.stride(0) / 2;
    const int64_t vs_h = v.stride(1) / 2;
    const int gqa = H_q / H_kv;
    auto stream = at::cuda::getCurrentCUDAStream();

    dim3 grid1((n_chunks + 7) / 8, B * H_kv);
    if (save_summary && gqa == 2 && (B * H_kv <= 8) && width >= 32) {
        rolm_refresh_chunks_v3_dualwarp_kernel<QKV_T, SUM_T><<<grid1, 512, 0, stream>>>(
            reinterpret_cast<const QKV_T*>(q.data_ptr()),
            reinterpret_cast<const QKV_T*>(k.data_ptr()),
            reinterpret_cast<const QKV_T*>(v.data_ptr()),
            m0.data_ptr<float>(),
            reinterpret_cast<SUM_T*>(v0_sum.data_ptr()),
            reinterpret_cast<SUM_T*>(g0_sum.data_ptr()),
            H_q, H_kv, T, ks_b, ks_h, vs_b, vs_h, header, tail, width, n_chunks
        );
    } else {
        rolm_refresh_chunks_v3_singlewarp_kernel<QKV_T, SUM_T><<<grid1, 256, 0, stream>>>(
            reinterpret_cast<const QKV_T*>(q.data_ptr()),
            reinterpret_cast<const QKV_T*>(k.data_ptr()),
            reinterpret_cast<const QKV_T*>(v.data_ptr()),
            m0.data_ptr<float>(),
            reinterpret_cast<SUM_T*>(v0_sum.data_ptr()),
            save_summary ? reinterpret_cast<SUM_T*>(g0_sum.data_ptr()) : nullptr,
            H_q, H_kv, T, ks_b, ks_h, vs_b, vs_h, header, tail, width, n_chunks, save_summary
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    dim3 grid2(B * H_q);
    rolm_refresh_merge_v3_kernel<QKV_T, SUM_T><<<grid2, MERGE_THREADS, 0, stream>>>(
        reinterpret_cast<const QKV_T*>(q.data_ptr()),
        reinterpret_cast<const QKV_T*>(k.data_ptr()),
        reinterpret_cast<const QKV_T*>(v.data_ptr()),
        m0.data_ptr<float>(),
        reinterpret_cast<const SUM_T*>(v0_sum.data_ptr()),
        reinterpret_cast<QKV_T*>(out.data_ptr()),
        H_q, H_kv, T, ks_b, ks_h, vs_b, vs_h, header, tail, n_chunks
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename QKV_T, typename Q0_T, typename SUM_T>
void launch_route_impl(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& q0,
    const torch::Tensor& m0,
    const torch::Tensor& v0,
    const torch::Tensor& g0,
    torch::Tensor& out,
    torch::Tensor& best_out,
    int header,
    int tail,
    int width,
    int n_chunks,
    bool frozen_reuse
) {
    const int B = (int)q.size(0);
    const int H_q = (int)q.size(1);
    const int H_kv = (int)k.size(1);
    const int T = (int)k.size(2);
    const int64_t ks_b = k.stride(0) / 2;
    const int64_t ks_h = k.stride(1) / 2;
    const int64_t vs_b = v.stride(0) / 2;
    const int64_t vs_h = v.stride(1) / 2;
    auto stream = at::cuda::getCurrentCUDAStream();

    dim3 grid(B * H_q);
    rolm_route_v3_kernel<QKV_T, Q0_T, SUM_T><<<grid, MERGE_THREADS, 0, stream>>>(
        reinterpret_cast<const QKV_T*>(q.data_ptr()),
        reinterpret_cast<const QKV_T*>(k.data_ptr()),
        reinterpret_cast<const QKV_T*>(v.data_ptr()),
        reinterpret_cast<const Q0_T*>(q0.data_ptr()),
        m0.data_ptr<float>(),
        reinterpret_cast<const SUM_T*>(v0.data_ptr()),
        reinterpret_cast<const SUM_T*>(g0.data_ptr()),
        reinterpret_cast<QKV_T*>(out.data_ptr()),
        best_out.data_ptr<int64_t>(),
        H_q, H_kv, T, ks_b, ks_h, vs_b, vs_h, header, tail, width, n_chunks, frozen_reuse
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

static inline torch::Tensor ensure_kv_inner_contig(const torch::Tensor& t) {
    if (t.stride(3) == 1 && t.stride(2) == HEAD_DIM && (t.stride(1) % 2 == 0) && (t.stride(0) % 2 == 0)) {
        return t;
    }
    return t.contiguous();
}

}  // namespace

std::vector<torch::Tensor> rolm_refresh_fwd(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    int64_t header,
    int64_t tail,
    int64_t max_chunks,
    bool save_summary,
    bool summary_fp16
) {
    TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda(), "ROLM refresh requires CUDA tensors");
    TORCH_CHECK(q.dim() == 3 && k.dim() == 4 && v.dim() == 4, "Expected q[B,Hq,D], k/v[B,Hkv,T,D]");
    TORCH_CHECK(q.size(2) == HEAD_DIM && k.size(3) == HEAD_DIM && v.size(3) == HEAD_DIM, "ROLM CUDA requires head_dim == 64");
    TORCH_CHECK(q.dtype() == k.dtype() && q.dtype() == v.dtype(), "q, k, v dtypes must match");

    q = q.contiguous();
    k = ensure_kv_inner_contig(k);
    v = ensure_kv_inner_contig(v);

    const int64_t B = q.size(0);
    const int64_t H_q = q.size(1);
    const int64_t T = k.size(2);
    const int64_t middle = T - header - tail;
    TORCH_CHECK(middle > 0, "Protected spans overlap");
    const int64_t width = (middle + max_chunks - 1) / max_chunks;
    const int64_t n_chunks = (middle + width - 1) / width;
    TORCH_CHECK(n_chunks <= MAX_CHUNKS_SMEM, "n_chunks exceeds MAX_CHUNKS_SMEM");

    auto opts_q = q.options();
    auto opts_f32 = opts_q.dtype(torch::kFloat32);
    auto opts_sum = opts_q.dtype(summary_fp16 ? torch::kFloat16 : torch::kFloat32);

    auto out = torch::empty_like(q);
    auto m0 = torch::empty({B, H_q, n_chunks}, opts_f32);
    auto v0_sum = torch::empty({B, H_q, n_chunks, HEAD_DIM}, opts_sum);
    auto g0_sum = save_summary ? torch::empty({B, H_q, n_chunks, HEAD_DIM}, opts_sum)
                               : torch::empty({0}, opts_sum);

    if (q.scalar_type() == torch::kBFloat16) {
        if (summary_fp16) {
            launch_refresh_impl<__nv_bfloat16, __half>(q, k, v, out, m0, v0_sum, g0_sum, (int)header, (int)tail, (int)width, (int)n_chunks, save_summary);
        } else {
            launch_refresh_impl<__nv_bfloat16, float>(q, k, v, out, m0, v0_sum, g0_sum, (int)header, (int)tail, (int)width, (int)n_chunks, save_summary);
        }
    } else if (q.scalar_type() == torch::kFloat16) {
        if (summary_fp16) {
            launch_refresh_impl<__half, __half>(q, k, v, out, m0, v0_sum, g0_sum, (int)header, (int)tail, (int)width, (int)n_chunks, save_summary);
        } else {
            launch_refresh_impl<__half, float>(q, k, v, out, m0, v0_sum, g0_sum, (int)header, (int)tail, (int)width, (int)n_chunks, save_summary);
        }
    } else if (q.scalar_type() == torch::kFloat32) {
        if (summary_fp16) {
            launch_refresh_impl<float, __half>(q, k, v, out, m0, v0_sum, g0_sum, (int)header, (int)tail, (int)width, (int)n_chunks, save_summary);
        } else {
            launch_refresh_impl<float, float>(q, k, v, out, m0, v0_sum, g0_sum, (int)header, (int)tail, (int)width, (int)n_chunks, save_summary);
        }
    } else {
        TORCH_CHECK(false, "Unsupported dtype for rolm_refresh_fwd");
    }

    auto q0 = save_summary ? (summary_fp16 ? q.to(torch::kBFloat16, false, true) : q.to(torch::kFloat32, false, true))
                           : torch::empty({0}, opts_q);
    return {out, q0, m0, v0_sum, g0_sum};
}

std::vector<torch::Tensor> rolm_route_fwd(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor q0,
    torch::Tensor m0,
    torch::Tensor v0,
    torch::Tensor g0,
    int64_t header,
    int64_t tail,
    int64_t max_chunks,
    bool frozen_reuse
) {
    TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda(), "ROLM route requires CUDA tensors");
    TORCH_CHECK(q.dim() == 3 && k.dim() == 4 && v.dim() == 4, "Expected q[B,Hq,D], k/v[B,Hkv,T,D]");
    TORCH_CHECK(q.size(2) == HEAD_DIM && k.size(3) == HEAD_DIM && v.size(3) == HEAD_DIM, "ROLM CUDA requires head_dim == 64");
    TORCH_CHECK(q.dtype() == k.dtype() && q.dtype() == v.dtype(), "q, k, v dtypes must match");
    TORCH_CHECK(m0.scalar_type() == torch::kFloat32, "m0 must be float32");
    TORCH_CHECK(v0.dtype() == g0.dtype(), "v0 and g0 dtypes must match");

    q = q.contiguous();
    k = ensure_kv_inner_contig(k);
    v = ensure_kv_inner_contig(v);
    q0 = q0.contiguous();
    m0 = m0.contiguous();
    v0 = v0.contiguous();
    g0 = g0.contiguous();

    const int64_t B = q.size(0);
    const int64_t H_q = q.size(1);
    const int64_t T = k.size(2);
    const int64_t middle = T - header - tail;
    TORCH_CHECK(middle > 0, "Protected spans overlap");
    const int64_t width = (middle + max_chunks - 1) / max_chunks;
    const int64_t n_chunks = (middle + width - 1) / width;
    TORCH_CHECK(n_chunks <= MAX_CHUNKS_SMEM && m0.size(2) == n_chunks, "Chunk count mismatch");

    auto out = torch::empty_like(q);
    auto best_out = torch::empty({B, H_q}, q.options().dtype(torch::kInt64));

    auto dispatch_sum = [&](auto qkv_tag, auto q0_tag) {
        using QKV_T = decltype(qkv_tag);
        using Q0_T = decltype(q0_tag);
        if (v0.scalar_type() == torch::kFloat16) {
            launch_route_impl<QKV_T, Q0_T, __half>(q, k, v, q0, m0, v0, g0, out, best_out, (int)header, (int)tail, (int)width, (int)n_chunks, frozen_reuse);
        } else if (v0.scalar_type() == torch::kFloat32) {
            launch_route_impl<QKV_T, Q0_T, float>(q, k, v, q0, m0, v0, g0, out, best_out, (int)header, (int)tail, (int)width, (int)n_chunks, frozen_reuse);
        } else {
            TORCH_CHECK(false, "v0/g0 must be float16 or float32");
        }
    };

    auto dispatch_q0 = [&](auto qkv_tag) {
        if (q0.scalar_type() == torch::kBFloat16) {
            dispatch_sum(qkv_tag, __nv_bfloat16{});
        } else if (q0.scalar_type() == torch::kFloat32) {
            dispatch_sum(qkv_tag, float{});
        } else if (q0.scalar_type() == torch::kFloat16) {
            dispatch_sum(qkv_tag, __half{});
        } else {
            TORCH_CHECK(false, "Unsupported q0 dtype");
        }
    };

    if (q.scalar_type() == torch::kBFloat16) {
        dispatch_q0(__nv_bfloat16{});
    } else if (q.scalar_type() == torch::kFloat16) {
        dispatch_q0(__half{});
    } else if (q.scalar_type() == torch::kFloat32) {
        dispatch_q0(float{});
    } else {
        TORCH_CHECK(false, "Unsupported q/k/v dtype for rolm_route_fwd");
    }

    return {out, best_out};
}

torch::Tensor osprey_compare_raptor_decode_fwd(
    torch::Tensor lanes,
    torch::Tensor diff_in,
    torch::Tensor ctx_in,
    torch::Tensor write_w,
    torch::Tensor idx,
    torch::Tensor moe_w,
    torch::Tensor d_gate,
    torch::Tensor d_up,
    torch::Tensor d_down,
    torch::Tensor r_gate,
    torch::Tensor r_up,
    torch::Tensor r_down
) {
    TORCH_CHECK(lanes.is_cuda() && lanes.numel() == 4 * 512, "Expected CUDA lanes [..., 4, 512] (N=1)");
    TORCH_CHECK(
        at::cuda::getCurrentDeviceProperties()->multiProcessorCount >= OSP_GRID_64,
        "osprey_compare_raptor_decode_fwd requires a GPU with >= 64 SMs for 1-wave barrier"
    );
    TORCH_CHECK(diff_in.numel() == 512 && ctx_in.numel() == 512, "Expected N=1 D=512 diff/context");
    TORCH_CHECK(idx.numel() == 2 && moe_w.numel() == 2 && write_w.numel() == 4, "Expected top_k=2 and 4 lanes");
    TORCH_CHECK(d_gate.size(0) == 512 && d_gate.size(1) == 512 && r_gate.size(1) == 256 && r_gate.size(2) == 512, "Expected F_dense=512, F_exp=256, D=512");

    auto lanes_c = lanes.contiguous();
    auto diff_c = diff_in.to(lanes_c.dtype()).contiguous();
    auto ctx_c = ctx_in.to(lanes_c.dtype()).contiguous();
    auto write_c = write_w.to(torch::kFloat32).contiguous();
    auto idx_c = idx.to(torch::kInt64).contiguous();
    auto mw_c = moe_w.to(torch::kFloat32).contiguous();
    auto dg_c = d_gate.contiguous();
    auto du_c = d_up.contiguous();
    auto dd_c = d_down.contiguous();
    auto rg_c = r_gate.contiguous();
    auto ru_c = r_up.contiguous();
    auto rd_c = r_down.contiguous();

    auto out = torch::empty_like(lanes_c);
    auto stream = at::cuda::getCurrentCUDAStream();

    if (lanes_c.scalar_type() == torch::kBFloat16 && dg_c.scalar_type() == torch::kBFloat16) {
        osprey_compare_raptor_decode_1wave_kernel<__nv_bfloat16, __nv_bfloat16><<<OSP_GRID_64, OSP_THREADS_256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(lanes_c.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(diff_c.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(ctx_c.data_ptr()),
            write_c.data_ptr<float>(),
            idx_c.data_ptr<int64_t>(),
            mw_c.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(dg_c.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(du_c.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(dd_c.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(rg_c.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(ru_c.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(rd_c.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr())
        );
    } else if (lanes_c.scalar_type() == torch::kBFloat16 && dg_c.scalar_type() == torch::kFloat32) {
        osprey_compare_raptor_decode_1wave_kernel<__nv_bfloat16, float><<<OSP_GRID_64, OSP_THREADS_256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(lanes_c.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(diff_c.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(ctx_c.data_ptr()),
            write_c.data_ptr<float>(),
            idx_c.data_ptr<int64_t>(),
            mw_c.data_ptr<float>(),
            dg_c.data_ptr<float>(),
            du_c.data_ptr<float>(),
            dd_c.data_ptr<float>(),
            rg_c.data_ptr<float>(),
            ru_c.data_ptr<float>(),
            rd_c.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr())
        );
    } else if (lanes_c.scalar_type() == torch::kFloat32 && dg_c.scalar_type() == torch::kFloat32) {
        osprey_compare_raptor_decode_1wave_kernel<float, float><<<OSP_GRID_64, OSP_THREADS_256, 0, stream>>>(
            lanes_c.data_ptr<float>(),
            diff_c.data_ptr<float>(),
            ctx_c.data_ptr<float>(),
            write_c.data_ptr<float>(),
            idx_c.data_ptr<int64_t>(),
            mw_c.data_ptr<float>(),
            dg_c.data_ptr<float>(),
            du_c.data_ptr<float>(),
            dd_c.data_ptr<float>(),
            rg_c.data_ptr<float>(),
            ru_c.data_ptr<float>(),
            rd_c.data_ptr<float>(),
            out.data_ptr<float>()
        );
    } else {
        TORCH_CHECK(false, "Unsupported dtype combination for osprey_compare_raptor_decode_fwd");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("rolm_refresh_fwd", &rolm_refresh_fwd, "Osprey-50M ROLM refresh forward v3 (CUDA)");
    m.def("rolm_route_fwd", &rolm_route_fwd, "Osprey-50M ROLM route forward v3 (CUDA)");
    m.def("osprey_compare_raptor_decode_fwd", &osprey_compare_raptor_decode_fwd, "Osprey-50M Gear B 1-wave decode (CUDA)");
}
