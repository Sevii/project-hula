// Fused Blackwell (sm_120) CUDA Kernels for PistolShrimp-26M ("Inverted Trapdoor" 32-Piston Loop).
//
// Zero-atomic, WAR-race-free, 100% deterministic forward & backward kernels (BF16/FP32, FP32 internal math):
//   1. pistol_rms_pair_cat     : Fused cat(RMS_free(h), RMS_free(anchor)) for SyncAnchor
//   2. pistol_sigmoid_blend    : Fused (1 - sigmoid(g)) * h + sigmoid(g) * anchor for SyncAnchor
//   3. pistol_piston_self_attn : Fused PerHeadRMSNorm(Q/K) + 32x32 Piston Self-Attn on [N,32,H,64]
//   4. pistol_q_norm_xattn     : Fused PerHeadRMSNorm(Q) + GQA Raw-Latch Verify Cross-Attn (online FlashAttn)
//   5. pistol_world_cross_attn : Fused PerHeadRMSNorm(Q_world) + Multi-Segment GQA 32-Piston Cross-Attn
//   6. pistol_swiglu           : Vectorized bf16x2/fp32 SwiGLU (silu(gate) * up)

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cmath>
#include <vector>

namespace {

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
// Op 1: pistol_rms_pair_cat (cat(RMS_free(h), RMS_free(anchor)))
// ============================================================================

template <typename T>
__global__ void rms_pair_cat_fwd_kernel(
    const T* __restrict__ h,
    const T* __restrict__ anchor,
    T* __restrict__ out,
    float* __restrict__ rh_out,
    float* __restrict__ ra_out,
    int D,
    float eps
) {
    const int n = blockIdx.x;
    const int tid = threadIdx.x;
    const int P = D >> 1;
    const size_t base_p = (size_t)n * P;
    const size_t out_p = (size_t)n * 2 * P;

    __shared__ float s_warp[8];
    float sq_h = 0.0f, sq_a = 0.0f;
    for (int p = tid; p < P; p += blockDim.x) {
        const float2 hv = load_pair(h, base_p + p);
        const float2 av = load_pair(anchor, base_p + p);
        sq_h += hv.x * hv.x + hv.y * hv.y;
        sq_a += av.x * av.x + av.y * av.y;
    }
    const float rh = rsqrtf(block_sum<8>(sq_h, s_warp) / (float)D + eps);
    const float ra = rsqrtf(block_sum<8>(sq_a, s_warp) / (float)D + eps);
    if (tid == 0 && rh_out != nullptr) {
        rh_out[n] = rh;
        ra_out[n] = ra;
    }
    for (int p = tid; p < P; p += blockDim.x) {
        const float2 hv = load_pair(h, base_p + p);
        const float2 av = load_pair(anchor, base_p + p);
        store_pair(out, out_p + p, hv.x * rh, hv.y * rh);
        store_pair(out, out_p + P + p, av.x * ra, av.y * ra);
    }
}

template <typename T>
__global__ void rms_pair_cat_bwd_kernel(
    const T* __restrict__ h,
    const T* __restrict__ anchor,
    const float* __restrict__ rh_in,
    const float* __restrict__ ra_in,
    const T* __restrict__ dout,
    T* __restrict__ dh,
    T* __restrict__ da,
    int D
) {
    const int n = blockIdx.x;
    const int tid = threadIdx.x;
    const int P = D >> 1;
    const size_t base_p = (size_t)n * P;
    const size_t out_p = (size_t)n * 2 * P;

    __shared__ float s_warp[8];
    float dot_h = 0.0f, dot_a = 0.0f;
    for (int p = tid; p < P; p += blockDim.x) {
        const float2 hv = load_pair(h, base_p + p);
        const float2 av = load_pair(anchor, base_p + p);
        const float2 gh = load_pair(dout, out_p + p);
        const float2 ga = load_pair(dout, out_p + P + p);
        dot_h += hv.x * gh.x + hv.y * gh.y;
        dot_a += av.x * ga.x + av.y * ga.y;
    }
    const float rh = rh_in[n];
    const float ra = ra_in[n];
    const float ch = block_sum<8>(dot_h, s_warp) * (rh * rh) / (float)D;
    const float ca = block_sum<8>(dot_a, s_warp) * (ra * ra) / (float)D;
    for (int p = tid; p < P; p += blockDim.x) {
        const float2 hv = load_pair(h, base_p + p);
        const float2 av = load_pair(anchor, base_p + p);
        const float2 gh = load_pair(dout, out_p + p);
        const float2 ga = load_pair(dout, out_p + P + p);
        store_pair(dh, base_p + p, rh * (gh.x - ch * hv.x), rh * (gh.y - ch * hv.y));
        store_pair(da, base_p + p, ra * (ga.x - ca * av.x), ra * (ga.y - ca * av.y));
    }
}

// ============================================================================
// Op 2: pistol_sigmoid_blend ((1 - sigmoid(g)) * h + sigmoid(g) * anchor)
// ============================================================================

template <typename T>
__global__ void sigmoid_blend_fwd_kernel(
    const T* __restrict__ raw_g,
    const T* __restrict__ h,
    const T* __restrict__ anchor,
    T* __restrict__ out,
    size_t n2
) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n2) return;
    const float2 g = load_pair(raw_g, i);
    const float2 hv = load_pair(h, i);
    const float2 av = load_pair(anchor, i);
    const float s0 = 1.0f / (1.0f + expf(-g.x));
    const float s1 = 1.0f / (1.0f + expf(-g.y));
    store_pair(out, i, fmaf(s0, av.x - hv.x, hv.x), fmaf(s1, av.y - hv.y, hv.y));
}

template <typename T>
__global__ void sigmoid_blend_bwd_kernel(
    const T* __restrict__ raw_g,
    const T* __restrict__ h,
    const T* __restrict__ anchor,
    const T* __restrict__ dout,
    T* __restrict__ dg,
    T* __restrict__ dh,
    T* __restrict__ da,
    size_t n2
) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n2) return;
    const float2 g = load_pair(raw_g, i);
    const float2 hv = load_pair(h, i);
    const float2 av = load_pair(anchor, i);
    const float2 dv = load_pair(dout, i);
    const float s0 = 1.0f / (1.0f + expf(-g.x));
    const float s1 = 1.0f / (1.0f + expf(-g.y));
    store_pair(dg, i, dv.x * (av.x - hv.x) * s0 * (1.0f - s0), dv.y * (av.y - hv.y) * s1 * (1.0f - s1));
    store_pair(dh, i, dv.x * (1.0f - s0), dv.y * (1.0f - s1));
    store_pair(da, i, dv.x * s0, dv.y * s1);
}

// ============================================================================
// Op 3: pistol_piston_self_attn (M == 32, Dh == 64; 1 block of 128 threads per (n, h))
// ============================================================================

template <typename T>
__global__ void piston_self_attn_fwd_kernel(
    const T* __restrict__ q_proj,      // [N, 32, H, 64]
    const T* __restrict__ k_proj,      // [N, 32, H, 64]
    const T* __restrict__ v_proj,      // [N, 32, H, 64]
    const float* __restrict__ qw,      // [64]
    const float* __restrict__ kw,      // [64]
    T* __restrict__ out,               // [N, 32, H, 64]
    float* __restrict__ probs_out,     // [N*H, 32, 32] or nullptr
    float* __restrict__ qr_out,        // [N*H, 32] or nullptr
    float* __restrict__ kr_out,        // [N*H, 32] or nullptr
    int H,
    float eps
) {
    constexpr int M = 32;
    constexpr float SCALE = 0.125f;
    const int nh = blockIdx.x;
    const int n = nh / H;
    const int h = nh % H;
    const int wid = threadIdx.x >> 5;  // 0..3
    const int lane = threadIdx.x & 31; // 0..31 -> pair (2*lane, 2*lane+1)

    __shared__ float s_k[M][64];
    __shared__ float s_v[M][64];
    __shared__ float s_p[4][M];

    const float2 qwv = load_pair(qw, lane);
    const float2 kwv = load_pair(kw, lane);

    // Phase 1: collaboratively normalize K and load K, V into SMEM (8 rows per warp)
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int r = wid * 8 + k;
        const size_t pair_off = ((size_t)(n * M + r) * H + h) * 32 + lane;
        const float2 kv = load_pair(k_proj, pair_off);
        const float2 vv = load_pair(v_proj, pair_off);
        const float k_sq = warp_sum(kv.x * kv.x + kv.y * kv.y);
        const float kr = __shfl_sync(0xffffffff, rsqrtf(k_sq * (1.0f / 64.0f) + eps), 0);
        if (lane == 0 && kr_out != nullptr) kr_out[(size_t)nh * M + r] = kr;
        s_k[r][2 * lane] = kv.x * kr * kwv.x;
        s_k[r][2 * lane + 1] = kv.y * kr * kwv.y;
        s_v[r][2 * lane] = vv.x;
        s_v[r][2 * lane + 1] = vv.y;
    }
    __syncthreads();

    // Phase 2: each warp processes 8 query rows i = wid*8 + k
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int i = wid * 8 + k;
        const size_t pair_off = ((size_t)(n * M + i) * H + h) * 32 + lane;
        const float2 qv = load_pair(q_proj, pair_off);
        const float q_sq = warp_sum(qv.x * qv.x + qv.y * qv.y);
        const float qr = __shfl_sync(0xffffffff, rsqrtf(q_sq * (1.0f / 64.0f) + eps), 0);
        if (lane == 0 && qr_out != nullptr) qr_out[(size_t)nh * M + i] = qr;
        const float qhx = qv.x * qr * qwv.x;
        const float qhy = qv.y * qr * qwv.y;

        float mx = -1e30f;
        for (int j = 0; j < M; ++j) {
            const float dot = warp_sum(qhx * s_k[j][2 * lane] + qhy * s_k[j][2 * lane + 1]) * SCALE;
            if (lane == 0) {
                s_p[wid][j] = dot;
                if (dot > mx) mx = dot;
            }
        }
        if (lane == 0) {
            float sum_e = 0.0f;
            for (int j = 0; j < M; ++j) {
                const float e = __expf(s_p[wid][j] - mx);
                s_p[wid][j] = e;
                sum_e += e;
            }
            const float inv = 1.0f / sum_e;
            for (int j = 0; j < M; ++j) {
                const float p = s_p[wid][j] * inv;
                s_p[wid][j] = p;
                if (probs_out != nullptr) probs_out[((size_t)nh * M + i) * M + j] = p;
            }
        }
        __syncwarp();

        float ox = 0.0f, oy = 0.0f;
        for (int j = 0; j < M; ++j) {
            const float p = s_p[wid][j];
            ox = fmaf(p, s_v[j][2 * lane], ox);
            oy = fmaf(p, s_v[j][2 * lane + 1], oy);
        }
        store_pair(out, pair_off, ox, oy);
        __syncwarp();
    }
}

template <typename T>
__global__ void piston_self_attn_bwd_kernel(
    const T* __restrict__ q_proj,      // [N, 32, H, 64]
    const T* __restrict__ k_proj,      // [N, 32, H, 64]
    const T* __restrict__ v_proj,      // [N, 32, H, 64]
    const float* __restrict__ qw,      // [64]
    const float* __restrict__ kw,      // [64]
    const float* __restrict__ probs,   // [N*H, 32, 32]
    const float* __restrict__ q_rstd,  // [N*H, 32]
    const float* __restrict__ k_rstd,  // [N*H, 32]
    const T* __restrict__ dout,        // [N, 32, H, 64]
    T* __restrict__ dq_proj,           // [N, 32, H, 64]
    T* __restrict__ dk_proj,           // [N, 32, H, 64]
    T* __restrict__ dv_proj,           // [N, 32, H, 64]
    float* __restrict__ part_qw,       // [G, 64]
    float* __restrict__ part_kw,       // [G, 64]
    int NH,
    int H
) {
    constexpr int M = 32;
    constexpr float SCALE = 0.125f;
    const int bid = blockIdx.x;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    __shared__ float s_qh[M][64];
    __shared__ float s_kh[M][64];
    __shared__ float s_v[M][64];
    __shared__ float s_do[M][64];
    __shared__ float s_ds[M][M];

    const float2 qwv = load_pair(qw, lane);
    const float2 kwv = load_pair(kw, lane);
    float acc_qwx = 0.0f, acc_qwy = 0.0f;
    float acc_kwx = 0.0f, acc_kwy = 0.0f;

    for (int nh = bid; nh < NH; nh += gridDim.x) {
        const int n = nh / H;
        const int h = nh % H;

        // Load normalized Q, K, raw V, dout into SMEM (8 rows per warp)
        float2 qv_loc[8], kv_loc[8];
        float qr_loc[8], kr_loc[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int r = wid * 8 + k;
            const size_t pair_off = ((size_t)(n * M + r) * H + h) * 32 + lane;
            qv_loc[k] = load_pair(q_proj, pair_off);
            kv_loc[k] = load_pair(k_proj, pair_off);
            const float2 vv = load_pair(v_proj, pair_off);
            const float2 dv = load_pair(dout, pair_off);
            qr_loc[k] = q_rstd[(size_t)nh * M + r];
            kr_loc[k] = k_rstd[(size_t)nh * M + r];
            s_qh[r][2 * lane] = qv_loc[k].x * qr_loc[k] * qwv.x;
            s_qh[r][2 * lane + 1] = qv_loc[k].y * qr_loc[k] * qwv.y;
            s_kh[r][2 * lane] = kv_loc[k].x * kr_loc[k] * kwv.x;
            s_kh[r][2 * lane + 1] = kv_loc[k].y * kr_loc[k] * kwv.y;
            s_v[r][2 * lane] = vv.x;
            s_v[r][2 * lane + 1] = vv.y;
            s_do[r][2 * lane] = dv.x;
            s_do[r][2 * lane + 1] = dv.y;
        }
        __syncthreads();

        // Pass 1: compute s_ds[i][j] and dq_proj[i] for each warp's 8 rows
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int i = wid * 8 + k;
            const float dox = s_do[i][2 * lane];
            const float doy = s_do[i][2 * lane + 1];
            float dot_p = 0.0f;
            for (int j = 0; j < M; ++j) {
                const float dp = warp_sum(dox * s_v[j][2 * lane] + doy * s_v[j][2 * lane + 1]);
                if (lane == 0) {
                    const float p = probs[((size_t)nh * M + i) * M + j];
                    s_ds[i][j] = dp;
                    dot_p = fmaf(p, dp, dot_p);
                }
            }
            if (lane == 0) {
                for (int j = 0; j < M; ++j) {
                    const float p = probs[((size_t)nh * M + i) * M + j];
                    s_ds[i][j] = p * (s_ds[i][j] - dot_p) * SCALE;
                }
            }
            __syncwarp();

            float dqhx = 0.0f, dqhy = 0.0f;
            for (int j = 0; j < M; ++j) {
                const float ds = s_ds[i][j];
                dqhx = fmaf(ds, s_kh[j][2 * lane], dqhx);
                dqhy = fmaf(ds, s_kh[j][2 * lane + 1], dqhy);
            }
            acc_qwx = fmaf(dqhx, qv_loc[k].x * qr_loc[k], acc_qwx);
            acc_qwy = fmaf(dqhy, qv_loc[k].y * qr_loc[k], acc_qwy);

            const float gnx = dqhx * qwv.x;
            const float gny = dqhy * qwv.y;
            const float dot_g = warp_sum(gnx * qv_loc[k].x + gny * qv_loc[k].y);
            const float coeff = __shfl_sync(0xffffffff, dot_g * (qr_loc[k] * qr_loc[k]) * (1.0f / 64.0f), 0);
            const size_t pair_off = ((size_t)(n * M + i) * H + h) * 32 + lane;
            store_pair(
                dq_proj,
                pair_off,
                qr_loc[k] * (gnx - coeff * qv_loc[k].x),
                qr_loc[k] * (gny - coeff * qv_loc[k].y)
            );
        }
        __syncthreads();

        // Pass 2: compute dv_proj[j] and dk_proj[j] for each warp's 8 columns
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int j = wid * 8 + k;
            float dvx = 0.0f, dvy = 0.0f;
            float dkhx = 0.0f, dkhy = 0.0f;
            for (int i = 0; i < M; ++i) {
                const float p = probs[((size_t)nh * M + i) * M + j];
                const float ds = s_ds[i][j];
                dvx = fmaf(p, s_do[i][2 * lane], dvx);
                dvy = fmaf(p, s_do[i][2 * lane + 1], dvy);
                dkhx = fmaf(ds, s_qh[i][2 * lane], dkhx);
                dkhy = fmaf(ds, s_qh[i][2 * lane + 1], dkhy);
            }
            const size_t pair_off = ((size_t)(n * M + j) * H + h) * 32 + lane;
            store_pair(dv_proj, pair_off, dvx, dvy);

            acc_kwx = fmaf(dkhx, kv_loc[k].x * kr_loc[k], acc_kwx);
            acc_kwy = fmaf(dkhy, kv_loc[k].y * kr_loc[k], acc_kwy);

            const float gnx = dkhx * kwv.x;
            const float gny = dkhy * kwv.y;
            const float dot_g = warp_sum(gnx * kv_loc[k].x + gny * kv_loc[k].y);
            const float coeff = __shfl_sync(0xffffffff, dot_g * (kr_loc[k] * kr_loc[k]) * (1.0f / 64.0f), 0);
            store_pair(
                dk_proj,
                pair_off,
                kr_loc[k] * (gnx - coeff * kv_loc[k].x),
                kr_loc[k] * (gny - coeff * kv_loc[k].y)
            );
        }
        __syncthreads();
    }

    // Reuse s_qh[0..3][0..63] and s_kh[0..3][0..63] to reduce acc_qw / acc_kw across 4 warps
    s_qh[wid][2 * lane] = acc_qwx;
    s_qh[wid][2 * lane + 1] = acc_qwy;
    s_kh[wid][2 * lane] = acc_kwx;
    s_kh[wid][2 * lane + 1] = acc_kwy;
    __syncthreads();
    if (wid == 0) {
        const int i0 = 2 * lane, i1 = i0 + 1;
        float q0 = 0.0f, q1 = 0.0f, k0 = 0.0f, k1 = 0.0f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            q0 += s_qh[r][i0]; q1 += s_qh[r][i1];
            k0 += s_kh[r][i0]; k1 += s_kh[r][i1];
        }
        part_qw[(size_t)bid * 64 + i0] = q0;
        part_qw[(size_t)bid * 64 + i1] = q1;
        part_kw[(size_t)bid * 64 + i0] = k0;
        part_kw[(size_t)bid * 64 + i1] = k1;
    }
}

// ============================================================================
// Op 4: pistol_q_norm_xattn (Online FlashAttn PerHeadRMSNorm(Q) + GQA Cross-Attn)
// ============================================================================

template <typename T>
__global__ void q_norm_xattn_fwd_kernel(
    const T* __restrict__ q_proj,      // [N, M, H_q, 64]
    const float* __restrict__ qw,      // [64]
    const T* __restrict__ k_raw,       // [N, H_kv, L, 64]
    const T* __restrict__ v_raw,       // [N, H_kv, L, 64]
    const bool* __restrict__ k_valid,  // [N, L] or nullptr
    T* __restrict__ out,               // [N, M, H_q, 64]
    float* __restrict__ lse_out,       // [N*M*H_q] or nullptr
    float* __restrict__ qr_out,        // [N*M*H_q] or nullptr
    int N,
    int M,
    int H_q,
    int H_kv,
    int L,
    float eps
) {
    constexpr int WPB = 4;
    constexpr float SCALE = 0.125f;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nmh = blockIdx.x * WPB + wid;
    const int total = N * M * H_q;
    if (nmh >= total) return;

    const int hq = nmh % H_q;
    const int nm = nmh / H_q;
    const int n = nm / M;
    const int hkv = hq / (H_q / H_kv);

    const float2 qv = load_pair(q_proj, (size_t)nmh * 32 + lane);
    const float2 qwv = load_pair(qw, lane);
    const float q_sq = warp_sum(qv.x * qv.x + qv.y * qv.y);
    const float qr = __shfl_sync(0xffffffff, rsqrtf(q_sq * (1.0f / 64.0f) + eps), 0);
    if (lane == 0 && qr_out != nullptr) qr_out[nmh] = qr;
    const float qhx = qv.x * qr * qwv.x;
    const float qhy = qv.y * qr * qwv.y;

    const size_t kv_base = ((size_t)n * H_kv + hkv) * L * 32;
    const size_t mask_base = (size_t)n * L;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float ox = 0.0f, oy = 0.0f;

    for (int l = 0; l < L; ++l) {
        if (k_valid != nullptr && !k_valid[mask_base + l]) continue;
        const float2 kv = load_pair(k_raw, kv_base + (size_t)l * 32 + lane);
        const float2 vv = load_pair(v_raw, kv_base + (size_t)l * 32 + lane);
        const float s = __shfl_sync(0xffffffff, warp_sum(qhx * kv.x + qhy * kv.y) * SCALE, 0);
        const float new_m = fmaxf(m_max, s);
        const float alpha = (l_sum > 0.0f) ? __expf(m_max - new_m) : 0.0f;
        const float beta = __expf(s - new_m);
        l_sum = fmaf(l_sum, alpha, beta);
        ox = fmaf(ox, alpha, beta * vv.x);
        oy = fmaf(oy, alpha, beta * vv.y);
        m_max = new_m;
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    store_pair(out, (size_t)nmh * 32 + lane, ox * inv_l, oy * inv_l);
    if (lane == 0 && lse_out != nullptr) {
        lse_out[nmh] = (l_sum > 0.0f) ? (m_max + logf(l_sum)) : -1e30f;
    }
}

template <typename T>
__global__ void q_norm_xattn_bwd_q_kernel(
    const T* __restrict__ q_proj,      // [N, M, H_q, 64]
    const float* __restrict__ qw,      // [64]
    const T* __restrict__ k_raw,       // [N, H_kv, L, 64]
    const T* __restrict__ v_raw,       // [N, H_kv, L, 64]
    const bool* __restrict__ k_valid,  // [N, L] or nullptr
    const T* __restrict__ out,         // [N, M, H_q, 64]
    const float* __restrict__ lse,     // [N*M*H_q]
    const float* __restrict__ q_rstd,  // [N*M*H_q]
    const T* __restrict__ dout,        // [N, M, H_q, 64]
    T* __restrict__ dq_proj,           // [N, M, H_q, 64]
    float* __restrict__ d_out_dot,     // [N*M*H_q] (saved D_i for bwd_kv!)
    float* __restrict__ part_qw,       // [G, 64]
    int N,
    int M,
    int H_q,
    int H_kv,
    int L
) {
    constexpr int WPB = 4;
    constexpr float SCALE = 0.125f;
    const int bid = blockIdx.x;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int total = N * M * H_q;

    __shared__ float s_qw[WPB][64];
    const float2 qwv = load_pair(qw, lane);
    float acc_qwx = 0.0f, acc_qwy = 0.0f;

    for (int nmh = bid * WPB + wid; nmh < total; nmh += gridDim.x * WPB) {
        const int hq = nmh % H_q;
        const int nm = nmh / H_q;
        const int n = nm / M;
        const int hkv = hq / (H_q / H_kv);

        const float2 qv = load_pair(q_proj, (size_t)nmh * 32 + lane);
        const float2 ov = load_pair(out, (size_t)nmh * 32 + lane);
        const float2 dov = load_pair(dout, (size_t)nmh * 32 + lane);
        const float qr = q_rstd[nmh];
        const float lse_i = lse[nmh];
        const float qhx = qv.x * qr * qwv.x;
        const float qhy = qv.y * qr * qwv.y;

        const float Di = __shfl_sync(0xffffffff, warp_sum(dov.x * ov.x + dov.y * ov.y), 0);
        if (lane == 0) d_out_dot[nmh] = Di;

        const size_t kv_base = ((size_t)n * H_kv + hkv) * L * 32;
        const size_t mask_base = (size_t)n * L;

        float dqhx = 0.0f, dqhy = 0.0f;
        for (int l = 0; l < L; ++l) {
            if (k_valid != nullptr && !k_valid[mask_base + l]) continue;
            const float2 kv = load_pair(k_raw, kv_base + (size_t)l * 32 + lane);
            const float2 vv = load_pair(v_raw, kv_base + (size_t)l * 32 + lane);
            const float s = __shfl_sync(0xffffffff, warp_sum(qhx * kv.x + qhy * kv.y) * SCALE, 0);
            const float dp = __shfl_sync(0xffffffff, warp_sum(dov.x * vv.x + dov.y * vv.y), 0);
            const float p = __expf(s - lse_i);
            const float ds = p * (dp - Di) * SCALE;
            dqhx = fmaf(ds, kv.x, dqhx);
            dqhy = fmaf(ds, kv.y, dqhy);
        }

        acc_qwx = fmaf(dqhx, qv.x * qr, acc_qwx);
        acc_qwy = fmaf(dqhy, qv.y * qr, acc_qwy);

        const float gnx = dqhx * qwv.x;
        const float gny = dqhy * qwv.y;
        const float dot_g = warp_sum(gnx * qv.x + gny * qv.y);
        const float coeff = __shfl_sync(0xffffffff, dot_g * (qr * qr) * (1.0f / 64.0f), 0);
        store_pair(dq_proj, (size_t)nmh * 32 + lane, qr * (gnx - coeff * qv.x), qr * (gny - coeff * qv.y));
    }

    s_qw[wid][2 * lane] = acc_qwx;
    s_qw[wid][2 * lane + 1] = acc_qwy;
    __syncthreads();
    if (wid == 0) {
        const int i0 = 2 * lane, i1 = i0 + 1;
        float w0 = 0.0f, w1 = 0.0f;
        #pragma unroll
        for (int r = 0; r < WPB; ++r) { w0 += s_qw[r][i0]; w1 += s_qw[r][i1]; }
        part_qw[(size_t)bid * 64 + i0] = w0;
        part_qw[(size_t)bid * 64 + i1] = w1;
    }
}

template <typename T>
__global__ void q_norm_xattn_bwd_kv_kernel(
    const T* __restrict__ q_proj,      // [N, M, H_q, 64]
    const float* __restrict__ qw,      // [64]
    const T* __restrict__ k_raw,       // [N, H_kv, L, 64]
    const T* __restrict__ v_raw,       // [N, H_kv, L, 64]
    const bool* __restrict__ k_valid,  // [N, L] or nullptr
    const float* __restrict__ lse,     // [N*M*H_q]
    const float* __restrict__ q_rstd,  // [N*M*H_q]
    const float* __restrict__ d_dot,   // [N*M*H_q]
    const T* __restrict__ dout,        // [N, M, H_q, 64]
    T* __restrict__ dk_raw,            // [N, H_kv, L, 64]
    T* __restrict__ dv_raw,            // [N, H_kv, L, 64]
    int N,
    int M,
    int H_q,
    int H_kv,
    int L
) {
    constexpr int WPB = 4;
    constexpr float SCALE = 0.125f;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nkl = blockIdx.x * WPB + wid;
    const int total = N * H_kv * L;
    if (nkl >= total) return;

    const int l = nkl % L;
    const int nk = nkl / L;
    const int hkv = nk % H_kv;
    const int n = nk / H_kv;
    const int n_rep = H_q / H_kv;

    if (k_valid != nullptr && !k_valid[(size_t)n * L + l]) {
        store_pair(dk_raw, (size_t)nkl * 32 + lane, 0.0f, 0.0f);
        store_pair(dv_raw, (size_t)nkl * 32 + lane, 0.0f, 0.0f);
        return;
    }

    const float2 kv = load_pair(k_raw, (size_t)nkl * 32 + lane);
    const float2 vv = load_pair(v_raw, (size_t)nkl * 32 + lane);
    const float2 qwv = load_pair(qw, lane);

    float dkx = 0.0f, dky = 0.0f;
    float dvx = 0.0f, dvy = 0.0f;

    for (int rep = 0; rep < n_rep; ++rep) {
        const int hq = hkv * n_rep + rep;
        for (int m = 0; m < M; ++m) {
            const int nmh = (n * M + m) * H_q + hq;
            const float2 qv = load_pair(q_proj, (size_t)nmh * 32 + lane);
            const float2 dov = load_pair(dout, (size_t)nmh * 32 + lane);
            const float qr = q_rstd[nmh];
            const float qhx = qv.x * qr * qwv.x;
            const float qhy = qv.y * qr * qwv.y;

            const float s = __shfl_sync(0xffffffff, warp_sum(qhx * kv.x + qhy * kv.y) * SCALE, 0);
            const float dp = __shfl_sync(0xffffffff, warp_sum(dov.x * vv.x + dov.y * vv.y), 0);
            const float p = __expf(s - lse[nmh]);
            const float ds = p * (dp - d_dot[nmh]) * SCALE;
            dvx = fmaf(p, dov.x, dvx);
            dvy = fmaf(p, dov.y, dvy);
            dkx = fmaf(ds, qhx, dkx);
            dky = fmaf(ds, qhy, dky);
        }
    }

    store_pair(dk_raw, (size_t)nkl * 32 + lane, dkx, dky);
    store_pair(dv_raw, (size_t)nkl * 32 + lane, dvx, dvy);
}

// ============================================================================
// Op 5: pistol_world_cross_attn (Stage-3 Multi-Segment GQA 32-Piston Cross-Attn)
// ============================================================================

template <typename T>
__global__ void world_cross_attn_fwd_kernel(
    const T* __restrict__ qw_proj,     // [B, T, H_q, 64]
    const float* __restrict__ qw,      // [64]
    const T* __restrict__ kp_all,      // [N_seg, H_kv, M, 64]
    const T* __restrict__ vp_all,      // [N_seg, H_kv, M, 64]
    const int32_t* __restrict__ seg_of_tok, // [B, T] (-1 => zero)
    T* __restrict__ out,               // [B, T, H_q, 64]
    float* __restrict__ lse_out,       // [B*T*H_q] or nullptr
    float* __restrict__ qr_out,        // [B*T*H_q] or nullptr
    int BT,
    int H_q,
    int H_kv,
    int M,
    float eps
) {
    constexpr int WPB = 4;
    constexpr float SCALE = 0.125f;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int bth = blockIdx.x * WPB + wid;
    const int total = BT * H_q;
    if (bth >= total) return;

    const int hq = bth % H_q;
    const int bt = bth / H_q;
    const int seg = seg_of_tok[bt];
    if (seg < 0) {
        store_pair(out, (size_t)bth * 32 + lane, 0.0f, 0.0f);
        if (lane == 0 && lse_out != nullptr) {
            lse_out[bth] = -1e30f;
            qr_out[bth] = 0.0f;
        }
        return;
    }

    const int hkv = hq / (H_q / H_kv);
    const float2 qv = load_pair(qw_proj, (size_t)bth * 32 + lane);
    const float2 qwv = load_pair(qw, lane);
    const float q_sq = warp_sum(qv.x * qv.x + qv.y * qv.y);
    const float qr = __shfl_sync(0xffffffff, rsqrtf(q_sq * (1.0f / 64.0f) + eps), 0);
    if (lane == 0 && qr_out != nullptr) qr_out[bth] = qr;
    const float qhx = qv.x * qr * qwv.x;
    const float qhy = qv.y * qr * qwv.y;

    const size_t kv_base = ((size_t)seg * H_kv + hkv) * M * 32;
    float m_max = -1e30f;
    float l_sum = 0.0f;
    float ox = 0.0f, oy = 0.0f;

    for (int m = 0; m < M; ++m) {
        const float2 kv = load_pair(kp_all, kv_base + (size_t)m * 32 + lane);
        const float2 vv = load_pair(vp_all, kv_base + (size_t)m * 32 + lane);
        const float s = __shfl_sync(0xffffffff, warp_sum(qhx * kv.x + qhy * kv.y) * SCALE, 0);
        const float new_m = fmaxf(m_max, s);
        const float alpha = (l_sum > 0.0f) ? __expf(m_max - new_m) : 0.0f;
        const float beta = __expf(s - new_m);
        l_sum = fmaf(l_sum, alpha, beta);
        ox = fmaf(ox, alpha, beta * vv.x);
        oy = fmaf(oy, alpha, beta * vv.y);
        m_max = new_m;
    }

    const float inv_l = 1.0f / l_sum;
    store_pair(out, (size_t)bth * 32 + lane, ox * inv_l, oy * inv_l);
    if (lane == 0 && lse_out != nullptr) lse_out[bth] = m_max + logf(l_sum);
}

template <typename T>
__global__ void world_cross_attn_bwd_q_kernel(
    const T* __restrict__ qw_proj,     // [B, T, H_q, 64]
    const float* __restrict__ qw,      // [64]
    const T* __restrict__ kp_all,      // [N_seg, H_kv, M, 64]
    const T* __restrict__ vp_all,      // [N_seg, H_kv, M, 64]
    const int32_t* __restrict__ seg_of_tok, // [B, T]
    const T* __restrict__ out,         // [B, T, H_q, 64]
    const float* __restrict__ lse,     // [B*T*H_q]
    const float* __restrict__ q_rstd,  // [B*T*H_q]
    const T* __restrict__ dout,        // [B, T, H_q, 64]
    T* __restrict__ dqw_proj,          // [B, T, H_q, 64]
    float* __restrict__ d_dot_out,     // [B*T*H_q]
    float* __restrict__ part_qw,       // [G, 64]
    int BT,
    int H_q,
    int H_kv,
    int M
) {
    constexpr int WPB = 4;
    constexpr float SCALE = 0.125f;
    const int bid = blockIdx.x;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int total = BT * H_q;

    __shared__ float s_qw[WPB][64];
    const float2 qwv = load_pair(qw, lane);
    float acc_qwx = 0.0f, acc_qwy = 0.0f;

    for (int bth = bid * WPB + wid; bth < total; bth += gridDim.x * WPB) {
        const int hq = bth % H_q;
        const int bt = bth / H_q;
        const int seg = seg_of_tok[bt];
        if (seg < 0) {
            store_pair(dqw_proj, (size_t)bth * 32 + lane, 0.0f, 0.0f);
            if (lane == 0) d_dot_out[bth] = 0.0f;
            continue;
        }
        const int hkv = hq / (H_q / H_kv);
        const float2 qv = load_pair(qw_proj, (size_t)bth * 32 + lane);
        const float2 ov = load_pair(out, (size_t)bth * 32 + lane);
        const float2 dov = load_pair(dout, (size_t)bth * 32 + lane);
        const float qr = q_rstd[bth];
        const float lse_i = lse[bth];
        const float qhx = qv.x * qr * qwv.x;
        const float qhy = qv.y * qr * qwv.y;

        const float Di = __shfl_sync(0xffffffff, warp_sum(dov.x * ov.x + dov.y * ov.y), 0);
        if (lane == 0) d_dot_out[bth] = Di;

        const size_t kv_base = ((size_t)seg * H_kv + hkv) * M * 32;
        float dqhx = 0.0f, dqhy = 0.0f;
        for (int m = 0; m < M; ++m) {
            const float2 kv = load_pair(kp_all, kv_base + (size_t)m * 32 + lane);
            const float2 vv = load_pair(vp_all, kv_base + (size_t)m * 32 + lane);
            const float s = __shfl_sync(0xffffffff, warp_sum(qhx * kv.x + qhy * kv.y) * SCALE, 0);
            const float dp = __shfl_sync(0xffffffff, warp_sum(dov.x * vv.x + dov.y * vv.y), 0);
            const float p = __expf(s - lse_i);
            const float ds = p * (dp - Di) * SCALE;
            dqhx = fmaf(ds, kv.x, dqhx);
            dqhy = fmaf(ds, kv.y, dqhy);
        }

        acc_qwx = fmaf(dqhx, qv.x * qr, acc_qwx);
        acc_qwy = fmaf(dqhy, qv.y * qr, acc_qwy);

        const float gnx = dqhx * qwv.x;
        const float gny = dqhy * qwv.y;
        const float dot_g = warp_sum(gnx * qv.x + gny * qv.y);
        const float coeff = __shfl_sync(0xffffffff, dot_g * (qr * qr) * (1.0f / 64.0f), 0);
        store_pair(dqw_proj, (size_t)bth * 32 + lane, qr * (gnx - coeff * qv.x), qr * (gny - coeff * qv.y));
    }

    s_qw[wid][2 * lane] = acc_qwx;
    s_qw[wid][2 * lane + 1] = acc_qwy;
    __syncthreads();
    if (wid == 0) {
        const int i0 = 2 * lane, i1 = i0 + 1;
        float w0 = 0.0f, w1 = 0.0f;
        #pragma unroll
        for (int r = 0; r < WPB; ++r) { w0 += s_qw[r][i0]; w1 += s_qw[r][i1]; }
        part_qw[(size_t)bid * 64 + i0] = w0;
        part_qw[(size_t)bid * 64 + i1] = w1;
    }
}

template <typename T>
__global__ void world_cross_attn_bwd_kv_kernel(
    const T* __restrict__ qw_proj,     // [B, T, H_q, 64]
    const float* __restrict__ qw,      // [64]
    const T* __restrict__ kp_all,      // [N_seg, H_kv, M, 64]
    const T* __restrict__ vp_all,      // [N_seg, H_kv, M, 64]
    const int32_t* __restrict__ seg_of_tok, // [B, T]
    const int32_t* __restrict__ seg_b, // [N_seg]
    const int32_t* __restrict__ seg_c0,// [N_seg]
    const int32_t* __restrict__ seg_c1,// [N_seg]
    const float* __restrict__ lse,     // [B*T*H_q]
    const float* __restrict__ q_rstd,  // [B*T*H_q]
    const float* __restrict__ d_dot,   // [B*T*H_q]
    const T* __restrict__ dout,        // [B, T, H_q, 64]
    T* __restrict__ dkp_all,           // [N_seg, H_kv, M, 64]
    T* __restrict__ dvp_all,           // [N_seg, H_kv, M, 64]
    int T_len,
    int H_q,
    int H_kv,
    int M,
    int N_seg
) {
    constexpr int WPB = 4;
    constexpr float SCALE = 0.125f;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int shm = blockIdx.x * WPB + wid;
    const int total = N_seg * H_kv * M;
    if (shm >= total) return;

    const int m = shm % M;
    const int sh = shm / M;
    const int hkv = sh % H_kv;
    const int seg = sh / H_kv;
    const int n_rep = H_q / H_kv;

    const int b = seg_b[seg];
    const int c0 = seg_c0[seg];
    const int c1 = seg_c1[seg];

    const float2 kv = load_pair(kp_all, (size_t)shm * 32 + lane);
    const float2 vv = load_pair(vp_all, (size_t)shm * 32 + lane);
    const float2 qwv = load_pair(qw, lane);

    float dkx = 0.0f, dky = 0.0f;
    float dvx = 0.0f, dvy = 0.0f;

    for (int t = c0; t < c1; ++t) {
        const int bt = b * T_len + t;
        if (seg_of_tok[bt] != seg) continue;
        for (int rep = 0; rep < n_rep; ++rep) {
            const int hq = hkv * n_rep + rep;
            const int bth = bt * H_q + hq;
            const float2 qv = load_pair(qw_proj, (size_t)bth * 32 + lane);
            const float2 dov = load_pair(dout, (size_t)bth * 32 + lane);
            const float qr = q_rstd[bth];
            const float qhx = qv.x * qr * qwv.x;
            const float qhy = qv.y * qr * qwv.y;

            const float s = __shfl_sync(0xffffffff, warp_sum(qhx * kv.x + qhy * kv.y) * SCALE, 0);
            const float dp = __shfl_sync(0xffffffff, warp_sum(dov.x * vv.x + dov.y * vv.y), 0);
            const float p = __expf(s - lse[bth]);
            const float ds = p * (dp - d_dot[bth]) * SCALE;
            dvx = fmaf(p, dov.x, dvx);
            dvy = fmaf(p, dov.y, dvy);
            dkx = fmaf(ds, qhx, dkx);
            dky = fmaf(ds, qhy, dky);
        }
    }

    store_pair(dkp_all, (size_t)shm * 32 + lane, dkx, dky);
    store_pair(dvp_all, (size_t)shm * 32 + lane, dvx, dvy);
}

// ============================================================================
// Op 6: pistol_swiglu
// ============================================================================

__global__ void swiglu_fwd_bf16x2_kernel(
    const __nv_bfloat162* __restrict__ gate, const __nv_bfloat162* __restrict__ up, __nv_bfloat162* __restrict__ out, size_t n2
) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n2) return;
    const float2 g = __bfloat1622float2(gate[i]);
    const float2 u = __bfloat1622float2(up[i]);
    out[i] = __floats2bfloat162_rn((g.x / (1.0f + __expf(-g.x))) * u.x, (g.y / (1.0f + __expf(-g.y))) * u.y);
}

__global__ void swiglu_bwd_bf16x2_kernel(
    const __nv_bfloat162* __restrict__ gate, const __nv_bfloat162* __restrict__ up,
    const __nv_bfloat162* __restrict__ dout, __nv_bfloat162* __restrict__ dgate, __nv_bfloat162* __restrict__ dup, size_t n2
) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n2) return;
    const float2 g = __bfloat1622float2(gate[i]);
    const float2 u = __bfloat1622float2(up[i]);
    const float2 d = __bfloat1622float2(dout[i]);
    const float s0 = 1.0f / (1.0f + __expf(-g.x));
    const float s1 = 1.0f / (1.0f + __expf(-g.y));
    dgate[i] = __floats2bfloat162_rn(d.x * u.x * s0 * (1.0f + g.x * (1.0f - s0)), d.y * u.y * s1 * (1.0f + g.y * (1.0f - s1)));
    dup[i] = __floats2bfloat162_rn(d.x * g.x * s0, d.y * g.y * s1);
}

__global__ void swiglu_fwd_f32_kernel(const float* __restrict__ gate, const float* __restrict__ up, float* __restrict__ out, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = gate[i];
    out[i] = (g / (1.0f + expf(-g))) * up[i];
}

__global__ void swiglu_bwd_f32_kernel(
    const float* __restrict__ gate, const float* __restrict__ up, const float* __restrict__ dout,
    float* __restrict__ dgate, float* __restrict__ dup, size_t n
) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = gate[i], u = up[i], d = dout[i];
    const float s = 1.0f / (1.0f + expf(-g));
    dgate[i] = d * u * s * (1.0f + g * (1.0f - s));
    dup[i] = d * g * s;
}

// ============================================================================
// Op 7: pistol_small_moe (Zero-atomic L2-resident Small-Batch Top-2 Micro-MoE)
// ============================================================================

__global__ void moe_bucket_kernel(
    const int64_t* __restrict__ idx,      // [N, 2]
    const float* __restrict__ weights,    // [N, 2]
    int32_t* __restrict__ exp_cnt,        // [E]
    int32_t* __restrict__ exp_tok,        // [E, 2*N]
    int32_t* __restrict__ exp_slot,       // [E, 2*N]
    float* __restrict__ exp_w,            // [E, 2*N]
    int N,
    int E
) {
    const int e = threadIdx.x;
    if (e >= E) return;
    const int stride = 2 * N;
    int cnt = 0;
    for (int n = 0; n < N; ++n) {
        if (idx[2 * n] == e) {
            exp_tok[e * stride + cnt] = n;
            exp_slot[e * stride + cnt] = 0;
            exp_w[e * stride + cnt] = weights[2 * n];
            ++cnt;
        }
        if (idx[2 * n + 1] == e) {
            exp_tok[e * stride + cnt] = n;
            exp_slot[e * stride + cnt] = 1;
            exp_w[e * stride + cnt] = weights[2 * n + 1];
            ++cnt;
        }
    }
    exp_cnt[e] = cnt;
}

template <typename T>
__global__ void moe_gu_swiglu_fwd_kernel(
    const T* __restrict__ z,              // [N, 512]
    const T* __restrict__ w_gate,         // [E, 256, 512]
    const T* __restrict__ w_up,           // [E, 256, 512]
    const int32_t* __restrict__ exp_cnt,  // [E]
    const int32_t* __restrict__ exp_tok,  // [E, 2*N]
    const int32_t* __restrict__ exp_slot, // [E, 2*N]
    T* __restrict__ act_buf,              // [N, 2, 256]
    T* __restrict__ g_buf,                // [N, 2, 256] or nullptr
    T* __restrict__ u_buf,                // [N, 2, 256] or nullptr
    int N,
    int H
) {
    const int e = blockIdx.y;
    const int cnt = exp_cnt[e];
    if (cnt == 0) return;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = blockIdx.x * 4 + wid;
    if (h >= H) return;

    const size_t w_base = ((size_t)e * H + h) * 256; // 256 pairs = 512 dims
    float2 wg[8], wu[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        wg[k] = load_pair(w_gate, w_base + k * 32 + lane);
        wu[k] = load_pair(w_up, w_base + k * 32 + lane);
    }

    const int stride = 2 * N;
    for (int j = 0; j < cnt; ++j) {
        const int n = exp_tok[e * stride + j];
        const int slot = exp_slot[e * stride + j];
        const size_t z_base = (size_t)n * 256;
        float g_acc = 0.0f, u_acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float2 zv = load_pair(z, z_base + k * 32 + lane);
            g_acc = fmaf(wg[k].x, zv.x, fmaf(wg[k].y, zv.y, g_acc));
            u_acc = fmaf(wu[k].x, zv.x, fmaf(wu[k].y, zv.y, u_acc));
        }
        const float g = warp_sum(g_acc);
        const float u = warp_sum(u_acc);
        if (lane == 0) {
            const size_t out_idx = ((size_t)n * 2 + slot) * H + h;
            const float act = (g / (1.0f + __expf(-g))) * u;
            if constexpr (std::is_same_v<T, __nv_bfloat16>) {
                act_buf[out_idx] = __float2bfloat16(act);
                if (g_buf != nullptr) {
                    g_buf[out_idx] = __float2bfloat16(g);
                    u_buf[out_idx] = __float2bfloat16(u);
                }
            } else {
                act_buf[out_idx] = act;
                if (g_buf != nullptr) {
                    g_buf[out_idx] = g;
                    u_buf[out_idx] = u;
                }
            }
        }
    }
}

template <typename T>
__global__ void moe_down_fwd_kernel(
    const T* __restrict__ act_buf,        // [N, 2, 256]
    const T* __restrict__ w_down,         // [E, 512, 256]
    const int32_t* __restrict__ exp_cnt,  // [E]
    const int32_t* __restrict__ exp_tok,  // [E, 2*N]
    const int32_t* __restrict__ exp_slot, // [E, 2*N]
    T* __restrict__ y_pair,               // [N, 2, 512]
    int N,
    int D,
    int H
) {
    const int e = blockIdx.y;
    const int cnt = exp_cnt[e];
    if (cnt == 0) return;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int d = blockIdx.x * 4 + wid;
    if (d >= D) return;

    const size_t w_base = ((size_t)e * D + d) * 128; // 128 pairs = 256 dims
    float2 wd[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        wd[k] = load_pair(w_down, w_base + k * 32 + lane);
    }

    const int stride = 2 * N;
    for (int j = 0; j < cnt; ++j) {
        const int n = exp_tok[e * stride + j];
        const int slot = exp_slot[e * stride + j];
        const size_t a_base = ((size_t)n * 2 + slot) * 128;
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 av = load_pair(act_buf, a_base + k * 32 + lane);
            acc = fmaf(wd[k].x, av.x, fmaf(wd[k].y, av.y, acc));
        }
        const float y = warp_sum(acc);
        if (lane == 0) {
            const size_t out_idx = ((size_t)n * 2 + slot) * D + d;
            if constexpr (std::is_same_v<T, __nv_bfloat16>) {
                y_pair[out_idx] = __float2bfloat16(y);
            } else {
                y_pair[out_idx] = y;
            }
        }
    }
}

template <typename T>
__global__ void moe_combine_fwd_kernel(
    const T* __restrict__ y_pair,         // [N, 2, D]
    const float* __restrict__ weights,    // [N, 2]
    T* __restrict__ out,                  // [N, D]
    int N,
    int P
) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)N * P;
    if (idx >= total) return;
    const int n = (int)(idx / P);
    const int p = (int)(idx % P);
    const float w0 = weights[2 * n];
    const float w1 = weights[2 * n + 1];
    const float2 y0 = load_pair(y_pair, (size_t)(2 * n) * P + p);
    const float2 y1 = load_pair(y_pair, (size_t)(2 * n + 1) * P + p);
    store_pair(out, idx, fmaf(w0, y0.x, w1 * y1.x), fmaf(w0, y0.y, w1 * y1.y));
}

template <typename T>
__global__ void moe_bwd_dw_weights_kernel(
    const T* __restrict__ y_pair,         // [N, 2, 512]
    const T* __restrict__ dout,           // [N, 512]
    float* __restrict__ d_weights,        // [N, 2]
    int N
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nk = blockIdx.x * 4 + wid;
    if (nk >= 2 * N) return;
    const int n = nk >> 1;
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float2 yv = load_pair(y_pair, (size_t)nk * 256 + k * 32 + lane);
        const float2 dv = load_pair(dout, (size_t)n * 256 + k * 32 + lane);
        acc = fmaf(yv.x, dv.x, fmaf(yv.y, dv.y, acc));
    }
    const float s = warp_sum(acc);
    if (lane == 0) d_weights[nk] = s;
}

template <typename T>
__global__ void moe_bwd_dw_down_kernel(
    const T* __restrict__ act_buf,        // [N, 2, 256]
    const T* __restrict__ dout,           // [N, 512]
    const int32_t* __restrict__ exp_cnt,  // [E]
    const int32_t* __restrict__ exp_tok,  // [E, 2*N]
    const int32_t* __restrict__ exp_slot, // [E, 2*N]
    const float* __restrict__ exp_w,      // [E, 2*N]
    T* __restrict__ d_w_down,             // [E, 512, 256]
    int N,
    int D
) {
    const int e = blockIdx.y;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int d = blockIdx.x * 4 + wid;
    if (d >= D) return;
    const int cnt = exp_cnt[e];
    const size_t w_base = ((size_t)e * D + d) * 128;
    float2 acc[4] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
    const int stride = 2 * N;
    for (int j = 0; j < cnt; ++j) {
        const int n = exp_tok[e * stride + j];
        const int slot = exp_slot[e * stride + j];
        const float w = exp_w[e * stride + j];
        float dy;
        if constexpr (std::is_same_v<T, __nv_bfloat16>) {
            dy = w * __bfloat162float(dout[(size_t)n * D + d]);
        } else {
            dy = w * dout[(size_t)n * D + d];
        }
        const size_t a_base = ((size_t)n * 2 + slot) * 128;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 av = load_pair(act_buf, a_base + k * 32 + lane);
            acc[k].x = fmaf(dy, av.x, acc[k].x);
            acc[k].y = fmaf(dy, av.y, acc[k].y);
        }
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        store_pair(d_w_down, w_base + k * 32 + lane, acc[k].x, acc[k].y);
    }
}

template <typename T>
__global__ void moe_bwd_dgu_kernel(
    const T* __restrict__ dout,           // [N, 512]
    const T* __restrict__ w_down,         // [E, 512, 256]
    const T* __restrict__ g_buf,          // [N, 2, 256]
    const T* __restrict__ u_buf,          // [N, 2, 256]
    const int64_t* __restrict__ idx,      // [N, 2]
    const float* __restrict__ weights,    // [N, 2]
    T* __restrict__ dg_buf,               // [N, 2, 256]
    T* __restrict__ du_buf,               // [N, 2, 256]
    int D,
    int H
) {
    // Grid: (H/64 = 4, 2*N), blockDim = 64 (1 thread per h -> coalesced w_down[e, d, h])
    const int nk = blockIdx.y;
    const int n = nk >> 1;
    const int h = blockIdx.x * 64 + threadIdx.x;
    const int e = (int)idx[nk];
    const float w = weights[nk];

    __shared__ float s_do[64];
    float dact = 0.0f;
    const size_t wd_e = (size_t)e * D * H;
    for (int d0 = 0; d0 < D; d0 += 64) {
        if constexpr (std::is_same_v<T, __nv_bfloat16>) {
            s_do[threadIdx.x] = w * __bfloat162float(dout[(size_t)n * D + d0 + threadIdx.x]);
        } else {
            s_do[threadIdx.x] = w * dout[(size_t)n * D + d0 + threadIdx.x];
        }
        __syncthreads();
        #pragma unroll 8
        for (int k = 0; k < 64; ++k) {
            float wd_v;
            if constexpr (std::is_same_v<T, __nv_bfloat16>) {
                wd_v = __bfloat162float(w_down[wd_e + (size_t)(d0 + k) * H + h]);
            } else {
                wd_v = w_down[wd_e + (size_t)(d0 + k) * H + h];
            }
            dact = fmaf(s_do[k], wd_v, dact);
        }
        __syncthreads();
    }

    const size_t out_idx = (size_t)nk * H + h;
    float gv, uv;
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        gv = __bfloat162float(g_buf[out_idx]);
        uv = __bfloat162float(u_buf[out_idx]);
    } else {
        gv = g_buf[out_idx];
        uv = u_buf[out_idx];
    }
    const float s = 1.0f / (1.0f + __expf(-gv));
    const float dg = dact * uv * s * (1.0f + gv * (1.0f - s));
    const float du = dact * gv * s;
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        dg_buf[out_idx] = __float2bfloat16(dg);
        du_buf[out_idx] = __float2bfloat16(du);
    } else {
        dg_buf[out_idx] = dg;
        du_buf[out_idx] = du;
    }
}

template <typename T>
__global__ void moe_bwd_dw_gu_kernel(
    const T* __restrict__ z,              // [N, 512]
    const T* __restrict__ dg_buf,         // [N, 2, 256]
    const T* __restrict__ du_buf,         // [N, 2, 256]
    const int32_t* __restrict__ exp_cnt,  // [E]
    const int32_t* __restrict__ exp_tok,  // [E, 2*N]
    const int32_t* __restrict__ exp_slot, // [E, 2*N]
    T* __restrict__ d_w_gate,             // [E, 256, 512]
    T* __restrict__ d_w_up,               // [E, 256, 512]
    int N,
    int H
) {
    const int e = blockIdx.y;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = blockIdx.x * 4 + wid;
    if (h >= H) return;
    const int cnt = exp_cnt[e];
    const size_t w_base = ((size_t)e * H + h) * 256;
    float2 ag[8], au[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        ag[k] = make_float2(0.0f, 0.0f);
        au[k] = make_float2(0.0f, 0.0f);
    }
    const int stride = 2 * N;
    for (int j = 0; j < cnt; ++j) {
        const int n = exp_tok[e * stride + j];
        const int slot = exp_slot[e * stride + j];
        const size_t p_idx = ((size_t)n * 2 + slot) * H + h;
        float dg, du;
        if constexpr (std::is_same_v<T, __nv_bfloat16>) {
            dg = __bfloat162float(dg_buf[p_idx]);
            du = __bfloat162float(du_buf[p_idx]);
        } else {
            dg = dg_buf[p_idx];
            du = du_buf[p_idx];
        }
        const size_t z_base = (size_t)n * 256;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float2 zv = load_pair(z, z_base + k * 32 + lane);
            ag[k].x = fmaf(dg, zv.x, ag[k].x);
            ag[k].y = fmaf(dg, zv.y, ag[k].y);
            au[k].x = fmaf(du, zv.x, au[k].x);
            au[k].y = fmaf(du, zv.y, au[k].y);
        }
    }
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        store_pair(d_w_gate, w_base + k * 32 + lane, ag[k].x, ag[k].y);
        store_pair(d_w_up, w_base + k * 32 + lane, au[k].x, au[k].y);
    }
}

template <typename T>
__global__ void moe_bwd_dz_kernel(
    const T* __restrict__ dg_buf,         // [N, 2, 256]
    const T* __restrict__ du_buf,         // [N, 2, 256]
    const T* __restrict__ w_gate,         // [E, 256, 512]
    const T* __restrict__ w_up,           // [E, 256, 512]
    const int64_t* __restrict__ idx,      // [N, 2]
    T* __restrict__ dz,                   // [N, 512]
    int D,
    int H
) {
    // Grid: (D/64 = 8, N), blockDim = 64 (1 thread per d -> coalesced w_gate[e, h, d])
    const int n = blockIdx.y;
    const int d = blockIdx.x * 64 + threadIdx.x;

    __shared__ float s_dg[64];
    __shared__ float s_du[64];
    float acc = 0.0f;

    #pragma unroll
    for (int slot = 0; slot < 2; ++slot) {
        const int nk = 2 * n + slot;
        const int e = (int)idx[nk];
        const size_t w_e = (size_t)e * H * D;
        for (int h0 = 0; h0 < H; h0 += 64) {
            const size_t p_idx = (size_t)nk * H + h0 + threadIdx.x;
            if constexpr (std::is_same_v<T, __nv_bfloat16>) {
                s_dg[threadIdx.x] = __bfloat162float(dg_buf[p_idx]);
                s_du[threadIdx.x] = __bfloat162float(du_buf[p_idx]);
            } else {
                s_dg[threadIdx.x] = dg_buf[p_idx];
                s_du[threadIdx.x] = du_buf[p_idx];
            }
            __syncthreads();
            #pragma unroll 8
            for (int k = 0; k < 64; ++k) {
                const size_t off = w_e + (size_t)(h0 + k) * D + d;
                float wg_v, wu_v;
                if constexpr (std::is_same_v<T, __nv_bfloat16>) {
                    wg_v = __bfloat162float(w_gate[off]);
                    wu_v = __bfloat162float(w_up[off]);
                } else {
                    wg_v = w_gate[off];
                    wu_v = w_up[off];
                }
                acc = fmaf(s_dg[k], wg_v, fmaf(s_du[k], wu_v, acc));
            }
            __syncthreads();
        }
    }

    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        dz[(size_t)n * D + d] = __float2bfloat16(acc);
    } else {
        dz[(size_t)n * D + d] = acc;
    }
}

} // namespace

// ============================================================================
// C++ PyTorch Entry Points
// ============================================================================

std::vector<torch::Tensor> rms_pair_cat_fwd(torch::Tensor h, torch::Tensor anchor, double eps, bool need_saved) {
    auto h_c = h.contiguous();
    auto a_c = anchor.contiguous();
    const int N = (int)h_c.size(0);
    const int D = (int)h_c.size(1);
    auto f32_opts = h_c.options().dtype(torch::kFloat32);
    auto out = torch::empty({N, 2 * D}, h_c.options());
    auto rh = need_saved ? torch::empty({N}, f32_opts) : torch::empty({0}, f32_opts);
    auto ra = need_saved ? torch::empty({N}, f32_opts) : torch::empty({0}, f32_opts);
    if (N == 0) return {out, rh, ra};
    auto stream = at::cuda::getCurrentCUDAStream();
    float* rh_p = need_saved ? rh.data_ptr<float>() : nullptr;
    float* ra_p = need_saved ? ra.data_ptr<float>() : nullptr;
    if (h_c.scalar_type() == torch::kBFloat16) {
        rms_pair_cat_fwd_kernel<__nv_bfloat16><<<N, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(h_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(a_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            rh_p, ra_p, D, (float)eps
        );
    } else {
        rms_pair_cat_fwd_kernel<float><<<N, 256, 0, stream>>>(
            h_c.data_ptr<float>(), a_c.data_ptr<float>(), out.data_ptr<float>(), rh_p, ra_p, D, (float)eps
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out, rh, ra};
}

std::vector<torch::Tensor> rms_pair_cat_bwd(
    torch::Tensor h, torch::Tensor anchor, torch::Tensor rh, torch::Tensor ra, torch::Tensor dout
) {
    auto h_c = h.contiguous();
    auto a_c = anchor.contiguous();
    auto rh_c = rh.contiguous();
    auto ra_c = ra.contiguous();
    auto do_c = dout.contiguous();
    const int N = (int)h_c.size(0);
    const int D = (int)h_c.size(1);
    auto dh = torch::empty_like(h_c);
    auto da = torch::empty_like(a_c);
    if (N == 0) return {dh, da};
    auto stream = at::cuda::getCurrentCUDAStream();
    if (h_c.scalar_type() == torch::kBFloat16) {
        rms_pair_cat_bwd_kernel<__nv_bfloat16><<<N, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(h_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(a_c.data_ptr<at::BFloat16>()),
            rh_c.data_ptr<float>(), ra_c.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(do_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(dh.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(da.data_ptr<at::BFloat16>()), D
        );
    } else {
        rms_pair_cat_bwd_kernel<float><<<N, 256, 0, stream>>>(
            h_c.data_ptr<float>(), a_c.data_ptr<float>(), rh_c.data_ptr<float>(), ra_c.data_ptr<float>(),
            do_c.data_ptr<float>(), dh.data_ptr<float>(), da.data_ptr<float>(), D
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dh, da};
}

torch::Tensor sigmoid_blend_fwd(torch::Tensor raw_g, torch::Tensor h, torch::Tensor anchor) {
    auto g_c = raw_g.contiguous();
    auto h_c = h.contiguous();
    auto a_c = anchor.contiguous();
    auto out = torch::empty_like(h_c);
    const size_t n2 = (size_t)h_c.numel() >> 1;
    if (n2 == 0) return out;
    auto stream = at::cuda::getCurrentCUDAStream();
    const int blocks = (int)((n2 + 255) / 256);
    if (h_c.scalar_type() == torch::kBFloat16) {
        sigmoid_blend_fwd_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(g_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(h_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(a_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), n2
        );
    } else {
        sigmoid_blend_fwd_kernel<float><<<blocks, 256, 0, stream>>>(
            g_c.data_ptr<float>(), h_c.data_ptr<float>(), a_c.data_ptr<float>(), out.data_ptr<float>(), n2
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::vector<torch::Tensor> sigmoid_blend_bwd(
    torch::Tensor raw_g, torch::Tensor h, torch::Tensor anchor, torch::Tensor dout
) {
    auto g_c = raw_g.contiguous();
    auto h_c = h.contiguous();
    auto a_c = anchor.contiguous();
    auto do_c = dout.contiguous();
    auto dg = torch::empty_like(g_c);
    auto dh = torch::empty_like(h_c);
    auto da = torch::empty_like(a_c);
    const size_t n2 = (size_t)h_c.numel() >> 1;
    if (n2 == 0) return {dg, dh, da};
    auto stream = at::cuda::getCurrentCUDAStream();
    const int blocks = (int)((n2 + 255) / 256);
    if (h_c.scalar_type() == torch::kBFloat16) {
        sigmoid_blend_bwd_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(g_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(h_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(a_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(do_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(dg.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(dh.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(da.data_ptr<at::BFloat16>()), n2
        );
    } else {
        sigmoid_blend_bwd_kernel<float><<<blocks, 256, 0, stream>>>(
            g_c.data_ptr<float>(), h_c.data_ptr<float>(), a_c.data_ptr<float>(), do_c.data_ptr<float>(),
            dg.data_ptr<float>(), dh.data_ptr<float>(), da.data_ptr<float>(), n2
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dg, dh, da};
}

std::vector<torch::Tensor> piston_self_attn_fwd(
    torch::Tensor q_proj, torch::Tensor k_proj, torch::Tensor v_proj,
    torch::Tensor qw, torch::Tensor kw, double eps, bool need_saved
) {
    auto q_c = q_proj.contiguous();
    auto k_c = k_proj.contiguous();
    auto v_c = v_proj.contiguous();
    auto qw_c = qw.to(torch::kFloat32).contiguous();
    auto kw_c = kw.to(torch::kFloat32).contiguous();
    const int N = (int)q_c.size(0);
    const int H = (int)q_c.size(2);
    const int NH = N * H;
    auto f32_opts = q_c.options().dtype(torch::kFloat32);
    auto out = torch::empty_like(q_c);
    auto probs = need_saved ? torch::empty({NH, 32, 32}, f32_opts) : torch::empty({0}, f32_opts);
    auto qr = need_saved ? torch::empty({NH, 32}, f32_opts) : torch::empty({0}, f32_opts);
    auto kr = need_saved ? torch::empty({NH, 32}, f32_opts) : torch::empty({0}, f32_opts);
    if (NH == 0) return {out, probs, qr, kr};

    auto stream = at::cuda::getCurrentCUDAStream();
    float* p_p = need_saved ? probs.data_ptr<float>() : nullptr;
    float* qr_p = need_saved ? qr.data_ptr<float>() : nullptr;
    float* kr_p = need_saved ? kr.data_ptr<float>() : nullptr;
    if (q_c.scalar_type() == torch::kBFloat16) {
        piston_self_attn_fwd_kernel<__nv_bfloat16><<<NH, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(k_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(v_c.data_ptr<at::BFloat16>()),
            qw_c.data_ptr<float>(), kw_c.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            p_p, qr_p, kr_p, H, (float)eps
        );
    } else {
        piston_self_attn_fwd_kernel<float><<<NH, 128, 0, stream>>>(
            q_c.data_ptr<float>(), k_c.data_ptr<float>(), v_c.data_ptr<float>(),
            qw_c.data_ptr<float>(), kw_c.data_ptr<float>(),
            out.data_ptr<float>(), p_p, qr_p, kr_p, H, (float)eps
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out, probs, qr, kr};
}

std::vector<torch::Tensor> piston_self_attn_bwd(
    torch::Tensor q_proj, torch::Tensor k_proj, torch::Tensor v_proj,
    torch::Tensor qw, torch::Tensor kw,
    torch::Tensor probs, torch::Tensor q_rstd, torch::Tensor k_rstd, torch::Tensor dout
) {
    auto q_c = q_proj.contiguous();
    auto k_c = k_proj.contiguous();
    auto v_c = v_proj.contiguous();
    auto qw_c = qw.to(torch::kFloat32).contiguous();
    auto kw_c = kw.to(torch::kFloat32).contiguous();
    auto p_c = probs.contiguous();
    auto qr_c = q_rstd.contiguous();
    auto kr_c = k_rstd.contiguous();
    auto do_c = dout.contiguous();
    const int N = (int)q_c.size(0);
    const int H = (int)q_c.size(2);
    const int NH = N * H;
    auto f32_opts = q_c.options().dtype(torch::kFloat32);
    auto dq = torch::empty_like(q_c);
    auto dk = torch::empty_like(k_c);
    auto dv = torch::empty_like(v_c);
    auto dqw = torch::zeros({64}, f32_opts);
    auto dkw = torch::zeros({64}, f32_opts);
    if (NH == 0) return {dq, dk, dv, dqw, dkw};

    const int G = std::min(NH, 140);
    auto part_qw = torch::empty({G, 64}, f32_opts);
    auto part_kw = torch::empty({G, 64}, f32_opts);
    auto stream = at::cuda::getCurrentCUDAStream();
    if (q_c.scalar_type() == torch::kBFloat16) {
        piston_self_attn_bwd_kernel<__nv_bfloat16><<<G, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(k_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(v_c.data_ptr<at::BFloat16>()),
            qw_c.data_ptr<float>(), kw_c.data_ptr<float>(),
            p_c.data_ptr<float>(), qr_c.data_ptr<float>(), kr_c.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(do_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(dq.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(dk.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(dv.data_ptr<at::BFloat16>()),
            part_qw.data_ptr<float>(), part_kw.data_ptr<float>(), NH, H
        );
    } else {
        piston_self_attn_bwd_kernel<float><<<G, 128, 0, stream>>>(
            q_c.data_ptr<float>(), k_c.data_ptr<float>(), v_c.data_ptr<float>(),
            qw_c.data_ptr<float>(), kw_c.data_ptr<float>(),
            p_c.data_ptr<float>(), qr_c.data_ptr<float>(), kr_c.data_ptr<float>(),
            do_c.data_ptr<float>(), dq.data_ptr<float>(), dk.data_ptr<float>(), dv.data_ptr<float>(),
            part_qw.data_ptr<float>(), part_kw.data_ptr<float>(), NH, H
        );
    }
    reduce_rows_kernel<<<1, 64, 0, stream>>>(part_qw.data_ptr<float>(), dqw.data_ptr<float>(), G, 64);
    reduce_rows_kernel<<<1, 64, 0, stream>>>(part_kw.data_ptr<float>(), dkw.data_ptr<float>(), G, 64);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dq, dk, dv, dqw, dkw};
}

std::vector<torch::Tensor> q_norm_xattn_fwd(
    torch::Tensor q_proj, torch::Tensor qw, torch::Tensor k_raw, torch::Tensor v_raw,
    torch::Tensor k_valid, double eps, bool need_saved
) {
    auto q_c = q_proj.contiguous();
    auto qw_c = qw.to(torch::kFloat32).contiguous();
    auto k_c = k_raw.contiguous();
    auto v_c = v_raw.contiguous();
    const bool has_mask = k_valid.numel() > 0;
    auto m_c = has_mask ? k_valid.to(torch::kBool).contiguous() : k_valid;
    const int N = (int)q_c.size(0);
    const int M = (int)q_c.size(1);
    const int H_q = (int)q_c.size(2);
    const int H_kv = (int)k_c.size(1);
    const int L = (int)k_c.size(2);
    const int total = N * M * H_q;
    auto f32_opts = q_c.options().dtype(torch::kFloat32);
    auto out = torch::empty_like(q_c);
    auto lse = need_saved ? torch::empty({total}, f32_opts) : torch::empty({0}, f32_opts);
    auto qr = need_saved ? torch::empty({total}, f32_opts) : torch::empty({0}, f32_opts);
    if (total == 0) return {out, lse, qr};

    constexpr int WPB = 4;
    const int blocks = (total + WPB - 1) / WPB;
    auto stream = at::cuda::getCurrentCUDAStream();
    const bool* mp = has_mask ? m_c.data_ptr<bool>() : nullptr;
    float* lp = need_saved ? lse.data_ptr<float>() : nullptr;
    float* qp = need_saved ? qr.data_ptr<float>() : nullptr;
    if (q_c.scalar_type() == torch::kBFloat16) {
        q_norm_xattn_fwd_kernel<__nv_bfloat16><<<blocks, WPB * 32, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_c.data_ptr<at::BFloat16>()),
            qw_c.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(k_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(v_c.data_ptr<at::BFloat16>()),
            mp, reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            lp, qp, N, M, H_q, H_kv, L, (float)eps
        );
    } else {
        q_norm_xattn_fwd_kernel<float><<<blocks, WPB * 32, 0, stream>>>(
            q_c.data_ptr<float>(), qw_c.data_ptr<float>(), k_c.data_ptr<float>(), v_c.data_ptr<float>(),
            mp, out.data_ptr<float>(), lp, qp, N, M, H_q, H_kv, L, (float)eps
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out, lse, qr};
}

std::vector<torch::Tensor> q_norm_xattn_bwd(
    torch::Tensor q_proj, torch::Tensor qw, torch::Tensor k_raw, torch::Tensor v_raw,
    torch::Tensor k_valid, torch::Tensor out, torch::Tensor lse, torch::Tensor q_rstd, torch::Tensor dout
) {
    auto q_c = q_proj.contiguous();
    auto qw_c = qw.to(torch::kFloat32).contiguous();
    auto k_c = k_raw.contiguous();
    auto v_c = v_raw.contiguous();
    const bool has_mask = k_valid.numel() > 0;
    auto m_c = has_mask ? k_valid.to(torch::kBool).contiguous() : k_valid;
    auto o_c = out.contiguous();
    auto l_c = lse.contiguous();
    auto qr_c = q_rstd.contiguous();
    auto do_c = dout.contiguous();
    const int N = (int)q_c.size(0);
    const int M = (int)q_c.size(1);
    const int H_q = (int)q_c.size(2);
    const int H_kv = (int)k_c.size(1);
    const int L = (int)k_c.size(2);
    const int total_q = N * M * H_q;
    const int total_kv = N * H_kv * L;
    auto f32_opts = q_c.options().dtype(torch::kFloat32);
    auto dq = torch::empty_like(q_c);
    auto dqw = torch::zeros({64}, f32_opts);
    auto dk = torch::empty_like(k_c);
    auto dv = torch::empty_like(v_c);
    if (total_q == 0 || total_kv == 0) return {dq, dqw, dk, dv};

    constexpr int WPB = 4;
    const int G = std::min((total_q + WPB - 1) / WPB, 256);
    auto d_dot = torch::empty({total_q}, f32_opts);
    auto part_qw = torch::empty({G, 64}, f32_opts);
    const bool* mp = has_mask ? m_c.data_ptr<bool>() : nullptr;
    auto stream = at::cuda::getCurrentCUDAStream();

    if (q_c.scalar_type() == torch::kBFloat16) {
        q_norm_xattn_bwd_q_kernel<__nv_bfloat16><<<G, WPB * 32, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_c.data_ptr<at::BFloat16>()),
            qw_c.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(k_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(v_c.data_ptr<at::BFloat16>()),
            mp,
            reinterpret_cast<const __nv_bfloat16*>(o_c.data_ptr<at::BFloat16>()),
            l_c.data_ptr<float>(), qr_c.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(do_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(dq.data_ptr<at::BFloat16>()),
            d_dot.data_ptr<float>(), part_qw.data_ptr<float>(), N, M, H_q, H_kv, L
        );
        const int blocks_kv = (total_kv + WPB - 1) / WPB;
        q_norm_xattn_bwd_kv_kernel<__nv_bfloat16><<<blocks_kv, WPB * 32, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_c.data_ptr<at::BFloat16>()),
            qw_c.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(k_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(v_c.data_ptr<at::BFloat16>()),
            mp, l_c.data_ptr<float>(), qr_c.data_ptr<float>(), d_dot.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(do_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(dk.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(dv.data_ptr<at::BFloat16>()),
            N, M, H_q, H_kv, L
        );
    } else {
        q_norm_xattn_bwd_q_kernel<float><<<G, WPB * 32, 0, stream>>>(
            q_c.data_ptr<float>(), qw_c.data_ptr<float>(), k_c.data_ptr<float>(), v_c.data_ptr<float>(),
            mp, o_c.data_ptr<float>(), l_c.data_ptr<float>(), qr_c.data_ptr<float>(), do_c.data_ptr<float>(),
            dq.data_ptr<float>(), d_dot.data_ptr<float>(), part_qw.data_ptr<float>(), N, M, H_q, H_kv, L
        );
        const int blocks_kv = (total_kv + WPB - 1) / WPB;
        q_norm_xattn_bwd_kv_kernel<float><<<blocks_kv, WPB * 32, 0, stream>>>(
            q_c.data_ptr<float>(), qw_c.data_ptr<float>(), k_c.data_ptr<float>(), v_c.data_ptr<float>(),
            mp, l_c.data_ptr<float>(), qr_c.data_ptr<float>(), d_dot.data_ptr<float>(), do_c.data_ptr<float>(),
            dk.data_ptr<float>(), dv.data_ptr<float>(), N, M, H_q, H_kv, L
        );
    }
    reduce_rows_kernel<<<1, 64, 0, stream>>>(part_qw.data_ptr<float>(), dqw.data_ptr<float>(), G, 64);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dq, dqw, dk, dv};
}

std::vector<torch::Tensor> world_cross_attn_fwd(
    torch::Tensor qw_proj, torch::Tensor qw, torch::Tensor kp_all, torch::Tensor vp_all,
    torch::Tensor seg_of_tok, double eps, bool need_saved
) {
    auto q_c = qw_proj.contiguous();
    auto qw_c = qw.to(torch::kFloat32).contiguous();
    auto k_c = kp_all.contiguous();
    auto v_c = vp_all.contiguous();
    auto s_c = seg_of_tok.to(torch::kInt32).contiguous();
    const int B = (int)q_c.size(0);
    const int T = (int)q_c.size(1);
    const int H_q = (int)q_c.size(2);
    const int H_kv = (int)k_c.size(1);
    const int M = (int)k_c.size(2);
    const int BT = B * T;
    const int total = BT * H_q;
    auto f32_opts = q_c.options().dtype(torch::kFloat32);
    auto out = torch::empty_like(q_c);
    auto lse = need_saved ? torch::empty({total}, f32_opts) : torch::empty({0}, f32_opts);
    auto qr = need_saved ? torch::empty({total}, f32_opts) : torch::empty({0}, f32_opts);
    if (total == 0) return {out, lse, qr};

    constexpr int WPB = 4;
    const int blocks = (total + WPB - 1) / WPB;
    auto stream = at::cuda::getCurrentCUDAStream();
    float* lp = need_saved ? lse.data_ptr<float>() : nullptr;
    float* qp = need_saved ? qr.data_ptr<float>() : nullptr;
    if (q_c.scalar_type() == torch::kBFloat16) {
        world_cross_attn_fwd_kernel<__nv_bfloat16><<<blocks, WPB * 32, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_c.data_ptr<at::BFloat16>()),
            qw_c.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(k_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(v_c.data_ptr<at::BFloat16>()),
            s_c.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            lp, qp, BT, H_q, H_kv, M, (float)eps
        );
    } else {
        world_cross_attn_fwd_kernel<float><<<blocks, WPB * 32, 0, stream>>>(
            q_c.data_ptr<float>(), qw_c.data_ptr<float>(), k_c.data_ptr<float>(), v_c.data_ptr<float>(),
            s_c.data_ptr<int32_t>(), out.data_ptr<float>(), lp, qp, BT, H_q, H_kv, M, (float)eps
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out, lse, qr};
}

std::vector<torch::Tensor> world_cross_attn_bwd(
    torch::Tensor qw_proj, torch::Tensor qw, torch::Tensor kp_all, torch::Tensor vp_all,
    torch::Tensor seg_of_tok, torch::Tensor seg_b, torch::Tensor seg_c0, torch::Tensor seg_c1,
    torch::Tensor out, torch::Tensor lse, torch::Tensor q_rstd, torch::Tensor dout
) {
    auto q_c = qw_proj.contiguous();
    auto qw_c = qw.to(torch::kFloat32).contiguous();
    auto k_c = kp_all.contiguous();
    auto v_c = vp_all.contiguous();
    auto s_c = seg_of_tok.to(torch::kInt32).contiguous();
    auto sb_c = seg_b.to(torch::kInt32).contiguous();
    auto sc0_c = seg_c0.to(torch::kInt32).contiguous();
    auto sc1_c = seg_c1.to(torch::kInt32).contiguous();
    auto o_c = out.contiguous();
    auto l_c = lse.contiguous();
    auto qr_c = q_rstd.contiguous();
    auto do_c = dout.contiguous();
    const int B = (int)q_c.size(0);
    const int T = (int)q_c.size(1);
    const int H_q = (int)q_c.size(2);
    const int N_seg = (int)k_c.size(0);
    const int H_kv = (int)k_c.size(1);
    const int M = (int)k_c.size(2);
    const int BT = B * T;
    const int total_q = BT * H_q;
    const int total_kv = N_seg * H_kv * M;
    auto f32_opts = q_c.options().dtype(torch::kFloat32);
    auto dq = torch::empty_like(q_c);
    auto dqw = torch::zeros({64}, f32_opts);
    auto dk = torch::zeros_like(k_c);
    auto dv = torch::zeros_like(v_c);
    if (total_q == 0 || total_kv == 0) return {dq, dqw, dk, dv};

    constexpr int WPB = 4;
    const int G = std::min((total_q + WPB - 1) / WPB, 256);
    auto d_dot = torch::empty({total_q}, f32_opts);
    auto part_qw = torch::empty({G, 64}, f32_opts);
    auto stream = at::cuda::getCurrentCUDAStream();

    if (q_c.scalar_type() == torch::kBFloat16) {
        world_cross_attn_bwd_q_kernel<__nv_bfloat16><<<G, WPB * 32, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_c.data_ptr<at::BFloat16>()),
            qw_c.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(k_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(v_c.data_ptr<at::BFloat16>()),
            s_c.data_ptr<int32_t>(),
            reinterpret_cast<const __nv_bfloat16*>(o_c.data_ptr<at::BFloat16>()),
            l_c.data_ptr<float>(), qr_c.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(do_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(dq.data_ptr<at::BFloat16>()),
            d_dot.data_ptr<float>(), part_qw.data_ptr<float>(), BT, H_q, H_kv, M
        );
        const int blocks_kv = (total_kv + WPB - 1) / WPB;
        world_cross_attn_bwd_kv_kernel<__nv_bfloat16><<<blocks_kv, WPB * 32, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_c.data_ptr<at::BFloat16>()),
            qw_c.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(k_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(v_c.data_ptr<at::BFloat16>()),
            s_c.data_ptr<int32_t>(), sb_c.data_ptr<int32_t>(), sc0_c.data_ptr<int32_t>(), sc1_c.data_ptr<int32_t>(),
            l_c.data_ptr<float>(), qr_c.data_ptr<float>(), d_dot.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(do_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(dk.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(dv.data_ptr<at::BFloat16>()),
            T, H_q, H_kv, M, N_seg
        );
    } else {
        world_cross_attn_bwd_q_kernel<float><<<G, WPB * 32, 0, stream>>>(
            q_c.data_ptr<float>(), qw_c.data_ptr<float>(), k_c.data_ptr<float>(), v_c.data_ptr<float>(),
            s_c.data_ptr<int32_t>(), o_c.data_ptr<float>(), l_c.data_ptr<float>(), qr_c.data_ptr<float>(),
            do_c.data_ptr<float>(), dq.data_ptr<float>(), d_dot.data_ptr<float>(), part_qw.data_ptr<float>(),
            BT, H_q, H_kv, M
        );
        const int blocks_kv = (total_kv + WPB - 1) / WPB;
        world_cross_attn_bwd_kv_kernel<float><<<blocks_kv, WPB * 32, 0, stream>>>(
            q_c.data_ptr<float>(), qw_c.data_ptr<float>(), k_c.data_ptr<float>(), v_c.data_ptr<float>(),
            s_c.data_ptr<int32_t>(), sb_c.data_ptr<int32_t>(), sc0_c.data_ptr<int32_t>(), sc1_c.data_ptr<int32_t>(),
            l_c.data_ptr<float>(), qr_c.data_ptr<float>(), d_dot.data_ptr<float>(), do_c.data_ptr<float>(),
            dk.data_ptr<float>(), dv.data_ptr<float>(), T, H_q, H_kv, M, N_seg
        );
    }
    reduce_rows_kernel<<<1, 64, 0, stream>>>(part_qw.data_ptr<float>(), dqw.data_ptr<float>(), G, 64);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dq, dqw, dk, dv};
}

torch::Tensor swiglu_fwd(torch::Tensor gate, torch::Tensor up) {
    auto g_c = gate.contiguous();
    auto u_c = up.contiguous();
    auto out = torch::empty_like(g_c);
    const size_t n = (size_t)g_c.numel();
    if (n == 0) return out;
    auto stream = at::cuda::getCurrentCUDAStream();
    if (g_c.scalar_type() == torch::kBFloat16 && (n % 2 == 0)) {
        const size_t n2 = n >> 1;
        swiglu_fwd_bf16x2_kernel<<<(int)((n2 + 255) / 256), 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat162*>(g_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat162*>(u_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat162*>(out.data_ptr<at::BFloat16>()), n2
        );
    } else {
        swiglu_fwd_f32_kernel<<<(int)((n + 255) / 256), 256, 0, stream>>>(
            g_c.data_ptr<float>(), u_c.data_ptr<float>(), out.data_ptr<float>(), n
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::vector<torch::Tensor> swiglu_bwd(torch::Tensor gate, torch::Tensor up, torch::Tensor dout) {
    auto g_c = gate.contiguous();
    auto u_c = up.contiguous();
    auto d_c = dout.contiguous();
    auto dg = torch::empty_like(g_c);
    auto du = torch::empty_like(u_c);
    const size_t n = (size_t)g_c.numel();
    if (n == 0) return {dg, du};
    auto stream = at::cuda::getCurrentCUDAStream();
    if (g_c.scalar_type() == torch::kBFloat16 && (n % 2 == 0)) {
        const size_t n2 = n >> 1;
        swiglu_bwd_bf16x2_kernel<<<(int)((n2 + 255) / 256), 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat162*>(g_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat162*>(u_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat162*>(d_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat162*>(dg.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat162*>(du.data_ptr<at::BFloat16>()), n2
        );
    } else {
        swiglu_bwd_f32_kernel<<<(int)((n + 255) / 256), 256, 0, stream>>>(
            g_c.data_ptr<float>(), u_c.data_ptr<float>(), d_c.data_ptr<float>(),
            dg.data_ptr<float>(), du.data_ptr<float>(), n
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dg, du};
}

std::vector<torch::Tensor> small_moe_fwd(
    torch::Tensor z, torch::Tensor idx, torch::Tensor weights,
    torch::Tensor w_gate, torch::Tensor w_up, torch::Tensor w_down, bool need_saved
) {
    auto z_c = z.contiguous();
    auto idx_c = idx.to(torch::kInt64).contiguous();
    auto w_c = weights.to(torch::kFloat32).contiguous();
    auto wg_c = w_gate.contiguous();
    auto wu_c = w_up.contiguous();
    auto wd_c = w_down.contiguous();
    const int N = (int)z_c.size(0);
    const int D = (int)z_c.size(1);
    const int E = (int)wg_c.size(0);
    const int H = (int)wg_c.size(1);
    auto opts = z_c.options();
    auto i32_opts = opts.dtype(torch::kInt32);
    auto f32_opts = opts.dtype(torch::kFloat32);
    auto out = torch::empty({N, D}, opts);
    auto act_buf = torch::empty({N, 2, H}, opts);
    auto y_pair = torch::empty({N, 2, D}, opts);
    auto g_buf = need_saved ? torch::empty({N, 2, H}, opts) : torch::empty({0}, opts);
    auto u_buf = need_saved ? torch::empty({N, 2, H}, opts) : torch::empty({0}, opts);
    auto exp_cnt = torch::empty({E}, i32_opts);
    auto exp_tok = torch::empty({E, 2 * N}, i32_opts);
    auto exp_slot = torch::empty({E, 2 * N}, i32_opts);
    auto exp_w = torch::empty({E, 2 * N}, f32_opts);
    if (N == 0) return {out, act_buf, y_pair, g_buf, u_buf, exp_cnt, exp_tok, exp_slot, exp_w};

    auto stream = at::cuda::getCurrentCUDAStream();
    moe_bucket_kernel<<<1, 32, 0, stream>>>(
        idx_c.data_ptr<int64_t>(), w_c.data_ptr<float>(),
        exp_cnt.data_ptr<int32_t>(), exp_tok.data_ptr<int32_t>(),
        exp_slot.data_ptr<int32_t>(), exp_w.data_ptr<float>(), N, E
    );
    dim3 grid_gu((H + 3) / 4, E);
    dim3 grid_dn((D + 3) / 4, E);
    const int P = D >> 1;
    const int blocks_comb = (int)(((size_t)N * P + 255) / 256);

    if (z_c.scalar_type() == torch::kBFloat16) {
        auto* gp = need_saved ? reinterpret_cast<__nv_bfloat16*>(g_buf.data_ptr<at::BFloat16>()) : nullptr;
        auto* up = need_saved ? reinterpret_cast<__nv_bfloat16*>(u_buf.data_ptr<at::BFloat16>()) : nullptr;
        moe_gu_swiglu_fwd_kernel<__nv_bfloat16><<<grid_gu, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(z_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(wg_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(wu_c.data_ptr<at::BFloat16>()),
            exp_cnt.data_ptr<int32_t>(), exp_tok.data_ptr<int32_t>(), exp_slot.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(act_buf.data_ptr<at::BFloat16>()), gp, up, N, H
        );
        moe_down_fwd_kernel<__nv_bfloat16><<<grid_dn, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(act_buf.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(wd_c.data_ptr<at::BFloat16>()),
            exp_cnt.data_ptr<int32_t>(), exp_tok.data_ptr<int32_t>(), exp_slot.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(y_pair.data_ptr<at::BFloat16>()), N, D, H
        );
        moe_combine_fwd_kernel<__nv_bfloat16><<<blocks_comb, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(y_pair.data_ptr<at::BFloat16>()),
            w_c.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), N, P
        );
    } else {
        auto* gp = need_saved ? g_buf.data_ptr<float>() : nullptr;
        auto* up = need_saved ? u_buf.data_ptr<float>() : nullptr;
        moe_gu_swiglu_fwd_kernel<float><<<grid_gu, 128, 0, stream>>>(
            z_c.data_ptr<float>(), wg_c.data_ptr<float>(), wu_c.data_ptr<float>(),
            exp_cnt.data_ptr<int32_t>(), exp_tok.data_ptr<int32_t>(), exp_slot.data_ptr<int32_t>(),
            act_buf.data_ptr<float>(), gp, up, N, H
        );
        moe_down_fwd_kernel<float><<<grid_dn, 128, 0, stream>>>(
            act_buf.data_ptr<float>(), wd_c.data_ptr<float>(),
            exp_cnt.data_ptr<int32_t>(), exp_tok.data_ptr<int32_t>(), exp_slot.data_ptr<int32_t>(),
            y_pair.data_ptr<float>(), N, D, H
        );
        moe_combine_fwd_kernel<float><<<blocks_comb, 256, 0, stream>>>(
            y_pair.data_ptr<float>(), w_c.data_ptr<float>(), out.data_ptr<float>(), N, P
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out, act_buf, y_pair, g_buf, u_buf, exp_cnt, exp_tok, exp_slot, exp_w};
}

std::vector<torch::Tensor> small_moe_bwd(
    torch::Tensor z, torch::Tensor idx, torch::Tensor weights,
    torch::Tensor w_gate, torch::Tensor w_up, torch::Tensor w_down,
    torch::Tensor act_buf, torch::Tensor y_pair, torch::Tensor g_buf, torch::Tensor u_buf,
    torch::Tensor exp_cnt, torch::Tensor exp_tok, torch::Tensor exp_slot, torch::Tensor exp_w,
    torch::Tensor dout
) {
    auto z_c = z.contiguous();
    auto idx_c = idx.to(torch::kInt64).contiguous();
    auto w_c = weights.to(torch::kFloat32).contiguous();
    auto wg_c = w_gate.contiguous();
    auto wu_c = w_up.contiguous();
    auto wd_c = w_down.contiguous();
    auto act_c = act_buf.contiguous();
    auto yp_c = y_pair.contiguous();
    auto gb_c = g_buf.contiguous();
    auto ub_c = u_buf.contiguous();
    auto ec_c = exp_cnt.contiguous();
    auto et_c = exp_tok.contiguous();
    auto es_c = exp_slot.contiguous();
    auto ew_c = exp_w.contiguous();
    auto do_c = dout.contiguous();
    const int N = (int)z_c.size(0);
    const int D = (int)z_c.size(1);
    const int E = (int)wg_c.size(0);
    const int H = (int)wg_c.size(1);
    auto opts = z_c.options();
    auto dz = torch::empty_like(z_c);
    auto dw_weights = torch::empty({N, 2}, opts.dtype(torch::kFloat32));
    auto dw_gate = torch::empty_like(wg_c);
    auto dw_up = torch::empty_like(wu_c);
    auto dw_down = torch::empty_like(wd_c);
    if (N == 0) return {dz, dw_weights, dw_gate, dw_up, dw_down};

    auto dg_buf = torch::empty({N, 2, H}, opts);
    auto du_buf = torch::empty({N, 2, H}, opts);
    auto stream = at::cuda::getCurrentCUDAStream();

    const int blocks_w = (2 * N + 3) / 4;
    dim3 grid_dn((D + 3) / 4, E);
    dim3 grid_dgu(H / 64, 2 * N);
    dim3 grid_wgu((H + 3) / 4, E);
    dim3 grid_dz(D / 64, N);

    if (z_c.scalar_type() == torch::kBFloat16) {
        moe_bwd_dw_weights_kernel<__nv_bfloat16><<<blocks_w, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(yp_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(do_c.data_ptr<at::BFloat16>()),
            dw_weights.data_ptr<float>(), N
        );
        moe_bwd_dw_down_kernel<__nv_bfloat16><<<grid_dn, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(act_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(do_c.data_ptr<at::BFloat16>()),
            ec_c.data_ptr<int32_t>(), et_c.data_ptr<int32_t>(), es_c.data_ptr<int32_t>(), ew_c.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(dw_down.data_ptr<at::BFloat16>()), N, D
        );
        moe_bwd_dgu_kernel<__nv_bfloat16><<<grid_dgu, 64, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(do_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(wd_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(gb_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(ub_c.data_ptr<at::BFloat16>()),
            idx_c.data_ptr<int64_t>(), w_c.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(dg_buf.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(du_buf.data_ptr<at::BFloat16>()), D, H
        );
        moe_bwd_dw_gu_kernel<__nv_bfloat16><<<grid_wgu, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(z_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(dg_buf.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(du_buf.data_ptr<at::BFloat16>()),
            ec_c.data_ptr<int32_t>(), et_c.data_ptr<int32_t>(), es_c.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(dw_gate.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(dw_up.data_ptr<at::BFloat16>()), N, H
        );
        moe_bwd_dz_kernel<__nv_bfloat16><<<grid_dz, 64, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(dg_buf.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(du_buf.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(wg_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(wu_c.data_ptr<at::BFloat16>()),
            idx_c.data_ptr<int64_t>(),
            reinterpret_cast<__nv_bfloat16*>(dz.data_ptr<at::BFloat16>()), D, H
        );
    } else {
        moe_bwd_dw_weights_kernel<float><<<blocks_w, 128, 0, stream>>>(
            yp_c.data_ptr<float>(), do_c.data_ptr<float>(), dw_weights.data_ptr<float>(), N
        );
        moe_bwd_dw_down_kernel<float><<<grid_dn, 128, 0, stream>>>(
            act_c.data_ptr<float>(), do_c.data_ptr<float>(),
            ec_c.data_ptr<int32_t>(), et_c.data_ptr<int32_t>(), es_c.data_ptr<int32_t>(), ew_c.data_ptr<float>(),
            dw_down.data_ptr<float>(), N, D
        );
        moe_bwd_dgu_kernel<float><<<grid_dgu, 64, 0, stream>>>(
            do_c.data_ptr<float>(), wd_c.data_ptr<float>(), gb_c.data_ptr<float>(), ub_c.data_ptr<float>(),
            idx_c.data_ptr<int64_t>(), w_c.data_ptr<float>(), dg_buf.data_ptr<float>(), du_buf.data_ptr<float>(), D, H
        );
        moe_bwd_dw_gu_kernel<float><<<grid_wgu, 128, 0, stream>>>(
            z_c.data_ptr<float>(), dg_buf.data_ptr<float>(), du_buf.data_ptr<float>(),
            ec_c.data_ptr<int32_t>(), et_c.data_ptr<int32_t>(), es_c.data_ptr<int32_t>(),
            dw_gate.data_ptr<float>(), dw_up.data_ptr<float>(), N, H
        );
        moe_bwd_dz_kernel<float><<<grid_dz, 64, 0, stream>>>(
            dg_buf.data_ptr<float>(), du_buf.data_ptr<float>(), wg_c.data_ptr<float>(), wu_c.data_ptr<float>(),
            idx_c.data_ptr<int64_t>(), dz.data_ptr<float>(), D, H
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dz, dw_weights, dw_gate, dw_up, dw_down};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("rms_pair_cat_fwd", &rms_pair_cat_fwd);
    m.def("rms_pair_cat_bwd", &rms_pair_cat_bwd);
    m.def("sigmoid_blend_fwd", &sigmoid_blend_fwd);
    m.def("sigmoid_blend_bwd", &sigmoid_blend_bwd);
    m.def("piston_self_attn_fwd", &piston_self_attn_fwd);
    m.def("piston_self_attn_bwd", &piston_self_attn_bwd);
    m.def("q_norm_xattn_fwd", &q_norm_xattn_fwd);
    m.def("q_norm_xattn_bwd", &q_norm_xattn_bwd);
    m.def("world_cross_attn_fwd", &world_cross_attn_fwd);
    m.def("world_cross_attn_bwd", &world_cross_attn_bwd);
    m.def("swiglu_fwd", &swiglu_fwd);
    m.def("swiglu_bwd", &swiglu_bwd);
    m.def("small_moe_fwd", &small_moe_fwd);
    m.def("small_moe_bwd", &small_moe_bwd);
}
