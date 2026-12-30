// Fused Blackwell (sm_120) CUDA Kernels for Portia-28M (Bidirectional W=8 Future-Canvas Block Looper).
//
// Zero-atomic, WAR-race-free, 100% deterministic forward & backward kernels (BF16/FP32, FP32 internal math):
//   1. portia_canvas_attn          : Fused PerHeadRMSNorm(Q/K) + 8x8 Canvas Attention + B_rel + P@V on [M,W,H,64]
//   2. portia_canvas_norm_diff_cat : Fused p_blk+wo_out + RMSNorm + acausal/causal neighbor-diff RMS + cat
//   3. portia_lane_pool            : Fused RMS(lanes) + w_ro/b_ro softmax + weighted 4-lane readout
//   4. portia_mhc_read_norm        : Fused sum_k alpha_a[k]*lanes[k] + RMSNorm(u_a, w_norm)
//   5. portia_q_norm_rope          : Fused PerHeadRMSNorm(Q) + 50% Partial RoPE + transpose [B,T,H,64]->[B,H,T,64]
//   6. portia_lane_broadcast_add   : Vectorized 4-lane broadcast residual add & fused 4-lane backward sum
//   7. portia_swiglu               : Vectorized bf16x2/fp32 SwiGLU (silu(gate) * up)

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cmath>
#include <vector>

namespace {

constexpr int CANVAS_MODE_NORMAL = 0;
constexpr int CANVAS_MODE_CAUSAL = 1;
constexpr int CANVAS_MODE_DIAGONAL_ISOLATED = 2;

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
// Op 1: portia_canvas_attn (W == 8, Dh == 64; 1 warp per (m, h) head)
// ============================================================================

template <typename T>
__global__ void canvas_attn_fwd_kernel(
    const T* __restrict__ q_proj,      // [M, 8, H, 64]
    const T* __restrict__ k_proj,      // [M, 8, H, 64]
    const T* __restrict__ v_proj,      // [M, 8, H, 64]
    const float* __restrict__ qw,      // [64]
    const float* __restrict__ kw,      // [64]
    const float* __restrict__ b_rel,   // [8, 8]
    T* __restrict__ out,               // [M, 8, H, 64]
    float* __restrict__ probs_out,     // [M*H, 8, 8] or nullptr
    float* __restrict__ qr_out,        // [M*H, 8] or nullptr
    float* __restrict__ kr_out,        // [M*H, 8] or nullptr
    int M,
    int H,
    float eps,
    int mode_id
) {
    constexpr int WPB = 4;
    constexpr int W = 8;
    constexpr float SCALE = 0.125f; // 1 / sqrt(64)
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31; // 32 pairs = 64 dims
    const int mh = blockIdx.x * WPB + wid;
    const int MH = M * H;
    if (mh >= MH) return;

    const int m = mh / H;
    const int h = mh % H;

    __shared__ float s_p[WPB][W][W];

    const float2 qwv = load_pair(qw, lane);
    const float2 kwv = load_pair(kw, lane);

    float2 qh[W], kh[W], vh[W];
    #pragma unroll
    for (int w = 0; w < W; ++w) {
        const size_t pair_off = ((size_t)(m * W + w) * H + h) * 32 + lane;
        const float2 qv = load_pair(q_proj, pair_off);
        const float2 kv = load_pair(k_proj, pair_off);
        vh[w] = load_pair(v_proj, pair_off);

        const float q_sq = warp_sum(qv.x * qv.x + qv.y * qv.y);
        const float q_r = __shfl_sync(0xffffffff, rsqrtf(q_sq * (1.0f / 64.0f) + eps), 0);
        const float k_sq = warp_sum(kv.x * kv.x + kv.y * kv.y);
        const float k_r = __shfl_sync(0xffffffff, rsqrtf(k_sq * (1.0f / 64.0f) + eps), 0);

        if (lane == 0 && qr_out != nullptr) {
            qr_out[(size_t)mh * W + w] = q_r;
            kr_out[(size_t)mh * W + w] = k_r;
        }
        qh[w] = make_float2(qv.x * q_r * qwv.x, qv.y * q_r * qwv.y);
        kh[w] = make_float2(kv.x * k_r * kwv.x, kv.y * k_r * kwv.y);
    }

    // Compute 8x8 attention scores + b_rel + mode mask + softmax
    #pragma unroll
    for (int i = 0; i < W; ++i) {
        float row_s[W];
        float mx = -1e30f;
        #pragma unroll
        for (int j = 0; j < W; ++j) {
            const float dot = warp_sum(qh[i].x * kh[j].x + qh[i].y * kh[j].y);
            if (lane == 0) {
                bool allowed = true;
                if (mode_id == CANVAS_MODE_DIAGONAL_ISOLATED) allowed = (j == i);
                else if (mode_id == CANVAS_MODE_CAUSAL) allowed = (j <= i);
                const float sc = allowed ? fmaf(dot, SCALE, b_rel[i * W + j]) : -1e30f;
                row_s[j] = sc;
                if (sc > mx) mx = sc;
            }
        }
        if (lane == 0) {
            float sum_e = 0.0f;
            #pragma unroll
            for (int j = 0; j < W; ++j) {
                bool allowed = true;
                if (mode_id == CANVAS_MODE_DIAGONAL_ISOLATED) allowed = (j == i);
                else if (mode_id == CANVAS_MODE_CAUSAL) allowed = (j <= i);
                const float e = allowed ? expf(row_s[j] - mx) : 0.0f;
                row_s[j] = e;
                sum_e += e;
            }
            const float inv = 1.0f / sum_e;
            #pragma unroll
            for (int j = 0; j < W; ++j) {
                const float p = row_s[j] * inv;
                s_p[wid][i][j] = p;
                if (probs_out != nullptr) probs_out[((size_t)mh * W + i) * W + j] = p;
            }
        }
    }
    __syncwarp();

    // Compute O[i] = sum_j P[i, j] * V[j] and write directly in [M, W, H, 64]
    #pragma unroll
    for (int i = 0; i < W; ++i) {
        float ox = 0.0f, oy = 0.0f;
        #pragma unroll
        for (int j = 0; j < W; ++j) {
            const float p = s_p[wid][i][j];
            ox = fmaf(p, vh[j].x, ox);
            oy = fmaf(p, vh[j].y, oy);
        }
        const size_t pair_off = ((size_t)(m * W + i) * H + h) * 32 + lane;
        store_pair(out, pair_off, ox, oy);
    }
}

template <typename T>
__global__ void canvas_attn_bwd_kernel(
    const T* __restrict__ q_proj,      // [M, 8, H, 64]
    const T* __restrict__ k_proj,      // [M, 8, H, 64]
    const T* __restrict__ v_proj,      // [M, 8, H, 64]
    const float* __restrict__ qw,      // [64]
    const float* __restrict__ kw,      // [64]
    const float* __restrict__ probs,   // [M*H, 8, 8]
    const float* __restrict__ q_rstd,  // [M*H, 8]
    const float* __restrict__ k_rstd,  // [M*H, 8]
    const T* __restrict__ dout,        // [M, 8, H, 64]
    T* __restrict__ dq_proj,           // [M, 8, H, 64]
    T* __restrict__ dk_proj,           // [M, 8, H, 64]
    T* __restrict__ dv_proj,           // [M, 8, H, 64]
    float* __restrict__ part_qw,       // [G, 64]
    float* __restrict__ part_kw,       // [G, 64]
    float* __restrict__ part_brel,     // [G, 64]
    int M,
    int H
) {
    constexpr int WPB = 4;
    constexpr int W = 8;
    constexpr float SCALE = 0.125f;
    const int bid = blockIdx.x;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int MH = M * H;

    __shared__ float s_ds[WPB][W][W];
    __shared__ float s_brel[WPB][64];
    __shared__ float s_qw[WPB][64];
    __shared__ float s_kw[WPB][64];

    // Zero per-warp s_brel accumulator
    s_brel[wid][2 * lane] = 0.0f;
    s_brel[wid][2 * lane + 1] = 0.0f;
    __syncwarp();

    const float2 qwv = load_pair(qw, lane);
    const float2 kwv = load_pair(kw, lane);
    float acc_qwx = 0.0f, acc_qwy = 0.0f;
    float acc_kwx = 0.0f, acc_kwy = 0.0f;

    for (int mh = bid * WPB + wid; mh < MH; mh += gridDim.x * WPB) {
        const int m = mh / H;
        const int h = mh % H;

        float2 qv[W], kv[W], vv[W], dov[W];
        float qr[W], kr[W];
        float2 qh[W], kh[W];

        #pragma unroll
        for (int w = 0; w < W; ++w) {
            const size_t pair_off = ((size_t)(m * W + w) * H + h) * 32 + lane;
            qv[w] = load_pair(q_proj, pair_off);
            kv[w] = load_pair(k_proj, pair_off);
            vv[w] = load_pair(v_proj, pair_off);
            dov[w] = load_pair(dout, pair_off);
            qr[w] = q_rstd[(size_t)mh * W + w];
            kr[w] = k_rstd[(size_t)mh * W + w];
            qh[w] = make_float2(qv[w].x * qr[w] * qwv.x, qv[w].y * qr[w] * qwv.y);
            kh[w] = make_float2(kv[w].x * kr[w] * kwv.x, kv[w].y * kr[w] * kwv.y);
        }

        // 1. dv[j] = sum_i p[i, j] * dout[i]
        #pragma unroll
        for (int j = 0; j < W; ++j) {
            float dvx = 0.0f, dvy = 0.0f;
            #pragma unroll
            for (int i = 0; i < W; ++i) {
                const float p = probs[((size_t)mh * W + i) * W + j];
                dvx = fmaf(p, dov[i].x, dvx);
                dvy = fmaf(p, dov[i].y, dvy);
            }
            const size_t pair_off = ((size_t)(m * W + j) * H + h) * 32 + lane;
            store_pair(dv_proj, pair_off, dvx, dvy);
        }

        // 2. dp[i, j] = dot(dout[i], v[j]), ds[i, j] = p[i, j] * (dp[i, j] - dot_p[i])
        #pragma unroll
        for (int i = 0; i < W; ++i) {
            float row_dp[W];
            float dot_p = 0.0f;
            #pragma unroll
            for (int j = 0; j < W; ++j) {
                const float dp = warp_sum(dov[i].x * vv[j].x + dov[i].y * vv[j].y);
                if (lane == 0) {
                    const float p = probs[((size_t)mh * W + i) * W + j];
                    row_dp[j] = dp;
                    dot_p = fmaf(p, dp, dot_p);
                }
            }
            if (lane == 0) {
                #pragma unroll
                for (int j = 0; j < W; ++j) {
                    const float p = probs[((size_t)mh * W + i) * W + j];
                    const float ds = p * (row_dp[j] - dot_p);
                    s_ds[wid][i][j] = ds * SCALE;
                    s_brel[wid][i * W + j] += ds;
                }
            }
        }
        __syncwarp();

        // 3. dqh[i] = sum_j (ds[i,j]*SCALE) * kh[j] -> backprop Q PerHeadRMSNorm
        #pragma unroll
        for (int i = 0; i < W; ++i) {
            float dqhx = 0.0f, dqhy = 0.0f;
            #pragma unroll
            for (int j = 0; j < W; ++j) {
                const float dss = s_ds[wid][i][j];
                dqhx = fmaf(dss, kh[j].x, dqhx);
                dqhy = fmaf(dss, kh[j].y, dqhy);
            }
            acc_qwx = fmaf(dqhx, qv[i].x * qr[i], acc_qwx);
            acc_qwy = fmaf(dqhy, qv[i].y * qr[i], acc_qwy);

            const float gnx = dqhx * qwv.x;
            const float gny = dqhy * qwv.y;
            const float dot_g = warp_sum(gnx * qv[i].x + gny * qv[i].y);
            const float coeff = __shfl_sync(0xffffffff, dot_g * (qr[i] * qr[i]) * (1.0f / 64.0f), 0);
            const size_t pair_off = ((size_t)(m * W + i) * H + h) * 32 + lane;
            store_pair(dq_proj, pair_off, qr[i] * (gnx - coeff * qv[i].x), qr[i] * (gny - coeff * qv[i].y));
        }

        // 4. dkh[j] = sum_i (ds[i,j]*SCALE) * qh[i] -> backprop K PerHeadRMSNorm
        #pragma unroll
        for (int j = 0; j < W; ++j) {
            float dkhx = 0.0f, dkhy = 0.0f;
            #pragma unroll
            for (int i = 0; i < W; ++i) {
                const float dss = s_ds[wid][i][j];
                dkhx = fmaf(dss, qh[i].x, dkhx);
                dkhy = fmaf(dss, qh[i].y, dkhy);
            }
            acc_kwx = fmaf(dkhx, kv[j].x * kr[j], acc_kwx);
            acc_kwy = fmaf(dkhy, kv[j].y * kr[j], acc_kwy);

            const float gnx = dkhx * kwv.x;
            const float gny = dkhy * kwv.y;
            const float dot_g = warp_sum(gnx * kv[j].x + gny * kv[j].y);
            const float coeff = __shfl_sync(0xffffffff, dot_g * (kr[j] * kr[j]) * (1.0f / 64.0f), 0);
            const size_t pair_off = ((size_t)(m * W + j) * H + h) * 32 + lane;
            store_pair(dk_proj, pair_off, kr[j] * (gnx - coeff * kv[j].x), kr[j] * (gny - coeff * kv[j].y));
        }
    }

    s_qw[wid][2 * lane] = acc_qwx;
    s_qw[wid][2 * lane + 1] = acc_qwy;
    s_kw[wid][2 * lane] = acc_kwx;
    s_kw[wid][2 * lane + 1] = acc_kwy;
    __syncthreads();

    if (wid == 0) {
        const int i0 = 2 * lane;
        const int i1 = i0 + 1;
        float q0 = 0.0f, q1 = 0.0f, k0 = 0.0f, k1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
        #pragma unroll
        for (int r = 0; r < WPB; ++r) {
            q0 += s_qw[r][i0]; q1 += s_qw[r][i1];
            k0 += s_kw[r][i0]; k1 += s_kw[r][i1];
            b0 += s_brel[r][i0]; b1 += s_brel[r][i1];
        }
        part_qw[(size_t)bid * 64 + i0] = q0;
        part_qw[(size_t)bid * 64 + i1] = q1;
        part_kw[(size_t)bid * 64 + i0] = k0;
        part_kw[(size_t)bid * 64 + i1] = k1;
        part_brel[(size_t)bid * 64 + i0] = b0;
        part_brel[(size_t)bid * 64 + i1] = b1;
    }
}

// ============================================================================
// Op 2: portia_canvas_norm_diff_cat (W == 8, D == 512; 1 block of 256 threads per m)
// ============================================================================

template <typename T>
__global__ void canvas_norm_diff_cat_fwd_kernel(
    const T* __restrict__ p_blk,       // [M, 8, D]
    const T* __restrict__ wo_out,      // [M, 8, D]
    const float* __restrict__ w_ffn,   // [D]
    T* __restrict__ z_norm,            // [M, 8, D]
    T* __restrict__ gate_in,           // [M, 8, 2*D]
    float* __restrict__ rstd_norm,     // [M, 8] or nullptr
    float* __restrict__ rstd_diff,     // [M, 8] or nullptr
    int D,
    float eps,
    int mode_id
) {
    constexpr int W = 8;
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int P = D >> 1; // 256 pairs for D=512 (1 thread per pair!)
    if (tid >= P) return;

    __shared__ float s_warp[8];
    const float2 wf = load_pair(w_ffn, tid);

    float2 pm[W];
    #pragma unroll
    for (int w = 0; w < W; ++w) {
        const size_t off = (size_t)(m * W + w) * P + tid;
        const float2 pb = load_pair(p_blk, off);
        const float2 wo = load_pair(wo_out, off);
        pm[w] = make_float2(pb.x + wo.x, pb.y + wo.y);
    }

    // Pass 1: z_norm = RMSNorm(pm[w], w_ffn) -> write z_norm & gate_in[..., :D]
    #pragma unroll
    for (int w = 0; w < W; ++w) {
        const float sq = pm[w].x * pm[w].x + pm[w].y * pm[w].y;
        const float r = rsqrtf(block_sum<8>(sq, s_warp) / (float)D + eps);
        if (tid == 0 && rstd_norm != nullptr) rstd_norm[(size_t)m * W + w] = r;
        const float zx = pm[w].x * r * wf.x;
        const float zy = pm[w].y * r * wf.y;
        store_pair(z_norm, (size_t)(m * W + w) * P + tid, zx, zy);
        store_pair(gate_in, (size_t)(m * W + w) * (2 * P) + tid, zx, zy);
    }

    // Pass 2: neighbor-diff RMS -> write gate_in[..., D:]
    #pragma unroll
    for (int w = 0; w < W; ++w) {
        float dx = 0.0f, dy = 0.0f;
        if (mode_id == CANVAS_MODE_NORMAL) {
            if (w + 1 < W) { dx += pm[w + 1].x; dy += pm[w + 1].y; }
            if (w > 0)     { dx -= pm[w - 1].x; dy -= pm[w - 1].y; }
        } else if (mode_id == CANVAS_MODE_CAUSAL) {
            if (w > 0)     { dx = -pm[w - 1].x; dy = -pm[w - 1].y; }
        }
        float r_d = 0.0f;
        if (mode_id != CANVAS_MODE_DIAGONAL_ISOLATED) {
            const float sq = dx * dx + dy * dy;
            r_d = rsqrtf(block_sum<8>(sq, s_warp) / (float)D + eps);
        }
        if (tid == 0 && rstd_diff != nullptr) rstd_diff[(size_t)m * W + w] = r_d;
        store_pair(gate_in, (size_t)(m * W + w) * (2 * P) + P + tid, dx * r_d, dy * r_d);
    }
}

template <typename T>
__global__ void canvas_norm_diff_cat_bwd_kernel(
    const T* __restrict__ p_blk,       // [M, 8, D]
    const T* __restrict__ wo_out,      // [M, 8, D]
    const float* __restrict__ w_ffn,   // [D]
    const float* __restrict__ rstd_norm, // [M, 8]
    const float* __restrict__ rstd_diff, // [M, 8]
    const T* __restrict__ dz_norm,     // [M, 8, D] (may be nullptr)
    const T* __restrict__ dgate_in,    // [M, 8, 2*D] (may be nullptr)
    T* __restrict__ dp_mid,            // [M, 8, D]
    float* __restrict__ part_w,        // [G, D]
    int M,
    int D,
    int mode_id
) {
    constexpr int W = 8;
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int P = D >> 1; // 256 pairs for D=512
    if (tid >= P) return;

    __shared__ float s_warp[8];
    const float2 wf = load_pair(w_ffn, tid);
    float acc_wx = 0.0f, acc_wy = 0.0f;

    for (int m = bid; m < M; m += gridDim.x) {
        float2 pm[W], dpm[W];
        #pragma unroll
        for (int w = 0; w < W; ++w) {
            const size_t off = (size_t)(m * W + w) * P + tid;
            const float2 pb = load_pair(p_blk, off);
            const float2 wo = load_pair(wo_out, off);
            pm[w] = make_float2(pb.x + wo.x, pb.y + wo.y);
            dpm[w] = make_float2(0.0f, 0.0f);
        }

        // 1. Backprop z_norm + gate_in[..., :D] through RMSNorm(pm[w], w_ffn)
        #pragma unroll
        for (int w = 0; w < W; ++w) {
            float gzx = 0.0f, gzy = 0.0f;
            if (dz_norm != nullptr) {
                const float2 g0 = load_pair(dz_norm, (size_t)(m * W + w) * P + tid);
                gzx += g0.x; gzy += g0.y;
            }
            if (dgate_in != nullptr) {
                const float2 g1 = load_pair(dgate_in, (size_t)(m * W + w) * (2 * P) + tid);
                gzx += g1.x; gzy += g1.y;
            }
            const float r = rstd_norm[(size_t)m * W + w];
            acc_wx = fmaf(gzx, pm[w].x * r, acc_wx);
            acc_wy = fmaf(gzy, pm[w].y * r, acc_wy);

            const float gnx = gzx * wf.x;
            const float gny = gzy * wf.y;
            const float coeff = block_sum<8>(gnx * pm[w].x + gny * pm[w].y, s_warp) * (r * r) / (float)D;
            dpm[w].x += r * (gnx - coeff * pm[w].x);
            dpm[w].y += r * (gny - coeff * pm[w].y);
        }

        // 2. Backprop gate_in[..., D:] through neighbor-diff RMS_free
        if (dgate_in != nullptr && mode_id != CANVAS_MODE_DIAGONAL_ISOLATED) {
            #pragma unroll
            for (int w = 0; w < W; ++w) {
                if (mode_id == CANVAS_MODE_CAUSAL && w == 0) continue; // raw_diff[0] is constant zero padding
                float rx = 0.0f, ry = 0.0f;
                if (mode_id == CANVAS_MODE_NORMAL) {
                    if (w + 1 < W) { rx += pm[w + 1].x; ry += pm[w + 1].y; }
                    if (w > 0)     { rx -= pm[w - 1].x; ry -= pm[w - 1].y; }
                } else {
                    rx = -pm[w - 1].x; ry = -pm[w - 1].y;
                }
                const float2 gd = load_pair(dgate_in, (size_t)(m * W + w) * (2 * P) + P + tid);
                const float r = rstd_diff[(size_t)m * W + w];
                const float coeff = block_sum<8>(rx * gd.x + ry * gd.y, s_warp) * (r * r) / (float)D;
                const float drx = r * (gd.x - coeff * rx);
                const float dry = r * (gd.y - coeff * ry);
                if (mode_id == CANVAS_MODE_NORMAL) {
                    if (w + 1 < W) { dpm[w + 1].x += drx; dpm[w + 1].y += dry; }
                    if (w > 0)     { dpm[w - 1].x -= drx; dpm[w - 1].y -= dry; }
                } else {
                    dpm[w - 1].x -= drx; dpm[w - 1].y -= dry;
                }
            }
        }

        #pragma unroll
        for (int w = 0; w < W; ++w) {
            store_pair(dp_mid, (size_t)(m * W + w) * P + tid, dpm[w].x, dpm[w].y);
        }
    }

    part_w[(size_t)bid * D + 2 * tid] = acc_wx;
    part_w[(size_t)bid * D + 2 * tid + 1] = acc_wy;
}

// ============================================================================
// Op 3: portia_lane_pool (K == 4 weighted readout)
// ============================================================================

template <typename T>
__global__ void lane_pool_fwd_kernel(
    const T* __restrict__ lanes,       // [N, 4, D]
    const float* __restrict__ w_ro,    // [4, D]
    const float* __restrict__ b_ro,    // [4]
    T* __restrict__ pooled,            // [N, D]
    float* __restrict__ rstd_out,      // [N, 4] or nullptr
    float* __restrict__ w_out,         // [N, 4] or nullptr
    int D,
    float eps
) {
    const int n = blockIdx.x;
    const int tid = threadIdx.x;
    const int P = D >> 1;
    const size_t base_p = (size_t)n * 4 * P;

    __shared__ float s_warp[8];
    __shared__ float s_w[4];

    float scores[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float sq = 0.0f, dot = 0.0f;
        for (int p = tid; p < P; p += blockDim.x) {
            const float2 lv = load_pair(lanes, base_p + (size_t)k * P + p);
            const float2 wv = load_pair(w_ro, (size_t)k * P + p);
            sq += lv.x * lv.x + lv.y * lv.y;
            dot += lv.x * wv.x + lv.y * wv.y;
        }
        const float r = rsqrtf(block_sum<8>(sq, s_warp) / (float)D + eps);
        const float sc = block_sum<8>(dot, s_warp) * r + b_ro[k];
        if (tid == 0) {
            scores[k] = sc;
            if (rstd_out != nullptr) rstd_out[(size_t)n * 4 + k] = r;
        }
    }
    if (tid == 0) {
        float mx = fmaxf(fmaxf(scores[0], scores[1]), fmaxf(scores[2], scores[3]));
        float e0 = expf(scores[0] - mx), e1 = expf(scores[1] - mx);
        float e2 = expf(scores[2] - mx), e3 = expf(scores[3] - mx);
        float inv = 1.0f / (e0 + e1 + e2 + e3);
        s_w[0] = e0 * inv; s_w[1] = e1 * inv; s_w[2] = e2 * inv; s_w[3] = e3 * inv;
        if (w_out != nullptr) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) w_out[(size_t)n * 4 + k] = s_w[k];
        }
    }
    __syncthreads();

    const float w0 = s_w[0], w1 = s_w[1], w2 = s_w[2], w3 = s_w[3];
    for (int p = tid; p < P; p += blockDim.x) {
        const float2 l0 = load_pair(lanes, base_p + p);
        const float2 l1 = load_pair(lanes, base_p + P + p);
        const float2 l2 = load_pair(lanes, base_p + 2 * P + p);
        const float2 l3 = load_pair(lanes, base_p + 3 * P + p);
        store_pair(
            pooled,
            (size_t)n * P + p,
            w0 * l0.x + w1 * l1.x + w2 * l2.x + w3 * l3.x,
            w0 * l0.y + w1 * l1.y + w2 * l2.y + w3 * l3.y
        );
    }
}

template <typename T>
__global__ void lane_pool_bwd_kernel(
    const T* __restrict__ lanes,       // [N, 4, D]
    const float* __restrict__ w_ro,    // [4, D]
    const float* __restrict__ rstd,    // [N, 4]
    const float* __restrict__ w_out,   // [N, 4]
    const T* __restrict__ d_pooled,    // [N, D]
    T* __restrict__ d_lanes,           // [N, 4, D]
    float* __restrict__ part_w,        // [G, 4*D]
    float* __restrict__ part_b,        // [G, 4]
    int N,
    int D
) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int P = D >> 1;

    __shared__ float s_warp[8];
    __shared__ float s_ds[4];
    float acc_b[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc_wx[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc_wy[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int n = bid; n < N; n += gridDim.x) {
        const size_t base_p = (size_t)n * 4 * P;
        float dw_k[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float dot = 0.0f;
            for (int p = tid; p < P; p += blockDim.x) {
                const float2 lv = load_pair(lanes, base_p + (size_t)k * P + p);
                const float2 gv = load_pair(d_pooled, (size_t)n * P + p);
                dot += lv.x * gv.x + lv.y * gv.y;
            }
            const float tot = block_sum<8>(dot, s_warp);
            if (tid == 0) dw_k[k] = tot;
        }
        if (tid == 0) {
            float wv[4];
            float dot_w = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                wv[k] = w_out[(size_t)n * 4 + k];
                dot_w += wv[k] * dw_k[k];
            }
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float ds = wv[k] * (dw_k[k] - dot_w);
                s_ds[k] = ds;
                acc_b[k] += ds;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float ds = s_ds[k];
            const float r = rstd[(size_t)n * 4 + k];
            const float wk = w_out[(size_t)n * 4 + k];
            float l_dot_w = 0.0f;
            for (int p = tid; p < P; p += blockDim.x) {
                const float2 lv = load_pair(lanes, base_p + (size_t)k * P + p);
                const float2 wv = load_pair(w_ro, (size_t)k * P + p);
                l_dot_w += lv.x * wv.x + lv.y * wv.y;
            }
            const float coeff = block_sum<8>(l_dot_w, s_warp) * (r * r) / (float)D;
            for (int p = tid; p < P; p += blockDim.x) {
                const float2 lv = load_pair(lanes, base_p + (size_t)k * P + p);
                const float2 wv = load_pair(w_ro, (size_t)k * P + p);
                const float2 gv = load_pair(d_pooled, (size_t)n * P + p);
                const float dlx = wk * gv.x + ds * r * (wv.x - coeff * lv.x);
                const float dly = wk * gv.y + ds * r * (wv.y - coeff * lv.y);
                store_pair(d_lanes, base_p + (size_t)k * P + p, dlx, dly);
                if (p == tid) {
                    acc_wx[k] = fmaf(ds * r, lv.x, acc_wx[k]);
                    acc_wy[k] = fmaf(ds * r, lv.y, acc_wy[k]);
                }
            }
        }
    }

    if (tid < P) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            part_w[(size_t)bid * (4 * D) + k * D + 2 * tid] = acc_wx[k];
            part_w[(size_t)bid * (4 * D) + k * D + 2 * tid + 1] = acc_wy[k];
        }
    }
    if (tid == 0) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) part_b[(size_t)bid * 4 + k] = acc_b[k];
    }
}

// ============================================================================
// Op 4: portia_mhc_read_norm (u_a = sum_k alpha_a[k] * lanes[k] -> RMSNorm)
// ============================================================================

template <typename T>
__global__ void mhc_read_norm_fwd_kernel(
    const T* __restrict__ lanes,       // [N, 4, D]
    const float* __restrict__ alpha,   // [N, 4]
    const float* __restrict__ w_norm,  // [D]
    T* __restrict__ out,               // [N, D]
    float* __restrict__ rstd_out,      // [N] or nullptr
    int D,
    float eps
) {
    const int n = blockIdx.x;
    const int tid = threadIdx.x;
    const int P = D >> 1;
    const size_t base_p = (size_t)n * 4 * P;

    __shared__ float s_warp[8];
    const float a0 = alpha[(size_t)n * 4 + 0];
    const float a1 = alpha[(size_t)n * 4 + 1];
    const float a2 = alpha[(size_t)n * 4 + 2];
    const float a3 = alpha[(size_t)n * 4 + 3];

    float sq = 0.0f;
    float ux_r = 0.0f, uy_r = 0.0f;
    for (int p = tid; p < P; p += blockDim.x) {
        const float2 l0 = load_pair(lanes, base_p + p);
        const float2 l1 = load_pair(lanes, base_p + P + p);
        const float2 l2 = load_pair(lanes, base_p + 2 * P + p);
        const float2 l3 = load_pair(lanes, base_p + 3 * P + p);
        const float ux = a0 * l0.x + a1 * l1.x + a2 * l2.x + a3 * l3.x;
        const float uy = a0 * l0.y + a1 * l1.y + a2 * l2.y + a3 * l3.y;
        sq += ux * ux + uy * uy;
        if (p == tid) { ux_r = ux; uy_r = uy; }
    }
    const float r = rsqrtf(block_sum<8>(sq, s_warp) / (float)D + eps);
    if (tid == 0 && rstd_out != nullptr) rstd_out[n] = r;

    if (P <= blockDim.x) {
        if (tid < P) {
            const float2 wv = load_pair(w_norm, tid);
            store_pair(out, (size_t)n * P + tid, ux_r * r * wv.x, uy_r * r * wv.y);
        }
    } else {
        for (int p = tid; p < P; p += blockDim.x) {
            const float2 l0 = load_pair(lanes, base_p + p);
            const float2 l1 = load_pair(lanes, base_p + P + p);
            const float2 l2 = load_pair(lanes, base_p + 2 * P + p);
            const float2 l3 = load_pair(lanes, base_p + 3 * P + p);
            const float ux = a0 * l0.x + a1 * l1.x + a2 * l2.x + a3 * l3.x;
            const float uy = a0 * l0.y + a1 * l1.y + a2 * l2.y + a3 * l3.y;
            const float2 wv = load_pair(w_norm, p);
            store_pair(out, (size_t)n * P + p, ux * r * wv.x, uy * r * wv.y);
        }
    }
}

template <typename T>
__global__ void mhc_read_norm_bwd_kernel(
    const T* __restrict__ lanes,       // [N, 4, D]
    const float* __restrict__ alpha,   // [N, 4]
    const float* __restrict__ w_norm,  // [D]
    const float* __restrict__ rstd,    // [N]
    const T* __restrict__ dout,        // [N, D]
    T* __restrict__ d_lanes,           // [N, 4, D]
    float* __restrict__ d_alpha,       // [N, 4]
    float* __restrict__ part_w,        // [G, D]
    int N,
    int D
) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int P = D >> 1; // 256 for D=512

    __shared__ float s_warp[8];
    const float2 wv = (tid < P) ? load_pair(w_norm, tid) : make_float2(0.0f, 0.0f);
    float acc_wx = 0.0f, acc_wy = 0.0f;

    for (int n = bid; n < N; n += gridDim.x) {
        const size_t base_p = (size_t)n * 4 * P;
        const float a0 = alpha[(size_t)n * 4 + 0];
        const float a1 = alpha[(size_t)n * 4 + 1];
        const float a2 = alpha[(size_t)n * 4 + 2];
        const float a3 = alpha[(size_t)n * 4 + 3];
        const float r = rstd[n];

        float2 l0 = make_float2(0.0f, 0.0f), l1 = l0, l2 = l0, l3 = l0;
        float ux = 0.0f, uy = 0.0f, gnx = 0.0f, gny = 0.0f;
        if (tid < P) {
            l0 = load_pair(lanes, base_p + tid);
            l1 = load_pair(lanes, base_p + P + tid);
            l2 = load_pair(lanes, base_p + 2 * P + tid);
            l3 = load_pair(lanes, base_p + 3 * P + tid);
            ux = a0 * l0.x + a1 * l1.x + a2 * l2.x + a3 * l3.x;
            uy = a0 * l0.y + a1 * l1.y + a2 * l2.y + a3 * l3.y;
            const float2 gv = load_pair(dout, (size_t)n * P + tid);
            acc_wx = fmaf(gv.x, ux * r, acc_wx);
            acc_wy = fmaf(gv.y, uy * r, acc_wy);
            gnx = gv.x * wv.x;
            gny = gv.y * wv.y;
        }
        const float coeff = block_sum<8>(gnx * ux + gny * uy, s_warp) * (r * r) / (float)D;
        const float dux = r * (gnx - coeff * ux);
        const float duy = r * (gny - coeff * uy);

        if (tid < P) {
            store_pair(d_lanes, base_p + tid, a0 * dux, a0 * duy);
            store_pair(d_lanes, base_p + P + tid, a1 * dux, a1 * duy);
            store_pair(d_lanes, base_p + 2 * P + tid, a2 * dux, a2 * duy);
            store_pair(d_lanes, base_p + 3 * P + tid, a3 * dux, a3 * duy);
        }

        const float da0 = block_sum<8>(dux * l0.x + duy * l0.y, s_warp);
        const float da1 = block_sum<8>(dux * l1.x + duy * l1.y, s_warp);
        const float da2 = block_sum<8>(dux * l2.x + duy * l2.y, s_warp);
        const float da3 = block_sum<8>(dux * l3.x + duy * l3.y, s_warp);
        if (tid == 0) {
            d_alpha[(size_t)n * 4 + 0] = da0;
            d_alpha[(size_t)n * 4 + 1] = da1;
            d_alpha[(size_t)n * 4 + 2] = da2;
            d_alpha[(size_t)n * 4 + 3] = da3;
        }
    }
    if (tid < P) {
        part_w[(size_t)bid * D + 2 * tid] = acc_wx;
        part_w[(size_t)bid * D + 2 * tid + 1] = acc_wy;
    }
}

// ============================================================================
// Op 5: portia_q_norm_rope (Dh == 64, rotary_dim == 32; 1 warp per (b, t, h))
// ============================================================================

template <typename T>
__global__ void q_norm_rope_fwd_kernel(
    const T* __restrict__ q_proj,      // [B, T, H, 64]
    const float* __restrict__ qw,      // [64]
    const float* __restrict__ q_cos,   // [B, T, 16]
    const float* __restrict__ q_sin,   // [B, T, 16]
    T* __restrict__ q_out,             // [B, H, T, 64]
    float* __restrict__ rstd_out,      // [B*T*H] or nullptr
    int B,
    int T_len,
    int H,
    float eps
) {
    constexpr int WPB = 4;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int bth = blockIdx.x * WPB + wid;
    const int total = B * T_len * H;
    if (bth >= total) return;

    const int h = bth % H;
    const int bt = bth / H;
    const int t = bt % T_len;
    const int b = bt / T_len;

    const float2 qv = load_pair(q_proj, (size_t)bth * 32 + lane);
    const float2 wv = load_pair(qw, lane);
    const float sq = warp_sum(qv.x * qv.x + qv.y * qv.y);
    const float r = __shfl_sync(0xffffffff, rsqrtf(sq * (1.0f / 64.0f) + eps), 0);
    if (lane == 0 && rstd_out != nullptr) rstd_out[bth] = r;

    const float nx = qv.x * r * wv.x;
    const float ny = qv.y * r * wv.y;
    float ox = nx, oy = ny;
    if (lane < 16) {
        const float c = q_cos[(size_t)bt * 16 + lane];
        const float s = q_sin[(size_t)bt * 16 + lane];
        ox = nx * c - ny * s;
        oy = nx * s + ny * c;
    }
    const size_t out_pair = ((size_t)(b * H + h) * T_len + t) * 32 + lane;
    store_pair(q_out, out_pair, ox, oy);
}

template <typename T>
__global__ void q_norm_rope_bwd_kernel(
    const T* __restrict__ q_proj,      // [B, T, H, 64]
    const float* __restrict__ qw,      // [64]
    const float* __restrict__ q_cos,   // [B, T, 16]
    const float* __restrict__ q_sin,   // [B, T, 16]
    const float* __restrict__ rstd,    // [B*T*H]
    const T* __restrict__ dq_out,      // [B, H, T, 64]
    T* __restrict__ dq_proj,           // [B, T, H, 64]
    float* __restrict__ part_w,        // [G, 64]
    int B,
    int T_len,
    int H
) {
    constexpr int WPB = 4;
    const int bid = blockIdx.x;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int total = B * T_len * H;

    __shared__ float s_w[WPB][64];
    const float2 wv = load_pair(qw, lane);
    float acc_wx = 0.0f, acc_wy = 0.0f;

    for (int bth = bid * WPB + wid; bth < total; bth += gridDim.x * WPB) {
        const int h = bth % H;
        const int bt = bth / H;
        const int t = bt % T_len;
        const int b = bt / T_len;

        const float2 qv = load_pair(q_proj, (size_t)bth * 32 + lane);
        const size_t out_pair = ((size_t)(b * H + h) * T_len + t) * 32 + lane;
        const float2 dov = load_pair(dq_out, out_pair);
        const float r = rstd[bth];

        float gx = dov.x, gy = dov.y;
        if (lane < 16) {
            const float c = q_cos[(size_t)bt * 16 + lane];
            const float s = q_sin[(size_t)bt * 16 + lane];
            gx = dov.x * c + dov.y * s;
            gy = -dov.x * s + dov.y * c;
        }

        acc_wx = fmaf(gx, qv.x * r, acc_wx);
        acc_wy = fmaf(gy, qv.y * r, acc_wy);

        const float gnx = gx * wv.x;
        const float gny = gy * wv.y;
        const float dot = warp_sum(gnx * qv.x + gny * qv.y);
        const float coeff = __shfl_sync(0xffffffff, dot * (r * r) * (1.0f / 64.0f), 0);
        store_pair(dq_proj, (size_t)bth * 32 + lane, r * (gnx - coeff * qv.x), r * (gny - coeff * qv.y));
    }

    s_w[wid][2 * lane] = acc_wx;
    s_w[wid][2 * lane + 1] = acc_wy;
    __syncthreads();
    if (wid == 0) {
        const int i0 = 2 * lane, i1 = i0 + 1;
        float w0 = 0.0f, w1 = 0.0f;
        #pragma unroll
        for (int r = 0; r < WPB; ++r) { w0 += s_w[r][i0]; w1 += s_w[r][i1]; }
        part_w[(size_t)bid * 64 + i0] = w0;
        part_w[(size_t)bid * 64 + i1] = w1;
    }
}

// ============================================================================
// Op 6: portia_lane_broadcast_add (lanes [N, 4, D] + upd [N, D])
// ============================================================================

template <typename T>
__global__ void lane_broadcast_add_fwd_kernel(
    const T* __restrict__ lanes, // [N, 4, D]
    const T* __restrict__ upd,   // [N, D]
    T* __restrict__ out,         // [N, 4, D]
    int N,
    int P
) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)N * P;
    if (idx >= total) return;
    const int n = (int)(idx / P);
    const int p = (int)(idx % P);
    const float2 u = load_pair(upd, idx);
    const size_t base = (size_t)n * 4 * P + p;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float2 l = load_pair(lanes, base + (size_t)k * P);
        store_pair(out, base + (size_t)k * P, l.x + u.x, l.y + u.y);
    }
}

template <typename T>
__global__ void lane_broadcast_add_bwd_kernel(
    const T* __restrict__ dout,  // [N, 4, D]
    T* __restrict__ dupd,        // [N, D]
    int N,
    int P
) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)N * P;
    if (idx >= total) return;
    const int n = (int)(idx / P);
    const int p = (int)(idx % P);
    const size_t base = (size_t)n * 4 * P + p;
    const float2 d0 = load_pair(dout, base);
    const float2 d1 = load_pair(dout, base + P);
    const float2 d2 = load_pair(dout, base + 2 * P);
    const float2 d3 = load_pair(dout, base + 3 * P);
    store_pair(dupd, idx, d0.x + d1.x + d2.x + d3.x, d0.y + d1.y + d2.y + d3.y);
}

// ============================================================================
// Op 7: portia_swiglu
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

} // namespace

// ============================================================================
// C++ PyTorch Entry Points
// ============================================================================

std::vector<torch::Tensor> canvas_attn_fwd(
    torch::Tensor q_proj, torch::Tensor k_proj, torch::Tensor v_proj,
    torch::Tensor qw, torch::Tensor kw, torch::Tensor b_rel,
    double eps, int64_t mode_id, bool need_saved
) {
    auto q_c = q_proj.contiguous();
    auto k_c = k_proj.contiguous();
    auto v_c = v_proj.contiguous();
    auto qw_c = qw.to(torch::kFloat32).contiguous();
    auto kw_c = kw.to(torch::kFloat32).contiguous();
    auto br_c = b_rel.to(torch::kFloat32).contiguous();
    const int M = (int)q_c.size(0);
    const int H = (int)q_c.size(2);
    const int MH = M * H;
    auto f32_opts = q_c.options().dtype(torch::kFloat32);
    auto out = torch::empty_like(q_c);
    auto probs = need_saved ? torch::empty({MH, 8, 8}, f32_opts) : torch::empty({0}, f32_opts);
    auto qr = need_saved ? torch::empty({MH, 8}, f32_opts) : torch::empty({0}, f32_opts);
    auto kr = need_saved ? torch::empty({MH, 8}, f32_opts) : torch::empty({0}, f32_opts);
    if (MH == 0) return {out, probs, qr, kr};

    constexpr int WPB = 4;
    const int blocks = (MH + WPB - 1) / WPB;
    auto stream = at::cuda::getCurrentCUDAStream();
    float* p_ptr = need_saved ? probs.data_ptr<float>() : nullptr;
    float* qr_ptr = need_saved ? qr.data_ptr<float>() : nullptr;
    float* kr_ptr = need_saved ? kr.data_ptr<float>() : nullptr;
    if (q_c.scalar_type() == torch::kBFloat16) {
        canvas_attn_fwd_kernel<__nv_bfloat16><<<blocks, WPB * 32, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(k_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(v_c.data_ptr<at::BFloat16>()),
            qw_c.data_ptr<float>(), kw_c.data_ptr<float>(), br_c.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            p_ptr, qr_ptr, kr_ptr, M, H, (float)eps, (int)mode_id
        );
    } else {
        canvas_attn_fwd_kernel<float><<<blocks, WPB * 32, 0, stream>>>(
            q_c.data_ptr<float>(), k_c.data_ptr<float>(), v_c.data_ptr<float>(),
            qw_c.data_ptr<float>(), kw_c.data_ptr<float>(), br_c.data_ptr<float>(),
            out.data_ptr<float>(), p_ptr, qr_ptr, kr_ptr, M, H, (float)eps, (int)mode_id
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out, probs, qr, kr};
}

std::vector<torch::Tensor> canvas_attn_bwd(
    torch::Tensor q_proj, torch::Tensor k_proj, torch::Tensor v_proj,
    torch::Tensor qw, torch::Tensor kw,
    torch::Tensor probs, torch::Tensor q_rstd, torch::Tensor k_rstd,
    torch::Tensor dout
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
    const int M = (int)q_c.size(0);
    const int H = (int)q_c.size(2);
    const int MH = M * H;
    auto f32_opts = q_c.options().dtype(torch::kFloat32);
    auto dq = torch::empty_like(q_c);
    auto dk = torch::empty_like(k_c);
    auto dv = torch::empty_like(v_c);
    auto dqw = torch::zeros({64}, f32_opts);
    auto dkw = torch::zeros({64}, f32_opts);
    auto dbr = torch::zeros({8, 8}, f32_opts);
    if (MH == 0) return {dq, dk, dv, dqw, dkw, dbr};

    constexpr int WPB = 4;
    const int G = std::min((MH + WPB - 1) / WPB, 140);
    auto part_qw = torch::empty({G, 64}, f32_opts);
    auto part_kw = torch::empty({G, 64}, f32_opts);
    auto part_br = torch::empty({G, 64}, f32_opts);
    auto stream = at::cuda::getCurrentCUDAStream();
    if (q_c.scalar_type() == torch::kBFloat16) {
        canvas_attn_bwd_kernel<__nv_bfloat16><<<G, WPB * 32, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(k_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(v_c.data_ptr<at::BFloat16>()),
            qw_c.data_ptr<float>(), kw_c.data_ptr<float>(),
            p_c.data_ptr<float>(), qr_c.data_ptr<float>(), kr_c.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(do_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(dq.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(dk.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(dv.data_ptr<at::BFloat16>()),
            part_qw.data_ptr<float>(), part_kw.data_ptr<float>(), part_br.data_ptr<float>(), M, H
        );
    } else {
        canvas_attn_bwd_kernel<float><<<G, WPB * 32, 0, stream>>>(
            q_c.data_ptr<float>(), k_c.data_ptr<float>(), v_c.data_ptr<float>(),
            qw_c.data_ptr<float>(), kw_c.data_ptr<float>(),
            p_c.data_ptr<float>(), qr_c.data_ptr<float>(), kr_c.data_ptr<float>(),
            do_c.data_ptr<float>(), dq.data_ptr<float>(), dk.data_ptr<float>(), dv.data_ptr<float>(),
            part_qw.data_ptr<float>(), part_kw.data_ptr<float>(), part_br.data_ptr<float>(), M, H
        );
    }
    reduce_rows_kernel<<<1, 64, 0, stream>>>(part_qw.data_ptr<float>(), dqw.data_ptr<float>(), G, 64);
    reduce_rows_kernel<<<1, 64, 0, stream>>>(part_kw.data_ptr<float>(), dkw.data_ptr<float>(), G, 64);
    reduce_rows_kernel<<<1, 64, 0, stream>>>(part_br.data_ptr<float>(), dbr.data_ptr<float>(), G, 64);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dq, dk, dv, dqw, dkw, dbr};
}

std::vector<torch::Tensor> canvas_norm_diff_cat_fwd(
    torch::Tensor p_blk, torch::Tensor wo_out, torch::Tensor w_ffn,
    double eps, int64_t mode_id, bool need_saved
) {
    auto pb_c = p_blk.contiguous();
    auto wo_c = wo_out.contiguous();
    auto wf_c = w_ffn.to(torch::kFloat32).contiguous();
    const int M = (int)pb_c.size(0);
    const int D = (int)pb_c.size(2);
    auto f32_opts = pb_c.options().dtype(torch::kFloat32);
    auto z_norm = torch::empty_like(pb_c);
    auto gate_in = torch::empty({M, 8, 2 * D}, pb_c.options());
    auto rn = need_saved ? torch::empty({M, 8}, f32_opts) : torch::empty({0}, f32_opts);
    auto rd = need_saved ? torch::empty({M, 8}, f32_opts) : torch::empty({0}, f32_opts);
    if (M == 0) return {z_norm, gate_in, rn, rd};

    auto stream = at::cuda::getCurrentCUDAStream();
    float* rn_ptr = need_saved ? rn.data_ptr<float>() : nullptr;
    float* rd_ptr = need_saved ? rd.data_ptr<float>() : nullptr;
    if (pb_c.scalar_type() == torch::kBFloat16) {
        canvas_norm_diff_cat_fwd_kernel<__nv_bfloat16><<<M, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(pb_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(wo_c.data_ptr<at::BFloat16>()),
            wf_c.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(z_norm.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(gate_in.data_ptr<at::BFloat16>()),
            rn_ptr, rd_ptr, D, (float)eps, (int)mode_id
        );
    } else {
        canvas_norm_diff_cat_fwd_kernel<float><<<M, 256, 0, stream>>>(
            pb_c.data_ptr<float>(), wo_c.data_ptr<float>(), wf_c.data_ptr<float>(),
            z_norm.data_ptr<float>(), gate_in.data_ptr<float>(),
            rn_ptr, rd_ptr, D, (float)eps, (int)mode_id
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {z_norm, gate_in, rn, rd};
}

std::vector<torch::Tensor> canvas_norm_diff_cat_bwd(
    torch::Tensor p_blk, torch::Tensor wo_out, torch::Tensor w_ffn,
    torch::Tensor rstd_norm, torch::Tensor rstd_diff,
    torch::Tensor dz_norm, torch::Tensor dgate_in, int64_t mode_id
) {
    auto pb_c = p_blk.contiguous();
    auto wo_c = wo_out.contiguous();
    auto wf_c = w_ffn.to(torch::kFloat32).contiguous();
    auto rn_c = rstd_norm.contiguous();
    auto rd_c = rstd_diff.contiguous();
    const bool has_dz = dz_norm.numel() > 0;
    const bool has_dg = dgate_in.numel() > 0;
    auto dz_c = has_dz ? dz_norm.contiguous() : dz_norm;
    auto dg_c = has_dg ? dgate_in.contiguous() : dgate_in;
    const int M = (int)pb_c.size(0);
    const int D = (int)pb_c.size(2);
    auto f32_opts = pb_c.options().dtype(torch::kFloat32);
    auto dp_mid = torch::empty_like(pb_c);
    auto dw = torch::zeros({D}, f32_opts);
    if (M == 0) return {dp_mid, dw};

    const int G = std::min(M, 140);
    auto part_w = torch::empty({G, D}, f32_opts);
    auto stream = at::cuda::getCurrentCUDAStream();
    if (pb_c.scalar_type() == torch::kBFloat16) {
        const __nv_bfloat16* dz_p = has_dz ? reinterpret_cast<const __nv_bfloat16*>(dz_c.data_ptr<at::BFloat16>()) : nullptr;
        const __nv_bfloat16* dg_p = has_dg ? reinterpret_cast<const __nv_bfloat16*>(dg_c.data_ptr<at::BFloat16>()) : nullptr;
        canvas_norm_diff_cat_bwd_kernel<__nv_bfloat16><<<G, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(pb_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(wo_c.data_ptr<at::BFloat16>()),
            wf_c.data_ptr<float>(), rn_c.data_ptr<float>(), rd_c.data_ptr<float>(),
            dz_p, dg_p, reinterpret_cast<__nv_bfloat16*>(dp_mid.data_ptr<at::BFloat16>()),
            part_w.data_ptr<float>(), M, D, (int)mode_id
        );
    } else {
        const float* dz_p = has_dz ? dz_c.data_ptr<float>() : nullptr;
        const float* dg_p = has_dg ? dg_c.data_ptr<float>() : nullptr;
        canvas_norm_diff_cat_bwd_kernel<float><<<G, 256, 0, stream>>>(
            pb_c.data_ptr<float>(), wo_c.data_ptr<float>(),
            wf_c.data_ptr<float>(), rn_c.data_ptr<float>(), rd_c.data_ptr<float>(),
            dz_p, dg_p, dp_mid.data_ptr<float>(),
            part_w.data_ptr<float>(), M, D, (int)mode_id
        );
    }
    reduce_rows_kernel<<<(D + 255) / 256, 256, 0, stream>>>(part_w.data_ptr<float>(), dw.data_ptr<float>(), G, D);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dp_mid, dw};
}

std::vector<torch::Tensor> lane_pool_fwd(
    torch::Tensor lanes, torch::Tensor w_ro, torch::Tensor b_ro, double eps, bool need_saved
) {
    auto l_c = lanes.contiguous();
    auto w_c = w_ro.to(torch::kFloat32).contiguous();
    auto b_c = b_ro.to(torch::kFloat32).contiguous();
    const int N = (int)l_c.size(0);
    const int D = (int)l_c.size(2);
    auto f32_opts = l_c.options().dtype(torch::kFloat32);
    auto pooled = torch::empty({N, D}, l_c.options());
    auto rstd = need_saved ? torch::empty({N, 4}, f32_opts) : torch::empty({0}, f32_opts);
    auto wout = need_saved ? torch::empty({N, 4}, f32_opts) : torch::empty({0}, f32_opts);
    if (N == 0) return {pooled, rstd, wout};
    auto stream = at::cuda::getCurrentCUDAStream();
    float* r_ptr = need_saved ? rstd.data_ptr<float>() : nullptr;
    float* w_ptr = need_saved ? wout.data_ptr<float>() : nullptr;
    if (l_c.scalar_type() == torch::kBFloat16) {
        lane_pool_fwd_kernel<__nv_bfloat16><<<N, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(l_c.data_ptr<at::BFloat16>()),
            w_c.data_ptr<float>(), b_c.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(pooled.data_ptr<at::BFloat16>()),
            r_ptr, w_ptr, D, (float)eps
        );
    } else {
        lane_pool_fwd_kernel<float><<<N, 256, 0, stream>>>(
            l_c.data_ptr<float>(), w_c.data_ptr<float>(), b_c.data_ptr<float>(),
            pooled.data_ptr<float>(), r_ptr, w_ptr, D, (float)eps
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {pooled, rstd, wout};
}

std::vector<torch::Tensor> lane_pool_bwd(
    torch::Tensor lanes, torch::Tensor w_ro, torch::Tensor rstd, torch::Tensor w_out, torch::Tensor d_pooled
) {
    auto l_c = lanes.contiguous();
    auto w_c = w_ro.to(torch::kFloat32).contiguous();
    auto r_c = rstd.contiguous();
    auto wo_c = w_out.contiguous();
    auto dp_c = d_pooled.contiguous();
    const int N = (int)l_c.size(0);
    const int D = (int)l_c.size(2);
    auto f32_opts = l_c.options().dtype(torch::kFloat32);
    auto d_l = torch::empty_like(l_c);
    auto d_w = torch::zeros({4, D}, f32_opts);
    auto d_b = torch::zeros({4}, f32_opts);
    if (N == 0) return {d_l, d_w, d_b};
    const int G = std::min(N, 140);
    auto part_w = torch::empty({G, 4 * D}, f32_opts);
    auto part_b = torch::empty({G, 4}, f32_opts);
    auto stream = at::cuda::getCurrentCUDAStream();
    if (l_c.scalar_type() == torch::kBFloat16) {
        lane_pool_bwd_kernel<__nv_bfloat16><<<G, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(l_c.data_ptr<at::BFloat16>()),
            w_c.data_ptr<float>(), r_c.data_ptr<float>(), wo_c.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(dp_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(d_l.data_ptr<at::BFloat16>()),
            part_w.data_ptr<float>(), part_b.data_ptr<float>(), N, D
        );
    } else {
        lane_pool_bwd_kernel<float><<<G, 256, 0, stream>>>(
            l_c.data_ptr<float>(), w_c.data_ptr<float>(), r_c.data_ptr<float>(), wo_c.data_ptr<float>(),
            dp_c.data_ptr<float>(), d_l.data_ptr<float>(),
            part_w.data_ptr<float>(), part_b.data_ptr<float>(), N, D
        );
    }
    reduce_rows_kernel<<<(4 * D + 255) / 256, 256, 0, stream>>>(part_w.data_ptr<float>(), d_w.data_ptr<float>(), G, 4 * D);
    reduce_rows_kernel<<<1, 32, 0, stream>>>(part_b.data_ptr<float>(), d_b.data_ptr<float>(), G, 4);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {d_l, d_w, d_b};
}

std::vector<torch::Tensor> mhc_read_norm_fwd(
    torch::Tensor lanes, torch::Tensor alpha, torch::Tensor w_norm, double eps, bool need_saved
) {
    auto l_c = lanes.contiguous();
    auto a_c = alpha.to(torch::kFloat32).contiguous();
    auto w_c = w_norm.to(torch::kFloat32).contiguous();
    const int N = (int)l_c.size(0);
    const int D = (int)l_c.size(2);
    auto f32_opts = l_c.options().dtype(torch::kFloat32);
    auto out = torch::empty({N, D}, l_c.options());
    auto rstd = need_saved ? torch::empty({N}, f32_opts) : torch::empty({0}, f32_opts);
    if (N == 0) return {out, rstd};
    auto stream = at::cuda::getCurrentCUDAStream();
    float* r_ptr = need_saved ? rstd.data_ptr<float>() : nullptr;
    if (l_c.scalar_type() == torch::kBFloat16) {
        mhc_read_norm_fwd_kernel<__nv_bfloat16><<<N, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(l_c.data_ptr<at::BFloat16>()),
            a_c.data_ptr<float>(), w_c.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            r_ptr, D, (float)eps
        );
    } else {
        mhc_read_norm_fwd_kernel<float><<<N, 256, 0, stream>>>(
            l_c.data_ptr<float>(), a_c.data_ptr<float>(), w_c.data_ptr<float>(),
            out.data_ptr<float>(), r_ptr, D, (float)eps
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out, rstd};
}

std::vector<torch::Tensor> mhc_read_norm_bwd(
    torch::Tensor lanes, torch::Tensor alpha, torch::Tensor w_norm, torch::Tensor rstd, torch::Tensor dout
) {
    auto l_c = lanes.contiguous();
    auto a_c = alpha.to(torch::kFloat32).contiguous();
    auto w_c = w_norm.to(torch::kFloat32).contiguous();
    auto r_c = rstd.contiguous();
    auto do_c = dout.contiguous();
    const int N = (int)l_c.size(0);
    const int D = (int)l_c.size(2);
    auto f32_opts = l_c.options().dtype(torch::kFloat32);
    auto dl = torch::empty_like(l_c);
    auto da = torch::empty({N, 4}, f32_opts);
    auto dw = torch::zeros({D}, f32_opts);
    if (N == 0) return {dl, da, dw};
    const int G = std::min(N, 140);
    auto part_w = torch::empty({G, D}, f32_opts);
    auto stream = at::cuda::getCurrentCUDAStream();
    if (l_c.scalar_type() == torch::kBFloat16) {
        mhc_read_norm_bwd_kernel<__nv_bfloat16><<<G, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(l_c.data_ptr<at::BFloat16>()),
            a_c.data_ptr<float>(), w_c.data_ptr<float>(), r_c.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(do_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(dl.data_ptr<at::BFloat16>()),
            da.data_ptr<float>(), part_w.data_ptr<float>(), N, D
        );
    } else {
        mhc_read_norm_bwd_kernel<float><<<G, 256, 0, stream>>>(
            l_c.data_ptr<float>(), a_c.data_ptr<float>(), w_c.data_ptr<float>(), r_c.data_ptr<float>(),
            do_c.data_ptr<float>(), dl.data_ptr<float>(),
            da.data_ptr<float>(), part_w.data_ptr<float>(), N, D
        );
    }
    reduce_rows_kernel<<<(D + 255) / 256, 256, 0, stream>>>(part_w.data_ptr<float>(), dw.data_ptr<float>(), G, D);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dl, da, dw};
}

std::vector<torch::Tensor> q_norm_rope_fwd(
    torch::Tensor q_proj, torch::Tensor qw, torch::Tensor q_cos, torch::Tensor q_sin,
    double eps, bool need_saved
) {
    auto q_c = q_proj.contiguous();
    auto qw_c = qw.to(torch::kFloat32).contiguous();
    auto cos_c = q_cos.to(torch::kFloat32).contiguous();
    auto sin_c = q_sin.to(torch::kFloat32).contiguous();
    const int B = (int)q_c.size(0);
    const int T_len = (int)q_c.size(1);
    const int H = (int)q_c.size(2);
    const int total = B * T_len * H;
    auto f32_opts = q_c.options().dtype(torch::kFloat32);
    auto out = torch::empty({B, H, T_len, 64}, q_c.options());
    auto rstd = need_saved ? torch::empty({total}, f32_opts) : torch::empty({0}, f32_opts);
    if (total == 0) return {out, rstd};

    constexpr int WPB = 4;
    const int blocks = (total + WPB - 1) / WPB;
    auto stream = at::cuda::getCurrentCUDAStream();
    float* r_ptr = need_saved ? rstd.data_ptr<float>() : nullptr;
    if (q_c.scalar_type() == torch::kBFloat16) {
        q_norm_rope_fwd_kernel<__nv_bfloat16><<<blocks, WPB * 32, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_c.data_ptr<at::BFloat16>()),
            qw_c.data_ptr<float>(), cos_c.data_ptr<float>(), sin_c.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            r_ptr, B, T_len, H, (float)eps
        );
    } else {
        q_norm_rope_fwd_kernel<float><<<blocks, WPB * 32, 0, stream>>>(
            q_c.data_ptr<float>(), qw_c.data_ptr<float>(), cos_c.data_ptr<float>(), sin_c.data_ptr<float>(),
            out.data_ptr<float>(), r_ptr, B, T_len, H, (float)eps
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out, rstd};
}

std::vector<torch::Tensor> q_norm_rope_bwd(
    torch::Tensor q_proj, torch::Tensor qw, torch::Tensor q_cos, torch::Tensor q_sin,
    torch::Tensor rstd, torch::Tensor dq_out
) {
    auto q_c = q_proj.contiguous();
    auto qw_c = qw.to(torch::kFloat32).contiguous();
    auto cos_c = q_cos.to(torch::kFloat32).contiguous();
    auto sin_c = q_sin.to(torch::kFloat32).contiguous();
    auto r_c = rstd.contiguous();
    auto do_c = dq_out.contiguous();
    const int B = (int)q_c.size(0);
    const int T_len = (int)q_c.size(1);
    const int H = (int)q_c.size(2);
    const int total = B * T_len * H;
    auto f32_opts = q_c.options().dtype(torch::kFloat32);
    auto dq = torch::empty_like(q_c);
    auto dqw = torch::zeros({64}, f32_opts);
    if (total == 0) return {dq, dqw};

    constexpr int WPB = 4;
    const int G = std::min((total + WPB - 1) / WPB, 140);
    auto part_w = torch::empty({G, 64}, f32_opts);
    auto stream = at::cuda::getCurrentCUDAStream();
    if (q_c.scalar_type() == torch::kBFloat16) {
        q_norm_rope_bwd_kernel<__nv_bfloat16><<<G, WPB * 32, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_c.data_ptr<at::BFloat16>()),
            qw_c.data_ptr<float>(), cos_c.data_ptr<float>(), sin_c.data_ptr<float>(),
            r_c.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(do_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(dq.data_ptr<at::BFloat16>()),
            part_w.data_ptr<float>(), B, T_len, H
        );
    } else {
        q_norm_rope_bwd_kernel<float><<<G, WPB * 32, 0, stream>>>(
            q_c.data_ptr<float>(), qw_c.data_ptr<float>(), cos_c.data_ptr<float>(), sin_c.data_ptr<float>(),
            r_c.data_ptr<float>(), do_c.data_ptr<float>(), dq.data_ptr<float>(),
            part_w.data_ptr<float>(), B, T_len, H
        );
    }
    reduce_rows_kernel<<<1, 64, 0, stream>>>(part_w.data_ptr<float>(), dqw.data_ptr<float>(), G, 64);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dq, dqw};
}

torch::Tensor lane_broadcast_add_fwd(torch::Tensor lanes, torch::Tensor upd) {
    auto l_c = lanes.contiguous();
    auto u_c = upd.contiguous();
    const int N = (int)l_c.size(0);
    const int P = (int)l_c.size(2) >> 1;
    auto out = torch::empty_like(l_c);
    const size_t total = (size_t)N * P;
    if (total == 0) return out;
    auto stream = at::cuda::getCurrentCUDAStream();
    const int blocks = (int)((total + 255) / 256);
    if (l_c.scalar_type() == torch::kBFloat16) {
        lane_broadcast_add_fwd_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(l_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(u_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), N, P
        );
    } else {
        lane_broadcast_add_fwd_kernel<float><<<blocks, 256, 0, stream>>>(
            l_c.data_ptr<float>(), u_c.data_ptr<float>(), out.data_ptr<float>(), N, P
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor lane_broadcast_add_bwd(torch::Tensor dout) {
    auto d_c = dout.contiguous();
    const int N = (int)d_c.size(0);
    const int D = (int)d_c.size(2);
    const int P = D >> 1;
    auto dupd = torch::empty({N, D}, d_c.options());
    const size_t total = (size_t)N * P;
    if (total == 0) return dupd;
    auto stream = at::cuda::getCurrentCUDAStream();
    const int blocks = (int)((total + 255) / 256);
    if (d_c.scalar_type() == torch::kBFloat16) {
        lane_broadcast_add_bwd_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(d_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(dupd.data_ptr<at::BFloat16>()), N, P
        );
    } else {
        lane_broadcast_add_bwd_kernel<float><<<blocks, 256, 0, stream>>>(
            d_c.data_ptr<float>(), dupd.data_ptr<float>(), N, P
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return dupd;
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

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("canvas_attn_fwd", &canvas_attn_fwd);
    m.def("canvas_attn_bwd", &canvas_attn_bwd);
    m.def("canvas_norm_diff_cat_fwd", &canvas_norm_diff_cat_fwd);
    m.def("canvas_norm_diff_cat_bwd", &canvas_norm_diff_cat_bwd);
    m.def("lane_pool_fwd", &lane_pool_fwd);
    m.def("lane_pool_bwd", &lane_pool_bwd);
    m.def("mhc_read_norm_fwd", &mhc_read_norm_fwd);
    m.def("mhc_read_norm_bwd", &mhc_read_norm_bwd);
    m.def("q_norm_rope_fwd", &q_norm_rope_fwd);
    m.def("q_norm_rope_bwd", &q_norm_rope_bwd);
    m.def("lane_broadcast_add_fwd", &lane_broadcast_add_fwd);
    m.def("lane_broadcast_add_bwd", &lane_broadcast_add_bwd);
    m.def("swiglu_fwd", &swiglu_fwd);
    m.def("swiglu_bwd", &swiglu_bwd);
}
