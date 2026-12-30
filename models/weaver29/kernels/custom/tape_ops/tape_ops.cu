// Fused Blackwell (sm_120) CUDA Kernels for Weaver-29M (Snap-to-Grid FSQ Discrete Micro-Opcode Loop).
//
// Zero-atomic, 100% deterministic forward & backward kernels supporting BF16 and FP32 with FP32 internal math:
//   1. weaver_tape_attn        : Warp-per-head 1xC Micro-Tape cross-attention directly on BF16/FP32 K/V
//                                (eliminates padded 64x64 FP32 fmha_cutlass + FP32 tape copies!)
//   2. weaver_fsq_quant        : Fused 4-level Lookup-Free FSQ scale/shift + tanh + round STE
//   3. weaver_lane_pool        : Fused RMS(lanes) + w_ro/b_ro softmax + weighted 4-lane readout
//   4. weaver_lane_scatter_add : Fused RMS(ctx_sym) + tanh(w_write) + signed 4-lane residual writeback
//   5. weaver_rms_free         : Vectorized parameter-free RMSNorm with optional dtype cast
//   6. weaver_swiglu           : Vectorized bf16x2/fp32 SwiGLU (silu(gate) * up)

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cmath>
#include <vector>

namespace {

constexpr int MAX_TAPE_C = 64;
constexpr int FSQ_MODE_SNAP = 0;
constexpr int FSQ_MODE_CONTINUOUS = 1;
constexpr int FSQ_MODE_CORRUPT = 2;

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
// Op 1: weaver_tape_attn (1 warp per (n, h) head; Dh == 64, C <= 64)
// ============================================================================

template <typename T>
__global__ void tape_attn_fwd_kernel(
    const T* __restrict__ q,          // [NH, 64]
    const T* __restrict__ k_tape,     // [NH, C, 64]
    const T* __restrict__ v_tape,     // [NH, C, 64]
    T* __restrict__ out,              // [NH, 64]
    float* __restrict__ probs_out,    // [NH, C] or nullptr
    int NH,
    int C
) {
    constexpr int WPB = 4;
    constexpr float SCALE = 0.125f; // 1 / sqrt(64)
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31; // 32 pairs = 64 dims
    const int nh = blockIdx.x * WPB + wid;
    if (nh >= NH) return;

    __shared__ float s_p[WPB][MAX_TAPE_C];

    const float2 qv = load_pair(q, (size_t)nh * 32 + lane);
    const size_t base_kv = (size_t)nh * C * 32;

    float mx = -1e30f;
    for (int c = 0; c < C; ++c) {
        const float2 kv = load_pair(k_tape, base_kv + (size_t)c * 32 + lane);
        const float sc = warp_sum(qv.x * kv.x + qv.y * kv.y) * SCALE;
        if (lane == 0) {
            s_p[wid][c] = sc;
            if (sc > mx) mx = sc;
        }
    }
    if (lane == 0) {
        float sum_e = 0.0f;
        for (int c = 0; c < C; ++c) {
            const float e = expf(s_p[wid][c] - mx);
            s_p[wid][c] = e;
            sum_e += e;
        }
        const float inv = 1.0f / sum_e;
        for (int c = 0; c < C; ++c) {
            const float p = s_p[wid][c] * inv;
            s_p[wid][c] = p;
            if (probs_out != nullptr) probs_out[(size_t)nh * C + c] = p;
        }
    }
    __syncwarp();

    float ox = 0.0f, oy = 0.0f;
    for (int c = 0; c < C; ++c) {
        const float p = s_p[wid][c];
        const float2 vv = load_pair(v_tape, base_kv + (size_t)c * 32 + lane);
        ox = fmaf(p, vv.x, ox);
        oy = fmaf(p, vv.y, oy);
    }
    store_pair(out, (size_t)nh * 32 + lane, ox, oy);
}

template <typename T>
__global__ void tape_attn_bwd_kernel(
    const T* __restrict__ q,          // [NH, 64]
    const T* __restrict__ k_tape,     // [NH, C, 64]
    const T* __restrict__ v_tape,     // [NH, C, 64]
    const float* __restrict__ probs,  // [NH, C]
    const T* __restrict__ dout,       // [NH, 64]
    T* __restrict__ dq,               // [NH, 64]
    T* __restrict__ dk_tape,          // [NH, C, 64]
    T* __restrict__ dv_tape,          // [NH, C, 64]
    int NH,
    int C
) {
    constexpr int WPB = 4;
    constexpr float SCALE = 0.125f;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nh = blockIdx.x * WPB + wid;
    if (nh >= NH) return;

    __shared__ float s_ds[WPB][MAX_TAPE_C];

    const float2 qv = load_pair(q, (size_t)nh * 32 + lane);
    const float2 dov = load_pair(dout, (size_t)nh * 32 + lane);
    const size_t base_kv = (size_t)nh * C * 32;
    const size_t base_p = (size_t)nh * C;

    // Pass 1: dv[c] = p[c] * dout, dp[c] = dot(dout, v[c]), and dot_p = sum_c p[c] * dp[c]
    float dot_p = 0.0f;
    for (int c = 0; c < C; ++c) {
        const float p = probs[base_p + c];
        const float2 vv = load_pair(v_tape, base_kv + (size_t)c * 32 + lane);
        store_pair(dv_tape, base_kv + (size_t)c * 32 + lane, p * dov.x, p * dov.y);
        const float dp = warp_sum(dov.x * vv.x + dov.y * vv.y);
        if (lane == 0) {
            s_ds[wid][c] = dp;
            dot_p = fmaf(p, dp, dot_p);
        }
    }
    if (lane == 0) {
        for (int c = 0; c < C; ++c) {
            const float p = probs[base_p + c];
            s_ds[wid][c] = p * (s_ds[wid][c] - dot_p) * SCALE;
        }
    }
    __syncwarp();

    // Pass 2: dk[c] = ds[c] * q, dq = sum_c ds[c] * k[c]
    float dqx = 0.0f, dqy = 0.0f;
    for (int c = 0; c < C; ++c) {
        const float ds = s_ds[wid][c];
        const float2 kv = load_pair(k_tape, base_kv + (size_t)c * 32 + lane);
        dqx = fmaf(ds, kv.x, dqx);
        dqy = fmaf(ds, kv.y, dqy);
        store_pair(dk_tape, base_kv + (size_t)c * 32 + lane, ds * qv.x, ds * qv.y);
    }
    store_pair(dq, (size_t)nh * 32 + lane, dqx, dqy);
}

// ============================================================================
// Op 2: weaver_fsq_quant (Fused 4-level FSQ scale/shift + tanh + round STE)
// ============================================================================

template <typename TI, typename TO>
__global__ void fsq_quant_fwd_kernel(
    const TI* __restrict__ z_lin,     // [N, F]
    const float* __restrict__ scale,  // [F]
    const float* __restrict__ shift,  // [F]
    TO* __restrict__ z_fsq,           // [N, F]
    float* __restrict__ z_snap,       // [N, F]
    int N,
    int F_dim,
    int mode_id
) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)N * F_dim;
    if (idx >= total) return;
    const int f = (int)(idx % F_dim);
    const float z_pre = fmaf(scale[f], load_f(z_lin, idx), shift[f]);
    const float u_bound = 1.5f * tanhf(z_pre * (1.0f / 1.5f));
    float snap = rintf(u_bound + 0.5f) - 0.5f;
    float out_v = u_bound;
    if (mode_id == FSQ_MODE_SNAP) {
        out_v = snap;
    } else if (mode_id == FSQ_MODE_CORRUPT) {
        snap = -snap;
        out_v = snap;
    }
    store_f(z_fsq, idx, out_v);
    z_snap[idx] = snap;
}

template <typename TI, typename TO>
__global__ void fsq_quant_bwd_kernel(
    const TI* __restrict__ z_lin,     // [N, F]
    const float* __restrict__ scale,  // [F]
    const float* __restrict__ shift,  // [F]
    const TO* __restrict__ gz,        // [N, F]
    TI* __restrict__ d_z_lin,         // [N, F]
    float* __restrict__ part_scale,   // [G, F]
    float* __restrict__ part_shift,   // [G, F]
    int N,
    int F_dim
) {
    // 1 thread per (row tile, f); F_dim <= 64 (32 for Weaver-29M), blockDim.x = 256 (8 rows/block)
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int rows_per_blk = blockDim.x / F_dim;
    const int local_r = tid / F_dim;
    const int f = tid % F_dim;

    float acc_sc = 0.0f;
    float acc_sh = 0.0f;
    const float sc = scale[f];
    const float sh = shift[f];

    if (local_r < rows_per_blk) {
        for (int n = bid * rows_per_blk + local_r; n < N; n += gridDim.x * rows_per_blk) {
            const size_t idx = (size_t)n * F_dim + f;
            const float zl = load_f(z_lin, idx);
            const float g = load_f(gz, idx);
            const float t = tanhf(fmaf(sc, zl, sh) * (1.0f / 1.5f));
            // d(1.5 * tanh(z_pre / 1.5)) / d(z_pre) = 1 - t^2 (STE passes g straight to u_bound)
            const float g_pre = g * (1.0f - t * t);
            store_f(d_z_lin, idx, g_pre * sc);
            acc_sc = fmaf(g_pre, zl, acc_sc);
            acc_sh += g_pre;
        }
    }

    extern __shared__ float smem[];
    float* s_sc = smem;
    float* s_sh = smem + rows_per_blk * F_dim;
    if (local_r < rows_per_blk) {
        s_sc[local_r * F_dim + f] = acc_sc;
        s_sh[local_r * F_dim + f] = acc_sh;
    }
    __syncthreads();
    if (tid < F_dim) {
        float tot_sc = 0.0f, tot_sh = 0.0f;
        for (int r = 0; r < rows_per_blk; ++r) {
            tot_sc += s_sc[r * F_dim + tid];
            tot_sh += s_sh[r * F_dim + tid];
        }
        part_scale[(size_t)bid * F_dim + tid] = tot_sc;
        part_shift[(size_t)bid * F_dim + tid] = tot_sh;
    }
}

// ============================================================================
// Op 3: weaver_lane_pool (K=4 weighted readout)
// ============================================================================

template <typename T>
__global__ void lane_pool_fwd_kernel(
    const T* __restrict__ lanes,
    const float* __restrict__ w_ro,
    const float* __restrict__ b_ro,
    T* __restrict__ pooled,
    float* __restrict__ rstd_out,
    float* __restrict__ w_out_saved,
    int D,
    float eps
) {
    const int n = blockIdx.x;
    const int tid = threadIdx.x;
    const int P = D >> 1;
    const size_t base4 = (size_t)n * 4 * P;
    const size_t base1 = (size_t)n * P;

    __shared__ float s_warp[8];
    __shared__ float s_wout[4];

    float sq[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float dot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int p = tid; p < P; p += blockDim.x) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 lv = load_pair(lanes, base4 + (size_t)k * P + p);
            const float2 wv = load_pair(w_ro, (size_t)k * P + p);
            sq[k] += lv.x * lv.x + lv.y * lv.y;
            dot[k] += lv.x * wv.x + lv.y * wv.y;
        }
    }

    float sc[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float rstd = rsqrtf(block_sum<8>(sq[k], s_warp) / (float)D + eps);
        const float d_sum = block_sum<8>(dot[k], s_warp);
        if (tid == 0 && rstd_out != nullptr) rstd_out[(size_t)n * 4 + k] = rstd;
        sc[k] = d_sum * rstd + b_ro[k];
    }
    if (tid == 0) {
        const float mx = fmaxf(fmaxf(sc[0], sc[1]), fmaxf(sc[2], sc[3]));
        float e0 = expf(sc[0] - mx), e1 = expf(sc[1] - mx), e2 = expf(sc[2] - mx), e3 = expf(sc[3] - mx);
        const float inv = 1.0f / (e0 + e1 + e2 + e3);
        s_wout[0] = e0 * inv; s_wout[1] = e1 * inv; s_wout[2] = e2 * inv; s_wout[3] = e3 * inv;
        if (w_out_saved != nullptr) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) w_out_saved[(size_t)n * 4 + k] = s_wout[k];
        }
    }
    __syncthreads();

    const float w0 = s_wout[0], w1 = s_wout[1], w2 = s_wout[2], w3 = s_wout[3];
    for (int p = tid; p < P; p += blockDim.x) {
        const float2 l0 = load_pair(lanes, base4 + (size_t)0 * P + p);
        const float2 l1 = load_pair(lanes, base4 + (size_t)1 * P + p);
        const float2 l2 = load_pair(lanes, base4 + (size_t)2 * P + p);
        const float2 l3 = load_pair(lanes, base4 + (size_t)3 * P + p);
        store_pair(pooled, base1 + p, w0 * l0.x + w1 * l1.x + w2 * l2.x + w3 * l3.x, w0 * l0.y + w1 * l1.y + w2 * l2.y + w3 * l3.y);
    }
}

template <typename T>
__global__ void lane_pool_bwd_kernel(
    const T* __restrict__ lanes,
    const float* __restrict__ w_ro,
    const float* __restrict__ rstd_b,
    const float* __restrict__ w_out_b,
    const T* __restrict__ d_pooled,
    T* __restrict__ d_lanes,
    float* __restrict__ part_w,
    float* __restrict__ part_b,
    int N,
    int D
) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int P = D >> 1;

    __shared__ float s_warp[8];
    __shared__ float s_gsc[4];

    for (int i = tid; i < 4 * D; i += blockDim.x) part_w[(size_t)bid * (4 * D) + i] = 0.0f;
    float acc_b[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    __syncthreads();

    for (int n = bid; n < N; n += gridDim.x) {
        const size_t base4 = (size_t)n * 4 * P;
        const size_t base1 = (size_t)n * P;

        float gw[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float dot_lw[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int p = tid; p < P; p += blockDim.x) {
            const float2 gp = load_pair(d_pooled, base1 + p);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 lv = load_pair(lanes, base4 + (size_t)k * P + p);
                const float2 wv = load_pair(w_ro, (size_t)k * P + p);
                gw[k] += gp.x * lv.x + gp.y * lv.y;
                dot_lw[k] += lv.x * wv.x + lv.y * wv.y;
            }
        }
        float gw_tot[4], lw_tot[4], wo[4], rl[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            gw_tot[k] = block_sum<8>(gw[k], s_warp);
            lw_tot[k] = block_sum<8>(dot_lw[k], s_warp);
            wo[k] = w_out_b[(size_t)n * 4 + k];
            rl[k] = rstd_b[(size_t)n * 4 + k];
        }
        if (tid == 0) {
            const float dp = wo[0] * gw_tot[0] + wo[1] * gw_tot[1] + wo[2] * gw_tot[2] + wo[3] * gw_tot[3];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                s_gsc[k] = wo[k] * (gw_tot[k] - dp);
                acc_b[k] += s_gsc[k];
            }
        }
        __syncthreads();

        for (int p = tid; p < P; p += blockDim.x) {
            const float2 gp = load_pair(d_pooled, base1 + p);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 lv = load_pair(lanes, base4 + (size_t)k * P + p);
                const float2 wv = load_pair(w_ro, (size_t)k * P + p);
                const float gsc = s_gsc[k];
                const float r = rl[k];
                part_w[(size_t)bid * (4 * D) + k * D + 2 * p] += gsc * lv.x * r;
                part_w[(size_t)bid * (4 * D) + k * D + 2 * p + 1] += gsc * lv.y * r;
                const float coeff = lw_tot[k] * (r * r) / (float)D;
                store_pair(d_lanes, base4 + (size_t)k * P + p, wo[k] * gp.x + gsc * r * (wv.x - coeff * lv.x), wo[k] * gp.y + gsc * r * (wv.y - coeff * lv.y));
            }
        }
    }
    if (tid == 0) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) part_b[(size_t)bid * 4 + k] = acc_b[k];
    }
}

// ============================================================================
// Op 4: weaver_lane_scatter_add
// ============================================================================

template <typename T>
__global__ void lane_scatter_add_fwd_kernel(
    const T* __restrict__ lanes,
    const T* __restrict__ ctx_sym,
    const T* __restrict__ u_sym,
    const float* __restrict__ w_wr,
    const float* __restrict__ b_wr,
    T* __restrict__ out,
    float* __restrict__ rstd_out,
    float* __restrict__ w_lane_out,
    int D,
    float eps
) {
    const int n = blockIdx.x;
    const int tid = threadIdx.x;
    const int P = D >> 1;
    const size_t base4 = (size_t)n * 4 * P;
    const size_t base1 = (size_t)n * P;

    __shared__ float s_warp[8];
    float sq = 0.0f;
    float dot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int p = tid; p < P; p += blockDim.x) {
        const float2 hv = load_pair(ctx_sym, base1 + p);
        sq += hv.x * hv.x + hv.y * hv.y;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 wv = load_pair(w_wr, (size_t)k * P + p);
            dot[k] += hv.x * wv.x + hv.y * wv.y;
        }
    }
    const float rstd = rsqrtf(block_sum<8>(sq, s_warp) / (float)D + eps);
    if (tid == 0 && rstd_out != nullptr) rstd_out[n] = rstd;

    float wl[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        wl[k] = tanhf(block_sum<8>(dot[k], s_warp) * rstd + b_wr[k]);
        if (tid == 0 && w_lane_out != nullptr) w_lane_out[(size_t)n * 4 + k] = wl[k];
    }
    for (int p = tid; p < P; p += blockDim.x) {
        const float2 uv = load_pair(u_sym, base1 + p);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 lv = load_pair(lanes, base4 + (size_t)k * P + p);
            store_pair(out, base4 + (size_t)k * P + p, fmaf(wl[k], uv.x, lv.x), fmaf(wl[k], uv.y, lv.y));
        }
    }
}

template <typename T>
__global__ void lane_scatter_add_bwd_kernel(
    const T* __restrict__ ctx_sym,
    const T* __restrict__ u_sym,
    const float* __restrict__ w_wr,
    const float* __restrict__ rstd_b,
    const float* __restrict__ w_lane_b,
    const T* __restrict__ dout,
    T* __restrict__ d_ctx,
    T* __restrict__ d_u,
    float* __restrict__ part_w,
    float* __restrict__ part_b,
    int N,
    int D
) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int P = D >> 1;

    __shared__ float s_warp[8];
    for (int i = tid; i < 4 * D; i += blockDim.x) part_w[(size_t)bid * (4 * D) + i] = 0.0f;
    float acc_b[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    __syncthreads();

    for (int n = bid; n < N; n += gridDim.x) {
        const size_t base4 = (size_t)n * 4 * P;
        const size_t base1 = (size_t)n * P;
        const float r = rstd_b[n];
        float wl[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) wl[k] = w_lane_b[(size_t)n * 4 + k];

        float gwl[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int p = tid; p < P; p += blockDim.x) {
            const float2 uv = load_pair(u_sym, base1 + p);
            float dux = 0.0f, duy = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 gv = load_pair(dout, base4 + (size_t)k * P + p);
                dux = fmaf(wl[k], gv.x, dux);
                duy = fmaf(wl[k], gv.y, duy);
                gwl[k] += gv.x * uv.x + gv.y * uv.y;
            }
            store_pair(d_u, base1 + p, dux, duy);
        }
        float gs[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            gs[k] = block_sum<8>(gwl[k], s_warp) * (1.0f - wl[k] * wl[k]);
            if (tid == 0) acc_b[k] += gs[k];
        }
        float dot_h = 0.0f;
        for (int p = tid; p < P; p += blockDim.x) {
            const float2 hv = load_pair(ctx_sym, base1 + p);
            float ghx = 0.0f, ghy = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 wv = load_pair(w_wr, (size_t)k * P + p);
                ghx = fmaf(gs[k], wv.x, ghx);
                ghy = fmaf(gs[k], wv.y, ghy);
                part_w[(size_t)bid * (4 * D) + k * D + 2 * p] += gs[k] * hv.x * r;
                part_w[(size_t)bid * (4 * D) + k * D + 2 * p + 1] += gs[k] * hv.y * r;
            }
            dot_h += ghx * hv.x + ghy * hv.y;
        }
        const float coeff = block_sum<8>(dot_h, s_warp) * (r * r) / (float)D;
        for (int p = tid; p < P; p += blockDim.x) {
            const float2 hv = load_pair(ctx_sym, base1 + p);
            float ghx = 0.0f, ghy = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 wv = load_pair(w_wr, (size_t)k * P + p);
                ghx = fmaf(gs[k], wv.x, ghx);
                ghy = fmaf(gs[k], wv.y, ghy);
            }
            store_pair(d_ctx, base1 + p, r * (ghx - coeff * hv.x), r * (ghy - coeff * hv.y));
        }
    }
    if (tid == 0) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) part_b[(size_t)bid * 4 + k] = acc_b[k];
    }
}

// ============================================================================
// Op 5: weaver_rms_free
// ============================================================================

template <typename TI, typename TO>
__global__ void rms_free_fwd_kernel(
    const TI* __restrict__ x, TO* __restrict__ y, float* __restrict__ rstd_out, int D, float eps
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
    const float r = rsqrtf(block_sum<8>(sq, s_warp) / (float)D + eps);
    if (tid == 0 && rstd_out != nullptr) rstd_out[row] = r;
    for (int p = tid; p < P; p += blockDim.x) {
        const float2 v = load_pair(x, base_p + p);
        store_pair(y, base_p + p, v.x * r, v.y * r);
    }
}

template <typename TI, typename TO>
__global__ void rms_free_bwd_kernel(
    const TI* __restrict__ x, const TO* __restrict__ dy, const float* __restrict__ rstd, TI* __restrict__ dx, int D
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

// ============================================================================
// Op 6: weaver_swiglu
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

std::vector<torch::Tensor> tape_attn_fwd(
    torch::Tensor q, torch::Tensor k_tape, torch::Tensor v_tape, bool need_saved
) {
    auto q_c = q.contiguous();
    auto k_c = k_tape.contiguous();
    auto v_c = v_tape.contiguous();
    const int NH = (int)q_c.size(0);
    const int C = (int)k_c.size(1);
    TORCH_CHECK(q_c.size(1) == 64 && C <= MAX_TAPE_C, "Expected Dh=64 and C<=64");
    auto out = torch::empty_like(q_c);
    auto probs = need_saved
        ? torch::empty({NH, C}, q_c.options().dtype(torch::kFloat32))
        : torch::empty({0}, q_c.options().dtype(torch::kFloat32));
    if (NH == 0 || C == 0) return {out, probs};
    constexpr int WPB = 4;
    const int blocks = (NH + WPB - 1) / WPB;
    auto stream = at::cuda::getCurrentCUDAStream();
    float* p_ptr = need_saved ? probs.data_ptr<float>() : nullptr;
    if (q_c.scalar_type() == torch::kBFloat16) {
        tape_attn_fwd_kernel<__nv_bfloat16><<<blocks, WPB * 32, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(k_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(v_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            p_ptr, NH, C
        );
    } else {
        tape_attn_fwd_kernel<float><<<blocks, WPB * 32, 0, stream>>>(
            q_c.data_ptr<float>(), k_c.data_ptr<float>(), v_c.data_ptr<float>(),
            out.data_ptr<float>(), p_ptr, NH, C
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out, probs};
}

std::vector<torch::Tensor> tape_attn_bwd(
    torch::Tensor q, torch::Tensor k_tape, torch::Tensor v_tape, torch::Tensor probs, torch::Tensor dout
) {
    auto q_c = q.contiguous();
    auto k_c = k_tape.contiguous();
    auto v_c = v_tape.contiguous();
    auto p_c = probs.contiguous();
    auto do_c = dout.contiguous();
    const int NH = (int)q_c.size(0);
    const int C = (int)k_c.size(1);
    auto dq = torch::empty_like(q_c);
    auto dk = torch::empty_like(k_c);
    auto dv = torch::empty_like(v_c);
    if (NH == 0 || C == 0) return {dq, dk, dv};
    constexpr int WPB = 4;
    const int blocks = (NH + WPB - 1) / WPB;
    auto stream = at::cuda::getCurrentCUDAStream();
    if (q_c.scalar_type() == torch::kBFloat16) {
        tape_attn_bwd_kernel<__nv_bfloat16><<<blocks, WPB * 32, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(k_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(v_c.data_ptr<at::BFloat16>()),
            p_c.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(do_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(dq.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(dk.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(dv.data_ptr<at::BFloat16>()),
            NH, C
        );
    } else {
        tape_attn_bwd_kernel<float><<<blocks, WPB * 32, 0, stream>>>(
            q_c.data_ptr<float>(), k_c.data_ptr<float>(), v_c.data_ptr<float>(),
            p_c.data_ptr<float>(), do_c.data_ptr<float>(),
            dq.data_ptr<float>(), dk.data_ptr<float>(), dv.data_ptr<float>(), NH, C
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dq, dk, dv};
}

std::vector<torch::Tensor> fsq_quant_fwd(
    torch::Tensor z_lin, torch::Tensor scale, torch::Tensor shift, int64_t mode_id, bool out_bf16
) {
    auto z_c = z_lin.contiguous();
    auto sc_c = scale.to(torch::kFloat32).contiguous();
    auto sh_c = shift.to(torch::kFloat32).contiguous();
    const int N = (int)z_c.size(0);
    const int F_dim = (int)z_c.size(1);
    auto z_fsq = torch::empty({N, F_dim}, z_c.options().dtype(out_bf16 ? torch::kBFloat16 : torch::kFloat32));
    auto z_snap = torch::empty({N, F_dim}, z_c.options().dtype(torch::kFloat32));
    const size_t total = (size_t)N * F_dim;
    if (total == 0) return {z_fsq, z_snap};
    auto stream = at::cuda::getCurrentCUDAStream();
    const int blocks = (int)((total + 255) / 256);
    auto dispatch = [&](auto* zp) {
        using TI = std::remove_const_t<std::remove_pointer_t<decltype(zp)>>;
        if (out_bf16) {
            fsq_quant_fwd_kernel<TI, __nv_bfloat16><<<blocks, 256, 0, stream>>>(
                zp, sc_c.data_ptr<float>(), sh_c.data_ptr<float>(),
                reinterpret_cast<__nv_bfloat16*>(z_fsq.data_ptr<at::BFloat16>()),
                z_snap.data_ptr<float>(), N, F_dim, (int)mode_id
            );
        } else {
            fsq_quant_fwd_kernel<TI, float><<<blocks, 256, 0, stream>>>(
                zp, sc_c.data_ptr<float>(), sh_c.data_ptr<float>(),
                z_fsq.data_ptr<float>(), z_snap.data_ptr<float>(), N, F_dim, (int)mode_id
            );
        }
    };
    if (z_c.scalar_type() == torch::kBFloat16) {
        dispatch(reinterpret_cast<const __nv_bfloat16*>(z_c.data_ptr<at::BFloat16>()));
    } else {
        dispatch(z_c.data_ptr<float>());
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {z_fsq, z_snap};
}

std::vector<torch::Tensor> fsq_quant_bwd(
    torch::Tensor z_lin, torch::Tensor scale, torch::Tensor shift, torch::Tensor gz
) {
    auto z_c = z_lin.contiguous();
    auto sc_c = scale.to(torch::kFloat32).contiguous();
    auto sh_c = shift.to(torch::kFloat32).contiguous();
    auto gz_c = gz.contiguous();
    const int N = (int)z_c.size(0);
    const int F_dim = (int)z_c.size(1);
    auto f32_opts = z_c.options().dtype(torch::kFloat32);
    auto d_zl = torch::empty_like(z_c);
    auto d_sc = torch::zeros({F_dim}, f32_opts);
    auto d_sh = torch::zeros({F_dim}, f32_opts);
    if (N == 0 || F_dim == 0) return {d_zl, d_sc, d_sh};

    const int rows_per_blk = 256 / F_dim;
    const int G = std::min((N + rows_per_blk - 1) / rows_per_blk, 140);
    auto part_sc = torch::empty({G, F_dim}, f32_opts);
    auto part_sh = torch::empty({G, F_dim}, f32_opts);
    const size_t smem = (size_t)2 * rows_per_blk * F_dim * sizeof(float);
    auto stream = at::cuda::getCurrentCUDAStream();

    auto dispatch = [&](auto* zp, auto* dzp) {
        using TI = std::remove_const_t<std::remove_pointer_t<decltype(zp)>>;
        if (gz_c.scalar_type() == torch::kBFloat16) {
            fsq_quant_bwd_kernel<TI, __nv_bfloat16><<<G, 256, smem, stream>>>(
                zp, sc_c.data_ptr<float>(), sh_c.data_ptr<float>(),
                reinterpret_cast<const __nv_bfloat16*>(gz_c.data_ptr<at::BFloat16>()),
                dzp, part_sc.data_ptr<float>(), part_sh.data_ptr<float>(), N, F_dim
            );
        } else {
            fsq_quant_bwd_kernel<TI, float><<<G, 256, smem, stream>>>(
                zp, sc_c.data_ptr<float>(), sh_c.data_ptr<float>(),
                gz_c.data_ptr<float>(), dzp, part_sc.data_ptr<float>(), part_sh.data_ptr<float>(), N, F_dim
            );
        }
    };
    if (z_c.scalar_type() == torch::kBFloat16) {
        dispatch(
            reinterpret_cast<const __nv_bfloat16*>(z_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(d_zl.data_ptr<at::BFloat16>())
        );
    } else {
        dispatch(z_c.data_ptr<float>(), d_zl.data_ptr<float>());
    }
    reduce_rows_kernel<<<(F_dim + 63) / 64, 64, 0, stream>>>(part_sc.data_ptr<float>(), d_sc.data_ptr<float>(), G, F_dim);
    reduce_rows_kernel<<<(F_dim + 63) / 64, 64, 0, stream>>>(part_sh.data_ptr<float>(), d_sh.data_ptr<float>(), G, F_dim);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {d_zl, d_sc, d_sh};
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

std::vector<torch::Tensor> lane_scatter_add_fwd(
    torch::Tensor lanes, torch::Tensor ctx_sym, torch::Tensor u_sym,
    torch::Tensor w_wr, torch::Tensor b_wr, double eps, bool need_saved
) {
    auto l_c = lanes.contiguous();
    auto h_c = ctx_sym.contiguous();
    auto u_c = u_sym.contiguous();
    auto w_c = w_wr.to(torch::kFloat32).contiguous();
    auto b_c = b_wr.to(torch::kFloat32).contiguous();
    const int N = (int)l_c.size(0);
    const int D = (int)l_c.size(2);
    auto f32_opts = l_c.options().dtype(torch::kFloat32);
    auto out = torch::empty_like(l_c);
    auto rstd = need_saved ? torch::empty({N}, f32_opts) : torch::empty({0}, f32_opts);
    auto wlane = need_saved ? torch::empty({N, 4}, f32_opts) : torch::empty({0}, f32_opts);
    if (N == 0) return {out, rstd, wlane};
    auto stream = at::cuda::getCurrentCUDAStream();
    float* r_ptr = need_saved ? rstd.data_ptr<float>() : nullptr;
    float* wl_ptr = need_saved ? wlane.data_ptr<float>() : nullptr;
    if (l_c.scalar_type() == torch::kBFloat16) {
        lane_scatter_add_fwd_kernel<__nv_bfloat16><<<N, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(l_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(h_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(u_c.data_ptr<at::BFloat16>()),
            w_c.data_ptr<float>(), b_c.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            r_ptr, wl_ptr, D, (float)eps
        );
    } else {
        lane_scatter_add_fwd_kernel<float><<<N, 256, 0, stream>>>(
            l_c.data_ptr<float>(), h_c.data_ptr<float>(), u_c.data_ptr<float>(),
            w_c.data_ptr<float>(), b_c.data_ptr<float>(),
            out.data_ptr<float>(), r_ptr, wl_ptr, D, (float)eps
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out, rstd, wlane};
}

std::vector<torch::Tensor> lane_scatter_add_bwd(
    torch::Tensor ctx_sym, torch::Tensor u_sym, torch::Tensor w_wr,
    torch::Tensor rstd, torch::Tensor w_lane, torch::Tensor dout
) {
    auto h_c = ctx_sym.contiguous();
    auto u_c = u_sym.contiguous();
    auto w_c = w_wr.to(torch::kFloat32).contiguous();
    auto r_c = rstd.contiguous();
    auto wl_c = w_lane.contiguous();
    auto do_c = dout.contiguous();
    const int N = (int)h_c.size(0);
    const int D = (int)h_c.size(1);
    auto f32_opts = h_c.options().dtype(torch::kFloat32);
    auto d_h = torch::empty_like(h_c);
    auto d_u = torch::empty_like(u_c);
    auto d_w = torch::zeros({4, D}, f32_opts);
    auto d_b = torch::zeros({4}, f32_opts);
    if (N == 0) return {d_h, d_u, d_w, d_b};
    const int G = std::min(N, 140);
    auto part_w = torch::empty({G, 4 * D}, f32_opts);
    auto part_b = torch::empty({G, 4}, f32_opts);
    auto stream = at::cuda::getCurrentCUDAStream();
    if (h_c.scalar_type() == torch::kBFloat16) {
        lane_scatter_add_bwd_kernel<__nv_bfloat16><<<G, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(h_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(u_c.data_ptr<at::BFloat16>()),
            w_c.data_ptr<float>(), r_c.data_ptr<float>(), wl_c.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(do_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(d_h.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(d_u.data_ptr<at::BFloat16>()),
            part_w.data_ptr<float>(), part_b.data_ptr<float>(), N, D
        );
    } else {
        lane_scatter_add_bwd_kernel<float><<<G, 256, 0, stream>>>(
            h_c.data_ptr<float>(), u_c.data_ptr<float>(),
            w_c.data_ptr<float>(), r_c.data_ptr<float>(), wl_c.data_ptr<float>(),
            do_c.data_ptr<float>(), d_h.data_ptr<float>(), d_u.data_ptr<float>(),
            part_w.data_ptr<float>(), part_b.data_ptr<float>(), N, D
        );
    }
    reduce_rows_kernel<<<(4 * D + 255) / 256, 256, 0, stream>>>(part_w.data_ptr<float>(), d_w.data_ptr<float>(), G, 4 * D);
    reduce_rows_kernel<<<1, 32, 0, stream>>>(part_b.data_ptr<float>(), d_b.data_ptr<float>(), G, 4);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {d_h, d_u, d_w, d_b};
}

std::vector<torch::Tensor> rms_free_fwd(torch::Tensor x, double eps, bool out_bf16, bool need_saved) {
    auto x_c = x.contiguous();
    const int N = (int)x_c.size(0);
    const int D = (int)x_c.size(1);
    auto y = torch::empty({N, D}, x_c.options().dtype(out_bf16 ? torch::kBFloat16 : torch::kFloat32));
    auto rstd = need_saved ? torch::empty({N}, x_c.options().dtype(torch::kFloat32)) : torch::empty({0}, x_c.options().dtype(torch::kFloat32));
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
            rms_free_fwd_kernel<TI, float><<<N, 256, 0, stream>>>(xp, y.data_ptr<float>(), r_ptr, D, (float)eps);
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
                xp, reinterpret_cast<const __nv_bfloat16*>(dy_c.data_ptr<at::BFloat16>()), r_c.data_ptr<float>(), dxp, D
            );
        } else {
            rms_free_bwd_kernel<TI, float><<<N, 256, 0, stream>>>(xp, dy_c.data_ptr<float>(), r_c.data_ptr<float>(), dxp, D);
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
            reinterpret_cast<__nv_bfloat162*>(out.data_ptr<at::BFloat16>()),
            n2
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
            reinterpret_cast<__nv_bfloat162*>(du.data_ptr<at::BFloat16>()),
            n2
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
    m.def("tape_attn_fwd", &tape_attn_fwd);
    m.def("tape_attn_bwd", &tape_attn_bwd);
    m.def("fsq_quant_fwd", &fsq_quant_fwd);
    m.def("fsq_quant_bwd", &fsq_quant_bwd);
    m.def("lane_pool_fwd", &lane_pool_fwd);
    m.def("lane_pool_bwd", &lane_pool_bwd);
    m.def("lane_scatter_add_fwd", &lane_scatter_add_fwd);
    m.def("lane_scatter_add_bwd", &lane_scatter_add_bwd);
    m.def("rms_free_fwd", &rms_free_fwd);
    m.def("rms_free_bwd", &rms_free_bwd);
    m.def("swiglu_fwd", &swiglu_fwd);
    m.def("swiglu_bwd", &swiglu_bwd);
}
