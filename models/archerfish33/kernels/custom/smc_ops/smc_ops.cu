// Blackwell (sm_120) Custom CUDA Kernels for Archerfish-33M Latent SMC Particle Tournament:
//
//   1. `archerfish_qnorm_partial_rope_pack`:
//        Fuses PerHeadRMSNorm + 50% Partial RoPE + `[B, T, P, H, D] -> [B*P, H, T, D]` pack
//        in 1 warp per `(b, t, p, h)` head (eliminates 3x 5D permutes, zero cross-lane RoPE shuffles,
//        zero global atomics).
//   2. `archerfish_rms_free`:
//        Vectorized `load4` 4-warp CTA parameter-free RMSNorm (1 load/thread at D=512).
//   3. `archerfish_convex_anchor_blend`:
//        Fuses `(1 - sigmoid(g)) * h + sigmoid(g) * anchor[:, :, None, :]` with direct anchor
//        broadcast across all P particles and zero-atomic in-CTA `d_anchor` accumulation.
//   4. `archerfish_smc_tournament_fork`:
//        Fuses the entire sequential soft-masking STE top-(P/2) without-replacement selection +
//        `(parents + splits, parents - splits)` fork split in 1 per-token CTA (zero global atomics).
//   5. `archerfish_particle_repel_attn`:
//        Fuses cross-particle repulsion `h - softmax(mask_diag(Q_r @ K_r^T * scale)) @ V_r`
//        in 1 per-token CTA (P=8 register-tiled, zero-copy `d_h = d_out`, zero global atomics).
//
// All kernels support FP32 and BF16 with FP32 internal accumulation, zero global atomics,
// at::cuda::getCurrentCUDAStream(), C10_CUDA_KERNEL_LAUNCH_CHECK(), and full edge-shape guards.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cmath>
#include <cstdint>

namespace {

constexpr int BLOCK_THREADS = 256;
constexpr int CTA_THREADS = 128;
constexpr int CTA_WARPS = CTA_THREADS / 32;  // 4
constexpr int MAX_P = 16;
constexpr int MAX_REDUCE_BLOCKS = 256;

__device__ __forceinline__ float load_val(const float* ptr, size_t idx) {
    return ptr[idx];
}
__device__ __forceinline__ float load_val(const __nv_bfloat16* ptr, size_t idx) {
    return __bfloat162float(ptr[idx]);
}
__device__ __forceinline__ void store_val(float* ptr, size_t idx, float v) {
    ptr[idx] = v;
}
__device__ __forceinline__ void store_val(__nv_bfloat16* ptr, size_t idx, float v) {
    ptr[idx] = __float2bfloat16(v);
}

__device__ __forceinline__ float4 load4(const float* ptr, size_t idx4) {
    return reinterpret_cast<const float4*>(ptr)[idx4];
}
__device__ __forceinline__ float4 load4(const __nv_bfloat16* ptr, size_t idx4) {
    uint2 raw = reinterpret_cast<const uint2*>(ptr)[idx4];
    __nv_bfloat162 lo, hi;
    memcpy(&lo, &raw.x, sizeof(lo));
    memcpy(&hi, &raw.y, sizeof(hi));
    float2 f0 = __bfloat1622float2(lo);
    float2 f1 = __bfloat1622float2(hi);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}
__device__ __forceinline__ void store4(float* ptr, size_t idx4, float4 v) {
    reinterpret_cast<float4*>(ptr)[idx4] = v;
}
__device__ __forceinline__ void store4(__nv_bfloat16* ptr, size_t idx4, float4 v) {
    __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y);
    __nv_bfloat162 hi = __floats2bfloat162_rn(v.z, v.w);
    uint2 raw;
    memcpy(&raw.x, &lo, sizeof(lo));
    memcpy(&raw.y, &hi, sizeof(hi));
    reinterpret_cast<uint2*>(ptr)[idx4] = raw;
}

__device__ __forceinline__ void load8_bf16(const __nv_bfloat16* ptr, size_t idx8, float (&out)[8]) {
    uint4 raw = reinterpret_cast<const uint4*>(ptr)[idx8];
    __nv_bfloat162 p0, p1, p2, p3;
    memcpy(&p0, &raw.x, sizeof(p0));
    memcpy(&p1, &raw.y, sizeof(p1));
    memcpy(&p2, &raw.z, sizeof(p2));
    memcpy(&p3, &raw.w, sizeof(p3));
    float2 f0 = __bfloat1622float2(p0);
    float2 f1 = __bfloat1622float2(p1);
    float2 f2 = __bfloat1622float2(p2);
    float2 f3 = __bfloat1622float2(p3);
    out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
    out[4] = f2.x; out[5] = f2.y; out[6] = f3.x; out[7] = f3.y;
}

__device__ __forceinline__ void store8_bf16(__nv_bfloat16* ptr, size_t idx8, const float (&v)[8]) {
    __nv_bfloat162 p0 = __floats2bfloat162_rn(v[0], v[1]);
    __nv_bfloat162 p1 = __floats2bfloat162_rn(v[2], v[3]);
    __nv_bfloat162 p2 = __floats2bfloat162_rn(v[4], v[5]);
    __nv_bfloat162 p3 = __floats2bfloat162_rn(v[6], v[7]);
    uint4 raw;
    memcpy(&raw.x, &p0, sizeof(p0));
    memcpy(&raw.y, &p1, sizeof(p1));
    memcpy(&raw.z, &p2, sizeof(p2));
    memcpy(&raw.w, &p3, sizeof(p3));
    reinterpret_cast<uint4*>(ptr)[idx8] = raw;
}

__device__ __forceinline__ float dot4(float4 a, float4 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

__device__ __forceinline__ float sigmoidf_exact(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffff, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_allreduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, off);
    }
    return v;
}

__global__ void reduce_2d_cols_kernel(
    const float* __restrict__ partial,
    float* __restrict__ out,
    int num_blocks,
    int cols
) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= cols) return;
    float acc = 0.0f;
    for (int b = 0; b < num_blocks; ++b) acc += partial[(size_t)b * cols + col];
    out[col] = acc;
}

// ============================================================================
// Op 1: archerfish_qnorm_partial_rope_pack ([B,T,P,H,D] -> [B*P,H,T,D])
// ============================================================================

template <typename T>
__global__ void qnorm_partial_rope_pack_fwd_kernel(
    const T* __restrict__ q_in,       // [B, T, P, H, D]
    const float* __restrict__ weight, // [D]
    const float* __restrict__ cos_t,  // [T, half_rot]
    const float* __restrict__ sin_t,  // [T, half_rot]
    T* __restrict__ q_out,            // [B*P, H, T, D]
    float* __restrict__ rstd_out,     // [B*T*P*H]
    int B, int T_len, int P, int H, int D, int rotary_dim,
    float eps,
    bool need_saved
) {
    const int total_rows = B * T_len * P * H;
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= total_rows) return;

    const int lane = threadIdx.x & 31;
    const int h = row % H;
    int tmp = row / H;
    const int p_idx = tmp % P;
    tmp /= P;
    const int t = tmp % T_len;
    const int b = tmp / T_len;

    const size_t in_base = (size_t)row * D;
    const size_t out_row = ((((size_t)b * P + p_idx) * H + h) * T_len + t);
    const size_t out_base = out_row * D;

    const int half_d = D >> 1;
    const int half_rot = rotary_dim >> 1;

    float x1_r[4], x2_r[4];
    float sq = 0.0f;
    int it = 0;
    for (int pair = lane; pair < half_d; pair += 32, ++it) {
        const float x1 = load_val(q_in, in_base + 2 * pair);
        const float x2 = load_val(q_in, in_base + 2 * pair + 1);
        sq += x1 * x1 + x2 * x2;
        if (it < 4) {
            x1_r[it] = x1;
            x2_r[it] = x2;
        }
    }
    sq = warp_allreduce_sum(sq);
    const float rstd = rsqrtf(sq / (float)D + eps);
    if (need_saved && lane == 0) rstd_out[row] = rstd;

    it = 0;
    for (int pair = lane; pair < half_d; pair += 32, ++it) {
        const float x1 = (it < 4) ? x1_r[it] : load_val(q_in, in_base + 2 * pair);
        const float x2 = (it < 4) ? x2_r[it] : load_val(q_in, in_base + 2 * pair + 1);
        const float y1 = x1 * rstd * weight[2 * pair];
        const float y2 = x2 * rstd * weight[2 * pair + 1];
        float o1 = y1, o2 = y2;
        if (pair < half_rot) {
            const float c = cos_t[(size_t)t * half_rot + pair];
            const float s = sin_t[(size_t)t * half_rot + pair];
            o1 = y1 * c - y2 * s;
            o2 = y1 * s + y2 * c;
        }
        store_val(q_out, out_base + 2 * pair, o1);
        store_val(q_out, out_base + 2 * pair + 1, o2);
    }
}

template <typename T>
__global__ void qnorm_partial_rope_pack_bwd_kernel(
    const T* __restrict__ q_in,
    const float* __restrict__ weight,
    const float* __restrict__ cos_t,
    const float* __restrict__ sin_t,
    const float* __restrict__ rstd_in,
    const T* __restrict__ d_q_out,
    T* __restrict__ d_q_in,
    float* __restrict__ partial_dw,
    int B, int T_len, int P, int H, int D, int rotary_dim
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int half_d = D >> 1;
    const int half_rot = rotary_dim >> 1;
    const int total_rows = B * T_len * P * H;

    float dw1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float dw2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float w1_r[4], w2_r[4];
    int it_w = 0;
    for (int pair = lane; pair < half_d; pair += 32, ++it_w) {
        if (it_w < 4) {
            w1_r[it_w] = weight[2 * pair];
            w2_r[it_w] = weight[2 * pair + 1];
        }
    }

    const int stride = gridDim.x * 4;
    for (int row = blockIdx.x * 4 + warp_id; row < total_rows; row += stride) {
        const int h = row % H;
        int tmp = row / H;
        const int p_idx = tmp % P;
        tmp /= P;
        const int t = tmp % T_len;
        const int b = tmp / T_len;

        const size_t in_base = (size_t)row * D;
        const size_t out_row = ((((size_t)b * P + p_idx) * H + h) * T_len + t);
        const size_t out_base = out_row * D;
        const float rstd = rstd_in[row];

        float x1_r[4], x2_r[4], gw1_r[4], gw2_r[4];
        float dot = 0.0f;
        int it = 0;
        for (int pair = lane; pair < half_d; pair += 32, ++it) {
            const float go1 = load_val(d_q_out, out_base + 2 * pair);
            const float go2 = load_val(d_q_out, out_base + 2 * pair + 1);
            float gy1 = go1, gy2 = go2;
            if (pair < half_rot) {
                const float c = cos_t[(size_t)t * half_rot + pair];
                const float s = sin_t[(size_t)t * half_rot + pair];
                gy1 = go1 * c + go2 * s;
                gy2 = -go1 * s + go2 * c;
            }
            const float x1 = load_val(q_in, in_base + 2 * pair);
            const float x2 = load_val(q_in, in_base + 2 * pair + 1);
            dw1[it] += gy1 * x1 * rstd;
            dw2[it] += gy2 * x2 * rstd;
            const float gw1 = gy1 * w1_r[it];
            const float gw2 = gy2 * w2_r[it];
            dot += gw1 * x1 + gw2 * x2;
            x1_r[it] = x1; x2_r[it] = x2;
            gw1_r[it] = gw1; gw2_r[it] = gw2;
        }
        dot = warp_allreduce_sum(dot);
        const float scale = (rstd * rstd / (float)D) * dot;

        it = 0;
        for (int pair = lane; pair < half_d; pair += 32, ++it) {
            store_val(d_q_in, in_base + 2 * pair, rstd * (gw1_r[it] - scale * x1_r[it]));
            store_val(d_q_in, in_base + 2 * pair + 1, rstd * (gw2_r[it] - scale * x2_r[it]));
        }
    }

    extern __shared__ float dw_smem[];
    int it = 0;
    for (int pair = lane; pair < half_d; pair += 32, ++it) {
        dw_smem[warp_id * D + 2 * pair] = dw1[it];
        dw_smem[warp_id * D + 2 * pair + 1] = dw2[it];
    }
    __syncthreads();
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        partial_dw[(size_t)blockIdx.x * D + d] =
            dw_smem[0 * D + d] + dw_smem[1 * D + d] + dw_smem[2 * D + d] + dw_smem[3 * D + d];
    }
}

// ============================================================================
// Op 2: archerfish_rms_free (Vectorized load4 4-Warp CTA, 1 vec4/thread @ D=512)
// ============================================================================

template <typename T>
__global__ void rms_free_fwd_vec4_kernel(
    const T* __restrict__ x,
    T* __restrict__ y,
    float* __restrict__ rstd_out,
    int D4, float eps, bool need_saved
) {
    const int n = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int D = D4 * 4;
    const T* x_row = x + (size_t)n * D;
    T* y_row = y + (size_t)n * D;

    float4 v_reg = make_float4(0, 0, 0, 0);
    float sq = 0.0f;
    if (D4 <= CTA_THREADS) {
        if (tid < D4) {
            v_reg = load4(x_row, tid);
            sq = dot4(v_reg, v_reg);
        }
    } else {
        for (int d4 = tid; d4 < D4; d4 += CTA_THREADS) {
            float4 v = load4(x_row, d4);
            sq += dot4(v, v);
        }
    }

    __shared__ float smem[CTA_WARPS];
    __shared__ float rstd_s;
    float ws = warp_reduce_sum(sq);
    if (lane == 0) smem[warp_id] = ws;
    __syncthreads();
    if (tid == 0) {
        float tot = smem[0] + smem[1] + smem[2] + smem[3];
        rstd_s = rsqrtf(tot / (float)D + eps);
        if (need_saved) rstd_out[n] = rstd_s;
    }
    __syncthreads();

    const float r = rstd_s;
    if (D4 <= CTA_THREADS) {
        if (tid < D4) store4(y_row, tid, make_float4(v_reg.x * r, v_reg.y * r, v_reg.z * r, v_reg.w * r));
    } else {
        for (int d4 = tid; d4 < D4; d4 += CTA_THREADS) {
            float4 v = load4(x_row, d4);
            store4(y_row, d4, make_float4(v.x * r, v.y * r, v.z * r, v.w * r));
        }
    }
}

template <typename T>
__global__ void rms_free_bwd_vec4_kernel(
    const T* __restrict__ x,
    const float* __restrict__ rstd_in,
    const T* __restrict__ d_y,
    T* __restrict__ d_x,
    int D4
) {
    const int n = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int D = D4 * 4;
    const T* x_row = x + (size_t)n * D;
    const T* dy_row = d_y + (size_t)n * D;
    T* dx_row = d_x + (size_t)n * D;
    const float r = rstd_in[n];

    float4 v_reg = make_float4(0, 0, 0, 0);
    float4 g_reg = make_float4(0, 0, 0, 0);
    float dot = 0.0f;
    if (D4 <= CTA_THREADS) {
        if (tid < D4) {
            v_reg = load4(x_row, tid);
            g_reg = load4(dy_row, tid);
            dot = dot4(g_reg, v_reg);
        }
    } else {
        for (int d4 = tid; d4 < D4; d4 += CTA_THREADS) {
            dot += dot4(load4(dy_row, d4), load4(x_row, d4));
        }
    }

    __shared__ float smem[CTA_WARPS];
    __shared__ float sc_s;
    float ws = warp_reduce_sum(dot);
    if (lane == 0) smem[warp_id] = ws;
    __syncthreads();
    if (tid == 0) {
        float tot = smem[0] + smem[1] + smem[2] + smem[3];
        sc_s = (r * r / (float)D) * tot;
    }
    __syncthreads();

    const float s = sc_s;
    if (D4 <= CTA_THREADS) {
        if (tid < D4) {
            store4(dx_row, tid, make_float4(
                r * (g_reg.x - s * v_reg.x), r * (g_reg.y - s * v_reg.y),
                r * (g_reg.z - s * v_reg.z), r * (g_reg.w - s * v_reg.w)
            ));
        }
    } else {
        for (int d4 = tid; d4 < D4; d4 += CTA_THREADS) {
            float4 v = load4(x_row, d4);
            float4 g = load4(dy_row, d4);
            store4(dx_row, d4, make_float4(
                r * (g.x - s * v.x), r * (g.y - s * v.y),
                r * (g.z - s * v.z), r * (g.w - s * v.w)
            ));
        }
    }
}

// ============================================================================
// Op 3: archerfish_convex_anchor_blend (Broadcasted Anchor, Zero-Atomic Bwd)
// ============================================================================

template <typename T>
__global__ void convex_anchor_blend_fwd_kernel(
    const T* __restrict__ h,       // [N, P, D]
    const T* __restrict__ anchor,  // [N, D]
    const T* __restrict__ logits,  // [N, P, D]
    T* __restrict__ out,           // [N, P, D]
    int P, int D4
) {
    const int n = blockIdx.x;
    const int D = D4 * 4;
    const T* a_row = anchor + (size_t)n * D;
    const T* h_tok = h + (size_t)n * P * D;
    const T* l_tok = logits + (size_t)n * P * D;
    T* o_tok = out + (size_t)n * P * D;

    for (int d4 = threadIdx.x; d4 < D4; d4 += CTA_THREADS) {
        const float4 anc = load4(a_row, d4);
        for (int p = 0; p < P; ++p) {
            const size_t off = (size_t)p * D;
            const float4 hv = load4(h_tok + off, d4);
            const float4 lv = load4(l_tok + off, d4);
            const float gx = sigmoidf_exact(lv.x);
            const float gy = sigmoidf_exact(lv.y);
            const float gz = sigmoidf_exact(lv.z);
            const float gw = sigmoidf_exact(lv.w);
            store4(o_tok + off, d4, make_float4(
                fmaf(gx, anc.x - hv.x, hv.x),
                fmaf(gy, anc.y - hv.y, hv.y),
                fmaf(gz, anc.z - hv.z, hv.z),
                fmaf(gw, anc.w - hv.w, hv.w)
            ));
        }
    }
}

template <typename T>
__global__ void convex_anchor_blend_bwd_kernel(
    const T* __restrict__ h,
    const T* __restrict__ anchor,
    const T* __restrict__ logits,
    const T* __restrict__ d_out,
    T* __restrict__ d_h,
    T* __restrict__ d_anchor,
    T* __restrict__ d_logits,
    int P, int D4
) {
    const int n = blockIdx.x;
    const int D = D4 * 4;
    const T* a_row = anchor + (size_t)n * D;
    const T* h_tok = h + (size_t)n * P * D;
    const T* l_tok = logits + (size_t)n * P * D;
    const T* dy_tok = d_out + (size_t)n * P * D;
    T* dh_tok = d_h + (size_t)n * P * D;
    T* da_row = d_anchor + (size_t)n * D;
    T* dl_tok = d_logits + (size_t)n * P * D;

    for (int d4 = threadIdx.x; d4 < D4; d4 += CTA_THREADS) {
        const float4 anc = load4(a_row, d4);
        float4 d_anc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int p = 0; p < P; ++p) {
            const size_t off = (size_t)p * D;
            const float4 hv = load4(h_tok + off, d4);
            const float4 lv = load4(l_tok + off, d4);
            const float4 dy = load4(dy_tok + off, d4);
            const float gx = sigmoidf_exact(lv.x);
            const float gy = sigmoidf_exact(lv.y);
            const float gz = sigmoidf_exact(lv.z);
            const float gw = sigmoidf_exact(lv.w);
            store4(dh_tok + off, d4, make_float4(
                (1.0f - gx) * dy.x, (1.0f - gy) * dy.y,
                (1.0f - gz) * dy.z, (1.0f - gw) * dy.w
            ));
            store4(dl_tok + off, d4, make_float4(
                dy.x * (anc.x - hv.x) * gx * (1.0f - gx),
                dy.y * (anc.y - hv.y) * gy * (1.0f - gy),
                dy.z * (anc.z - hv.z) * gz * (1.0f - gz),
                dy.w * (anc.w - hv.w) * gw * (1.0f - gw)
            ));
            d_anc.x = fmaf(gx, dy.x, d_anc.x);
            d_anc.y = fmaf(gy, dy.y, d_anc.y);
            d_anc.z = fmaf(gz, dy.z, d_anc.z);
            d_anc.w = fmaf(gw, dy.w, d_anc.w);
        }
        store4(da_row, d4, d_anc);
    }
}

// ============================================================================
// Op 4: archerfish_smc_tournament_fork (Sequential Soft-Masking STE Top-(P/2))
// ============================================================================

template <typename T>
__global__ void smc_tournament_fork_fwd_kernel(
    const T* __restrict__ h_in,         // [N, P, D]
    const T* __restrict__ df_in,        // [N, P, D]
    const float* __restrict__ f_logits, // [N, P]
    T* __restrict__ h_out,              // [N, P, D]
    int64_t* __restrict__ topk_out,     // [N, P/2]
    float* __restrict__ p_soft_out,     // [N, P/2, P] (optional)
    int P, int D4, float inv_tau,
    bool save_soft
) {
    const int n = blockIdx.x;
    const int tid = threadIdx.x;
    const int K = P >> 1;
    const int D = D4 * 4;

    __shared__ int idx_s[MAX_P / 2];

    if (tid == 0) {
        float rem[MAX_P];
        bool masked[MAX_P];
        for (int p = 0; p < P; ++p) {
            rem[p] = f_logits[(size_t)n * P + p];
            masked[p] = false;
        }
        for (int k = 0; k < K; ++k) {
            int best_p = -1;
            float best_v = -INFINITY;
            for (int p = 0; p < P; ++p) {
                if (!masked[p] && (best_p < 0 || rem[p] > best_v)) {
                    best_v = rem[p];
                    best_p = p;
                }
            }
            idx_s[k] = best_p;
            topk_out[(size_t)n * K + k] = (int64_t)best_p;

            if (save_soft) {
                float max_s = best_v * inv_tau;
                float denom = 0.0f;
                float exps[MAX_P];
                for (int p = 0; p < P; ++p) {
                    if (masked[p]) {
                        exps[p] = 0.0f;
                    } else {
                        exps[p] = expf(rem[p] * inv_tau - max_s);
                        denom += exps[p];
                    }
                }
                const float inv_denom = 1.0f / denom;
                float* dst = p_soft_out + ((size_t)n * K + k) * P;
                for (int p = 0; p < P; ++p) {
                    dst[p] = exps[p] * inv_denom;
                }
            }
            masked[best_p] = true;
        }
    }
    __syncthreads();

    const T* h_tok = h_in + (size_t)n * P * D;
    const T* df_tok = df_in + (size_t)n * P * D;
    T* o_tok = h_out + (size_t)n * P * D;

    for (int d4 = tid; d4 < D4; d4 += CTA_THREADS) {
        for (int k = 0; k < K; ++k) {
            const int src = idx_s[k];
            const float4 hp = load4(h_tok + (size_t)src * D, d4);
            const float4 sp = load4(df_tok + (size_t)src * D, d4);
            store4(o_tok + (size_t)k * D, d4, make_float4(hp.x + sp.x, hp.y + sp.y, hp.z + sp.z, hp.w + sp.w));
            store4(o_tok + (size_t)(k + K) * D, d4, make_float4(hp.x - sp.x, hp.y - sp.y, hp.z - sp.z, hp.w - sp.w));
        }
    }
}

template <typename T, int P_FIXED>
__global__ void smc_tournament_fork_bwd_fixed_kernel(
    const T* __restrict__ h_in,
    const T* __restrict__ df_in,
    const int64_t* __restrict__ topk_in,
    const float* __restrict__ p_soft_in,
    const T* __restrict__ d_h_out,
    T* __restrict__ d_h_in,
    T* __restrict__ d_df_in,
    float* __restrict__ d_f_logits,
    int D4, float inv_tau, bool need_df_logits
) {
    constexpr int K = P_FIXED / 2;
    const int n = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int D = D4 * 4;

    __shared__ int inv_slot[P_FIXED];
    __shared__ float dt_warp[CTA_WARPS][K * P_FIXED];

    if (tid < P_FIXED) inv_slot[tid] = -1;
    __syncthreads();
    if (tid < K) {
        int src = (int)topk_in[(size_t)n * K + tid];
        inv_slot[src] = tid;
    }
    __syncthreads();

    const T* h_tok = h_in + (size_t)n * P_FIXED * D;
    const T* df_tok = df_in + (size_t)n * P_FIXED * D;
    const T* dy_tok = d_h_out + (size_t)n * P_FIXED * D;
    T* dh_tok = d_h_in + (size_t)n * P_FIXED * D;
    T* ddf_tok = d_df_in + (size_t)n * P_FIXED * D;

    float dT[K][P_FIXED];
    if (need_df_logits) {
        #pragma unroll
        for (int k = 0; k < K; ++k) {
            #pragma unroll
            for (int p = 0; p < P_FIXED; ++p) dT[k][p] = 0.0f;
        }
    }

    for (int d4 = tid; d4 < D4; d4 += CTA_THREADS) {
        float4 dpar[K], dspl[K];
        #pragma unroll
        for (int k = 0; k < K; ++k) {
            float4 dt = load4(dy_tok + (size_t)k * D, d4);
            float4 db = load4(dy_tok + (size_t)(k + K) * D, d4);
            dpar[k] = make_float4(dt.x + db.x, dt.y + db.y, dt.z + db.z, dt.w + db.w);
            dspl[k] = make_float4(dt.x - db.x, dt.y - db.y, dt.z - db.z, dt.w - db.w);
        }
        #pragma unroll
        for (int p = 0; p < P_FIXED; ++p) {
            const int slot = inv_slot[p];
            if (slot >= 0) {
                store4(dh_tok + (size_t)p * D, d4, dpar[slot]);
                store4(ddf_tok + (size_t)p * D, d4, dspl[slot]);
            } else {
                const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                store4(dh_tok + (size_t)p * D, d4, z);
                store4(ddf_tok + (size_t)p * D, d4, z);
            }
            if (need_df_logits) {
                const float4 hp = load4(h_tok + (size_t)p * D, d4);
                const float4 sp = load4(df_tok + (size_t)p * D, d4);
                #pragma unroll
                for (int k = 0; k < K; ++k) {
                    dT[k][p] += dot4(dpar[k], hp) + dot4(dspl[k], sp);
                }
            }
        }
    }

    if (!need_df_logits) return;

    #pragma unroll
    for (int k = 0; k < K; ++k) {
        #pragma unroll
        for (int p = 0; p < P_FIXED; ++p) {
            float ws = warp_reduce_sum(dT[k][p]);
            if (lane == 0) dt_warp[warp_id][k * P_FIXED + p] = ws;
        }
    }
    __syncthreads();

    if (tid == 0) {
        float df_out[P_FIXED];
        #pragma unroll
        for (int p = 0; p < P_FIXED; ++p) df_out[p] = 0.0f;

        for (int k = 0; k < K; ++k) {
            const float* ps = p_soft_in + ((size_t)n * K + k) * P_FIXED;
            float dtk[P_FIXED];
            float dot_k = 0.0f;
            #pragma unroll
            for (int p = 0; p < P_FIXED; ++p) {
                const int idx = k * P_FIXED + p;
                float val = dt_warp[0][idx] + dt_warp[1][idx] + dt_warp[2][idx] + dt_warp[3][idx];
                dtk[p] = val;
                dot_k += ps[p] * val;
            }
            #pragma unroll
            for (int p = 0; p < P_FIXED; ++p) {
                df_out[p] += ps[p] * (dtk[p] - dot_k) * inv_tau;
            }
        }
        #pragma unroll
        for (int p = 0; p < P_FIXED; ++p) {
            d_f_logits[(size_t)n * P_FIXED + p] = df_out[p];
        }
    }
}

// ============================================================================
// Op 5: archerfish_particle_repel_attn (P=8 Specialized 1-CTA Peer Repulsion)
// ============================================================================

template <typename T, int P_FIXED>
__global__ void particle_repel_attn_fwd_fixed_kernel(
    const T* __restrict__ h,          // [N, P, D]
    const T* __restrict__ q_r,        // [N, P, R]
    const T* __restrict__ k_r,        // [N, P, R]
    const T* __restrict__ v_r,        // [N, P, D]
    T* __restrict__ out,              // [N, P, D]
    float* __restrict__ attn_out,     // [N, P, P]
    int R, int D4, float scale, bool need_saved
) {
    extern __shared__ float smem[];
    float* q_s = smem;                        // [P * R]
    float* k_s = q_s + P_FIXED * R;           // [P * R]
    float* A_s = k_s + P_FIXED * R;           // [P * P]

    const int n = blockIdx.x;
    const int tid = threadIdx.x;
    const int D = D4 * 4;
    const int PR = P_FIXED * R;

    const T* q_tok = q_r + (size_t)n * PR;
    const T* k_tok = k_r + (size_t)n * PR;
    for (int i = tid; i < PR; i += CTA_THREADS) {
        q_s[i] = load_val(q_tok, i);
        k_s[i] = load_val(k_tok, i);
    }
    __syncthreads();

    if (tid < P_FIXED * P_FIXED) {
        const int i = tid / P_FIXED;
        const int j = tid % P_FIXED;
        if (i == j) {
            A_s[tid] = -INFINITY;
        } else {
            float acc = 0.0f;
            const float* qi = q_s + i * R;
            const float* kj = k_s + j * R;
            for (int r = 0; r < R; ++r) acc = fmaf(qi[r], kj[r], acc);
            A_s[tid] = acc * scale;
        }
    }
    __syncthreads();

    if (tid < P_FIXED) {
        float* row = A_s + tid * P_FIXED;
        float mx = -INFINITY;
        #pragma unroll
        for (int j = 0; j < P_FIXED; ++j) mx = fmaxf(mx, row[j]);
        float sum = 0.0f;
        #pragma unroll
        for (int j = 0; j < P_FIXED; ++j) {
            float e = (j == tid) ? 0.0f : expf(row[j] - mx);
            row[j] = e;
            sum += e;
        }
        const float inv = 1.0f / sum;
        #pragma unroll
        for (int j = 0; j < P_FIXED; ++j) {
            row[j] *= inv;
            if (need_saved) attn_out[(size_t)n * P_FIXED * P_FIXED + tid * P_FIXED + j] = row[j];
        }
    }
    __syncthreads();

    const T* h_tok = h + (size_t)n * P_FIXED * D;
    const T* v_tok = v_r + (size_t)n * P_FIXED * D;
    T* o_tok = out + (size_t)n * P_FIXED * D;

    for (int d4 = tid; d4 < D4; d4 += CTA_THREADS) {
        float4 vs[P_FIXED];
        #pragma unroll
        for (int j = 0; j < P_FIXED; ++j) vs[j] = load4(v_tok + (size_t)j * D, d4);

        #pragma unroll
        for (int i = 0; i < P_FIXED; ++i) {
            float4 peer = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const float* ai = A_s + i * P_FIXED;
            #pragma unroll
            for (int j = 0; j < P_FIXED; ++j) {
                const float w = ai[j];
                peer.x = fmaf(w, vs[j].x, peer.x);
                peer.y = fmaf(w, vs[j].y, peer.y);
                peer.z = fmaf(w, vs[j].z, peer.z);
                peer.w = fmaf(w, vs[j].w, peer.w);
            }
            const float4 hv = load4(h_tok + (size_t)i * D, d4);
            store4(o_tok + (size_t)i * D, d4, make_float4(hv.x - peer.x, hv.y - peer.y, hv.z - peer.z, hv.w - peer.w));
        }
    }
}

template <typename T, int P_FIXED>
__global__ void particle_repel_attn_bwd_fixed_kernel(
    const T* __restrict__ q_r,
    const T* __restrict__ k_r,
    const T* __restrict__ v_r,
    const float* __restrict__ attn_in,
    const T* __restrict__ d_out,
    T* __restrict__ d_q_r,
    T* __restrict__ d_k_r,
    T* __restrict__ d_v_r,
    int R, int D4, float scale
) {
    extern __shared__ float smem[];
    constexpr int PP = P_FIXED * P_FIXED;
    float* q_s = smem;                         // [P * R]
    float* k_s = q_s + P_FIXED * R;            // [P * R]
    float* A_s = k_s + P_FIXED * R;            // [P * P]
    float* dS_s = A_s + PP;                    // [P * P]
    float* dA_warp = dS_s + PP;                // [CTA_WARPS * P * P]

    const int n = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int D = D4 * 4;
    const int PR = P_FIXED * R;

    const T* q_tok = q_r + (size_t)n * PR;
    const T* k_tok = k_r + (size_t)n * PR;
    for (int i = tid; i < PR; i += CTA_THREADS) {
        q_s[i] = load_val(q_tok, i);
        k_s[i] = load_val(k_tok, i);
    }
    if (tid < PP) A_s[tid] = attn_in[(size_t)n * PP + tid];
    __syncthreads();

    const T* v_tok = v_r + (size_t)n * P_FIXED * D;
    const T* dy_tok = d_out + (size_t)n * P_FIXED * D;
    T* dv_tok = d_v_r + (size_t)n * P_FIXED * D;

    float dA[P_FIXED][P_FIXED];
    #pragma unroll
    for (int i = 0; i < P_FIXED; ++i) {
        #pragma unroll
        for (int j = 0; j < P_FIXED; ++j) dA[i][j] = 0.0f;
    }

    for (int d4 = tid; d4 < D4; d4 += CTA_THREADS) {
        float4 dy[P_FIXED], vr[P_FIXED];
        #pragma unroll
        for (int i = 0; i < P_FIXED; ++i) {
            dy[i] = load4(dy_tok + (size_t)i * D, d4);
            vr[i] = load4(v_tok + (size_t)i * D, d4);
        }
        #pragma unroll
        for (int j = 0; j < P_FIXED; ++j) {
            float4 dv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            #pragma unroll
            for (int i = 0; i < P_FIXED; ++i) {
                const float aij = A_s[i * P_FIXED + j];
                dv.x -= aij * dy[i].x;
                dv.y -= aij * dy[i].y;
                dv.z -= aij * dy[i].z;
                dv.w -= aij * dy[i].w;
                dA[i][j] -= dot4(dy[i], vr[j]);
            }
            store4(dv_tok + (size_t)j * D, d4, dv);
        }
    }

    #pragma unroll
    for (int i = 0; i < P_FIXED; ++i) {
        #pragma unroll
        for (int j = 0; j < P_FIXED; ++j) {
            float ws = warp_reduce_sum(dA[i][j]);
            if (lane == 0) dA_warp[warp_id * PP + i * P_FIXED + j] = ws;
        }
    }
    __syncthreads();

    if (tid < P_FIXED) {
        const int i = tid;
        float da_row[P_FIXED];
        float dot_i = 0.0f;
        #pragma unroll
        for (int j = 0; j < P_FIXED; ++j) {
            const int idx = i * P_FIXED + j;
            float v = dA_warp[0 * PP + idx] + dA_warp[1 * PP + idx] + dA_warp[2 * PP + idx] + dA_warp[3 * PP + idx];
            da_row[j] = v;
            dot_i += A_s[idx] * v;
        }
        #pragma unroll
        for (int j = 0; j < P_FIXED; ++j) {
            const int idx = i * P_FIXED + j;
            dS_s[idx] = (i == j) ? 0.0f : (A_s[idx] * (da_row[j] - dot_i) * scale);
        }
    }
    __syncthreads();

    T* dq_tok = d_q_r + (size_t)n * PR;
    T* dk_tok = d_k_r + (size_t)n * PR;
    for (int idx = tid; idx < PR; idx += CTA_THREADS) {
        const int i = idx / R;
        const int r = idx % R;
        float dq = 0.0f, dk = 0.0f;
        #pragma unroll
        for (int j = 0; j < P_FIXED; ++j) {
            dq = fmaf(dS_s[i * P_FIXED + j], k_s[j * R + r], dq);
            dk = fmaf(dS_s[j * P_FIXED + i], q_s[j * R + r], dk);
        }
        store_val(dq_tok, idx, dq);
        store_val(dk_tok, idx, dk);
    }
}

// ============================================================================
// Op 6: archerfish_swiglu (128-bit uint4 8xBF16 / float4 4xFP32)
// ============================================================================

__global__ void swiglu_fwd_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    size_t N8
) {
    const size_t idx8 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx8 >= N8) return;
    float g[8], u[8], o[8];
    load8_bf16(gate, idx8, g);
    load8_bf16(up, idx8, u);
    #pragma unroll
    for (int i = 0; i < 8; ++i) o[i] = g[i] * sigmoidf_exact(g[i]) * u[i];
    store8_bf16(out, idx8, o);
}

__global__ void swiglu_bwd_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    const __nv_bfloat16* __restrict__ d_out,
    __nv_bfloat16* __restrict__ d_gate,
    __nv_bfloat16* __restrict__ d_up,
    size_t N8
) {
    const size_t idx8 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx8 >= N8) return;
    float g[8], u[8], dy[8], dg[8], du[8];
    load8_bf16(gate, idx8, g);
    load8_bf16(up, idx8, u);
    load8_bf16(d_out, idx8, dy);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float s = sigmoidf_exact(g[i]);
        du[i] = dy[i] * g[i] * s;
        dg[i] = dy[i] * u[i] * s * (1.0f + g[i] * (1.0f - s));
    }
    store8_bf16(d_gate, idx8, dg);
    store8_bf16(d_up, idx8, du);
}

template <typename T>
__global__ void swiglu_fwd_vec4_kernel(const T* __restrict__ gate, const T* __restrict__ up, T* __restrict__ out, size_t N4) {
    const size_t idx4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx4 >= N4) return;
    const float4 g = load4(gate, idx4);
    const float4 u = load4(up, idx4);
    store4(out, idx4, make_float4(
        g.x * sigmoidf_exact(g.x) * u.x, g.y * sigmoidf_exact(g.y) * u.y,
        g.z * sigmoidf_exact(g.z) * u.z, g.w * sigmoidf_exact(g.w) * u.w
    ));
}

template <typename T>
__global__ void swiglu_fwd_scalar_kernel(const T* __restrict__ gate, const T* __restrict__ up, T* __restrict__ out, size_t N) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    const float g = load_val(gate, idx);
    store_val(out, idx, g * sigmoidf_exact(g) * load_val(up, idx));
}

template <typename T>
__global__ void swiglu_bwd_vec4_kernel(
    const T* __restrict__ gate, const T* __restrict__ up, const T* __restrict__ d_out,
    T* __restrict__ d_gate, T* __restrict__ d_up, size_t N4
) {
    const size_t idx4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx4 >= N4) return;
    const float4 g = load4(gate, idx4);
    const float4 u = load4(up, idx4);
    const float4 dy = load4(d_out, idx4);
    const float sx = sigmoidf_exact(g.x), sy = sigmoidf_exact(g.y);
    const float sz = sigmoidf_exact(g.z), sw = sigmoidf_exact(g.w);
    store4(d_up, idx4, make_float4(dy.x * g.x * sx, dy.y * g.y * sy, dy.z * g.z * sz, dy.w * g.w * sw));
    store4(d_gate, idx4, make_float4(
        dy.x * u.x * sx * (1.0f + g.x * (1.0f - sx)), dy.y * u.y * sy * (1.0f + g.y * (1.0f - sy)),
        dy.z * u.z * sz * (1.0f + g.z * (1.0f - sz)), dy.w * u.w * sw * (1.0f + g.w * (1.0f - sw))
    ));
}

template <typename T>
__global__ void swiglu_bwd_scalar_kernel(
    const T* __restrict__ gate, const T* __restrict__ up, const T* __restrict__ d_out,
    T* __restrict__ d_gate, T* __restrict__ d_up, size_t N
) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    const float g = load_val(gate, idx);
    const float u = load_val(up, idx);
    const float dy = load_val(d_out, idx);
    const float s = sigmoidf_exact(g);
    store_val(d_up, idx, dy * g * s);
    store_val(d_gate, idx, dy * u * s * (1.0f + g * (1.0f - s)));
}

// ============================================================================
// C++ Dispatch Wrappers
// ============================================================================

std::vector<torch::Tensor> qnorm_partial_rope_pack_fwd(
    torch::Tensor q_in,
    torch::Tensor weight,
    torch::Tensor cos_t,
    torch::Tensor sin_t,
    int64_t rotary_dim,
    double eps,
    bool need_saved
) {
    TORCH_CHECK(q_in.is_cuda() && q_in.dim() == 5, "Expected CUDA q_in [B, T, P, H, D]");
    const int64_t B = q_in.size(0), T_len = q_in.size(1), P = q_in.size(2), H = q_in.size(3), D = q_in.size(4);
    const int64_t total_rows = B * T_len * P * H;
    auto qc = q_in.contiguous();
    auto wc = weight.to(torch::kFloat32).contiguous();
    auto cc = cos_t.to(torch::kFloat32).contiguous();
    auto sc = sin_t.to(torch::kFloat32).contiguous();
    auto q_out = torch::empty({B * P, H, T_len, D}, qc.options());
    auto rstd = need_saved ? torch::empty({total_rows}, wc.options()) : torch::empty({0}, wc.options());
    if (total_rows == 0) return {q_out, rstd};

    const int grid = (int)((total_rows + 3) / 4);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (qc.scalar_type() == torch::kBFloat16) {
        qnorm_partial_rope_pack_fwd_kernel<__nv_bfloat16><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(qc.data_ptr<at::BFloat16>()),
            wc.data_ptr<float>(), cc.data_ptr<float>(), sc.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(q_out.data_ptr<at::BFloat16>()),
            need_saved ? rstd.data_ptr<float>() : nullptr,
            (int)B, (int)T_len, (int)P, (int)H, (int)D, (int)rotary_dim, (float)eps, need_saved
        );
    } else {
        qnorm_partial_rope_pack_fwd_kernel<float><<<grid, 128, 0, stream>>>(
            qc.data_ptr<float>(), wc.data_ptr<float>(), cc.data_ptr<float>(), sc.data_ptr<float>(),
            q_out.data_ptr<float>(), need_saved ? rstd.data_ptr<float>() : nullptr,
            (int)B, (int)T_len, (int)P, (int)H, (int)D, (int)rotary_dim, (float)eps, need_saved
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {q_out, rstd};
}

std::vector<torch::Tensor> qnorm_partial_rope_pack_bwd(
    torch::Tensor q_in,
    torch::Tensor weight,
    torch::Tensor cos_t,
    torch::Tensor sin_t,
    torch::Tensor rstd,
    torch::Tensor d_q_out,
    int64_t rotary_dim
) {
    const int64_t B = q_in.size(0), T_len = q_in.size(1), P = q_in.size(2), H = q_in.size(3), D = q_in.size(4);
    const int64_t total_rows = B * T_len * P * H;
    TORCH_CHECK(D <= 256, "Expected D <= 256");
    auto qc = q_in.contiguous();
    auto wc = weight.to(torch::kFloat32).contiguous();
    auto cc = cos_t.to(torch::kFloat32).contiguous();
    auto sc = sin_t.to(torch::kFloat32).contiguous();
    auto rc = rstd.contiguous();
    auto dqc = d_q_out.contiguous();
    auto d_q_in = torch::empty_like(qc);
    auto d_weight = torch::zeros({D}, wc.options());
    if (total_rows == 0) return {d_q_in, d_weight};

    const int raw_grid = (int)((total_rows + 3) / 4);
    const int grid = std::min(raw_grid, MAX_REDUCE_BLOCKS);
    auto partial_dw = torch::empty({grid, D}, wc.options());
    const size_t smem_bytes = (size_t)(4 * D) * sizeof(float);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    if (qc.scalar_type() == torch::kBFloat16) {
        qnorm_partial_rope_pack_bwd_kernel<__nv_bfloat16><<<grid, 128, smem_bytes, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(qc.data_ptr<at::BFloat16>()),
            wc.data_ptr<float>(), cc.data_ptr<float>(), sc.data_ptr<float>(), rc.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(dqc.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(d_q_in.data_ptr<at::BFloat16>()),
            partial_dw.data_ptr<float>(),
            (int)B, (int)T_len, (int)P, (int)H, (int)D, (int)rotary_dim
        );
    } else {
        qnorm_partial_rope_pack_bwd_kernel<float><<<grid, 128, smem_bytes, stream>>>(
            qc.data_ptr<float>(), wc.data_ptr<float>(), cc.data_ptr<float>(), sc.data_ptr<float>(), rc.data_ptr<float>(),
            dqc.data_ptr<float>(), d_q_in.data_ptr<float>(), partial_dw.data_ptr<float>(),
            (int)B, (int)T_len, (int)P, (int)H, (int)D, (int)rotary_dim
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    const int rgrid = ((int)D + 127) / 128;
    reduce_2d_cols_kernel<<<rgrid, 128, 0, stream>>>(partial_dw.data_ptr<float>(), d_weight.data_ptr<float>(), grid, (int)D);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {d_q_in, d_weight};
}

std::vector<torch::Tensor> rms_free_fwd(torch::Tensor x, double eps, bool need_saved) {
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.size(1) % 4 == 0, "rms_free_fwd expects CUDA [N, D] with D%4==0");
    const int64_t N = x.size(0), D = x.size(1);
    auto xc = x.contiguous();
    auto y = torch::empty_like(xc);
    auto rstd = need_saved ? torch::empty({N}, xc.options().dtype(torch::kFloat32)) : torch::empty({0}, xc.options().dtype(torch::kFloat32));
    if (N == 0) return {y, rstd};

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (xc.scalar_type() == torch::kBFloat16) {
        rms_free_fwd_vec4_kernel<__nv_bfloat16><<<(int)N, CTA_THREADS, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(xc.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>()),
            need_saved ? rstd.data_ptr<float>() : nullptr, (int)(D / 4), (float)eps, need_saved
        );
    } else {
        rms_free_fwd_vec4_kernel<float><<<(int)N, CTA_THREADS, 0, stream>>>(
            xc.data_ptr<float>(), y.data_ptr<float>(),
            need_saved ? rstd.data_ptr<float>() : nullptr, (int)(D / 4), (float)eps, need_saved
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {y, rstd};
}

torch::Tensor rms_free_bwd(torch::Tensor x, torch::Tensor rstd, torch::Tensor d_y) {
    const int64_t N = x.size(0), D = x.size(1);
    auto xc = x.contiguous();
    auto rc = rstd.contiguous();
    auto dyc = d_y.contiguous();
    auto d_x = torch::empty_like(xc);
    if (N == 0) return d_x;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (xc.scalar_type() == torch::kBFloat16) {
        rms_free_bwd_vec4_kernel<__nv_bfloat16><<<(int)N, CTA_THREADS, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(xc.data_ptr<at::BFloat16>()),
            rc.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(dyc.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(d_x.data_ptr<at::BFloat16>()), (int)(D / 4)
        );
    } else {
        rms_free_bwd_vec4_kernel<float><<<(int)N, CTA_THREADS, 0, stream>>>(
            xc.data_ptr<float>(), rc.data_ptr<float>(), dyc.data_ptr<float>(), d_x.data_ptr<float>(), (int)(D / 4)
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return d_x;
}

torch::Tensor convex_anchor_blend_fwd(torch::Tensor h, torch::Tensor anchor, torch::Tensor logits) {
    TORCH_CHECK(h.is_cuda() && h.dim() == 3 && h.size(2) % 4 == 0, "Expected CUDA h [N, P, D] with D%4==0");
    const int64_t N = h.size(0), P = h.size(1), D = h.size(2);
    auto hc = h.contiguous();
    auto ac = anchor.contiguous();
    auto lc = logits.contiguous();
    auto out = torch::empty_like(hc);
    if (N == 0) return out;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (hc.scalar_type() == torch::kBFloat16) {
        convex_anchor_blend_fwd_kernel<__nv_bfloat16><<<(int)N, CTA_THREADS, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(hc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(ac.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(lc.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), (int)P, (int)(D / 4)
        );
    } else {
        convex_anchor_blend_fwd_kernel<float><<<(int)N, CTA_THREADS, 0, stream>>>(
            hc.data_ptr<float>(), ac.data_ptr<float>(), lc.data_ptr<float>(), out.data_ptr<float>(), (int)P, (int)(D / 4)
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::vector<torch::Tensor> convex_anchor_blend_bwd(
    torch::Tensor h, torch::Tensor anchor, torch::Tensor logits, torch::Tensor d_out
) {
    const int64_t N = h.size(0), P = h.size(1), D = h.size(2);
    auto hc = h.contiguous();
    auto ac = anchor.contiguous();
    auto lc = logits.contiguous();
    auto doc = d_out.contiguous();
    auto d_h = torch::empty_like(hc);
    auto d_anchor = torch::empty_like(ac);
    auto d_logits = torch::empty_like(lc);
    if (N == 0) return {d_h, d_anchor, d_logits};
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (hc.scalar_type() == torch::kBFloat16) {
        convex_anchor_blend_bwd_kernel<__nv_bfloat16><<<(int)N, CTA_THREADS, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(hc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(ac.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(lc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(doc.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(d_h.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(d_anchor.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(d_logits.data_ptr<at::BFloat16>()), (int)P, (int)(D / 4)
        );
    } else {
        convex_anchor_blend_bwd_kernel<float><<<(int)N, CTA_THREADS, 0, stream>>>(
            hc.data_ptr<float>(), ac.data_ptr<float>(), lc.data_ptr<float>(), doc.data_ptr<float>(),
            d_h.data_ptr<float>(), d_anchor.data_ptr<float>(), d_logits.data_ptr<float>(), (int)P, (int)(D / 4)
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {d_h, d_anchor, d_logits};
}

std::vector<torch::Tensor> smc_tournament_fork_fwd(
    torch::Tensor h_in,
    torch::Tensor df_in,
    torch::Tensor f_logits,
    double tau,
    bool save_soft
) {
    TORCH_CHECK(h_in.is_cuda() && h_in.dim() == 3 && h_in.size(2) % 4 == 0, "Expected CUDA [N, P, D]");
    const int64_t N = h_in.size(0), P = h_in.size(1), D = h_in.size(2);
    const int64_t K = P / 2;
    auto hc = h_in.contiguous();
    auto dfc = df_in.contiguous();
    auto fc = f_logits.to(torch::kFloat32).contiguous();
    auto h_out = torch::empty_like(hc);
    auto topk = torch::empty({N, K}, hc.options().dtype(torch::kInt64));
    auto p_soft = save_soft ? torch::empty({N, K, P}, fc.options()) : torch::empty({0}, fc.options());
    if (N == 0) return {h_out, topk, p_soft};

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const float inv_tau = 1.0f / (float)tau;
    if (hc.scalar_type() == torch::kBFloat16) {
        smc_tournament_fork_fwd_kernel<__nv_bfloat16><<<(int)N, CTA_THREADS, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(hc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(dfc.data_ptr<at::BFloat16>()),
            fc.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(h_out.data_ptr<at::BFloat16>()),
            topk.data_ptr<int64_t>(),
            save_soft ? p_soft.data_ptr<float>() : nullptr,
            (int)P, (int)(D / 4), inv_tau, save_soft
        );
    } else {
        smc_tournament_fork_fwd_kernel<float><<<(int)N, CTA_THREADS, 0, stream>>>(
            hc.data_ptr<float>(), dfc.data_ptr<float>(), fc.data_ptr<float>(),
            h_out.data_ptr<float>(), topk.data_ptr<int64_t>(),
            save_soft ? p_soft.data_ptr<float>() : nullptr,
            (int)P, (int)(D / 4), inv_tau, save_soft
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {h_out, topk, p_soft};
}

std::vector<torch::Tensor> smc_tournament_fork_bwd(
    torch::Tensor h_in,
    torch::Tensor df_in,
    torch::Tensor topk,
    torch::Tensor p_soft,
    torch::Tensor d_h_out,
    double tau,
    bool need_df_logits
) {
    const int64_t N = h_in.size(0), P = h_in.size(1), D = h_in.size(2);
    auto hc = h_in.contiguous();
    auto dfc = df_in.contiguous();
    auto tkc = topk.contiguous();
    auto psc = p_soft.contiguous();
    auto dyc = d_h_out.contiguous();
    auto d_h = torch::empty_like(hc);
    auto d_df = torch::empty_like(dfc);
    auto d_f = torch::zeros({N, P}, hc.options().dtype(torch::kFloat32));
    if (N == 0) return {d_h, d_df, d_f};

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const float inv_tau = 1.0f / (float)tau;
    auto launch = [&](auto tag) {
        using T = decltype(tag);
        const T* hp = reinterpret_cast<const T*>(hc.data_ptr());
        const T* dfp = reinterpret_cast<const T*>(dfc.data_ptr());
        const T* dyp = reinterpret_cast<const T*>(dyc.data_ptr());
        T* dhp = reinterpret_cast<T*>(d_h.data_ptr());
        T* ddfp = reinterpret_cast<T*>(d_df.data_ptr());
        const float* psp = need_df_logits ? psc.data_ptr<float>() : nullptr;
        if (P == 8) {
            smc_tournament_fork_bwd_fixed_kernel<T, 8><<<(int)N, CTA_THREADS, 0, stream>>>(
                hp, dfp, tkc.data_ptr<int64_t>(), psp, dyp, dhp, ddfp, d_f.data_ptr<float>(),
                (int)(D / 4), inv_tau, need_df_logits
            );
        } else if (P == 4) {
            smc_tournament_fork_bwd_fixed_kernel<T, 4><<<(int)N, CTA_THREADS, 0, stream>>>(
                hp, dfp, tkc.data_ptr<int64_t>(), psp, dyp, dhp, ddfp, d_f.data_ptr<float>(),
                (int)(D / 4), inv_tau, need_df_logits
            );
        } else if (P == 2) {
            smc_tournament_fork_bwd_fixed_kernel<T, 2><<<(int)N, CTA_THREADS, 0, stream>>>(
                hp, dfp, tkc.data_ptr<int64_t>(), psp, dyp, dhp, ddfp, d_f.data_ptr<float>(),
                (int)(D / 4), inv_tau, need_df_logits
            );
        } else {
            TORCH_CHECK(false, "smc_tournament_fork_bwd supports P in {2, 4, 8}");
        }
    };
    if (hc.scalar_type() == torch::kBFloat16) launch(__nv_bfloat16{});
    else launch(float{});
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {d_h, d_df, d_f};
}

std::vector<torch::Tensor> particle_repel_attn_fwd(
    torch::Tensor h, torch::Tensor q_r, torch::Tensor k_r, torch::Tensor v_r, double scale, bool need_saved
) {
    TORCH_CHECK(h.is_cuda() && h.dim() == 3 && h.size(2) % 4 == 0, "Expected CUDA [N, P, D]");
    const int64_t N = h.size(0), P = h.size(1), D = h.size(2), R = q_r.size(2);
    auto hc = h.contiguous(), qc = q_r.contiguous(), kc = k_r.contiguous(), vc = v_r.contiguous();
    auto out = torch::empty_like(hc);
    auto attn = need_saved ? torch::empty({N, P, P}, hc.options().dtype(torch::kFloat32)) : torch::empty({0}, hc.options().dtype(torch::kFloat32));
    if (N == 0) return {out, attn};

    const size_t smem_bytes = (size_t)(2 * P * R + P * P) * sizeof(float);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto launch = [&](auto tag) {
        using T = decltype(tag);
        const T* hp = reinterpret_cast<const T*>(hc.data_ptr());
        const T* qp = reinterpret_cast<const T*>(qc.data_ptr());
        const T* kp = reinterpret_cast<const T*>(kc.data_ptr());
        const T* vp = reinterpret_cast<const T*>(vc.data_ptr());
        T* op = reinterpret_cast<T*>(out.data_ptr());
        float* ap = need_saved ? attn.data_ptr<float>() : nullptr;
        if (P == 8) {
            particle_repel_attn_fwd_fixed_kernel<T, 8><<<(int)N, CTA_THREADS, smem_bytes, stream>>>(
                hp, qp, kp, vp, op, ap, (int)R, (int)(D / 4), (float)scale, need_saved
            );
        } else if (P == 4) {
            particle_repel_attn_fwd_fixed_kernel<T, 4><<<(int)N, CTA_THREADS, smem_bytes, stream>>>(
                hp, qp, kp, vp, op, ap, (int)R, (int)(D / 4), (float)scale, need_saved
            );
        } else if (P == 2) {
            particle_repel_attn_fwd_fixed_kernel<T, 2><<<(int)N, CTA_THREADS, smem_bytes, stream>>>(
                hp, qp, kp, vp, op, ap, (int)R, (int)(D / 4), (float)scale, need_saved
            );
        } else {
            TORCH_CHECK(false, "particle_repel_attn_fwd supports P in {2, 4, 8}");
        }
    };
    if (hc.scalar_type() == torch::kBFloat16) launch(__nv_bfloat16{});
    else launch(float{});
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out, attn};
}

std::vector<torch::Tensor> particle_repel_attn_bwd(
    torch::Tensor q_r, torch::Tensor k_r, torch::Tensor v_r, torch::Tensor attn, torch::Tensor d_out, double scale
) {
    const int64_t N = v_r.size(0), P = v_r.size(1), D = v_r.size(2), R = q_r.size(2);
    auto qc = q_r.contiguous(), kc = k_r.contiguous(), vc = v_r.contiguous();
    auto ac = attn.contiguous(), dyc = d_out.contiguous();
    auto d_q = torch::empty_like(qc), d_k = torch::empty_like(kc), d_v = torch::empty_like(vc);
    if (N == 0) return {d_q, d_k, d_v};

    const size_t smem_bytes = (size_t)(2 * P * R + (2 + CTA_WARPS) * P * P) * sizeof(float);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto launch = [&](auto tag) {
        using T = decltype(tag);
        const T* qp = reinterpret_cast<const T*>(qc.data_ptr());
        const T* kp = reinterpret_cast<const T*>(kc.data_ptr());
        const T* vp = reinterpret_cast<const T*>(vc.data_ptr());
        const T* dyp = reinterpret_cast<const T*>(dyc.data_ptr());
        T* dqp = reinterpret_cast<T*>(d_q.data_ptr());
        T* dkp = reinterpret_cast<T*>(d_k.data_ptr());
        T* dvp = reinterpret_cast<T*>(d_v.data_ptr());
        if (P == 8) {
            particle_repel_attn_bwd_fixed_kernel<T, 8><<<(int)N, CTA_THREADS, smem_bytes, stream>>>(
                qp, kp, vp, ac.data_ptr<float>(), dyp, dqp, dkp, dvp, (int)R, (int)(D / 4), (float)scale
            );
        } else if (P == 4) {
            particle_repel_attn_bwd_fixed_kernel<T, 4><<<(int)N, CTA_THREADS, smem_bytes, stream>>>(
                qp, kp, vp, ac.data_ptr<float>(), dyp, dqp, dkp, dvp, (int)R, (int)(D / 4), (float)scale
            );
        } else if (P == 2) {
            particle_repel_attn_bwd_fixed_kernel<T, 2><<<(int)N, CTA_THREADS, smem_bytes, stream>>>(
                qp, kp, vp, ac.data_ptr<float>(), dyp, dqp, dkp, dvp, (int)R, (int)(D / 4), (float)scale
            );
        } else {
            TORCH_CHECK(false, "particle_repel_attn_bwd supports P in {2, 4, 8}");
        }
    };
    if (vc.scalar_type() == torch::kBFloat16) launch(__nv_bfloat16{});
    else launch(float{});
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {d_q, d_k, d_v};
}

torch::Tensor swiglu_fwd(torch::Tensor gate, torch::Tensor up) {
    auto gc = gate.contiguous(), uc = up.contiguous();
    auto out = torch::empty_like(gc);
    const size_t N = (size_t)gc.numel();
    if (N == 0) return out;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (gc.scalar_type() == torch::kBFloat16 && N % 8 == 0) {
        const size_t N8 = N / 8;
        swiglu_fwd_bf16_vec8_kernel<<<(int)((N8 + BLOCK_THREADS - 1) / BLOCK_THREADS), BLOCK_THREADS, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(gc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(uc.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), N8
        );
    } else if (N % 4 == 0) {
        const size_t N4 = N / 4;
        const int grid = (int)((N4 + BLOCK_THREADS - 1) / BLOCK_THREADS);
        if (gc.scalar_type() == torch::kBFloat16) {
            swiglu_fwd_vec4_kernel<__nv_bfloat16><<<grid, BLOCK_THREADS, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(gc.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(uc.data_ptr<at::BFloat16>()),
                reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), N4
            );
        } else {
            swiglu_fwd_vec4_kernel<float><<<grid, BLOCK_THREADS, 0, stream>>>(gc.data_ptr<float>(), uc.data_ptr<float>(), out.data_ptr<float>(), N4);
        }
    } else {
        const int grid = (int)((N + BLOCK_THREADS - 1) / BLOCK_THREADS);
        if (gc.scalar_type() == torch::kBFloat16) {
            swiglu_fwd_scalar_kernel<__nv_bfloat16><<<grid, BLOCK_THREADS, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(gc.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(uc.data_ptr<at::BFloat16>()),
                reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), N
            );
        } else {
            swiglu_fwd_scalar_kernel<float><<<grid, BLOCK_THREADS, 0, stream>>>(gc.data_ptr<float>(), uc.data_ptr<float>(), out.data_ptr<float>(), N);
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::vector<torch::Tensor> swiglu_bwd(torch::Tensor gate, torch::Tensor up, torch::Tensor d_out) {
    auto gc = gate.contiguous(), uc = up.contiguous(), doc = d_out.contiguous();
    auto d_gate = torch::empty_like(gc), d_up = torch::empty_like(uc);
    const size_t N = (size_t)gc.numel();
    if (N == 0) return {d_gate, d_up};
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (gc.scalar_type() == torch::kBFloat16 && N % 8 == 0) {
        const size_t N8 = N / 8;
        swiglu_bwd_bf16_vec8_kernel<<<(int)((N8 + BLOCK_THREADS - 1) / BLOCK_THREADS), BLOCK_THREADS, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(gc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(uc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(doc.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(d_gate.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(d_up.data_ptr<at::BFloat16>()), N8
        );
    } else if (N % 4 == 0) {
        const size_t N4 = N / 4;
        const int grid = (int)((N4 + BLOCK_THREADS - 1) / BLOCK_THREADS);
        if (gc.scalar_type() == torch::kBFloat16) {
            swiglu_bwd_vec4_kernel<__nv_bfloat16><<<grid, BLOCK_THREADS, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(gc.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(uc.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(doc.data_ptr<at::BFloat16>()),
                reinterpret_cast<__nv_bfloat16*>(d_gate.data_ptr<at::BFloat16>()),
                reinterpret_cast<__nv_bfloat16*>(d_up.data_ptr<at::BFloat16>()), N4
            );
        } else {
            swiglu_bwd_vec4_kernel<float><<<grid, BLOCK_THREADS, 0, stream>>>(
                gc.data_ptr<float>(), uc.data_ptr<float>(), doc.data_ptr<float>(), d_gate.data_ptr<float>(), d_up.data_ptr<float>(), N4
            );
        }
    } else {
        const int grid = (int)((N + BLOCK_THREADS - 1) / BLOCK_THREADS);
        if (gc.scalar_type() == torch::kBFloat16) {
            swiglu_bwd_scalar_kernel<__nv_bfloat16><<<grid, BLOCK_THREADS, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(gc.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(uc.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(doc.data_ptr<at::BFloat16>()),
                reinterpret_cast<__nv_bfloat16*>(d_gate.data_ptr<at::BFloat16>()),
                reinterpret_cast<__nv_bfloat16*>(d_up.data_ptr<at::BFloat16>()), N
            );
        } else {
            swiglu_bwd_scalar_kernel<float><<<grid, BLOCK_THREADS, 0, stream>>>(
                gc.data_ptr<float>(), uc.data_ptr<float>(), doc.data_ptr<float>(), d_gate.data_ptr<float>(), d_up.data_ptr<float>(), N
            );
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {d_gate, d_up};
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("qnorm_partial_rope_pack_fwd", &qnorm_partial_rope_pack_fwd, "Fused Q-norm + partial RoPE + [B*P,H,T,D] pack fwd");
    m.def("qnorm_partial_rope_pack_bwd", &qnorm_partial_rope_pack_bwd, "Fused Q-norm + partial RoPE + [B*P,H,T,D] pack bwd");
    m.def("rms_free_fwd", &rms_free_fwd, "Vectorized parameter-free RMSNorm fwd");
    m.def("rms_free_bwd", &rms_free_bwd, "Vectorized parameter-free RMSNorm bwd");
    m.def("convex_anchor_blend_fwd", &convex_anchor_blend_fwd, "Broadcasted convex anchor blend fwd");
    m.def("convex_anchor_blend_bwd", &convex_anchor_blend_bwd, "Broadcasted convex anchor blend bwd");
    m.def("smc_tournament_fork_fwd", &smc_tournament_fork_fwd, "Fused sequential STE top-(P/2) tournament + fork fwd");
    m.def("smc_tournament_fork_bwd", &smc_tournament_fork_bwd, "Fused sequential STE top-(P/2) tournament + fork bwd");
    m.def("particle_repel_attn_fwd", &particle_repel_attn_fwd, "Fused P-particle peer repulsion attention fwd");
    m.def("particle_repel_attn_bwd", &particle_repel_attn_bwd, "Fused P-particle peer repulsion attention bwd");
}
