// Blackwell (sm_120) Custom CUDA Kernels for Chameleon-38M Continuous-Depth Chebyshev Network:
//
//   1. `chameleon_cheb_synth`:
//        Single-pass vectorized Chebyshev basis synthesis `W_out[l] = sum_k c[l, k] * W_basis[k]`
//        directly from FP32 master basis weights to BF16/FP32 across all `L` virtual layers at once
//        (1x basis read instead of Lx + cast), with zero-atomic deterministic backward.
//   2. `chameleon_mhc_prep`:
//        Fuses `parameter_free_rms(lanes)` + `h_bar = lanes.mean(-2)` + `parameter_free_rms(h_bar - h_sync)`
//        into a single per-token CTA pass (forward + exact zero-atomic backward).
//   3. `chameleon_lane_combine_rmsnorm`:
//        Fuses `u_a = sum_k alpha_k * lanes_k` + `RMSNorm(u_a, weight)` into one pass
//        with deterministic 2-stage zero-atomic `d_weight` reduction.
//   4. `chameleon_qnorm_partial_rope`:
//        Fuses `PerHeadRMSNorm(q, weight)` + `apply_partial_rope_single(q, cos, sin, rotary_dim)`
//        at 1 warp per `(b, h, t)` head vector (zero cross-lane RoPE shuffles) + deterministic bwd.
//   5. `chameleon_swiglu`:
//        Vectorized 128-bit (`uint4`/`float4`) fused `silu(gate) * up` forward + backward.
//   6. `chameleon_ode_lerp`:
//        Vectorized 128-bit fused `(1 - dt) * a + dt * b` with ZERO saved activations in backward.
//   7. `chameleon_ortho_loss`:
//        Single-pass Gram reduction + exact analytical `M @ W` backward (zero normalized copy,
//        zero global atomics).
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
constexpr int WARPS_PER_BLOCK = BLOCK_THREADS / 32;  // 8
constexpr int MAX_K = 16;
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

// Generic 2nd-stage deterministic column reduction: partial [num_blocks, cols] -> out [cols]
__global__ void reduce_2d_cols_kernel(
    const float* __restrict__ partial,
    float* __restrict__ out,
    int num_blocks,
    int cols
) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= cols) return;
    float acc = 0.0f;
    for (int b = 0; b < num_blocks; ++b) {
        acc += partial[(size_t)b * cols + col];
    }
    out[col] = acc;
}

// ============================================================================
// Op 1: chameleon_cheb_synth (Forward + Zero-Atomic Deterministic Backward)
// ============================================================================

template <typename InT, typename OutT>
__global__ void cheb_synth_fwd_vec4_kernel(
    const float* __restrict__ coeffs,   // [L, K]
    const InT* __restrict__ w_basis,    // [K, M]
    OutT* __restrict__ w_out,           // [L, M]
    int L, int K, size_t M4
) {
    extern __shared__ float c_smem[];
    const int lk = L * K;
    for (int i = threadIdx.x; i < lk; i += blockDim.x) {
        c_smem[i] = coeffs[i];
    }
    __syncthreads();

    const size_t idx4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx4 >= M4) return;

    float4 wb[MAX_K];
    for (int k = 0; k < K; ++k) {
        wb[k] = load4(w_basis + (size_t)k * (M4 * 4), idx4);
    }

    for (int l = 0; l < L; ++l) {
        const float* cl = c_smem + l * K;
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int k = 0; k < K; ++k) {
            const float ck = cl[k];
            acc.x = fmaf(ck, wb[k].x, acc.x);
            acc.y = fmaf(ck, wb[k].y, acc.y);
            acc.z = fmaf(ck, wb[k].z, acc.z);
            acc.w = fmaf(ck, wb[k].w, acc.w);
        }
        store4(w_out + (size_t)l * (M4 * 4), idx4, acc);
    }
}

template <typename InT, typename OutT>
__global__ void cheb_synth_fwd_scalar_kernel(
    const float* __restrict__ coeffs,   // [L, K]
    const InT* __restrict__ w_basis,    // [K, M]
    OutT* __restrict__ w_out,           // [L, M]
    int L, int K, size_t M
) {
    extern __shared__ float c_smem[];
    const int lk = L * K;
    for (int i = threadIdx.x; i < lk; i += blockDim.x) {
        c_smem[i] = coeffs[i];
    }
    __syncthreads();

    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M) return;

    float wb[MAX_K];
    for (int k = 0; k < K; ++k) {
        wb[k] = load_val(w_basis, (size_t)k * M + idx);
    }

    for (int l = 0; l < L; ++l) {
        const float* cl = c_smem + l * K;
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
            acc = fmaf(cl[k], wb[k], acc);
        }
        store_val(w_out, (size_t)l * M + idx, acc);
    }
}

template <typename InT, typename GradT>
__global__ void cheb_synth_bwd_vec4_kernel(
    const GradT* __restrict__ d_w_out,   // [L, M]
    const float* __restrict__ coeffs,    // [L, K]
    const InT* __restrict__ w_basis,     // [K, M]
    InT* __restrict__ d_w_basis,         // [K, M]
    float* __restrict__ partial_dc,      // [gridDim.x, L*K]
    int L, int K, size_t M4,
    bool need_dc, bool need_dw
) {
    extern __shared__ float smem[];
    const int lk = L * K;
    float* c_smem = smem;                                 // [L*K]
    float* warp_dc = smem + lk;                           // [WARPS_PER_BLOCK * L*K]

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    for (int i = tid; i < lk; i += blockDim.x) {
        c_smem[i] = coeffs[i];
    }
    if (need_dc) {
        for (int i = tid; i < WARPS_PER_BLOCK * lk; i += blockDim.x) {
            warp_dc[i] = 0.0f;
        }
    }
    __syncthreads();

    const size_t stride = (size_t)gridDim.x * blockDim.x;
    const size_t start = (size_t)blockIdx.x * blockDim.x + tid;
    const size_t M = M4 * 4;

    // Loop over full warp tiles so __shfl_down_sync stays uniform across all 32 lanes
    const size_t tile_step = stride;
    const size_t total_iters = (M4 + tile_step - 1) / tile_step;
    for (size_t it = 0; it < total_iters; ++it) {
        const size_t idx4 = start + it * tile_step;
        const bool active = idx4 < M4;

        float4 wb[MAX_K];
        float4 dwb[MAX_K];
        if (need_dc && active) {
            for (int k = 0; k < K; ++k) {
                wb[k] = load4(w_basis + (size_t)k * M, idx4);
            }
        }
        if (need_dw) {
            for (int k = 0; k < K; ++k) {
                dwb[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }

        for (int l = 0; l < L; ++l) {
            float4 dwl = active ? load4(d_w_out + (size_t)l * M, idx4)
                                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const float* cl = c_smem + l * K;
            if (need_dw && active) {
                for (int k = 0; k < K; ++k) {
                    const float ck = cl[k];
                    dwb[k].x = fmaf(ck, dwl.x, dwb[k].x);
                    dwb[k].y = fmaf(ck, dwl.y, dwb[k].y);
                    dwb[k].z = fmaf(ck, dwl.z, dwb[k].z);
                    dwb[k].w = fmaf(ck, dwl.w, dwb[k].w);
                }
            }
            if (need_dc) {
                for (int k = 0; k < K; ++k) {
                    float prod = 0.0f;
                    if (active) {
                        prod = dwl.x * wb[k].x + dwl.y * wb[k].y + dwl.z * wb[k].z + dwl.w * wb[k].w;
                    }
                    float wsum = warp_reduce_sum(prod);
                    if (lane == 0) {
                        warp_dc[warp_id * lk + l * K + k] += wsum;
                    }
                }
            }
        }

        if (need_dw && active) {
            for (int k = 0; k < K; ++k) {
                store4(d_w_basis + (size_t)k * M, idx4, dwb[k]);
            }
        }
    }

    if (need_dc) {
        __syncthreads();
        for (int i = tid; i < lk; i += blockDim.x) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < WARPS_PER_BLOCK; ++w) {
                tot += warp_dc[w * lk + i];
            }
            partial_dc[(size_t)blockIdx.x * lk + i] = tot;
        }
    }
}

template <typename InT, typename GradT>
__global__ void cheb_synth_bwd_scalar_kernel(
    const GradT* __restrict__ d_w_out,   // [L, M]
    const float* __restrict__ coeffs,    // [L, K]
    const InT* __restrict__ w_basis,     // [K, M]
    InT* __restrict__ d_w_basis,         // [K, M]
    float* __restrict__ partial_dc,      // [gridDim.x, L*K]
    int L, int K, size_t M,
    bool need_dc, bool need_dw
) {
    extern __shared__ float smem[];
    const int lk = L * K;
    float* c_smem = smem;
    float* warp_dc = smem + lk;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    for (int i = tid; i < lk; i += blockDim.x) {
        c_smem[i] = coeffs[i];
    }
    if (need_dc) {
        for (int i = tid; i < WARPS_PER_BLOCK * lk; i += blockDim.x) {
            warp_dc[i] = 0.0f;
        }
    }
    __syncthreads();

    const size_t stride = (size_t)gridDim.x * blockDim.x;
    const size_t start = (size_t)blockIdx.x * blockDim.x + tid;
    const size_t total_iters = (M + stride - 1) / stride;

    for (size_t it = 0; it < total_iters; ++it) {
        const size_t idx = start + it * stride;
        const bool active = idx < M;

        float wb[MAX_K];
        float dwb[MAX_K];
        if (need_dc && active) {
            for (int k = 0; k < K; ++k) {
                wb[k] = load_val(w_basis, (size_t)k * M + idx);
            }
        }
        if (need_dw) {
            for (int k = 0; k < K; ++k) dwb[k] = 0.0f;
        }

        for (int l = 0; l < L; ++l) {
            const float dwl = active ? load_val(d_w_out, (size_t)l * M + idx) : 0.0f;
            const float* cl = c_smem + l * K;
            if (need_dw && active) {
                for (int k = 0; k < K; ++k) {
                    dwb[k] = fmaf(cl[k], dwl, dwb[k]);
                }
            }
            if (need_dc) {
                for (int k = 0; k < K; ++k) {
                    float prod = active ? (dwl * wb[k]) : 0.0f;
                    float wsum = warp_reduce_sum(prod);
                    if (lane == 0) {
                        warp_dc[warp_id * lk + l * K + k] += wsum;
                    }
                }
            }
        }

        if (need_dw && active) {
            for (int k = 0; k < K; ++k) {
                store_val(d_w_basis, (size_t)k * M + idx, dwb[k]);
            }
        }
    }

    if (need_dc) {
        __syncthreads();
        for (int i = tid; i < lk; i += blockDim.x) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < WARPS_PER_BLOCK; ++w) {
                tot += warp_dc[w * lk + i];
            }
            partial_dc[(size_t)blockIdx.x * lk + i] = tot;
        }
    }
}

// ============================================================================
// Op 2: chameleon_mhc_prep (Forward + Exact Zero-Atomic Backward)
// ============================================================================

template <typename T>
__global__ void mhc_prep_fwd_kernel(
    const T* __restrict__ lanes,        // [N, 4, D]
    const T* __restrict__ h_sync,       // [N, D]
    T* __restrict__ rms_lanes,          // [N, 4, D]
    T* __restrict__ rms_delta,          // [N, D]
    float* __restrict__ rstd_lanes,     // [N, 4]
    float* __restrict__ rstd_delta,     // [N]
    int D,
    float eps,
    bool need_saved
) {
    const int n = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const size_t base4 = (size_t)n * 4 * D;
    const size_t base1 = (size_t)n * D;

    // Cache up to 4 iterations per thread (supports D <= 1024 in registers with single HBM read)
    float l0_r[4], l1_r[4], l2_r[4], l3_r[4], del_r[4];
    float sq0 = 0.0f, sq1 = 0.0f, sq2 = 0.0f, sq3 = 0.0f, sqd = 0.0f;

    int it = 0;
    for (int d = tid; d < D; d += BLOCK_THREADS, ++it) {
        const float v0 = load_val(lanes, base4 + (size_t)0 * D + d);
        const float v1 = load_val(lanes, base4 + (size_t)1 * D + d);
        const float v2 = load_val(lanes, base4 + (size_t)2 * D + d);
        const float v3 = load_val(lanes, base4 + (size_t)3 * D + d);
        const float hs = load_val(h_sync, base1 + d);
        const float del = 0.25f * (v0 + v1 + v2 + v3) - hs;

        sq0 += v0 * v0;
        sq1 += v1 * v1;
        sq2 += v2 * v2;
        sq3 += v3 * v3;
        sqd += del * del;

        if (it < 4) {
            l0_r[it] = v0; l1_r[it] = v1; l2_r[it] = v2; l3_r[it] = v3; del_r[it] = del;
        }
    }

    __shared__ float smem[5][WARPS_PER_BLOCK];
    __shared__ float rstd_s[5];
    float vals[5] = {sq0, sq1, sq2, sq3, sqd};
    #pragma unroll
    for (int i = 0; i < 5; ++i) {
        float ws = warp_reduce_sum(vals[i]);
        if (lane == 0) smem[i][warp_id] = ws;
    }
    __syncthreads();

    if (tid < 5) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < WARPS_PER_BLOCK; ++w) tot += smem[tid][w];
        float inv = rsqrtf(tot / (float)D + eps);
        rstd_s[tid] = inv;
        if (need_saved) {
            if (tid < 4) rstd_lanes[(size_t)n * 4 + tid] = inv;
            else rstd_delta[n] = inv;
        }
    }
    __syncthreads();

    const float r0 = rstd_s[0], r1 = rstd_s[1], r2 = rstd_s[2], r3 = rstd_s[3], rd = rstd_s[4];
    it = 0;
    for (int d = tid; d < D; d += BLOCK_THREADS, ++it) {
        float v0, v1, v2, v3, del;
        if (it < 4) {
            v0 = l0_r[it]; v1 = l1_r[it]; v2 = l2_r[it]; v3 = l3_r[it]; del = del_r[it];
        } else {
            v0 = load_val(lanes, base4 + (size_t)0 * D + d);
            v1 = load_val(lanes, base4 + (size_t)1 * D + d);
            v2 = load_val(lanes, base4 + (size_t)2 * D + d);
            v3 = load_val(lanes, base4 + (size_t)3 * D + d);
            del = 0.25f * (v0 + v1 + v2 + v3) - load_val(h_sync, base1 + d);
        }
        store_val(rms_lanes, base4 + (size_t)0 * D + d, v0 * r0);
        store_val(rms_lanes, base4 + (size_t)1 * D + d, v1 * r1);
        store_val(rms_lanes, base4 + (size_t)2 * D + d, v2 * r2);
        store_val(rms_lanes, base4 + (size_t)3 * D + d, v3 * r3);
        store_val(rms_delta, base1 + d, del * rd);
    }
}

template <typename T>
__global__ void mhc_prep_bwd_kernel(
    const T* __restrict__ lanes,        // [N, 4, D]
    const T* __restrict__ h_sync,       // [N, D]
    const float* __restrict__ rstd_lanes, // [N, 4]
    const float* __restrict__ rstd_delta, // [N]
    const T* __restrict__ d_rms_lanes,  // [N, 4, D]
    const T* __restrict__ d_rms_delta,  // [N, D]
    T* __restrict__ d_lanes,            // [N, 4, D]
    T* __restrict__ d_h_sync,           // [N, D]
    int D
) {
    const int n = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const size_t base4 = (size_t)n * 4 * D;
    const size_t base1 = (size_t)n * D;

    const float r0 = rstd_lanes[(size_t)n * 4 + 0];
    const float r1 = rstd_lanes[(size_t)n * 4 + 1];
    const float r2 = rstd_lanes[(size_t)n * 4 + 2];
    const float r3 = rstd_lanes[(size_t)n * 4 + 3];
    const float rd = rstd_delta[n];

    float l0_r[4], l1_r[4], l2_r[4], l3_r[4], del_r[4];
    float g0_r[4], g1_r[4], g2_r[4], g3_r[4], gd_r[4];
    float dot0 = 0.0f, dot1 = 0.0f, dot2 = 0.0f, dot3 = 0.0f, dotd = 0.0f;

    int it = 0;
    for (int d = tid; d < D; d += BLOCK_THREADS, ++it) {
        const float v0 = load_val(lanes, base4 + (size_t)0 * D + d);
        const float v1 = load_val(lanes, base4 + (size_t)1 * D + d);
        const float v2 = load_val(lanes, base4 + (size_t)2 * D + d);
        const float v3 = load_val(lanes, base4 + (size_t)3 * D + d);
        const float hs = load_val(h_sync, base1 + d);
        const float del = 0.25f * (v0 + v1 + v2 + v3) - hs;

        const float g0 = load_val(d_rms_lanes, base4 + (size_t)0 * D + d);
        const float g1 = load_val(d_rms_lanes, base4 + (size_t)1 * D + d);
        const float g2 = load_val(d_rms_lanes, base4 + (size_t)2 * D + d);
        const float g3 = load_val(d_rms_lanes, base4 + (size_t)3 * D + d);
        const float gd = load_val(d_rms_delta, base1 + d);

        dot0 += g0 * v0;
        dot1 += g1 * v1;
        dot2 += g2 * v2;
        dot3 += g3 * v3;
        dotd += gd * del;

        if (it < 4) {
            l0_r[it] = v0; l1_r[it] = v1; l2_r[it] = v2; l3_r[it] = v3; del_r[it] = del;
            g0_r[it] = g0; g1_r[it] = g1; g2_r[it] = g2; g3_r[it] = g3; gd_r[it] = gd;
        }
    }

    __shared__ float smem[5][WARPS_PER_BLOCK];
    __shared__ float sc_s[5];
    float vals[5] = {dot0, dot1, dot2, dot3, dotd};
    #pragma unroll
    for (int i = 0; i < 5; ++i) {
        float ws = warp_reduce_sum(vals[i]);
        if (lane == 0) smem[i][warp_id] = ws;
    }
    __syncthreads();

    if (tid < 5) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < WARPS_PER_BLOCK; ++w) tot += smem[tid][w];
        const float r = (tid == 0) ? r0 : (tid == 1) ? r1 : (tid == 2) ? r2 : (tid == 3) ? r3 : rd;
        sc_s[tid] = (r * r / (float)D) * tot;
    }
    __syncthreads();

    const float s0 = sc_s[0], s1 = sc_s[1], s2 = sc_s[2], s3 = sc_s[3], sd = sc_s[4];
    it = 0;
    for (int d = tid; d < D; d += BLOCK_THREADS, ++it) {
        float v0, v1, v2, v3, del, g0, g1, g2, g3, gd;
        if (it < 4) {
            v0 = l0_r[it]; v1 = l1_r[it]; v2 = l2_r[it]; v3 = l3_r[it]; del = del_r[it];
            g0 = g0_r[it]; g1 = g1_r[it]; g2 = g2_r[it]; g3 = g3_r[it]; gd = gd_r[it];
        } else {
            v0 = load_val(lanes, base4 + (size_t)0 * D + d);
            v1 = load_val(lanes, base4 + (size_t)1 * D + d);
            v2 = load_val(lanes, base4 + (size_t)2 * D + d);
            v3 = load_val(lanes, base4 + (size_t)3 * D + d);
            del = 0.25f * (v0 + v1 + v2 + v3) - load_val(h_sync, base1 + d);
            g0 = load_val(d_rms_lanes, base4 + (size_t)0 * D + d);
            g1 = load_val(d_rms_lanes, base4 + (size_t)1 * D + d);
            g2 = load_val(d_rms_lanes, base4 + (size_t)2 * D + d);
            g3 = load_val(d_rms_lanes, base4 + (size_t)3 * D + d);
            gd = load_val(d_rms_delta, base1 + d);
        }
        const float d_del = rd * (gd - sd * del);
        const float q_del = 0.25f * d_del;
        store_val(d_h_sync, base1 + d, -d_del);
        store_val(d_lanes, base4 + (size_t)0 * D + d, r0 * (g0 - s0 * v0) + q_del);
        store_val(d_lanes, base4 + (size_t)1 * D + d, r1 * (g1 - s1 * v1) + q_del);
        store_val(d_lanes, base4 + (size_t)2 * D + d, r2 * (g2 - s2 * v2) + q_del);
        store_val(d_lanes, base4 + (size_t)3 * D + d, r3 * (g3 - s3 * v3) + q_del);
    }
}

// ============================================================================
// Op 3: chameleon_lane_combine_rmsnorm (Forward + Zero-Atomic Deterministic Bwd)
// ============================================================================

template <typename T>
__global__ void lane_combine_rmsnorm_fwd_kernel(
    const T* __restrict__ lanes,       // [N, 4, D]
    const float* __restrict__ alpha,   // [N, 4]
    const float* __restrict__ weight,  // [D]
    T* __restrict__ z_out,             // [N, D]
    float* __restrict__ rstd_out,      // [N]
    int D,
    float eps,
    bool need_saved
) {
    const int n = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const float a0 = alpha[(size_t)n * 4 + 0];
    const float a1 = alpha[(size_t)n * 4 + 1];
    const float a2 = alpha[(size_t)n * 4 + 2];
    const float a3 = alpha[(size_t)n * 4 + 3];

    const size_t base4 = (size_t)n * 4 * D;
    const size_t base1 = (size_t)n * D;

    float u_r[4];
    float sq = 0.0f;
    int it = 0;
    for (int d = tid; d < D; d += BLOCK_THREADS, ++it) {
        const float u =
            a0 * load_val(lanes, base4 + (size_t)0 * D + d) +
            a1 * load_val(lanes, base4 + (size_t)1 * D + d) +
            a2 * load_val(lanes, base4 + (size_t)2 * D + d) +
            a3 * load_val(lanes, base4 + (size_t)3 * D + d);
        sq += u * u;
        if (it < 4) u_r[it] = u;
    }

    __shared__ float smem[WARPS_PER_BLOCK];
    __shared__ float rstd_s;
    float ws = warp_reduce_sum(sq);
    if (lane == 0) smem[warp_id] = ws;
    __syncthreads();

    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < WARPS_PER_BLOCK; ++w) tot += smem[w];
        rstd_s = rsqrtf(tot / (float)D + eps);
        if (need_saved) rstd_out[n] = rstd_s;
    }
    __syncthreads();

    const float rstd = rstd_s;
    it = 0;
    for (int d = tid; d < D; d += BLOCK_THREADS, ++it) {
        const float u = (it < 4)
            ? u_r[it]
            : (a0 * load_val(lanes, base4 + (size_t)0 * D + d) +
               a1 * load_val(lanes, base4 + (size_t)1 * D + d) +
               a2 * load_val(lanes, base4 + (size_t)2 * D + d) +
               a3 * load_val(lanes, base4 + (size_t)3 * D + d));
        store_val(z_out, base1 + d, u * rstd * weight[d]);
    }
}

template <typename T>
__global__ void lane_combine_rmsnorm_bwd_kernel(
    const T* __restrict__ lanes,       // [N, 4, D]
    const float* __restrict__ alpha,   // [N, 4]
    const float* __restrict__ weight,  // [D]
    const float* __restrict__ rstd_in, // [N]
    const T* __restrict__ d_z_out,     // [N, D]
    T* __restrict__ d_lanes,           // [N, 4, D]
    float* __restrict__ d_alpha,       // [N, 4]
    float* __restrict__ partial_dw,    // [gridDim.x, D]
    int N, int D
) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    float dw_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float w_reg[4];
    int it_w = 0;
    for (int d = tid; d < D; d += BLOCK_THREADS, ++it_w) {
        if (it_w < 4) w_reg[it_w] = weight[d];
    }

    __shared__ float smem[4][WARPS_PER_BLOCK];
    __shared__ float scale_s;

    for (int n = blockIdx.x; n < N; n += gridDim.x) {
        const float a0 = alpha[(size_t)n * 4 + 0];
        const float a1 = alpha[(size_t)n * 4 + 1];
        const float a2 = alpha[(size_t)n * 4 + 2];
        const float a3 = alpha[(size_t)n * 4 + 3];
        const float rstd = rstd_in[n];
        const size_t base4 = (size_t)n * 4 * D;
        const size_t base1 = (size_t)n * D;

        float l0_r[4], l1_r[4], l2_r[4], l3_r[4], u_r[4], gw_r[4];
        float dot = 0.0f;
        int it = 0;
        for (int d = tid; d < D; d += BLOCK_THREADS, ++it) {
            const float v0 = load_val(lanes, base4 + (size_t)0 * D + d);
            const float v1 = load_val(lanes, base4 + (size_t)1 * D + d);
            const float v2 = load_val(lanes, base4 + (size_t)2 * D + d);
            const float v3 = load_val(lanes, base4 + (size_t)3 * D + d);
            const float u = a0 * v0 + a1 * v1 + a2 * v2 + a3 * v3;
            const float dz = load_val(d_z_out, base1 + d);
            const float w = (it < 4) ? w_reg[it] : weight[d];
            const float gw = dz * w;
            dot += gw * u;
            if (it < 4) {
                l0_r[it] = v0; l1_r[it] = v1; l2_r[it] = v2; l3_r[it] = v3;
                u_r[it] = u; gw_r[it] = gw;
                dw_acc[it] += dz * u * rstd;
            }
        }

        float wdot = warp_reduce_sum(dot);
        if (lane == 0) smem[0][warp_id] = wdot;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < WARPS_PER_BLOCK; ++w) tot += smem[0][w];
            scale_s = (rstd * rstd / (float)D) * tot;
        }
        __syncthreads();

        const float scale = scale_s;
        float da0 = 0.0f, da1 = 0.0f, da2 = 0.0f, da3 = 0.0f;
        it = 0;
        for (int d = tid; d < D; d += BLOCK_THREADS, ++it) {
            const float du = rstd * (gw_r[it] - scale * u_r[it]);
            store_val(d_lanes, base4 + (size_t)0 * D + d, a0 * du);
            store_val(d_lanes, base4 + (size_t)1 * D + d, a1 * du);
            store_val(d_lanes, base4 + (size_t)2 * D + d, a2 * du);
            store_val(d_lanes, base4 + (size_t)3 * D + d, a3 * du);
            da0 += du * l0_r[it];
            da1 += du * l1_r[it];
            da2 += du * l2_r[it];
            da3 += du * l3_r[it];
        }

        float das[4] = {da0, da1, da2, da3};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float ws = warp_reduce_sum(das[k]);
            if (lane == 0) smem[k][warp_id] = ws;
        }
        __syncthreads();
        if (tid < 4) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < WARPS_PER_BLOCK; ++w) tot += smem[tid][w];
            d_alpha[(size_t)n * 4 + tid] = tot;
        }
        __syncthreads();
    }

    int it = 0;
    for (int d = tid; d < D; d += BLOCK_THREADS, ++it) {
        if (it < 4) {
            partial_dw[(size_t)blockIdx.x * D + d] = dw_acc[it];
        }
    }
}

// ============================================================================
// Op 4: chameleon_qnorm_partial_rope (1 Warp per (b, h, t) Head Vector)
// ============================================================================

template <typename T>
__global__ void qnorm_partial_rope_fwd_kernel(
    const T* __restrict__ q,          // [B*H*T, D]
    const float* __restrict__ weight, // [D]
    const float* __restrict__ cos_t,  // [T, half_rot]
    const float* __restrict__ sin_t,  // [T, half_rot]
    T* __restrict__ q_out,            // [B*H*T, D]
    float* __restrict__ rstd_out,     // [B*H*T]
    int total_rows, int T_len, int D, int rotary_dim,
    float eps,
    bool need_saved
) {
    const int warp_global = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (warp_global >= total_rows) return;

    const int lane = threadIdx.x & 31;
    const int t = warp_global % T_len;
    const int half_d = D >> 1;
    const int half_rot = rotary_dim >> 1;
    const size_t row_base = (size_t)warp_global * D;

    float x1_r[4], x2_r[4];
    float sq = 0.0f;
    int it = 0;
    for (int p = lane; p < half_d; p += 32, ++it) {
        const float x1 = load_val(q, row_base + 2 * p);
        const float x2 = load_val(q, row_base + 2 * p + 1);
        sq += x1 * x1 + x2 * x2;
        if (it < 4) {
            x1_r[it] = x1;
            x2_r[it] = x2;
        }
    }
    sq = warp_allreduce_sum(sq);
    const float rstd = rsqrtf(sq / (float)D + eps);
    if (need_saved && lane == 0) {
        rstd_out[warp_global] = rstd;
    }

    it = 0;
    for (int p = lane; p < half_d; p += 32, ++it) {
        const float x1 = (it < 4) ? x1_r[it] : load_val(q, row_base + 2 * p);
        const float x2 = (it < 4) ? x2_r[it] : load_val(q, row_base + 2 * p + 1);
        const float y1 = x1 * rstd * weight[2 * p];
        const float y2 = x2 * rstd * weight[2 * p + 1];
        float o1 = y1, o2 = y2;
        if (p < half_rot) {
            const float c = cos_t[(size_t)t * half_rot + p];
            const float s = sin_t[(size_t)t * half_rot + p];
            o1 = y1 * c - y2 * s;
            o2 = y1 * s + y2 * c;
        }
        store_val(q_out, row_base + 2 * p, o1);
        store_val(q_out, row_base + 2 * p + 1, o2);
    }
}

template <typename T>
__global__ void qnorm_partial_rope_bwd_kernel(
    const T* __restrict__ q,          // [total_rows, D]
    const float* __restrict__ weight, // [D]
    const float* __restrict__ cos_t,  // [T, half_rot]
    const float* __restrict__ sin_t,  // [T, half_rot]
    const float* __restrict__ rstd_in,// [total_rows]
    const T* __restrict__ d_q_out,    // [total_rows, D]
    T* __restrict__ d_q,              // [total_rows, D]
    float* __restrict__ partial_dw,   // [gridDim.x, D]
    int total_rows, int T_len, int D, int rotary_dim
) {
    // 4 warps/CTA (128 threads), supports D <= 256 (4 pairs/lane)
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int half_d = D >> 1;
    const int half_rot = rotary_dim >> 1;

    float dw1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float dw2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float w1_r[4], w2_r[4];
    int it_w = 0;
    for (int p = lane; p < half_d; p += 32, ++it_w) {
        if (it_w < 4) {
            w1_r[it_w] = weight[2 * p];
            w2_r[it_w] = weight[2 * p + 1];
        }
    }

    const int stride = gridDim.x * 4;
    for (int row = blockIdx.x * 4 + warp_id; row < total_rows; row += stride) {
        const int t = row % T_len;
        const size_t row_base = (size_t)row * D;
        const float rstd = rstd_in[row];

        float x1_r[4], x2_r[4], gw1_r[4], gw2_r[4];
        float dot = 0.0f;
        int it = 0;
        for (int p = lane; p < half_d; p += 32, ++it) {
            const float go1 = load_val(d_q_out, row_base + 2 * p);
            const float go2 = load_val(d_q_out, row_base + 2 * p + 1);
            float gy1 = go1, gy2 = go2;
            if (p < half_rot) {
                const float c = cos_t[(size_t)t * half_rot + p];
                const float s = sin_t[(size_t)t * half_rot + p];
                gy1 = go1 * c + go2 * s;
                gy2 = -go1 * s + go2 * c;
            }
            const float x1 = load_val(q, row_base + 2 * p);
            const float x2 = load_val(q, row_base + 2 * p + 1);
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
        for (int p = lane; p < half_d; p += 32, ++it) {
            store_val(d_q, row_base + 2 * p, rstd * (gw1_r[it] - scale * x1_r[it]));
            store_val(d_q, row_base + 2 * p + 1, rstd * (gw2_r[it] - scale * x2_r[it]));
        }
    }

    // Reduce the 4 warps' dw accumulators in shared memory [4, D]
    extern __shared__ float dw_smem[];
    int it = 0;
    for (int p = lane; p < half_d; p += 32, ++it) {
        dw_smem[warp_id * D + 2 * p] = dw1[it];
        dw_smem[warp_id * D + 2 * p + 1] = dw2[it];
    }
    __syncthreads();
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        partial_dw[(size_t)blockIdx.x * D + d] =
            dw_smem[0 * D + d] + dw_smem[1 * D + d] + dw_smem[2 * D + d] + dw_smem[3 * D + d];
    }
}

// ============================================================================
// Op 5: chameleon_swiglu (Vectorized 128-bit Fused SiLU(gate) * up)
// ============================================================================

template <typename T>
__global__ void swiglu_fwd_vec4_kernel(
    const T* __restrict__ gate,
    const T* __restrict__ up,
    T* __restrict__ out,
    size_t N4
) {
    const size_t idx4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx4 >= N4) return;
    const float4 g = load4(gate, idx4);
    const float4 u = load4(up, idx4);
    float4 o;
    o.x = g.x * sigmoidf_exact(g.x) * u.x;
    o.y = g.y * sigmoidf_exact(g.y) * u.y;
    o.z = g.z * sigmoidf_exact(g.z) * u.z;
    o.w = g.w * sigmoidf_exact(g.w) * u.w;
    store4(out, idx4, o);
}

template <typename T>
__global__ void swiglu_fwd_scalar_kernel(
    const T* __restrict__ gate,
    const T* __restrict__ up,
    T* __restrict__ out,
    size_t N
) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    const float g = load_val(gate, idx);
    const float u = load_val(up, idx);
    store_val(out, idx, g * sigmoidf_exact(g) * u);
}

template <typename T>
__global__ void swiglu_bwd_vec4_kernel(
    const T* __restrict__ gate,
    const T* __restrict__ up,
    const T* __restrict__ d_out,
    T* __restrict__ d_gate,
    T* __restrict__ d_up,
    size_t N4
) {
    const size_t idx4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx4 >= N4) return;
    const float4 g = load4(gate, idx4);
    const float4 u = load4(up, idx4);
    const float4 dy = load4(d_out, idx4);

    const float sx = sigmoidf_exact(g.x);
    const float sy = sigmoidf_exact(g.y);
    const float sz = sigmoidf_exact(g.z);
    const float sw = sigmoidf_exact(g.w);

    float4 du, dg;
    du.x = dy.x * g.x * sx;
    du.y = dy.y * g.y * sy;
    du.z = dy.z * g.z * sz;
    du.w = dy.w * g.w * sw;

    dg.x = dy.x * u.x * sx * (1.0f + g.x * (1.0f - sx));
    dg.y = dy.y * u.y * sy * (1.0f + g.y * (1.0f - sy));
    dg.z = dy.z * u.z * sz * (1.0f + g.z * (1.0f - sz));
    dg.w = dy.w * u.w * sw * (1.0f + g.w * (1.0f - sw));

    store4(d_gate, idx4, dg);
    store4(d_up, idx4, du);
}

template <typename T>
__global__ void swiglu_bwd_scalar_kernel(
    const T* __restrict__ gate,
    const T* __restrict__ up,
    const T* __restrict__ d_out,
    T* __restrict__ d_gate,
    T* __restrict__ d_up,
    size_t N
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
// Op 6: chameleon_ode_lerp (Zero Saved Activations!)
// ============================================================================

template <typename T>
__global__ void ode_lerp_fwd_vec4_kernel(
    const T* __restrict__ a,
    const T* __restrict__ b,
    T* __restrict__ out,
    float dt,
    size_t N4
) {
    const size_t idx4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx4 >= N4) return;
    const float4 va = load4(a, idx4);
    const float4 vb = load4(b, idx4);
    float4 o;
    o.x = fmaf(dt, vb.x - va.x, va.x);
    o.y = fmaf(dt, vb.y - va.y, va.y);
    o.z = fmaf(dt, vb.z - va.z, va.z);
    o.w = fmaf(dt, vb.w - va.w, va.w);
    store4(out, idx4, o);
}

template <typename T>
__global__ void ode_lerp_fwd_scalar_kernel(
    const T* __restrict__ a,
    const T* __restrict__ b,
    T* __restrict__ out,
    float dt,
    size_t N
) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    const float va = load_val(a, idx);
    const float vb = load_val(b, idx);
    store_val(out, idx, fmaf(dt, vb - va, va));
}

template <typename T>
__global__ void ode_lerp_bwd_vec4_kernel(
    const T* __restrict__ d_out,
    T* __restrict__ d_a,
    T* __restrict__ d_b,
    float one_minus_dt,
    float dt,
    size_t N4
) {
    const size_t idx4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx4 >= N4) return;
    const float4 dy = load4(d_out, idx4);
    store4(d_a, idx4, make_float4(one_minus_dt * dy.x, one_minus_dt * dy.y, one_minus_dt * dy.z, one_minus_dt * dy.w));
    store4(d_b, idx4, make_float4(dt * dy.x, dt * dy.y, dt * dy.z, dt * dy.w));
}

template <typename T>
__global__ void ode_lerp_bwd_scalar_kernel(
    const T* __restrict__ d_out,
    T* __restrict__ d_a,
    T* __restrict__ d_b,
    float one_minus_dt,
    float dt,
    size_t N
) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    const float dy = load_val(d_out, idx);
    store_val(d_a, idx, one_minus_dt * dy);
    store_val(d_b, idx, dt * dy);
}

// ============================================================================
// Op 7: chameleon_ortho_loss (Single-Pass Gram + Analytical M @ W Backward)
// ============================================================================

template <typename T>
__global__ void ortho_gram_partial_vec4_kernel(
    const T* __restrict__ w_basis,     // [K, M]
    float* __restrict__ partial_gram,  // [gridDim.x, K*K]
    int K, size_t M4
) {
    extern __shared__ float warp_g[];  // [WARPS_PER_BLOCK * K * K]
    const int kk = K * K;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    float g_acc[MAX_K * (MAX_K + 1) / 2];
    const int n_tri = K * (K + 1) / 2;
    for (int i = 0; i < n_tri; ++i) g_acc[i] = 0.0f;

    const size_t M = M4 * 4;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t idx4 = (size_t)blockIdx.x * blockDim.x + tid; idx4 < M4; idx4 += stride) {
        float4 wb[MAX_K];
        for (int k = 0; k < K; ++k) {
            wb[k] = load4(w_basis + (size_t)k * M, idx4);
        }
        int p = 0;
        for (int a = 0; a < K; ++a) {
            for (int b = a; b < K; ++b, ++p) {
                g_acc[p] += wb[a].x * wb[b].x + wb[a].y * wb[b].y + wb[a].z * wb[b].z + wb[a].w * wb[b].w;
            }
        }
    }

    int p = 0;
    for (int a = 0; a < K; ++a) {
        for (int b = a; b < K; ++b, ++p) {
            float ws = warp_reduce_sum(g_acc[p]);
            if (lane == 0) {
                warp_g[warp_id * kk + a * K + b] = ws;
                if (a != b) warp_g[warp_id * kk + b * K + a] = ws;
            }
        }
    }
    __syncthreads();

    for (int i = tid; i < kk; i += blockDim.x) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < WARPS_PER_BLOCK; ++w) tot += warp_g[w * kk + i];
        partial_gram[(size_t)blockIdx.x * kk + i] = tot;
    }
}

template <typename T>
__global__ void ortho_gram_partial_scalar_kernel(
    const T* __restrict__ w_basis,
    float* __restrict__ partial_gram,
    int K, size_t M
) {
    extern __shared__ float warp_g[];
    const int kk = K * K;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    float g_acc[MAX_K * (MAX_K + 1) / 2];
    const int n_tri = K * (K + 1) / 2;
    for (int i = 0; i < n_tri; ++i) g_acc[i] = 0.0f;

    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + tid; idx < M; idx += stride) {
        float wb[MAX_K];
        for (int k = 0; k < K; ++k) wb[k] = load_val(w_basis, (size_t)k * M + idx);
        int p = 0;
        for (int a = 0; a < K; ++a) {
            for (int b = a; b < K; ++b, ++p) {
                g_acc[p] += wb[a] * wb[b];
            }
        }
    }

    int p = 0;
    for (int a = 0; a < K; ++a) {
        for (int b = a; b < K; ++b, ++p) {
            float ws = warp_reduce_sum(g_acc[p]);
            if (lane == 0) {
                warp_g[warp_id * kk + a * K + b] = ws;
                if (a != b) warp_g[warp_id * kk + b * K + a] = ws;
            }
        }
    }
    __syncthreads();

    for (int i = tid; i < kk; i += blockDim.x) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < WARPS_PER_BLOCK; ++w) tot += warp_g[w * kk + i];
        partial_gram[(size_t)blockIdx.x * kk + i] = tot;
    }
}

__global__ void ortho_finalize_kernel(
    const float* __restrict__ partial_gram,
    float* __restrict__ gram_out,
    float* __restrict__ loss_out,
    int num_blocks, int K, float eps
) {
    __shared__ float G[MAX_K * MAX_K];
    const int kk = K * K;
    if (threadIdx.x < kk) {
        float tot = 0.0f;
        for (int b = 0; b < num_blocks; ++b) {
            tot += partial_gram[(size_t)b * kk + threadIdx.x];
        }
        G[threadIdx.x] = tot;
        gram_out[threadIdx.x] = tot;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float norms[MAX_K];
        for (int a = 0; a < K; ++a) {
            norms[a] = fmaxf(sqrtf(fmaxf(G[a * K + a], 0.0f)), eps);
        }
        float loss = 0.0f;
        for (int a = 0; a < K; ++a) {
            for (int b = a + 1; b < K; ++b) {
                float c = G[a * K + b] / (norms[a] * norms[b]);
                loss += c * c;
            }
        }
        loss_out[0] = loss;
    }
}

__global__ void ortho_bwd_coeffs_kernel(
    const float* __restrict__ gram,
    const float* __restrict__ d_loss,
    float* __restrict__ m_mat,
    int K, float eps
) {
    if (threadIdx.x != 0) return;
    const float dl = d_loss[0];
    float norms[MAX_K];
    float n2[MAX_K];
    bool active[MAX_K];
    for (int a = 0; a < K; ++a) {
        float raw = sqrtf(fmaxf(gram[a * K + a], 0.0f));
        active[a] = raw > eps;
        norms[a] = fmaxf(raw, eps);
        n2[a] = norms[a] * norms[a];
    }
    for (int a = 0; a < K; ++a) {
        float diag = 0.0f;
        for (int b = 0; b < K; ++b) {
            if (a == b) continue;
            const float gab = gram[a * K + b];
            const float inv_n2a_n2b = 1.0f / (n2[a] * n2[b]);
            m_mat[a * K + b] = dl * 2.0f * gab * inv_n2a_n2b;
            if (active[a]) {
                diag -= dl * 2.0f * (gab * gab) * inv_n2a_n2b / n2[a];
            }
        }
        m_mat[a * K + a] = diag;
    }
}

// ============================================================================
// C++ Dispatch Wrappers
// ============================================================================

torch::Tensor cheb_synth_fwd(torch::Tensor coeffs, torch::Tensor w_basis, bool out_bf16) {
    TORCH_CHECK(coeffs.is_cuda() && w_basis.is_cuda(), "cheb_synth_fwd expects CUDA tensors");
    TORCH_CHECK(coeffs.dim() == 2 && w_basis.dim() == 3, "Expected coeffs [L,K] and w_basis [K,out,in]");
    const int64_t L = coeffs.size(0);
    const int64_t K = coeffs.size(1);
    const int64_t out_dim = w_basis.size(1);
    const int64_t in_dim = w_basis.size(2);
    TORCH_CHECK(w_basis.size(0) == K && K <= MAX_K, "Basis count K mismatch or > MAX_K");

    auto cc = coeffs.to(torch::kFloat32).contiguous();
    auto wc = w_basis.contiguous();
    auto out_dtype = out_bf16 ? torch::kBFloat16 : torch::kFloat32;
    auto w_out = torch::empty({L, out_dim, in_dim}, wc.options().dtype(out_dtype));
    const size_t M = (size_t)out_dim * (size_t)in_dim;
    if (L == 0 || M == 0) return w_out;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const size_t smem_bytes = (size_t)L * (size_t)K * sizeof(float);
    const bool use_vec4 = (M % 4 == 0);

    auto launch_dispatch = [&](auto in_tag, auto out_tag) {
        using InT = decltype(in_tag);
        using OutT = decltype(out_tag);
        const InT* w_ptr = reinterpret_cast<const InT*>(wc.data_ptr());
        OutT* o_ptr = reinterpret_cast<OutT*>(w_out.data_ptr());
        if (use_vec4) {
            const size_t M4 = M / 4;
            const int grid = (int)((M4 + BLOCK_THREADS - 1) / BLOCK_THREADS);
            cheb_synth_fwd_vec4_kernel<InT, OutT><<<grid, BLOCK_THREADS, smem_bytes, stream>>>(
                cc.data_ptr<float>(), w_ptr, o_ptr, (int)L, (int)K, M4
            );
        } else {
            const int grid = (int)((M + BLOCK_THREADS - 1) / BLOCK_THREADS);
            cheb_synth_fwd_scalar_kernel<InT, OutT><<<grid, BLOCK_THREADS, smem_bytes, stream>>>(
                cc.data_ptr<float>(), w_ptr, o_ptr, (int)L, (int)K, M
            );
        }
    };

    if (wc.scalar_type() == torch::kFloat32) {
        if (out_bf16) launch_dispatch(float{}, __nv_bfloat16{});
        else launch_dispatch(float{}, float{});
    } else {
        if (out_bf16) launch_dispatch(__nv_bfloat16{}, __nv_bfloat16{});
        else launch_dispatch(__nv_bfloat16{}, float{});
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return w_out;
}

std::vector<torch::Tensor> cheb_synth_bwd(
    torch::Tensor d_w_out,
    torch::Tensor coeffs,
    torch::Tensor w_basis,
    bool need_dc,
    bool need_dw
) {
    const int64_t L = coeffs.size(0);
    const int64_t K = coeffs.size(1);
    const int64_t out_dim = w_basis.size(1);
    const int64_t in_dim = w_basis.size(2);

    auto doc = d_w_out.contiguous();
    auto cc = coeffs.to(torch::kFloat32).contiguous();
    auto wc = w_basis.contiguous();

    auto d_coeffs = torch::zeros({L, K}, cc.options());
    auto d_w_basis = need_dw ? torch::empty_like(wc) : torch::empty({0}, wc.options());
    const size_t M = (size_t)out_dim * (size_t)in_dim;
    if (L == 0 || M == 0 || (!need_dc && !need_dw)) return {d_coeffs, d_w_basis};

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const bool use_vec4 = (M % 4 == 0);
    const size_t work_items = use_vec4 ? (M / 4) : M;
    const int raw_grid = (int)((work_items + BLOCK_THREADS - 1) / BLOCK_THREADS);
    const int grid = need_dc ? std::min(raw_grid, MAX_REDUCE_BLOCKS) : raw_grid;
    const int lk = (int)(L * K);
    const size_t smem_bytes = (size_t)(lk + (need_dc ? WARPS_PER_BLOCK * lk : 0)) * sizeof(float);

    auto partial_dc = need_dc ? torch::empty({grid, lk}, cc.options()) : torch::empty({0}, cc.options());

    auto launch_dispatch = [&](auto in_tag, auto grad_tag) {
        using InT = decltype(in_tag);
        using GradT = decltype(grad_tag);
        const GradT* do_ptr = reinterpret_cast<const GradT*>(doc.data_ptr());
        const InT* w_ptr = reinterpret_cast<const InT*>(wc.data_ptr());
        InT* dw_ptr = need_dw ? reinterpret_cast<InT*>(d_w_basis.data_ptr()) : nullptr;
        float* pdc_ptr = need_dc ? partial_dc.data_ptr<float>() : nullptr;
        if (use_vec4) {
            cheb_synth_bwd_vec4_kernel<InT, GradT><<<grid, BLOCK_THREADS, smem_bytes, stream>>>(
                do_ptr, cc.data_ptr<float>(), w_ptr, dw_ptr, pdc_ptr, (int)L, (int)K, M / 4, need_dc, need_dw
            );
        } else {
            cheb_synth_bwd_scalar_kernel<InT, GradT><<<grid, BLOCK_THREADS, smem_bytes, stream>>>(
                do_ptr, cc.data_ptr<float>(), w_ptr, dw_ptr, pdc_ptr, (int)L, (int)K, M, need_dc, need_dw
            );
        }
    };

    if (wc.scalar_type() == torch::kFloat32) {
        if (doc.scalar_type() == torch::kBFloat16) launch_dispatch(float{}, __nv_bfloat16{});
        else launch_dispatch(float{}, float{});
    } else {
        if (doc.scalar_type() == torch::kBFloat16) launch_dispatch(__nv_bfloat16{}, __nv_bfloat16{});
        else launch_dispatch(__nv_bfloat16{}, float{});
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    if (need_dc) {
        const int rgrid = (lk + 127) / 128;
        reduce_2d_cols_kernel<<<rgrid, 128, 0, stream>>>(
            partial_dc.data_ptr<float>(), d_coeffs.data_ptr<float>(), grid, lk
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {d_coeffs, d_w_basis};
}

std::vector<torch::Tensor> mhc_prep_fwd(torch::Tensor lanes, torch::Tensor h_sync, double eps, bool need_saved) {
    TORCH_CHECK(lanes.is_cuda() && h_sync.is_cuda(), "mhc_prep_fwd expects CUDA tensors");
    TORCH_CHECK(lanes.dim() == 3 && lanes.size(1) == 4, "Expected lanes [N, 4, D]");
    const int64_t N = lanes.size(0);
    const int64_t D = lanes.size(2);
    auto lc = lanes.contiguous();
    auto hsc = h_sync.contiguous();
    auto rms_l = torch::empty_like(lc);
    auto rms_d = torch::empty_like(hsc);
    auto rstd_l = need_saved ? torch::empty({N, 4}, lc.options().dtype(torch::kFloat32))
                             : torch::empty({0}, lc.options().dtype(torch::kFloat32));
    auto rstd_d = need_saved ? torch::empty({N}, lc.options().dtype(torch::kFloat32))
                             : torch::empty({0}, lc.options().dtype(torch::kFloat32));
    if (N == 0) return {rms_l, rms_d, rstd_l, rstd_d};

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (lc.scalar_type() == torch::kBFloat16) {
        mhc_prep_fwd_kernel<__nv_bfloat16><<<(int)N, BLOCK_THREADS, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(lc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(hsc.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(rms_l.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(rms_d.data_ptr<at::BFloat16>()),
            need_saved ? rstd_l.data_ptr<float>() : nullptr,
            need_saved ? rstd_d.data_ptr<float>() : nullptr,
            (int)D, (float)eps, need_saved
        );
    } else {
        mhc_prep_fwd_kernel<float><<<(int)N, BLOCK_THREADS, 0, stream>>>(
            lc.data_ptr<float>(), hsc.data_ptr<float>(),
            rms_l.data_ptr<float>(), rms_d.data_ptr<float>(),
            need_saved ? rstd_l.data_ptr<float>() : nullptr,
            need_saved ? rstd_d.data_ptr<float>() : nullptr,
            (int)D, (float)eps, need_saved
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {rms_l, rms_d, rstd_l, rstd_d};
}

std::vector<torch::Tensor> mhc_prep_bwd(
    torch::Tensor lanes,
    torch::Tensor h_sync,
    torch::Tensor rstd_lanes,
    torch::Tensor rstd_delta,
    torch::Tensor d_rms_lanes,
    torch::Tensor d_rms_delta
) {
    const int64_t N = lanes.size(0);
    const int64_t D = lanes.size(2);
    auto lc = lanes.contiguous();
    auto hsc = h_sync.contiguous();
    auto rl = rstd_lanes.contiguous();
    auto rd = rstd_delta.contiguous();
    auto drl = d_rms_lanes.contiguous();
    auto drd = d_rms_delta.contiguous();
    auto d_lanes = torch::empty_like(lc);
    auto d_h_sync = torch::empty_like(hsc);
    if (N == 0) return {d_lanes, d_h_sync};

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (lc.scalar_type() == torch::kBFloat16) {
        mhc_prep_bwd_kernel<__nv_bfloat16><<<(int)N, BLOCK_THREADS, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(lc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(hsc.data_ptr<at::BFloat16>()),
            rl.data_ptr<float>(), rd.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(drl.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(drd.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(d_lanes.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(d_h_sync.data_ptr<at::BFloat16>()),
            (int)D
        );
    } else {
        mhc_prep_bwd_kernel<float><<<(int)N, BLOCK_THREADS, 0, stream>>>(
            lc.data_ptr<float>(), hsc.data_ptr<float>(),
            rl.data_ptr<float>(), rd.data_ptr<float>(),
            drl.data_ptr<float>(), drd.data_ptr<float>(),
            d_lanes.data_ptr<float>(), d_h_sync.data_ptr<float>(),
            (int)D
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {d_lanes, d_h_sync};
}

std::vector<torch::Tensor> lane_combine_rmsnorm_fwd(
    torch::Tensor lanes,
    torch::Tensor alpha,
    torch::Tensor weight,
    double eps,
    bool need_saved
) {
    TORCH_CHECK(lanes.is_cuda(), "lane_combine_rmsnorm_fwd expects CUDA tensors");
    const int64_t N = lanes.size(0);
    const int64_t D = lanes.size(2);
    auto lc = lanes.contiguous();
    auto ac = alpha.to(torch::kFloat32).contiguous();
    auto wc = weight.to(torch::kFloat32).contiguous();
    auto z_out = torch::empty({N, D}, lc.options());
    auto rstd = need_saved ? torch::empty({N}, ac.options()) : torch::empty({0}, ac.options());
    if (N == 0) return {z_out, rstd};

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (lc.scalar_type() == torch::kBFloat16) {
        lane_combine_rmsnorm_fwd_kernel<__nv_bfloat16><<<(int)N, BLOCK_THREADS, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(lc.data_ptr<at::BFloat16>()),
            ac.data_ptr<float>(), wc.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(z_out.data_ptr<at::BFloat16>()),
            need_saved ? rstd.data_ptr<float>() : nullptr,
            (int)D, (float)eps, need_saved
        );
    } else {
        lane_combine_rmsnorm_fwd_kernel<float><<<(int)N, BLOCK_THREADS, 0, stream>>>(
            lc.data_ptr<float>(), ac.data_ptr<float>(), wc.data_ptr<float>(),
            z_out.data_ptr<float>(), need_saved ? rstd.data_ptr<float>() : nullptr,
            (int)D, (float)eps, need_saved
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {z_out, rstd};
}

std::vector<torch::Tensor> lane_combine_rmsnorm_bwd(
    torch::Tensor lanes,
    torch::Tensor alpha,
    torch::Tensor weight,
    torch::Tensor rstd,
    torch::Tensor d_z_out
) {
    const int64_t N = lanes.size(0);
    const int64_t D = lanes.size(2);
    TORCH_CHECK(D <= 1024, "lane_combine_rmsnorm_bwd expects D <= 1024");
    auto lc = lanes.contiguous();
    auto ac = alpha.to(torch::kFloat32).contiguous();
    auto wc = weight.to(torch::kFloat32).contiguous();
    auto rc = rstd.contiguous();
    auto dzc = d_z_out.contiguous();

    auto d_lanes = torch::empty_like(lc);
    auto d_alpha = torch::empty_like(ac);
    auto d_weight = torch::zeros({D}, wc.options());
    if (N == 0) return {d_lanes, d_alpha, d_weight};

    const int grid = (int)std::min<int64_t>(N, MAX_REDUCE_BLOCKS);
    auto partial_dw = torch::empty({grid, D}, wc.options());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    if (lc.scalar_type() == torch::kBFloat16) {
        lane_combine_rmsnorm_bwd_kernel<__nv_bfloat16><<<grid, BLOCK_THREADS, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(lc.data_ptr<at::BFloat16>()),
            ac.data_ptr<float>(), wc.data_ptr<float>(), rc.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(dzc.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(d_lanes.data_ptr<at::BFloat16>()),
            d_alpha.data_ptr<float>(), partial_dw.data_ptr<float>(),
            (int)N, (int)D
        );
    } else {
        lane_combine_rmsnorm_bwd_kernel<float><<<grid, BLOCK_THREADS, 0, stream>>>(
            lc.data_ptr<float>(), ac.data_ptr<float>(), wc.data_ptr<float>(), rc.data_ptr<float>(),
            dzc.data_ptr<float>(), d_lanes.data_ptr<float>(),
            d_alpha.data_ptr<float>(), partial_dw.data_ptr<float>(),
            (int)N, (int)D
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    const int rgrid = ((int)D + 127) / 128;
    reduce_2d_cols_kernel<<<rgrid, 128, 0, stream>>>(
        partial_dw.data_ptr<float>(), d_weight.data_ptr<float>(), grid, (int)D
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {d_lanes, d_alpha, d_weight};
}

std::vector<torch::Tensor> qnorm_partial_rope_fwd(
    torch::Tensor q,
    torch::Tensor weight,
    torch::Tensor cos_t,
    torch::Tensor sin_t,
    int64_t rotary_dim,
    double eps,
    bool need_saved
) {
    TORCH_CHECK(q.is_cuda() && q.dim() == 4, "Expected CUDA q [B, H, T, D]");
    const int64_t B = q.size(0);
    const int64_t H = q.size(1);
    const int64_t T_len = q.size(2);
    const int64_t D = q.size(3);
    const int64_t total_rows = B * H * T_len;

    auto qc = q.contiguous();
    auto wc = weight.to(torch::kFloat32).contiguous();
    auto cc = cos_t.to(torch::kFloat32).contiguous();
    auto sc = sin_t.to(torch::kFloat32).contiguous();
    auto q_out = torch::empty_like(qc);
    auto rstd = need_saved ? torch::empty({B, H, T_len}, wc.options()) : torch::empty({0}, wc.options());
    if (total_rows == 0) return {q_out, rstd};

    const int grid = (int)((total_rows + 3) / 4);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (qc.scalar_type() == torch::kBFloat16) {
        qnorm_partial_rope_fwd_kernel<__nv_bfloat16><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(qc.data_ptr<at::BFloat16>()),
            wc.data_ptr<float>(), cc.data_ptr<float>(), sc.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(q_out.data_ptr<at::BFloat16>()),
            need_saved ? rstd.data_ptr<float>() : nullptr,
            (int)total_rows, (int)T_len, (int)D, (int)rotary_dim, (float)eps, need_saved
        );
    } else {
        qnorm_partial_rope_fwd_kernel<float><<<grid, 128, 0, stream>>>(
            qc.data_ptr<float>(), wc.data_ptr<float>(), cc.data_ptr<float>(), sc.data_ptr<float>(),
            q_out.data_ptr<float>(), need_saved ? rstd.data_ptr<float>() : nullptr,
            (int)total_rows, (int)T_len, (int)D, (int)rotary_dim, (float)eps, need_saved
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {q_out, rstd};
}

std::vector<torch::Tensor> qnorm_partial_rope_bwd(
    torch::Tensor q,
    torch::Tensor weight,
    torch::Tensor cos_t,
    torch::Tensor sin_t,
    torch::Tensor rstd,
    torch::Tensor d_q_out,
    int64_t rotary_dim
) {
    const int64_t B = q.size(0);
    const int64_t H = q.size(1);
    const int64_t T_len = q.size(2);
    const int64_t D = q.size(3);
    const int64_t total_rows = B * H * T_len;
    TORCH_CHECK(D <= 256, "qnorm_partial_rope_bwd expects D <= 256");

    auto qc = q.contiguous();
    auto wc = weight.to(torch::kFloat32).contiguous();
    auto cc = cos_t.to(torch::kFloat32).contiguous();
    auto sc = sin_t.to(torch::kFloat32).contiguous();
    auto rc = rstd.contiguous();
    auto dqc = d_q_out.contiguous();
    auto d_q = torch::empty_like(qc);
    auto d_weight = torch::zeros({D}, wc.options());
    if (total_rows == 0) return {d_q, d_weight};

    const int raw_grid = (int)((total_rows + 3) / 4);
    const int grid = std::min(raw_grid, MAX_REDUCE_BLOCKS);
    auto partial_dw = torch::empty({grid, D}, wc.options());
    const size_t smem_bytes = (size_t)(4 * D) * sizeof(float);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    if (qc.scalar_type() == torch::kBFloat16) {
        qnorm_partial_rope_bwd_kernel<__nv_bfloat16><<<grid, 128, smem_bytes, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(qc.data_ptr<at::BFloat16>()),
            wc.data_ptr<float>(), cc.data_ptr<float>(), sc.data_ptr<float>(), rc.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(dqc.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(d_q.data_ptr<at::BFloat16>()),
            partial_dw.data_ptr<float>(),
            (int)total_rows, (int)T_len, (int)D, (int)rotary_dim
        );
    } else {
        qnorm_partial_rope_bwd_kernel<float><<<grid, 128, smem_bytes, stream>>>(
            qc.data_ptr<float>(), wc.data_ptr<float>(), cc.data_ptr<float>(), sc.data_ptr<float>(), rc.data_ptr<float>(),
            dqc.data_ptr<float>(), d_q.data_ptr<float>(), partial_dw.data_ptr<float>(),
            (int)total_rows, (int)T_len, (int)D, (int)rotary_dim
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    const int rgrid = ((int)D + 127) / 128;
    reduce_2d_cols_kernel<<<rgrid, 128, 0, stream>>>(
        partial_dw.data_ptr<float>(), d_weight.data_ptr<float>(), grid, (int)D
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {d_q, d_weight};
}

torch::Tensor swiglu_fwd(torch::Tensor gate, torch::Tensor up) {
    auto gc = gate.contiguous();
    auto uc = up.contiguous();
    auto out = torch::empty_like(gc);
    const size_t N = (size_t)gc.numel();
    if (N == 0) return out;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (N % 4 == 0) {
        const size_t N4 = N / 4;
        const int grid = (int)((N4 + BLOCK_THREADS - 1) / BLOCK_THREADS);
        if (gc.scalar_type() == torch::kBFloat16) {
            swiglu_fwd_vec4_kernel<__nv_bfloat16><<<grid, BLOCK_THREADS, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(gc.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(uc.data_ptr<at::BFloat16>()),
                reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), N4
            );
        } else {
            swiglu_fwd_vec4_kernel<float><<<grid, BLOCK_THREADS, 0, stream>>>(
                gc.data_ptr<float>(), uc.data_ptr<float>(), out.data_ptr<float>(), N4
            );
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
            swiglu_fwd_scalar_kernel<float><<<grid, BLOCK_THREADS, 0, stream>>>(
                gc.data_ptr<float>(), uc.data_ptr<float>(), out.data_ptr<float>(), N
            );
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::vector<torch::Tensor> swiglu_bwd(torch::Tensor gate, torch::Tensor up, torch::Tensor d_out) {
    auto gc = gate.contiguous();
    auto uc = up.contiguous();
    auto doc = d_out.contiguous();
    auto d_gate = torch::empty_like(gc);
    auto d_up = torch::empty_like(uc);
    const size_t N = (size_t)gc.numel();
    if (N == 0) return {d_gate, d_up};
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (N % 4 == 0) {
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
                gc.data_ptr<float>(), uc.data_ptr<float>(), doc.data_ptr<float>(),
                d_gate.data_ptr<float>(), d_up.data_ptr<float>(), N4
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
                gc.data_ptr<float>(), uc.data_ptr<float>(), doc.data_ptr<float>(),
                d_gate.data_ptr<float>(), d_up.data_ptr<float>(), N
            );
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {d_gate, d_up};
}

torch::Tensor ode_lerp_fwd(torch::Tensor a, torch::Tensor b, double dt) {
    auto ac = a.contiguous();
    auto bc = b.contiguous();
    auto out = torch::empty_like(ac);
    const size_t N = (size_t)ac.numel();
    if (N == 0) return out;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (N % 4 == 0) {
        const size_t N4 = N / 4;
        const int grid = (int)((N4 + BLOCK_THREADS - 1) / BLOCK_THREADS);
        if (ac.scalar_type() == torch::kBFloat16) {
            ode_lerp_fwd_vec4_kernel<__nv_bfloat16><<<grid, BLOCK_THREADS, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(ac.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(bc.data_ptr<at::BFloat16>()),
                reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), (float)dt, N4
            );
        } else {
            ode_lerp_fwd_vec4_kernel<float><<<grid, BLOCK_THREADS, 0, stream>>>(
                ac.data_ptr<float>(), bc.data_ptr<float>(), out.data_ptr<float>(), (float)dt, N4
            );
        }
    } else {
        const int grid = (int)((N + BLOCK_THREADS - 1) / BLOCK_THREADS);
        if (ac.scalar_type() == torch::kBFloat16) {
            ode_lerp_fwd_scalar_kernel<__nv_bfloat16><<<grid, BLOCK_THREADS, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(ac.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(bc.data_ptr<at::BFloat16>()),
                reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), (float)dt, N
            );
        } else {
            ode_lerp_fwd_scalar_kernel<float><<<grid, BLOCK_THREADS, 0, stream>>>(
                ac.data_ptr<float>(), bc.data_ptr<float>(), out.data_ptr<float>(), (float)dt, N
            );
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::vector<torch::Tensor> ode_lerp_bwd(torch::Tensor d_out, double dt) {
    auto doc = d_out.contiguous();
    auto d_a = torch::empty_like(doc);
    auto d_b = torch::empty_like(doc);
    const size_t N = (size_t)doc.numel();
    if (N == 0) return {d_a, d_b};
    const float fdt = (float)dt;
    const float omt = 1.0f - fdt;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (N % 4 == 0) {
        const size_t N4 = N / 4;
        const int grid = (int)((N4 + BLOCK_THREADS - 1) / BLOCK_THREADS);
        if (doc.scalar_type() == torch::kBFloat16) {
            ode_lerp_bwd_vec4_kernel<__nv_bfloat16><<<grid, BLOCK_THREADS, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(doc.data_ptr<at::BFloat16>()),
                reinterpret_cast<__nv_bfloat16*>(d_a.data_ptr<at::BFloat16>()),
                reinterpret_cast<__nv_bfloat16*>(d_b.data_ptr<at::BFloat16>()), omt, fdt, N4
            );
        } else {
            ode_lerp_bwd_vec4_kernel<float><<<grid, BLOCK_THREADS, 0, stream>>>(
                doc.data_ptr<float>(), d_a.data_ptr<float>(), d_b.data_ptr<float>(), omt, fdt, N4
            );
        }
    } else {
        const int grid = (int)((N + BLOCK_THREADS - 1) / BLOCK_THREADS);
        if (doc.scalar_type() == torch::kBFloat16) {
            ode_lerp_bwd_scalar_kernel<__nv_bfloat16><<<grid, BLOCK_THREADS, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(doc.data_ptr<at::BFloat16>()),
                reinterpret_cast<__nv_bfloat16*>(d_a.data_ptr<at::BFloat16>()),
                reinterpret_cast<__nv_bfloat16*>(d_b.data_ptr<at::BFloat16>()), omt, fdt, N
            );
        } else {
            ode_lerp_bwd_scalar_kernel<float><<<grid, BLOCK_THREADS, 0, stream>>>(
                doc.data_ptr<float>(), d_a.data_ptr<float>(), d_b.data_ptr<float>(), omt, fdt, N
            );
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {d_a, d_b};
}

std::vector<torch::Tensor> ortho_loss_fwd(torch::Tensor w_basis, double eps) {
    TORCH_CHECK(w_basis.is_cuda() && w_basis.dim() == 3, "ortho_loss_fwd expects CUDA [K, out, in]");
    const int64_t K = w_basis.size(0);
    TORCH_CHECK(K <= MAX_K, "ortho_loss_fwd expects K <= 16");
    auto wc = w_basis.contiguous();
    auto opts_f32 = wc.options().dtype(torch::kFloat32);
    auto gram = torch::zeros({K, K}, opts_f32);
    auto loss = torch::zeros({}, opts_f32);
    const size_t M = (size_t)wc.size(1) * (size_t)wc.size(2);
    if (K <= 1 || M == 0) return {loss, gram};

    const bool use_vec4 = (M % 4 == 0);
    const size_t work = use_vec4 ? (M / 4) : M;
    const int grid = std::min((int)((work + BLOCK_THREADS - 1) / BLOCK_THREADS), MAX_REDUCE_BLOCKS);
    auto partial_g = torch::empty({grid, K * K}, opts_f32);
    const size_t smem_bytes = (size_t)(WARPS_PER_BLOCK * K * K) * sizeof(float);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    if (use_vec4) {
        if (wc.scalar_type() == torch::kBFloat16) {
            ortho_gram_partial_vec4_kernel<__nv_bfloat16><<<grid, BLOCK_THREADS, smem_bytes, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(wc.data_ptr<at::BFloat16>()),
                partial_g.data_ptr<float>(), (int)K, M / 4
            );
        } else {
            ortho_gram_partial_vec4_kernel<float><<<grid, BLOCK_THREADS, smem_bytes, stream>>>(
                wc.data_ptr<float>(), partial_g.data_ptr<float>(), (int)K, M / 4
            );
        }
    } else {
        if (wc.scalar_type() == torch::kBFloat16) {
            ortho_gram_partial_scalar_kernel<__nv_bfloat16><<<grid, BLOCK_THREADS, smem_bytes, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(wc.data_ptr<at::BFloat16>()),
                partial_g.data_ptr<float>(), (int)K, M
            );
        } else {
            ortho_gram_partial_scalar_kernel<float><<<grid, BLOCK_THREADS, smem_bytes, stream>>>(
                wc.data_ptr<float>(), partial_g.data_ptr<float>(), (int)K, M
            );
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    ortho_finalize_kernel<<<1, 256, 0, stream>>>(
        partial_g.data_ptr<float>(), gram.data_ptr<float>(), loss.data_ptr<float>(), grid, (int)K, (float)eps
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {loss, gram};
}

torch::Tensor ortho_loss_bwd(torch::Tensor w_basis, torch::Tensor gram, torch::Tensor d_loss, double eps) {
    const int64_t K = w_basis.size(0);
    auto wc = w_basis.contiguous();
    if (K <= 1 || wc.numel() == 0) return torch::zeros_like(wc);
    auto gc = gram.to(torch::kFloat32).contiguous();
    auto dlc = d_loss.to(torch::kFloat32).contiguous();
    auto m_mat = torch::empty({K, K}, gc.options());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    ortho_bwd_coeffs_kernel<<<1, 32, 0, stream>>>(
        gc.data_ptr<float>(), dlc.data_ptr<float>(), m_mat.data_ptr<float>(), (int)K, (float)eps
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return cheb_synth_fwd(m_mat, wc, wc.scalar_type() == torch::kBFloat16);
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("cheb_synth_fwd", &cheb_synth_fwd, "Fused Chebyshev basis weight synthesis forward");
    m.def("cheb_synth_bwd", &cheb_synth_bwd, "Fused Chebyshev basis weight synthesis backward");
    m.def("mhc_prep_fwd", &mhc_prep_fwd, "Fused 4-lane mHC dual RMSNorm prep forward");
    m.def("mhc_prep_bwd", &mhc_prep_bwd, "Fused 4-lane mHC dual RMSNorm prep backward");
    m.def("lane_combine_rmsnorm_fwd", &lane_combine_rmsnorm_fwd, "Fused lane combine + RMSNorm forward");
    m.def("lane_combine_rmsnorm_bwd", &lane_combine_rmsnorm_bwd, "Fused lane combine + RMSNorm backward");
    m.def("qnorm_partial_rope_fwd", &qnorm_partial_rope_fwd, "Fused PerHeadRMSNorm + Partial RoPE forward");
    m.def("qnorm_partial_rope_bwd", &qnorm_partial_rope_bwd, "Fused PerHeadRMSNorm + Partial RoPE backward");
    m.def("swiglu_fwd", &swiglu_fwd, "Vectorized fused SwiGLU forward");
    m.def("swiglu_bwd", &swiglu_bwd, "Vectorized fused SwiGLU backward");
    m.def("ode_lerp_fwd", &ode_lerp_fwd, "Vectorized fused ODE lerp forward");
    m.def("ode_lerp_bwd", &ode_lerp_bwd, "Vectorized fused ODE lerp backward (zero saved activations)");
    m.def("ortho_loss_fwd", &ortho_loss_fwd, "Single-pass Gram orthogonality loss forward");
    m.def("ortho_loss_bwd", &ortho_loss_bwd, "Analytical Gram orthogonality loss backward");
}
