// Fused Blackwell (sm_120) CUDA Kernels for Cuttlefish-31M (Prompt-Compiled Fast-Weight Operator Loop).
//
// Zero-atomic, 100% deterministic forward & backward kernels supporting BF16 and FP32 with FP32 internal math:
//   1. cuttlefish_householder_step : 16 KiB shared-memory-resident 64x64 rank-2 two-sided damped Householder
//                                    operator update + M(M z_0) execution (eliminates ~16x 268 MB HBM passes/cycle!)
//   2. cuttlefish_lane_pool        : Fused RMS(lanes) + w_ro/b_ro softmax + weighted 4-lane readout
//   3. cuttlefish_lane_scatter_add : Fused RMS(h_op) + tanh(w_write) + signed 4-lane residual scatter-add
//   4. cuttlefish_comp_rms_cat     : Fused concat(RMS(p_a), RMS(p_a - h_sync)) for operator compiler MLP
//   5. cuttlefish_rms_free         : Vectorized parameter-free RMSNorm with optional dtype cast
//   6. cuttlefish_swiglu           : Vectorized bf16x2/fp32 SwiGLU (silu(gate) * up)

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cmath>
#include <vector>

namespace {

constexpr int MODE_NORMAL = 0;
constexpr int MODE_DIAGONAL = 1;
constexpr int MODE_FREEZE = 2;
constexpr int MODE_NO_SQUARE = 3;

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

__device__ __forceinline__ float row4_sum(float v) {
    v += __shfl_xor_sync(0xffffffff, v, 2);
    v += __shfl_xor_sync(0xffffffff, v, 1);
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

// 64-element sum across threads 0..63 (warps 0 & 1), broadcast to all 256 threads via smem[2]
__device__ __forceinline__ float vec64_sum(float val_if_lt64, float* s_w2) {
    const int tid = threadIdx.x;
    if (tid < 64) {
        float ws = warp_sum(val_if_lt64);
        if ((tid & 31) == 0) s_w2[tid >> 5] = ws;
    }
    __syncthreads();
    const float total = s_w2[0] + s_w2[1];
    __syncthreads();
    return total;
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
// Op 1: cuttlefish_householder_step (64x64 rank-2 shared-memory-resident!)
// ============================================================================
// Thread mapping (256 threads = 64 rows x 4 threads/row):
//   row = tid >> 2 (0..63), q = tid & 3 (0..3), j = q*16 .. q*16 + 15 (4 x float4 coalesced!)
//   s_M[64][65] uses +1 stride padding for bank-conflict-free row & column access.

template <typename TRaw, typename TZ>
__global__ void householder_step_fwd_kernel(
    const float* __restrict__ m_ops,   // [NG, 64, 64]
    const TRaw* __restrict__ raw_comp, // [NG, 258] = [u0(64), v0(64), u1(64), v1(64), b0, b1]
    const TZ* __restrict__ z0_proj,    // [NG, 64]
    float* __restrict__ m_next,        // [NG, 64, 64]
    float* __restrict__ z_exec,        // [NG, 64]
    float* __restrict__ beta_grp,      // [NG]
    int mode_id
) {
    constexpr int D = 64;
    constexpr int RAW_DIM = 258;
    const int ng = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const int r = tid >> 2;      // 0..63
    const int q = tid & 3;       // 0..3
    const int j0 = q * 16;

    __shared__ float s_M[D][D + 1];
    __shared__ float s_u[2][D];
    __shared__ float s_v[2][D];
    __shared__ float s_tmp[D];
    __shared__ float s_z[D];
    __shared__ float s_beta[2];
    __shared__ float s_w2[2];

    // 1. Coalesced float4 load of M_in [64, 64] into shared memory
    const float4* m_in4 = reinterpret_cast<const float4*>(m_ops + (size_t)ng * (D * D) + r * D + j0);
    #pragma unroll
    for (int c4 = 0; c4 < 4; ++c4) {
        const float4 v4 = m_in4[c4];
        const int j = j0 + c4 * 4;
        s_M[r][j + 0] = v4.x;
        s_M[r][j + 1] = v4.y;
        s_M[r][j + 2] = v4.z;
        s_M[r][j + 3] = v4.w;
    }

    // 2. Load raw_comp vectors, normalize (u_k, v_k), compute betas, load z0
    const size_t raw_base = (size_t)ng * RAW_DIM;
    if (tid < D) {
        s_z[tid] = load_f(z0_proj, (size_t)ng * D + tid);
    }
    if (tid < 2) {
        const float br = load_f(raw_comp, raw_base + 256 + tid);
        s_beta[tid] = (mode_id == MODE_FREEZE) ? 0.0f : (1.0f / (1.0f + expf(-br)));
    }
    if (mode_id != MODE_FREEZE) {
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            float u_raw = (tid < D) ? load_f(raw_comp, raw_base + (2 * k) * D + tid) : 0.0f;
            float u_sq = vec64_sum(u_raw * u_raw, s_w2);
            if (tid < D) s_u[k][tid] = u_raw / fmaxf(sqrtf(u_sq), 1e-6f);

            float v_raw = (tid < D) ? load_f(raw_comp, raw_base + (2 * k + 1) * D + tid) : 0.0f;
            float v_sq = vec64_sum(v_raw * v_raw, s_w2);
            if (tid < D) s_v[k][tid] = v_raw / fmaxf(sqrtf(v_sq), 1e-6f);
        }
    }
    __syncthreads();

    if (tid == 0) {
        beta_grp[ng] = 0.5f * (s_beta[0] + s_beta[1]);
    }

    // 3. Apply rank-2 two-sided damped Householder updates in shared memory
    if (mode_id != MODE_FREEZE) {
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const float two_b = 2.0f * s_beta[k];

            // Right factor: mv[r] = sum_j s_M[r][j] * v[j]
            float acc = 0.0f;
            #pragma unroll
            for (int c = 0; c < 16; ++c) {
                acc = fmaf(s_M[r][j0 + c], s_v[k][j0 + c], acc);
            }
            acc = row4_sum(acc);
            if (q == 0) s_tmp[r] = acc;
            __syncthreads();

            // s_M[r][j] -= two_b * mv[r] * v[j]
            const float sr = -two_b * s_tmp[r];
            #pragma unroll
            for (int c = 0; c < 16; ++c) {
                s_M[r][j0 + c] = fmaf(sr, s_v[k][j0 + c], s_M[r][j0 + c]);
            }
            __syncthreads();

            // Left factor: um[r] = sum_i u[i] * s_M[i][r] (column r, stride 65 -> zero bank conflicts!)
            float acc_c = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                acc_c = fmaf(s_u[k][j0 + i], s_M[j0 + i][r], acc_c);
            }
            acc_c = row4_sum(acc_c);
            if (q == 0) s_tmp[r] = acc_c;
            __syncthreads();

            // s_M[r][j] -= two_b * u[r] * um[j]
            const float sl = -two_b * s_u[k][r];
            #pragma unroll
            for (int c = 0; c < 16; ++c) {
                s_M[r][j0 + c] = fmaf(sl, s_tmp[j0 + c], s_M[r][j0 + c]);
            }
            __syncthreads();
        }
    }

    // 4. Optional diagonal mask + M z0 (and M z1 unless no_square)
    if (mode_id == MODE_DIAGONAL) {
        #pragma unroll
        for (int c = 0; c < 16; ++c) {
            if (r != j0 + c) s_M[r][j0 + c] = 0.0f;
        }
        __syncthreads();
        if (tid < D) {
            const float diag_v = s_M[tid][tid];
            const float z1 = diag_v * s_z[tid];
            z_exec[(size_t)ng * D + tid] = diag_v * z1;
        }
    } else {
        // z1 = M z0
        float z1_acc = 0.0f;
        #pragma unroll
        for (int c = 0; c < 16; ++c) {
            z1_acc = fmaf(s_M[r][j0 + c], s_z[j0 + c], z1_acc);
        }
        z1_acc = row4_sum(z1_acc);
        if (q == 0) s_tmp[r] = z1_acc;
        __syncthreads();

        if (mode_id == MODE_NO_SQUARE) {
            if (tid < D) z_exec[(size_t)ng * D + tid] = s_tmp[tid];
        } else {
            // z2 = M z1
            float z2_acc = 0.0f;
            #pragma unroll
            for (int c = 0; c < 16; ++c) {
                z2_acc = fmaf(s_M[r][j0 + c], s_tmp[j0 + c], z2_acc);
            }
            z2_acc = row4_sum(z2_acc);
            if (q == 0) z_exec[(size_t)ng * D + r] = z2_acc;
        }
    }

    // 5. Coalesced float4 store of M_next
    float4* m_out4 = reinterpret_cast<float4*>(m_next + (size_t)ng * (D * D) + r * D + j0);
    #pragma unroll
    for (int c4 = 0; c4 < 4; ++c4) {
        const int j = j0 + c4 * 4;
        m_out4[c4] = make_float4(s_M[r][j + 0], s_M[r][j + 1], s_M[r][j + 2], s_M[r][j + 3]);
    }
}

template <typename TRaw, typename TZ>
__global__ void householder_step_bwd_kernel(
    const float* __restrict__ m_ops,       // [NG, 64, 64]
    const TRaw* __restrict__ raw_comp,     // [NG, 258]
    const TZ* __restrict__ z0_proj,        // [NG, 64]
    const float* __restrict__ g_m_next,    // [NG, 64, 64] or nullptr
    const float* __restrict__ g_z_exec,    // [NG, 64] or nullptr
    const float* __restrict__ g_beta_grp,  // [NG] or nullptr
    float* __restrict__ d_m_ops,           // [NG, 64, 64]
    TRaw* __restrict__ d_raw_comp,         // [NG, 258]
    TZ* __restrict__ d_z0_proj,            // [NG, 64]
    int mode_id
) {
    constexpr int D = 64;
    constexpr int RAW_DIM = 258;
    const int ng = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const int r = tid >> 2;
    const int q = tid & 3;
    const int j0 = q * 16;

    __shared__ float s_M[D][D + 1];   // 16,640 B: walks forward M0->M4, then exact reverse M4->M0
    __shared__ float s_dM[D][D + 1];  // 16,640 B: reverse adjoint dM
    __shared__ float s_u[2][D];
    __shared__ float s_v[2][D];
    __shared__ float s_mv[2][D];
    __shared__ float s_um[2][D];
    __shared__ float s_z0[D];
    __shared__ float s_z1[D];
    __shared__ float s_dz[D];
    __shared__ float s_vec1[D];
    __shared__ float s_vec2[D];
    __shared__ float s_beta[2];
    __shared__ float s_u_invn[2];
    __shared__ float s_v_invn[2];
    __shared__ float s_u_clamped[2]; // 1.0 if ||u_raw|| > 1e-6 else 0.0
    __shared__ float s_v_clamped[2];
    __shared__ float s_w2[2];

    // 1. Load M_in -> s_M and g_m_next -> s_dM (coalesced float4)
    const float4* m_in4 = reinterpret_cast<const float4*>(m_ops + (size_t)ng * (D * D) + r * D + j0);
    #pragma unroll
    for (int c4 = 0; c4 < 4; ++c4) {
        const float4 v4 = m_in4[c4];
        const int j = j0 + c4 * 4;
        s_M[r][j + 0] = v4.x;
        s_M[r][j + 1] = v4.y;
        s_M[r][j + 2] = v4.z;
        s_M[r][j + 3] = v4.w;
    }
    if (g_m_next != nullptr) {
        const float4* gm4 = reinterpret_cast<const float4*>(g_m_next + (size_t)ng * (D * D) + r * D + j0);
        #pragma unroll
        for (int c4 = 0; c4 < 4; ++c4) {
            const float4 v4 = gm4[c4];
            const int j = j0 + c4 * 4;
            s_dM[r][j + 0] = v4.x;
            s_dM[r][j + 1] = v4.y;
            s_dM[r][j + 2] = v4.z;
            s_dM[r][j + 3] = v4.w;
        }
    } else {
        #pragma unroll
        for (int c = 0; c < 16; ++c) s_dM[r][j0 + c] = 0.0f;
    }

    const size_t raw_base = (size_t)ng * RAW_DIM;
    if (tid < D) {
        s_z0[tid] = load_f(z0_proj, (size_t)ng * D + tid);
        s_dz[tid] = (g_z_exec != nullptr) ? g_z_exec[(size_t)ng * D + tid] : 0.0f;
    }
    if (tid < 2) {
        const float br = load_f(raw_comp, raw_base + 256 + tid);
        s_beta[tid] = (mode_id == MODE_FREEZE) ? 0.0f : (1.0f / (1.0f + expf(-br)));
    }
    if (mode_id != MODE_FREEZE) {
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            float u_raw = (tid < D) ? load_f(raw_comp, raw_base + (2 * k) * D + tid) : 0.0f;
            float u_norm = sqrtf(vec64_sum(u_raw * u_raw, s_w2));
            float u_denom = fmaxf(u_norm, 1e-6f);
            if (tid < D) s_u[k][tid] = u_raw / u_denom;
            if (tid == 0) {
                s_u_invn[k] = 1.0f / u_denom;
                s_u_clamped[k] = (u_norm > 1e-6f) ? 1.0f : 0.0f;
            }

            float v_raw = (tid < D) ? load_f(raw_comp, raw_base + (2 * k + 1) * D + tid) : 0.0f;
            float v_norm = sqrtf(vec64_sum(v_raw * v_raw, s_w2));
            float v_denom = fmaxf(v_norm, 1e-6f);
            if (tid < D) s_v[k][tid] = v_raw / v_denom;
            if (tid == 0) {
                s_v_invn[k] = 1.0f / v_denom;
                s_v_clamped[k] = (v_norm > 1e-6f) ? 1.0f : 0.0f;
            }
        }
    }
    __syncthreads();

    // 2. Recompute forward M0 -> M4 in shared memory, saving mv[k], um[k] (512 floats total)
    if (mode_id != MODE_FREEZE) {
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const float two_b = 2.0f * s_beta[k];

            float acc = 0.0f;
            #pragma unroll
            for (int c = 0; c < 16; ++c) acc = fmaf(s_M[r][j0 + c], s_v[k][j0 + c], acc);
            acc = row4_sum(acc);
            if (q == 0) s_mv[k][r] = acc;
            __syncthreads();

            const float sr = -two_b * s_mv[k][r];
            #pragma unroll
            for (int c = 0; c < 16; ++c) s_M[r][j0 + c] = fmaf(sr, s_v[k][j0 + c], s_M[r][j0 + c]);
            __syncthreads();

            float acc_c = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) acc_c = fmaf(s_u[k][j0 + i], s_M[j0 + i][r], acc_c);
            acc_c = row4_sum(acc_c);
            if (q == 0) s_um[k][r] = acc_c;
            __syncthreads();

            const float sl = -two_b * s_u[k][r];
            #pragma unroll
            for (int c = 0; c < 16; ++c) s_M[r][j0 + c] = fmaf(sl, s_um[k][j0 + c], s_M[r][j0 + c]);
            __syncthreads();
        }
    }

    // 3. Execution backward (M_exec -> d_z0 and add into s_dM; keep full M4 intact in s_M!)
    if (mode_id == MODE_DIAGONAL) {
        if (tid < D) {
            const float md = s_M[tid][tid];
            const float z1 = md * s_z0[tid];
            const float dz2 = s_dz[tid];
            const float dz1 = md * dz2;
            store_f(d_z0_proj, (size_t)ng * D + tid, md * dz1);
            s_vec1[tid] = dz2 * z1 + dz1 * s_z0[tid]; // dM_exec_diag
        }
        __syncthreads();
        #pragma unroll
        for (int c = 0; c < 16; ++c) {
            const int j = j0 + c;
            if (r == j) {
                s_dM[r][j] += s_vec1[r];
            } else {
                s_dM[r][j] = 0.0f;
            }
        }
        __syncthreads();
    } else if (mode_id == MODE_NO_SQUARE) {
        // z1 = M z0 -> dz0 = M^T dz, dM += dz @ z0^T
        float acc_z = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) acc_z = fmaf(s_M[j0 + i][r], s_dz[j0 + i], acc_z);
        acc_z = row4_sum(acc_z);
        if (q == 0) store_f(d_z0_proj, (size_t)ng * D + r, acc_z);

        const float dzr = s_dz[r];
        #pragma unroll
        for (int c = 0; c < 16; ++c) s_dM[r][j0 + c] = fmaf(dzr, s_z0[j0 + c], s_dM[r][j0 + c]);
        __syncthreads();
    } else {
        // z1 = M z0, z2 = M z1
        float z1_acc = 0.0f;
        #pragma unroll
        for (int c = 0; c < 16; ++c) z1_acc = fmaf(s_M[r][j0 + c], s_z0[j0 + c], z1_acc);
        z1_acc = row4_sum(z1_acc);
        if (q == 0) s_z1[r] = z1_acc;
        __syncthreads();

        // dz1 = M^T dz2
        float dz1_acc = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) dz1_acc = fmaf(s_M[j0 + i][r], s_dz[j0 + i], dz1_acc);
        dz1_acc = row4_sum(dz1_acc);
        if (q == 0) s_vec1[r] = dz1_acc; // s_vec1 = dz1
        __syncthreads();

        // dz0 = M^T dz1
        float dz0_acc = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) dz0_acc = fmaf(s_M[j0 + i][r], s_vec1[j0 + i], dz0_acc);
        dz0_acc = row4_sum(dz0_acc);
        if (q == 0) store_f(d_z0_proj, (size_t)ng * D + r, dz0_acc);

        // dM += dz2 @ z1^T + dz1 @ z0^T
        const float dz2r = s_dz[r];
        const float dz1r = s_vec1[r];
        #pragma unroll
        for (int c = 0; c < 16; ++c) {
            const int j = j0 + c;
            s_dM[r][j] = fmaf(dz2r, s_z1[j], fmaf(dz1r, s_z0[j], s_dM[r][j]));
        }
        __syncthreads();
    }

    // 4. Reverse Householder updates: k = 1 then k = 0 (walking s_M exactly backwards M4 -> M0!)
    if (mode_id == MODE_FREEZE) {
        // Zero d_raw_comp for freeze mode
        for (int idx = tid; idx < RAW_DIM; idx += 256) {
            store_f(d_raw_comp, raw_base + idx, 0.0f);
        }
    } else {
        const float g_bg = (g_beta_grp != nullptr) ? (0.5f * g_beta_grp[ng]) : 0.0f;

        #pragma unroll
        for (int k = 1; k >= 0; --k) {
            const float beta = s_beta[k];
            const float two_b = 2.0f * beta;

            // --- Adjoint of Left factor: M_out = M_mid - 2*b * u * um^T ---
            // Reconstruct M_mid in-place: s_M += 2*b * u * um^T
            const float sl_inv = two_b * s_u[k][r];
            #pragma unroll
            for (int c = 0; c < 16; ++c) {
                s_M[r][j0 + c] = fmaf(sl_inv, s_um[k][j0 + c], s_M[r][j0 + c]);
            }
            // w[r] = (u^T dM)[r] = sum_i u[i] * s_dM[i][r]
            float w_acc = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) w_acc = fmaf(s_u[k][j0 + i], s_dM[j0 + i][r], w_acc);
            w_acc = row4_sum(w_acc);
            if (q == 0) s_vec1[r] = w_acc; // s_vec1 = w = u^T dM

            // du1[r] = -2*b * (dM @ um)[r]
            float du1_acc = 0.0f;
            #pragma unroll
            for (int c = 0; c < 16; ++c) du1_acc = fmaf(s_dM[r][j0 + c], s_um[k][j0 + c], du1_acc);
            du1_acc = -two_b * row4_sum(du1_acc);
            if (q == 0) s_vec2[r] = du1_acc;
            __syncthreads();

            // d_beta_L = -2 * dot(w, um)
            const float db_l = -2.0f * vec64_sum((tid < D) ? (s_vec1[tid] * s_um[k][tid]) : 0.0f, s_w2);

            // du2[r] = -2*b * (M_mid @ w)[r] -> du_total = du1 + du2
            float du2_acc = 0.0f;
            #pragma unroll
            for (int c = 0; c < 16; ++c) du2_acc = fmaf(s_M[r][j0 + c], s_vec1[j0 + c], du2_acc);
            du2_acc = -two_b * row4_sum(du2_acc);
            if (q == 0) s_vec2[r] += du2_acc; // s_vec2 = d_u_norm
            __syncthreads();

            // Backprop d_u_norm through F.normalize -> write d_raw_comp[2*k]
            const float u_dot = vec64_sum((tid < D) ? (s_u[k][tid] * s_vec2[tid]) : 0.0f, s_w2);
            if (tid < D) {
                const float du_raw = (s_vec2[tid] - s_u_clamped[k] * u_dot * s_u[k][tid]) * s_u_invn[k];
                store_f(d_raw_comp, raw_base + (2 * k) * D + tid, du_raw);
            }

            // Update dM -> dM_mid: s_dM[r][j] -= 2*b * u[r] * w[j]
            const float su_dm = -two_b * s_u[k][r];
            #pragma unroll
            for (int c = 0; c < 16; ++c) {
                s_dM[r][j0 + c] = fmaf(su_dm, s_vec1[j0 + c], s_dM[r][j0 + c]);
            }
            __syncthreads();

            // --- Adjoint of Right factor: M_mid = M_prev - 2*b * mv * v^T ---
            // Reconstruct M_prev in-place: s_M += 2*b * mv * v^T
            const float sr_inv = two_b * s_mv[k][r];
            #pragma unroll
            for (int c = 0; c < 16; ++c) {
                s_M[r][j0 + c] = fmaf(sr_inv, s_v[k][j0 + c], s_M[r][j0 + c]);
            }
            // qv[r] = (dM_mid @ v)[r] = sum_j s_dM[r][j] * v[j]
            float q_acc = 0.0f;
            #pragma unroll
            for (int c = 0; c < 16; ++c) q_acc = fmaf(s_dM[r][j0 + c], s_v[k][j0 + c], q_acc);
            q_acc = row4_sum(q_acc);
            if (q == 0) s_vec1[r] = q_acc; // s_vec1 = qv = dM_mid @ v

            // dv1[r] = -2*b * (mv^T dM_mid)[r]
            float dv1_acc = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) dv1_acc = fmaf(s_mv[k][j0 + i], s_dM[j0 + i][r], dv1_acc);
            dv1_acc = -two_b * row4_sum(dv1_acc);
            if (q == 0) s_vec2[r] = dv1_acc;
            __syncthreads();

            // d_beta_R = -2 * dot(qv, mv)
            const float db_r = -2.0f * vec64_sum((tid < D) ? (s_vec1[tid] * s_mv[k][tid]) : 0.0f, s_w2);

            // dv2[r] = -2*b * (qv^T M_prev)[r] -> dv_total = dv1 + dv2
            float dv2_acc = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) dv2_acc = fmaf(s_vec1[j0 + i], s_M[j0 + i][r], dv2_acc);
            dv2_acc = -two_b * row4_sum(dv2_acc);
            if (q == 0) s_vec2[r] += dv2_acc; // s_vec2 = d_v_norm
            __syncthreads();

            // Backprop d_v_norm through F.normalize -> write d_raw_comp[2*k + 1]
            const float v_dot = vec64_sum((tid < D) ? (s_v[k][tid] * s_vec2[tid]) : 0.0f, s_w2);
            if (tid < D) {
                const float dv_raw = (s_vec2[tid] - s_v_clamped[k] * v_dot * s_v[k][tid]) * s_v_invn[k];
                store_f(d_raw_comp, raw_base + (2 * k + 1) * D + tid, dv_raw);
            }
            if (tid == 0) {
                const float db_raw = (db_l + db_r + g_bg) * beta * (1.0f - beta);
                store_f(d_raw_comp, raw_base + 256 + k, db_raw);
            }

            // Update dM_mid -> dM_prev: s_dM[r][j] -= 2*b * qv[r] * v[j]
            const float sq_dm = -two_b * s_vec1[r];
            #pragma unroll
            for (int c = 0; c < 16; ++c) {
                s_dM[r][j0 + c] = fmaf(sq_dm, s_v[k][j0 + c], s_dM[r][j0 + c]);
            }
            __syncthreads();
        }
    }

    // 5. Coalesced float4 store of d_m_ops
    float4* dm_out4 = reinterpret_cast<float4*>(d_m_ops + (size_t)ng * (D * D) + r * D + j0);
    #pragma unroll
    for (int c4 = 0; c4 < 4; ++c4) {
        const int j = j0 + c4 * 4;
        dm_out4[c4] = make_float4(s_dM[r][j + 0], s_dM[r][j + 1], s_dM[r][j + 2], s_dM[r][j + 3]);
    }
}

// ============================================================================
// Op 2: cuttlefish_lane_pool (K=4 weighted readout)
// ============================================================================

template <typename T>
__global__ void lane_pool_fwd_kernel(
    const T* __restrict__ lanes,     // [N, 4, D]
    const float* __restrict__ w_ro,  // [4, D]
    const float* __restrict__ b_ro,  // [4]
    T* __restrict__ pooled,          // [N, D]
    float* __restrict__ rstd_out,    // [N, 4] or nullptr
    float* __restrict__ w_out_saved, // [N, 4] or nullptr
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
        s_wout[0] = e0 * inv;
        s_wout[1] = e1 * inv;
        s_wout[2] = e2 * inv;
        s_wout[3] = e3 * inv;
        if (w_out_saved != nullptr) {
            w_out_saved[(size_t)n * 4 + 0] = s_wout[0];
            w_out_saved[(size_t)n * 4 + 1] = s_wout[1];
            w_out_saved[(size_t)n * 4 + 2] = s_wout[2];
            w_out_saved[(size_t)n * 4 + 3] = s_wout[3];
        }
    }
    __syncthreads();

    const float w0 = s_wout[0], w1 = s_wout[1], w2 = s_wout[2], w3 = s_wout[3];
    for (int p = tid; p < P; p += blockDim.x) {
        const float2 l0 = load_pair(lanes, base4 + (size_t)0 * P + p);
        const float2 l1 = load_pair(lanes, base4 + (size_t)1 * P + p);
        const float2 l2 = load_pair(lanes, base4 + (size_t)2 * P + p);
        const float2 l3 = load_pair(lanes, base4 + (size_t)3 * P + p);
        store_pair(
            pooled,
            base1 + p,
            w0 * l0.x + w1 * l1.x + w2 * l2.x + w3 * l3.x,
            w0 * l0.y + w1 * l1.y + w2 * l2.y + w3 * l3.y
        );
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
    float* __restrict__ part_w, // [G, 4 * D]
    float* __restrict__ part_b, // [G, 4]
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
                // d_w_ro[k, d] += gsc * (lv * r)
                part_w[(size_t)bid * (4 * D) + k * D + 2 * p] += gsc * lv.x * r;
                part_w[(size_t)bid * (4 * D) + k * D + 2 * p + 1] += gsc * lv.y * r;
                // d_lanes from RMSNorm(lanes) . w_ro: gsc * r * (wv - lv * (dot_lw * r^2 / D))
                const float coeff = lw_tot[k] * (r * r) / (float)D;
                const float dlx = wo[k] * gp.x + gsc * r * (wv.x - coeff * lv.x);
                const float dly = wo[k] * gp.y + gsc * r * (wv.y - coeff * lv.y);
                store_pair(d_lanes, base4 + (size_t)k * P + p, dlx, dly);
            }
        }
    }
    if (tid == 0) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) part_b[(size_t)bid * 4 + k] = acc_b[k];
    }
}

// ============================================================================
// Op 3: cuttlefish_lane_scatter_add (RMS(h_op) -> tanh(W_write) -> lanes + w * u_op)
// ============================================================================

template <typename T>
__global__ void lane_scatter_add_fwd_kernel(
    const T* __restrict__ lanes,     // [N, 4, D]
    const T* __restrict__ h_op,      // [N, D]
    const T* __restrict__ u_op,      // [N, D]
    const float* __restrict__ w_wr,  // [4, D]
    const float* __restrict__ b_wr,  // [4]
    T* __restrict__ out,             // [N, 4, D]
    float* __restrict__ rstd_out,    // [N] or nullptr
    float* __restrict__ w_lane_out,  // [N, 4] or nullptr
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
        const float2 hv = load_pair(h_op, base1 + p);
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
        const float s = block_sum<8>(dot[k], s_warp) * rstd + b_wr[k];
        wl[k] = tanhf(s);
        if (tid == 0 && w_lane_out != nullptr) w_lane_out[(size_t)n * 4 + k] = wl[k];
    }

    for (int p = tid; p < P; p += blockDim.x) {
        const float2 uv = load_pair(u_op, base1 + p);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 lv = load_pair(lanes, base4 + (size_t)k * P + p);
            store_pair(out, base4 + (size_t)k * P + p, fmaf(wl[k], uv.x, lv.x), fmaf(wl[k], uv.y, lv.y));
        }
    }
}

template <typename T>
__global__ void lane_scatter_add_bwd_kernel(
    const T* __restrict__ h_op,
    const T* __restrict__ u_op,
    const float* __restrict__ w_wr,
    const float* __restrict__ rstd_b,
    const float* __restrict__ w_lane_b,
    const T* __restrict__ dout,
    T* __restrict__ d_h_op,
    T* __restrict__ d_u_op,
    float* __restrict__ part_w, // [G, 4 * D]
    float* __restrict__ part_b, // [G, 4]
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
            const float2 uv = load_pair(u_op, base1 + p);
            float dux = 0.0f, duy = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 gv = load_pair(dout, base4 + (size_t)k * P + p);
                dux = fmaf(wl[k], gv.x, dux);
                duy = fmaf(wl[k], gv.y, duy);
                gwl[k] += gv.x * uv.x + gv.y * uv.y;
            }
            store_pair(d_u_op, base1 + p, dux, duy);
        }

        float gs[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float g_tot = block_sum<8>(gwl[k], s_warp);
            gs[k] = g_tot * (1.0f - wl[k] * wl[k]);
            if (tid == 0) acc_b[k] += gs[k];
        }

        // Backprop gs through linear(RMS(h_op), w_wr) -> d_h_op, part_w
        float dot_h = 0.0f;
        for (int p = tid; p < P; p += blockDim.x) {
            const float2 hv = load_pair(h_op, base1 + p);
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
            const float2 hv = load_pair(h_op, base1 + p);
            float ghx = 0.0f, ghy = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 wv = load_pair(w_wr, (size_t)k * P + p);
                ghx = fmaf(gs[k], wv.x, ghx);
                ghy = fmaf(gs[k], wv.y, ghy);
            }
            store_pair(d_h_op, base1 + p, r * (ghx - coeff * hv.x), r * (ghy - coeff * hv.y));
        }
    }
    if (tid == 0) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) part_b[(size_t)bid * 4 + k] = acc_b[k];
    }
}

// ============================================================================
// Op 4: cuttlefish_comp_rms_cat (concat(RMS(p_a), RMS(p_a - h_sync)))
// ============================================================================

template <typename T>
__global__ void comp_rms_cat_fwd_kernel(
    const T* __restrict__ p_a,
    const T* __restrict__ h_sync,
    T* __restrict__ out,
    float* __restrict__ rp_out,
    float* __restrict__ rd_out,
    int D,
    float eps
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int P = D >> 1;
    const size_t base_p = (size_t)row * P;
    const size_t out_p = (size_t)row * (2 * P);

    __shared__ float s_warp[8];
    float sq_p = 0.0f, sq_d = 0.0f;
    for (int p = tid; p < P; p += blockDim.x) {
        const float2 pv = load_pair(p_a, base_p + p);
        const float2 hv = load_pair(h_sync, base_p + p);
        const float dx = pv.x - hv.x, dy = pv.y - hv.y;
        sq_p += pv.x * pv.x + pv.y * pv.y;
        sq_d += dx * dx + dy * dy;
    }
    const float rp = rsqrtf(block_sum<8>(sq_p, s_warp) / (float)D + eps);
    const float rd = rsqrtf(block_sum<8>(sq_d, s_warp) / (float)D + eps);
    if (tid == 0) {
        if (rp_out != nullptr) rp_out[row] = rp;
        if (rd_out != nullptr) rd_out[row] = rd;
    }
    for (int p = tid; p < P; p += blockDim.x) {
        const float2 pv = load_pair(p_a, base_p + p);
        const float2 hv = load_pair(h_sync, base_p + p);
        store_pair(out, out_p + p, pv.x * rp, pv.y * rp);
        store_pair(out, out_p + P + p, (pv.x - hv.x) * rd, (pv.y - hv.y) * rd);
    }
}

template <typename T>
__global__ void comp_rms_cat_bwd_kernel(
    const T* __restrict__ p_a,
    const T* __restrict__ h_sync,
    const float* __restrict__ rp_b,
    const float* __restrict__ rd_b,
    const T* __restrict__ dout,
    T* __restrict__ dp,
    T* __restrict__ dh,
    int D
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int P = D >> 1;
    const size_t base_p = (size_t)row * P;
    const size_t out_p = (size_t)row * (2 * P);

    __shared__ float s_warp[8];
    float dot_p = 0.0f, dot_d = 0.0f;
    for (int p = tid; p < P; p += blockDim.x) {
        const float2 pv = load_pair(p_a, base_p + p);
        const float2 hv = load_pair(h_sync, base_p + p);
        const float2 gp = load_pair(dout, out_p + p);
        const float2 gd = load_pair(dout, out_p + P + p);
        dot_p += pv.x * gp.x + pv.y * gp.y;
        dot_d += (pv.x - hv.x) * gd.x + (pv.y - hv.y) * gd.y;
    }
    const float rp = rp_b[row];
    const float rd = rd_b[row];
    const float cp = block_sum<8>(dot_p, s_warp) * (rp * rp) / (float)D;
    const float cd = block_sum<8>(dot_d, s_warp) * (rd * rd) / (float)D;

    for (int p = tid; p < P; p += blockDim.x) {
        const float2 pv = load_pair(p_a, base_p + p);
        const float2 hv = load_pair(h_sync, base_p + p);
        const float2 gp = load_pair(dout, out_p + p);
        const float2 gd = load_pair(dout, out_p + P + p);
        const float dx = pv.x - hv.x, dy = pv.y - hv.y;
        const float gdx = rd * (gd.x - cd * dx);
        const float gdy = rd * (gd.y - cd * dy);
        store_pair(dp, base_p + p, rp * (gp.x - cp * pv.x) + gdx, rp * (gp.y - cp * pv.y) + gdy);
        store_pair(dh, base_p + p, -gdx, -gdy);
    }
}

// ============================================================================
// Op 5: cuttlefish_rms_free (supports independent input/output dtype)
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
// Op 6: cuttlefish_swiglu (vectorized bf16x2 / fp32)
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
    const __nv_bfloat162* __restrict__ gate,
    const __nv_bfloat162* __restrict__ up,
    const __nv_bfloat162* __restrict__ dout,
    __nv_bfloat162* __restrict__ dgate,
    __nv_bfloat162* __restrict__ dup,
    size_t n2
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

std::vector<torch::Tensor> householder_step_fwd(
    torch::Tensor m_ops, torch::Tensor raw_comp, torch::Tensor z0_proj, int64_t mode_id
) {
    auto m_c = m_ops.contiguous();
    auto r_c = raw_comp.contiguous();
    auto z_c = z0_proj.contiguous();
    const int NG = (int)m_c.size(0);
    TORCH_CHECK(m_c.size(1) == 64 && m_c.size(2) == 64, "Expected m_ops [NG, 64, 64]");
    TORCH_CHECK(r_c.size(1) == 258, "Expected raw_comp [NG, 258]");
    auto f32_opts = m_c.options().dtype(torch::kFloat32);
    auto m_next = torch::empty_like(m_c, f32_opts);
    auto z_exec = torch::empty({NG, 64}, f32_opts);
    auto beta_grp = torch::empty({NG}, f32_opts);
    if (NG == 0) return {m_next, z_exec, beta_grp};
    auto stream = at::cuda::getCurrentCUDAStream();

    auto dispatch_r = [&](auto* rp) {
        using TR = std::remove_const_t<std::remove_pointer_t<decltype(rp)>>;
        if (z_c.scalar_type() == torch::kBFloat16) {
            householder_step_fwd_kernel<TR, __nv_bfloat16><<<NG, 256, 0, stream>>>(
                m_c.data_ptr<float>(), rp,
                reinterpret_cast<const __nv_bfloat16*>(z_c.data_ptr<at::BFloat16>()),
                m_next.data_ptr<float>(), z_exec.data_ptr<float>(), beta_grp.data_ptr<float>(), (int)mode_id
            );
        } else {
            householder_step_fwd_kernel<TR, float><<<NG, 256, 0, stream>>>(
                m_c.data_ptr<float>(), rp, z_c.data_ptr<float>(),
                m_next.data_ptr<float>(), z_exec.data_ptr<float>(), beta_grp.data_ptr<float>(), (int)mode_id
            );
        }
    };
    if (r_c.scalar_type() == torch::kBFloat16) {
        dispatch_r(reinterpret_cast<const __nv_bfloat16*>(r_c.data_ptr<at::BFloat16>()));
    } else {
        dispatch_r(r_c.data_ptr<float>());
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {m_next, z_exec, beta_grp};
}

std::vector<torch::Tensor> householder_step_bwd(
    torch::Tensor m_ops,
    torch::Tensor raw_comp,
    torch::Tensor z0_proj,
    torch::Tensor g_m_next,
    torch::Tensor g_z_exec,
    torch::Tensor g_beta_grp,
    int64_t mode_id
) {
    auto m_c = m_ops.contiguous();
    auto r_c = raw_comp.contiguous();
    auto z_c = z0_proj.contiguous();
    auto gm_c = g_m_next.numel() > 0 ? g_m_next.contiguous() : g_m_next;
    auto gz_c = g_z_exec.numel() > 0 ? g_z_exec.contiguous() : g_z_exec;
    auto gb_c = g_beta_grp.numel() > 0 ? g_beta_grp.contiguous() : g_beta_grp;

    const int NG = (int)m_c.size(0);
    auto d_m = torch::empty_like(m_c);
    auto d_r = torch::empty_like(r_c);
    auto d_z = torch::empty_like(z_c);
    if (NG == 0) return {d_m, d_r, d_z};
    auto stream = at::cuda::getCurrentCUDAStream();

    const float* gm_ptr = gm_c.numel() > 0 ? gm_c.data_ptr<float>() : nullptr;
    const float* gz_ptr = gz_c.numel() > 0 ? gz_c.data_ptr<float>() : nullptr;
    const float* gb_ptr = gb_c.numel() > 0 ? gb_c.data_ptr<float>() : nullptr;

    auto dispatch_r = [&](auto* rp, auto* drp) {
        using TR = std::remove_const_t<std::remove_pointer_t<decltype(rp)>>;
        if (z_c.scalar_type() == torch::kBFloat16) {
            householder_step_bwd_kernel<TR, __nv_bfloat16><<<NG, 256, 0, stream>>>(
                m_c.data_ptr<float>(), rp,
                reinterpret_cast<const __nv_bfloat16*>(z_c.data_ptr<at::BFloat16>()),
                gm_ptr, gz_ptr, gb_ptr,
                d_m.data_ptr<float>(), drp,
                reinterpret_cast<__nv_bfloat16*>(d_z.data_ptr<at::BFloat16>()), (int)mode_id
            );
        } else {
            householder_step_bwd_kernel<TR, float><<<NG, 256, 0, stream>>>(
                m_c.data_ptr<float>(), rp, z_c.data_ptr<float>(),
                gm_ptr, gz_ptr, gb_ptr,
                d_m.data_ptr<float>(), drp, d_z.data_ptr<float>(), (int)mode_id
            );
        }
    };
    if (r_c.scalar_type() == torch::kBFloat16) {
        dispatch_r(
            reinterpret_cast<const __nv_bfloat16*>(r_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(d_r.data_ptr<at::BFloat16>())
        );
    } else {
        dispatch_r(r_c.data_ptr<float>(), d_r.data_ptr<float>());
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {d_m, d_r, d_z};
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
    torch::Tensor lanes, torch::Tensor h_op, torch::Tensor u_op,
    torch::Tensor w_wr, torch::Tensor b_wr, double eps, bool need_saved
) {
    auto l_c = lanes.contiguous();
    auto h_c = h_op.contiguous();
    auto u_c = u_op.contiguous();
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
    torch::Tensor h_op, torch::Tensor u_op, torch::Tensor w_wr,
    torch::Tensor rstd, torch::Tensor w_lane, torch::Tensor dout
) {
    auto h_c = h_op.contiguous();
    auto u_c = u_op.contiguous();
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

std::vector<torch::Tensor> comp_rms_cat_fwd(torch::Tensor p_a, torch::Tensor h_sync, double eps, bool need_saved) {
    auto p_c = p_a.contiguous();
    auto h_c = h_sync.contiguous();
    const int N = (int)p_c.size(0);
    const int D = (int)p_c.size(1);
    auto f32_opts = p_c.options().dtype(torch::kFloat32);
    auto out = torch::empty({N, 2 * D}, p_c.options());
    auto rp = need_saved ? torch::empty({N}, f32_opts) : torch::empty({0}, f32_opts);
    auto rd = need_saved ? torch::empty({N}, f32_opts) : torch::empty({0}, f32_opts);
    if (N == 0) return {out, rp, rd};
    auto stream = at::cuda::getCurrentCUDAStream();
    float* rp_ptr = need_saved ? rp.data_ptr<float>() : nullptr;
    float* rd_ptr = need_saved ? rd.data_ptr<float>() : nullptr;
    if (p_c.scalar_type() == torch::kBFloat16) {
        comp_rms_cat_fwd_kernel<__nv_bfloat16><<<N, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(p_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(h_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            rp_ptr, rd_ptr, D, (float)eps
        );
    } else {
        comp_rms_cat_fwd_kernel<float><<<N, 256, 0, stream>>>(
            p_c.data_ptr<float>(), h_c.data_ptr<float>(), out.data_ptr<float>(),
            rp_ptr, rd_ptr, D, (float)eps
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out, rp, rd};
}

std::vector<torch::Tensor> comp_rms_cat_bwd(
    torch::Tensor p_a, torch::Tensor h_sync, torch::Tensor rp, torch::Tensor rd, torch::Tensor dout
) {
    auto p_c = p_a.contiguous();
    auto h_c = h_sync.contiguous();
    auto rp_c = rp.contiguous();
    auto rd_c = rd.contiguous();
    auto do_c = dout.contiguous();
    const int N = (int)p_c.size(0);
    const int D = (int)p_c.size(1);
    auto dp = torch::empty_like(p_c);
    auto dh = torch::empty_like(h_c);
    if (N == 0) return {dp, dh};
    auto stream = at::cuda::getCurrentCUDAStream();
    if (p_c.scalar_type() == torch::kBFloat16) {
        comp_rms_cat_bwd_kernel<__nv_bfloat16><<<N, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(p_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(h_c.data_ptr<at::BFloat16>()),
            rp_c.data_ptr<float>(), rd_c.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(do_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(dp.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(dh.data_ptr<at::BFloat16>()),
            D
        );
    } else {
        comp_rms_cat_bwd_kernel<float><<<N, 256, 0, stream>>>(
            p_c.data_ptr<float>(), h_c.data_ptr<float>(), rp_c.data_ptr<float>(), rd_c.data_ptr<float>(),
            do_c.data_ptr<float>(), dp.data_ptr<float>(), dh.data_ptr<float>(), D
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dp, dh};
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
    m.def("householder_step_fwd", &householder_step_fwd);
    m.def("householder_step_bwd", &householder_step_bwd);
    m.def("lane_pool_fwd", &lane_pool_fwd);
    m.def("lane_pool_bwd", &lane_pool_bwd);
    m.def("lane_scatter_add_fwd", &lane_scatter_add_fwd);
    m.def("lane_scatter_add_bwd", &lane_scatter_add_bwd);
    m.def("comp_rms_cat_fwd", &comp_rms_cat_fwd);
    m.def("comp_rms_cat_bwd", &comp_rms_cat_bwd);
    m.def("rms_free_fwd", &rms_free_fwd);
    m.def("rms_free_bwd", &rms_free_bwd);
    m.def("swiglu_fwd", &swiglu_fwd);
    m.def("swiglu_bwd", &swiglu_bwd);
}
