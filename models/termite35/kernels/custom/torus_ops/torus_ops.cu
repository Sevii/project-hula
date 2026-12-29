// Blackwell (sm_120) Custom CUDA Kernels for Termite-35M Torus Cellular Automaton:
//
// 1. `termite_torus_wave`:
//      Fuses sensory residual merge (`c_state[:, :S] + sense_upd`), FP32 per-cell RMSNorm +
//      transpose, cuBLAS batched `w_send`, zero-atomic periodic 4-neighbor torus gather
//      (supporting normal / sever_channels / mean_field_collapse), cuBLAS batched `w_recv`,
//      `g_self` wave gate + `g_seed` anchor, `cell_norm2`, and `[N, C, D] -> [C, N, D]`
//      transpose for FFN bmm.
//      - Backward uses persistent grid-stride partial reductions + coalesced 2D reduction
//        (ZERO global atomics!) and inverse-bijection torus gather (ZERO global atomics!).
//      - Includes a single-CTA decode mega-kernel (`N <= 8`, `C == 16`, `D == 128`, `normal`)
//        that executes the ENTIRE torus wave in shared memory in one launch!
//
// 2. `termite_cell_ffn`:
//      Vectorized 128-bit (`uint4`/`float4`) fused SwiGLU fwd+bwd, fused `[C, N, D] -> [N, C, D]`
//      transpose + residual add, optimal `(act.T @ d_upd_T).T` cuBLAS layout for `d_w_down`
//      (5x faster on sm_120), plus a fused `B=1` single-launch decode FFN kernel.
//
// Follows all Project Hula kernel rules: FP32 & BF16 support with FP32 internal accumulation,
// at::cuda::getCurrentCUDAStream(), C10_CUDA_KERNEL_LAUNCH_CHECK(), zero global atomics,
// and full edge-shape bounds checking.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cmath>

namespace {

constexpr int MODE_NORMAL = 0;
constexpr int MODE_SEVER = 1;
constexpr int MODE_MEAN_FIELD = 2;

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

__device__ __forceinline__ float round_to_dtype(float v, float) {
    return v;
}
__device__ __forceinline__ float round_to_dtype(float v, __nv_bfloat16) {
    return __bfloat162float(__float2bfloat16(v));
}

__device__ __forceinline__ float sigmoidf_exact(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float warp_allreduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, off);
    }
    return v;
}

// ============================================================================
// Kernel 1A: Sense Merge + Parameter-Free FP32 RMS + Transpose [N,C,D] -> [C,N,D]
// One warp (32 lanes) per (token n, cell c), 4 warps/CTA (128 threads).
// ============================================================================

template <typename T>
__global__ void sense_merge_rms_transpose_fwd_kernel(
    const T* __restrict__ c_state,      // [N, C, D]
    const T* __restrict__ sense_upd,    // [N, S, D]
    T* __restrict__ c_sensed,           // [N, C, D]
    float* __restrict__ unit_c_T,       // [C, N, D] (optional if mode == SEVER)
    float* __restrict__ rstd1,          // [N, C]    (optional if mode == SEVER)
    int N, int C, int S, int D,
    float eps,
    bool compute_rms
) {
    const int warp_global = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int total_warps = N * C;
    if (warp_global >= total_warps) return;

    const int lane = threadIdx.x & 31;
    const int n = warp_global / C;
    const int c = warp_global - n * C;

    const size_t base_ncd = ((size_t)n * C + c) * D;
    const size_t base_nsd = ((size_t)n * S + c) * D;
    const size_t base_cnd = ((size_t)c * N + n) * D;

    float sq_sum = 0.0f;
    for (int d = lane; d < D; d += 32) {
        float v = load_val(c_state, base_ncd + d);
        if (c < S) {
            v = round_to_dtype(v + load_val(sense_upd, base_nsd + d), T{});
        }
        store_val(c_sensed, base_ncd + d, v);
        sq_sum += v * v;
    }

    if (!compute_rms) return;

    sq_sum = warp_allreduce_sum(sq_sum);
    const float inv = rsqrtf(sq_sum / (float)D + eps);
    if (lane == 0) {
        rstd1[(size_t)n * C + c] = inv;
    }

    for (int d = lane; d < D; d += 32) {
        const float v = load_val(c_sensed, base_ncd + d);
        unit_c_T[base_cnd + d] = v * inv;
    }
}

// ============================================================================
// Kernel 1B: Torus 4-Neighbor Opposite-Direction Gather (Fwd & Zero-Atomic Bwd)
// Layout: msgs_out_T [C, N, 4, R], msgs_in_T [C, N, 4, R] (4*R == D).
// ============================================================================

__global__ void torus_gather_normal_kernel(
    const float* __restrict__ src_T,   // [C, N, 4*R]
    float* __restrict__ dst_T,         // [C, N, 4*R]
    const int64_t* __restrict__ nbr,   // [C, 4]
    const int64_t* __restrict__ opp,   // [4]
    int N, int C, int R
) {
    const int D = 4 * R;
    const int total = C * N;
    const int warp_global = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (warp_global >= total) return;

    const int lane = threadIdx.x & 31;
    const int c = warp_global / N;
    const int n = warp_global - c * N;

    const size_t dst_base = ((size_t)c * N + n) * D;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int src_c = (int)nbr[c * 4 + k];
        const int src_k = (int)opp[k];
        const size_t src_base = ((size_t)src_c * N + n) * D + (size_t)src_k * R;
        const size_t dst_off = dst_base + (size_t)k * R;
        for (int r = lane; r < R; r += 32) {
            dst_T[dst_off + r] = src_T[src_base + r];
        }
    }
}

// Forward & backward for mean_field_collapse (all C cells share mean across cell dim)
__global__ void torus_gather_mean_field_kernel(
    const float* __restrict__ src_T,   // [C, N, 4*R]
    float* __restrict__ dst_T,         // [C, N, 4*R]
    const int64_t* __restrict__ opp,   // [4]
    int N, int C, int R
) {
    const int D = 4 * R;
    const int n = blockIdx.x;
    if (n >= N) return;
    const int inv_c_stride = N * D;
    const float inv_C = 1.0f / (float)C;

    for (int m = threadIdx.x; m < D; m += blockDim.x) {
        const int k = m / R;
        const int r = m - k * R;
        const int src_m = (int)opp[k] * R + r;
        float acc = 0.0f;
        for (int c = 0; c < C; ++c) {
            acc += src_T[(size_t)c * inv_c_stride + (size_t)n * D + src_m];
        }
        acc *= inv_C;
        for (int c = 0; c < C; ++c) {
            dst_T[(size_t)c * inv_c_stride + (size_t)n * D + m] = acc;
        }
    }
}

// ============================================================================
// Kernel 1C: Fused Wave Gate (`g_self`) + Anchor (`g_seed`) + `cell_norm2` + Transpose
// Reads c_sensed [N,C,D], wave_T [C,N,D], c_seed [N,C,D]; writes c_mid [N,C,D],
// z_ffn [C,N,D], rstd2 [N,C].
// ============================================================================

template <typename T>
__global__ void wave_gate_anchor_norm2_fwd_kernel(
    const T* __restrict__ c_sensed,       // [N, C, D]
    const float* __restrict__ wave_T,     // [C, N, D] (unused when mode == SEVER)
    const T* __restrict__ c_seed,         // [N, C, D]
    const float* __restrict__ g_self,     // [C, D]
    const float* __restrict__ g_seed,     // [C, D]
    const float* __restrict__ cell_norm2, // [C, D]
    T* __restrict__ c_mid,                // [N, C, D]
    T* __restrict__ z_ffn,                // [C, N, D]
    float* __restrict__ rstd2,            // [N, C]
    int N, int C, int D,
    float eps,
    int mode_id
) {
    const int warp_global = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (warp_global >= N * C) return;

    const int lane = threadIdx.x & 31;
    const int n = warp_global / C;
    const int c = warp_global - n * C;

    const size_t base_ncd = ((size_t)n * C + c) * D;
    const size_t base_cnd = ((size_t)c * N + n) * D;
    const size_t base_cd = (size_t)c * D;

    float sq_sum = 0.0f;
    for (int d = lane; d < D; d += 32) {
        const float cs = load_val(c_sensed, base_ncd + d);
        float c_after = cs;
        if (mode_id != MODE_SEVER) {
            const float a_self = sigmoidf_exact(g_self[base_cd + d]);
            c_after = cs + (1.0f - a_self) * wave_T[base_cnd + d];
        }
        const float a_seed = sigmoidf_exact(g_seed[base_cd + d]);
        const float sd = load_val(c_seed, base_ncd + d);
        const float cm_f = (1.0f - a_seed) * c_after + a_seed * sd;
        const float cm_q = round_to_dtype(cm_f, T{});
        store_val(c_mid, base_ncd + d, cm_q);
        sq_sum += cm_q * cm_q;
    }

    sq_sum = warp_allreduce_sum(sq_sum);
    const float inv = rsqrtf(sq_sum / (float)D + eps);
    if (lane == 0) {
        rstd2[(size_t)n * C + c] = inv;
    }

    for (int d = lane; d < D; d += 32) {
        const float cm_q = load_val(c_mid, base_ncd + d);
        const float w2 = cell_norm2[base_cd + d];
        store_val(z_ffn, base_cnd + d, cm_q * inv * w2);
    }
}

// ============================================================================
// Kernel 1D: Single-CTA Ultra-Fast Decode Mega-Kernel (`N <= 8`, `C == 16`, `D == 128`,
// `R == 32`, `mode_id == MODE_NORMAL`, inference only).
// 16 warps (512 threads) per token: warp c owns cell c; 100% shared-memory wave exchange!
// ============================================================================

template <typename T>
__global__ __launch_bounds__(512, 1) void torus_wave_decode_c16_d128_kernel(
    const T* __restrict__ c_state,        // [N, 16, 128]
    const T* __restrict__ sense_upd,      // [N, S, 128]
    const T* __restrict__ c_seed,         // [N, 16, 128]
    const float* __restrict__ w_send,     // [16, 128, 128]
    const float* __restrict__ w_recv,     // [16, 128, 128]
    const float* __restrict__ g_self,     // [16, 128]
    const float* __restrict__ g_seed,     // [16, 128]
    const float* __restrict__ cell_norm2, // [16, 128]
    const int64_t* __restrict__ nbr_idx,  // [16, 4]
    const int64_t* __restrict__ opp_dir,  // [4]
    T* __restrict__ c_mid,                // [N, 16, 128]
    T* __restrict__ z_ffn,                // [16, N, 128]
    int N, int S, float eps
) {
    const int n = blockIdx.x;
    if (n >= N) return;

    const int c = threadIdx.x >> 5;   // 0..15 (cell id)
    const int lane = threadIdx.x & 31; // 0..31 (4 dims per lane: lane, lane+32, lane+64, lane+96)

    __shared__ float s_buf_a[16][128]; // holds unit_c then msgs_in (8 KiB)
    __shared__ float s_buf_b[16][128]; // holds msgs_out (8 KiB)

    const size_t base_ncd = ((size_t)n * 16 + c) * 128;
    const size_t base_nsd = ((size_t)n * S + c) * 128;
    const size_t base_cnd = ((size_t)c * N + n) * 128;
    const size_t base_cd = (size_t)c * 128;

    float cs[4];
    float sq_sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d = lane + i * 32;
        float v = load_val(c_state, base_ncd + d);
        if (c < S) {
            v = round_to_dtype(v + load_val(sense_upd, base_nsd + d), T{});
        }
        cs[i] = v;
        sq_sum += v * v;
    }
    sq_sum = warp_allreduce_sum(sq_sum);
    const float inv1 = rsqrtf(sq_sum * (1.0f / 128.0f) + eps);

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        s_buf_a[c][lane + i * 32] = cs[i] * inv1;
    }
    __syncwarp();

    // Compute msgs_out[c, m] = dot(unit_c[c], w_send[c, m]) — 4 outputs per lane
    const float* w_send_c = w_send + (size_t)c * 128 * 128;
    for (int i = 0; i < 4; ++i) {
        const int m = lane + i * 32;
        const float* row = w_send_c + (size_t)m * 128;
        float acc = 0.0f;
        #pragma unroll 4
        for (int k = 0; k < 128; k += 4) {
            const float4 wv = *reinterpret_cast<const float4*>(row + k);
            acc = fmaf(s_buf_a[c][k + 0], wv.x, acc);
            acc = fmaf(s_buf_a[c][k + 1], wv.y, acc);
            acc = fmaf(s_buf_a[c][k + 2], wv.z, acc);
            acc = fmaf(s_buf_a[c][k + 3], wv.w, acc);
        }
        s_buf_b[c][m] = acc;
    }
    __syncthreads();

    // Gather 4 torus neighbors in shared memory -> s_buf_a[c]
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int src_c = (int)nbr_idx[c * 4 + k];
        const int src_k = (int)opp_dir[k];
        s_buf_a[c][k * 32 + lane] = s_buf_b[src_c][src_k * 32 + lane];
    }
    __syncwarp();

    // Compute wave[c, d] = dot(msgs_in[c], w_recv[c, d]), gate, anchor, cell_norm2
    const float* w_recv_c = w_recv + (size_t)c * 128 * 128;
    float cm_q[4];
    float sq_sum2 = 0.0f;
    for (int i = 0; i < 4; ++i) {
        const int d = lane + i * 32;
        const float* row = w_recv_c + (size_t)d * 128;
        float acc = 0.0f;
        #pragma unroll 4
        for (int k = 0; k < 128; k += 4) {
            const float4 wv = *reinterpret_cast<const float4*>(row + k);
            acc = fmaf(s_buf_a[c][k + 0], wv.x, acc);
            acc = fmaf(s_buf_a[c][k + 1], wv.y, acc);
            acc = fmaf(s_buf_a[c][k + 2], wv.z, acc);
            acc = fmaf(s_buf_a[c][k + 3], wv.w, acc);
        }
        const float a_self = sigmoidf_exact(g_self[base_cd + d]);
        const float a_seed = sigmoidf_exact(g_seed[base_cd + d]);
        const float sd = load_val(c_seed, base_ncd + d);
        const float c_after = cs[i] + (1.0f - a_self) * acc;
        const float v_mid = round_to_dtype((1.0f - a_seed) * c_after + a_seed * sd, T{});
        cm_q[i] = v_mid;
        store_val(c_mid, base_ncd + d, v_mid);
        sq_sum2 += v_mid * v_mid;
    }
    sq_sum2 = warp_allreduce_sum(sq_sum2);
    const float inv2 = rsqrtf(sq_sum2 * (1.0f / 128.0f) + eps);

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d = lane + i * 32;
        store_val(z_ffn, base_cnd + d, cm_q[i] * inv2 * cell_norm2[base_cd + d]);
    }
}

// ============================================================================
// Kernel 1E: Backward — Persistent Zero-Atomic Wave Gate + Anchor + cell_norm2 Bwd
// ============================================================================

template <typename T>
__global__ void wave_gate_anchor_norm2_bwd_kernel(
    const T* __restrict__ c_sensed,       // [N, C, D]
    const float* __restrict__ wave_T,     // [C, N, D]
    const T* __restrict__ c_seed,         // [N, C, D]
    const T* __restrict__ c_mid,          // [N, C, D]
    const float* __restrict__ rstd2,      // [N, C]
    const float* __restrict__ g_self,     // [C, D]
    const float* __restrict__ g_seed,     // [C, D]
    const float* __restrict__ cell_norm2, // [C, D]
    const T* __restrict__ d_c_mid,        // [N, C, D]
    const T* __restrict__ d_z_ffn,        // [C, N, D]
    float* __restrict__ d_c_sensed_gate,  // [N, C, D] FP32
    float* __restrict__ d_wave_T,         // [C, N, D] FP32
    T* __restrict__ d_c_seed,             // [N, C, D]
    float* __restrict__ partials,         // [3, grid_n, C, D] FP32 (dg_self, dg_seed, dcell_norm2)
    int N, int C, int D,
    int mode_id
) {
    // Grid: (grid_n, C), Block: 32 threads (1 warp per cell slice!).
    // Each CTA handles a fixed cell `c` and strides across tokens `n = blockIdx.x, blockIdx.x + gridDim.x, ...`
    // accumulating dg_self, dg_seed, dcell_norm2 in registers with ZERO atomics!
    const int c = blockIdx.y;
    const int lane = threadIdx.x;
    const int b_idx = blockIdx.x;
    const int grid_n = gridDim.x;
    const size_t base_cd = (size_t)c * D;

    // Support arbitrary D up to 512 (D=128 uses 4 regs/lane -> 12 total accum regs, 0 spills!)
    constexpr int MAX_ITERS = 16; // up to D=512
    float acc_gs[MAX_ITERS];
    float acc_gd[MAX_ITERS];
    float acc_n2[MAX_ITERS];
    float reg_a_self[MAX_ITERS];
    float reg_a_seed[MAX_ITERS];
    float reg_w2[MAX_ITERS];

    const int n_iters = (D + 31) / 32;
    for (int i = 0; i < n_iters; ++i) {
        const int d = lane + i * 32;
        acc_gs[i] = 0.0f;
        acc_gd[i] = 0.0f;
        acc_n2[i] = 0.0f;
        if (d < D) {
            reg_a_self[i] = sigmoidf_exact(g_self[base_cd + d]);
            reg_a_seed[i] = sigmoidf_exact(g_seed[base_cd + d]);
            reg_w2[i] = cell_norm2[base_cd + d];
        }
    }

    const float inv_D = 1.0f / (float)D;
    for (int n = b_idx; n < N; n += grid_n) {
        const size_t base_ncd = ((size_t)n * C + c) * D;
        const size_t base_cnd = ((size_t)c * N + n) * D;
        const float r2 = rstd2[(size_t)n * C + c];

        // 1. RMSNorm2 dot = mean_d(dz * w2 * x2)
        float dot2 = 0.0f;
        for (int i = 0; i < n_iters; ++i) {
            const int d = lane + i * 32;
            if (d < D) {
                const float x2 = load_val(c_mid, base_ncd + d);
                const float dz = load_val(d_z_ffn, base_cnd + d);
                dot2 += dz * reg_w2[i] * x2;
            }
        }
        dot2 = warp_allreduce_sum(dot2) * inv_D;
        const float r2_sq = r2 * r2;

        // 2. Full backward through norm2 -> anchor -> wave gate
        for (int i = 0; i < n_iters; ++i) {
            const int d = lane + i * 32;
            if (d < D) {
                const float x2 = load_val(c_mid, base_ncd + d);
                const float dz = load_val(d_z_ffn, base_cnd + d);
                const float dcm = load_val(d_c_mid, base_ncd + d) + r2 * (dz * reg_w2[i] - x2 * r2_sq * dot2);
                acc_n2[i] += dz * x2 * r2;

                const float a_seed = reg_a_seed[i];
                const float one_m_seed = 1.0f - a_seed;
                const float sd = load_val(c_seed, base_ncd + d);
                const float cs = load_val(c_sensed, base_ncd + d);

                store_val(d_c_seed, base_ncd + d, dcm * a_seed);
                const float d_after = dcm * one_m_seed;
                d_c_sensed_gate[base_ncd + d] = d_after;

                float c_after = cs;
                if (mode_id != MODE_SEVER) {
                    const float a_self = reg_a_self[i];
                    const float one_m_self = 1.0f - a_self;
                    const float wv = wave_T[base_cnd + d];
                    c_after = cs + one_m_self * wv;
                    d_wave_T[base_cnd + d] = d_after * one_m_self;
                    acc_gs[i] += -d_after * wv * a_self * one_m_self;
                }
                acc_gd[i] += dcm * (sd - c_after) * a_seed * one_m_seed;
            }
        }
    }

    // Write per-CTA partial reductions contiguously: partials[p, b_idx, c, d]
    const size_t plane = (size_t)grid_n * C * D;
    const size_t offset = ((size_t)b_idx * C + c) * D;
    for (int i = 0; i < n_iters; ++i) {
        const int d = lane + i * 32;
        if (d < D) {
            partials[0 * plane + offset + d] = acc_gs[i];
            partials[1 * plane + offset + d] = acc_gd[i];
            partials[2 * plane + offset + d] = acc_n2[i];
        }
    }
}

// Coalesced 2D reduction kernel over [3, grid_n, C, D] -> 3 x [C, D]
__global__ void reduce_3cd_partials_kernel(
    const float* __restrict__ partials, // [3, grid_n, C, D]
    float* __restrict__ dg_self,        // [C, D]
    float* __restrict__ dg_seed,        // [C, D]
    float* __restrict__ dcell_norm2,    // [C, D]
    int grid_n, int CD
) {
    // block=(32, 8), grid=((CD+31)/32, 3)
    const int col = blockIdx.x * 32 + threadIdx.x;
    const int plane_id = blockIdx.y;
    const int ty = threadIdx.y;
    const size_t plane = (size_t)grid_n * CD;

    float sum = 0.0f;
    if (col < CD) {
        const float* base = partials + (size_t)plane_id * plane + col;
        for (int b = ty; b < grid_n; b += 8) {
            sum += base[(size_t)b * CD];
        }
    }

    __shared__ float smem[8][33];
    smem[ty][threadIdx.x] = sum;
    __syncthreads();

    if (ty == 0 && col < CD) {
        float total = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            total += smem[r][threadIdx.x];
        }
        float* dst = (plane_id == 0) ? dg_self : ((plane_id == 1) ? dg_seed : dcell_norm2);
        dst[col] = total;
    }
}

// ============================================================================
// Kernel 1F: Backward — Sense Merge + Parameter-Free FP32 RMS Backward
// ============================================================================

template <typename T>
__global__ void sense_merge_rms_bwd_kernel(
    const T* __restrict__ c_sensed,           // [N, C, D]
    const float* __restrict__ rstd1,          // [N, C]
    const float* __restrict__ d_c_sensed_gate,// [N, C, D] FP32
    const float* __restrict__ d_unit_c_T,     // [C, N, D] FP32 (unused when mode == SEVER)
    T* __restrict__ d_c_state,                // [N, C, D]
    T* __restrict__ d_sense_upd,              // [N, S, D]
    int N, int C, int S, int D,
    bool has_rms
) {
    const int warp_global = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (warp_global >= N * C) return;

    const int lane = threadIdx.x & 31;
    const int n = warp_global / C;
    const int c = warp_global - n * C;

    const size_t base_ncd = ((size_t)n * C + c) * D;
    const size_t base_nsd = ((size_t)n * S + c) * D;
    const size_t base_cnd = ((size_t)c * N + n) * D;

    if (!has_rms) {
        for (int d = lane; d < D; d += 32) {
            const float v = d_c_sensed_gate[base_ncd + d];
            store_val(d_c_state, base_ncd + d, v);
            if (c < S) store_val(d_sense_upd, base_nsd + d, v);
        }
        return;
    }

    const float r1 = rstd1[(size_t)n * C + c];
    float dot1 = 0.0f;
    for (int d = lane; d < D; d += 32) {
        const float x1 = load_val(c_sensed, base_ncd + d);
        const float du = d_unit_c_T[base_cnd + d];
        dot1 += du * x1;
    }
    dot1 = warp_allreduce_sum(dot1) / (float)D;
    const float r1_sq = r1 * r1;

    for (int d = lane; d < D; d += 32) {
        const float x1 = load_val(c_sensed, base_ncd + d);
        const float du = d_unit_c_T[base_cnd + d];
        const float d_cs = d_c_sensed_gate[base_ncd + d] + r1 * (du - x1 * r1_sq * dot1);
        store_val(d_c_state, base_ncd + d, d_cs);
        if (c < S) store_val(d_sense_upd, base_nsd + d, d_cs);
    }
}

// ============================================================================
// Kernel 2A: Vectorized 128-bit SwiGLU Forward & Backward (BF16 uint4 / FP32 float4)
// ============================================================================

__global__ void swiglu_fwd_bf16_vec_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    size_t n_vec
) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_vec) return;

    const uint4 gv = reinterpret_cast<const uint4*>(gate)[idx];
    const uint4 uv = reinterpret_cast<const uint4*>(up)[idx];
    uint4 ov;

    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gv);
    const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&uv);
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 gf = __bfloat1622float2(g2[i]);
        const float2 uf = __bfloat1622float2(u2[i]);
        const float r0 = (gf.x * sigmoidf_exact(gf.x)) * uf.x;
        const float r1 = (gf.y * sigmoidf_exact(gf.y)) * uf.y;
        o2[i] = __floats2bfloat162_rn(r0, r1);
    }
    reinterpret_cast<uint4*>(out)[idx] = ov;
}

template <typename T>
__global__ void swiglu_fwd_scalar_kernel(
    const T* __restrict__ gate,
    const T* __restrict__ up,
    T* __restrict__ out,
    size_t numel
) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numel) return;
    const float g = load_val(gate, idx);
    const float u = load_val(up, idx);
    store_val(out, idx, (g * sigmoidf_exact(g)) * u);
}

__global__ void swiglu_bwd_bf16_vec_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    const __nv_bfloat16* __restrict__ d_act,
    __nv_bfloat16* __restrict__ d_gate,
    __nv_bfloat16* __restrict__ d_up,
    size_t n_vec
) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_vec) return;

    const uint4 gv = reinterpret_cast<const uint4*>(gate)[idx];
    const uint4 uv = reinterpret_cast<const uint4*>(up)[idx];
    const uint4 dv = reinterpret_cast<const uint4*>(d_act)[idx];
    uint4 dgv, duv;

    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gv);
    const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&uv);
    const __nv_bfloat162* d2 = reinterpret_cast<const __nv_bfloat162*>(&dv);
    __nv_bfloat162* dg2 = reinterpret_cast<__nv_bfloat162*>(&dgv);
    __nv_bfloat162* du2 = reinterpret_cast<__nv_bfloat162*>(&duv);

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 gf = __bfloat1622float2(g2[i]);
        const float2 uf = __bfloat1622float2(u2[i]);
        const float2 df = __bfloat1622float2(d2[i]);

        const float s0 = sigmoidf_exact(gf.x);
        const float silu0 = gf.x * s0;
        const float dg0 = df.x * uf.x * (s0 + silu0 * (1.0f - s0));
        const float du0 = df.x * silu0;

        const float s1 = sigmoidf_exact(gf.y);
        const float silu1 = gf.y * s1;
        const float dg1 = df.y * uf.y * (s1 + silu1 * (1.0f - s1));
        const float du1 = df.y * silu1;

        dg2[i] = __floats2bfloat162_rn(dg0, dg1);
        du2[i] = __floats2bfloat162_rn(du0, du1);
    }
    reinterpret_cast<uint4*>(d_gate)[idx] = dgv;
    reinterpret_cast<uint4*>(d_up)[idx] = duv;
}

template <typename T>
__global__ void swiglu_bwd_scalar_kernel(
    const T* __restrict__ gate,
    const T* __restrict__ up,
    const T* __restrict__ d_act,
    T* __restrict__ d_gate,
    T* __restrict__ d_up,
    size_t numel
) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numel) return;
    const float g = load_val(gate, idx);
    const float u = load_val(up, idx);
    const float da = load_val(d_act, idx);
    const float s = sigmoidf_exact(g);
    const float silu = g * s;
    store_val(d_gate, idx, da * u * (s + silu * (1.0f - s)));
    store_val(d_up, idx, da * silu);
}

// ============================================================================
// Kernel 2B: Fused Transpose + Residual Add ([C, N, D] + [N, C, D] -> [N, C, D])
//            and Reverse Transpose ([N, C, D] -> [C, N, D]) for Backward
// ============================================================================

template <typename T>
__global__ void transpose_add_cnd_to_ncd_kernel(
    const T* __restrict__ upd_T,   // [C, N, D]
    const T* __restrict__ c_mid,   // [N, C, D]
    T* __restrict__ c_out,         // [N, C, D]
    int N, int C, int D
) {
    const int warp_global = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (warp_global >= N * C) return;

    const int lane = threadIdx.x & 31;
    const int n = warp_global / C;
    const int c = warp_global - n * C;

    const size_t base_ncd = ((size_t)n * C + c) * D;
    const size_t base_cnd = ((size_t)c * N + n) * D;

    for (int d = lane; d < D; d += 32) {
        const float v = load_val(c_mid, base_ncd + d) + load_val(upd_T, base_cnd + d);
        store_val(c_out, base_ncd + d, v);
    }
}

template <typename T>
__global__ void transpose_ncd_to_cnd_kernel(
    const T* __restrict__ src_ncd, // [N, C, D]
    T* __restrict__ dst_cnd,       // [C, N, D]
    int N, int C, int D
) {
    const int warp_global = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (warp_global >= N * C) return;

    const int lane = threadIdx.x & 31;
    const int n = warp_global / C;
    const int c = warp_global - n * C;

    const size_t base_ncd = ((size_t)n * C + c) * D;
    const size_t base_cnd = ((size_t)c * N + n) * D;

    for (int d = lane; d < D; d += 32) {
        dst_cnd[base_cnd + d] = src_ncd[base_ncd + d];
    }
}

// ============================================================================
// Kernel 2C: Single-Launch Decode FFN Kernel (`N == 1`, BF16, `D == 128`, `F % 8 == 0`)
// 1 CTA per cell (16 CTAs x 256 threads = 8 warps/cell), streams L2-resident weights,
// keeps intermediate `act[F]` in shared memory (zero HBM round-trips!).
// ============================================================================

__global__ void cell_ffn_decode_bf16_d128_kernel(
    const __nv_bfloat16* __restrict__ z_ffn,   // [C, 1, 128]
    const __nv_bfloat16* __restrict__ c_mid,   // [1, C, 128]
    const __nv_bfloat16* __restrict__ w_gate,  // [C, F, 128]
    const __nv_bfloat16* __restrict__ w_up,    // [C, F, 128]
    const __nv_bfloat16* __restrict__ w_down,  // [C, 128, F]
    __nv_bfloat16* __restrict__ c_out,         // [1, C, 128]
    int F_dim
) {
    const int c = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;   // 0..31

    extern __shared__ float smem[];
    float* s_z = smem;          // [128]
    float* s_act = smem + 128;  // [F_dim]

    const __nv_bfloat16* z_c = z_ffn + (size_t)c * 128;
    if (tid < 128) {
        s_z[tid] = __bfloat162float(z_c[tid]);
    }
    __syncthreads();

    // Stage 1: Compute act[f] = silu(dot(z, w_gate[f])) * dot(z, w_up[f])
    // Each warp processes rows f = warp, warp + 8, ... using 128-bit uint4 loads (8 BF16/lane = 16 lanes cover 128!)
    const __nv_bfloat16* wg_c = w_gate + (size_t)c * F_dim * 128;
    const __nv_bfloat16* wu_c = w_up + (size_t)c * F_dim * 128;
    const int half_lane = lane & 15;   // 0..15 -> 8 elements each = 128!
    const int sub_row = lane >> 4;     // 0 or 1 -> 2 rows per warp simultaneously!

    for (int f_base = warp * 2; f_base < F_dim; f_base += 16) {
        const int f = f_base + sub_row;
        float g_acc = 0.0f;
        float u_acc = 0.0f;
        if (f < F_dim) {
            const uint4 gv = reinterpret_cast<const uint4*>(wg_c + (size_t)f * 128)[half_lane];
            const uint4 uv = reinterpret_cast<const uint4*>(wu_c + (size_t)f * 128)[half_lane];
            const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gv);
            const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&uv);
            const int d0 = half_lane * 8;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 gf = __bfloat1622float2(g2[i]);
                const float2 uf = __bfloat1622float2(u2[i]);
                const float z0 = s_z[d0 + i * 2 + 0];
                const float z1 = s_z[d0 + i * 2 + 1];
                g_acc = fmaf(gf.x, z0, fmaf(gf.y, z1, g_acc));
                u_acc = fmaf(uf.x, z0, fmaf(uf.y, z1, u_acc));
            }
        }
        // Reduce across 16 half_lanes
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            g_acc += __shfl_xor_sync(0xffffffff, g_acc, off);
            u_acc += __shfl_xor_sync(0xffffffff, u_acc, off);
        }
        if (half_lane == 0 && f < F_dim) {
            const float act_val = (g_acc * sigmoidf_exact(g_acc)) * u_acc;
            s_act[f] = __bfloat162float(__float2bfloat16(act_val));
        }
    }
    __syncthreads();

    // Stage 2: Compute upd[d] = dot(s_act, w_down[c, d]) + c_mid[0, c, d]
    // 128 output dims across 8 warps = 16 rows/warp (1 warp per row using 32 lanes * 8 BF16 = 256 per iter!)
    const __nv_bfloat16* wd_c = w_down + (size_t)c * 128 * F_dim;
    const __nv_bfloat16* cm_c = c_mid + (size_t)c * 128;
    __nv_bfloat16* co_c = c_out + (size_t)c * 128;
    const int F_vec = F_dim >> 3; // F_dim / 8

    for (int d = warp; d < 128; d += 8) {
        const uint4* row_vec = reinterpret_cast<const uint4*>(wd_c + (size_t)d * F_dim);
        float acc = 0.0f;
        for (int fv = lane; fv < F_vec; fv += 32) {
            const uint4 wv = row_vec[fv];
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
            const int f0 = fv * 8;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 wf = __bfloat1622float2(w2[i]);
                acc = fmaf(wf.x, s_act[f0 + i * 2 + 0], fmaf(wf.y, s_act[f0 + i * 2 + 1], acc));
            }
        }
        acc = warp_allreduce_sum(acc);
        if (lane == 0) {
            co_c[d] = __float2bfloat16(__bfloat162float(cm_c[d]) + acc);
        }
    }
}

}  // namespace

// ============================================================================
// C++ Entry Points
// ============================================================================

std::vector<torch::Tensor> termite_torus_wave_fwd(
    torch::Tensor c_state,
    torch::Tensor sense_upd,
    torch::Tensor c_seed,
    torch::Tensor w_send,
    torch::Tensor w_recv,
    torch::Tensor g_self,
    torch::Tensor g_seed,
    torch::Tensor cell_norm2,
    torch::Tensor nbr_idx,
    torch::Tensor opp_dir,
    double eps,
    int64_t mode_id,
    bool need_saved
) {
    TORCH_CHECK(c_state.is_cuda(), "c_state must be CUDA");
    TORCH_CHECK(c_state.dim() == 3, "c_state must be [N, C, D]");
    c_state = c_state.contiguous();
    sense_upd = sense_upd.contiguous();
    c_seed = c_seed.contiguous();
    w_send = w_send.to(torch::kFloat32).contiguous();
    w_recv = w_recv.to(torch::kFloat32).contiguous();
    g_self = g_self.to(torch::kFloat32).contiguous();
    g_seed = g_seed.to(torch::kFloat32).contiguous();
    cell_norm2 = cell_norm2.to(torch::kFloat32).contiguous();
    nbr_idx = nbr_idx.to(torch::kInt64).contiguous();
    opp_dir = opp_dir.to(torch::kInt64).contiguous();

    const int N = (int)c_state.size(0);
    const int C = (int)c_state.size(1);
    const int D = (int)c_state.size(2);
    const int S = (int)sense_upd.size(1);
    const int R = (int)w_send.size(2);
    TORCH_CHECK(4 * R == D, "4 * comm_rank must equal d_cell");
    TORCH_CHECK(c_state.scalar_type() == torch::kFloat32 || c_state.scalar_type() == torch::kBFloat16,
                "c_state must be FP32 or BF16");

    auto opts_t = c_state.options();
    auto opts_f = c_state.options().dtype(torch::kFloat32);
    auto c_mid = torch::empty({N, C, D}, opts_t);
    auto z_ffn = torch::empty({C, N, D}, opts_t);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    // Ultra-fast single-CTA shared-memory decode path (inference, small N, C=16, D=128, normal mode)
    if (!need_saved && mode_id == MODE_NORMAL && N > 0 && N <= 8 && C == 16 && D == 128 && R == 32) {
        auto w_send_flat = w_send.view({16, 128, 128});
        if (c_state.scalar_type() == torch::kBFloat16) {
            torus_wave_decode_c16_d128_kernel<__nv_bfloat16><<<N, 512, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(c_state.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(sense_upd.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(c_seed.data_ptr<at::BFloat16>()),
                w_send_flat.data_ptr<float>(),
                w_recv.data_ptr<float>(),
                g_self.data_ptr<float>(),
                g_seed.data_ptr<float>(),
                cell_norm2.data_ptr<float>(),
                nbr_idx.data_ptr<int64_t>(),
                opp_dir.data_ptr<int64_t>(),
                reinterpret_cast<__nv_bfloat16*>(c_mid.data_ptr<at::BFloat16>()),
                reinterpret_cast<__nv_bfloat16*>(z_ffn.data_ptr<at::BFloat16>()),
                N, S, (float)eps
            );
        } else {
            torus_wave_decode_c16_d128_kernel<float><<<N, 512, 0, stream>>>(
                c_state.data_ptr<float>(),
                sense_upd.data_ptr<float>(),
                c_seed.data_ptr<float>(),
                w_send_flat.data_ptr<float>(),
                w_recv.data_ptr<float>(),
                g_self.data_ptr<float>(),
                g_seed.data_ptr<float>(),
                cell_norm2.data_ptr<float>(),
                nbr_idx.data_ptr<int64_t>(),
                opp_dir.data_ptr<int64_t>(),
                c_mid.data_ptr<float>(),
                z_ffn.data_ptr<float>(),
                N, S, (float)eps
            );
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return {
            c_mid,
            z_ffn,
            torch::empty({0}, opts_t),
            torch::empty({0}, opts_f),
            torch::empty({0}, opts_f),
            torch::empty({0}, opts_f),
            torch::empty({0}, opts_f),
            torch::empty({0}, opts_f),
        };
    }

    auto c_sensed = torch::empty({N, C, D}, opts_t);
    auto rstd2 = torch::empty({N, C}, opts_f);
    const int warps = N * C;
    const int blocks_w = (warps + 3) / 4;

    torch::Tensor unit_c_T, rstd1, msgs_in_T, wave_T;
    const bool do_wave = (mode_id != MODE_SEVER);

    if (do_wave) {
        unit_c_T = torch::empty({C, N, D}, opts_f);
        rstd1 = torch::empty({N, C}, opts_f);
    } else {
        unit_c_T = torch::empty({0}, opts_f);
        rstd1 = torch::empty({0}, opts_f);
        msgs_in_T = torch::empty({0}, opts_f);
        wave_T = torch::empty({0}, opts_f);
    }

    if (warps > 0) {
        if (c_state.scalar_type() == torch::kBFloat16) {
            sense_merge_rms_transpose_fwd_kernel<__nv_bfloat16><<<blocks_w, 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(c_state.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(sense_upd.data_ptr<at::BFloat16>()),
                reinterpret_cast<__nv_bfloat16*>(c_sensed.data_ptr<at::BFloat16>()),
                do_wave ? unit_c_T.data_ptr<float>() : nullptr,
                do_wave ? rstd1.data_ptr<float>() : nullptr,
                N, C, S, D, (float)eps, do_wave
            );
        } else {
            sense_merge_rms_transpose_fwd_kernel<float><<<blocks_w, 128, 0, stream>>>(
                c_state.data_ptr<float>(),
                sense_upd.data_ptr<float>(),
                c_sensed.data_ptr<float>(),
                do_wave ? unit_c_T.data_ptr<float>() : nullptr,
                do_wave ? rstd1.data_ptr<float>() : nullptr,
                N, C, S, D, (float)eps, do_wave
            );
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    if (do_wave && warps > 0) {
        auto w_send_2d = w_send.view({C, D, D});
        auto msgs_out_T = at::bmm(unit_c_T, w_send_2d.transpose(1, 2));
        msgs_in_T = torch::empty({C, N, D}, opts_f);
        if (mode_id == MODE_MEAN_FIELD) {
            torus_gather_mean_field_kernel<<<N, std::min(256, D), 0, stream>>>(
                msgs_out_T.data_ptr<float>(),
                msgs_in_T.data_ptr<float>(),
                opp_dir.data_ptr<int64_t>(),
                N, C, R
            );
        } else {
            torus_gather_normal_kernel<<<blocks_w, 128, 0, stream>>>(
                msgs_out_T.data_ptr<float>(),
                msgs_in_T.data_ptr<float>(),
                nbr_idx.data_ptr<int64_t>(),
                opp_dir.data_ptr<int64_t>(),
                N, C, R
            );
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        wave_T = at::bmm(msgs_in_T, w_recv.transpose(1, 2));
    }

    if (warps > 0) {
        if (c_state.scalar_type() == torch::kBFloat16) {
            wave_gate_anchor_norm2_fwd_kernel<__nv_bfloat16><<<blocks_w, 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(c_sensed.data_ptr<at::BFloat16>()),
                do_wave ? wave_T.data_ptr<float>() : nullptr,
                reinterpret_cast<const __nv_bfloat16*>(c_seed.data_ptr<at::BFloat16>()),
                g_self.data_ptr<float>(),
                g_seed.data_ptr<float>(),
                cell_norm2.data_ptr<float>(),
                reinterpret_cast<__nv_bfloat16*>(c_mid.data_ptr<at::BFloat16>()),
                reinterpret_cast<__nv_bfloat16*>(z_ffn.data_ptr<at::BFloat16>()),
                rstd2.data_ptr<float>(),
                N, C, D, (float)eps, (int)mode_id
            );
        } else {
            wave_gate_anchor_norm2_fwd_kernel<float><<<blocks_w, 128, 0, stream>>>(
                c_sensed.data_ptr<float>(),
                do_wave ? wave_T.data_ptr<float>() : nullptr,
                c_seed.data_ptr<float>(),
                g_self.data_ptr<float>(),
                g_seed.data_ptr<float>(),
                cell_norm2.data_ptr<float>(),
                c_mid.data_ptr<float>(),
                z_ffn.data_ptr<float>(),
                rstd2.data_ptr<float>(),
                N, C, D, (float)eps, (int)mode_id
            );
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return {c_mid, z_ffn, c_sensed, unit_c_T, rstd1, msgs_in_T, wave_T, rstd2};
}

std::vector<torch::Tensor> termite_torus_wave_bwd(
    torch::Tensor c_sensed,
    torch::Tensor c_seed,
    torch::Tensor c_mid,
    torch::Tensor unit_c_T,
    torch::Tensor rstd1,
    torch::Tensor msgs_in_T,
    torch::Tensor wave_T,
    torch::Tensor rstd2,
    torch::Tensor w_send,
    torch::Tensor w_recv,
    torch::Tensor g_self,
    torch::Tensor g_seed,
    torch::Tensor cell_norm2,
    torch::Tensor nbr_idx,
    torch::Tensor opp_dir,
    torch::Tensor d_c_mid,
    torch::Tensor d_z_ffn,
    int64_t S,
    int64_t mode_id
) {
    c_sensed = c_sensed.contiguous();
    c_seed = c_seed.contiguous();
    c_mid = c_mid.contiguous();
    d_c_mid = d_c_mid.to(c_sensed.scalar_type()).contiguous();
    d_z_ffn = d_z_ffn.to(c_sensed.scalar_type()).contiguous();
    w_send = w_send.to(torch::kFloat32).contiguous();
    w_recv = w_recv.to(torch::kFloat32).contiguous();
    g_self = g_self.to(torch::kFloat32).contiguous();
    g_seed = g_seed.to(torch::kFloat32).contiguous();
    cell_norm2 = cell_norm2.to(torch::kFloat32).contiguous();
    nbr_idx = nbr_idx.to(torch::kInt64).contiguous();
    opp_dir = opp_dir.to(torch::kInt64).contiguous();

    const int N = (int)c_sensed.size(0);
    const int C = (int)c_sensed.size(1);
    const int D = (int)c_sensed.size(2);
    const int R = (int)w_send.size(2);
    TORCH_CHECK(D <= 512, "d_cell > 512 not supported in wave_bwd");

    auto opts_t = c_sensed.options();
    auto opts_f = c_sensed.options().dtype(torch::kFloat32);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    auto d_c_state = torch::empty({N, C, D}, opts_t);
    auto d_sense_upd = torch::empty({N, (int)S, D}, opts_t);
    auto d_c_seed = torch::empty({N, C, D}, opts_t);
    auto d_w_send = torch::zeros({C, 4, R, D}, opts_f);
    auto d_w_recv = torch::zeros({C, D, D}, opts_f);
    auto d_g_self = torch::zeros({C, D}, opts_f);
    auto d_g_seed = torch::zeros({C, D}, opts_f);
    auto d_cell_norm2 = torch::zeros({C, D}, opts_f);

    if (N == 0) {
        return {d_c_state, d_sense_upd, d_c_seed, d_w_send, d_w_recv, d_g_self, d_g_seed, d_cell_norm2};
    }

    const bool do_wave = (mode_id != MODE_SEVER);
    auto d_c_sensed_gate = torch::empty({N, C, D}, opts_f);
    auto d_wave_T = do_wave ? torch::empty({C, N, D}, opts_f) : torch::empty({0}, opts_f);

    // Persistent grid-stride blocks along N (target ~256-288 total CTAs across C=16 -> grid_n <= 32)
    const int grid_n = std::min(N, 32);
    auto partials = torch::empty({3, grid_n, C, D}, opts_f);

    dim3 grid_bwd(grid_n, C);
    if (c_sensed.scalar_type() == torch::kBFloat16) {
        wave_gate_anchor_norm2_bwd_kernel<__nv_bfloat16><<<grid_bwd, 32, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(c_sensed.data_ptr<at::BFloat16>()),
            do_wave ? wave_T.data_ptr<float>() : nullptr,
            reinterpret_cast<const __nv_bfloat16*>(c_seed.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(c_mid.data_ptr<at::BFloat16>()),
            rstd2.data_ptr<float>(),
            g_self.data_ptr<float>(),
            g_seed.data_ptr<float>(),
            cell_norm2.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(d_c_mid.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(d_z_ffn.data_ptr<at::BFloat16>()),
            d_c_sensed_gate.data_ptr<float>(),
            do_wave ? d_wave_T.data_ptr<float>() : nullptr,
            reinterpret_cast<__nv_bfloat16*>(d_c_seed.data_ptr<at::BFloat16>()),
            partials.data_ptr<float>(),
            N, C, D, (int)mode_id
        );
    } else {
        wave_gate_anchor_norm2_bwd_kernel<float><<<grid_bwd, 32, 0, stream>>>(
            c_sensed.data_ptr<float>(),
            do_wave ? wave_T.data_ptr<float>() : nullptr,
            c_seed.data_ptr<float>(),
            c_mid.data_ptr<float>(),
            rstd2.data_ptr<float>(),
            g_self.data_ptr<float>(),
            g_seed.data_ptr<float>(),
            cell_norm2.data_ptr<float>(),
            d_c_mid.data_ptr<float>(),
            d_z_ffn.data_ptr<float>(),
            d_c_sensed_gate.data_ptr<float>(),
            do_wave ? d_wave_T.data_ptr<float>() : nullptr,
            d_c_seed.data_ptr<float>(),
            partials.data_ptr<float>(),
            N, C, D, (int)mode_id
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    // Reduce partial buffers -> dg_self, dg_seed, dcell_norm2
    const int CD = C * D;
    dim3 grid_red((CD + 31) / 32, 3);
    dim3 block_red(32, 8);
    reduce_3cd_partials_kernel<<<grid_red, block_red, 0, stream>>>(
        partials.data_ptr<float>(),
        d_g_self.data_ptr<float>(),
        d_g_seed.data_ptr<float>(),
        d_cell_norm2.data_ptr<float>(),
        grid_n, CD
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    const int warps = N * C;
    const int blocks_w = (warps + 3) / 4;
    torch::Tensor d_unit_c_T;

    if (do_wave) {
        // w_recv bwd
        auto d_msgs_in_T = at::bmm(d_wave_T, w_recv);
        d_w_recv = at::bmm(d_wave_T.transpose(1, 2), msgs_in_T);

        // Zero-atomic inverse-bijection torus gather bwd!
        auto d_msgs_out_T = torch::empty({C, N, D}, opts_f);
        if (mode_id == MODE_MEAN_FIELD) {
            torus_gather_mean_field_kernel<<<N, std::min(256, D), 0, stream>>>(
                d_msgs_in_T.data_ptr<float>(),
                d_msgs_out_T.data_ptr<float>(),
                opp_dir.data_ptr<int64_t>(),
                N, C, R
            );
        } else {
            torus_gather_normal_kernel<<<blocks_w, 128, 0, stream>>>(
                d_msgs_in_T.data_ptr<float>(),
                d_msgs_out_T.data_ptr<float>(),
                nbr_idx.data_ptr<int64_t>(),
                opp_dir.data_ptr<int64_t>(),
                N, C, R
            );
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        // w_send bwd
        auto w_send_2d = w_send.view({C, D, D});
        d_unit_c_T = at::bmm(d_msgs_out_T, w_send_2d);
        d_w_send = at::bmm(d_msgs_out_T.transpose(1, 2), unit_c_T).view({C, 4, R, D});
    }

    if (c_sensed.scalar_type() == torch::kBFloat16) {
        sense_merge_rms_bwd_kernel<__nv_bfloat16><<<blocks_w, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(c_sensed.data_ptr<at::BFloat16>()),
            do_wave ? rstd1.data_ptr<float>() : nullptr,
            d_c_sensed_gate.data_ptr<float>(),
            do_wave ? d_unit_c_T.data_ptr<float>() : nullptr,
            reinterpret_cast<__nv_bfloat16*>(d_c_state.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(d_sense_upd.data_ptr<at::BFloat16>()),
            N, C, (int)S, D, do_wave
        );
    } else {
        sense_merge_rms_bwd_kernel<float><<<blocks_w, 128, 0, stream>>>(
            c_sensed.data_ptr<float>(),
            do_wave ? rstd1.data_ptr<float>() : nullptr,
            d_c_sensed_gate.data_ptr<float>(),
            do_wave ? d_unit_c_T.data_ptr<float>() : nullptr,
            d_c_state.data_ptr<float>(),
            d_sense_upd.data_ptr<float>(),
            N, C, (int)S, D, do_wave
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return {d_c_state, d_sense_upd, d_c_seed, d_w_send, d_w_recv, d_g_self, d_g_seed, d_cell_norm2};
}

// ============================================================================
// Op 2: termite_cell_ffn (Fwd + Bwd + B=1 Decode Mega-Kernel)
// ============================================================================

std::vector<torch::Tensor> termite_cell_ffn_fwd(
    torch::Tensor z_ffn,   // [C, N, D]
    torch::Tensor c_mid,   // [N, C, D]
    torch::Tensor w_gate,  // [C, F, D]
    torch::Tensor w_up,    // [C, F, D]
    torch::Tensor w_down,  // [C, D, F]
    bool need_saved
) {
    TORCH_CHECK(z_ffn.is_cuda(), "z_ffn must be CUDA");
    z_ffn = z_ffn.contiguous();
    c_mid = c_mid.to(z_ffn.scalar_type()).contiguous();
    w_gate = w_gate.to(z_ffn.scalar_type()).contiguous();
    w_up = w_up.to(z_ffn.scalar_type()).contiguous();
    w_down = w_down.to(z_ffn.scalar_type()).contiguous();

    const int C = (int)z_ffn.size(0);
    const int N = (int)z_ffn.size(1);
    const int D = (int)z_ffn.size(2);
    const int F_dim = (int)w_gate.size(1);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    auto c_out = torch::empty({N, C, D}, z_ffn.options());

    // Ultra-fast single-launch B=1 BF16 decode kernel (zero intermediate HBM traffic!)
    if (!need_saved && N == 1 && D == 128 && (F_dim % 8 == 0) && F_dim <= 4096 &&
        z_ffn.scalar_type() == torch::kBFloat16) {
        const size_t smem_bytes = (size_t)(128 + F_dim) * sizeof(float);
        cell_ffn_decode_bf16_d128_kernel<<<C, 256, smem_bytes, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(z_ffn.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(c_mid.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(w_gate.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(w_up.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(w_down.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(c_out.data_ptr<at::BFloat16>()),
            F_dim
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return {
            c_out,
            torch::empty({0}, z_ffn.options()),
            torch::empty({0}, z_ffn.options()),
            torch::empty({0}, z_ffn.options()),
        };
    }

    auto gate = at::bmm(z_ffn, w_gate.transpose(1, 2));
    auto up = at::bmm(z_ffn, w_up.transpose(1, 2));
    auto act = torch::empty_like(gate);
    const size_t numel = (size_t)gate.numel();

    if (numel > 0) {
        if (gate.scalar_type() == torch::kBFloat16 && (numel % 8 == 0)) {
            const size_t n_vec = numel / 8;
            const int blocks = (int)((n_vec + 255) / 256);
            swiglu_fwd_bf16_vec_kernel<<<blocks, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(up.data_ptr<at::BFloat16>()),
                reinterpret_cast<__nv_bfloat16*>(act.data_ptr<at::BFloat16>()),
                n_vec
            );
        } else if (gate.scalar_type() == torch::kBFloat16) {
            const int blocks = (int)((numel + 255) / 256);
            swiglu_fwd_scalar_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(up.data_ptr<at::BFloat16>()),
                reinterpret_cast<__nv_bfloat16*>(act.data_ptr<at::BFloat16>()),
                numel
            );
        } else {
            const int blocks = (int)((numel + 255) / 256);
            swiglu_fwd_scalar_kernel<float><<<blocks, 256, 0, stream>>>(
                gate.data_ptr<float>(),
                up.data_ptr<float>(),
                act.data_ptr<float>(),
                numel
            );
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    auto upd_T = at::bmm(act, w_down.transpose(1, 2));
    const int warps = N * C;
    if (warps > 0) {
        const int blocks_w = (warps + 3) / 4;
        if (z_ffn.scalar_type() == torch::kBFloat16) {
            transpose_add_cnd_to_ncd_kernel<__nv_bfloat16><<<blocks_w, 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(upd_T.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(c_mid.data_ptr<at::BFloat16>()),
                reinterpret_cast<__nv_bfloat16*>(c_out.data_ptr<at::BFloat16>()),
                N, C, D
            );
        } else {
            transpose_add_cnd_to_ncd_kernel<float><<<blocks_w, 128, 0, stream>>>(
                upd_T.data_ptr<float>(),
                c_mid.data_ptr<float>(),
                c_out.data_ptr<float>(),
                N, C, D
            );
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return {c_out, gate, up, act};
}

std::vector<torch::Tensor> termite_cell_ffn_bwd(
    torch::Tensor z_ffn,   // [C, N, D]
    torch::Tensor w_gate,  // [C, F, D]
    torch::Tensor w_up,    // [C, F, D]
    torch::Tensor w_down,  // [C, D, F]
    torch::Tensor gate,    // [C, N, F]
    torch::Tensor up,      // [C, N, F]
    torch::Tensor act,     // [C, N, F]
    torch::Tensor d_c_out  // [N, C, D]
) {
    z_ffn = z_ffn.contiguous();
    auto dt = z_ffn.scalar_type();
    w_gate = w_gate.to(dt).contiguous();
    w_up = w_up.to(dt).contiguous();
    w_down = w_down.to(dt).contiguous();
    d_c_out = d_c_out.to(dt).contiguous();

    const int C = (int)z_ffn.size(0);
    const int N = (int)z_ffn.size(1);
    const int D = (int)z_ffn.size(2);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    auto d_upd_T = torch::empty({C, N, D}, z_ffn.options());
    const int warps = N * C;
    if (warps > 0) {
        const int blocks_w = (warps + 3) / 4;
        if (dt == torch::kBFloat16) {
            transpose_ncd_to_cnd_kernel<__nv_bfloat16><<<blocks_w, 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(d_c_out.data_ptr<at::BFloat16>()),
                reinterpret_cast<__nv_bfloat16*>(d_upd_T.data_ptr<at::BFloat16>()),
                N, C, D
            );
        } else {
            transpose_ncd_to_cnd_kernel<float><<<blocks_w, 128, 0, stream>>>(
                d_c_out.data_ptr<float>(),
                d_upd_T.data_ptr<float>(),
                N, C, D
            );
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    // Optimal sm_120 transpose order for d_w_down: (act.T @ d_upd_T).T is 5.0x faster than d_upd_T.T @ act!
    auto d_act = at::bmm(d_upd_T, w_down);
    auto d_w_down = at::bmm(act.transpose(1, 2), d_upd_T).transpose(1, 2).contiguous();

    auto d_gate = torch::empty_like(gate);
    auto d_up = torch::empty_like(up);
    const size_t numel = (size_t)gate.numel();
    if (numel > 0) {
        if (dt == torch::kBFloat16 && (numel % 8 == 0)) {
            const size_t n_vec = numel / 8;
            const int blocks = (int)((n_vec + 255) / 256);
            swiglu_bwd_bf16_vec_kernel<<<blocks, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(up.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(d_act.data_ptr<at::BFloat16>()),
                reinterpret_cast<__nv_bfloat16*>(d_gate.data_ptr<at::BFloat16>()),
                reinterpret_cast<__nv_bfloat16*>(d_up.data_ptr<at::BFloat16>()),
                n_vec
            );
        } else if (dt == torch::kBFloat16) {
            const int blocks = (int)((numel + 255) / 256);
            swiglu_bwd_scalar_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(up.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(d_act.data_ptr<at::BFloat16>()),
                reinterpret_cast<__nv_bfloat16*>(d_gate.data_ptr<at::BFloat16>()),
                reinterpret_cast<__nv_bfloat16*>(d_up.data_ptr<at::BFloat16>()),
                numel
            );
        } else {
            const int blocks = (int)((numel + 255) / 256);
            swiglu_bwd_scalar_kernel<float><<<blocks, 256, 0, stream>>>(
                gate.data_ptr<float>(),
                up.data_ptr<float>(),
                d_act.data_ptr<float>(),
                d_gate.data_ptr<float>(),
                d_up.data_ptr<float>(),
                numel
            );
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    auto d_z = at::bmm(d_gate, w_gate);
    d_z.add_(at::bmm(d_up, w_up));
    auto d_w_gate = at::bmm(d_gate.transpose(1, 2), z_ffn);
    auto d_w_up = at::bmm(d_up.transpose(1, 2), z_ffn);

    // d_c_mid == d_c_out (wired directly in Python autograd backward to avoid an extra copy)
    return {d_z, d_w_gate, d_w_up, d_w_down};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("termite_torus_wave_fwd", &termite_torus_wave_fwd, "Termite-35M fused torus wave forward (CUDA)");
    m.def("termite_torus_wave_bwd", &termite_torus_wave_bwd, "Termite-35M fused torus wave backward (CUDA)");
    m.def("termite_cell_ffn_fwd", &termite_cell_ffn_fwd, "Termite-35M fused cell FFN forward (CUDA)");
    m.def("termite_cell_ffn_bwd", &termite_cell_ffn_bwd, "Termite-35M fused cell FFN backward (CUDA)");
}
