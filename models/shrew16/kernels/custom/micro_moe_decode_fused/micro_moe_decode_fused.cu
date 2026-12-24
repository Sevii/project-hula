// Fused single-launch Micro-MoE Decode CUDA Kernel for Shrew-16M (Blackwell sm_120).
//
// Computes for small-batch decode (N >= 1, optimized for B=1..8):
//   y[n] = SwiGLU_shared(z[n]) + sum_{k=0..K-1} weights[n, k] * SwiGLU_{idx[n, k]}(z[n])
//
// Instead of the two sequential kernel launches in micro_moe_decode, this kernel keeps the
// gate/up + SiLU stage and the down + expert-reduce stage in ONE launch. All participating CTAs
// execute the gate/up stage, synchronize with a lightweight sense-reversing device-wide barrier
// (all CTAs fit concurrently in the RTX 5070 Ti's resident block budget for the target shapes),
// and then the first ceil(D/4)*N CTAs consume the L2-hot [N, 1+K, F_e] FP32 activation buffer
// and produce the final BF16 output with zero global atomics.
//
// A conventional two-kernel path is retained as an occupancy-safe fallback for large batches,
// non-multiple-of-8 edge shapes, and generic FP32.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda/atomic>
#include <math.h>

namespace {

constexpr int WARP_SIZE = 32;
constexpr int WARPS_PER_BLOCK = 4;
constexpr int BLOCK_THREADS = WARPS_PER_BLOCK * WARP_SIZE;  // 128
constexpr int STAGE2_COLS_PER_BLOCK = 2;

__device__ unsigned int g_barrier_arrival = 0;
__device__ unsigned int g_barrier_sense = 0;
// L2-resident activation scratch for the fused decode path. Small decode tensors
// (N*M*F_e <= 16384 floats; production Shrew-16M uses 768) fit here, avoiding a
// per-call caching-allocator allocation in the latency-critical single-token path.
__device__ float g_act_workspace[16384];

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

// ============================================================================
// Fused single-launch BF16 vectorized fast path (D % 8 == 0 and F_e % 8 == 0)
// ============================================================================

template <int M_STATIC>
__global__ void micro_moe_fused_bf16_vec_kernel(
    const __nv_bfloat16* __restrict__ z,
    const int64_t* __restrict__ idx,
    const float* __restrict__ weights,
    const __nv_bfloat16* __restrict__ sh_gate,
    const __nv_bfloat16* __restrict__ sh_up,
    const __nv_bfloat16* __restrict__ sh_down,
    const __nv_bfloat16* __restrict__ r_gate,
    const __nv_bfloat16* __restrict__ r_up,
    const __nv_bfloat16* __restrict__ r_down,
    __nv_bfloat16* __restrict__ y_out,
    int D,
    int F_e,
    int K,
    int blocks_f,
    int blocks_d,
    int stage1_blocks,
    int stage2_blocks
) {
    extern __shared__ float smem[];  // reused: [D] floats for stage 1, [M * F_e + partials] for stage 2
    float* act_out = g_act_workspace;

    const int n_blocks = (M_STATIC > 0) ? M_STATIC : (1 + K);
    const int M = n_blocks;
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int block_threads = blockDim.x;

    // Read the current barrier generation ONCE at kernel entry, before any CTA can arrive.
    // The sense can only change after every CTA has arrived, so this read is race-free and
    // makes the barrier CUDA-graph replay safe with no host-side generation counter.
    unsigned int expected_sense = 0;
    if (tid == 0) {
        auto sens0 = cuda::atomic_ref<unsigned int, cuda::thread_scope_device>(g_barrier_sense);
        expected_sense = sens0.load(cuda::memory_order_relaxed) + 1u;
    }

    // ------------------------------------------------------------------
    // Stage 1: gate/up projection + SwiGLU + routing weight -> act_out
    // ------------------------------------------------------------------
    if (bid < stage1_blocks) {
        int t = bid;
        const int bf = t % blocks_f;
        t /= blocks_f;
        const int m = t % M;
        const int n = t / M;

        const __nv_bfloat16* z_row = z + (size_t)n * D;
        for (int i = tid; i < D; i += block_threads) {
            smem[i] = __bfloat162float(z_row[i]);
        }
        __syncthreads();

        const int warp_id = tid >> 5;
        const int lane = tid & 31;
        const int row = bf * WARPS_PER_BLOCK + warp_id;

        if (warp_id < WARPS_PER_BLOCK && row < F_e) {
            const __nv_bfloat16* wg_row;
            const __nv_bfloat16* wu_row;
            float w_scale;
            if (m == 0) {
                wg_row = sh_gate + (size_t)row * D;
                wu_row = sh_up + (size_t)row * D;
                w_scale = 1.0f;
            } else {
                const int64_t e = idx[(size_t)n * K + (m - 1)];
                const size_t expert_row = ((size_t)e * F_e + row) * D;
                wg_row = r_gate + expert_row;
                wu_row = r_up + expert_row;
                w_scale = weights[(size_t)n * K + (m - 1)];
            }

            const uint4* wg_v = reinterpret_cast<const uint4*>(wg_row);
            const uint4* wu_v = reinterpret_cast<const uint4*>(wu_row);
            const float4* z_v = reinterpret_cast<const float4*>(smem);
            const int n_vec = D >> 3;  // D / 8

            float dot_g = 0.0f;
            float dot_u = 0.0f;
            for (int i = lane; i < n_vec; i += WARP_SIZE) {
                const uint4 gv = wg_v[i];
                const uint4 uv = wu_v[i];
                const float4 z0 = z_v[2 * i];
                const float4 z1 = z_v[2 * i + 1];

                const __nv_bfloat162* gb2 = reinterpret_cast<const __nv_bfloat162*>(&gv);
                const __nv_bfloat162* ub2 = reinterpret_cast<const __nv_bfloat162*>(&uv);

                float2 g0 = __bfloat1622float2(gb2[0]);
                float2 g1 = __bfloat1622float2(gb2[1]);
                float2 g2 = __bfloat1622float2(gb2[2]);
                float2 g3 = __bfloat1622float2(gb2[3]);

                float2 u0 = __bfloat1622float2(ub2[0]);
                float2 u1 = __bfloat1622float2(ub2[1]);
                float2 u2 = __bfloat1622float2(ub2[2]);
                float2 u3 = __bfloat1622float2(ub2[3]);

                dot_g = fmaf(g0.x, z0.x, dot_g);
                dot_g = fmaf(g0.y, z0.y, dot_g);
                dot_g = fmaf(g1.x, z0.z, dot_g);
                dot_g = fmaf(g1.y, z0.w, dot_g);
                dot_g = fmaf(g2.x, z1.x, dot_g);
                dot_g = fmaf(g2.y, z1.y, dot_g);
                dot_g = fmaf(g3.x, z1.z, dot_g);
                dot_g = fmaf(g3.y, z1.w, dot_g);

                dot_u = fmaf(u0.x, z0.x, dot_u);
                dot_u = fmaf(u0.y, z0.y, dot_u);
                dot_u = fmaf(u1.x, z0.z, dot_u);
                dot_u = fmaf(u1.y, z0.w, dot_u);
                dot_u = fmaf(u2.x, z1.x, dot_u);
                dot_u = fmaf(u2.y, z1.y, dot_u);
                dot_u = fmaf(u3.x, z1.z, dot_u);
                dot_u = fmaf(u3.y, z1.w, dot_u);
            }

            dot_g = warp_reduce_sum(dot_g);
            dot_u = warp_reduce_sum(dot_u);

            if (lane == 0) {
                const float sig = 1.0f / (1.0f + expf(-dot_g));
                const float act = (dot_g * sig) * dot_u * w_scale;
                act_out[((size_t)n * M + m) * F_e + row] = act;
            }
        }
    }

    // ------------------------------------------------------------------
    // Device-wide sense-reversing barrier (all CTAs are co-resident)
    // ------------------------------------------------------------------
    __syncthreads();
    if (tid == 0) {
        auto arrival = cuda::atomic_ref<unsigned int, cuda::thread_scope_device>(g_barrier_arrival);
        auto sense = cuda::atomic_ref<unsigned int, cuda::thread_scope_device>(g_barrier_sense);
        const unsigned int arrived = arrival.fetch_add(1u, cuda::memory_order_acq_rel);
        if (arrived == (unsigned int)gridDim.x - 1u) {
            arrival.store(0u, cuda::memory_order_relaxed);
            sense.fetch_add(1u, cuda::memory_order_release);
        } else {
            while (sense.load(cuda::memory_order_acquire) < expected_sense) {
                __nanosleep(16);
            }
        }
    }
    __syncthreads();

    // ------------------------------------------------------------------
    // Stage 2: down projection across all M experts + reduce -> y_out
    // ------------------------------------------------------------------
    if (bid < stage2_blocks) {
        const int n = bid / blocks_d;
        const int bd = bid % blocks_d;
        const int total_act = M * F_e;
        const float* act_n = act_out + (size_t)n * total_act;

        for (int i = tid; i < total_act; i += block_threads) {
            smem[i] = act_n[i];
        }
        __syncthreads();

        const int warp_id = tid >> 5;
        const int lane = tid & 31;
        // One warp per (output column, expert) pair: M*2 warps per block =
        // 192 warps per block for M=3 (block_threads = 192). This triples available
        // memory-level parallelism in the down-projection stage versus looping over M.
        const int local_col = warp_id / M;
        const int m = warp_id % M;
        const int col = bd * STAGE2_COLS_PER_BLOCK + local_col;
        float* smem_partial = smem + M * F_e;
        const int n_vec = F_e >> 3;  // F_e / 8

        float acc = 0.0f;
        if (warp_id < STAGE2_COLS_PER_BLOCK * M && col < D) {
            const __nv_bfloat16* wd_row;
            if (m == 0) {
                wd_row = sh_down + (size_t)col * F_e;
            } else {
                const int64_t e = idx[(size_t)n * K + (m - 1)];
                wd_row = r_down + ((size_t)e * D + col) * F_e;
            }
            const uint4* wd_v = reinterpret_cast<const uint4*>(wd_row);
            const float4* a_v = reinterpret_cast<const float4*>(smem + m * F_e);
            for (int i = lane; i < n_vec; i += WARP_SIZE) {
                const uint4 dv = wd_v[i];
                const float4 a0 = a_v[2 * i];
                const float4 a1 = a_v[2 * i + 1];
                const __nv_bfloat162* db2 = reinterpret_cast<const __nv_bfloat162*>(&dv);

                float2 d0 = __bfloat1622float2(db2[0]);
                float2 d1 = __bfloat1622float2(db2[1]);
                float2 d2 = __bfloat1622float2(db2[2]);
                float2 d3 = __bfloat1622float2(db2[3]);

                acc = fmaf(d0.x, a0.x, acc);
                acc = fmaf(d0.y, a0.y, acc);
                acc = fmaf(d1.x, a0.z, acc);
                acc = fmaf(d1.y, a0.w, acc);
                acc = fmaf(d2.x, a1.x, acc);
                acc = fmaf(d2.y, a1.y, acc);
                acc = fmaf(d3.x, a1.z, acc);
                acc = fmaf(d3.y, a1.w, acc);
            }
            acc = warp_reduce_sum(acc);
            if (lane == 0) {
                smem_partial[warp_id] = acc;
            }
        }
        __syncthreads();
        if (tid < STAGE2_COLS_PER_BLOCK) {
            const int col_out = bd * STAGE2_COLS_PER_BLOCK + tid;
            if (col_out < D) {
                float sum = 0.0f;
                #pragma unroll
                for (int mm = 0; mm < M; ++mm) {
                    sum += smem_partial[tid * M + mm];
                }
                y_out[(size_t)n * D + col_out] = __float2bfloat16(sum);
            }
        }
    }
}

// ============================================================================
// Two-kernel BF16 vectorized fallback (kept bit-identical to the original kernel)
// ============================================================================

__global__ void micro_moe_gate_up_silu_bf16_vec_kernel(
    const __nv_bfloat16* __restrict__ z,
    const int64_t* __restrict__ idx,
    const float* __restrict__ weights,
    const __nv_bfloat16* __restrict__ sh_gate,
    const __nv_bfloat16* __restrict__ sh_up,
    const __nv_bfloat16* __restrict__ r_gate,
    const __nv_bfloat16* __restrict__ r_up,
    float* __restrict__ act_out,
    int D,
    int F_e,
    int K
) {
    extern __shared__ float smem_z[];

    const int n = blockIdx.z;
    const int m = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * WARPS_PER_BLOCK + warp_id;

    const __nv_bfloat16* z_row = z + (size_t)n * D;
    for (int i = threadIdx.x; i < D; i += BLOCK_THREADS) {
        smem_z[i] = __bfloat162float(z_row[i]);
    }
    __syncthreads();

    if (row >= F_e) return;

    const __nv_bfloat16* wg_row;
    const __nv_bfloat16* wu_row;
    float w_scale;
    if (m == 0) {
        wg_row = sh_gate + (size_t)row * D;
        wu_row = sh_up + (size_t)row * D;
        w_scale = 1.0f;
    } else {
        const int64_t e = idx[(size_t)n * K + (m - 1)];
        const size_t expert_row = ((size_t)e * F_e + row) * D;
        wg_row = r_gate + expert_row;
        wu_row = r_up + expert_row;
        w_scale = weights[(size_t)n * K + (m - 1)];
    }

    const uint4* wg_v = reinterpret_cast<const uint4*>(wg_row);
    const uint4* wu_v = reinterpret_cast<const uint4*>(wu_row);
    const float4* z_v = reinterpret_cast<const float4*>(smem_z);
    const int n_vec = D >> 3;

    float dot_g = 0.0f;
    float dot_u = 0.0f;
    for (int i = lane; i < n_vec; i += WARP_SIZE) {
        const uint4 gv = wg_v[i];
        const uint4 uv = wu_v[i];
        const float4 z0 = z_v[2 * i];
        const float4 z1 = z_v[2 * i + 1];

        const __nv_bfloat162* gb2 = reinterpret_cast<const __nv_bfloat162*>(&gv);
        const __nv_bfloat162* ub2 = reinterpret_cast<const __nv_bfloat162*>(&uv);

        float2 g0 = __bfloat1622float2(gb2[0]);
        float2 g1 = __bfloat1622float2(gb2[1]);
        float2 g2 = __bfloat1622float2(gb2[2]);
        float2 g3 = __bfloat1622float2(gb2[3]);

        float2 u0 = __bfloat1622float2(ub2[0]);
        float2 u1 = __bfloat1622float2(ub2[1]);
        float2 u2 = __bfloat1622float2(ub2[2]);
        float2 u3 = __bfloat1622float2(ub2[3]);

        dot_g = fmaf(g0.x, z0.x, dot_g);
        dot_g = fmaf(g0.y, z0.y, dot_g);
        dot_g = fmaf(g1.x, z0.z, dot_g);
        dot_g = fmaf(g1.y, z0.w, dot_g);
        dot_g = fmaf(g2.x, z1.x, dot_g);
        dot_g = fmaf(g2.y, z1.y, dot_g);
        dot_g = fmaf(g3.x, z1.z, dot_g);
        dot_g = fmaf(g3.y, z1.w, dot_g);

        dot_u = fmaf(u0.x, z0.x, dot_u);
        dot_u = fmaf(u0.y, z0.y, dot_u);
        dot_u = fmaf(u1.x, z0.z, dot_u);
        dot_u = fmaf(u1.y, z0.w, dot_u);
        dot_u = fmaf(u2.x, z1.x, dot_u);
        dot_u = fmaf(u2.y, z1.y, dot_u);
        dot_u = fmaf(u3.x, z1.z, dot_u);
        dot_u = fmaf(u3.y, z1.w, dot_u);
    }

    dot_g = warp_reduce_sum(dot_g);
    dot_u = warp_reduce_sum(dot_u);

    if (lane == 0) {
        const float sig = 1.0f / (1.0f + expf(-dot_g));
        const float act = (dot_g * sig) * dot_u * w_scale;
        const int M = 1 + K;
        act_out[((size_t)n * M + m) * F_e + row] = act;
    }
}

__global__ void micro_moe_down_reduce_bf16_vec_kernel(
    const float* __restrict__ act_in,
    const int64_t* __restrict__ idx,
    const __nv_bfloat16* __restrict__ sh_down,
    const __nv_bfloat16* __restrict__ r_down,
    __nv_bfloat16* __restrict__ y_out,
    int D,
    int F_e,
    int K
) {
    extern __shared__ float smem_act[];

    const int n = blockIdx.y;
    const int M = 1 + K;
    const int total_act = M * F_e;
    const float* act_n = act_in + (size_t)n * total_act;

    for (int i = threadIdx.x; i < total_act; i += BLOCK_THREADS) {
        smem_act[i] = act_n[i];
    }
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (col >= D) return;

    const int n_vec = F_e >> 3;
    float acc = 0.0f;

    for (int m = 0; m < M; ++m) {
        const __nv_bfloat16* wd_row;
        if (m == 0) {
            wd_row = sh_down + (size_t)col * F_e;
        } else {
            const int64_t e = idx[(size_t)n * K + (m - 1)];
            wd_row = r_down + ((size_t)e * D + col) * F_e;
        }

        const uint4* wd_v = reinterpret_cast<const uint4*>(wd_row);
        const float4* a_v = reinterpret_cast<const float4*>(smem_act + m * F_e);

        for (int i = lane; i < n_vec; i += WARP_SIZE) {
            const uint4 dv = wd_v[i];
            const float4 a0 = a_v[2 * i];
            const float4 a1 = a_v[2 * i + 1];
            const __nv_bfloat162* db2 = reinterpret_cast<const __nv_bfloat162*>(&dv);

            float2 d0 = __bfloat1622float2(db2[0]);
            float2 d1 = __bfloat1622float2(db2[1]);
            float2 d2 = __bfloat1622float2(db2[2]);
            float2 d3 = __bfloat1622float2(db2[3]);

            acc = fmaf(d0.x, a0.x, acc);
            acc = fmaf(d0.y, a0.y, acc);
            acc = fmaf(d1.x, a0.z, acc);
            acc = fmaf(d1.y, a0.w, acc);
            acc = fmaf(d2.x, a1.x, acc);
            acc = fmaf(d2.y, a1.y, acc);
            acc = fmaf(d3.x, a1.z, acc);
            acc = fmaf(d3.y, a1.w, acc);
        }
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        y_out[(size_t)n * D + col] = __float2bfloat16(acc);
    }
}

// ============================================================================
// Generic Scalar / FP32 Path (Exact for FP32 and arbitrary non-multiple-of-8 shapes)
// ============================================================================

template <typename scalar_t>
__device__ __forceinline__ float to_f32(scalar_t x);

template <>
__device__ __forceinline__ float to_f32<float>(float x) { return x; }

template <>
__device__ __forceinline__ float to_f32<__nv_bfloat16>(__nv_bfloat16 x) { return __bfloat162float(x); }

template <typename scalar_t>
__device__ __forceinline__ scalar_t from_f32(float x);

template <>
__device__ __forceinline__ float from_f32<float>(float x) { return x; }

template <>
__device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float x) { return __float2bfloat16(x); }

template <typename scalar_t>
__global__ void micro_moe_gate_up_silu_generic_kernel(
    const scalar_t* __restrict__ z,
    const int64_t* __restrict__ idx,
    const float* __restrict__ weights,
    const scalar_t* __restrict__ sh_gate,
    const scalar_t* __restrict__ sh_up,
    const scalar_t* __restrict__ r_gate,
    const scalar_t* __restrict__ r_up,
    float* __restrict__ act_out,
    int D,
    int F_e,
    int K
) {
    extern __shared__ float smem_z[];

    const int n = blockIdx.z;
    const int m = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * WARPS_PER_BLOCK + warp_id;

    const scalar_t* z_row = z + (size_t)n * D;
    for (int i = threadIdx.x; i < D; i += BLOCK_THREADS) {
        smem_z[i] = to_f32(z_row[i]);
    }
    __syncthreads();

    if (row >= F_e) return;

    const scalar_t* wg_row;
    const scalar_t* wu_row;
    float w_scale;
    if (m == 0) {
        wg_row = sh_gate + (size_t)row * D;
        wu_row = sh_up + (size_t)row * D;
        w_scale = 1.0f;
    } else {
        const int64_t e = idx[(size_t)n * K + (m - 1)];
        const size_t expert_row = ((size_t)e * F_e + row) * D;
        wg_row = r_gate + expert_row;
        wu_row = r_up + expert_row;
        w_scale = weights[(size_t)n * K + (m - 1)];
    }

    float dot_g = 0.0f;
    float dot_u = 0.0f;
    for (int i = lane; i < D; i += WARP_SIZE) {
        const float zv = smem_z[i];
        dot_g = fmaf(to_f32(wg_row[i]), zv, dot_g);
        dot_u = fmaf(to_f32(wu_row[i]), zv, dot_u);
    }
    dot_g = warp_reduce_sum(dot_g);
    dot_u = warp_reduce_sum(dot_u);

    if (lane == 0) {
        const float sig = 1.0f / (1.0f + expf(-dot_g));
        const float act = (dot_g * sig) * dot_u * w_scale;
        const int M = 1 + K;
        act_out[((size_t)n * M + m) * F_e + row] = act;
    }
}

template <typename scalar_t>
__global__ void micro_moe_down_reduce_generic_kernel(
    const float* __restrict__ act_in,
    const int64_t* __restrict__ idx,
    const scalar_t* __restrict__ sh_down,
    const scalar_t* __restrict__ r_down,
    scalar_t* __restrict__ y_out,
    int D,
    int F_e,
    int K
) {
    extern __shared__ float smem_act[];

    const int n = blockIdx.y;
    const int M = 1 + K;
    const int total_act = M * F_e;
    const float* act_n = act_in + (size_t)n * total_act;

    for (int i = threadIdx.x; i < total_act; i += BLOCK_THREADS) {
        smem_act[i] = act_n[i];
    }
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (col >= D) return;

    float acc = 0.0f;
    for (int m = 0; m < M; ++m) {
        const scalar_t* wd_row;
        if (m == 0) {
            wd_row = sh_down + (size_t)col * F_e;
        } else {
            const int64_t e = idx[(size_t)n * K + (m - 1)];
            wd_row = r_down + ((size_t)e * D + col) * F_e;
        }
        const float* act_m = smem_act + m * F_e;
        for (int i = lane; i < F_e; i += WARP_SIZE) {
            acc = fmaf(to_f32(wd_row[i]), act_m[i], acc);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        y_out[(size_t)n * D + col] = from_f32<scalar_t>(acc);
    }
}

int fused_occupancy_blocks_per_sm() {
    int blocks = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks,
        micro_moe_fused_bf16_vec_kernel<0>,
        STAGE2_COLS_PER_BLOCK * 4 * WARP_SIZE,
        0
    );
    return blocks > 0 ? blocks : 1;
}

}  // namespace

torch::Tensor micro_moe_decode_fused_fwd(
    torch::Tensor z,
    torch::Tensor idx,
    torch::Tensor weights,
    torch::Tensor sh_gate,
    torch::Tensor sh_up,
    torch::Tensor sh_down,
    torch::Tensor r_gate,
    torch::Tensor r_up,
    torch::Tensor r_down
) {
    TORCH_CHECK(z.is_cuda(), "z must be CUDA");
    TORCH_CHECK(z.dim() == 2, "z must be [N, D]");
    TORCH_CHECK(idx.dim() == 2 && idx.scalar_type() == torch::kInt64, "idx must be [N, K] int64");
    TORCH_CHECK(weights.dim() == 2 && weights.scalar_type() == torch::kFloat32, "weights must be [N, K] float32");

    if (!z.is_contiguous()) z = z.contiguous();
    if (!idx.is_contiguous()) idx = idx.contiguous();
    if (!weights.is_contiguous()) weights = weights.contiguous();
    if (!sh_gate.is_contiguous()) sh_gate = sh_gate.contiguous();
    if (!sh_up.is_contiguous()) sh_up = sh_up.contiguous();
    if (!sh_down.is_contiguous()) sh_down = sh_down.contiguous();
    if (!r_gate.is_contiguous()) r_gate = r_gate.contiguous();
    if (!r_up.is_contiguous()) r_up = r_up.contiguous();
    if (!r_down.is_contiguous()) r_down = r_down.contiguous();

    const int N = static_cast<int>(z.size(0));
    const int D = static_cast<int>(z.size(1));
    const int K = static_cast<int>(idx.size(1));
    const int F_e = static_cast<int>(r_gate.size(1));
    const int M = 1 + K;

    TORCH_CHECK(sh_gate.size(0) == F_e && sh_gate.size(1) == D, "sh_gate shape mismatch");
    TORCH_CHECK(sh_up.size(0) == F_e && sh_up.size(1) == D, "sh_up shape mismatch");
    TORCH_CHECK(sh_down.size(0) == D && sh_down.size(1) == F_e, "sh_down shape mismatch");
    TORCH_CHECK(r_gate.size(2) == D && r_up.size(1) == F_e && r_up.size(2) == D, "r_gate/r_up shape mismatch");
    TORCH_CHECK(r_down.size(1) == D && r_down.size(2) == F_e, "r_down shape mismatch");

    const size_t smem1 = static_cast<size_t>(D) * sizeof(float);
    const size_t smem2 = static_cast<size_t>(M) * static_cast<size_t>(F_e) * sizeof(float);
    TORCH_CHECK(smem1 <= 48 * 1024 && smem2 <= 48 * 1024, "Shared memory requirement exceeds 48 KiB");

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int blocks_f = (F_e + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    const int blocks_d_fused = (D + STAGE2_COLS_PER_BLOCK - 1) / STAGE2_COLS_PER_BLOCK;
    const int blocks_d = (D + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    const int stage1_blocks = N * M * blocks_f;
    const int stage2_blocks = N * blocks_d_fused;
    const int fused_grid = stage1_blocks > stage2_blocks ? stage1_blocks : stage2_blocks;
    const int fused_threads = STAGE2_COLS_PER_BLOCK * M * WARP_SIZE;
    const size_t ws_numel = static_cast<size_t>(N) * static_cast<size_t>(M) * static_cast<size_t>(F_e);
    const size_t fused_smem2 = smem2 + static_cast<size_t>(STAGE2_COLS_PER_BLOCK * M) * sizeof(float);

    bool use_fused = false;
    size_t max_smem = smem1 > fused_smem2 ? smem1 : fused_smem2;
    if (z.scalar_type() == torch::kBFloat16 && (D % 8 == 0) && (F_e % 8 == 0) &&
        (M <= 4) && (max_smem <= 8192) && (ws_numel <= (size_t)16384)) {
        static int cached_blocks_per_sm = -1;
        static int cached_sm_count = -1;
        if (cached_blocks_per_sm < 0) {
            cached_blocks_per_sm = fused_occupancy_blocks_per_sm();
            int dev = 0;
            cudaGetDevice(&dev);
            cudaDeviceGetAttribute(&cached_sm_count, cudaDevAttrMultiProcessorCount, dev);
        }
        use_fused = fused_grid <= cached_blocks_per_sm * cached_sm_count;
    }

    if (use_fused) {
        auto y_out = torch::empty_like(z);
        const auto* z_ptr = reinterpret_cast<const __nv_bfloat16*>(z.data_ptr<at::BFloat16>());
        const auto* sg_ptr = reinterpret_cast<const __nv_bfloat16*>(sh_gate.data_ptr<at::BFloat16>());
        const auto* su_ptr = reinterpret_cast<const __nv_bfloat16*>(sh_up.data_ptr<at::BFloat16>());
        const auto* sd_ptr = reinterpret_cast<const __nv_bfloat16*>(sh_down.data_ptr<at::BFloat16>());
        const auto* rg_ptr = reinterpret_cast<const __nv_bfloat16*>(r_gate.data_ptr<at::BFloat16>());
        const auto* ru_ptr = reinterpret_cast<const __nv_bfloat16*>(r_up.data_ptr<at::BFloat16>());
        const auto* rd_ptr = reinterpret_cast<const __nv_bfloat16*>(r_down.data_ptr<at::BFloat16>());
        auto* y_ptr = reinterpret_cast<__nv_bfloat16*>(y_out.data_ptr<at::BFloat16>());
        if (M == 3) {
            micro_moe_fused_bf16_vec_kernel<3><<<fused_grid, fused_threads, max_smem, stream>>>(
                z_ptr, idx.data_ptr<int64_t>(), weights.data_ptr<float>(),
                sg_ptr, su_ptr, sd_ptr, rg_ptr, ru_ptr, rd_ptr,
                y_ptr, D, F_e, K, blocks_f, blocks_d_fused, stage1_blocks, stage2_blocks
            );
        } else {
            micro_moe_fused_bf16_vec_kernel<0><<<fused_grid, fused_threads, max_smem, stream>>>(
                z_ptr, idx.data_ptr<int64_t>(), weights.data_ptr<float>(),
                sg_ptr, su_ptr, sd_ptr, rg_ptr, ru_ptr, rd_ptr,
                y_ptr, D, F_e, K, blocks_f, blocks_d_fused, stage1_blocks, stage2_blocks
            );
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return y_out;
    }

    auto y_out = torch::empty_like(z);
    auto act_buf = torch::empty(
        {static_cast<int64_t>(ws_numel)},
        z.options().dtype(torch::kFloat32)
    );
    float* act_ptr = act_buf.data_ptr<float>();

    if (z.scalar_type() == torch::kBFloat16) {
        const auto* z_ptr = reinterpret_cast<const __nv_bfloat16*>(z.data_ptr<at::BFloat16>());
        const auto* sg_ptr = reinterpret_cast<const __nv_bfloat16*>(sh_gate.data_ptr<at::BFloat16>());
        const auto* su_ptr = reinterpret_cast<const __nv_bfloat16*>(sh_up.data_ptr<at::BFloat16>());
        const auto* sd_ptr = reinterpret_cast<const __nv_bfloat16*>(sh_down.data_ptr<at::BFloat16>());
        const auto* rg_ptr = reinterpret_cast<const __nv_bfloat16*>(r_gate.data_ptr<at::BFloat16>());
        const auto* ru_ptr = reinterpret_cast<const __nv_bfloat16*>(r_up.data_ptr<at::BFloat16>());
        const auto* rd_ptr = reinterpret_cast<const __nv_bfloat16*>(r_down.data_ptr<at::BFloat16>());
        auto* y_ptr = reinterpret_cast<__nv_bfloat16*>(y_out.data_ptr<at::BFloat16>());

        if ((D % 8 == 0) && (F_e % 8 == 0)) {
            dim3 grid1(blocks_f, M, N);
            dim3 grid2(blocks_d, N, 1);
            micro_moe_gate_up_silu_bf16_vec_kernel<<<grid1, BLOCK_THREADS, smem1, stream>>>(
                z_ptr, idx.data_ptr<int64_t>(), weights.data_ptr<float>(),
                sg_ptr, su_ptr, rg_ptr, ru_ptr, act_ptr, D, F_e, K
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            micro_moe_down_reduce_bf16_vec_kernel<<<grid2, BLOCK_THREADS, smem2, stream>>>(
                act_ptr, idx.data_ptr<int64_t>(), sd_ptr, rd_ptr, y_ptr, D, F_e, K
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        } else {
            dim3 grid1(blocks_f, M, N);
            dim3 grid2(blocks_d, N, 1);
            micro_moe_gate_up_silu_generic_kernel<__nv_bfloat16><<<grid1, BLOCK_THREADS, smem1, stream>>>(
                z_ptr, idx.data_ptr<int64_t>(), weights.data_ptr<float>(),
                sg_ptr, su_ptr, rg_ptr, ru_ptr, act_ptr, D, F_e, K
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            micro_moe_down_reduce_generic_kernel<__nv_bfloat16><<<grid2, BLOCK_THREADS, smem2, stream>>>(
                act_ptr, idx.data_ptr<int64_t>(), sd_ptr, rd_ptr, y_ptr, D, F_e, K
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
    } else if (z.scalar_type() == torch::kFloat32) {
        dim3 grid1(blocks_f, M, N);
        dim3 grid2(blocks_d, N, 1);
        micro_moe_gate_up_silu_generic_kernel<float><<<grid1, BLOCK_THREADS, smem1, stream>>>(
            z.data_ptr<float>(), idx.data_ptr<int64_t>(), weights.data_ptr<float>(),
            sh_gate.data_ptr<float>(), sh_up.data_ptr<float>(),
            r_gate.data_ptr<float>(), r_up.data_ptr<float>(),
            act_ptr, D, F_e, K
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        micro_moe_down_reduce_generic_kernel<float><<<grid2, BLOCK_THREADS, smem2, stream>>>(
            act_ptr, idx.data_ptr<int64_t>(),
            sh_down.data_ptr<float>(), r_down.data_ptr<float>(),
            y_out.data_ptr<float>(), D, F_e, K
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
        TORCH_CHECK(false, "micro_moe_decode_fused_fwd supports float32 and bfloat16 only");
    }

    return y_out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fwd", &micro_moe_decode_fused_fwd, "Fused single-launch Shrew-16M Micro-MoE SwiGLU decode forward (CUDA)");
}
