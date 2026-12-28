// Ultra-Fast Single-Launch Blackwell (sm_120) Micro-MoE Decode CUDA Kernel v2 for Shrew-16M.
//
// Champion architecture from Blackwell sm_120 profiling shootout (`48 x 256 ZERO-SMEM`):
//   1. Exact 1-Wave 48-Block SM Layout (48 CTAs x 256 threads = 8 warps = 16 half-warps/block):
//      - 48 x 16 = 768 Stage-1 rows EXACTLY (0 idle threads, 0 wave tail!).
//      - 48 x 8  = 384 Stage-2 cols EXACTLY (0 idle threads, 0 wave tail!).
//      - Only 48 barrier arrivals (4x less crossbar contention than 192 CTAs), zero `__nanosleep`.
//   2. ZERO Shared Memory in BOTH Stage 1 and Stage 2:
//      - Stage 1: 16-lane exact-divisor half-warps (16 x 3 uint4 = 48 uint4 = 384 BF16 exact!).
//        Each thread reads its 3 uint4s of z via __ldg, hoists all 6 W_gate/W_up 128-bit loads,
//        accumulates in FP32, runs 4-step half-warp shuffle + SFU `__expf` -> g_v2_act_workspace.
//      - Stage 2: ZERO smem copy, ZERO extra `__syncthreads()`! Each of the 8 warps owns 1 output
//        column, hoists all 3 expert 128-bit uint4 W_down loads concurrently (32 x 8 = 256 exact!),
//        accumulates in FP32 against L2/L1-hot g_v2_act_workspace, and writes y_out[col] with
//        ZERO global atomics.
//   3. Native Mixed-Precision (BF16 z x FP32 weights) Single-Launch Path:
//      - Under `torch.amp.autocast(bf16)` with FP32 model weights, reads ONLY the 3 active experts
//        directly via float4 instead of casting all 16 experts (56.5 MB -> 3.5 MB, 16x less traffic!).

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
constexpr int HALF_WARP = 16;
constexpr int V2_GRID_48 = 48;
constexpr int V2_THREADS_256 = 256;  // 8 warps = 16 half-warps

__device__ unsigned int g_v2_barrier_arrival = 0;
__device__ unsigned int g_v2_barrier_sense = 0;
__device__ float g_v2_act_workspace[16384];

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__device__ __forceinline__ float half_warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset, HALF_WARP);
    }
    return val;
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

__device__ __forceinline__ void unpack8_bf16(uint4 v, float4& o0, float4& o1) {
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
    const float2 f0 = __bfloat1622float2(b2[0]);
    const float2 f1 = __bfloat1622float2(b2[1]);
    const float2 f2 = __bfloat1622float2(b2[2]);
    const float2 f3 = __bfloat1622float2(b2[3]);
    o0 = make_float4(f0.x, f0.y, f1.x, f1.y);
    o1 = make_float4(f2.x, f2.y, f3.x, f3.y);
}

__device__ __forceinline__ void barrier_48(int tid, unsigned int expected_sense) {
    __syncthreads();
    if (tid == 0) {
        auto arrival = cuda::atomic_ref<unsigned int, cuda::thread_scope_device>(g_v2_barrier_arrival);
        auto sense = cuda::atomic_ref<unsigned int, cuda::thread_scope_device>(g_v2_barrier_sense);
        const unsigned int arrived = arrival.fetch_add(1u, cuda::memory_order_acq_rel);
        if (arrived == (unsigned int)(V2_GRID_48 - 1)) {
            arrival.store(0u, cuda::memory_order_relaxed);
            sense.fetch_add(1u, cuda::memory_order_release);
        } else {
            while (sense.load(cuda::memory_order_acquire) < expected_sense) {
            }
        }
    }
    __syncthreads();
}

// ============================================================================
// Fast Path 1: Specialized Shrew-16M BF16 x BF16 (N=1, D=384, F_e=256, K=2)
// Grid = 48 blocks, Block = 256 threads (8 warps / 16 half-warps), ZERO shared memory
// ============================================================================

__global__ __launch_bounds__(V2_THREADS_256, 1)
void micro_moe_shrew_v2_bf16_d384_f256_k2_kernel(
    const __nv_bfloat16* __restrict__ z,
    const int64_t* __restrict__ idx,
    const float* __restrict__ weights,
    const __nv_bfloat16* __restrict__ sh_gate,
    const __nv_bfloat16* __restrict__ sh_up,
    const __nv_bfloat16* __restrict__ sh_down,
    const __nv_bfloat16* __restrict__ r_gate,
    const __nv_bfloat16* __restrict__ r_up,
    const __nv_bfloat16* __restrict__ r_down,
    __nv_bfloat16* __restrict__ y_out
) {
    const int bid = blockIdx.x;   // 0..47
    const int tid = threadIdx.x;  // 0..255

    unsigned int expected_sense = 0;
    if (tid == 0) {
        auto sens0 = cuda::atomic_ref<unsigned int, cuda::thread_scope_device>(g_v2_barrier_sense);
        expected_sense = sens0.load(cuda::memory_order_relaxed) + 1u;
    }

    const int64_t e0 = idx[0];
    const int64_t e1 = idx[1];

    // Stage 1: 48 blocks x 16 half-warps = 768 rows EXACTLY (0 idle threads, 0 smem)
    {
        const int half_id = tid >> 4;                 // 0..15
        const int hlane = tid & 15;                   // 0..15
        const int global_row = (bid << 4) + half_id;  // 0..767
        const int m = global_row >> 8;                // 0, 1, 2
        const int row = global_row & 255;             // 0..255

        const __nv_bfloat16* wg_row;
        const __nv_bfloat16* wu_row;
        float w_scale;
        if (m == 0) {
            wg_row = sh_gate + (size_t)row * 384;
            wu_row = sh_up + (size_t)row * 384;
            w_scale = 1.0f;
        } else if (m == 1) {
            const size_t off = ((size_t)e0 * 256 + row) * 384;
            wg_row = r_gate + off;
            wu_row = r_up + off;
            w_scale = weights[0];
        } else {
            const size_t off = ((size_t)e1 * 256 + row) * 384;
            wg_row = r_gate + off;
            wu_row = r_up + off;
            w_scale = weights[1];
        }

        const uint4* z_v = reinterpret_cast<const uint4*>(z);
        const uint4* wg_v = reinterpret_cast<const uint4*>(wg_row);
        const uint4* wu_v = reinterpret_cast<const uint4*>(wu_row);

        const uint4 zv0 = __ldg(z_v + hlane);
        const uint4 zv1 = __ldg(z_v + hlane + 16);
        const uint4 zv2 = __ldg(z_v + hlane + 32);

        const uint4 g0 = __ldg(wg_v + hlane);
        const uint4 u0 = __ldg(wu_v + hlane);
        const uint4 g1 = __ldg(wg_v + hlane + 16);
        const uint4 u1 = __ldg(wu_v + hlane + 16);
        const uint4 g2 = __ldg(wg_v + hlane + 32);
        const uint4 u2 = __ldg(wu_v + hlane + 32);

        float4 z0a, z0b, z1a, z1b, z2a, z2b;
        unpack8_bf16(zv0, z0a, z0b);
        unpack8_bf16(zv1, z1a, z1b);
        unpack8_bf16(zv2, z2a, z2b);

        float dot_g = 0.0f;
        float dot_u = 0.0f;
        dot_g = dot8_bf16_f32(g0, z0a, z0b, dot_g);
        dot_u = dot8_bf16_f32(u0, z0a, z0b, dot_u);
        dot_g = dot8_bf16_f32(g1, z1a, z1b, dot_g);
        dot_u = dot8_bf16_f32(u1, z1a, z1b, dot_u);
        dot_g = dot8_bf16_f32(g2, z2a, z2b, dot_g);
        dot_u = dot8_bf16_f32(u2, z2a, z2b, dot_u);

        dot_g = half_warp_reduce_sum(dot_g);
        dot_u = half_warp_reduce_sum(dot_u);

        if (hlane == 0) {
            const float sig = 1.0f / (1.0f + __expf(-dot_g));
            g_v2_act_workspace[global_row] = (dot_g * sig) * dot_u * w_scale;
        }
    }

    barrier_48(tid, expected_sense);

    // Stage 2: ZERO smem, ZERO extra __syncthreads(), 48 x 8 warps = 384 cols EXACTLY
    const int warp_id = tid >> 5;           // 0..7
    const int lane = tid & 31;              // 0..31
    const int col = (bid << 3) + warp_id;   // 0..383

    const uint4* wd0_v = reinterpret_cast<const uint4*>(sh_down + (size_t)col * 256);
    const uint4* wd1_v = reinterpret_cast<const uint4*>(r_down + ((size_t)e0 * 384 + col) * 256);
    const uint4* wd2_v = reinterpret_cast<const uint4*>(r_down + ((size_t)e1 * 384 + col) * 256);

    const uint4 dv0 = __ldg(wd0_v + lane);
    const uint4 dv1 = __ldg(wd1_v + lane);
    const uint4 dv2 = __ldg(wd2_v + lane);

    const float4* a0_v = reinterpret_cast<const float4*>(g_v2_act_workspace);
    const float4* a1_v = reinterpret_cast<const float4*>(g_v2_act_workspace + 256);
    const float4* a2_v = reinterpret_cast<const float4*>(g_v2_act_workspace + 512);

    float acc = 0.0f;
    acc = dot8_bf16_f32(dv0, a0_v[2 * lane], a0_v[2 * lane + 1], acc);
    acc = dot8_bf16_f32(dv1, a1_v[2 * lane], a1_v[2 * lane + 1], acc);
    acc = dot8_bf16_f32(dv2, a2_v[2 * lane], a2_v[2 * lane + 1], acc);

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        y_out[col] = __float2bfloat16(acc);
    }
}

// ============================================================================
// Fast Path 1B: Mixed-Precision Shrew-16M (BF16 z x FP32 weights, N=1, D=384, F_e=256, K=2)
// Grid = 48 blocks, Block = 256 threads, ZERO shared memory
// ============================================================================

__global__ __launch_bounds__(V2_THREADS_256, 1)
void micro_moe_shrew_v2_mixed_bf16z_fp32w_d384_f256_k2_kernel(
    const __nv_bfloat16* __restrict__ z,
    const int64_t* __restrict__ idx,
    const float* __restrict__ weights,
    const float* __restrict__ sh_gate,
    const float* __restrict__ sh_up,
    const float* __restrict__ sh_down,
    const float* __restrict__ r_gate,
    const float* __restrict__ r_up,
    const float* __restrict__ r_down,
    __nv_bfloat16* __restrict__ y_out
) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;

    unsigned int expected_sense = 0;
    if (tid == 0) {
        auto sens0 = cuda::atomic_ref<unsigned int, cuda::thread_scope_device>(g_v2_barrier_sense);
        expected_sense = sens0.load(cuda::memory_order_relaxed) + 1u;
    }

    const int64_t e0 = idx[0];
    const int64_t e1 = idx[1];

    {
        const int half_id = tid >> 4;
        const int hlane = tid & 15;
        const int global_row = (bid << 4) + half_id;
        const int m = global_row >> 8;
        const int row = global_row & 255;

        const float* wg_row;
        const float* wu_row;
        float w_scale;
        if (m == 0) {
            wg_row = sh_gate + (size_t)row * 384;
            wu_row = sh_up + (size_t)row * 384;
            w_scale = 1.0f;
        } else if (m == 1) {
            const size_t off = ((size_t)e0 * 256 + row) * 384;
            wg_row = r_gate + off;
            wu_row = r_up + off;
            w_scale = weights[0];
        } else {
            const size_t off = ((size_t)e1 * 256 + row) * 384;
            wg_row = r_gate + off;
            wu_row = r_up + off;
            w_scale = weights[1];
        }

        const uint4* z_v = reinterpret_cast<const uint4*>(z);
        const float4* wg_v = reinterpret_cast<const float4*>(wg_row);
        const float4* wu_v = reinterpret_cast<const float4*>(wu_row);

        float dot_g = 0.0f;
        float dot_u = 0.0f;
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int i = hlane + k * 16;
            float4 za, zb;
            unpack8_bf16(__ldg(z_v + i), za, zb);
            const float4 ga = __ldg(wg_v + 2 * i);
            const float4 gb = __ldg(wg_v + 2 * i + 1);
            const float4 ua = __ldg(wu_v + 2 * i);
            const float4 ub = __ldg(wu_v + 2 * i + 1);
            dot_g = dot4_f32(ga, za, dot_g);
            dot_g = dot4_f32(gb, zb, dot_g);
            dot_u = dot4_f32(ua, za, dot_u);
            dot_u = dot4_f32(ub, zb, dot_u);
        }

        dot_g = half_warp_reduce_sum(dot_g);
        dot_u = half_warp_reduce_sum(dot_u);

        if (hlane == 0) {
            const float sig = 1.0f / (1.0f + __expf(-dot_g));
            g_v2_act_workspace[global_row] = (dot_g * sig) * dot_u * w_scale;
        }
    }

    barrier_48(tid, expected_sense);

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int col = (bid << 3) + warp_id;

    const float4* wd0_v = reinterpret_cast<const float4*>(sh_down + (size_t)col * 256);
    const float4* wd1_v = reinterpret_cast<const float4*>(r_down + ((size_t)e0 * 384 + col) * 256);
    const float4* wd2_v = reinterpret_cast<const float4*>(r_down + ((size_t)e1 * 384 + col) * 256);

    const float4* a0_v = reinterpret_cast<const float4*>(g_v2_act_workspace);
    const float4* a1_v = reinterpret_cast<const float4*>(g_v2_act_workspace + 256);
    const float4* a2_v = reinterpret_cast<const float4*>(g_v2_act_workspace + 512);

    float acc = 0.0f;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int idx4 = 2 * lane + p;
        const float4 d0 = __ldg(wd0_v + idx4);
        const float4 d1 = __ldg(wd1_v + idx4);
        const float4 d2 = __ldg(wd2_v + idx4);
        acc = dot4_f32(d0, a0_v[idx4], acc);
        acc = dot4_f32(d1, a1_v[idx4], acc);
        acc = dot4_f32(d2, a2_v[idx4], acc);
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        y_out[col] = __float2bfloat16(acc);
    }
}

// ============================================================================
// General Two-Kernel Fallback (any N, D, F_e, K, BF16/FP32/Mixed)
// ============================================================================

template <typename T>
__device__ __forceinline__ float to_f32(T x);
template <> __device__ __forceinline__ float to_f32<float>(float x) { return x; }
template <> __device__ __forceinline__ float to_f32<__nv_bfloat16>(__nv_bfloat16 x) { return __bfloat162float(x); }

template <typename T>
__device__ __forceinline__ T from_f32(float x);
template <> __device__ __forceinline__ float from_f32<float>(float x) { return x; }
template <> __device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float x) { return __float2bfloat16(x); }

template <typename act_t, typename wt_t>
__global__ void micro_moe_v2_gate_up_generic_kernel(
    const act_t* __restrict__ z,
    const int64_t* __restrict__ idx,
    const float* __restrict__ weights,
    const wt_t* __restrict__ sh_gate,
    const wt_t* __restrict__ sh_up,
    const wt_t* __restrict__ r_gate,
    const wt_t* __restrict__ r_up,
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
    const int row = blockIdx.x * 4 + warp_id;

    const act_t* z_row = z + (size_t)n * D;
    for (int i = threadIdx.x; i < D; i += 128) {
        smem_z[i] = to_f32(z_row[i]);
    }
    __syncthreads();

    if (row >= F_e) return;

    const wt_t* wg_row;
    const wt_t* wu_row;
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
        const int M = 1 + K;
        act_out[((size_t)n * M + m) * F_e + row] = (dot_g * sig) * dot_u * w_scale;
    }
}

template <typename act_t, typename wt_t>
__global__ void micro_moe_v2_down_generic_kernel(
    const float* __restrict__ act_in,
    const int64_t* __restrict__ idx,
    const wt_t* __restrict__ sh_down,
    const wt_t* __restrict__ r_down,
    act_t* __restrict__ y_out,
    int D,
    int F_e,
    int K
) {
    extern __shared__ float smem_act[];
    const int n = blockIdx.y;
    const int M = 1 + K;
    const int total_act = M * F_e;
    const float* act_n = act_in + (size_t)n * total_act;

    for (int i = threadIdx.x; i < total_act; i += 128) {
        smem_act[i] = act_n[i];
    }
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col = blockIdx.x * 4 + warp_id;
    if (col >= D) return;

    float acc = 0.0f;
    for (int m = 0; m < M; ++m) {
        const wt_t* wd_row;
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
        y_out[(size_t)n * D + col] = from_f32<act_t>(acc);
    }
}

}  // namespace

torch::Tensor micro_moe_decode_v2_fwd(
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

    const auto z_dt = z.scalar_type();
    const auto w_dt = sh_gate.scalar_type();
    TORCH_CHECK(
        sh_up.scalar_type() == w_dt && sh_down.scalar_type() == w_dt &&
        r_gate.scalar_type() == w_dt && r_up.scalar_type() == w_dt && r_down.scalar_type() == w_dt,
        "All expert weight tensors must share the same dtype"
    );

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto y_out = torch::empty_like(z);

    // Ultra-Fast Single-Launch 48-Block ZERO-SMEM Path (Shrew-16M N=1, D=384, F_e=256, K=2)
    if (N == 1 && D == 384 && F_e == 256 && K == 2 && z_dt == torch::kBFloat16) {
        static int sm_count = -1;
        if (sm_count < 0) {
            int dev = 0;
            cudaGetDevice(&dev);
            cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev);
        }
        if (sm_count >= V2_GRID_48) {
            const auto* z_ptr = reinterpret_cast<const __nv_bfloat16*>(z.data_ptr<at::BFloat16>());
            auto* y_ptr = reinterpret_cast<__nv_bfloat16*>(y_out.data_ptr<at::BFloat16>());
            if (w_dt == torch::kBFloat16) {
                micro_moe_shrew_v2_bf16_d384_f256_k2_kernel<<<V2_GRID_48, V2_THREADS_256, 0, stream>>>(
                    z_ptr, idx.data_ptr<int64_t>(), weights.data_ptr<float>(),
                    reinterpret_cast<const __nv_bfloat16*>(sh_gate.data_ptr<at::BFloat16>()),
                    reinterpret_cast<const __nv_bfloat16*>(sh_up.data_ptr<at::BFloat16>()),
                    reinterpret_cast<const __nv_bfloat16*>(sh_down.data_ptr<at::BFloat16>()),
                    reinterpret_cast<const __nv_bfloat16*>(r_gate.data_ptr<at::BFloat16>()),
                    reinterpret_cast<const __nv_bfloat16*>(r_up.data_ptr<at::BFloat16>()),
                    reinterpret_cast<const __nv_bfloat16*>(r_down.data_ptr<at::BFloat16>()),
                    y_ptr
                );
                C10_CUDA_KERNEL_LAUNCH_CHECK();
                return y_out;
            }
            if (w_dt == torch::kFloat32) {
                micro_moe_shrew_v2_mixed_bf16z_fp32w_d384_f256_k2_kernel<<<V2_GRID_48, V2_THREADS_256, 0, stream>>>(
                    z_ptr, idx.data_ptr<int64_t>(), weights.data_ptr<float>(),
                    sh_gate.data_ptr<float>(), sh_up.data_ptr<float>(), sh_down.data_ptr<float>(),
                    r_gate.data_ptr<float>(), r_up.data_ptr<float>(), r_down.data_ptr<float>(),
                    y_ptr
                );
                C10_CUDA_KERNEL_LAUNCH_CHECK();
                return y_out;
            }
        }
    }

    // Generic Two-Kernel Fallback (N > 1, edge shapes, FP32)
    const size_t smem1 = static_cast<size_t>(D) * sizeof(float);
    const size_t smem2 = static_cast<size_t>(M) * static_cast<size_t>(F_e) * sizeof(float);
    TORCH_CHECK(smem1 <= 48 * 1024 && smem2 <= 48 * 1024, "Shared memory requirement exceeds 48 KiB");

    const size_t ws_numel = static_cast<size_t>(N) * static_cast<size_t>(M) * static_cast<size_t>(F_e);
    auto act_buf = torch::empty({static_cast<int64_t>(ws_numel)}, z.options().dtype(torch::kFloat32));
    float* act_ptr = act_buf.data_ptr<float>();

    dim3 grid1((F_e + 3) / 4, M, N);
    dim3 grid2((D + 3) / 4, N, 1);

    if (z_dt == torch::kBFloat16 && w_dt == torch::kBFloat16) {
        micro_moe_v2_gate_up_generic_kernel<__nv_bfloat16, __nv_bfloat16><<<grid1, 128, smem1, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(z.data_ptr<at::BFloat16>()),
            idx.data_ptr<int64_t>(), weights.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(sh_gate.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(sh_up.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(r_gate.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(r_up.data_ptr<at::BFloat16>()),
            act_ptr, D, F_e, K
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        micro_moe_v2_down_generic_kernel<__nv_bfloat16, __nv_bfloat16><<<grid2, 128, smem2, stream>>>(
            act_ptr, idx.data_ptr<int64_t>(),
            reinterpret_cast<const __nv_bfloat16*>(sh_down.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(r_down.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(y_out.data_ptr<at::BFloat16>()), D, F_e, K
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else if (z_dt == torch::kBFloat16 && w_dt == torch::kFloat32) {
        micro_moe_v2_gate_up_generic_kernel<__nv_bfloat16, float><<<grid1, 128, smem1, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(z.data_ptr<at::BFloat16>()),
            idx.data_ptr<int64_t>(), weights.data_ptr<float>(),
            sh_gate.data_ptr<float>(), sh_up.data_ptr<float>(),
            r_gate.data_ptr<float>(), r_up.data_ptr<float>(),
            act_ptr, D, F_e, K
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        micro_moe_v2_down_generic_kernel<__nv_bfloat16, float><<<grid2, 128, smem2, stream>>>(
            act_ptr, idx.data_ptr<int64_t>(),
            sh_down.data_ptr<float>(), r_down.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(y_out.data_ptr<at::BFloat16>()), D, F_e, K
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else if (z_dt == torch::kFloat32 && w_dt == torch::kFloat32) {
        micro_moe_v2_gate_up_generic_kernel<float, float><<<grid1, 128, smem1, stream>>>(
            z.data_ptr<float>(), idx.data_ptr<int64_t>(), weights.data_ptr<float>(),
            sh_gate.data_ptr<float>(), sh_up.data_ptr<float>(),
            r_gate.data_ptr<float>(), r_up.data_ptr<float>(),
            act_ptr, D, F_e, K
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        micro_moe_v2_down_generic_kernel<float, float><<<grid2, 128, smem2, stream>>>(
            act_ptr, idx.data_ptr<int64_t>(),
            sh_down.data_ptr<float>(), r_down.data_ptr<float>(),
            y_out.data_ptr<float>(), D, F_e, K
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
        TORCH_CHECK(false, "micro_moe_decode_v2_fwd supports (BF16,BF16), (BF16,FP32), and (FP32,FP32)");
    }

    return y_out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fwd", &micro_moe_decode_v2_fwd, "Ultra-fast 48-block ZERO-SMEM Shrew-16M Micro-MoE decode v2 (CUDA)");
}
