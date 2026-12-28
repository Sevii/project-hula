// Fused Micro-MoE Decode CUDA Kernel for Shrew-16M (Blackwell sm_120).
//
// Computes for small-batch decode (N >= 1, optimized for B=1..8):
//   y[n] = SwiGLU_shared(z[n]) + sum_{k=0..K-1} weights[n, k] * SwiGLU_{idx[n, k]}(z[n])
//
// Design (2 L2-resident kernels, zero global atomics, zero expert-gather copies):
//   Stage 1 (micro_moe_gate_up_silu_*_kernel):
//     - Grid: (ceil(F_e / 4), M = 1 + K, N), Block: 128 threads (4 warps, 1 warp per F_e row).
//     - Caches z[n, 0..D-1] in shared memory (1.5 KiB for D=384) once per CTA.
//     - Streams 128-bit uint4 (8 BF16) / float4 (4 FP32) loads from W_gate & W_up directly
//       from the selected expert rows (eliminating PyTorch's 3x weight gather copies!).
//     - Accumulates gate & up dots in FP32, applies SiLU(gate) * up * weight_m, writes tiny
//       [N, M, F_e] FP32 workspace (3 KiB for N=1, M=3, F_e=256 -> stays 100% L2-hot!).
//
//   Stage 2 (micro_moe_down_reduce_*_kernel):
//     - Grid: (ceil(D / 4), N), Block: 128 threads (4 warps, 1 warp per output channel col).
//     - Caches all M * F_e FP32 activations in shared memory (3 KiB) once per CTA.
//     - Each warp streams W_down[e_m, col, :] across ALL M experts (for F_e=256 BF16, exactly
//       1 uint4 load per lane per expert!), sums shared + routed experts in FP32 registers,
//       and writes y[n, col] once with ZERO global atomics.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <math.h>

namespace {

constexpr int WARP_SIZE = 32;
constexpr int WARPS_PER_BLOCK = 4;
constexpr int BLOCK_THREADS = WARPS_PER_BLOCK * WARP_SIZE;  // 128

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

// ============================================================================
// BF16 Vectorized Fast Path (D % 8 == 0 and F_e % 8 == 0)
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
    extern __shared__ float smem_z[];  // [D]

    const int n = blockIdx.z;
    const int m = blockIdx.y;  // 0 = shared, 1..K = routed
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * WARPS_PER_BLOCK + warp_id;

    // Cooperatively load z[n, :] into shared memory as FP32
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
    extern __shared__ float smem_act[];  // [M * F_e]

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

    const int n_vec = F_e >> 3;  // F_e / 8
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

}  // namespace

torch::Tensor micro_moe_decode_fwd(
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

    z = z.contiguous();
    idx = idx.contiguous();
    weights = weights.contiguous();
    sh_gate = sh_gate.contiguous();
    sh_up = sh_up.contiguous();
    sh_down = sh_down.contiguous();
    r_gate = r_gate.contiguous();
    r_up = r_up.contiguous();
    r_down = r_down.contiguous();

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

    auto act_buf = torch::empty({N, M, F_e}, z.options().dtype(torch::kFloat32));
    auto y_out = torch::empty_like(z);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    dim3 grid1((F_e + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK, M, N);
    dim3 grid2((D + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK, N, 1);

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
            micro_moe_gate_up_silu_bf16_vec_kernel<<<grid1, BLOCK_THREADS, smem1, stream>>>(
                z_ptr, idx.data_ptr<int64_t>(), weights.data_ptr<float>(),
                sg_ptr, su_ptr, rg_ptr, ru_ptr, act_buf.data_ptr<float>(), D, F_e, K
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            micro_moe_down_reduce_bf16_vec_kernel<<<grid2, BLOCK_THREADS, smem2, stream>>>(
                act_buf.data_ptr<float>(), idx.data_ptr<int64_t>(), sd_ptr, rd_ptr, y_ptr, D, F_e, K
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        } else {
            micro_moe_gate_up_silu_generic_kernel<__nv_bfloat16><<<grid1, BLOCK_THREADS, smem1, stream>>>(
                z_ptr, idx.data_ptr<int64_t>(), weights.data_ptr<float>(),
                sg_ptr, su_ptr, rg_ptr, ru_ptr, act_buf.data_ptr<float>(), D, F_e, K
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            micro_moe_down_reduce_generic_kernel<__nv_bfloat16><<<grid2, BLOCK_THREADS, smem2, stream>>>(
                act_buf.data_ptr<float>(), idx.data_ptr<int64_t>(), sd_ptr, rd_ptr, y_ptr, D, F_e, K
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
    } else if (z.scalar_type() == torch::kFloat32) {
        micro_moe_gate_up_silu_generic_kernel<float><<<grid1, BLOCK_THREADS, smem1, stream>>>(
            z.data_ptr<float>(), idx.data_ptr<int64_t>(), weights.data_ptr<float>(),
            sh_gate.data_ptr<float>(), sh_up.data_ptr<float>(),
            r_gate.data_ptr<float>(), r_up.data_ptr<float>(),
            act_buf.data_ptr<float>(), D, F_e, K
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        micro_moe_down_reduce_generic_kernel<float><<<grid2, BLOCK_THREADS, smem2, stream>>>(
            act_buf.data_ptr<float>(), idx.data_ptr<int64_t>(),
            sh_down.data_ptr<float>(), r_down.data_ptr<float>(),
            y_out.data_ptr<float>(), D, F_e, K
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
        TORCH_CHECK(false, "micro_moe_decode_fwd supports float32 and bfloat16 only");
    }

    return y_out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fwd", &micro_moe_decode_fwd, "Fused Shrew-16M Micro-MoE SwiGLU decode forward (CUDA)");
}
