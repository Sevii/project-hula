// Ultra-Fast Single-Launch 1-Wave Blackwell (sm_120) Micro-MoE Decode Kernel for Trapdoor24.
//
// Specialized exact-divisor 1-wave layout for Trapdoor24 (`N=1, D=512, F_e=256, K=2, E=32`):
//   - Grid = 64 CTAs x 256 threads (8 warps = 16 half-warps), ZERO shared memory!
//   - Fits in ONE resident wave on RTX 5070 Ti (70 SMs) with a sense-reversing barrier (CUDA-graph safe!).
//   - Stage 1 (`bid < 48`): 48 x 16 = 768 rows EXACTLY (3 active experts x 256); 16 lanes x 4 uint4 = 512 BF16 exact!
//   - Stage 2 (all 64 CTAs): 64 x 8 = 512 cols EXACTLY (0 idle threads!); 32 lanes x 1 uint4 = 256 BF16 exact!
//   - Native BF16xBF16 AND mixed BF16xFP32 paths (under autocast(bf16), reads ONLY 3 active experts
//     directly via float4 instead of casting all 32 experts -> 10.7x less HBM/L2 traffic!).
//   - Generic two-kernel fallback handles N > 1, FP32, and arbitrary (D, F_e, K) edge shapes.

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
constexpr int T24_GRID_64 = 64;
constexpr int T24_THREADS_256 = 256;

__device__ unsigned int g_t24_barrier_arrival = 0;
__device__ unsigned int g_t24_barrier_sense = 0;
__device__ float g_t24_act_workspace[16384];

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

__device__ __forceinline__ void unpack8_bf16(uint4 v, float4& o0, float4& o1) {
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
    const float2 f0 = __bfloat1622float2(b2[0]);
    const float2 f1 = __bfloat1622float2(b2[1]);
    const float2 f2 = __bfloat1622float2(b2[2]);
    const float2 f3 = __bfloat1622float2(b2[3]);
    o0 = make_float4(f0.x, f0.y, f1.x, f1.y);
    o1 = make_float4(f2.x, f2.y, f3.x, f3.y);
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

__device__ __forceinline__ void barrier_64(int tid, unsigned int expected_sense) {
    __syncthreads();
    if (tid == 0) {
        auto arrival = cuda::atomic_ref<unsigned int, cuda::thread_scope_device>(g_t24_barrier_arrival);
        auto sense = cuda::atomic_ref<unsigned int, cuda::thread_scope_device>(g_t24_barrier_sense);
        const unsigned int arrived = arrival.fetch_add(1u, cuda::memory_order_acq_rel);
        if (arrived == (unsigned int)(T24_GRID_64 - 1)) {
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
// Fast Path 1: Trapdoor24 BF16 x BF16 (N=1, D=512, F_e=256, K=2)
// ============================================================================

__global__ __launch_bounds__(T24_THREADS_256, 1)
void trapdoor24_moe_bf16_d512_f256_k2_kernel(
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
    const int bid = blockIdx.x;   // 0..63
    const int tid = threadIdx.x;  // 0..255

    unsigned int expected_sense = 0;
    if (tid == 0) {
        auto sens0 = cuda::atomic_ref<unsigned int, cuda::thread_scope_device>(g_t24_barrier_sense);
        expected_sense = sens0.load(cuda::memory_order_relaxed) + 1u;
    }

    const int64_t e0 = idx[0];
    const int64_t e1 = idx[1];

    // Stage 1: first 48 CTAs x 16 half-warps = 768 rows EXACTLY (3 experts x 256)
    if (bid < 48) {
        const int half_id = tid >> 4;
        const int hlane = tid & 15;
        const int global_row = (bid << 4) + half_id;  // 0..767
        const int m = global_row >> 8;                // 0, 1, 2
        const int row = global_row & 255;             // 0..255

        const __nv_bfloat16* wg_row;
        const __nv_bfloat16* wu_row;
        float w_scale;
        if (m == 0) {
            wg_row = sh_gate + (size_t)row * 512;
            wu_row = sh_up + (size_t)row * 512;
            w_scale = 1.0f;
        } else if (m == 1) {
            const size_t off = ((size_t)e0 * 256 + row) * 512;
            wg_row = r_gate + off;
            wu_row = r_up + off;
            w_scale = weights[0];
        } else {
            const size_t off = ((size_t)e1 * 256 + row) * 512;
            wg_row = r_gate + off;
            wu_row = r_up + off;
            w_scale = weights[1];
        }

        // 512 BF16 = 64 uint4 -> 16 lanes x 4 uint4 EXACTLY!
        const uint4* z_v = reinterpret_cast<const uint4*>(z);
        const uint4* wg_v = reinterpret_cast<const uint4*>(wg_row);
        const uint4* wu_v = reinterpret_cast<const uint4*>(wu_row);

        const uint4 zv0 = __ldg(z_v + hlane);
        const uint4 zv1 = __ldg(z_v + hlane + 16);
        const uint4 zv2 = __ldg(z_v + hlane + 32);
        const uint4 zv3 = __ldg(z_v + hlane + 48);

        const uint4 g0 = wg_v[hlane];
        const uint4 u0 = wu_v[hlane];
        const uint4 g1 = wg_v[hlane + 16];
        const uint4 u1 = wu_v[hlane + 16];
        const uint4 g2 = wg_v[hlane + 32];
        const uint4 u2 = wu_v[hlane + 32];
        const uint4 g3 = wg_v[hlane + 48];
        const uint4 u3 = wu_v[hlane + 48];

        float4 z0a, z0b, z1a, z1b, z2a, z2b, z3a, z3b;
        unpack8_bf16(zv0, z0a, z0b);
        unpack8_bf16(zv1, z1a, z1b);
        unpack8_bf16(zv2, z2a, z2b);
        unpack8_bf16(zv3, z3a, z3b);

        float dot_g = 0.0f;
        float dot_u = 0.0f;
        dot_g = dot8_bf16_f32(g0, z0a, z0b, dot_g);
        dot_u = dot8_bf16_f32(u0, z0a, z0b, dot_u);
        dot_g = dot8_bf16_f32(g1, z1a, z1b, dot_g);
        dot_u = dot8_bf16_f32(u1, z1a, z1b, dot_u);
        dot_g = dot8_bf16_f32(g2, z2a, z2b, dot_g);
        dot_u = dot8_bf16_f32(u2, z2a, z2b, dot_u);
        dot_g = dot8_bf16_f32(g3, z3a, z3b, dot_g);
        dot_u = dot8_bf16_f32(u3, z3a, z3b, dot_u);

        dot_g = half_warp_reduce_sum(dot_g);
        dot_u = half_warp_reduce_sum(dot_u);

        if (hlane == 0) {
            const float sig = 1.0f / (1.0f + __expf(-dot_g));
            g_t24_act_workspace[global_row] = (dot_g * sig) * dot_u * w_scale;
        }
    }

    barrier_64(tid, expected_sense);

    // Stage 2: all 64 CTAs x 8 warps = 512 output cols EXACTLY (0 idle threads!)
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int col = (bid << 3) + warp_id;  // 0..511

    // 256 BF16 = 32 uint4 -> 32 lanes x 1 uint4 EXACTLY per expert!
    const uint4* wd0 = reinterpret_cast<const uint4*>(sh_down + (size_t)col * 256);
    const uint4* wd1 = reinterpret_cast<const uint4*>(r_down + ((size_t)e0 * 512 + col) * 256);
    const uint4* wd2 = reinterpret_cast<const uint4*>(r_down + ((size_t)e1 * 512 + col) * 256);

    const float4* a0 = reinterpret_cast<const float4*>(g_t24_act_workspace);
    const float4* a1 = reinterpret_cast<const float4*>(g_t24_act_workspace + 256);
    const float4* a2 = reinterpret_cast<const float4*>(g_t24_act_workspace + 512);

    const uint4 d0 = wd0[lane];
    const uint4 d1 = wd1[lane];
    const uint4 d2 = wd2[lane];

    const float4 x0a = a0[2 * lane];
    const float4 x0b = a0[2 * lane + 1];
    const float4 x1a = a1[2 * lane];
    const float4 x1b = a1[2 * lane + 1];
    const float4 x2a = a2[2 * lane];
    const float4 x2b = a2[2 * lane + 1];

    float acc = 0.0f;
    acc = dot8_bf16_f32(d0, x0a, x0b, acc);
    acc = dot8_bf16_f32(d1, x1a, x1b, acc);
    acc = dot8_bf16_f32(d2, x2a, x2b, acc);

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        y_out[col] = __float2bfloat16(acc);
    }
}

// ============================================================================
// Fast Path 2: Trapdoor24 Mixed BF16 z x FP32 Weights (N=1, D=512, F_e=256, K=2)
// Reads ONLY 3 active experts directly via float4 under autocast(bf16)!
// ============================================================================

__global__ __launch_bounds__(T24_THREADS_256, 1)
void trapdoor24_moe_bf16_w32_d512_f256_k2_kernel(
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
        auto sens0 = cuda::atomic_ref<unsigned int, cuda::thread_scope_device>(g_t24_barrier_sense);
        expected_sense = sens0.load(cuda::memory_order_relaxed) + 1u;
    }

    const int64_t e0 = idx[0];
    const int64_t e1 = idx[1];

    if (bid < 48) {
        const int half_id = tid >> 4;
        const int hlane = tid & 15;
        const int global_row = (bid << 4) + half_id;
        const int m = global_row >> 8;
        const int row = global_row & 255;

        const float* wg_row;
        const float* wu_row;
        float w_scale;
        if (m == 0) {
            wg_row = sh_gate + (size_t)row * 512;
            wu_row = sh_up + (size_t)row * 512;
            w_scale = 1.0f;
        } else if (m == 1) {
            const size_t off = ((size_t)e0 * 256 + row) * 512;
            wg_row = r_gate + off;
            wu_row = r_up + off;
            w_scale = weights[0];
        } else {
            const size_t off = ((size_t)e1 * 256 + row) * 512;
            wg_row = r_gate + off;
            wu_row = r_up + off;
            w_scale = weights[1];
        }

        const uint4* z_v = reinterpret_cast<const uint4*>(z);
        const float4* wg_f4 = reinterpret_cast<const float4*>(wg_row);
        const float4* wu_f4 = reinterpret_cast<const float4*>(wu_row);

        float dot_g = 0.0f;
        float dot_u = 0.0f;
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int v_idx = hlane + step * 16;  // 0..63
            float4 za, zb;
            unpack8_bf16(__ldg(z_v + v_idx), za, zb);
            dot_g = dot4_f32(wg_f4[2 * v_idx], za, dot_g);
            dot_g = dot4_f32(wg_f4[2 * v_idx + 1], zb, dot_g);
            dot_u = dot4_f32(wu_f4[2 * v_idx], za, dot_u);
            dot_u = dot4_f32(wu_f4[2 * v_idx + 1], zb, dot_u);
        }

        dot_g = half_warp_reduce_sum(dot_g);
        dot_u = half_warp_reduce_sum(dot_u);

        if (hlane == 0) {
            const float sig = 1.0f / (1.0f + __expf(-dot_g));
            g_t24_act_workspace[global_row] = (dot_g * sig) * dot_u * w_scale;
        }
    }

    barrier_64(tid, expected_sense);

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int col = (bid << 3) + warp_id;

    const float4* wd0 = reinterpret_cast<const float4*>(sh_down + (size_t)col * 256);
    const float4* wd1 = reinterpret_cast<const float4*>(r_down + ((size_t)e0 * 512 + col) * 256);
    const float4* wd2 = reinterpret_cast<const float4*>(r_down + ((size_t)e1 * 512 + col) * 256);

    const float4* a0 = reinterpret_cast<const float4*>(g_t24_act_workspace);
    const float4* a1 = reinterpret_cast<const float4*>(g_t24_act_workspace + 256);
    const float4* a2 = reinterpret_cast<const float4*>(g_t24_act_workspace + 512);

    float acc = 0.0f;
    acc = dot4_f32(wd0[2 * lane], a0[2 * lane], acc);
    acc = dot4_f32(wd0[2 * lane + 1], a0[2 * lane + 1], acc);
    acc = dot4_f32(wd1[2 * lane], a1[2 * lane], acc);
    acc = dot4_f32(wd1[2 * lane + 1], a1[2 * lane + 1], acc);
    acc = dot4_f32(wd2[2 * lane], a2[2 * lane], acc);
    acc = dot4_f32(wd2[2 * lane + 1], a2[2 * lane + 1], acc);

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        y_out[col] = __float2bfloat16(acc);
    }
}

// ============================================================================
// Generic Two-Kernel Fallback (any N, D, F_e, K; FP32 or BF16)
// ============================================================================

template <typename T>
__device__ __forceinline__ float read_elem(const T* p, size_t i);
template <>
__device__ __forceinline__ float read_elem<float>(const float* p, size_t i) { return p[i]; }
template <>
__device__ __forceinline__ float read_elem<__nv_bfloat16>(const __nv_bfloat16* p, size_t i) { return __bfloat162float(p[i]); }

template <typename T>
__device__ __forceinline__ void write_elem(T* p, size_t i, float v);
template <>
__device__ __forceinline__ void write_elem<float>(float* p, size_t i, float v) { p[i] = v; }
template <>
__device__ __forceinline__ void write_elem<__nv_bfloat16>(__nv_bfloat16* p, size_t i, float v) { p[i] = __float2bfloat16(v); }

template <typename TZ, typename TW>
__global__ void generic_stage1_kernel(
    const TZ* __restrict__ z,
    const int64_t* __restrict__ idx,
    const float* __restrict__ weights,
    const TW* __restrict__ sh_gate,
    const TW* __restrict__ sh_up,
    const TW* __restrict__ r_gate,
    const TW* __restrict__ r_up,
    float* __restrict__ act_out,
    int N, int D, int F_e, int K
) {
    const int M = 1 + K;
    const int global_row = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int total_rows = N * M * F_e;
    if (global_row >= total_rows) return;

    const int row = global_row % F_e;
    const int tmp = global_row / F_e;
    const int m = tmp % M;
    const int n = tmp / M;

    const TW* wg_row;
    const TW* wu_row;
    float w_scale;
    if (m == 0) {
        wg_row = sh_gate + (size_t)row * D;
        wu_row = sh_up + (size_t)row * D;
        w_scale = 1.0f;
    } else {
        const int64_t e = idx[(size_t)n * K + (m - 1)];
        const size_t off = ((size_t)e * F_e + row) * D;
        wg_row = r_gate + off;
        wu_row = r_up + off;
        w_scale = weights[(size_t)n * K + (m - 1)];
    }

    const TZ* z_row = z + (size_t)n * D;
    float dg = 0.0f, du = 0.0f;
    for (int d = lane; d < D; d += 32) {
        const float zv = read_elem(z_row, d);
        dg = fmaf(read_elem(wg_row, d), zv, dg);
        du = fmaf(read_elem(wu_row, d), zv, du);
    }
    dg = warp_reduce_sum(dg);
    du = warp_reduce_sum(du);
    if (lane == 0) {
        const float sig = 1.0f / (1.0f + expf(-dg));
        act_out[global_row] = (dg * sig) * du * w_scale;
    }
}

template <typename TZ, typename TW>
__global__ void generic_stage2_kernel(
    const float* __restrict__ act_in,
    const int64_t* __restrict__ idx,
    const TW* __restrict__ sh_down,
    const TW* __restrict__ r_down,
    TZ* __restrict__ y_out,
    int N, int D, int F_e, int K
) {
    const int M = 1 + K;
    const int global_col = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (global_col >= N * D) return;

    const int col = global_col % D;
    const int n = global_col / D;

    float acc = 0.0f;
    for (int m = 0; m < M; ++m) {
        const TW* wd_row;
        if (m == 0) {
            wd_row = sh_down + (size_t)col * F_e;
        } else {
            const int64_t e = idx[(size_t)n * K + (m - 1)];
            wd_row = r_down + ((size_t)e * D + col) * F_e;
        }
        const float* a_row = act_in + ((size_t)n * M + m) * F_e;
        for (int f = lane; f < F_e; f += 32) {
            acc = fmaf(read_elem(wd_row, f), a_row[f], acc);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        write_elem(y_out, global_col, acc);
    }
}

torch::Tensor moe_decode_fwd(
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
    const int64_t N = z.size(0);
    const int64_t D = z.size(1);
    const int64_t K = idx.size(1);
    const int64_t F_e = r_gate.size(1);

    auto zc = z.contiguous();
    auto idxc = idx.contiguous();
    auto wc = weights.contiguous();
    auto shg = sh_gate.contiguous();
    auto shu = sh_up.contiguous();
    auto shd = sh_down.contiguous();
    auto rg = r_gate.contiguous();
    auto ru = r_up.contiguous();
    auto rd = r_down.contiguous();
    auto y_out = torch::empty_like(zc);
    if (N == 0) return y_out;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    // Champion 1-wave 64x256 ZERO-SMEM path for Trapdoor24 (N=1, D=512, F_e=256, K=2)
    if (N == 1 && D == 512 && F_e == 256 && K == 2 && zc.scalar_type() == torch::kBFloat16) {
        if (shg.scalar_type() == torch::kBFloat16 && rg.scalar_type() == torch::kBFloat16) {
            trapdoor24_moe_bf16_d512_f256_k2_kernel<<<T24_GRID_64, T24_THREADS_256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(zc.data_ptr<at::BFloat16>()),
                idxc.data_ptr<int64_t>(),
                wc.data_ptr<float>(),
                reinterpret_cast<const __nv_bfloat16*>(shg.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(shu.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(shd.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(rg.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(ru.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(rd.data_ptr<at::BFloat16>()),
                reinterpret_cast<__nv_bfloat16*>(y_out.data_ptr<at::BFloat16>())
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return y_out;
        }
        if (shg.scalar_type() == torch::kFloat32 && rg.scalar_type() == torch::kFloat32) {
            trapdoor24_moe_bf16_w32_d512_f256_k2_kernel<<<T24_GRID_64, T24_THREADS_256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(zc.data_ptr<at::BFloat16>()),
                idxc.data_ptr<int64_t>(),
                wc.data_ptr<float>(),
                shg.data_ptr<float>(), shu.data_ptr<float>(), shd.data_ptr<float>(),
                rg.data_ptr<float>(), ru.data_ptr<float>(), rd.data_ptr<float>(),
                reinterpret_cast<__nv_bfloat16*>(y_out.data_ptr<at::BFloat16>())
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return y_out;
        }
    }

    // Generic fallback for N > 1 or arbitrary shapes/dtypes
    const int64_t M = 1 + K;
    auto act = torch::empty({N * M * F_e}, zc.options().dtype(torch::kFloat32));
    const int b1 = (int)((N * M * F_e + 3) / 4);
    const int b2 = (int)((N * D + 3) / 4);

    if (zc.scalar_type() == torch::kBFloat16 && shg.scalar_type() == torch::kBFloat16) {
        generic_stage1_kernel<__nv_bfloat16, __nv_bfloat16><<<b1, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(zc.data_ptr<at::BFloat16>()),
            idxc.data_ptr<int64_t>(), wc.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(shg.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(shu.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(rg.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(ru.data_ptr<at::BFloat16>()),
            act.data_ptr<float>(), (int)N, (int)D, (int)F_e, (int)K
        );
        generic_stage2_kernel<__nv_bfloat16, __nv_bfloat16><<<b2, 128, 0, stream>>>(
            act.data_ptr<float>(), idxc.data_ptr<int64_t>(),
            reinterpret_cast<const __nv_bfloat16*>(shd.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(rd.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(y_out.data_ptr<at::BFloat16>()),
            (int)N, (int)D, (int)F_e, (int)K
        );
    } else if (zc.scalar_type() == torch::kBFloat16 && shg.scalar_type() == torch::kFloat32) {
        generic_stage1_kernel<__nv_bfloat16, float><<<b1, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(zc.data_ptr<at::BFloat16>()),
            idxc.data_ptr<int64_t>(), wc.data_ptr<float>(),
            shg.data_ptr<float>(), shu.data_ptr<float>(),
            rg.data_ptr<float>(), ru.data_ptr<float>(),
            act.data_ptr<float>(), (int)N, (int)D, (int)F_e, (int)K
        );
        generic_stage2_kernel<__nv_bfloat16, float><<<b2, 128, 0, stream>>>(
            act.data_ptr<float>(), idxc.data_ptr<int64_t>(),
            shd.data_ptr<float>(), rd.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(y_out.data_ptr<at::BFloat16>()),
            (int)N, (int)D, (int)F_e, (int)K
        );
    } else {
        auto zf = zc.to(torch::kFloat32);
        auto shgf = shg.to(torch::kFloat32);
        auto shuf = shu.to(torch::kFloat32);
        auto shdf = shd.to(torch::kFloat32);
        auto rgf = rg.to(torch::kFloat32);
        auto ruf = ru.to(torch::kFloat32);
        auto rdf = rd.to(torch::kFloat32);
        auto yf = torch::empty_like(zf);
        generic_stage1_kernel<float, float><<<b1, 128, 0, stream>>>(
            zf.data_ptr<float>(), idxc.data_ptr<int64_t>(), wc.data_ptr<float>(),
            shgf.data_ptr<float>(), shuf.data_ptr<float>(),
            rgf.data_ptr<float>(), ruf.data_ptr<float>(),
            act.data_ptr<float>(), (int)N, (int)D, (int)F_e, (int)K
        );
        generic_stage2_kernel<float, float><<<b2, 128, 0, stream>>>(
            act.data_ptr<float>(), idxc.data_ptr<int64_t>(),
            shdf.data_ptr<float>(), rdf.data_ptr<float>(),
            yf.data_ptr<float>(), (int)N, (int)D, (int)F_e, (int)K
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return yf.to(zc.scalar_type());
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y_out;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fwd", &moe_decode_fwd, "Trapdoor24 1-wave 64x256 zero-SMEM Blackwell Micro-MoE decode");
}
