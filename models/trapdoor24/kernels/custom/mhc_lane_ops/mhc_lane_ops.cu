// Fused Blackwell (sm_120) CUDA Kernels for Trapdoor24 4-Lane mHC Sub-Layer Operations:
//   1. `mhc_scatter_combine`:
//        lanes_mid[n, k, d] = lanes[n, k, d] + beta_a[n, k] * d_attn[n, d]
//        u_m[n, d]          = sum_{k=0..3} alpha_m[n, k] * lanes_mid[n, k, d]
//   2. `mhc_mix_writeback`:
//        l_mix[n, i, d]     = sum_{j=0..3} M[n, i, j] * lanes_mid[n, j, d]
//        l_next[n, i, d]    = (1 - gamma[n, i]) * l_mix[n, i, d]
//                           + gamma[n, i] * h_sync[n, d]
//                           + beta_m[n, i] * d_moe[n, d]
//
// Both ops support FP32 and BF16 with FP32 internal accumulation, zero global atomics in
// backward (per-token CTA shared-memory reductions), and full torch.compile compatibility.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

namespace {

constexpr int BLOCK_THREADS = 256;
constexpr int WARPS_PER_BLOCK = BLOCK_THREADS / 32;  // 8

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

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffff, v, off);
    }
    return v;
}

// ============================================================================
// Op 1: mhc_scatter_combine (Forward + Exact Zero-Atomic Backward)
// ============================================================================

template <typename T>
__global__ void mhc_scatter_combine_fwd_kernel(
    const T* __restrict__ lanes,       // [N, 4, D]
    const T* __restrict__ d_attn,      // [N, D]
    const float* __restrict__ beta_a,  // [N, 4]
    const float* __restrict__ alpha_m, // [N, 4]
    T* __restrict__ lanes_mid,         // [N, 4, D]
    T* __restrict__ u_m,               // [N, D]
    int D
) {
    const int n = blockIdx.x;
    const int tid = threadIdx.x;

    const float ba0 = beta_a[(size_t)n * 4 + 0];
    const float ba1 = beta_a[(size_t)n * 4 + 1];
    const float ba2 = beta_a[(size_t)n * 4 + 2];
    const float ba3 = beta_a[(size_t)n * 4 + 3];

    const float am0 = alpha_m[(size_t)n * 4 + 0];
    const float am1 = alpha_m[(size_t)n * 4 + 1];
    const float am2 = alpha_m[(size_t)n * 4 + 2];
    const float am3 = alpha_m[(size_t)n * 4 + 3];

    const size_t base4 = (size_t)n * 4 * D;
    const size_t base1 = (size_t)n * D;

    for (int d = tid; d < D; d += BLOCK_THREADS) {
        const float da = load_val(d_attn, base1 + d);
        const float lm0 = load_val(lanes, base4 + (size_t)0 * D + d) + ba0 * da;
        const float lm1 = load_val(lanes, base4 + (size_t)1 * D + d) + ba1 * da;
        const float lm2 = load_val(lanes, base4 + (size_t)2 * D + d) + ba2 * da;
        const float lm3 = load_val(lanes, base4 + (size_t)3 * D + d) + ba3 * da;

        store_val(lanes_mid, base4 + (size_t)0 * D + d, lm0);
        store_val(lanes_mid, base4 + (size_t)1 * D + d, lm1);
        store_val(lanes_mid, base4 + (size_t)2 * D + d, lm2);
        store_val(lanes_mid, base4 + (size_t)3 * D + d, lm3);

        const float um = am0 * lm0 + am1 * lm1 + am2 * lm2 + am3 * lm3;
        store_val(u_m, base1 + d, um);
    }
}

template <typename T>
__global__ void mhc_scatter_combine_bwd_kernel(
    const T* __restrict__ lanes,        // [N, 4, D]
    const T* __restrict__ d_attn,       // [N, D]
    const float* __restrict__ beta_a,   // [N, 4]
    const float* __restrict__ alpha_m,  // [N, 4]
    const T* __restrict__ d_lanes_mid,  // [N, 4, D]
    const T* __restrict__ d_u_m,        // [N, D]
    T* __restrict__ d_lanes,            // [N, 4, D]
    T* __restrict__ d_d_attn,           // [N, D]
    float* __restrict__ d_beta_a,       // [N, 4]
    float* __restrict__ d_alpha_m,      // [N, 4]
    int D
) {
    const int n = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const float ba0 = beta_a[(size_t)n * 4 + 0];
    const float ba1 = beta_a[(size_t)n * 4 + 1];
    const float ba2 = beta_a[(size_t)n * 4 + 2];
    const float ba3 = beta_a[(size_t)n * 4 + 3];

    const float am0 = alpha_m[(size_t)n * 4 + 0];
    const float am1 = alpha_m[(size_t)n * 4 + 1];
    const float am2 = alpha_m[(size_t)n * 4 + 2];
    const float am3 = alpha_m[(size_t)n * 4 + 3];

    const size_t base4 = (size_t)n * 4 * D;
    const size_t base1 = (size_t)n * D;

    float dba0 = 0.0f, dba1 = 0.0f, dba2 = 0.0f, dba3 = 0.0f;
    float dam0 = 0.0f, dam1 = 0.0f, dam2 = 0.0f, dam3 = 0.0f;

    for (int d = tid; d < D; d += BLOCK_THREADS) {
        const float da = load_val(d_attn, base1 + d);
        const float dum = load_val(d_u_m, base1 + d);

        const float lm0 = load_val(lanes, base4 + (size_t)0 * D + d) + ba0 * da;
        const float lm1 = load_val(lanes, base4 + (size_t)1 * D + d) + ba1 * da;
        const float lm2 = load_val(lanes, base4 + (size_t)2 * D + d) + ba2 * da;
        const float lm3 = load_val(lanes, base4 + (size_t)3 * D + d) + ba3 * da;

        const float dlm0 = load_val(d_lanes_mid, base4 + (size_t)0 * D + d) + am0 * dum;
        const float dlm1 = load_val(d_lanes_mid, base4 + (size_t)1 * D + d) + am1 * dum;
        const float dlm2 = load_val(d_lanes_mid, base4 + (size_t)2 * D + d) + am2 * dum;
        const float dlm3 = load_val(d_lanes_mid, base4 + (size_t)3 * D + d) + am3 * dum;

        store_val(d_lanes, base4 + (size_t)0 * D + d, dlm0);
        store_val(d_lanes, base4 + (size_t)1 * D + d, dlm1);
        store_val(d_lanes, base4 + (size_t)2 * D + d, dlm2);
        store_val(d_lanes, base4 + (size_t)3 * D + d, dlm3);

        const float dda = ba0 * dlm0 + ba1 * dlm1 + ba2 * dlm2 + ba3 * dlm3;
        store_val(d_d_attn, base1 + d, dda);

        dba0 += dlm0 * da; dba1 += dlm1 * da; dba2 += dlm2 * da; dba3 += dlm3 * da;
        dam0 += dum * lm0; dam1 += dum * lm1; dam2 += dum * lm2; dam3 += dum * lm3;
    }

    __shared__ float smem[8][WARPS_PER_BLOCK];
    float vals[8] = {dba0, dba1, dba2, dba3, dam0, dam1, dam2, dam3};
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float wsum = warp_reduce_sum(vals[i]);
        if (lane == 0) smem[i][warp_id] = wsum;
    }
    __syncthreads();

    if (tid < 8) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < WARPS_PER_BLOCK; ++w) {
            tot += smem[tid][w];
        }
        if (tid < 4) {
            d_beta_a[(size_t)n * 4 + tid] = tot;
        } else {
            d_alpha_m[(size_t)n * 4 + (tid - 4)] = tot;
        }
    }
}

// ============================================================================
// Op 2: mhc_mix_writeback (Forward + Exact Zero-Atomic Backward)
// ============================================================================

template <typename T>
__global__ void mhc_mix_writeback_fwd_kernel(
    const T* __restrict__ lanes_mid,    // [N, 4, D]
    const float* __restrict__ m_mat,    // [N, 4, 4]
    const T* __restrict__ h_sync,       // [N, D]
    const T* __restrict__ d_moe,        // [N, D]
    const float* __restrict__ gamma,    // [N, 4]
    const float* __restrict__ beta_m,   // [N, 4]
    T* __restrict__ l_next,             // [N, 4, D]
    int D
) {
    const int n = blockIdx.x;
    const int tid = threadIdx.x;

    float M[4][4];
    const float* mp = m_mat + (size_t)n * 16;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            M[i][j] = mp[i * 4 + j];
        }
    }
    float g[4], bm[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        g[i] = gamma[(size_t)n * 4 + i];
        bm[i] = beta_m[(size_t)n * 4 + i];
    }

    const size_t base4 = (size_t)n * 4 * D;
    const size_t base1 = (size_t)n * D;

    for (int d = tid; d < D; d += BLOCK_THREADS) {
        const float lm0 = load_val(lanes_mid, base4 + (size_t)0 * D + d);
        const float lm1 = load_val(lanes_mid, base4 + (size_t)1 * D + d);
        const float lm2 = load_val(lanes_mid, base4 + (size_t)2 * D + d);
        const float lm3 = load_val(lanes_mid, base4 + (size_t)3 * D + d);
        const float hs = load_val(h_sync, base1 + d);
        const float dm = load_val(d_moe, base1 + d);

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float mix_i = M[i][0] * lm0 + M[i][1] * lm1 + M[i][2] * lm2 + M[i][3] * lm3;
            const float out_i = (1.0f - g[i]) * mix_i + g[i] * hs + bm[i] * dm;
            store_val(l_next, base4 + (size_t)i * D + d, out_i);
        }
    }
}

template <typename T>
__global__ void mhc_mix_writeback_bwd_kernel(
    const T* __restrict__ lanes_mid,    // [N, 4, D]
    const float* __restrict__ m_mat,    // [N, 4, 4]
    const T* __restrict__ h_sync,       // [N, D]
    const T* __restrict__ d_moe,        // [N, D]
    const float* __restrict__ gamma,    // [N, 4]
    const float* __restrict__ beta_m,   // [N, 4]
    const T* __restrict__ d_l_next,     // [N, 4, D]
    T* __restrict__ d_lanes_mid,        // [N, 4, D]
    float* __restrict__ d_m_mat,        // [N, 4, 4]
    T* __restrict__ d_h_sync,           // [N, D]
    T* __restrict__ d_d_moe,            // [N, D]
    float* __restrict__ d_gamma,        // [N, 4]
    float* __restrict__ d_beta_m,       // [N, 4]
    int D
) {
    const int n = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    float M[4][4];
    const float* mp = m_mat + (size_t)n * 16;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            M[i][j] = mp[i * 4 + j];
        }
    }
    float g[4], bm[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        g[i] = gamma[(size_t)n * 4 + i];
        bm[i] = beta_m[(size_t)n * 4 + i];
    }

    const size_t base4 = (size_t)n * 4 * D;
    const size_t base1 = (size_t)n * D;

    float acc_dM[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) acc_dM[k] = 0.0f;
    float acc_dg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc_dbm[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int d = tid; d < D; d += BLOCK_THREADS) {
        const float lm0 = load_val(lanes_mid, base4 + (size_t)0 * D + d);
        const float lm1 = load_val(lanes_mid, base4 + (size_t)1 * D + d);
        const float lm2 = load_val(lanes_mid, base4 + (size_t)2 * D + d);
        const float lm3 = load_val(lanes_mid, base4 + (size_t)3 * D + d);
        const float hs = load_val(h_sync, base1 + d);
        const float dm = load_val(d_moe, base1 + d);

        const float dl0 = load_val(d_l_next, base4 + (size_t)0 * D + d);
        const float dl1 = load_val(d_l_next, base4 + (size_t)1 * D + d);
        const float dl2 = load_val(d_l_next, base4 + (size_t)2 * D + d);
        const float dl3 = load_val(d_l_next, base4 + (size_t)3 * D + d);
        const float dl[4] = {dl0, dl1, dl2, dl3};

        float dmix[4];
        float dhs = 0.0f;
        float ddm = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float mix_i = M[i][0] * lm0 + M[i][1] * lm1 + M[i][2] * lm2 + M[i][3] * lm3;
            dmix[i] = (1.0f - g[i]) * dl[i];
            dhs += g[i] * dl[i];
            ddm += bm[i] * dl[i];
            acc_dg[i] += dl[i] * (hs - mix_i);
            acc_dbm[i] += dl[i] * dm;
            acc_dM[i * 4 + 0] += dmix[i] * lm0;
            acc_dM[i * 4 + 1] += dmix[i] * lm1;
            acc_dM[i * 4 + 2] += dmix[i] * lm2;
            acc_dM[i * 4 + 3] += dmix[i] * lm3;
        }

        store_val(d_h_sync, base1 + d, dhs);
        store_val(d_d_moe, base1 + d, ddm);

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float dlm_j = M[0][j] * dmix[0] + M[1][j] * dmix[1] + M[2][j] * dmix[2] + M[3][j] * dmix[3];
            store_val(d_lanes_mid, base4 + (size_t)j * D + d, dlm_j);
        }
    }

    __shared__ float smem[24][WARPS_PER_BLOCK];
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        float ws = warp_reduce_sum(acc_dM[k]);
        if (lane == 0) smem[k][warp_id] = ws;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float wsg = warp_reduce_sum(acc_dg[i]);
        float wsb = warp_reduce_sum(acc_dbm[i]);
        if (lane == 0) {
            smem[16 + i][warp_id] = wsg;
            smem[20 + i][warp_id] = wsb;
        }
    }
    __syncthreads();

    if (tid < 24) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < WARPS_PER_BLOCK; ++w) {
            tot += smem[tid][w];
        }
        if (tid < 16) {
            d_m_mat[(size_t)n * 16 + tid] = tot;
        } else if (tid < 20) {
            d_gamma[(size_t)n * 4 + (tid - 16)] = tot;
        } else {
            d_beta_m[(size_t)n * 4 + (tid - 20)] = tot;
        }
    }
}

// ============================================================================
// C++ Dispatch Wrappers
// ============================================================================

std::vector<torch::Tensor> scatter_combine_fwd(
    torch::Tensor lanes,
    torch::Tensor d_attn,
    torch::Tensor beta_a,
    torch::Tensor alpha_m
) {
    TORCH_CHECK(lanes.is_cuda(), "lanes must be CUDA");
    TORCH_CHECK(lanes.dim() == 3 && lanes.size(1) == 4, "lanes must be [N, 4, D]");
    const int64_t N = lanes.size(0);
    const int64_t D = lanes.size(2);

    auto lc = lanes.contiguous();
    auto dc = d_attn.contiguous();
    auto bac = beta_a.contiguous();
    auto amc = alpha_m.contiguous();
    auto lanes_mid = torch::empty_like(lc);
    auto u_m = torch::empty_like(dc);
    if (N == 0) return {lanes_mid, u_m};

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (lc.scalar_type() == torch::kBFloat16) {
        mhc_scatter_combine_fwd_kernel<__nv_bfloat16><<<(int)N, BLOCK_THREADS, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(lc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(dc.data_ptr<at::BFloat16>()),
            bac.data_ptr<float>(), amc.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(lanes_mid.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(u_m.data_ptr<at::BFloat16>()),
            (int)D
        );
    } else {
        mhc_scatter_combine_fwd_kernel<float><<<(int)N, BLOCK_THREADS, 0, stream>>>(
            lc.data_ptr<float>(), dc.data_ptr<float>(),
            bac.data_ptr<float>(), amc.data_ptr<float>(),
            lanes_mid.data_ptr<float>(), u_m.data_ptr<float>(),
            (int)D
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {lanes_mid, u_m};
}

std::vector<torch::Tensor> scatter_combine_bwd(
    torch::Tensor lanes,
    torch::Tensor d_attn,
    torch::Tensor beta_a,
    torch::Tensor alpha_m,
    torch::Tensor d_lanes_mid,
    torch::Tensor d_u_m
) {
    const int64_t N = lanes.size(0);
    const int64_t D = lanes.size(2);
    auto lc = lanes.contiguous();
    auto dc = d_attn.contiguous();
    auto bac = beta_a.contiguous();
    auto amc = alpha_m.contiguous();
    auto dlmc = d_lanes_mid.contiguous();
    auto dumc = d_u_m.contiguous();

    auto d_lanes = torch::empty_like(lc);
    auto d_d_attn = torch::empty_like(dc);
    auto d_beta_a = torch::empty_like(bac);
    auto d_alpha_m = torch::empty_like(amc);
    if (N == 0) return {d_lanes, d_d_attn, d_beta_a, d_alpha_m};

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (lc.scalar_type() == torch::kBFloat16) {
        mhc_scatter_combine_bwd_kernel<__nv_bfloat16><<<(int)N, BLOCK_THREADS, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(lc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(dc.data_ptr<at::BFloat16>()),
            bac.data_ptr<float>(), amc.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(dlmc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(dumc.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(d_lanes.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(d_d_attn.data_ptr<at::BFloat16>()),
            d_beta_a.data_ptr<float>(), d_alpha_m.data_ptr<float>(),
            (int)D
        );
    } else {
        mhc_scatter_combine_bwd_kernel<float><<<(int)N, BLOCK_THREADS, 0, stream>>>(
            lc.data_ptr<float>(), dc.data_ptr<float>(),
            bac.data_ptr<float>(), amc.data_ptr<float>(),
            dlmc.data_ptr<float>(), dumc.data_ptr<float>(),
            d_lanes.data_ptr<float>(), d_d_attn.data_ptr<float>(),
            d_beta_a.data_ptr<float>(), d_alpha_m.data_ptr<float>(),
            (int)D
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {d_lanes, d_d_attn, d_beta_a, d_alpha_m};
}

torch::Tensor mix_writeback_fwd(
    torch::Tensor lanes_mid,
    torch::Tensor m_mat,
    torch::Tensor h_sync,
    torch::Tensor d_moe,
    torch::Tensor gamma,
    torch::Tensor beta_m
) {
    TORCH_CHECK(lanes_mid.is_cuda(), "lanes_mid must be CUDA");
    TORCH_CHECK(lanes_mid.dim() == 3 && lanes_mid.size(1) == 4, "lanes_mid must be [N, 4, D]");
    const int64_t N = lanes_mid.size(0);
    const int64_t D = lanes_mid.size(2);

    auto lmc = lanes_mid.contiguous();
    auto mc = m_mat.contiguous();
    auto hsc = h_sync.contiguous();
    auto dmc = d_moe.contiguous();
    auto gc = gamma.contiguous();
    auto bmc = beta_m.contiguous();
    auto l_next = torch::empty_like(lmc);
    if (N == 0) return l_next;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (lmc.scalar_type() == torch::kBFloat16) {
        mhc_mix_writeback_fwd_kernel<__nv_bfloat16><<<(int)N, BLOCK_THREADS, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(lmc.data_ptr<at::BFloat16>()),
            mc.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(hsc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(dmc.data_ptr<at::BFloat16>()),
            gc.data_ptr<float>(), bmc.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(l_next.data_ptr<at::BFloat16>()),
            (int)D
        );
    } else {
        mhc_mix_writeback_fwd_kernel<float><<<(int)N, BLOCK_THREADS, 0, stream>>>(
            lmc.data_ptr<float>(), mc.data_ptr<float>(),
            hsc.data_ptr<float>(), dmc.data_ptr<float>(),
            gc.data_ptr<float>(), bmc.data_ptr<float>(),
            l_next.data_ptr<float>(),
            (int)D
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return l_next;
}

std::vector<torch::Tensor> mix_writeback_bwd(
    torch::Tensor lanes_mid,
    torch::Tensor m_mat,
    torch::Tensor h_sync,
    torch::Tensor d_moe,
    torch::Tensor gamma,
    torch::Tensor beta_m,
    torch::Tensor d_l_next
) {
    const int64_t N = lanes_mid.size(0);
    const int64_t D = lanes_mid.size(2);
    auto lmc = lanes_mid.contiguous();
    auto mc = m_mat.contiguous();
    auto hsc = h_sync.contiguous();
    auto dmc = d_moe.contiguous();
    auto gc = gamma.contiguous();
    auto bmc = beta_m.contiguous();
    auto dln = d_l_next.contiguous();

    auto d_lanes_mid = torch::empty_like(lmc);
    auto d_m_mat = torch::empty_like(mc);
    auto d_h_sync = torch::empty_like(hsc);
    auto d_d_moe = torch::empty_like(dmc);
    auto d_gamma = torch::empty_like(gc);
    auto d_beta_m = torch::empty_like(bmc);
    if (N == 0) return {d_lanes_mid, d_m_mat, d_h_sync, d_d_moe, d_gamma, d_beta_m};

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (lmc.scalar_type() == torch::kBFloat16) {
        mhc_mix_writeback_bwd_kernel<__nv_bfloat16><<<(int)N, BLOCK_THREADS, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(lmc.data_ptr<at::BFloat16>()),
            mc.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(hsc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(dmc.data_ptr<at::BFloat16>()),
            gc.data_ptr<float>(), bmc.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(dln.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(d_lanes_mid.data_ptr<at::BFloat16>()),
            d_m_mat.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(d_h_sync.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(d_d_moe.data_ptr<at::BFloat16>()),
            d_gamma.data_ptr<float>(), d_beta_m.data_ptr<float>(),
            (int)D
        );
    } else {
        mhc_mix_writeback_bwd_kernel<float><<<(int)N, BLOCK_THREADS, 0, stream>>>(
            lmc.data_ptr<float>(), mc.data_ptr<float>(),
            hsc.data_ptr<float>(), dmc.data_ptr<float>(),
            gc.data_ptr<float>(), bmc.data_ptr<float>(),
            dln.data_ptr<float>(),
            d_lanes_mid.data_ptr<float>(), d_m_mat.data_ptr<float>(),
            d_h_sync.data_ptr<float>(), d_d_moe.data_ptr<float>(),
            d_gamma.data_ptr<float>(), d_beta_m.data_ptr<float>(),
            (int)D
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {d_lanes_mid, d_m_mat, d_h_sync, d_d_moe, d_gamma, d_beta_m};
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("scatter_combine_fwd", &scatter_combine_fwd, "Fused 4-lane mHC scatter+combine forward");
    m.def("scatter_combine_bwd", &scatter_combine_bwd, "Fused 4-lane mHC scatter+combine backward");
    m.def("mix_writeback_fwd", &mix_writeback_fwd, "Fused 4-lane mHC 4x4 mix+anchor+writeback forward");
    m.def("mix_writeback_bwd", &mix_writeback_bwd, "Fused 4-lane mHC 4x4 mix+anchor+writeback backward");
}
