// Register-Only 4x4 Sinkhorn-Knopp Forward + Exact Analytical Backward CUDA Kernel (Blackwell sm_120).
//
// Replaces 12 x (2 sum + 2 add + 2 div) + 4 = 76 separate CUDA kernel launches per Burrow step
// (912 launches/token at R_burrow=12!) with ONE single register-only kernel launch!
//
// Each CUDA thread holds one complete 4x4 matrix (16 FP32 registers) and runs all `iters`
// row/col normalizations with ZERO shared memory, ZERO warp shuffles, and ZERO global atomics.
// Backward reconstructs probabilities from the saved denominators and propagates
// p*dL/dp, so it never divides a gradient by a near-empty row or column sum.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <math.h>

namespace {

constexpr float SINKHORN_EPS = 1e-8f;
constexpr int MAX_STACK_ITERS = 32;

__global__ void sinkhorn_4x4_fwd_kernel(
    const float* __restrict__ logits,
    float* __restrict__ out,
    int N,
    int iters
) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;

    const float4* src4 = reinterpret_cast<const float4*>(logits + (size_t)n * 16);
    float p[4][4];
    float m = -INFINITY;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float4 v = src4[r];
        p[r][0] = v.x; p[r][1] = v.y; p[r][2] = v.z; p[r][3] = v.w;
        m = fmaxf(m, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            p[r][c] = expf(p[r][c] - m);
        }
    }

    for (int it = 0; it < iters; ++it) {
        // Row normalization
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float inv = 1.0f / (p[r][0] + p[r][1] + p[r][2] + p[r][3] + SINKHORN_EPS);
            p[r][0] *= inv; p[r][1] *= inv; p[r][2] *= inv; p[r][3] *= inv;
        }
        // Column normalization
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float inv = 1.0f / (p[0][c] + p[1][c] + p[2][c] + p[3][c] + SINKHORN_EPS);
            p[0][c] *= inv; p[1][c] *= inv; p[2][c] *= inv; p[3][c] *= inv;
        }
    }

    float4* dst4 = reinterpret_cast<float4*>(out + (size_t)n * 16);
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        dst4[r] = make_float4(p[r][0], p[r][1], p[r][2], p[r][3]);
    }
}

__global__ void sinkhorn_4x4_bwd_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ dp_in,
    float* __restrict__ dlogits_out,
    int N,
    int iters
) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;

    const float4* src4 = reinterpret_cast<const float4*>(logits + (size_t)n * 16);
    float p[4][4];
    float m = -INFINITY;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float4 v = src4[r];
        p[r][0] = v.x; p[r][1] = v.y; p[r][2] = v.z; p[r][3] = v.w;
        m = fmaxf(m, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
    }

    // Track tie count for exact PyTorch amax backward semantics
    int max_count = 0;
    bool is_max[4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const bool eq = (p[r][c] == m);
            is_max[r][c] = eq;
            max_count += eq ? 1 : 0;
            p[r][c] = expf(p[r][c] - m);
        }
    }

    // Replay forward saving only row/col denominators (4 floats per half-step)
    float s_row[MAX_STACK_ITERS][4];
    float s_col[MAX_STACK_ITERS][4];
    for (int it = 0; it < iters; ++it) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float sr = p[r][0] + p[r][1] + p[r][2] + p[r][3] + SINKHORN_EPS;
            s_row[it][r] = sr;
            const float inv = 1.0f / sr;
            p[r][0] *= inv; p[r][1] *= inv; p[r][2] *= inv; p[r][3] *= inv;
        }
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float sc = p[0][c] + p[1][c] + p[2][c] + p[3][c] + SINKHORN_EPS;
            s_col[it][c] = sc;
            const float inv = 1.0f / sc;
            p[0][c] *= inv; p[1][c] *= inv; p[2][c] *= inv; p[3][c] *= inv;
        }
    }

    const float4* dsrc4 = reinterpret_cast<const float4*>(dp_in + (size_t)n * 16);
    float g[4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float4 v = dsrc4[r];
        g[r][0] = v.x * p[r][0]; g[r][1] = v.y * p[r][1];
        g[r][2] = v.z * p[r][2]; g[r][3] = v.w * p[r][3];
    }

    // For y = x / S, S = sum(x) + eps, the scaled adjoint obeys
    // x_i*dL/dx_i = g_i - y_i*sum(g), where g_i = y_i*dL/dy_i.
    // This identity also holds for x_i == 0. In particular, repeated 1/eps
    // factors cannot overflow before the chain rule reaches exp().
    for (int it = iters - 1; it >= 0; --it) {
        // Reverse column normalization
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float sc = s_col[it][c];
            const float sum = g[0][c] + g[1][c] + g[2][c] + g[3][c];
            #pragma unroll
            for (int r = 0; r < 4; ++r) g[r][c] -= p[r][c] * sum;
            p[0][c] *= sc; p[1][c] *= sc; p[2][c] *= sc; p[3][c] *= sc;
        }
        // Reverse row normalization
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float sr = s_row[it][r];
            const float sum = g[r][0] + g[r][1] + g[r][2] + g[r][3];
            #pragma unroll
            for (int c = 0; c < 4; ++c) g[r][c] -= p[r][c] * sum;
            p[r][0] *= sr; p[r][1] *= sr; p[r][2] *= sr; p[r][3] *= sr;
        }
    }

    // The scaled adjoint already includes the derivative of exp(x - m).
    // Subtract the amax contribution, dividing it equally across ties.
    float sum_gx = 0.0f;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            sum_gx += g[r][c];
        }
    }
    const float max_adj = sum_gx / (float)max(1, max_count);
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (is_max[r][c]) {
                g[r][c] -= max_adj;
            }
        }
    }

    float4* ddst4 = reinterpret_cast<float4*>(dlogits_out + (size_t)n * 16);
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        ddst4[r] = make_float4(g[r][0], g[r][1], g[r][2], g[r][3]);
    }
}

torch::Tensor sinkhorn_4x4_fwd(torch::Tensor logits, int64_t iters) {
    TORCH_CHECK(logits.is_cuda(), "logits must be CUDA");
    TORCH_CHECK(logits.scalar_type() == torch::kFloat32, "logits must be float32");
    TORCH_CHECK(logits.dim() >= 2 && logits.size(-1) == 4 && logits.size(-2) == 4, "expected [..., 4, 4]");
    TORCH_CHECK(iters >= 1 && iters <= MAX_STACK_ITERS, "iters must be in [1, 32]");

    auto x = logits.contiguous();
    auto out = torch::empty_like(x);
    const int64_t N = x.numel() / 16;
    if (N == 0) return out;

    const int threads = (N < 128) ? 32 : 128;
    const int blocks = (int)((N + threads - 1) / threads);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    sinkhorn_4x4_fwd_kernel<<<blocks, threads, 0, stream>>>(
        x.data_ptr<float>(), out.data_ptr<float>(), (int)N, (int)iters
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor sinkhorn_4x4_bwd(torch::Tensor logits, torch::Tensor dp, int64_t iters) {
    TORCH_CHECK(logits.is_cuda() && dp.is_cuda(), "inputs must be CUDA");
    TORCH_CHECK(logits.scalar_type() == torch::kFloat32 && dp.scalar_type() == torch::kFloat32, "expected float32");
    TORCH_CHECK(logits.sizes() == dp.sizes(), "shape mismatch");
    TORCH_CHECK(iters >= 1 && iters <= MAX_STACK_ITERS, "iters must be in [1, 32]");

    auto x = logits.contiguous();
    auto g = dp.contiguous();
    auto out = torch::empty_like(x);
    const int64_t N = x.numel() / 16;
    if (N == 0) return out;

    const int threads = (N < 128) ? 32 : 128;
    const int blocks = (int)((N + threads - 1) / threads);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    sinkhorn_4x4_bwd_kernel<<<blocks, threads, 0, stream>>>(
        x.data_ptr<float>(), g.data_ptr<float>(), out.data_ptr<float>(), (int)N, (int)iters
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fwd", &sinkhorn_4x4_fwd, "4x4 Sinkhorn-Knopp forward (FP32 register-only)");
    m.def("bwd", &sinkhorn_4x4_bwd, "4x4 Sinkhorn-Knopp exact analytical backward (FP32 register-only)");
}
