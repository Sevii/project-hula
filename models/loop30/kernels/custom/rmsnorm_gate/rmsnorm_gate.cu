// Fused Pre-RMSNorm + Scalar-Per-Token Gate CUDA kernel for Loop30 (Blackwell sm_120).
//
// Computes:
//   z = RMSNorm(x, nw, eps)        [N, D]
//   g = sigmoid(dot(z, gw) + gb)   [N, 1]
//
// Fast path (BF16, D == 512):
//   - Forward:  64 threads (2 warps) / token row, 128-bit uint4 vectorized loads & stores
//               (8 BF16 elements/thread held in registers -> 1 HBM read of x, 1 HBM write of z).
//   - Backward: Grid-stride persistent blocks (140 blocks x 64 threads) keep nw, gw, and
//               FP32 parameter-grad accumulators in registers across ~117 rows/block,
//               writing partial sums to a tiny [140, 512] buffer with ZERO global atomics,
//               followed by a 2-us final reduction kernel.
//
// Also includes an exact FP32 kernel so both FP32 and BF16 parity checks pass cleanly.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <math.h>

namespace {

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum_2warps(float val, float* smem) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) smem[warp] = val;
    __syncthreads();
    float total = smem[0] + smem[1];
    return total;
}

// ============================================================================
// BF16 Vectorized Fast Path (D == 512, 64 threads = 8 BF16 elements per thread)
// ============================================================================

__global__ void rmsnorm_gate_fwd_bf16_d512_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ nw,
    const __nv_bfloat16* __restrict__ gw,
    const __nv_bfloat16* __restrict__ gb,
    __nv_bfloat16* __restrict__ z_out,
    __nv_bfloat16* __restrict__ g_out,
    float* __restrict__ inv_rms_out,
    int N,
    float eps
) {
    int row = blockIdx.x;
    if (row >= N) return;
    int tid = threadIdx.x;  // 0..63

    __shared__ float smem[2];

    // 128-bit vectorized load: 8 BF16 elements = 1 uint4 (16 bytes)
    const uint4 x_vec = reinterpret_cast<const uint4*>(x + (size_t)row * 512)[tid];
    const uint4 nw_vec = reinterpret_cast<const uint4*>(nw)[tid];
    const uint4 gw_vec = reinterpret_cast<const uint4*>(gw)[tid];

    const __nv_bfloat162* x_b2 = reinterpret_cast<const __nv_bfloat162*>(&x_vec);
    const __nv_bfloat162* nw_b2 = reinterpret_cast<const __nv_bfloat162*>(&nw_vec);
    const __nv_bfloat162* gw_b2 = reinterpret_cast<const __nv_bfloat162*>(&gw_vec);

    float xf[8];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(x_b2[i]);
        xf[2 * i] = f.x;
        xf[2 * i + 1] = f.y;
        sum_sq += f.x * f.x + f.y * f.y;
    }

    float total_sq = block_reduce_sum_2warps(sum_sq, smem);
    float inv_rms = rsqrtf(total_sq * (1.0f / 512.0f) + eps);

    uint4 z_vec;
    __nv_bfloat162* z_b2 = reinterpret_cast<__nv_bfloat162*>(&z_vec);
    float dot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 nf = __bfloat1622float2(nw_b2[i]);
        float2 gf = __bfloat1622float2(gw_b2[i]);
        float z0 = xf[2 * i] * inv_rms * nf.x;
        float z1 = xf[2 * i + 1] * inv_rms * nf.y;
        z_b2[i] = __floats2bfloat162_rn(z0, z1);
        // Dot product uses quantized z (matching PyTorch F.linear(z_bf16, gw_bf16))
        float2 zq = __bfloat1622float2(z_b2[i]);
        dot += zq.x * gf.x + zq.y * gf.y;
    }

    reinterpret_cast<uint4*>(z_out + (size_t)row * 512)[tid] = z_vec;

    float total_dot = block_reduce_sum_2warps(dot, smem);
    if (tid == 0) {
        float logit = total_dot + __bfloat162float(gb[0]);
        float sig = 1.0f / (1.0f + expf(-logit));
        g_out[row] = __float2bfloat16(sig);
        inv_rms_out[row] = inv_rms;
    }
}

__global__ void rmsnorm_gate_bwd_bf16_d512_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ nw,
    const __nv_bfloat16* __restrict__ gw,
    const __nv_bfloat16* __restrict__ g,
    const float* __restrict__ inv_rms_in,
    const __nv_bfloat16* __restrict__ dz,
    const __nv_bfloat16* __restrict__ dg,
    __nv_bfloat16* __restrict__ dx_out,
    float* __restrict__ partial_dnw,  // [gridDim.x, 512]
    float* __restrict__ partial_dgw,  // [gridDim.x, 512]
    float* __restrict__ partial_dgb,  // [gridDim.x]
    int N
) {
    int tid = threadIdx.x;  // 0..63
    __shared__ float smem[2];

    // Load nw and gw ONCE into registers across the entire grid-stride loop
    const uint4 nw_vec = reinterpret_cast<const uint4*>(nw)[tid];
    const uint4 gw_vec = reinterpret_cast<const uint4*>(gw)[tid];
    const __nv_bfloat162* nw_b2 = reinterpret_cast<const __nv_bfloat162*>(&nw_vec);
    const __nv_bfloat162* gw_b2 = reinterpret_cast<const __nv_bfloat162*>(&gw_vec);

    float nwf[8], gwf[8];
    float acc_dnw[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc_dgw[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc_dgb = 0.0f;

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 nf = __bfloat1622float2(nw_b2[i]);
        float2 gf = __bfloat1622float2(gw_b2[i]);
        nwf[2 * i] = nf.x;     nwf[2 * i + 1] = nf.y;
        gwf[2 * i] = gf.x;     gwf[2 * i + 1] = gf.y;
    }

    for (int row = blockIdx.x; row < N; row += gridDim.x) {
        const uint4 x_vec = reinterpret_cast<const uint4*>(x + (size_t)row * 512)[tid];
        const uint4 dz_vec = reinterpret_cast<const uint4*>(dz + (size_t)row * 512)[tid];
        const __nv_bfloat162* x_b2 = reinterpret_cast<const __nv_bfloat162*>(&x_vec);
        const __nv_bfloat162* dz_b2 = reinterpret_cast<const __nv_bfloat162*>(&dz_vec);

        float inv_rms = inv_rms_in[row];
        float g_val = __bfloat162float(g[row]);
        float ds = __bfloat162float(dg[row]) * g_val * (1.0f - g_val);
        if (tid == 0) acc_dgb += ds;

        float y[8], m[8];
        float c_local = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 xf = __bfloat1622float2(x_b2[i]);
            float2 dzf = __bfloat1622float2(dz_b2[i]);

            float y0 = xf.x * inv_rms;
            float y1 = xf.y * inv_rms;
            y[2 * i] = y0;
            y[2 * i + 1] = y1;

            float dz_tot0 = dzf.x + ds * gwf[2 * i];
            float dz_tot1 = dzf.y + ds * gwf[2 * i + 1];

            acc_dnw[2 * i] += dz_tot0 * y0;
            acc_dnw[2 * i + 1] += dz_tot1 * y1;

            acc_dgw[2 * i] += ds * (y0 * nwf[2 * i]);
            acc_dgw[2 * i + 1] += ds * (y1 * nwf[2 * i + 1]);

            float m0 = dz_tot0 * nwf[2 * i];
            float m1 = dz_tot1 * nwf[2 * i + 1];
            m[2 * i] = m0;
            m[2 * i + 1] = m1;
            c_local += m0 * y0 + m1 * y1;
        }

        float c = block_reduce_sum_2warps(c_local, smem) * (1.0f / 512.0f);

        uint4 dx_vec;
        __nv_bfloat162* dx_b2 = reinterpret_cast<__nv_bfloat162*>(&dx_vec);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float dx0 = inv_rms * (m[2 * i] - y[2 * i] * c);
            float dx1 = inv_rms * (m[2 * i + 1] - y[2 * i + 1] * c);
            dx_b2[i] = __floats2bfloat162_rn(dx0, dx1);
        }
        reinterpret_cast<uint4*>(dx_out + (size_t)row * 512)[tid] = dx_vec;
    }

    // Write per-block partial sums (ZERO global atomics!)
    float* p_dnw = partial_dnw + (size_t)blockIdx.x * 512 + tid * 8;
    float* p_dgw = partial_dgw + (size_t)blockIdx.x * 512 + tid * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        p_dnw[j] = acc_dnw[j];
        p_dgw[j] = acc_dgw[j];
    }
    if (tid == 0) {
        partial_dgb[blockIdx.x] = acc_dgb;
    }
}

template <typename scalar_t>
__global__ void reduce_partials_kernel(
    const float* __restrict__ partial_dnw,
    const float* __restrict__ partial_dgw,
    const float* __restrict__ partial_dgb,
    scalar_t* __restrict__ dnw_out,
    scalar_t* __restrict__ dgw_out,
    scalar_t* __restrict__ dgb_out,
    int num_blocks,
    int D
) {
    // Grid: (D/32, 1) = (16, 1), Block: (32, 8) = 256 threads.
    // tx (0..31) indexes coalesced columns; ty (0..7) splits num_blocks rows in parallel.
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int col = blockIdx.x * 32 + tx;

    __shared__ float s_nw[8][32];
    __shared__ float s_gw[8][32];

    float sum_nw = 0.0f;
    float sum_gw = 0.0f;
    if (col < D) {
        for (int b = ty; b < num_blocks; b += 8) {
            sum_nw += partial_dnw[(size_t)b * D + col];
            sum_gw += partial_dgw[(size_t)b * D + col];
        }
    }
    s_nw[ty][tx] = sum_nw;
    s_gw[ty][tx] = sum_gw;
    __syncthreads();

    if (ty == 0 && col < D) {
        float tot_nw = s_nw[0][tx] + s_nw[1][tx] + s_nw[2][tx] + s_nw[3][tx]
                     + s_nw[4][tx] + s_nw[5][tx] + s_nw[6][tx] + s_nw[7][tx];
        float tot_gw = s_gw[0][tx] + s_gw[1][tx] + s_gw[2][tx] + s_gw[3][tx]
                     + s_gw[4][tx] + s_gw[5][tx] + s_gw[6][tx] + s_gw[7][tx];
        dnw_out[col] = static_cast<scalar_t>(tot_nw);
        dgw_out[col] = static_cast<scalar_t>(tot_gw);
    }

    // Parallel warp reduction for scalar dgb on block 0, warp 1 (ty == 1)
    if (blockIdx.x == 0 && ty == 1) {
        float s_gb = 0.0f;
        for (int b = tx; b < num_blocks; b += 32) {
            s_gb += partial_dgb[b];
        }
        s_gb = warp_reduce_sum(s_gb);
        if (tx == 0) {
            dgb_out[0] = static_cast<scalar_t>(s_gb);
        }
    }
}

// ============================================================================
// Exact FP32 Path (D == 512, 64 threads = 8 floats per thread -> float4 x 2)
// ============================================================================

__global__ void rmsnorm_gate_fwd_fp32_d512_kernel(
    const float* __restrict__ x,
    const float* __restrict__ nw,
    const float* __restrict__ gw,
    const float* __restrict__ gb,
    float* __restrict__ z_out,
    float* __restrict__ g_out,
    float* __restrict__ inv_rms_out,
    int N,
    float eps
) {
    int row = blockIdx.x;
    if (row >= N) return;
    int tid = threadIdx.x;
    __shared__ float smem[2];

    const float4* x4 = reinterpret_cast<const float4*>(x + (size_t)row * 512);
    const float4* nw4 = reinterpret_cast<const float4*>(nw);
    const float4* gw4 = reinterpret_cast<const float4*>(gw);
    float4* z4 = reinterpret_cast<float4*>(z_out + (size_t)row * 512);

    float4 xa = x4[2 * tid];
    float4 xb = x4[2 * tid + 1];
    float sum_sq = xa.x * xa.x + xa.y * xa.y + xa.z * xa.z + xa.w * xa.w
                 + xb.x * xb.x + xb.y * xb.y + xb.z * xb.z + xb.w * xb.w;

    float inv_rms = rsqrtf(block_reduce_sum_2warps(sum_sq, smem) * (1.0f / 512.0f) + eps);

    float4 nwa = nw4[2 * tid], nwb = nw4[2 * tid + 1];
    float4 gwa = gw4[2 * tid], gwb = gw4[2 * tid + 1];
    float4 za = make_float4(xa.x * inv_rms * nwa.x, xa.y * inv_rms * nwa.y, xa.z * inv_rms * nwa.z, xa.w * inv_rms * nwa.w);
    float4 zb = make_float4(xb.x * inv_rms * nwb.x, xb.y * inv_rms * nwb.y, xb.z * inv_rms * nwb.z, xb.w * inv_rms * nwb.w);
    z4[2 * tid] = za;
    z4[2 * tid + 1] = zb;

    float dot = za.x * gwa.x + za.y * gwa.y + za.z * gwa.z + za.w * gwa.w
              + zb.x * gwb.x + zb.y * gwb.y + zb.z * gwb.z + zb.w * gwb.w;
    float total_dot = block_reduce_sum_2warps(dot, smem);
    if (tid == 0) {
        g_out[row] = 1.0f / (1.0f + expf(-(total_dot + gb[0])));
        inv_rms_out[row] = inv_rms;
    }
}

__global__ void rmsnorm_gate_bwd_fp32_d512_kernel(
    const float* __restrict__ x,
    const float* __restrict__ nw,
    const float* __restrict__ gw,
    const float* __restrict__ g,
    const float* __restrict__ inv_rms_in,
    const float* __restrict__ dz,
    const float* __restrict__ dg,
    float* __restrict__ dx_out,
    float* __restrict__ partial_dnw,
    float* __restrict__ partial_dgw,
    float* __restrict__ partial_dgb,
    int N
) {
    int tid = threadIdx.x;
    __shared__ float smem[2];

    float nwf[8], gwf[8];
    float acc_dnw[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc_dgw[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc_dgb = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        nwf[j] = nw[tid * 8 + j];
        gwf[j] = gw[tid * 8 + j];
    }

    for (int row = blockIdx.x; row < N; row += gridDim.x) {
        const float* xr = x + (size_t)row * 512 + tid * 8;
        const float* dzr = dz + (size_t)row * 512 + tid * 8;
        float* dxr = dx_out + (size_t)row * 512 + tid * 8;

        float inv_rms = inv_rms_in[row];
        float g_val = g[row];
        float ds = dg[row] * g_val * (1.0f - g_val);
        if (tid == 0) acc_dgb += ds;

        float y[8], m[8];
        float c_local = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float yj = xr[j] * inv_rms;
            float dz_tot = dzr[j] + ds * gwf[j];
            y[j] = yj;
            acc_dnw[j] += dz_tot * yj;
            acc_dgw[j] += ds * (yj * nwf[j]);
            float mj = dz_tot * nwf[j];
            m[j] = mj;
            c_local += mj * yj;
        }
        float c = block_reduce_sum_2warps(c_local, smem) * (1.0f / 512.0f);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            dxr[j] = inv_rms * (m[j] - y[j] * c);
        }
    }

    float* p_dnw = partial_dnw + (size_t)blockIdx.x * 512 + tid * 8;
    float* p_dgw = partial_dgw + (size_t)blockIdx.x * 512 + tid * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        p_dnw[j] = acc_dnw[j];
        p_dgw[j] = acc_dgw[j];
    }
    if (tid == 0) partial_dgb[blockIdx.x] = acc_dgb;
}

}  // namespace

std::vector<torch::Tensor> rmsnorm_gate_fwd_cuda(
    torch::Tensor x,
    torch::Tensor nw,
    torch::Tensor gw,
    torch::Tensor gb,
    double eps
) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(x.size(-1) == 512, "rmsnorm_gate fast kernel currently targets D == 512");
    x = x.contiguous();
    nw = nw.contiguous();
    gw = gw.contiguous();
    gb = gb.contiguous();

    const int64_t N = x.numel() / 512;
    auto z_out = torch::empty_like(x);
    auto g_shape = x.sizes().vec();
    g_shape.back() = 1;
    auto g_out = torch::empty(g_shape, x.options());
    auto inv_rms_out = torch::empty({N}, x.options().dtype(torch::kFloat32));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    if (x.scalar_type() == torch::kBFloat16) {
        rmsnorm_gate_fwd_bf16_d512_kernel<<<(int)N, 64, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(gw.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(gb.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(z_out.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(g_out.data_ptr<at::BFloat16>()),
            inv_rms_out.data_ptr<float>(),
            (int)N,
            static_cast<float>(eps)
        );
    } else if (x.scalar_type() == torch::kFloat32) {
        rmsnorm_gate_fwd_fp32_d512_kernel<<<(int)N, 64, 0, stream>>>(
            x.data_ptr<float>(),
            nw.data_ptr<float>(),
            gw.data_ptr<float>(),
            gb.data_ptr<float>(),
            z_out.data_ptr<float>(),
            g_out.data_ptr<float>(),
            inv_rms_out.data_ptr<float>(),
            (int)N,
            static_cast<float>(eps)
        );
    } else {
        TORCH_CHECK(false, "rmsnorm_gate_fwd_cuda only supports BF16 and FP32");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {z_out, g_out, inv_rms_out};
}

std::vector<torch::Tensor> rmsnorm_gate_bwd_cuda(
    torch::Tensor x,
    torch::Tensor nw,
    torch::Tensor gw,
    torch::Tensor g,
    torch::Tensor inv_rms,
    torch::Tensor dz,
    torch::Tensor dg
) {
    x = x.contiguous();
    nw = nw.contiguous();
    gw = gw.contiguous();
    g = g.contiguous();
    inv_rms = inv_rms.contiguous();
    dz = dz.contiguous();
    dg = dg.contiguous();

    const int64_t N = x.numel() / 512;
    // 280 blocks = 4 blocks/SM (8 warps/SM) on RTX 5070 Ti (70 SMs):
    // saturates GDDR7 bandwidth (~815 GB/s) while keeping partials (~1.15 MB) inside L2!
    const int num_blocks = (int)std::min<int64_t>(N, 280);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    auto dx_out = torch::empty_like(x);
    auto dnw_out = torch::empty_like(nw);
    auto dgw_out = torch::empty_like(gw);
    auto dgb_out = torch::empty({1}, nw.options());

    // Single contiguous workspace allocation for [partial_dnw, partial_dgw, partial_dgb]
    auto f32_opts = x.options().dtype(torch::kFloat32);
    auto partials = torch::empty({(int64_t)num_blocks * 1024 + num_blocks}, f32_opts);
    float* partial_dnw_ptr = partials.data_ptr<float>();
    float* partial_dgw_ptr = partial_dnw_ptr + (size_t)num_blocks * 512;
    float* partial_dgb_ptr = partial_dgw_ptr + (size_t)num_blocks * 512;

    dim3 red_grid(16, 1);
    dim3 red_block(32, 8);

    if (x.scalar_type() == torch::kBFloat16) {
        rmsnorm_gate_bwd_bf16_d512_kernel<<<num_blocks, 64, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(gw.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(g.data_ptr<at::BFloat16>()),
            inv_rms.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(dz.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(dg.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(dx_out.data_ptr<at::BFloat16>()),
            partial_dnw_ptr,
            partial_dgw_ptr,
            partial_dgb_ptr,
            (int)N
        );
        reduce_partials_kernel<at::BFloat16><<<red_grid, red_block, 0, stream>>>(
            partial_dnw_ptr,
            partial_dgw_ptr,
            partial_dgb_ptr,
            dnw_out.data_ptr<at::BFloat16>(),
            dgw_out.data_ptr<at::BFloat16>(),
            dgb_out.data_ptr<at::BFloat16>(),
            num_blocks,
            512
        );
    } else if (x.scalar_type() == torch::kFloat32) {
        rmsnorm_gate_bwd_fp32_d512_kernel<<<num_blocks, 64, 0, stream>>>(
            x.data_ptr<float>(),
            nw.data_ptr<float>(),
            gw.data_ptr<float>(),
            g.data_ptr<float>(),
            inv_rms.data_ptr<float>(),
            dz.data_ptr<float>(),
            dg.data_ptr<float>(),
            dx_out.data_ptr<float>(),
            partial_dnw_ptr,
            partial_dgw_ptr,
            partial_dgb_ptr,
            (int)N
        );
        reduce_partials_kernel<float><<<red_grid, red_block, 0, stream>>>(
            partial_dnw_ptr,
            partial_dgw_ptr,
            partial_dgb_ptr,
            dnw_out.data_ptr<float>(),
            dgw_out.data_ptr<float>(),
            dgb_out.data_ptr<float>(),
            num_blocks,
            512
        );
    } else {
        TORCH_CHECK(false, "rmsnorm_gate_bwd_cuda only supports BF16 and FP32");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dx_out, dnw_out, dgw_out, dgb_out};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fwd", &rmsnorm_gate_fwd_cuda, "Fused RMSNorm + ScalarGate forward (CUDA)");
    m.def("bwd", &rmsnorm_gate_bwd_cuda, "Fused RMSNorm + ScalarGate backward (CUDA)");
}
