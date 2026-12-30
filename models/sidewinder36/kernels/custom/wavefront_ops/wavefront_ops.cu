// Blackwell (sm_120) Fused CUDA Kernels for Sidewinder-36M ("Diagonal Space-Time Wavefront Pipeline").
//
// Zero-atomic, deterministic, 128-bit vectorized forward & backward kernels (BF16/FP32, FP32 internal math):
//
// Training & General Sequence Kernels:
//   1. sidewinder_rmsnorm            : 128-bit uint4 RMSNorm + persistent zero-atomic backward
//   2. sidewinder_swiglu             : 128-bit uint4 SwiGLU (silu(gate) * up) fwd + bwd
//   3. sidewinder_swiglu_interleaved : Fused chunk+SwiGLU on grouped_mm [N, 2*H] -> [N, H] fwd + bwd
//   4. sidewinder_qk_norm_rope       : Fused transpose + PerHeadRMSNorm(Q/K) + PartialRoPE fwd + zero-atomic bwd
//   5. sidewinder_stage_rms_pair_cat : Fused (h + e_stage[s]) + cat(RMS_free(h_s), RMS_free(anchor)) fwd + bwd
//   6. sidewinder_sigmoid_blend      : 128-bit uint4 (1 - sigmoid(g)) * h + sigmoid(g) * anchor fwd + bwd
//   7. sidewinder_mlp_norm_delta_cat : Fused RMSNorm(h, w) + cat(z_m, RMS_free(h - anchor)) fwd + zero-atomic bwd
//   8. sidewinder_moe_permute        : Deterministic zero-atomic counting-sort + 128-bit gather fwd + bwd
//   9. sidewinder_moe_unpermute_add  : Fused h + y_shared + sum_k w_k * sorted_out[pos_k] fwd + zero-atomic bwd
//  10. sidewinder_dual_ce_kl_loss    : Single-kernel online-softmax CE(z1,y) + T^2*KL(p4||p1) + analytic dz1
//
// Wavefront & Serial Decode Kernels (B=1, M<=4, 100% bit-exact M=4 == M=1, BF16xBF16 & mixed BF16xFP32):
//  11. sidewinder_wavefront_sync_anchor_decode : 1-wave 64-CTA e_stage + SyncAnchor MLP + sigmoid blend
//  12. sidewinder_wavefront_attn_decode        : Fused attn_norm + QKV + QK-Norm/RoPE + Multi-Bank KV write
//                                                + Fixed-Chunk Split-KV GQA + Wo + residual add
//  13. sidewinder_wavefront_moe_decode         : 1-wave 64-CTA persistent mlp_norm + delta + router + top2
//                                                + 1 shared (loaded ONCE for M rows!) + 2 routed + resid
//  14. sidewinder_lm_head_argmax_decode        : 1-wave 64-CTA LM-head argmax loading tok_emb ONCE across M<=4
//  15. sidewinder_dense_swiglu_decode          : 1-wave 64-CTA Prelude(F=1024) / Coda(F=1280) + DraftAdapter + FinalNorm

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda/atomic>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {

constexpr int WARP_SIZE = 32;
constexpr int HALF_WARP = 16;
constexpr int PERSIST_BLOCKS = 280;  // 4 blocks/SM on 70-SM RTX 5070 Ti
constexpr int WAVE_GRID_64 = 64;
constexpr int WAVE_THREADS_256 = 256;
constexpr int GQA_SPLIT_KV = 128;    // Fixed per-row chunk size => bit-exact M=4 == M=1!
constexpr int GQA_MAX_STATIC_SPLITS = 32;  // Covers up to T=4096 with zero allocations

// Static device workspaces for zero-allocation B=1 M<=4 decode (CUDA-graph safe)
__device__ unsigned int g_sw_barrier_arrival = 0;
__device__ unsigned int g_sw_barrier_sense = 0;
__device__ float g_sw_zm_ws[4 * 512];
__device__ int64_t g_sw_idx_ws[4 * 2];
__device__ float g_sw_w_ws[4 * 2];
__device__ float g_sw_act_ws[4 * 3 * 256];

__device__ float g_sw_q_ws[4 * 8 * 64];
__device__ float g_sw_part_m_ws[4 * 8 * GQA_MAX_STATIC_SPLITS];
__device__ float g_sw_part_l_ws[4 * 8 * GQA_MAX_STATIC_SPLITS];
__device__ float g_sw_part_o_ws[4 * 8 * GQA_MAX_STATIC_SPLITS * 64];
__device__ float g_sw_attn_out_ws[4 * 512];

__device__ float g_sw_argmax_val_ws[4 * 64];
__device__ int64_t g_sw_argmax_idx_ws[4 * 64];

__device__ float g_sw_sync_xs_ws[4 * 512];
__device__ float g_sw_sync_in_ws[4 * 1024];
__device__ float g_sw_sync_mid_ws[4 * 64];

__device__ float g_sw_dense_h_ws[2 * 512];
__device__ float g_sw_dense_act_ws[2 * 1280];

// Zero-copy FP32/BF16 1D vector view (avoids .to(kFloat32) launches on native BF16 models!)
struct Vec1D {
    const float* f;
    const __nv_bfloat16* b;
    __device__ __forceinline__ float operator[](size_t i) const {
        return (f != nullptr) ? f[i] : __bfloat162float(b[i]);
    }
};

static inline Vec1D make_vec1d(const torch::Tensor& t) {
    if (t.numel() == 0) return {nullptr, nullptr};
    if (t.scalar_type() == torch::kFloat32) {
        return {t.data_ptr<float>(), nullptr};
    }
    TORCH_CHECK(t.scalar_type() == torch::kBFloat16, "Vec1D expects float32 or bfloat16");
    return {nullptr, reinterpret_cast<const __nv_bfloat16*>(t.data_ptr<at::BFloat16>())};
}

// ============================================================================
// Common Device Helpers
// ============================================================================

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffff, v, off);
    }
    return v;
}

__device__ __forceinline__ float half_warp_sum(float v) {
    const unsigned int mask = (threadIdx.x & HALF_WARP) ? 0xffff0000u : 0x0000ffffu;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        v += __shfl_down_sync(mask, v, off, HALF_WARP);
    }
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

template <typename T>
__device__ __forceinline__ float read_elem(const T* p, size_t i);
template <>
__device__ __forceinline__ float read_elem<float>(const float* p, size_t i) { return p[i]; }
template <>
__device__ __forceinline__ float read_elem<__nv_bfloat16>(const __nv_bfloat16* p, size_t i) {
    return __bfloat162float(p[i]);
}

template <typename T>
__device__ __forceinline__ void write_elem(T* p, size_t i, float v);
template <>
__device__ __forceinline__ void write_elem<float>(float* p, size_t i, float v) { p[i] = v; }
template <>
__device__ __forceinline__ void write_elem<__nv_bfloat16>(__nv_bfloat16* p, size_t i, float v) {
    p[i] = __float2bfloat16(v);
}

template <typename T>
__device__ __forceinline__ float round_as(float v);
template <>
__device__ __forceinline__ float round_as<float>(float v) { return v; }
template <>
__device__ __forceinline__ float round_as<__nv_bfloat16>(float v) {
    return __bfloat162float(__float2bfloat16(v));
}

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

__device__ __forceinline__ void unpack8_bf16(uint4 v, float o[8]) {
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
    const float2 f0 = __bfloat1622float2(b2[0]);
    const float2 f1 = __bfloat1622float2(b2[1]);
    const float2 f2 = __bfloat1622float2(b2[2]);
    const float2 f3 = __bfloat1622float2(b2[3]);
    o[0] = f0.x; o[1] = f0.y; o[2] = f1.x; o[3] = f1.y;
    o[4] = f2.x; o[5] = f2.y; o[6] = f3.x; o[7] = f3.y;
}

__device__ __forceinline__ uint4 pack8_bf16(const float v[8]) {
    uint4 out;
    __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&out);
    b2[0] = __floats2bfloat162_rn(v[0], v[1]);
    b2[1] = __floats2bfloat162_rn(v[2], v[3]);
    b2[2] = __floats2bfloat162_rn(v[4], v[5]);
    b2[3] = __floats2bfloat162_rn(v[6], v[7]);
    return out;
}

template <typename T>
__device__ __forceinline__ void load8(const T* base, size_t vec8_idx, float o[8]);
template <>
__device__ __forceinline__ void load8<__nv_bfloat16>(const __nv_bfloat16* base, size_t vec8_idx, float o[8]) {
    unpack8_bf16(reinterpret_cast<const uint4*>(base)[vec8_idx], o);
}
template <>
__device__ __forceinline__ void load8<float>(const float* base, size_t vec8_idx, float o[8]) {
    const float4* p = reinterpret_cast<const float4*>(base) + (vec8_idx * 2);
    const float4 a = p[0];
    const float4 b = p[1];
    o[0] = a.x; o[1] = a.y; o[2] = a.z; o[3] = a.w;
    o[4] = b.x; o[5] = b.y; o[6] = b.z; o[7] = b.w;
}

template <typename T>
__device__ __forceinline__ void store8(T* base, size_t vec8_idx, const float v[8]);
template <>
__device__ __forceinline__ void store8<__nv_bfloat16>(__nv_bfloat16* base, size_t vec8_idx, const float v[8]) {
    reinterpret_cast<uint4*>(base)[vec8_idx] = pack8_bf16(v);
}
template <>
__device__ __forceinline__ void store8<float>(float* base, size_t vec8_idx, const float v[8]) {
    float4* p = reinterpret_cast<float4*>(base) + (vec8_idx * 2);
    p[0] = make_float4(v[0], v[1], v[2], v[3]);
    p[1] = make_float4(v[4], v[5], v[6], v[7]);
}

__device__ __forceinline__ void barrier_64(int tid, unsigned int expected_sense) {
    __syncthreads();
    if (tid == 0) {
        auto arrival = cuda::atomic_ref<unsigned int, cuda::thread_scope_device>(g_sw_barrier_arrival);
        auto sense = cuda::atomic_ref<unsigned int, cuda::thread_scope_device>(g_sw_barrier_sense);
        const unsigned int arrived = arrival.fetch_add(1u, cuda::memory_order_acq_rel);
        if (arrived == (unsigned int)(WAVE_GRID_64 - 1)) {
            arrival.store(0u, cuda::memory_order_relaxed);
            sense.fetch_add(1u, cuda::memory_order_release);
        } else {
            while (static_cast<int>(sense.load(cuda::memory_order_acquire) - expected_sense) < 0) {
            }
        }
    }
    __syncthreads();
}

// Coalesced 2D parallel reduction of partial [G, D] -> out [D]
__global__ void reduce_2d_partials_kernel(
    const float* __restrict__ partial,
    float* __restrict__ out,
    int G,
    int D
) {
    const int col = blockIdx.x * 32 + threadIdx.x;
    const int ty = threadIdx.y;
    __shared__ float smem[8][32];
    float acc = 0.0f;
    if (col < D) {
        for (int g = ty; g < G; g += 8) {
            acc += partial[(size_t)g * D + col];
        }
    }
    smem[ty][threadIdx.x] = acc;
    __syncthreads();
    if (ty == 0 && col < D) {
        float tot = smem[0][threadIdx.x] + smem[1][threadIdx.x] + smem[2][threadIdx.x] + smem[3][threadIdx.x]
                  + smem[4][threadIdx.x] + smem[5][threadIdx.x] + smem[6][threadIdx.x] + smem[7][threadIdx.x];
        out[col] = tot;
    }
}

static inline void launch_reduce_2d(const float* partial, float* out, int G, int D, cudaStream_t stream) {
    dim3 block(32, 8);
    dim3 grid((D + 31) / 32, 1);
    reduce_2d_partials_kernel<<<grid, block, 0, stream>>>(partial, out, G, D);
}

static int get_sm_count() {
    static int sm_count = -1;
    if (sm_count < 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev);
    }
    return sm_count;
}

// ============================================================================
// Op 1: sidewinder_rmsnorm (D==512 128-bit fast path + generic even-D path)
// ============================================================================

template <typename T>
__global__ void rmsnorm_fwd_d512_kernel(
    const T* __restrict__ x,
    const float* __restrict__ w,
    T* __restrict__ y,
    float* __restrict__ r_out,
    int N,
    float eps
) {
    // 1 warp (32 lanes) per row, 8 warps = 256 threads/block, ZERO SMEM, ZERO __syncthreads()!
    // Each lane owns 2 x vec8 = 16 elements (32 * 16 = 512 exact!).
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + wid;
    if (row >= N) return;

    float x0[8], x1[8], w0[8], w1[8];
    const size_t base = (size_t)row * 64;
    load8(x, base + lane, x0);
    load8(x, base + 32 + lane, x1);
    load8(w, (size_t)lane, w0);
    load8(w, (size_t)(32 + lane), w1);

    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        sq = fmaf(x0[i], x0[i], sq);
        sq = fmaf(x1[i], x1[i], sq);
    }
    sq = warp_sum(sq);
    const float r = __shfl_sync(0xffffffff, rsqrtf(sq * (1.0f / 512.0f) + eps), 0);
    if (lane == 0 && r_out != nullptr) r_out[row] = r;

    float y0[8], y1[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        y0[i] = x0[i] * r * w0[i];
        y1[i] = x1[i] * r * w1[i];
    }
    store8(y, base + lane, y0);
    store8(y, base + 32 + lane, y1);
}

template <typename T>
__global__ void rmsnorm_fwd_generic_kernel(
    const T* __restrict__ x,
    const float* __restrict__ w,
    T* __restrict__ y,
    float* __restrict__ r_out,
    int D,
    float eps
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int P = D >> 1;
    const size_t base = (size_t)row * P;
    __shared__ float s_warp[8];
    float sq = 0.0f;
    for (int p = tid; p < P; p += blockDim.x) {
        const float2 xv = load_pair(x, base + p);
        sq = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, sq));
    }
    const float r = rsqrtf(block_sum<8>(sq, s_warp) / (float)D + eps);
    if (tid == 0 && r_out != nullptr) r_out[row] = r;
    for (int p = tid; p < P; p += blockDim.x) {
        const float2 xv = load_pair(x, base + p);
        const float2 wv = load_pair(w, p);
        store_pair(y, base + p, xv.x * r * wv.x, xv.y * r * wv.y);
    }
}

template <typename T>
__global__ void rmsnorm_bwd_d512_persist_kernel(
    const T* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ r_in,
    const T* __restrict__ dy,
    T* __restrict__ dx,
    float* __restrict__ partial_dw,
    int N
) {
    // Persistent block: 8 warps = 256 threads, 1 warp/row, ZERO __syncthreads() in hot loop!
    const int wid = threadIdx.x >> 5;   // 0..7
    const int lane = threadIdx.x & 31;  // 0..31 -> vec8 lane & lane+32

    float w0[8], w1[8];
    load8(w, (size_t)lane, w0);
    load8(w, (size_t)(32 + lane), w1);
    float dw0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float dw1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int row = blockIdx.x * 8 + wid; row < N; row += gridDim.x * 8) {
        const size_t base = (size_t)row * 64;
        float x0[8], x1[8], dy0[8], dy1[8];
        load8(x, base + lane, x0);
        load8(x, base + 32 + lane, x1);
        load8(dy, base + lane, dy0);
        load8(dy, base + 32 + lane, dy1);

        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            dot = fmaf(dy0[i] * w0[i], x0[i], dot);
            dot = fmaf(dy1[i] * w1[i], x1[i], dot);
        }
        dot = __shfl_sync(0xffffffff, warp_sum(dot), 0);
        const float r = r_in[row];
        const float c = dot * (r * r) * (1.0f / 512.0f);

        float dx0[8], dx1[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            dx0[i] = r * (dy0[i] * w0[i] - c * x0[i]);
            dx1[i] = r * (dy1[i] * w1[i] - c * x1[i]);
            dw0[i] = fmaf(dy0[i], x0[i] * r, dw0[i]);
            dw1[i] = fmaf(dy1[i], x1[i] * r, dw1[i]);
        }
        store8(dx, base + lane, dx0);
        store8(dx, base + 32 + lane, dx1);
    }

    __shared__ float s_dw[8][512];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_dw[wid][lane * 8 + i] = dw0[i];
        s_dw[wid][(32 + lane) * 8 + i] = dw1[i];
    }
    __syncthreads();
    for (int col = threadIdx.x; col < 512; col += 256) {
        partial_dw[(size_t)blockIdx.x * 512 + col] =
            s_dw[0][col] + s_dw[1][col] + s_dw[2][col] + s_dw[3][col]
          + s_dw[4][col] + s_dw[5][col] + s_dw[6][col] + s_dw[7][col];
    }
}

template <typename T>
__global__ void rmsnorm_bwd_generic_persist_kernel(
    const T* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ r_in,
    const T* __restrict__ dy,
    T* __restrict__ dx,
    float* __restrict__ partial_dw,
    int N,
    int D
) {
    const int tid = threadIdx.x;
    const int P = D >> 1;
    __shared__ float s_warp[8];
    for (int d = tid; d < D; d += blockDim.x) {
        partial_dw[(size_t)blockIdx.x * D + d] = 0.0f;
    }
    __syncthreads();

    for (int row = blockIdx.x; row < N; row += gridDim.x) {
        const size_t base = (size_t)row * P;
        float dot = 0.0f;
        for (int p = tid; p < P; p += blockDim.x) {
            const float2 xv = load_pair(x, base + p);
            const float2 dyv = load_pair(dy, base + p);
            const float2 wv = load_pair(w, p);
            dot += dyv.x * wv.x * xv.x + dyv.y * wv.y * xv.y;
        }
        const float r = r_in[row];
        const float c = block_sum<8>(dot, s_warp) * (r * r) / (float)D;
        for (int p = tid; p < P; p += blockDim.x) {
            const float2 xv = load_pair(x, base + p);
            const float2 dyv = load_pair(dy, base + p);
            const float2 wv = load_pair(w, p);
            store_pair(dx, base + p, r * (dyv.x * wv.x - c * xv.x), r * (dyv.y * wv.y - c * xv.y));
            partial_dw[(size_t)blockIdx.x * D + 2 * p] += dyv.x * xv.x * r;
            partial_dw[(size_t)blockIdx.x * D + 2 * p + 1] += dyv.y * xv.y * r;
        }
    }
}

std::vector<torch::Tensor> rmsnorm_fwd(torch::Tensor x, torch::Tensor w, double eps, bool need_saved) {
    auto xc = x.contiguous();
    auto wf = w.to(torch::kFloat32).contiguous();
    const int64_t N = xc.size(0);
    const int64_t D = xc.size(1);
    auto y = torch::empty_like(xc);
    auto r = need_saved
        ? torch::empty({N}, xc.options().dtype(torch::kFloat32))
        : torch::empty({0}, xc.options().dtype(torch::kFloat32));
    if (N == 0) return {y, r};
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    float* r_ptr = need_saved ? r.data_ptr<float>() : nullptr;

    if (D == 512) {
        const int blocks = (int)((N + 7) / 8);
        if (xc.scalar_type() == torch::kBFloat16) {
            rmsnorm_fwd_d512_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(xc.data_ptr<at::BFloat16>()),
                wf.data_ptr<float>(),
                reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>()),
                r_ptr, (int)N, (float)eps
            );
        } else {
            rmsnorm_fwd_d512_kernel<float><<<blocks, 256, 0, stream>>>(
                xc.data_ptr<float>(), wf.data_ptr<float>(), y.data_ptr<float>(),
                r_ptr, (int)N, (float)eps
            );
        }
    } else {
        if (xc.scalar_type() == torch::kBFloat16) {
            rmsnorm_fwd_generic_kernel<__nv_bfloat16><<<(int)N, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(xc.data_ptr<at::BFloat16>()),
                wf.data_ptr<float>(),
                reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>()),
                r_ptr, (int)D, (float)eps
            );
        } else {
            rmsnorm_fwd_generic_kernel<float><<<(int)N, 256, 0, stream>>>(
                xc.data_ptr<float>(), wf.data_ptr<float>(), y.data_ptr<float>(),
                r_ptr, (int)D, (float)eps
            );
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {y, r};
}

std::vector<torch::Tensor> rmsnorm_bwd(torch::Tensor x, torch::Tensor w, torch::Tensor r, torch::Tensor dy) {
    auto xc = x.contiguous();
    auto wf = w.to(torch::kFloat32).contiguous();
    auto rc = r.contiguous();
    auto dyc = dy.contiguous();
    const int64_t N = xc.size(0);
    const int64_t D = xc.size(1);
    auto dx = torch::empty_like(xc);
    if (N == 0) return {dx, torch::zeros({D}, xc.options().dtype(torch::kFloat32))};
    auto dw = torch::empty({D}, xc.options().dtype(torch::kFloat32));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    if (D == 512) {
        const int G = (int)std::min<int64_t>((N + 7) / 8, 140);
        auto partials = torch::empty({G, 512}, xc.options().dtype(torch::kFloat32));
        if (xc.scalar_type() == torch::kBFloat16) {
            rmsnorm_bwd_d512_persist_kernel<__nv_bfloat16><<<G, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(xc.data_ptr<at::BFloat16>()),
                wf.data_ptr<float>(), rc.data_ptr<float>(),
                reinterpret_cast<const __nv_bfloat16*>(dyc.data_ptr<at::BFloat16>()),
                reinterpret_cast<__nv_bfloat16*>(dx.data_ptr<at::BFloat16>()),
                partials.data_ptr<float>(), (int)N
            );
        } else {
            rmsnorm_bwd_d512_persist_kernel<float><<<G, 256, 0, stream>>>(
                xc.data_ptr<float>(), wf.data_ptr<float>(), rc.data_ptr<float>(),
                dyc.data_ptr<float>(), dx.data_ptr<float>(),
                partials.data_ptr<float>(), (int)N
            );
        }
        launch_reduce_2d(partials.data_ptr<float>(), dw.data_ptr<float>(), G, 512, stream);
    } else {
        const int G = (int)std::min<int64_t>(N, PERSIST_BLOCKS);
        auto partials = torch::empty({G, D}, xc.options().dtype(torch::kFloat32));
        if (xc.scalar_type() == torch::kBFloat16) {
            rmsnorm_bwd_generic_persist_kernel<__nv_bfloat16><<<G, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(xc.data_ptr<at::BFloat16>()),
                wf.data_ptr<float>(), rc.data_ptr<float>(),
                reinterpret_cast<const __nv_bfloat16*>(dyc.data_ptr<at::BFloat16>()),
                reinterpret_cast<__nv_bfloat16*>(dx.data_ptr<at::BFloat16>()),
                partials.data_ptr<float>(), (int)N, (int)D
            );
        } else {
            rmsnorm_bwd_generic_persist_kernel<float><<<G, 256, 0, stream>>>(
                xc.data_ptr<float>(), wf.data_ptr<float>(), rc.data_ptr<float>(),
                dyc.data_ptr<float>(), dx.data_ptr<float>(),
                partials.data_ptr<float>(), (int)N, (int)D
            );
        }
        launch_reduce_2d(partials.data_ptr<float>(), dw.data_ptr<float>(), G, (int)D, stream);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dx, dw};
}

// ============================================================================
// Op 2: sidewinder_swiglu (128-bit vectorized + pair fallback)
// ============================================================================

template <typename T>
__global__ void swiglu_fwd_vec8_kernel(
    const T* __restrict__ gate, const T* __restrict__ up, T* __restrict__ out, size_t n8
) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n8) return;
    float gv[8], uv[8], ov[8];
    load8(gate, i, gv);
    load8(up, i, uv);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float s = 1.0f / (1.0f + expf(-gv[k]));
        ov[k] = (gv[k] * s) * uv[k];
    }
    store8(out, i, ov);
}

template <typename T>
__global__ void swiglu_fwd_pair_kernel(
    const T* __restrict__ gate, const T* __restrict__ up, T* __restrict__ out, size_t n2
) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n2) return;
    const float2 g = load_pair(gate, i);
    const float2 u = load_pair(up, i);
    const float s0 = 1.0f / (1.0f + expf(-g.x));
    const float s1 = 1.0f / (1.0f + expf(-g.y));
    store_pair(out, i, (g.x * s0) * u.x, (g.y * s1) * u.y);
}

template <typename T>
__global__ void swiglu_bwd_vec8_kernel(
    const T* __restrict__ gate, const T* __restrict__ up, const T* __restrict__ dout,
    T* __restrict__ dg, T* __restrict__ du, size_t n8
) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n8) return;
    float gv[8], uv[8], dv[8], dgv[8], duv[8];
    load8(gate, i, gv);
    load8(up, i, uv);
    load8(dout, i, dv);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float s = 1.0f / (1.0f + expf(-gv[k]));
        const float silu = gv[k] * s;
        duv[k] = dv[k] * silu;
        dgv[k] = dv[k] * uv[k] * s * (1.0f + gv[k] * (1.0f - s));
    }
    store8(dg, i, dgv);
    store8(du, i, duv);
}

template <typename T>
__global__ void swiglu_bwd_pair_kernel(
    const T* __restrict__ gate, const T* __restrict__ up, const T* __restrict__ dout,
    T* __restrict__ dg, T* __restrict__ du, size_t n2
) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n2) return;
    const float2 g = load_pair(gate, i);
    const float2 u = load_pair(up, i);
    const float2 d = load_pair(dout, i);
    const float s0 = 1.0f / (1.0f + expf(-g.x));
    const float s1 = 1.0f / (1.0f + expf(-g.y));
    store_pair(du, i, d.x * (g.x * s0), d.y * (g.y * s1));
    store_pair(dg, i, d.x * u.x * s0 * (1.0f + g.x * (1.0f - s0)),
                      d.y * u.y * s1 * (1.0f + g.y * (1.0f - s1)));
}

torch::Tensor swiglu_fwd(torch::Tensor gate, torch::Tensor up) {
    auto gc = gate.contiguous();
    auto uc = up.contiguous();
    auto out = torch::empty_like(gc);
    const size_t n = (size_t)gc.numel();
    if (n == 0) return out;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if ((n & 7) == 0) {
        const size_t n8 = n >> 3;
        const int blocks = (int)((n8 + 255) / 256);
        if (gc.scalar_type() == torch::kBFloat16) {
            swiglu_fwd_vec8_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(gc.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(uc.data_ptr<at::BFloat16>()),
                reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), n8);
        } else {
            swiglu_fwd_vec8_kernel<float><<<blocks, 256, 0, stream>>>(
                gc.data_ptr<float>(), uc.data_ptr<float>(), out.data_ptr<float>(), n8);
        }
    } else {
        const size_t n2 = n >> 1;
        const int blocks = (int)((n2 + 255) / 256);
        if (gc.scalar_type() == torch::kBFloat16) {
            swiglu_fwd_pair_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(gc.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(uc.data_ptr<at::BFloat16>()),
                reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), n2);
        } else {
            swiglu_fwd_pair_kernel<float><<<blocks, 256, 0, stream>>>(
                gc.data_ptr<float>(), uc.data_ptr<float>(), out.data_ptr<float>(), n2);
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::vector<torch::Tensor> swiglu_bwd(torch::Tensor gate, torch::Tensor up, torch::Tensor dout) {
    auto gc = gate.contiguous();
    auto uc = up.contiguous();
    auto dc = dout.contiguous();
    auto dg = torch::empty_like(gc);
    auto du = torch::empty_like(uc);
    const size_t n = (size_t)gc.numel();
    if (n == 0) return {dg, du};
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if ((n & 7) == 0) {
        const size_t n8 = n >> 3;
        const int blocks = (int)((n8 + 255) / 256);
        if (gc.scalar_type() == torch::kBFloat16) {
            swiglu_bwd_vec8_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(gc.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(uc.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(dc.data_ptr<at::BFloat16>()),
                reinterpret_cast<__nv_bfloat16*>(dg.data_ptr<at::BFloat16>()),
                reinterpret_cast<__nv_bfloat16*>(du.data_ptr<at::BFloat16>()), n8);
        } else {
            swiglu_bwd_vec8_kernel<float><<<blocks, 256, 0, stream>>>(
                gc.data_ptr<float>(), uc.data_ptr<float>(), dc.data_ptr<float>(),
                dg.data_ptr<float>(), du.data_ptr<float>(), n8);
        }
    } else {
        const size_t n2 = n >> 1;
        const int blocks = (int)((n2 + 255) / 256);
        if (gc.scalar_type() == torch::kBFloat16) {
            swiglu_bwd_pair_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(gc.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(uc.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(dc.data_ptr<at::BFloat16>()),
                reinterpret_cast<__nv_bfloat16*>(dg.data_ptr<at::BFloat16>()),
                reinterpret_cast<__nv_bfloat16*>(du.data_ptr<at::BFloat16>()), n2);
        } else {
            swiglu_bwd_pair_kernel<float><<<blocks, 256, 0, stream>>>(
                gc.data_ptr<float>(), uc.data_ptr<float>(), dc.data_ptr<float>(),
                dg.data_ptr<float>(), du.data_ptr<float>(), n2);
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dg, du};
}

// ============================================================================
// Op 3: sidewinder_swiglu_interleaved ([N, 2*H] -> [N, H], zero chunk/copy!)
// ============================================================================

template <typename T>
__global__ void swiglu_interleaved_fwd_vec8_kernel(
    const T* __restrict__ gu, T* __restrict__ out, int N, int H8
) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)N * H8;
    if (idx >= total) return;
    const size_t row = idx / H8;
    const size_t col8 = idx % H8;
    float gv[8], uv[8], ov[8];
    load8(gu, row * (2 * H8) + col8, gv);
    load8(gu, row * (2 * H8) + H8 + col8, uv);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float s = 1.0f / (1.0f + expf(-gv[k]));
        ov[k] = (gv[k] * s) * uv[k];
    }
    store8(out, idx, ov);
}

template <typename T>
__global__ void swiglu_interleaved_bwd_vec8_kernel(
    const T* __restrict__ gu, const T* __restrict__ dout, T* __restrict__ dgu, int N, int H8
) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)N * H8;
    if (idx >= total) return;
    const size_t row = idx / H8;
    const size_t col8 = idx % H8;
    float gv[8], uv[8], dv[8], dgv[8], duv[8];
    load8(gu, row * (2 * H8) + col8, gv);
    load8(gu, row * (2 * H8) + H8 + col8, uv);
    load8(dout, idx, dv);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float s = 1.0f / (1.0f + expf(-gv[k]));
        duv[k] = dv[k] * (gv[k] * s);
        dgv[k] = dv[k] * uv[k] * s * (1.0f + gv[k] * (1.0f - s));
    }
    store8(dgu, row * (2 * H8) + col8, dgv);
    store8(dgu, row * (2 * H8) + H8 + col8, duv);
}

torch::Tensor swiglu_interleaved_fwd(torch::Tensor gu) {
    auto guc = gu.contiguous();
    const int64_t N = guc.size(0);
    const int64_t H = guc.size(1) / 2;
    auto out = torch::empty({N, H}, guc.options());
    if (N == 0 || H == 0) return out;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int H8 = (int)(H >> 3);
    const size_t total = (size_t)N * H8;
    const int blocks = (int)((total + 255) / 256);
    if (guc.scalar_type() == torch::kBFloat16) {
        swiglu_interleaved_fwd_vec8_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(guc.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), (int)N, H8);
    } else {
        swiglu_interleaved_fwd_vec8_kernel<float><<<blocks, 256, 0, stream>>>(
            guc.data_ptr<float>(), out.data_ptr<float>(), (int)N, H8);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor swiglu_interleaved_bwd(torch::Tensor gu, torch::Tensor dout) {
    auto guc = gu.contiguous();
    auto dc = dout.contiguous();
    const int64_t N = guc.size(0);
    const int64_t H = guc.size(1) / 2;
    auto dgu = torch::empty_like(guc);
    if (N == 0 || H == 0) return dgu;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int H8 = (int)(H >> 3);
    const size_t total = (size_t)N * H8;
    const int blocks = (int)((total + 255) / 256);
    if (guc.scalar_type() == torch::kBFloat16) {
        swiglu_interleaved_bwd_vec8_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(guc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(dc.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(dgu.data_ptr<at::BFloat16>()), (int)N, H8);
    } else {
        swiglu_interleaved_bwd_vec8_kernel<float><<<blocks, 256, 0, stream>>>(
            guc.data_ptr<float>(), dc.data_ptr<float>(), dgu.data_ptr<float>(), (int)N, H8);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return dgu;
}

// ============================================================================
// Op 4: sidewinder_qk_norm_rope (Dh==64 fused transpose + QK RMSNorm + Partial RoPE)
// ============================================================================

template <typename T>
__global__ void qk_norm_rope_fwd_d64_kernel(
    const T* __restrict__ q_in,   // [B, T, Hq, 64]
    const T* __restrict__ k_in,   // [B, T, Hkv, 64]
    const float* __restrict__ qw, // [64]
    const float* __restrict__ kw, // [64]
    const float* __restrict__ cos_t, // [T, 32]
    const float* __restrict__ sin_t, // [T, 32]
    T* __restrict__ q_out,        // [B, Hq, T, 64]
    T* __restrict__ k_out,        // [B, Hkv, T, 64]
    float* __restrict__ qr_out,   // [B*Hq*T] or nullptr
    float* __restrict__ kr_out,   // [B*Hkv*T] or nullptr
    int B, int seq_len, int Hq, int Hkv, int rot_half, float eps
) {
    const int wid = threadIdx.x >> 5;   // 0..3
    const int lane = threadIdx.x & 31;  // 0..31 -> pair (2*lane, 2*lane+1)
    const int row = blockIdx.x * 4 + wid;
    if (row >= B * seq_len) return;
    const int b = row / seq_len;
    const int t = row % seq_len;
    const int h_all = blockIdx.y;
    const bool is_q = (h_all < Hq);
    const int h = is_q ? h_all : (h_all - Hq);
    const int H = is_q ? Hq : Hkv;

    const T* inp = is_q ? q_in : k_in;
    const float* w = is_q ? qw : kw;
    T* outp = is_q ? q_out : k_out;
    float* rout = is_q ? qr_out : kr_out;

    const size_t in_pair = ((size_t)row * H + h) * 32 + lane;
    const size_t out_row = ((size_t)b * H + h) * seq_len + t;
    const size_t out_pair = out_row * 32 + lane;

    const float2 xv = load_pair(inp, in_pair);
    const float2 wv = load_pair(w, lane);
    const float sq = warp_sum(xv.x * xv.x + xv.y * xv.y);
    const float r = __shfl_sync(0xffffffff, rsqrtf(sq * (1.0f / 64.0f) + eps), 0);
    if (lane == 0 && rout != nullptr) rout[out_row] = r;

    const float xn0 = xv.x * r * wv.x;
    const float xn1 = xv.y * r * wv.y;
    float y0 = xn0, y1 = xn1;
    if (lane < rot_half) {
        const float c = cos_t[(size_t)t * 32 + lane];
        const float s = sin_t[(size_t)t * 32 + lane];
        y0 = xn0 * c - xn1 * s;
        y1 = xn0 * s + xn1 * c;
    }
    store_pair(outp, out_pair, y0, y1);
}

template <typename T>
__global__ void head_norm_rope_bwd_d64_persist_kernel(
    const T* __restrict__ proj_in,   // [B, T, H, 64]
    const float* __restrict__ w,     // [64]
    const float* __restrict__ cos_t, // [T, 32]
    const float* __restrict__ sin_t, // [T, 32]
    const float* __restrict__ r_in,  // [B*H*T]
    const T* __restrict__ dout,      // [B, H, T, 64]
    T* __restrict__ dproj,           // [B, T, H, 64]
    float* __restrict__ partial_dw,  // [G, 64]
    int B, int seq_len, int H, int rot_half
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float2 wv = load_pair(w, lane);
    float dw0 = 0.0f, dw1 = 0.0f;

    const size_t total = (size_t)B * H * seq_len;
    for (size_t idx = (size_t)blockIdx.x * 4 + wid; idx < total; idx += (size_t)gridDim.x * 4) {
        const int t = (int)(idx % seq_len);
        const size_t bh = idx / seq_len;
        const int h = (int)(bh % H);
        const int b = (int)(bh / H);

        const size_t in_pair = (((size_t)b * seq_len + t) * H + h) * 32 + lane;
        const size_t out_pair = idx * 32 + lane;

        const float2 xv = load_pair(proj_in, in_pair);
        const float2 dyv = load_pair(dout, out_pair);
        const float r = r_in[idx];

        float dxn0 = dyv.x, dxn1 = dyv.y;
        if (lane < rot_half) {
            const float c = cos_t[(size_t)t * 32 + lane];
            const float s = sin_t[(size_t)t * 32 + lane];
            dxn0 = dyv.x * c + dyv.y * s;
            dxn1 = -dyv.x * s + dyv.y * c;
        }
        const float dot = warp_sum(dxn0 * wv.x * xv.x + dxn1 * wv.y * xv.y);
        const float coeff = __shfl_sync(0xffffffff, dot, 0) * (r * r) * (1.0f / 64.0f);

        store_pair(dproj, in_pair, r * (dxn0 * wv.x - coeff * xv.x), r * (dxn1 * wv.y - coeff * xv.y));
        dw0 = fmaf(dxn0, xv.x * r, dw0);
        dw1 = fmaf(dxn1, xv.y * r, dw1);
    }

    __shared__ float s_dw[4][64];
    s_dw[wid][2 * lane] = dw0;
    s_dw[wid][2 * lane + 1] = dw1;
    __syncthreads();
    if (wid == 0) {
        const int c0 = 2 * lane;
        const int c1 = c0 + 1;
        partial_dw[(size_t)blockIdx.x * 64 + c0] = s_dw[0][c0] + s_dw[1][c0] + s_dw[2][c0] + s_dw[3][c0];
        partial_dw[(size_t)blockIdx.x * 64 + c1] = s_dw[0][c1] + s_dw[1][c1] + s_dw[2][c1] + s_dw[3][c1];
    }
}

std::vector<torch::Tensor> qk_norm_rope_fwd(
    torch::Tensor q_in, torch::Tensor k_in, torch::Tensor qw, torch::Tensor kw,
    torch::Tensor cos_in, torch::Tensor sin_in, int64_t rotary_dim, double eps, bool need_saved
) {
    auto qc = q_in.contiguous();
    auto kc = k_in.contiguous();
    auto qwf = qw.to(torch::kFloat32).contiguous();
    auto kwf = kw.to(torch::kFloat32).contiguous();
    const int64_t B = qc.size(0);
    const int64_t T = qc.size(1);
    const int64_t Hq = qc.size(2);
    const int64_t Hkv = kc.size(2);
    auto cosf = cos_in.to(torch::kFloat32).contiguous().view({T, 32});
    auto sinf = sin_in.to(torch::kFloat32).contiguous().view({T, 32});

    auto q_out = torch::empty({B, Hq, T, 64}, qc.options());
    auto k_out = torch::empty({B, Hkv, T, 64}, kc.options());
    auto qr = need_saved
        ? torch::empty({B * Hq * T}, qc.options().dtype(torch::kFloat32))
        : torch::empty({0}, qc.options().dtype(torch::kFloat32));
    auto kr = need_saved
        ? torch::empty({B * Hkv * T}, qc.options().dtype(torch::kFloat32))
        : torch::empty({0}, qc.options().dtype(torch::kFloat32));
    if (B * T == 0) return {q_out, k_out, qr, kr};

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    dim3 grid((int)((B * T + 3) / 4), (int)(Hq + Hkv));
    const int rot_half = (int)(rotary_dim / 2);
    float* qr_p = need_saved ? qr.data_ptr<float>() : nullptr;
    float* kr_p = need_saved ? kr.data_ptr<float>() : nullptr;

    if (qc.scalar_type() == torch::kBFloat16) {
        qk_norm_rope_fwd_d64_kernel<__nv_bfloat16><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(qc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(kc.data_ptr<at::BFloat16>()),
            qwf.data_ptr<float>(), kwf.data_ptr<float>(),
            cosf.data_ptr<float>(), sinf.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(q_out.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(k_out.data_ptr<at::BFloat16>()),
            qr_p, kr_p, (int)B, (int)T, (int)Hq, (int)Hkv, rot_half, (float)eps
        );
    } else {
        qk_norm_rope_fwd_d64_kernel<float><<<grid, 128, 0, stream>>>(
            qc.data_ptr<float>(), kc.data_ptr<float>(),
            qwf.data_ptr<float>(), kwf.data_ptr<float>(),
            cosf.data_ptr<float>(), sinf.data_ptr<float>(),
            q_out.data_ptr<float>(), k_out.data_ptr<float>(),
            qr_p, kr_p, (int)B, (int)T, (int)Hq, (int)Hkv, rot_half, (float)eps
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {q_out, k_out, qr, kr};
}

std::vector<torch::Tensor> qk_norm_rope_bwd(
    torch::Tensor q_in, torch::Tensor k_in, torch::Tensor qw, torch::Tensor kw,
    torch::Tensor cos_in, torch::Tensor sin_in, torch::Tensor qr, torch::Tensor kr,
    torch::Tensor dq_out, torch::Tensor dk_out, int64_t rotary_dim
) {
    auto qc = q_in.contiguous();
    auto kc = k_in.contiguous();
    auto qwf = qw.to(torch::kFloat32).contiguous();
    auto kwf = kw.to(torch::kFloat32).contiguous();
    auto qrc = qr.contiguous();
    auto krc = kr.contiguous();
    auto dqc = dq_out.contiguous();
    auto dkc = dk_out.contiguous();

    const int64_t B = qc.size(0);
    const int64_t T = qc.size(1);
    const int64_t Hq = qc.size(2);
    const int64_t Hkv = kc.size(2);
    auto cosf = cos_in.to(torch::kFloat32).contiguous().view({T, 32});
    auto sinf = sin_in.to(torch::kFloat32).contiguous().view({T, 32});

    auto dq = torch::empty_like(qc);
    auto dk = torch::empty_like(kc);
    if (B * T == 0) {
        return {
            dq, dk,
            torch::zeros({64}, qc.options().dtype(torch::kFloat32)),
            torch::zeros({64}, qc.options().dtype(torch::kFloat32)),
        };
    }
    auto dqw = torch::empty({64}, qc.options().dtype(torch::kFloat32));
    auto dkw = torch::empty({64}, qc.options().dtype(torch::kFloat32));

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int rot_half = (int)(rotary_dim / 2);
    const int Gq = (int)std::min<int64_t>((B * Hq * T + 3) / 4, PERSIST_BLOCKS);
    const int Gk = (int)std::min<int64_t>((B * Hkv * T + 3) / 4, PERSIST_BLOCKS);
    auto part_q = torch::empty({Gq, 64}, qc.options().dtype(torch::kFloat32));
    auto part_k = torch::empty({Gk, 64}, qc.options().dtype(torch::kFloat32));

    if (qc.scalar_type() == torch::kBFloat16) {
        head_norm_rope_bwd_d64_persist_kernel<__nv_bfloat16><<<Gq, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(qc.data_ptr<at::BFloat16>()),
            qwf.data_ptr<float>(), cosf.data_ptr<float>(), sinf.data_ptr<float>(),
            qrc.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(dqc.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(dq.data_ptr<at::BFloat16>()),
            part_q.data_ptr<float>(), (int)B, (int)T, (int)Hq, rot_half
        );
        head_norm_rope_bwd_d64_persist_kernel<__nv_bfloat16><<<Gk, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(kc.data_ptr<at::BFloat16>()),
            kwf.data_ptr<float>(), cosf.data_ptr<float>(), sinf.data_ptr<float>(),
            krc.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(dkc.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(dk.data_ptr<at::BFloat16>()),
            part_k.data_ptr<float>(), (int)B, (int)T, (int)Hkv, rot_half
        );
    } else {
        head_norm_rope_bwd_d64_persist_kernel<float><<<Gq, 128, 0, stream>>>(
            qc.data_ptr<float>(), qwf.data_ptr<float>(), cosf.data_ptr<float>(), sinf.data_ptr<float>(),
            qrc.data_ptr<float>(), dqc.data_ptr<float>(), dq.data_ptr<float>(),
            part_q.data_ptr<float>(), (int)B, (int)T, (int)Hq, rot_half
        );
        head_norm_rope_bwd_d64_persist_kernel<float><<<Gk, 128, 0, stream>>>(
            kc.data_ptr<float>(), kwf.data_ptr<float>(), cosf.data_ptr<float>(), sinf.data_ptr<float>(),
            krc.data_ptr<float>(), dkc.data_ptr<float>(), dk.data_ptr<float>(),
            part_k.data_ptr<float>(), (int)B, (int)T, (int)Hkv, rot_half
        );
    }
    launch_reduce_2d(part_q.data_ptr<float>(), dqw.data_ptr<float>(), Gq, 64, stream);
    launch_reduce_2d(part_k.data_ptr<float>(), dkw.data_ptr<float>(), Gk, 64, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dq, dk, dqw, dkw};
}

// ============================================================================
// Op 5: sidewinder_stage_rms_pair_cat (h_s = h + stage_vec, gate_in = cat(RMS(h_s), RMS(anchor)))
// ============================================================================

template <typename T>
__global__ void stage_rms_pair_cat_fwd_d512_kernel(
    const T* __restrict__ h,
    const float* __restrict__ stage_vec,
    const T* __restrict__ anchor,
    T* __restrict__ hs_out,
    T* __restrict__ gate_in,
    float* __restrict__ rh_out,
    float* __restrict__ ra_out,
    int N,
    float eps
) {
    // 1 warp per row, 8 warps = 256 threads/block, ZERO SMEM, ZERO __syncthreads()!
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + wid;
    if (row >= N) return;

    const size_t b64 = (size_t)row * 64;
    const size_t b128 = (size_t)row * 128;
    float h0[8], h1[8], s0[8], s1[8], a0[8], a1[8], hs0[8], hs1[8];
    load8(h, b64 + lane, h0);
    load8(h, b64 + 32 + lane, h1);
    load8(stage_vec, (size_t)lane, s0);
    load8(stage_vec, (size_t)(32 + lane), s1);
    load8(anchor, b64 + lane, a0);
    load8(anchor, b64 + 32 + lane, a1);

    float sq_h = 0.0f, sq_a = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        hs0[i] = round_as<T>(h0[i] + s0[i]);
        hs1[i] = round_as<T>(h1[i] + s1[i]);
        sq_h = fmaf(hs0[i], hs0[i], fmaf(hs1[i], hs1[i], sq_h));
        sq_a = fmaf(a0[i], a0[i], fmaf(a1[i], a1[i], sq_a));
    }
    const float rh = __shfl_sync(0xffffffff, rsqrtf(warp_sum(sq_h) * (1.0f / 512.0f) + eps), 0);
    const float ra = __shfl_sync(0xffffffff, rsqrtf(warp_sum(sq_a) * (1.0f / 512.0f) + eps), 0);
    if (lane == 0 && rh_out != nullptr) {
        rh_out[row] = rh;
        ra_out[row] = ra;
    }
    store8(hs_out, b64 + lane, hs0);
    store8(hs_out, b64 + 32 + lane, hs1);
    float u0[8], u1[8], v0[8], v1[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        u0[i] = hs0[i] * rh; u1[i] = hs1[i] * rh;
        v0[i] = a0[i] * ra;  v1[i] = a1[i] * ra;
    }
    store8(gate_in, b128 + lane, u0);
    store8(gate_in, b128 + 32 + lane, u1);
    store8(gate_in, b128 + 64 + lane, v0);
    store8(gate_in, b128 + 96 + lane, v1);
}

template <typename T>
__global__ void stage_rms_pair_cat_bwd_d512_persist_kernel(
    const T* __restrict__ hs,
    const T* __restrict__ anchor,
    const float* __restrict__ rh_in,
    const float* __restrict__ ra_in,
    const T* __restrict__ dhs_in,
    const T* __restrict__ dgate_in,
    T* __restrict__ dh_out,
    T* __restrict__ da_out,
    float* __restrict__ partial_dstage,
    int N
) {
    // 4 warps = 128 threads, 1 warp/row, ZERO __syncthreads() inside loop!
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    float ds0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float ds1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int row = blockIdx.x * 4 + wid; row < N; row += gridDim.x * 4) {
        const size_t b64 = (size_t)row * 64;
        const size_t b128 = (size_t)row * 128;
        float hs0[8], hs1[8], a0[8], a1[8], gh0[8], gh1[8], ga0[8], ga1[8], dhs0[8], dhs1[8];
        load8(hs, b64 + lane, hs0);
        load8(hs, b64 + 32 + lane, hs1);
        load8(anchor, b64 + lane, a0);
        load8(anchor, b64 + 32 + lane, a1);
        load8(dgate_in, b128 + lane, gh0);
        load8(dgate_in, b128 + 32 + lane, gh1);
        load8(dgate_in, b128 + 64 + lane, ga0);
        load8(dgate_in, b128 + 96 + lane, ga1);
        if (dhs_in != nullptr) {
            load8(dhs_in, b64 + lane, dhs0);
            load8(dhs_in, b64 + 32 + lane, dhs1);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) { dhs0[i] = 0.0f; dhs1[i] = 0.0f; }
        }
        float dot_h = 0.0f, dot_a = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            dot_h = fmaf(hs0[i], gh0[i], fmaf(hs1[i], gh1[i], dot_h));
            dot_a = fmaf(a0[i], ga0[i], fmaf(a1[i], ga1[i], dot_a));
        }
        const float rh = rh_in[row];
        const float ra = ra_in[row];
        const float ch = __shfl_sync(0xffffffff, warp_sum(dot_h), 0) * (rh * rh) * (1.0f / 512.0f);
        const float ca = __shfl_sync(0xffffffff, warp_sum(dot_a), 0) * (ra * ra) * (1.0f / 512.0f);
        float dh0[8], dh1[8], da0[8], da1[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            dh0[i] = dhs0[i] + rh * (gh0[i] - ch * hs0[i]);
            dh1[i] = dhs1[i] + rh * (gh1[i] - ch * hs1[i]);
            da0[i] = ra * (ga0[i] - ca * a0[i]);
            da1[i] = ra * (ga1[i] - ca * a1[i]);
            ds0[i] += dh0[i];
            ds1[i] += dh1[i];
        }
        store8(dh_out, b64 + lane, dh0);
        store8(dh_out, b64 + 32 + lane, dh1);
        store8(da_out, b64 + lane, da0);
        store8(da_out, b64 + 32 + lane, da1);
    }

    __shared__ float s_ds[4][512];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_ds[wid][lane * 8 + i] = ds0[i];
        s_ds[wid][(32 + lane) * 8 + i] = ds1[i];
    }
    __syncthreads();
    for (int col = threadIdx.x; col < 512; col += 128) {
        partial_dstage[(size_t)blockIdx.x * 512 + col] =
            s_ds[0][col] + s_ds[1][col] + s_ds[2][col] + s_ds[3][col];
    }
}

std::vector<torch::Tensor> stage_rms_pair_cat_fwd(
    torch::Tensor h, torch::Tensor stage_vec, torch::Tensor anchor, double eps, bool need_saved
) {
    auto hc = h.contiguous();
    auto svf = stage_vec.to(torch::kFloat32).contiguous();
    auto ac = anchor.contiguous();
    const int64_t N = hc.size(0);
    const int64_t D = hc.size(1);
    auto hs = torch::empty_like(hc);
    auto gate_in = torch::empty({N, 2 * D}, hc.options());
    auto rh = need_saved
        ? torch::empty({N}, hc.options().dtype(torch::kFloat32))
        : torch::empty({0}, hc.options().dtype(torch::kFloat32));
    auto ra = need_saved
        ? torch::empty({N}, hc.options().dtype(torch::kFloat32))
        : torch::empty({0}, hc.options().dtype(torch::kFloat32));
    if (N == 0) return {hs, gate_in, rh, ra};
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int blocks = (int)((N + 7) / 8);
    float* rh_p = need_saved ? rh.data_ptr<float>() : nullptr;
    float* ra_p = need_saved ? ra.data_ptr<float>() : nullptr;
    if (hc.scalar_type() == torch::kBFloat16) {
        stage_rms_pair_cat_fwd_d512_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(hc.data_ptr<at::BFloat16>()),
            svf.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(ac.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(hs.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(gate_in.data_ptr<at::BFloat16>()),
            rh_p, ra_p, (int)N, (float)eps
        );
    } else {
        stage_rms_pair_cat_fwd_d512_kernel<float><<<blocks, 256, 0, stream>>>(
            hc.data_ptr<float>(), svf.data_ptr<float>(), ac.data_ptr<float>(),
            hs.data_ptr<float>(), gate_in.data_ptr<float>(), rh_p, ra_p, (int)N, (float)eps
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {hs, gate_in, rh, ra};
}

std::vector<torch::Tensor> stage_rms_pair_cat_bwd(
    torch::Tensor hs, torch::Tensor anchor, torch::Tensor rh, torch::Tensor ra,
    torch::Tensor dhs, torch::Tensor dgate_in
) {
    auto hsc = hs.contiguous();
    auto ac = anchor.contiguous();
    auto rhc = rh.contiguous();
    auto rac = ra.contiguous();
    auto dgic = dgate_in.contiguous();
    const bool has_dhs = dhs.numel() > 0;
    auto dhsc = has_dhs ? dhs.contiguous() : dhs;

    const int64_t N = hsc.size(0);
    auto dh = torch::empty_like(hsc);
    auto da = torch::empty_like(ac);
    if (N == 0) return {dh, torch::zeros({512}, hsc.options().dtype(torch::kFloat32)), da};
    auto dstage = torch::empty({512}, hsc.options().dtype(torch::kFloat32));

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int G = (int)std::min<int64_t>((N + 3) / 4, PERSIST_BLOCKS);
    auto partials = torch::empty({G, 512}, hsc.options().dtype(torch::kFloat32));

    if (hsc.scalar_type() == torch::kBFloat16) {
        stage_rms_pair_cat_bwd_d512_persist_kernel<__nv_bfloat16><<<G, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(hsc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(ac.data_ptr<at::BFloat16>()),
            rhc.data_ptr<float>(), rac.data_ptr<float>(),
            has_dhs ? reinterpret_cast<const __nv_bfloat16*>(dhsc.data_ptr<at::BFloat16>()) : nullptr,
            reinterpret_cast<const __nv_bfloat16*>(dgic.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(dh.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(da.data_ptr<at::BFloat16>()),
            partials.data_ptr<float>(), (int)N
        );
    } else {
        stage_rms_pair_cat_bwd_d512_persist_kernel<float><<<G, 128, 0, stream>>>(
            hsc.data_ptr<float>(), ac.data_ptr<float>(), rhc.data_ptr<float>(), rac.data_ptr<float>(),
            has_dhs ? dhsc.data_ptr<float>() : nullptr, dgic.data_ptr<float>(),
            dh.data_ptr<float>(), da.data_ptr<float>(), partials.data_ptr<float>(), (int)N
        );
    }
    launch_reduce_2d(partials.data_ptr<float>(), dstage.data_ptr<float>(), G, 512, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dh, dstage, da};
}

// ============================================================================
// Op 6: sidewinder_sigmoid_blend (128-bit vectorized)
// ============================================================================

template <typename T>
__global__ void sigmoid_blend_fwd_vec8_kernel(
    const T* __restrict__ raw_g, const T* __restrict__ h, const T* __restrict__ anchor,
    T* __restrict__ out, size_t n8
) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n8) return;
    float gv[8], hv[8], av[8], ov[8];
    load8(raw_g, i, gv);
    load8(h, i, hv);
    load8(anchor, i, av);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float s = 1.0f / (1.0f + expf(-gv[k]));
        ov[k] = fmaf(s, av[k] - hv[k], hv[k]);
    }
    store8(out, i, ov);
}

template <typename T>
__global__ void sigmoid_blend_bwd_vec8_kernel(
    const T* __restrict__ raw_g, const T* __restrict__ h, const T* __restrict__ anchor,
    const T* __restrict__ dout, T* __restrict__ dg, T* __restrict__ dh, T* __restrict__ da, size_t n8
) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n8) return;
    float gv[8], hv[8], av[8], dv[8], dgv[8], dhv[8], dav[8];
    load8(raw_g, i, gv);
    load8(h, i, hv);
    load8(anchor, i, av);
    load8(dout, i, dv);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float s = 1.0f / (1.0f + expf(-gv[k]));
        dgv[k] = dv[k] * (av[k] - hv[k]) * s * (1.0f - s);
        dhv[k] = dv[k] * (1.0f - s);
        dav[k] = dv[k] * s;
    }
    store8(dg, i, dgv);
    store8(dh, i, dhv);
    store8(da, i, dav);
}

torch::Tensor sigmoid_blend_fwd(torch::Tensor raw_g, torch::Tensor h, torch::Tensor anchor) {
    auto gc = raw_g.contiguous();
    auto hc = h.contiguous();
    auto ac = anchor.contiguous();
    auto out = torch::empty_like(hc);
    const size_t n8 = (size_t)hc.numel() >> 3;
    if (n8 == 0) return out;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int blocks = (int)((n8 + 255) / 256);
    if (hc.scalar_type() == torch::kBFloat16) {
        sigmoid_blend_fwd_vec8_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(gc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(hc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(ac.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), n8);
    } else {
        sigmoid_blend_fwd_vec8_kernel<float><<<blocks, 256, 0, stream>>>(
            gc.data_ptr<float>(), hc.data_ptr<float>(), ac.data_ptr<float>(), out.data_ptr<float>(), n8);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::vector<torch::Tensor> sigmoid_blend_bwd(
    torch::Tensor raw_g, torch::Tensor h, torch::Tensor anchor, torch::Tensor dout
) {
    auto gc = raw_g.contiguous();
    auto hc = h.contiguous();
    auto ac = anchor.contiguous();
    auto dc = dout.contiguous();
    auto dg = torch::empty_like(gc);
    auto dh = torch::empty_like(hc);
    auto da = torch::empty_like(ac);
    const size_t n8 = (size_t)hc.numel() >> 3;
    if (n8 == 0) return {dg, dh, da};
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int blocks = (int)((n8 + 255) / 256);
    if (hc.scalar_type() == torch::kBFloat16) {
        sigmoid_blend_bwd_vec8_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(gc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(hc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(ac.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(dc.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(dg.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(dh.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(da.data_ptr<at::BFloat16>()), n8);
    } else {
        sigmoid_blend_bwd_vec8_kernel<float><<<blocks, 256, 0, stream>>>(
            gc.data_ptr<float>(), hc.data_ptr<float>(), ac.data_ptr<float>(), dc.data_ptr<float>(),
            dg.data_ptr<float>(), dh.data_ptr<float>(), da.data_ptr<float>(), n8);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dg, dh, da};
}

// ============================================================================
// Op 7: sidewinder_mlp_norm_delta_cat (z_m = RMSNorm(h, w), router_in = cat(z_m, RMS_free(h - anchor)))
// ============================================================================

template <typename T>
__global__ void mlp_norm_delta_cat_fwd_d512_kernel(
    const T* __restrict__ h,
    const T* __restrict__ anchor,
    const float* __restrict__ w,
    T* __restrict__ zm_out,
    T* __restrict__ router_in,
    float* __restrict__ rh_out,
    float* __restrict__ rd_out,
    int N,
    float eps
) {
    // 1 warp per row, 8 warps = 256 threads/block, ZERO SMEM, ZERO __syncthreads()!
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + wid;
    if (row >= N) return;

    const size_t b64 = (size_t)row * 64;
    const size_t b128 = (size_t)row * 128;
    float h0[8], h1[8], a0[8], a1[8], w0[8], w1[8], d0[8], d1[8];
    load8(h, b64 + lane, h0);
    load8(h, b64 + 32 + lane, h1);
    load8(anchor, b64 + lane, a0);
    load8(anchor, b64 + 32 + lane, a1);
    load8(w, (size_t)lane, w0);
    load8(w, (size_t)(32 + lane), w1);

    float sq_h = 0.0f, sq_d = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        d0[i] = round_as<T>(h0[i] - a0[i]);
        d1[i] = round_as<T>(h1[i] - a1[i]);
        sq_h = fmaf(h0[i], h0[i], fmaf(h1[i], h1[i], sq_h));
        sq_d = fmaf(d0[i], d0[i], fmaf(d1[i], d1[i], sq_d));
    }
    const float rh = __shfl_sync(0xffffffff, rsqrtf(warp_sum(sq_h) * (1.0f / 512.0f) + eps), 0);
    const float rd = __shfl_sync(0xffffffff, rsqrtf(warp_sum(sq_d) * (1.0f / 512.0f) + eps), 0);
    if (lane == 0 && rh_out != nullptr) {
        rh_out[row] = rh;
        rd_out[row] = rd;
    }
    float z0[8], z1[8], dl0[8], dl1[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        z0[i] = h0[i] * rh * w0[i]; z1[i] = h1[i] * rh * w1[i];
        dl0[i] = d0[i] * rd;        dl1[i] = d1[i] * rd;
    }
    store8(zm_out, b64 + lane, z0);
    store8(zm_out, b64 + 32 + lane, z1);
    store8(router_in, b128 + lane, z0);
    store8(router_in, b128 + 32 + lane, z1);
    store8(router_in, b128 + 64 + lane, dl0);
    store8(router_in, b128 + 96 + lane, dl1);
}

template <typename T>
__global__ void mlp_norm_delta_cat_bwd_d512_persist_kernel(
    const T* __restrict__ h,
    const T* __restrict__ anchor,
    const float* __restrict__ w,
    const float* __restrict__ rh_in,
    const float* __restrict__ rd_in,
    const T* __restrict__ dzm_in,
    const T* __restrict__ drouter_in,
    T* __restrict__ dh_out,
    T* __restrict__ da_out,
    float* __restrict__ partial_dw,
    int N
) {
    // 4 warps = 128 threads, 1 warp/row, ZERO __syncthreads() inside loop!
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    float w0[8], w1[8];
    load8(w, (size_t)lane, w0);
    load8(w, (size_t)(32 + lane), w1);
    float dw0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float dw1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int row = blockIdx.x * 4 + wid; row < N; row += gridDim.x * 4) {
        const size_t b64 = (size_t)row * 64;
        const size_t b128 = (size_t)row * 128;
        float h0[8], h1[8], a0[8], a1[8], d0[8], d1[8], gz0[8], gz1[8], gd0[8], gd1[8];
        load8(h, b64 + lane, h0);
        load8(h, b64 + 32 + lane, h1);
        load8(anchor, b64 + lane, a0);
        load8(anchor, b64 + 32 + lane, a1);
        if (drouter_in != nullptr) {
            load8(drouter_in, b128 + lane, gz0);
            load8(drouter_in, b128 + 32 + lane, gz1);
            load8(drouter_in, b128 + 64 + lane, gd0);
            load8(drouter_in, b128 + 96 + lane, gd1);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) { gz0[i] = gz1[i] = gd0[i] = gd1[i] = 0.0f; }
        }
        if (dzm_in != nullptr) {
            float dz0[8], dz1[8];
            load8(dzm_in, b64 + lane, dz0);
            load8(dzm_in, b64 + 32 + lane, dz1);
            #pragma unroll
            for (int i = 0; i < 8; ++i) { gz0[i] += dz0[i]; gz1[i] += dz1[i]; }
        }
        float dot_h = 0.0f, dot_d = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            d0[i] = round_as<T>(h0[i] - a0[i]);
            d1[i] = round_as<T>(h1[i] - a1[i]);
            dot_h = fmaf(gz0[i] * w0[i], h0[i], fmaf(gz1[i] * w1[i], h1[i], dot_h));
            dot_d = fmaf(gd0[i], d0[i], fmaf(gd1[i], d1[i], dot_d));
        }
        const float rh = rh_in[row];
        const float rd = rd_in[row];
        const float ch = __shfl_sync(0xffffffff, warp_sum(dot_h), 0) * (rh * rh) * (1.0f / 512.0f);
        const float cd = __shfl_sync(0xffffffff, warp_sum(dot_d), 0) * (rd * rd) * (1.0f / 512.0f);

        float dh0[8], dh1[8], da0[8], da1[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float dd0 = rd * (gd0[i] - cd * d0[i]);
            const float dd1 = rd * (gd1[i] - cd * d1[i]);
            dh0[i] = rh * (gz0[i] * w0[i] - ch * h0[i]) + dd0;
            dh1[i] = rh * (gz1[i] * w1[i] - ch * h1[i]) + dd1;
            da0[i] = -dd0;
            da1[i] = -dd1;
            dw0[i] = fmaf(gz0[i], h0[i] * rh, dw0[i]);
            dw1[i] = fmaf(gz1[i], h1[i] * rh, dw1[i]);
        }
        store8(dh_out, b64 + lane, dh0);
        store8(dh_out, b64 + 32 + lane, dh1);
        store8(da_out, b64 + lane, da0);
        store8(da_out, b64 + 32 + lane, da1);
    }

    __shared__ float s_dw[4][512];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_dw[wid][lane * 8 + i] = dw0[i];
        s_dw[wid][(32 + lane) * 8 + i] = dw1[i];
    }
    __syncthreads();
    for (int col = threadIdx.x; col < 512; col += 128) {
        partial_dw[(size_t)blockIdx.x * 512 + col] =
            s_dw[0][col] + s_dw[1][col] + s_dw[2][col] + s_dw[3][col];
    }
}

std::vector<torch::Tensor> mlp_norm_delta_cat_fwd(
    torch::Tensor h, torch::Tensor anchor, torch::Tensor norm_w, double eps, bool need_saved
) {
    auto hc = h.contiguous();
    auto ac = anchor.contiguous();
    auto wf = norm_w.to(torch::kFloat32).contiguous();
    const int64_t N = hc.size(0);
    auto zm = torch::empty_like(hc);
    auto router_in = torch::empty({N, 1024}, hc.options());
    auto rh = need_saved
        ? torch::empty({N}, hc.options().dtype(torch::kFloat32))
        : torch::empty({0}, hc.options().dtype(torch::kFloat32));
    auto rd = need_saved
        ? torch::empty({N}, hc.options().dtype(torch::kFloat32))
        : torch::empty({0}, hc.options().dtype(torch::kFloat32));
    if (N == 0) return {zm, router_in, rh, rd};
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int blocks = (int)((N + 7) / 8);
    float* rh_p = need_saved ? rh.data_ptr<float>() : nullptr;
    float* rd_p = need_saved ? rd.data_ptr<float>() : nullptr;
    if (hc.scalar_type() == torch::kBFloat16) {
        mlp_norm_delta_cat_fwd_d512_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(hc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(ac.data_ptr<at::BFloat16>()),
            wf.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(zm.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(router_in.data_ptr<at::BFloat16>()),
            rh_p, rd_p, (int)N, (float)eps
        );
    } else {
        mlp_norm_delta_cat_fwd_d512_kernel<float><<<blocks, 256, 0, stream>>>(
            hc.data_ptr<float>(), ac.data_ptr<float>(), wf.data_ptr<float>(),
            zm.data_ptr<float>(), router_in.data_ptr<float>(), rh_p, rd_p, (int)N, (float)eps
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {zm, router_in, rh, rd};
}

std::vector<torch::Tensor> mlp_norm_delta_cat_bwd(
    torch::Tensor h, torch::Tensor anchor, torch::Tensor norm_w,
    torch::Tensor rh, torch::Tensor rd, torch::Tensor dzm, torch::Tensor drouter_in
) {
    auto hc = h.contiguous();
    auto ac = anchor.contiguous();
    auto wf = norm_w.to(torch::kFloat32).contiguous();
    auto rhc = rh.contiguous();
    auto rdc = rd.contiguous();
    const bool has_dzm = dzm.numel() > 0;
    const bool has_dr = drouter_in.numel() > 0;
    auto dzmc = has_dzm ? dzm.contiguous() : dzm;
    auto drc = has_dr ? drouter_in.contiguous() : drouter_in;

    const int64_t N = hc.size(0);
    auto dh = torch::empty_like(hc);
    auto da = torch::empty_like(ac);
    if (N == 0) return {dh, da, torch::zeros({512}, hc.options().dtype(torch::kFloat32))};
    auto dw = torch::empty({512}, hc.options().dtype(torch::kFloat32));

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int G = (int)std::min<int64_t>((N + 3) / 4, PERSIST_BLOCKS);
    auto partials = torch::empty({G, 512}, hc.options().dtype(torch::kFloat32));

    if (hc.scalar_type() == torch::kBFloat16) {
        mlp_norm_delta_cat_bwd_d512_persist_kernel<__nv_bfloat16><<<G, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(hc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(ac.data_ptr<at::BFloat16>()),
            wf.data_ptr<float>(), rhc.data_ptr<float>(), rdc.data_ptr<float>(),
            has_dzm ? reinterpret_cast<const __nv_bfloat16*>(dzmc.data_ptr<at::BFloat16>()) : nullptr,
            has_dr ? reinterpret_cast<const __nv_bfloat16*>(drc.data_ptr<at::BFloat16>()) : nullptr,
            reinterpret_cast<__nv_bfloat16*>(dh.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(da.data_ptr<at::BFloat16>()),
            partials.data_ptr<float>(), (int)N
        );
    } else {
        mlp_norm_delta_cat_bwd_d512_persist_kernel<float><<<G, 128, 0, stream>>>(
            hc.data_ptr<float>(), ac.data_ptr<float>(), wf.data_ptr<float>(),
            rhc.data_ptr<float>(), rdc.data_ptr<float>(),
            has_dzm ? dzmc.data_ptr<float>() : nullptr,
            has_dr ? drc.data_ptr<float>() : nullptr,
            dh.data_ptr<float>(), da.data_ptr<float>(), partials.data_ptr<float>(), (int)N
        );
    }
    launch_reduce_2d(partials.data_ptr<float>(), dw.data_ptr<float>(), G, 512, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dh, da, dw};
}

// ============================================================================
// Op 8: sidewinder_moe_permute (Deterministic zero-atomic E<=32 counting sort + 128-bit gather)
// ============================================================================

constexpr int MOE_CHUNK = 64;  // 64 tokens = 128 slots per warp-block

__global__ void moe_count_blocks_kernel(
    const int64_t* __restrict__ idx, // [N, 2]
    int32_t* __restrict__ block_cnt, // [G, E]
    int N, int E
) {
    // 1 warp (32 lanes = 32 experts) per block of 64 tokens -> ZERO atomics!
    const int b = blockIdx.x;
    const int e = threadIdx.x;  // 0..31
    const int t0 = b * MOE_CHUNK;
    const int t1 = min(N, t0 + MOE_CHUNK);
    const int n_slots = (t1 - t0) * 2;
    __shared__ int32_t s_idx[MOE_CHUNK * 2];

    for (int i = e; i < n_slots; i += 32) {
        s_idx[i] = (int32_t)idx[(size_t)t0 * 2 + i];
    }
    __syncwarp();
    if (e < E) {
        int cnt = 0;
        for (int i = 0; i < n_slots; ++i) {
            cnt += (s_idx[i] == e);
        }
        block_cnt[b * E + e] = cnt;
    }
}

__global__ void moe_prefix_sum_kernel(
    int32_t* __restrict__ block_offs, // [G, E] in: counts, out: global start offset per (block, expert)
    int32_t* __restrict__ offs_out,   // [E] inclusive cumsum for F.grouped_mm
    int G, int E
) {
    // 1 warp (32 lanes = up to 32 experts)
    const int e = threadIdx.x;
    int total = 0;
    if (e < E) {
        for (int b = 0; b < G; ++b) {
            const int c = block_offs[b * E + e];
            block_offs[b * E + e] = total;
            total += c;
        }
    }
    // Inclusive warp prefix sum across experts 0..31
    int incl = total;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int v = __shfl_up_sync(0xffffffff, incl, off);
        if (e >= off) incl += v;
    }
    const int base = incl - total;
    if (e < E) {
        offs_out[e] = incl;
        for (int b = 0; b < G; ++b) {
            block_offs[b * E + e] += base;
        }
    }
}

__global__ void moe_assign_slots_kernel(
    const int64_t* __restrict__ idx,        // [N, 2]
    const int32_t* __restrict__ block_offs, // [G, E]
    int32_t* __restrict__ sorted_tok,       // [2*N]
    int32_t* __restrict__ tok_to_sorted,    // [N, 2]
    int N, int E
) {
    const int b = blockIdx.x;
    const int e = threadIdx.x;
    const int t0 = b * MOE_CHUNK;
    const int t1 = min(N, t0 + MOE_CHUNK);
    const int n_slots = (t1 - t0) * 2;
    __shared__ int32_t s_idx[MOE_CHUNK * 2];

    for (int i = e; i < n_slots; i += 32) {
        s_idx[i] = (int32_t)idx[(size_t)t0 * 2 + i];
    }
    __syncwarp();
    if (e < E) {
        int cur = block_offs[b * E + e];
        for (int i = 0; i < n_slots; ++i) {
            if (s_idx[i] == e) {
                sorted_tok[cur] = t0 + (i >> 1);
                tok_to_sorted[(size_t)t0 * 2 + i] = cur;
                ++cur;
            }
        }
    }
}

template <typename T>
__global__ void moe_gather_d512_kernel(
    const T* __restrict__ z,              // [N, 512]
    const int32_t* __restrict__ sorted_tok, // [2*N]
    T* __restrict__ sorted_z,             // [2*N, 512]
    int M
) {
    const int sub = threadIdx.x >> 6;
    const int t64 = threadIdx.x & 63;
    const int p = blockIdx.x * 4 + sub;
    if (p >= M) return;
    const int tok = sorted_tok[p];
    float v[8];
    load8(z, (size_t)tok * 64 + t64, v);
    store8(sorted_z, (size_t)p * 64 + t64, v);
}

template <typename T>
__global__ void moe_permute_bwd_d512_kernel(
    const T* __restrict__ dsorted_z,        // [2*N, 512]
    const int32_t* __restrict__ tok_to_sorted, // [N, 2]
    T* __restrict__ dz,                     // [N, 512]
    int N
) {
    const int sub = threadIdx.x >> 6;
    const int t64 = threadIdx.x & 63;
    const int n = blockIdx.x * 4 + sub;
    if (n >= N) return;
    const int p0 = tok_to_sorted[(size_t)n * 2];
    const int p1 = tok_to_sorted[(size_t)n * 2 + 1];
    float a[8], b[8], o[8];
    load8(dsorted_z, (size_t)p0 * 64 + t64, a);
    load8(dsorted_z, (size_t)p1 * 64 + t64, b);
    #pragma unroll
    for (int i = 0; i < 8; ++i) o[i] = a[i] + b[i];
    store8(dz, (size_t)n * 64 + t64, o);
}

std::vector<torch::Tensor> moe_permute_fwd(torch::Tensor z, torch::Tensor idx, int64_t n_experts) {
    auto zc = z.contiguous();
    auto idxc = idx.to(torch::kInt64).contiguous();
    const int64_t N = zc.size(0);
    const int64_t D = zc.size(1);
    const int64_t M = 2 * N;
    auto i32 = zc.options().dtype(torch::kInt32);
    auto sorted_z = torch::empty({M, D}, zc.options());
    auto offs = torch::zeros({n_experts}, i32);
    auto sorted_tok = torch::empty({M}, i32);
    auto tok_to_sorted = torch::empty({N, 2}, i32);
    if (N == 0) return {sorted_z, offs, sorted_tok, tok_to_sorted};

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int G = (int)((N + MOE_CHUNK - 1) / MOE_CHUNK);
    auto block_offs = torch::empty({G, n_experts}, i32);

    moe_count_blocks_kernel<<<G, 32, 0, stream>>>(
        idxc.data_ptr<int64_t>(), block_offs.data_ptr<int32_t>(), (int)N, (int)n_experts);
    moe_prefix_sum_kernel<<<1, 32, 0, stream>>>(
        block_offs.data_ptr<int32_t>(), offs.data_ptr<int32_t>(), G, (int)n_experts);
    moe_assign_slots_kernel<<<G, 32, 0, stream>>>(
        idxc.data_ptr<int64_t>(), block_offs.data_ptr<int32_t>(),
        sorted_tok.data_ptr<int32_t>(), tok_to_sorted.data_ptr<int32_t>(), (int)N, (int)n_experts);

    const int gblocks = (int)((M + 3) / 4);
    if (zc.scalar_type() == torch::kBFloat16) {
        moe_gather_d512_kernel<__nv_bfloat16><<<gblocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(zc.data_ptr<at::BFloat16>()),
            sorted_tok.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(sorted_z.data_ptr<at::BFloat16>()), (int)M);
    } else {
        moe_gather_d512_kernel<float><<<gblocks, 256, 0, stream>>>(
            zc.data_ptr<float>(), sorted_tok.data_ptr<int32_t>(), sorted_z.data_ptr<float>(), (int)M);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {sorted_z, offs, sorted_tok, tok_to_sorted};
}

torch::Tensor moe_permute_bwd(torch::Tensor dsorted_z, torch::Tensor tok_to_sorted) {
    auto dsc = dsorted_z.contiguous();
    auto t2s = tok_to_sorted.contiguous();
    const int64_t N = t2s.size(0);
    const int64_t D = dsc.size(1);
    auto dz = torch::empty({N, D}, dsc.options());
    if (N == 0) return dz;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int blocks = (int)((N + 3) / 4);
    if (dsc.scalar_type() == torch::kBFloat16) {
        moe_permute_bwd_d512_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(dsc.data_ptr<at::BFloat16>()),
            t2s.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(dz.data_ptr<at::BFloat16>()), (int)N);
    } else {
        moe_permute_bwd_d512_kernel<float><<<blocks, 256, 0, stream>>>(
            dsc.data_ptr<float>(), t2s.data_ptr<int32_t>(), dz.data_ptr<float>(), (int)N);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return dz;
}

// ============================================================================
// Op 9: sidewinder_moe_unpermute_add (h + y_shared + w0*out[p0] + w1*out[p1])
// ============================================================================

template <typename T>
__global__ void moe_unpermute_add_fwd_d512_kernel(
    const T* __restrict__ sorted_out,
    const float* __restrict__ weights,
    const int32_t* __restrict__ tok_to_sorted,
    const T* __restrict__ h_resid,
    const T* __restrict__ y_shared,
    T* __restrict__ out,
    int N
) {
    const int sub = threadIdx.x >> 6;
    const int t64 = threadIdx.x & 63;
    const int n = blockIdx.x * 4 + sub;
    if (n >= N) return;
    const int p0 = tok_to_sorted[(size_t)n * 2];
    const int p1 = tok_to_sorted[(size_t)n * 2 + 1];
    const float w0 = weights[(size_t)n * 2];
    const float w1 = weights[(size_t)n * 2 + 1];

    float a[8], b[8], hv[8], sv[8], ov[8];
    load8(sorted_out, (size_t)p0 * 64 + t64, a);
    load8(sorted_out, (size_t)p1 * 64 + t64, b);
    load8(h_resid, (size_t)n * 64 + t64, hv);
    load8(y_shared, (size_t)n * 64 + t64, sv);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        ov[i] = hv[i] + sv[i] + round_as<T>(fmaf(w0, a[i], w1 * b[i]));
    }
    store8(out, (size_t)n * 64 + t64, ov);
}

template <typename T>
__global__ void moe_unpermute_add_bwd_d512_kernel(
    const T* __restrict__ sorted_out,
    const float* __restrict__ weights,
    const int32_t* __restrict__ tok_to_sorted,
    const T* __restrict__ dy,
    T* __restrict__ dsorted_out,
    float* __restrict__ dweights,
    int N
) {
    // 1 warp per row, 8 warps = 256 threads/block, ZERO SMEM, ZERO __syncthreads()!
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + wid;
    if (n >= N) return;

    const int p0 = tok_to_sorted[(size_t)n * 2];
    const int p1 = tok_to_sorted[(size_t)n * 2 + 1];
    const float w0 = weights[(size_t)n * 2];
    const float w1 = weights[(size_t)n * 2 + 1];

    float a0[8], a1[8], b0[8], b1[8], dy0[8], dy1[8], da0[8], da1[8], db0[8], db1[8];
    load8(sorted_out, (size_t)p0 * 64 + lane, a0);
    load8(sorted_out, (size_t)p0 * 64 + 32 + lane, a1);
    load8(sorted_out, (size_t)p1 * 64 + lane, b0);
    load8(sorted_out, (size_t)p1 * 64 + 32 + lane, b1);
    load8(dy, (size_t)n * 64 + lane, dy0);
    load8(dy, (size_t)n * 64 + 32 + lane, dy1);

    float dot0 = 0.0f, dot1 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        dot0 = fmaf(dy0[i], a0[i], fmaf(dy1[i], a1[i], dot0));
        dot1 = fmaf(dy0[i], b0[i], fmaf(dy1[i], b1[i], dot1));
        da0[i] = dy0[i] * w0; da1[i] = dy1[i] * w0;
        db0[i] = dy0[i] * w1; db1[i] = dy1[i] * w1;
    }
    store8(dsorted_out, (size_t)p0 * 64 + lane, da0);
    store8(dsorted_out, (size_t)p0 * 64 + 32 + lane, da1);
    store8(dsorted_out, (size_t)p1 * 64 + lane, db0);
    store8(dsorted_out, (size_t)p1 * 64 + 32 + lane, db1);

    dot0 = warp_sum(dot0);
    dot1 = warp_sum(dot1);
    if (lane == 0) {
        dweights[(size_t)n * 2] = dot0;
        dweights[(size_t)n * 2 + 1] = dot1;
    }
}

torch::Tensor moe_unpermute_add_fwd(
    torch::Tensor sorted_out, torch::Tensor weights, torch::Tensor tok_to_sorted,
    torch::Tensor h_resid, torch::Tensor y_shared
) {
    auto soc = sorted_out.contiguous();
    auto wf = weights.to(torch::kFloat32).contiguous();
    auto t2s = tok_to_sorted.contiguous();
    auto hc = h_resid.contiguous();
    auto sc = y_shared.contiguous();
    const int64_t N = hc.size(0);
    auto out = torch::empty_like(hc);
    if (N == 0) return out;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int blocks = (int)((N + 3) / 4);
    if (hc.scalar_type() == torch::kBFloat16) {
        moe_unpermute_add_fwd_d512_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(soc.data_ptr<at::BFloat16>()),
            wf.data_ptr<float>(), t2s.data_ptr<int32_t>(),
            reinterpret_cast<const __nv_bfloat16*>(hc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(sc.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), (int)N);
    } else {
        moe_unpermute_add_fwd_d512_kernel<float><<<blocks, 256, 0, stream>>>(
            soc.data_ptr<float>(), wf.data_ptr<float>(), t2s.data_ptr<int32_t>(),
            hc.data_ptr<float>(), sc.data_ptr<float>(), out.data_ptr<float>(), (int)N);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::vector<torch::Tensor> moe_unpermute_add_bwd(
    torch::Tensor sorted_out, torch::Tensor weights, torch::Tensor tok_to_sorted, torch::Tensor dy
) {
    auto soc = sorted_out.contiguous();
    auto wf = weights.to(torch::kFloat32).contiguous();
    auto t2s = tok_to_sorted.contiguous();
    auto dyc = dy.contiguous();
    const int64_t N = t2s.size(0);
    auto dso = torch::empty_like(soc);
    auto dw = torch::empty({N, 2}, soc.options().dtype(torch::kFloat32));
    if (N == 0) return {dso, dw};
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int blocks = (int)((N + 7) / 8);
    if (soc.scalar_type() == torch::kBFloat16) {
        moe_unpermute_add_bwd_d512_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(soc.data_ptr<at::BFloat16>()),
            wf.data_ptr<float>(), t2s.data_ptr<int32_t>(),
            reinterpret_cast<const __nv_bfloat16*>(dyc.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(dso.data_ptr<at::BFloat16>()),
            dw.data_ptr<float>(), (int)N);
    } else {
        moe_unpermute_add_bwd_d512_kernel<float><<<blocks, 256, 0, stream>>>(
            soc.data_ptr<float>(), wf.data_ptr<float>(), t2s.data_ptr<int32_t>(),
            dyc.data_ptr<float>(), dso.data_ptr<float>(), dw.data_ptr<float>(), (int)N);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dso, dw};
}

// ============================================================================
// Op 10: sidewinder_dual_ce_kl_loss (Online-softmax CE(z1,y) + T^2*KL(p4||p1) + analytic dz1)
// ============================================================================

__device__ __forceinline__ void online_merge(float& m, float& s, float mb, float sb) {
    if (mb == -INFINITY) return;
    if (m == -INFINITY) { m = mb; s = sb; return; }
    if (mb > m) {
        s = s * expf(m - mb) + sb;
        m = mb;
    } else {
        s = s + sb * expf(mb - m);
    }
}

__device__ __forceinline__ void online_add(float& m, float& s, float x) {
    if (x > m) {
        s = (m == -INFINITY) ? 1.0f : (s * expf(m - x) + 1.0f);
        m = x;
    } else {
        s += expf(x - m);
    }
}

__device__ __forceinline__ void warp_online_reduce(float& m, float& s) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float mb = __shfl_down_sync(0xffffffff, m, off);
        const float sb = __shfl_down_sync(0xffffffff, s, off);
        online_merge(m, s, mb, sb);
    }
}

__device__ __forceinline__ void warp_argmax_reduce(float& v, int& idx) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float vb = __shfl_down_sync(0xffffffff, v, off);
        const int ib = __shfl_down_sync(0xffffffff, idx, off);
        if (vb > v || (vb == v && ib < idx)) {
            v = vb;
            idx = ib;
        }
    }
}

template <typename T>
__global__ void dual_ce_kl_row_kernel(
    const T* __restrict__ z1,         // [N, V]
    const T* __restrict__ z4,         // [N, V]
    const int64_t* __restrict__ tgts, // [N]
    const float* __restrict__ tok_w,  // [N]
    T* __restrict__ dz1,              // [N, V] or nullptr
    float* __restrict__ row_ce,       // [N]
    float* __restrict__ row_kl,       // [N]
    float* __restrict__ row_agree,    // [N]
    float* __restrict__ row_active,   // [N]
    int V,
    float inv_denom,
    float w_s1,
    float w_kl,
    float kl_temp
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const float wi = tok_w[row];
    const int64_t tgt = tgts[row];
    const bool valid = (wi > 0.0f) && (tgt >= 0) && (tgt < V);

    if (!valid) {
        if (dz1 != nullptr) {
            const size_t base = (size_t)row * V;
            if ((V & 7) == 0) {
                const float zeros[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                const int V8 = V >> 3;
                for (int v8 = tid; v8 < V8; v8 += blockDim.x) {
                    store8(dz1, (size_t)row * V8 + v8, zeros);
                }
            } else {
                for (int v = tid; v < V; v += blockDim.x) write_elem(dz1, base + v, 0.0f);
            }
        }
        if (tid == 0) {
            row_ce[row] = 0.0f;
            row_kl[row] = 0.0f;
            row_agree[row] = 0.0f;
            row_active[row] = 0.0f;
        }
        return;
    }

    const float inv_T = 1.0f / kl_temp;
    const float scale = wi * inv_denom;
    const size_t base = (size_t)row * V;

    float m1 = -INFINITY, s1 = 0.0f;
    float m1t = -INFINITY, s1t = 0.0f;
    float m4t = -INFINITY, s4t = 0.0f;
    float best1 = -INFINITY; int arg1 = V;
    float best4 = -INFINITY; int arg4 = V;

    if ((V & 7) == 0) {
        const int V8 = V >> 3;
        for (int v8 = tid; v8 < V8; v8 += blockDim.x) {
            float x1[8], x4[8];
            load8(z1, (size_t)row * V8 + v8, x1);
            load8(z4, (size_t)row * V8 + v8, x4);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int v = v8 * 8 + k;
                const float a1 = x1[k];
                const float a4 = x4[k];
                if (a1 > best1 || (a1 == best1 && v < arg1)) { best1 = a1; arg1 = v; }
                if (a4 > best4 || (a4 == best4 && v < arg4)) { best4 = a4; arg4 = v; }
                online_add(m1, s1, a1);
                online_add(m1t, s1t, a1 * inv_T);
                online_add(m4t, s4t, a4 * inv_T);
            }
        }
    } else {
        for (int v = tid; v < V; v += blockDim.x) {
            const float a1 = read_elem(z1, base + v);
            const float a4 = read_elem(z4, base + v);
            if (a1 > best1 || (a1 == best1 && v < arg1)) { best1 = a1; arg1 = v; }
            if (a4 > best4 || (a4 == best4 && v < arg4)) { best4 = a4; arg4 = v; }
            online_add(m1, s1, a1);
            online_add(m1t, s1t, a1 * inv_T);
            online_add(m4t, s4t, a4 * inv_T);
        }
    }

    warp_online_reduce(m1, s1);
    warp_online_reduce(m1t, s1t);
    warp_online_reduce(m4t, s4t);
    warp_argmax_reduce(best1, arg1);
    warp_argmax_reduce(best4, arg4);

    __shared__ float sm_m1[8], sm_s1[8], sm_m1t[8], sm_s1t[8], sm_m4t[8], sm_s4t[8];
    __shared__ float sm_b1[8], sm_b4[8];
    __shared__ int sm_a1[8], sm_a4[8];
    __shared__ float sm_lse[3];
    __shared__ float sm_warp[8];

    if (lane == 0) {
        sm_m1[wid] = m1; sm_s1[wid] = s1;
        sm_m1t[wid] = m1t; sm_s1t[wid] = s1t;
        sm_m4t[wid] = m4t; sm_s4t[wid] = s4t;
        sm_b1[wid] = best1; sm_a1[wid] = arg1;
        sm_b4[wid] = best4; sm_a4[wid] = arg4;
    }
    __syncthreads();

    if (wid == 0) {
        float fm1 = (lane < 8) ? sm_m1[lane] : -INFINITY;
        float fs1 = (lane < 8) ? sm_s1[lane] : 0.0f;
        float fm1t = (lane < 8) ? sm_m1t[lane] : -INFINITY;
        float fs1t = (lane < 8) ? sm_s1t[lane] : 0.0f;
        float fm4t = (lane < 8) ? sm_m4t[lane] : -INFINITY;
        float fs4t = (lane < 8) ? sm_s4t[lane] : 0.0f;
        float fb1 = (lane < 8) ? sm_b1[lane] : -INFINITY;
        int fa1 = (lane < 8) ? sm_a1[lane] : V;
        float fb4 = (lane < 8) ? sm_b4[lane] : -INFINITY;
        int fa4 = (lane < 8) ? sm_a4[lane] : V;

        warp_online_reduce(fm1, fs1);
        warp_online_reduce(fm1t, fs1t);
        warp_online_reduce(fm4t, fs4t);
        warp_argmax_reduce(fb1, fa1);
        warp_argmax_reduce(fb4, fa4);

        if (lane == 0) {
            const float lse1 = fm1 + logf(fs1);
            sm_lse[0] = lse1;
            sm_lse[1] = fm1t + logf(fs1t);
            sm_lse[2] = fm4t + logf(fs4t);
            const float z1_y = read_elem(z1, base + tgt);
            row_ce[row] = scale * (lse1 - z1_y);
            row_agree[row] = (fa1 == fa4) ? 1.0f : 0.0f;
            row_active[row] = 1.0f;
        }
    }
    __syncthreads();

    const float lse1 = sm_lse[0];
    const float lse1t = sm_lse[1];
    const float lse4t = sm_lse[2];
    const float c_ce = scale * w_s1;
    const float c_kl = scale * w_kl * kl_temp;
    float kl_acc = 0.0f;

    if ((V & 7) == 0) {
        const int V8 = V >> 3;
        for (int v8 = tid; v8 < V8; v8 += blockDim.x) {
            float x1[8], x4[8], g[8];
            load8(z1, (size_t)row * V8 + v8, x1);
            load8(z4, (size_t)row * V8 + v8, x4);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int v = v8 * 8 + k;
                const float lp1t = x1[k] * inv_T - lse1t;
                const float lp4t = x4[k] * inv_T - lse4t;
                const float p4t = expf(lp4t);
                kl_acc = fmaf(p4t, lp4t - lp1t, kl_acc);
                if (dz1 != nullptr) {
                    const float p1 = expf(x1[k] - lse1);
                    const float p1t = expf(lp1t);
                    const float one_hot = (v == (int)tgt) ? 1.0f : 0.0f;
                    g[k] = c_ce * (p1 - one_hot) + c_kl * (p1t - p4t);
                }
            }
            if (dz1 != nullptr) store8(dz1, (size_t)row * V8 + v8, g);
        }
    } else {
        for (int v = tid; v < V; v += blockDim.x) {
            const float a1 = read_elem(z1, base + v);
            const float a4 = read_elem(z4, base + v);
            const float lp1t = a1 * inv_T - lse1t;
            const float lp4t = a4 * inv_T - lse4t;
            const float p4t = expf(lp4t);
            kl_acc = fmaf(p4t, lp4t - lp1t, kl_acc);
            if (dz1 != nullptr) {
                const float p1 = expf(a1 - lse1);
                const float p1t = expf(lp1t);
                const float one_hot = (v == (int)tgt) ? 1.0f : 0.0f;
                write_elem(dz1, base + v, c_ce * (p1 - one_hot) + c_kl * (p1t - p4t));
            }
        }
    }

    const float kl_row = block_sum<8>(kl_acc, sm_warp);
    if (tid == 0) row_kl[row] = scale * kl_row;
}

__global__ void dual_ce_kl_reduce_kernel(
    const float* __restrict__ row_ce,
    const float* __restrict__ row_kl,
    const float* __restrict__ row_agree,
    const float* __restrict__ row_active,
    float* __restrict__ loss_out,
    float* __restrict__ ce_out,
    float* __restrict__ kl_out,
    float* __restrict__ agree_out,
    int N,
    float w_s1,
    float w_kl_t2
) {
    __shared__ float s_ce[8], s_kl[8], s_ag[8], s_ac[8];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    float ce = 0.f, kl = 0.f, ag = 0.f, ac = 0.f;
    for (int i = tid; i < N; i += blockDim.x) {
        ce += row_ce[i];
        kl += row_kl[i];
        ag += row_agree[i];
        ac += row_active[i];
    }
    ce = warp_sum(ce); kl = warp_sum(kl); ag = warp_sum(ag); ac = warp_sum(ac);
    if (lane == 0) { s_ce[wid] = ce; s_kl[wid] = kl; s_ag[wid] = ag; s_ac[wid] = ac; }
    __syncthreads();
    if (wid == 0) {
        float tce = warp_sum((lane < 8) ? s_ce[lane] : 0.f);
        float tkl = warp_sum((lane < 8) ? s_kl[lane] : 0.f);
        float tag = warp_sum((lane < 8) ? s_ag[lane] : 0.f);
        float tac = warp_sum((lane < 8) ? s_ac[lane] : 0.f);
        if (lane == 0) {
            ce_out[0] = tce;
            kl_out[0] = tkl;
            loss_out[0] = w_s1 * tce + w_kl_t2 * tkl;
            agree_out[0] = (tac > 0.0f) ? (tag / tac) : 1.0f;
        }
    }
}

template <typename T>
__global__ void scale_tensor_by_scalar_vec8_kernel(
    const T* __restrict__ src, const float* __restrict__ scalar_ptr, T* __restrict__ dst, size_t n8
) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n8) return;
    const float sc = scalar_ptr[0];
    float v[8];
    load8(src, i, v);
    #pragma unroll
    for (int k = 0; k < 8; ++k) v[k] *= sc;
    store8(dst, i, v);
}

template <typename T>
__global__ void scale_tensor_by_scalar_elem_kernel(
    const T* __restrict__ src, const float* __restrict__ scalar_ptr, T* __restrict__ dst, size_t n
) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    write_elem(dst, i, read_elem(src, i) * scalar_ptr[0]);
}

std::vector<torch::Tensor> dual_ce_kl_fwd(
    torch::Tensor z1, torch::Tensor z4, torch::Tensor targets, torch::Tensor token_weights,
    double weight_denom, double w_stage1, double w_kl, double kl_temp, bool need_grad
) {
    auto z1c = z1.contiguous();
    auto z4c = z4.contiguous();
    auto tc = targets.to(torch::kInt64).contiguous();
    auto wc = token_weights.to(torch::kFloat32).contiguous();
    const int64_t N = z1c.size(0);
    const int64_t V = z1c.size(1);

    auto f32 = z1c.options().dtype(torch::kFloat32);
    auto loss = torch::zeros({}, f32);
    auto ce1 = torch::zeros({}, f32);
    auto kl = torch::zeros({}, f32);
    auto agree = torch::ones({}, f32);
    auto dz1 = need_grad ? torch::empty_like(z1c) : torch::empty({0}, z1c.options());
    if (N == 0 || V == 0) return {loss, ce1, kl, agree, dz1};

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto ws = torch::empty({4 * N}, f32);
    float* r_ce = ws.data_ptr<float>();
    float* r_kl = r_ce + N;
    float* r_ag = r_kl + N;
    float* r_ac = r_ag + N;
    const float inv_denom = 1.0f / std::max((float)weight_denom, 1e-6f);

    if (z1c.scalar_type() == torch::kBFloat16) {
        dual_ce_kl_row_kernel<__nv_bfloat16><<<(int)N, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(z1c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(z4c.data_ptr<at::BFloat16>()),
            tc.data_ptr<int64_t>(), wc.data_ptr<float>(),
            need_grad ? reinterpret_cast<__nv_bfloat16*>(dz1.data_ptr<at::BFloat16>()) : nullptr,
            r_ce, r_kl, r_ag, r_ac, (int)V, inv_denom, (float)w_stage1, (float)w_kl, (float)kl_temp
        );
    } else {
        dual_ce_kl_row_kernel<float><<<(int)N, 256, 0, stream>>>(
            z1c.data_ptr<float>(), z4c.data_ptr<float>(),
            tc.data_ptr<int64_t>(), wc.data_ptr<float>(),
            need_grad ? dz1.data_ptr<float>() : nullptr,
            r_ce, r_kl, r_ag, r_ac, (int)V, inv_denom, (float)w_stage1, (float)w_kl, (float)kl_temp
        );
    }
    dual_ce_kl_reduce_kernel<<<1, 256, 0, stream>>>(
        r_ce, r_kl, r_ag, r_ac,
        loss.data_ptr<float>(), ce1.data_ptr<float>(), kl.data_ptr<float>(), agree.data_ptr<float>(),
        (int)N, (float)w_stage1, (float)(w_kl * kl_temp * kl_temp)
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {loss, ce1, kl, agree, dz1};
}

torch::Tensor dual_ce_kl_bwd(torch::Tensor saved_dz1, torch::Tensor dloss) {
    auto dzc = saved_dz1.contiguous();
    auto dl = dloss.to(torch::kFloat32).contiguous();
    auto out = torch::empty_like(dzc);
    const size_t n = (size_t)dzc.numel();
    if (n == 0) return out;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if ((n & 7) == 0) {
        const size_t n8 = n >> 3;
        const int blocks = (int)((n8 + 255) / 256);
        if (dzc.scalar_type() == torch::kBFloat16) {
            scale_tensor_by_scalar_vec8_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(dzc.data_ptr<at::BFloat16>()),
                dl.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), n8);
        } else {
            scale_tensor_by_scalar_vec8_kernel<float><<<blocks, 256, 0, stream>>>(
                dzc.data_ptr<float>(), dl.data_ptr<float>(), out.data_ptr<float>(), n8);
        }
    } else {
        const int blocks = (int)((n + 255) / 256);
        if (dzc.scalar_type() == torch::kBFloat16) {
            scale_tensor_by_scalar_elem_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(dzc.data_ptr<at::BFloat16>()),
                dl.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), n);
        } else {
            scale_tensor_by_scalar_elem_kernel<float><<<blocks, 256, 0, stream>>>(
                dzc.data_ptr<float>(), dl.data_ptr<float>(), out.data_ptr<float>(), n);
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

// ============================================================================
// Op 11: sidewinder_wavefront_sync_anchor_decode (M<=4, D=512, B=64; 100% bit-exact M=4 == M=1)
//   1-wave 64-CTA kernel on >=64 SMs (loads w_down/w_up ONCE across M<=4 rows!) + M-CTA fallback
// ============================================================================

template <typename TA, typename TW>
__global__ void wf_sync_anchor_decode_kernel(
    const TA* __restrict__ h_pack,
    const TA* __restrict__ anchor_pack,
    const TW* __restrict__ e_stage,
    const TW* __restrict__ w_down,  // [64, 1024]
    const TW* __restrict__ w_up,    // [512, 64]
    Vec1D b_up,                     // [512]
    TA* __restrict__ out,
    int s0, int s1, int s2, int s3,
    float eps
) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;  // 0..255
    const int wid = tid >> 5;     // 0..7
    const int lane = tid & 31;
    const int st = (r == 0) ? s0 : (r == 1) ? s1 : (r == 2) ? s2 : s3;

    __shared__ float s_xs[512];
    __shared__ float s_in[1024];
    __shared__ float s_mid[64];
    __shared__ float s_warp[8];

    float sq_x = 0.0f, sq_a = 0.0f;
    for (int i = tid; i < 512; i += 256) {
        const float xs = round_as<TA>(read_elem(h_pack, (size_t)r * 512 + i) + read_elem(e_stage, (size_t)st * 512 + i));
        const float an = read_elem(anchor_pack, (size_t)r * 512 + i);
        s_xs[i] = xs;
        s_in[i] = xs;
        s_in[512 + i] = an;
        sq_x = fmaf(xs, xs, sq_x);
        sq_a = fmaf(an, an, sq_a);
    }
    const float rx = rsqrtf(block_sum<8>(sq_x, s_warp) * (1.0f / 512.0f) + eps);
    const float ra = rsqrtf(block_sum<8>(sq_a, s_warp) * (1.0f / 512.0f) + eps);
    for (int i = tid; i < 512; i += 256) {
        s_in[i] = round_as<TA>(s_in[i] * rx);
        s_in[512 + i] = round_as<TA>(s_in[512 + i] * ra);
    }
    __syncthreads();

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int row = wid * 8 + k;
        const size_t w_base = (size_t)row * 128;  // 1024 / 8 = 128 vec8
        float acc = 0.0f;
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int v8 = lane + step * 32;
            float wv[8];
            load8(w_down, w_base + v8, wv);
            const float* xp = s_in + v8 * 8;
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc = fmaf(wv[j], xp[j], acc);
        }
        acc = warp_sum(acc);
        if (lane == 0) {
            const float act = acc / (1.0f + expf(-acc));
            s_mid[row] = round_as<TA>(act);
        }
    }
    __syncthreads();

    const int half_id = tid >> 4;
    const int hlane = tid & 15;
    for (int p = 0; p < 32; ++p) {
        const int col = p * 16 + half_id;
        const size_t w_off = (size_t)col * 64 + hlane * 4;
        float acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc = fmaf(read_elem(w_up, w_off + j), s_mid[hlane * 4 + j], acc);
        }
        acc = half_warp_sum(acc);
        if (hlane == 0) {
            const float g = 1.0f / (1.0f + expf(-(acc + b_up[col])));
            const float xs = s_xs[col];
            const float an = read_elem(anchor_pack, (size_t)r * 512 + col);
            write_elem(out, (size_t)r * 512 + col, fmaf(g, an - xs, xs));
        }
    }
}

template <typename TA, typename TW>
__global__ __launch_bounds__(WAVE_THREADS_256, 1)
void wf_sync_anchor_1wave_kernel(
    const TA* __restrict__ h_pack,
    const TA* __restrict__ anchor_pack,
    const TW* __restrict__ e_stage,
    const TW* __restrict__ w_down,  // [64, 1024]
    const TW* __restrict__ w_up,    // [512, 64]
    Vec1D b_up,                     // [512]
    TA* __restrict__ out,
    int M,
    int s0, int s1, int s2, int s3,
    float eps
) {
    const int bid = blockIdx.x;   // 0..63
    const int tid = threadIdx.x;  // 0..255
    const int wid = tid >> 5;     // 0..7
    const int lane = tid & 31;

    unsigned int sense0 = 0;
    if (tid == 0) {
        auto sens = cuda::atomic_ref<unsigned int, cuda::thread_scope_device>(g_sw_barrier_sense);
        sense0 = sens.load(cuda::memory_order_acquire);
    }

    __shared__ float s_warp[8];

    // Phase 0: CTA r < M computes xs = h + e_stage[s] and cat(RMS(xs), RMS(anchor))
    if (bid < M) {
        const int r = bid;
        const int st = (r == 0) ? s0 : (r == 1) ? s1 : (r == 2) ? s2 : s3;
        const float xs0 = round_as<TA>(read_elem(h_pack, (size_t)r * 512 + tid) + read_elem(e_stage, (size_t)st * 512 + tid));
        const float xs1 = round_as<TA>(read_elem(h_pack, (size_t)r * 512 + 256 + tid) + read_elem(e_stage, (size_t)st * 512 + 256 + tid));
        const float an0 = read_elem(anchor_pack, (size_t)r * 512 + tid);
        const float an1 = read_elem(anchor_pack, (size_t)r * 512 + 256 + tid);

        g_sw_sync_xs_ws[r * 512 + tid] = xs0;
        g_sw_sync_xs_ws[r * 512 + 256 + tid] = xs1;

        const float rx = rsqrtf(block_sum<8>(fmaf(xs0, xs0, xs1 * xs1), s_warp) * (1.0f / 512.0f) + eps);
        const float ra = rsqrtf(block_sum<8>(fmaf(an0, an0, an1 * an1), s_warp) * (1.0f / 512.0f) + eps);

        g_sw_sync_in_ws[r * 1024 + tid] = round_as<TA>(xs0 * rx);
        g_sw_sync_in_ws[r * 1024 + 256 + tid] = round_as<TA>(xs1 * rx);
        g_sw_sync_in_ws[r * 1024 + 512 + tid] = round_as<TA>(an0 * ra);
        g_sw_sync_in_ws[r * 1024 + 768 + tid] = round_as<TA>(an1 * ra);
    }

    barrier_64(tid, sense0 + 1u);

    // Phase 1: 64 CTAs = 64 rows of w_down [64, 1024] loaded ONCE across M<=4 rows!
    // First 4 warps (128 threads) cover all 128 vec8 = 1024 cols in 1 step!
    __shared__ float s_wd_red[4][4];
    if (wid < 4) {
        float wv[8];
        load8(w_down, (size_t)bid * 128 + tid, wv);
        const int off = tid * 8;
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        const float* p0 = g_sw_sync_in_ws + off;
        #pragma unroll
        for (int j = 0; j < 8; ++j) a0 = fmaf(wv[j], p0[j], a0);
        if (M > 1) {
            const float* p1 = g_sw_sync_in_ws + 1024 + off;
            #pragma unroll
            for (int j = 0; j < 8; ++j) a1 = fmaf(wv[j], p1[j], a1);
        }
        if (M > 2) {
            const float* p2 = g_sw_sync_in_ws + 2048 + off;
            #pragma unroll
            for (int j = 0; j < 8; ++j) a2 = fmaf(wv[j], p2[j], a2);
        }
        if (M > 3) {
            const float* p3 = g_sw_sync_in_ws + 3072 + off;
            #pragma unroll
            for (int j = 0; j < 8; ++j) a3 = fmaf(wv[j], p3[j], a3);
        }
        a0 = warp_sum(a0);
        if (M > 1) a1 = warp_sum(a1);
        if (M > 2) a2 = warp_sum(a2);
        if (M > 3) a3 = warp_sum(a3);
        if (lane == 0) {
            s_wd_red[0][wid] = a0;
            if (M > 1) s_wd_red[1][wid] = a1;
            if (M > 2) s_wd_red[2][wid] = a2;
            if (M > 3) s_wd_red[3][wid] = a3;
        }
    }
    __syncthreads();
    if (tid < M) {
        const int r = tid;
        const float acc = s_wd_red[r][0] + s_wd_red[r][1] + s_wd_red[r][2] + s_wd_red[r][3];
        g_sw_sync_mid_ws[r * 64 + bid] = round_as<TA>(acc / (1.0f + expf(-acc)));
    }

    barrier_64(tid, sense0 + 2u);

    // Phase 2: 64 CTAs x 8 warps = 512 cols of w_up [512, 64] loaded ONCE + sigmoid blend!
    const int col = (bid << 3) + wid;
    const float2 w2 = load_pair(w_up, (size_t)col * 32 + lane);
    const float bv = b_up[col];
    for (int r = 0; r < M; ++r) {
        const float m0 = g_sw_sync_mid_ws[r * 64 + 2 * lane];
        const float m1 = g_sw_sync_mid_ws[r * 64 + 2 * lane + 1];
        const float acc = warp_sum(fmaf(w2.x, m0, w2.y * m1));
        if (lane == 0) {
            const float g = 1.0f / (1.0f + expf(-(acc + bv)));
            const float xs = g_sw_sync_xs_ws[r * 512 + col];
            const float an = read_elem(anchor_pack, (size_t)r * 512 + col);
            write_elem(out, (size_t)r * 512 + col, fmaf(g, an - xs, xs));
        }
    }
}

torch::Tensor wavefront_sync_anchor_decode(
    torch::Tensor h_pack, torch::Tensor anchor_pack, torch::Tensor e_stage,
    torch::Tensor w_down, torch::Tensor w_up, torch::Tensor b_up,
    int64_t s0, int64_t s1, int64_t s2, int64_t s3, double eps
) {
    auto hc = h_pack.contiguous();
    auto ac = anchor_pack.contiguous();
    auto esc = e_stage.contiguous();
    auto wdc = w_down.contiguous();
    auto wuc = w_up.contiguous();
    auto buc = b_up.contiguous();
    const Vec1D bu_v = make_vec1d(buc);
    const int M = (int)hc.size(0);
    auto out = torch::empty_like(hc);
    if (M == 0) return out;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const bool use_1wave = get_sm_count() >= WAVE_GRID_64;

    const bool h_bf16 = hc.scalar_type() == torch::kBFloat16;
    const bool w_bf16 = wdc.scalar_type() == torch::kBFloat16;
    auto dispatch = [&](auto* hp, auto* ap, auto* esp, auto* wdp, auto* wup, auto* op) {
        using TA = typename std::remove_pointer<decltype(op)>::type;
        using TW = typename std::remove_const<typename std::remove_pointer<decltype(wdp)>::type>::type;
        if (use_1wave) {
            wf_sync_anchor_1wave_kernel<TA, TW><<<WAVE_GRID_64, WAVE_THREADS_256, 0, stream>>>(
                hp, ap, esp, wdp, wup, bu_v, op, M, (int)s0, (int)s1, (int)s2, (int)s3, (float)eps);
        } else {
            wf_sync_anchor_decode_kernel<TA, TW><<<M, 256, 0, stream>>>(
                hp, ap, esp, wdp, wup, bu_v, op, (int)s0, (int)s1, (int)s2, (int)s3, (float)eps);
        }
    };

    if (h_bf16 && w_bf16) {
        dispatch(
            reinterpret_cast<const __nv_bfloat16*>(hc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(ac.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(esc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(wdc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(wuc.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()));
    } else if (h_bf16 && !w_bf16) {
        dispatch(
            reinterpret_cast<const __nv_bfloat16*>(hc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(ac.data_ptr<at::BFloat16>()),
            esc.data_ptr<float>(), wdc.data_ptr<float>(), wuc.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()));
    } else {
        auto wdf = wdc.to(torch::kFloat32);
        auto wuf = wuc.to(torch::kFloat32);
        auto esf = esc.to(torch::kFloat32);
        dispatch(
            hc.data_ptr<float>(), ac.data_ptr<float>(), esf.data_ptr<float>(),
            wdf.data_ptr<float>(), wuf.data_ptr<float>(), out.data_ptr<float>());
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

// ============================================================================
// Op 12: sidewinder_wavefront_attn_decode
//   12a: Fused RMSNorm + QKV (loaded ONCE for M<=4 rows) + QK PerHeadRMSNorm/PartialRoPE + KV Write
//   12b: Fixed-Chunk Split-KV GQA Decode Attention (100% bit-exact M=4 == M=1)
//   12c: Fused Wo (loaded ONCE for M<=4 rows) + Residual Add
// ============================================================================

template <typename TA, typename TW, typename TKV>
__global__ void wf_qkv_rope_kv_write_kernel(
    const TA* __restrict__ h_pack,        // [M, 512]
    Vec1D norm_w,                         // [512]
    const TW* __restrict__ wq,            // [512, 512]
    const TW* __restrict__ wk,            // [256, 512]
    const TW* __restrict__ wv,            // [256, 512]
    Vec1D q_norm_w,                       // [64]
    Vec1D k_norm_w,                       // [64]
    Vec1D rope_cos,                       // [max_T, 32]
    Vec1D rope_sin,                       // [max_T, 32]
    TKV* __restrict__ k_banks,            // [n_banks, 1, 4, max_seq, 64]
    TKV* __restrict__ v_banks,
    int64_t kv_bank_stride,
    int64_t kv_head_stride,
    int64_t kv_pos_stride,
    int M,
    int b0, int b1, int b2, int b3,
    int p0, int p1, int p2, int p3,
    int rot_half,
    float eps
) {
    // Grid = 16 blocks (0..7 Q, 8..11 K, 12..15 V), block = 256 threads (16 half-warps)
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int half_id = tid >> 4;
    const int hlane = tid & 15;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_z[4][512];
    __shared__ float s_head[4][64];
    __shared__ float s_warp[8];

    // Step 1: Normalize all M rows into s_z[0..M-1][0..511]
    for (int r = 0; r < M; ++r) {
        float sq = 0.0f;
        for (int i = tid; i < 512; i += 256) {
            const float x = read_elem(h_pack, (size_t)r * 512 + i);
            s_z[r][i] = x;
            sq = fmaf(x, x, sq);
        }
        const float inv = rsqrtf(block_sum<8>(sq, s_warp) * (1.0f / 512.0f) + eps);
        for (int i = tid; i < 512; i += 256) {
            s_z[r][i] = round_as<TA>(s_z[r][i] * inv * norm_w[i]);
        }
    }
    __syncthreads();

    // Step 2: Project 64 output channels of this head, loading W ONCE across all M rows!
    const TW* w_mat = (bid < 8) ? (wq + (size_t)bid * 64 * 512)
                    : (bid < 12) ? (wk + (size_t)(bid - 8) * 64 * 512)
                                 : (wv + (size_t)(bid - 12) * 64 * 512);

    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int d = pass * 16 + half_id;  // 0..63
        const size_t row_v8 = (size_t)d * 64;  // 512 / 8 = 64 vec8
        float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int v8 = hlane + step * 16;  // 0..63
            float wv8[8];
            load8(w_mat, row_v8 + v8, wv8);
            const int off = v8 * 8;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float wj = wv8[j];
                acc0 = fmaf(wj, s_z[0][off + j], acc0);
                if (M > 1) acc1 = fmaf(wj, s_z[1][off + j], acc1);
                if (M > 2) acc2 = fmaf(wj, s_z[2][off + j], acc2);
                if (M > 3) acc3 = fmaf(wj, s_z[3][off + j], acc3);
            }
        }
        acc0 = half_warp_sum(acc0);
        if (M > 1) acc1 = half_warp_sum(acc1);
        if (M > 2) acc2 = half_warp_sum(acc2);
        if (M > 3) acc3 = half_warp_sum(acc3);
        if (hlane == 0) {
            s_head[0][d] = round_as<TA>(acc0);
            if (M > 1) s_head[1][d] = round_as<TA>(acc1);
            if (M > 2) s_head[2][d] = round_as<TA>(acc2);
            if (M > 3) s_head[3][d] = round_as<TA>(acc3);
        }
    }
    __syncthreads();

    // Step 3: PerHeadRMSNorm + PartialRoPE (for Q & K) and write directly to g_sw_q_ws or k_banks/v_banks
    if (wid < M) {
        const int r = wid;
        const int bank_r = (r == 0) ? b0 : (r == 1) ? b1 : (r == 2) ? b2 : b3;
        const int pos_r = (r == 0) ? p0 : (r == 1) ? p1 : (r == 2) ? p2 : p3;
        float x0 = s_head[r][2 * lane];
        float x1 = s_head[r][2 * lane + 1];

        if (bid < 12) {
            const Vec1D nw = (bid < 8) ? q_norm_w : k_norm_w;
            const float sq = warp_sum(x0 * x0 + x1 * x1);
            const float inv = __shfl_sync(0xffffffff, rsqrtf(sq * (1.0f / 64.0f) + eps), 0);
            const float xn0 = round_as<TA>(x0 * inv * nw[2 * lane]);
            const float xn1 = round_as<TA>(x1 * inv * nw[2 * lane + 1]);
            if (lane < rot_half) {
                const float c = rope_cos[(size_t)pos_r * 32 + lane];
                const float s = rope_sin[(size_t)pos_r * 32 + lane];
                x0 = round_as<TA>(xn0 * c - xn1 * s);
                x1 = round_as<TA>(xn0 * s + xn1 * c);
            } else {
                x0 = xn0;
                x1 = xn1;
            }
        }

        if (bid < 8) {
            float* qp = g_sw_q_ws + ((size_t)r * 8 + bid) * 64;
            qp[2 * lane] = x0;
            qp[2 * lane + 1] = x1;
        } else if (bid < 12) {
            const int h_kv = bid - 8;
            const size_t dst = (size_t)bank_r * kv_bank_stride + (size_t)h_kv * kv_head_stride + (size_t)pos_r * kv_pos_stride;
            write_elem(k_banks, dst + 2 * lane, x0);
            write_elem(k_banks, dst + 2 * lane + 1, x1);
        } else {
            const int h_kv = bid - 12;
            const size_t dst = (size_t)bank_r * kv_bank_stride + (size_t)h_kv * kv_head_stride + (size_t)pos_r * kv_pos_stride;
            write_elem(v_banks, dst + 2 * lane, x0);
            write_elem(v_banks, dst + 2 * lane + 1, x1);
        }
    }
}

template <typename TKV>
__global__ void wf_gqa_splitkv_kernel(
    const TKV* __restrict__ k_banks,
    const TKV* __restrict__ v_banks,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int64_t kv_bank_stride,
    int64_t kv_head_stride,
    int64_t kv_pos_stride,
    int max_splits,
    int b0, int b1, int b2, int b3,
    int l0, int l1, int l2, int l3
) {
    // Grid: (8 Q heads, M rows, max_splits), block: 128 threads (4 warps = 16 sub-groups of 8 lanes)
    const int h_q = blockIdx.x;
    const int r = blockIdx.y;
    const int s = blockIdx.z;
    const int len_r = (r == 0) ? l0 : (r == 1) ? l1 : (r == 2) ? l2 : l3;
    const int t_start = s * GQA_SPLIT_KV;
    if (t_start >= len_r) return;
    const int t_end = min(len_r, t_start + GQA_SPLIT_KV);

    const int bank_r = (r == 0) ? b0 : (r == 1) ? b1 : (r == 2) ? b2 : b3;
    const int h_kv = h_q >> 1;  // 8 Q / 4 KV = 2x GQA
    const int tid = threadIdx.x;
    const int sg = tid >> 3;    // 0..15 (16 KV positions in parallel per iteration!)
    const int ql = tid & 7;     // 0..7 -> 8 consecutive dims of Dh=64

    const float* qp = g_sw_q_ws + ((size_t)r * 8 + h_q) * 64 + ql * 8;
    float qr[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) qr[j] = qp[j];

    const size_t kv_base = (size_t)bank_r * kv_bank_stride + (size_t)h_kv * kv_head_stride;
    float m_loc = -INFINITY;
    float l_loc = 0.0f;
    float o_loc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const unsigned int sub_mask = 0xffu << ((sg & 3) * 8);
    for (int t = t_start + sg; t < t_end; t += 16) {
        const size_t row_off = kv_base + (size_t)t * kv_pos_stride;
        float kv[8], vv[8];
        load8(k_banks, (row_off >> 3) + ql, kv);
        load8(v_banks, (row_off >> 3) + ql, vv);

        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) dot = fmaf(qr[j], kv[j], dot);
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(sub_mask, dot, off, 8);
        }
        const float sc = dot * 0.125f;  // 1 / sqrt(64)
        if (sc > m_loc) {
            const float alpha = (m_loc == -INFINITY) ? 0.0f : expf(m_loc - sc);
            l_loc = l_loc * alpha + 1.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) o_loc[j] = fmaf(o_loc[j], alpha, vv[j]);
            m_loc = sc;
        } else {
            const float p = expf(sc - m_loc);
            l_loc += p;
            #pragma unroll
            for (int j = 0; j < 8; ++j) o_loc[j] = fmaf(p, vv[j], o_loc[j]);
        }
    }

    __shared__ float s_m[16];
    __shared__ float s_l[16];
    __shared__ float s_o[16][64];
    if (ql == 0) {
        s_m[sg] = m_loc;
        s_l[sg] = l_loc;
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) s_o[sg][ql * 8 + j] = o_loc[j];
    __syncthreads();

    // Deterministic fixed-order reduction across sg = 0..15 by threads 0..63 (1 thread per head_dim!)
    if (tid < 64) {
        float fm = -INFINITY;
        float fl = 0.0f;
        float fo = 0.0f;
        #pragma unroll
        for (int g = 0; g < 16; ++g) {
            const float gm = s_m[g];
            if (gm == -INFINITY) continue;
            const float gl = s_l[g];
            const float go = s_o[g][tid];
            if (gm > fm) {
                const float alpha = (fm == -INFINITY) ? 0.0f : expf(fm - gm);
                fl = fl * alpha + gl;
                fo = fo * alpha + go;
                fm = gm;
            } else {
                const float beta = expf(gm - fm);
                fl += gl * beta;
                fo = fmaf(go, beta, fo);
            }
        }
        const size_t p_idx = ((size_t)r * 8 + h_q) * max_splits + s;
        if (tid == 0) {
            part_m[p_idx] = fm;
            part_l[p_idx] = fl;
        }
        part_o[p_idx * 64 + tid] = fo;
    }
}

__global__ void wf_gqa_combine_kernel(
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ part_o,
    int max_splits,
    int l0, int l1, int l2, int l3
) {
    // Grid: (M * 8), block: 64 threads (1 thread per head_dim!)
    const int idx = blockIdx.x;
    const int r = idx >> 3;
    const int h_q = idx & 7;
    const int d = threadIdx.x;
    const int len_r = (r == 0) ? l0 : (r == 1) ? l1 : (r == 2) ? l2 : l3;
    const int n_splits = (len_r + GQA_SPLIT_KV - 1) / GQA_SPLIT_KV;

    float fm = -INFINITY;
    float fl = 0.0f;
    float fo = 0.0f;
    const size_t base = ((size_t)r * 8 + h_q) * max_splits;
    for (int s = 0; s < n_splits; ++s) {
        const float sm = part_m[base + s];
        if (sm == -INFINITY) continue;
        const float sl = part_l[base + s];
        const float so = part_o[(base + s) * 64 + d];
        if (sm > fm) {
            const float alpha = (fm == -INFINITY) ? 0.0f : expf(fm - sm);
            fl = fl * alpha + sl;
            fo = fo * alpha + so;
            fm = sm;
        } else {
            const float beta = expf(sm - fm);
            fl += sl * beta;
            fo = fmaf(so, beta, fo);
        }
    }
    g_sw_attn_out_ws[(size_t)r * 512 + h_q * 64 + d] = (fl > 0.0f) ? (fo / fl) : 0.0f;
}

template <typename TA, typename TW>
__global__ void wf_wo_resid_kernel(
    const TA* __restrict__ h_pack,
    const TW* __restrict__ wo, // [512, 512]
    TA* __restrict__ h_out,
    int M
) {
    // 32 CTAs x 16 half-warps = 512 output cols EXACTLY; loads wo ONCE across all M rows!
    const int tid = threadIdx.x;
    const int half_id = tid >> 4;
    const int hlane = tid & 15;
    const int col = blockIdx.x * 16 + half_id;

    __shared__ float s_a[4][512];
    for (int r = 0; r < M; ++r) {
        for (int i = tid; i < 512; i += 256) {
            s_a[r][i] = round_as<TA>(g_sw_attn_out_ws[(size_t)r * 512 + i]);
        }
    }
    __syncthreads();

    const size_t row_v8 = (size_t)col * 64;
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int v8 = hlane + step * 16;
        float wv[8];
        load8(wo, row_v8 + v8, wv);
        const int off = v8 * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float wj = wv[j];
            acc0 = fmaf(wj, s_a[0][off + j], acc0);
            if (M > 1) acc1 = fmaf(wj, s_a[1][off + j], acc1);
            if (M > 2) acc2 = fmaf(wj, s_a[2][off + j], acc2);
            if (M > 3) acc3 = fmaf(wj, s_a[3][off + j], acc3);
        }
    }
    acc0 = half_warp_sum(acc0);
    if (M > 1) acc1 = half_warp_sum(acc1);
    if (M > 2) acc2 = half_warp_sum(acc2);
    if (M > 3) acc3 = half_warp_sum(acc3);

    if (hlane == 0) {
        write_elem(h_out, (size_t)0 * 512 + col, read_elem(h_pack, (size_t)0 * 512 + col) + acc0);
        if (M > 1) write_elem(h_out, (size_t)1 * 512 + col, read_elem(h_pack, (size_t)1 * 512 + col) + acc1);
        if (M > 2) write_elem(h_out, (size_t)2 * 512 + col, read_elem(h_pack, (size_t)2 * 512 + col) + acc2);
        if (M > 3) write_elem(h_out, (size_t)3 * 512 + col, read_elem(h_pack, (size_t)3 * 512 + col) + acc3);
    }
}

torch::Tensor wavefront_attn_decode(
    torch::Tensor h_pack, torch::Tensor attn_norm_w,
    torch::Tensor wq, torch::Tensor wk, torch::Tensor wv, torch::Tensor wo,
    torch::Tensor q_norm_w, torch::Tensor k_norm_w,
    torch::Tensor rope_cos, torch::Tensor rope_sin,
    torch::Tensor k_banks, torch::Tensor v_banks,
    int64_t b0, int64_t b1, int64_t b2, int64_t b3,
    int64_t p0, int64_t p1, int64_t p2, int64_t p3,
    int64_t rotary_dim, double eps
) {
    auto hc = h_pack.contiguous();
    auto nwc = attn_norm_w.contiguous();
    auto wqc = wq.contiguous();
    auto wkc = wk.contiguous();
    auto wvc = wv.contiguous();
    auto woc = wo.contiguous();
    auto qwc = q_norm_w.contiguous();
    auto kwc = k_norm_w.contiguous();
    auto cosc = rope_cos.contiguous();
    auto sinc = rope_sin.contiguous();
    const Vec1D nw_v = make_vec1d(nwc);
    const Vec1D qw_v = make_vec1d(qwc);
    const Vec1D kw_v = make_vec1d(kwc);
    const Vec1D cos_v = make_vec1d(cosc);
    const Vec1D sin_v = make_vec1d(sinc);

    const int M = (int)hc.size(0);
    auto h_out = torch::empty_like(hc);
    if (M == 0) return h_out;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const int64_t kb_s = k_banks.stride(0);
    const int64_t kh_s = k_banks.stride(2);
    const int64_t kp_s = k_banks.stride(3);
    const int rot_half = (int)(rotary_dim / 2);

    const bool h_bf16 = hc.scalar_type() == torch::kBFloat16;
    const bool w_bf16 = wqc.scalar_type() == torch::kBFloat16;
    const bool kv_bf16 = k_banks.scalar_type() == torch::kBFloat16;

    // 1. Fused RMSNorm + QKV + QK-Norm/RoPE + Multi-Bank KV write
    auto launch_qkv = [&](auto* hp, auto* wqp, auto* wkp, auto* wvp, auto* kbp, auto* vbp) {
        using TA = typename std::remove_const<typename std::remove_pointer<decltype(hp)>::type>::type;
        using TW = typename std::remove_const<typename std::remove_pointer<decltype(wqp)>::type>::type;
        using TKV = typename std::remove_pointer<decltype(kbp)>::type;
        wf_qkv_rope_kv_write_kernel<TA, TW, TKV><<<16, 256, 0, stream>>>(
            hp, nw_v, wqp, wkp, wvp,
            qw_v, kw_v, cos_v, sin_v,
            kbp, vbp, kb_s, kh_s, kp_s, M,
            (int)b0, (int)b1, (int)b2, (int)b3,
            (int)p0, (int)p1, (int)p2, (int)p3, rot_half, (float)eps);
    };

    if (h_bf16 && w_bf16 && kv_bf16) {
        launch_qkv(
            reinterpret_cast<const __nv_bfloat16*>(hc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(wqc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(wkc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(wvc.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(k_banks.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(v_banks.data_ptr<at::BFloat16>()));
    } else if (h_bf16 && !w_bf16 && kv_bf16) {
        launch_qkv(
            reinterpret_cast<const __nv_bfloat16*>(hc.data_ptr<at::BFloat16>()),
            wqc.data_ptr<float>(), wkc.data_ptr<float>(), wvc.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(k_banks.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(v_banks.data_ptr<at::BFloat16>()));
    } else if (!h_bf16 && !w_bf16 && !kv_bf16) {
        launch_qkv(
            hc.data_ptr<float>(), wqc.data_ptr<float>(), wkc.data_ptr<float>(), wvc.data_ptr<float>(),
            k_banks.data_ptr<float>(), v_banks.data_ptr<float>());
    } else if (h_bf16 && !w_bf16 && !kv_bf16) {
        launch_qkv(
            reinterpret_cast<const __nv_bfloat16*>(hc.data_ptr<at::BFloat16>()),
            wqc.data_ptr<float>(), wkc.data_ptr<float>(), wvc.data_ptr<float>(),
            k_banks.data_ptr<float>(), v_banks.data_ptr<float>());
    } else if (h_bf16 && w_bf16 && !kv_bf16) {
        launch_qkv(
            reinterpret_cast<const __nv_bfloat16*>(hc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(wqc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(wkc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(wvc.data_ptr<at::BFloat16>()),
            k_banks.data_ptr<float>(), v_banks.data_ptr<float>());
    } else {
        auto wqf = wqc.to(torch::kFloat32);
        auto wkf = wkc.to(torch::kFloat32);
        auto wvf = wvc.to(torch::kFloat32);
        if (kv_bf16) {
            launch_qkv(
                hc.data_ptr<float>(), wqf.data_ptr<float>(), wkf.data_ptr<float>(), wvf.data_ptr<float>(),
                reinterpret_cast<__nv_bfloat16*>(k_banks.data_ptr<at::BFloat16>()),
                reinterpret_cast<__nv_bfloat16*>(v_banks.data_ptr<at::BFloat16>()));
        } else {
            launch_qkv(
                hc.data_ptr<float>(), wqf.data_ptr<float>(), wkf.data_ptr<float>(), wvf.data_ptr<float>(),
                k_banks.data_ptr<float>(), v_banks.data_ptr<float>());
        }
    }

    // 2. Fixed-Chunk Split-KV GQA Decode Attention
    const int l0 = (M > 0) ? (int)(p0 + 1) : 0;
    const int l1 = (M > 1) ? (int)(p1 + 1) : 0;
    const int l2 = (M > 2) ? (int)(p2 + 1) : 0;
    const int l3 = (M > 3) ? (int)(p3 + 1) : 0;
    const int max_len = std::max(std::max(l0, l1), std::max(l2, l3));
    const int max_splits = std::max(1, (max_len + GQA_SPLIT_KV - 1) / GQA_SPLIT_KV);

    torch::Tensor dyn_pm, dyn_pl, dyn_po;
    float* pm_ptr = nullptr;
    float* pl_ptr = nullptr;
    float* po_ptr = nullptr;
    if (max_splits <= GQA_MAX_STATIC_SPLITS) {
        static float* s_pm_ptr = nullptr;
        static float* s_pl_ptr = nullptr;
        static float* s_po_ptr = nullptr;
        if (s_pm_ptr == nullptr) {
            cudaGetSymbolAddress((void**)&s_pm_ptr, g_sw_part_m_ws);
            cudaGetSymbolAddress((void**)&s_pl_ptr, g_sw_part_l_ws);
            cudaGetSymbolAddress((void**)&s_po_ptr, g_sw_part_o_ws);
        }
        pm_ptr = s_pm_ptr;
        pl_ptr = s_pl_ptr;
        po_ptr = s_po_ptr;
    } else {
        auto f32 = hc.options().dtype(torch::kFloat32);
        dyn_pm = torch::empty({M * 8 * max_splits}, f32);
        dyn_pl = torch::empty({M * 8 * max_splits}, f32);
        dyn_po = torch::empty({M * 8 * max_splits * 64}, f32);
        pm_ptr = dyn_pm.data_ptr<float>();
        pl_ptr = dyn_pl.data_ptr<float>();
        po_ptr = dyn_po.data_ptr<float>();
    }

    dim3 gqa_grid(8, M, max_splits);
    if (kv_bf16) {
        wf_gqa_splitkv_kernel<__nv_bfloat16><<<gqa_grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(k_banks.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(v_banks.data_ptr<at::BFloat16>()),
            pm_ptr, pl_ptr, po_ptr, kb_s, kh_s, kp_s, max_splits,
            (int)b0, (int)b1, (int)b2, (int)b3, l0, l1, l2, l3);
    } else {
        wf_gqa_splitkv_kernel<float><<<gqa_grid, 128, 0, stream>>>(
            k_banks.data_ptr<float>(), v_banks.data_ptr<float>(),
            pm_ptr, pl_ptr, po_ptr, kb_s, kh_s, kp_s, max_splits,
            (int)b0, (int)b1, (int)b2, (int)b3, l0, l1, l2, l3);
    }
    wf_gqa_combine_kernel<<<M * 8, 64, 0, stream>>>(pm_ptr, pl_ptr, po_ptr, max_splits, l0, l1, l2, l3);

    // 3. Fused Wo + Residual Add
    if (h_bf16 && w_bf16) {
        wf_wo_resid_kernel<__nv_bfloat16, __nv_bfloat16><<<32, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(hc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(woc.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(h_out.data_ptr<at::BFloat16>()), M);
    } else if (h_bf16 && !w_bf16) {
        wf_wo_resid_kernel<__nv_bfloat16, float><<<32, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(hc.data_ptr<at::BFloat16>()),
            woc.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(h_out.data_ptr<at::BFloat16>()), M);
    } else {
        auto wof = woc.to(torch::kFloat32);
        wf_wo_resid_kernel<float, float><<<32, 256, 0, stream>>>(
            hc.data_ptr<float>(), wof.data_ptr<float>(), h_out.data_ptr<float>(), M);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return h_out;
}

// ============================================================================
// Op 13: sidewinder_wavefront_moe_decode
//   1-Wave 64-CTA Persistent Blackwell Kernel (M<=4, D=512, F_e=256, E=32, K=2)
//   Fuses: mlp_norm + delta_rms + router(1024->32) + top2(logits+bias) + softmax(2)
//        + 1 shared expert (loaded ONCE for all M rows!) + 2 routed experts + h_resid!
//   100% BIT-EXACT M=4 == M=1!
// ============================================================================

template <typename TA, typename TW>
__global__ __launch_bounds__(WAVE_THREADS_256, 1)
void wf_moe_1wave_d512_f256_e32_k2_kernel(
    const TA* __restrict__ h_pack,         // [M, 512]
    const TA* __restrict__ anchor_pack,    // [M, 512]
    Vec1D mlp_norm_w,                      // [512]
    const TW* __restrict__ router_w,       // [32, 1024]
    Vec1D lb_bias,                         // [32]
    const TW* __restrict__ sh_gate,        // [256, 512]
    const TW* __restrict__ sh_up,          // [256, 512]
    const TW* __restrict__ sh_down,        // [512, 256]
    const TW* __restrict__ r_gate,         // [32, 256, 512]
    const TW* __restrict__ r_up,           // [32, 256, 512]
    const TW* __restrict__ r_down,         // [32, 512, 256]
    TA* __restrict__ h_out,                // [M, 512]
    int64_t* __restrict__ idx_out,         // [M, 2]
    int M,
    float eps
) {
    const int bid = blockIdx.x;   // 0..63
    const int tid = threadIdx.x;  // 0..255
    const int wid = tid >> 5;     // 0..7
    const int lane = tid & 31;
    const int half_id = tid >> 4; // 0..15
    const int hlane = tid & 15;

    unsigned int sense0 = 0;
    if (tid == 0) {
        auto sens = cuda::atomic_ref<unsigned int, cuda::thread_scope_device>(g_sw_barrier_sense);
        sense0 = sens.load(cuda::memory_order_acquire);
    }

    // ---- Phase 0: CTA r < M computes mlp_norm + delta_rms + router(32) + top-2 + softmax ----
    if (bid < M) {
        const int r = bid;
        __shared__ float s_feat[1024];
        __shared__ float s_logits[32];
        __shared__ float s_biased[32];
        __shared__ float s_warp[8];

        float sq_h = 0.0f, sq_d = 0.0f;
        for (int i = tid; i < 512; i += 256) {
            const float hv = read_elem(h_pack, (size_t)r * 512 + i);
            const float av = read_elem(anchor_pack, (size_t)r * 512 + i);
            const float dv = round_as<TA>(hv - av);
            s_feat[i] = hv;
            s_feat[512 + i] = dv;
            sq_h = fmaf(hv, hv, sq_h);
            sq_d = fmaf(dv, dv, sq_d);
        }
        const float rh = rsqrtf(block_sum<8>(sq_h, s_warp) * (1.0f / 512.0f) + eps);
        const float rd = rsqrtf(block_sum<8>(sq_d, s_warp) * (1.0f / 512.0f) + eps);
        for (int i = tid; i < 512; i += 256) {
            const float zm = round_as<TA>(s_feat[i] * rh * mlp_norm_w[i]);
            s_feat[i] = zm;
            g_sw_zm_ws[r * 512 + i] = zm;
            s_feat[512 + i] = round_as<TA>(s_feat[512 + i] * rd);
        }
        __syncthreads();

        // 8 warps x 4 experts/warp = 32 router logits!
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int e = wid * 4 + k;
            const size_t w_base = (size_t)e * 128;  // 1024 / 8 = 128 vec8
            float dot = 0.0f;
            #pragma unroll
            for (int step = 0; step < 4; ++step) {
                const int v8 = lane + step * 32;
                float wv[8];
                load8(router_w, w_base + v8, wv);
                const float* xp = s_feat + v8 * 8;
                #pragma unroll
                for (int j = 0; j < 8; ++j) dot = fmaf(wv[j], xp[j], dot);
            }
            dot = warp_sum(dot);
            if (lane == 0) {
                s_logits[e] = dot;
                s_biased[e] = dot + lb_bias[e];
            }
        }
        __syncthreads();

        // Warp 0 (32 lanes = 32 experts) finds exact top-2 with deterministic lower-index tie-break!
        if (wid == 0) {
            float bv = s_biased[lane];
            int id1 = lane;
            float v1 = bv;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float vb = __shfl_xor_sync(0xffffffff, v1, off);
                const int ib = __shfl_xor_sync(0xffffffff, id1, off);
                if (vb > v1 || (vb == v1 && ib < id1)) { v1 = vb; id1 = ib; }
            }
            float v2 = (lane == id1) ? -INFINITY : bv;
            int id2 = lane;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float vb = __shfl_xor_sync(0xffffffff, v2, off);
                const int ib = __shfl_xor_sync(0xffffffff, id2, off);
                if (vb > v2 || (vb == v2 && ib < id2)) { v2 = vb; id2 = ib; }
            }
            if (lane == 0) {
                const float l0 = s_logits[id1];
                const float l1 = s_logits[id2];
                const float mx = fmaxf(l0, l1);
                const float e0 = expf(l0 - mx);
                const float e1 = expf(l1 - mx);
                const float inv = 1.0f / (e0 + e1);
                g_sw_idx_ws[r * 2] = (int64_t)id1;
                g_sw_idx_ws[r * 2 + 1] = (int64_t)id2;
                g_sw_w_ws[r * 2] = e0 * inv;
                g_sw_w_ws[r * 2 + 1] = e1 * inv;
                idx_out[r * 2] = (int64_t)id1;
                idx_out[r * 2 + 1] = (int64_t)id2;
            }
        }
    }

    barrier_64(tid, sense0 + 1u);

    // ---- Phase 1: Shared Gate/Up (loaded ONCE for all M rows!) + Routed Gate/Up ----
    // 1a. Shared expert: first 16 CTAs x 16 half-warps = 256 rows EXACTLY!
    if (bid < 16) {
        const int row = bid * 16 + half_id;  // 0..255
        const size_t w_v8 = (size_t)row * 64;
        float dg0 = 0.f, du0 = 0.f, dg1 = 0.f, du1 = 0.f, dg2 = 0.f, du2 = 0.f, dg3 = 0.f, du3 = 0.f;
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int v8 = hlane + step * 16;
            float wg[8], wu[8];
            load8(sh_gate, w_v8 + v8, wg);
            load8(sh_up, w_v8 + v8, wu);
            const int off = v8 * 8;
            const float* z0 = g_sw_zm_ws + off;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                dg0 = fmaf(wg[j], z0[j], dg0);
                du0 = fmaf(wu[j], z0[j], du0);
            }
            if (M > 1) {
                const float* z1 = g_sw_zm_ws + 512 + off;
                #pragma unroll
                for (int j = 0; j < 8; ++j) { dg1 = fmaf(wg[j], z1[j], dg1); du1 = fmaf(wu[j], z1[j], du1); }
            }
            if (M > 2) {
                const float* z2 = g_sw_zm_ws + 1024 + off;
                #pragma unroll
                for (int j = 0; j < 8; ++j) { dg2 = fmaf(wg[j], z2[j], dg2); du2 = fmaf(wu[j], z2[j], du2); }
            }
            if (M > 3) {
                const float* z3 = g_sw_zm_ws + 1536 + off;
                #pragma unroll
                for (int j = 0; j < 8; ++j) { dg3 = fmaf(wg[j], z3[j], dg3); du3 = fmaf(wu[j], z3[j], du3); }
            }
        }
        dg0 = half_warp_sum(dg0); du0 = half_warp_sum(du0);
        if (M > 1) { dg1 = half_warp_sum(dg1); du1 = half_warp_sum(du1); }
        if (M > 2) { dg2 = half_warp_sum(dg2); du2 = half_warp_sum(du2); }
        if (M > 3) { dg3 = half_warp_sum(dg3); du3 = half_warp_sum(du3); }
        if (hlane == 0) {
            g_sw_act_ws[(0 * 3 + 0) * 256 + row] = (dg0 / (1.0f + expf(-dg0))) * du0;
            if (M > 1) g_sw_act_ws[(1 * 3 + 0) * 256 + row] = (dg1 / (1.0f + expf(-dg1))) * du1;
            if (M > 2) g_sw_act_ws[(2 * 3 + 0) * 256 + row] = (dg2 / (1.0f + expf(-dg2))) * du2;
            if (M > 3) g_sw_act_ws[(3 * 3 + 0) * 256 + row] = (dg3 / (1.0f + expf(-dg3))) * du3;
        }
    }

    // 1b. Routed experts: M * 32 tiles of 16 rows distributed evenly across all 64 CTAs
    // Exact same 16-lane half-warp reduction order for every (r, k_slot, row) independent of M!
    const int n_tiles = M * 32;
    for (int tile = bid; tile < n_tiles; tile += WAVE_GRID_64) {
        const int r = tile >> 5;
        const int ks = (tile >> 4) & 1;
        const int row = (tile & 15) * 16 + half_id;
        const int64_t e = g_sw_idx_ws[r * 2 + ks];
        const float w_scale = g_sw_w_ws[r * 2 + ks];
        const size_t w_v8 = ((size_t)e * 256 + row) * 64;

        float dg = 0.f, du = 0.f;
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int v8 = hlane + step * 16;
            float wg[8], wu[8];
            load8(r_gate, w_v8 + v8, wg);
            load8(r_up, w_v8 + v8, wu);
            const float* zr = g_sw_zm_ws + r * 512 + v8 * 8;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                dg = fmaf(wg[j], zr[j], dg);
                du = fmaf(wu[j], zr[j], du);
            }
        }
        dg = half_warp_sum(dg);
        du = half_warp_sum(du);
        if (hlane == 0) {
            g_sw_act_ws[(r * 3 + 1 + ks) * 256 + row] = (dg / (1.0f + expf(-dg))) * du * w_scale;
        }
    }

    barrier_64(tid, sense0 + 2u);

    // ---- Phase 2: All 64 CTAs x 8 warps = 512 output cols EXACTLY + h_resid ----
    // Shared sh_down loaded ONCE across all M rows; exact M-independent accumulation per row!
    const int col = (bid << 3) + wid;  // 0..511
    float wd_sh[8];
    load8(sh_down, (size_t)col * 32 + lane, wd_sh);

    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        if (r >= M) break;
        const float* a0 = g_sw_act_ws + (r * 3 + 0) * 256 + lane * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[r] = fmaf(wd_sh[j], a0[j], acc[r]);
    }

    for (int r = 0; r < M; ++r) {
        const int64_t e0 = g_sw_idx_ws[r * 2];
        const int64_t e1 = g_sw_idx_ws[r * 2 + 1];
        float wd1[8], wd2[8];
        load8(r_down, ((size_t)e0 * 512 + col) * 32 + lane, wd1);
        load8(r_down, ((size_t)e1 * 512 + col) * 32 + lane, wd2);
        const float* a1 = g_sw_act_ws + (r * 3 + 1) * 256 + lane * 8;
        const float* a2 = g_sw_act_ws + (r * 3 + 2) * 256 + lane * 8;
        float a = acc[r];
        #pragma unroll
        for (int j = 0; j < 8; ++j) a = fmaf(wd1[j], a1[j], a);
        #pragma unroll
        for (int j = 0; j < 8; ++j) a = fmaf(wd2[j], a2[j], a);
        a = warp_sum(a);
        if (lane == 0) {
            write_elem(h_out, (size_t)r * 512 + col, read_elem(h_pack, (size_t)r * 512 + col) + a);
        }
    }
}

std::vector<torch::Tensor> wavefront_moe_decode(
    torch::Tensor h_pack, torch::Tensor anchor_pack, torch::Tensor mlp_norm_w,
    torch::Tensor router_w, torch::Tensor load_balance_bias,
    torch::Tensor sh_gate, torch::Tensor sh_up, torch::Tensor sh_down,
    torch::Tensor r_gate, torch::Tensor r_up, torch::Tensor r_down,
    double eps
) {
    TORCH_CHECK(get_sm_count() >= WAVE_GRID_64, "Requires >= 64 SMs for 1-wave persistent wavefront MoE");
    auto hc = h_pack.contiguous();
    auto ac = anchor_pack.contiguous();
    auto nwc = mlp_norm_w.contiguous();
    auto rwc = router_w.contiguous();
    auto lbc = load_balance_bias.contiguous();
    const Vec1D nw_v = make_vec1d(nwc);
    const Vec1D lb_v = make_vec1d(lbc);
    auto shg = sh_gate.contiguous();
    auto shu = sh_up.contiguous();
    auto shd = sh_down.contiguous();
    auto rg = r_gate.contiguous();
    auto ru = r_up.contiguous();
    auto rd = r_down.contiguous();

    const int M = (int)hc.size(0);
    auto h_out = torch::empty_like(hc);
    auto idx_out = torch::empty({M, 2}, hc.options().dtype(torch::kInt64));
    if (M == 0) return {h_out, idx_out};
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const bool h_bf16 = hc.scalar_type() == torch::kBFloat16;
    const bool w_bf16 = shg.scalar_type() == torch::kBFloat16 && rwc.scalar_type() == torch::kBFloat16 && rg.scalar_type() == torch::kBFloat16;

    if (h_bf16 && w_bf16) {
        wf_moe_1wave_d512_f256_e32_k2_kernel<__nv_bfloat16, __nv_bfloat16><<<WAVE_GRID_64, WAVE_THREADS_256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(hc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(ac.data_ptr<at::BFloat16>()),
            nw_v,
            reinterpret_cast<const __nv_bfloat16*>(rwc.data_ptr<at::BFloat16>()),
            lb_v,
            reinterpret_cast<const __nv_bfloat16*>(shg.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(shu.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(shd.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(rg.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(ru.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(rd.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(h_out.data_ptr<at::BFloat16>()),
            idx_out.data_ptr<int64_t>(), M, (float)eps);
    } else if (h_bf16) {
        auto rwf = rwc.to(torch::kFloat32);
        auto shgf = shg.to(torch::kFloat32);
        auto shuf = shu.to(torch::kFloat32);
        auto shdf = shd.to(torch::kFloat32);
        auto rgf = rg.to(torch::kFloat32);
        auto ruf = ru.to(torch::kFloat32);
        auto rdf = rd.to(torch::kFloat32);
        wf_moe_1wave_d512_f256_e32_k2_kernel<__nv_bfloat16, float><<<WAVE_GRID_64, WAVE_THREADS_256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(hc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(ac.data_ptr<at::BFloat16>()),
            nw_v, rwf.data_ptr<float>(), lb_v,
            shgf.data_ptr<float>(), shuf.data_ptr<float>(), shdf.data_ptr<float>(),
            rgf.data_ptr<float>(), ruf.data_ptr<float>(), rdf.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(h_out.data_ptr<at::BFloat16>()),
            idx_out.data_ptr<int64_t>(), M, (float)eps);
    } else {
        auto rwf = rwc.to(torch::kFloat32);
        auto shgf = shg.to(torch::kFloat32);
        auto shuf = shu.to(torch::kFloat32);
        auto shdf = shd.to(torch::kFloat32);
        auto rgf = rg.to(torch::kFloat32);
        auto ruf = ru.to(torch::kFloat32);
        auto rdf = rd.to(torch::kFloat32);
        wf_moe_1wave_d512_f256_e32_k2_kernel<float, float><<<WAVE_GRID_64, WAVE_THREADS_256, 0, stream>>>(
            hc.data_ptr<float>(), ac.data_ptr<float>(),
            nw_v, rwf.data_ptr<float>(), lb_v,
            shgf.data_ptr<float>(), shuf.data_ptr<float>(), shdf.data_ptr<float>(),
            rgf.data_ptr<float>(), ruf.data_ptr<float>(), rdf.data_ptr<float>(),
            h_out.data_ptr<float>(), idx_out.data_ptr<int64_t>(), M, (float)eps);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {h_out, idx_out};
}

// ============================================================================
// Op 14: sidewinder_lm_head_argmax_decode (M<=4, D=512; single-launch 1-wave 64-CTA!)
// ============================================================================

template <typename TA, typename TW>
__global__ __launch_bounds__(WAVE_THREADS_256, 1)
void lm_head_argmax_1wave_kernel(
    const TA* __restrict__ h_pack,  // [M, 512]
    const TW* __restrict__ emb_w,   // [V, 512]
    int64_t* __restrict__ out,      // [M]
    int M, int V
) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int half_id = tid >> 4;  // 0..15
    const int hlane = tid & 15;    // 0..15

    unsigned int sense0 = 0;
    if (tid == 0) {
        auto sens = cuda::atomic_ref<unsigned int, cuda::thread_scope_device>(g_sw_barrier_sense);
        sense0 = sens.load(cuda::memory_order_acquire);
    }

    float best_v[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    int best_i[4] = {0, 0, 0, 0};

    if (M <= 2) {
        // Register-cache this half-warp lane's exact 32 elements of h[0..M-1] -> ZERO SMEM reads in vocab loop!
        float h0[4][8];
        float h1[4][8];
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int v8 = hlane + step * 16;
            load8(h_pack, (size_t)v8, h0[step]);
            if (M > 1) load8(h_pack, (size_t)64 + v8, h1[step]);
        }
        for (int v = bid * 16 + half_id; v < V; v += 64 * 16) {
            const size_t row_v8 = (size_t)v * 64;
            float d0 = 0.f, d1 = 0.f;
            #pragma unroll
            for (int step = 0; step < 4; ++step) {
                const int v8 = hlane + step * 16;
                float wv[8];
                load8(emb_w, row_v8 + v8, wv);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float wj = wv[j];
                    d0 = fmaf(wj, h0[step][j], d0);
                    if (M > 1) d1 = fmaf(wj, h1[step][j], d1);
                }
            }
            d0 = half_warp_sum(d0);
            if (M > 1) d1 = half_warp_sum(d1);
            if (hlane == 0) {
                if (d0 > best_v[0] || (d0 == best_v[0] && v < best_i[0])) { best_v[0] = d0; best_i[0] = v; }
                if (M > 1 && (d1 > best_v[1] || (d1 == best_v[1] && v < best_i[1]))) { best_v[1] = d1; best_i[1] = v; }
            }
        }
    } else {
        __shared__ float s_h[4][512];
        for (int r = 0; r < M; ++r) {
            for (int i = tid; i < 512; i += 256) {
                s_h[r][i] = read_elem(h_pack, (size_t)r * 512 + i);
            }
        }
        __syncthreads();

        for (int v = bid * 16 + half_id; v < V; v += 64 * 16) {
            const size_t row_v8 = (size_t)v * 64;
            float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
            #pragma unroll
            for (int step = 0; step < 4; ++step) {
                const int v8 = hlane + step * 16;
                float wv[8];
                load8(emb_w, row_v8 + v8, wv);
                const int off = v8 * 8;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float wj = wv[j];
                    d0 = fmaf(wj, s_h[0][off + j], d0);
                    d1 = fmaf(wj, s_h[1][off + j], d1);
                    d2 = fmaf(wj, s_h[2][off + j], d2);
                    if (M > 3) d3 = fmaf(wj, s_h[3][off + j], d3);
                }
            }
            d0 = half_warp_sum(d0);
            d1 = half_warp_sum(d1);
            d2 = half_warp_sum(d2);
            if (M > 3) d3 = half_warp_sum(d3);

            if (hlane == 0) {
                if (d0 > best_v[0] || (d0 == best_v[0] && v < best_i[0])) { best_v[0] = d0; best_i[0] = v; }
                if (d1 > best_v[1] || (d1 == best_v[1] && v < best_i[1])) { best_v[1] = d1; best_i[1] = v; }
                if (d2 > best_v[2] || (d2 == best_v[2] && v < best_i[2])) { best_v[2] = d2; best_i[2] = v; }
                if (M > 3 && (d3 > best_v[3] || (d3 == best_v[3] && v < best_i[3]))) { best_v[3] = d3; best_i[3] = v; }
            }
        }
    }

    __shared__ float sm_v[4][16];
    __shared__ int sm_i[4][16];
    if (hlane == 0) {
        for (int r = 0; r < M; ++r) {
            sm_v[r][half_id] = best_v[r];
            sm_i[r][half_id] = best_i[r];
        }
    }
    __syncthreads();
    if (tid < M) {
        const int r = tid;
        float bv = -INFINITY;
        int bi = 0;
        for (int k = 0; k < 16; ++k) {
            const float cv = sm_v[r][k];
            const int ci = sm_i[r][k];
            if (cv > bv || (cv == bv && ci < bi)) { bv = cv; bi = ci; }
        }
        g_sw_argmax_val_ws[r * 64 + bid] = bv;
        g_sw_argmax_idx_ws[r * 64 + bid] = (int64_t)bi;
    }

    barrier_64(tid, sense0 + 1u);

    if (bid == 0 && wid < M) {
        const int r = wid;
        float v = g_sw_argmax_val_ws[r * 64 + lane];
        int idx = (int)g_sw_argmax_idx_ws[r * 64 + lane];
        const float v2 = g_sw_argmax_val_ws[r * 64 + 32 + lane];
        const int i2 = (int)g_sw_argmax_idx_ws[r * 64 + 32 + lane];
        if (v2 > v || (v2 == v && i2 < idx)) { v = v2; idx = i2; }
        warp_argmax_reduce(v, idx);
        if (lane == 0) out[r] = (int64_t)idx;
    }
}

template <typename TA, typename TW>
__global__ void lm_head_argmax_stage1_kernel(
    const TA* __restrict__ h_pack,  // [M, 512]
    const TW* __restrict__ emb_w,   // [V, 512]
    int M, int V
) {
    // 64 CTAs x 256 threads (16 half-warps/CTA); 100% bit-exact M=1..4!
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int half_id = tid >> 4;  // 0..15
    const int hlane = tid & 15;    // 0..15

    __shared__ float s_h[4][512];
    for (int r = 0; r < M; ++r) {
        for (int i = tid; i < 512; i += 256) {
            s_h[r][i] = read_elem(h_pack, (size_t)r * 512 + i);
        }
    }
    __syncthreads();

    float best_v[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    int64_t best_i[4] = {0, 0, 0, 0};

    for (int v = bid * 16 + half_id; v < V; v += 64 * 16) {
        const size_t row_v8 = (size_t)v * 64;
        float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int v8 = hlane + step * 16;
            float wv[8];
            load8(emb_w, row_v8 + v8, wv);
            const int off = v8 * 8;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float wj = wv[j];
                d0 = fmaf(wj, s_h[0][off + j], d0);
                if (M > 1) d1 = fmaf(wj, s_h[1][off + j], d1);
                if (M > 2) d2 = fmaf(wj, s_h[2][off + j], d2);
                if (M > 3) d3 = fmaf(wj, s_h[3][off + j], d3);
            }
        }
        d0 = half_warp_sum(d0);
        if (M > 1) d1 = half_warp_sum(d1);
        if (M > 2) d2 = half_warp_sum(d2);
        if (M > 3) d3 = half_warp_sum(d3);

        if (hlane == 0) {
            if (d0 > best_v[0] || (d0 == best_v[0] && v < best_i[0])) { best_v[0] = d0; best_i[0] = v; }
            if (M > 1 && (d1 > best_v[1] || (d1 == best_v[1] && v < best_i[1]))) { best_v[1] = d1; best_i[1] = v; }
            if (M > 2 && (d2 > best_v[2] || (d2 == best_v[2] && v < best_i[2]))) { best_v[2] = d2; best_i[2] = v; }
            if (M > 3 && (d3 > best_v[3] || (d3 == best_v[3] && v < best_i[3]))) { best_v[3] = d3; best_i[3] = v; }
        }
    }

    __shared__ float sm_v[4][16];
    __shared__ int64_t sm_i[4][16];
    if (hlane == 0) {
        for (int r = 0; r < M; ++r) {
            sm_v[r][half_id] = best_v[r];
            sm_i[r][half_id] = best_i[r];
        }
    }
    __syncthreads();
    if (tid < M) {
        const int r = tid;
        float bv = -INFINITY;
        int64_t bi = 0;
        for (int k = 0; k < 16; ++k) {
            const float cv = sm_v[r][k];
            const int64_t ci = sm_i[r][k];
            if (cv > bv || (cv == bv && ci < bi)) { bv = cv; bi = ci; }
        }
        g_sw_argmax_val_ws[r * 64 + bid] = bv;
        g_sw_argmax_idx_ws[r * 64 + bid] = bi;
    }
}

__global__ void lm_head_argmax_stage2_kernel(int64_t* __restrict__ out, int M) {
    // 1 block of 64 threads; loops r < M cleanly
    const int tid = threadIdx.x;
    __shared__ float s_v[64];
    __shared__ int64_t s_i[64];
    for (int r = 0; r < M; ++r) {
        s_v[tid] = g_sw_argmax_val_ws[r * 64 + tid];
        s_i[tid] = g_sw_argmax_idx_ws[r * 64 + tid];
        __syncthreads();
        if (tid == 0) {
            float bv = -INFINITY;
            int64_t bi = 0;
            for (int k = 0; k < 64; ++k) {
                if (s_v[k] > bv || (s_v[k] == bv && s_i[k] < bi)) { bv = s_v[k]; bi = s_i[k]; }
            }
            out[r] = bi;
        }
        __syncthreads();
    }
}

torch::Tensor lm_head_argmax_decode(torch::Tensor h_pack, torch::Tensor emb_w) {
    auto hc = h_pack.contiguous();
    auto ec = emb_w.contiguous();
    const int M = (int)hc.size(0);
    const int V = (int)ec.size(0);
    auto out = torch::empty({M}, hc.options().dtype(torch::kInt64));
    if (M == 0 || V == 0) return out;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const bool use_1wave = get_sm_count() >= WAVE_GRID_64;

    const bool h_bf16 = hc.scalar_type() == torch::kBFloat16;
    const bool e_bf16 = ec.scalar_type() == torch::kBFloat16;
    auto launch = [&](auto* hp, auto* ep) {
        using TA = typename std::remove_const<typename std::remove_pointer<decltype(hp)>::type>::type;
        using TW = typename std::remove_const<typename std::remove_pointer<decltype(ep)>::type>::type;
        if (use_1wave) {
            lm_head_argmax_1wave_kernel<TA, TW><<<WAVE_GRID_64, WAVE_THREADS_256, 0, stream>>>(
                hp, ep, out.data_ptr<int64_t>(), M, V);
        } else {
            lm_head_argmax_stage1_kernel<TA, TW><<<64, 256, 0, stream>>>(hp, ep, M, V);
            lm_head_argmax_stage2_kernel<<<1, 64, 0, stream>>>(out.data_ptr<int64_t>(), M);
        }
    };
    if (h_bf16 && e_bf16) {
        launch(
            reinterpret_cast<const __nv_bfloat16*>(hc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(ec.data_ptr<at::BFloat16>()));
    } else if (h_bf16 && !e_bf16) {
        launch(
            reinterpret_cast<const __nv_bfloat16*>(hc.data_ptr<at::BFloat16>()),
            ec.data_ptr<float>());
    } else {
        auto ef = ec.to(torch::kFloat32);
        launch(hc.data_ptr<float>(), ef.data_ptr<float>());
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

// ============================================================================
// Op 15: sidewinder_dense_swiglu_decode (1-wave 64-CTA, M<=2, D=512, F<=1280)
//   Fuses: optional Stage1DraftAdapter(row=draft_row_idx) + in_norm + SwiGLU(F) + resid + optional final_norm
//   Loads Prelude(1024) or Coda(1280) weights ONCE across M<=2 rows; 100% bit-exact M=2 == M=1!
// ============================================================================

template <typename TA, typename TW>
__global__ __launch_bounds__(WAVE_THREADS_256, 1)
void dense_swiglu_1wave_d512_kernel(
    const TA* __restrict__ h_pack,      // [M, 512]
    Vec1D in_norm_w,                    // [512]
    const TW* __restrict__ w_gate,      // [F, 512]
    const TW* __restrict__ w_up,        // [F, 512]
    const TW* __restrict__ w_down,      // [512, F]
    Vec1D final_norm_w,                 // [512] or empty
    const TW* __restrict__ draft_w1,    // [64, 512] or nullptr
    const TW* __restrict__ draft_w2,    // [512, 64] or nullptr
    TA* __restrict__ out,               // [M, 512]
    int M,
    int F,
    int draft_row_idx,
    bool has_final_norm,
    float eps
) {
    const int bid = blockIdx.x;   // 0..63
    const int tid = threadIdx.x;  // 0..255
    const int wid = tid >> 5;     // 0..7
    const int lane = tid & 31;
    const int half_id = tid >> 4; // 0..15
    const int hlane = tid & 15;

    unsigned int sense0 = 0;
    if (tid == 0) {
        auto sens = cuda::atomic_ref<unsigned int, cuda::thread_scope_device>(g_sw_barrier_sense);
        sense0 = sens.load(cuda::memory_order_acquire);
    }

    __shared__ float s_warp[8];
    __shared__ float s_h[512];
    __shared__ float s_u[512];
    __shared__ float s_mid[64];

    // ---- Phase 0: CTA r < M computes optional DraftAdapter + in_norm(h[r]) ----
    if (bid < M) {
        const int r = bid;
        float sq = 0.0f;
        for (int i = tid; i < 512; i += 256) {
            const float hv = read_elem(h_pack, (size_t)r * 512 + i);
            s_h[i] = hv;
            sq = fmaf(hv, hv, sq);
        }
        if (r == draft_row_idx && draft_w1 != nullptr && draft_w2 != nullptr) {
            const float ru = rsqrtf(block_sum<8>(sq, s_warp) * (1.0f / 512.0f) + eps);
            for (int i = tid; i < 512; i += 256) {
                s_u[i] = round_as<TA>(s_h[i] * ru);
            }
            __syncthreads();

            // draft_w1 [64, 512] @ s_u[512] -> SiLU -> s_mid[64]
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int row = p * 16 + half_id;
                const size_t w_v8 = (size_t)row * 64;
                float acc = 0.0f;
                #pragma unroll
                for (int step = 0; step < 4; ++step) {
                    const int v8 = hlane + step * 16;
                    float wv[8];
                    load8(draft_w1, w_v8 + v8, wv);
                    const float* up = s_u + v8 * 8;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) acc = fmaf(wv[j], up[j], acc);
                }
                acc = half_warp_sum(acc);
                if (hlane == 0) {
                    s_mid[row] = round_as<TA>(acc / (1.0f + expf(-acc)));
                }
            }
            __syncthreads();

            // draft_w2 [512, 64] @ s_mid[64] + s_h -> s_h[512]
            for (int p = 0; p < 32; ++p) {
                const int col = p * 16 + half_id;
                const size_t pb = (size_t)col * 32 + hlane * 2;
                const float2 w0 = load_pair(draft_w2, pb);
                const float2 w1 = load_pair(draft_w2, pb + 1);
                float acc = fmaf(w0.x, s_mid[hlane * 4 + 0],
                            fmaf(w0.y, s_mid[hlane * 4 + 1],
                            fmaf(w1.x, s_mid[hlane * 4 + 2],
                                 w1.y * s_mid[hlane * 4 + 3])));
                acc = half_warp_sum(acc);
                if (hlane == 0) {
                    s_h[col] = round_as<TA>(s_h[col] + acc);
                }
            }
            __syncthreads();

            sq = 0.0f;
            for (int i = tid; i < 512; i += 256) {
                const float hv = s_h[i];
                sq = fmaf(hv, hv, sq);
            }
        }
        const float inv = rsqrtf(block_sum<8>(sq, s_warp) * (1.0f / 512.0f) + eps);
        for (int i = tid; i < 512; i += 256) {
            const float hv = s_h[i];
            g_sw_dense_h_ws[r * 512 + i] = hv;
            g_sw_zm_ws[r * 512 + i] = round_as<TA>(hv * inv * in_norm_w[i]);
        }
    }

    barrier_64(tid, sense0 + 1u);

    // ---- Phase 1: w_gate [F, 512] & w_up [F, 512] loaded ONCE across M<=2 rows ----
    __shared__ float s_z[2][512];
    for (int r = 0; r < M; ++r) {
        for (int i = tid; i < 512; i += 256) {
            s_z[r][i] = g_sw_zm_ws[r * 512 + i];
        }
    }
    __syncthreads();

    const int n_tiles = F >> 4;  // F / 16 (64 for 1024, 80 for 1280)
    for (int tile = bid; tile < n_tiles; tile += WAVE_GRID_64) {
        const int row = tile * 16 + half_id;
        const size_t w_v8 = (size_t)row * 64;
        float dg0 = 0.f, du0 = 0.f, dg1 = 0.f, du1 = 0.f;
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int v8 = hlane + step * 16;
            float wg[8], wu[8];
            load8(w_gate, w_v8 + v8, wg);
            load8(w_up, w_v8 + v8, wu);
            const int off = v8 * 8;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                dg0 = fmaf(wg[j], s_z[0][off + j], dg0);
                du0 = fmaf(wu[j], s_z[0][off + j], du0);
            }
            if (M > 1) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    dg1 = fmaf(wg[j], s_z[1][off + j], dg1);
                    du1 = fmaf(wu[j], s_z[1][off + j], du1);
                }
            }
        }
        dg0 = half_warp_sum(dg0);
        du0 = half_warp_sum(du0);
        if (M > 1) {
            dg1 = half_warp_sum(dg1);
            du1 = half_warp_sum(du1);
        }
        if (hlane == 0) {
            g_sw_dense_act_ws[0 * F + row] = round_as<TA>((dg0 / (1.0f + expf(-dg0))) * du0);
            if (M > 1) g_sw_dense_act_ws[1 * F + row] = round_as<TA>((dg1 / (1.0f + expf(-dg1))) * du1);
        }
    }

    barrier_64(tid, sense0 + 2u);

    // ---- Phase 2: w_down [512, F] loaded ONCE across M<=2 rows + resid ----
    __shared__ float s_act[2][1280];
    for (int r = 0; r < M; ++r) {
        for (int i = tid; i < F; i += 256) {
            s_act[r][i] = g_sw_dense_act_ws[r * F + i];
        }
    }
    __syncthreads();

    const int col = (bid << 3) + wid;  // 0..511 exact across 64 CTAs x 8 warps!
    const int F_v8 = F >> 3;           // 128 for 1024, 160 for 1280
    const size_t wd_base = (size_t)col * F_v8;
    float a0 = 0.f, a1 = 0.f;
    for (int v8 = lane; v8 < F_v8; v8 += 32) {
        float wd[8];
        load8(w_down, wd_base + v8, wd);
        const int off = v8 * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            a0 = fmaf(wd[j], s_act[0][off + j], a0);
            if (M > 1) a1 = fmaf(wd[j], s_act[1][off + j], a1);
        }
    }
    a0 = warp_sum(a0);
    if (M > 1) a1 = warp_sum(a1);

    if (!has_final_norm) {
        if (lane == 0) {
            write_elem(out, (size_t)0 * 512 + col, g_sw_dense_h_ws[0 * 512 + col] + a0);
            if (M > 1) write_elem(out, (size_t)1 * 512 + col, g_sw_dense_h_ws[1 * 512 + col] + a1);
        }
        return;
    }

    if (lane == 0) {
        g_sw_dense_h_ws[0 * 512 + col] = round_as<TA>(g_sw_dense_h_ws[0 * 512 + col] + a0);
        if (M > 1) g_sw_dense_h_ws[1 * 512 + col] = round_as<TA>(g_sw_dense_h_ws[1 * 512 + col] + a1);
    }

    barrier_64(tid, sense0 + 3u);

    // ---- Phase 3: CTA r < M applies final_norm and writes out[r] ----
    if (bid < M) {
        const int r = bid;
        const float x0 = g_sw_dense_h_ws[r * 512 + tid];
        const float x1 = g_sw_dense_h_ws[r * 512 + 256 + tid];
        const float inv = rsqrtf(block_sum<8>(fmaf(x0, x0, x1 * x1), s_warp) * (1.0f / 512.0f) + eps);
        write_elem(out, (size_t)r * 512 + tid, x0 * inv * final_norm_w[tid]);
        write_elem(out, (size_t)r * 512 + 256 + tid, x1 * inv * final_norm_w[256 + tid]);
    }
}

torch::Tensor dense_swiglu_decode(
    torch::Tensor h_pack, torch::Tensor in_norm_w,
    torch::Tensor w_gate, torch::Tensor w_up, torch::Tensor w_down,
    torch::Tensor final_norm_w, torch::Tensor draft_w1, torch::Tensor draft_w2,
    int64_t draft_row_idx, double eps
) {
    TORCH_CHECK(get_sm_count() >= WAVE_GRID_64, "Requires >= 64 SMs for 1-wave dense SwiGLU decode");
    auto hc = h_pack.contiguous();
    auto inw = in_norm_w.contiguous();
    auto wg = w_gate.contiguous();
    auto wu = w_up.contiguous();
    auto wd = w_down.contiguous();
    const bool has_final = final_norm_w.numel() == 512;
    auto fnw = has_final ? final_norm_w.contiguous() : final_norm_w;
    const bool has_draft = (draft_row_idx >= 0) && (draft_w1.numel() > 0) && (draft_w2.numel() > 0);
    auto dw1 = has_draft ? draft_w1.contiguous() : draft_w1;
    auto dw2 = has_draft ? draft_w2.contiguous() : draft_w2;

    const int M = (int)hc.size(0);
    const int F = (int)wg.size(0);
    auto out = torch::empty_like(hc);
    if (M == 0) return out;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const Vec1D in_v = make_vec1d(inw);
    const Vec1D fn_v = make_vec1d(fnw);
    const bool h_bf16 = hc.scalar_type() == torch::kBFloat16;
    const bool w_bf16 = wg.scalar_type() == torch::kBFloat16 && wu.scalar_type() == torch::kBFloat16 && wd.scalar_type() == torch::kBFloat16
                     && (!has_draft || (dw1.scalar_type() == torch::kBFloat16 && dw2.scalar_type() == torch::kBFloat16));

    if (h_bf16 && w_bf16) {
        dense_swiglu_1wave_d512_kernel<__nv_bfloat16, __nv_bfloat16><<<WAVE_GRID_64, WAVE_THREADS_256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(hc.data_ptr<at::BFloat16>()), in_v,
            reinterpret_cast<const __nv_bfloat16*>(wg.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(wu.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(wd.data_ptr<at::BFloat16>()), fn_v,
            has_draft ? reinterpret_cast<const __nv_bfloat16*>(dw1.data_ptr<at::BFloat16>()) : nullptr,
            has_draft ? reinterpret_cast<const __nv_bfloat16*>(dw2.data_ptr<at::BFloat16>()) : nullptr,
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            M, F, (int)draft_row_idx, has_final, (float)eps);
    } else if (h_bf16) {
        auto wgf = wg.to(torch::kFloat32);
        auto wuf = wu.to(torch::kFloat32);
        auto wdf = wd.to(torch::kFloat32);
        auto d1f = has_draft ? dw1.to(torch::kFloat32) : dw1;
        auto d2f = has_draft ? dw2.to(torch::kFloat32) : dw2;
        dense_swiglu_1wave_d512_kernel<__nv_bfloat16, float><<<WAVE_GRID_64, WAVE_THREADS_256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(hc.data_ptr<at::BFloat16>()), in_v,
            wgf.data_ptr<float>(), wuf.data_ptr<float>(), wdf.data_ptr<float>(), fn_v,
            has_draft ? d1f.data_ptr<float>() : nullptr,
            has_draft ? d2f.data_ptr<float>() : nullptr,
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            M, F, (int)draft_row_idx, has_final, (float)eps);
    } else {
        auto wgf = wg.to(torch::kFloat32);
        auto wuf = wu.to(torch::kFloat32);
        auto wdf = wd.to(torch::kFloat32);
        auto d1f = has_draft ? dw1.to(torch::kFloat32) : dw1;
        auto d2f = has_draft ? dw2.to(torch::kFloat32) : dw2;
        dense_swiglu_1wave_d512_kernel<float, float><<<WAVE_GRID_64, WAVE_THREADS_256, 0, stream>>>(
            hc.data_ptr<float>(), in_v,
            wgf.data_ptr<float>(), wuf.data_ptr<float>(), wdf.data_ptr<float>(), fn_v,
            has_draft ? d1f.data_ptr<float>() : nullptr,
            has_draft ? d2f.data_ptr<float>() : nullptr,
            out.data_ptr<float>(),
            M, F, (int)draft_row_idx, has_final, (float)eps);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

bool has_wave_sm64() {
    return get_sm_count() >= WAVE_GRID_64;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("rmsnorm_fwd", &rmsnorm_fwd);
    m.def("rmsnorm_bwd", &rmsnorm_bwd);
    m.def("swiglu_fwd", &swiglu_fwd);
    m.def("swiglu_bwd", &swiglu_bwd);
    m.def("swiglu_interleaved_fwd", &swiglu_interleaved_fwd);
    m.def("swiglu_interleaved_bwd", &swiglu_interleaved_bwd);
    m.def("qk_norm_rope_fwd", &qk_norm_rope_fwd);
    m.def("qk_norm_rope_bwd", &qk_norm_rope_bwd);
    m.def("stage_rms_pair_cat_fwd", &stage_rms_pair_cat_fwd);
    m.def("stage_rms_pair_cat_bwd", &stage_rms_pair_cat_bwd);
    m.def("sigmoid_blend_fwd", &sigmoid_blend_fwd);
    m.def("sigmoid_blend_bwd", &sigmoid_blend_bwd);
    m.def("mlp_norm_delta_cat_fwd", &mlp_norm_delta_cat_fwd);
    m.def("mlp_norm_delta_cat_bwd", &mlp_norm_delta_cat_bwd);
    m.def("moe_permute_fwd", &moe_permute_fwd);
    m.def("moe_permute_bwd", &moe_permute_bwd);
    m.def("moe_unpermute_add_fwd", &moe_unpermute_add_fwd);
    m.def("moe_unpermute_add_bwd", &moe_unpermute_add_bwd);
    m.def("dual_ce_kl_fwd", &dual_ce_kl_fwd);
    m.def("dual_ce_kl_bwd", &dual_ce_kl_bwd);
    m.def("wavefront_sync_anchor_decode", &wavefront_sync_anchor_decode);
    m.def("wavefront_attn_decode", &wavefront_attn_decode);
    m.def("wavefront_moe_decode", &wavefront_moe_decode);
    m.def("lm_head_argmax_decode", &lm_head_argmax_decode);
    m.def("dense_swiglu_decode", &dense_swiglu_decode);
    m.def("has_wave_sm64", &has_wave_sm64);
}
