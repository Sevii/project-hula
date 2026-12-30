// Blackwell (sm_120) Fused CUDA Kernels for Scorpion-32M ("Adversarial Thesis-Antithesis Loop").
//
// Zero-atomic, deterministic, 128-bit vectorized forward & backward kernels (BF16/FP32, FP32 internal math):
//
// Training & General Sequence Ops (torch.library.custom_op + torch.compile fullgraph=True):
//   1. scorpion_mhc_read_norm        : Fused u_a = sum_k(lanes[k]*alpha_a[k]) + RMSNorm(u_a, w) fwd + bwd
//   2. scorpion_q_norm_rope          : Fused transpose + PerHeadRMSNorm(Q) + PartialRoPE fwd + zero-atomic bwd
//   3. scorpion_belief_orth_norm     : Zero-alloc tok_emb[top1] normalize + orth/echo proj + skeptic attn_norm fwd + bwd
//   4. scorpion_mlp_norm_delta_cat   : Fused RMSNorm(h, w) + cat(z_m, RMS_free(h - h_sync)) fwd + zero-atomic bwd
//   5. scorpion_moe_permute          : Deterministic zero-atomic counting sort (K in {1,2}, E<=32) + 128-bit gather
//   6. scorpion_swiglu_interleaved   : 128-bit fused chunk+SwiGLU on grouped_mm [M, 2*H] -> [M, H] fwd + bwd
//   7. scorpion_moe_unpermute_add    : Fused h_resid + [y_shared] + sum_k w_k*out[p_k] (K in {1,2}) fwd + bwd
//   8. scorpion_referee_rms_cat      : Fused cat(RMS(u_pos), RMS(u_neg), RMS(u_pos - u_neg)) fwd + bwd
//   9. scorpion_referee_merge_delta  : 128-bit sigmoid/veto blend(u_pos, u_neg) - u_m fwd + bwd
//  10. scorpion_lane_pool            : Fused 4-lane RMS-gated softmax readout pool fwd + zero-atomic bwd
//
// B=1 Decode 1-Wave 64-CTA Persistent Kernels (zero-cast native BF16 & FP32 weights):
//  11. scorpion_belief_probe_orth_decode : final_norm + tok_emb argmax + normalize + orth/echo + skeptic attn_norm
//  12. scorpion_skeptic_moe_decode       : mlp_norm + delta_rms + router(16) + top1 + Switch softmax + SwiGLU(256) + resid
//  13. scorpion_referee_decode           : 3x RMS + w_ref_down(256) + SiLU + w_ref_up(512) + sigmoid/veto + blend - u_m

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
constexpr int MOE_CHUNK = 64;

// Static workspaces for zero-allocation B=1 1-wave decode
__device__ unsigned int g_sc_barrier_arrival = 0;
__device__ unsigned int g_sc_barrier_sense = 0;
__device__ float g_sc_probe_ws[512];
__device__ float g_sc_argmax_val_ws[64];
__device__ int g_sc_argmax_idx_ws[64];
__device__ float g_sc_zm_ws[512];
__device__ int64_t g_sc_idx_ws[2];
__device__ float g_sc_w_ws[2];
__device__ float g_sc_act_ws[256];
__device__ float g_sc_ref_in_ws[1536];
__device__ float g_sc_zref_ws[256];

// Zero-copy FP32/BF16 1D vector view
struct Vec1D {
    const float* f;
    const __nv_bfloat16* b;
    __device__ __forceinline__ float operator[](size_t i) const {
        return (f != nullptr) ? f[i] : __bfloat162float(b[i]);
    }
};

static inline Vec1D make_vec1d(const torch::Tensor& t) {
    if (t.numel() == 0) return {nullptr, nullptr};
    if (t.scalar_type() == torch::kFloat32) return {t.data_ptr<float>(), nullptr};
    TORCH_CHECK(t.scalar_type() == torch::kBFloat16, "Vec1D expects float32 or bfloat16");
    return {nullptr, reinterpret_cast<const __nv_bfloat16*>(t.data_ptr<at::BFloat16>())};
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

__device__ __forceinline__ void barrier_64(int tid, unsigned int expected_sense) {
    __syncthreads();
    if (tid == 0) {
        auto arrival = cuda::atomic_ref<unsigned int, cuda::thread_scope_device>(g_sc_barrier_arrival);
        auto sense = cuda::atomic_ref<unsigned int, cuda::thread_scope_device>(g_sc_barrier_sense);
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

__global__ void reduce_2d_partials_kernel(
    const float* __restrict__ partial, float* __restrict__ out, int G, int D
) {
    const int col = blockIdx.x * 32 + threadIdx.x;
    const int ty = threadIdx.y;
    __shared__ float smem[8][32];
    float acc = 0.0f;
    if (col < D) {
        for (int g = ty; g < G; g += 8) acc += partial[(size_t)g * D + col];
    }
    smem[ty][threadIdx.x] = acc;
    __syncthreads();
    if (ty == 0 && col < D) {
        out[col] = smem[0][threadIdx.x] + smem[1][threadIdx.x] + smem[2][threadIdx.x] + smem[3][threadIdx.x]
                 + smem[4][threadIdx.x] + smem[5][threadIdx.x] + smem[6][threadIdx.x] + smem[7][threadIdx.x];
    }
}

static inline void launch_reduce_2d(const float* partial, float* out, int G, int D, cudaStream_t stream) {
    dim3 block(32, 8);
    dim3 grid((D + 31) / 32, 1);
    reduce_2d_partials_kernel<<<grid, block, 0, stream>>>(partial, out, G, D);
}

// ============================================================================
// Op 1: scorpion_mhc_read_norm (lanes [N,4,512], alpha_a [N,4], norm_w [512] -> z_a [N,512])
// ============================================================================

template <typename T>
__global__ void mhc_read_norm_fwd_d512_kernel(
    const T* __restrict__ lanes,
    const float* __restrict__ alpha_a,
    const float* __restrict__ w,
    T* __restrict__ z_out,
    T* __restrict__ ua_out,
    float* __restrict__ r_out,
    int N, float eps
) {
    // 1 warp/row, 8 warps = 256 threads/CTA, ZERO SMEM, ZERO __syncthreads()!
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + wid;
    if (row >= N) return;

    const float a0 = alpha_a[(size_t)row * 4 + 0];
    const float a1 = alpha_a[(size_t)row * 4 + 1];
    const float a2 = alpha_a[(size_t)row * 4 + 2];
    const float a3 = alpha_a[(size_t)row * 4 + 3];

    const size_t lb = (size_t)row * 4 * 64;
    float u0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float u1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const float a[4] = {a0, a1, a2, a3};
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float x0[8], x1[8];
        load8(lanes, lb + (size_t)k * 64 + lane, x0);
        load8(lanes, lb + (size_t)k * 64 + 32 + lane, x1);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            u0[i] = fmaf(a[k], x0[i], u0[i]);
            u1[i] = fmaf(a[k], x1[i], u1[i]);
        }
    }

    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        u0[i] = round_as<T>(u0[i]);
        u1[i] = round_as<T>(u1[i]);
        sq = fmaf(u0[i], u0[i], fmaf(u1[i], u1[i], sq));
    }
    const float r = __shfl_sync(0xffffffff, rsqrtf(warp_sum(sq) * (1.0f / 512.0f) + eps), 0);
    const size_t ob = (size_t)row * 64;
    if (ua_out != nullptr) {
        store8(ua_out, ob + lane, u0);
        store8(ua_out, ob + 32 + lane, u1);
        if (lane == 0) r_out[row] = r;
    }

    float w0[8], w1[8], z0[8], z1[8];
    load8(w, (size_t)lane, w0);
    load8(w, (size_t)(32 + lane), w1);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        z0[i] = u0[i] * r * w0[i];
        z1[i] = u1[i] * r * w1[i];
    }
    store8(z_out, ob + lane, z0);
    store8(z_out, ob + 32 + lane, z1);
}

template <typename T>
__global__ void mhc_read_norm_bwd_d512_persist_kernel(
    const T* __restrict__ lanes,
    const float* __restrict__ alpha_a,
    const float* __restrict__ w,
    const T* __restrict__ ua,
    const float* __restrict__ r_in,
    const T* __restrict__ dz,
    T* __restrict__ dlanes,
    float* __restrict__ dalpha_a,
    float* __restrict__ partial_dw,
    int N
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    float w0[8], w1[8];
    load8(w, (size_t)lane, w0);
    load8(w, (size_t)(32 + lane), w1);
    float dw0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float dw1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int row = blockIdx.x * 4 + wid; row < N; row += gridDim.x * 4) {
        const size_t ob = (size_t)row * 64;
        float u0[8], u1[8], g0[8], g1[8];
        load8(ua, ob + lane, u0);
        load8(ua, ob + 32 + lane, u1);
        load8(dz, ob + lane, g0);
        load8(dz, ob + 32 + lane, g1);

        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            dot = fmaf(g0[i] * w0[i], u0[i], fmaf(g1[i] * w1[i], u1[i], dot));
        }
        const float r = r_in[row];
        const float c = __shfl_sync(0xffffffff, warp_sum(dot), 0) * (r * r) * (1.0f / 512.0f);

        float du0[8], du1[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            du0[i] = r * (g0[i] * w0[i] - c * u0[i]);
            du1[i] = r * (g1[i] * w1[i] - c * u1[i]);
            dw0[i] = fmaf(g0[i], u0[i] * r, dw0[i]);
            dw1[i] = fmaf(g1[i], u1[i] * r, dw1[i]);
        }

        const size_t lb = (size_t)row * 4 * 64;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float ak = alpha_a[(size_t)row * 4 + k];
            float lk0[8], lk1[8], dl0[8], dl1[8];
            load8(lanes, lb + (size_t)k * 64 + lane, lk0);
            load8(lanes, lb + (size_t)k * 64 + 32 + lane, lk1);
            float da = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                da = fmaf(du0[i], lk0[i], fmaf(du1[i], lk1[i], da));
                dl0[i] = du0[i] * ak;
                dl1[i] = du1[i] * ak;
            }
            store8(dlanes, lb + (size_t)k * 64 + lane, dl0);
            store8(dlanes, lb + (size_t)k * 64 + 32 + lane, dl1);
            da = warp_sum(da);
            if (lane == 0) dalpha_a[(size_t)row * 4 + k] = da;
        }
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

std::vector<torch::Tensor> mhc_read_norm_fwd(
    torch::Tensor lanes, torch::Tensor alpha_a, torch::Tensor norm_w, double eps, bool need_saved
) {
    auto lc = lanes.contiguous();
    auto af = alpha_a.to(torch::kFloat32).contiguous();
    auto wf = norm_w.to(torch::kFloat32).contiguous();
    const int64_t N = lc.size(0);
    auto z = torch::empty({N, 512}, lc.options());
    auto ua = need_saved ? torch::empty({N, 512}, lc.options()) : torch::empty({0}, lc.options());
    auto r = need_saved
        ? torch::empty({N}, lc.options().dtype(torch::kFloat32))
        : torch::empty({0}, lc.options().dtype(torch::kFloat32));
    if (N == 0) return {z, ua, r};
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int blocks = (int)((N + 7) / 8);
    if (lc.scalar_type() == torch::kBFloat16) {
        mhc_read_norm_fwd_d512_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(lc.data_ptr<at::BFloat16>()),
            af.data_ptr<float>(), wf.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(z.data_ptr<at::BFloat16>()),
            need_saved ? reinterpret_cast<__nv_bfloat16*>(ua.data_ptr<at::BFloat16>()) : nullptr,
            need_saved ? r.data_ptr<float>() : nullptr, (int)N, (float)eps);
    } else {
        mhc_read_norm_fwd_d512_kernel<float><<<blocks, 256, 0, stream>>>(
            lc.data_ptr<float>(), af.data_ptr<float>(), wf.data_ptr<float>(),
            z.data_ptr<float>(), need_saved ? ua.data_ptr<float>() : nullptr,
            need_saved ? r.data_ptr<float>() : nullptr, (int)N, (float)eps);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {z, ua, r};
}

std::vector<torch::Tensor> mhc_read_norm_bwd(
    torch::Tensor lanes, torch::Tensor alpha_a, torch::Tensor norm_w,
    torch::Tensor ua, torch::Tensor r, torch::Tensor dz
) {
    auto lc = lanes.contiguous();
    auto af = alpha_a.to(torch::kFloat32).contiguous();
    auto wf = norm_w.to(torch::kFloat32).contiguous();
    auto uac = ua.contiguous();
    auto rc = r.contiguous();
    auto dzc = dz.contiguous();
    const int64_t N = lc.size(0);
    auto dl = torch::empty_like(lc);
    auto da = torch::empty({N, 4}, lc.options().dtype(torch::kFloat32));
    if (N == 0) return {dl, da, torch::zeros({512}, lc.options().dtype(torch::kFloat32))};
    auto dw = torch::empty({512}, lc.options().dtype(torch::kFloat32));

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int G = (int)std::min<int64_t>((N + 3) / 4, PERSIST_BLOCKS);
    auto partials = torch::empty({G, 512}, lc.options().dtype(torch::kFloat32));
    if (lc.scalar_type() == torch::kBFloat16) {
        mhc_read_norm_bwd_d512_persist_kernel<__nv_bfloat16><<<G, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(lc.data_ptr<at::BFloat16>()),
            af.data_ptr<float>(), wf.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(uac.data_ptr<at::BFloat16>()),
            rc.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(dzc.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(dl.data_ptr<at::BFloat16>()),
            da.data_ptr<float>(), partials.data_ptr<float>(), (int)N);
    } else {
        mhc_read_norm_bwd_d512_persist_kernel<float><<<G, 128, 0, stream>>>(
            lc.data_ptr<float>(), af.data_ptr<float>(), wf.data_ptr<float>(),
            uac.data_ptr<float>(), rc.data_ptr<float>(), dzc.data_ptr<float>(),
            dl.data_ptr<float>(), da.data_ptr<float>(), partials.data_ptr<float>(), (int)N);
    }
    launch_reduce_2d(partials.data_ptr<float>(), dw.data_ptr<float>(), G, 512, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dl, da, dw};
}

// ============================================================================
// Op 2: scorpion_q_norm_rope (q_proj [B,T,H,64] -> q_out [B,H,T,64])
// ============================================================================

template <typename T>
__global__ void q_norm_rope_fwd_d64_kernel(
    const T* __restrict__ q_in,
    Vec1D qw,
    Vec1D cos_t,
    Vec1D sin_t,
    T* __restrict__ q_out,
    float* __restrict__ qr_out,
    int B, int seq_len, int H, int rot_half, float eps
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + wid;
    if (row >= B * seq_len) return;
    const int b = row / seq_len;
    const int t = row % seq_len;
    const int h = blockIdx.y;

    const size_t in_pair = ((size_t)row * H + h) * 32 + lane;
    const size_t out_row = ((size_t)b * H + h) * seq_len + t;
    const size_t out_pair = out_row * 32 + lane;

    const float2 xv = load_pair(q_in, in_pair);
    const float sq = warp_sum(xv.x * xv.x + xv.y * xv.y);
    const float r = __shfl_sync(0xffffffff, rsqrtf(sq * (1.0f / 64.0f) + eps), 0);
    if (lane == 0 && qr_out != nullptr) qr_out[out_row] = r;

    const float xn0 = xv.x * r * qw[2 * lane];
    const float xn1 = xv.y * r * qw[2 * lane + 1];
    float y0 = xn0, y1 = xn1;
    if (lane < rot_half) {
        const float c = cos_t[(size_t)t * 32 + lane];
        const float s = sin_t[(size_t)t * 32 + lane];
        y0 = xn0 * c - xn1 * s;
        y1 = xn0 * s + xn1 * c;
    }
    store_pair(q_out, out_pair, y0, y1);
}

template <typename T>
__global__ void q_norm_rope_bwd_d64_persist_kernel(
    const T* __restrict__ q_in,
    const float* __restrict__ qw,
    const float* __restrict__ cos_t,
    const float* __restrict__ sin_t,
    const float* __restrict__ r_in,
    const T* __restrict__ dq_out,
    T* __restrict__ dq_in,
    float* __restrict__ partial_dw,
    int B, int seq_len, int H, int rot_half
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float2 wv = load_pair(qw, lane);
    float dw0 = 0.0f, dw1 = 0.0f;

    const size_t total = (size_t)B * H * seq_len;
    for (size_t idx = (size_t)blockIdx.x * 4 + wid; idx < total; idx += (size_t)gridDim.x * 4) {
        const int t = (int)(idx % seq_len);
        const size_t bh = idx / seq_len;
        const int h = (int)(bh % H);
        const int b = (int)(bh / H);
        const size_t in_pair = (((size_t)b * seq_len + t) * H + h) * 32 + lane;
        const size_t out_pair = idx * 32 + lane;

        const float2 xv = load_pair(q_in, in_pair);
        const float2 dyv = load_pair(dq_out, out_pair);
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
        store_pair(dq_in, in_pair, r * (dxn0 * wv.x - coeff * xv.x), r * (dxn1 * wv.y - coeff * xv.y));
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

std::vector<torch::Tensor> q_norm_rope_fwd(
    torch::Tensor q_in, torch::Tensor qw, torch::Tensor cos_in, torch::Tensor sin_in,
    int64_t rotary_dim, double eps, bool need_saved
) {
    auto qc = q_in.contiguous();
    auto qwc = qw.contiguous();
    auto cosc = cos_in.contiguous();
    auto sinc = sin_in.contiguous();
    const int64_t B = qc.size(0);
    const int64_t T = qc.size(1);
    const int64_t H = qc.size(2);
    auto q_out = torch::empty({B, H, T, 64}, qc.options());
    auto qr = need_saved
        ? torch::empty({B * H * T}, qc.options().dtype(torch::kFloat32))
        : torch::empty({0}, qc.options().dtype(torch::kFloat32));
    if (B * T == 0) return {q_out, qr};

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    dim3 grid((int)((B * T + 3) / 4), (int)H);
    const int rot_half = (int)(rotary_dim / 2);
    const Vec1D qw_v = make_vec1d(qwc);
    const Vec1D cos_v = make_vec1d(cosc);
    const Vec1D sin_v = make_vec1d(sinc);
    float* qr_p = need_saved ? qr.data_ptr<float>() : nullptr;

    if (qc.scalar_type() == torch::kBFloat16) {
        q_norm_rope_fwd_d64_kernel<__nv_bfloat16><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(qc.data_ptr<at::BFloat16>()),
            qw_v, cos_v, sin_v,
            reinterpret_cast<__nv_bfloat16*>(q_out.data_ptr<at::BFloat16>()),
            qr_p, (int)B, (int)T, (int)H, rot_half, (float)eps);
    } else {
        q_norm_rope_fwd_d64_kernel<float><<<grid, 128, 0, stream>>>(
            qc.data_ptr<float>(), qw_v, cos_v, sin_v,
            q_out.data_ptr<float>(), qr_p, (int)B, (int)T, (int)H, rot_half, (float)eps);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {q_out, qr};
}

std::vector<torch::Tensor> q_norm_rope_bwd(
    torch::Tensor q_in, torch::Tensor qw, torch::Tensor cos_in, torch::Tensor sin_in,
    torch::Tensor qr, torch::Tensor dq_out, int64_t rotary_dim
) {
    auto qc = q_in.contiguous();
    auto qwf = qw.to(torch::kFloat32).contiguous();
    auto qrc = qr.contiguous();
    auto dqc = dq_out.contiguous();
    const int64_t B = qc.size(0);
    const int64_t T = qc.size(1);
    const int64_t H = qc.size(2);
    auto cosf = cos_in.to(torch::kFloat32).contiguous().view({T, 32});
    auto sinf = sin_in.to(torch::kFloat32).contiguous().view({T, 32});
    auto dq = torch::empty_like(qc);
    if (B * T == 0) return {dq, torch::zeros({64}, qc.options().dtype(torch::kFloat32))};
    auto dqw = torch::empty({64}, qc.options().dtype(torch::kFloat32));

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int G = (int)std::min<int64_t>((B * H * T + 3) / 4, PERSIST_BLOCKS);
    auto part = torch::empty({G, 64}, qc.options().dtype(torch::kFloat32));
    const int rot_half = (int)(rotary_dim / 2);
    if (qc.scalar_type() == torch::kBFloat16) {
        q_norm_rope_bwd_d64_persist_kernel<__nv_bfloat16><<<G, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(qc.data_ptr<at::BFloat16>()),
            qwf.data_ptr<float>(), cosf.data_ptr<float>(), sinf.data_ptr<float>(),
            qrc.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(dqc.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(dq.data_ptr<at::BFloat16>()),
            part.data_ptr<float>(), (int)B, (int)T, (int)H, rot_half);
    } else {
        q_norm_rope_bwd_d64_persist_kernel<float><<<G, 128, 0, stream>>>(
            qc.data_ptr<float>(), qwf.data_ptr<float>(), cosf.data_ptr<float>(), sinf.data_ptr<float>(),
            qrc.data_ptr<float>(), dqc.data_ptr<float>(), dq.data_ptr<float>(),
            part.data_ptr<float>(), (int)B, (int)T, (int)H, rot_half);
    }
    launch_reduce_2d(part.data_ptr<float>(), dqw.data_ptr<float>(), G, 64, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dq, dqw};
}

// ============================================================================
// Op 3: scorpion_belief_orth_norm
//   Zero-alloc gather tok_emb[top1_ids] -> L2 normalize -> u_orth = (echo ? proj : u_pos - proj) -> RMSNorm(u_orth, w)
// ============================================================================

template <typename TA, typename TE>
__global__ void belief_orth_norm_fwd_d512_kernel(
    const TA* __restrict__ u_pos,     // [N, 512]
    const TE* __restrict__ tok_emb,   // [V, 512]
    const int64_t* __restrict__ top1, // [N]
    const float* __restrict__ norm_w, // [512]
    TA* __restrict__ u_orth_out,      // [N, 512]
    TA* __restrict__ za_out,          // [N, 512]
    float* __restrict__ r_out,        // [N] or nullptr
    int N, int mode_id, float eps
) {
    // 1 warp/row, 8 warps = 256 threads/CTA, ZERO SMEM, ZERO __syncthreads()!
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + wid;
    if (row >= N) return;

    const int64_t tid_row = top1[row];
    const size_t b64 = (size_t)row * 64;
    const size_t e64 = (size_t)tid_row * 64;

    float u0[8], u1[8], e0[8], e1[8], w0[8], w1[8];
    load8(u_pos, b64 + lane, u0);
    load8(u_pos, b64 + 32 + lane, u1);
    load8(tok_emb, e64 + lane, e0);
    load8(tok_emb, e64 + 32 + lane, e1);
    load8(norm_w, (size_t)lane, w0);
    load8(norm_w, (size_t)(32 + lane), w1);

    float sq_e = 0.0f, ue = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        sq_e = fmaf(e0[i], e0[i], fmaf(e1[i], e1[i], sq_e));
        ue = fmaf(u0[i], e0[i], fmaf(u1[i], e1[i], ue));
    }
    const float inv_l2 = __shfl_sync(0xffffffff, 1.0f / fmaxf(sqrtf(warp_sum(sq_e)), 1e-6f), 0);
    const float coeff = __shfl_sync(0xffffffff, warp_sum(ue), 0) * (inv_l2 * inv_l2);

    float o0[8], o1[8];
    float sq_o = 0.0f;
    if (mode_id == 1) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            o0[i] = round_as<TA>(coeff * e0[i]);
            o1[i] = round_as<TA>(coeff * e1[i]);
            sq_o = fmaf(o0[i], o0[i], fmaf(o1[i], o1[i], sq_o));
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            o0[i] = round_as<TA>(u0[i] - coeff * e0[i]);
            o1[i] = round_as<TA>(u1[i] - coeff * e1[i]);
            sq_o = fmaf(o0[i], o0[i], fmaf(o1[i], o1[i], sq_o));
        }
    }
    store8(u_orth_out, b64 + lane, o0);
    store8(u_orth_out, b64 + 32 + lane, o1);

    const float r = __shfl_sync(0xffffffff, rsqrtf(warp_sum(sq_o) * (1.0f / 512.0f) + eps), 0);
    if (lane == 0 && r_out != nullptr) r_out[row] = r;

    float z0[8], z1[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        z0[i] = o0[i] * r * w0[i];
        z1[i] = o1[i] * r * w1[i];
    }
    store8(za_out, b64 + lane, z0);
    store8(za_out, b64 + 32 + lane, z1);
}

template <typename TA, typename TE>
__global__ void belief_orth_norm_bwd_d512_persist_kernel(
    const TA* __restrict__ u_orth,
    const TE* __restrict__ tok_emb,
    const int64_t* __restrict__ top1,
    const float* __restrict__ norm_w,
    const float* __restrict__ r_in,
    const TA* __restrict__ du_orth_in,
    const TA* __restrict__ dza_in,
    TA* __restrict__ du_pos_out,
    float* __restrict__ partial_dw,
    int N, int mode_id
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    float w0[8], w1[8];
    load8(norm_w, (size_t)lane, w0);
    load8(norm_w, (size_t)(32 + lane), w1);
    float dw0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float dw1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int row = blockIdx.x * 4 + wid; row < N; row += gridDim.x * 4) {
        const size_t b64 = (size_t)row * 64;
        const size_t e64 = (size_t)top1[row] * 64;
        float o0[8], o1[8], e0[8], e1[8], g0[8], g1[8], d0[8], d1[8];
        load8(u_orth, b64 + lane, o0);
        load8(u_orth, b64 + 32 + lane, o1);
        load8(tok_emb, e64 + lane, e0);
        load8(tok_emb, e64 + 32 + lane, e1);
        if (dza_in != nullptr) {
            load8(dza_in, b64 + lane, g0);
            load8(dza_in, b64 + 32 + lane, g1);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) { g0[i] = 0.0f; g1[i] = 0.0f; }
        }
        if (du_orth_in != nullptr) {
            load8(du_orth_in, b64 + lane, d0);
            load8(du_orth_in, b64 + 32 + lane, d1);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) { d0[i] = 0.0f; d1[i] = 0.0f; }
        }

        float dot_z = 0.0f, sq_e = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            dot_z = fmaf(g0[i] * w0[i], o0[i], fmaf(g1[i] * w1[i], o1[i], dot_z));
            sq_e = fmaf(e0[i], e0[i], fmaf(e1[i], e1[i], sq_e));
        }
        const float r = r_in[row];
        const float cz = __shfl_sync(0xffffffff, warp_sum(dot_z), 0) * (r * r) * (1.0f / 512.0f);
        const float inv_l2 = __shfl_sync(0xffffffff, 1.0f / fmaxf(sqrtf(warp_sum(sq_e)), 1e-6f), 0);

        float dt0[8], dt1[8];
        float dt_e = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            dt0[i] = d0[i] + r * (g0[i] * w0[i] - cz * o0[i]);
            dt1[i] = d1[i] + r * (g1[i] * w1[i] - cz * o1[i]);
            dw0[i] = fmaf(g0[i], o0[i] * r, dw0[i]);
            dw1[i] = fmaf(g1[i], o1[i] * r, dw1[i]);
            dt_e = fmaf(dt0[i], e0[i], fmaf(dt1[i], e1[i], dt_e));
        }
        const float ce = __shfl_sync(0xffffffff, warp_sum(dt_e), 0) * (inv_l2 * inv_l2);

        float dp0[8], dp1[8];
        if (mode_id == 1) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                dp0[i] = ce * e0[i];
                dp1[i] = ce * e1[i];
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                dp0[i] = dt0[i] - ce * e0[i];
                dp1[i] = dt1[i] - ce * e1[i];
            }
        }
        store8(du_pos_out, b64 + lane, dp0);
        store8(du_pos_out, b64 + 32 + lane, dp1);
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

std::vector<torch::Tensor> belief_orth_norm_fwd(
    torch::Tensor u_pos, torch::Tensor tok_emb, torch::Tensor top1_ids,
    torch::Tensor norm_w, int64_t mode_id, double eps, bool need_saved
) {
    auto uc = u_pos.contiguous();
    auto ec = tok_emb.contiguous();
    auto tc = top1_ids.to(torch::kInt64).contiguous();
    auto wf = norm_w.to(torch::kFloat32).contiguous();
    const int64_t N = uc.size(0);
    auto u_orth = torch::empty_like(uc);
    auto za = torch::empty_like(uc);
    auto r = need_saved
        ? torch::empty({N}, uc.options().dtype(torch::kFloat32))
        : torch::empty({0}, uc.options().dtype(torch::kFloat32));
    if (N == 0) return {u_orth, za, r};

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int blocks = (int)((N + 7) / 8);
    float* r_p = need_saved ? r.data_ptr<float>() : nullptr;
    const bool u_bf = uc.scalar_type() == torch::kBFloat16;
    const bool e_bf = ec.scalar_type() == torch::kBFloat16;

    if (u_bf && e_bf) {
        belief_orth_norm_fwd_d512_kernel<__nv_bfloat16, __nv_bfloat16><<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(uc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(ec.data_ptr<at::BFloat16>()),
            tc.data_ptr<int64_t>(), wf.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(u_orth.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(za.data_ptr<at::BFloat16>()),
            r_p, (int)N, (int)mode_id, (float)eps);
    } else if (u_bf && !e_bf) {
        belief_orth_norm_fwd_d512_kernel<__nv_bfloat16, float><<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(uc.data_ptr<at::BFloat16>()),
            ec.data_ptr<float>(), tc.data_ptr<int64_t>(), wf.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(u_orth.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(za.data_ptr<at::BFloat16>()),
            r_p, (int)N, (int)mode_id, (float)eps);
    } else if (!u_bf && e_bf) {
        belief_orth_norm_fwd_d512_kernel<float, __nv_bfloat16><<<blocks, 256, 0, stream>>>(
            uc.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(ec.data_ptr<at::BFloat16>()),
            tc.data_ptr<int64_t>(), wf.data_ptr<float>(),
            u_orth.data_ptr<float>(), za.data_ptr<float>(),
            r_p, (int)N, (int)mode_id, (float)eps);
    } else {
        belief_orth_norm_fwd_d512_kernel<float, float><<<blocks, 256, 0, stream>>>(
            uc.data_ptr<float>(), ec.data_ptr<float>(), tc.data_ptr<int64_t>(), wf.data_ptr<float>(),
            u_orth.data_ptr<float>(), za.data_ptr<float>(),
            r_p, (int)N, (int)mode_id, (float)eps);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {u_orth, za, r};
}

std::vector<torch::Tensor> belief_orth_norm_bwd(
    torch::Tensor u_orth, torch::Tensor tok_emb, torch::Tensor top1_ids,
    torch::Tensor norm_w, torch::Tensor r, torch::Tensor du_orth, torch::Tensor dza, int64_t mode_id
) {
    auto oc = u_orth.contiguous();
    auto ec = tok_emb.contiguous();
    auto tc = top1_ids.to(torch::kInt64).contiguous();
    auto wf = norm_w.to(torch::kFloat32).contiguous();
    auto rc = r.contiguous();
    const bool has_do = du_orth.numel() > 0;
    const bool has_dz = dza.numel() > 0;
    auto doc = has_do ? du_orth.contiguous() : du_orth;
    auto dzc = has_dz ? dza.contiguous() : dza;
    const int64_t N = oc.size(0);
    auto dup = torch::empty_like(oc);
    if (N == 0) return {dup, torch::zeros({512}, oc.options().dtype(torch::kFloat32))};
    auto dw = torch::empty({512}, oc.options().dtype(torch::kFloat32));

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int G = (int)std::min<int64_t>((N + 3) / 4, PERSIST_BLOCKS);
    auto part = torch::empty({G, 512}, oc.options().dtype(torch::kFloat32));
    const bool u_bf = oc.scalar_type() == torch::kBFloat16;
    const bool e_bf = ec.scalar_type() == torch::kBFloat16;

    if (u_bf && e_bf) {
        belief_orth_norm_bwd_d512_persist_kernel<__nv_bfloat16, __nv_bfloat16><<<G, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(oc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(ec.data_ptr<at::BFloat16>()),
            tc.data_ptr<int64_t>(), wf.data_ptr<float>(), rc.data_ptr<float>(),
            has_do ? reinterpret_cast<const __nv_bfloat16*>(doc.data_ptr<at::BFloat16>()) : nullptr,
            has_dz ? reinterpret_cast<const __nv_bfloat16*>(dzc.data_ptr<at::BFloat16>()) : nullptr,
            reinterpret_cast<__nv_bfloat16*>(dup.data_ptr<at::BFloat16>()),
            part.data_ptr<float>(), (int)N, (int)mode_id);
    } else if (u_bf && !e_bf) {
        belief_orth_norm_bwd_d512_persist_kernel<__nv_bfloat16, float><<<G, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(oc.data_ptr<at::BFloat16>()),
            ec.data_ptr<float>(), tc.data_ptr<int64_t>(), wf.data_ptr<float>(), rc.data_ptr<float>(),
            has_do ? reinterpret_cast<const __nv_bfloat16*>(doc.data_ptr<at::BFloat16>()) : nullptr,
            has_dz ? reinterpret_cast<const __nv_bfloat16*>(dzc.data_ptr<at::BFloat16>()) : nullptr,
            reinterpret_cast<__nv_bfloat16*>(dup.data_ptr<at::BFloat16>()),
            part.data_ptr<float>(), (int)N, (int)mode_id);
    } else if (!u_bf && e_bf) {
        belief_orth_norm_bwd_d512_persist_kernel<float, __nv_bfloat16><<<G, 128, 0, stream>>>(
            oc.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(ec.data_ptr<at::BFloat16>()),
            tc.data_ptr<int64_t>(), wf.data_ptr<float>(), rc.data_ptr<float>(),
            has_do ? doc.data_ptr<float>() : nullptr,
            has_dz ? dzc.data_ptr<float>() : nullptr,
            dup.data_ptr<float>(), part.data_ptr<float>(), (int)N, (int)mode_id);
    } else {
        belief_orth_norm_bwd_d512_persist_kernel<float, float><<<G, 128, 0, stream>>>(
            oc.data_ptr<float>(), ec.data_ptr<float>(), tc.data_ptr<int64_t>(), wf.data_ptr<float>(),
            rc.data_ptr<float>(), has_do ? doc.data_ptr<float>() : nullptr,
            has_dz ? dzc.data_ptr<float>() : nullptr,
            dup.data_ptr<float>(), part.data_ptr<float>(), (int)N, (int)mode_id);
    }
    launch_reduce_2d(part.data_ptr<float>(), dw.data_ptr<float>(), G, 512, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dup, dw};
}

// ============================================================================
// Op 4: scorpion_mlp_norm_delta_cat (z_m = RMSNorm(h, w), router_in = cat(z_m, RMS_free(h - h_sync)))
// ============================================================================

template <typename T>
__global__ void mlp_norm_delta_cat_fwd_d512_kernel(
    const T* __restrict__ h, const T* __restrict__ h_sync, const float* __restrict__ w,
    T* __restrict__ zm_out, T* __restrict__ router_in,
    float* __restrict__ rh_out, float* __restrict__ rd_out, int N, float eps
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + wid;
    if (row >= N) return;

    const size_t b64 = (size_t)row * 64;
    const size_t b128 = (size_t)row * 128;
    float h0[8], h1[8], a0[8], a1[8], w0[8], w1[8], d0[8], d1[8];
    load8(h, b64 + lane, h0);
    load8(h, b64 + 32 + lane, h1);
    load8(h_sync, b64 + lane, a0);
    load8(h_sync, b64 + 32 + lane, a1);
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
    if (lane == 0 && rh_out != nullptr) { rh_out[row] = rh; rd_out[row] = rd; }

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
    const T* __restrict__ h, const T* __restrict__ h_sync, const float* __restrict__ w,
    const float* __restrict__ rh_in, const float* __restrict__ rd_in,
    const T* __restrict__ dzm_in, const T* __restrict__ drouter_in,
    T* __restrict__ dh_out, T* __restrict__ ds_out, float* __restrict__ partial_dw, int N
) {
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
        load8(h_sync, b64 + lane, a0);
        load8(h_sync, b64 + 32 + lane, a1);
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
            da0[i] = -dd0; da1[i] = -dd1;
            dw0[i] = fmaf(gz0[i], h0[i] * rh, dw0[i]);
            dw1[i] = fmaf(gz1[i], h1[i] * rh, dw1[i]);
        }
        store8(dh_out, b64 + lane, dh0);
        store8(dh_out, b64 + 32 + lane, dh1);
        store8(ds_out, b64 + lane, da0);
        store8(ds_out, b64 + 32 + lane, da1);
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
    torch::Tensor h, torch::Tensor h_sync, torch::Tensor norm_w, double eps, bool need_saved
) {
    auto hc = h.contiguous();
    auto ac = h_sync.contiguous();
    auto wf = norm_w.to(torch::kFloat32).contiguous();
    const int64_t N = hc.size(0);
    auto zm = torch::empty_like(hc);
    auto ri = torch::empty({N, 1024}, hc.options());
    auto rh = need_saved ? torch::empty({N}, hc.options().dtype(torch::kFloat32)) : torch::empty({0}, hc.options().dtype(torch::kFloat32));
    auto rd = need_saved ? torch::empty({N}, hc.options().dtype(torch::kFloat32)) : torch::empty({0}, hc.options().dtype(torch::kFloat32));
    if (N == 0) return {zm, ri, rh, rd};
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int blocks = (int)((N + 7) / 8);
    if (hc.scalar_type() == torch::kBFloat16) {
        mlp_norm_delta_cat_fwd_d512_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(hc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(ac.data_ptr<at::BFloat16>()),
            wf.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(zm.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(ri.data_ptr<at::BFloat16>()),
            need_saved ? rh.data_ptr<float>() : nullptr,
            need_saved ? rd.data_ptr<float>() : nullptr, (int)N, (float)eps);
    } else {
        mlp_norm_delta_cat_fwd_d512_kernel<float><<<blocks, 256, 0, stream>>>(
            hc.data_ptr<float>(), ac.data_ptr<float>(), wf.data_ptr<float>(),
            zm.data_ptr<float>(), ri.data_ptr<float>(),
            need_saved ? rh.data_ptr<float>() : nullptr,
            need_saved ? rd.data_ptr<float>() : nullptr, (int)N, (float)eps);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {zm, ri, rh, rd};
}

std::vector<torch::Tensor> mlp_norm_delta_cat_bwd(
    torch::Tensor h, torch::Tensor h_sync, torch::Tensor norm_w,
    torch::Tensor rh, torch::Tensor rd, torch::Tensor dzm, torch::Tensor drouter_in
) {
    auto hc = h.contiguous();
    auto ac = h_sync.contiguous();
    auto wf = norm_w.to(torch::kFloat32).contiguous();
    auto rhc = rh.contiguous();
    auto rdc = rd.contiguous();
    const bool has_dz = dzm.numel() > 0;
    const bool has_dr = drouter_in.numel() > 0;
    auto dzc = has_dz ? dzm.contiguous() : dzm;
    auto drc = has_dr ? drouter_in.contiguous() : drouter_in;
    const int64_t N = hc.size(0);
    auto dh = torch::empty_like(hc);
    auto ds = torch::empty_like(ac);
    if (N == 0) return {dh, ds, torch::zeros({512}, hc.options().dtype(torch::kFloat32))};
    auto dw = torch::empty({512}, hc.options().dtype(torch::kFloat32));

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int G = (int)std::min<int64_t>((N + 3) / 4, PERSIST_BLOCKS);
    auto part = torch::empty({G, 512}, hc.options().dtype(torch::kFloat32));
    if (hc.scalar_type() == torch::kBFloat16) {
        mlp_norm_delta_cat_bwd_d512_persist_kernel<__nv_bfloat16><<<G, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(hc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(ac.data_ptr<at::BFloat16>()),
            wf.data_ptr<float>(), rhc.data_ptr<float>(), rdc.data_ptr<float>(),
            has_dz ? reinterpret_cast<const __nv_bfloat16*>(dzc.data_ptr<at::BFloat16>()) : nullptr,
            has_dr ? reinterpret_cast<const __nv_bfloat16*>(drc.data_ptr<at::BFloat16>()) : nullptr,
            reinterpret_cast<__nv_bfloat16*>(dh.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(ds.data_ptr<at::BFloat16>()),
            part.data_ptr<float>(), (int)N);
    } else {
        mlp_norm_delta_cat_bwd_d512_persist_kernel<float><<<G, 128, 0, stream>>>(
            hc.data_ptr<float>(), ac.data_ptr<float>(), wf.data_ptr<float>(),
            rhc.data_ptr<float>(), rdc.data_ptr<float>(),
            has_dz ? dzc.data_ptr<float>() : nullptr,
            has_dr ? drc.data_ptr<float>() : nullptr,
            dh.data_ptr<float>(), ds.data_ptr<float>(), part.data_ptr<float>(), (int)N);
    }
    launch_reduce_2d(part.data_ptr<float>(), dw.data_ptr<float>(), G, 512, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dh, ds, dw};
}

// ============================================================================
// Op 5: scorpion_moe_permute (K in {1, 2}, E <= 32; deterministic zero-atomic counting sort + 128-bit gather)
// ============================================================================

__global__ void moe_count_blocks_k_kernel(
    const int64_t* __restrict__ idx, int32_t* __restrict__ block_cnt, int N, int K, int E
) {
    const int b = blockIdx.x;
    const int e = threadIdx.x;
    const int t0 = b * MOE_CHUNK;
    const int t1 = min(N, t0 + MOE_CHUNK);
    const int n_slots = (t1 - t0) * K;
    __shared__ int32_t s_idx[MOE_CHUNK * 2];
    for (int i = e; i < n_slots; i += 32) s_idx[i] = (int32_t)idx[(size_t)t0 * K + i];
    __syncwarp();
    if (e < E) {
        int cnt = 0;
        for (int i = 0; i < n_slots; ++i) cnt += (s_idx[i] == e);
        block_cnt[b * E + e] = cnt;
    }
}

__global__ void moe_prefix_sum_kernel(
    int32_t* __restrict__ block_offs, int32_t* __restrict__ offs_out, int G, int E
) {
    const int e = threadIdx.x;
    int total = 0;
    if (e < E) {
        for (int b = 0; b < G; ++b) {
            const int c = block_offs[b * E + e];
            block_offs[b * E + e] = total;
            total += c;
        }
    }
    int incl = total;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int v = __shfl_up_sync(0xffffffff, incl, off);
        if (e >= off) incl += v;
    }
    const int base = incl - total;
    if (e < E) {
        offs_out[e] = incl;
        for (int b = 0; b < G; ++b) block_offs[b * E + e] += base;
    }
}

__global__ void moe_assign_slots_k_kernel(
    const int64_t* __restrict__ idx, const int32_t* __restrict__ block_offs,
    int32_t* __restrict__ sorted_tok, int32_t* __restrict__ tok_to_sorted, int N, int K, int E
) {
    const int b = blockIdx.x;
    const int e = threadIdx.x;
    const int t0 = b * MOE_CHUNK;
    const int t1 = min(N, t0 + MOE_CHUNK);
    const int n_slots = (t1 - t0) * K;
    __shared__ int32_t s_idx[MOE_CHUNK * 2];
    for (int i = e; i < n_slots; i += 32) s_idx[i] = (int32_t)idx[(size_t)t0 * K + i];
    __syncwarp();
    if (e < E) {
        int cur = block_offs[b * E + e];
        for (int i = 0; i < n_slots; ++i) {
            if (s_idx[i] == e) {
                sorted_tok[cur] = t0 + (K == 2 ? (i >> 1) : i);
                tok_to_sorted[(size_t)t0 * K + i] = cur;
                ++cur;
            }
        }
    }
}

template <typename T>
__global__ void moe_gather_d512_kernel(
    const T* __restrict__ z, const int32_t* __restrict__ sorted_tok, T* __restrict__ sorted_z, int M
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
    const T* __restrict__ dsorted_z, const int32_t* __restrict__ tok_to_sorted, T* __restrict__ dz, int N, int K
) {
    const int sub = threadIdx.x >> 6;
    const int t64 = threadIdx.x & 63;
    const int n = blockIdx.x * 4 + sub;
    if (n >= N) return;
    if (K == 1) {
        const int p0 = tok_to_sorted[n];
        float a[8];
        load8(dsorted_z, (size_t)p0 * 64 + t64, a);
        store8(dz, (size_t)n * 64 + t64, a);
    } else {
        const int p0 = tok_to_sorted[(size_t)n * 2];
        const int p1 = tok_to_sorted[(size_t)n * 2 + 1];
        float a[8], b[8], o[8];
        load8(dsorted_z, (size_t)p0 * 64 + t64, a);
        load8(dsorted_z, (size_t)p1 * 64 + t64, b);
        #pragma unroll
        for (int i = 0; i < 8; ++i) o[i] = a[i] + b[i];
        store8(dz, (size_t)n * 64 + t64, o);
    }
}

std::vector<torch::Tensor> moe_permute_fwd(torch::Tensor z, torch::Tensor idx, int64_t n_experts) {
    auto zc = z.contiguous();
    auto idxc = idx.to(torch::kInt64).contiguous();
    const int64_t N = zc.size(0);
    const int64_t D = zc.size(1);
    const int64_t K = idxc.size(1);
    const int64_t M = K * N;
    auto i32 = zc.options().dtype(torch::kInt32);
    auto sorted_z = torch::empty({M, D}, zc.options());
    auto offs = torch::zeros({n_experts}, i32);
    auto sorted_tok = torch::empty({M}, i32);
    auto tok_to_sorted = torch::empty({N, K}, i32);
    if (N == 0) return {sorted_z, offs, sorted_tok, tok_to_sorted};

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int G = (int)((N + MOE_CHUNK - 1) / MOE_CHUNK);
    auto block_offs = torch::empty({G, n_experts}, i32);

    moe_count_blocks_k_kernel<<<G, 32, 0, stream>>>(
        idxc.data_ptr<int64_t>(), block_offs.data_ptr<int32_t>(), (int)N, (int)K, (int)n_experts);
    moe_prefix_sum_kernel<<<1, 32, 0, stream>>>(
        block_offs.data_ptr<int32_t>(), offs.data_ptr<int32_t>(), G, (int)n_experts);
    moe_assign_slots_k_kernel<<<G, 32, 0, stream>>>(
        idxc.data_ptr<int64_t>(), block_offs.data_ptr<int32_t>(),
        sorted_tok.data_ptr<int32_t>(), tok_to_sorted.data_ptr<int32_t>(), (int)N, (int)K, (int)n_experts);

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
    const int64_t K = t2s.size(1);
    const int64_t D = dsc.size(1);
    auto dz = torch::empty({N, D}, dsc.options());
    if (N == 0) return dz;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int blocks = (int)((N + 3) / 4);
    if (dsc.scalar_type() == torch::kBFloat16) {
        moe_permute_bwd_d512_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(dsc.data_ptr<at::BFloat16>()),
            t2s.data_ptr<int32_t>(), reinterpret_cast<__nv_bfloat16*>(dz.data_ptr<at::BFloat16>()), (int)N, (int)K);
    } else {
        moe_permute_bwd_d512_kernel<float><<<blocks, 256, 0, stream>>>(
            dsc.data_ptr<float>(), t2s.data_ptr<int32_t>(), dz.data_ptr<float>(), (int)N, (int)K);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return dz;
}

// ============================================================================
// Op 6: scorpion_swiglu_interleaved (gu [M, 2*H] -> silu(gu[:, :H]) * gu[:, H:])
// ============================================================================

template <typename T>
__global__ void swiglu_interleaved_fwd_kernel(const T* __restrict__ gu, T* __restrict__ out, int M, int H8) {
    const size_t total = (size_t)M * H8;
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int row = (int)(i / H8);
    const int c8 = (int)(i % H8);
    const size_t g_idx = (size_t)row * (2 * H8) + c8;
    float gv[8], uv[8], ov[8];
    load8(gu, g_idx, gv);
    load8(gu, g_idx + H8, uv);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float s = 1.0f / (1.0f + expf(-gv[k]));
        ov[k] = gv[k] * s * uv[k];
    }
    store8(out, i, ov);
}

template <typename T>
__global__ void swiglu_interleaved_bwd_kernel(
    const T* __restrict__ gu, const T* __restrict__ dout, T* __restrict__ dgu, int M, int H8
) {
    const size_t total = (size_t)M * H8;
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int row = (int)(i / H8);
    const int c8 = (int)(i % H8);
    const size_t g_idx = (size_t)row * (2 * H8) + c8;
    float gv[8], uv[8], dv[8], dgv[8], duv[8];
    load8(gu, g_idx, gv);
    load8(gu, g_idx + H8, uv);
    load8(dout, i, dv);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float s = 1.0f / (1.0f + expf(-gv[k]));
        const float silu = gv[k] * s;
        duv[k] = dv[k] * silu;
        dgv[k] = dv[k] * uv[k] * (s + silu * (1.0f - s));
    }
    store8(dgu, g_idx, dgv);
    store8(dgu, g_idx + H8, duv);
}

torch::Tensor swiglu_interleaved_fwd(torch::Tensor gu) {
    auto guc = gu.contiguous();
    const int64_t M = guc.size(0);
    const int64_t H = guc.size(1) / 2;
    auto out = torch::empty({M, H}, guc.options());
    if (M == 0 || H == 0) return out;
    const int H8 = (int)(H >> 3);
    const int blocks = (int)(((size_t)M * H8 + 255) / 256);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (guc.scalar_type() == torch::kBFloat16) {
        swiglu_interleaved_fwd_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(guc.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), (int)M, H8);
    } else {
        swiglu_interleaved_fwd_kernel<float><<<blocks, 256, 0, stream>>>(
            guc.data_ptr<float>(), out.data_ptr<float>(), (int)M, H8);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor swiglu_interleaved_bwd(torch::Tensor gu, torch::Tensor dout) {
    auto guc = gu.contiguous();
    auto dc = dout.contiguous();
    const int64_t M = guc.size(0);
    const int64_t H = guc.size(1) / 2;
    auto dgu = torch::empty_like(guc);
    if (M == 0 || H == 0) return dgu;
    const int H8 = (int)(H >> 3);
    const int blocks = (int)(((size_t)M * H8 + 255) / 256);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (guc.scalar_type() == torch::kBFloat16) {
        swiglu_interleaved_bwd_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(guc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(dc.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(dgu.data_ptr<at::BFloat16>()), (int)M, H8);
    } else {
        swiglu_interleaved_bwd_kernel<float><<<blocks, 256, 0, stream>>>(
            guc.data_ptr<float>(), dc.data_ptr<float>(), dgu.data_ptr<float>(), (int)M, H8);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return dgu;
}

// ============================================================================
// Op 7: scorpion_moe_unpermute_add (K in {1, 2}, optional y_shared)
// ============================================================================

template <typename T>
__global__ void moe_unpermute_add_fwd_d512_kernel(
    const T* __restrict__ sorted_out,
    const float* __restrict__ weights,
    const int32_t* __restrict__ tok_to_sorted,
    const T* __restrict__ h_resid,
    const T* __restrict__ y_shared,  // may be nullptr
    T* __restrict__ out,
    int N, int K
) {
    const int sub = threadIdx.x >> 6;
    const int t64 = threadIdx.x & 63;
    const int n = blockIdx.x * 4 + sub;
    if (n >= N) return;

    float hv[8], sv[8], ov[8];
    load8(h_resid, (size_t)n * 64 + t64, hv);
    if (y_shared != nullptr) {
        load8(y_shared, (size_t)n * 64 + t64, sv);
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) sv[i] = 0.0f;
    }

    if (K == 1) {
        const int p0 = tok_to_sorted[n];
        const float w0 = weights[n];
        float a[8];
        load8(sorted_out, (size_t)p0 * 64 + t64, a);
        #pragma unroll
        for (int i = 0; i < 8; ++i) ov[i] = hv[i] + sv[i] + round_as<T>(w0 * a[i]);
    } else {
        const int p0 = tok_to_sorted[(size_t)n * 2];
        const int p1 = tok_to_sorted[(size_t)n * 2 + 1];
        const float w0 = weights[(size_t)n * 2];
        const float w1 = weights[(size_t)n * 2 + 1];
        float a[8], b[8];
        load8(sorted_out, (size_t)p0 * 64 + t64, a);
        load8(sorted_out, (size_t)p1 * 64 + t64, b);
        #pragma unroll
        for (int i = 0; i < 8; ++i) ov[i] = hv[i] + sv[i] + round_as<T>(fmaf(w0, a[i], w1 * b[i]));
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
    int N, int K
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + wid;
    if (n >= N) return;

    float dy0[8], dy1[8];
    load8(dy, (size_t)n * 64 + lane, dy0);
    load8(dy, (size_t)n * 64 + 32 + lane, dy1);

    if (K == 1) {
        const int p0 = tok_to_sorted[n];
        const float w0 = weights[n];
        float a0[8], a1[8], da0[8], da1[8];
        load8(sorted_out, (size_t)p0 * 64 + lane, a0);
        load8(sorted_out, (size_t)p0 * 64 + 32 + lane, a1);
        float dot0 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            dot0 = fmaf(dy0[i], a0[i], fmaf(dy1[i], a1[i], dot0));
            da0[i] = dy0[i] * w0; da1[i] = dy1[i] * w0;
        }
        store8(dsorted_out, (size_t)p0 * 64 + lane, da0);
        store8(dsorted_out, (size_t)p0 * 64 + 32 + lane, da1);
        dot0 = warp_sum(dot0);
        if (lane == 0) dweights[n] = dot0;
    } else {
        const int p0 = tok_to_sorted[(size_t)n * 2];
        const int p1 = tok_to_sorted[(size_t)n * 2 + 1];
        const float w0 = weights[(size_t)n * 2];
        const float w1 = weights[(size_t)n * 2 + 1];
        float a0[8], a1[8], b0[8], b1[8], da0[8], da1[8], db0[8], db1[8];
        load8(sorted_out, (size_t)p0 * 64 + lane, a0);
        load8(sorted_out, (size_t)p0 * 64 + 32 + lane, a1);
        load8(sorted_out, (size_t)p1 * 64 + lane, b0);
        load8(sorted_out, (size_t)p1 * 64 + 32 + lane, b1);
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
}

torch::Tensor moe_unpermute_add_fwd(
    torch::Tensor sorted_out, torch::Tensor weights, torch::Tensor tok_to_sorted,
    torch::Tensor h_resid, torch::Tensor y_shared
) {
    auto soc = sorted_out.contiguous();
    auto wf = weights.to(torch::kFloat32).contiguous();
    auto t2s = tok_to_sorted.contiguous();
    auto hc = h_resid.contiguous();
    const bool has_sh = y_shared.numel() > 0;
    auto sc = has_sh ? y_shared.contiguous() : y_shared;
    const int64_t N = hc.size(0);
    const int64_t K = t2s.size(1);
    auto out = torch::empty_like(hc);
    if (N == 0) return out;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int blocks = (int)((N + 3) / 4);
    if (hc.scalar_type() == torch::kBFloat16) {
        moe_unpermute_add_fwd_d512_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(soc.data_ptr<at::BFloat16>()),
            wf.data_ptr<float>(), t2s.data_ptr<int32_t>(),
            reinterpret_cast<const __nv_bfloat16*>(hc.data_ptr<at::BFloat16>()),
            has_sh ? reinterpret_cast<const __nv_bfloat16*>(sc.data_ptr<at::BFloat16>()) : nullptr,
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), (int)N, (int)K);
    } else {
        moe_unpermute_add_fwd_d512_kernel<float><<<blocks, 256, 0, stream>>>(
            soc.data_ptr<float>(), wf.data_ptr<float>(), t2s.data_ptr<int32_t>(),
            hc.data_ptr<float>(), has_sh ? sc.data_ptr<float>() : nullptr, out.data_ptr<float>(), (int)N, (int)K);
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
    const int64_t K = t2s.size(1);
    auto dso = torch::empty_like(soc);
    auto dw = torch::empty({N, K}, soc.options().dtype(torch::kFloat32));
    if (N == 0) return {dso, dw};
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int blocks = (int)((N + 7) / 8);
    if (soc.scalar_type() == torch::kBFloat16) {
        moe_unpermute_add_bwd_d512_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(soc.data_ptr<at::BFloat16>()),
            wf.data_ptr<float>(), t2s.data_ptr<int32_t>(),
            reinterpret_cast<const __nv_bfloat16*>(dyc.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(dso.data_ptr<at::BFloat16>()), dw.data_ptr<float>(), (int)N, (int)K);
    } else {
        moe_unpermute_add_bwd_d512_kernel<float><<<blocks, 256, 0, stream>>>(
            soc.data_ptr<float>(), wf.data_ptr<float>(), t2s.data_ptr<int32_t>(),
            dyc.data_ptr<float>(), dso.data_ptr<float>(), dw.data_ptr<float>(), (int)N, (int)K);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dso, dw};
}

// ============================================================================
// Op 8: scorpion_referee_rms_cat (cat(RMS(u_pos), RMS(u_neg), RMS(u_pos - u_neg)) [N, 1536])
// ============================================================================

template <typename T>
__global__ void referee_rms_cat_fwd_d512_kernel(
    const T* __restrict__ u_pos, const T* __restrict__ u_neg,
    T* __restrict__ ref_in, float* __restrict__ r_saved, int N, float eps
) {
    // 1 warp/row, 8 warps = 256 threads/CTA, ZERO SMEM, ZERO __syncthreads()!
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + wid;
    if (row >= N) return;

    const size_t b64 = (size_t)row * 64;
    const size_t b192 = (size_t)row * 192;
    float p0[8], p1[8], n0[8], n1[8], d0[8], d1[8];
    load8(u_pos, b64 + lane, p0);
    load8(u_pos, b64 + 32 + lane, p1);
    load8(u_neg, b64 + lane, n0);
    load8(u_neg, b64 + 32 + lane, n1);

    float sq_p = 0.0f, sq_n = 0.0f, sq_d = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        d0[i] = p0[i] - n0[i];
        d1[i] = p1[i] - n1[i];
        sq_p = fmaf(p0[i], p0[i], fmaf(p1[i], p1[i], sq_p));
        sq_n = fmaf(n0[i], n0[i], fmaf(n1[i], n1[i], sq_n));
        sq_d = fmaf(d0[i], d0[i], fmaf(d1[i], d1[i], sq_d));
    }
    const float rp = __shfl_sync(0xffffffff, rsqrtf(warp_sum(sq_p) * (1.0f / 512.0f) + eps), 0);
    const float rn = __shfl_sync(0xffffffff, rsqrtf(warp_sum(sq_n) * (1.0f / 512.0f) + eps), 0);
    const float rd = __shfl_sync(0xffffffff, rsqrtf(warp_sum(sq_d) * (1.0f / 512.0f) + eps), 0);
    if (lane == 0 && r_saved != nullptr) {
        r_saved[(size_t)row * 3 + 0] = rp;
        r_saved[(size_t)row * 3 + 1] = rn;
        r_saved[(size_t)row * 3 + 2] = rd;
    }

    float op0[8], op1[8], on0[8], on1[8], od0[8], od1[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        op0[i] = p0[i] * rp; op1[i] = p1[i] * rp;
        on0[i] = n0[i] * rn; on1[i] = n1[i] * rn;
        od0[i] = d0[i] * rd; od1[i] = d1[i] * rd;
    }
    store8(ref_in, b192 + lane, op0);
    store8(ref_in, b192 + 32 + lane, op1);
    store8(ref_in, b192 + 64 + lane, on0);
    store8(ref_in, b192 + 96 + lane, on1);
    store8(ref_in, b192 + 128 + lane, od0);
    store8(ref_in, b192 + 160 + lane, od1);
}

template <typename T>
__global__ void referee_rms_cat_bwd_d512_kernel(
    const T* __restrict__ u_pos, const T* __restrict__ u_neg,
    const float* __restrict__ r_saved, const T* __restrict__ dref_in,
    T* __restrict__ du_pos, T* __restrict__ du_neg, int N
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + wid;
    if (row >= N) return;

    const size_t b64 = (size_t)row * 64;
    const size_t b192 = (size_t)row * 192;
    float p0[8], p1[8], n0[8], n1[8], d0[8], d1[8];
    float gp0[8], gp1[8], gn0[8], gn1[8], gd0[8], gd1[8];
    load8(u_pos, b64 + lane, p0);
    load8(u_pos, b64 + 32 + lane, p1);
    load8(u_neg, b64 + lane, n0);
    load8(u_neg, b64 + 32 + lane, n1);
    load8(dref_in, b192 + lane, gp0);
    load8(dref_in, b192 + 32 + lane, gp1);
    load8(dref_in, b192 + 64 + lane, gn0);
    load8(dref_in, b192 + 96 + lane, gn1);
    load8(dref_in, b192 + 128 + lane, gd0);
    load8(dref_in, b192 + 160 + lane, gd1);

    float dp_dot = 0.0f, dn_dot = 0.0f, dd_dot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        d0[i] = p0[i] - n0[i];
        d1[i] = p1[i] - n1[i];
        dp_dot = fmaf(gp0[i], p0[i], fmaf(gp1[i], p1[i], dp_dot));
        dn_dot = fmaf(gn0[i], n0[i], fmaf(gn1[i], n1[i], dn_dot));
        dd_dot = fmaf(gd0[i], d0[i], fmaf(gd1[i], d1[i], dd_dot));
    }
    const float rp = r_saved[(size_t)row * 3 + 0];
    const float rn = r_saved[(size_t)row * 3 + 1];
    const float rd = r_saved[(size_t)row * 3 + 2];
    const float cp = __shfl_sync(0xffffffff, warp_sum(dp_dot), 0) * (rp * rp) * (1.0f / 512.0f);
    const float cn = __shfl_sync(0xffffffff, warp_sum(dn_dot), 0) * (rn * rn) * (1.0f / 512.0f);
    const float cd = __shfl_sync(0xffffffff, warp_sum(dd_dot), 0) * (rd * rd) * (1.0f / 512.0f);

    float out_p0[8], out_p1[8], out_n0[8], out_n1[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float dd0 = rd * (gd0[i] - cd * d0[i]);
        const float dd1 = rd * (gd1[i] - cd * d1[i]);
        out_p0[i] = rp * (gp0[i] - cp * p0[i]) + dd0;
        out_p1[i] = rp * (gp1[i] - cp * p1[i]) + dd1;
        out_n0[i] = rn * (gn0[i] - cn * n0[i]) - dd0;
        out_n1[i] = rn * (gn1[i] - cn * n1[i]) - dd1;
    }
    store8(du_pos, b64 + lane, out_p0);
    store8(du_pos, b64 + 32 + lane, out_p1);
    store8(du_neg, b64 + lane, out_n0);
    store8(du_neg, b64 + 32 + lane, out_n1);
}

std::vector<torch::Tensor> referee_rms_cat_fwd(
    torch::Tensor u_pos, torch::Tensor u_neg, double eps, bool need_saved
) {
    auto pc = u_pos.contiguous();
    auto nc = u_neg.contiguous();
    const int64_t N = pc.size(0);
    auto ref_in = torch::empty({N, 1536}, pc.options());
    auto rs = need_saved
        ? torch::empty({N, 3}, pc.options().dtype(torch::kFloat32))
        : torch::empty({0}, pc.options().dtype(torch::kFloat32));
    if (N == 0) return {ref_in, rs};
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int blocks = (int)((N + 7) / 8);
    if (pc.scalar_type() == torch::kBFloat16) {
        referee_rms_cat_fwd_d512_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(pc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(nc.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(ref_in.data_ptr<at::BFloat16>()),
            need_saved ? rs.data_ptr<float>() : nullptr, (int)N, (float)eps);
    } else {
        referee_rms_cat_fwd_d512_kernel<float><<<blocks, 256, 0, stream>>>(
            pc.data_ptr<float>(), nc.data_ptr<float>(), ref_in.data_ptr<float>(),
            need_saved ? rs.data_ptr<float>() : nullptr, (int)N, (float)eps);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {ref_in, rs};
}

std::vector<torch::Tensor> referee_rms_cat_bwd(
    torch::Tensor u_pos, torch::Tensor u_neg, torch::Tensor r_saved, torch::Tensor dref_in
) {
    auto pc = u_pos.contiguous();
    auto nc = u_neg.contiguous();
    auto rc = r_saved.contiguous();
    auto dc = dref_in.contiguous();
    const int64_t N = pc.size(0);
    auto dp = torch::empty_like(pc);
    auto dn = torch::empty_like(nc);
    if (N == 0) return {dp, dn};
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int blocks = (int)((N + 7) / 8);
    if (pc.scalar_type() == torch::kBFloat16) {
        referee_rms_cat_bwd_d512_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(pc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(nc.data_ptr<at::BFloat16>()),
            rc.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(dc.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(dp.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(dn.data_ptr<at::BFloat16>()), (int)N);
    } else {
        referee_rms_cat_bwd_d512_kernel<float><<<blocks, 256, 0, stream>>>(
            pc.data_ptr<float>(), nc.data_ptr<float>(), rc.data_ptr<float>(),
            dc.data_ptr<float>(), dp.data_ptr<float>(), dn.data_ptr<float>(), (int)N);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dp, dn};
}

// ============================================================================
// Op 9: scorpion_referee_merge_delta (d_write = (g * u_pos + (1 - g) * u_neg) - u_m)
// ============================================================================

template <typename T>
__global__ void referee_merge_delta_fwd_vec8_kernel(
    const T* __restrict__ gate_raw, const T* __restrict__ u_pos,
    const T* __restrict__ u_neg, const T* __restrict__ u_m,
    T* __restrict__ out, size_t n8, bool veto
) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n8) return;
    float gv[8], pv[8], nv[8], mv[8], ov[8];
    load8(u_pos, i, pv);
    load8(u_neg, i, nv);
    load8(u_m, i, mv);
    if (veto) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) ov[k] = round_as<T>(0.5f * (pv[k] + nv[k])) - mv[k];
    } else {
        load8(gate_raw, i, gv);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float g = 1.0f / (1.0f + expf(-gv[k]));
            ov[k] = round_as<T>(fmaf(g, pv[k] - nv[k], nv[k])) - mv[k];
        }
    }
    store8(out, i, ov);
}

template <typename T>
__global__ void referee_merge_delta_bwd_vec8_kernel(
    const T* __restrict__ gate_raw, const T* __restrict__ u_pos,
    const T* __restrict__ u_neg, const T* __restrict__ dout,
    T* __restrict__ dg, T* __restrict__ dp, T* __restrict__ dn, T* __restrict__ dm,
    size_t n8, bool veto
) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n8) return;
    float gv[8], pv[8], nv[8], dv[8], dgv[8], dpv[8], dnv[8], dmv[8];
    load8(u_pos, i, pv);
    load8(u_neg, i, nv);
    load8(dout, i, dv);
    if (!veto) load8(gate_raw, i, gv);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float g = veto ? 0.5f : (1.0f / (1.0f + expf(-gv[k])));
        dgv[k] = veto ? 0.0f : (dv[k] * (pv[k] - nv[k]) * g * (1.0f - g));
        dpv[k] = dv[k] * g;
        dnv[k] = dv[k] * (1.0f - g);
        dmv[k] = -dv[k];
    }
    store8(dg, i, dgv);
    store8(dp, i, dpv);
    store8(dn, i, dnv);
    store8(dm, i, dmv);
}

torch::Tensor referee_merge_delta_fwd(
    torch::Tensor gate_raw, torch::Tensor u_pos, torch::Tensor u_neg, torch::Tensor u_m, bool veto
) {
    auto gc = gate_raw.contiguous();
    auto pc = u_pos.contiguous();
    auto nc = u_neg.contiguous();
    auto mc = u_m.contiguous();
    auto out = torch::empty_like(pc);
    const size_t n8 = (size_t)pc.numel() >> 3;
    if (n8 == 0) return out;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int blocks = (int)((n8 + 255) / 256);
    if (pc.scalar_type() == torch::kBFloat16) {
        referee_merge_delta_fwd_vec8_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(gc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(pc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(nc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(mc.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), n8, veto);
    } else {
        referee_merge_delta_fwd_vec8_kernel<float><<<blocks, 256, 0, stream>>>(
            gc.data_ptr<float>(), pc.data_ptr<float>(), nc.data_ptr<float>(), mc.data_ptr<float>(),
            out.data_ptr<float>(), n8, veto);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::vector<torch::Tensor> referee_merge_delta_bwd(
    torch::Tensor gate_raw, torch::Tensor u_pos, torch::Tensor u_neg, torch::Tensor dout, bool veto
) {
    auto gc = gate_raw.contiguous();
    auto pc = u_pos.contiguous();
    auto nc = u_neg.contiguous();
    auto dc = dout.contiguous();
    auto dg = torch::empty_like(gc);
    auto dp = torch::empty_like(pc);
    auto dn = torch::empty_like(nc);
    auto dm = torch::empty_like(pc);
    const size_t n8 = (size_t)pc.numel() >> 3;
    if (n8 == 0) return {dg, dp, dn, dm};
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int blocks = (int)((n8 + 255) / 256);
    if (pc.scalar_type() == torch::kBFloat16) {
        referee_merge_delta_bwd_vec8_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(gc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(pc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(nc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(dc.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(dg.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(dp.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(dn.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(dm.data_ptr<at::BFloat16>()), n8, veto);
    } else {
        referee_merge_delta_bwd_vec8_kernel<float><<<blocks, 256, 0, stream>>>(
            gc.data_ptr<float>(), pc.data_ptr<float>(), nc.data_ptr<float>(), dc.data_ptr<float>(),
            dg.data_ptr<float>(), dp.data_ptr<float>(), dn.data_ptr<float>(), dm.data_ptr<float>(), n8, veto);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dg, dp, dn, dm};
}

// ============================================================================
// Op 10: scorpion_lane_pool (lanes [N,4,512], w_ro [4,512], b_ro [4] -> pooled [N,512])
// ============================================================================

template <typename T>
__global__ void lane_pool_fwd_d512_kernel(
    const T* __restrict__ lanes,
    const float* __restrict__ w_ro,
    const float* __restrict__ b_ro,
    T* __restrict__ out,
    float* __restrict__ rk_out,    // [N, 4] or nullptr
    float* __restrict__ wout_out,  // [N, 4] or nullptr
    int N, float eps
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + wid;
    if (row >= N) return;

    const size_t lb = (size_t)row * 4 * 64;
    float l0[4][8], l1[4][8];
    float sc[4], rk[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float wr0[8], wr1[8];
        load8(lanes, lb + (size_t)k * 64 + lane, l0[k]);
        load8(lanes, lb + (size_t)k * 64 + 32 + lane, l1[k]);
        load8(w_ro, (size_t)k * 64 + lane, wr0);
        load8(w_ro, (size_t)k * 64 + 32 + lane, wr1);
        float sq = 0.0f, dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            sq = fmaf(l0[k][i], l0[k][i], fmaf(l1[k][i], l1[k][i], sq));
            dot = fmaf(l0[k][i], wr0[i], fmaf(l1[k][i], wr1[i], dot));
        }
        const float r = __shfl_sync(0xffffffff, rsqrtf(warp_sum(sq) * (1.0f / 512.0f) + eps), 0);
        const float s = __shfl_sync(0xffffffff, warp_sum(dot), 0) * r + b_ro[k];
        rk[k] = r;
        sc[k] = s;
    }

    const float mx = fmaxf(fmaxf(sc[0], sc[1]), fmaxf(sc[2], sc[3]));
    const float e0 = expf(sc[0] - mx), e1 = expf(sc[1] - mx), e2 = expf(sc[2] - mx), e3 = expf(sc[3] - mx);
    const float inv_s = 1.0f / (e0 + e1 + e2 + e3);
    const float wo[4] = {e0 * inv_s, e1 * inv_s, e2 * inv_s, e3 * inv_s};
    if (lane == 0 && rk_out != nullptr) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            rk_out[(size_t)row * 4 + k] = rk[k];
            wout_out[(size_t)row * 4 + k] = wo[k];
        }
    }

    float y0[8], y1[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        y0[i] = wo[0] * l0[0][i] + wo[1] * l0[1][i] + wo[2] * l0[2][i] + wo[3] * l0[3][i];
        y1[i] = wo[0] * l1[0][i] + wo[1] * l1[1][i] + wo[2] * l1[2][i] + wo[3] * l1[3][i];
    }
    store8(out, (size_t)row * 64 + lane, y0);
    store8(out, (size_t)row * 64 + 32 + lane, y1);
}

template <typename T>
__global__ void lane_pool_bwd_d512_persist_kernel(
    const T* __restrict__ lanes,
    const float* __restrict__ w_ro,
    const float* __restrict__ rk_in,
    const float* __restrict__ wo_in,
    const T* __restrict__ dy,
    T* __restrict__ dlanes,
    float* __restrict__ partial_dw,  // [G, 2048]
    float* __restrict__ partial_db,  // [G, 4]
    int N
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    float wr0[4][8], wr1[4][8];
    float dw0[4][8], dw1[4][8];
    float db[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        load8(w_ro, (size_t)k * 64 + lane, wr0[k]);
        load8(w_ro, (size_t)k * 64 + 32 + lane, wr1[k]);
        #pragma unroll
        for (int i = 0; i < 8; ++i) { dw0[k][i] = 0.0f; dw1[k][i] = 0.0f; }
    }

    for (int row = blockIdx.x * 4 + wid; row < N; row += gridDim.x * 4) {
        const size_t ob = (size_t)row * 64;
        const size_t lb = (size_t)row * 4 * 64;
        float g0[8], g1[8];
        load8(dy, ob + lane, g0);
        load8(dy, ob + 32 + lane, g1);

        float l0[4][8], l1[4][8];
        float dwo[4], wo[4], rk[4], dot_wl[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            wo[k] = wo_in[(size_t)row * 4 + k];
            rk[k] = rk_in[(size_t)row * 4 + k];
            load8(lanes, lb + (size_t)k * 64 + lane, l0[k]);
            load8(lanes, lb + (size_t)k * 64 + 32 + lane, l1[k]);
            float d_gl = 0.0f, d_wl = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                d_gl = fmaf(g0[i], l0[k][i], fmaf(g1[i], l1[k][i], d_gl));
                d_wl = fmaf(wr0[k][i], l0[k][i], fmaf(wr1[k][i], l1[k][i], d_wl));
            }
            dwo[k] = __shfl_sync(0xffffffff, warp_sum(d_gl), 0);
            dot_wl[k] = __shfl_sync(0xffffffff, warp_sum(d_wl), 0);
        }

        const float sw = wo[0] * dwo[0] + wo[1] * dwo[1] + wo[2] * dwo[2] + wo[3] * dwo[3];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float dsc = wo[k] * (dwo[k] - sw);
            db[k] += dsc;
            const float c = dot_wl[k] * (rk[k] * rk[k]) * (1.0f / 512.0f);
            float dl0[8], dl1[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                dl0[i] = wo[k] * g0[i] + dsc * rk[k] * (wr0[k][i] - c * l0[k][i]);
                dl1[i] = wo[k] * g1[i] + dsc * rk[k] * (wr1[k][i] - c * l1[k][i]);
                dw0[k][i] = fmaf(dsc * rk[k], l0[k][i], dw0[k][i]);
                dw1[k][i] = fmaf(dsc * rk[k], l1[k][i], dw1[k][i]);
            }
            store8(dlanes, lb + (size_t)k * 64 + lane, dl0);
            store8(dlanes, lb + (size_t)k * 64 + 32 + lane, dl1);
        }
    }

    __shared__ float s_db[4][4];
    if (lane == 0) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) s_db[wid][k] = db[k];
    }
    __shared__ float s_dw[4][512];
    for (int k = 0; k < 4; ++k) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_dw[wid][lane * 8 + i] = dw0[k][i];
            s_dw[wid][(32 + lane) * 8 + i] = dw1[k][i];
        }
        __syncthreads();
        for (int col = threadIdx.x; col < 512; col += 128) {
            partial_dw[((size_t)blockIdx.x * 4 + k) * 512 + col] =
                s_dw[0][col] + s_dw[1][col] + s_dw[2][col] + s_dw[3][col];
        }
        __syncthreads();
    }
    if (threadIdx.x < 4) {
        const int k = threadIdx.x;
        partial_db[(size_t)blockIdx.x * 4 + k] = s_db[0][k] + s_db[1][k] + s_db[2][k] + s_db[3][k];
    }
}

std::vector<torch::Tensor> lane_pool_fwd(
    torch::Tensor lanes, torch::Tensor w_ro, torch::Tensor b_ro, double eps, bool need_saved
) {
    auto lc = lanes.contiguous();
    auto wf = w_ro.to(torch::kFloat32).contiguous();
    auto bf = b_ro.to(torch::kFloat32).contiguous();
    const int64_t N = lc.size(0);
    auto out = torch::empty({N, 512}, lc.options());
    auto rk = need_saved ? torch::empty({N, 4}, lc.options().dtype(torch::kFloat32)) : torch::empty({0}, lc.options().dtype(torch::kFloat32));
    auto wo = need_saved ? torch::empty({N, 4}, lc.options().dtype(torch::kFloat32)) : torch::empty({0}, lc.options().dtype(torch::kFloat32));
    if (N == 0) return {out, rk, wo};
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int blocks = (int)((N + 7) / 8);
    if (lc.scalar_type() == torch::kBFloat16) {
        lane_pool_fwd_d512_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(lc.data_ptr<at::BFloat16>()),
            wf.data_ptr<float>(), bf.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            need_saved ? rk.data_ptr<float>() : nullptr,
            need_saved ? wo.data_ptr<float>() : nullptr, (int)N, (float)eps);
    } else {
        lane_pool_fwd_d512_kernel<float><<<blocks, 256, 0, stream>>>(
            lc.data_ptr<float>(), wf.data_ptr<float>(), bf.data_ptr<float>(),
            out.data_ptr<float>(), need_saved ? rk.data_ptr<float>() : nullptr,
            need_saved ? wo.data_ptr<float>() : nullptr, (int)N, (float)eps);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out, rk, wo};
}

std::vector<torch::Tensor> lane_pool_bwd(
    torch::Tensor lanes, torch::Tensor w_ro, torch::Tensor rk, torch::Tensor wo, torch::Tensor dy
) {
    auto lc = lanes.contiguous();
    auto wf = w_ro.to(torch::kFloat32).contiguous();
    auto rkc = rk.contiguous();
    auto woc = wo.contiguous();
    auto dyc = dy.contiguous();
    const int64_t N = lc.size(0);
    auto dl = torch::empty_like(lc);
    if (N == 0) {
        return {
            dl,
            torch::zeros({4, 512}, lc.options().dtype(torch::kFloat32)),
            torch::zeros({4}, lc.options().dtype(torch::kFloat32)),
        };
    }
    auto dw = torch::empty({4, 512}, lc.options().dtype(torch::kFloat32));
    auto db = torch::empty({4}, lc.options().dtype(torch::kFloat32));

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int G = (int)std::min<int64_t>((N + 3) / 4, PERSIST_BLOCKS);
    auto pw = torch::empty({G, 2048}, lc.options().dtype(torch::kFloat32));
    auto pb = torch::empty({G, 4}, lc.options().dtype(torch::kFloat32));
    if (lc.scalar_type() == torch::kBFloat16) {
        lane_pool_bwd_d512_persist_kernel<__nv_bfloat16><<<G, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(lc.data_ptr<at::BFloat16>()),
            wf.data_ptr<float>(), rkc.data_ptr<float>(), woc.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(dyc.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(dl.data_ptr<at::BFloat16>()),
            pw.data_ptr<float>(), pb.data_ptr<float>(), (int)N);
    } else {
        lane_pool_bwd_d512_persist_kernel<float><<<G, 128, 0, stream>>>(
            lc.data_ptr<float>(), wf.data_ptr<float>(), rkc.data_ptr<float>(), woc.data_ptr<float>(),
            dyc.data_ptr<float>(), dl.data_ptr<float>(), pw.data_ptr<float>(), pb.data_ptr<float>(), (int)N);
    }
    launch_reduce_2d(pw.data_ptr<float>(), dw.data_ptr<float>(), G, 2048, stream);
    launch_reduce_2d(pb.data_ptr<float>(), db.data_ptr<float>(), G, 4, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dl, dw, db};
}

// ============================================================================
// Op 11: scorpion_belief_probe_orth_decode (1-wave 64-CTA, N=1, D=512)
//   Fuses: final_norm(u_pos) -> tok_emb argmax -> normalize(tok_emb[top1]) -> orth/echo -> skeptic attn_norm
// ============================================================================

template <typename TA, typename TW>
__global__ __launch_bounds__(WAVE_THREADS_256, 1)
void belief_probe_orth_decode_1wave_kernel(
    const TA* __restrict__ u_pos,     // [1, 512]
    Vec1D final_norm_w,               // [512]
    const TW* __restrict__ tok_emb,   // [V, 512]
    Vec1D sk_attn_norm_w,             // [512]
    TA* __restrict__ u_orth_out,      // [1, 512]
    TA* __restrict__ za_out,          // [1, 512]
    int64_t* __restrict__ top1_out,   // [1]
    int V, int mode_id, float eps
) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int half_id = tid >> 4;
    const int hlane = tid & 15;

    unsigned int sense0 = 0;
    if (tid == 0) {
        auto sens = cuda::atomic_ref<unsigned int, cuda::thread_scope_device>(g_sc_barrier_sense);
        sense0 = sens.load(cuda::memory_order_acquire);
    }

    __shared__ float s_warp[8];

    // Phase 0: CTA 0 computes h_probe = final_norm(u_pos)
    if (bid == 0) {
        const float x0 = read_elem(u_pos, tid);
        const float x1 = read_elem(u_pos, 256 + tid);
        const float inv = rsqrtf(block_sum<8>(fmaf(x0, x0, x1 * x1), s_warp) * (1.0f / 512.0f) + eps);
        g_sc_probe_ws[tid] = round_as<TA>(x0 * inv * final_norm_w[tid]);
        g_sc_probe_ws[256 + tid] = round_as<TA>(x1 * inv * final_norm_w[256 + tid]);
    }

    barrier_64(tid, sense0 + 1u);

    // Phase 1: All 64 CTAs compute register-cached tok_emb @ h_probe argmax
    float h0[4][8];
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int off = (hlane + step * 16) * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) h0[step][j] = g_sc_probe_ws[off + j];
    }
    float best_v = -INFINITY;
    int best_i = 0;
    for (int v = bid * 16 + half_id; v < V; v += 64 * 16) {
        const size_t row_v8 = (size_t)v * 64;
        float dot = 0.0f;
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            float wv[8];
            load8(tok_emb, row_v8 + hlane + step * 16, wv);
            #pragma unroll
            for (int j = 0; j < 8; ++j) dot = fmaf(wv[j], h0[step][j], dot);
        }
        dot = half_warp_sum(dot);
        if (hlane == 0 && (dot > best_v || (dot == best_v && v < best_i))) {
            best_v = dot;
            best_i = v;
        }
    }
    __shared__ float sm_v[16];
    __shared__ int sm_i[16];
    if (hlane == 0) { sm_v[half_id] = best_v; sm_i[half_id] = best_i; }
    __syncthreads();
    if (tid == 0) {
        float bv = -INFINITY;
        int bi = 0;
        for (int k = 0; k < 16; ++k) {
            if (sm_v[k] > bv || (sm_v[k] == bv && sm_i[k] < bi)) { bv = sm_v[k]; bi = sm_i[k]; }
        }
        g_sc_argmax_val_ws[bid] = bv;
        g_sc_argmax_idx_ws[bid] = bi;
    }

    barrier_64(tid, sense0 + 2u);

    // Phase 2: CTA 0 finishes argmax + normalize(tok_emb[top1]) + orth/echo + skeptic attn_norm!
    if (bid == 0) {
        __shared__ int s_top1;
        if (wid == 0) {
            float v = g_sc_argmax_val_ws[lane];
            int idx = g_sc_argmax_idx_ws[lane];
            const float v2 = g_sc_argmax_val_ws[32 + lane];
            const int i2 = g_sc_argmax_idx_ws[32 + lane];
            if (v2 > v || (v2 == v && i2 < idx)) { v = v2; idx = i2; }
            warp_argmax_reduce(v, idx);
            if (lane == 0) {
                s_top1 = idx;
                top1_out[0] = (int64_t)idx;
            }
        }
        __syncthreads();
        const size_t e_base = (size_t)s_top1 * 512;
        const float u0 = read_elem(u_pos, tid);
        const float u1 = read_elem(u_pos, 256 + tid);
        const float e0 = read_elem(tok_emb, e_base + tid);
        const float e1 = read_elem(tok_emb, e_base + 256 + tid);

        const float sq_e = block_sum<8>(fmaf(e0, e0, e1 * e1), s_warp);
        const float inv_l2 = 1.0f / fmaxf(sqrtf(sq_e), 1e-6f);
        const float ue = block_sum<8>(fmaf(u0, e0, u1 * e1), s_warp);
        const float coeff = ue * (inv_l2 * inv_l2);

        const float o0 = round_as<TA>((mode_id == 1) ? (coeff * e0) : (u0 - coeff * e0));
        const float o1 = round_as<TA>((mode_id == 1) ? (coeff * e1) : (u1 - coeff * e1));
        write_elem(u_orth_out, tid, o0);
        write_elem(u_orth_out, 256 + tid, o1);

        const float inv_o = rsqrtf(block_sum<8>(fmaf(o0, o0, o1 * o1), s_warp) * (1.0f / 512.0f) + eps);
        write_elem(za_out, tid, o0 * inv_o * sk_attn_norm_w[tid]);
        write_elem(za_out, 256 + tid, o1 * inv_o * sk_attn_norm_w[256 + tid]);
    }
}

std::vector<torch::Tensor> belief_probe_orth_decode(
    torch::Tensor u_pos, torch::Tensor final_norm_w, torch::Tensor tok_emb,
    torch::Tensor sk_attn_norm_w, int64_t mode_id, double eps
) {
    TORCH_CHECK(get_sm_count() >= WAVE_GRID_64, "Requires >= 64 SMs");
    auto uc = u_pos.contiguous();
    auto fnwc = final_norm_w.contiguous();
    auto ec = tok_emb.contiguous();
    auto skwc = sk_attn_norm_w.contiguous();
    const Vec1D fn_v = make_vec1d(fnwc);
    const Vec1D sk_v = make_vec1d(skwc);
    const int V = (int)ec.size(0);
    auto u_orth = torch::empty_like(uc);
    auto za = torch::empty_like(uc);
    auto top1 = torch::empty({1}, uc.options().dtype(torch::kInt64));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const bool u_bf = uc.scalar_type() == torch::kBFloat16;
    const bool e_bf = ec.scalar_type() == torch::kBFloat16;
    if (u_bf && e_bf) {
        belief_probe_orth_decode_1wave_kernel<__nv_bfloat16, __nv_bfloat16><<<WAVE_GRID_64, WAVE_THREADS_256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(uc.data_ptr<at::BFloat16>()), fn_v,
            reinterpret_cast<const __nv_bfloat16*>(ec.data_ptr<at::BFloat16>()), sk_v,
            reinterpret_cast<__nv_bfloat16*>(u_orth.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(za.data_ptr<at::BFloat16>()),
            top1.data_ptr<int64_t>(), V, (int)mode_id, (float)eps);
    } else if (u_bf && !e_bf) {
        belief_probe_orth_decode_1wave_kernel<__nv_bfloat16, float><<<WAVE_GRID_64, WAVE_THREADS_256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(uc.data_ptr<at::BFloat16>()), fn_v,
            ec.data_ptr<float>(), sk_v,
            reinterpret_cast<__nv_bfloat16*>(u_orth.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(za.data_ptr<at::BFloat16>()),
            top1.data_ptr<int64_t>(), V, (int)mode_id, (float)eps);
    } else {
        auto ef = ec.to(torch::kFloat32);
        belief_probe_orth_decode_1wave_kernel<float, float><<<WAVE_GRID_64, WAVE_THREADS_256, 0, stream>>>(
            uc.data_ptr<float>(), fn_v, ef.data_ptr<float>(), sk_v,
            u_orth.data_ptr<float>(), za.data_ptr<float>(),
            top1.data_ptr<int64_t>(), V, (int)mode_id, (float)eps);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {u_orth, za, top1};
}

// ============================================================================
// Op 12: scorpion_skeptic_moe_decode (1-wave 64-CTA, N=1, D=512, F=256, E=16, K=1, S=0, Switch top-1 softmax)
// ============================================================================

template <typename TA, typename TW>
__global__ __launch_bounds__(WAVE_THREADS_256, 1)
void skeptic_moe_1wave_d512_f256_e16_k1_kernel(
    const TA* __restrict__ e_neg,      // [1, 512]
    const TA* __restrict__ h_sync,     // [1, 512]
    Vec1D mlp_norm_w,                  // [512]
    const TW* __restrict__ router_w,   // [16, 1024]
    Vec1D lb_bias,                     // [16]
    const TW* __restrict__ r_gate,     // [16, 256, 512]
    const TW* __restrict__ r_up,       // [16, 256, 512]
    const TW* __restrict__ r_down,     // [16, 512, 256]
    TA* __restrict__ u_neg_out,        // [1, 512]
    int64_t* __restrict__ idx_out,     // [1, 1]
    int64_t frozen_e,                  // >= 0 to freeze expert, -1 to route
    float eps
) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int half_id = tid >> 4;
    const int hlane = tid & 15;

    unsigned int sense0 = 0;
    if (tid == 0) {
        auto sens = cuda::atomic_ref<unsigned int, cuda::thread_scope_device>(g_sc_barrier_sense);
        sense0 = sens.load(cuda::memory_order_acquire);
    }

    // Phase 0: CTA 0 computes mlp_norm + delta_rms + router(16) + top1 + full 16-way Switch softmax
    if (bid == 0) {
        __shared__ float s_feat[1024];
        __shared__ float s_logits[16];
        __shared__ float s_biased[16];
        __shared__ float s_warp[8];

        float sq_h = 0.0f, sq_d = 0.0f;
        for (int i = tid; i < 512; i += 256) {
            const float hv = read_elem(e_neg, i);
            const float sv = read_elem(h_sync, i);
            const float dv = round_as<TA>(hv - sv);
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
            g_sc_zm_ws[i] = zm;
            s_feat[512 + i] = round_as<TA>(s_feat[512 + i] * rd);
        }
        __syncthreads();

        // 8 warps x 2 experts/warp = 16 router logits
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int e = wid * 2 + k;
            const size_t w_base = (size_t)e * 128;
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

        if (tid == 0) {
            int best_e = (int)frozen_e;
            if (best_e < 0) {
                best_e = 0;
                float best_b = s_biased[0];
                for (int e = 1; e < 16; ++e) {
                    if (s_biased[e] > best_b) { best_b = s_biased[e]; best_e = e; }
                }
            }
            float mx = s_logits[0];
            for (int e = 1; e < 16; ++e) mx = fmaxf(mx, s_logits[e]);
            float sum_exp = 0.0f;
            for (int e = 0; e < 16; ++e) sum_exp += expf(s_logits[e] - mx);
            const float w_top1 = expf(s_logits[best_e] - mx) / sum_exp;
            g_sc_idx_ws[0] = (int64_t)best_e;
            g_sc_w_ws[0] = w_top1;
            idx_out[0] = (int64_t)best_e;
        }
    }

    barrier_64(tid, sense0 + 1u);

    // Phase 1: First 16 CTAs x 16 half-warps = 256 rows of routed expert e
    const int64_t e = g_sc_idx_ws[0];
    const float w_scale = g_sc_w_ws[0];
    if (bid < 16) {
        const int row = bid * 16 + half_id;
        const size_t w_v8 = ((size_t)e * 256 + row) * 64;
        float dg = 0.0f, du = 0.0f;
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int v8 = hlane + step * 16;
            float wg[8], wu[8];
            load8(r_gate, w_v8 + v8, wg);
            load8(r_up, w_v8 + v8, wu);
            const float* zp = g_sc_zm_ws + v8 * 8;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                dg = fmaf(wg[j], zp[j], dg);
                du = fmaf(wu[j], zp[j], du);
            }
        }
        dg = half_warp_sum(dg);
        du = half_warp_sum(du);
        if (hlane == 0) {
            g_sc_act_ws[row] = (dg / (1.0f + expf(-dg))) * du * w_scale;
        }
    }

    barrier_64(tid, sense0 + 2u);

    // Phase 2: All 64 CTAs x 8 warps = 512 output cols + e_neg residual
    const int col = (bid << 3) + wid;
    float wd[8];
    load8(r_down, ((size_t)e * 512 + col) * 32 + lane, wd);
    const float* ap = g_sc_act_ws + lane * 8;
    float acc = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc = fmaf(wd[j], ap[j], acc);
    acc = warp_sum(acc);
    if (lane == 0) {
        write_elem(u_neg_out, col, read_elem(e_neg, col) + acc);
    }
}

std::vector<torch::Tensor> skeptic_moe_decode(
    torch::Tensor e_neg, torch::Tensor h_sync, torch::Tensor mlp_norm_w,
    torch::Tensor router_w, torch::Tensor lb_bias,
    torch::Tensor r_gate, torch::Tensor r_up, torch::Tensor r_down,
    int64_t frozen_e, double eps
) {
    TORCH_CHECK(get_sm_count() >= WAVE_GRID_64, "Requires >= 64 SMs");
    auto ec = e_neg.contiguous();
    auto sc = h_sync.contiguous();
    auto nwc = mlp_norm_w.contiguous();
    auto rwc = router_w.contiguous();
    auto lbc = lb_bias.contiguous();
    auto rg = r_gate.contiguous();
    auto ru = r_up.contiguous();
    auto rd = r_down.contiguous();
    const Vec1D nw_v = make_vec1d(nwc);
    const Vec1D lb_v = make_vec1d(lbc);
    auto u_out = torch::empty_like(ec);
    auto idx_out = torch::empty({1, 1}, ec.options().dtype(torch::kInt64));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const bool h_bf = ec.scalar_type() == torch::kBFloat16;
    const bool w_bf = rwc.scalar_type() == torch::kBFloat16 && rg.scalar_type() == torch::kBFloat16;
    if (h_bf && w_bf) {
        skeptic_moe_1wave_d512_f256_e16_k1_kernel<__nv_bfloat16, __nv_bfloat16><<<WAVE_GRID_64, WAVE_THREADS_256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(ec.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(sc.data_ptr<at::BFloat16>()), nw_v,
            reinterpret_cast<const __nv_bfloat16*>(rwc.data_ptr<at::BFloat16>()), lb_v,
            reinterpret_cast<const __nv_bfloat16*>(rg.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(ru.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(rd.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(u_out.data_ptr<at::BFloat16>()),
            idx_out.data_ptr<int64_t>(), frozen_e, (float)eps);
    } else if (h_bf) {
        auto rwf = rwc.to(torch::kFloat32);
        auto rgf = rg.to(torch::kFloat32);
        auto ruf = ru.to(torch::kFloat32);
        auto rdf = rd.to(torch::kFloat32);
        skeptic_moe_1wave_d512_f256_e16_k1_kernel<__nv_bfloat16, float><<<WAVE_GRID_64, WAVE_THREADS_256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(ec.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(sc.data_ptr<at::BFloat16>()), nw_v,
            rwf.data_ptr<float>(), lb_v, rgf.data_ptr<float>(), ruf.data_ptr<float>(), rdf.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(u_out.data_ptr<at::BFloat16>()),
            idx_out.data_ptr<int64_t>(), frozen_e, (float)eps);
    } else {
        auto rwf = rwc.to(torch::kFloat32);
        auto rgf = rg.to(torch::kFloat32);
        auto ruf = ru.to(torch::kFloat32);
        auto rdf = rd.to(torch::kFloat32);
        skeptic_moe_1wave_d512_f256_e16_k1_kernel<float, float><<<WAVE_GRID_64, WAVE_THREADS_256, 0, stream>>>(
            ec.data_ptr<float>(), sc.data_ptr<float>(), nw_v,
            rwf.data_ptr<float>(), lb_v, rgf.data_ptr<float>(), ruf.data_ptr<float>(), rdf.data_ptr<float>(),
            u_out.data_ptr<float>(), idx_out.data_ptr<int64_t>(), frozen_e, (float)eps);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {u_out, idx_out};
}

// ============================================================================
// Op 13: scorpion_referee_decode (1-wave 64-CTA, N=1, D=512, H=256)
//   Fuses: 3x RMS_free -> w_ref_down [256, 1536] -> SiLU -> w_ref_up [512, 256] + b_ref -> sigmoid/veto -> blend - u_m
// ============================================================================

template <typename TA, typename TW>
__global__ __launch_bounds__(WAVE_THREADS_256, 1)
void referee_decode_1wave_d512_h256_kernel(
    const TA* __restrict__ u_pos,     // [1, 512]
    const TA* __restrict__ u_neg,     // [1, 512]
    const TA* __restrict__ u_m,       // [1, 512]
    const TW* __restrict__ w_down,    // [256, 1536]
    const TW* __restrict__ w_up,      // [512, 256]
    Vec1D b_up,                       // [512]
    TA* __restrict__ d_write_out,     // [1, 512]
    bool veto,
    float eps
) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    if (veto) {
        if (bid == 0) {
            const float p0 = read_elem(u_pos, tid), n0 = read_elem(u_neg, tid), m0 = read_elem(u_m, tid);
            const float p1 = read_elem(u_pos, 256 + tid), n1 = read_elem(u_neg, 256 + tid), m1 = read_elem(u_m, 256 + tid);
            write_elem(d_write_out, tid, round_as<TA>(0.5f * (p0 + n0)) - m0);
            write_elem(d_write_out, 256 + tid, round_as<TA>(0.5f * (p1 + n1)) - m1);
        }
        return;
    }

    unsigned int sense0 = 0;
    if (tid == 0) {
        auto sens = cuda::atomic_ref<unsigned int, cuda::thread_scope_device>(g_sc_barrier_sense);
        sense0 = sens.load(cuda::memory_order_acquire);
    }

    // Phase 0: CTA 0 computes 3x RMS_free into g_sc_ref_in_ws[1536]
    if (bid == 0) {
        __shared__ float s_warp[8];
        const float p0 = read_elem(u_pos, tid), p1 = read_elem(u_pos, 256 + tid);
        const float n0 = read_elem(u_neg, tid), n1 = read_elem(u_neg, 256 + tid);
        const float d0 = p0 - n0, d1 = p1 - n1;

        const float rp = rsqrtf(block_sum<8>(fmaf(p0, p0, p1 * p1), s_warp) * (1.0f / 512.0f) + eps);
        const float rn = rsqrtf(block_sum<8>(fmaf(n0, n0, n1 * n1), s_warp) * (1.0f / 512.0f) + eps);
        const float rd = rsqrtf(block_sum<8>(fmaf(d0, d0, d1 * d1), s_warp) * (1.0f / 512.0f) + eps);

        g_sc_ref_in_ws[tid] = round_as<TA>(p0 * rp);
        g_sc_ref_in_ws[256 + tid] = round_as<TA>(p1 * rp);
        g_sc_ref_in_ws[512 + tid] = round_as<TA>(n0 * rn);
        g_sc_ref_in_ws[768 + tid] = round_as<TA>(n1 * rn);
        g_sc_ref_in_ws[1024 + tid] = round_as<TA>(d0 * rd);
        g_sc_ref_in_ws[1280 + tid] = round_as<TA>(d1 * rd);
    }

    barrier_64(tid, sense0 + 1u);

    // Phase 1: 64 CTAs x 4 warps = 256 rows of w_down [256, 1536]; 1536 = 192 vec8 = 6 * 32 lanes!
    if (wid < 4) {
        const int row = bid * 4 + wid;
        const size_t w_base = (size_t)row * 192;
        float acc = 0.0f;
        #pragma unroll
        for (int step = 0; step < 6; ++step) {
            const int v8 = lane + step * 32;
            float wv[8];
            load8(w_down, w_base + v8, wv);
            const float* xp = g_sc_ref_in_ws + v8 * 8;
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc = fmaf(wv[j], xp[j], acc);
        }
        acc = warp_sum(acc);
        if (lane == 0) g_sc_zref_ws[row] = round_as<TA>(acc / (1.0f + expf(-acc)));
    }

    barrier_64(tid, sense0 + 2u);

    // Phase 2: 64 CTAs x 8 warps = 512 cols of w_up [512, 256]; 256 = 32 vec8 = 1 vec8/lane!
    const int col = (bid << 3) + wid;
    float wv[8];
    load8(w_up, (size_t)col * 32 + lane, wv);
    const float* zp = g_sc_zref_ws + lane * 8;
    float acc = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc = fmaf(wv[j], zp[j], acc);
    acc = warp_sum(acc);
    if (lane == 0) {
        const float g = 1.0f / (1.0f + expf(-(acc + b_up[col])));
        const float pv = read_elem(u_pos, col);
        const float nv = read_elem(u_neg, col);
        const float mv = read_elem(u_m, col);
        write_elem(d_write_out, col, round_as<TA>(fmaf(g, pv - nv, nv)) - mv);
    }
}

torch::Tensor referee_decode(
    torch::Tensor u_pos, torch::Tensor u_neg, torch::Tensor u_m,
    torch::Tensor w_down, torch::Tensor w_up, torch::Tensor b_up,
    bool veto, double eps
) {
    TORCH_CHECK(get_sm_count() >= WAVE_GRID_64, "Requires >= 64 SMs");
    auto pc = u_pos.contiguous();
    auto nc = u_neg.contiguous();
    auto mc = u_m.contiguous();
    auto wdc = w_down.contiguous();
    auto wuc = w_up.contiguous();
    auto buc = b_up.contiguous();
    const Vec1D bu_v = make_vec1d(buc);
    auto out = torch::empty_like(pc);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const bool h_bf = pc.scalar_type() == torch::kBFloat16;
    const bool w_bf = wdc.scalar_type() == torch::kBFloat16 && wuc.scalar_type() == torch::kBFloat16;
    if (h_bf && w_bf) {
        referee_decode_1wave_d512_h256_kernel<__nv_bfloat16, __nv_bfloat16><<<WAVE_GRID_64, WAVE_THREADS_256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(pc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(nc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(mc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(wdc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(wuc.data_ptr<at::BFloat16>()),
            bu_v, reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), veto, (float)eps);
    } else if (h_bf) {
        auto wdf = wdc.to(torch::kFloat32);
        auto wuf = wuc.to(torch::kFloat32);
        referee_decode_1wave_d512_h256_kernel<__nv_bfloat16, float><<<WAVE_GRID_64, WAVE_THREADS_256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(pc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(nc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(mc.data_ptr<at::BFloat16>()),
            wdf.data_ptr<float>(), wuf.data_ptr<float>(),
            bu_v, reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), veto, (float)eps);
    } else {
        auto wdf = wdc.to(torch::kFloat32);
        auto wuf = wuc.to(torch::kFloat32);
        referee_decode_1wave_d512_h256_kernel<float, float><<<WAVE_GRID_64, WAVE_THREADS_256, 0, stream>>>(
            pc.data_ptr<float>(), nc.data_ptr<float>(), mc.data_ptr<float>(),
            wdf.data_ptr<float>(), wuf.data_ptr<float>(),
            bu_v, out.data_ptr<float>(), veto, (float)eps);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

bool has_wave_sm64() {
    return get_sm_count() >= WAVE_GRID_64;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("mhc_read_norm_fwd", &mhc_read_norm_fwd);
    m.def("mhc_read_norm_bwd", &mhc_read_norm_bwd);
    m.def("q_norm_rope_fwd", &q_norm_rope_fwd);
    m.def("q_norm_rope_bwd", &q_norm_rope_bwd);
    m.def("belief_orth_norm_fwd", &belief_orth_norm_fwd);
    m.def("belief_orth_norm_bwd", &belief_orth_norm_bwd);
    m.def("mlp_norm_delta_cat_fwd", &mlp_norm_delta_cat_fwd);
    m.def("mlp_norm_delta_cat_bwd", &mlp_norm_delta_cat_bwd);
    m.def("moe_permute_fwd", &moe_permute_fwd);
    m.def("moe_permute_bwd", &moe_permute_bwd);
    m.def("swiglu_interleaved_fwd", &swiglu_interleaved_fwd);
    m.def("swiglu_interleaved_bwd", &swiglu_interleaved_bwd);
    m.def("moe_unpermute_add_fwd", &moe_unpermute_add_fwd);
    m.def("moe_unpermute_add_bwd", &moe_unpermute_add_bwd);
    m.def("referee_rms_cat_fwd", &referee_rms_cat_fwd);
    m.def("referee_rms_cat_bwd", &referee_rms_cat_bwd);
    m.def("referee_merge_delta_fwd", &referee_merge_delta_fwd);
    m.def("referee_merge_delta_bwd", &referee_merge_delta_bwd);
    m.def("lane_pool_fwd", &lane_pool_fwd);
    m.def("lane_pool_bwd", &lane_pool_bwd);
    m.def("belief_probe_orth_decode", &belief_probe_orth_decode);
    m.def("skeptic_moe_decode", &skeptic_moe_decode);
    m.def("referee_decode", &referee_decode);
    m.def("has_wave_sm64", &has_wave_sm64);
}
