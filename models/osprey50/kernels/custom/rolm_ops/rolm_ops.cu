// Native CUDA kernels for Osprey-50M Read Once, Loop Many (ROLM) inference attention.
//
// Inference-only, zero-atomic, 100% deterministic FP32-accumulated kernels supporting
// BF16 / FP16 / FP32 K/V and Q tensors with FP16 or FP32 chunk summaries (head_dim == 64):
//   1. rolm_refresh_fwd : Single-pass online-softmax chunk summarization + exact near-span fusion.
//   2. rolm_route_fwd   : Single-launch Taylor chunk routing + winning-chunk reread + exact near-span fusion.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdint>

namespace {

constexpr int HEAD_DIM = 64;
constexpr int MAX_CHUNKS_SMEM = 256;

__device__ __forceinline__ float ld_f(const float* p, size_t i) { return p[i]; }
__device__ __forceinline__ float ld_f(const __nv_bfloat16* p, size_t i) { return __bfloat162float(p[i]); }
__device__ __forceinline__ float ld_f(const __half* p, size_t i) { return __half2float(p[i]); }

__device__ __forceinline__ void st_f(float* p, size_t i, float v) { p[i] = v; }
__device__ __forceinline__ void st_f(__nv_bfloat16* p, size_t i, float v) { p[i] = __float2bfloat16(v); }
__device__ __forceinline__ void st_f(__half* p, size_t i, float v) { p[i] = __float2half(v); }

__device__ __forceinline__ float warp_sum32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffff, v, off);
    }
    return v;
}

__device__ __forceinline__ float block64_sum(float v, float* smem_warp) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    v = warp_sum32(v);
    if (lane == 0) smem_warp[wid] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        smem_warp[0] = smem_warp[0] + smem_warp[1];
    }
    __syncthreads();
    const float res = smem_warp[0];
    __syncthreads();
    return res;
}

template <typename QKV_T, typename SUM_T>
__global__ void rolm_refresh_chunks_kernel(
    const QKV_T* __restrict__ q,      // [B, H_q, 64]
    const QKV_T* __restrict__ k,      // [B, H_kv, T, 64]
    const QKV_T* __restrict__ v,      // [B, H_kv, T, 64]
    float* __restrict__ m0,           // [B, H_q, C]
    float* __restrict__ o_fp32,       // [B, H_q, C, 64]
    SUM_T* __restrict__ v0_sum,       // [B, H_q, C, 64] (nullable if !save_summary)
    SUM_T* __restrict__ g0_sum,       // [B, H_q, C, 64] (nullable if !save_summary)
    int H_q,
    int H_kv,
    int T,
    int header,
    int tail,
    int width,
    int n_chunks,
    bool save_summary
) {
    const int c = blockIdx.x;
    const int bh = blockIdx.y;
    const int d = threadIdx.x;  // 0..63
    const int b = bh / H_q;
    const int hq = bh % H_q;
    const int gqa = H_q / H_kv;
    const int hkv = hq / gqa;
    const float scale = 0.125f;

    __shared__ float smem_warp[2];

    const float qd = ld_f(q, (size_t)bh * HEAD_DIM + d);
    const int mid_end = T - tail;
    const int tok_start = header + c * width;
    const int tok_end = min(mid_end, tok_start + width);

    const size_t kv_base = ((size_t)b * H_kv + hkv) * (size_t)T * HEAD_DIM;

    float m_cur = -INFINITY;
    float l_cur = 0.0f;
    float acc_v = 0.0f;
    float acc_k = 0.0f;

    for (int t = tok_start; t < tok_end; ++t) {
        const size_t off = kv_base + (size_t)t * HEAD_DIM + d;
        const float kd = ld_f(k, off);
        const float vd = ld_f(v, off);
        const float s = block64_sum(qd * kd, smem_warp) * scale;
        const float m_new = fmaxf(m_cur, s);
        const float alpha = isinf(m_cur) ? 0.0f : expf(m_cur - m_new);
        const float beta = expf(s - m_new);
        l_cur = l_cur * alpha + beta;
        acc_v = acc_v * alpha + beta * vd;
        if (save_summary) {
            acc_k = acc_k * alpha + beta * kd;
        }
        m_cur = m_new;
    }

    const float inv_l = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
    const float out_v = acc_v * inv_l;
    const size_t c_idx = (size_t)bh * n_chunks + c;
    if (d == 0) {
        m0[c_idx] = (l_cur > 0.0f) ? (m_cur + logf(l_cur)) : -INFINITY;
    }
    o_fp32[c_idx * HEAD_DIM + d] = out_v;
    if (save_summary) {
        const float out_g = acc_k * inv_l * scale;
        st_f(v0_sum, c_idx * HEAD_DIM + d, out_v);
        st_f(g0_sum, c_idx * HEAD_DIM + d, out_g);
    }
}

template <typename QKV_T>
__global__ void rolm_refresh_merge_kernel(
    const QKV_T* __restrict__ q,       // [B, H_q, 64]
    const QKV_T* __restrict__ k,       // [B, H_kv, T, 64]
    const QKV_T* __restrict__ v,       // [B, H_kv, T, 64]
    const float* __restrict__ m0,      // [B, H_q, C]
    const float* __restrict__ o_fp32,  // [B, H_q, C, 64]
    QKV_T* __restrict__ out,           // [B, H_q, 64]
    int H_q,
    int H_kv,
    int T,
    int header,
    int tail,
    int n_chunks
) {
    const int bh = blockIdx.x;
    const int d = threadIdx.x;  // 0..63
    const int b = bh / H_q;
    const int hq = bh % H_q;
    const int gqa = H_q / H_kv;
    const int hkv = hq / gqa;
    const float scale = 0.125f;

    __shared__ float smem_warp[2];

    const float qd = ld_f(q, (size_t)bh * HEAD_DIM + d);
    const size_t kv_base = ((size_t)b * H_kv + hkv) * (size_t)T * HEAD_DIM;

    float m_cur = -INFINITY;
    float l_cur = 0.0f;
    float acc_v = 0.0f;

    // 1. Header [0, header)
    for (int t = 0; t < header; ++t) {
        const size_t off = kv_base + (size_t)t * HEAD_DIM + d;
        const float kd = ld_f(k, off);
        const float vd = ld_f(v, off);
        const float s = block64_sum(qd * kd, smem_warp) * scale;
        const float m_new = fmaxf(m_cur, s);
        const float alpha = isinf(m_cur) ? 0.0f : expf(m_cur - m_new);
        const float beta = expf(s - m_new);
        l_cur = l_cur * alpha + beta;
        acc_v = acc_v * alpha + beta * vd;
        m_cur = m_new;
    }

    // 2. Tail [T - tail, T)
    for (int t = T - tail; t < T; ++t) {
        const size_t off = kv_base + (size_t)t * HEAD_DIM + d;
        const float kd = ld_f(k, off);
        const float vd = ld_f(v, off);
        const float s = block64_sum(qd * kd, smem_warp) * scale;
        const float m_new = fmaxf(m_cur, s);
        const float alpha = isinf(m_cur) ? 0.0f : expf(m_cur - m_new);
        const float beta = expf(s - m_new);
        l_cur = l_cur * alpha + beta;
        acc_v = acc_v * alpha + beta * vd;
        m_cur = m_new;
    }

    // 3. Chunk summaries [0, n_chunks)
    for (int c = 0; c < n_chunks; ++c) {
        const size_t c_idx = (size_t)bh * n_chunks + c;
        const float s = m0[c_idx];
        const float vd = o_fp32[c_idx * HEAD_DIM + d];
        const float m_new = fmaxf(m_cur, s);
        const float alpha = isinf(m_cur) ? 0.0f : expf(m_cur - m_new);
        const float beta = expf(s - m_new);
        l_cur = l_cur * alpha + beta;
        acc_v = acc_v * alpha + beta * vd;
        m_cur = m_new;
    }

    const float inv_l = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
    st_f(out, (size_t)bh * HEAD_DIM + d, acc_v * inv_l);
}

template <typename QKV_T, typename Q0_T, typename SUM_T>
__global__ void rolm_route_kernel(
    const QKV_T* __restrict__ q,      // [B, H_q, 64]
    const QKV_T* __restrict__ k,      // [B, H_kv, T, 64]
    const QKV_T* __restrict__ v,      // [B, H_kv, T, 64]
    const Q0_T* __restrict__ q0,      // [B, H_q, 64]
    const float* __restrict__ m0,     // [B, H_q, C]
    const SUM_T* __restrict__ v0,     // [B, H_q, C, 64]
    const SUM_T* __restrict__ g0,     // [B, H_q, C, 64]
    QKV_T* __restrict__ out,          // [B, H_q, 64]
    int64_t* __restrict__ best_out,   // [B, H_q]
    int H_q,
    int H_kv,
    int T,
    int header,
    int tail,
    int width,
    int n_chunks,
    bool frozen_reuse
) {
    const int bh = blockIdx.x;
    const int d = threadIdx.x;  // 0..63
    const int b = bh / H_q;
    const int hq = bh % H_q;
    const int gqa = H_q / H_kv;
    const int hkv = hq / gqa;
    const float scale = 0.125f;

    __shared__ float smem_warp[2];
    __shared__ float smem_mass[MAX_CHUNKS_SMEM];
    __shared__ int smem_best_c;

    const float qd = ld_f(q, (size_t)bh * HEAD_DIM + d);
    const float dqd = qd - ld_f(q0, (size_t)bh * HEAD_DIM + d);
    const size_t kv_base = ((size_t)b * H_kv + hkv) * (size_t)T * HEAD_DIM;

    // 1. Estimate chunk log-masses via first-order Taylor expansion & pick argmax.
    float best_m = -INFINITY;
    int best_c = 0;
    for (int c = 0; c < n_chunks; ++c) {
        const size_t c_idx = (size_t)bh * n_chunks + c;
        const float gd = ld_f(g0, c_idx * HEAD_DIM + d);
        const float dot = block64_sum(dqd * gd, smem_warp);
        if (d == 0) {
            const float est = m0[c_idx] + dot;
            smem_mass[c] = est;
            if (c == 0 || est > best_m) {
                best_m = est;
                best_c = c;
            }
        }
    }
    if (d == 0) {
        smem_best_c = best_c;
        best_out[bh] = (int64_t)best_c;
    }
    __syncthreads();
    best_c = smem_best_c;

    // 2. Reread ONLY the winning chunk exactly from global K/V (unless frozen_reuse).
    float o_win_d = 0.0f;
    if (!frozen_reuse) {
        const int mid_end = T - tail;
        const int tok_start = header + best_c * width;
        const int tok_end = min(mid_end, tok_start + width);

        float mw = -INFINITY;
        float lw = 0.0f;
        float av = 0.0f;
        for (int t = tok_start; t < tok_end; ++t) {
            const size_t off = kv_base + (size_t)t * HEAD_DIM + d;
            const float kd = ld_f(k, off);
            const float vd = ld_f(v, off);
            const float s = block64_sum(qd * kd, smem_warp) * scale;
            const float m_new = fmaxf(mw, s);
            const float alpha = isinf(mw) ? 0.0f : expf(mw - m_new);
            const float beta = expf(s - m_new);
            lw = lw * alpha + beta;
            av = av * alpha + beta * vd;
            mw = m_new;
        }
        const float inv_lw = (lw > 0.0f) ? (1.0f / lw) : 0.0f;
        o_win_d = av * inv_lw;
        if (d == 0) {
            smem_mass[best_c] = (lw > 0.0f) ? (mw + logf(lw)) : -INFINITY;
        }
        __syncthreads();
    }

    // 3. Single fused FP32 softmax over header + tail + all chunk log masses.
    float m_cur = -INFINITY;
    float l_cur = 0.0f;
    float acc_v = 0.0f;

    for (int t = 0; t < header; ++t) {
        const size_t off = kv_base + (size_t)t * HEAD_DIM + d;
        const float kd = ld_f(k, off);
        const float vd = ld_f(v, off);
        const float s = block64_sum(qd * kd, smem_warp) * scale;
        const float m_new = fmaxf(m_cur, s);
        const float alpha = isinf(m_cur) ? 0.0f : expf(m_cur - m_new);
        const float beta = expf(s - m_new);
        l_cur = l_cur * alpha + beta;
        acc_v = acc_v * alpha + beta * vd;
        m_cur = m_new;
    }

    for (int t = T - tail; t < T; ++t) {
        const size_t off = kv_base + (size_t)t * HEAD_DIM + d;
        const float kd = ld_f(k, off);
        const float vd = ld_f(v, off);
        const float s = block64_sum(qd * kd, smem_warp) * scale;
        const float m_new = fmaxf(m_cur, s);
        const float alpha = isinf(m_cur) ? 0.0f : expf(m_cur - m_new);
        const float beta = expf(s - m_new);
        l_cur = l_cur * alpha + beta;
        acc_v = acc_v * alpha + beta * vd;
        m_cur = m_new;
    }

    for (int c = 0; c < n_chunks; ++c) {
        const size_t c_idx = (size_t)bh * n_chunks + c;
        const float s = smem_mass[c];
        const float vd = (!frozen_reuse && c == best_c) ? o_win_d : ld_f(v0, c_idx * HEAD_DIM + d);
        const float m_new = fmaxf(m_cur, s);
        const float alpha = isinf(m_cur) ? 0.0f : expf(m_cur - m_new);
        const float beta = expf(s - m_new);
        l_cur = l_cur * alpha + beta;
        acc_v = acc_v * alpha + beta * vd;
        m_cur = m_new;
    }

    const float inv_l = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
    st_f(out, (size_t)bh * HEAD_DIM + d, acc_v * inv_l);
}

template <typename QKV_T, typename SUM_T>
void launch_refresh_impl(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    torch::Tensor& out,
    torch::Tensor& m0,
    torch::Tensor& o_fp32,
    torch::Tensor& v0_sum,
    torch::Tensor& g0_sum,
    int header,
    int tail,
    int width,
    int n_chunks,
    bool save_summary
) {
    const int B = (int)q.size(0);
    const int H_q = (int)q.size(1);
    const int H_kv = (int)k.size(1);
    const int T = (int)k.size(2);
    auto stream = at::cuda::getCurrentCUDAStream();

    dim3 grid1(n_chunks, B * H_q);
    rolm_refresh_chunks_kernel<QKV_T, SUM_T><<<grid1, HEAD_DIM, 0, stream>>>(
        reinterpret_cast<const QKV_T*>(q.data_ptr()),
        reinterpret_cast<const QKV_T*>(k.data_ptr()),
        reinterpret_cast<const QKV_T*>(v.data_ptr()),
        m0.data_ptr<float>(),
        o_fp32.data_ptr<float>(),
        save_summary ? reinterpret_cast<SUM_T*>(v0_sum.data_ptr()) : nullptr,
        save_summary ? reinterpret_cast<SUM_T*>(g0_sum.data_ptr()) : nullptr,
        H_q, H_kv, T, header, tail, width, n_chunks, save_summary
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    dim3 grid2(B * H_q);
    rolm_refresh_merge_kernel<QKV_T><<<grid2, HEAD_DIM, 0, stream>>>(
        reinterpret_cast<const QKV_T*>(q.data_ptr()),
        reinterpret_cast<const QKV_T*>(k.data_ptr()),
        reinterpret_cast<const QKV_T*>(v.data_ptr()),
        m0.data_ptr<float>(),
        o_fp32.data_ptr<float>(),
        reinterpret_cast<QKV_T*>(out.data_ptr()),
        H_q, H_kv, T, header, tail, n_chunks
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename QKV_T, typename Q0_T, typename SUM_T>
void launch_route_impl(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& q0,
    const torch::Tensor& m0,
    const torch::Tensor& v0,
    const torch::Tensor& g0,
    torch::Tensor& out,
    torch::Tensor& best_out,
    int header,
    int tail,
    int width,
    int n_chunks,
    bool frozen_reuse
) {
    const int B = (int)q.size(0);
    const int H_q = (int)q.size(1);
    const int H_kv = (int)k.size(1);
    const int T = (int)k.size(2);
    auto stream = at::cuda::getCurrentCUDAStream();

    dim3 grid(B * H_q);
    rolm_route_kernel<QKV_T, Q0_T, SUM_T><<<grid, HEAD_DIM, 0, stream>>>(
        reinterpret_cast<const QKV_T*>(q.data_ptr()),
        reinterpret_cast<const QKV_T*>(k.data_ptr()),
        reinterpret_cast<const QKV_T*>(v.data_ptr()),
        reinterpret_cast<const Q0_T*>(q0.data_ptr()),
        m0.data_ptr<float>(),
        reinterpret_cast<const SUM_T*>(v0.data_ptr()),
        reinterpret_cast<const SUM_T*>(g0.data_ptr()),
        reinterpret_cast<QKV_T*>(out.data_ptr()),
        best_out.data_ptr<int64_t>(),
        H_q, H_kv, T, header, tail, width, n_chunks, frozen_reuse
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

std::vector<torch::Tensor> rolm_refresh_fwd(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    int64_t header,
    int64_t tail,
    int64_t max_chunks,
    bool save_summary,
    bool summary_fp16
) {
    TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda(), "ROLM refresh requires CUDA tensors");
    TORCH_CHECK(q.dim() == 3 && k.dim() == 4 && v.dim() == 4, "Expected q[B,Hq,D], k/v[B,Hkv,T,D]");
    TORCH_CHECK(q.size(2) == HEAD_DIM && k.size(3) == HEAD_DIM && v.size(3) == HEAD_DIM, "ROLM CUDA requires head_dim == 64");
    TORCH_CHECK(q.dtype() == k.dtype() && q.dtype() == v.dtype(), "q, k, v dtypes must match");

    q = q.contiguous();
    k = k.contiguous();
    v = v.contiguous();

    const int64_t B = q.size(0);
    const int64_t H_q = q.size(1);
    const int64_t T = k.size(2);
    const int64_t middle = T - header - tail;
    TORCH_CHECK(middle > 0, "Protected spans overlap");
    const int64_t width = (middle + max_chunks - 1) / max_chunks;
    const int64_t n_chunks = (middle + width - 1) / width;
    TORCH_CHECK(n_chunks <= MAX_CHUNKS_SMEM, "n_chunks exceeds MAX_CHUNKS_SMEM");

    auto opts_q = q.options();
    auto opts_f32 = opts_q.dtype(torch::kFloat32);
    auto opts_sum = opts_q.dtype(summary_fp16 ? torch::kFloat16 : torch::kFloat32);

    auto out = torch::empty_like(q);
    auto m0 = torch::empty({B, H_q, n_chunks}, opts_f32);
    auto o_fp32 = torch::empty({B, H_q, n_chunks, HEAD_DIM}, opts_f32);
    auto v0_sum = save_summary ? torch::empty({B, H_q, n_chunks, HEAD_DIM}, opts_sum)
                               : torch::empty({0}, opts_sum);
    auto g0_sum = save_summary ? torch::empty({B, H_q, n_chunks, HEAD_DIM}, opts_sum)
                               : torch::empty({0}, opts_sum);

    if (q.scalar_type() == torch::kBFloat16) {
        if (summary_fp16) {
            launch_refresh_impl<__nv_bfloat16, __half>(q, k, v, out, m0, o_fp32, v0_sum, g0_sum, (int)header, (int)tail, (int)width, (int)n_chunks, save_summary);
        } else {
            launch_refresh_impl<__nv_bfloat16, float>(q, k, v, out, m0, o_fp32, v0_sum, g0_sum, (int)header, (int)tail, (int)width, (int)n_chunks, save_summary);
        }
    } else if (q.scalar_type() == torch::kFloat16) {
        if (summary_fp16) {
            launch_refresh_impl<__half, __half>(q, k, v, out, m0, o_fp32, v0_sum, g0_sum, (int)header, (int)tail, (int)width, (int)n_chunks, save_summary);
        } else {
            launch_refresh_impl<__half, float>(q, k, v, out, m0, o_fp32, v0_sum, g0_sum, (int)header, (int)tail, (int)width, (int)n_chunks, save_summary);
        }
    } else if (q.scalar_type() == torch::kFloat32) {
        if (summary_fp16) {
            launch_refresh_impl<float, __half>(q, k, v, out, m0, o_fp32, v0_sum, g0_sum, (int)header, (int)tail, (int)width, (int)n_chunks, save_summary);
        } else {
            launch_refresh_impl<float, float>(q, k, v, out, m0, o_fp32, v0_sum, g0_sum, (int)header, (int)tail, (int)width, (int)n_chunks, save_summary);
        }
    } else {
        TORCH_CHECK(false, "Unsupported dtype for rolm_refresh_fwd");
    }

    auto q0 = save_summary ? (summary_fp16 ? q.to(torch::kBFloat16, false, true) : q.to(torch::kFloat32, false, true))
                           : torch::empty({0}, opts_q);
    return {out, q0, m0, v0_sum, g0_sum};
}

std::vector<torch::Tensor> rolm_route_fwd(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor q0,
    torch::Tensor m0,
    torch::Tensor v0,
    torch::Tensor g0,
    int64_t header,
    int64_t tail,
    int64_t max_chunks,
    bool frozen_reuse
) {
    TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda(), "ROLM route requires CUDA tensors");
    TORCH_CHECK(q.dim() == 3 && k.dim() == 4 && v.dim() == 4, "Expected q[B,Hq,D], k/v[B,Hkv,T,D]");
    TORCH_CHECK(q.size(2) == HEAD_DIM && k.size(3) == HEAD_DIM && v.size(3) == HEAD_DIM, "ROLM CUDA requires head_dim == 64");
    TORCH_CHECK(q.dtype() == k.dtype() && q.dtype() == v.dtype(), "q, k, v dtypes must match");
    TORCH_CHECK(m0.scalar_type() == torch::kFloat32, "m0 must be float32");
    TORCH_CHECK(v0.dtype() == g0.dtype(), "v0 and g0 dtypes must match");

    q = q.contiguous();
    k = k.contiguous();
    v = v.contiguous();
    q0 = q0.contiguous();
    m0 = m0.contiguous();
    v0 = v0.contiguous();
    g0 = g0.contiguous();

    const int64_t B = q.size(0);
    const int64_t H_q = q.size(1);
    const int64_t T = k.size(2);
    const int64_t middle = T - header - tail;
    TORCH_CHECK(middle > 0, "Protected spans overlap");
    const int64_t width = (middle + max_chunks - 1) / max_chunks;
    const int64_t n_chunks = (middle + width - 1) / width;
    TORCH_CHECK(n_chunks <= MAX_CHUNKS_SMEM && m0.size(2) == n_chunks, "Chunk count mismatch");

    auto out = torch::empty_like(q);
    auto best_out = torch::empty({B, H_q}, q.options().dtype(torch::kInt64));

    auto dispatch_sum = [&](auto qkv_tag, auto q0_tag) {
        using QKV_T = decltype(qkv_tag);
        using Q0_T = decltype(q0_tag);
        if (v0.scalar_type() == torch::kFloat16) {
            launch_route_impl<QKV_T, Q0_T, __half>(q, k, v, q0, m0, v0, g0, out, best_out, (int)header, (int)tail, (int)width, (int)n_chunks, frozen_reuse);
        } else if (v0.scalar_type() == torch::kFloat32) {
            launch_route_impl<QKV_T, Q0_T, float>(q, k, v, q0, m0, v0, g0, out, best_out, (int)header, (int)tail, (int)width, (int)n_chunks, frozen_reuse);
        } else {
            TORCH_CHECK(false, "v0/g0 must be float16 or float32");
        }
    };

    auto dispatch_q0 = [&](auto qkv_tag) {
        if (q0.scalar_type() == torch::kBFloat16) {
            dispatch_sum(qkv_tag, __nv_bfloat16{});
        } else if (q0.scalar_type() == torch::kFloat32) {
            dispatch_sum(qkv_tag, float{});
        } else if (q0.scalar_type() == torch::kFloat16) {
            dispatch_sum(qkv_tag, __half{});
        } else {
            TORCH_CHECK(false, "Unsupported q0 dtype");
        }
    };

    if (q.scalar_type() == torch::kBFloat16) {
        dispatch_q0(__nv_bfloat16{});
    } else if (q.scalar_type() == torch::kFloat16) {
        dispatch_q0(__half{});
    } else if (q.scalar_type() == torch::kFloat32) {
        dispatch_q0(float{});
    } else {
        TORCH_CHECK(false, "Unsupported q/k/v dtype for rolm_route_fwd");
    }

    return {out, best_out};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("rolm_refresh_fwd", &rolm_refresh_fwd, "Osprey-50M ROLM refresh forward (CUDA)");
    m.def("rolm_route_fwd", &rolm_route_fwd, "Osprey-50M ROLM route forward (CUDA)");
}
