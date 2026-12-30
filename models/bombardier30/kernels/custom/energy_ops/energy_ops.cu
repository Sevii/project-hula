// Bombardier-30M (sm_120 Blackwell) fused CUDA operators:
//   1. bombardier_critic_block_sigmas       (batched 5-matrix spectral power iteration, 0 host syncs)
//   2. bombardier_critic_rms_scale          (RMSNorm * norm_w * inv_sigma fwd/bwd)
//   3. bombardier_critic_q_norm_rope        (transpose + per-head RMSNorm + partial RoPE fwd/bwd)
//   4. bombardier_critic_cross_attn         (Flash-tiled & Split-KV FP32 GQA cross-attn fwd/bwd, [k_start, k_end] skipping)
//   5. bombardier_critic_swiglu_scaled      (silu(g*sg) * (u*su) * sd fwd/bwd)
//   6. bombardier_precond_gate              (softplus(p).clamp(max) * grad_h fwd/bwd)
//   7. bombardier_tangent_sphere_step       (Riemannian tangent proj + bounded step + unit RMS fwd/bwd)
//   8. bombardier_lane_pool                 (4-lane RMS + softmax readout pool fwd/bwd)
//   9. bombardier_anchor_exit_norm          (post_anchor blend + exit_boundary + coda RMSNorm fwd/bwd)
//  10. bombardier_critic_energy_grad_decode (fused 2-layer critic fwd + exact analytic dE/dh for M <= 8)
//  11. bombardier_riemannian_step_decode    (fused preconditioner + tangent sphere step for M <= 8)

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cmath>
#include <vector>

namespace {

inline torch::Tensor ensure_contig(const torch::Tensor& t) {
    return t.is_contiguous() ? t : t.contiguous();
}

inline torch::Tensor ensure_dtype_contig(const torch::Tensor& t, at::ScalarType dt) {
    if (t.scalar_type() == dt) return t.is_contiguous() ? t : t.contiguous();
    return t.to(dt).contiguous();
}

inline torch::Tensor ensure_f32_contig(const torch::Tensor& t) {
    return ensure_dtype_contig(t, at::kFloat);
}

// ============================================================================
// Common Device Helpers
// ============================================================================

__device__ __forceinline__ float to_float(float x) { return x; }
__device__ __forceinline__ float to_float(at::BFloat16 x) {
    return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&x));
}

template <typename T>
__device__ __forceinline__ T from_float(float x);

template <>
__device__ __forceinline__ float from_float<float>(float x) { return x; }

template <>
__device__ __forceinline__ at::BFloat16 from_float<at::BFloat16>(float x) {
    __nv_bfloat16 b = __float2bfloat16(x);
    return *reinterpret_cast<at::BFloat16*>(&b);
}

__device__ __forceinline__ float fast_sigmoid(float x) {
    if (x >= 0.0f) {
        return 1.0f / (1.0f + expf(-x));
    }
    float e = expf(x);
    return e / (1.0f + e);
}

__device__ __forceinline__ float fast_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ float warp_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float half_warp_sum(float v, unsigned mask) {
    v += __shfl_xor_sync(mask, v, 8);
    v += __shfl_xor_sync(mask, v, 4);
    v += __shfl_xor_sync(mask, v, 2);
    v += __shfl_xor_sync(mask, v, 1);
    return v;
}

__device__ __forceinline__ float half_warp_max(float v, unsigned mask) {
    v = fmaxf(v, __shfl_xor_sync(mask, v, 8));
    v = fmaxf(v, __shfl_xor_sync(mask, v, 4));
    v = fmaxf(v, __shfl_xor_sync(mask, v, 2));
    v = fmaxf(v, __shfl_xor_sync(mask, v, 1));
    return v;
}

__device__ __forceinline__ float sub8_sum(float v, unsigned mask) {
    v += __shfl_xor_sync(mask, v, 4);
    v += __shfl_xor_sync(mask, v, 2);
    v += __shfl_xor_sync(mask, v, 1);
    return v;
}

__device__ __forceinline__ float block_sum_128(float v, float* smem) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    v = warp_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float x = (lane < 4) ? smem[lane] : 0.0f;
        x = warp_sum(x);
        if (lane == 0) smem[0] = x;
    }
    __syncthreads();
    float out = smem[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ float block_sum_512(float v, float* smem) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    v = warp_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float x = (lane < 16) ? smem[lane] : 0.0f;
        x = warp_sum(x);
        if (lane == 0) smem[0] = x;
    }
    __syncthreads();
    float out = smem[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ float block_sum_256(float v, float* smem) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    v = warp_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float x = (lane < 8) ? smem[lane] : 0.0f;
        x = warp_sum(x);
        if (lane == 0) smem[0] = x;
    }
    __syncthreads();
    float out = smem[0];
    __syncthreads();
    return out;
}

// 2-stage column reduction: part [P, D] FP32 -> out [D] T (zero global atomics)
template <typename T>
__global__ void reduce_2d_kernel(const float* __restrict__ part, T* __restrict__ out, int P, int D) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float acc = 0.0f;
    for (int p = 0; p < P; ++p) {
        acc += part[p * D + d];
    }
    out[d] = from_float<T>(acc);
}

void launch_reduce_2d(const torch::Tensor& part, torch::Tensor& out, cudaStream_t stream) {
    int P = static_cast<int>(part.size(0));
    int D = static_cast<int>(part.size(1));
    if (D == 0) return;
    if (P == 0) {
        out.zero_();
        return;
    }
    int threads = 256;
    int blocks = (D + threads - 1) / threads;
    if (out.scalar_type() == at::kFloat) {
        reduce_2d_kernel<float><<<blocks, threads, 0, stream>>>(
            part.data_ptr<float>(), out.data_ptr<float>(), P, D);
    } else {
        reduce_2d_kernel<at::BFloat16><<<blocks, threads, 0, stream>>>(
            part.data_ptr<float>(), out.data_ptr<at::BFloat16>(), P, D);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ============================================================================
// 1. Batched 5-Matrix Spectral Power Iteration (0 CPU-GPU syncs)
// ============================================================================

struct MatSpec {
    const void* w;
    const void* u_in;
    float* u_out;
    int M;
    int N;
    int w_bf16;
    int u_bf16;
};

struct BlockSpec5 {
    MatSpec mats[5];
};

__device__ __forceinline__ float load_elem(const void* ptr, int idx, int is_bf16) {
    if (is_bf16) {
        return to_float(static_cast<const at::BFloat16*>(ptr)[idx]);
    }
    return static_cast<const float*>(ptr)[idx];
}

// Multi-block (40-SM) power-iteration helpers for full-width critic blocks (max_M, max_N >= 256)
__global__ void sigmas_init_u_kernel(BlockSpec5 spec, float* __restrict__ u_buf, int max_M) {
    int bid = blockIdx.x;
    MatSpec m = spec.mats[bid];
    int M = m.M;
    int tid = threadIdx.x;
    __shared__ float red[8];
    float* u_dst = u_buf + bid * max_M;

    float ss = 0.0f;
    for (int i = tid; i < M; i += 256) {
        float v = load_elem(m.u_in, i, m.u_bf16);
        u_dst[i] = v;
        ss = fmaf(v, v, ss);
    }
    float n0 = sqrtf(block_sum_256(ss, red));
    if (n0 < 1e-12f) {
        for (int i = tid; i < M; i += 256) u_dst[i] = (i == 0) ? 1.0f : 0.0f;
    } else {
        float inv = 1.0f / fmaxf(n0, 1e-12f);
        for (int i = tid; i < M; i += 256) u_dst[i] *= inv;
    }
}

__global__ void sigmas_wt_u_split_kernel(
    BlockSpec5 spec, const float* __restrict__ u_buf, float* __restrict__ v_part,
    int max_M, int max_N, int s_split
) {
    int s = blockIdx.x;
    int bid = blockIdx.y;
    MatSpec m = spec.mats[bid];
    int M = m.M;
    int N = m.N;
    int tid = threadIdx.x;

    int per = (M + s_split - 1) / s_split;
    int i_lo = s * per;
    int i_hi = min(M, i_lo + per);

    const float* u = u_buf + bid * max_M;
    float* vp = v_part + (bid * s_split + s) * max_N;

    if (!m.w_bf16 && (N & 3) == 0) {
        const float4* wf4 = static_cast<const float4*>(m.w);
        int N4 = N >> 2;
        for (int j4 = tid; j4 < N4; j4 += 256) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int i = i_lo; i < i_hi; ++i) {
                float ui = u[i];
                float4 wv = wf4[static_cast<int64_t>(i) * N4 + j4];
                acc.x = fmaf(wv.x, ui, acc.x);
                acc.y = fmaf(wv.y, ui, acc.y);
                acc.z = fmaf(wv.z, ui, acc.z);
                acc.w = fmaf(wv.w, ui, acc.w);
            }
            reinterpret_cast<float4*>(vp)[j4] = acc;
        }
    } else {
        for (int j = tid; j < N; j += 256) {
            float acc = 0.0f;
            for (int i = i_lo; i < i_hi; ++i) {
                acc = fmaf(load_elem(m.w, i * N + j, m.w_bf16), u[i], acc);
            }
            vp[j] = acc;
        }
    }
}

__global__ void sigmas_v_reduce_norm_kernel(
    BlockSpec5 spec, const float* __restrict__ v_part, float* __restrict__ v_buf,
    int max_N, int s_split
) {
    int bid = blockIdx.x;
    int N = spec.mats[bid].N;
    int tid = threadIdx.x;
    __shared__ float red[8];
    float* v_dst = v_buf + bid * max_N;

    float ss = 0.0f;
    for (int j = tid; j < N; j += 256) {
        float acc = 0.0f;
        for (int s = 0; s < s_split; ++s) acc += v_part[(bid * s_split + s) * max_N + j];
        v_dst[j] = acc;
        ss = fmaf(acc, acc, ss);
    }
    float inv = 1.0f / fmaxf(sqrtf(block_sum_256(ss, red)), 1e-12f);
    for (int j = tid; j < N; j += 256) v_dst[j] *= inv;
}

__global__ void sigmas_w_v_split_kernel(
    BlockSpec5 spec, const float* __restrict__ v_buf, float* __restrict__ u_raw,
    int max_M, int max_N, int s_split
) {
    int s = blockIdx.x;
    int bid = blockIdx.y;
    MatSpec m = spec.mats[bid];
    int M = m.M;
    int N = m.N;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    int per = (M + s_split - 1) / s_split;
    int i_lo = s * per;
    int i_hi = min(M, i_lo + per);

    const float* v = v_buf + bid * max_N;
    float* ur = u_raw + bid * max_M;

    if (!m.w_bf16 && (N & 3) == 0) {
        const float4* wf4 = static_cast<const float4*>(m.w);
        const float4* v4 = reinterpret_cast<const float4*>(v);
        int N4 = N >> 2;
        for (int i = i_lo + warp; i < i_hi; i += 8) {
            const float4* row4 = wf4 + static_cast<int64_t>(i) * N4;
            float acc = 0.0f;
            for (int j4 = lane; j4 < N4; j4 += 32) {
                float4 wv = row4[j4];
                float4 vv = v4[j4];
                acc = fmaf(wv.x, vv.x, fmaf(wv.y, vv.y, fmaf(wv.z, vv.z, fmaf(wv.w, vv.w, acc))));
            }
            acc = warp_sum(acc);
            if (lane == 0) ur[i] = acc;
        }
    } else {
        for (int i = i_lo + warp; i < i_hi; i += 8) {
            float acc = 0.0f;
            for (int j = lane; j < N; j += 32) {
                acc = fmaf(load_elem(m.w, i * N + j, m.w_bf16), v[j], acc);
            }
            acc = warp_sum(acc);
            if (lane == 0) ur[i] = acc;
        }
    }
}

__global__ void sigmas_u_norm_kernel(
    BlockSpec5 spec, const float* __restrict__ u_raw, float* __restrict__ u_buf,
    float* __restrict__ inv_sigmas, int max_M, bool is_last
) {
    int bid = blockIdx.x;
    MatSpec m = spec.mats[bid];
    int M = m.M;
    int tid = threadIdx.x;
    __shared__ float red[8];
    const float* ur = u_raw + bid * max_M;
    float* ud = u_buf + bid * max_M;

    float ss = 0.0f;
    for (int i = tid; i < M; i += 256) {
        float val = ur[i];
        ss = fmaf(val, val, ss);
    }
    float nw = sqrtf(block_sum_256(ss, red));
    float inv = 1.0f / fmaxf(nw, 1e-12f);

    if (!is_last) {
        for (int i = tid; i < M; i += 256) ud[i] = ur[i] * inv;
        return;
    }

    float dp = 0.0f;
    for (int i = tid; i < M; i += 256) {
        float un = ur[i] * inv;
        ud[i] = un;
        dp = fmaf(un, load_elem(m.u_in, i, m.u_bf16), dp);
    }
    float sgn = (block_sum_256(dp, red) < 0.0f) ? -1.0f : 1.0f;
    for (int i = tid; i < M; i += 256) {
        m.u_out[i] = sgn * ud[i];
    }
    if (tid == 0) {
        inv_sigmas[bid] = 1.0f / fmaxf(1.0f, nw);
    }
}

__global__ void critic_block_sigmas_kernel(BlockSpec5 spec, float* __restrict__ inv_sigmas, int n_iters) {
    int bid = blockIdx.x;
    MatSpec m = spec.mats[bid];
    int M = m.M;
    int N = m.N;
    int tid = threadIdx.x;
    int warp = tid >> 5;  // 0..15 (blockDim = 512)
    int lane = tid & 31;

    extern __shared__ float smem[];
    float* red = smem;               // [16]
    float* u_s = smem + 16;          // [M]
    float* v_s = u_s + M;            // [N]

    // 1. Load u_prev and normalize (guarding near-zero norm without host sync)
    float ss0 = 0.0f;
    for (int i = tid; i < M; i += 512) {
        float val = load_elem(m.u_in, i, m.u_bf16);
        u_s[i] = val;
        ss0 += val * val;
    }
    float n0 = sqrtf(block_sum_512(ss0, red));
    if (n0 < 1e-12f) {
        for (int i = tid; i < M; i += 512) {
            u_s[i] = (i == 0) ? 1.0f : 0.0f;
        }
    } else {
        float inv_n0 = 1.0f / fmaxf(n0, 1e-12f);
        for (int i = tid; i < M; i += 512) {
            u_s[i] *= inv_n0;
        }
    }
    __syncthreads();

    float sigma = 1.0f;
    int iters = n_iters > 0 ? n_iters : 1;
    bool use_f4 = (!m.w_bf16) && ((N & 3) == 0);

    for (int it = 0; it < iters; ++it) {
        // v = W^T u (float4 coalesced across 512 threads)
        float v_ss = 0.0f;
        if (use_f4) {
            const float4* wf4 = static_cast<const float4*>(m.w);
            int N4 = N >> 2;
            // Split 512 threads into row-stripes when N4 <= 256 for 2-4x higher ILP!
            if (N4 <= 128) {
                // 4 row-stripes x 128 float4 columns (covers N <= 512!)
                int stripe = tid >> 7;  // 0..3
                int j4 = tid & 127;
                float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (j4 < N4) {
                    for (int i = stripe; i < M; i += 4) {
                        float ui = u_s[i];
                        float4 wv = wf4[static_cast<int64_t>(i) * N4 + j4];
                        acc.x = fmaf(wv.x, ui, acc.x);
                        acc.y = fmaf(wv.y, ui, acc.y);
                        acc.z = fmaf(wv.z, ui, acc.z);
                        acc.w = fmaf(wv.w, ui, acc.w);
                    }
                }
                // Accumulate stripe partials in v_s using 4 phases
                if (stripe == 0 && j4 < N4) {
                    v_s[4 * j4 + 0] = acc.x; v_s[4 * j4 + 1] = acc.y;
                    v_s[4 * j4 + 2] = acc.z; v_s[4 * j4 + 3] = acc.w;
                }
                __syncthreads();
                for (int s = 1; s < 4; ++s) {
                    if (stripe == s && j4 < N4) {
                        v_s[4 * j4 + 0] += acc.x; v_s[4 * j4 + 1] += acc.y;
                        v_s[4 * j4 + 2] += acc.z; v_s[4 * j4 + 3] += acc.w;
                    }
                    __syncthreads();
                }
                for (int j = tid; j < N; j += 512) v_ss = fmaf(v_s[j], v_s[j], v_ss);
            } else if (N4 <= 256) {
                // 2 row-stripes x 256 float4 columns (covers N <= 1024!)
                int stripe = tid >> 8;  // 0..1
                int j4 = tid & 255;
                float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (j4 < N4) {
                    for (int i = stripe; i < M; i += 2) {
                        float ui = u_s[i];
                        float4 wv = wf4[static_cast<int64_t>(i) * N4 + j4];
                        acc.x = fmaf(wv.x, ui, acc.x);
                        acc.y = fmaf(wv.y, ui, acc.y);
                        acc.z = fmaf(wv.z, ui, acc.z);
                        acc.w = fmaf(wv.w, ui, acc.w);
                    }
                }
                if (stripe == 0 && j4 < N4) {
                    v_s[4 * j4 + 0] = acc.x; v_s[4 * j4 + 1] = acc.y;
                    v_s[4 * j4 + 2] = acc.z; v_s[4 * j4 + 3] = acc.w;
                }
                __syncthreads();
                if (stripe == 1 && j4 < N4) {
                    v_s[4 * j4 + 0] += acc.x; v_s[4 * j4 + 1] += acc.y;
                    v_s[4 * j4 + 2] += acc.z; v_s[4 * j4 + 3] += acc.w;
                }
                __syncthreads();
                for (int j = tid; j < N; j += 512) v_ss = fmaf(v_s[j], v_s[j], v_ss);
            } else {
                for (int j4 = tid; j4 < N4; j4 += 512) {
                    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    for (int i = 0; i < M; ++i) {
                        float ui = u_s[i];
                        float4 wv = wf4[static_cast<int64_t>(i) * N4 + j4];
                        acc.x = fmaf(wv.x, ui, acc.x);
                        acc.y = fmaf(wv.y, ui, acc.y);
                        acc.z = fmaf(wv.z, ui, acc.z);
                        acc.w = fmaf(wv.w, ui, acc.w);
                    }
                    v_s[4 * j4 + 0] = acc.x; v_s[4 * j4 + 1] = acc.y;
                    v_s[4 * j4 + 2] = acc.z; v_s[4 * j4 + 3] = acc.w;
                    v_ss += acc.x * acc.x + acc.y * acc.y + acc.z * acc.z + acc.w * acc.w;
                }
            }
        } else {
            for (int j = tid; j < N; j += 512) {
                float acc = 0.0f;
                for (int i = 0; i < M; ++i) {
                    acc = fmaf(load_elem(m.w, i * N + j, m.w_bf16), u_s[i], acc);
                }
                v_s[j] = acc;
                v_ss = fmaf(acc, acc, v_ss);
            }
        }
        float nv = sqrtf(block_sum_512(v_ss, red));
        float inv_nv = 1.0f / fmaxf(nv, 1e-12f);
        for (int j = tid; j < N; j += 512) {
            v_s[j] *= inv_nv;
        }
        __syncthreads();

        // w_v = W v (16 warps, float4 coalesced loads!)
        if (use_f4) {
            const float4* wf4 = static_cast<const float4*>(m.w);
            int N4 = N >> 2;
            const float4* vs4 = reinterpret_cast<const float4*>(v_s);
            for (int i = warp; i < M; i += 16) {
                const float4* row4 = wf4 + static_cast<int64_t>(i) * N4;
                float acc = 0.0f;
                for (int j4 = lane; j4 < N4; j4 += 32) {
                    float4 wv = row4[j4];
                    float4 vv = vs4[j4];
                    acc = fmaf(wv.x, vv.x, fmaf(wv.y, vv.y, fmaf(wv.z, vv.z, fmaf(wv.w, vv.w, acc))));
                }
                acc = warp_sum(acc);
                if (lane == 0) u_s[i] = acc;
            }
        } else {
            for (int i = warp; i < M; i += 16) {
                float acc = 0.0f;
                for (int j = lane; j < N; j += 32) {
                    acc = fmaf(load_elem(m.w, i * N + j, m.w_bf16), v_s[j], acc);
                }
                acc = warp_sum(acc);
                if (lane == 0) u_s[i] = acc;
            }
        }
        __syncthreads();

        float u_ss = 0.0f;
        for (int i = tid; i < M; i += 512) {
            float val = u_s[i];
            u_ss = fmaf(val, val, u_ss);
        }
        float nw = sqrtf(block_sum_512(u_ss, red));
        float inv_nw = 1.0f / fmaxf(nw, 1e-12f);
        for (int i = tid; i < M; i += 512) {
            u_s[i] *= inv_nw;
        }
        if (it == iters - 1) {
            sigma = fmaxf(1.0f, nw);
        }
        __syncthreads();
    }

    // Sign alignment with u_prev
    float dp = 0.0f;
    for (int i = tid; i < M; i += 512) {
        dp = fmaf(u_s[i], load_elem(m.u_in, i, m.u_bf16), dp);
    }
    float dot_prev = block_sum_512(dp, red);
    float sgn = (dot_prev < 0.0f) ? -1.0f : 1.0f;
    for (int i = tid; i < M; i += 512) {
        m.u_out[i] = sgn * u_s[i];
    }
    if (tid == 0) {
        inv_sigmas[bid] = 1.0f / sigma;
    }
}

std::vector<torch::Tensor> critic_block_sigmas_cuda(
    torch::Tensor wq, torch::Tensor uq,
    torch::Tensor wo, torch::Tensor uo,
    torch::Tensor wg, torch::Tensor ug,
    torch::Tensor wu, torch::Tensor uu,
    torch::Tensor wd, torch::Tensor ud,
    int64_t n_iters
) {
    c10::cuda::CUDAGuard guard(wq.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    torch::Tensor ws[5] = {
        ensure_contig(wq), ensure_contig(wo), ensure_contig(wg), ensure_contig(wu), ensure_contig(wd)
    };
    torch::Tensor us[5] = {
        ensure_contig(uq), ensure_contig(uo), ensure_contig(ug), ensure_contig(uu), ensure_contig(ud)
    };

    auto f32_opts = torch::TensorOptions().dtype(at::kFloat).device(wq.device());
    torch::Tensor inv_sigmas = torch::empty({5}, f32_opts);
    torch::Tensor u_outs[5];
    BlockSpec5 spec;
    int max_mn = 0;
    int max_M = 0;
    int max_N = 0;

    for (int k = 0; k < 5; ++k) {
        int M = static_cast<int>(ws[k].size(0));
        int N = static_cast<int>(ws[k].size(1));
        max_mn = std::max(max_mn, M + N);
        max_M = std::max(max_M, M);
        max_N = std::max(max_N, N);
        u_outs[k] = torch::empty({M}, f32_opts);
        spec.mats[k].w = ws[k].data_ptr();
        spec.mats[k].u_in = us[k].data_ptr();
        spec.mats[k].u_out = u_outs[k].data_ptr<float>();
        spec.mats[k].M = M;
        spec.mats[k].N = N;
        spec.mats[k].w_bf16 = (ws[k].scalar_type() == at::kBFloat16) ? 1 : 0;
        spec.mats[k].u_bf16 = (us[k].scalar_type() == at::kBFloat16) ? 1 : 0;
    }

    int iters = std::max(1, static_cast<int>(n_iters));
    if (max_M >= 256 && max_N >= 256) {
        constexpr int S_SPLIT = 8;
        int64_t total_floats = 5LL * max_M + 5LL * max_M + 5LL * max_N + 5LL * S_SPLIT * max_N;
        auto scratch = torch::empty({total_floats}, f32_opts);
        float* u_buf = scratch.data_ptr<float>();
        float* u_raw = u_buf + 5LL * max_M;
        float* v_buf = u_raw + 5LL * max_M;
        float* v_part = v_buf + 5LL * max_N;

        sigmas_init_u_kernel<<<5, 256, 0, stream>>>(spec, u_buf, max_M);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        dim3 g_split(S_SPLIT, 5);
        for (int it = 0; it < iters; ++it) {
            sigmas_wt_u_split_kernel<<<g_split, 256, 0, stream>>>(spec, u_buf, v_part, max_M, max_N, S_SPLIT);
            sigmas_v_reduce_norm_kernel<<<5, 256, 0, stream>>>(spec, v_part, v_buf, max_N, S_SPLIT);
            sigmas_w_v_split_kernel<<<g_split, 256, 0, stream>>>(spec, v_buf, u_raw, max_M, max_N, S_SPLIT);
            sigmas_u_norm_kernel<<<5, 256, 0, stream>>>(
                spec, u_raw, u_buf, inv_sigmas.data_ptr<float>(), max_M, it == (iters - 1));
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return {inv_sigmas, u_outs[0], u_outs[1], u_outs[2], u_outs[3], u_outs[4]};
    }

    TORCH_CHECK(max_mn <= 8192, "critic_block_sigmas_cuda supports M + N <= 8192");
    size_t smem_bytes = static_cast<size_t>(max_mn + 16) * sizeof(float);
    critic_block_sigmas_kernel<<<5, 512, smem_bytes, stream>>>(
        spec, inv_sigmas.data_ptr<float>(), iters);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return {inv_sigmas, u_outs[0], u_outs[1], u_outs[2], u_outs[3], u_outs[4]};
}

// ============================================================================
// 2. Critic RMSNorm + Spectral Scale (z = rms(h) * norm_w * inv_sigma)
// ============================================================================

// Fast float4 single-pass FP32 RMS+scale for D == 512 (blockDim = 128, 1 float4/thread, zero re-reads!)
__global__ void critic_rms_scale_fwd_f4_512_kernel(
    const float* __restrict__ h,
    const float* __restrict__ w,
    const float* __restrict__ inv_sigma_ptr,
    float* __restrict__ z,
    int N, float eps
) {
    int row = blockIdx.x;
    if (row >= N) return;
    int tid = threadIdx.x;
    __shared__ float red[4];
    float4 hv = reinterpret_cast<const float4*>(h + static_cast<int64_t>(row) * 512)[tid];
    float4 wv = reinterpret_cast<const float4*>(w)[tid];
    float ss = hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
    float s = rsqrtf(block_sum_128(ss, red) * (1.0f / 512.0f) + eps) * inv_sigma_ptr[0];
    float4 out = make_float4(hv.x * s * wv.x, hv.y * s * wv.y, hv.z * s * wv.z, hv.w * s * wv.w);
    reinterpret_cast<float4*>(z + static_cast<int64_t>(row) * 512)[tid] = out;
}

__global__ void critic_rms_scale_bwd_f4_512_kernel(
    const float* __restrict__ dz,
    const float* __restrict__ h,
    const float* __restrict__ w,
    const float* __restrict__ inv_sigma_ptr,
    float* __restrict__ dh,
    float* __restrict__ part_dw,
    int N, float eps
) {
    int bid = blockIdx.x;
    int grid = gridDim.x;
    int tid = threadIdx.x;
    __shared__ float red[4];
    float inv_s = inv_sigma_ptr[0];
    float4 wv = reinterpret_cast<const float4*>(w)[tid];
    float4 dw_acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (int row = bid; row < N; row += grid) {
        float4 hv  = reinterpret_cast<const float4*>(h  + static_cast<int64_t>(row) * 512)[tid];
        float4 dzv = reinterpret_cast<const float4*>(dz + static_cast<int64_t>(row) * 512)[tid];
        float4 gv  = make_float4(dzv.x * wv.x * inv_s, dzv.y * wv.y * inv_s, dzv.z * wv.z * inv_s, dzv.w * wv.w * inv_s);
        float ss = hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
        float dot = gv.x * hv.x + gv.y * hv.y + gv.z * hv.z + gv.w * hv.w;
        float r = rsqrtf(block_sum_128(ss, red) * (1.0f / 512.0f) + eps);
        float coeff = r * r * (block_sum_128(dot, red) * (1.0f / 512.0f));
        float r_s = r * inv_s;
        float4 out = make_float4(
            r * (gv.x - hv.x * coeff), r * (gv.y - hv.y * coeff),
            r * (gv.z - hv.z * coeff), r * (gv.w - hv.w * coeff));
        reinterpret_cast<float4*>(dh + static_cast<int64_t>(row) * 512)[tid] = out;
        dw_acc.x = fmaf(dzv.x * hv.x, r_s, dw_acc.x);
        dw_acc.y = fmaf(dzv.y * hv.y, r_s, dw_acc.y);
        dw_acc.z = fmaf(dzv.z * hv.z, r_s, dw_acc.z);
        dw_acc.w = fmaf(dzv.w * hv.w, r_s, dw_acc.w);
    }
    reinterpret_cast<float4*>(part_dw + static_cast<int64_t>(bid) * 512)[tid] = dw_acc;
}

template <typename T, typename W_T>
__global__ void critic_rms_scale_fwd_kernel(
    const T* __restrict__ h,
    const W_T* __restrict__ w,
    const float* __restrict__ inv_sigma_ptr,
    T* __restrict__ z,
    int N, int D, float eps
) {
    int row = blockIdx.x;
    if (row >= N) return;
    int tid = threadIdx.x;
    __shared__ float red[8];

    const T* h_row = h + static_cast<int64_t>(row) * D;
    T* z_row = z + static_cast<int64_t>(row) * D;

    float ss = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float v = to_float(h_row[d]);
        ss = fmaf(v, v, ss);
    }
    float inv_r = rsqrtf(block_sum_256(ss, red) / static_cast<float>(D) + eps);
    float s = inv_r * inv_sigma_ptr[0];

    for (int d = tid; d < D; d += 256) {
        z_row[d] = from_float<T>(to_float(h_row[d]) * s * to_float(w[d]));
    }
}

template <typename T, typename W_T>
__global__ void critic_rms_scale_bwd_kernel(
    const T* __restrict__ dz,
    const T* __restrict__ h,
    const W_T* __restrict__ w,
    const float* __restrict__ inv_sigma_ptr,
    T* __restrict__ dh,
    float* __restrict__ part_dw,
    int N, int D, float eps
) {
    int bid = blockIdx.x;
    int grid = gridDim.x;
    int tid = threadIdx.x;
    __shared__ float red[8];
    float inv_s = inv_sigma_ptr[0];

    float* dw_row = part_dw + static_cast<int64_t>(bid) * D;
    for (int d = tid; d < D; d += 256) {
        dw_row[d] = 0.0f;
    }

    for (int row = bid; row < N; row += grid) {
        const T* h_row = h + static_cast<int64_t>(row) * D;
        const T* dz_row = dz + static_cast<int64_t>(row) * D;
        T* dh_row = dh + static_cast<int64_t>(row) * D;

        float ss = 0.0f;
        float dot_gh = 0.0f;
        for (int d = tid; d < D; d += 256) {
            float hv = to_float(h_row[d]);
            float gv = to_float(dz_row[d]) * to_float(w[d]) * inv_s;
            ss = fmaf(hv, hv, ss);
            dot_gh = fmaf(gv, hv, dot_gh);
        }
        float r = rsqrtf(block_sum_256(ss, red) / static_cast<float>(D) + eps);
        float m_gh = block_sum_256(dot_gh, red) / static_cast<float>(D);
        float coeff = r * r * m_gh;
        float r_s = r * inv_s;

        for (int d = tid; d < D; d += 256) {
            float hv = to_float(h_row[d]);
            float dzv = to_float(dz_row[d]);
            float gv = dzv * to_float(w[d]) * inv_s;
            dh_row[d] = from_float<T>(r * (gv - hv * coeff));
            dw_row[d] += dzv * hv * r_s;
        }
    }
}

torch::Tensor critic_rms_scale_fwd_cuda(
    torch::Tensor h, torch::Tensor norm_w, torch::Tensor inv_sigma, double eps
) {
    c10::cuda::CUDAGuard guard(h.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto h_c = h.contiguous();
    auto w_c = norm_w.contiguous();
    auto s_c = inv_sigma.to(at::kFloat).contiguous();
    auto z = torch::empty_like(h_c);

    int D = static_cast<int>(h_c.size(-1));
    int N = static_cast<int>(h_c.numel() / D);
    if (N == 0) return z;

    if (h_c.scalar_type() == at::kFloat) {
        if (w_c.scalar_type() == at::kFloat) {
            if (D == 512) {
                critic_rms_scale_fwd_f4_512_kernel<<<N, 128, 0, stream>>>(
                    h_c.data_ptr<float>(), w_c.data_ptr<float>(), s_c.data_ptr<float>(),
                    z.data_ptr<float>(), N, static_cast<float>(eps));
            } else {
                critic_rms_scale_fwd_kernel<float, float><<<N, 256, 0, stream>>>(
                    h_c.data_ptr<float>(), w_c.data_ptr<float>(), s_c.data_ptr<float>(),
                    z.data_ptr<float>(), N, D, static_cast<float>(eps));
            }
        } else {
            critic_rms_scale_fwd_kernel<float, at::BFloat16><<<N, 256, 0, stream>>>(
                h_c.data_ptr<float>(), w_c.data_ptr<at::BFloat16>(), s_c.data_ptr<float>(),
                z.data_ptr<float>(), N, D, static_cast<float>(eps));
        }
    } else {
        if (w_c.scalar_type() == at::kFloat) {
            critic_rms_scale_fwd_kernel<at::BFloat16, float><<<N, 256, 0, stream>>>(
                h_c.data_ptr<at::BFloat16>(), w_c.data_ptr<float>(), s_c.data_ptr<float>(),
                z.data_ptr<at::BFloat16>(), N, D, static_cast<float>(eps));
        } else {
            critic_rms_scale_fwd_kernel<at::BFloat16, at::BFloat16><<<N, 256, 0, stream>>>(
                h_c.data_ptr<at::BFloat16>(), w_c.data_ptr<at::BFloat16>(), s_c.data_ptr<float>(),
                z.data_ptr<at::BFloat16>(), N, D, static_cast<float>(eps));
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return z;
}

std::vector<torch::Tensor> critic_rms_scale_bwd_cuda(
    torch::Tensor dz, torch::Tensor h, torch::Tensor norm_w, torch::Tensor inv_sigma, double eps
) {
    c10::cuda::CUDAGuard guard(h.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto dz_c = dz.contiguous();
    auto h_c = h.contiguous();
    auto w_c = norm_w.contiguous();
    auto s_c = inv_sigma.to(at::kFloat).contiguous();

    auto dh = torch::empty_like(h_c);
    auto dw = torch::empty_like(w_c);
    int D = static_cast<int>(h_c.size(-1));
    int N = static_cast<int>(h_c.numel() / D);
    if (N == 0) {
        dw.zero_();
        return {dh, dw};
    }

    int G = std::min(N, (D == 512 && h_c.scalar_type() == at::kFloat) ? 64 : 128);
    auto part_dw = torch::empty({G, D}, torch::TensorOptions().dtype(at::kFloat).device(h.device()));

    if (h_c.scalar_type() == at::kFloat) {
        if (w_c.scalar_type() == at::kFloat) {
            if (D == 512) {
                critic_rms_scale_bwd_f4_512_kernel<<<G, 128, 0, stream>>>(
                    dz_c.data_ptr<float>(), h_c.data_ptr<float>(), w_c.data_ptr<float>(),
                    s_c.data_ptr<float>(), dh.data_ptr<float>(), part_dw.data_ptr<float>(),
                    N, static_cast<float>(eps));
            } else {
                critic_rms_scale_bwd_kernel<float, float><<<G, 256, 0, stream>>>(
                    dz_c.data_ptr<float>(), h_c.data_ptr<float>(), w_c.data_ptr<float>(),
                    s_c.data_ptr<float>(), dh.data_ptr<float>(), part_dw.data_ptr<float>(),
                    N, D, static_cast<float>(eps));
            }
        } else {
            critic_rms_scale_bwd_kernel<float, at::BFloat16><<<G, 256, 0, stream>>>(
                dz_c.data_ptr<float>(), h_c.data_ptr<float>(), w_c.data_ptr<at::BFloat16>(),
                s_c.data_ptr<float>(), dh.data_ptr<float>(), part_dw.data_ptr<float>(),
                N, D, static_cast<float>(eps));
        }
    } else {
        if (w_c.scalar_type() == at::kFloat) {
            critic_rms_scale_bwd_kernel<at::BFloat16, float><<<G, 256, 0, stream>>>(
                dz_c.data_ptr<at::BFloat16>(), h_c.data_ptr<at::BFloat16>(), w_c.data_ptr<float>(),
                s_c.data_ptr<float>(), dh.data_ptr<at::BFloat16>(), part_dw.data_ptr<float>(),
                N, D, static_cast<float>(eps));
        } else {
            critic_rms_scale_bwd_kernel<at::BFloat16, at::BFloat16><<<G, 256, 0, stream>>>(
                dz_c.data_ptr<at::BFloat16>(), h_c.data_ptr<at::BFloat16>(), w_c.data_ptr<at::BFloat16>(),
                s_c.data_ptr<float>(), dh.data_ptr<at::BFloat16>(), part_dw.data_ptr<float>(),
                N, D, static_cast<float>(eps));
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    launch_reduce_2d(part_dw, dw, stream);
    return {dh, dw};
}

// ============================================================================
// 2b. Fused Residual Add + RMSNorm + Spectral Scale:
//     h_out = h + delta * inv_res_scale
//     z     = rms(h_out, eps) * norm_w * inv_out_scale
// ============================================================================

__global__ void critic_res_rms_scale_fwd_f4_512_kernel(
    const float* __restrict__ h,
    const float* __restrict__ delta,
    const float* __restrict__ inv_res_ptr,
    const float* __restrict__ norm_w,
    const float* __restrict__ inv_out_ptr,
    float* __restrict__ h_out,
    float* __restrict__ z,
    int N, float eps
) {
    int row = blockIdx.x;
    if (row >= N) return;
    int tid = threadIdx.x;
    __shared__ float red[4];
    float ir = inv_res_ptr[0];
    float io = inv_out_ptr[0];
    float4 hv = reinterpret_cast<const float4*>(h + static_cast<int64_t>(row) * 512)[tid];
    float4 dv = reinterpret_cast<const float4*>(delta + static_cast<int64_t>(row) * 512)[tid];
    float4 wv = reinterpret_cast<const float4*>(norm_w)[tid];
    float4 ov = make_float4(hv.x + dv.x * ir, hv.y + dv.y * ir, hv.z + dv.z * ir, hv.w + dv.w * ir);
    reinterpret_cast<float4*>(h_out + static_cast<int64_t>(row) * 512)[tid] = ov;
    float ss = ov.x * ov.x + ov.y * ov.y + ov.z * ov.z + ov.w * ov.w;
    float s = rsqrtf(block_sum_128(ss, red) * (1.0f / 512.0f) + eps) * io;
    reinterpret_cast<float4*>(z + static_cast<int64_t>(row) * 512)[tid] = make_float4(
        ov.x * s * wv.x, ov.y * s * wv.y, ov.z * s * wv.z, ov.w * s * wv.w);
}

__global__ void critic_res_rms_scale_bwd_f4_512_kernel(
    const float* __restrict__ dh_out,
    const float* __restrict__ dz,
    const float* __restrict__ h_out,
    const float* __restrict__ inv_res_ptr,
    const float* __restrict__ norm_w,
    const float* __restrict__ inv_out_ptr,
    float* __restrict__ dh,
    float* __restrict__ d_delta,
    float* __restrict__ part_dw,
    int N, float eps
) {
    int bid = blockIdx.x;
    int grid = gridDim.x;
    int tid = threadIdx.x;
    __shared__ float red[4];
    float ir = inv_res_ptr[0];
    float io = inv_out_ptr[0];
    float4 wv = reinterpret_cast<const float4*>(norm_w)[tid];
    float4 dw_acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (int row = bid; row < N; row += grid) {
        float4 ov  = reinterpret_cast<const float4*>(h_out  + static_cast<int64_t>(row) * 512)[tid];
        float4 dho = reinterpret_cast<const float4*>(dh_out + static_cast<int64_t>(row) * 512)[tid];
        float4 dzv = reinterpret_cast<const float4*>(dz     + static_cast<int64_t>(row) * 512)[tid];
        float4 gv  = make_float4(dzv.x * wv.x * io, dzv.y * wv.y * io, dzv.z * wv.z * io, dzv.w * wv.w * io);
        float ss = ov.x * ov.x + ov.y * ov.y + ov.z * ov.z + ov.w * ov.w;
        float dot = gv.x * ov.x + gv.y * ov.y + gv.z * ov.z + gv.w * ov.w;
        float r = rsqrtf(block_sum_128(ss, red) * (1.0f / 512.0f) + eps);
        float coeff = r * r * (block_sum_128(dot, red) * (1.0f / 512.0f));
        float r_io = r * io;
        float4 tot = make_float4(
            dho.x + r * (gv.x - ov.x * coeff),
            dho.y + r * (gv.y - ov.y * coeff),
            dho.z + r * (gv.z - ov.z * coeff),
            dho.w + r * (gv.w - ov.w * coeff));
        reinterpret_cast<float4*>(dh + static_cast<int64_t>(row) * 512)[tid] = tot;
        reinterpret_cast<float4*>(d_delta + static_cast<int64_t>(row) * 512)[tid] = make_float4(
            tot.x * ir, tot.y * ir, tot.z * ir, tot.w * ir);
        dw_acc.x = fmaf(dzv.x * ov.x, r_io, dw_acc.x);
        dw_acc.y = fmaf(dzv.y * ov.y, r_io, dw_acc.y);
        dw_acc.z = fmaf(dzv.z * ov.z, r_io, dw_acc.z);
        dw_acc.w = fmaf(dzv.w * ov.w, r_io, dw_acc.w);
    }
    reinterpret_cast<float4*>(part_dw + static_cast<int64_t>(bid) * 512)[tid] = dw_acc;
}

template <typename T, typename W_T>
__global__ void critic_res_rms_scale_fwd_kernel(
    const T* __restrict__ h,
    const T* __restrict__ delta,
    const float* __restrict__ inv_res_ptr,
    const W_T* __restrict__ norm_w,
    const float* __restrict__ inv_out_ptr,
    T* __restrict__ h_out,
    T* __restrict__ z,
    int N, int D, float eps
) {
    int row = blockIdx.x;
    if (row >= N) return;
    int tid = threadIdx.x;
    __shared__ float red[8];
    float ir = inv_res_ptr[0];
    float io = inv_out_ptr[0];
    const T* hr = h + static_cast<int64_t>(row) * D;
    const T* dr = delta + static_cast<int64_t>(row) * D;
    T* orow = h_out + static_cast<int64_t>(row) * D;
    T* zrow = z + static_cast<int64_t>(row) * D;

    float ss = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float ov = to_float(hr[d]) + to_float(dr[d]) * ir;
        orow[d] = from_float<T>(ov);
        ss = fmaf(ov, ov, ss);
    }
    float s = rsqrtf(block_sum_256(ss, red) / static_cast<float>(D) + eps) * io;
    for (int d = tid; d < D; d += 256) {
        float ov = to_float(hr[d]) + to_float(dr[d]) * ir;
        zrow[d] = from_float<T>(ov * s * to_float(norm_w[d]));
    }
}

template <typename T, typename W_T>
__global__ void critic_res_rms_scale_bwd_kernel(
    const T* __restrict__ dh_out,
    const T* __restrict__ dz,
    const T* __restrict__ h_out,
    const float* __restrict__ inv_res_ptr,
    const W_T* __restrict__ norm_w,
    const float* __restrict__ inv_out_ptr,
    T* __restrict__ dh,
    T* __restrict__ d_delta,
    float* __restrict__ part_dw,
    int N, int D, float eps
) {
    int bid = blockIdx.x;
    int grid = gridDim.x;
    int tid = threadIdx.x;
    __shared__ float red[8];
    float ir = inv_res_ptr[0];
    float io = inv_out_ptr[0];
    float* dw_blk = part_dw + static_cast<int64_t>(bid) * D;
    for (int d = tid; d < D; d += 256) dw_blk[d] = 0.0f;

    for (int row = bid; row < N; row += grid) {
        const T* dhor = dh_out + static_cast<int64_t>(row) * D;
        const T* dzr  = dz + static_cast<int64_t>(row) * D;
        const T* orow = h_out + static_cast<int64_t>(row) * D;
        T* dhr = dh + static_cast<int64_t>(row) * D;
        T* ddr = d_delta + static_cast<int64_t>(row) * D;

        float ss = 0.0f, dot = 0.0f;
        for (int d = tid; d < D; d += 256) {
            float ov = to_float(orow[d]);
            float gv = to_float(dzr[d]) * to_float(norm_w[d]) * io;
            ss = fmaf(ov, ov, ss);
            dot = fmaf(gv, ov, dot);
        }
        float r = rsqrtf(block_sum_256(ss, red) / static_cast<float>(D) + eps);
        float coeff = r * r * (block_sum_256(dot, red) / static_cast<float>(D));
        float r_io = r * io;
        for (int d = tid; d < D; d += 256) {
            float ov = to_float(orow[d]);
            float dzv = to_float(dzr[d]);
            float gv = dzv * to_float(norm_w[d]) * io;
            float tot = to_float(dhor[d]) + r * (gv - ov * coeff);
            dhr[d] = from_float<T>(tot);
            ddr[d] = from_float<T>(tot * ir);
            dw_blk[d] += dzv * ov * r_io;
        }
    }
}

std::vector<torch::Tensor> critic_res_rms_scale_fwd_cuda(
    torch::Tensor h, torch::Tensor delta, torch::Tensor inv_res,
    torch::Tensor norm_w, torch::Tensor inv_out, double eps
) {
    c10::cuda::CUDAGuard guard(h.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto h_c = ensure_contig(h);
    auto d_c = ensure_dtype_contig(delta, h_c.scalar_type());
    auto ir_c = ensure_f32_contig(inv_res);
    auto w_c = ensure_contig(norm_w);
    auto io_c = ensure_f32_contig(inv_out);
    auto h_out = torch::empty_like(h_c);
    auto z = torch::empty_like(h_c);

    int D = static_cast<int>(h_c.size(-1));
    int N = static_cast<int>(h_c.numel() / D);
    if (N == 0) return {h_out, z};

    if (h_c.scalar_type() == at::kFloat) {
        if (w_c.scalar_type() == at::kFloat) {
            if (D == 512) {
                critic_res_rms_scale_fwd_f4_512_kernel<<<N, 128, 0, stream>>>(
                    h_c.data_ptr<float>(), d_c.data_ptr<float>(), ir_c.data_ptr<float>(),
                    w_c.data_ptr<float>(), io_c.data_ptr<float>(),
                    h_out.data_ptr<float>(), z.data_ptr<float>(), N, static_cast<float>(eps));
            } else {
                critic_res_rms_scale_fwd_kernel<float, float><<<N, 256, 0, stream>>>(
                    h_c.data_ptr<float>(), d_c.data_ptr<float>(), ir_c.data_ptr<float>(),
                    w_c.data_ptr<float>(), io_c.data_ptr<float>(),
                    h_out.data_ptr<float>(), z.data_ptr<float>(), N, D, static_cast<float>(eps));
            }
        } else {
            critic_res_rms_scale_fwd_kernel<float, at::BFloat16><<<N, 256, 0, stream>>>(
                h_c.data_ptr<float>(), d_c.data_ptr<float>(), ir_c.data_ptr<float>(),
                w_c.data_ptr<at::BFloat16>(), io_c.data_ptr<float>(),
                h_out.data_ptr<float>(), z.data_ptr<float>(), N, D, static_cast<float>(eps));
        }
    } else {
        if (w_c.scalar_type() == at::kFloat) {
            critic_res_rms_scale_fwd_kernel<at::BFloat16, float><<<N, 256, 0, stream>>>(
                h_c.data_ptr<at::BFloat16>(), d_c.data_ptr<at::BFloat16>(), ir_c.data_ptr<float>(),
                w_c.data_ptr<float>(), io_c.data_ptr<float>(),
                h_out.data_ptr<at::BFloat16>(), z.data_ptr<at::BFloat16>(), N, D, static_cast<float>(eps));
        } else {
            critic_res_rms_scale_fwd_kernel<at::BFloat16, at::BFloat16><<<N, 256, 0, stream>>>(
                h_c.data_ptr<at::BFloat16>(), d_c.data_ptr<at::BFloat16>(), ir_c.data_ptr<float>(),
                w_c.data_ptr<at::BFloat16>(), io_c.data_ptr<float>(),
                h_out.data_ptr<at::BFloat16>(), z.data_ptr<at::BFloat16>(), N, D, static_cast<float>(eps));
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {h_out, z};
}

std::vector<torch::Tensor> critic_res_rms_scale_bwd_cuda(
    torch::Tensor dh_out, torch::Tensor dz, torch::Tensor h_out,
    torch::Tensor inv_res, torch::Tensor norm_w, torch::Tensor inv_out, double eps
) {
    c10::cuda::CUDAGuard guard(h_out.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto dho_c = ensure_dtype_contig(dh_out, h_out.scalar_type());
    auto dz_c = ensure_dtype_contig(dz, h_out.scalar_type());
    auto ho_c = ensure_contig(h_out);
    auto ir_c = ensure_f32_contig(inv_res);
    auto w_c = ensure_contig(norm_w);
    auto io_c = ensure_f32_contig(inv_out);

    auto dh = torch::empty_like(ho_c);
    auto dd = torch::empty_like(ho_c);
    auto dw = torch::empty_like(w_c);
    int D = static_cast<int>(ho_c.size(-1));
    int N = static_cast<int>(ho_c.numel() / D);
    if (N == 0) {
        dw.zero_();
        return {dh, dd, dw};
    }

    int G = std::min(N, (D == 512 && ho_c.scalar_type() == at::kFloat) ? 64 : 128);
    auto part_dw = torch::empty({G, D}, torch::TensorOptions().dtype(at::kFloat).device(h_out.device()));

    if (ho_c.scalar_type() == at::kFloat) {
        if (w_c.scalar_type() == at::kFloat) {
            if (D == 512) {
                critic_res_rms_scale_bwd_f4_512_kernel<<<G, 128, 0, stream>>>(
                    dho_c.data_ptr<float>(), dz_c.data_ptr<float>(), ho_c.data_ptr<float>(),
                    ir_c.data_ptr<float>(), w_c.data_ptr<float>(), io_c.data_ptr<float>(),
                    dh.data_ptr<float>(), dd.data_ptr<float>(), part_dw.data_ptr<float>(),
                    N, static_cast<float>(eps));
            } else {
                critic_res_rms_scale_bwd_kernel<float, float><<<G, 256, 0, stream>>>(
                    dho_c.data_ptr<float>(), dz_c.data_ptr<float>(), ho_c.data_ptr<float>(),
                    ir_c.data_ptr<float>(), w_c.data_ptr<float>(), io_c.data_ptr<float>(),
                    dh.data_ptr<float>(), dd.data_ptr<float>(), part_dw.data_ptr<float>(),
                    N, D, static_cast<float>(eps));
            }
        } else {
            critic_res_rms_scale_bwd_kernel<float, at::BFloat16><<<G, 256, 0, stream>>>(
                dho_c.data_ptr<float>(), dz_c.data_ptr<float>(), ho_c.data_ptr<float>(),
                ir_c.data_ptr<float>(), w_c.data_ptr<at::BFloat16>(), io_c.data_ptr<float>(),
                dh.data_ptr<float>(), dd.data_ptr<float>(), part_dw.data_ptr<float>(),
                N, D, static_cast<float>(eps));
        }
    } else {
        if (w_c.scalar_type() == at::kFloat) {
            critic_res_rms_scale_bwd_kernel<at::BFloat16, float><<<G, 256, 0, stream>>>(
                dho_c.data_ptr<at::BFloat16>(), dz_c.data_ptr<at::BFloat16>(), ho_c.data_ptr<at::BFloat16>(),
                ir_c.data_ptr<float>(), w_c.data_ptr<float>(), io_c.data_ptr<float>(),
                dh.data_ptr<at::BFloat16>(), dd.data_ptr<at::BFloat16>(), part_dw.data_ptr<float>(),
                N, D, static_cast<float>(eps));
        } else {
            critic_res_rms_scale_bwd_kernel<at::BFloat16, at::BFloat16><<<G, 256, 0, stream>>>(
                dho_c.data_ptr<at::BFloat16>(), dz_c.data_ptr<at::BFloat16>(), ho_c.data_ptr<at::BFloat16>(),
                ir_c.data_ptr<float>(), w_c.data_ptr<at::BFloat16>(), io_c.data_ptr<float>(),
                dh.data_ptr<at::BFloat16>(), dd.data_ptr<at::BFloat16>(), part_dw.data_ptr<float>(),
                N, D, static_cast<float>(eps));
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    launch_reduce_2d(part_dw, dw, stream);
    return {dh, dd, dw};
}

// ============================================================================
// 3. Critic Q-Norm + Partial RoPE + Transpose ([B, N_q, H, D_h] -> [B, H, N_q, D_h])
// ============================================================================

template <typename T, typename W_T>
__global__ void critic_q_norm_rope_fwd_kernel(
    const T* __restrict__ q_proj,
    const W_T* __restrict__ q_norm_w,
    const float* __restrict__ q_cos,
    const float* __restrict__ q_sin,
    T* __restrict__ q_rot,
    int B, int N_q, int H, int D_h, int B_cos, int cos_half, int rotary_dim, float eps
) {
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int total = B * N_q * H;
    if (warp_global >= total) return;

    int h = warp_global % H;
    int tmp = warp_global / H;
    int t = tmp % N_q;
    int b = tmp / N_q;

    int b_c = (B_cos == 1) ? 0 : (b % B_cos);
    const T* in_ptr = q_proj + ((static_cast<int64_t>(b) * N_q + t) * H + h) * D_h;
    T* out_ptr = q_rot + ((static_cast<int64_t>(b) * H + h) * N_q + t) * D_h;
    const float* cos_ptr = q_cos + (static_cast<int64_t>(b_c) * N_q + t) * cos_half;
    const float* sin_ptr = q_sin + (static_cast<int64_t>(b_c) * N_q + t) * cos_half;

    int half_d = D_h >> 1;
    int half_rot = rotary_dim >> 1;

    float ss = 0.0f;
    for (int p = lane; p < half_d; p += 32) {
        float x0 = to_float(in_ptr[2 * p]);
        float x1 = to_float(in_ptr[2 * p + 1]);
        ss = fmaf(x0, x0, fmaf(x1, x1, ss));
    }
    float inv_r = rsqrtf(warp_sum(ss) / static_cast<float>(D_h) + eps);

    for (int p = lane; p < half_d; p += 32) {
        float n0 = to_float(in_ptr[2 * p]) * inv_r * to_float(q_norm_w[2 * p]);
        float n1 = to_float(in_ptr[2 * p + 1]) * inv_r * to_float(q_norm_w[2 * p + 1]);
        if (p < half_rot) {
            float c = cos_ptr[p];
            float s = sin_ptr[p];
            out_ptr[2 * p]     = from_float<T>(n0 * c - n1 * s);
            out_ptr[2 * p + 1] = from_float<T>(n0 * s + n1 * c);
        } else {
            out_ptr[2 * p]     = from_float<T>(n0);
            out_ptr[2 * p + 1] = from_float<T>(n1);
        }
    }
}

template <typename T, typename W_T>
__global__ void critic_q_norm_rope_bwd_kernel(
    const T* __restrict__ dq_rot,
    const T* __restrict__ q_proj,
    const W_T* __restrict__ q_norm_w,
    const float* __restrict__ q_cos,
    const float* __restrict__ q_sin,
    T* __restrict__ dq_proj,
    float* __restrict__ part_dw,
    int B, int N_q, int H, int D_h, int B_cos, int cos_half, int rotary_dim, float eps
) {
    // 4 warps per CTA; grid-stride over total = B * N_q * H
    int bid = blockIdx.x;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int total = B * N_q * H;
    int half_d = D_h >> 1;
    int half_rot = rotary_dim >> 1;

    extern __shared__ float smem[];  // 4 * D_h floats
    float* w_dw = smem + warp * D_h;
    for (int d = lane; d < D_h; d += 32) {
        w_dw[d] = 0.0f;
    }

    int stride = gridDim.x * 4;
    for (int idx = bid * 4 + warp; idx < total; idx += stride) {
        int h = idx % H;
        int tmp = idx / H;
        int t = tmp % N_q;
        int b = tmp / N_q;
        int b_c = (B_cos == 1) ? 0 : (b % B_cos);

        const T* in_ptr = q_proj + ((static_cast<int64_t>(b) * N_q + t) * H + h) * D_h;
        const T* dy_ptr = dq_rot + ((static_cast<int64_t>(b) * H + h) * N_q + t) * D_h;
        T* dx_ptr = dq_proj + ((static_cast<int64_t>(b) * N_q + t) * H + h) * D_h;
        const float* cos_ptr = q_cos + (static_cast<int64_t>(b_c) * N_q + t) * cos_half;
        const float* sin_ptr = q_sin + (static_cast<int64_t>(b_c) * N_q + t) * cos_half;

        float ss = 0.0f;
        float dot_gx = 0.0f;
        for (int p = lane; p < half_d; p += 32) {
            float x0 = to_float(in_ptr[2 * p]);
            float x1 = to_float(in_ptr[2 * p + 1]);
            float dy0 = to_float(dy_ptr[2 * p]);
            float dy1 = to_float(dy_ptr[2 * p + 1]);
            float dn0 = dy0, dn1 = dy1;
            if (p < half_rot) {
                float c = cos_ptr[p];
                float s = sin_ptr[p];
                dn0 = dy0 * c + dy1 * s;
                dn1 = -dy0 * s + dy1 * c;
            }
            float g0 = dn0 * to_float(q_norm_w[2 * p]);
            float g1 = dn1 * to_float(q_norm_w[2 * p + 1]);
            ss = fmaf(x0, x0, fmaf(x1, x1, ss));
            dot_gx = fmaf(g0, x0, fmaf(g1, x1, dot_gx));
        }
        float r = rsqrtf(warp_sum(ss) / static_cast<float>(D_h) + eps);
        float m_gx = warp_sum(dot_gx) / static_cast<float>(D_h);
        float coeff = r * r * m_gx;

        for (int p = lane; p < half_d; p += 32) {
            float x0 = to_float(in_ptr[2 * p]);
            float x1 = to_float(in_ptr[2 * p + 1]);
            float dy0 = to_float(dy_ptr[2 * p]);
            float dy1 = to_float(dy_ptr[2 * p + 1]);
            float dn0 = dy0, dn1 = dy1;
            if (p < half_rot) {
                float c = cos_ptr[p];
                float s = sin_ptr[p];
                dn0 = dy0 * c + dy1 * s;
                dn1 = -dy0 * s + dy1 * c;
            }
            float g0 = dn0 * to_float(q_norm_w[2 * p]);
            float g1 = dn1 * to_float(q_norm_w[2 * p + 1]);
            dx_ptr[2 * p]     = from_float<T>(r * (g0 - x0 * coeff));
            dx_ptr[2 * p + 1] = from_float<T>(r * (g1 - x1 * coeff));
            w_dw[2 * p]     += dn0 * x0 * r;
            w_dw[2 * p + 1] += dn1 * x1 * r;
        }
    }
    __syncthreads();
    if (part_dw != nullptr) {
        float* out_dw = part_dw + static_cast<int64_t>(bid) * D_h;
        for (int d = tid; d < D_h; d += 128) {
            out_dw[d] = smem[0 * D_h + d] + smem[1 * D_h + d] + smem[2 * D_h + d] + smem[3 * D_h + d];
        }
    }
}

torch::Tensor critic_q_norm_rope_fwd_cuda(
    torch::Tensor q_proj, torch::Tensor q_norm_w,
    torch::Tensor q_cos, torch::Tensor q_sin,
    int64_t rotary_dim, double eps
) {
    c10::cuda::CUDAGuard guard(q_proj.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto q_c = q_proj.contiguous();
    auto w_c = q_norm_w.contiguous();
    auto cos_c = q_cos.to(at::kFloat).contiguous();
    auto sin_c = q_sin.to(at::kFloat).contiguous();

    int B = static_cast<int>(q_c.size(0));
    int N_q = static_cast<int>(q_c.size(1));
    int H = static_cast<int>(q_c.size(2));
    int D_h = static_cast<int>(q_c.size(3));
    int B_cos = static_cast<int>(cos_c.size(0));
    int cos_half = static_cast<int>(cos_c.size(-1));

    auto out = torch::empty({B, H, N_q, D_h}, q_c.options());
    int total = B * N_q * H;
    if (total == 0) return out;

    int warps_per_blk = 4;
    int blocks = (total + warps_per_blk - 1) / warps_per_blk;

    if (q_c.scalar_type() == at::kFloat) {
        if (w_c.scalar_type() == at::kFloat) {
            critic_q_norm_rope_fwd_kernel<float, float><<<blocks, 128, 0, stream>>>(
                q_c.data_ptr<float>(), w_c.data_ptr<float>(),
                cos_c.data_ptr<float>(), sin_c.data_ptr<float>(),
                out.data_ptr<float>(), B, N_q, H, D_h, B_cos, cos_half,
                static_cast<int>(rotary_dim), static_cast<float>(eps));
        } else {
            critic_q_norm_rope_fwd_kernel<float, at::BFloat16><<<blocks, 128, 0, stream>>>(
                q_c.data_ptr<float>(), w_c.data_ptr<at::BFloat16>(),
                cos_c.data_ptr<float>(), sin_c.data_ptr<float>(),
                out.data_ptr<float>(), B, N_q, H, D_h, B_cos, cos_half,
                static_cast<int>(rotary_dim), static_cast<float>(eps));
        }
    } else {
        if (w_c.scalar_type() == at::kFloat) {
            critic_q_norm_rope_fwd_kernel<at::BFloat16, float><<<blocks, 128, 0, stream>>>(
                q_c.data_ptr<at::BFloat16>(), w_c.data_ptr<float>(),
                cos_c.data_ptr<float>(), sin_c.data_ptr<float>(),
                out.data_ptr<at::BFloat16>(), B, N_q, H, D_h, B_cos, cos_half,
                static_cast<int>(rotary_dim), static_cast<float>(eps));
        } else {
            critic_q_norm_rope_fwd_kernel<at::BFloat16, at::BFloat16><<<blocks, 128, 0, stream>>>(
                q_c.data_ptr<at::BFloat16>(), w_c.data_ptr<at::BFloat16>(),
                cos_c.data_ptr<float>(), sin_c.data_ptr<float>(),
                out.data_ptr<at::BFloat16>(), B, N_q, H, D_h, B_cos, cos_half,
                static_cast<int>(rotary_dim), static_cast<float>(eps));
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::vector<torch::Tensor> critic_q_norm_rope_bwd_cuda(
    torch::Tensor dq_rot, torch::Tensor q_proj, torch::Tensor q_norm_w,
    torch::Tensor q_cos, torch::Tensor q_sin,
    int64_t rotary_dim, double eps
) {
    c10::cuda::CUDAGuard guard(q_proj.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto dy_c = dq_rot.contiguous();
    auto q_c = q_proj.contiguous();
    auto w_c = q_norm_w.contiguous();
    auto cos_c = q_cos.to(at::kFloat).contiguous();
    auto sin_c = q_sin.to(at::kFloat).contiguous();

    int B = static_cast<int>(q_c.size(0));
    int N_q = static_cast<int>(q_c.size(1));
    int H = static_cast<int>(q_c.size(2));
    int D_h = static_cast<int>(q_c.size(3));
    int B_cos = static_cast<int>(cos_c.size(0));
    int cos_half = static_cast<int>(cos_c.size(-1));

    auto dq = torch::empty_like(q_c);
    auto dw = torch::empty_like(w_c);
    int total = B * N_q * H;
    if (total == 0) {
        dw.zero_();
        return {dq, dw};
    }

    int G = std::min((total + 3) / 4, 128);
    auto part_dw = torch::empty({G, D_h}, torch::TensorOptions().dtype(at::kFloat).device(q_proj.device()));
    size_t smem_bytes = static_cast<size_t>(4 * D_h) * sizeof(float);

    if (q_c.scalar_type() == at::kFloat) {
        if (w_c.scalar_type() == at::kFloat) {
            critic_q_norm_rope_bwd_kernel<float, float><<<G, 128, smem_bytes, stream>>>(
                dy_c.data_ptr<float>(), q_c.data_ptr<float>(), w_c.data_ptr<float>(),
                cos_c.data_ptr<float>(), sin_c.data_ptr<float>(),
                dq.data_ptr<float>(), part_dw.data_ptr<float>(),
                B, N_q, H, D_h, B_cos, cos_half, static_cast<int>(rotary_dim), static_cast<float>(eps));
        } else {
            critic_q_norm_rope_bwd_kernel<float, at::BFloat16><<<G, 128, smem_bytes, stream>>>(
                dy_c.data_ptr<float>(), q_c.data_ptr<float>(), w_c.data_ptr<at::BFloat16>(),
                cos_c.data_ptr<float>(), sin_c.data_ptr<float>(),
                dq.data_ptr<float>(), part_dw.data_ptr<float>(),
                B, N_q, H, D_h, B_cos, cos_half, static_cast<int>(rotary_dim), static_cast<float>(eps));
        }
    } else {
        if (w_c.scalar_type() == at::kFloat) {
            critic_q_norm_rope_bwd_kernel<at::BFloat16, float><<<G, 128, smem_bytes, stream>>>(
                dy_c.data_ptr<at::BFloat16>(), q_c.data_ptr<at::BFloat16>(), w_c.data_ptr<float>(),
                cos_c.data_ptr<float>(), sin_c.data_ptr<float>(),
                dq.data_ptr<at::BFloat16>(), part_dw.data_ptr<float>(),
                B, N_q, H, D_h, B_cos, cos_half, static_cast<int>(rotary_dim), static_cast<float>(eps));
        } else {
            critic_q_norm_rope_bwd_kernel<at::BFloat16, at::BFloat16><<<G, 128, smem_bytes, stream>>>(
                dy_c.data_ptr<at::BFloat16>(), q_c.data_ptr<at::BFloat16>(), w_c.data_ptr<at::BFloat16>(),
                cos_c.data_ptr<float>(), sin_c.data_ptr<float>(),
                dq.data_ptr<at::BFloat16>(), part_dw.data_ptr<float>(),
                B, N_q, H, D_h, B_cos, cos_half, static_cast<int>(rotary_dim), static_cast<float>(eps));
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    launch_reduce_2d(part_dw, dw, stream);
    return {dq, dw};
}

// ============================================================================
// 4. Flash-Tiled & Split-KV FP32 GQA Cross-Attention ([k_start, k_end] skipping)
// ============================================================================

// ============================================================================
// 4a. Specialized D=64 Float4 Flash Cross-Attn Forward (BQ=16, BK=64, 4 keys/thr)
//     Supports native B_kv & B_bnd broadcast (b_kv = b % B_kv) + LDS.128 zero bank conflicts!
// ============================================================================

template <typename T>
__device__ __forceinline__ float4 load4_to_f4(const T* ptr);

template <>
__device__ __forceinline__ float4 load4_to_f4<float>(const float* ptr) {
    return *reinterpret_cast<const float4*>(ptr);
}

template <>
__device__ __forceinline__ float4 load4_to_f4<at::BFloat16>(const at::BFloat16* ptr) {
    const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(ptr);
    float2 a = __bfloat1622float2(p2[0]);
    float2 b = __bfloat1622float2(p2[1]);
    return make_float4(a.x, a.y, b.x, b.y);
}

template <typename T>
__device__ __forceinline__ void store_f4(T* ptr, float4 v);

template <>
__device__ __forceinline__ void store_f4<float>(float* ptr, float4 v) {
    *reinterpret_cast<float4*>(ptr) = v;
}

template <>
__device__ __forceinline__ void store_f4<at::BFloat16>(at::BFloat16* ptr, float4 v) {
    __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(ptr);
    p2[0] = __floats2bfloat162_rn(v.x, v.y);
    p2[1] = __floats2bfloat162_rn(v.z, v.w);
}

template <typename Q_T, typename KV_T>
__global__ void critic_cross_attn_flash_fwd_d64_kernel(
    const Q_T* __restrict__ Q,
    const KV_T* __restrict__ K,
    const KV_T* __restrict__ V,
    const int32_t* __restrict__ k_start,
    const int32_t* __restrict__ k_end,
    Q_T* __restrict__ O,
    float* __restrict__ lse,
    int B, int B_kv, int B_bnd, int H_q, int H_kv, int N_q, int K_len, float scale
) {
    constexpr int BQ = 16;
    constexpr int BK = 64;
    constexpr int D = 64;
    constexpr int Dp4 = 17;  // 68 floats = 17 float4s -> zero bank conflicts!
    int q_base = blockIdx.x * BQ;
    int bh = blockIdx.y;
    int b = bh / H_q;
    int b_kv = b % B_kv;
    int b_bnd = b % B_bnd;
    int hq = bh % H_q;
    int hkv = hq / (H_q / H_kv);

    int tid = threadIdx.x;
    int qy = tid >> 4;  // 0..15
    int lx = tid & 15;  // 0..15
    unsigned half_mask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;

    extern __shared__ float smem[];
    float4* Q_s4 = reinterpret_cast<float4*>(smem);                    // [16 * 17]
    float4* K_s4 = Q_s4 + BQ * Dp4;                                    // [64 * 17]
    float4* V_s4 = K_s4 + BK * Dp4;                                    // [64 * 17]
    float*  P_s  = reinterpret_cast<float*>(V_s4 + BK * Dp4);          // [16 * 68]
    int* ks_s = reinterpret_cast<int*>(P_s + BQ * 68);
    int* ke_s = ks_s + BQ;

    const Q_T* Q_bh = Q + static_cast<int64_t>(bh) * N_q * D;
    const KV_T* K_bh = K + (static_cast<int64_t>(b_kv) * H_kv + hkv) * K_len * D;
    const KV_T* V_bh = V + (static_cast<int64_t>(b_kv) * H_kv + hkv) * K_len * D;
    Q_T* O_bh = O + static_cast<int64_t>(bh) * N_q * D;
    float* lse_bh = lse + static_cast<int64_t>(bh) * N_q;

    if (tid < BQ) {
        int qi = q_base + tid;
        if (qi < N_q) {
            int ks = k_start[static_cast<int64_t>(b_bnd) * N_q + qi];
            int ke = k_end[static_cast<int64_t>(b_bnd) * N_q + qi];
            ks_s[tid] = max(0, ks);
            ke_s[tid] = min(K_len - 1, ke);
        } else {
            ks_s[tid] = K_len;
            ke_s[tid] = -1;
        }
    }
    int q_abs = q_base + qy;
    Q_s4[qy * Dp4 + lx] = (q_abs < N_q) ? load4_to_f4<Q_T>(Q_bh + static_cast<int64_t>(q_abs) * D + lx * 4)
                                        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    __syncthreads();

    int tile_k_min = K_len, tile_k_max = -1;
    #pragma unroll
    for (int i = 0; i < BQ; ++i) {
        if (ks_s[i] <= ke_s[i]) {
            tile_k_min = min(tile_k_min, ks_s[i]);
            tile_k_max = max(tile_k_max, ke_s[i]);
        }
    }

    int my_ks = ks_s[qy];
    int my_ke = ke_s[qy];
    float m_cur = -INFINITY;
    float l_cur = 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    if (tile_k_min <= tile_k_max) {
        for (int k0 = tile_k_min; k0 <= tile_k_max; k0 += BK) {
            #pragma unroll
            for (int iter = 0; iter < 4; ++iter) {
                int idx4 = tid + iter * 256;
                int tk = idx4 >> 4;   // 0..63
                int c4 = idx4 & 15;   // 0..15
                int k_abs = k0 + tk;
                if (k_abs < K_len) {
                    K_s4[tk * Dp4 + c4] = load4_to_f4<KV_T>(K_bh + static_cast<int64_t>(k_abs) * D + c4 * 4);
                    V_s4[tk * Dp4 + c4] = load4_to_f4<KV_T>(V_bh + static_cast<int64_t>(k_abs) * D + c4 * 4);
                } else {
                    K_s4[tk * Dp4 + c4] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    V_s4[tk * Dp4 + c4] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
            __syncthreads();

            int tk0 = lx, tk1 = lx + 16, tk2 = lx + 32, tk3 = lx + 48;
            bool v0 = (q_abs < N_q) && (k0 + tk0 >= my_ks) && (k0 + tk0 <= my_ke);
            bool v1 = (q_abs < N_q) && (k0 + tk1 >= my_ks) && (k0 + tk1 <= my_ke);
            bool v2 = (q_abs < N_q) && (k0 + tk2 >= my_ks) && (k0 + tk2 <= my_ke);
            bool v3 = (q_abs < N_q) && (k0 + tk3 >= my_ks) && (k0 + tk3 <= my_ke);

            float s0 = -INFINITY, s1 = -INFINITY, s2 = -INFINITY, s3 = -INFINITY;
            if (v0 || v1 || v2 || v3) {
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                const float4* qr = Q_s4 + qy * Dp4;
                const float4* kr0 = K_s4 + tk0 * Dp4;
                const float4* kr1 = K_s4 + tk1 * Dp4;
                const float4* kr2 = K_s4 + tk2 * Dp4;
                const float4* kr3 = K_s4 + tk3 * Dp4;
                #pragma unroll
                for (int c4 = 0; c4 < 16; ++c4) {
                    float4 qv = qr[c4];
                    float4 a0 = kr0[c4], a1 = kr1[c4], a2 = kr2[c4], a3 = kr3[c4];
                    d0 = fmaf(qv.x, a0.x, fmaf(qv.y, a0.y, fmaf(qv.z, a0.z, fmaf(qv.w, a0.w, d0))));
                    d1 = fmaf(qv.x, a1.x, fmaf(qv.y, a1.y, fmaf(qv.z, a1.z, fmaf(qv.w, a1.w, d1))));
                    d2 = fmaf(qv.x, a2.x, fmaf(qv.y, a2.y, fmaf(qv.z, a2.z, fmaf(qv.w, a2.w, d2))));
                    d3 = fmaf(qv.x, a3.x, fmaf(qv.y, a3.y, fmaf(qv.z, a3.z, fmaf(qv.w, a3.w, d3))));
                }
                if (v0) s0 = d0 * scale;
                if (v1) s1 = d1 * scale;
                if (v2) s2 = d2 * scale;
                if (v3) s3 = d3 * scale;
            }

            float m_tile = half_warp_max(fmaxf(fmaxf(s0, s1), fmaxf(s2, s3)), half_mask);
            float m_new = fmaxf(m_cur, m_tile);
            float alpha = (m_new == -INFINITY || m_cur == -INFINITY) ? 0.0f : expf(m_cur - m_new);
            float p0 = (s0 == -INFINITY) ? 0.0f : expf(s0 - m_new);
            float p1 = (s1 == -INFINITY) ? 0.0f : expf(s1 - m_new);
            float p2 = (s2 == -INFINITY) ? 0.0f : expf(s2 - m_new);
            float p3 = (s3 == -INFINITY) ? 0.0f : expf(s3 - m_new);

            P_s[qy * 68 + tk0] = p0;
            P_s[qy * 68 + tk1] = p1;
            P_s[qy * 68 + tk2] = p2;
            P_s[qy * 68 + tk3] = p3;

            float l_tile = half_warp_sum((p0 + p1) + (p2 + p3), half_mask);
            l_cur = l_cur * alpha + l_tile;
            m_cur = m_new;
            __syncthreads();

            acc.x *= alpha; acc.y *= alpha; acc.z *= alpha; acc.w *= alpha;
            const float* pr = P_s + qy * 68;
            #pragma unroll 8
            for (int tk = 0; tk < BK; ++tk) {
                float pv = pr[tk];
                float4 vv = V_s4[tk * Dp4 + lx];
                acc.x = fmaf(pv, vv.x, acc.x);
                acc.y = fmaf(pv, vv.y, acc.y);
                acc.z = fmaf(pv, vv.z, acc.z);
                acc.w = fmaf(pv, vv.w, acc.w);
            }
            __syncthreads();
        }
    }

    if (q_abs < N_q) {
        float inv_l = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
        store_f4<Q_T>(
            O_bh + static_cast<int64_t>(q_abs) * D + lx * 4,
            make_float4(acc.x * inv_l, acc.y * inv_l, acc.z * inv_l, acc.w * inv_l));
        if (lx == 0) {
            lse_bh[q_abs] = (l_cur > 0.0f) ? (m_cur + logf(l_cur)) : -INFINITY;
        }
    }
}

// Specialized D=64 Float4 Flash Cross-Attn Backward dQ (BQ=16, BK=32, zero bank conflicts!)
template <typename Q_T, typename KV_T>
__global__ void critic_cross_attn_flash_bwd_dq_d64_kernel(
    const Q_T* __restrict__ Q,
    const KV_T* __restrict__ K,
    const KV_T* __restrict__ V,
    const Q_T* __restrict__ O,
    const float* __restrict__ lse,
    const Q_T* __restrict__ dO,
    const int32_t* __restrict__ k_start,
    const int32_t* __restrict__ k_end,
    Q_T* __restrict__ dQ,
    int B, int B_kv, int B_bnd, int H_q, int H_kv, int N_q, int K_len, float scale
) {
    constexpr int BQ = 16;
    constexpr int BK = 32;
    constexpr int D = 64;
    constexpr int Dp4 = 17;
    int q_base = blockIdx.x * BQ;
    int bh = blockIdx.y;
    int b = bh / H_q;
    int b_kv = b % B_kv;
    int b_bnd = b % B_bnd;
    int hq = bh % H_q;
    int hkv = hq / (H_q / H_kv);

    int tid = threadIdx.x;
    int qy = tid >> 4;
    int lx = tid & 15;
    unsigned half_mask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;

    extern __shared__ float smem[];
    float4* Q_s4  = reinterpret_cast<float4*>(smem);               // [16 * 17]
    float4* dO_s4 = Q_s4 + BQ * Dp4;                               // [16 * 17]
    float4* K_s4  = dO_s4 + BQ * Dp4;                              // [32 * 17]
    float4* V_s4  = K_s4 + BK * Dp4;                               // [32 * 17]
    float*  dS_s  = reinterpret_cast<float*>(V_s4 + BK * Dp4);     // [16 * 36]
    float*  lse_s = dS_s + BQ * 36;                                // [16]
    float*  Di_s  = lse_s + BQ;                                    // [16]
    int* ks_s = reinterpret_cast<int*>(Di_s + BQ);
    int* ke_s = ks_s + BQ;

    const Q_T* Q_bh  = Q  + static_cast<int64_t>(bh) * N_q * D;
    const Q_T* O_bh  = O  + static_cast<int64_t>(bh) * N_q * D;
    const Q_T* dO_bh = dO + static_cast<int64_t>(bh) * N_q * D;
    const float* lse_bh = lse + static_cast<int64_t>(bh) * N_q;
    const KV_T* K_bh = K + (static_cast<int64_t>(b_kv) * H_kv + hkv) * K_len * D;
    const KV_T* V_bh = V + (static_cast<int64_t>(b_kv) * H_kv + hkv) * K_len * D;
    Q_T* dQ_bh = dQ + static_cast<int64_t>(bh) * N_q * D;

    if (tid < BQ) {
        int qi = q_base + tid;
        if (qi < N_q) {
            int ks = k_start[static_cast<int64_t>(b_bnd) * N_q + qi];
            int ke = k_end[static_cast<int64_t>(b_bnd) * N_q + qi];
            ks_s[tid] = max(0, ks);
            ke_s[tid] = min(K_len - 1, ke);
            lse_s[tid] = lse_bh[qi];
        } else {
            ks_s[tid] = K_len;
            ke_s[tid] = -1;
            lse_s[tid] = -INFINITY;
        }
    }

    int q_abs = q_base + qy;
    float4 qv = (q_abs < N_q) ? load4_to_f4<Q_T>(Q_bh + static_cast<int64_t>(q_abs) * D + lx * 4)
                              : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 dov = (q_abs < N_q) ? load4_to_f4<Q_T>(dO_bh + static_cast<int64_t>(q_abs) * D + lx * 4)
                               : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 ov = (q_abs < N_q) ? load4_to_f4<Q_T>(O_bh + static_cast<int64_t>(q_abs) * D + lx * 4)
                              : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    Q_s4[qy * Dp4 + lx] = qv;
    dO_s4[qy * Dp4 + lx] = dov;
    float my_Di = half_warp_sum(dov.x * ov.x + dov.y * ov.y + dov.z * ov.z + dov.w * ov.w, half_mask);
    if (lx == 0) Di_s[qy] = my_Di;
    __syncthreads();

    int tile_k_min = K_len, tile_k_max = -1;
    #pragma unroll
    for (int i = 0; i < BQ; ++i) {
        if (ks_s[i] <= ke_s[i] && lse_s[i] != -INFINITY) {
            tile_k_min = min(tile_k_min, ks_s[i]);
            tile_k_max = max(tile_k_max, ke_s[i]);
        }
    }

    int my_ks = ks_s[qy];
    int my_ke = ke_s[qy];
    float my_lse = lse_s[qy];
    float4 dq_acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    if (tile_k_min <= tile_k_max) {
        for (int k0 = tile_k_min; k0 <= tile_k_max; k0 += BK) {
            #pragma unroll
            for (int iter = 0; iter < 2; ++iter) {
                int idx4 = tid + iter * 256;
                int tk = idx4 >> 4;  // 0..31
                int c4 = idx4 & 15;  // 0..15
                int k_abs = k0 + tk;
                if (k_abs < K_len) {
                    K_s4[tk * Dp4 + c4] = load4_to_f4<KV_T>(K_bh + static_cast<int64_t>(k_abs) * D + c4 * 4);
                    V_s4[tk * Dp4 + c4] = load4_to_f4<KV_T>(V_bh + static_cast<int64_t>(k_abs) * D + c4 * 4);
                } else {
                    K_s4[tk * Dp4 + c4] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    V_s4[tk * Dp4 + c4] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
            __syncthreads();

            int tk0 = lx, tk1 = lx + 16;
            bool v0 = (q_abs < N_q) && (my_lse != -INFINITY) && (k0 + tk0 >= my_ks) && (k0 + tk0 <= my_ke);
            bool v1 = (q_abs < N_q) && (my_lse != -INFINITY) && (k0 + tk1 >= my_ks) && (k0 + tk1 <= my_ke);

            float ds0 = 0.0f, ds1 = 0.0f;
            if (v0 || v1) {
                float qk0 = 0.0f, qk1 = 0.0f, dp0 = 0.0f, dp1 = 0.0f;
                const float4* qr = Q_s4 + qy * Dp4;
                const float4* dor = dO_s4 + qy * Dp4;
                const float4* kr0 = K_s4 + tk0 * Dp4;
                const float4* kr1 = K_s4 + tk1 * Dp4;
                const float4* vr0 = V_s4 + tk0 * Dp4;
                const float4* vr1 = V_s4 + tk1 * Dp4;
                #pragma unroll
                for (int c4 = 0; c4 < 16; ++c4) {
                    float4 q4 = qr[c4], do4 = dor[c4];
                    float4 k40 = kr0[c4], k41 = kr1[c4];
                    float4 v40 = vr0[c4], v41 = vr1[c4];
                    qk0 = fmaf(q4.x, k40.x, fmaf(q4.y, k40.y, fmaf(q4.z, k40.z, fmaf(q4.w, k40.w, qk0))));
                    qk1 = fmaf(q4.x, k41.x, fmaf(q4.y, k41.y, fmaf(q4.z, k41.z, fmaf(q4.w, k41.w, qk1))));
                    dp0 = fmaf(do4.x, v40.x, fmaf(do4.y, v40.y, fmaf(do4.z, v40.z, fmaf(do4.w, v40.w, dp0))));
                    dp1 = fmaf(do4.x, v41.x, fmaf(do4.y, v41.y, fmaf(do4.z, v41.z, fmaf(do4.w, v41.w, dp1))));
                }
                if (v0) ds0 = expf(qk0 * scale - my_lse) * (dp0 - my_Di) * scale;
                if (v1) ds1 = expf(qk1 * scale - my_lse) * (dp1 - my_Di) * scale;
            }
            dS_s[qy * 36 + tk0] = ds0;
            dS_s[qy * 36 + tk1] = ds1;
            __syncthreads();

            const float* dsr = dS_s + qy * 36;
            #pragma unroll 8
            for (int tk = 0; tk < BK; ++tk) {
                float dsv = dsr[tk];
                float4 kv = K_s4[tk * Dp4 + lx];
                dq_acc.x = fmaf(dsv, kv.x, dq_acc.x);
                dq_acc.y = fmaf(dsv, kv.y, dq_acc.y);
                dq_acc.z = fmaf(dsv, kv.z, dq_acc.z);
                dq_acc.w = fmaf(dsv, kv.w, dq_acc.w);
            }
            __syncthreads();
        }
    }

    if (q_abs < N_q) {
        store_f4<Q_T>(dQ_bh + static_cast<int64_t>(q_abs) * D + lx * 4, dq_acc);
    }
}

// Path A: Flash-tiled forward (BQ=16, BK=32, blockDim=256 = 16 queries x 16 lanes)
template <typename Q_T, typename KV_T, int D_CHUNKS>
__global__ void critic_cross_attn_flash_fwd_kernel(
    const Q_T* __restrict__ Q,
    const KV_T* __restrict__ K,
    const KV_T* __restrict__ V,
    const int32_t* __restrict__ k_start,
    const int32_t* __restrict__ k_end,
    Q_T* __restrict__ O,
    float* __restrict__ lse,
    int B, int B_kv, int B_bnd, int H_q, int H_kv, int N_q, int K_len, int D, float scale
) {
    constexpr int BQ = 16;
    constexpr int BK = 32;
    int q_base = blockIdx.x * BQ;
    int bh = blockIdx.y;
    int b = bh / H_q;
    int b_kv = b % B_kv;
    int b_bnd = b % B_bnd;
    int hq = bh % H_q;
    int n_rep = H_q / H_kv;
    int hkv = hq / n_rep;

    int tid = threadIdx.x;
    int qy = tid >> 4;  // 0..15
    int lx = tid & 15;  // 0..15
    unsigned half_mask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;

    int Dp = ((D + 3) & ~3) + 4;
    extern __shared__ float smem[];
    float* Q_s = smem;                      // [16 * Dp]
    float* K_s = Q_s + BQ * Dp;             // [32 * Dp]
    float* V_s = K_s + BK * Dp;             // [32 * Dp]
    float* P_s = V_s + BK * Dp;             // [16 * 36]
    int* ks_s = reinterpret_cast<int*>(P_s + BQ * 36);
    int* ke_s = ks_s + BQ;

    const Q_T* Q_bh = Q + static_cast<int64_t>(bh) * N_q * D;
    const KV_T* K_bh = K + (static_cast<int64_t>(b_kv) * H_kv + hkv) * K_len * D;
    const KV_T* V_bh = V + (static_cast<int64_t>(b_kv) * H_kv + hkv) * K_len * D;
    Q_T* O_bh = O + static_cast<int64_t>(bh) * N_q * D;
    float* lse_bh = lse + static_cast<int64_t>(bh) * N_q;

    // Load bounds
    if (tid < BQ) {
        int qi = q_base + tid;
        if (qi < N_q) {
            int ks = k_start[static_cast<int64_t>(b_bnd) * N_q + qi];
            int ke = k_end[static_cast<int64_t>(b_bnd) * N_q + qi];
            if (ks < 0) ks = 0;
            if (ke >= K_len) ke = K_len - 1;
            ks_s[tid] = ks;
            ke_s[tid] = ke;
        } else {
            ks_s[tid] = K_len;
            ke_s[tid] = -1;
        }
    }
    // Load Q tile
    int q_abs = q_base + qy;
    for (int d = lx; d < D; d += 16) {
        Q_s[qy * Dp + d] = (q_abs < N_q) ? to_float(Q_bh[static_cast<int64_t>(q_abs) * D + d]) : 0.0f;
    }
    __syncthreads();

    int tile_k_min = K_len;
    int tile_k_max = -1;
    #pragma unroll
    for (int i = 0; i < BQ; ++i) {
        if (ks_s[i] <= ke_s[i]) {
            if (ks_s[i] < tile_k_min) tile_k_min = ks_s[i];
            if (ke_s[i] > tile_k_max) tile_k_max = ke_s[i];
        }
    }

    int my_ks = ks_s[qy];
    int my_ke = ke_s[qy];
    float m_cur = -INFINITY;
    float l_cur = 0.0f;
    float acc[D_CHUNKS];
    #pragma unroll
    for (int c = 0; c < D_CHUNKS; ++c) acc[c] = 0.0f;

    if (tile_k_min <= tile_k_max) {
        for (int k0 = tile_k_min; k0 <= tile_k_max; k0 += BK) {
            // Cooperative load K_s, V_s (zero out-of-bounds rows cleanly!)
            for (int idx = tid; idx < BK * D; idx += 256) {
                int tk = idx / D;
                int d = idx % D;
                int k_abs = k0 + tk;
                if (k_abs < K_len) {
                    K_s[tk * Dp + d] = to_float(K_bh[static_cast<int64_t>(k_abs) * D + d]);
                    V_s[tk * Dp + d] = to_float(V_bh[static_cast<int64_t>(k_abs) * D + d]);
                } else {
                    K_s[tk * Dp + d] = 0.0f;
                    V_s[tk * Dp + d] = 0.0f;
                }
            }
            __syncthreads();

            int tk0 = lx;
            int tk1 = lx + 16;
            int k_abs0 = k0 + tk0;
            int k_abs1 = k0 + tk1;
            bool v0 = (q_abs < N_q) && (k_abs0 >= my_ks) && (k_abs0 <= my_ke);
            bool v1 = (q_abs < N_q) && (k_abs1 >= my_ks) && (k_abs1 <= my_ke);

            float s0 = -INFINITY;
            float s1 = -INFINITY;
            if (v0 || v1) {
                float d0 = 0.0f, d1 = 0.0f;
                const float* qr = Q_s + qy * Dp;
                const float* kr0 = K_s + tk0 * Dp;
                const float* kr1 = K_s + tk1 * Dp;
                for (int d = 0; d < D; ++d) {
                    float qv = qr[d];
                    d0 = fmaf(qv, kr0[d], d0);
                    d1 = fmaf(qv, kr1[d], d1);
                }
                if (v0) s0 = d0 * scale;
                if (v1) s1 = d1 * scale;
            }

            float m_tile = half_warp_max(fmaxf(s0, s1), half_mask);
            float m_new = fmaxf(m_cur, m_tile);
            float alpha = (m_new == -INFINITY || m_cur == -INFINITY) ? 0.0f : expf(m_cur - m_new);
            float p0 = (s0 == -INFINITY) ? 0.0f : expf(s0 - m_new);
            float p1 = (s1 == -INFINITY) ? 0.0f : expf(s1 - m_new);

            P_s[qy * 36 + tk0] = p0;
            P_s[qy * 36 + tk1] = p1;

            float l_tile = half_warp_sum(p0 + p1, half_mask);
            l_cur = l_cur * alpha + l_tile;
            m_cur = m_new;
            __syncthreads();

            #pragma unroll
            for (int c = 0; c < D_CHUNKS; ++c) acc[c] *= alpha;

            const float* pr = P_s + qy * 36;
            for (int tk = 0; tk < BK; ++tk) {
                float pv = pr[tk];
                const float* vr = V_s + tk * Dp;
                #pragma unroll
                for (int c = 0; c < D_CHUNKS; ++c) {
                    int d = lx + c * 16;
                    if (d < D) acc[c] = fmaf(pv, vr[d], acc[c]);
                }
            }
            __syncthreads();
        }
    }

    if (q_abs < N_q) {
        float inv_l = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
        #pragma unroll
        for (int c = 0; c < D_CHUNKS; ++c) {
            int d = lx + c * 16;
            if (d < D) {
                O_bh[static_cast<int64_t>(q_abs) * D + d] = from_float<Q_T>(acc[c] * inv_l);
            }
        }
        if (lx == 0) {
            lse_bh[q_abs] = (l_cur > 0.0f) ? (m_cur + logf(l_cur)) : -INFINITY;
        }
    }
}

// Path B: Split-KV Forward for decode / Best-of-K (N_q <= 8 && K_len >= 64)
template <typename Q_T, typename KV_T, int D_W_CHUNKS>
__global__ void critic_cross_attn_splitkv_fwd_kernel(
    const Q_T* __restrict__ Q,
    const KV_T* __restrict__ K,
    const KV_T* __restrict__ V,
    const int32_t* __restrict__ k_start,
    const int32_t* __restrict__ k_end,
    float* __restrict__ m_part,
    float* __restrict__ l_part,
    float* __restrict__ o_part,
    int B, int B_kv, int B_bnd, int H_q, int H_kv, int N_q, int K_len, int D, int S_splits, float scale
) {
    int s_idx = blockIdx.x;
    int qi = blockIdx.y;
    int bh = blockIdx.z;
    int b = bh / H_q;
    int b_kv = b % B_kv;
    int b_bnd = b % B_bnd;
    int hq = bh % H_q;
    int hkv = hq / (H_q / H_kv);

    int tid = threadIdx.x;
    int warp = tid >> 5;  // 0..3
    int lane = tid & 31;

    int ks = k_start[static_cast<int64_t>(b_bnd) * N_q + qi];
    int ke = k_end[static_cast<int64_t>(b_bnd) * N_q + qi];
    if (ks < 0) ks = 0;
    if (ke >= K_len) ke = K_len - 1;

    int span = ke - ks + 1;
    int per_split = (span > 0) ? ((span + S_splits - 1) / S_splits) : 0;
    int s_lo = ks + s_idx * per_split;
    int s_hi = (per_split > 0) ? min(ke, s_lo + per_split - 1) : -1;

    const Q_T* q_ptr = Q + (static_cast<int64_t>(bh) * N_q + qi) * D;
    const KV_T* K_bh = K + (static_cast<int64_t>(b_kv) * H_kv + hkv) * K_len * D;
    const KV_T* V_bh = V + (static_cast<int64_t>(b_kv) * H_kv + hkv) * K_len * D;

    float q_reg[D_W_CHUNKS];
    float o_w[D_W_CHUNKS];
    #pragma unroll
    for (int c = 0; c < D_W_CHUNKS; ++c) {
        int d = lane + c * 32;
        q_reg[c] = (d < D) ? to_float(q_ptr[d]) : 0.0f;
        o_w[c] = 0.0f;
    }

    float m_w = -INFINITY;
    float l_w = 0.0f;

    if (span > 0 && s_lo <= s_hi) {
        for (int k = s_lo + warp; k <= s_hi; k += 4) {
            const KV_T* kr = K_bh + static_cast<int64_t>(k) * D;
            const KV_T* vr = V_bh + static_cast<int64_t>(k) * D;
            float dot = 0.0f;
            #pragma unroll
            for (int c = 0; c < D_W_CHUNKS; ++c) {
                int d = lane + c * 32;
                if (d < D) dot = fmaf(q_reg[c], to_float(kr[d]), dot);
            }
            float s = warp_sum(dot) * scale;
            float m_new = fmaxf(m_w, s);
            float alpha = (m_w == -INFINITY) ? 0.0f : expf(m_w - m_new);
            float p = expf(s - m_new);
            l_w = l_w * alpha + p;
            m_w = m_new;
            #pragma unroll
            for (int c = 0; c < D_W_CHUNKS; ++c) {
                int d = lane + c * 32;
                if (d < D) o_w[c] = fmaf(p, to_float(vr[d]), o_w[c] * alpha);
            }
        }
    }

    extern __shared__ float smem[];
    float* sm_m = smem;              // [4]
    float* sm_l = smem + 4;          // [4]
    float* sm_o = smem + 8;          // [4 * D]
    if (lane == 0) {
        sm_m[warp] = m_w;
        sm_l[warp] = l_w;
    }
    #pragma unroll
    for (int c = 0; c < D_W_CHUNKS; ++c) {
        int d = lane + c * 32;
        if (d < D) sm_o[warp * D + d] = o_w[c];
    }
    __syncthreads();

    int64_t out_idx = (static_cast<int64_t>(bh) * N_q + qi) * S_splits + s_idx;
    float m_blk = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
    float w0 = (sm_m[0] == -INFINITY || m_blk == -INFINITY) ? 0.0f : expf(sm_m[0] - m_blk);
    float w1 = (sm_m[1] == -INFINITY || m_blk == -INFINITY) ? 0.0f : expf(sm_m[1] - m_blk);
    float w2 = (sm_m[2] == -INFINITY || m_blk == -INFINITY) ? 0.0f : expf(sm_m[2] - m_blk);
    float w3 = (sm_m[3] == -INFINITY || m_blk == -INFINITY) ? 0.0f : expf(sm_m[3] - m_blk);

    if (tid == 0) {
        m_part[out_idx] = m_blk;
        l_part[out_idx] = sm_l[0] * w0 + sm_l[1] * w1 + sm_l[2] * w2 + sm_l[3] * w3;
    }
    float* o_dst = o_part + out_idx * D;
    for (int d = tid; d < D; d += 128) {
        o_dst[d] = sm_o[0 * D + d] * w0 + sm_o[1 * D + d] * w1 + sm_o[2 * D + d] * w2 + sm_o[3 * D + d] * w3;
    }
}

template <typename Q_T>
__global__ void critic_cross_attn_splitkv_merge_kernel(
    const float* __restrict__ m_part,
    const float* __restrict__ l_part,
    const float* __restrict__ o_part,
    Q_T* __restrict__ O,
    float* __restrict__ lse,
    int N_q, int D, int S_splits
) {
    int qi = blockIdx.x;
    int bh = blockIdx.y;
    int tid = threadIdx.x;

    int64_t base = (static_cast<int64_t>(bh) * N_q + qi) * S_splits;
    float m_tot = -INFINITY;
    for (int s = 0; s < S_splits; ++s) {
        m_tot = fmaxf(m_tot, m_part[base + s]);
    }
    float l_tot = 0.0f;
    for (int s = 0; s < S_splits; ++s) {
        float ms = m_part[base + s];
        if (ms != -INFINITY && m_tot != -INFINITY) {
            l_tot += l_part[base + s] * expf(ms - m_tot);
        }
    }
    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;

    Q_T* o_dst = O + (static_cast<int64_t>(bh) * N_q + qi) * D;
    for (int d = tid; d < D; d += blockDim.x) {
        float acc = 0.0f;
        for (int s = 0; s < S_splits; ++s) {
            float ms = m_part[base + s];
            if (ms != -INFINITY && m_tot != -INFINITY) {
                acc = fmaf(o_part[(base + s) * D + d], expf(ms - m_tot), acc);
            }
        }
        o_dst[d] = from_float<Q_T>(acc * inv_l);
    }
    if (tid == 0) {
        lse[static_cast<int64_t>(bh) * N_q + qi] = (l_tot > 0.0f) ? (m_tot + logf(l_tot)) : -INFINITY;
    }
}

// Backward dQ (Flash-tiled, BQ=16, BK=32, zero global atomics)
template <typename Q_T, typename KV_T, int D_CHUNKS>
__global__ void critic_cross_attn_flash_bwd_dq_kernel(
    const Q_T* __restrict__ Q,
    const KV_T* __restrict__ K,
    const KV_T* __restrict__ V,
    const Q_T* __restrict__ O,
    const float* __restrict__ lse,
    const Q_T* __restrict__ dO,
    const int32_t* __restrict__ k_start,
    const int32_t* __restrict__ k_end,
    Q_T* __restrict__ dQ,
    int B, int B_kv, int B_bnd, int H_q, int H_kv, int N_q, int K_len, int D, float scale
) {
    constexpr int BQ = 16;
    constexpr int BK = 32;
    int q_base = blockIdx.x * BQ;
    int bh = blockIdx.y;
    int b = bh / H_q;
    int b_kv = b % B_kv;
    int b_bnd = b % B_bnd;
    int hq = bh % H_q;
    int hkv = hq / (H_q / H_kv);

    int tid = threadIdx.x;
    int qy = tid >> 4;
    int lx = tid & 15;
    unsigned half_mask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;

    int Dp = ((D + 3) & ~3) + 4;
    extern __shared__ float smem[];
    float* Q_s  = smem;                     // [16 * Dp]
    float* dO_s = Q_s + BQ * Dp;            // [16 * Dp]
    float* K_s  = dO_s + BQ * Dp;           // [32 * Dp]
    float* V_s  = K_s + BK * Dp;            // [32 * Dp]
    float* dS_s = V_s + BK * Dp;            // [16 * 36]
    float* lse_s = dS_s + BQ * 36;          // [16]
    float* Di_s  = lse_s + BQ;              // [16]
    int* ks_s = reinterpret_cast<int*>(Di_s + BQ);
    int* ke_s = ks_s + BQ;

    const Q_T* Q_bh  = Q  + static_cast<int64_t>(bh) * N_q * D;
    const Q_T* O_bh  = O  + static_cast<int64_t>(bh) * N_q * D;
    const Q_T* dO_bh = dO + static_cast<int64_t>(bh) * N_q * D;
    const float* lse_bh = lse + static_cast<int64_t>(bh) * N_q;
    const KV_T* K_bh = K + (static_cast<int64_t>(b_kv) * H_kv + hkv) * K_len * D;
    const KV_T* V_bh = V + (static_cast<int64_t>(b_kv) * H_kv + hkv) * K_len * D;
    Q_T* dQ_bh = dQ + static_cast<int64_t>(bh) * N_q * D;

    if (tid < BQ) {
        int qi = q_base + tid;
        if (qi < N_q) {
            int ks = k_start[static_cast<int64_t>(b_bnd) * N_q + qi];
            int ke = k_end[static_cast<int64_t>(b_bnd) * N_q + qi];
            if (ks < 0) ks = 0;
            if (ke >= K_len) ke = K_len - 1;
            ks_s[tid] = ks;
            ke_s[tid] = ke;
            lse_s[tid] = lse_bh[qi];
        } else {
            ks_s[tid] = K_len;
            ke_s[tid] = -1;
            lse_s[tid] = -INFINITY;
        }
    }

    int q_abs = q_base + qy;
    float di_part = 0.0f;
    for (int d = lx; d < D; d += 16) {
        float qv = (q_abs < N_q) ? to_float(Q_bh[static_cast<int64_t>(q_abs) * D + d]) : 0.0f;
        float dov = (q_abs < N_q) ? to_float(dO_bh[static_cast<int64_t>(q_abs) * D + d]) : 0.0f;
        float ov = (q_abs < N_q) ? to_float(O_bh[static_cast<int64_t>(q_abs) * D + d]) : 0.0f;
        Q_s[qy * Dp + d] = qv;
        dO_s[qy * Dp + d] = dov;
        di_part = fmaf(dov, ov, di_part);
    }
    float my_Di = half_warp_sum(di_part, half_mask);
    if (lx == 0) Di_s[qy] = my_Di;
    __syncthreads();

    int tile_k_min = K_len;
    int tile_k_max = -1;
    #pragma unroll
    for (int i = 0; i < BQ; ++i) {
        if (ks_s[i] <= ke_s[i] && lse_s[i] != -INFINITY) {
            if (ks_s[i] < tile_k_min) tile_k_min = ks_s[i];
            if (ke_s[i] > tile_k_max) tile_k_max = ke_s[i];
        }
    }

    int my_ks = ks_s[qy];
    int my_ke = ke_s[qy];
    float my_lse = lse_s[qy];
    float dq_acc[D_CHUNKS];
    #pragma unroll
    for (int c = 0; c < D_CHUNKS; ++c) dq_acc[c] = 0.0f;

    if (tile_k_min <= tile_k_max) {
        for (int k0 = tile_k_min; k0 <= tile_k_max; k0 += BK) {
            for (int idx = tid; idx < BK * D; idx += 256) {
                int tk = idx / D;
                int d = idx % D;
                int k_abs = k0 + tk;
                if (k_abs < K_len) {
                    K_s[tk * Dp + d] = to_float(K_bh[static_cast<int64_t>(k_abs) * D + d]);
                    V_s[tk * Dp + d] = to_float(V_bh[static_cast<int64_t>(k_abs) * D + d]);
                } else {
                    K_s[tk * Dp + d] = 0.0f;
                    V_s[tk * Dp + d] = 0.0f;
                }
            }
            __syncthreads();

            int tk0 = lx;
            int tk1 = lx + 16;
            int k_abs0 = k0 + tk0;
            int k_abs1 = k0 + tk1;
            bool v0 = (q_abs < N_q) && (my_lse != -INFINITY) && (k_abs0 >= my_ks) && (k_abs0 <= my_ke);
            bool v1 = (q_abs < N_q) && (my_lse != -INFINITY) && (k_abs1 >= my_ks) && (k_abs1 <= my_ke);

            float ds0 = 0.0f, ds1 = 0.0f;
            if (v0 || v1) {
                float qk0 = 0.0f, qk1 = 0.0f, dp0 = 0.0f, dp1 = 0.0f;
                const float* qr = Q_s + qy * Dp;
                const float* dor = dO_s + qy * Dp;
                const float* kr0 = K_s + tk0 * Dp;
                const float* kr1 = K_s + tk1 * Dp;
                const float* vr0 = V_s + tk0 * Dp;
                const float* vr1 = V_s + tk1 * Dp;
                for (int d = 0; d < D; ++d) {
                    float qv = qr[d];
                    float dov = dor[d];
                    qk0 = fmaf(qv, kr0[d], qk0);
                    qk1 = fmaf(qv, kr1[d], qk1);
                    dp0 = fmaf(dov, vr0[d], dp0);
                    dp1 = fmaf(dov, vr1[d], dp1);
                }
                if (v0) {
                    float p0 = expf(qk0 * scale - my_lse);
                    ds0 = p0 * (dp0 - my_Di) * scale;
                }
                if (v1) {
                    float p1 = expf(qk1 * scale - my_lse);
                    ds1 = p1 * (dp1 - my_Di) * scale;
                }
            }
            dS_s[qy * 36 + tk0] = ds0;
            dS_s[qy * 36 + tk1] = ds1;
            __syncthreads();

            const float* dsr = dS_s + qy * 36;
            for (int tk = 0; tk < BK; ++tk) {
                float dsv = dsr[tk];
                const float* kr = K_s + tk * Dp;
                #pragma unroll
                for (int c = 0; c < D_CHUNKS; ++c) {
                    int d = lx + c * 16;
                    if (d < D) dq_acc[c] = fmaf(dsv, kr[d], dq_acc[c]);
                }
            }
            __syncthreads();
        }
    }

    if (q_abs < N_q) {
        #pragma unroll
        for (int c = 0; c < D_CHUNKS; ++c) {
            int d = lx + c * 16;
            if (d < D) dQ_bh[static_cast<int64_t>(q_abs) * D + d] = from_float<Q_T>(dq_acc[c]);
        }
    }
}

// Split-KV Backward dQ for decode / Best-of-K (N_q <= 8 && K_len >= 64)
template <typename Q_T, typename KV_T, int D_W_CHUNKS>
__global__ void critic_cross_attn_splitkv_bwd_dq_kernel(
    const Q_T* __restrict__ Q,
    const KV_T* __restrict__ K,
    const KV_T* __restrict__ V,
    const Q_T* __restrict__ O,
    const float* __restrict__ lse,
    const Q_T* __restrict__ dO,
    const int32_t* __restrict__ k_start,
    const int32_t* __restrict__ k_end,
    float* __restrict__ dq_part,
    int B, int B_kv, int B_bnd, int H_q, int H_kv, int N_q, int K_len, int D, int S_splits, float scale
) {
    int s_idx = blockIdx.x;
    int qi = blockIdx.y;
    int bh = blockIdx.z;
    int b = bh / H_q;
    int b_kv = b % B_kv;
    int b_bnd = b % B_bnd;
    int hq = bh % H_q;
    int hkv = hq / (H_q / H_kv);

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    int ks = k_start[static_cast<int64_t>(b_bnd) * N_q + qi];
    int ke = k_end[static_cast<int64_t>(b_bnd) * N_q + qi];
    if (ks < 0) ks = 0;
    if (ke >= K_len) ke = K_len - 1;
    float lse_val = lse[static_cast<int64_t>(bh) * N_q + qi];

    int span = ke - ks + 1;
    int per_split = (span > 0) ? ((span + S_splits - 1) / S_splits) : 0;
    int s_lo = ks + s_idx * per_split;
    int s_hi = (per_split > 0) ? min(ke, s_lo + per_split - 1) : -1;

    const Q_T* q_ptr  = Q  + (static_cast<int64_t>(bh) * N_q + qi) * D;
    const Q_T* o_ptr  = O  + (static_cast<int64_t>(bh) * N_q + qi) * D;
    const Q_T* do_ptr = dO + (static_cast<int64_t>(bh) * N_q + qi) * D;
    const KV_T* K_bh = K + (static_cast<int64_t>(b_kv) * H_kv + hkv) * K_len * D;
    const KV_T* V_bh = V + (static_cast<int64_t>(b_kv) * H_kv + hkv) * K_len * D;

    float q_reg[D_W_CHUNKS], do_reg[D_W_CHUNKS], dq_w[D_W_CHUNKS];
    float di_part = 0.0f;
    #pragma unroll
    for (int c = 0; c < D_W_CHUNKS; ++c) {
        int d = lane + c * 32;
        q_reg[c] = (d < D) ? to_float(q_ptr[d]) : 0.0f;
        do_reg[c] = (d < D) ? to_float(do_ptr[d]) : 0.0f;
        float ov = (d < D) ? to_float(o_ptr[d]) : 0.0f;
        di_part = fmaf(do_reg[c], ov, di_part);
        dq_w[c] = 0.0f;
    }
    float Di = warp_sum(di_part);

    if (span > 0 && s_lo <= s_hi && lse_val != -INFINITY) {
        for (int k = s_lo + warp; k <= s_hi; k += 4) {
            const KV_T* kr = K_bh + static_cast<int64_t>(k) * D;
            const KV_T* vr = V_bh + static_cast<int64_t>(k) * D;
            float qk = 0.0f, dp = 0.0f;
            #pragma unroll
            for (int c = 0; c < D_W_CHUNKS; ++c) {
                int d = lane + c * 32;
                if (d < D) {
                    qk = fmaf(q_reg[c], to_float(kr[d]), qk);
                    dp = fmaf(do_reg[c], to_float(vr[d]), dp);
                }
            }
            float p = expf(warp_sum(qk) * scale - lse_val);
            float ds = p * (warp_sum(dp) - Di) * scale;
            #pragma unroll
            for (int c = 0; c < D_W_CHUNKS; ++c) {
                int d = lane + c * 32;
                if (d < D) dq_w[c] = fmaf(ds, to_float(kr[d]), dq_w[c]);
            }
        }
    }

    extern __shared__ float smem[];  // 4 * D
    #pragma unroll
    for (int c = 0; c < D_W_CHUNKS; ++c) {
        int d = lane + c * 32;
        if (d < D) smem[warp * D + d] = dq_w[c];
    }
    __syncthreads();

    int64_t out_idx = (static_cast<int64_t>(bh) * N_q + qi) * S_splits + s_idx;
    float* dst = dq_part + out_idx * D;
    for (int d = tid; d < D; d += 128) {
        dst[d] = smem[0 * D + d] + smem[1 * D + d] + smem[2 * D + d] + smem[3 * D + d];
    }
}

template <typename Q_T>
__global__ void critic_cross_attn_splitkv_bwd_dq_merge_kernel(
    const float* __restrict__ dq_part,
    Q_T* __restrict__ dQ,
    int N_q, int D, int S_splits
) {
    int qi = blockIdx.x;
    int bh = blockIdx.y;
    int tid = threadIdx.x;
    int64_t base = (static_cast<int64_t>(bh) * N_q + qi) * S_splits;
    Q_T* dst = dQ + (static_cast<int64_t>(bh) * N_q + qi) * D;
    for (int d = tid; d < D; d += blockDim.x) {
        float acc = 0.0f;
        for (int s = 0; s < S_splits; ++s) {
            acc += dq_part[(base + s) * D + d];
        }
        dst[d] = from_float<Q_T>(acc);
    }
}

// Precompute Di = dot(dO, O) for dK/dV kernel
template <typename Q_T>
__global__ void precompute_Di_kernel(
    const Q_T* __restrict__ dO, const Q_T* __restrict__ O, float* __restrict__ Di, int rows, int D
) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= rows) return;
    const Q_T* dor = dO + static_cast<int64_t>(row) * D;
    const Q_T* ovr = O + static_cast<int64_t>(row) * D;
    float acc = 0.0f;
    for (int d = lane; d < D; d += 32) {
        acc = fmaf(to_float(dor[d]), to_float(ovr[d]), acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) Di[row] = acc;
}

// Backward dK, dV (KV-tiled, BK=32, BQ=16, 8 lanes per KV row, zero global atomics!)
template <typename Q_T, typename KV_T, int D_CHUNKS8>
__global__ void critic_cross_attn_bwd_dkv_kernel(
    const Q_T* __restrict__ Q,
    const KV_T* __restrict__ K,
    const KV_T* __restrict__ V,
    const Q_T* __restrict__ dO,
    const float* __restrict__ lse,
    const float* __restrict__ Di,
    const int32_t* __restrict__ k_start,
    const int32_t* __restrict__ k_end,
    KV_T* __restrict__ dK,
    KV_T* __restrict__ dV,
    int B, int H_q, int H_kv, int N_q, int K_len, int D, float scale
) {
    constexpr int BK = 32;
    constexpr int BQ = 16;
    int k_base = blockIdx.x * BK;
    int bh_kv = blockIdx.y;
    int b = bh_kv / H_kv;
    int hkv = bh_kv % H_kv;
    int n_rep = H_q / H_kv;

    int tid = threadIdx.x;
    int ky = tid >> 3;  // 0..31
    int lx = tid & 7;   // 0..7
    unsigned sub8_mask = 0xffu << ((ky & 3) * 8);

    int k_abs = k_base + ky;
    int k_end_tile = min(K_len - 1, k_base + BK - 1);

    const KV_T* K_bh = K + static_cast<int64_t>(bh_kv) * K_len * D;
    const KV_T* V_bh = V + static_cast<int64_t>(bh_kv) * K_len * D;
    KV_T* dK_bh = dK + static_cast<int64_t>(bh_kv) * K_len * D;
    KV_T* dV_bh = dV + static_cast<int64_t>(bh_kv) * K_len * D;

    float k_reg[D_CHUNKS8], v_reg[D_CHUNKS8], dk_acc[D_CHUNKS8], dv_acc[D_CHUNKS8];
    #pragma unroll
    for (int c = 0; c < D_CHUNKS8; ++c) {
        int d = lx + c * 8;
        k_reg[c] = (k_abs < K_len && d < D) ? to_float(K_bh[static_cast<int64_t>(k_abs) * D + d]) : 0.0f;
        v_reg[c] = (k_abs < K_len && d < D) ? to_float(V_bh[static_cast<int64_t>(k_abs) * D + d]) : 0.0f;
        dk_acc[c] = 0.0f;
        dv_acc[c] = 0.0f;
    }

    int Dp = ((D + 3) & ~3) + 4;
    extern __shared__ float smem[];
    float* Q_s   = smem;                  // [16 * Dp]
    float* dO_s  = Q_s + BQ * Dp;         // [16 * Dp]
    float* lse_s = dO_s + BQ * Dp;        // [16]
    float* Di_s  = lse_s + BQ;            // [16]
    int* ks_s = reinterpret_cast<int*>(Di_s + BQ);
    int* ke_s = ks_s + BQ;

    for (int q0 = 0; q0 < N_q; q0 += BQ) {
        if (tid < BQ) {
            int qi = q0 + tid;
            if (qi < N_q) {
                int ks = k_start[static_cast<int64_t>(b) * N_q + qi];
                int ke = k_end[static_cast<int64_t>(b) * N_q + qi];
                if (ks < 0) ks = 0;
                if (ke >= K_len) ke = K_len - 1;
                ks_s[tid] = ks;
                ke_s[tid] = ke;
            } else {
                ks_s[tid] = K_len;
                ke_s[tid] = -1;
            }
        }
        __syncthreads();

        bool overlap = false;
        #pragma unroll
        for (int i = 0; i < BQ; ++i) {
            if (ks_s[i] <= ke_s[i] && ke_s[i] >= k_base && ks_s[i] <= k_end_tile) {
                overlap = true;
            }
        }
        if (!overlap) {
            __syncthreads();
            continue;
        }

        for (int rep = 0; rep < n_rep; ++rep) {
            int hq = hkv * n_rep + rep;
            int bh_q = b * H_q + hq;
            const Q_T* Q_bh  = Q  + static_cast<int64_t>(bh_q) * N_q * D;
            const Q_T* dO_bh = dO + static_cast<int64_t>(bh_q) * N_q * D;
            const float* lse_bh = lse + static_cast<int64_t>(bh_q) * N_q;
            const float* Di_bh  = Di  + static_cast<int64_t>(bh_q) * N_q;

            for (int idx = tid; idx < BQ * D; idx += 256) {
                int tq = idx / D;
                int d = idx % D;
                int qi = q0 + tq;
                if (qi < N_q) {
                    Q_s[tq * Dp + d] = to_float(Q_bh[static_cast<int64_t>(qi) * D + d]);
                    dO_s[tq * Dp + d] = to_float(dO_bh[static_cast<int64_t>(qi) * D + d]);
                } else {
                    Q_s[tq * Dp + d] = 0.0f;
                    dO_s[tq * Dp + d] = 0.0f;
                }
            }
            if (tid < BQ) {
                int qi = q0 + tid;
                lse_s[tid] = (qi < N_q) ? lse_bh[qi] : -INFINITY;
                Di_s[tid]  = (qi < N_q) ? Di_bh[qi]  : 0.0f;
            }
            __syncthreads();

            for (int tq = 0; tq < BQ; ++tq) {
                float q_lse = lse_s[tq];
                bool active = (k_abs < K_len) && (q_lse != -INFINITY) && (k_abs >= ks_s[tq]) && (k_abs <= ke_s[tq]);
                const float* qr = Q_s + tq * Dp;
                const float* dor = dO_s + tq * Dp;

                float qk_p = 0.0f, dp_p = 0.0f;
                #pragma unroll
                for (int c = 0; c < D_CHUNKS8; ++c) {
                    int d = lx + c * 8;
                    if (d < D) {
                        qk_p = fmaf(qr[d], k_reg[c], qk_p);
                        dp_p = fmaf(dor[d], v_reg[c], dp_p);
                    }
                }
                float s = sub8_sum(qk_p, sub8_mask) * scale;
                float dp = sub8_sum(dp_p, sub8_mask);
                if (active) {
                    float p = expf(s - q_lse);
                    float ds = p * (dp - Di_s[tq]) * scale;
                    #pragma unroll
                    for (int c = 0; c < D_CHUNKS8; ++c) {
                        int d = lx + c * 8;
                        if (d < D) {
                            dv_acc[c] = fmaf(p, dor[d], dv_acc[c]);
                            dk_acc[c] = fmaf(ds, qr[d], dk_acc[c]);
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    if (k_abs < K_len) {
        #pragma unroll
        for (int c = 0; c < D_CHUNKS8; ++c) {
            int d = lx + c * 8;
            if (d < D) {
                dK_bh[static_cast<int64_t>(k_abs) * D + d] = from_float<KV_T>(dk_acc[c]);
                dV_bh[static_cast<int64_t>(k_abs) * D + d] = from_float<KV_T>(dv_acc[c]);
            }
        }
    }
}

template <typename Q_T, typename KV_T>
void launch_cross_attn_fwd_typed(
    const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
    const torch::Tensor& ks, const torch::Tensor& ke,
    torch::Tensor& out, torch::Tensor& lse, cudaStream_t stream
) {
    int B = static_cast<int>(q.size(0));
    int B_kv = static_cast<int>(k.size(0));
    int B_bnd = static_cast<int>(ks.size(0));
    int H_q = static_cast<int>(q.size(1));
    int N_q = static_cast<int>(q.size(2));
    int D = static_cast<int>(q.size(3));
    int H_kv = static_cast<int>(k.size(1));
    int K_len = static_cast<int>(k.size(2));
    float scale = 1.0f / sqrtf(static_cast<float>(D));

    if (N_q <= 8 && K_len >= 64) {
        int S_splits = std::min(16, (K_len + 63) / 64);
        auto f32_opts = torch::TensorOptions().dtype(at::kFloat).device(q.device());
        auto m_part = torch::empty({B * H_q, N_q, S_splits}, f32_opts);
        auto l_part = torch::empty({B * H_q, N_q, S_splits}, f32_opts);
        auto o_part = torch::empty({B * H_q, N_q, S_splits, D}, f32_opts);
        dim3 grid(S_splits, N_q, B * H_q);
        size_t smem = static_cast<size_t>(8 + 4 * D) * sizeof(float);
        if (D <= 64) {
            critic_cross_attn_splitkv_fwd_kernel<Q_T, KV_T, 2><<<grid, 128, smem, stream>>>(
                q.data_ptr<Q_T>(), k.data_ptr<KV_T>(), v.data_ptr<KV_T>(),
                ks.data_ptr<int32_t>(), ke.data_ptr<int32_t>(),
                m_part.data_ptr<float>(), l_part.data_ptr<float>(), o_part.data_ptr<float>(),
                B, B_kv, B_bnd, H_q, H_kv, N_q, K_len, D, S_splits, scale);
        } else {
            critic_cross_attn_splitkv_fwd_kernel<Q_T, KV_T, 4><<<grid, 128, smem, stream>>>(
                q.data_ptr<Q_T>(), k.data_ptr<KV_T>(), v.data_ptr<KV_T>(),
                ks.data_ptr<int32_t>(), ke.data_ptr<int32_t>(),
                m_part.data_ptr<float>(), l_part.data_ptr<float>(), o_part.data_ptr<float>(),
                B, B_kv, B_bnd, H_q, H_kv, N_q, K_len, D, S_splits, scale);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        dim3 mgrid(N_q, B * H_q);
        int mthreads = (D <= 64) ? 64 : 128;
        critic_cross_attn_splitkv_merge_kernel<Q_T><<<mgrid, mthreads, 0, stream>>>(
            m_part.data_ptr<float>(), l_part.data_ptr<float>(), o_part.data_ptr<float>(),
            out.data_ptr<Q_T>(), lse.data_ptr<float>(), N_q, D, S_splits);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
    }

    if (D == 64) {
        constexpr size_t smem_d64 = static_cast<size_t>((16 + 64 + 64) * 68 + 16 * 68) * sizeof(float) + 32 * sizeof(int);
        dim3 grid((N_q + 15) / 16, B * H_q);
        critic_cross_attn_flash_fwd_d64_kernel<Q_T, KV_T><<<grid, 256, smem_d64, stream>>>(
            q.data_ptr<Q_T>(), k.data_ptr<KV_T>(), v.data_ptr<KV_T>(),
            ks.data_ptr<int32_t>(), ke.data_ptr<int32_t>(),
            out.data_ptr<Q_T>(), lse.data_ptr<float>(),
            B, B_kv, B_bnd, H_q, H_kv, N_q, K_len, scale);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
    }

    int Dp = ((D + 3) & ~3) + 4;
    size_t smem = static_cast<size_t>((16 + 32 + 32) * Dp + 16 * 36) * sizeof(float) + 32 * sizeof(int);
    dim3 grid((N_q + 15) / 16, B * H_q);
    if (D <= 64) {
        critic_cross_attn_flash_fwd_kernel<Q_T, KV_T, 4><<<grid, 256, smem, stream>>>(
            q.data_ptr<Q_T>(), k.data_ptr<KV_T>(), v.data_ptr<KV_T>(),
            ks.data_ptr<int32_t>(), ke.data_ptr<int32_t>(),
            out.data_ptr<Q_T>(), lse.data_ptr<float>(),
            B, B_kv, B_bnd, H_q, H_kv, N_q, K_len, D, scale);
    } else {
        critic_cross_attn_flash_fwd_kernel<Q_T, KV_T, 8><<<grid, 256, smem, stream>>>(
            q.data_ptr<Q_T>(), k.data_ptr<KV_T>(), v.data_ptr<KV_T>(),
            ks.data_ptr<int32_t>(), ke.data_ptr<int32_t>(),
            out.data_ptr<Q_T>(), lse.data_ptr<float>(),
            B, B_kv, B_bnd, H_q, H_kv, N_q, K_len, D, scale);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename Q_T, typename KV_T>
void launch_cross_attn_bwd_typed(
    const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
    const torch::Tensor& out, const torch::Tensor& lse, const torch::Tensor& dout,
    const torch::Tensor& ks, const torch::Tensor& ke,
    torch::Tensor& dq, torch::Tensor& dk, torch::Tensor& dv,
    bool need_dq, bool need_dkv, cudaStream_t stream
) {
    int B = static_cast<int>(q.size(0));
    int B_kv = static_cast<int>(k.size(0));
    int B_bnd = static_cast<int>(ks.size(0));
    int H_q = static_cast<int>(q.size(1));
    int N_q = static_cast<int>(q.size(2));
    int D = static_cast<int>(q.size(3));
    int H_kv = static_cast<int>(k.size(1));
    int K_len = static_cast<int>(k.size(2));
    float scale = 1.0f / sqrtf(static_cast<float>(D));

    if (need_dq) {
        if (N_q <= 8 && K_len >= 64) {
            int S_splits = std::min(16, (K_len + 63) / 64);
            auto dq_part = torch::empty({B * H_q, N_q, S_splits, D},
                                        torch::TensorOptions().dtype(at::kFloat).device(q.device()));
            dim3 grid(S_splits, N_q, B * H_q);
            size_t smem = static_cast<size_t>(4 * D) * sizeof(float);
            if (D <= 64) {
                critic_cross_attn_splitkv_bwd_dq_kernel<Q_T, KV_T, 2><<<grid, 128, smem, stream>>>(
                    q.data_ptr<Q_T>(), k.data_ptr<KV_T>(), v.data_ptr<KV_T>(),
                    out.data_ptr<Q_T>(), lse.data_ptr<float>(), dout.data_ptr<Q_T>(),
                    ks.data_ptr<int32_t>(), ke.data_ptr<int32_t>(),
                    dq_part.data_ptr<float>(), B, B_kv, B_bnd, H_q, H_kv, N_q, K_len, D, S_splits, scale);
            } else {
                critic_cross_attn_splitkv_bwd_dq_kernel<Q_T, KV_T, 4><<<grid, 128, smem, stream>>>(
                    q.data_ptr<Q_T>(), k.data_ptr<KV_T>(), v.data_ptr<KV_T>(),
                    out.data_ptr<Q_T>(), lse.data_ptr<float>(), dout.data_ptr<Q_T>(),
                    ks.data_ptr<int32_t>(), ke.data_ptr<int32_t>(),
                    dq_part.data_ptr<float>(), B, B_kv, B_bnd, H_q, H_kv, N_q, K_len, D, S_splits, scale);
            }
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            dim3 mgrid(N_q, B * H_q);
            int mthreads = (D <= 64) ? 64 : 128;
            critic_cross_attn_splitkv_bwd_dq_merge_kernel<Q_T><<<mgrid, mthreads, 0, stream>>>(
                dq_part.data_ptr<float>(), dq.data_ptr<Q_T>(), N_q, D, S_splits);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        } else if (D == 64) {
            constexpr size_t smem_d64 = static_cast<size_t>((16 + 16 + 32 + 32) * 68 + 16 * 36 + 32) * sizeof(float)
                                      + 32 * sizeof(int);
            dim3 grid((N_q + 15) / 16, B * H_q);
            critic_cross_attn_flash_bwd_dq_d64_kernel<Q_T, KV_T><<<grid, 256, smem_d64, stream>>>(
                q.data_ptr<Q_T>(), k.data_ptr<KV_T>(), v.data_ptr<KV_T>(),
                out.data_ptr<Q_T>(), lse.data_ptr<float>(), dout.data_ptr<Q_T>(),
                ks.data_ptr<int32_t>(), ke.data_ptr<int32_t>(),
                dq.data_ptr<Q_T>(), B, B_kv, B_bnd, H_q, H_kv, N_q, K_len, scale);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        } else {
            int Dp = ((D + 3) & ~3) + 4;
            size_t smem = static_cast<size_t>((16 + 16 + 32 + 32) * Dp + 16 * 36 + 32) * sizeof(float)
                        + 32 * sizeof(int);
            dim3 grid((N_q + 15) / 16, B * H_q);
            if (D <= 64) {
                critic_cross_attn_flash_bwd_dq_kernel<Q_T, KV_T, 4><<<grid, 256, smem, stream>>>(
                    q.data_ptr<Q_T>(), k.data_ptr<KV_T>(), v.data_ptr<KV_T>(),
                    out.data_ptr<Q_T>(), lse.data_ptr<float>(), dout.data_ptr<Q_T>(),
                    ks.data_ptr<int32_t>(), ke.data_ptr<int32_t>(),
                    dq.data_ptr<Q_T>(), B, B_kv, B_bnd, H_q, H_kv, N_q, K_len, D, scale);
            } else {
                critic_cross_attn_flash_bwd_dq_kernel<Q_T, KV_T, 8><<<grid, 256, smem, stream>>>(
                    q.data_ptr<Q_T>(), k.data_ptr<KV_T>(), v.data_ptr<KV_T>(),
                    out.data_ptr<Q_T>(), lse.data_ptr<float>(), dout.data_ptr<Q_T>(),
                    ks.data_ptr<int32_t>(), ke.data_ptr<int32_t>(),
                    dq.data_ptr<Q_T>(), B, B_kv, B_bnd, H_q, H_kv, N_q, K_len, D, scale);
            }
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
    }

    if (need_dkv) {
        TORCH_CHECK(B == B_kv && B == B_bnd, "dK/dV backward requires matching batch size");
        int rows = B * H_q * N_q;
        auto Di = torch::empty({B, H_q, N_q}, torch::TensorOptions().dtype(at::kFloat).device(q.device()));
        int dblocks = (rows + 3) / 4;
        precompute_Di_kernel<Q_T><<<dblocks, 128, 0, stream>>>(
            dout.data_ptr<Q_T>(), out.data_ptr<Q_T>(), Di.data_ptr<float>(), rows, D);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        int Dp = ((D + 3) & ~3) + 4;
        size_t smem = static_cast<size_t>((16 + 16) * Dp + 32) * sizeof(float) + 32 * sizeof(int);
        dim3 grid((K_len + 31) / 32, B * H_kv);
        if (D <= 64) {
            critic_cross_attn_bwd_dkv_kernel<Q_T, KV_T, 8><<<grid, 256, smem, stream>>>(
                q.data_ptr<Q_T>(), k.data_ptr<KV_T>(), v.data_ptr<KV_T>(),
                dout.data_ptr<Q_T>(), lse.data_ptr<float>(), Di.data_ptr<float>(),
                ks.data_ptr<int32_t>(), ke.data_ptr<int32_t>(),
                dk.data_ptr<KV_T>(), dv.data_ptr<KV_T>(),
                B, H_q, H_kv, N_q, K_len, D, scale);
        } else {
            critic_cross_attn_bwd_dkv_kernel<Q_T, KV_T, 16><<<grid, 256, smem, stream>>>(
                q.data_ptr<Q_T>(), k.data_ptr<KV_T>(), v.data_ptr<KV_T>(),
                dout.data_ptr<Q_T>(), lse.data_ptr<float>(), Di.data_ptr<float>(),
                ks.data_ptr<int32_t>(), ke.data_ptr<int32_t>(),
                dk.data_ptr<KV_T>(), dv.data_ptr<KV_T>(),
                B, H_q, H_kv, N_q, K_len, D, scale);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

std::vector<torch::Tensor> critic_cross_attn_fwd_cuda(
    torch::Tensor q, torch::Tensor k, torch::Tensor v,
    torch::Tensor k_start, torch::Tensor k_end
) {
    c10::cuda::CUDAGuard guard(q.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto q_c = ensure_contig(q);
    auto k_c = ensure_contig(k);
    auto v_c = ensure_contig(v);
    auto ks_c = ensure_dtype_contig(k_start, at::kInt);
    auto ke_c = ensure_dtype_contig(k_end, at::kInt);

    int B = static_cast<int>(q_c.size(0));
    int H_q = static_cast<int>(q_c.size(1));
    int N_q = static_cast<int>(q_c.size(2));
    int D = static_cast<int>(q_c.size(3));
    TORCH_CHECK(D <= 128, "critic_cross_attn supports head_dim <= 128");
    TORCH_CHECK(k_c.scalar_type() == v_c.scalar_type(), "K and V must have matching dtype");

    auto out = torch::empty_like(q_c);
    auto lse = torch::empty({B, H_q, N_q}, torch::TensorOptions().dtype(at::kFloat).device(q.device()));
    if (N_q == 0 || k_c.size(2) == 0) {
        out.zero_();
        lse.fill_(-INFINITY);
        return {out, lse};
    }

    if (q_c.scalar_type() == at::kFloat) {
        if (k_c.scalar_type() == at::kFloat) {
            launch_cross_attn_fwd_typed<float, float>(q_c, k_c, v_c, ks_c, ke_c, out, lse, stream);
        } else {
            launch_cross_attn_fwd_typed<float, at::BFloat16>(q_c, k_c, v_c, ks_c, ke_c, out, lse, stream);
        }
    } else {
        if (k_c.scalar_type() == at::kFloat) {
            launch_cross_attn_fwd_typed<at::BFloat16, float>(q_c, k_c, v_c, ks_c, ke_c, out, lse, stream);
        } else {
            launch_cross_attn_fwd_typed<at::BFloat16, at::BFloat16>(q_c, k_c, v_c, ks_c, ke_c, out, lse, stream);
        }
    }
    return {out, lse};
}

std::vector<torch::Tensor> critic_cross_attn_bwd_cuda(
    torch::Tensor q, torch::Tensor k, torch::Tensor v,
    torch::Tensor out, torch::Tensor lse, torch::Tensor dout,
    torch::Tensor k_start, torch::Tensor k_end,
    bool need_dq, bool need_dkv
) {
    c10::cuda::CUDAGuard guard(q.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto q_c = ensure_contig(q);
    auto k_c = ensure_contig(k);
    auto v_c = ensure_contig(v);
    auto out_c = ensure_contig(out);
    auto lse_c = ensure_f32_contig(lse);
    auto dout_c = ensure_contig(dout);
    auto ks_c = ensure_dtype_contig(k_start, at::kInt);
    auto ke_c = ensure_dtype_contig(k_end, at::kInt);

    auto dq = need_dq ? torch::empty_like(q_c) : torch::empty({0}, q_c.options());
    auto dk = need_dkv ? torch::empty_like(k_c) : torch::empty({0}, k_c.options());
    auto dv = need_dkv ? torch::empty_like(v_c) : torch::empty({0}, v_c.options());

    if (q_c.size(2) == 0 || k_c.size(2) == 0) {
        if (need_dq) dq.zero_();
        if (need_dkv) { dk.zero_(); dv.zero_(); }
        return {dq, dk, dv};
    }

    if (q_c.scalar_type() == at::kFloat) {
        if (k_c.scalar_type() == at::kFloat) {
            launch_cross_attn_bwd_typed<float, float>(
                q_c, k_c, v_c, out_c, lse_c, dout_c, ks_c, ke_c, dq, dk, dv, need_dq, need_dkv, stream);
        } else {
            launch_cross_attn_bwd_typed<float, at::BFloat16>(
                q_c, k_c, v_c, out_c, lse_c, dout_c, ks_c, ke_c, dq, dk, dv, need_dq, need_dkv, stream);
        }
    } else {
        if (k_c.scalar_type() == at::kFloat) {
            launch_cross_attn_bwd_typed<at::BFloat16, float>(
                q_c, k_c, v_c, out_c, lse_c, dout_c, ks_c, ke_c, dq, dk, dv, need_dq, need_dkv, stream);
        } else {
            launch_cross_attn_bwd_typed<at::BFloat16, at::BFloat16>(
                q_c, k_c, v_c, out_c, lse_c, dout_c, ks_c, ke_c, dq, dk, dv, need_dq, need_dkv, stream);
        }
    }
    return {dq, dk, dv};
}

// ============================================================================
// 5. Critic SwiGLU Scaled: silu(g * inv_sg) * (u * inv_su) * inv_sd
// ============================================================================

__global__ void critic_swiglu_scaled_fwd_f4_kernel(
    const float4* __restrict__ g, const float4* __restrict__ u,
    const float* __restrict__ sg_p, const float* __restrict__ su_p, const float* __restrict__ sd_p,
    float4* __restrict__ out, int64_t N4
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= N4) return;
    float sg = sg_p[0], su = su_p[0], sd = sd_p[0];
    float4 gv = g[idx], uv = u[idx];
    float gx0 = gv.x * sg, gx1 = gv.y * sg, gx2 = gv.z * sg, gx3 = gv.w * sg;
    float s = su * sd;
    out[idx] = make_float4(
        (gx0 * fast_sigmoid(gx0)) * uv.x * s,
        (gx1 * fast_sigmoid(gx1)) * uv.y * s,
        (gx2 * fast_sigmoid(gx2)) * uv.z * s,
        (gx3 * fast_sigmoid(gx3)) * uv.w * s);
}

__global__ void critic_swiglu_scaled_bwd_f4_kernel(
    const float4* __restrict__ dout, const float4* __restrict__ g, const float4* __restrict__ u,
    const float* __restrict__ sg_p, const float* __restrict__ su_p, const float* __restrict__ sd_p,
    float4* __restrict__ dg, float4* __restrict__ du, int64_t N4
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= N4) return;
    float sg = sg_p[0], su = su_p[0], sd = sd_p[0];
    float susd = su * sd, sgsd = sg * sd;
    float4 dy = dout[idx], gv = g[idx], uv = u[idx];
    auto comp = [&](float d, float g_i, float u_i, float& dg_o, float& du_o) {
        float gx = g_i * sg;
        float sig = fast_sigmoid(gx);
        du_o = d * (gx * sig) * susd;
        dg_o = d * (u_i * su) * (sig * (1.0f + gx * (1.0f - sig))) * sgsd;
    };
    float4 dgo, duo;
    comp(dy.x, gv.x, uv.x, dgo.x, duo.x);
    comp(dy.y, gv.y, uv.y, dgo.y, duo.y);
    comp(dy.z, gv.z, uv.z, dgo.z, duo.z);
    comp(dy.w, gv.w, uv.w, dgo.w, duo.w);
    dg[idx] = dgo;
    du[idx] = duo;
}

template <typename T>
__global__ void critic_swiglu_scaled_fwd_kernel(
    const T* __restrict__ g, const T* __restrict__ u,
    const float* __restrict__ sg_p, const float* __restrict__ su_p, const float* __restrict__ sd_p,
    T* __restrict__ out, int64_t N
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    float sg = sg_p[0];
    float su = su_p[0];
    float sd = sd_p[0];
    float gx = to_float(g[idx]) * sg;
    float ux = to_float(u[idx]) * su;
    float silu_g = gx * fast_sigmoid(gx);
    out[idx] = from_float<T>(silu_g * ux * sd);
}

template <typename T>
__global__ void critic_swiglu_scaled_bwd_kernel(
    const T* __restrict__ dout, const T* __restrict__ g, const T* __restrict__ u,
    const float* __restrict__ sg_p, const float* __restrict__ su_p, const float* __restrict__ sd_p,
    T* __restrict__ dg, T* __restrict__ du, int64_t N
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    float sg = sg_p[0];
    float su = su_p[0];
    float sd = sd_p[0];
    float dy = to_float(dout[idx]);
    float gx = to_float(g[idx]) * sg;
    float ux = to_float(u[idx]) * su;
    float sig = fast_sigmoid(gx);
    float silu_g = gx * sig;
    float dsilu = sig * (1.0f + gx * (1.0f - sig));
    du[idx] = from_float<T>(dy * silu_g * (su * sd));
    dg[idx] = from_float<T>(dy * ux * dsilu * (sg * sd));
}

torch::Tensor critic_swiglu_scaled_fwd_cuda(
    torch::Tensor g, torch::Tensor u,
    torch::Tensor inv_sg, torch::Tensor inv_su, torch::Tensor inv_sd
) {
    c10::cuda::CUDAGuard guard(g.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto g_c = ensure_contig(g);
    auto u_c = ensure_contig(u);
    auto sg_c = ensure_f32_contig(inv_sg);
    auto su_c = ensure_f32_contig(inv_su);
    auto sd_c = ensure_f32_contig(inv_sd);
    auto out = torch::empty_like(g_c);
    int64_t N = g_c.numel();
    if (N == 0) return out;

    if (g_c.scalar_type() == at::kFloat) {
        if ((N & 3) == 0) {
            int64_t N4 = N >> 2;
            critic_swiglu_scaled_fwd_f4_kernel<<<static_cast<int>((N4 + 255) / 256), 256, 0, stream>>>(
                reinterpret_cast<const float4*>(g_c.data_ptr<float>()),
                reinterpret_cast<const float4*>(u_c.data_ptr<float>()),
                sg_c.data_ptr<float>(), su_c.data_ptr<float>(), sd_c.data_ptr<float>(),
                reinterpret_cast<float4*>(out.data_ptr<float>()), N4);
        } else {
            int blocks = static_cast<int>((N + 255) / 256);
            critic_swiglu_scaled_fwd_kernel<float><<<blocks, 256, 0, stream>>>(
                g_c.data_ptr<float>(), u_c.data_ptr<float>(),
                sg_c.data_ptr<float>(), su_c.data_ptr<float>(), sd_c.data_ptr<float>(),
                out.data_ptr<float>(), N);
        }
    } else {
        int blocks = static_cast<int>((N + 255) / 256);
        critic_swiglu_scaled_fwd_kernel<at::BFloat16><<<blocks, 256, 0, stream>>>(
            g_c.data_ptr<at::BFloat16>(), u_c.data_ptr<at::BFloat16>(),
            sg_c.data_ptr<float>(), su_c.data_ptr<float>(), sd_c.data_ptr<float>(),
            out.data_ptr<at::BFloat16>(), N);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::vector<torch::Tensor> critic_swiglu_scaled_bwd_cuda(
    torch::Tensor dout, torch::Tensor g, torch::Tensor u,
    torch::Tensor inv_sg, torch::Tensor inv_su, torch::Tensor inv_sd
) {
    c10::cuda::CUDAGuard guard(g.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto dy_c = ensure_contig(dout);
    auto g_c = ensure_contig(g);
    auto u_c = ensure_contig(u);
    auto sg_c = ensure_f32_contig(inv_sg);
    auto su_c = ensure_f32_contig(inv_su);
    auto sd_c = ensure_f32_contig(inv_sd);
    auto dg = torch::empty_like(g_c);
    auto du = torch::empty_like(u_c);
    int64_t N = g_c.numel();
    if (N == 0) return {dg, du};

    if (g_c.scalar_type() == at::kFloat) {
        if ((N & 3) == 0) {
            int64_t N4 = N >> 2;
            critic_swiglu_scaled_bwd_f4_kernel<<<static_cast<int>((N4 + 255) / 256), 256, 0, stream>>>(
                reinterpret_cast<const float4*>(dy_c.data_ptr<float>()),
                reinterpret_cast<const float4*>(g_c.data_ptr<float>()),
                reinterpret_cast<const float4*>(u_c.data_ptr<float>()),
                sg_c.data_ptr<float>(), su_c.data_ptr<float>(), sd_c.data_ptr<float>(),
                reinterpret_cast<float4*>(dg.data_ptr<float>()),
                reinterpret_cast<float4*>(du.data_ptr<float>()), N4);
        } else {
            int blocks = static_cast<int>((N + 255) / 256);
            critic_swiglu_scaled_bwd_kernel<float><<<blocks, 256, 0, stream>>>(
                dy_c.data_ptr<float>(), g_c.data_ptr<float>(), u_c.data_ptr<float>(),
                sg_c.data_ptr<float>(), su_c.data_ptr<float>(), sd_c.data_ptr<float>(),
                dg.data_ptr<float>(), du.data_ptr<float>(), N);
        }
    } else {
        int blocks = static_cast<int>((N + 255) / 256);
        critic_swiglu_scaled_bwd_kernel<at::BFloat16><<<blocks, 256, 0, stream>>>(
            dy_c.data_ptr<at::BFloat16>(), g_c.data_ptr<at::BFloat16>(), u_c.data_ptr<at::BFloat16>(),
            sg_c.data_ptr<float>(), su_c.data_ptr<float>(), sd_c.data_ptr<float>(),
            dg.data_ptr<at::BFloat16>(), du.data_ptr<at::BFloat16>(), N);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dg, du};
}

// ============================================================================
// 6. Preconditioner Gate: softplus(p_raw).clamp(max=precond_max) * grad_h
// ============================================================================

__global__ void precond_gate_fwd_f4_kernel(
    const float4* __restrict__ p_raw, const float4* __restrict__ grad_h,
    float4* __restrict__ out, int64_t N4, float pmax
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= N4) return;
    float4 pr = p_raw[idx], gh = grad_h[idx];
    out[idx] = make_float4(
        fminf(fast_softplus(pr.x), pmax) * gh.x,
        fminf(fast_softplus(pr.y), pmax) * gh.y,
        fminf(fast_softplus(pr.z), pmax) * gh.z,
        fminf(fast_softplus(pr.w), pmax) * gh.w);
}

__global__ void precond_gate_bwd_f4_kernel(
    const float4* __restrict__ dout, const float4* __restrict__ p_raw, const float4* __restrict__ grad_h,
    float4* __restrict__ dp_raw, float4* __restrict__ dgrad_h, int64_t N4, float pmax
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= N4) return;
    float4 dy = dout[idx], pr = p_raw[idx], gh = grad_h[idx];
    auto comp = [&](float d, float p_r, float g, float& dp_o, float& dg_o) {
        float sp = fast_softplus(p_r);
        dg_o = d * fminf(sp, pmax);
        dp_o = (sp < pmax) ? (d * g * fast_sigmoid(p_r)) : 0.0f;
    };
    float4 dpo, dgo;
    comp(dy.x, pr.x, gh.x, dpo.x, dgo.x);
    comp(dy.y, pr.y, gh.y, dpo.y, dgo.y);
    comp(dy.z, pr.z, gh.z, dpo.z, dgo.z);
    comp(dy.w, pr.w, gh.w, dpo.w, dgo.w);
    dp_raw[idx] = dpo;
    dgrad_h[idx] = dgo;
}

template <typename T>
__global__ void precond_gate_fwd_kernel(
    const T* __restrict__ p_raw, const T* __restrict__ grad_h,
    T* __restrict__ out, int64_t N, float pmax
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    float sp = fast_softplus(to_float(p_raw[idx]));
    float p = fminf(sp, pmax);
    out[idx] = from_float<T>(p * to_float(grad_h[idx]));
}

template <typename T>
__global__ void precond_gate_bwd_kernel(
    const T* __restrict__ dout, const T* __restrict__ p_raw, const T* __restrict__ grad_h,
    T* __restrict__ dp_raw, T* __restrict__ dgrad_h, int64_t N, float pmax
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    float pr = to_float(p_raw[idx]);
    float gh = to_float(grad_h[idx]);
    float dy = to_float(dout[idx]);
    float sp = fast_softplus(pr);
    float p = fminf(sp, pmax);
    dgrad_h[idx] = from_float<T>(dy * p);
    float dp = (sp < pmax) ? (dy * gh * fast_sigmoid(pr)) : 0.0f;
    dp_raw[idx] = from_float<T>(dp);
}

torch::Tensor precond_gate_fwd_cuda(torch::Tensor p_raw, torch::Tensor grad_h, double precond_max) {
    c10::cuda::CUDAGuard guard(p_raw.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto p_c = p_raw.contiguous();
    auto g_c = grad_h.contiguous();
    auto out = torch::empty_like(g_c);
    int64_t N = g_c.numel();
    if (N == 0) return out;
    if (g_c.scalar_type() == at::kFloat) {
        if ((N & 3) == 0) {
            int64_t N4 = N >> 2;
            precond_gate_fwd_f4_kernel<<<static_cast<int>((N4 + 255) / 256), 256, 0, stream>>>(
                reinterpret_cast<const float4*>(p_c.data_ptr<float>()),
                reinterpret_cast<const float4*>(g_c.data_ptr<float>()),
                reinterpret_cast<float4*>(out.data_ptr<float>()), N4, static_cast<float>(precond_max));
        } else {
            int blocks = static_cast<int>((N + 255) / 256);
            precond_gate_fwd_kernel<float><<<blocks, 256, 0, stream>>>(
                p_c.data_ptr<float>(), g_c.data_ptr<float>(), out.data_ptr<float>(), N, static_cast<float>(precond_max));
        }
    } else {
        int blocks = static_cast<int>((N + 255) / 256);
        precond_gate_fwd_kernel<at::BFloat16><<<blocks, 256, 0, stream>>>(
            p_c.data_ptr<at::BFloat16>(), g_c.data_ptr<at::BFloat16>(), out.data_ptr<at::BFloat16>(), N, static_cast<float>(precond_max));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::vector<torch::Tensor> precond_gate_bwd_cuda(
    torch::Tensor dout, torch::Tensor p_raw, torch::Tensor grad_h, double precond_max
) {
    c10::cuda::CUDAGuard guard(p_raw.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto dy_c = dout.contiguous();
    auto p_c = p_raw.contiguous();
    auto g_c = grad_h.contiguous();
    auto dp = torch::empty_like(p_c);
    auto dg = torch::empty_like(g_c);
    int64_t N = g_c.numel();
    if (N == 0) return {dp, dg};
    if (g_c.scalar_type() == at::kFloat) {
        if ((N & 3) == 0) {
            int64_t N4 = N >> 2;
            precond_gate_bwd_f4_kernel<<<static_cast<int>((N4 + 255) / 256), 256, 0, stream>>>(
                reinterpret_cast<const float4*>(dy_c.data_ptr<float>()),
                reinterpret_cast<const float4*>(p_c.data_ptr<float>()),
                reinterpret_cast<const float4*>(g_c.data_ptr<float>()),
                reinterpret_cast<float4*>(dp.data_ptr<float>()),
                reinterpret_cast<float4*>(dg.data_ptr<float>()), N4, static_cast<float>(precond_max));
        } else {
            int blocks = static_cast<int>((N + 255) / 256);
            precond_gate_bwd_kernel<float><<<blocks, 256, 0, stream>>>(
                dy_c.data_ptr<float>(), p_c.data_ptr<float>(), g_c.data_ptr<float>(),
                dp.data_ptr<float>(), dg.data_ptr<float>(), N, static_cast<float>(precond_max));
        }
    } else {
        int blocks = static_cast<int>((N + 255) / 256);
        precond_gate_bwd_kernel<at::BFloat16><<<blocks, 256, 0, stream>>>(
            dy_c.data_ptr<at::BFloat16>(), p_c.data_ptr<at::BFloat16>(), g_c.data_ptr<at::BFloat16>(),
            dp.data_ptr<at::BFloat16>(), dg.data_ptr<at::BFloat16>(), N, static_cast<float>(precond_max));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dp, dg};
}

// ============================================================================
// 7. Riemannian Tangent Projection + Bounded Step + Unit RMS Retraction
// ============================================================================

template <typename T>
__global__ void tangent_sphere_step_fwd_kernel(
    const T* __restrict__ h,
    const T* __restrict__ g_step,
    const float* __restrict__ log_eta_ptr,
    T* __restrict__ h_next,
    int N, int D, float grad_norm_eps, float eps, float sign
) {
    int row = blockIdx.x;
    if (row >= N) return;
    int tid = threadIdx.x;
    __shared__ float red[8];

    const T* hr = h + static_cast<int64_t>(row) * D;
    const T* gr = g_step + static_cast<int64_t>(row) * D;
    T* yr = h_next + static_cast<int64_t>(row) * D;

    float inv_D = 1.0f / static_cast<float>(D);
    float eta = fast_softplus(log_eta_ptr[0]);

    if (D <= 512) {
        float h0 = (tid < D) ? to_float(hr[tid]) : 0.0f;
        float g0 = (tid < D) ? to_float(gr[tid]) : 0.0f;
        float h1 = (tid + 256 < D) ? to_float(hr[tid + 256]) : 0.0f;
        float g1 = (tid + 256 < D) ? to_float(gr[tid + 256]) : 0.0f;

        float m = block_sum_256(g0 * h0 + g1 * h1, red) * inv_D;
        float gt0 = (tid < D) ? (g0 - m * h0) : 0.0f;
        float gt1 = (tid + 256 < D) ? (g1 - m * h1) : 0.0f;

        float rg = sqrtf(block_sum_256(gt0 * gt0 + gt1 * gt1, red) * inv_D);
        float s = sign * eta / (rg + grad_norm_eps);

        float u0 = (tid < D) ? (h0 + s * gt0) : 0.0f;
        float u1 = (tid + 256 < D) ? (h1 + s * gt1) : 0.0f;
        float inv_r = rsqrtf(block_sum_256(u0 * u0 + u1 * u1, red) * inv_D + eps);

        if (tid < D) yr[tid] = from_float<T>(u0 * inv_r);
        if (tid + 256 < D) yr[tid + 256] = from_float<T>(u1 * inv_r);
    } else {
        float dot_gh = 0.0f;
        for (int d = tid; d < D; d += 256) dot_gh = fmaf(to_float(gr[d]), to_float(hr[d]), dot_gh);
        float m = block_sum_256(dot_gh, red) * inv_D;

        float gt_ss = 0.0f;
        for (int d = tid; d < D; d += 256) {
            float gt = to_float(gr[d]) - m * to_float(hr[d]);
            gt_ss = fmaf(gt, gt, gt_ss);
        }
        float rg = sqrtf(block_sum_256(gt_ss, red) * inv_D);
        float s = sign * eta / (rg + grad_norm_eps);

        float u_ss = 0.0f;
        for (int d = tid; d < D; d += 256) {
            float hv = to_float(hr[d]);
            float u = hv + s * (to_float(gr[d]) - m * hv);
            u_ss = fmaf(u, u, u_ss);
        }
        float inv_r = rsqrtf(block_sum_256(u_ss, red) * inv_D + eps);
        for (int d = tid; d < D; d += 256) {
            float hv = to_float(hr[d]);
            float u = hv + s * (to_float(gr[d]) - m * hv);
            yr[d] = from_float<T>(u * inv_r);
        }
    }
}

template <typename T>
__global__ void tangent_sphere_step_bwd_kernel(
    const T* __restrict__ dy,
    const T* __restrict__ h,
    const T* __restrict__ g_step,
    const float* __restrict__ log_eta_ptr,
    T* __restrict__ dh,
    T* __restrict__ dg_step,
    float* __restrict__ d_eta_tok,
    int N, int D, float grad_norm_eps, float eps, float sign
) {
    int row = blockIdx.x;
    if (row >= N) return;
    int tid = threadIdx.x;
    __shared__ float red[8];

    const T* dyr = dy + static_cast<int64_t>(row) * D;
    const T* hr  = h + static_cast<int64_t>(row) * D;
    const T* gr  = g_step + static_cast<int64_t>(row) * D;
    T* dhr = dh + static_cast<int64_t>(row) * D;
    T* dgr = dg_step + static_cast<int64_t>(row) * D;

    float inv_D = 1.0f / static_cast<float>(D);
    float eta = fast_softplus(log_eta_ptr[0]);

    if (D <= 512) {
        float h0  = (tid < D) ? to_float(hr[tid]) : 0.0f;
        float g0  = (tid < D) ? to_float(gr[tid]) : 0.0f;
        float dy0 = (tid < D) ? to_float(dyr[tid]) : 0.0f;
        float h1  = (tid + 256 < D) ? to_float(hr[tid + 256]) : 0.0f;
        float g1  = (tid + 256 < D) ? to_float(gr[tid + 256]) : 0.0f;
        float dy1 = (tid + 256 < D) ? to_float(dyr[tid + 256]) : 0.0f;

        float m = block_sum_256(g0 * h0 + g1 * h1, red) * inv_D;
        float gt0 = (tid < D) ? (g0 - m * h0) : 0.0f;
        float gt1 = (tid + 256 < D) ? (g1 - m * h1) : 0.0f;

        float rg = sqrtf(block_sum_256(gt0 * gt0 + gt1 * gt1, red) * inv_D);
        float denom = rg + grad_norm_eps;
        float s = sign * eta / denom;

        float u0 = (tid < D) ? (h0 + s * gt0) : 0.0f;
        float u1 = (tid + 256 < D) ? (h1 + s * gt1) : 0.0f;
        float inv_r = rsqrtf(block_sum_256(u0 * u0 + u1 * u1, red) * inv_D + eps);
        float y0 = u0 * inv_r;
        float y1 = u1 * inv_r;

        float m_dyy = block_sum_256(dy0 * y0 + dy1 * y1, red) * inv_D;
        float du0 = (tid < D) ? (inv_r * (dy0 - y0 * m_dyy)) : 0.0f;
        float du1 = (tid + 256 < D) ? (inv_r * (dy1 - y1 * m_dyy)) : 0.0f;

        float d_s = block_sum_256(du0 * gt0 + du1 * gt1, red);
        if (tid == 0) {
            d_eta_tok[row] = d_s * (sign / denom);
        }
        float rg_coeff = (rg > 1e-12f) ? (-(d_s * (s / denom)) * inv_D / rg) : 0.0f;
        float dgt0 = (tid < D) ? (s * du0 + rg_coeff * gt0) : 0.0f;
        float dgt1 = (tid + 256 < D) ? (s * du1 + rg_coeff * gt1) : 0.0f;

        float c_proj = block_sum_256(dgt0 * h0 + dgt1 * h1, red) * inv_D;
        if (tid < D) {
            dgr[tid] = from_float<T>(dgt0 - c_proj * h0);
            dhr[tid] = from_float<T>(du0 - m * dgt0 - c_proj * g0);
        }
        if (tid + 256 < D) {
            dgr[tid + 256] = from_float<T>(dgt1 - c_proj * h1);
            dhr[tid + 256] = from_float<T>(du1 - m * dgt1 - c_proj * g1);
        }
    } else {
        float dot_gh = 0.0f;
        for (int d = tid; d < D; d += 256) dot_gh = fmaf(to_float(gr[d]), to_float(hr[d]), dot_gh);
        float m = block_sum_256(dot_gh, red) * inv_D;

        float gt_ss = 0.0f;
        for (int d = tid; d < D; d += 256) {
            float gt = to_float(gr[d]) - m * to_float(hr[d]);
            gt_ss = fmaf(gt, gt, gt_ss);
        }
        float rg = sqrtf(block_sum_256(gt_ss, red) * inv_D);
        float denom = rg + grad_norm_eps;
        float s = sign * eta / denom;

        float u_ss = 0.0f;
        for (int d = tid; d < D; d += 256) {
            float hv = to_float(hr[d]);
            float u = hv + s * (to_float(gr[d]) - m * hv);
            u_ss = fmaf(u, u, u_ss);
        }
        float inv_r = rsqrtf(block_sum_256(u_ss, red) * inv_D + eps);

        float dot_dyy = 0.0f;
        for (int d = tid; d < D; d += 256) {
            float hv = to_float(hr[d]);
            float u = hv + s * (to_float(gr[d]) - m * hv);
            dot_dyy = fmaf(to_float(dyr[d]), u * inv_r, dot_dyy);
        }
        float m_dyy = block_sum_256(dot_dyy, red) * inv_D;

        float d_s_part = 0.0f;
        for (int d = tid; d < D; d += 256) {
            float hv = to_float(hr[d]);
            float gt = to_float(gr[d]) - m * hv;
            float y = (hv + s * gt) * inv_r;
            float du = inv_r * (to_float(dyr[d]) - y * m_dyy);
            d_s_part = fmaf(du, gt, d_s_part);
        }
        float d_s = block_sum_256(d_s_part, red);
        if (tid == 0) d_eta_tok[row] = d_s * (sign / denom);

        float rg_coeff = (rg > 1e-12f) ? (-(d_s * (s / denom)) * inv_D / rg) : 0.0f;
        float c_part = 0.0f;
        for (int d = tid; d < D; d += 256) {
            float hv = to_float(hr[d]);
            float gt = to_float(gr[d]) - m * hv;
            float y = (hv + s * gt) * inv_r;
            float du = inv_r * (to_float(dyr[d]) - y * m_dyy);
            float dgt = s * du + rg_coeff * gt;
            c_part = fmaf(dgt, hv, c_part);
        }
        float c_proj = block_sum_256(c_part, red) * inv_D;

        for (int d = tid; d < D; d += 256) {
            float hv = to_float(hr[d]);
            float gv = to_float(gr[d]);
            float gt = gv - m * hv;
            float y = (hv + s * gt) * inv_r;
            float du = inv_r * (to_float(dyr[d]) - y * m_dyy);
            float dgt = s * du + rg_coeff * gt;
            dgr[d] = from_float<T>(dgt - c_proj * hv);
            dhr[d] = from_float<T>(du - m * dgt - c_proj * gv);
        }
    }
}

template <typename E_T>
__global__ void reduce_log_eta_grad_kernel(
    const float* __restrict__ d_eta_tok,
    const float* __restrict__ log_eta_ptr,
    E_T* __restrict__ d_log_eta_out,
    int N
) {
    __shared__ float red[8];
    float acc = 0.0f;
    for (int i = threadIdx.x; i < N; i += 256) acc += d_eta_tok[i];
    float tot = block_sum_256(acc, red);
    if (threadIdx.x == 0) {
        d_log_eta_out[0] = from_float<E_T>(tot * fast_sigmoid(log_eta_ptr[0]));
    }
}

torch::Tensor tangent_sphere_step_fwd_cuda(
    torch::Tensor h, torch::Tensor g_step, torch::Tensor log_eta_scalar,
    double grad_norm_eps, double eps, double sign
) {
    c10::cuda::CUDAGuard guard(h.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto h_c = h.contiguous();
    auto g_c = g_step.contiguous();
    auto le_c = log_eta_scalar.to(at::kFloat).contiguous();
    auto out = torch::empty_like(h_c);
    int D = static_cast<int>(h_c.size(-1));
    int N = static_cast<int>(h_c.numel() / D);
    if (N == 0) return out;

    if (h_c.scalar_type() == at::kFloat) {
        tangent_sphere_step_fwd_kernel<float><<<N, 256, 0, stream>>>(
            h_c.data_ptr<float>(), g_c.data_ptr<float>(), le_c.data_ptr<float>(),
            out.data_ptr<float>(), N, D,
            static_cast<float>(grad_norm_eps), static_cast<float>(eps), static_cast<float>(sign));
    } else {
        tangent_sphere_step_fwd_kernel<at::BFloat16><<<N, 256, 0, stream>>>(
            h_c.data_ptr<at::BFloat16>(), g_c.data_ptr<at::BFloat16>(), le_c.data_ptr<float>(),
            out.data_ptr<at::BFloat16>(), N, D,
            static_cast<float>(grad_norm_eps), static_cast<float>(eps), static_cast<float>(sign));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::vector<torch::Tensor> tangent_sphere_step_bwd_cuda(
    torch::Tensor dy, torch::Tensor h, torch::Tensor g_step, torch::Tensor log_eta_scalar,
    double grad_norm_eps, double eps, double sign
) {
    c10::cuda::CUDAGuard guard(h.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto dy_c = dy.contiguous();
    auto h_c = h.contiguous();
    auto g_c = g_step.contiguous();
    auto le_f = log_eta_scalar.to(at::kFloat).contiguous();
    auto dh = torch::empty_like(h_c);
    auto dg = torch::empty_like(g_c);
    auto d_le = torch::empty_like(log_eta_scalar);

    int D = static_cast<int>(h_c.size(-1));
    int N = static_cast<int>(h_c.numel() / D);
    if (N == 0) {
        d_le.zero_();
        return {dh, dg, d_le};
    }

    auto d_eta_tok = torch::empty({N}, torch::TensorOptions().dtype(at::kFloat).device(h.device()));
    if (h_c.scalar_type() == at::kFloat) {
        tangent_sphere_step_bwd_kernel<float><<<N, 256, 0, stream>>>(
            dy_c.data_ptr<float>(), h_c.data_ptr<float>(), g_c.data_ptr<float>(), le_f.data_ptr<float>(),
            dh.data_ptr<float>(), dg.data_ptr<float>(), d_eta_tok.data_ptr<float>(),
            N, D, static_cast<float>(grad_norm_eps), static_cast<float>(eps), static_cast<float>(sign));
    } else {
        tangent_sphere_step_bwd_kernel<at::BFloat16><<<N, 256, 0, stream>>>(
            dy_c.data_ptr<at::BFloat16>(), h_c.data_ptr<at::BFloat16>(), g_c.data_ptr<at::BFloat16>(), le_f.data_ptr<float>(),
            dh.data_ptr<at::BFloat16>(), dg.data_ptr<at::BFloat16>(), d_eta_tok.data_ptr<float>(),
            N, D, static_cast<float>(grad_norm_eps), static_cast<float>(eps), static_cast<float>(sign));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    if (d_le.scalar_type() == at::kFloat) {
        reduce_log_eta_grad_kernel<float><<<1, 256, 0, stream>>>(
            d_eta_tok.data_ptr<float>(), le_f.data_ptr<float>(), d_le.data_ptr<float>(), N);
    } else {
        reduce_log_eta_grad_kernel<at::BFloat16><<<1, 256, 0, stream>>>(
            d_eta_tok.data_ptr<float>(), le_f.data_ptr<float>(), d_le.data_ptr<at::BFloat16>(), N);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dh, dg, d_le};
}

// ============================================================================
// 8. Fused 4-Lane Readout Pool (lanes [N, K, D] -> p [N, D])
// ============================================================================

template <typename T, typename W_T>
__global__ void lane_pool_fwd_kernel(
    const T* __restrict__ lanes,
    const W_T* __restrict__ w_ro,
    const W_T* __restrict__ b_ro,
    T* __restrict__ out,
    int N, int K, int D, float eps
) {
    int n = blockIdx.x;
    if (n >= N) return;
    int tid = threadIdx.x;
    __shared__ float red[8];
    __shared__ float w_sm[16];  // supports K <= 16

    const T* l_row = lanes + static_cast<int64_t>(n) * K * D;
    float inv_D = 1.0f / static_cast<float>(D);

    for (int k = 0; k < K; ++k) {
        const T* lk = l_row + static_cast<int64_t>(k) * D;
        const W_T* wk = w_ro + static_cast<int64_t>(k) * D;
        float ss = 0.0f, dot = 0.0f;
        for (int d = tid; d < D; d += 256) {
            float v = to_float(lk[d]);
            ss = fmaf(v, v, ss);
            dot = fmaf(v, to_float(wk[d]), dot);
        }
        float r = rsqrtf(block_sum_256(ss, red) * inv_D + eps);
        float sc = block_sum_256(dot, red) * r + to_float(b_ro[k]);
        if (tid == 0) w_sm[k] = sc;
        __syncthreads();
    }

    if (tid == 0) {
        float mx = w_sm[0];
        for (int k = 1; k < K; ++k) mx = fmaxf(mx, w_sm[k]);
        float sm = 0.0f;
        for (int k = 0; k < K; ++k) {
            w_sm[k] = expf(w_sm[k] - mx);
            sm += w_sm[k];
        }
        float inv_sm = 1.0f / sm;
        for (int k = 0; k < K; ++k) w_sm[k] *= inv_sm;
    }
    __syncthreads();

    T* y_row = out + static_cast<int64_t>(n) * D;
    for (int d = tid; d < D; d += 256) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
            acc = fmaf(to_float(l_row[static_cast<int64_t>(k) * D + d]), w_sm[k], acc);
        }
        y_row[d] = from_float<T>(acc);
    }
}

template <typename T, typename W_T>
__global__ void lane_pool_bwd_kernel(
    const T* __restrict__ dy,
    const T* __restrict__ lanes,
    const W_T* __restrict__ w_ro,
    const W_T* __restrict__ b_ro,
    T* __restrict__ d_lanes,
    float* __restrict__ part_dw,
    float* __restrict__ part_db,
    int N, int K, int D, float eps
) {
    int bid = blockIdx.x;
    int grid = gridDim.x;
    int tid = threadIdx.x;
    __shared__ float red[8];
    __shared__ float r_sm[16];
    __shared__ float p_sm[16];
    __shared__ float ds_sm[16];

    float* dw_blk = part_dw + static_cast<int64_t>(bid) * K * D;
    float* db_blk = part_db + static_cast<int64_t>(bid) * K;
    for (int idx = tid; idx < K * D; idx += 256) dw_blk[idx] = 0.0f;
    if (tid < K) db_blk[tid] = 0.0f;

    float inv_D = 1.0f / static_cast<float>(D);

    for (int n = bid; n < N; n += grid) {
        const T* l_row = lanes + static_cast<int64_t>(n) * K * D;
        const T* dy_row = dy + static_cast<int64_t>(n) * D;
        T* dl_row = d_lanes + static_cast<int64_t>(n) * K * D;

        for (int k = 0; k < K; ++k) {
            const T* lk = l_row + static_cast<int64_t>(k) * D;
            const W_T* wk = w_ro + static_cast<int64_t>(k) * D;
            float ss = 0.0f, dot = 0.0f, dyl = 0.0f;
            for (int d = tid; d < D; d += 256) {
                float v = to_float(lk[d]);
                ss = fmaf(v, v, ss);
                dot = fmaf(v, to_float(wk[d]), dot);
                dyl = fmaf(to_float(dy_row[d]), v, dyl);
            }
            float r = rsqrtf(block_sum_256(ss, red) * inv_D + eps);
            float sc = block_sum_256(dot, red) * r + to_float(b_ro[k]);
            float dp_k = block_sum_256(dyl, red);
            if (tid == 0) {
                r_sm[k] = r;
                p_sm[k] = sc;
                ds_sm[k] = dp_k;
            }
            __syncthreads();
        }

        if (tid == 0) {
            float mx = p_sm[0];
            for (int k = 1; k < K; ++k) mx = fmaxf(mx, p_sm[k]);
            float sm = 0.0f;
            for (int k = 0; k < K; ++k) {
                p_sm[k] = expf(p_sm[k] - mx);
                sm += p_sm[k];
            }
            float inv_sm = 1.0f / sm;
            for (int k = 0; k < K; ++k) p_sm[k] *= inv_sm;

            float pdp = 0.0f;
            for (int k = 0; k < K; ++k) pdp += p_sm[k] * ds_sm[k];
            for (int k = 0; k < K; ++k) {
                ds_sm[k] = p_sm[k] * (ds_sm[k] - pdp);
                db_blk[k] += ds_sm[k];
            }
        }
        __syncthreads();

        for (int k = 0; k < K; ++k) {
            const T* lk = l_row + static_cast<int64_t>(k) * D;
            const W_T* wk = w_ro + static_cast<int64_t>(k) * D;
            T* dlk = dl_row + static_cast<int64_t>(k) * D;
            float* dwk = dw_blk + static_cast<int64_t>(k) * D;
            float r = r_sm[k];
            float ds = ds_sm[k];
            float pk = p_sm[k];

            float dot_wl = 0.0f;
            for (int d = tid; d < D; d += 256) {
                dot_wl = fmaf(to_float(wk[d]), to_float(lk[d]), dot_wl);
            }
            float coeff = r * r * (block_sum_256(dot_wl, red) * inv_D);
            for (int d = tid; d < D; d += 256) {
                float lv = to_float(lk[d]);
                float wv = to_float(wk[d]);
                float dl_score = ds * r * (wv - lv * coeff);
                dlk[d] = from_float<T>(pk * to_float(dy_row[d]) + dl_score);
                dwk[d] += ds * lv * r;
            }
        }
    }
}

torch::Tensor lane_pool_fwd_cuda(
    torch::Tensor lanes, torch::Tensor w_ro, torch::Tensor b_ro, double eps
) {
    c10::cuda::CUDAGuard guard(lanes.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto l_c = lanes.contiguous();
    auto w_c = w_ro.contiguous();
    auto b_c = b_ro.contiguous();

    int K = static_cast<int>(l_c.size(-2));
    int D = static_cast<int>(l_c.size(-1));
    int N = static_cast<int>(l_c.numel() / (K * D));
    TORCH_CHECK(K <= 16, "lane_pool supports K <= 16");

    std::vector<int64_t> out_shape(l_c.sizes().begin(), l_c.sizes().end() - 2);
    out_shape.push_back(D);
    auto out = torch::empty(out_shape, l_c.options());
    if (N == 0) return out;

    if (l_c.scalar_type() == at::kFloat) {
        if (w_c.scalar_type() == at::kFloat) {
            lane_pool_fwd_kernel<float, float><<<N, 256, 0, stream>>>(
                l_c.data_ptr<float>(), w_c.data_ptr<float>(), b_c.data_ptr<float>(),
                out.data_ptr<float>(), N, K, D, static_cast<float>(eps));
        } else {
            lane_pool_fwd_kernel<float, at::BFloat16><<<N, 256, 0, stream>>>(
                l_c.data_ptr<float>(), w_c.data_ptr<at::BFloat16>(), b_c.data_ptr<at::BFloat16>(),
                out.data_ptr<float>(), N, K, D, static_cast<float>(eps));
        }
    } else {
        if (w_c.scalar_type() == at::kFloat) {
            lane_pool_fwd_kernel<at::BFloat16, float><<<N, 256, 0, stream>>>(
                l_c.data_ptr<at::BFloat16>(), w_c.data_ptr<float>(), b_c.data_ptr<float>(),
                out.data_ptr<at::BFloat16>(), N, K, D, static_cast<float>(eps));
        } else {
            lane_pool_fwd_kernel<at::BFloat16, at::BFloat16><<<N, 256, 0, stream>>>(
                l_c.data_ptr<at::BFloat16>(), w_c.data_ptr<at::BFloat16>(), b_c.data_ptr<at::BFloat16>(),
                out.data_ptr<at::BFloat16>(), N, K, D, static_cast<float>(eps));
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::vector<torch::Tensor> lane_pool_bwd_cuda(
    torch::Tensor dy, torch::Tensor lanes, torch::Tensor w_ro, torch::Tensor b_ro, double eps
) {
    c10::cuda::CUDAGuard guard(lanes.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto dy_c = dy.contiguous();
    auto l_c = lanes.contiguous();
    auto w_c = w_ro.contiguous();
    auto b_c = b_ro.contiguous();

    int K = static_cast<int>(l_c.size(-2));
    int D = static_cast<int>(l_c.size(-1));
    int N = static_cast<int>(l_c.numel() / (K * D));

    auto dl = torch::empty_like(l_c);
    auto dw = torch::empty_like(w_c);
    auto db = torch::empty_like(b_c);
    if (N == 0) {
        dw.zero_();
        db.zero_();
        return {dl, dw, db};
    }

    int G = std::min(N, 128);
    auto f32_opts = torch::TensorOptions().dtype(at::kFloat).device(lanes.device());
    auto part_dw = torch::empty({G, K * D}, f32_opts);
    auto part_db = torch::empty({G, K}, f32_opts);

    if (l_c.scalar_type() == at::kFloat) {
        if (w_c.scalar_type() == at::kFloat) {
            lane_pool_bwd_kernel<float, float><<<G, 256, 0, stream>>>(
                dy_c.data_ptr<float>(), l_c.data_ptr<float>(), w_c.data_ptr<float>(), b_c.data_ptr<float>(),
                dl.data_ptr<float>(), part_dw.data_ptr<float>(), part_db.data_ptr<float>(),
                N, K, D, static_cast<float>(eps));
        } else {
            lane_pool_bwd_kernel<float, at::BFloat16><<<G, 256, 0, stream>>>(
                dy_c.data_ptr<float>(), l_c.data_ptr<float>(), w_c.data_ptr<at::BFloat16>(), b_c.data_ptr<at::BFloat16>(),
                dl.data_ptr<float>(), part_dw.data_ptr<float>(), part_db.data_ptr<float>(),
                N, K, D, static_cast<float>(eps));
        }
    } else {
        if (w_c.scalar_type() == at::kFloat) {
            lane_pool_bwd_kernel<at::BFloat16, float><<<G, 256, 0, stream>>>(
                dy_c.data_ptr<at::BFloat16>(), l_c.data_ptr<at::BFloat16>(), w_c.data_ptr<float>(), b_c.data_ptr<float>(),
                dl.data_ptr<at::BFloat16>(), part_dw.data_ptr<float>(), part_db.data_ptr<float>(),
                N, K, D, static_cast<float>(eps));
        } else {
            lane_pool_bwd_kernel<at::BFloat16, at::BFloat16><<<G, 256, 0, stream>>>(
                dy_c.data_ptr<at::BFloat16>(), l_c.data_ptr<at::BFloat16>(), w_c.data_ptr<at::BFloat16>(), b_c.data_ptr<at::BFloat16>(),
                dl.data_ptr<at::BFloat16>(), part_dw.data_ptr<float>(), part_db.data_ptr<float>(),
                N, K, D, static_cast<float>(eps));
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    auto dw_flat = dw.view({K * D});
    launch_reduce_2d(part_dw, dw_flat, stream);
    launch_reduce_2d(part_db, db, stream);
    return {dl, dw, db};
}

// ============================================================================
// 9. Fused Post-Anchor Blend + Exit Boundary + Coda RMSNorm
// ============================================================================

template <typename T, typename W_T>
__global__ void anchor_exit_norm_fwd_kernel(
    const T* __restrict__ gate_raw,
    const T* __restrict__ p_warm,
    const T* __restrict__ h_sync,
    const W_T* __restrict__ coda_norm_w,
    T* __restrict__ x_exit,
    T* __restrict__ zc,
    int N, int D, bool exit_normalize, float exit_alpha, float eps
) {
    int row = blockIdx.x;
    if (row >= N) return;
    int tid = threadIdx.x;
    __shared__ float red[8];
    float inv_D = 1.0f / static_cast<float>(D);

    const T* gr = gate_raw + static_cast<int64_t>(row) * D;
    const T* pr = p_warm + static_cast<int64_t>(row) * D;
    const T* hr = h_sync + static_cast<int64_t>(row) * D;
    T* xr = x_exit + static_cast<int64_t>(row) * D;
    T* zr = zc + static_cast<int64_t>(row) * D;

    if (D <= 512) {
        float g0 = (tid < D) ? fast_sigmoid(to_float(gr[tid])) : 0.0f;
        float p0 = (tid < D) ? to_float(pr[tid]) : 0.0f;
        float h0 = (tid < D) ? to_float(hr[tid]) : 0.0f;
        float hb0 = (tid < D) ? (p0 + g0 * (h0 - p0)) : 0.0f;

        float g1 = (tid + 256 < D) ? fast_sigmoid(to_float(gr[tid + 256])) : 0.0f;
        float p1 = (tid + 256 < D) ? to_float(pr[tid + 256]) : 0.0f;
        float h1 = (tid + 256 < D) ? to_float(hr[tid + 256]) : 0.0f;
        float hb1 = (tid + 256 < D) ? (p1 + g1 * (h1 - p1)) : 0.0f;

        float r_hb = exit_normalize ? rsqrtf(block_sum_256(hb0 * hb0 + hb1 * hb1, red) * inv_D + eps) : 1.0f;
        float r_hs = (exit_alpha != 0.0f) ? rsqrtf(block_sum_256(h0 * h0 + h1 * h1, red) * inv_D + eps) : 0.0f;

        float x0 = (tid < D) ? (hb0 * r_hb + exit_alpha * (h0 * r_hs)) : 0.0f;
        float x1 = (tid + 256 < D) ? (hb1 * r_hb + exit_alpha * (h1 * r_hs)) : 0.0f;

        float r_x = rsqrtf(block_sum_256(x0 * x0 + x1 * x1, red) * inv_D + eps);
        if (tid < D) {
            xr[tid] = from_float<T>(x0);
            zr[tid] = from_float<T>(x0 * r_x * to_float(coda_norm_w[tid]));
        }
        if (tid + 256 < D) {
            xr[tid + 256] = from_float<T>(x1);
            zr[tid + 256] = from_float<T>(x1 * r_x * to_float(coda_norm_w[tid + 256]));
        }
    } else {
        float hb_ss = 0.0f, hs_ss = 0.0f;
        for (int d = tid; d < D; d += 256) {
            float gv = fast_sigmoid(to_float(gr[d]));
            float pv = to_float(pr[d]);
            float hv = to_float(hr[d]);
            float hb = pv + gv * (hv - pv);
            hb_ss = fmaf(hb, hb, hb_ss);
            hs_ss = fmaf(hv, hv, hs_ss);
        }
        float r_hb = exit_normalize ? rsqrtf(block_sum_256(hb_ss, red) * inv_D + eps) : 1.0f;
        float r_hs = (exit_alpha != 0.0f) ? rsqrtf(block_sum_256(hs_ss, red) * inv_D + eps) : 0.0f;

        float x_ss = 0.0f;
        for (int d = tid; d < D; d += 256) {
            float gv = fast_sigmoid(to_float(gr[d]));
            float pv = to_float(pr[d]);
            float hv = to_float(hr[d]);
            float xv = (pv + gv * (hv - pv)) * r_hb + exit_alpha * (hv * r_hs);
            xr[d] = from_float<T>(xv);
            x_ss = fmaf(xv, xv, x_ss);
        }
        float r_x = rsqrtf(block_sum_256(x_ss, red) * inv_D + eps);
        for (int d = tid; d < D; d += 256) {
            zr[d] = from_float<T>(to_float(xr[d]) * r_x * to_float(coda_norm_w[d]));
        }
    }
}

template <typename T, typename W_T>
__global__ void anchor_exit_norm_bwd_kernel(
    const T* __restrict__ dx_exit,
    const T* __restrict__ dzc,
    const T* __restrict__ gate_raw,
    const T* __restrict__ p_warm,
    const T* __restrict__ h_sync,
    const W_T* __restrict__ coda_norm_w,
    T* __restrict__ d_gate_raw,
    T* __restrict__ d_p_warm,
    T* __restrict__ d_h_sync,
    float* __restrict__ part_dw,
    int N, int D, bool exit_normalize, float exit_alpha, float eps
) {
    int bid = blockIdx.x;
    int grid = gridDim.x;
    int tid = threadIdx.x;
    __shared__ float red[8];
    float inv_D = 1.0f / static_cast<float>(D);

    float* dw_blk = part_dw + static_cast<int64_t>(bid) * D;
    for (int d = tid; d < D; d += 256) dw_blk[d] = 0.0f;

    for (int row = bid; row < N; row += grid) {
        const T* dxr = dx_exit + static_cast<int64_t>(row) * D;
        const T* dzr = dzc + static_cast<int64_t>(row) * D;
        const T* gr  = gate_raw + static_cast<int64_t>(row) * D;
        const T* pr  = p_warm + static_cast<int64_t>(row) * D;
        const T* hr  = h_sync + static_cast<int64_t>(row) * D;
        T* dgr = d_gate_raw + static_cast<int64_t>(row) * D;
        T* dpr = d_p_warm + static_cast<int64_t>(row) * D;
        T* dhr = d_h_sync + static_cast<int64_t>(row) * D;

        if (D <= 512) {
            float g0  = (tid < D) ? fast_sigmoid(to_float(gr[tid])) : 0.0f;
            float p0  = (tid < D) ? to_float(pr[tid]) : 0.0f;
            float h0  = (tid < D) ? to_float(hr[tid]) : 0.0f;
            float hb0 = (tid < D) ? (p0 + g0 * (h0 - p0)) : 0.0f;
            float w0  = (tid < D) ? to_float(coda_norm_w[tid]) : 0.0f;

            float g1  = (tid + 256 < D) ? fast_sigmoid(to_float(gr[tid + 256])) : 0.0f;
            float p1  = (tid + 256 < D) ? to_float(pr[tid + 256]) : 0.0f;
            float h1  = (tid + 256 < D) ? to_float(hr[tid + 256]) : 0.0f;
            float hb1 = (tid + 256 < D) ? (p1 + g1 * (h1 - p1)) : 0.0f;
            float w1  = (tid + 256 < D) ? to_float(coda_norm_w[tid + 256]) : 0.0f;

            float r_hb = exit_normalize ? rsqrtf(block_sum_256(hb0 * hb0 + hb1 * hb1, red) * inv_D + eps) : 1.0f;
            float r_hs = (exit_alpha != 0.0f) ? rsqrtf(block_sum_256(h0 * h0 + h1 * h1, red) * inv_D + eps) : 0.0f;

            float x0 = (tid < D) ? (hb0 * r_hb + exit_alpha * (h0 * r_hs)) : 0.0f;
            float x1 = (tid + 256 < D) ? (hb1 * r_hb + exit_alpha * (h1 * r_hs)) : 0.0f;
            float r_x = rsqrtf(block_sum_256(x0 * x0 + x1 * x1, red) * inv_D + eps);

            float dx0 = (tid < D) ? to_float(dxr[tid]) : 0.0f;
            float dz0 = (tid < D) ? to_float(dzr[tid]) : 0.0f;
            float dx1 = (tid + 256 < D) ? to_float(dxr[tid + 256]) : 0.0f;
            float dz1 = (tid + 256 < D) ? to_float(dzr[tid + 256]) : 0.0f;

            float gx0 = dz0 * w0;
            float gx1 = dz1 * w1;
            float c_x = r_x * r_x * (block_sum_256(gx0 * x0 + gx1 * x1, red) * inv_D);
            float dxt0 = (tid < D) ? (dx0 + r_x * (gx0 - x0 * c_x)) : 0.0f;
            float dxt1 = (tid + 256 < D) ? (dx1 + r_x * (gx1 - x1 * c_x)) : 0.0f;

            float c_hb = exit_normalize ? (r_hb * r_hb * (block_sum_256(dxt0 * hb0 + dxt1 * hb1, red) * inv_D)) : 0.0f;
            float dhb0 = exit_normalize ? (r_hb * (dxt0 - hb0 * c_hb)) : dxt0;
            float dhb1 = exit_normalize ? (r_hb * (dxt1 - hb1 * c_hb)) : dxt1;

            float c_hs = (exit_alpha != 0.0f) ? (r_hs * r_hs * (block_sum_256(dxt0 * h0 + dxt1 * h1, red) * inv_D)) : 0.0f;
            float dhs_s0 = (exit_alpha != 0.0f) ? (exit_alpha * r_hs * (dxt0 - h0 * c_hs)) : 0.0f;
            float dhs_s1 = (exit_alpha != 0.0f) ? (exit_alpha * r_hs * (dxt1 - h1 * c_hs)) : 0.0f;

            if (tid < D) {
                dw_blk[tid] += dz0 * x0 * r_x;
                dpr[tid] = from_float<T>(dhb0 * (1.0f - g0));
                dhr[tid] = from_float<T>(dhb0 * g0 + dhs_s0);
                dgr[tid] = from_float<T>(dhb0 * (h0 - p0) * g0 * (1.0f - g0));
            }
            if (tid + 256 < D) {
                dw_blk[tid + 256] += dz1 * x1 * r_x;
                dpr[tid + 256] = from_float<T>(dhb1 * (1.0f - g1));
                dhr[tid + 256] = from_float<T>(dhb1 * g1 + dhs_s1);
                dgr[tid + 256] = from_float<T>(dhb1 * (h1 - p1) * g1 * (1.0f - g1));
            }
        } else {
            float hb_ss = 0.0f, hs_ss = 0.0f;
            for (int d = tid; d < D; d += 256) {
                float gv = fast_sigmoid(to_float(gr[d]));
                float pv = to_float(pr[d]);
                float hv = to_float(hr[d]);
                float hb = pv + gv * (hv - pv);
                hb_ss = fmaf(hb, hb, hb_ss);
                hs_ss = fmaf(hv, hv, hs_ss);
            }
            float r_hb = exit_normalize ? rsqrtf(block_sum_256(hb_ss, red) * inv_D + eps) : 1.0f;
            float r_hs = (exit_alpha != 0.0f) ? rsqrtf(block_sum_256(hs_ss, red) * inv_D + eps) : 0.0f;

            float x_ss = 0.0f, gx_dot = 0.0f;
            for (int d = tid; d < D; d += 256) {
                float gv = fast_sigmoid(to_float(gr[d]));
                float pv = to_float(pr[d]);
                float hv = to_float(hr[d]);
                float xv = (pv + gv * (hv - pv)) * r_hb + exit_alpha * (hv * r_hs);
                x_ss = fmaf(xv, xv, x_ss);
                gx_dot = fmaf(to_float(dzr[d]) * to_float(coda_norm_w[d]), xv, gx_dot);
            }
            float r_x = rsqrtf(block_sum_256(x_ss, red) * inv_D + eps);
            float c_x = r_x * r_x * (block_sum_256(gx_dot, red) * inv_D);

            float dxt_hb = 0.0f, dxt_hs = 0.0f;
            for (int d = tid; d < D; d += 256) {
                float gv = fast_sigmoid(to_float(gr[d]));
                float pv = to_float(pr[d]);
                float hv = to_float(hr[d]);
                float hb = pv + gv * (hv - pv);
                float xv = hb * r_hb + exit_alpha * (hv * r_hs);
                float dxt = to_float(dxr[d]) + r_x * (to_float(dzr[d]) * to_float(coda_norm_w[d]) - xv * c_x);
                dxt_hb = fmaf(dxt, hb, dxt_hb);
                dxt_hs = fmaf(dxt, hv, dxt_hs);
            }
            float c_hb = exit_normalize ? (r_hb * r_hb * (block_sum_256(dxt_hb, red) * inv_D)) : 0.0f;
            float c_hs = (exit_alpha != 0.0f) ? (r_hs * r_hs * (block_sum_256(dxt_hs, red) * inv_D)) : 0.0f;

            for (int d = tid; d < D; d += 256) {
                float gv = fast_sigmoid(to_float(gr[d]));
                float pv = to_float(pr[d]);
                float hv = to_float(hr[d]);
                float hb = pv + gv * (hv - pv);
                float xv = hb * r_hb + exit_alpha * (hv * r_hs);
                float dzv = to_float(dzr[d]);
                float dxt = to_float(dxr[d]) + r_x * (dzv * to_float(coda_norm_w[d]) - xv * c_x);
                float dhb = exit_normalize ? (r_hb * (dxt - hb * c_hb)) : dxt;
                float dhs_s = (exit_alpha != 0.0f) ? (exit_alpha * r_hs * (dxt - hv * c_hs)) : 0.0f;
                dw_blk[d] += dzv * xv * r_x;
                dpr[d] = from_float<T>(dhb * (1.0f - gv));
                dhr[d] = from_float<T>(dhb * gv + dhs_s);
                dgr[d] = from_float<T>(dhb * (hv - pv) * gv * (1.0f - gv));
            }
        }
    }
}

std::vector<torch::Tensor> anchor_exit_norm_fwd_cuda(
    torch::Tensor gate_raw, torch::Tensor p_warm, torch::Tensor h_sync, torch::Tensor coda_norm_w,
    bool exit_normalize, double exit_alpha, double eps
) {
    c10::cuda::CUDAGuard guard(p_warm.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto g_c = gate_raw.to(p_warm.scalar_type()).contiguous();
    auto p_c = p_warm.contiguous();
    auto h_c = h_sync.to(p_warm.scalar_type()).contiguous();
    auto w_c = coda_norm_w.contiguous();
    auto x_exit = torch::empty_like(p_c);
    auto zc = torch::empty_like(p_c);

    int D = static_cast<int>(p_c.size(-1));
    int N = static_cast<int>(p_c.numel() / D);
    if (N == 0) return {x_exit, zc};

    if (p_c.scalar_type() == at::kFloat) {
        if (w_c.scalar_type() == at::kFloat) {
            anchor_exit_norm_fwd_kernel<float, float><<<N, 256, 0, stream>>>(
                g_c.data_ptr<float>(), p_c.data_ptr<float>(), h_c.data_ptr<float>(), w_c.data_ptr<float>(),
                x_exit.data_ptr<float>(), zc.data_ptr<float>(), N, D,
                exit_normalize, static_cast<float>(exit_alpha), static_cast<float>(eps));
        } else {
            anchor_exit_norm_fwd_kernel<float, at::BFloat16><<<N, 256, 0, stream>>>(
                g_c.data_ptr<float>(), p_c.data_ptr<float>(), h_c.data_ptr<float>(), w_c.data_ptr<at::BFloat16>(),
                x_exit.data_ptr<float>(), zc.data_ptr<float>(), N, D,
                exit_normalize, static_cast<float>(exit_alpha), static_cast<float>(eps));
        }
    } else {
        if (w_c.scalar_type() == at::kFloat) {
            anchor_exit_norm_fwd_kernel<at::BFloat16, float><<<N, 256, 0, stream>>>(
                g_c.data_ptr<at::BFloat16>(), p_c.data_ptr<at::BFloat16>(), h_c.data_ptr<at::BFloat16>(), w_c.data_ptr<float>(),
                x_exit.data_ptr<at::BFloat16>(), zc.data_ptr<at::BFloat16>(), N, D,
                exit_normalize, static_cast<float>(exit_alpha), static_cast<float>(eps));
        } else {
            anchor_exit_norm_fwd_kernel<at::BFloat16, at::BFloat16><<<N, 256, 0, stream>>>(
                g_c.data_ptr<at::BFloat16>(), p_c.data_ptr<at::BFloat16>(), h_c.data_ptr<at::BFloat16>(), w_c.data_ptr<at::BFloat16>(),
                x_exit.data_ptr<at::BFloat16>(), zc.data_ptr<at::BFloat16>(), N, D,
                exit_normalize, static_cast<float>(exit_alpha), static_cast<float>(eps));
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {x_exit, zc};
}

std::vector<torch::Tensor> anchor_exit_norm_bwd_cuda(
    torch::Tensor dx_exit, torch::Tensor dzc,
    torch::Tensor gate_raw, torch::Tensor p_warm, torch::Tensor h_sync, torch::Tensor coda_norm_w,
    bool exit_normalize, double exit_alpha, double eps
) {
    c10::cuda::CUDAGuard guard(p_warm.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto dx_c = dx_exit.to(p_warm.scalar_type()).contiguous();
    auto dz_c = dzc.to(p_warm.scalar_type()).contiguous();
    auto g_c = gate_raw.to(p_warm.scalar_type()).contiguous();
    auto p_c = p_warm.contiguous();
    auto h_c = h_sync.to(p_warm.scalar_type()).contiguous();
    auto w_c = coda_norm_w.contiguous();

    auto dg = torch::empty_like(p_c);
    auto dp = torch::empty_like(p_c);
    auto dh = torch::empty_like(p_c);
    auto dw = torch::empty_like(w_c);
    int D = static_cast<int>(p_c.size(-1));
    int N = static_cast<int>(p_c.numel() / D);
    if (N == 0) {
        dw.zero_();
        return {dg.to(gate_raw.scalar_type()), dp, dh.to(h_sync.scalar_type()), dw};
    }

    int G = std::min(N, 128);
    auto part_dw = torch::empty({G, D}, torch::TensorOptions().dtype(at::kFloat).device(p_warm.device()));

    if (p_c.scalar_type() == at::kFloat) {
        if (w_c.scalar_type() == at::kFloat) {
            anchor_exit_norm_bwd_kernel<float, float><<<G, 256, 0, stream>>>(
                dx_c.data_ptr<float>(), dz_c.data_ptr<float>(),
                g_c.data_ptr<float>(), p_c.data_ptr<float>(), h_c.data_ptr<float>(), w_c.data_ptr<float>(),
                dg.data_ptr<float>(), dp.data_ptr<float>(), dh.data_ptr<float>(), part_dw.data_ptr<float>(),
                N, D, exit_normalize, static_cast<float>(exit_alpha), static_cast<float>(eps));
        } else {
            anchor_exit_norm_bwd_kernel<float, at::BFloat16><<<G, 256, 0, stream>>>(
                dx_c.data_ptr<float>(), dz_c.data_ptr<float>(),
                g_c.data_ptr<float>(), p_c.data_ptr<float>(), h_c.data_ptr<float>(), w_c.data_ptr<at::BFloat16>(),
                dg.data_ptr<float>(), dp.data_ptr<float>(), dh.data_ptr<float>(), part_dw.data_ptr<float>(),
                N, D, exit_normalize, static_cast<float>(exit_alpha), static_cast<float>(eps));
        }
    } else {
        if (w_c.scalar_type() == at::kFloat) {
            anchor_exit_norm_bwd_kernel<at::BFloat16, float><<<G, 256, 0, stream>>>(
                dx_c.data_ptr<at::BFloat16>(), dz_c.data_ptr<at::BFloat16>(),
                g_c.data_ptr<at::BFloat16>(), p_c.data_ptr<at::BFloat16>(), h_c.data_ptr<at::BFloat16>(), w_c.data_ptr<float>(),
                dg.data_ptr<at::BFloat16>(), dp.data_ptr<at::BFloat16>(), dh.data_ptr<at::BFloat16>(), part_dw.data_ptr<float>(),
                N, D, exit_normalize, static_cast<float>(exit_alpha), static_cast<float>(eps));
        } else {
            anchor_exit_norm_bwd_kernel<at::BFloat16, at::BFloat16><<<G, 256, 0, stream>>>(
                dx_c.data_ptr<at::BFloat16>(), dz_c.data_ptr<at::BFloat16>(),
                g_c.data_ptr<at::BFloat16>(), p_c.data_ptr<at::BFloat16>(), h_c.data_ptr<at::BFloat16>(), w_c.data_ptr<at::BFloat16>(),
                dg.data_ptr<at::BFloat16>(), dp.data_ptr<at::BFloat16>(), dh.data_ptr<at::BFloat16>(), part_dw.data_ptr<float>(),
                N, D, exit_normalize, static_cast<float>(exit_alpha), static_cast<float>(eps));
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    launch_reduce_2d(part_dw, dw, stream);
    return {dg.to(gate_raw.scalar_type()), dp, dh.to(h_sync.scalar_type()), dw};
}

// ============================================================================
// 10 & 11. Fused Zero-Autograd Decode / Best-of-K Engine (1 <= M = B*N_q <= 8)
// ============================================================================

// Warp-GEMV NT: Y[m, r] = sum_k X[m, k] * W[r, k]  (4 warps/CTA = 4 rows/CTA; reads W ONCE for all M!)
template <int MAX_M>
__global__ void gemv_nt_multi_kernel(
    const float* __restrict__ X,
    const float* __restrict__ W,
    float* __restrict__ Y,
    int M, int R, int K
) {
    int r = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (r >= R) return;

    const float* wr = W + static_cast<int64_t>(r) * K;
    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    if ((K & 3) == 0) {
        int K4 = K >> 2;
        const float4* wr4 = reinterpret_cast<const float4*>(wr);
        for (int k4 = lane; k4 < K4; k4 += 32) {
            float4 wv = wr4[k4];
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) {
                    float4 xv = reinterpret_cast<const float4*>(X + m * K)[k4];
                    acc[m] = fmaf(xv.x, wv.x, acc[m]);
                    acc[m] = fmaf(xv.y, wv.y, acc[m]);
                    acc[m] = fmaf(xv.z, wv.z, acc[m]);
                    acc[m] = fmaf(xv.w, wv.w, acc[m]);
                }
            }
        }
    } else {
        for (int k = lane; k < K; k += 32) {
            float wv = wr[k];
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) acc[m] = fmaf(X[m * K + k], wv, acc[m]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float s = warp_sum(acc[m]);
            if (lane == 0) Y[m * R + r] = s;
        }
    }
}

// Warp-GEMV NT + Residual Add + Scale: h_out[m, r] = h_in[m, r] + scale * dot(X[m], W[r])
template <int MAX_M>
__global__ void gemv_nt_res_add_scaled_kernel(
    const float* __restrict__ X,
    const float* __restrict__ W,
    const float* __restrict__ h_in,
    const float* __restrict__ scale_ptr,
    float* __restrict__ h_out,
    int M, int R, int K
) {
    int r = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (r >= R) return;

    const float* wr = W + static_cast<int64_t>(r) * K;
    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    if ((K & 3) == 0) {
        int K4 = K >> 2;
        const float4* wr4 = reinterpret_cast<const float4*>(wr);
        for (int k4 = lane; k4 < K4; k4 += 32) {
            float4 wv = wr4[k4];
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) {
                    float4 xv = reinterpret_cast<const float4*>(X + m * K)[k4];
                    acc[m] = fmaf(xv.x, wv.x, acc[m]);
                    acc[m] = fmaf(xv.y, wv.y, acc[m]);
                    acc[m] = fmaf(xv.z, wv.z, acc[m]);
                    acc[m] = fmaf(xv.w, wv.w, acc[m]);
                }
            }
        }
    } else {
        for (int k = lane; k < K; k += 32) {
            float wv = wr[k];
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) acc[m] = fmaf(X[m * K + k], wv, acc[m]);
            }
        }
    }
    float sc = (scale_ptr != nullptr) ? scale_ptr[0] : 1.0f;
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float s = warp_sum(acc[m]);
            if (lane == 0) h_out[m * R + r] = h_in[m * R + r] + s * sc;
        }
    }
}

// Fused Gate+Up Warp-GEMV + Scaled SwiGLU (reads z_m ONCE, saves g_raw, u_raw, act)
template <int MAX_M>
__global__ void gemv_nt_swiglu_scaled_kernel(
    const float* __restrict__ X,
    const float* __restrict__ Wg,
    const float* __restrict__ Wu,
    const float* __restrict__ inv_sig,
    float* __restrict__ g_out,
    float* __restrict__ u_out,
    float* __restrict__ act_out,
    int M, int F, int D
) {
    int r = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (r >= F) return;

    const float* wgr = Wg + static_cast<int64_t>(r) * D;
    const float* wur = Wu + static_cast<int64_t>(r) * D;
    float ag[MAX_M], au[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) { ag[m] = 0.0f; au[m] = 0.0f; }

    if ((D & 3) == 0) {
        int D4 = D >> 2;
        const float4* wgr4 = reinterpret_cast<const float4*>(wgr);
        const float4* wur4 = reinterpret_cast<const float4*>(wur);
        for (int k4 = lane; k4 < D4; k4 += 32) {
            float4 gv = wgr4[k4];
            float4 uv = wur4[k4];
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) {
                    float4 xv = reinterpret_cast<const float4*>(X + m * D)[k4];
                    ag[m] = fmaf(xv.x, gv.x, fmaf(xv.y, gv.y, fmaf(xv.z, gv.z, fmaf(xv.w, gv.w, ag[m]))));
                    au[m] = fmaf(xv.x, uv.x, fmaf(xv.y, uv.y, fmaf(xv.z, uv.z, fmaf(xv.w, uv.w, au[m]))));
                }
            }
        }
    } else {
        for (int k = lane; k < D; k += 32) {
            float gv = wgr[k], uv = wur[k];
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) {
                    float xv = X[m * D + k];
                    ag[m] = fmaf(xv, gv, ag[m]);
                    au[m] = fmaf(xv, uv, au[m]);
                }
            }
        }
    }

    float sg = inv_sig[2];
    float su = inv_sig[3];
    float sd = inv_sig[4];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float gr = warp_sum(ag[m]);
            float ur = warp_sum(au[m]);
            if (lane == 0) {
                g_out[m * F + r] = gr;
                u_out[m * F + r] = ur;
                float gx = gr * sg;
                float ux = ur * su;
                act_out[m * F + r] = (gx * fast_sigmoid(gx)) * ux * sd;
            }
        }
    }
}

// Split-R Coalesced Transpose GEMV: dX[m, k] = sum_r dY[m, r] * W[r, k]
// grid = (ceil(K / 32), SPLIT_R), blockDim = 128 (4 row-stripes x 32 cols -> 100% coalesced!)
template <int MAX_M>
__global__ void gemv_t_multi_split_kernel(
    const float* __restrict__ dY,
    const float* __restrict__ W,
    float* __restrict__ part_dX,
    int M, int R, int K, int split_r
) {
    int col_blk = blockIdx.x;
    int s_idx = blockIdx.y;
    int tid = threadIdx.x;
    int tx = tid & 31;
    int ty = tid >> 5;  // 0..3
    int k = col_blk * 32 + tx;

    int per = (R + split_r - 1) / split_r;
    int r_lo = s_idx * per;
    int r_hi = min(R, r_lo + per);

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    if (k < K) {
        for (int r = r_lo + ty; r < r_hi; r += 4) {
            float wv = W[static_cast<int64_t>(r) * K + k];
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) acc[m] = fmaf(dY[m * R + r], wv, acc[m]);
            }
        }
    }

    __shared__ float sm[4][MAX_M][32];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) sm[ty][m][tx] = acc[m];
    __syncthreads();

    if (ty == 0 && k < K) {
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                part_dX[(s_idx * M + m) * K + k] = sm[0][m][tx] + sm[1][m][tx] + sm[2][m][tx] + sm[3][m][tx];
            }
        }
    }
}

// Dual Split-R Coalesced Transpose GEMV: dX[m, k] = sum_r (dg[m,r]*Wg[r,k] + du[m,r]*Wu[r,k])
template <int MAX_M>
__global__ void gemv_t_dual_split_kernel(
    const float* __restrict__ dg,
    const float* __restrict__ Wg,
    const float* __restrict__ du,
    const float* __restrict__ Wu,
    float* __restrict__ part_dX,
    int M, int R, int K, int split_r
) {
    int col_blk = blockIdx.x;
    int s_idx = blockIdx.y;
    int tid = threadIdx.x;
    int tx = tid & 31;
    int ty = tid >> 5;
    int k = col_blk * 32 + tx;

    int per = (R + split_r - 1) / split_r;
    int r_lo = s_idx * per;
    int r_hi = min(R, r_lo + per);

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    if (k < K) {
        for (int r = r_lo + ty; r < r_hi; r += 4) {
            float wg_v = Wg[static_cast<int64_t>(r) * K + k];
            float wu_v = Wu[static_cast<int64_t>(r) * K + k];
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) {
                    acc[m] = fmaf(dg[m * R + r], wg_v, fmaf(du[m * R + r], wu_v, acc[m]));
                }
            }
        }
    }

    __shared__ float sm[4][MAX_M][32];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) sm[ty][m][tx] = acc[m];
    __syncthreads();

    if (ty == 0 && k < K) {
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                part_dX[(s_idx * M + m) * K + k] = sm[0][m][tx] + sm[1][m][tx] + sm[2][m][tx] + sm[3][m][tx];
            }
        }
    }
}

// Merge split-R partials -> dX (optional scalar multiply)
__global__ void gemv_t_merge_kernel(
    const float* __restrict__ part_dX,
    const float* __restrict__ scale_ptr,
    float* __restrict__ dX,
    int M, int K, int split_r
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = M * K;
    if (idx >= total) return;
    int m = idx / K;
    int k = idx % K;
    float acc = 0.0f;
    for (int s = 0; s < split_r; ++s) {
        acc += part_dX[(s * M + m) * K + k];
    }
    if (scale_ptr != nullptr) acc *= scale_ptr[0];
    dX[idx] = acc;
}

// Merge split-R partials + RMSNorm backward + residual add: dh_out = dh_res + rms_bwd(dz, h, norm_w, inv_s)
__global__ void gemv_t_merge_rms_bwd_add_kernel(
    const float* __restrict__ part_dz,
    const float* __restrict__ h,
    const float* __restrict__ norm_w,
    const float* __restrict__ inv_s_ptr,
    const float* __restrict__ dh_res,
    float* __restrict__ dh_out,
    int M, int D, int split_r, float eps
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    __shared__ float red[8];

    const float* hr = h + static_cast<int64_t>(m) * D;
    const float* dr = dh_res + static_cast<int64_t>(m) * D;
    float* out = dh_out + static_cast<int64_t>(m) * D;
    float inv_s = (inv_s_ptr != nullptr) ? inv_s_ptr[0] : 1.0f;
    float inv_D = 1.0f / static_cast<float>(D);

    float ss = 0.0f, dot_gh = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float dzv = 0.0f;
        for (int s = 0; s < split_r; ++s) dzv += part_dz[(s * M + m) * D + d];
        float hv = hr[d];
        float gv = dzv * norm_w[d] * inv_s;
        ss = fmaf(hv, hv, ss);
        dot_gh = fmaf(gv, hv, dot_gh);
    }
    float r = rsqrtf(block_sum_256(ss, red) * inv_D + eps);
    float coeff = r * r * (block_sum_256(dot_gh, red) * inv_D);

    for (int d = tid; d < D; d += 256) {
        float dzv = 0.0f;
        for (int s = 0; s < split_r; ++s) dzv += part_dz[(s * M + m) * D + d];
        float hv = hr[d];
        float gv = dzv * norm_w[d] * inv_s;
        out[d] = dr[d] + r * (gv - hv * coeff);
    }
}

// Plain FP32 RMSNorm (scale=1) for decode block MLP norm
__global__ void plain_rmsnorm_f32_kernel(
    const float* __restrict__ h, const float* __restrict__ w, float* __restrict__ z, int M, int D, float eps
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    __shared__ float red[8];
    const float* hr = h + static_cast<int64_t>(m) * D;
    float* zr = z + static_cast<int64_t>(m) * D;
    float ss = 0.0f;
    for (int d = tid; d < D; d += 256) ss = fmaf(hr[d], hr[d], ss);
    float r = rsqrtf(block_sum_256(ss, red) / static_cast<float>(D) + eps);
    for (int d = tid; d < D; d += 256) zr[d] = hr[d] * r * w[d];
}

// Transpose [B, H, N_q, D_h] -> [B, N_q, H, D_h] (or inverse) for tiny M <= 8
__global__ void transpose_bnhd_bhnd_kernel(
    const float* __restrict__ src, float* __restrict__ dst,
    int B, int H, int N_q, int D_h, bool to_bnhd
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * H * N_q * D_h;
    if (idx >= total) return;
    int d = idx % D_h;
    int t1 = idx / D_h;
    if (to_bnhd) {
        int h = t1 % H;
        int t2 = t1 / H;
        int n = t2 % N_q;
        int b = t2 / N_q;
        dst[idx] = src[((b * H + h) * N_q + n) * D_h + d];
    } else {
        int n = t1 % N_q;
        int t2 = t1 / N_q;
        int h = t2 % H;
        int b = t2 / H;
        dst[idx] = src[((b * N_q + n) * H + h) * D_h + d];
    }
}

// Energy head reduction: E[m] = 0.5 * sum_e proj[m, e]^2
__global__ void energy_sq_sum_kernel(const float* __restrict__ proj, float* __restrict__ E, int M, int De) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    __shared__ float red[8];
    const float* pr = proj + static_cast<int64_t>(m) * De;
    float ss = 0.0f;
    for (int e = tid; e < De; e += 256) ss = fmaf(pr[e], pr[e], ss);
    float tot = block_sum_256(ss, red);
    if (tid == 0) E[m] = 0.5f * tot;
}

template <int MAX_M>
void launch_gemv_nt(const torch::Tensor& X, const torch::Tensor& W, torch::Tensor& Y, int M, cudaStream_t stream) {
    int R = static_cast<int>(W.size(0));
    int K = static_cast<int>(W.size(1));
    int blocks = (R + 3) / 4;
    gemv_nt_multi_kernel<MAX_M><<<blocks, 128, 0, stream>>>(
        X.data_ptr<float>(), W.data_ptr<float>(), Y.data_ptr<float>(), M, R, K);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int MAX_M>
void launch_gemv_nt_res_scaled(
    const torch::Tensor& X, const torch::Tensor& W, const torch::Tensor& h_in,
    const float* scale_ptr, torch::Tensor& h_out, int M, cudaStream_t stream
) {
    int R = static_cast<int>(W.size(0));
    int K = static_cast<int>(W.size(1));
    int blocks = (R + 3) / 4;
    gemv_nt_res_add_scaled_kernel<MAX_M><<<blocks, 128, 0, stream>>>(
        X.data_ptr<float>(), W.data_ptr<float>(), h_in.data_ptr<float>(), scale_ptr,
        h_out.data_ptr<float>(), M, R, K);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int MAX_M>
void launch_gemv_t_split(
    const torch::Tensor& dY, const torch::Tensor& W, torch::Tensor& part_dX,
    int M, int split_r, cudaStream_t stream
) {
    int R = static_cast<int>(W.size(0));
    int K = static_cast<int>(W.size(1));
    dim3 grid((K + 31) / 32, split_r);
    gemv_t_multi_split_kernel<MAX_M><<<grid, 128, 0, stream>>>(
        dY.data_ptr<float>(), W.data_ptr<float>(), part_dX.data_ptr<float>(), M, R, K, split_r);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int MAX_M>
std::vector<torch::Tensor> critic_energy_grad_decode_impl(
    const torch::Tensor& h,
    const torch::Tensor& k_mem, const torch::Tensor& v_mem,
    const torch::Tensor& q_cos, const torch::Tensor& q_sin,
    const torch::Tensor& k_start, const torch::Tensor& k_end,
    const torch::Tensor an_w[2], const torch::Tensor wq[2], const torch::Tensor qn[2],
    const torch::Tensor wo[2], const torch::Tensor mn_w[2], const torch::Tensor wg[2],
    const torch::Tensor wu[2], const torch::Tensor wd[2], const torch::Tensor inv_sig[2],
    const torch::Tensor& w_energy,
    int rotary_dim, float eps, bool compute_grad, cudaStream_t stream
) {
    int B = static_cast<int>(h.size(0));
    int N_q = static_cast<int>(h.size(1));
    int D = static_cast<int>(h.size(2));
    int M = B * N_q;
    int D_h = static_cast<int>(qn[0].size(0));
    int H_q = D / D_h;
    int F = static_cast<int>(wg[0].size(0));
    int De = static_cast<int>(w_energy.size(0));
    int B_cos = static_cast<int>(q_cos.size(0));
    int cos_half = static_cast<int>(q_cos.size(-1));
    int split_r = 4;

    auto opts = torch::TensorOptions().dtype(at::kFloat).device(h.device());

    // Saved activations across 2 layers for analytic dH backward
    torch::Tensor h_in_l[2], h_mid_l[2], z_a_l[2], q_pre_l[2], q_rot_l[2];
    torch::Tensor attn_out_l[2], lse_l[2], z_m_l[2], g_raw_l[2], u_raw_l[2], act_l[2];
    auto o_flat = torch::empty({M, D}, opts);

    torch::Tensor cur_h = h.view({M, D});
    int q_warps_blks = (B * N_q * H_q + 3) / 4;
    int tr_blks = (M * D + 255) / 256;

    for (int l = 0; l < 2; ++l) {
        h_in_l[l] = cur_h;
        z_a_l[l] = torch::empty({M, D}, opts);
        critic_rms_scale_fwd_kernel<float, float><<<M, 256, 0, stream>>>(
            cur_h.data_ptr<float>(), an_w[l].data_ptr<float>(), inv_sig[l].data_ptr<float>() + 0,
            z_a_l[l].data_ptr<float>(), M, D, eps);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        q_pre_l[l] = torch::empty({M, D}, opts);
        launch_gemv_nt<MAX_M>(z_a_l[l], wq[l], q_pre_l[l], M, stream);

        q_rot_l[l] = torch::empty({B, H_q, N_q, D_h}, opts);
        critic_q_norm_rope_fwd_kernel<float, float><<<q_warps_blks, 128, 0, stream>>>(
            q_pre_l[l].data_ptr<float>(), qn[l].data_ptr<float>(),
            q_cos.data_ptr<float>(), q_sin.data_ptr<float>(),
            q_rot_l[l].data_ptr<float>(), B, N_q, H_q, D_h, B_cos, cos_half, rotary_dim, eps);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        attn_out_l[l] = torch::empty({B, H_q, N_q, D_h}, opts);
        lse_l[l] = torch::empty({B, H_q, N_q}, opts);
        if (k_mem.scalar_type() == at::kFloat) {
            launch_cross_attn_fwd_typed<float, float>(
                q_rot_l[l], k_mem, v_mem, k_start, k_end, attn_out_l[l], lse_l[l], stream);
        } else {
            launch_cross_attn_fwd_typed<float, at::BFloat16>(
                q_rot_l[l], k_mem, v_mem, k_start, k_end, attn_out_l[l], lse_l[l], stream);
        }

        transpose_bnhd_bhnd_kernel<<<tr_blks, 256, 0, stream>>>(
            attn_out_l[l].data_ptr<float>(), o_flat.data_ptr<float>(), B, H_q, N_q, D_h, true);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        h_mid_l[l] = torch::empty({M, D}, opts);
        launch_gemv_nt_res_scaled<MAX_M>(
            o_flat, wo[l], cur_h, inv_sig[l].data_ptr<float>() + 1, h_mid_l[l], M, stream);

        z_m_l[l] = torch::empty({M, D}, opts);
        plain_rmsnorm_f32_kernel<<<M, 256, 0, stream>>>(
            h_mid_l[l].data_ptr<float>(), mn_w[l].data_ptr<float>(), z_m_l[l].data_ptr<float>(), M, D, eps);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        g_raw_l[l] = torch::empty({M, F}, opts);
        u_raw_l[l] = torch::empty({M, F}, opts);
        act_l[l] = torch::empty({M, F}, opts);
        gemv_nt_swiglu_scaled_kernel<MAX_M><<<(F + 3) / 4, 128, 0, stream>>>(
            z_m_l[l].data_ptr<float>(), wg[l].data_ptr<float>(), wu[l].data_ptr<float>(),
            inv_sig[l].data_ptr<float>(), g_raw_l[l].data_ptr<float>(),
            u_raw_l[l].data_ptr<float>(), act_l[l].data_ptr<float>(), M, F, D);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        auto h_next = torch::empty({M, D}, opts);
        launch_gemv_nt_res_scaled<MAX_M>(act_l[l], wd[l], h_mid_l[l], nullptr, h_next, M, stream);
        cur_h = h_next;
    }

    // Quadratic energy head: proj = c_2 @ W_e^T, E = 0.5 * ||proj||^2
    auto proj = torch::empty({M, De}, opts);
    launch_gemv_nt<MAX_M>(cur_h, w_energy, proj, M, stream);
    auto energy = torch::empty({B, N_q}, opts);
    energy_sq_sum_kernel<<<M, 256, 0, stream>>>(proj.data_ptr<float>(), energy.data_ptr<float>(), M, De);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    if (!compute_grad) {
        return {energy, torch::zeros({B, N_q, D}, opts)};
    }

    // Analytic Backward: dc_2 = proj @ W_e
    auto part_D = torch::empty({split_r, M, D}, opts);
    auto part_F = torch::empty({split_r, M, F}, opts);
    auto dh = torch::empty({M, D}, opts);
    auto d_act = torch::empty({M, F}, opts);
    auto dg = torch::empty({M, F}, opts);
    auto du = torch::empty({M, F}, opts);
    auto d_o_flat = torch::empty({M, D}, opts);
    auto d_attn_out = torch::empty({B, H_q, N_q, D_h}, opts);
    auto dq_rot = torch::empty({B, H_q, N_q, D_h}, opts);
    auto dq_pre = torch::empty({M, D}, opts);
    auto empty_kv = torch::empty({0}, k_mem.options());

    launch_gemv_t_split<MAX_M>(proj, w_energy, part_D, M, split_r, stream);
    gemv_t_merge_kernel<<<(M * D + 255) / 256, 256, 0, stream>>>(
        part_D.data_ptr<float>(), nullptr, dh.data_ptr<float>(), M, D, split_r);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    int sw_bwd_blks = (M * F + 255) / 256;
    int q_bwd_G = std::min((B * N_q * H_q + 3) / 4, 64);
    size_t q_bwd_smem = static_cast<size_t>(4 * D_h) * sizeof(float);

    for (int l = 1; l >= 0; --l) {
        // 1. d_act = dh @ W_d
        launch_gemv_t_split<MAX_M>(dh, wd[l], part_F, M, split_r, stream);
        gemv_t_merge_kernel<<<(M * F + 255) / 256, 256, 0, stream>>>(
            part_F.data_ptr<float>(), nullptr, d_act.data_ptr<float>(), M, F, split_r);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        // 2. SwiGLU scaled backward -> dg, du
        critic_swiglu_scaled_bwd_kernel<float><<<sw_bwd_blks, 256, 0, stream>>>(
            d_act.data_ptr<float>(), g_raw_l[l].data_ptr<float>(), u_raw_l[l].data_ptr<float>(),
            inv_sig[l].data_ptr<float>() + 2, inv_sig[l].data_ptr<float>() + 3, inv_sig[l].data_ptr<float>() + 4,
            dg.data_ptr<float>(), du.data_ptr<float>(), static_cast<int64_t>(M) * F);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        // 3. dz_m = dg @ W_g + du @ W_u -> RMSNorm bwd + residual add -> dh_mid
        dim3 grid_dual((D + 31) / 32, split_r);
        gemv_t_dual_split_kernel<MAX_M><<<grid_dual, 128, 0, stream>>>(
            dg.data_ptr<float>(), wg[l].data_ptr<float>(),
            du.data_ptr<float>(), wu[l].data_ptr<float>(),
            part_D.data_ptr<float>(), M, F, D, split_r);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        auto dh_mid = torch::empty({M, D}, opts);
        gemv_t_merge_rms_bwd_add_kernel<<<M, 256, 0, stream>>>(
            part_D.data_ptr<float>(), h_mid_l[l].data_ptr<float>(), mn_w[l].data_ptr<float>(),
            nullptr, dh.data_ptr<float>(), dh_mid.data_ptr<float>(), M, D, split_r, eps);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        // 4. d_o_flat = (dh_mid @ W_o) * inv_so
        launch_gemv_t_split<MAX_M>(dh_mid, wo[l], part_D, M, split_r, stream);
        gemv_t_merge_kernel<<<(M * D + 255) / 256, 256, 0, stream>>>(
            part_D.data_ptr<float>(), inv_sig[l].data_ptr<float>() + 1, d_o_flat.data_ptr<float>(), M, D, split_r);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        transpose_bnhd_bhnd_kernel<<<tr_blks, 256, 0, stream>>>(
            d_o_flat.data_ptr<float>(), d_attn_out.data_ptr<float>(), B, H_q, N_q, D_h, false);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        // 5. Cross-attention dQ-only backward
        if (k_mem.scalar_type() == at::kFloat) {
            launch_cross_attn_bwd_typed<float, float>(
                q_rot_l[l], k_mem, v_mem, attn_out_l[l], lse_l[l], d_attn_out,
                k_start, k_end, dq_rot, empty_kv, empty_kv, true, false, stream);
        } else {
            launch_cross_attn_bwd_typed<float, at::BFloat16>(
                q_rot_l[l], k_mem, v_mem, attn_out_l[l], lse_l[l], d_attn_out,
                k_start, k_end, dq_rot, empty_kv, empty_kv, true, false, stream);
        }

        // 6. Q-norm + Partial RoPE backward (dQ_pre only, part_dw = nullptr)
        critic_q_norm_rope_bwd_kernel<float, float><<<q_bwd_G, 128, q_bwd_smem, stream>>>(
            dq_rot.data_ptr<float>(), q_pre_l[l].data_ptr<float>(), qn[l].data_ptr<float>(),
            q_cos.data_ptr<float>(), q_sin.data_ptr<float>(),
            dq_pre.data_ptr<float>(), nullptr,
            B, N_q, H_q, D_h, B_cos, cos_half, rotary_dim, eps);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        // 7. dz_a = dq_pre @ W_q -> RMSNorm+scale bwd + residual add -> dh_in
        launch_gemv_t_split<MAX_M>(dq_pre, wq[l], part_D, M, split_r, stream);
        gemv_t_merge_rms_bwd_add_kernel<<<M, 256, 0, stream>>>(
            part_D.data_ptr<float>(), h_in_l[l].data_ptr<float>(), an_w[l].data_ptr<float>(),
            inv_sig[l].data_ptr<float>() + 0, dh_mid.data_ptr<float>(), dh.data_ptr<float>(),
            M, D, split_r, eps);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return {energy, dh.view({B, N_q, D})};
}

std::vector<torch::Tensor> critic_energy_grad_decode_cuda(
    torch::Tensor h,
    torch::Tensor k_mem, torch::Tensor v_mem,
    torch::Tensor q_cos, torch::Tensor q_sin,
    torch::Tensor k_start, torch::Tensor k_end,
    torch::Tensor attn_norm_w0, torch::Tensor wq0, torch::Tensor qn0, torch::Tensor wo0,
    torch::Tensor mlp_norm_w0, torch::Tensor wg0, torch::Tensor wu0, torch::Tensor wd0, torch::Tensor inv_sig0,
    torch::Tensor attn_norm_w1, torch::Tensor wq1, torch::Tensor qn1, torch::Tensor wo1,
    torch::Tensor mlp_norm_w1, torch::Tensor wg1, torch::Tensor wu1, torch::Tensor wd1, torch::Tensor inv_sig1,
    torch::Tensor w_energy,
    int64_t rotary_dim, double eps, bool compute_grad
) {
    c10::cuda::CUDAGuard guard(h.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    auto h_f = ensure_f32_contig(h);
    int B = static_cast<int>(h_f.size(0));
    int N_q = static_cast<int>(h_f.size(1));
    int M = B * N_q;
    TORCH_CHECK(M >= 1 && M <= 8, "critic_energy_grad_decode_cuda requires 1 <= B * N_q <= 8");

    auto km_c = ensure_contig(k_mem);
    auto vm_c = ensure_contig(v_mem);
    auto qc_f = ensure_f32_contig(q_cos);
    auto qs_f = ensure_f32_contig(q_sin);
    auto ks_c = ensure_dtype_contig(k_start, at::kInt);
    auto ke_c = ensure_dtype_contig(k_end, at::kInt);

    torch::Tensor an_w[2] = {ensure_f32_contig(attn_norm_w0), ensure_f32_contig(attn_norm_w1)};
    torch::Tensor wq[2]   = {ensure_f32_contig(wq0), ensure_f32_contig(wq1)};
    torch::Tensor qn[2]   = {ensure_f32_contig(qn0), ensure_f32_contig(qn1)};
    torch::Tensor wo[2]   = {ensure_f32_contig(wo0), ensure_f32_contig(wo1)};
    torch::Tensor mn_w[2] = {ensure_f32_contig(mlp_norm_w0), ensure_f32_contig(mlp_norm_w1)};
    torch::Tensor wg[2]   = {ensure_f32_contig(wg0), ensure_f32_contig(wg1)};
    torch::Tensor wu[2]   = {ensure_f32_contig(wu0), ensure_f32_contig(wu1)};
    torch::Tensor wd[2]   = {ensure_f32_contig(wd0), ensure_f32_contig(wd1)};
    torch::Tensor isig[2] = {ensure_f32_contig(inv_sig0), ensure_f32_contig(inv_sig1)};
    auto we_f = ensure_f32_contig(w_energy);

    if (M == 1) {
        return critic_energy_grad_decode_impl<1>(
            h_f, km_c, vm_c, qc_f, qs_f, ks_c, ke_c,
            an_w, wq, qn, wo, mn_w, wg, wu, wd, isig, we_f,
            static_cast<int>(rotary_dim), static_cast<float>(eps), compute_grad, stream);
    }
    if (M <= 4) {
        return critic_energy_grad_decode_impl<4>(
            h_f, km_c, vm_c, qc_f, qs_f, ks_c, ke_c,
            an_w, wq, qn, wo, mn_w, wg, wu, wd, isig, we_f,
            static_cast<int>(rotary_dim), static_cast<float>(eps), compute_grad, stream);
    }
    return critic_energy_grad_decode_impl<8>(
        h_f, km_c, vm_c, qc_f, qs_f, ks_c, ke_c,
        an_w, wq, qn, wo, mn_w, wg, wu, wd, isig, we_f,
        static_cast<int>(rotary_dim), static_cast<float>(eps), compute_grad, stream);
}

// Fused Preconditioner MLP + Gate for M <= 8
template <int MAX_M>
__global__ void precond_p1_silu_kernel(
    const float* __restrict__ h, const float* __restrict__ w_p1, float* __restrict__ hid,
    int M, int P, int D
) {
    int r = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (r >= P) return;
    const float* wr = w_p1 + static_cast<int64_t>(r) * D;
    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;
    for (int k = lane; k < D; k += 32) {
        float wv = wr[k];
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) acc[m] = fmaf(h[m * D + k], wv, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float v = warp_sum(acc[m]);
            if (lane == 0) hid[m * P + r] = v * fast_sigmoid(v);
        }
    }
}

template <int MAX_M>
__global__ void precond_p2_gate_kernel(
    const float* __restrict__ hid, const float* __restrict__ w_p2, const float* __restrict__ b_p2,
    const float* __restrict__ grad_h, float* __restrict__ pg,
    int M, int D, int P, float pmax
) {
    int r = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (r >= D) return;
    const float* wr = w_p2 + static_cast<int64_t>(r) * P;
    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;
    for (int k = lane; k < P; k += 32) {
        float wv = wr[k];
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) acc[m] = fmaf(hid[m * P + k], wv, acc[m]);
        }
    }
    float bv = b_p2[r];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float v = warp_sum(acc[m]) + bv;
            if (lane == 0) {
                float p = fminf(fast_softplus(v), pmax);
                pg[m * D + r] = p * grad_h[m * D + r];
            }
        }
    }
}

template <int MAX_M>
torch::Tensor riemannian_step_decode_impl(
    const torch::Tensor& h, const torch::Tensor& grad_h,
    const torch::Tensor& w_p1, const torch::Tensor& w_p2, const torch::Tensor& b_p2,
    const torch::Tensor& w_tangent, const torch::Tensor& log_eta,
    float pmax, float grad_norm_eps, float eps, float sign, cudaStream_t stream
) {
    int D = static_cast<int>(h.size(-1));
    int M = static_cast<int>(h.numel() / D);
    int P = static_cast<int>(w_p1.size(0));
    auto opts = torch::TensorOptions().dtype(at::kFloat).device(h.device());

    auto hid = torch::empty({M, P}, opts);
    auto pg = torch::empty({M, D}, opts);
    auto g_step = torch::empty({M, D}, opts);
    auto h_next = torch::empty_like(h);

    precond_p1_silu_kernel<MAX_M><<<(P + 3) / 4, 128, 0, stream>>>(
        h.data_ptr<float>(), w_p1.data_ptr<float>(), hid.data_ptr<float>(), M, P, D);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    precond_p2_gate_kernel<MAX_M><<<(D + 3) / 4, 128, 0, stream>>>(
        hid.data_ptr<float>(), w_p2.data_ptr<float>(), b_p2.data_ptr<float>(),
        grad_h.data_ptr<float>(), pg.data_ptr<float>(), M, D, P, pmax);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    launch_gemv_nt<MAX_M>(pg, w_tangent, g_step, M, stream);

    tangent_sphere_step_fwd_kernel<float><<<M, 256, 0, stream>>>(
        h.data_ptr<float>(), g_step.data_ptr<float>(), log_eta.data_ptr<float>(),
        h_next.data_ptr<float>(), M, D, grad_norm_eps, eps, sign);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return h_next;
}

torch::Tensor riemannian_step_decode_cuda(
    torch::Tensor h, torch::Tensor grad_h,
    torch::Tensor w_p1, torch::Tensor w_p2, torch::Tensor b_p2,
    torch::Tensor w_tangent, torch::Tensor log_eta_scalar,
    double precond_max, double grad_norm_eps, double eps, double sign
) {
    c10::cuda::CUDAGuard guard(h.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto hf = ensure_f32_contig(h);
    auto gf = ensure_f32_contig(grad_h);
    int D = static_cast<int>(hf.size(-1));
    int M = static_cast<int>(hf.numel() / D);
    TORCH_CHECK(M >= 1 && M <= 8, "riemannian_step_decode_cuda requires 1 <= M <= 8");

    auto wp1 = ensure_f32_contig(w_p1);
    auto wp2 = ensure_f32_contig(w_p2);
    auto bp2 = ensure_f32_contig(b_p2);
    auto wt  = ensure_f32_contig(w_tangent);
    auto le  = ensure_f32_contig(log_eta_scalar);

    if (M == 1) {
        return riemannian_step_decode_impl<1>(
            hf, gf, wp1, wp2, bp2, wt, le,
            static_cast<float>(precond_max), static_cast<float>(grad_norm_eps),
            static_cast<float>(eps), static_cast<float>(sign), stream);
    }
    if (M <= 4) {
        return riemannian_step_decode_impl<4>(
            hf, gf, wp1, wp2, bp2, wt, le,
            static_cast<float>(precond_max), static_cast<float>(grad_norm_eps),
            static_cast<float>(eps), static_cast<float>(sign), stream);
    }
    return riemannian_step_decode_impl<8>(
        hf, gf, wp1, wp2, bp2, wt, le,
        static_cast<float>(precond_max), static_cast<float>(grad_norm_eps),
        static_cast<float>(eps), static_cast<float>(sign), stream);
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("critic_block_sigmas", &critic_block_sigmas_cuda, "Batched 5-matrix spectral power iteration");
    m.def("critic_rms_scale_fwd", &critic_rms_scale_fwd_cuda, "Critic RMSNorm + spectral scale fwd");
    m.def("critic_rms_scale_bwd", &critic_rms_scale_bwd_cuda, "Critic RMSNorm + spectral scale bwd");
    m.def("critic_res_rms_scale_fwd", &critic_res_rms_scale_fwd_cuda, "Critic residual add + RMSNorm + spectral scale fwd");
    m.def("critic_res_rms_scale_bwd", &critic_res_rms_scale_bwd_cuda, "Critic residual add + RMSNorm + spectral scale bwd");
    m.def("critic_q_norm_rope_fwd", &critic_q_norm_rope_fwd_cuda, "Critic Q-norm + partial RoPE + transpose fwd");
    m.def("critic_q_norm_rope_bwd", &critic_q_norm_rope_bwd_cuda, "Critic Q-norm + partial RoPE + transpose bwd");
    m.def("critic_cross_attn_fwd", &critic_cross_attn_fwd_cuda, "Critic Flash/Split-KV FP32 GQA cross-attn fwd");
    m.def("critic_cross_attn_bwd", &critic_cross_attn_bwd_cuda, "Critic Flash/Split-KV FP32 GQA cross-attn bwd");
    m.def("critic_swiglu_scaled_fwd", &critic_swiglu_scaled_fwd_cuda, "Critic SwiGLU scaled fwd");
    m.def("critic_swiglu_scaled_bwd", &critic_swiglu_scaled_bwd_cuda, "Critic SwiGLU scaled bwd");
    m.def("precond_gate_fwd", &precond_gate_fwd_cuda, "Preconditioner softplus-clamp gate fwd");
    m.def("precond_gate_bwd", &precond_gate_bwd_cuda, "Preconditioner softplus-clamp gate bwd");
    m.def("tangent_sphere_step_fwd", &tangent_sphere_step_fwd_cuda, "Riemannian tangent sphere step fwd");
    m.def("tangent_sphere_step_bwd", &tangent_sphere_step_bwd_cuda, "Riemannian tangent sphere step bwd");
    m.def("lane_pool_fwd", &lane_pool_fwd_cuda, "4-lane RMS softmax readout pool fwd");
    m.def("lane_pool_bwd", &lane_pool_bwd_cuda, "4-lane RMS softmax readout pool bwd");
    m.def("anchor_exit_norm_fwd", &anchor_exit_norm_fwd_cuda, "Post-anchor blend + exit boundary + coda norm fwd");
    m.def("anchor_exit_norm_bwd", &anchor_exit_norm_bwd_cuda, "Post-anchor blend + exit boundary + coda norm bwd");
    m.def("critic_energy_grad_decode", &critic_energy_grad_decode_cuda, "Fused 2-layer critic fwd + analytic dE/dh decode");
    m.def("riemannian_step_decode", &riemannian_step_decode_cuda, "Fused preconditioner + tangent sphere step decode");
}
