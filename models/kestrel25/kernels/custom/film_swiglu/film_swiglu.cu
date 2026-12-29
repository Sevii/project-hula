// Blackwell (sm_120) single-warp fused FiLM + SwiGLU kernel for Kestrel-25M.
//
// Each CTA has G=8 warps (256 threads) processing one complete token n (all 512 channels = 8 x 64):
//   - Warp g (32 threads) owns all 64 channels of group g in registers (2 elements/thread: lane and lane+32).
//   - Forward: zero shared memory, zero intermediate global tensors, 1 launch for N=1 decode or N=8192 train.
//   - Backward: grid-strided over tokens (<= 512 CTAs) so d_gain_shift / d_gain_scale accumulate in registers
//     and issue only 1 atomicAdd per (CTA, group) at exit; d_s_prior[n, 0..3] reduces in 128B shared memory
//     with ZERO atomics!

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <math.h>
#include <vector>

namespace {

constexpr int K_TOP = 4;
constexpr int N_GROUPS = 8;
constexpr int GROUP_SIZE = 64;
constexpr int D_FF = N_GROUPS * GROUP_SIZE;  // 512
constexpr float INV_SQRT_G = 0.125f;         // 1 / sqrt(64)

__device__ __forceinline__ float to_f32(float x) { return x; }
__device__ __forceinline__ float to_f32(at::BFloat16 x) { return static_cast<float>(x); }

template <typename T>
__device__ __forceinline__ T from_f32(float x);
template <>
__device__ __forceinline__ float from_f32<float>(float x) { return x; }
template <>
__device__ __forceinline__ at::BFloat16 from_f32<at::BFloat16>(float x) { return static_cast<at::BFloat16>(x); }

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

template <typename scalar_t, typename code_t>
__global__ void kestrel_film_swiglu_fwd_kernel(
    const scalar_t* __restrict__ gate,      // [N, 512] with row stride gate_stride
    const scalar_t* __restrict__ up,        // [N, 512] with row stride up_stride
    const code_t* __restrict__ codes,       // [N, 4, 8, 64]
    const float* __restrict__ s_prior,      // [N, 4]
    const float* __restrict__ gain_shift,   // [8]
    const float* __restrict__ gain_scale,   // [8]
    scalar_t* __restrict__ act_out,         // [N, 512] contiguous
    int N,
    int64_t gate_stride,
    int64_t up_stride,
    float eps,
    int mode_id
) {
    const int n = blockIdx.x;
    if (n >= N) return;

    const int g = threadIdx.x >> 5;   // 0..7
    const int lane = threadIdx.x & 31; // 0..31
    const int64_t g_base = n * gate_stride + g * GROUP_SIZE;
    const int64_t u_base = n * up_stride + g * GROUP_SIZE;
    const int o_base = n * D_FF + g * GROUP_SIZE;
    const int oi0 = o_base + lane;
    const int oi1 = o_base + lane + 32;

    const float g0 = to_f32(gate[g_base + lane]);
    const float g1 = to_f32(gate[g_base + lane + 32]);
    const float u0 = to_f32(up[u_base + lane]);
    const float u1 = to_f32(up[u_base + lane + 32]);

    if (mode_id == 2) {
        // Match the intermediate dtype rounding in F.silu(gate) * up.
        act_out[oi0] = from_f32<scalar_t>(to_f32(from_f32<scalar_t>(silu_f32(g0))) * u0);
        act_out[oi1] = from_f32<scalar_t>(to_f32(from_f32<scalar_t>(silu_f32(g1))) * u1);
        return;
    }

    const bool is_uniform = (mode_id == 1 || mode_id == 5);
    const bool is_decoupled = (mode_id == 3 || mode_id == 4);
    const bool is_mult = (mode_id == 4 || mode_id == 5 || mode_id == 6);

    // 1. Per-64-channel RMSNorm on gate (and up when decoupled)
    float gh0 = 0.0f, gh1 = 0.0f;
    if (!is_uniform) {
        const float sq_g = warp_reduce_sum(g0 * g0 + g1 * g1);
        const float inv_rms_g = rsqrtf(sq_g * (1.0f / 64.0f) + eps);
        gh0 = g0 * inv_rms_g;
        gh1 = g1 * inv_rms_g;
    }
    float uh0 = 0.0f, uh1 = 0.0f;
    if (is_decoupled) {
        const float sq_u = warp_reduce_sum(u0 * u0 + u1 * u1);
        const float inv_rms_u = rsqrtf(sq_u * (1.0f / 64.0f) + eps);
        uh0 = u0 * inv_rms_u;
        uh1 = u1 * inv_rms_u;
    }

    // 2. Load 4 specialist basis vectors for (n, k, g, :) & compute dots
    float c0[K_TOP], c1[K_TOP], logits_g[K_TOP], logits_u[K_TOP];
    const int tok_code_base = n * (K_TOP * D_FF) + g * GROUP_SIZE;
    const float* sp_row = s_prior + n * K_TOP;

    #pragma unroll
    for (int k = 0; k < K_TOP; ++k) {
        const int coff = tok_code_base + k * D_FF;
        c0[k] = to_f32(codes[coff + lane]);
        c1[k] = to_f32(codes[coff + lane + 32]);
        if (!is_uniform) {
            const float dot_g = warp_reduce_sum(gh0 * c0[k] + gh1 * c1[k]) * INV_SQRT_G;
            logits_g[k] = sp_row[k] + dot_g;
            if (is_decoupled) {
                const float dot_u = warp_reduce_sum(uh0 * c0[k] + uh1 * c1[k]) * INV_SQRT_G;
                logits_u[k] = sp_row[k] + dot_u;
            }
        }
    }

    // 3. 4-way softmax in registers
    float p_g[K_TOP], p_u[K_TOP];
    if (is_uniform) {
        #pragma unroll
        for (int k = 0; k < K_TOP; ++k) {
            p_g[k] = 0.25f;
            p_u[k] = 0.25f;
        }
    } else {
        float mg = fmaxf(fmaxf(logits_g[0], logits_g[1]), fmaxf(logits_g[2], logits_g[3]));
        float eg0 = expf(logits_g[0] - mg);
        float eg1 = expf(logits_g[1] - mg);
        float eg2 = expf(logits_g[2] - mg);
        float eg3 = expf(logits_g[3] - mg);
        float inv_sg = 1.0f / (eg0 + eg1 + eg2 + eg3);
        p_g[0] = eg0 * inv_sg;
        p_g[1] = eg1 * inv_sg;
        p_g[2] = eg2 * inv_sg;
        p_g[3] = eg3 * inv_sg;

        if (is_decoupled) {
            float mu = fmaxf(fmaxf(logits_u[0], logits_u[1]), fmaxf(logits_u[2], logits_u[3]));
            float eu0 = expf(logits_u[0] - mu);
            float eu1 = expf(logits_u[1] - mu);
            float eu2 = expf(logits_u[2] - mu);
            float eu3 = expf(logits_u[3] - mu);
            float inv_su = 1.0f / (eu0 + eu1 + eu2 + eu3);
            p_u[0] = eu0 * inv_su;
            p_u[1] = eu1 * inv_su;
            p_u[2] = eu2 * inv_su;
            p_u[3] = eu3 * inv_su;
        } else {
            #pragma unroll
            for (int k = 0; k < K_TOP; ++k) p_u[k] = p_g[k];
        }
    }

    // 4. Mix codes + FiLM modulation + SwiGLU
    const float mix_g0 = p_g[0] * c0[0] + p_g[1] * c0[1] + p_g[2] * c0[2] + p_g[3] * c0[3];
    const float mix_g1 = p_g[0] * c1[0] + p_g[1] * c1[1] + p_g[2] * c1[2] + p_g[3] * c1[3];
    const float mix_u0 = is_decoupled
        ? (p_u[0] * c0[0] + p_u[1] * c0[1] + p_u[2] * c0[2] + p_u[3] * c0[3])
        : mix_g0;
    const float mix_u1 = is_decoupled
        ? (p_u[0] * c1[0] + p_u[1] * c1[1] + p_u[2] * c1[2] + p_u[3] * c1[3])
        : mix_g1;

    const float gs = gain_shift[g];
    const float gc = gain_scale[g];

    const float gm0 = is_mult ? (g0 * (1.0f + gs * mix_g0)) : (g0 + gs * mix_g0);
    const float gm1 = is_mult ? (g1 * (1.0f + gs * mix_g1)) : (g1 + gs * mix_g1);
    const float sm0 = 1.0f + gc * mix_u0;
    const float sm1 = 1.0f + gc * mix_u1;

    act_out[oi0] = from_f32<scalar_t>(silu_f32(gm0) * (u0 * sm0));
    act_out[oi1] = from_f32<scalar_t>(silu_f32(gm1) * (u1 * sm1));
}

template <typename scalar_t, typename code_t>
__global__ void kestrel_film_swiglu_bwd_kernel(
    const scalar_t* __restrict__ gate,       // [N, 512] with row stride gate_stride
    const scalar_t* __restrict__ up,         // [N, 512] with row stride up_stride
    const code_t* __restrict__ codes,        // [N, 4, 8, 64]
    const float* __restrict__ s_prior,       // [N, 4]
    const float* __restrict__ gain_shift,    // [8]
    const float* __restrict__ gain_scale,    // [8]
    const scalar_t* __restrict__ d_act,      // [N, 512] contiguous
    scalar_t* __restrict__ d_gate,           // [N, 512] contiguous
    scalar_t* __restrict__ d_up,             // [N, 512] contiguous
    code_t* __restrict__ d_codes,            // [N, 4, 8, 64]
    float* __restrict__ d_s_prior,           // [N, 4]
    float* __restrict__ d_gain_shift,        // [8] (zero-initialized)
    float* __restrict__ d_gain_scale,        // [8] (zero-initialized)
    int N,
    int64_t gate_stride,
    int64_t up_stride,
    float eps,
    int mode_id
) {
    __shared__ float sh_sp[N_GROUPS][K_TOP];

    const int g = threadIdx.x >> 5;    // 0..7
    const int lane = threadIdx.x & 31; // 0..31
    const float gs = gain_shift[g];
    const float gc = gain_scale[g];

    float acc_dgs = 0.0f;
    float acc_dgc = 0.0f;

    for (int n = blockIdx.x; n < N; n += gridDim.x) {
        const int64_t g_base = n * gate_stride + g * GROUP_SIZE;
        const int64_t u_base = n * up_stride + g * GROUP_SIZE;
        const int base_off = n * D_FF + g * GROUP_SIZE;
        const int i0 = base_off + lane;
        const int i1 = base_off + lane + 32;

        const float g0 = to_f32(gate[g_base + lane]);
        const float g1 = to_f32(gate[g_base + lane + 32]);
        const float u0 = to_f32(up[u_base + lane]);
        const float u1 = to_f32(up[u_base + lane + 32]);
        const float da0 = to_f32(d_act[i0]);
        const float da1 = to_f32(d_act[i1]);

        if (mode_id == 2) {
            const float sig0 = 1.0f / (1.0f + expf(-g0));
            const float sig1 = 1.0f / (1.0f + expf(-g1));
            const float silu0 = g0 * sig0;
            const float silu1 = g1 * sig1;
            const float dsilu0 = sig0 * (1.0f + g0 * (1.0f - sig0));
            const float dsilu1 = sig1 * (1.0f + g1 * (1.0f - sig1));
            d_gate[i0] = from_f32<scalar_t>(to_f32(from_f32<scalar_t>(da0 * u0)) * dsilu0);
            d_gate[i1] = from_f32<scalar_t>(to_f32(from_f32<scalar_t>(da1 * u1)) * dsilu1);
            d_up[i0] = from_f32<scalar_t>(da0 * to_f32(from_f32<scalar_t>(silu0)));
            d_up[i1] = from_f32<scalar_t>(da1 * to_f32(from_f32<scalar_t>(silu1)));
            const int tok_code_base = n * (K_TOP * D_FF) + g * GROUP_SIZE;
            #pragma unroll
            for (int k = 0; k < K_TOP; ++k) {
                d_codes[tok_code_base + k * D_FF + lane] = from_f32<code_t>(0.0f);
                d_codes[tok_code_base + k * D_FF + lane + 32] = from_f32<code_t>(0.0f);
            }
            if (g == 0 && lane < K_TOP) {
                d_s_prior[n * K_TOP + lane] = 0.0f;
            }
            continue;
        }

        const bool is_uniform = (mode_id == 1 || mode_id == 5);
        const bool is_decoupled = (mode_id == 3 || mode_id == 4);
        const bool is_mult = (mode_id == 4 || mode_id == 5 || mode_id == 6);

        // Recompute forward intermediates in registers
        float inv_rms_g = 0.0f, gh0 = 0.0f, gh1 = 0.0f;
        if (!is_uniform) {
            const float sq_g = warp_reduce_sum(g0 * g0 + g1 * g1);
            inv_rms_g = rsqrtf(sq_g * (1.0f / 64.0f) + eps);
            gh0 = g0 * inv_rms_g;
            gh1 = g1 * inv_rms_g;
        }
        float inv_rms_u = 0.0f, uh0 = 0.0f, uh1 = 0.0f;
        if (is_decoupled) {
            const float sq_u = warp_reduce_sum(u0 * u0 + u1 * u1);
            inv_rms_u = rsqrtf(sq_u * (1.0f / 64.0f) + eps);
            uh0 = u0 * inv_rms_u;
            uh1 = u1 * inv_rms_u;
        }

        float c0[K_TOP], c1[K_TOP], logits_g[K_TOP], logits_u[K_TOP];
        const int tok_code_base = n * (K_TOP * D_FF) + g * GROUP_SIZE;
        const float* sp_row = s_prior + n * K_TOP;

        #pragma unroll
        for (int k = 0; k < K_TOP; ++k) {
            const int coff = tok_code_base + k * D_FF;
            c0[k] = to_f32(codes[coff + lane]);
            c1[k] = to_f32(codes[coff + lane + 32]);
            if (!is_uniform) {
                const float dot_g = warp_reduce_sum(gh0 * c0[k] + gh1 * c1[k]) * INV_SQRT_G;
                logits_g[k] = sp_row[k] + dot_g;
                if (is_decoupled) {
                    const float dot_u = warp_reduce_sum(uh0 * c0[k] + uh1 * c1[k]) * INV_SQRT_G;
                    logits_u[k] = sp_row[k] + dot_u;
                }
            }
        }

        float p_g[K_TOP], p_u[K_TOP];
        if (is_uniform) {
            #pragma unroll
            for (int k = 0; k < K_TOP; ++k) {
                p_g[k] = 0.25f;
                p_u[k] = 0.25f;
            }
        } else {
            float mg = fmaxf(fmaxf(logits_g[0], logits_g[1]), fmaxf(logits_g[2], logits_g[3]));
            float eg0 = expf(logits_g[0] - mg);
            float eg1 = expf(logits_g[1] - mg);
            float eg2 = expf(logits_g[2] - mg);
            float eg3 = expf(logits_g[3] - mg);
            float inv_sg = 1.0f / (eg0 + eg1 + eg2 + eg3);
            p_g[0] = eg0 * inv_sg;
            p_g[1] = eg1 * inv_sg;
            p_g[2] = eg2 * inv_sg;
            p_g[3] = eg3 * inv_sg;

            if (is_decoupled) {
                float mu = fmaxf(fmaxf(logits_u[0], logits_u[1]), fmaxf(logits_u[2], logits_u[3]));
                float eu0 = expf(logits_u[0] - mu);
                float eu1 = expf(logits_u[1] - mu);
                float eu2 = expf(logits_u[2] - mu);
                float eu3 = expf(logits_u[3] - mu);
                float inv_su = 1.0f / (eu0 + eu1 + eu2 + eu3);
                p_u[0] = eu0 * inv_su;
                p_u[1] = eu1 * inv_su;
                p_u[2] = eu2 * inv_su;
                p_u[3] = eu3 * inv_su;
            } else {
                #pragma unroll
                for (int k = 0; k < K_TOP; ++k) p_u[k] = p_g[k];
            }
        }

        const float mix_g0 = p_g[0] * c0[0] + p_g[1] * c0[1] + p_g[2] * c0[2] + p_g[3] * c0[3];
        const float mix_g1 = p_g[0] * c1[0] + p_g[1] * c1[1] + p_g[2] * c1[2] + p_g[3] * c1[3];
        const float mix_u0 = is_decoupled
            ? (p_u[0] * c0[0] + p_u[1] * c0[1] + p_u[2] * c0[2] + p_u[3] * c0[3])
            : mix_g0;
        const float mix_u1 = is_decoupled
            ? (p_u[0] * c1[0] + p_u[1] * c1[1] + p_u[2] * c1[2] + p_u[3] * c1[3])
            : mix_g1;

        const float g_fac0 = is_mult ? (1.0f + gs * mix_g0) : 1.0f;
        const float g_fac1 = is_mult ? (1.0f + gs * mix_g1) : 1.0f;
        const float gm0 = is_mult ? (g0 * g_fac0) : (g0 + gs * mix_g0);
        const float gm1 = is_mult ? (g1 * g_fac1) : (g1 + gs * mix_g1);
        const float sm0 = 1.0f + gc * mix_u0;
        const float sm1 = 1.0f + gc * mix_u1;

        const float sig0 = 1.0f / (1.0f + expf(-gm0));
        const float sig1 = 1.0f / (1.0f + expf(-gm1));
        const float silu0 = gm0 * sig0;
        const float silu1 = gm1 * sig1;
        const float dsilu0 = sig0 * (1.0f + gm0 * (1.0f - sig0));
        const float dsilu1 = sig1 * (1.0f + gm1 * (1.0f - sig1));

        // Gradients through SwiGLU & FiLM
        const float d_gm0 = da0 * (u0 * sm0) * dsilu0;
        const float d_gm1 = da1 * (u1 * sm1) * dsilu1;
        const float d_sm0 = da0 * silu0 * u0;
        const float d_sm1 = da1 * silu1 * u1;

        const float d_g_dir0 = is_mult ? (d_gm0 * g_fac0) : d_gm0;
        const float d_g_dir1 = is_mult ? (d_gm1 * g_fac1) : d_gm1;
        const float d_u_dir0 = da0 * silu0 * sm0;
        const float d_u_dir1 = da1 * silu1 * sm1;

        const float d_gs_mix0 = is_mult ? (d_gm0 * g0) : d_gm0;
        const float d_gs_mix1 = is_mult ? (d_gm1 * g1) : d_gm1;

        // Register-accumulate per-group gain gradients across strided tokens
        acc_dgs += warp_reduce_sum(d_gs_mix0 * mix_g0 + d_gs_mix1 * mix_g1);
        acc_dgc += warp_reduce_sum(d_sm0 * mix_u0 + d_sm1 * mix_u1);

        const float d_mix_g0 = d_gs_mix0 * gs;
        const float d_mix_g1 = d_gs_mix1 * gs;
        const float d_mix_u0 = d_sm0 * gc;
        const float d_mix_u1 = d_sm1 * gc;

        float d_logit_g[K_TOP], d_logit_u[K_TOP];
        if (is_uniform) {
            #pragma unroll
            for (int k = 0; k < K_TOP; ++k) {
                d_logit_g[k] = 0.0f;
                d_logit_u[k] = 0.0f;
            }
        } else if (!is_decoupled) {
            const float d_mix0 = d_mix_g0 + d_mix_u0;
            const float d_mix1 = d_mix_g1 + d_mix_u1;
            float d_p[K_TOP];
            #pragma unroll
            for (int k = 0; k < K_TOP; ++k) {
                d_p[k] = warp_reduce_sum(d_mix0 * c0[k] + d_mix1 * c1[k]);
            }
            const float dot_p_dp = p_g[0] * d_p[0] + p_g[1] * d_p[1] + p_g[2] * d_p[2] + p_g[3] * d_p[3];
            #pragma unroll
            for (int k = 0; k < K_TOP; ++k) {
                d_logit_g[k] = p_g[k] * (d_p[k] - dot_p_dp);
                d_logit_u[k] = 0.0f;
            }
        } else {
            float d_pg[K_TOP], d_pu[K_TOP];
            #pragma unroll
            for (int k = 0; k < K_TOP; ++k) {
                d_pg[k] = warp_reduce_sum(d_mix_g0 * c0[k] + d_mix_g1 * c1[k]);
                d_pu[k] = warp_reduce_sum(d_mix_u0 * c0[k] + d_mix_u1 * c1[k]);
            }
            const float dot_pg = p_g[0] * d_pg[0] + p_g[1] * d_pg[1] + p_g[2] * d_pg[2] + p_g[3] * d_pg[3];
            const float dot_pu = p_u[0] * d_pu[0] + p_u[1] * d_pu[1] + p_u[2] * d_pu[2] + p_u[3] * d_pu[3];
            #pragma unroll
            for (int k = 0; k < K_TOP; ++k) {
                d_logit_g[k] = p_g[k] * (d_pg[k] - dot_pg);
                d_logit_u[k] = p_u[k] * (d_pu[k] - dot_pu);
            }
        }

        // Write d_codes and accumulate d_gh / d_uh
        float d_gh0 = 0.0f, d_gh1 = 0.0f;
        float d_uh0 = 0.0f, d_uh1 = 0.0f;
        #pragma unroll
        for (int k = 0; k < K_TOP; ++k) {
            const float dlg_s = d_logit_g[k] * INV_SQRT_G;
            const float dlu_s = d_logit_u[k] * INV_SQRT_G;
            d_gh0 += dlg_s * c0[k];
            d_gh1 += dlg_s * c1[k];
            if (is_decoupled) {
                d_uh0 += dlu_s * c0[k];
                d_uh1 += dlu_s * c1[k];
            }
            const int coff = tok_code_base + k * D_FF;
            const float dc0 = p_g[k] * d_mix_g0 + p_u[k] * d_mix_u0 + dlg_s * gh0 + (is_decoupled ? dlu_s * uh0 : 0.0f);
            const float dc1 = p_g[k] * d_mix_g1 + p_u[k] * d_mix_u1 + dlg_s * gh1 + (is_decoupled ? dlu_s * uh1 : 0.0f);
            d_codes[coff + lane] = from_f32<code_t>(dc0);
            d_codes[coff + lane + 32] = from_f32<code_t>(dc1);
        }

        // Backprop through per-64-channel RMSNorm into d_gate (and d_up when decoupled)
        if (!is_uniform) {
            const float c_rms_g = warp_reduce_sum(d_gh0 * gh0 + d_gh1 * gh1) * (1.0f / 64.0f);
            d_gate[i0] = from_f32<scalar_t>(d_g_dir0 + inv_rms_g * (d_gh0 - gh0 * c_rms_g));
            d_gate[i1] = from_f32<scalar_t>(d_g_dir1 + inv_rms_g * (d_gh1 - gh1 * c_rms_g));
        } else {
            d_gate[i0] = from_f32<scalar_t>(d_g_dir0);
            d_gate[i1] = from_f32<scalar_t>(d_g_dir1);
        }
        if (is_decoupled) {
            const float c_rms_u = warp_reduce_sum(d_uh0 * uh0 + d_uh1 * uh1) * (1.0f / 64.0f);
            d_up[i0] = from_f32<scalar_t>(d_u_dir0 + inv_rms_u * (d_uh0 - uh0 * c_rms_u));
            d_up[i1] = from_f32<scalar_t>(d_u_dir1 + inv_rms_u * (d_uh1 - uh1 * c_rms_u));
        } else {
            d_up[i0] = from_f32<scalar_t>(d_u_dir0);
            d_up[i1] = from_f32<scalar_t>(d_u_dir1);
        }

        // Reduce d_s_prior[n, 0..3] across the 8 warps in shared memory (zero atomics!)
        if (lane < K_TOP) {
            sh_sp[g][lane] = d_logit_g[lane] + d_logit_u[lane];
        }
        __syncthreads();
        if (g == 0 && lane < K_TOP) {
            float s = 0.0f;
            #pragma unroll
            for (int gg = 0; gg < N_GROUPS; ++gg) s += sh_sp[gg][lane];
            d_s_prior[n * K_TOP + lane] = s;
        }
        __syncthreads();
    }

    // One atomicAdd per (CTA, group) at kernel exit
    if (mode_id != 2 && lane == 0) {
        atomicAdd(d_gain_shift + g, acc_dgs);
        atomicAdd(d_gain_scale + g, acc_dgc);
    }
}

void check_inputs(
    const torch::Tensor& gate, const torch::Tensor& up, const torch::Tensor& codes,
    const torch::Tensor& prior, const torch::Tensor& shift, const torch::Tensor& scale,
    int64_t mode
) {
    TORCH_CHECK(gate.is_cuda() && up.device() == gate.device() && codes.device() == gate.device()
                && prior.device() == gate.device() && shift.device() == gate.device()
                && scale.device() == gate.device(), "Expected inputs on the same CUDA device");
    TORCH_CHECK(gate.dim() == 2 && gate.size(1) == D_FF && up.sizes() == gate.sizes()
                && up.scalar_type() == gate.scalar_type(), "Expected matching gate and up [N, 512]");
    const auto n = gate.size(0);
    TORCH_CHECK(codes.dim() == 4 && codes.size(0) == n && codes.size(1) == K_TOP
                && codes.size(2) == N_GROUPS && codes.size(3) == GROUP_SIZE, "Expected codes [N, 4, 8, 64]");
    TORCH_CHECK(prior.dim() == 2 && prior.size(0) == n && prior.size(1) == K_TOP
                && shift.numel() == N_GROUPS && scale.numel() == N_GROUPS, "Invalid prior or gains");
    TORCH_CHECK(mode >= 0 && mode <= 6, "Invalid conditioning mode");
    TORCH_CHECK(n <= INT_MAX / (K_TOP * D_FF), "Too many rows for 32-bit indexing");
}

}  // namespace

torch::Tensor film_swiglu_fwd(
    torch::Tensor gate,
    torch::Tensor up,
    torch::Tensor codes,
    torch::Tensor s_prior,
    torch::Tensor gain_shift,
    torch::Tensor gain_scale,
    double eps,
    int64_t mode_id
) {

    check_inputs(gate, up, codes, s_prior, gain_shift, gain_scale, mode_id);
    at::cuda::CUDAGuard device_guard(gate.device());
    if (gate.stride(1) != 1) gate = gate.contiguous();
    if (up.stride(1) != 1) up = up.contiguous();
    codes = codes.contiguous();
    s_prior = s_prior.to(torch::kFloat32).contiguous();
    gain_shift = gain_shift.to(torch::kFloat32).contiguous();
    gain_scale = gain_scale.to(torch::kFloat32).contiguous();

    const int N = static_cast<int>(gate.size(0));
    const int64_t gate_stride = gate.stride(0);
    const int64_t up_stride = up.stride(0);
    auto act_out = torch::empty({N, D_FF}, gate.options());
    if (N == 0) return act_out;

    auto stream = at::cuda::getCurrentCUDAStream();
    dim3 grid(N);
    dim3 block(N_GROUPS * 32);

    if (gate.scalar_type() == at::kBFloat16 && codes.scalar_type() == at::kBFloat16) {
        kestrel_film_swiglu_fwd_kernel<at::BFloat16, at::BFloat16><<<grid, block, 0, stream>>>(
            gate.data_ptr<at::BFloat16>(), up.data_ptr<at::BFloat16>(), codes.data_ptr<at::BFloat16>(),
            s_prior.data_ptr<float>(), gain_shift.data_ptr<float>(), gain_scale.data_ptr<float>(),
            act_out.data_ptr<at::BFloat16>(), N, gate_stride, up_stride, static_cast<float>(eps), static_cast<int>(mode_id)
        );
    } else if (gate.scalar_type() == at::kBFloat16 && codes.scalar_type() == at::kFloat) {
        kestrel_film_swiglu_fwd_kernel<at::BFloat16, float><<<grid, block, 0, stream>>>(
            gate.data_ptr<at::BFloat16>(), up.data_ptr<at::BFloat16>(), codes.data_ptr<float>(),
            s_prior.data_ptr<float>(), gain_shift.data_ptr<float>(), gain_scale.data_ptr<float>(),
            act_out.data_ptr<at::BFloat16>(), N, gate_stride, up_stride, static_cast<float>(eps), static_cast<int>(mode_id)
        );
    } else if (gate.scalar_type() == at::kFloat && codes.scalar_type() == at::kFloat) {
        kestrel_film_swiglu_fwd_kernel<float, float><<<grid, block, 0, stream>>>(
            gate.data_ptr<float>(), up.data_ptr<float>(), codes.data_ptr<float>(),
            s_prior.data_ptr<float>(), gain_shift.data_ptr<float>(), gain_scale.data_ptr<float>(),
            act_out.data_ptr<float>(), N, gate_stride, up_stride, static_cast<float>(eps), static_cast<int>(mode_id)
        );
    } else if (gate.scalar_type() == at::kFloat && codes.scalar_type() == at::kBFloat16) {
        kestrel_film_swiglu_fwd_kernel<float, at::BFloat16><<<grid, block, 0, stream>>>(
            gate.data_ptr<float>(), up.data_ptr<float>(), codes.data_ptr<at::BFloat16>(),
            s_prior.data_ptr<float>(), gain_shift.data_ptr<float>(), gain_scale.data_ptr<float>(),
            act_out.data_ptr<float>(), N, gate_stride, up_stride, static_cast<float>(eps), static_cast<int>(mode_id)
        );
    } else {
        TORCH_CHECK(false, "Unsupported dtypes for kestrel_film_swiglu_fwd");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return act_out;
}

std::vector<torch::Tensor> film_swiglu_bwd(
    torch::Tensor gate,
    torch::Tensor up,
    torch::Tensor codes,
    torch::Tensor s_prior,
    torch::Tensor gain_shift,
    torch::Tensor gain_scale,
    torch::Tensor d_act,
    double eps,
    int64_t mode_id
) {
    check_inputs(gate, up, codes, s_prior, gain_shift, gain_scale, mode_id);
    at::cuda::CUDAGuard device_guard(gate.device());
    if (gate.stride(1) != 1) gate = gate.contiguous();
    if (up.stride(1) != 1) up = up.contiguous();
    codes = codes.contiguous();
    TORCH_CHECK(d_act.device() == gate.device() && d_act.sizes() == gate.sizes(), "Invalid output gradient");
    d_act = d_act.to(gate.scalar_type()).contiguous();
    s_prior = s_prior.to(torch::kFloat32).contiguous();
    gain_shift = gain_shift.to(torch::kFloat32).contiguous();
    gain_scale = gain_scale.to(torch::kFloat32).contiguous();

    const int N = static_cast<int>(gate.size(0));
    const int64_t gate_stride = gate.stride(0);
    const int64_t up_stride = up.stride(0);
    auto d_gate = torch::empty({N, D_FF}, gate.options());
    auto d_up = torch::empty({N, D_FF}, up.options());
    auto d_codes = torch::empty_like(codes);
    auto d_s_prior = torch::empty_like(s_prior);
    auto d_gain_shift = torch::zeros_like(gain_shift);
    auto d_gain_scale = torch::zeros_like(gain_scale);

    if (N == 0) return {d_gate, d_up, d_codes, d_s_prior, d_gain_shift, d_gain_scale};

    auto stream = at::cuda::getCurrentCUDAStream();
    const int n_blocks = N < 512 ? N : 512;
    dim3 grid(n_blocks);
    dim3 block(N_GROUPS * 32);

    if (gate.scalar_type() == at::kBFloat16 && codes.scalar_type() == at::kBFloat16) {
        kestrel_film_swiglu_bwd_kernel<at::BFloat16, at::BFloat16><<<grid, block, 0, stream>>>(
            gate.data_ptr<at::BFloat16>(), up.data_ptr<at::BFloat16>(), codes.data_ptr<at::BFloat16>(),
            s_prior.data_ptr<float>(), gain_shift.data_ptr<float>(), gain_scale.data_ptr<float>(),
            d_act.data_ptr<at::BFloat16>(), d_gate.data_ptr<at::BFloat16>(), d_up.data_ptr<at::BFloat16>(),
            d_codes.data_ptr<at::BFloat16>(), d_s_prior.data_ptr<float>(),
            d_gain_shift.data_ptr<float>(), d_gain_scale.data_ptr<float>(),
            N, gate_stride, up_stride, static_cast<float>(eps), static_cast<int>(mode_id)
        );
    } else if (gate.scalar_type() == at::kBFloat16 && codes.scalar_type() == at::kFloat) {
        kestrel_film_swiglu_bwd_kernel<at::BFloat16, float><<<grid, block, 0, stream>>>(
            gate.data_ptr<at::BFloat16>(), up.data_ptr<at::BFloat16>(), codes.data_ptr<float>(),
            s_prior.data_ptr<float>(), gain_shift.data_ptr<float>(), gain_scale.data_ptr<float>(),
            d_act.data_ptr<at::BFloat16>(), d_gate.data_ptr<at::BFloat16>(), d_up.data_ptr<at::BFloat16>(),
            d_codes.data_ptr<float>(), d_s_prior.data_ptr<float>(),
            d_gain_shift.data_ptr<float>(), d_gain_scale.data_ptr<float>(),
            N, gate_stride, up_stride, static_cast<float>(eps), static_cast<int>(mode_id)
        );
    } else if (gate.scalar_type() == at::kFloat && codes.scalar_type() == at::kFloat) {
        kestrel_film_swiglu_bwd_kernel<float, float><<<grid, block, 0, stream>>>(
            gate.data_ptr<float>(), up.data_ptr<float>(), codes.data_ptr<float>(),
            s_prior.data_ptr<float>(), gain_shift.data_ptr<float>(), gain_scale.data_ptr<float>(),
            d_act.data_ptr<float>(), d_gate.data_ptr<float>(), d_up.data_ptr<float>(),
            d_codes.data_ptr<float>(), d_s_prior.data_ptr<float>(),
            d_gain_shift.data_ptr<float>(), d_gain_scale.data_ptr<float>(),
            N, gate_stride, up_stride, static_cast<float>(eps), static_cast<int>(mode_id)
        );
    } else if (gate.scalar_type() == at::kFloat && codes.scalar_type() == at::kBFloat16) {
        kestrel_film_swiglu_bwd_kernel<float, at::BFloat16><<<grid, block, 0, stream>>>(
            gate.data_ptr<float>(), up.data_ptr<float>(), codes.data_ptr<at::BFloat16>(),
            s_prior.data_ptr<float>(), gain_shift.data_ptr<float>(), gain_scale.data_ptr<float>(),
            d_act.data_ptr<float>(), d_gate.data_ptr<float>(), d_up.data_ptr<float>(),
            d_codes.data_ptr<at::BFloat16>(), d_s_prior.data_ptr<float>(),
            d_gain_shift.data_ptr<float>(), d_gain_scale.data_ptr<float>(),
            N, gate_stride, up_stride, static_cast<float>(eps), static_cast<int>(mode_id)
        );
    } else {
        TORCH_CHECK(false, "Unsupported dtypes for kestrel_film_swiglu_bwd");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {d_gate, d_up, d_codes, d_s_prior, d_gain_shift, d_gain_scale};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("film_swiglu_fwd", &film_swiglu_fwd, "Kestrel-25M fused single-warp FiLM + SwiGLU forward");
    m.def("film_swiglu_bwd", &film_swiglu_bwd, "Kestrel-25M fused single-warp FiLM + SwiGLU backward");
}
