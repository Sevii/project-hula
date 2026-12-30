// Fused Blackwell (sm_120) CUDA Kernels for Firefly-27M (Kuramoto Phase-Synchronized Unitary Oscillator Loop).
//
// Zero-atomic, 100% deterministic forward & backward kernels supporting BF16 and FP32 with FP32 internal math:
//   1. firefly_kuramoto_step       : Fused rank-32 Kuramoto coupling + atan2 phase wrap + unitary 2x2 lane rotation + RMSNorm
//   2. firefly_unitary_rot_add     : Fused unitary 2x2 lane rotation + residual add (eliminates FP32 l_rot activation)
//   3. firefly_qnorm_rope_phase    : Fused transpose(1,2) + head RMSNorm + 50% partial RoPE + 50% Content-NoPE phase rotation
//   4. firefly_theta_sin_mean      : Fused sin(theta).mean(dim=-2) -> BF16/FP32 for dynamic query phase head
//   5. firefly_rms_free            : Vectorized parameter-free RMSNorm
//   6. firefly_mhc_prep            : Fused parameter-free RMS(lanes) + RMS(lanes.mean(-2) - h_sync) for Gear A mHC
//   7. firefly_lane_combine_rmsnorm: Fused sum_k(alpha_k * lanes_k) + RMSNorm(weight) for Gear A attention input
//   8. firefly_swiglu              : Vectorized bf16x2/fp32 SwiGLU (silu(gate) * up)

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cmath>
#include <vector>

namespace {

constexpr float PI_F = 3.14159265358979323846f;

__device__ __forceinline__ float load_f(const float* p, size_t i) { return p[i]; }
__device__ __forceinline__ float load_f(const __nv_bfloat16* p, size_t i) { return __bfloat162float(p[i]); }
__device__ __forceinline__ void store_f(float* p, size_t i, float v) { p[i] = v; }
__device__ __forceinline__ void store_f(__nv_bfloat16* p, size_t i, float v) { p[i] = __float2bfloat16(v); }

__device__ __forceinline__ float2 load_pair(const float* p, size_t pair_idx) {
    return reinterpret_cast<const float2*>(p)[pair_idx];
}
__device__ __forceinline__ float2 load_pair(const __nv_bfloat16* p, size_t pair_idx) {
    __nv_bfloat162 v = reinterpret_cast<const __nv_bfloat162*>(p)[pair_idx];
    return __bfloat1622float2(v);
}
__device__ __forceinline__ void store_pair(float* p, size_t pair_idx, float a, float b) {
    reinterpret_cast<float2*>(p)[pair_idx] = make_float2(a, b);
}
__device__ __forceinline__ void store_pair(__nv_bfloat16* p, size_t pair_idx, float a, float b) {
    reinterpret_cast<__nv_bfloat162*>(p)[pair_idx] = __floats2bfloat162_rn(a, b);
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffff, v, off);
    }
    return v;
}

template <int WARPS>
__device__ __forceinline__ float block_sum_256(float v, float* smem_warp) {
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

// ============================================================================
// Op 1: firefly_kuramoto_step (K=4, n_osc=256, R=32 specialized fast path)
// ============================================================================
// Note: 2 * K * R = 2 * 4 * 32 = 256 == n_osc! Every thread maps 1-to-1 to:
//   - oscillator index i in [0, 255] during trig, omega, rotation & RMSNorm phases
//   - (is_cos, k, r) in [0..1] x [0..3] x [0..31] during rank-32 coupling projections

template <typename T>
__global__ void kuramoto_step_fwd_fast_kernel(
    const T* __restrict__ lanes,       // [N, 4, 512]
    const float* __restrict__ theta,   // [N, 4, 256]
    const T* __restrict__ omega_raw,   // [N, 4, 256]
    const float* __restrict__ b_omega, // [4, 256]
    const float* __restrict__ a_osc,   // [256, 32]
    const float* __restrict__ b_osc,   // [256, 32]
    const float* __restrict__ g_lane,  // [4, 4]
    float* __restrict__ theta_next,    // [N, 4, 256]
    float* __restrict__ d_theta_out,   // [N, 4, 256]
    T* __restrict__ u_rot,             // [N, 4, 512]
    float* __restrict__ rstd_out,      // [N, 4]
    float eps,
    bool uncoupled
) {
    constexpr int K = 4;
    constexpr int NOSC = 256;
    constexpr int R = 32;
    constexpr float INV_SQRT_R = 0.17677669529663689f; // 1 / sqrt(32)

    const int n = blockIdx.x;
    const int tid = threadIdx.x; // 0..255

    __shared__ float s_sc[2][K][NOSC]; // [0]=sin, [1]=cos
    __shared__ float s_scb[2][K][R];   // [0]=sb,  [1]=cb
    __shared__ float s_proj[2][K][R];  // [0]=sp,  [1]=cp
    __shared__ float s_g[K][K];
    __shared__ float s_warp[8];

    if (tid < 16) {
        s_g[tid >> 2][tid & 3] = g_lane[tid];
    }

    float th[K];
    float om[K];
    float st[K];
    float ct[K];

    const size_t base_th = (size_t)n * (K * NOSC);
    #pragma unroll
    for (int k = 0; k < K; ++k) {
        const size_t idx = base_th + (size_t)k * NOSC + tid;
        const float t_val = theta[idx];
        th[k] = t_val;
        const float o_in = load_f(omega_raw, idx) + b_omega[k * NOSC + tid];
        om[k] = 0.5f * tanhf(o_in);
        if (!uncoupled) {
            float s, c;
            __sincosf(t_val, &s, &c);
            st[k] = s;
            ct[k] = c;
            s_sc[0][k][tid] = s;
            s_sc[1][k][tid] = c;
        }
    }

    float dth[K];
    if (uncoupled) {
        #pragma unroll
        for (int k = 0; k < K; ++k) {
            dth[k] = om[k];
        }
    } else {
        __syncthreads();
        // Phase 1: sb/cb = sc @ b_osc. tid -> (is_cos, k, r), coalesced b_osc[j*32 + r]
        const int is_cos = tid >> 7;
        const int pk = (tid >> 5) & 3;
        const int pr = tid & 31;
        float acc = 0.0f;
        const float* sc_row = s_sc[is_cos][pk];
        #pragma unroll 4
        for (int j = 0; j < NOSC; ++j) {
            acc = fmaf(sc_row[j], __ldg(b_osc + j * R + pr), acc);
        }
        s_scb[is_cos][pk][pr] = acc;
        __syncthreads();

        // Phase 2: s_proj[k, r] = sum_l g_lane[l, k] * sb[l, r]
        float p_val = 0.0f;
        #pragma unroll
        for (int l = 0; l < K; ++l) {
            p_val = fmaf(s_g[l][pk], s_scb[is_cos][l][pr], p_val);
        }
        s_proj[is_cos][pk][pr] = p_val;
        __syncthreads();

        // Phase 3: sa[k] = sum_r sp[k, r] * a_osc[i, r], ca[k] = sum_r cp[k, r] * a_osc[i, r]
        float sa[K] = {0.0f, 0.0f, 0.0f, 0.0f};
        float ca[K] = {0.0f, 0.0f, 0.0f, 0.0f};
        const float4* a_row4 = reinterpret_cast<const float4*>(a_osc + tid * R);
        #pragma unroll
        for (int r4 = 0; r4 < R / 4; ++r4) {
            const float4 a4 = __ldg(a_row4 + r4);
            const int r0 = r4 * 4;
            #pragma unroll
            for (int k = 0; k < K; ++k) {
                sa[k] = fmaf(s_proj[0][k][r0 + 0], a4.x, sa[k]);
                sa[k] = fmaf(s_proj[0][k][r0 + 1], a4.y, sa[k]);
                sa[k] = fmaf(s_proj[0][k][r0 + 2], a4.z, sa[k]);
                sa[k] = fmaf(s_proj[0][k][r0 + 3], a4.w, sa[k]);
                ca[k] = fmaf(s_proj[1][k][r0 + 0], a4.x, ca[k]);
                ca[k] = fmaf(s_proj[1][k][r0 + 1], a4.y, ca[k]);
                ca[k] = fmaf(s_proj[1][k][r0 + 2], a4.z, ca[k]);
                ca[k] = fmaf(s_proj[1][k][r0 + 3], a4.w, ca[k]);
            }
        }
        #pragma unroll
        for (int k = 0; k < K; ++k) {
            const float kur = sa[k] * ct[k] - ca[k] * st[k];
            dth[k] = om[k] + kur * INV_SQRT_R;
        }
    }

    // Phase 4: atan2 phase wrap + unitary 2x2 planar lane rotation + parameter-free RMSNorm
    const size_t base_pair = (size_t)n * (K * NOSC);
    #pragma unroll
    for (int k = 0; k < K; ++k) {
        const size_t idx = base_th + (size_t)k * NOSC + tid;
        const float d = dth[k];
        d_theta_out[idx] = d;

        float s_sum, c_sum;
        sincosf(th[k] + d, &s_sum, &c_sum);
        theta_next[idx] = atan2f(s_sum, c_sum);

        float sd, cd;
        sincosf(d, &sd, &cd);
        const float2 lv = load_pair(lanes, base_pair + (size_t)k * NOSC + tid);
        const float re = lv.x * cd - lv.y * sd;
        const float ro = lv.x * sd + lv.y * cd;

        const float sum_sq = block_sum_256<8>(re * re + ro * ro, s_warp);
        const float rstd = rsqrtf(sum_sq * (1.0f / (float)(2 * NOSC)) + eps);
        store_pair(u_rot, base_pair + (size_t)k * NOSC + tid, re * rstd, ro * rstd);
        if (tid == 0 && rstd_out != nullptr) {
            rstd_out[(size_t)n * K + k] = rstd;
        }
    }
}

template <typename T>
__global__ __launch_bounds__(256, 2) void kuramoto_step_bwd_fast_kernel(
    const T* __restrict__ lanes,          // [N, 4, 512]
    const float* __restrict__ theta,      // [N, 4, 256]
    const T* __restrict__ omega_raw,      // [N, 4, 256]
    const float* __restrict__ b_omega,    // [4, 256]
    const float* __restrict__ a_osc,      // [256, 32]
    const float* __restrict__ b_osc,      // [256, 32]
    const float* __restrict__ g_lane,     // [4, 4]
    const float* __restrict__ d_theta,    // [N, 4, 256]
    const float* __restrict__ rstd_buf,   // [N, 4]
    const float* __restrict__ g_th_next,  // [N, 4, 256] or nullptr
    const float* __restrict__ g_d_theta,  // [N, 4, 256] or nullptr
    const T* __restrict__ g_u_rot,        // [N, 4, 512] or nullptr
    T* __restrict__ d_lanes,              // [N, 4, 512]
    float* __restrict__ d_theta_in,       // [N, 4, 256]
    T* __restrict__ d_omega_raw,          // [N, 4, 256]
    float* __restrict__ part_bo,          // [G, 4, 256]
    float* __restrict__ part_a,           // [G, 256, 32]
    float* __restrict__ part_b,           // [G, 256, 32]
    float* __restrict__ part_g,           // [G, 4, 4]
    int N,
    bool uncoupled
) {
    constexpr int K = 4;
    constexpr int NOSC = 256;
    constexpr int R = 32;
    constexpr float INV_SQRT_R = 0.17677669529663689f;

    const int bid = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const int lane_id = tid & 31;
    const int wid = tid >> 5;

    __shared__ float s_buf[2][K][NOSC];  // reused: (sin, cos) then (g_sa, g_ca)
    __shared__ float s_scb[2][K][R];     // (sb, cb)
    __shared__ float s_proj[2][K][R];    // reused: (sp, cp) then (g_sp, g_cp)
    __shared__ float s_gscb[2][K][R];    // (g_sb, g_cb)
    __shared__ float s_g[K][K];
    __shared__ float s_acc_g[K][K];
    __shared__ float s_warp[8];

    if (tid < 16) {
        const int r = tid >> 2;
        const int c = tid & 3;
        s_g[r][c] = g_lane[tid];
        s_acc_g[r][c] = 0.0f;
    }

    float acc_bo[K] = {0.0f, 0.0f, 0.0f, 0.0f};
    float* pa_base = nullptr;
    float* pb_base = nullptr;
    if (!uncoupled) {
        // Coalesced [G, R, NOSC] layout: consecutive threads tid=0..255 hit consecutive floats!
        pa_base = part_a + (size_t)bid * (R * NOSC) + tid;
        pb_base = part_b + (size_t)bid * (R * NOSC) + tid;
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            pa_base[r * NOSC] = 0.0f;
            pb_base[r * NOSC] = 0.0f;
        }
    }
    __syncthreads();

    const int is_hi = tid >> 7;
    const int pk = (tid >> 5) & 3;
    const int pr = tid & 31;

    for (int n = bid; n < N; n += gridDim.x) {
        const size_t base_th = (size_t)n * (K * NOSC);
        const size_t base_pair = base_th;

        float g_dth[K];
        float g_tn[K];

        // 1. Backprop through u_rot (RMSNorm + unitary 2x2 rotation) + omega tanh
        #pragma unroll
        for (int k = 0; k < K; ++k) {
            const size_t idx = base_th + (size_t)k * NOSC + tid;
            float g_urot_dth = 0.0f;
            if (g_u_rot != nullptr) {
                const float d = d_theta[idx];
                float sd, cd;
                sincosf(d, &sd, &cd);
                const float2 lv = load_pair(lanes, base_pair + (size_t)k * NOSC + tid);
                const float re = lv.x * cd - lv.y * sd;
                const float ro = lv.x * sd + lv.y * cd;
                const float2 gu = load_pair(g_u_rot, base_pair + (size_t)k * NOSC + tid);

                const float dot = block_sum_256<8>(gu.x * re + gu.y * ro, s_warp);
                const float rstd = rstd_buf[(size_t)n * K + k];
                const float coeff = dot * (rstd * rstd) * (1.0f / (float)(2 * NOSC));
                const float glre = rstd * (gu.x - coeff * re);
                const float glro = rstd * (gu.y - coeff * ro);

                const float dle = glre * cd + glro * sd;
                const float dlo = -glre * sd + glro * cd;
                store_pair(d_lanes, base_pair + (size_t)k * NOSC + tid, dle, dlo);

                // Exact d(rstd)/d(d_theta) == 0 because rotation is unitary
                g_urot_dth = rstd * (-gu.x * ro + gu.y * re);
            } else {
                store_pair(d_lanes, base_pair + (size_t)k * NOSC + tid, 0.0f, 0.0f);
            }

            const float gtn = (g_th_next != nullptr) ? g_th_next[idx] : 0.0f;
            const float gdt = (g_d_theta != nullptr) ? g_d_theta[idx] : 0.0f;
            g_tn[k] = gtn;
            // d(atan2(sin(u), cos(u)))/du == 1.0 identically
            const float g_tot = gdt + gtn + g_urot_dth;
            g_dth[k] = g_tot;

            const float t_val = tanhf(load_f(omega_raw, idx) + __ldg(b_omega + k * NOSC + tid));
            const float g_om = g_tot * 0.5f * (1.0f - t_val * t_val);
            store_f(d_omega_raw, idx, g_om);
            acc_bo[k] += g_om;
        }

        if (uncoupled) {
            #pragma unroll
            for (int k = 0; k < K; ++k) {
                d_theta_in[base_th + (size_t)k * NOSC + tid] = g_tn[k];
            }
            continue;
        }

        // 2. Recompute sin/cos(theta) + sb, cb, sp, cp
        float st[K], ct[K];
        #pragma unroll
        for (int k = 0; k < K; ++k) {
            const float t_val = theta[base_th + (size_t)k * NOSC + tid];
            float s, c;
            __sincosf(t_val, &s, &c);
            st[k] = s;
            ct[k] = c;
            s_buf[0][k][tid] = s;
            s_buf[1][k][tid] = c;
        }
        __syncthreads();

        {
            float acc = 0.0f;
            const float* sc_row = s_buf[is_hi][pk];
            #pragma unroll 4
            for (int j = 0; j < NOSC; ++j) {
                acc = fmaf(sc_row[j], __ldg(b_osc + j * R + pr), acc);
            }
            s_scb[is_hi][pk][pr] = acc;
        }
        __syncthreads();

        {
            float p_val = 0.0f;
            #pragma unroll
            for (int l = 0; l < K; ++l) {
                p_val = fmaf(s_g[l][pk], s_scb[is_hi][l][pr], p_val);
            }
            s_proj[is_hi][pk][pr] = p_val;
        }
        __syncthreads();

        // 3. Recompute sa, ca + compute g_sa, g_ca, g_th_dir + accumulate part_a (L2-resident float4)
        float sa[K] = {0.0f, 0.0f, 0.0f, 0.0f};
        float ca[K] = {0.0f, 0.0f, 0.0f, 0.0f};
        const float4* a_row4 = reinterpret_cast<const float4*>(a_osc + tid * R);
        #pragma unroll
        for (int r4 = 0; r4 < R / 4; ++r4) {
            const float4 a4 = __ldg(a_row4 + r4);
            const int r0 = r4 * 4;
            #pragma unroll
            for (int k = 0; k < K; ++k) {
                sa[k] = fmaf(s_proj[0][k][r0 + 0], a4.x, sa[k]);
                sa[k] = fmaf(s_proj[0][k][r0 + 1], a4.y, sa[k]);
                sa[k] = fmaf(s_proj[0][k][r0 + 2], a4.z, sa[k]);
                sa[k] = fmaf(s_proj[0][k][r0 + 3], a4.w, sa[k]);
                ca[k] = fmaf(s_proj[1][k][r0 + 0], a4.x, ca[k]);
                ca[k] = fmaf(s_proj[1][k][r0 + 1], a4.y, ca[k]);
                ca[k] = fmaf(s_proj[1][k][r0 + 2], a4.z, ca[k]);
                ca[k] = fmaf(s_proj[1][k][r0 + 3], a4.w, ca[k]);
            }
        }

        float g_sa[K], g_ca[K];
        #pragma unroll
        for (int k = 0; k < K; ++k) {
            const float g_kur = g_dth[k] * INV_SQRT_R;
            g_sa[k] = g_kur * ct[k];
            g_ca[k] = -g_kur * st[k];
            // Fold g_th_dir directly into g_tn to avoid extra live registers
            g_tn[k] += g_kur * (-sa[k] * st[k] - ca[k] * ct[k]);
        }

        #pragma unroll
        for (int r = 0; r < R; ++r) {
            float da = pa_base[r * NOSC];
            #pragma unroll
            for (int k = 0; k < K; ++k) {
                da = fmaf(g_sa[k], s_proj[0][k][r], fmaf(g_ca[k], s_proj[1][k][r], da));
            }
            pa_base[r * NOSC] = da;
        }
        __syncthreads();

        // Overwrite s_buf with (g_sa, g_ca)
        #pragma unroll
        for (int k = 0; k < K; ++k) {
            s_buf[0][k][tid] = g_sa[k];
            s_buf[1][k][tid] = g_ca[k];
        }
        __syncthreads();

        // 4. Backprop through a_osc: g_sp, g_cp -> reuse s_proj
        {
            float acc = 0.0f;
            const float* ga_row = s_buf[is_hi][pk];
            #pragma unroll 4
            for (int j = 0; j < NOSC; ++j) {
                acc = fmaf(ga_row[j], __ldg(a_osc + j * R + pr), acc);
            }
            s_proj[is_hi][pk][pr] = acc;
        }
        __syncthreads();

        // 5. Backprop through g_lane + accumulate d_g_lane
        {
            float gs = 0.0f;
            #pragma unroll
            for (int k = 0; k < K; ++k) {
                gs = fmaf(s_g[pk][k], s_proj[is_hi][k][pr], gs);
            }
            s_gscb[is_hi][pk][pr] = gs;
        }
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int pair = wid * 2 + pass; // 0..15
            const int l = pair >> 2;
            const int k = pair & 3;
            const float prod = s_scb[0][l][lane_id] * s_proj[0][k][lane_id]
                             + s_scb[1][l][lane_id] * s_proj[1][k][lane_id];
            const float wsum = warp_sum(prod);
            if (lane_id == 0) {
                s_acc_g[l][k] += wsum;
            }
        }
        __syncthreads();

        // 6. Backprop through b_osc -> grad_theta_in AND accumulate part_b (coalesced [G, R, NOSC])
        float g_sin[K] = {0.0f, 0.0f, 0.0f, 0.0f};
        float g_cos[K] = {0.0f, 0.0f, 0.0f, 0.0f};
        const float4* b_row4 = reinterpret_cast<const float4*>(b_osc + tid * R);
        #pragma unroll
        for (int r4 = 0; r4 < R / 4; ++r4) {
            const float4 b4 = __ldg(b_row4 + r4);
            const int r0 = r4 * 4;
            #pragma unroll
            for (int k = 0; k < K; ++k) {
                g_sin[k] = fmaf(s_gscb[0][k][r0 + 0], b4.x, fmaf(s_gscb[0][k][r0 + 1], b4.y, fmaf(s_gscb[0][k][r0 + 2], b4.z, fmaf(s_gscb[0][k][r0 + 3], b4.w, g_sin[k]))));
                g_cos[k] = fmaf(s_gscb[1][k][r0 + 0], b4.x, fmaf(s_gscb[1][k][r0 + 1], b4.y, fmaf(s_gscb[1][k][r0 + 2], b4.z, fmaf(s_gscb[1][k][r0 + 3], b4.w, g_cos[k]))));
            }
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            float db = pb_base[r * NOSC];
            #pragma unroll
            for (int k = 0; k < K; ++k) {
                db = fmaf(st[k], s_gscb[0][k][r], fmaf(ct[k], s_gscb[1][k][r], db));
            }
            pb_base[r * NOSC] = db;
        }

        #pragma unroll
        for (int k = 0; k < K; ++k) {
            const float g_th = g_tn[k] + g_sin[k] * ct[k] - g_cos[k] * st[k];
            d_theta_in[base_th + (size_t)k * NOSC + tid] = g_th;
        }
        __syncthreads();
    }

    // Write per-block deterministic partials for b_omega & g_lane (part_a & part_b already accumulated)
    #pragma unroll
    for (int k = 0; k < K; ++k) {
        part_bo[(size_t)bid * (K * NOSC) + k * NOSC + tid] = acc_bo[k];
    }
    if (!uncoupled && tid < 16) {
        part_g[(size_t)bid * 16 + tid] = s_acc_g[tid >> 2][tid & 3];
    }
}

__global__ void reduce_rows_kernel(
    const float* __restrict__ partial, // [G, M]
    float* __restrict__ out,           // [M]
    int G,
    int M
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M) return;
    float acc = 0.0f;
    for (int g = 0; g < G; ++g) {
        acc += partial[(size_t)g * M + idx];
    }
    out[idx] = acc;
}

__global__ void reduce_rows_transpose_kernel(
    const float* __restrict__ partial, // [G, R, NOSC]
    float* __restrict__ out,           // [NOSC, R]
    int G,
    int R,
    int NOSC
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int M = R * NOSC;
    if (idx >= M) return;
    const int r = idx / NOSC;
    const int i = idx % NOSC;
    float acc = 0.0f;
    for (int g = 0; g < G; ++g) {
        acc += partial[(size_t)g * M + idx];
    }
    out[i * R + r] = acc;
}

// ============================================================================
// Op 2: firefly_unitary_rot_add
// ============================================================================

template <typename T>
__global__ void unitary_rot_add_fwd_kernel(
    const T* __restrict__ lanes,     // [M, 2*P]
    const float* __restrict__ dth,   // [M, P]
    const T* __restrict__ delta,     // [M, 2*P]
    T* __restrict__ out,             // [M, 2*P]
    int P
) {
    const int row = blockIdx.x;
    const size_t base = (size_t)row * P;
    for (int p = threadIdx.x; p < P; p += blockDim.x) {
        const float d = dth[base + p];
        float sd, cd;
        sincosf(d, &sd, &cd);
        const float2 lv = load_pair(lanes, base + p);
        const float2 dv = load_pair(delta, base + p);
        const float re = lv.x * cd - lv.y * sd + dv.x;
        const float ro = lv.x * sd + lv.y * cd + dv.y;
        store_pair(out, base + p, re, ro);
    }
}

template <typename T>
__global__ void unitary_rot_add_bwd_kernel(
    const T* __restrict__ lanes,      // [M, 2*P]
    const float* __restrict__ dth,    // [M, P]
    const T* __restrict__ grad_out,   // [M, 2*P]
    T* __restrict__ d_lanes,          // [M, 2*P]
    float* __restrict__ d_dth,        // [M, P]
    int P
) {
    const int row = blockIdx.x;
    const size_t base = (size_t)row * P;
    for (int p = threadIdx.x; p < P; p += blockDim.x) {
        const float d = dth[base + p];
        float sd, cd;
        sincosf(d, &sd, &cd);
        const float2 lv = load_pair(lanes, base + p);
        const float2 gv = load_pair(grad_out, base + p);
        const float dle = gv.x * cd + gv.y * sd;
        const float dlo = -gv.x * sd + gv.y * cd;
        store_pair(d_lanes, base + p, dle, dlo);
        const float re = lv.x * cd - lv.y * sd;
        const float ro = lv.x * sd + lv.y * cd;
        d_dth[base + p] = -gv.x * ro + gv.y * re;
    }
}

// ============================================================================
// Op 3: firefly_qnorm_rope_phase (head_dim=64, rotary_dim=32; 1 warp per head)
// ============================================================================

template <typename T, typename TW, typename TP>
__global__ void qnorm_rope_phase_fwd_kernel(
    const T* __restrict__ x_proj,    // [B, T, H, 64]
    const TW* __restrict__ norm_w,   // [64]
    const float* __restrict__ cos_p, // [T, 16]
    const float* __restrict__ sin_p, // [T, 16]
    const TP* __restrict__ phi_raw,  // [B, T, H, 16] or nullptr
    T* __restrict__ out,             // [B, H, T, 64]
    float* __restrict__ rstd_out,    // [B * T * H] or nullptr
    int B,
    int T_len,
    int H,
    float eps,
    bool apply_pi_tanh
) {
    const int warp_global = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int total_warps = B * T_len * H;
    if (warp_global >= total_warps) return;
    const int lane = threadIdx.x & 31; // 0..31 -> 32 pairs = 64 dims

    const int h = warp_global % H;
    const int tmp = warp_global / H;
    const int t = tmp % T_len;
    const int b = tmp / T_len;

    const size_t in_pair = (size_t)warp_global * 32 + lane;
    const float2 xv = load_pair(x_proj, in_pair);
    const float sq = warp_sum(xv.x * xv.x + xv.y * xv.y);
    const float rstd = __shfl_sync(0xffffffff, rsqrtf(sq * (1.0f / 64.0f) + eps), 0);
    if (lane == 0 && rstd_out != nullptr) {
        rstd_out[warp_global] = rstd;
    }

    const float2 wv = make_float2(load_f(norm_w, 2 * lane), load_f(norm_w, 2 * lane + 1));
    float xe = xv.x * rstd * wv.x;
    float xo = xv.y * rstd * wv.y;

    float ye = xe, yo = xo;
    if (lane < 16) {
        const float c = cos_p[(size_t)t * 16 + lane];
        const float s = sin_p[(size_t)t * 16 + lane];
        ye = xe * c - xo * s;
        yo = xe * s + xo * c;
    } else if (phi_raw != nullptr) {
        const int p_idx = lane - 16;
        float phi = load_f(phi_raw, (size_t)warp_global * 16 + p_idx);
        if (apply_pi_tanh) {
            phi = PI_F * tanhf(phi);
        }
        float sp, cp;
        sincosf(phi, &sp, &cp);
        ye = xe * cp - xo * sp;
        yo = xe * sp + xo * cp;
    }

    const size_t out_head = ((size_t)b * H + h) * T_len + t;
    store_pair(out, out_head * 32 + lane, ye, yo);
}

template <typename T, typename TW, typename TP>
__global__ void qnorm_rope_phase_bwd_kernel(
    const T* __restrict__ x_proj,    // [B, T, H, 64]
    const TW* __restrict__ norm_w,   // [64]
    const float* __restrict__ cos_p, // [T, 16]
    const float* __restrict__ sin_p, // [T, 16]
    const TP* __restrict__ phi_raw,  // [B, T, H, 16] or nullptr
    const float* __restrict__ rstd_b,// [B * T * H]
    const T* __restrict__ grad_out,  // [B, H, T, 64]
    T* __restrict__ d_x_proj,        // [B, T, H, 64]
    float* __restrict__ part_w,      // [G, 64]
    TP* __restrict__ d_phi_raw,      // [B, T, H, 16] or nullptr
    int B,
    int T_len,
    int H,
    bool apply_pi_tanh
) {
    constexpr int WARPS_PER_BLK = 4;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int total_warps = B * T_len * H;
    const int step = gridDim.x * WARPS_PER_BLK;

    float acc_we = 0.0f;
    float acc_wo = 0.0f;

    const float2 wv = make_float2(load_f(norm_w, 2 * lane), load_f(norm_w, 2 * lane + 1));

    for (int wg = blockIdx.x * WARPS_PER_BLK + wid; wg < total_warps; wg += step) {
        const int h = wg % H;
        const int tmp = wg / H;
        const int t = tmp % T_len;
        const int b = tmp / T_len;

        const size_t in_pair = (size_t)wg * 32 + lane;
        const size_t out_head = ((size_t)b * H + h) * T_len + t;

        const float2 xv = load_pair(x_proj, in_pair);
        const float2 gv = load_pair(grad_out, out_head * 32 + lane);
        const float rstd = rstd_b[wg];

        const float xne = xv.x * rstd;
        const float xno = xv.y * rstd;
        const float xe = xne * wv.x;
        const float xo = xno * wv.y;

        float gxe = gv.x, gxo = gv.y;
        if (lane < 16) {
            const float c = cos_p[(size_t)t * 16 + lane];
            const float s = sin_p[(size_t)t * 16 + lane];
            gxe = gv.x * c + gv.y * s;
            gxo = -gv.x * s + gv.y * c;
        } else if (phi_raw != nullptr) {
            const int p_idx = lane - 16;
            const size_t phi_off = (size_t)wg * 16 + p_idx;
            const float raw = load_f(phi_raw, phi_off);
            float phi = raw;
            float dphi_draw = 1.0f;
            if (apply_pi_tanh) {
                const float tv = tanhf(raw);
                phi = PI_F * tv;
                dphi_draw = PI_F * (1.0f - tv * tv);
            }
            float sp, cp;
            sincosf(phi, &sp, &cp);
            gxe = gv.x * cp + gv.y * sp;
            gxo = -gv.x * sp + gv.y * cp;
            if (d_phi_raw != nullptr) {
                const float ye = xe * cp - xo * sp;
                const float yo = xe * sp + xo * cp;
                const float g_phi = (-gv.x * yo + gv.y * ye) * dphi_draw;
                store_f(d_phi_raw, phi_off, g_phi);
            }
        }

        acc_we += gxe * xne;
        acc_wo += gxo * xno;

        const float g_xne = gxe * wv.x;
        const float g_xno = gxo * wv.y;
        const float dot = warp_sum(g_xne * xv.x + g_xno * xv.y);
        const float coeff = __shfl_sync(0xffffffff, dot * (rstd * rstd) * (1.0f / 64.0f), 0);
        store_pair(d_x_proj, in_pair, rstd * (g_xne - coeff * xv.x), rstd * (g_xno - coeff * xv.y));
    }

    __shared__ float s_we[WARPS_PER_BLK][32];
    __shared__ float s_wo[WARPS_PER_BLK][32];
    s_we[wid][lane] = acc_we;
    s_wo[wid][lane] = acc_wo;
    __syncthreads();
    if (wid == 0) {
        float se = 0.0f, so = 0.0f;
        #pragma unroll
        for (int w = 0; w < WARPS_PER_BLK; ++w) {
            se += s_we[w][lane];
            so += s_wo[w][lane];
        }
        part_w[(size_t)blockIdx.x * 64 + 2 * lane] = se;
        part_w[(size_t)blockIdx.x * 64 + 2 * lane + 1] = so;
    }
}

// ============================================================================
// Op 4: firefly_theta_sin_mean
// ============================================================================

template <typename TOut>
__global__ void theta_sin_mean_fwd_kernel(
    const float* __restrict__ theta, // [N, K, M]
    TOut* __restrict__ out,          // [N, M]
    int N,
    int K,
    int M
) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)N * M;
    if (idx >= total) return;
    const int n = (int)(idx / M);
    const int m = (int)(idx % M);
    float acc = 0.0f;
    const size_t base = (size_t)n * K * M + m;
    for (int k = 0; k < K; ++k) {
        acc += sinf(theta[base + (size_t)k * M]);
    }
    store_f(out, idx, acc * (1.0f / (float)K));
}

template <typename TOut>
__global__ void theta_sin_mean_bwd_kernel(
    const float* __restrict__ theta,    // [N, K, M]
    const TOut* __restrict__ grad_out,  // [N, M]
    float* __restrict__ d_theta,        // [N, K, M]
    int N,
    int K,
    int M
) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)N * M;
    if (idx >= total) return;
    const int n = (int)(idx / M);
    const int m = (int)(idx % M);
    const float g = load_f(grad_out, idx) * (1.0f / (float)K);
    const size_t base = (size_t)n * K * M + m;
    for (int k = 0; k < K; ++k) {
        const size_t off = base + (size_t)k * M;
        d_theta[off] = g * cosf(theta[off]);
    }
}

// ============================================================================
// Op 5: firefly_rms_free
// ============================================================================

template <typename T>
__global__ void rms_free_fwd_kernel(
    const T* __restrict__ x,      // [N, D]
    T* __restrict__ y,            // [N, D]
    float* __restrict__ rstd_out, // [N] or nullptr
    int D,
    float eps
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int P = D >> 1;
    const size_t base_p = (size_t)row * P;

    __shared__ float s_warp[8];
    float sq = 0.0f;
    for (int p = tid; p < P; p += blockDim.x) {
        const float2 v = load_pair(x, base_p + p);
        sq += v.x * v.x + v.y * v.y;
    }
    const float sum_sq = block_sum_256<8>(sq, s_warp);
    const float rstd = rsqrtf(sum_sq / (float)D + eps);
    if (tid == 0 && rstd_out != nullptr) rstd_out[row] = rstd;

    for (int p = tid; p < P; p += blockDim.x) {
        const float2 v = load_pair(x, base_p + p);
        store_pair(y, base_p + p, v.x * rstd, v.y * rstd);
    }
}

template <typename T>
__global__ void rms_free_bwd_kernel(
    const T* __restrict__ x,        // [N, D]
    const T* __restrict__ dy,       // [N, D]
    const float* __restrict__ rstd, // [N]
    T* __restrict__ dx,             // [N, D]
    int D
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int P = D >> 1;
    const size_t base_p = (size_t)row * P;

    __shared__ float s_warp[8];
    float dot = 0.0f;
    for (int p = tid; p < P; p += blockDim.x) {
        const float2 xv = load_pair(x, base_p + p);
        const float2 gv = load_pair(dy, base_p + p);
        dot += xv.x * gv.x + xv.y * gv.y;
    }
    const float sum_dot = block_sum_256<8>(dot, s_warp);
    const float r = rstd[row];
    const float coeff = sum_dot * (r * r) / (float)D;

    for (int p = tid; p < P; p += blockDim.x) {
        const float2 xv = load_pair(x, base_p + p);
        const float2 gv = load_pair(dy, base_p + p);
        store_pair(dx, base_p + p, r * (gv.x - coeff * xv.x), r * (gv.y - coeff * xv.y));
    }
}

// ============================================================================
// Op 6: firefly_mhc_prep (K=4, even D)
// ============================================================================

template <typename T>
__global__ void mhc_prep_fwd_kernel(
    const T* __restrict__ lanes,        // [N, 4, D]
    const T* __restrict__ h_sync,       // [N, D]
    T* __restrict__ lanes_rms,          // [N, 4, D]
    T* __restrict__ delta_rms,          // [N, D]
    float* __restrict__ rstd_lanes_out, // [N, 4] or nullptr
    float* __restrict__ rstd_delta_out, // [N] or nullptr
    int D,
    float eps
) {
    const int n = blockIdx.x;
    const int tid = threadIdx.x;
    const int P = D >> 1;
    const size_t base4 = (size_t)n * 4 * P;
    const size_t base1 = (size_t)n * P;

    __shared__ float s_warp[8];
    float sq_l[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float sq_d = 0.0f;

    for (int p = tid; p < P; p += blockDim.x) {
        const float2 l0 = load_pair(lanes, base4 + (size_t)0 * P + p);
        const float2 l1 = load_pair(lanes, base4 + (size_t)1 * P + p);
        const float2 l2 = load_pair(lanes, base4 + (size_t)2 * P + p);
        const float2 l3 = load_pair(lanes, base4 + (size_t)3 * P + p);
        const float2 hs = load_pair(h_sync, base1 + p);
        sq_l[0] += l0.x * l0.x + l0.y * l0.y;
        sq_l[1] += l1.x * l1.x + l1.y * l1.y;
        sq_l[2] += l2.x * l2.x + l2.y * l2.y;
        sq_l[3] += l3.x * l3.x + l3.y * l3.y;
        const float dx = 0.25f * (l0.x + l1.x + l2.x + l3.x) - hs.x;
        const float dy = 0.25f * (l0.y + l1.y + l2.y + l3.y) - hs.y;
        sq_d += dx * dx + dy * dy;
    }

    float r_l[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float s = block_sum_256<8>(sq_l[k], s_warp);
        r_l[k] = rsqrtf(s / (float)D + eps);
        if (tid == 0 && rstd_lanes_out != nullptr) rstd_lanes_out[(size_t)n * 4 + k] = r_l[k];
    }
    const float r_d = rsqrtf(block_sum_256<8>(sq_d, s_warp) / (float)D + eps);
    if (tid == 0 && rstd_delta_out != nullptr) rstd_delta_out[n] = r_d;

    for (int p = tid; p < P; p += blockDim.x) {
        const float2 l0 = load_pair(lanes, base4 + (size_t)0 * P + p);
        const float2 l1 = load_pair(lanes, base4 + (size_t)1 * P + p);
        const float2 l2 = load_pair(lanes, base4 + (size_t)2 * P + p);
        const float2 l3 = load_pair(lanes, base4 + (size_t)3 * P + p);
        const float2 hs = load_pair(h_sync, base1 + p);
        store_pair(lanes_rms, base4 + (size_t)0 * P + p, l0.x * r_l[0], l0.y * r_l[0]);
        store_pair(lanes_rms, base4 + (size_t)1 * P + p, l1.x * r_l[1], l1.y * r_l[1]);
        store_pair(lanes_rms, base4 + (size_t)2 * P + p, l2.x * r_l[2], l2.y * r_l[2]);
        store_pair(lanes_rms, base4 + (size_t)3 * P + p, l3.x * r_l[3], l3.y * r_l[3]);
        const float dx = 0.25f * (l0.x + l1.x + l2.x + l3.x) - hs.x;
        const float dy = 0.25f * (l0.y + l1.y + l2.y + l3.y) - hs.y;
        store_pair(delta_rms, base1 + p, dx * r_d, dy * r_d);
    }
}

template <typename T>
__global__ void mhc_prep_bwd_kernel(
    const T* __restrict__ lanes,
    const T* __restrict__ h_sync,
    const float* __restrict__ rstd_l,
    const float* __restrict__ rstd_d,
    const T* __restrict__ d_lanes_rms,
    const T* __restrict__ d_delta_rms,
    T* __restrict__ d_lanes,
    T* __restrict__ d_h_sync,
    int D
) {
    const int n = blockIdx.x;
    const int tid = threadIdx.x;
    const int P = D >> 1;
    const size_t base4 = (size_t)n * 4 * P;
    const size_t base1 = (size_t)n * P;

    __shared__ float s_warp[8];
    float dot_l[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float dot_d = 0.0f;

    for (int p = tid; p < P; p += blockDim.x) {
        const float2 l0 = load_pair(lanes, base4 + (size_t)0 * P + p);
        const float2 l1 = load_pair(lanes, base4 + (size_t)1 * P + p);
        const float2 l2 = load_pair(lanes, base4 + (size_t)2 * P + p);
        const float2 l3 = load_pair(lanes, base4 + (size_t)3 * P + p);
        const float2 hs = load_pair(h_sync, base1 + p);
        const float2 g0 = load_pair(d_lanes_rms, base4 + (size_t)0 * P + p);
        const float2 g1 = load_pair(d_lanes_rms, base4 + (size_t)1 * P + p);
        const float2 g2 = load_pair(d_lanes_rms, base4 + (size_t)2 * P + p);
        const float2 g3 = load_pair(d_lanes_rms, base4 + (size_t)3 * P + p);
        const float2 gd = load_pair(d_delta_rms, base1 + p);
        dot_l[0] += l0.x * g0.x + l0.y * g0.y;
        dot_l[1] += l1.x * g1.x + l1.y * g1.y;
        dot_l[2] += l2.x * g2.x + l2.y * g2.y;
        dot_l[3] += l3.x * g3.x + l3.y * g3.y;
        const float dx = 0.25f * (l0.x + l1.x + l2.x + l3.x) - hs.x;
        const float dy = 0.25f * (l0.y + l1.y + l2.y + l3.y) - hs.y;
        dot_d += dx * gd.x + dy * gd.y;
    }

    float rl[4], cl[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        rl[k] = rstd_l[(size_t)n * 4 + k];
        cl[k] = block_sum_256<8>(dot_l[k], s_warp) * (rl[k] * rl[k]) / (float)D;
    }
    const float rd = rstd_d[n];
    const float cd = block_sum_256<8>(dot_d, s_warp) * (rd * rd) / (float)D;

    for (int p = tid; p < P; p += blockDim.x) {
        const float2 l0 = load_pair(lanes, base4 + (size_t)0 * P + p);
        const float2 l1 = load_pair(lanes, base4 + (size_t)1 * P + p);
        const float2 l2 = load_pair(lanes, base4 + (size_t)2 * P + p);
        const float2 l3 = load_pair(lanes, base4 + (size_t)3 * P + p);
        const float2 hs = load_pair(h_sync, base1 + p);
        const float2 g0 = load_pair(d_lanes_rms, base4 + (size_t)0 * P + p);
        const float2 g1 = load_pair(d_lanes_rms, base4 + (size_t)1 * P + p);
        const float2 g2 = load_pair(d_lanes_rms, base4 + (size_t)2 * P + p);
        const float2 g3 = load_pair(d_lanes_rms, base4 + (size_t)3 * P + p);
        const float2 gd = load_pair(d_delta_rms, base1 + p);

        const float dx = 0.25f * (l0.x + l1.x + l2.x + l3.x) - hs.x;
        const float dy = 0.25f * (l0.y + l1.y + l2.y + l3.y) - hs.y;
        const float gdx = rd * (gd.x - cd * dx);
        const float gdy = rd * (gd.y - cd * dy);
        store_pair(d_h_sync, base1 + p, -gdx, -gdy);

        const float qx = 0.25f * gdx;
        const float qy = 0.25f * gdy;
        store_pair(d_lanes, base4 + (size_t)0 * P + p, rl[0] * (g0.x - cl[0] * l0.x) + qx, rl[0] * (g0.y - cl[0] * l0.y) + qy);
        store_pair(d_lanes, base4 + (size_t)1 * P + p, rl[1] * (g1.x - cl[1] * l1.x) + qx, rl[1] * (g1.y - cl[1] * l1.y) + qy);
        store_pair(d_lanes, base4 + (size_t)2 * P + p, rl[2] * (g2.x - cl[2] * l2.x) + qx, rl[2] * (g2.y - cl[2] * l2.y) + qy);
        store_pair(d_lanes, base4 + (size_t)3 * P + p, rl[3] * (g3.x - cl[3] * l3.x) + qx, rl[3] * (g3.y - cl[3] * l3.y) + qy);
    }
}

// ============================================================================
// Op 7: firefly_lane_combine_rmsnorm (K=4, even D)
// ============================================================================

template <typename T, typename TW>
__global__ void lane_combine_rmsnorm_fwd_kernel(
    const T* __restrict__ lanes,     // [N, 4, D]
    const float* __restrict__ alpha, // [N, 4]
    const TW* __restrict__ weight,   // [D]
    T* __restrict__ z_out,           // [N, D]
    float* __restrict__ rstd_out,    // [N] or nullptr
    int D,
    float eps
) {
    const int n = blockIdx.x;
    const int tid = threadIdx.x;
    const int P = D >> 1;
    const size_t base4 = (size_t)n * 4 * P;
    const size_t base1 = (size_t)n * P;

    const float a0 = alpha[(size_t)n * 4 + 0];
    const float a1 = alpha[(size_t)n * 4 + 1];
    const float a2 = alpha[(size_t)n * 4 + 2];
    const float a3 = alpha[(size_t)n * 4 + 3];

    __shared__ float s_warp[8];
    float sq = 0.0f;
    for (int p = tid; p < P; p += blockDim.x) {
        const float2 l0 = load_pair(lanes, base4 + (size_t)0 * P + p);
        const float2 l1 = load_pair(lanes, base4 + (size_t)1 * P + p);
        const float2 l2 = load_pair(lanes, base4 + (size_t)2 * P + p);
        const float2 l3 = load_pair(lanes, base4 + (size_t)3 * P + p);
        const float ux = a0 * l0.x + a1 * l1.x + a2 * l2.x + a3 * l3.x;
        const float uy = a0 * l0.y + a1 * l1.y + a2 * l2.y + a3 * l3.y;
        sq += ux * ux + uy * uy;
    }
    const float rstd = rsqrtf(block_sum_256<8>(sq, s_warp) / (float)D + eps);
    if (tid == 0 && rstd_out != nullptr) rstd_out[n] = rstd;

    for (int p = tid; p < P; p += blockDim.x) {
        const float2 l0 = load_pair(lanes, base4 + (size_t)0 * P + p);
        const float2 l1 = load_pair(lanes, base4 + (size_t)1 * P + p);
        const float2 l2 = load_pair(lanes, base4 + (size_t)2 * P + p);
        const float2 l3 = load_pair(lanes, base4 + (size_t)3 * P + p);
        const float ux = a0 * l0.x + a1 * l1.x + a2 * l2.x + a3 * l3.x;
        const float uy = a0 * l0.y + a1 * l1.y + a2 * l2.y + a3 * l3.y;
        const float wx = load_f(weight, 2 * p);
        const float wy = load_f(weight, 2 * p + 1);
        store_pair(z_out, base1 + p, ux * rstd * wx, uy * rstd * wy);
    }
}

template <typename T, typename TW>
__global__ void lane_combine_rmsnorm_bwd_kernel(
    const T* __restrict__ lanes,
    const float* __restrict__ alpha,
    const TW* __restrict__ weight,
    const float* __restrict__ rstd_b,
    const T* __restrict__ dz,
    T* __restrict__ d_lanes,
    float* __restrict__ d_alpha,
    float* __restrict__ part_w, // [G, D]
    int N,
    int D
) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int P = D >> 1;

    __shared__ float s_warp[8];
    // For D <= 512 (P <= 256), each thread handles at most 1 pair (or loops for larger D)
    // Zero partial buffer row for this block
    for (int d = tid; d < D; d += blockDim.x) {
        part_w[(size_t)bid * D + d] = 0.0f;
    }
    __syncthreads();

    for (int n = bid; n < N; n += gridDim.x) {
        const size_t base4 = (size_t)n * 4 * P;
        const size_t base1 = (size_t)n * P;
        const float a0 = alpha[(size_t)n * 4 + 0];
        const float a1 = alpha[(size_t)n * 4 + 1];
        const float a2 = alpha[(size_t)n * 4 + 2];
        const float a3 = alpha[(size_t)n * 4 + 3];
        const float rstd = rstd_b[n];

        float dot = 0.0f;
        for (int p = tid; p < P; p += blockDim.x) {
            const float2 l0 = load_pair(lanes, base4 + (size_t)0 * P + p);
            const float2 l1 = load_pair(lanes, base4 + (size_t)1 * P + p);
            const float2 l2 = load_pair(lanes, base4 + (size_t)2 * P + p);
            const float2 l3 = load_pair(lanes, base4 + (size_t)3 * P + p);
            const float ux = a0 * l0.x + a1 * l1.x + a2 * l2.x + a3 * l3.x;
            const float uy = a0 * l0.y + a1 * l1.y + a2 * l2.y + a3 * l3.y;
            const float2 gv = load_pair(dz, base1 + p);
            const float wx = load_f(weight, 2 * p);
            const float wy = load_f(weight, 2 * p + 1);
            dot += (gv.x * wx) * ux + (gv.y * wy) * uy;
        }
        const float coeff = block_sum_256<8>(dot, s_warp) * (rstd * rstd) / (float)D;

        float da0 = 0.0f, da1 = 0.0f, da2 = 0.0f, da3 = 0.0f;
        for (int p = tid; p < P; p += blockDim.x) {
            const float2 l0 = load_pair(lanes, base4 + (size_t)0 * P + p);
            const float2 l1 = load_pair(lanes, base4 + (size_t)1 * P + p);
            const float2 l2 = load_pair(lanes, base4 + (size_t)2 * P + p);
            const float2 l3 = load_pair(lanes, base4 + (size_t)3 * P + p);
            const float ux = a0 * l0.x + a1 * l1.x + a2 * l2.x + a3 * l3.x;
            const float uy = a0 * l0.y + a1 * l1.y + a2 * l2.y + a3 * l3.y;
            const float2 gv = load_pair(dz, base1 + p);
            const float wx = load_f(weight, 2 * p);
            const float wy = load_f(weight, 2 * p + 1);

            part_w[(size_t)bid * D + 2 * p] += gv.x * (ux * rstd);
            part_w[(size_t)bid * D + 2 * p + 1] += gv.y * (uy * rstd);

            const float gux = rstd * (gv.x * wx - coeff * ux);
            const float guy = rstd * (gv.y * wy - coeff * uy);
            store_pair(d_lanes, base4 + (size_t)0 * P + p, a0 * gux, a0 * guy);
            store_pair(d_lanes, base4 + (size_t)1 * P + p, a1 * gux, a1 * guy);
            store_pair(d_lanes, base4 + (size_t)2 * P + p, a2 * gux, a2 * guy);
            store_pair(d_lanes, base4 + (size_t)3 * P + p, a3 * gux, a3 * guy);

            da0 += gux * l0.x + guy * l0.y;
            da1 += gux * l1.x + guy * l1.y;
            da2 += gux * l2.x + guy * l2.y;
            da3 += gux * l3.x + guy * l3.y;
        }
        const float s0 = block_sum_256<8>(da0, s_warp);
        const float s1 = block_sum_256<8>(da1, s_warp);
        const float s2 = block_sum_256<8>(da2, s_warp);
        const float s3 = block_sum_256<8>(da3, s_warp);
        if (tid == 0) {
            d_alpha[(size_t)n * 4 + 0] = s0;
            d_alpha[(size_t)n * 4 + 1] = s1;
            d_alpha[(size_t)n * 4 + 2] = s2;
            d_alpha[(size_t)n * 4 + 3] = s3;
        }
    }
}

// ============================================================================
// Op 8: firefly_swiglu (vectorized bf16x2 / fp32)
// ============================================================================

__global__ void swiglu_fwd_bf16x2_kernel(
    const __nv_bfloat162* __restrict__ gate,
    const __nv_bfloat162* __restrict__ up,
    __nv_bfloat162* __restrict__ out,
    size_t n2
) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n2) return;
    const float2 g = __bfloat1622float2(gate[i]);
    const float2 u = __bfloat1622float2(up[i]);
    const float s0 = g.x / (1.0f + __expf(-g.x));
    const float s1 = g.y / (1.0f + __expf(-g.y));
    out[i] = __floats2bfloat162_rn(s0 * u.x, s1 * u.y);
}

__global__ void swiglu_bwd_bf16x2_kernel(
    const __nv_bfloat162* __restrict__ gate,
    const __nv_bfloat162* __restrict__ up,
    const __nv_bfloat162* __restrict__ dout,
    __nv_bfloat162* __restrict__ dgate,
    __nv_bfloat162* __restrict__ dup,
    size_t n2
) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n2) return;
    const float2 g = __bfloat1622float2(gate[i]);
    const float2 u = __bfloat1622float2(up[i]);
    const float2 d = __bfloat1622float2(dout[i]);
    const float sig0 = 1.0f / (1.0f + __expf(-g.x));
    const float sig1 = 1.0f / (1.0f + __expf(-g.y));
    const float silu0 = g.x * sig0;
    const float silu1 = g.y * sig1;
    const float dsilu0 = sig0 * (1.0f + g.x * (1.0f - sig0));
    const float dsilu1 = sig1 * (1.0f + g.y * (1.0f - sig1));
    dgate[i] = __floats2bfloat162_rn(d.x * u.x * dsilu0, d.y * u.y * dsilu1);
    dup[i] = __floats2bfloat162_rn(d.x * silu0, d.y * silu1);
}

__global__ void swiglu_fwd_f32_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    size_t n
) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = gate[i];
    out[i] = (g / (1.0f + expf(-g))) * up[i];
}

__global__ void swiglu_bwd_f32_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    const float* __restrict__ dout,
    float* __restrict__ dgate,
    float* __restrict__ dup,
    size_t n
) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = gate[i];
    const float u = up[i];
    const float d = dout[i];
    const float sig = 1.0f / (1.0f + expf(-g));
    dgate[i] = d * u * (sig * (1.0f + g * (1.0f - sig)));
    dup[i] = d * (g * sig);
}

} // namespace

// ============================================================================
// C++ PyTorch Entry Points
// ============================================================================

std::vector<torch::Tensor> kuramoto_step_fwd(
    torch::Tensor lanes,
    torch::Tensor theta,
    torch::Tensor omega_raw,
    torch::Tensor b_omega,
    torch::Tensor a_osc,
    torch::Tensor b_osc,
    torch::Tensor g_lane,
    double eps,
    bool uncoupled,
    bool need_saved
) {
    auto lanes_c = lanes.contiguous();
    auto theta_c = theta.contiguous();
    auto omega_c = omega_raw.contiguous();
    auto bo_c = b_omega.contiguous();
    auto a_c = a_osc.contiguous();
    auto b_c = b_osc.contiguous();
    auto g_c = g_lane.contiguous();

    const int N = (int)lanes_c.size(0);
    TORCH_CHECK(lanes_c.size(1) == 4 && lanes_c.size(2) == 512, "Expected lanes [N, 4, 512]");
    TORCH_CHECK(theta_c.size(1) == 4 && theta_c.size(2) == 256, "Expected theta [N, 4, 256]");
    TORCH_CHECK(a_c.size(0) == 256 && a_c.size(1) == 32, "Expected a_osc [256, 32]");
    TORCH_CHECK(b_c.size(0) == 256 && b_c.size(1) == 32, "Expected b_osc [256, 32]");

    auto f32_opts = theta_c.options().dtype(torch::kFloat32);
    auto theta_next = torch::empty_like(theta_c, f32_opts);
    auto d_theta = torch::empty_like(theta_c, f32_opts);
    auto u_rot = torch::empty_like(lanes_c);
    auto rstd = need_saved ? torch::empty({N, 4}, f32_opts) : torch::empty({0}, f32_opts);

    if (N == 0) return {theta_next, d_theta, u_rot, rstd};

    auto stream = at::cuda::getCurrentCUDAStream();
    float* rstd_ptr = need_saved ? rstd.data_ptr<float>() : nullptr;

    if (lanes_c.scalar_type() == torch::kBFloat16) {
        kuramoto_step_fwd_fast_kernel<__nv_bfloat16><<<N, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(lanes_c.data_ptr<at::BFloat16>()),
            theta_c.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(omega_c.data_ptr<at::BFloat16>()),
            bo_c.data_ptr<float>(),
            a_c.data_ptr<float>(),
            b_c.data_ptr<float>(),
            g_c.data_ptr<float>(),
            theta_next.data_ptr<float>(),
            d_theta.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(u_rot.data_ptr<at::BFloat16>()),
            rstd_ptr,
            (float)eps,
            uncoupled
        );
    } else {
        kuramoto_step_fwd_fast_kernel<float><<<N, 256, 0, stream>>>(
            lanes_c.data_ptr<float>(),
            theta_c.data_ptr<float>(),
            omega_c.data_ptr<float>(),
            bo_c.data_ptr<float>(),
            a_c.data_ptr<float>(),
            b_c.data_ptr<float>(),
            g_c.data_ptr<float>(),
            theta_next.data_ptr<float>(),
            d_theta.data_ptr<float>(),
            u_rot.data_ptr<float>(),
            rstd_ptr,
            (float)eps,
            uncoupled
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {theta_next, d_theta, u_rot, rstd};
}

std::vector<torch::Tensor> kuramoto_step_bwd(
    torch::Tensor lanes,
    torch::Tensor theta,
    torch::Tensor omega_raw,
    torch::Tensor b_omega,
    torch::Tensor a_osc,
    torch::Tensor b_osc,
    torch::Tensor g_lane,
    torch::Tensor d_theta,
    torch::Tensor rstd,
    torch::Tensor g_th_next,
    torch::Tensor g_d_theta,
    torch::Tensor g_u_rot,
    bool uncoupled
) {
    auto lanes_c = lanes.contiguous();
    auto theta_c = theta.contiguous();
    auto omega_c = omega_raw.contiguous();
    auto bo_c = b_omega.contiguous();
    auto a_c = a_osc.contiguous();
    auto b_c = b_osc.contiguous();
    auto g_c = g_lane.contiguous();
    auto dth_c = d_theta.contiguous();
    auto rstd_c = rstd.contiguous();

    auto gtn_c = g_th_next.numel() > 0 ? g_th_next.contiguous() : g_th_next;
    auto gdt_c = g_d_theta.numel() > 0 ? g_d_theta.contiguous() : g_d_theta;
    auto gur_c = g_u_rot.numel() > 0 ? g_u_rot.contiguous() : g_u_rot;

    const int N = (int)lanes_c.size(0);
    auto f32_opts = theta_c.options().dtype(torch::kFloat32);

    auto d_lanes = torch::empty_like(lanes_c);
    auto d_theta_in = torch::empty_like(theta_c, f32_opts);
    auto d_omega_raw = torch::empty_like(omega_c);
    auto d_bo = torch::zeros({4, 256}, f32_opts);
    auto d_a = torch::zeros({256, 32}, f32_opts);
    auto d_b = torch::zeros({256, 32}, f32_opts);
    auto d_g = torch::zeros({4, 4}, f32_opts);

    if (N == 0) return {d_lanes, d_theta_in, d_omega_raw, d_bo, d_a, d_b, d_g};

    const int G = std::min(N, 140);
    auto part_bo = torch::empty({G, 4 * 256}, f32_opts);
    auto part_a = uncoupled ? torch::empty({0}, f32_opts) : torch::empty({G, 256 * 32}, f32_opts);
    auto part_b = uncoupled ? torch::empty({0}, f32_opts) : torch::empty({G, 256 * 32}, f32_opts);
    auto part_g = uncoupled ? torch::empty({0}, f32_opts) : torch::empty({G, 16}, f32_opts);

    auto stream = at::cuda::getCurrentCUDAStream();
    const float* gtn_ptr = gtn_c.numel() > 0 ? gtn_c.data_ptr<float>() : nullptr;
    const float* gdt_ptr = gdt_c.numel() > 0 ? gdt_c.data_ptr<float>() : nullptr;

    if (lanes_c.scalar_type() == torch::kBFloat16) {
        const __nv_bfloat16* gur_ptr = gur_c.numel() > 0
            ? reinterpret_cast<const __nv_bfloat16*>(gur_c.data_ptr<at::BFloat16>())
            : nullptr;
        kuramoto_step_bwd_fast_kernel<__nv_bfloat16><<<G, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(lanes_c.data_ptr<at::BFloat16>()),
            theta_c.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(omega_c.data_ptr<at::BFloat16>()),
            bo_c.data_ptr<float>(),
            a_c.data_ptr<float>(),
            b_c.data_ptr<float>(),
            g_c.data_ptr<float>(),
            dth_c.data_ptr<float>(),
            rstd_c.data_ptr<float>(),
            gtn_ptr,
            gdt_ptr,
            gur_ptr,
            reinterpret_cast<__nv_bfloat16*>(d_lanes.data_ptr<at::BFloat16>()),
            d_theta_in.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(d_omega_raw.data_ptr<at::BFloat16>()),
            part_bo.data_ptr<float>(),
            uncoupled ? nullptr : part_a.data_ptr<float>(),
            uncoupled ? nullptr : part_b.data_ptr<float>(),
            uncoupled ? nullptr : part_g.data_ptr<float>(),
            N,
            uncoupled
        );
    } else {
        const float* gur_ptr = gur_c.numel() > 0 ? gur_c.data_ptr<float>() : nullptr;
        kuramoto_step_bwd_fast_kernel<float><<<G, 256, 0, stream>>>(
            lanes_c.data_ptr<float>(),
            theta_c.data_ptr<float>(),
            omega_c.data_ptr<float>(),
            bo_c.data_ptr<float>(),
            a_c.data_ptr<float>(),
            b_c.data_ptr<float>(),
            g_c.data_ptr<float>(),
            dth_c.data_ptr<float>(),
            rstd_c.data_ptr<float>(),
            gtn_ptr,
            gdt_ptr,
            gur_ptr,
            d_lanes.data_ptr<float>(),
            d_theta_in.data_ptr<float>(),
            d_omega_raw.data_ptr<float>(),
            part_bo.data_ptr<float>(),
            uncoupled ? nullptr : part_a.data_ptr<float>(),
            uncoupled ? nullptr : part_b.data_ptr<float>(),
            uncoupled ? nullptr : part_g.data_ptr<float>(),
            N,
            uncoupled
        );
    }

    reduce_rows_kernel<<<(1024 + 255) / 256, 256, 0, stream>>>(part_bo.data_ptr<float>(), d_bo.data_ptr<float>(), G, 1024);
    if (!uncoupled) {
        reduce_rows_transpose_kernel<<<(8192 + 255) / 256, 256, 0, stream>>>(part_a.data_ptr<float>(), d_a.data_ptr<float>(), G, 32, 256);
        reduce_rows_transpose_kernel<<<(8192 + 255) / 256, 256, 0, stream>>>(part_b.data_ptr<float>(), d_b.data_ptr<float>(), G, 32, 256);
        reduce_rows_kernel<<<1, 32, 0, stream>>>(part_g.data_ptr<float>(), d_g.data_ptr<float>(), G, 16);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {d_lanes, d_theta_in, d_omega_raw, d_bo, d_a, d_b, d_g};
}

torch::Tensor unitary_rot_add_fwd(torch::Tensor lanes, torch::Tensor d_theta, torch::Tensor delta) {
    auto lanes_c = lanes.contiguous();
    auto dth_c = d_theta.contiguous();
    auto delta_c = delta.contiguous();
    const int M = (int)dth_c.size(0);
    const int P = (int)dth_c.size(1);
    auto out = torch::empty_like(lanes_c);
    if (M == 0) return out;
    auto stream = at::cuda::getCurrentCUDAStream();
    if (lanes_c.scalar_type() == torch::kBFloat16) {
        unitary_rot_add_fwd_kernel<__nv_bfloat16><<<M, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(lanes_c.data_ptr<at::BFloat16>()),
            dth_c.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(delta_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            P
        );
    } else {
        unitary_rot_add_fwd_kernel<float><<<M, 256, 0, stream>>>(
            lanes_c.data_ptr<float>(),
            dth_c.data_ptr<float>(),
            delta_c.data_ptr<float>(),
            out.data_ptr<float>(),
            P
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::vector<torch::Tensor> unitary_rot_add_bwd(
    torch::Tensor lanes, torch::Tensor d_theta, torch::Tensor grad_out
) {
    auto lanes_c = lanes.contiguous();
    auto dth_c = d_theta.contiguous();
    auto gout_c = grad_out.contiguous();
    const int M = (int)dth_c.size(0);
    const int P = (int)dth_c.size(1);
    auto d_lanes = torch::empty_like(lanes_c);
    auto d_dth = torch::empty_like(dth_c);
    if (M == 0) return {d_lanes, d_dth};
    auto stream = at::cuda::getCurrentCUDAStream();
    if (lanes_c.scalar_type() == torch::kBFloat16) {
        unitary_rot_add_bwd_kernel<__nv_bfloat16><<<M, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(lanes_c.data_ptr<at::BFloat16>()),
            dth_c.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(gout_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(d_lanes.data_ptr<at::BFloat16>()),
            d_dth.data_ptr<float>(),
            P
        );
    } else {
        unitary_rot_add_bwd_kernel<float><<<M, 256, 0, stream>>>(
            lanes_c.data_ptr<float>(),
            dth_c.data_ptr<float>(),
            gout_c.data_ptr<float>(),
            d_lanes.data_ptr<float>(),
            d_dth.data_ptr<float>(),
            P
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {d_lanes, d_dth};
}

std::vector<torch::Tensor> qnorm_rope_phase_fwd(
    torch::Tensor x_proj,
    torch::Tensor norm_w,
    torch::Tensor cos_p,
    torch::Tensor sin_p,
    torch::Tensor phi_raw,
    double eps,
    bool apply_pi_tanh,
    bool need_saved
) {
    auto x_c = x_proj.contiguous();
    auto w_c = norm_w.contiguous();
    auto c_c = cos_p.contiguous();
    auto s_c = sin_p.contiguous();
    const bool has_phi = phi_raw.numel() > 0;
    auto p_c = has_phi ? phi_raw.contiguous() : phi_raw;

    const int B = (int)x_c.size(0);
    const int T_len = (int)x_c.size(1);
    const int H = (int)x_c.size(2);
    TORCH_CHECK(x_c.size(3) == 64, "Expected head_dim == 64");

    auto out = torch::empty({B, H, T_len, 64}, x_c.options());
    const int total_warps = B * T_len * H;
    auto f32_opts = x_c.options().dtype(torch::kFloat32);
    auto rstd = need_saved ? torch::empty({total_warps}, f32_opts) : torch::empty({0}, f32_opts);
    if (total_warps == 0) return {out, rstd};

    const int warps_per_blk = 4;
    const int blocks = (total_warps + warps_per_blk - 1) / warps_per_blk;
    auto stream = at::cuda::getCurrentCUDAStream();
    float* rstd_ptr = need_saved ? rstd.data_ptr<float>() : nullptr;

    auto dispatch = [&](auto* x_ptr, auto* out_ptr) {
        using TX = std::remove_const_t<std::remove_pointer_t<decltype(x_ptr)>>;
        auto dispatch_w = [&](auto* w_ptr) {
            using TW = std::remove_const_t<std::remove_pointer_t<decltype(w_ptr)>>;
            if (has_phi && p_c.scalar_type() == torch::kBFloat16) {
                qnorm_rope_phase_fwd_kernel<TX, TW, __nv_bfloat16><<<blocks, warps_per_blk * 32, 0, stream>>>(
                    x_ptr, w_ptr, c_c.data_ptr<float>(), s_c.data_ptr<float>(),
                    reinterpret_cast<const __nv_bfloat16*>(p_c.data_ptr<at::BFloat16>()),
                    out_ptr, rstd_ptr, B, T_len, H, (float)eps, apply_pi_tanh
                );
            } else {
                const float* p_ptr = has_phi ? p_c.data_ptr<float>() : nullptr;
                qnorm_rope_phase_fwd_kernel<TX, TW, float><<<blocks, warps_per_blk * 32, 0, stream>>>(
                    x_ptr, w_ptr, c_c.data_ptr<float>(), s_c.data_ptr<float>(),
                    p_ptr, out_ptr, rstd_ptr, B, T_len, H, (float)eps, apply_pi_tanh
                );
            }
        };
        if (w_c.scalar_type() == torch::kBFloat16) {
            dispatch_w(reinterpret_cast<const __nv_bfloat16*>(w_c.data_ptr<at::BFloat16>()));
        } else {
            dispatch_w(w_c.data_ptr<float>());
        }
    };

    if (x_c.scalar_type() == torch::kBFloat16) {
        dispatch(
            reinterpret_cast<const __nv_bfloat16*>(x_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>())
        );
    } else {
        dispatch(x_c.data_ptr<float>(), out.data_ptr<float>());
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out, rstd};
}

std::vector<torch::Tensor> qnorm_rope_phase_bwd(
    torch::Tensor x_proj,
    torch::Tensor norm_w,
    torch::Tensor cos_p,
    torch::Tensor sin_p,
    torch::Tensor phi_raw,
    torch::Tensor rstd,
    torch::Tensor grad_out,
    bool apply_pi_tanh,
    bool need_dphi
) {
    auto x_c = x_proj.contiguous();
    auto w_c = norm_w.contiguous();
    auto c_c = cos_p.contiguous();
    auto s_c = sin_p.contiguous();
    auto r_c = rstd.contiguous();
    auto go_c = grad_out.contiguous();
    const bool has_phi = phi_raw.numel() > 0;
    auto p_c = has_phi ? phi_raw.contiguous() : phi_raw;

    const int B = (int)x_c.size(0);
    const int T_len = (int)x_c.size(1);
    const int H = (int)x_c.size(2);
    const int total_warps = B * T_len * H;

    auto f32_opts = x_c.options().dtype(torch::kFloat32);
    auto d_x = torch::empty_like(x_c);
    auto d_w = torch::zeros({64}, f32_opts);
    auto d_phi = (has_phi && need_dphi) ? torch::empty_like(p_c) : torch::empty({0}, f32_opts);
    if (total_warps == 0) return {d_x, d_w.to(w_c.dtype()), d_phi};

    const int warps_per_blk = 4;
    const int G = std::min((total_warps + warps_per_blk - 1) / warps_per_blk, 256);
    auto part_w = torch::empty({G, 64}, f32_opts);
    auto stream = at::cuda::getCurrentCUDAStream();

    auto dispatch = [&](auto* x_ptr, auto* go_ptr, auto* dx_ptr) {
        using TX = std::remove_const_t<std::remove_pointer_t<decltype(x_ptr)>>;
        auto dispatch_w = [&](auto* w_ptr) {
            using TW = std::remove_const_t<std::remove_pointer_t<decltype(w_ptr)>>;
            if (has_phi && p_c.scalar_type() == torch::kBFloat16) {
                __nv_bfloat16* dp_ptr = need_dphi
                    ? reinterpret_cast<__nv_bfloat16*>(d_phi.data_ptr<at::BFloat16>())
                    : nullptr;
                qnorm_rope_phase_bwd_kernel<TX, TW, __nv_bfloat16><<<G, warps_per_blk * 32, 0, stream>>>(
                    x_ptr, w_ptr, c_c.data_ptr<float>(), s_c.data_ptr<float>(),
                    reinterpret_cast<const __nv_bfloat16*>(p_c.data_ptr<at::BFloat16>()),
                    r_c.data_ptr<float>(), go_ptr, dx_ptr, part_w.data_ptr<float>(),
                    dp_ptr, B, T_len, H, apply_pi_tanh
                );
            } else {
                const float* p_ptr = has_phi ? p_c.data_ptr<float>() : nullptr;
                float* dp_ptr = (has_phi && need_dphi) ? d_phi.data_ptr<float>() : nullptr;
                qnorm_rope_phase_bwd_kernel<TX, TW, float><<<G, warps_per_blk * 32, 0, stream>>>(
                    x_ptr, w_ptr, c_c.data_ptr<float>(), s_c.data_ptr<float>(),
                    p_ptr, r_c.data_ptr<float>(), go_ptr, dx_ptr, part_w.data_ptr<float>(),
                    dp_ptr, B, T_len, H, apply_pi_tanh
                );
            }
        };
        if (w_c.scalar_type() == torch::kBFloat16) {
            dispatch_w(reinterpret_cast<const __nv_bfloat16*>(w_c.data_ptr<at::BFloat16>()));
        } else {
            dispatch_w(w_c.data_ptr<float>());
        }
    };

    if (x_c.scalar_type() == torch::kBFloat16) {
        dispatch(
            reinterpret_cast<const __nv_bfloat16*>(x_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(go_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(d_x.data_ptr<at::BFloat16>())
        );
    } else {
        dispatch(x_c.data_ptr<float>(), go_c.data_ptr<float>(), d_x.data_ptr<float>());
    }
    reduce_rows_kernel<<<1, 64, 0, stream>>>(part_w.data_ptr<float>(), d_w.data_ptr<float>(), G, 64);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {d_x, d_w.to(w_c.dtype()), d_phi};
}

torch::Tensor theta_sin_mean_fwd(torch::Tensor theta, bool out_bf16) {
    auto th_c = theta.contiguous();
    const int N = (int)th_c.size(0);
    const int K = (int)th_c.size(1);
    const int M = (int)th_c.size(2);
    auto out = torch::empty({N, M}, th_c.options().dtype(out_bf16 ? torch::kBFloat16 : torch::kFloat32));
    const size_t total = (size_t)N * M;
    if (total == 0) return out;
    auto stream = at::cuda::getCurrentCUDAStream();
    const int blocks = (int)((total + 255) / 256);
    if (out_bf16) {
        theta_sin_mean_fwd_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
            th_c.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), N, K, M
        );
    } else {
        theta_sin_mean_fwd_kernel<float><<<blocks, 256, 0, stream>>>(
            th_c.data_ptr<float>(), out.data_ptr<float>(), N, K, M
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor theta_sin_mean_bwd(torch::Tensor theta, torch::Tensor grad_out) {
    auto th_c = theta.contiguous();
    auto go_c = grad_out.contiguous();
    const int N = (int)th_c.size(0);
    const int K = (int)th_c.size(1);
    const int M = (int)th_c.size(2);
    auto d_th = torch::empty_like(th_c);
    const size_t total = (size_t)N * M;
    if (total == 0) return d_th;
    auto stream = at::cuda::getCurrentCUDAStream();
    const int blocks = (int)((total + 255) / 256);
    if (go_c.scalar_type() == torch::kBFloat16) {
        theta_sin_mean_bwd_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
            th_c.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(go_c.data_ptr<at::BFloat16>()),
            d_th.data_ptr<float>(), N, K, M
        );
    } else {
        theta_sin_mean_bwd_kernel<float><<<blocks, 256, 0, stream>>>(
            th_c.data_ptr<float>(), go_c.data_ptr<float>(), d_th.data_ptr<float>(), N, K, M
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return d_th;
}

std::vector<torch::Tensor> rms_free_fwd(torch::Tensor x, double eps, bool need_saved) {
    auto x_c = x.contiguous();
    const int N = (int)x_c.size(0);
    const int D = (int)x_c.size(1);
    auto y = torch::empty_like(x_c);
    auto rstd = need_saved
        ? torch::empty({N}, x_c.options().dtype(torch::kFloat32))
        : torch::empty({0}, x_c.options().dtype(torch::kFloat32));
    if (N == 0) return {y, rstd};
    auto stream = at::cuda::getCurrentCUDAStream();
    float* r_ptr = need_saved ? rstd.data_ptr<float>() : nullptr;
    if (x_c.scalar_type() == torch::kBFloat16) {
        rms_free_fwd_kernel<__nv_bfloat16><<<N, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>()),
            r_ptr, D, (float)eps
        );
    } else {
        rms_free_fwd_kernel<float><<<N, 256, 0, stream>>>(
            x_c.data_ptr<float>(), y.data_ptr<float>(), r_ptr, D, (float)eps
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {y, rstd};
}

torch::Tensor rms_free_bwd(torch::Tensor x, torch::Tensor dy, torch::Tensor rstd) {
    auto x_c = x.contiguous();
    auto dy_c = dy.contiguous();
    auto r_c = rstd.contiguous();
    const int N = (int)x_c.size(0);
    const int D = (int)x_c.size(1);
    auto dx = torch::empty_like(x_c);
    if (N == 0) return dx;
    auto stream = at::cuda::getCurrentCUDAStream();
    if (x_c.scalar_type() == torch::kBFloat16) {
        rms_free_bwd_kernel<__nv_bfloat16><<<N, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(dy_c.data_ptr<at::BFloat16>()),
            r_c.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(dx.data_ptr<at::BFloat16>()),
            D
        );
    } else {
        rms_free_bwd_kernel<float><<<N, 256, 0, stream>>>(
            x_c.data_ptr<float>(), dy_c.data_ptr<float>(), r_c.data_ptr<float>(), dx.data_ptr<float>(), D
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return dx;
}

std::vector<torch::Tensor> mhc_prep_fwd(torch::Tensor lanes, torch::Tensor h_sync, double eps, bool need_saved) {
    auto l_c = lanes.contiguous();
    auto h_c = h_sync.contiguous();
    const int N = (int)l_c.size(0);
    const int D = (int)l_c.size(2);
    auto l_rms = torch::empty_like(l_c);
    auto d_rms = torch::empty_like(h_c);
    auto f32_opts = l_c.options().dtype(torch::kFloat32);
    auto r_l = need_saved ? torch::empty({N, 4}, f32_opts) : torch::empty({0}, f32_opts);
    auto r_d = need_saved ? torch::empty({N}, f32_opts) : torch::empty({0}, f32_opts);
    if (N == 0) return {l_rms, d_rms, r_l, r_d};
    auto stream = at::cuda::getCurrentCUDAStream();
    float* rl_ptr = need_saved ? r_l.data_ptr<float>() : nullptr;
    float* rd_ptr = need_saved ? r_d.data_ptr<float>() : nullptr;
    if (l_c.scalar_type() == torch::kBFloat16) {
        mhc_prep_fwd_kernel<__nv_bfloat16><<<N, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(l_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(h_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(l_rms.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(d_rms.data_ptr<at::BFloat16>()),
            rl_ptr, rd_ptr, D, (float)eps
        );
    } else {
        mhc_prep_fwd_kernel<float><<<N, 256, 0, stream>>>(
            l_c.data_ptr<float>(), h_c.data_ptr<float>(),
            l_rms.data_ptr<float>(), d_rms.data_ptr<float>(),
            rl_ptr, rd_ptr, D, (float)eps
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {l_rms, d_rms, r_l, r_d};
}

std::vector<torch::Tensor> mhc_prep_bwd(
    torch::Tensor lanes,
    torch::Tensor h_sync,
    torch::Tensor rstd_l,
    torch::Tensor rstd_d,
    torch::Tensor d_lanes_rms,
    torch::Tensor d_delta_rms
) {
    auto l_c = lanes.contiguous();
    auto h_c = h_sync.contiguous();
    auto rl_c = rstd_l.contiguous();
    auto rd_c = rstd_d.contiguous();
    auto gl_c = d_lanes_rms.contiguous();
    auto gd_c = d_delta_rms.contiguous();
    const int N = (int)l_c.size(0);
    const int D = (int)l_c.size(2);
    auto d_l = torch::empty_like(l_c);
    auto d_h = torch::empty_like(h_c);
    if (N == 0) return {d_l, d_h};
    auto stream = at::cuda::getCurrentCUDAStream();
    if (l_c.scalar_type() == torch::kBFloat16) {
        mhc_prep_bwd_kernel<__nv_bfloat16><<<N, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(l_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(h_c.data_ptr<at::BFloat16>()),
            rl_c.data_ptr<float>(), rd_c.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(gl_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(gd_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(d_l.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(d_h.data_ptr<at::BFloat16>()),
            D
        );
    } else {
        mhc_prep_bwd_kernel<float><<<N, 256, 0, stream>>>(
            l_c.data_ptr<float>(), h_c.data_ptr<float>(),
            rl_c.data_ptr<float>(), rd_c.data_ptr<float>(),
            gl_c.data_ptr<float>(), gd_c.data_ptr<float>(),
            d_l.data_ptr<float>(), d_h.data_ptr<float>(), D
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {d_l, d_h};
}

std::vector<torch::Tensor> lane_combine_rmsnorm_fwd(
    torch::Tensor lanes, torch::Tensor alpha, torch::Tensor weight, double eps, bool need_saved
) {
    auto l_c = lanes.contiguous();
    auto a_c = alpha.contiguous();
    auto w_c = weight.contiguous();
    const int N = (int)l_c.size(0);
    const int D = (int)l_c.size(2);
    auto z = torch::empty({N, D}, l_c.options());
    auto rstd = need_saved
        ? torch::empty({N}, l_c.options().dtype(torch::kFloat32))
        : torch::empty({0}, l_c.options().dtype(torch::kFloat32));
    if (N == 0) return {z, rstd};
    auto stream = at::cuda::getCurrentCUDAStream();
    float* r_ptr = need_saved ? rstd.data_ptr<float>() : nullptr;

    auto dispatch = [&](auto* l_ptr, auto* z_ptr) {
        using TL = std::remove_const_t<std::remove_pointer_t<decltype(l_ptr)>>;
        if (w_c.scalar_type() == torch::kBFloat16) {
            lane_combine_rmsnorm_fwd_kernel<TL, __nv_bfloat16><<<N, 256, 0, stream>>>(
                l_ptr, a_c.data_ptr<float>(),
                reinterpret_cast<const __nv_bfloat16*>(w_c.data_ptr<at::BFloat16>()),
                z_ptr, r_ptr, D, (float)eps
            );
        } else {
            lane_combine_rmsnorm_fwd_kernel<TL, float><<<N, 256, 0, stream>>>(
                l_ptr, a_c.data_ptr<float>(), w_c.data_ptr<float>(), z_ptr, r_ptr, D, (float)eps
            );
        }
    };
    if (l_c.scalar_type() == torch::kBFloat16) {
        dispatch(
            reinterpret_cast<const __nv_bfloat16*>(l_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(z.data_ptr<at::BFloat16>())
        );
    } else {
        dispatch(l_c.data_ptr<float>(), z.data_ptr<float>());
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {z, rstd};
}

std::vector<torch::Tensor> lane_combine_rmsnorm_bwd(
    torch::Tensor lanes,
    torch::Tensor alpha,
    torch::Tensor weight,
    torch::Tensor rstd,
    torch::Tensor dz
) {
    auto l_c = lanes.contiguous();
    auto a_c = alpha.contiguous();
    auto w_c = weight.contiguous();
    auto r_c = rstd.contiguous();
    auto dz_c = dz.contiguous();
    const int N = (int)l_c.size(0);
    const int D = (int)l_c.size(2);

    auto f32_opts = l_c.options().dtype(torch::kFloat32);
    auto d_l = torch::empty_like(l_c);
    auto d_a = torch::empty_like(a_c);
    auto d_w = torch::zeros({D}, f32_opts);
    if (N == 0) return {d_l, d_a, d_w.to(w_c.dtype())};

    const int G = std::min(N, 140);
    auto part_w = torch::empty({G, D}, f32_opts);
    auto stream = at::cuda::getCurrentCUDAStream();

    auto dispatch = [&](auto* l_ptr, auto* dz_ptr, auto* dl_ptr) {
        using TL = std::remove_const_t<std::remove_pointer_t<decltype(l_ptr)>>;
        if (w_c.scalar_type() == torch::kBFloat16) {
            lane_combine_rmsnorm_bwd_kernel<TL, __nv_bfloat16><<<G, 256, 0, stream>>>(
                l_ptr, a_c.data_ptr<float>(),
                reinterpret_cast<const __nv_bfloat16*>(w_c.data_ptr<at::BFloat16>()),
                r_c.data_ptr<float>(), dz_ptr, dl_ptr, d_a.data_ptr<float>(),
                part_w.data_ptr<float>(), N, D
            );
        } else {
            lane_combine_rmsnorm_bwd_kernel<TL, float><<<G, 256, 0, stream>>>(
                l_ptr, a_c.data_ptr<float>(), w_c.data_ptr<float>(),
                r_c.data_ptr<float>(), dz_ptr, dl_ptr, d_a.data_ptr<float>(),
                part_w.data_ptr<float>(), N, D
            );
        }
    };
    if (l_c.scalar_type() == torch::kBFloat16) {
        dispatch(
            reinterpret_cast<const __nv_bfloat16*>(l_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(dz_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(d_l.data_ptr<at::BFloat16>())
        );
    } else {
        dispatch(l_c.data_ptr<float>(), dz_c.data_ptr<float>(), d_l.data_ptr<float>());
    }
    reduce_rows_kernel<<<(D + 255) / 256, 256, 0, stream>>>(part_w.data_ptr<float>(), d_w.data_ptr<float>(), G, D);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {d_l, d_a, d_w.to(w_c.dtype())};
}

torch::Tensor swiglu_fwd(torch::Tensor gate, torch::Tensor up) {
    auto g_c = gate.contiguous();
    auto u_c = up.contiguous();
    auto out = torch::empty_like(g_c);
    const size_t n = (size_t)g_c.numel();
    if (n == 0) return out;
    auto stream = at::cuda::getCurrentCUDAStream();
    if (g_c.scalar_type() == torch::kBFloat16 && (n % 2 == 0)) {
        const size_t n2 = n >> 1;
        swiglu_fwd_bf16x2_kernel<<<(int)((n2 + 255) / 256), 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat162*>(g_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat162*>(u_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat162*>(out.data_ptr<at::BFloat16>()),
            n2
        );
    } else {
        auto gf = g_c.scalar_type() == torch::kFloat32 ? g_c : g_c.to(torch::kFloat32);
        auto uf = u_c.scalar_type() == torch::kFloat32 ? u_c : u_c.to(torch::kFloat32);
        auto of = g_c.scalar_type() == torch::kFloat32 ? out : torch::empty_like(gf);
        swiglu_fwd_f32_kernel<<<(int)((n + 255) / 256), 256, 0, stream>>>(
            gf.data_ptr<float>(), uf.data_ptr<float>(), of.data_ptr<float>(), n
        );
        if (g_c.scalar_type() != torch::kFloat32) out.copy_(of);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::vector<torch::Tensor> swiglu_bwd(torch::Tensor gate, torch::Tensor up, torch::Tensor dout) {
    auto g_c = gate.contiguous();
    auto u_c = up.contiguous();
    auto d_c = dout.contiguous();
    auto dg = torch::empty_like(g_c);
    auto du = torch::empty_like(u_c);
    const size_t n = (size_t)g_c.numel();
    if (n == 0) return {dg, du};
    auto stream = at::cuda::getCurrentCUDAStream();
    if (g_c.scalar_type() == torch::kBFloat16 && (n % 2 == 0)) {
        const size_t n2 = n >> 1;
        swiglu_bwd_bf16x2_kernel<<<(int)((n2 + 255) / 256), 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat162*>(g_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat162*>(u_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat162*>(d_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat162*>(dg.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat162*>(du.data_ptr<at::BFloat16>()),
            n2
        );
    } else {
        auto gf = g_c.scalar_type() == torch::kFloat32 ? g_c : g_c.to(torch::kFloat32);
        auto uf = u_c.scalar_type() == torch::kFloat32 ? u_c : u_c.to(torch::kFloat32);
        auto df = d_c.scalar_type() == torch::kFloat32 ? d_c : d_c.to(torch::kFloat32);
        auto dgf = g_c.scalar_type() == torch::kFloat32 ? dg : torch::empty_like(gf);
        auto duf = u_c.scalar_type() == torch::kFloat32 ? du : torch::empty_like(uf);
        swiglu_bwd_f32_kernel<<<(int)((n + 255) / 256), 256, 0, stream>>>(
            gf.data_ptr<float>(), uf.data_ptr<float>(), df.data_ptr<float>(),
            dgf.data_ptr<float>(), duf.data_ptr<float>(), n
        );
        if (g_c.scalar_type() != torch::kFloat32) {
            dg.copy_(dgf);
            du.copy_(duf);
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dg, du};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("kuramoto_step_fwd", &kuramoto_step_fwd);
    m.def("kuramoto_step_bwd", &kuramoto_step_bwd);
    m.def("unitary_rot_add_fwd", &unitary_rot_add_fwd);
    m.def("unitary_rot_add_bwd", &unitary_rot_add_bwd);
    m.def("qnorm_rope_phase_fwd", &qnorm_rope_phase_fwd);
    m.def("qnorm_rope_phase_bwd", &qnorm_rope_phase_bwd);
    m.def("theta_sin_mean_fwd", &theta_sin_mean_fwd);
    m.def("theta_sin_mean_bwd", &theta_sin_mean_bwd);
    m.def("rms_free_fwd", &rms_free_fwd);
    m.def("rms_free_bwd", &rms_free_bwd);
    m.def("mhc_prep_fwd", &mhc_prep_fwd);
    m.def("mhc_prep_bwd", &mhc_prep_bwd);
    m.def("lane_combine_rmsnorm_fwd", &lane_combine_rmsnorm_fwd);
    m.def("lane_combine_rmsnorm_bwd", &lane_combine_rmsnorm_bwd);
    m.def("swiglu_fwd", &swiglu_fwd);
    m.def("swiglu_bwd", &swiglu_bwd);
}
