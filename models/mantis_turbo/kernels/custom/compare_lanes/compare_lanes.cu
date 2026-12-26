// Blackwell (sm_120) Custom CUDA Kernels for Mantis-Turbo Gear B (CompareLanes):
//   1. `compare_prep` (Fwd + Exact Backward):
//        Fuses parameter-free 4-lane RMSNorm, qk = inv_rms * qk_raw scaling, 4x4 masked
//        peer attention, read/write gates, lane_inputs (context + diff + power floor),
//        and BF16/FP32 output cast into a SINGLE register-resident CTA kernel!
//        - Eliminates FP32 `unit [N, 4, D]` HBM materialization (~805 MB VRAM saved @ C=12)
//        - Eliminates slow batched tiny `bmm [N, 2, 4] @ [N, 4, 512]` (~8.4 ms/microbatch)
//        - Exact autograd through inv_rms (both unit & qk), power floor, softmax, and tanh.
//   2. `compare_writeback` (Fwd + Zero-Copy-d_lanes Backward):
//        Fuses `lanes_next = (lanes + write * update).to(lanes.dtype)` without materializing
//        FP32 `delta [N, 4, D]` (~805 MB VRAM saved @ C=12). Backward returns `d_lanes_next`
//        directly for `d_lanes` and computes `(d_update, d_write)` in one zero-atomic pass.
//   3. `compare_decode_1wave` (N=1, D=512, R=32, K=4):
//        Single-launch 64-CTA 1-wave resident kernel fusing the ENTIRE Gear B forward pass
//        (RMSNorm -> QK -> peer attn -> read/write -> lane_inputs -> Gate/Up/SiLU -> Down ->
//        signed writeback) into 1 launch instead of ~38 launches (zero CPU launch overhead!).

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda/atomic>
#include <math.h>

namespace {

constexpr int BLOCK_THREADS = 256;
constexpr int WARPS_PER_BLOCK = BLOCK_THREADS / 32;  // 8
constexpr int MT_GRID_64 = 64;

constexpr int MODE_COMPARE = 0;
constexpr int MODE_UNIFORM = 1;
constexpr int MODE_FLIP_DIFF = 2;
constexpr int MODE_ZERO_DIFF = 3;
constexpr int MODE_CONTEXT_ONLY = 4;

// Static device workspace + sense-reversing barrier for 1-wave N=1 decode (15 KB total, L2 resident)
__device__ unsigned int g_mt_barrier_arrival = 0;
__device__ unsigned int g_mt_barrier_sense = 0;
__device__ float g_mt_unit[4 * 512];
__device__ float g_mt_ms[4];
__device__ float g_mt_qk[4 * 64];
__device__ float g_mt_g_in[512];
__device__ float g_mt_u_in[512];
__device__ float g_mt_write[4];
__device__ float g_mt_act[512];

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

__device__ __forceinline__ float warp_reduce_sum_all(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, off);
    }
    return v;
}

__device__ __forceinline__ float dot8_bf16_f32(uint4 w_vec, float4 a0, float4 a1, float acc) {
    const __nv_bfloat162* wb2 = reinterpret_cast<const __nv_bfloat162*>(&w_vec);
    const float2 w0 = __bfloat1622float2(wb2[0]);
    const float2 w1 = __bfloat1622float2(wb2[1]);
    const float2 w2 = __bfloat1622float2(wb2[2]);
    const float2 w3 = __bfloat1622float2(wb2[3]);
    acc = fmaf(w0.x, a0.x, acc);
    acc = fmaf(w0.y, a0.y, acc);
    acc = fmaf(w1.x, a0.z, acc);
    acc = fmaf(w1.y, a0.w, acc);
    acc = fmaf(w2.x, a1.x, acc);
    acc = fmaf(w2.y, a1.y, acc);
    acc = fmaf(w3.x, a1.z, acc);
    acc = fmaf(w3.y, a1.w, acc);
    return acc;
}

__device__ __forceinline__ float dot4_f32(float4 w, float4 a, float acc) {
    acc = fmaf(w.x, a.x, acc);
    acc = fmaf(w.y, a.y, acc);
    acc = fmaf(w.z, a.z, acc);
    acc = fmaf(w.w, a.w, acc);
    return acc;
}

// Helper: dot 16 contiguous elements (WeightT vs float4[4])
template <typename WeightT>
__device__ __forceinline__ float dot16_w_f32(
    const WeightT* __restrict__ w_row, int lane, float4 a0, float4 a1, float4 a2, float4 a3
);

template <>
__device__ __forceinline__ float dot16_w_f32<__nv_bfloat16>(
    const __nv_bfloat16* __restrict__ w_row, int lane, float4 a0, float4 a1, float4 a2, float4 a3
) {
    const uint4* wv = reinterpret_cast<const uint4*>(w_row);
    const uint4 v0 = wv[lane * 2 + 0];
    const uint4 v1 = wv[lane * 2 + 1];
    float acc = 0.0f;
    acc = dot8_bf16_f32(v0, a0, a1, acc);
    acc = dot8_bf16_f32(v1, a2, a3, acc);
    return acc;
}

template <>
__device__ __forceinline__ float dot16_w_f32<float>(
    const float* __restrict__ w_row, int lane, float4 a0, float4 a1, float4 a2, float4 a3
) {
    const float4* wv = reinterpret_cast<const float4*>(w_row);
    float acc = 0.0f;
    acc = dot4_f32(wv[lane * 4 + 0], a0, acc);
    acc = dot4_f32(wv[lane * 4 + 1], a1, acc);
    acc = dot4_f32(wv[lane * 4 + 2], a2, acc);
    acc = dot4_f32(wv[lane * 4 + 3], a3, acc);
    return acc;
}

// Helper: 4-lane controller math inside Warp 0 (shared by prep fwd, prep bwd, and 1-wave decode)
template <typename QkT>
__device__ __forceinline__ void compute_controller_warp0(
    const QkT* __restrict__ qk_row_base,  // [4, 2*R]
    const float inv_rms[4],
    const float* __restrict__ w_read,     // [R]
    const float* __restrict__ w_write,    // [R]
    const float* __restrict__ read_bias,  // [4]
    const float* __restrict__ write_bias, // [4]
    int R,
    int mode_id,
    int lane,
    float peers[4][4],
    float rd[4],
    float wr[4],
    float cf[4]
) {
    float dot_qk[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) dot_qk[i][j] = 0.0f;
    }
    float r_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float w_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int stride = 2 * R;
    for (int r = lane; r < R; r += 32) {
        float q[4], kk[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            q[i] = load_val(qk_row_base, (size_t)i * stride + r) * inv_rms[i];
            kk[i] = load_val(qk_row_base, (size_t)i * stride + R + r) * inv_rms[i];
        }
        const float wr_r = w_read[r];
        const float ww_r = w_write[r];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            r_acc[i] = fmaf(q[i], wr_r, r_acc[i]);
            w_acc[i] = fmaf(kk[i], ww_r, w_acc[i]);
            if (mode_id != MODE_UNIFORM) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (i != j) dot_qk[i][j] = fmaf(q[i], kk[j], dot_qk[i][j]);
                }
            }
        }
    }

    const float inv_sqrt_R = rsqrtf((float)R);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float sc[4];
        float mx = -1e38f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (i == j) {
                sc[j] = -INFINITY;
            } else {
                const float s = (mode_id == MODE_UNIFORM)
                    ? 0.0f
                    : (warp_reduce_sum_all(dot_qk[i][j]) * inv_sqrt_R);
                sc[j] = s;
                if (s > mx) mx = s;
            }
        }
        float sum_e = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            peers[i][j] = (i == j) ? 0.0f : expf(sc[j] - mx);
            sum_e += peers[i][j];
        }
        const float inv_e = 1.0f / sum_e;
        #pragma unroll
        for (int j = 0; j < 4; ++j) peers[i][j] *= inv_e;
    }

    float r_log[4];
    float r_mx = -1e38f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        r_log[i] = warp_reduce_sum_all(r_acc[i]) + read_bias[i];
        if (r_log[i] > r_mx) r_mx = r_log[i];
    }
    float r_sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        rd[i] = expf(r_log[i] - r_mx);
        r_sum += rd[i];
    }
    const float inv_rs = 1.0f / r_sum;
    #pragma unroll
    for (int i = 0; i < 4; ++i) rd[i] *= inv_rs;

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float wl = warp_reduce_sum_all(w_acc[i]) + write_bias[i];
        wr[i] = tanhf(wl);
    }

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        cf[j] = rd[j] - (rd[0] * peers[0][j] + rd[1] * peers[1][j] + rd[2] * peers[2][j] + rd[3] * peers[3][j]);
    }
}

// ============================================================================
// Op 1: mantis_compare_prep (Forward + Exact Backward)
// ============================================================================

template <typename LaneT, typename QkT, typename OutT>
__global__ void compare_prep_fwd_kernel(
    const LaneT* __restrict__ lanes,       // [N, 4, D]
    const QkT* __restrict__ qk_raw,        // [N, 4, 2*R]
    const float* __restrict__ w_read,      // [R]
    const float* __restrict__ w_write,     // [R]
    const float* __restrict__ read_bias,   // [4]
    const float* __restrict__ write_bias,  // [4]
    OutT* __restrict__ g_in,               // [N, D]
    OutT* __restrict__ u_in,               // [N, D]
    float* __restrict__ write_out,         // [N, 4]
    int D,
    int R,
    float diff_floor,
    float eps,
    int mode_id
) {
    const int n = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const size_t base4 = (size_t)n * 4 * D;
    const size_t base1 = (size_t)n * D;
    const bool reg_fast = (D <= 512);

    float l0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float l1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float sq[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (reg_fast) {
        if (tid < D) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float v = load_val(lanes, base4 + (size_t)k * D + tid);
                l0[k] = v;
                sq[k] += v * v;
            }
        }
        if (tid + BLOCK_THREADS < D) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float v = load_val(lanes, base4 + (size_t)k * D + tid + BLOCK_THREADS);
                l1[k] = v;
                sq[k] += v * v;
            }
        }
    } else {
        for (int d = tid; d < D; d += BLOCK_THREADS) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float v = load_val(lanes, base4 + (size_t)k * D + d);
                sq[k] += v * v;
            }
        }
    }

    __shared__ float s_red[4][WARPS_PER_BLOCK];
    __shared__ float s_inv_rms[4];
    __shared__ float s_power;
    __shared__ float s_read[4];
    __shared__ float s_coeff[4];
    __shared__ float s_ctx_inv;
    __shared__ float s_dif_inv;

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float ws = warp_reduce_sum(sq[k]);
        if (lane == 0) s_red[k][warp_id] = ws;
    }
    __syncthreads();

    if (tid == 0) {
        float pwr = 0.0f;
        const float inv_D = 1.0f / (float)D;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < WARPS_PER_BLOCK; ++w) tot += s_red[k][w];
            const float ms = tot * inv_D;
            const float ir = rsqrtf(ms + eps);
            s_inv_rms[k] = ir;
            pwr += ms * ir * ir;
        }
        s_power = 0.25f * pwr;
    }
    __syncthreads();

    // Warp 0 computes the entire 4-lane controller in registers
    if (warp_id == 0) {
        float ir[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) ir[k] = s_inv_rms[k];
        float peers[4][4], rd[4], wr[4], cf[4];
        compute_controller_warp0(
            qk_raw + (size_t)n * 4 * (2 * R),
            ir, w_read, w_write, read_bias, write_bias,
            R, mode_id, lane, peers, rd, wr, cf
        );
        if (lane == 0) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                s_read[k] = rd[k];
                s_coeff[k] = cf[k];
                write_out[(size_t)n * 4 + k] = wr[k];
            }
        }
    }
    __syncthreads();

    float ir[4], rd[4], cf[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        ir[k] = s_inv_rms[k];
        rd[k] = s_read[k];
        cf[k] = s_coeff[k];
    }

    float ctx0 = 0.0f, ctx1 = 0.0f, dif0 = 0.0f, dif1 = 0.0f;
    float ctx_sq = 0.0f, dif_sq = 0.0f;

    if (reg_fast) {
        if (tid < D) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float u = l0[k] * ir[k];
                ctx0 = fmaf(rd[k], u, ctx0);
                dif0 = fmaf(cf[k], u, dif0);
            }
            ctx_sq += ctx0 * ctx0;
            dif_sq += dif0 * dif0;
        }
        if (tid + BLOCK_THREADS < D) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float u = l1[k] * ir[k];
                ctx1 = fmaf(rd[k], u, ctx1);
                dif1 = fmaf(cf[k], u, dif1);
            }
            ctx_sq += ctx1 * ctx1;
            dif_sq += dif1 * dif1;
        }
    } else {
        for (int d = tid; d < D; d += BLOCK_THREADS) {
            float c = 0.0f, df = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float u = load_val(lanes, base4 + (size_t)k * D + d) * ir[k];
                c = fmaf(rd[k], u, c);
                df = fmaf(cf[k], u, df);
            }
            ctx_sq += c * c;
            dif_sq += df * df;
        }
    }

    float w_csq = warp_reduce_sum(ctx_sq);
    float w_dsq = warp_reduce_sum(dif_sq);
    if (lane == 0) {
        s_red[0][warp_id] = w_csq;
        s_red[1][warp_id] = w_dsq;
    }
    __syncthreads();

    if (tid == 0) {
        float ctot = 0.0f, dtot = 0.0f;
        #pragma unroll
        for (int w = 0; w < WARPS_PER_BLOCK; ++w) {
            ctot += s_red[0][w];
            dtot += s_red[1][w];
        }
        const float inv_D = 1.0f / (float)D;
        s_ctx_inv = rsqrtf(ctot * inv_D + eps);
        s_dif_inv = rsqrtf(dtot * inv_D + diff_floor * s_power + eps);
    }
    __syncthreads();

    const float cinv = s_ctx_inv;
    const float dinv = s_dif_inv;

    auto emit_pair = [&](int d, float c, float df) {
        const float uo = c * cinv;
        float go;
        if (mode_id == MODE_CONTEXT_ONLY) {
            go = uo;
        } else if (mode_id == MODE_FLIP_DIFF) {
            go = -df * dinv;
        } else if (mode_id == MODE_ZERO_DIFF) {
            go = 0.0f;
        } else {
            go = df * dinv;
        }
        store_val(u_in, base1 + d, uo);
        store_val(g_in, base1 + d, go);
    };

    if (reg_fast) {
        if (tid < D) emit_pair(tid, ctx0, dif0);
        if (tid + BLOCK_THREADS < D) emit_pair(tid + BLOCK_THREADS, ctx1, dif1);
    } else {
        for (int d = tid; d < D; d += BLOCK_THREADS) {
            float c = 0.0f, df = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float u = load_val(lanes, base4 + (size_t)k * D + d) * ir[k];
                c = fmaf(rd[k], u, c);
                df = fmaf(cf[k], u, df);
            }
            emit_pair(d, c, df);
        }
    }
}

template <typename LaneT, typename QkT, typename OutT>
__global__ void compare_prep_bwd_kernel(
    const LaneT* __restrict__ lanes,       // [N, 4, D]
    const QkT* __restrict__ qk_raw,        // [N, 4, 2*R]
    const float* __restrict__ w_read,      // [R]
    const float* __restrict__ w_write,     // [R]
    const float* __restrict__ read_bias,   // [4]
    const float* __restrict__ write_bias,  // [4]
    const OutT* __restrict__ d_g_in,       // [N, D]
    const OutT* __restrict__ d_u_in,       // [N, D]
    const float* __restrict__ d_write,     // [N, 4]
    LaneT* __restrict__ d_lanes,           // [N, 4, D]
    QkT* __restrict__ d_qk_raw,            // [N, 4, 2*R]
    float* __restrict__ d_w_read,          // [R] (zero-initialized)
    float* __restrict__ d_w_write,         // [R] (zero-initialized)
    float* __restrict__ d_read_bias,       // [4] (zero-initialized)
    float* __restrict__ d_write_bias,      // [4] (zero-initialized)
    int D,
    int R,
    float diff_floor,
    float eps,
    int mode_id
) {
    const int n = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const size_t base4 = (size_t)n * 4 * D;
    const size_t base1 = (size_t)n * D;
    const bool reg_fast = (D <= 512);
    const float inv_D = 1.0f / (float)D;

    float l0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float l1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float sq[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (reg_fast) {
        if (tid < D) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float v = load_val(lanes, base4 + (size_t)k * D + tid);
                l0[k] = v;
                sq[k] += v * v;
            }
        }
        if (tid + BLOCK_THREADS < D) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float v = load_val(lanes, base4 + (size_t)k * D + tid + BLOCK_THREADS);
                l1[k] = v;
                sq[k] += v * v;
            }
        }
    } else {
        for (int d = tid; d < D; d += BLOCK_THREADS) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float v = load_val(lanes, base4 + (size_t)k * D + d);
                sq[k] += v * v;
            }
        }
    }

    __shared__ float s_red[12][WARPS_PER_BLOCK];
    __shared__ float s_inv_rms[4];
    __shared__ float s_power;
    __shared__ float s_peers[16];
    __shared__ float s_read[4];
    __shared__ float s_write[4];
    __shared__ float s_coeff[4];
    __shared__ float s_ctx_inv;
    __shared__ float s_dif_inv;
    __shared__ float s_dot_ctx;
    __shared__ float s_dot_dif;
    __shared__ float s_d_read_ctx[4];
    __shared__ float s_d_coeff[4];
    __shared__ float s_dot_l[4];
    __shared__ float s_d_inv_rms_qk[4];

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float ws = warp_reduce_sum(sq[k]);
        if (lane == 0) s_red[k][warp_id] = ws;
    }
    __syncthreads();

    if (tid == 0) {
        float pwr = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < WARPS_PER_BLOCK; ++w) tot += s_red[k][w];
            const float ms = tot * inv_D;
            const float ir = rsqrtf(ms + eps);
            s_inv_rms[k] = ir;
            pwr += ms * ir * ir;
        }
        s_power = 0.25f * pwr;
    }
    __syncthreads();

    if (warp_id == 0) {
        float ir[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) ir[k] = s_inv_rms[k];
        float peers[4][4], rd[4], wr[4], cf[4];
        compute_controller_warp0(
            qk_raw + (size_t)n * 4 * (2 * R),
            ir, w_read, w_write, read_bias, write_bias,
            R, mode_id, lane, peers, rd, wr, cf
        );
        if (lane == 0) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                s_read[i] = rd[i];
                s_write[i] = wr[i];
                s_coeff[i] = cf[i];
                #pragma unroll
                for (int j = 0; j < 4; ++j) s_peers[i * 4 + j] = peers[i][j];
            }
        }
    }
    __syncthreads();

    float ir[4], rd[4], cf[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        ir[k] = s_inv_rms[k];
        rd[k] = s_read[k];
        cf[k] = s_coeff[k];
    }

    float ctx0 = 0.0f, ctx1 = 0.0f, dif0 = 0.0f, dif1 = 0.0f;
    float du0 = 0.0f, du1 = 0.0f, dg0 = 0.0f, dg1 = 0.0f;
    float ctx_sq = 0.0f, dif_sq = 0.0f, dot_ctx = 0.0f, dot_dif = 0.0f;

    auto map_grads = [&](float du_raw, float dg_raw, float& du_e, float& dg_e) {
        if (mode_id == MODE_CONTEXT_ONLY) {
            du_e = du_raw + dg_raw;
            dg_e = 0.0f;
        } else if (mode_id == MODE_ZERO_DIFF) {
            du_e = du_raw;
            dg_e = 0.0f;
        } else if (mode_id == MODE_FLIP_DIFF) {
            du_e = du_raw;
            dg_e = -dg_raw;
        } else {
            du_e = du_raw;
            dg_e = dg_raw;
        }
    };

    if (reg_fast) {
        if (tid < D) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float u = l0[k] * ir[k];
                ctx0 = fmaf(rd[k], u, ctx0);
                dif0 = fmaf(cf[k], u, dif0);
            }
            map_grads(load_val(d_u_in, base1 + tid), load_val(d_g_in, base1 + tid), du0, dg0);
            ctx_sq += ctx0 * ctx0;
            dif_sq += dif0 * dif0;
            dot_ctx += du0 * ctx0;
            dot_dif += dg0 * dif0;
        }
        if (tid + BLOCK_THREADS < D) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float u = l1[k] * ir[k];
                ctx1 = fmaf(rd[k], u, ctx1);
                dif1 = fmaf(cf[k], u, dif1);
            }
            map_grads(
                load_val(d_u_in, base1 + tid + BLOCK_THREADS),
                load_val(d_g_in, base1 + tid + BLOCK_THREADS),
                du1, dg1
            );
            ctx_sq += ctx1 * ctx1;
            dif_sq += dif1 * dif1;
            dot_ctx += du1 * ctx1;
            dot_dif += dg1 * dif1;
        }
    } else {
        for (int d = tid; d < D; d += BLOCK_THREADS) {
            float c = 0.0f, df = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float u = load_val(lanes, base4 + (size_t)k * D + d) * ir[k];
                c = fmaf(rd[k], u, c);
                df = fmaf(cf[k], u, df);
            }
            float du_e, dg_e;
            map_grads(load_val(d_u_in, base1 + d), load_val(d_g_in, base1 + d), du_e, dg_e);
            ctx_sq += c * c;
            dif_sq += df * df;
            dot_ctx += du_e * c;
            dot_dif += dg_e * df;
        }
    }

    float r4[4] = {ctx_sq, dif_sq, dot_ctx, dot_dif};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float ws = warp_reduce_sum(r4[i]);
        if (lane == 0) s_red[i][warp_id] = ws;
    }
    __syncthreads();

    if (tid == 0) {
        float t[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int w = 0; w < WARPS_PER_BLOCK; ++w) t[i] += s_red[i][w];
        }
        s_ctx_inv = rsqrtf(t[0] * inv_D + eps);
        s_dif_inv = rsqrtf(t[1] * inv_D + diff_floor * s_power + eps);
        s_dot_ctx = t[2];
        s_dot_dif = t[3];
    }
    __syncthreads();

    const float cinv = s_ctx_inv;
    const float dinv = s_dif_inv;
    const float ctx_scale = s_dot_ctx * (cinv * cinv * cinv) * inv_D;
    const float dif_scale = s_dot_dif * (dinv * dinv * dinv) * inv_D;
    const float power_u_scale = -0.25f * diff_floor * s_dot_dif * (dinv * dinv * dinv) * inv_D;

    float d_u0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d_u1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc_dr[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc_dc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc_dl[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (reg_fast) {
        if (tid < D) {
            const float dctx = cinv * du0 - ctx_scale * ctx0;
            const float ddif = dinv * dg0 - dif_scale * dif0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float u = l0[k] * ir[k];
                acc_dr[k] = fmaf(dctx, u, acc_dr[k]);
                acc_dc[k] = fmaf(ddif, u, acc_dc[k]);
                const float duk = rd[k] * dctx + cf[k] * ddif + power_u_scale * u;
                d_u0[k] = duk;
                acc_dl[k] = fmaf(duk, l0[k], acc_dl[k]);
            }
        }
        if (tid + BLOCK_THREADS < D) {
            const float dctx = cinv * du1 - ctx_scale * ctx1;
            const float ddif = dinv * dg1 - dif_scale * dif1;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float u = l1[k] * ir[k];
                acc_dr[k] = fmaf(dctx, u, acc_dr[k]);
                acc_dc[k] = fmaf(ddif, u, acc_dc[k]);
                const float duk = rd[k] * dctx + cf[k] * ddif + power_u_scale * u;
                d_u1[k] = duk;
                acc_dl[k] = fmaf(duk, l1[k], acc_dl[k]);
            }
        }
    } else {
        for (int d = tid; d < D; d += BLOCK_THREADS) {
            float c = 0.0f, df = 0.0f;
            float lv[4], uv[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                lv[k] = load_val(lanes, base4 + (size_t)k * D + d);
                uv[k] = lv[k] * ir[k];
                c = fmaf(rd[k], uv[k], c);
                df = fmaf(cf[k], uv[k], df);
            }
            float du_e, dg_e;
            map_grads(load_val(d_u_in, base1 + d), load_val(d_g_in, base1 + d), du_e, dg_e);
            const float dctx = cinv * du_e - ctx_scale * c;
            const float ddif = dinv * dg_e - dif_scale * df;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                acc_dr[k] = fmaf(dctx, uv[k], acc_dr[k]);
                acc_dc[k] = fmaf(ddif, uv[k], acc_dc[k]);
                const float duk = rd[k] * dctx + cf[k] * ddif + power_u_scale * uv[k];
                acc_dl[k] = fmaf(duk, lv[k], acc_dl[k]);
            }
        }
    }

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float w0 = warp_reduce_sum(acc_dr[k]);
        float w1 = warp_reduce_sum(acc_dc[k]);
        float w2 = warp_reduce_sum(acc_dl[k]);
        if (lane == 0) {
            s_red[k][warp_id] = w0;
            s_red[4 + k][warp_id] = w1;
            s_red[8 + k][warp_id] = w2;
        }
    }
    __syncthreads();

    if (tid < 12) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < WARPS_PER_BLOCK; ++w) tot += s_red[tid][w];
        if (tid < 4) s_d_read_ctx[tid] = tot;
        else if (tid < 8) s_d_coeff[tid - 4] = tot;
        else s_dot_l[tid - 8] = tot;
    }
    __syncthreads();

    // Warp 0 backprops through the 4-lane controller -> d_qk_raw, d_w_read, d_w_write, d_biases, d_inv_rms_qk
    if (warp_id == 0) {
        float d_rd[4];
        float d_scores[4][4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float p_dc = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) p_dc += s_peers[i * 4 + j] * s_d_coeff[j];
            d_rd[i] = s_d_read_ctx[i] + s_d_coeff[i] - p_dc;
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (mode_id == MODE_UNIFORM) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) d_scores[i][j] = 0.0f;
            } else {
                float dp[4];
                float si = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    dp[j] = -s_read[i] * s_d_coeff[j];
                    si += s_peers[i * 4 + j] * dp[j];
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    d_scores[i][j] = s_peers[i * 4 + j] * (dp[j] - si);
                }
            }
        }

        float sr = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) sr += s_read[i] * d_rd[i];
        float d_r_log[4], d_w_log[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            d_r_log[i] = s_read[i] * (d_rd[i] - sr);
            const float wi = s_write[i];
            d_w_log[i] = d_write[(size_t)n * 4 + i] * (1.0f - wi * wi);
        }

        const float inv_sqrt_R = rsqrtf((float)R);
        const int stride = 2 * R;
        const QkT* qk_base = qk_raw + (size_t)n * 4 * stride;
        QkT* dqk_base = d_qk_raw + (size_t)n * 4 * stride;
        float acc_dirms_qk[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (int r = lane; r < R; r += 32) {
            float qr[4], kr[4], q[4], kk[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                qr[i] = load_val(qk_base, (size_t)i * stride + r);
                kr[i] = load_val(qk_base, (size_t)i * stride + R + r);
                q[i] = qr[i] * ir[i];
                kk[i] = kr[i] * ir[i];
            }
            const float wr_r = w_read[r];
            const float ww_r = w_write[r];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float dq_i = d_r_log[i] * wr_r;
                float dk_i = d_w_log[i] * ww_r;
                if (mode_id != MODE_UNIFORM) {
                    const float sc_q = d_scores[i][0] * kk[0] + d_scores[i][1] * kk[1]
                                     + d_scores[i][2] * kk[2] + d_scores[i][3] * kk[3];
                    const float sc_k = d_scores[0][i] * q[0] + d_scores[1][i] * q[1]
                                     + d_scores[2][i] * q[2] + d_scores[3][i] * q[3];
                    dq_i = fmaf(inv_sqrt_R, sc_q, dq_i);
                    dk_i = fmaf(inv_sqrt_R, sc_k, dk_i);
                }
                store_val(dqk_base, (size_t)i * stride + r, ir[i] * dq_i);
                store_val(dqk_base, (size_t)i * stride + R + r, ir[i] * dk_i);
                acc_dirms_qk[i] = fmaf(dq_i, qr[i], acc_dirms_qk[i]);
                acc_dirms_qk[i] = fmaf(dk_i, kr[i], acc_dirms_qk[i]);
            }
            const float dwr_r = d_r_log[0] * q[0] + d_r_log[1] * q[1] + d_r_log[2] * q[2] + d_r_log[3] * q[3];
            const float dww_r = d_w_log[0] * kk[0] + d_w_log[1] * kk[1] + d_w_log[2] * kk[2] + d_w_log[3] * kk[3];
            atomicAdd(d_w_read + r, dwr_r);
            atomicAdd(d_w_write + r, dww_r);
        }

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float tot_qk = warp_reduce_sum_all(acc_dirms_qk[i]);
            if (lane == 0) s_d_inv_rms_qk[i] = tot_qk;
        }
        if (lane < 4) {
            atomicAdd(d_read_bias + lane, d_r_log[lane]);
            atomicAdd(d_write_bias + lane, d_w_log[lane]);
        }
    }
    __syncthreads();

    float l_scale[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float d_ir = s_dot_l[k] + s_d_inv_rms_qk[k];
        l_scale[k] = d_ir * (ir[k] * ir[k] * ir[k]) * inv_D;
    }

    if (reg_fast) {
        if (tid < D) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float dlk = ir[k] * d_u0[k] - l_scale[k] * l0[k];
                store_val(d_lanes, base4 + (size_t)k * D + tid, dlk);
            }
        }
        if (tid + BLOCK_THREADS < D) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float dlk = ir[k] * d_u1[k] - l_scale[k] * l1[k];
                store_val(d_lanes, base4 + (size_t)k * D + tid + BLOCK_THREADS, dlk);
            }
        }
    } else {
        for (int d = tid; d < D; d += BLOCK_THREADS) {
            float c = 0.0f, df = 0.0f;
            float lv[4], uv[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                lv[k] = load_val(lanes, base4 + (size_t)k * D + d);
                uv[k] = lv[k] * ir[k];
                c = fmaf(rd[k], uv[k], c);
                df = fmaf(cf[k], uv[k], df);
            }
            float du_e, dg_e;
            map_grads(load_val(d_u_in, base1 + d), load_val(d_g_in, base1 + d), du_e, dg_e);
            const float dctx = cinv * du_e - ctx_scale * c;
            const float ddif = dinv * dg_e - dif_scale * df;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float duk = rd[k] * dctx + cf[k] * ddif + power_u_scale * uv[k];
                const float dlk = ir[k] * duk - l_scale[k] * lv[k];
                store_val(d_lanes, base4 + (size_t)k * D + d, dlk);
            }
        }
    }
}

// ============================================================================
// Op 2: mantis_compare_writeback (Forward + Zero-Copy-d_lanes Backward)
// ============================================================================

template <typename LaneT, typename UpdT>
__global__ void compare_writeback_fwd_kernel(
    const LaneT* __restrict__ lanes,   // [N, 4, D]
    const UpdT* __restrict__ update,   // [N, D]
    const float* __restrict__ write,   // [N, 4]
    LaneT* __restrict__ lanes_next,    // [N, 4, D]
    int D
) {
    const int n = blockIdx.x;
    const int tid = threadIdx.x;
    const float w0 = write[(size_t)n * 4 + 0];
    const float w1 = write[(size_t)n * 4 + 1];
    const float w2 = write[(size_t)n * 4 + 2];
    const float w3 = write[(size_t)n * 4 + 3];
    const size_t base4 = (size_t)n * 4 * D;
    const size_t base1 = (size_t)n * D;

    for (int d = tid; d < D; d += BLOCK_THREADS) {
        const float u = load_val(update, base1 + d);
        store_val(lanes_next, base4 + (size_t)0 * D + d, load_val(lanes, base4 + (size_t)0 * D + d) + w0 * u);
        store_val(lanes_next, base4 + (size_t)1 * D + d, load_val(lanes, base4 + (size_t)1 * D + d) + w1 * u);
        store_val(lanes_next, base4 + (size_t)2 * D + d, load_val(lanes, base4 + (size_t)2 * D + d) + w2 * u);
        store_val(lanes_next, base4 + (size_t)3 * D + d, load_val(lanes, base4 + (size_t)3 * D + d) + w3 * u);
    }
}

template <typename LaneT, typename UpdT>
__global__ void compare_writeback_bwd_kernel(
    const UpdT* __restrict__ update,       // [N, D]
    const float* __restrict__ write,       // [N, 4]
    const LaneT* __restrict__ d_lanes_nxt, // [N, 4, D]
    UpdT* __restrict__ d_update,           // [N, D]
    float* __restrict__ d_write,           // [N, 4]
    int D
) {
    const int n = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const float w0 = write[(size_t)n * 4 + 0];
    const float w1 = write[(size_t)n * 4 + 1];
    const float w2 = write[(size_t)n * 4 + 2];
    const float w3 = write[(size_t)n * 4 + 3];
    const size_t base4 = (size_t)n * 4 * D;
    const size_t base1 = (size_t)n * D;

    float dw0 = 0.0f, dw1 = 0.0f, dw2 = 0.0f, dw3 = 0.0f;
    for (int d = tid; d < D; d += BLOCK_THREADS) {
        const float u = load_val(update, base1 + d);
        const float dl0 = load_val(d_lanes_nxt, base4 + (size_t)0 * D + d);
        const float dl1 = load_val(d_lanes_nxt, base4 + (size_t)1 * D + d);
        const float dl2 = load_val(d_lanes_nxt, base4 + (size_t)2 * D + d);
        const float dl3 = load_val(d_lanes_nxt, base4 + (size_t)3 * D + d);
        const float du = w0 * dl0 + w1 * dl1 + w2 * dl2 + w3 * dl3;
        store_val(d_update, base1 + d, du);
        dw0 = fmaf(dl0, u, dw0);
        dw1 = fmaf(dl1, u, dw1);
        dw2 = fmaf(dl2, u, dw2);
        dw3 = fmaf(dl3, u, dw3);
    }

    __shared__ float smem[4][WARPS_PER_BLOCK];
    float dw[4] = {dw0, dw1, dw2, dw3};
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float ws = warp_reduce_sum(dw[k]);
        if (lane == 0) smem[k][warp_id] = ws;
    }
    __syncthreads();

    if (tid < 4) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < WARPS_PER_BLOCK; ++w) tot += smem[tid][w];
        d_write[(size_t)n * 4 + tid] = tot;
    }
}

// ============================================================================
// Op 3: mantis_compare_decode_1wave (Single-Launch 64-CTA Blackwell N=1 Gear B)
// ============================================================================

__device__ __forceinline__ void mt_barrier_64(int tid, unsigned int target_sense) {
    __syncthreads();
    if (tid == 0) {
        auto arrival = cuda::atomic_ref<unsigned int, cuda::thread_scope_device>(g_mt_barrier_arrival);
        auto sense = cuda::atomic_ref<unsigned int, cuda::thread_scope_device>(g_mt_barrier_sense);
        const unsigned int arrived = arrival.fetch_add(1u, cuda::memory_order_acq_rel);
        if (arrived == (unsigned int)(MT_GRID_64 - 1)) {
            arrival.store(0u, cuda::memory_order_relaxed);
            sense.fetch_add(1u, cuda::memory_order_release);
        } else {
            while (sense.load(cuda::memory_order_acquire) < target_sense) {
            }
        }
    }
    __syncthreads();
}

template <typename LaneT, typename WeightT>
__global__ __launch_bounds__(BLOCK_THREADS, 1)
void compare_decode_1wave_d512_r32_kernel(
    const LaneT* __restrict__ lanes,        // [4, 512]
    const WeightT* __restrict__ w_qk,       // [64, 512]
    const float* __restrict__ w_read,       // [32]
    const float* __restrict__ w_write,      // [32]
    const float* __restrict__ read_bias,    // [4]
    const float* __restrict__ write_bias,   // [4]
    const WeightT* __restrict__ w_gate,     // [512, 512]
    const WeightT* __restrict__ w_up,       // [512, 512]
    const WeightT* __restrict__ w_down,     // [512, 512]
    LaneT* __restrict__ lanes_next,         // [4, 512]
    float diff_floor,
    float eps,
    int mode_id
) {
    const int bid = blockIdx.x;    // 0..63
    const int tid = threadIdx.x;   // 0..255
    const int warp_id = tid >> 5;  // 0..7
    const int lane = tid & 31;     // 0..31

    unsigned int base_sense = 0;
    if (tid == 0) {
        auto s0 = cuda::atomic_ref<unsigned int, cuda::thread_scope_device>(g_mt_barrier_sense);
        base_sense = s0.load(cuda::memory_order_relaxed);
    }

    __shared__ float s_buf[512];  // Reused cleanly across stages (2 KB)
    __shared__ float s_red[2][WARPS_PER_BLOCK];
    __shared__ float s_rd[4];
    __shared__ float s_cf[4];
    __shared__ float s_cinv;
    __shared__ float s_dinv;

    // Stage 0: First 4 CTAs compute parameter-free RMSNorm for lanes 0..3 into g_mt_unit[4, 512]
    if (bid < 4) {
        const size_t off = (size_t)bid * 512;
        const float v0 = load_val(lanes, off + tid);
        const float v1 = load_val(lanes, off + tid + 256);
        const float wsq = warp_reduce_sum(v0 * v0 + v1 * v1);
        if (lane == 0) s_red[0][warp_id] = wsq;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < WARPS_PER_BLOCK; ++w) tot += s_red[0][w];
            const float ms = tot * (1.0f / 512.0f);
            const float ir = rsqrtf(ms + eps);
            s_cinv = ir;
            g_mt_ms[bid] = ms * ir * ir;
        }
        __syncthreads();
        const float ir = s_cinv;
        g_mt_unit[off + tid] = v0 * ir;
        g_mt_unit[off + tid + 256] = v1 * ir;
    }
    mt_barrier_64(tid, base_sense + 1u);

    // Stage 1: All 64 CTAs compute QK projection (1 row of w_qk [64, 512] per CTA x 4 lanes)
    {
        const size_t woff = (size_t)bid * 512;
        s_buf[tid] = load_val(w_qk, woff + tid);
        s_buf[tid + 256] = load_val(w_qk, woff + tid + 256);
        __syncthreads();
        if (warp_id < 4) {
            const float4* uv = reinterpret_cast<const float4*>(g_mt_unit + (size_t)warp_id * 512);
            const float4* wv = reinterpret_cast<const float4*>(s_buf);
            float acc = 0.0f;
            acc = dot4_f32(wv[lane * 4 + 0], uv[lane * 4 + 0], acc);
            acc = dot4_f32(wv[lane * 4 + 1], uv[lane * 4 + 1], acc);
            acc = dot4_f32(wv[lane * 4 + 2], uv[lane * 4 + 2], acc);
            acc = dot4_f32(wv[lane * 4 + 3], uv[lane * 4 + 3], acc);
            acc = warp_reduce_sum(acc);
            if (lane == 0) g_mt_qk[warp_id * 64 + bid] = acc;
        }
    }
    mt_barrier_64(tid, base_sense + 2u);

    // Stage 2: CTA 0 runs 4-lane peer controller + lane_inputs -> g_mt_g_in[512], g_mt_u_in[512], g_mt_write[4]
    if (bid == 0) {
        if (warp_id == 0) {
            const float ones[4] = {1.0f, 1.0f, 1.0f, 1.0f};
            float peers[4][4], rd[4], wr[4], cf[4];
            compute_controller_warp0(
                g_mt_qk, ones, w_read, w_write, read_bias, write_bias,
                32, mode_id, lane, peers, rd, wr, cf
            );
            if (lane == 0) {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    s_rd[k] = rd[k];
                    s_cf[k] = cf[k];
                    g_mt_write[k] = wr[k];
                }
            }
        }
        __syncthreads();

        float c0 = 0.0f, c1 = 0.0f, d0 = 0.0f, d1 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float u0 = g_mt_unit[k * 512 + tid];
            const float u1 = g_mt_unit[k * 512 + tid + 256];
            c0 = fmaf(s_rd[k], u0, c0);
            c1 = fmaf(s_rd[k], u1, c1);
            d0 = fmaf(s_cf[k], u0, d0);
            d1 = fmaf(s_cf[k], u1, d1);
        }
        float wcs = warp_reduce_sum(c0 * c0 + c1 * c1);
        float wds = warp_reduce_sum(d0 * d0 + d1 * d1);
        if (lane == 0) {
            s_red[0][warp_id] = wcs;
            s_red[1][warp_id] = wds;
        }
        __syncthreads();

        if (tid == 0) {
            float ct = 0.0f, dt = 0.0f;
            #pragma unroll
            for (int w = 0; w < WARPS_PER_BLOCK; ++w) {
                ct += s_red[0][w];
                dt += s_red[1][w];
            }
            const float pwr = 0.25f * (g_mt_ms[0] + g_mt_ms[1] + g_mt_ms[2] + g_mt_ms[3]);
            s_cinv = rsqrtf(ct * (1.0f / 512.0f) + eps);
            s_dinv = rsqrtf(dt * (1.0f / 512.0f) + diff_floor * pwr + eps);
        }
        __syncthreads();

        const float cinv = s_cinv;
        const float dinv = s_dinv;
        const float uo0 = c0 * cinv;
        const float uo1 = c1 * cinv;
        float go0, go1;
        if (mode_id == MODE_CONTEXT_ONLY) {
            go0 = uo0; go1 = uo1;
        } else if (mode_id == MODE_FLIP_DIFF) {
            go0 = -d0 * dinv; go1 = -d1 * dinv;
        } else if (mode_id == MODE_ZERO_DIFF) {
            go0 = 0.0f; go1 = 0.0f;
        } else {
            go0 = d0 * dinv; go1 = d1 * dinv;
        }
        g_mt_u_in[tid] = uo0;
        g_mt_u_in[tid + 256] = uo1;
        g_mt_g_in[tid] = go0;
        g_mt_g_in[tid + 256] = go1;
    }
    mt_barrier_64(tid, base_sense + 3u);

    // Stage 3: All 64 CTAs x 8 warps = 512 rows EXACTLY -> Gate + Up + SiLU -> g_mt_act[512]
    {
        const int row = (bid << 3) + warp_id;  // 0..511
        const float4* gv = reinterpret_cast<const float4*>(g_mt_g_in);
        const float4* uv = reinterpret_cast<const float4*>(g_mt_u_in);

        const float4 ga0 = gv[lane * 4 + 0];
        const float4 ga1 = gv[lane * 4 + 1];
        const float4 ga2 = gv[lane * 4 + 2];
        const float4 ga3 = gv[lane * 4 + 3];

        const float4 ua0 = uv[lane * 4 + 0];
        const float4 ua1 = uv[lane * 4 + 1];
        const float4 ua2 = uv[lane * 4 + 2];
        const float4 ua3 = uv[lane * 4 + 3];

        float g_acc = dot16_w_f32<WeightT>(w_gate + (size_t)row * 512, lane, ga0, ga1, ga2, ga3);
        float u_acc = dot16_w_f32<WeightT>(w_up + (size_t)row * 512, lane, ua0, ua1, ua2, ua3);

        g_acc = warp_reduce_sum(g_acc);
        u_acc = warp_reduce_sum(u_acc);
        if (lane == 0) {
            const float sig = 1.0f / (1.0f + expf(-g_acc));
            g_mt_act[row] = (g_acc * sig) * u_acc;
        }
    }
    mt_barrier_64(tid, base_sense + 4u);

    // Stage 4: All 64 CTAs x 8 warps = 512 cols EXACTLY -> Down + Signed 4-Lane Writeback
    {
        const int col = (bid << 3) + warp_id;  // 0..511
        const float4* av = reinterpret_cast<const float4*>(g_mt_act);
        const float4 a0 = av[lane * 4 + 0];
        const float4 a1 = av[lane * 4 + 1];
        const float4 a2 = av[lane * 4 + 2];
        const float4 a3 = av[lane * 4 + 3];

        float upd = dot16_w_f32<WeightT>(w_down + (size_t)col * 512, lane, a0, a1, a2, a3);
        upd = warp_reduce_sum(upd);
        if (lane == 0) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float wr_k = g_mt_write[k];
                const float prev = load_val(lanes, (size_t)k * 512 + col);
                store_val(lanes_next, (size_t)k * 512 + col, fmaf(wr_k, upd, prev));
            }
        }
    }
}

// ============================================================================
// C++ Dispatch Wrappers
// ============================================================================

template <typename LaneT, typename QkT, typename OutT>
void launch_prep_fwd(
    const torch::Tensor& lanes,
    const torch::Tensor& qk_raw,
    const torch::Tensor& w_read,
    const torch::Tensor& w_write,
    const torch::Tensor& read_bias,
    const torch::Tensor& write_bias,
    torch::Tensor& g_in,
    torch::Tensor& u_in,
    torch::Tensor& write_out,
    int64_t N, int64_t D, int64_t R,
    float diff_floor, float eps, int mode_id,
    cudaStream_t stream
) {
    compare_prep_fwd_kernel<LaneT, QkT, OutT><<<(int)N, BLOCK_THREADS, 0, stream>>>(
        reinterpret_cast<const LaneT*>(lanes.data_ptr()),
        reinterpret_cast<const QkT*>(qk_raw.data_ptr()),
        w_read.data_ptr<float>(),
        w_write.data_ptr<float>(),
        read_bias.data_ptr<float>(),
        write_bias.data_ptr<float>(),
        reinterpret_cast<OutT*>(g_in.data_ptr()),
        reinterpret_cast<OutT*>(u_in.data_ptr()),
        write_out.data_ptr<float>(),
        (int)D, (int)R, diff_floor, eps, mode_id
    );
}

std::vector<torch::Tensor> compare_prep_fwd(
    torch::Tensor lanes,
    torch::Tensor qk_raw,
    torch::Tensor w_read,
    torch::Tensor w_write,
    torch::Tensor read_bias,
    torch::Tensor write_bias,
    double diff_floor,
    double eps,
    int64_t mode_id,
    bool out_bf16
) {
    TORCH_CHECK(lanes.is_cuda(), "lanes must be CUDA");
    TORCH_CHECK(lanes.dim() == 3 && lanes.size(1) == 4, "lanes must be [N, 4, D]");
    const int64_t N = lanes.size(0);
    const int64_t D = lanes.size(2);
    const int64_t R = w_read.size(0);
    TORCH_CHECK(qk_raw.dim() == 3 && qk_raw.size(0) == N && qk_raw.size(1) == 4 && qk_raw.size(2) == 2 * R,
                "qk_raw must be [N, 4, 2*R]");

    auto lc = lanes.contiguous();
    auto qkc = qk_raw.contiguous();
    auto wrc = w_read.contiguous();
    auto wwc = w_write.contiguous();
    auto rbc = read_bias.contiguous();
    auto wbc = write_bias.contiguous();

    auto out_dt = out_bf16 ? torch::kBFloat16 : torch::kFloat32;
    auto g_in = torch::empty({N, D}, lc.options().dtype(out_dt));
    auto u_in = torch::empty({N, D}, lc.options().dtype(out_dt));
    auto write_out = torch::empty({N, 4}, lc.options().dtype(torch::kFloat32));
    if (N == 0) return {g_in, u_in, write_out};

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const bool l_bf = (lc.scalar_type() == torch::kBFloat16);
    const bool q_bf = (qkc.scalar_type() == torch::kBFloat16);

    #define DISPATCH_FWD(LT, QT, OT) \
        launch_prep_fwd<LT, QT, OT>(lc, qkc, wrc, wwc, rbc, wbc, g_in, u_in, write_out, \
                                    N, D, R, (float)diff_floor, (float)eps, (int)mode_id, stream)

    if (l_bf && q_bf && out_bf16) { DISPATCH_FWD(__nv_bfloat16, __nv_bfloat16, __nv_bfloat16); }
    else if (l_bf && !q_bf && out_bf16) { DISPATCH_FWD(__nv_bfloat16, float, __nv_bfloat16); }
    else if (l_bf && q_bf && !out_bf16) { DISPATCH_FWD(__nv_bfloat16, __nv_bfloat16, float); }
    else if (l_bf && !q_bf && !out_bf16) { DISPATCH_FWD(__nv_bfloat16, float, float); }
    else if (!l_bf && q_bf && out_bf16) { DISPATCH_FWD(float, __nv_bfloat16, __nv_bfloat16); }
    else if (!l_bf && !q_bf && out_bf16) { DISPATCH_FWD(float, float, __nv_bfloat16); }
    else if (!l_bf && q_bf && !out_bf16) { DISPATCH_FWD(float, __nv_bfloat16, float); }
    else { DISPATCH_FWD(float, float, float); }
    #undef DISPATCH_FWD

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {g_in, u_in, write_out};
}

template <typename LaneT, typename QkT, typename OutT>
void launch_prep_bwd(
    const torch::Tensor& lanes,
    const torch::Tensor& qk_raw,
    const torch::Tensor& w_read,
    const torch::Tensor& w_write,
    const torch::Tensor& read_bias,
    const torch::Tensor& write_bias,
    const torch::Tensor& d_g_in,
    const torch::Tensor& d_u_in,
    const torch::Tensor& d_write,
    torch::Tensor& d_lanes,
    torch::Tensor& d_qk_raw,
    torch::Tensor& d_w_read,
    torch::Tensor& d_w_write,
    torch::Tensor& d_read_bias,
    torch::Tensor& d_write_bias,
    int64_t N, int64_t D, int64_t R,
    float diff_floor, float eps, int mode_id,
    cudaStream_t stream
) {
    compare_prep_bwd_kernel<LaneT, QkT, OutT><<<(int)N, BLOCK_THREADS, 0, stream>>>(
        reinterpret_cast<const LaneT*>(lanes.data_ptr()),
        reinterpret_cast<const QkT*>(qk_raw.data_ptr()),
        w_read.data_ptr<float>(),
        w_write.data_ptr<float>(),
        read_bias.data_ptr<float>(),
        write_bias.data_ptr<float>(),
        reinterpret_cast<const OutT*>(d_g_in.data_ptr()),
        reinterpret_cast<const OutT*>(d_u_in.data_ptr()),
        d_write.data_ptr<float>(),
        reinterpret_cast<LaneT*>(d_lanes.data_ptr()),
        reinterpret_cast<QkT*>(d_qk_raw.data_ptr()),
        d_w_read.data_ptr<float>(),
        d_w_write.data_ptr<float>(),
        d_read_bias.data_ptr<float>(),
        d_write_bias.data_ptr<float>(),
        (int)D, (int)R, diff_floor, eps, mode_id
    );
}

std::vector<torch::Tensor> compare_prep_bwd(
    torch::Tensor lanes,
    torch::Tensor qk_raw,
    torch::Tensor w_read,
    torch::Tensor w_write,
    torch::Tensor read_bias,
    torch::Tensor write_bias,
    torch::Tensor d_g_in,
    torch::Tensor d_u_in,
    torch::Tensor d_write,
    double diff_floor,
    double eps,
    int64_t mode_id
) {
    const int64_t N = lanes.size(0);
    const int64_t D = lanes.size(2);
    const int64_t R = w_read.size(0);

    auto lc = lanes.contiguous();
    auto qkc = qk_raw.contiguous();
    auto wrc = w_read.contiguous();
    auto wwc = w_write.contiguous();
    auto rbc = read_bias.contiguous();
    auto wbc = write_bias.contiguous();
    auto dgc = d_g_in.contiguous();
    auto duc = d_u_in.contiguous();
    auto dwc = d_write.contiguous();

    auto d_lanes = torch::empty_like(lc);
    auto d_qk_raw = torch::empty_like(qkc);
    auto d_w_read = torch::zeros_like(wrc);
    auto d_w_write = torch::zeros_like(wwc);
    auto d_read_bias = torch::zeros_like(rbc);
    auto d_write_bias = torch::zeros_like(wbc);
    if (N == 0) return {d_lanes, d_qk_raw, d_w_read, d_w_write, d_read_bias, d_write_bias};

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const bool l_bf = (lc.scalar_type() == torch::kBFloat16);
    const bool q_bf = (qkc.scalar_type() == torch::kBFloat16);
    const bool o_bf = (dgc.scalar_type() == torch::kBFloat16);

    #define DISPATCH_BWD(LT, QT, OT) \
        launch_prep_bwd<LT, QT, OT>(lc, qkc, wrc, wwc, rbc, wbc, dgc, duc, dwc, \
                                    d_lanes, d_qk_raw, d_w_read, d_w_write, d_read_bias, d_write_bias, \
                                    N, D, R, (float)diff_floor, (float)eps, (int)mode_id, stream)

    if (l_bf && q_bf && o_bf) { DISPATCH_BWD(__nv_bfloat16, __nv_bfloat16, __nv_bfloat16); }
    else if (l_bf && !q_bf && o_bf) { DISPATCH_BWD(__nv_bfloat16, float, __nv_bfloat16); }
    else if (l_bf && q_bf && !o_bf) { DISPATCH_BWD(__nv_bfloat16, __nv_bfloat16, float); }
    else if (l_bf && !q_bf && !o_bf) { DISPATCH_BWD(__nv_bfloat16, float, float); }
    else if (!l_bf && q_bf && o_bf) { DISPATCH_BWD(float, __nv_bfloat16, __nv_bfloat16); }
    else if (!l_bf && !q_bf && o_bf) { DISPATCH_BWD(float, float, __nv_bfloat16); }
    else if (!l_bf && q_bf && !o_bf) { DISPATCH_BWD(float, __nv_bfloat16, float); }
    else { DISPATCH_BWD(float, float, float); }
    #undef DISPATCH_BWD

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {d_lanes, d_qk_raw, d_w_read, d_w_write, d_read_bias, d_write_bias};
}

torch::Tensor compare_writeback_fwd(
    torch::Tensor lanes,
    torch::Tensor update,
    torch::Tensor write
) {
    TORCH_CHECK(lanes.is_cuda(), "lanes must be CUDA");
    TORCH_CHECK(lanes.dim() == 3 && lanes.size(1) == 4, "lanes must be [N, 4, D]");
    const int64_t N = lanes.size(0);
    const int64_t D = lanes.size(2);
    auto lc = lanes.contiguous();
    auto uc = update.contiguous();
    auto wc = write.contiguous();
    auto out = torch::empty_like(lc);
    if (N == 0) return out;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const bool l_bf = (lc.scalar_type() == torch::kBFloat16);
    const bool u_bf = (uc.scalar_type() == torch::kBFloat16);

    if (l_bf && u_bf) {
        compare_writeback_fwd_kernel<__nv_bfloat16, __nv_bfloat16><<<(int)N, BLOCK_THREADS, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(lc.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(uc.data_ptr()),
            wc.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (int)D);
    } else if (l_bf && !u_bf) {
        compare_writeback_fwd_kernel<__nv_bfloat16, float><<<(int)N, BLOCK_THREADS, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(lc.data_ptr()),
            uc.data_ptr<float>(),
            wc.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (int)D);
    } else if (!l_bf && u_bf) {
        compare_writeback_fwd_kernel<float, __nv_bfloat16><<<(int)N, BLOCK_THREADS, 0, stream>>>(
            lc.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(uc.data_ptr()),
            wc.data_ptr<float>(),
            out.data_ptr<float>(), (int)D);
    } else {
        compare_writeback_fwd_kernel<float, float><<<(int)N, BLOCK_THREADS, 0, stream>>>(
            lc.data_ptr<float>(), uc.data_ptr<float>(), wc.data_ptr<float>(), out.data_ptr<float>(), (int)D);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::vector<torch::Tensor> compare_writeback_bwd(
    torch::Tensor update,
    torch::Tensor write,
    torch::Tensor d_lanes_next
) {
    const int64_t N = d_lanes_next.size(0);
    const int64_t D = d_lanes_next.size(2);
    auto uc = update.contiguous();
    auto wc = write.contiguous();
    auto dlc = d_lanes_next.contiguous();
    auto d_update = torch::empty_like(uc);
    auto d_write = torch::empty_like(wc);
    if (N == 0) return {d_update, d_write};

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const bool l_bf = (dlc.scalar_type() == torch::kBFloat16);
    const bool u_bf = (uc.scalar_type() == torch::kBFloat16);

    if (l_bf && u_bf) {
        compare_writeback_bwd_kernel<__nv_bfloat16, __nv_bfloat16><<<(int)N, BLOCK_THREADS, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(uc.data_ptr()),
            wc.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(dlc.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(d_update.data_ptr()),
            d_write.data_ptr<float>(), (int)D);
    } else if (l_bf && !u_bf) {
        compare_writeback_bwd_kernel<__nv_bfloat16, float><<<(int)N, BLOCK_THREADS, 0, stream>>>(
            uc.data_ptr<float>(), wc.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(dlc.data_ptr()),
            d_update.data_ptr<float>(), d_write.data_ptr<float>(), (int)D);
    } else if (!l_bf && u_bf) {
        compare_writeback_bwd_kernel<float, __nv_bfloat16><<<(int)N, BLOCK_THREADS, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(uc.data_ptr()),
            wc.data_ptr<float>(), dlc.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(d_update.data_ptr()),
            d_write.data_ptr<float>(), (int)D);
    } else {
        compare_writeback_bwd_kernel<float, float><<<(int)N, BLOCK_THREADS, 0, stream>>>(
            uc.data_ptr<float>(), wc.data_ptr<float>(), dlc.data_ptr<float>(),
            d_update.data_ptr<float>(), d_write.data_ptr<float>(), (int)D);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {d_update, d_write};
}

bool supports_1wave_64() {
    static int cached = -1;
    if (cached < 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceProp prop{};
        cudaGetDeviceProperties(&prop, dev);
        cached = (prop.multiProcessorCount >= MT_GRID_64) ? 1 : 0;
    }
    return cached == 1;
}

torch::Tensor compare_decode_1wave(
    torch::Tensor lanes,
    torch::Tensor w_qk,
    torch::Tensor w_read,
    torch::Tensor w_write,
    torch::Tensor read_bias,
    torch::Tensor write_bias,
    torch::Tensor w_gate,
    torch::Tensor w_up,
    torch::Tensor w_down,
    double diff_floor,
    double eps,
    int64_t mode_id
) {
    TORCH_CHECK(lanes.is_cuda(), "lanes must be CUDA");
    TORCH_CHECK(lanes.dim() == 2 && lanes.size(0) == 4 && lanes.size(1) == 512, "lanes must be [4, 512]");
    auto lc = lanes.contiguous();
    auto qkc = w_qk.contiguous();
    auto wrc = w_read.contiguous();
    auto wwc = w_write.contiguous();
    auto rbc = read_bias.contiguous();
    auto wbc = write_bias.contiguous();
    auto gc = w_gate.contiguous();
    auto uc = w_up.contiguous();
    auto dc = w_down.contiguous();
    auto out = torch::empty_like(lc);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const bool l_bf = (lc.scalar_type() == torch::kBFloat16);
    const bool w_bf = (gc.scalar_type() == torch::kBFloat16);

    if (l_bf && w_bf) {
        compare_decode_1wave_d512_r32_kernel<__nv_bfloat16, __nv_bfloat16><<<MT_GRID_64, BLOCK_THREADS, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(lc.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(qkc.data_ptr()),
            wrc.data_ptr<float>(), wwc.data_ptr<float>(), rbc.data_ptr<float>(), wbc.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(gc.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(uc.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(dc.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            (float)diff_floor, (float)eps, (int)mode_id);
    } else if (l_bf && !w_bf) {
        compare_decode_1wave_d512_r32_kernel<__nv_bfloat16, float><<<MT_GRID_64, BLOCK_THREADS, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(lc.data_ptr()),
            qkc.data_ptr<float>(),
            wrc.data_ptr<float>(), wwc.data_ptr<float>(), rbc.data_ptr<float>(), wbc.data_ptr<float>(),
            gc.data_ptr<float>(), uc.data_ptr<float>(), dc.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            (float)diff_floor, (float)eps, (int)mode_id);
    } else if (!l_bf && w_bf) {
        compare_decode_1wave_d512_r32_kernel<float, __nv_bfloat16><<<MT_GRID_64, BLOCK_THREADS, 0, stream>>>(
            lc.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(qkc.data_ptr()),
            wrc.data_ptr<float>(), wwc.data_ptr<float>(), rbc.data_ptr<float>(), wbc.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(gc.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(uc.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(dc.data_ptr()),
            out.data_ptr<float>(),
            (float)diff_floor, (float)eps, (int)mode_id);
    } else {
        compare_decode_1wave_d512_r32_kernel<float, float><<<MT_GRID_64, BLOCK_THREADS, 0, stream>>>(
            lc.data_ptr<float>(), qkc.data_ptr<float>(),
            wrc.data_ptr<float>(), wwc.data_ptr<float>(), rbc.data_ptr<float>(), wbc.data_ptr<float>(),
            gc.data_ptr<float>(), uc.data_ptr<float>(), dc.data_ptr<float>(),
            out.data_ptr<float>(),
            (float)diff_floor, (float)eps, (int)mode_id);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("compare_prep_fwd", &compare_prep_fwd, "Fused Mantis-Turbo Gear B controller + lane_inputs forward");
    m.def("compare_prep_bwd", &compare_prep_bwd, "Fused Mantis-Turbo Gear B controller + lane_inputs backward");
    m.def("compare_writeback_fwd", &compare_writeback_fwd, "Fused Mantis-Turbo Gear B signed lane writeback forward");
    m.def("compare_writeback_bwd", &compare_writeback_bwd, "Fused Mantis-Turbo Gear B signed lane writeback backward");
    m.def("compare_decode_1wave", &compare_decode_1wave, "Single-launch 1-wave Mantis-Turbo Gear B decode (N=1, D=512, R=32)");
    m.def("supports_1wave_64", &supports_1wave_64, "Check whether active CUDA GPU has >= 64 SMs for 1-wave decode");
}
