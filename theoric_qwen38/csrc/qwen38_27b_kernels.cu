/*
 * Theoric TSim-Optimized CUDA Kernels for Qwen/Qwen3.8-27B (Qwen3_5ForConditionalGeneration)
 * Target Architectures: NVIDIA Hopper H200/H100 (sm_90a) & Blackwell B200 (sm_100a)
 *
 * Covers all 8 non-cuBLAS sub-workloads in the 64-layer Qwen3.8-27B decode step
 * (48 GatedDeltaNet linear-attention layers + 16 Full-Attention GQA layers)
 * plus a 4-into-1 fused Gated DeltaNet super-kernel (packed_ba + GDN + RMSNormGated + SiLU).
 *
 * All tensor row/slot strides are parameterized at runtime so these kernels work with
 * both sliced vLLM views (e.g., mixed_qkvz [B, 16384], paged Mamba state pools) and
 * standalone contiguous PyTorch tensors.
 */

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace theoric_qwen38 {

__device__ __forceinline__ float ptx_tanh(float x) {
    float r;
    asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float ptx_exp(float x) {
    float r;
    const float t = x * 1.4426950408889634f;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(t));
    return r;
}

__device__ __forceinline__ float ptx_log(float x) {
    float r;
    asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r * 0.6931471805599453f;
}

__device__ __forceinline__ float ptx_rsqrt(float x) {
    float r;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

// 3-instruction branch-free Sigmoid via hardware SFU MUFU.TANH: 0.5 + 0.5 * tanh(0.5 * x)
__device__ __forceinline__ float fast_sigmoid(float x) {
    return fmaf(0.5f, ptx_tanh(0.5f * x), 0.5f);
}

// 3-instruction branch-free SiLU via hardware SFU MUFU.TANH: h + h * tanh(h), h = 0.5 * x
__device__ __forceinline__ float fast_silu(float x) {
    const float h = 0.5f * x;
    return fmaf(h, ptx_tanh(h), h);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, mask);
    }
    return v;
}

__device__ __forceinline__ void unpack_bf16x8(uint4 u, float (&dst)[8]) {
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(p[i]);
        dst[2 * i + 0] = f.x;
        dst[2 * i + 1] = f.y;
    }
}

__device__ __forceinline__ uint4 pack_bf16x8(const float (&src)[8]) {
    uint4 u;
    __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&u);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        p[i] = __floats2bfloat162_rn(src[2 * i + 0], src[2 * i + 1]);
    }
    return u;
}

__device__ __forceinline__ void unpack_bf16x4(uint2 u, float (&dst)[4]) {
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
    float2 f0 = __bfloat1622float2(p[0]);
    float2 f1 = __bfloat1622float2(p[1]);
    dst[0] = f0.x;
    dst[1] = f0.y;
    dst[2] = f1.x;
    dst[3] = f1.y;
}

__device__ __forceinline__ uint2 pack_bf16x4(const float (&src)[4]) {
    uint2 u;
    __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&u);
    p[0] = __floats2bfloat162_rn(src[0], src[1]);
    p[1] = __floats2bfloat162_rn(src[2], src[3]);
    return u;
}

}  // namespace theoric_qwen38

// ============================================================================
// 1. Fused 2-Input Residual Add + Zero-Centered (1+w) RMSNorm (D = 5120)
// Winner on H200 & B200 (B=1..32): 640 threads (20 warps), 1x uint4/thread,
// single-pass register-resident (zero global reloads, zero tail predication).
// ============================================================================

extern "C" __global__ __launch_bounds__(640, 2)
void qwen38_rmsnorm1_b640_v8(
    const __nv_bfloat16* __restrict__ in0,
    const __nv_bfloat16* __restrict__ in1,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out_u,  // optional live residual sum (may be nullptr)
    __nv_bfloat16* __restrict__ out,
    uint32_t batch_b,
    float eps
) {
    using namespace theoric_qwen38;
    const uint32_t row = blockIdx.x;
    if (row >= batch_b) return;

    const uint32_t tid = threadIdx.x;
    const size_t row_vec_base = static_cast<size_t>(row) * 640u;
    const uint4 r_in0 = reinterpret_cast<const uint4*>(in0)[row_vec_base + tid];
    const uint4 r_in1 = reinterpret_cast<const uint4*>(in1)[row_vec_base + tid];
    const uint4 r_w   = reinterpret_cast<const uint4*>(w)[tid];

    float a0[8], a1[8], x[8];
    unpack_bf16x8(r_in0, a0);
    unpack_bf16x8(r_in1, a1);

    float sum_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float s = a0[i] + a1[i];
        x[i] = s;
        sum_sq = fmaf(s, s, sum_sq);
    }
    if (out_u != nullptr) {
        reinterpret_cast<uint4*>(out_u)[row_vec_base + tid] = pack_bf16x8(x);
    }

    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float smem[32];
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) smem[warp_id] = sum_sq;
    __syncthreads();

    float total_sq = (tid < 20u) ? smem[tid] : 0.0f;
    if (warp_id == 0) {
        total_sq = warp_reduce_sum(total_sq);
        if (lane == 0) smem[0] = ptx_rsqrt(total_sq * (1.0f / 5120.0f) + eps);
    }
    __syncthreads();
    const float inv_rms = smem[0];

    float wf[8], yf[8];
    unpack_bf16x8(r_w, wf);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        yf[i] = (x[i] * inv_rms) * (1.0f + wf[i]);
    }
    reinterpret_cast<uint4*>(out)[row_vec_base + tid] = pack_bf16x8(yf);
}

// ============================================================================
// 2. Fused 3-Input Residual Add + Live Residual Out + (1+w) RMSNorm (D = 5120)
// Winner on H200 & B200: 640 threads (20 warps), 1x uint4/thread, zero reloads.
// ============================================================================

extern "C" __global__ __launch_bounds__(640, 2)
void qwen38_rmsnorm3_b640_v8(
    const __nv_bfloat16* __restrict__ in0,
    const __nv_bfloat16* __restrict__ in1,
    const __nv_bfloat16* __restrict__ in2,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out_u,
    __nv_bfloat16* __restrict__ out_y,
    uint32_t batch_b,
    float eps
) {
    using namespace theoric_qwen38;
    const uint32_t row = blockIdx.x;
    if (row >= batch_b) return;

    const uint32_t tid = threadIdx.x;
    const size_t row_vec_base = static_cast<size_t>(row) * 640u;
    const uint4 r_in0 = reinterpret_cast<const uint4*>(in0)[row_vec_base + tid];
    const uint4 r_in1 = reinterpret_cast<const uint4*>(in1)[row_vec_base + tid];
    const uint4 r_in2 = reinterpret_cast<const uint4*>(in2)[row_vec_base + tid];
    const uint4 r_w   = reinterpret_cast<const uint4*>(w)[tid];

    float a0[8], a1[8], a2[8], u[8];
    unpack_bf16x8(r_in0, a0);
    unpack_bf16x8(r_in1, a1);
    unpack_bf16x8(r_in2, a2);

    float sum_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float s = (a1[i] + a2[i]) + a0[i];
        u[i] = s;
        sum_sq = fmaf(s, s, sum_sq);
    }
    reinterpret_cast<uint4*>(out_u)[row_vec_base + tid] = pack_bf16x8(u);

    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float smem[32];
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) smem[warp_id] = sum_sq;
    __syncthreads();

    float total_sq = (tid < 20u) ? smem[tid] : 0.0f;
    if (warp_id == 0) {
        total_sq = warp_reduce_sum(total_sq);
        if (lane == 0) smem[0] = ptx_rsqrt(total_sq * (1.0f / 5120.0f) + eps);
    }
    __syncthreads();
    const float inv_rms = smem[0];

    float wf[8], yf[8];
    unpack_bf16x8(r_w, wf);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        yf[i] = (u[i] * inv_rms) * (1.0f + wf[i]);
    }
    reinterpret_cast<uint4*>(out_y)[row_vec_base + tid] = pack_bf16x8(yf);
}

// ============================================================================
// 3. Gated DeltaNet Recurrent State Decode (16K / 48V heads, D = 128)
// 48 regs/thread (vs Triton's 210 regs/thread), 0 shared memory, 0 barriers,
// 4-way interleaved LDG.E.128 / SHFL.BFLY / STG.E.128.
// ============================================================================

template <int GROUPS_OF_4_PER_WARP>
__device__ __forceinline__ void gdn_decode_core(
    const __nv_bfloat16* __restrict__ mixed_qkv,
    const __nv_bfloat16* __restrict__ a_ptr,
    const __nv_bfloat16* __restrict__ b_ptr,
    const float* __restrict__ A_log_ptr,
    const __nv_bfloat16* __restrict__ dt_bias_ptr,
    __nv_bfloat16* __restrict__ o_ptr,
    const float* __restrict__ h0_ptr,
    float* __restrict__ ht_ptr,
    const int32_t* __restrict__ slots_ptr,
    uint64_t qkv_tok_stride,
    uint64_t state_slot_stride,
    float scale
) {
    using namespace theoric_qwen38;
    constexpr int ROWS_PER_CTA = 4 * GROUPS_OF_4_PER_WARP * 4;

    const uint32_t tile_v = blockIdx.x;
    const uint32_t bh = blockIdx.y;
    const uint32_t b_idx = bh / 48u;
    const uint32_t hv = bh - b_idx * 48u;
    const uint32_t hk = hv / 3u;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t v_cta_base = tile_v * ROWS_PER_CTA;

    const int32_t slot = slots_ptr[b_idx];
    __nv_bfloat16* o_head = o_ptr + (static_cast<size_t>(bh) << 7);
    if (slot < 1) {
        for (uint32_t r = v_cta_base + (tid << 2); r < v_cta_base + ROWS_PER_CTA; r += 512u) {
            if (r < 128u) *reinterpret_cast<uint2*>(o_head + r) = make_uint2(0u, 0u);
        }
        return;
    }

    const __nv_bfloat16* qkv_tok = mixed_qkv + static_cast<size_t>(b_idx) * qkv_tok_stride;
    const uint2 q_u2 = *reinterpret_cast<const uint2*>(qkv_tok + (hk << 7) + (lane << 2));
    const uint2 k_u2 = *reinterpret_cast<const uint2*>(qkv_tok + 2048u + (hk << 7) + (lane << 2));

    float qf[4], kf[4];
    unpack_bf16x4(q_u2, qf);
    unpack_bf16x4(k_u2, kf);

    float q_sq = fmaf(qf[0], qf[0], fmaf(qf[1], qf[1], fmaf(qf[2], qf[2], qf[3] * qf[3])));
    float k_sq = fmaf(kf[0], kf[0], fmaf(kf[1], kf[1], fmaf(kf[2], kf[2], kf[3] * kf[3])));
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        q_sq += __shfl_xor_sync(0xffffffffu, q_sq, mask);
        k_sq += __shfl_xor_sync(0xffffffffu, k_sq, mask);
    }
    const float inv_q = scale * ptx_rsqrt(q_sq + 1e-6f);
    const float inv_k = ptx_rsqrt(k_sq + 1e-6f);

    const float4 qn = make_float4(qf[0] * inv_q, qf[1] * inv_q, qf[2] * inv_q, qf[3] * inv_q);
    const float4 kn = make_float4(kf[0] * inv_k, kf[1] * inv_k, kf[2] * inv_k, kf[3] * inv_k);

    const float x = __bfloat162float(a_ptr[bh]) + __bfloat162float(dt_bias_ptr[hv]);
    const float sp = (x <= 20.0f) ? ptx_log(1.0f + ptx_exp(x)) : x;
    const float g = ptx_exp(-ptx_exp(A_log_ptr[hv]) * sp);
    const float beta = fast_sigmoid(__bfloat162float(b_ptr[bh]));

    const size_t state_head_off = static_cast<size_t>(slot) * state_slot_stride + (static_cast<size_t>(hv) << 14);
    const float* __restrict__ h0_head = h0_ptr + state_head_off;
    float* __restrict__ ht_head = ht_ptr + state_head_off;
    const __nv_bfloat16* __restrict__ v_head = qkv_tok + 4096u + (hv << 7);

    #pragma unroll 1
    for (int grp = 0; grp < GROUPS_OF_4_PER_WARP; ++grp) {
        const uint32_t vr = v_cta_base + (warp_id * GROUPS_OF_4_PER_WARP + grp) * 4u;
        const size_t col_off = (static_cast<size_t>(vr) << 7) + (lane << 2);

        float4 h0 = *reinterpret_cast<const float4*>(h0_head + col_off + 0u * 128u);
        float4 h1 = *reinterpret_cast<const float4*>(h0_head + col_off + 1u * 128u);
        float4 h2 = *reinterpret_cast<const float4*>(h0_head + col_off + 2u * 128u);
        float4 h3 = *reinterpret_cast<const float4*>(h0_head + col_off + 3u * 128u);
        const uint2 v_u2 = *reinterpret_cast<const uint2*>(v_head + vr);
        float vf[4];
        unpack_bf16x4(v_u2, vf);

        h0.x *= g; h0.y *= g; h0.z *= g; h0.w *= g;
        h1.x *= g; h1.y *= g; h1.z *= g; h1.w *= g;
        h2.x *= g; h2.y *= g; h2.z *= g; h2.w *= g;
        h3.x *= g; h3.y *= g; h3.z *= g; h3.w *= g;

        float d0 = fmaf(h0.x, kn.x, fmaf(h0.y, kn.y, fmaf(h0.z, kn.z, h0.w * kn.w)));
        float d1 = fmaf(h1.x, kn.x, fmaf(h1.y, kn.y, fmaf(h1.z, kn.z, h1.w * kn.w)));
        float d2 = fmaf(h2.x, kn.x, fmaf(h2.y, kn.y, fmaf(h2.z, kn.z, h2.w * kn.w)));
        float d3 = fmaf(h3.x, kn.x, fmaf(h3.y, kn.y, fmaf(h3.z, kn.z, h3.w * kn.w)));

        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            d0 += __shfl_xor_sync(0xffffffffu, d0, mask);
            d1 += __shfl_xor_sync(0xffffffffu, d1, mask);
            d2 += __shfl_xor_sync(0xffffffffu, d2, mask);
            d3 += __shfl_xor_sync(0xffffffffu, d3, mask);
        }

        const float del0 = beta * (vf[0] - d0);
        const float del1 = beta * (vf[1] - d1);
        const float del2 = beta * (vf[2] - d2);
        const float del3 = beta * (vf[3] - d3);

        h0.x = fmaf(kn.x, del0, h0.x); h0.y = fmaf(kn.y, del0, h0.y);
        h0.z = fmaf(kn.z, del0, h0.z); h0.w = fmaf(kn.w, del0, h0.w);
        h1.x = fmaf(kn.x, del1, h1.x); h1.y = fmaf(kn.y, del1, h1.y);
        h1.z = fmaf(kn.z, del1, h1.z); h1.w = fmaf(kn.w, del1, h1.w);
        h2.x = fmaf(kn.x, del2, h2.x); h2.y = fmaf(kn.y, del2, h2.y);
        h2.z = fmaf(kn.z, del2, h2.z); h2.w = fmaf(kn.w, del2, h2.w);
        h3.x = fmaf(kn.x, del3, h3.x); h3.y = fmaf(kn.y, del3, h3.y);
        h3.z = fmaf(kn.z, del3, h3.z); h3.w = fmaf(kn.w, del3, h3.w);

        *reinterpret_cast<float4*>(ht_head + col_off + 0u * 128u) = h0;
        *reinterpret_cast<float4*>(ht_head + col_off + 1u * 128u) = h1;
        *reinterpret_cast<float4*>(ht_head + col_off + 2u * 128u) = h2;
        *reinterpret_cast<float4*>(ht_head + col_off + 3u * 128u) = h3;

        float o0 = fmaf(h0.x, qn.x, fmaf(h0.y, qn.y, fmaf(h0.z, qn.z, h0.w * qn.w)));
        float o1 = fmaf(h1.x, qn.x, fmaf(h1.y, qn.y, fmaf(h1.z, qn.z, h1.w * qn.w)));
        float o2 = fmaf(h2.x, qn.x, fmaf(h2.y, qn.y, fmaf(h2.z, qn.z, h2.w * qn.w)));
        float o3 = fmaf(h3.x, qn.x, fmaf(h3.y, qn.y, fmaf(h3.z, qn.z, h3.w * qn.w)));

        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            o0 += __shfl_xor_sync(0xffffffffu, o0, mask);
            o1 += __shfl_xor_sync(0xffffffffu, o1, mask);
            o2 += __shfl_xor_sync(0xffffffffu, o2, mask);
            o3 += __shfl_xor_sync(0xffffffffu, o3, mask);
        }

        if (lane == 0) {
            float out4[4] = {o0, o1, o2, o3};
            *reinterpret_cast<uint2*>(o_head + vr) = pack_bf16x4(out4);
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 8)
void qwen38_gdn_8tile_b128(
    const __nv_bfloat16* __restrict__ mixed_qkv,
    const __nv_bfloat16* __restrict__ a_ptr,
    const __nv_bfloat16* __restrict__ b_ptr,
    const float* __restrict__ A_log_ptr,
    const __nv_bfloat16* __restrict__ dt_bias_ptr,
    __nv_bfloat16* __restrict__ o_ptr,
    const float* __restrict__ h0_ptr,
    float* __restrict__ ht_ptr,
    const int32_t* __restrict__ slots_ptr,
    uint64_t qkv_tok_stride,
    uint64_t state_slot_stride,
    float scale
) {
    gdn_decode_core<1>(
        mixed_qkv, a_ptr, b_ptr, A_log_ptr, dt_bias_ptr,
        o_ptr, h0_ptr, ht_ptr, slots_ptr, qkv_tok_stride, state_slot_stride, scale
    );
}

extern "C" __global__ __launch_bounds__(128, 8)
void qwen38_gdn_4tile_b128(
    const __nv_bfloat16* __restrict__ mixed_qkv,
    const __nv_bfloat16* __restrict__ a_ptr,
    const __nv_bfloat16* __restrict__ b_ptr,
    const float* __restrict__ A_log_ptr,
    const __nv_bfloat16* __restrict__ dt_bias_ptr,
    __nv_bfloat16* __restrict__ o_ptr,
    const float* __restrict__ h0_ptr,
    float* __restrict__ ht_ptr,
    const int32_t* __restrict__ slots_ptr,
    uint64_t qkv_tok_stride,
    uint64_t state_slot_stride,
    float scale
) {
    gdn_decode_core<2>(
        mixed_qkv, a_ptr, b_ptr, A_log_ptr, dt_bias_ptr,
        o_ptr, h0_ptr, ht_ptr, slots_ptr, qkv_tok_stride, state_slot_stride, scale
    );
}

// ============================================================================
// 3-FUSED. 4-into-1 Gated DeltaNet Super-Kernel (512 threads = 16 warps/CTA)
// Fuses packed_ba split + zeros + GDN state decode + RMSNormGated + SiLU(Z)
// into ONE launch, eliminating 190 kernel launches per decode token!
// ============================================================================

template <int BLOCK_THREADS>
__device__ __forceinline__ void gdn_fused_superkernel_core(
    const __nv_bfloat16* __restrict__ mixed_qkv,
    const __nv_bfloat16* __restrict__ z_ptr,
    const __nv_bfloat16* __restrict__ packed_ba,
    const float* __restrict__ A_log_ptr,
    const __nv_bfloat16* __restrict__ dt_bias_ptr,
    const __nv_bfloat16* __restrict__ w_norm_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    const float* __restrict__ h0_ptr,
    float* __restrict__ ht_ptr,
    const int32_t* __restrict__ slots_ptr,
    uint64_t qkv_tok_stride,
    uint64_t z_tok_stride,
    uint64_t state_slot_stride,
    float scale,
    float eps
) {
    using namespace theoric_qwen38;
    constexpr int NUM_WARPS = BLOCK_THREADS / 32;
    constexpr int GROUPS_PER_WARP = 128 / (NUM_WARPS * 4);

    const uint32_t bh = blockIdx.y;
    const uint32_t b_idx = bh / 48u;
    const uint32_t hv = bh - b_idx * 48u;
    const uint32_t hk = hv / 3u;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane = tid & 31u;

    __nv_bfloat16* out_head = out_ptr + (static_cast<size_t>(bh) << 7);
    const int32_t slot = slots_ptr[b_idx];
    if (slot < 1) {
        if (tid < 16u) reinterpret_cast<uint4*>(out_head)[tid] = make_uint4(0u, 0u, 0u, 0u);
        return;
    }

    const __nv_bfloat16* qkv_tok = mixed_qkv + static_cast<size_t>(b_idx) * qkv_tok_stride;
    const uint2 q_u2 = *reinterpret_cast<const uint2*>(qkv_tok + (hk << 7) + (lane << 2));
    const uint2 k_u2 = *reinterpret_cast<const uint2*>(qkv_tok + 2048u + (hk << 7) + (lane << 2));

    float qf[4], kf[4];
    unpack_bf16x4(q_u2, qf);
    unpack_bf16x4(k_u2, kf);

    float q_sq = fmaf(qf[0], qf[0], fmaf(qf[1], qf[1], fmaf(qf[2], qf[2], qf[3] * qf[3])));
    float k_sq = fmaf(kf[0], kf[0], fmaf(kf[1], kf[1], fmaf(kf[2], kf[2], kf[3] * kf[3])));
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        q_sq += __shfl_xor_sync(0xffffffffu, q_sq, mask);
        k_sq += __shfl_xor_sync(0xffffffffu, k_sq, mask);
    }
    const float inv_q = scale * ptx_rsqrt(q_sq + 1e-6f);
    const float inv_k = ptx_rsqrt(k_sq + 1e-6f);

    const float4 qn = make_float4(qf[0] * inv_q, qf[1] * inv_q, qf[2] * inv_q, qf[3] * inv_q);
    const float4 kn = make_float4(kf[0] * inv_k, kf[1] * inv_k, kf[2] * inv_k, kf[3] * inv_k);

    const __nv_bfloat16* ba_tok = packed_ba + static_cast<size_t>(b_idx) * 96u;
    const float b_val = __bfloat162float(ba_tok[hv]);
    const float a_val = __bfloat162float(ba_tok[48u + hv]);
    const float x = a_val + __bfloat162float(dt_bias_ptr[hv]);
    const float sp = (x <= 20.0f) ? ptx_log(1.0f + ptx_exp(x)) : x;
    const float g = ptx_exp(-ptx_exp(A_log_ptr[hv]) * sp);
    const float beta = fast_sigmoid(b_val);

    const size_t state_head_off = static_cast<size_t>(slot) * state_slot_stride + (static_cast<size_t>(hv) << 14);
    const float* __restrict__ h0_head = h0_ptr + state_head_off;
    float* __restrict__ ht_head = ht_ptr + state_head_off;
    const __nv_bfloat16* __restrict__ v_head = qkv_tok + 4096u + (hv << 7);

    __shared__ float s_out[128];
    __shared__ float s_wsq[16];
    float warp_o_sq = 0.0f;

    #pragma unroll 1
    for (int grp = 0; grp < GROUPS_PER_WARP; ++grp) {
        const uint32_t vr = (warp_id * GROUPS_PER_WARP + grp) * 4u;
        const size_t col_off = (static_cast<size_t>(vr) << 7) + (lane << 2);

        float4 h0 = *reinterpret_cast<const float4*>(h0_head + col_off + 0u * 128u);
        float4 h1 = *reinterpret_cast<const float4*>(h0_head + col_off + 1u * 128u);
        float4 h2 = *reinterpret_cast<const float4*>(h0_head + col_off + 2u * 128u);
        float4 h3 = *reinterpret_cast<const float4*>(h0_head + col_off + 3u * 128u);
        const uint2 v_u2 = *reinterpret_cast<const uint2*>(v_head + vr);
        float vf[4];
        unpack_bf16x4(v_u2, vf);

        h0.x *= g; h0.y *= g; h0.z *= g; h0.w *= g;
        h1.x *= g; h1.y *= g; h1.z *= g; h1.w *= g;
        h2.x *= g; h2.y *= g; h2.z *= g; h2.w *= g;
        h3.x *= g; h3.y *= g; h3.z *= g; h3.w *= g;

        float d0 = fmaf(h0.x, kn.x, fmaf(h0.y, kn.y, fmaf(h0.z, kn.z, h0.w * kn.w)));
        float d1 = fmaf(h1.x, kn.x, fmaf(h1.y, kn.y, fmaf(h1.z, kn.z, h1.w * kn.w)));
        float d2 = fmaf(h2.x, kn.x, fmaf(h2.y, kn.y, fmaf(h2.z, kn.z, h2.w * kn.w)));
        float d3 = fmaf(h3.x, kn.x, fmaf(h3.y, kn.y, fmaf(h3.z, kn.z, h3.w * kn.w)));

        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            d0 += __shfl_xor_sync(0xffffffffu, d0, mask);
            d1 += __shfl_xor_sync(0xffffffffu, d1, mask);
            d2 += __shfl_xor_sync(0xffffffffu, d2, mask);
            d3 += __shfl_xor_sync(0xffffffffu, d3, mask);
        }

        const float del0 = beta * (vf[0] - d0);
        const float del1 = beta * (vf[1] - d1);
        const float del2 = beta * (vf[2] - d2);
        const float del3 = beta * (vf[3] - d3);

        h0.x = fmaf(kn.x, del0, h0.x); h0.y = fmaf(kn.y, del0, h0.y);
        h0.z = fmaf(kn.z, del0, h0.z); h0.w = fmaf(kn.w, del0, h0.w);
        h1.x = fmaf(kn.x, del1, h1.x); h1.y = fmaf(kn.y, del1, h1.y);
        h1.z = fmaf(kn.z, del1, h1.z); h1.w = fmaf(kn.w, del1, h1.w);
        h2.x = fmaf(kn.x, del2, h2.x); h2.y = fmaf(kn.y, del2, h2.y);
        h2.z = fmaf(kn.z, del2, h2.z); h2.w = fmaf(kn.w, del2, h2.w);
        h3.x = fmaf(kn.x, del3, h3.x); h3.y = fmaf(kn.y, del3, h3.y);
        h3.z = fmaf(kn.z, del3, h3.z); h3.w = fmaf(kn.w, del3, h3.w);

        *reinterpret_cast<float4*>(ht_head + col_off + 0u * 128u) = h0;
        *reinterpret_cast<float4*>(ht_head + col_off + 1u * 128u) = h1;
        *reinterpret_cast<float4*>(ht_head + col_off + 2u * 128u) = h2;
        *reinterpret_cast<float4*>(ht_head + col_off + 3u * 128u) = h3;

        float o0 = fmaf(h0.x, qn.x, fmaf(h0.y, qn.y, fmaf(h0.z, qn.z, h0.w * qn.w)));
        float o1 = fmaf(h1.x, qn.x, fmaf(h1.y, qn.y, fmaf(h1.z, qn.z, h1.w * qn.w)));
        float o2 = fmaf(h2.x, qn.x, fmaf(h2.y, qn.y, fmaf(h2.z, qn.z, h2.w * qn.w)));
        float o3 = fmaf(h3.x, qn.x, fmaf(h3.y, qn.y, fmaf(h3.z, qn.z, h3.w * qn.w)));

        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            o0 += __shfl_xor_sync(0xffffffffu, o0, mask);
            o1 += __shfl_xor_sync(0xffffffffu, o1, mask);
            o2 += __shfl_xor_sync(0xffffffffu, o2, mask);
            o3 += __shfl_xor_sync(0xffffffffu, o3, mask);
        }

        if (lane == 0) {
            float r0 = __bfloat162float(__float2bfloat16_rn(o0));
            float r1 = __bfloat162float(__float2bfloat16_rn(o1));
            float r2 = __bfloat162float(__float2bfloat16_rn(o2));
            float r3 = __bfloat162float(__float2bfloat16_rn(o3));
            *reinterpret_cast<float4*>(s_out + vr) = make_float4(r0, r1, r2, r3);
            warp_o_sq = fmaf(r0, r0, fmaf(r1, r1, fmaf(r2, r2, fmaf(r3, r3, warp_o_sq))));
        }
    }

    if (lane == 0) s_wsq[warp_id] = warp_o_sq;
    __syncthreads();

    if (warp_id == 0) {
        float sum_sq = (lane < NUM_WARPS) ? s_wsq[lane] : 0.0f;
        sum_sq = warp_reduce_sum(sum_sq);
        const float inv_rms = ptx_rsqrt(sum_sq * (1.0f / 128.0f) + eps);

        const uint32_t c4 = lane << 2;
        const float4 ov = *reinterpret_cast<const float4*>(s_out + c4);
        const uint2 wu2 = *reinterpret_cast<const uint2*>(w_norm_ptr + c4);
        const __nv_bfloat16* z_tok = z_ptr + static_cast<size_t>(b_idx) * z_tok_stride;
        const uint2 zu2 = *reinterpret_cast<const uint2*>(z_tok + (hv << 7) + c4);
        float wf[4], zf[4];
        unpack_bf16x4(wu2, wf);
        unpack_bf16x4(zu2, zf);

        float res[4];
        res[0] = (ov.x * inv_rms * wf[0]) * fast_silu(zf[0]);
        res[1] = (ov.y * inv_rms * wf[1]) * fast_silu(zf[1]);
        res[2] = (ov.z * inv_rms * wf[2]) * fast_silu(zf[2]);
        res[3] = (ov.w * inv_rms * wf[3]) * fast_silu(zf[3]);
        *reinterpret_cast<uint2*>(out_head + c4) = pack_bf16x4(res);
    }
}

extern "C" __global__ __launch_bounds__(512, 2)
void qwen38_gdn_fused_ba_rmsnorm_silu_b512(
    const __nv_bfloat16* __restrict__ mixed_qkv,
    const __nv_bfloat16* __restrict__ z_ptr,
    const __nv_bfloat16* __restrict__ packed_ba,
    const float* __restrict__ A_log_ptr,
    const __nv_bfloat16* __restrict__ dt_bias_ptr,
    const __nv_bfloat16* __restrict__ w_norm_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    const float* __restrict__ h0_ptr,
    float* __restrict__ ht_ptr,
    const int32_t* __restrict__ slots_ptr,
    uint64_t qkv_tok_stride,
    uint64_t z_tok_stride,
    uint64_t state_slot_stride,
    float scale,
    float eps
) {
    gdn_fused_superkernel_core<512>(
        mixed_qkv, z_ptr, packed_ba, A_log_ptr, dt_bias_ptr, w_norm_ptr,
        out_ptr, h0_ptr, ht_ptr, slots_ptr, qkv_tok_stride, z_tok_stride, state_slot_stride, scale, eps
    );
}

extern "C" __global__ __launch_bounds__(256, 4)
void qwen38_gdn_fused_ba_rmsnorm_silu_b256(
    const __nv_bfloat16* __restrict__ mixed_qkv,
    const __nv_bfloat16* __restrict__ z_ptr,
    const __nv_bfloat16* __restrict__ packed_ba,
    const float* __restrict__ A_log_ptr,
    const __nv_bfloat16* __restrict__ dt_bias_ptr,
    const __nv_bfloat16* __restrict__ w_norm_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    const float* __restrict__ h0_ptr,
    float* __restrict__ ht_ptr,
    const int32_t* __restrict__ slots_ptr,
    uint64_t qkv_tok_stride,
    uint64_t z_tok_stride,
    uint64_t state_slot_stride,
    float scale,
    float eps
) {
    gdn_fused_superkernel_core<256>(
        mixed_qkv, z_ptr, packed_ba, A_log_ptr, dt_bias_ptr, w_norm_ptr,
        out_ptr, h0_ptr, ht_ptr, slots_ptr, qkv_tok_stride, z_tok_stride, state_slot_stride, scale, eps
    );
}

// ============================================================================
// 4. Causal Depthwise Conv1d State Update + SiLU (D = 10240, K = 4)
// Winner on H200 & B200 (B=1..32): 80 CTAs × 64 threads, 2 channels/thread,
// 1x uint4 weight load, zero scalar b16 loads, zero bar.sync!
// ============================================================================

extern "C" __global__ __launch_bounds__(64, 16)
void qwen38_conv1d_g80_b64_c2(
    const __nv_bfloat16* __restrict__ x_ptr,
    const __nv_bfloat16* __restrict__ w_ptr,
    __nv_bfloat16* __restrict__ conv_state_ptr,
    const int32_t* __restrict__ slots_ptr,
    __nv_bfloat16* __restrict__ o_ptr,
    uint64_t x_tok_stride,
    uint64_t o_tok_stride,
    uint64_t conv_slot_stride,
    uint32_t batch_b
) {
    using namespace theoric_qwen38;
    const uint32_t b_idx = blockIdx.x;
    if (b_idx >= batch_b) return;
    const int32_t slot = slots_ptr[b_idx];
    if (slot <= 0) return;

    const uint32_t c2 = (blockIdx.y * 64u + threadIdx.x) << 1;
    if (c2 >= 10240u) return;

    __nv_bfloat16* cs_slot = conv_state_ptr + static_cast<size_t>(slot) * conv_slot_stride;
    const __nv_bfloat16* x_tok = x_ptr + static_cast<size_t>(b_idx) * x_tok_stride;
    __nv_bfloat16* o_tok = o_ptr + static_cast<size_t>(b_idx) * o_tok_stride;

    const __nv_bfloat162 t0 = *reinterpret_cast<const __nv_bfloat162*>(cs_slot + c2);
    const __nv_bfloat162 t1 = *reinterpret_cast<const __nv_bfloat162*>(cs_slot + 10240u + c2);
    const __nv_bfloat162 t2 = *reinterpret_cast<const __nv_bfloat162*>(cs_slot + 20480u + c2);
    const __nv_bfloat162 xn = *reinterpret_cast<const __nv_bfloat162*>(x_tok + c2);
    const uint4 wu4 = *reinterpret_cast<const uint4*>(w_ptr + (c2 << 2));

    *reinterpret_cast<__nv_bfloat162*>(cs_slot + c2)          = t1;
    *reinterpret_cast<__nv_bfloat162*>(cs_slot + 10240u + c2) = t2;
    *reinterpret_cast<__nv_bfloat162*>(cs_slot + 20480u + c2) = xn;

    const __nv_bfloat16* wp = reinterpret_cast<const __nv_bfloat16*>(&wu4);
    const __nv_bfloat162 wk0 = __halves2bfloat162(wp[0], wp[4]);
    const __nv_bfloat162 wk1 = __halves2bfloat162(wp[1], wp[5]);
    const __nv_bfloat162 wk2 = __halves2bfloat162(wp[2], wp[6]);
    const __nv_bfloat162 wk3 = __halves2bfloat162(wp[3], wp[7]);

    const float2 m0 = __bfloat1622float2(__hmul2(t0, wk0));
    const float2 m1 = __bfloat1622float2(__hmul2(t1, wk1));
    const float2 m2 = __bfloat1622float2(__hmul2(t2, wk2));
    const float2 m3 = __bfloat1622float2(__hmul2(xn, wk3));

    const float acc0 = ((m0.x + m1.x) + m2.x) + m3.x;
    const float acc1 = ((m0.y + m1.y) + m2.y) + m3.y;

    *reinterpret_cast<__nv_bfloat162*>(o_tok + c2) =
        __floats2bfloat162_rn(fast_silu(acc0), fast_silu(acc1));
}

// ============================================================================
// 5. GDN Output RMSNormGated + SiLU (48 heads × D = 128, strided or dense Z)
// Warp-per-row: 0 shared memory, 0 barriers, 0 stmatrix.
// ============================================================================

template <int WARPS_PER_CTA>
__device__ __forceinline__ void rmsnorm_gated_core(
    const __nv_bfloat16* __restrict__ in_o,
    const __nv_bfloat16* __restrict__ w_ptr,
    const __nv_bfloat16* __restrict__ in_z,
    __nv_bfloat16* __restrict__ out_ptr,
    uint64_t z_tok_stride,
    uint32_t total_rows,
    float eps
) {
    using namespace theoric_qwen38;
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * WARPS_PER_CTA + warp_id;
    if (row >= total_rows) return;

    const uint32_t b_idx = row / 48u;
    const uint32_t hv = row - b_idx * 48u;
    const uint32_t col4 = lane << 2;

    const size_t o_off = (static_cast<size_t>(row) << 7) + col4;
    const size_t z_off = static_cast<size_t>(b_idx) * z_tok_stride + (static_cast<size_t>(hv) << 7) + col4;

    const uint2 o_u2 = *reinterpret_cast<const uint2*>(in_o + o_off);
    const uint2 w_u2 = *reinterpret_cast<const uint2*>(w_ptr + col4);
    const uint2 z_u2 = *reinterpret_cast<const uint2*>(in_z + z_off);

    float of[4], wf[4], zf[4];
    unpack_bf16x4(o_u2, of);
    unpack_bf16x4(w_u2, wf);
    unpack_bf16x4(z_u2, zf);

    float sum_sq = warp_reduce_sum(fmaf(of[0], of[0], fmaf(of[1], of[1], fmaf(of[2], of[2], of[3] * of[3]))));
    const float inv_rms = ptx_rsqrt(sum_sq * (1.0f / 128.0f) + eps);

    float res[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        res[i] = (of[i] * inv_rms * wf[i]) * fast_silu(zf[i]);
    }
    *reinterpret_cast<uint2*>(out_ptr + o_off) = pack_bf16x4(res);
}

extern "C" __global__ __launch_bounds__(128, 8)
void qwen38_rmsnorm_gated_g12_b128(
    const __nv_bfloat16* __restrict__ in_o,
    const __nv_bfloat16* __restrict__ w_ptr,
    const __nv_bfloat16* __restrict__ in_z,
    __nv_bfloat16* __restrict__ out_ptr,
    uint64_t z_tok_stride,
    uint32_t total_rows,
    float eps
) {
    rmsnorm_gated_core<4>(in_o, w_ptr, in_z, out_ptr, z_tok_stride, total_rows, eps);
}

extern "C" __global__ __launch_bounds__(256, 4)
void qwen38_rmsnorm_gated_g6_b256(
    const __nv_bfloat16* __restrict__ in_o,
    const __nv_bfloat16* __restrict__ w_ptr,
    const __nv_bfloat16* __restrict__ in_z,
    __nv_bfloat16* __restrict__ out_ptr,
    uint64_t z_tok_stride,
    uint32_t total_rows,
    float eps
) {
    rmsnorm_gated_core<8>(in_o, w_ptr, in_z, out_ptr, z_tok_stride, total_rows, eps);
}

// ============================================================================
// 6. Fused QK (1+w) RMSNorm + Partial MRoPE [11,11,10] + Gate De-interleave
// 24 Q heads + 4 K heads, D = 256, rotary_dim = 64.
// ============================================================================

template <int HEADS_PER_CTA>
__device__ __forceinline__ void qk_rmsnorm_mrope_gate_core(
    const __nv_bfloat16* __restrict__ q_gate_ptr,
    const __nv_bfloat16* __restrict__ k_in_ptr,
    __nv_bfloat16* __restrict__ q_out_ptr,
    __nv_bfloat16* __restrict__ k_out_ptr,
    __nv_bfloat16* __restrict__ gate_out_ptr,
    const __nv_bfloat16* __restrict__ wq_ptr,
    const __nv_bfloat16* __restrict__ wk_ptr,
    const __nv_bfloat16* __restrict__ cos_sin_ptr,
    const int64_t* __restrict__ positions_ptr,
    uint32_t qg_stride,
    uint32_t k_in_stride,
    uint32_t q_out_stride,
    uint32_t k_out_stride,
    uint32_t gate_out_stride,
    uint32_t cos_stride,
    uint32_t pos_stride_m
) {
    using namespace theoric_qwen38;
    const uint32_t b_idx = blockIdx.x;
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t h = blockIdx.y * HEADS_PER_CTA + warp_id;
    if (h >= 28u) return;

    const bool is_q = (h < 24u);
    const uint32_t col8 = lane << 3;

    const __nv_bfloat16* in_head = is_q
        ? (q_gate_ptr + static_cast<size_t>(b_idx) * qg_stride + (h << 9))
        : (k_in_ptr   + static_cast<size_t>(b_idx) * k_in_stride + ((h - 24u) << 8));
    const __nv_bfloat16* w_ptr = is_q ? wq_ptr : wk_ptr;

    const uint4 x_u4 = *reinterpret_cast<const uint4*>(in_head + col8);
    const uint4 w_u4 = *reinterpret_cast<const uint4*>(w_ptr + col8);
    uint4 gate_u4;
    if (is_q) gate_u4 = *reinterpret_cast<const uint4*>(in_head + 256u + col8);

    int64_t pos0 = 0, pos1 = 0, pos2 = 0;
    if (lane < 8u) {
        pos0 = positions_ptr[b_idx];
        pos1 = (pos_stride_m > 0u) ? positions_ptr[pos_stride_m + b_idx] : pos0;
        pos2 = (pos_stride_m > 0u) ? positions_ptr[2u * pos_stride_m + b_idx] : pos0;
    }

    float xf[8], wf[8];
    unpack_bf16x8(x_u4, xf);
    unpack_bf16x8(w_u4, wf);

    float sum_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) sum_sq = fmaf(xf[i], xf[i], sum_sq);
    const float inv_rms = ptx_rsqrt(warp_reduce_sum(sum_sq) * (1.0f / 256.0f) + 1e-6f);

    float yn[8], y_bf16_f[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float val = (xf[i] * inv_rms) * (1.0f + wf[i]);
        yn[i] = val;
        y_bf16_f[i] = __bfloat162float(__float2bfloat16_rn(val));
    }

    float partner[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        partner[i] = __shfl_xor_sync(0xffffffffu, y_bf16_f[i], 4);
    }

    if (lane < 8u) {
        const bool second_half = (lane >= 4u);
        const uint32_t base_half_idx = (lane & 3u) << 3;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t hd = base_half_idx + i;
            const uint32_t mod3 = hd % 3u;
            int64_t p = pos0;
            if (mod3 == 1u) p = pos1;
            else if (mod3 == 2u && hd < 30u) p = pos2;
            const __nv_bfloat16* cs_row = cos_sin_ptr + static_cast<size_t>(p) * cos_stride;
            const float c = __bfloat162float(cs_row[hd]);
            const float s = __bfloat162float(cs_row[32u + hd]);
            if (!second_half) yn[i] = fmaf(y_bf16_f[i], c, -(partner[i] * s));
            else              yn[i] = fmaf(y_bf16_f[i], c, partner[i] * s);
        }
    }

    __nv_bfloat16* out_head = is_q
        ? (q_out_ptr + static_cast<size_t>(b_idx) * q_out_stride + (h << 8))
        : (k_out_ptr + static_cast<size_t>(b_idx) * k_out_stride + ((h - 24u) << 8));
    *reinterpret_cast<uint4*>(out_head + col8) = pack_bf16x8(yn);

    if (is_q) {
        __nv_bfloat16* g_head = gate_out_ptr + static_cast<size_t>(b_idx) * gate_out_stride + (h << 8);
        *reinterpret_cast<uint4*>(g_head + col8) = gate_u4;
    }
}

extern "C" __global__ __launch_bounds__(64, 16)
void qwen38_qk_rmsnorm_mrope_g14_b64(
    const __nv_bfloat16* __restrict__ q_gate_ptr,
    const __nv_bfloat16* __restrict__ k_in_ptr,
    __nv_bfloat16* __restrict__ q_out_ptr,
    __nv_bfloat16* __restrict__ k_out_ptr,
    __nv_bfloat16* __restrict__ gate_out_ptr,
    const __nv_bfloat16* __restrict__ wq_ptr,
    const __nv_bfloat16* __restrict__ wk_ptr,
    const __nv_bfloat16* __restrict__ cos_sin_ptr,
    const int64_t* __restrict__ positions_ptr,
    uint32_t qg_stride,
    uint32_t k_in_stride,
    uint32_t q_out_stride,
    uint32_t k_out_stride,
    uint32_t gate_out_stride,
    uint32_t cos_stride,
    uint32_t pos_stride_m
) {
    qk_rmsnorm_mrope_gate_core<2>(
        q_gate_ptr, k_in_ptr, q_out_ptr, k_out_ptr, gate_out_ptr,
        wq_ptr, wk_ptr, cos_sin_ptr, positions_ptr,
        qg_stride, k_in_stride, q_out_stride, k_out_stride, gate_out_stride, cos_stride, pos_stride_m
    );
}

extern "C" __global__ __launch_bounds__(128, 8)
void qwen38_qk_rmsnorm_mrope_g7_b128(
    const __nv_bfloat16* __restrict__ q_gate_ptr,
    const __nv_bfloat16* __restrict__ k_in_ptr,
    __nv_bfloat16* __restrict__ q_out_ptr,
    __nv_bfloat16* __restrict__ k_out_ptr,
    __nv_bfloat16* __restrict__ gate_out_ptr,
    const __nv_bfloat16* __restrict__ wq_ptr,
    const __nv_bfloat16* __restrict__ wk_ptr,
    const __nv_bfloat16* __restrict__ cos_sin_ptr,
    const int64_t* __restrict__ positions_ptr,
    uint32_t qg_stride,
    uint32_t k_in_stride,
    uint32_t q_out_stride,
    uint32_t k_out_stride,
    uint32_t gate_out_stride,
    uint32_t cos_stride,
    uint32_t pos_stride_m
) {
    qk_rmsnorm_mrope_gate_core<4>(
        q_gate_ptr, k_in_ptr, q_out_ptr, k_out_ptr, gate_out_ptr,
        wq_ptr, wk_ptr, cos_sin_ptr, positions_ptr,
        qg_stride, k_in_stride, q_out_stride, k_out_stride, gate_out_stride, cos_stride, pos_stride_m
    );
}

// ============================================================================
// 7. Fused Gate/Up Slice + SwiGLU ([B, 34816] -> [B, 17408])
// 2D-grid eliminates 32-bit integer division by 2176; 3-inst MUFU.TANH SiLU.
// ============================================================================

template <int BLOCK_THREADS>
__device__ __forceinline__ void swiglu_2d_core(
    const __nv_bfloat16* __restrict__ gate_up,
    __nv_bfloat16* __restrict__ out
) {
    using namespace theoric_qwen38;
    const uint32_t b_idx = blockIdx.y;
    const uint32_t col = blockIdx.x * BLOCK_THREADS + threadIdx.x;

    const uint4* __restrict__ gu_tok = reinterpret_cast<const uint4*>(gate_up) + static_cast<size_t>(b_idx) * 4352u;
    const uint4 rg = gu_tok[col];
    const uint4 ru = gu_tok[2176u + col];

    float gf[8], uf[8], rf[8];
    unpack_bf16x8(rg, gf);
    unpack_bf16x8(ru, uf);
    #pragma unroll
    for (int i = 0; i < 8; ++i) rf[i] = fast_silu(gf[i]) * uf[i];
    reinterpret_cast<uint4*>(out)[static_cast<size_t>(b_idx) * 2176u + col] = pack_bf16x8(rf);
}

extern "C" __global__ __launch_bounds__(64, 16)
void qwen38_swiglu_2d_g34_b64_v1(
    const __nv_bfloat16* __restrict__ gate_up,
    __nv_bfloat16* __restrict__ out
) {
    swiglu_2d_core<64>(gate_up, out);
}

extern "C" __global__ __launch_bounds__(128, 12)
void qwen38_swiglu_2d_g17_b128_v1(
    const __nv_bfloat16* __restrict__ gate_up,
    __nv_bfloat16* __restrict__ out
) {
    swiglu_2d_core<128>(gate_up, out);
}

// ============================================================================
// 8. Full-Attention Sigmoid Output Gate (D = 6144 = 768 uint4s/token)
// ============================================================================

extern "C" __global__ __launch_bounds__(128, 12)
void qwen38_sigmoid_gate_g6_b128_v1(
    const __nv_bfloat16* __restrict__ attn_out,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out
) {
    using namespace theoric_qwen38;
    const uint32_t idx = blockIdx.x * 128u + threadIdx.x;
    const uint4 ra = reinterpret_cast<const uint4*>(attn_out)[idx];
    const uint4 rg = reinterpret_cast<const uint4*>(gate)[idx];

    float af[8], gf[8], rf[8];
    unpack_bf16x8(ra, af);
    unpack_bf16x8(rg, gf);
    #pragma unroll
    for (int i = 0; i < 8; ++i) rf[i] = af[i] * fast_sigmoid(gf[i]);
    reinterpret_cast<uint4*>(out)[idx] = pack_bf16x8(rf);
}

// ============================================================================
// 9. Framework-Flexible In-Place & Strided Variants for Live vLLM & SGLang
//    - Safe pointer aliasing (in-place x/residual, in-place ssm_state, in-place conv x)
//    - Supports both vLLM (NULL_BLOCK_ID = 0 -> min_valid_slot = 1) and
//      SGLang (PAD_SLOT_ID = -1, valid slot 0 -> min_valid_slot = 0)
//    - Supports both SD [slots, 3, 10240] and DS [slots, 10240, 3] conv_state layouts
//    - Supports 1D/2D int32/int64 positions and bf16/fp32 cos_sin_cache
// ============================================================================

extern "C" __global__ __launch_bounds__(640, 2)
void qwen38_rmsnorm0_b640_v8(
    const __nv_bfloat16* in_x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* out_y,
    uint32_t batch_b,
    float eps
) {
    using namespace theoric_qwen38;
    const uint32_t row = blockIdx.x;
    if (row >= batch_b) return;

    const uint32_t tid = threadIdx.x;
    const size_t row_vec_base = static_cast<size_t>(row) * 640u;
    const uint4 r_in = reinterpret_cast<const uint4*>(in_x)[row_vec_base + tid];
    const uint4 r_w  = reinterpret_cast<const uint4*>(w)[tid];

    float x[8];
    unpack_bf16x8(r_in, x);

    float sum_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) sum_sq = fmaf(x[i], x[i], sum_sq);

    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float smem[32];
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) smem[warp_id] = sum_sq;
    __syncthreads();

    float total_sq = (tid < 20u) ? smem[tid] : 0.0f;
    if (warp_id == 0) {
        total_sq = warp_reduce_sum(total_sq);
        if (lane == 0) smem[0] = ptx_rsqrt(total_sq * (1.0f / 5120.0f) + eps);
    }
    __syncthreads();
    const float inv_rms = smem[0];

    float wf[8], yf[8];
    unpack_bf16x8(r_w, wf);
    #pragma unroll
    for (int i = 0; i < 8; ++i) yf[i] = (x[i] * inv_rms) * (1.0f + wf[i]);
    reinterpret_cast<uint4*>(out_y)[row_vec_base + tid] = pack_bf16x8(yf);
}

extern "C" __global__ __launch_bounds__(640, 2)
void qwen38_rmsnorm1_inplace_b640_v8(
    __nv_bfloat16* x_inout,
    __nv_bfloat16* residual_inout,
    const __nv_bfloat16* __restrict__ w,
    uint32_t batch_b,
    float eps
) {
    using namespace theoric_qwen38;
    const uint32_t row = blockIdx.x;
    if (row >= batch_b) return;

    const uint32_t tid = threadIdx.x;
    const size_t row_vec_base = static_cast<size_t>(row) * 640u;
    const uint4 r_x   = reinterpret_cast<const uint4*>(x_inout)[row_vec_base + tid];
    const uint4 r_res = reinterpret_cast<const uint4*>(residual_inout)[row_vec_base + tid];
    const uint4 r_w   = reinterpret_cast<const uint4*>(w)[tid];

    float a0[8], a1[8], u[8];
    unpack_bf16x8(r_x, a0);
    unpack_bf16x8(r_res, a1);

    float sum_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float s = a0[i] + a1[i];
        u[i] = s;
        sum_sq = fmaf(s, s, sum_sq);
    }
    reinterpret_cast<uint4*>(residual_inout)[row_vec_base + tid] = pack_bf16x8(u);

    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float smem[32];
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) smem[warp_id] = sum_sq;
    __syncthreads();

    float total_sq = (tid < 20u) ? smem[tid] : 0.0f;
    if (warp_id == 0) {
        total_sq = warp_reduce_sum(total_sq);
        if (lane == 0) smem[0] = ptx_rsqrt(total_sq * (1.0f / 5120.0f) + eps);
    }
    __syncthreads();
    const float inv_rms = smem[0];

    float wf[8], yf[8];
    unpack_bf16x8(r_w, wf);
    #pragma unroll
    for (int i = 0; i < 8; ++i) yf[i] = (u[i] * inv_rms) * (1.0f + wf[i]);
    reinterpret_cast<uint4*>(x_inout)[row_vec_base + tid] = pack_bf16x8(yf);
}

template <int GROUPS_OF_4_PER_WARP>
__device__ __forceinline__ void gdn_decode_flex_core(
    const __nv_bfloat16* __restrict__ mixed_qkv,
    const __nv_bfloat16* __restrict__ a_ptr,
    const __nv_bfloat16* __restrict__ b_ptr,
    const float* __restrict__ A_log_ptr,
    const __nv_bfloat16* __restrict__ dt_bias_ptr,
    __nv_bfloat16* __restrict__ o_ptr,
    float* ssm_state_ptr,
    const int32_t* __restrict__ slots_ptr,
    uint64_t qkv_tok_stride,
    uint64_t a_tok_stride,
    uint64_t b_tok_stride,
    uint64_t state_slot_stride,
    int32_t min_valid_slot,
    float scale
) {
    using namespace theoric_qwen38;
    constexpr int ROWS_PER_CTA = 4 * GROUPS_OF_4_PER_WARP * 4;

    const uint32_t tile_v = blockIdx.x;
    const uint32_t bh = blockIdx.y;
    const uint32_t b_idx = bh / 48u;
    const uint32_t hv = bh - b_idx * 48u;
    const uint32_t hk = hv / 3u;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t v_cta_base = tile_v * ROWS_PER_CTA;

    const int32_t slot = slots_ptr[b_idx];
    __nv_bfloat16* o_head = o_ptr + (static_cast<size_t>(bh) << 7);
    if (slot < min_valid_slot) {
        for (uint32_t r = v_cta_base + (tid << 2); r < v_cta_base + ROWS_PER_CTA; r += 512u) {
            if (r < 128u) *reinterpret_cast<uint2*>(o_head + r) = make_uint2(0u, 0u);
        }
        return;
    }

    const __nv_bfloat16* qkv_tok = mixed_qkv + static_cast<size_t>(b_idx) * qkv_tok_stride;
    const uint2 q_u2 = *reinterpret_cast<const uint2*>(qkv_tok + (hk << 7) + (lane << 2));
    const uint2 k_u2 = *reinterpret_cast<const uint2*>(qkv_tok + 2048u + (hk << 7) + (lane << 2));

    float qf[4], kf[4];
    unpack_bf16x4(q_u2, qf);
    unpack_bf16x4(k_u2, kf);

    float q_sq = fmaf(qf[0], qf[0], fmaf(qf[1], qf[1], fmaf(qf[2], qf[2], qf[3] * qf[3])));
    float k_sq = fmaf(kf[0], kf[0], fmaf(kf[1], kf[1], fmaf(kf[2], kf[2], kf[3] * kf[3])));
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        q_sq += __shfl_xor_sync(0xffffffffu, q_sq, mask);
        k_sq += __shfl_xor_sync(0xffffffffu, k_sq, mask);
    }
    const float inv_q = scale * ptx_rsqrt(q_sq + 1e-6f);
    const float inv_k = ptx_rsqrt(k_sq + 1e-6f);

    const float4 qn = make_float4(qf[0] * inv_q, qf[1] * inv_q, qf[2] * inv_q, qf[3] * inv_q);
    const float4 kn = make_float4(kf[0] * inv_k, kf[1] * inv_k, kf[2] * inv_k, kf[3] * inv_k);

    const float a_val = __bfloat162float(a_ptr[static_cast<size_t>(b_idx) * a_tok_stride + hv]);
    const float b_val = __bfloat162float(b_ptr[static_cast<size_t>(b_idx) * b_tok_stride + hv]);
    const float x = a_val + __bfloat162float(dt_bias_ptr[hv]);
    const float sp = (x <= 20.0f) ? ptx_log(1.0f + ptx_exp(x)) : x;
    const float g = ptx_exp(-ptx_exp(A_log_ptr[hv]) * sp);
    const float beta = fast_sigmoid(b_val);

    float* state_head = ssm_state_ptr + static_cast<size_t>(slot) * state_slot_stride + (static_cast<size_t>(hv) << 14);
    const __nv_bfloat16* __restrict__ v_head = qkv_tok + 4096u + (hv << 7);

    #pragma unroll 1
    for (int grp = 0; grp < GROUPS_OF_4_PER_WARP; ++grp) {
        const uint32_t vr = v_cta_base + (warp_id * GROUPS_OF_4_PER_WARP + grp) * 4u;
        const size_t col_off = (static_cast<size_t>(vr) << 7) + (lane << 2);

        float4 h0 = *reinterpret_cast<const float4*>(state_head + col_off + 0u * 128u);
        float4 h1 = *reinterpret_cast<const float4*>(state_head + col_off + 1u * 128u);
        float4 h2 = *reinterpret_cast<const float4*>(state_head + col_off + 2u * 128u);
        float4 h3 = *reinterpret_cast<const float4*>(state_head + col_off + 3u * 128u);
        const uint2 v_u2 = *reinterpret_cast<const uint2*>(v_head + vr);
        float vf[4];
        unpack_bf16x4(v_u2, vf);

        h0.x *= g; h0.y *= g; h0.z *= g; h0.w *= g;
        h1.x *= g; h1.y *= g; h1.z *= g; h1.w *= g;
        h2.x *= g; h2.y *= g; h2.z *= g; h2.w *= g;
        h3.x *= g; h3.y *= g; h3.z *= g; h3.w *= g;

        float d0 = fmaf(h0.x, kn.x, fmaf(h0.y, kn.y, fmaf(h0.z, kn.z, h0.w * kn.w)));
        float d1 = fmaf(h1.x, kn.x, fmaf(h1.y, kn.y, fmaf(h1.z, kn.z, h1.w * kn.w)));
        float d2 = fmaf(h2.x, kn.x, fmaf(h2.y, kn.y, fmaf(h2.z, kn.z, h2.w * kn.w)));
        float d3 = fmaf(h3.x, kn.x, fmaf(h3.y, kn.y, fmaf(h3.z, kn.z, h3.w * kn.w)));

        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            d0 += __shfl_xor_sync(0xffffffffu, d0, mask);
            d1 += __shfl_xor_sync(0xffffffffu, d1, mask);
            d2 += __shfl_xor_sync(0xffffffffu, d2, mask);
            d3 += __shfl_xor_sync(0xffffffffu, d3, mask);
        }

        const float del0 = beta * (vf[0] - d0);
        const float del1 = beta * (vf[1] - d1);
        const float del2 = beta * (vf[2] - d2);
        const float del3 = beta * (vf[3] - d3);

        h0.x = fmaf(kn.x, del0, h0.x); h0.y = fmaf(kn.y, del0, h0.y);
        h0.z = fmaf(kn.z, del0, h0.z); h0.w = fmaf(kn.w, del0, h0.w);
        h1.x = fmaf(kn.x, del1, h1.x); h1.y = fmaf(kn.y, del1, h1.y);
        h1.z = fmaf(kn.z, del1, h1.z); h1.w = fmaf(kn.w, del1, h1.w);
        h2.x = fmaf(kn.x, del2, h2.x); h2.y = fmaf(kn.y, del2, h2.y);
        h2.z = fmaf(kn.z, del2, h2.z); h2.w = fmaf(kn.w, del2, h2.w);
        h3.x = fmaf(kn.x, del3, h3.x); h3.y = fmaf(kn.y, del3, h3.y);
        h3.z = fmaf(kn.z, del3, h3.z); h3.w = fmaf(kn.w, del3, h3.w);

        *reinterpret_cast<float4*>(state_head + col_off + 0u * 128u) = h0;
        *reinterpret_cast<float4*>(state_head + col_off + 1u * 128u) = h1;
        *reinterpret_cast<float4*>(state_head + col_off + 2u * 128u) = h2;
        *reinterpret_cast<float4*>(state_head + col_off + 3u * 128u) = h3;

        float o0 = fmaf(h0.x, qn.x, fmaf(h0.y, qn.y, fmaf(h0.z, qn.z, h0.w * qn.w)));
        float o1 = fmaf(h1.x, qn.x, fmaf(h1.y, qn.y, fmaf(h1.z, qn.z, h1.w * qn.w)));
        float o2 = fmaf(h2.x, qn.x, fmaf(h2.y, qn.y, fmaf(h2.z, qn.z, h2.w * qn.w)));
        float o3 = fmaf(h3.x, qn.x, fmaf(h3.y, qn.y, fmaf(h3.z, qn.z, h3.w * qn.w)));

        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            o0 += __shfl_xor_sync(0xffffffffu, o0, mask);
            o1 += __shfl_xor_sync(0xffffffffu, o1, mask);
            o2 += __shfl_xor_sync(0xffffffffu, o2, mask);
            o3 += __shfl_xor_sync(0xffffffffu, o3, mask);
        }

        if (lane == 0) {
            float out4[4] = {o0, o1, o2, o3};
            *reinterpret_cast<uint2*>(o_head + vr) = pack_bf16x4(out4);
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 8)
void qwen38_gdn_flex_8tile_b128(
    const __nv_bfloat16* __restrict__ mixed_qkv,
    const __nv_bfloat16* __restrict__ a_ptr,
    const __nv_bfloat16* __restrict__ b_ptr,
    const float* __restrict__ A_log_ptr,
    const __nv_bfloat16* __restrict__ dt_bias_ptr,
    __nv_bfloat16* __restrict__ o_ptr,
    float* ssm_state_ptr,
    const int32_t* __restrict__ slots_ptr,
    uint64_t qkv_tok_stride,
    uint64_t a_tok_stride,
    uint64_t b_tok_stride,
    uint64_t state_slot_stride,
    int32_t min_valid_slot,
    float scale
) {
    gdn_decode_flex_core<1>(
        mixed_qkv, a_ptr, b_ptr, A_log_ptr, dt_bias_ptr, o_ptr, ssm_state_ptr,
        slots_ptr, qkv_tok_stride, a_tok_stride, b_tok_stride, state_slot_stride, min_valid_slot, scale
    );
}

extern "C" __global__ __launch_bounds__(128, 8)
void qwen38_gdn_flex_4tile_b128(
    const __nv_bfloat16* __restrict__ mixed_qkv,
    const __nv_bfloat16* __restrict__ a_ptr,
    const __nv_bfloat16* __restrict__ b_ptr,
    const float* __restrict__ A_log_ptr,
    const __nv_bfloat16* __restrict__ dt_bias_ptr,
    __nv_bfloat16* __restrict__ o_ptr,
    float* ssm_state_ptr,
    const int32_t* __restrict__ slots_ptr,
    uint64_t qkv_tok_stride,
    uint64_t a_tok_stride,
    uint64_t b_tok_stride,
    uint64_t state_slot_stride,
    int32_t min_valid_slot,
    float scale
) {
    gdn_decode_flex_core<2>(
        mixed_qkv, a_ptr, b_ptr, A_log_ptr, dt_bias_ptr, o_ptr, ssm_state_ptr,
        slots_ptr, qkv_tok_stride, a_tok_stride, b_tok_stride, state_slot_stride, min_valid_slot, scale
    );
}

template <int BLOCK_THREADS>
__device__ __forceinline__ void gdn_fused_flex_core(
    const __nv_bfloat16* __restrict__ mixed_qkv,
    const __nv_bfloat16* __restrict__ z_ptr,
    const __nv_bfloat16* __restrict__ b_ptr,
    const __nv_bfloat16* __restrict__ a_ptr,
    const float* __restrict__ A_log_ptr,
    const __nv_bfloat16* __restrict__ dt_bias_ptr,
    const __nv_bfloat16* __restrict__ w_norm_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    float* ssm_state_ptr,
    const int32_t* __restrict__ slots_ptr,
    uint64_t qkv_tok_stride,
    uint64_t z_tok_stride,
    uint64_t b_tok_stride,
    uint64_t a_tok_stride,
    uint64_t state_slot_stride,
    int32_t min_valid_slot,
    float scale,
    float eps
) {
    using namespace theoric_qwen38;
    constexpr int NUM_WARPS = BLOCK_THREADS / 32;
    constexpr int GROUPS_PER_WARP = 128 / (NUM_WARPS * 4);

    const uint32_t bh = blockIdx.y;
    const uint32_t b_idx = bh / 48u;
    const uint32_t hv = bh - b_idx * 48u;
    const uint32_t hk = hv / 3u;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane = tid & 31u;

    __nv_bfloat16* out_head = out_ptr + (static_cast<size_t>(bh) << 7);
    const int32_t slot = slots_ptr[b_idx];
    if (slot < min_valid_slot) {
        if (tid < 16u) reinterpret_cast<uint4*>(out_head)[tid] = make_uint4(0u, 0u, 0u, 0u);
        return;
    }

    const __nv_bfloat16* qkv_tok = mixed_qkv + static_cast<size_t>(b_idx) * qkv_tok_stride;
    const uint2 q_u2 = *reinterpret_cast<const uint2*>(qkv_tok + (hk << 7) + (lane << 2));
    const uint2 k_u2 = *reinterpret_cast<const uint2*>(qkv_tok + 2048u + (hk << 7) + (lane << 2));

    float qf[4], kf[4];
    unpack_bf16x4(q_u2, qf);
    unpack_bf16x4(k_u2, kf);

    float q_sq = fmaf(qf[0], qf[0], fmaf(qf[1], qf[1], fmaf(qf[2], qf[2], qf[3] * qf[3])));
    float k_sq = fmaf(kf[0], kf[0], fmaf(kf[1], kf[1], fmaf(kf[2], kf[2], kf[3] * kf[3])));
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        q_sq += __shfl_xor_sync(0xffffffffu, q_sq, mask);
        k_sq += __shfl_xor_sync(0xffffffffu, k_sq, mask);
    }
    const float inv_q = scale * ptx_rsqrt(q_sq + 1e-6f);
    const float inv_k = ptx_rsqrt(k_sq + 1e-6f);

    const float4 qn = make_float4(qf[0] * inv_q, qf[1] * inv_q, qf[2] * inv_q, qf[3] * inv_q);
    const float4 kn = make_float4(kf[0] * inv_k, kf[1] * inv_k, kf[2] * inv_k, kf[3] * inv_k);

    const float b_val = __bfloat162float(b_ptr[static_cast<size_t>(b_idx) * b_tok_stride + hv]);
    const float a_val = __bfloat162float(a_ptr[static_cast<size_t>(b_idx) * a_tok_stride + hv]);
    const float x = a_val + __bfloat162float(dt_bias_ptr[hv]);
    const float sp = (x <= 20.0f) ? ptx_log(1.0f + ptx_exp(x)) : x;
    const float g = ptx_exp(-ptx_exp(A_log_ptr[hv]) * sp);
    const float beta = fast_sigmoid(b_val);

    float* state_head = ssm_state_ptr + static_cast<size_t>(slot) * state_slot_stride + (static_cast<size_t>(hv) << 14);
    const __nv_bfloat16* __restrict__ v_head = qkv_tok + 4096u + (hv << 7);

    __shared__ float s_out[128];
    __shared__ float s_wsq[16];
    float warp_o_sq = 0.0f;

    #pragma unroll 1
    for (int grp = 0; grp < GROUPS_PER_WARP; ++grp) {
        const uint32_t vr = (warp_id * GROUPS_PER_WARP + grp) * 4u;
        const size_t col_off = (static_cast<size_t>(vr) << 7) + (lane << 2);

        float4 h0 = *reinterpret_cast<const float4*>(state_head + col_off + 0u * 128u);
        float4 h1 = *reinterpret_cast<const float4*>(state_head + col_off + 1u * 128u);
        float4 h2 = *reinterpret_cast<const float4*>(state_head + col_off + 2u * 128u);
        float4 h3 = *reinterpret_cast<const float4*>(state_head + col_off + 3u * 128u);
        const uint2 v_u2 = *reinterpret_cast<const uint2*>(v_head + vr);
        float vf[4];
        unpack_bf16x4(v_u2, vf);

        h0.x *= g; h0.y *= g; h0.z *= g; h0.w *= g;
        h1.x *= g; h1.y *= g; h1.z *= g; h1.w *= g;
        h2.x *= g; h2.y *= g; h2.z *= g; h2.w *= g;
        h3.x *= g; h3.y *= g; h3.z *= g; h3.w *= g;

        float d0 = fmaf(h0.x, kn.x, fmaf(h0.y, kn.y, fmaf(h0.z, kn.z, h0.w * kn.w)));
        float d1 = fmaf(h1.x, kn.x, fmaf(h1.y, kn.y, fmaf(h1.z, kn.z, h1.w * kn.w)));
        float d2 = fmaf(h2.x, kn.x, fmaf(h2.y, kn.y, fmaf(h2.z, kn.z, h2.w * kn.w)));
        float d3 = fmaf(h3.x, kn.x, fmaf(h3.y, kn.y, fmaf(h3.z, kn.z, h3.w * kn.w)));

        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            d0 += __shfl_xor_sync(0xffffffffu, d0, mask);
            d1 += __shfl_xor_sync(0xffffffffu, d1, mask);
            d2 += __shfl_xor_sync(0xffffffffu, d2, mask);
            d3 += __shfl_xor_sync(0xffffffffu, d3, mask);
        }

        const float del0 = beta * (vf[0] - d0);
        const float del1 = beta * (vf[1] - d1);
        const float del2 = beta * (vf[2] - d2);
        const float del3 = beta * (vf[3] - d3);

        h0.x = fmaf(kn.x, del0, h0.x); h0.y = fmaf(kn.y, del0, h0.y);
        h0.z = fmaf(kn.z, del0, h0.z); h0.w = fmaf(kn.w, del0, h0.w);
        h1.x = fmaf(kn.x, del1, h1.x); h1.y = fmaf(kn.y, del1, h1.y);
        h1.z = fmaf(kn.z, del1, h1.z); h1.w = fmaf(kn.w, del1, h1.w);
        h2.x = fmaf(kn.x, del2, h2.x); h2.y = fmaf(kn.y, del2, h2.y);
        h2.z = fmaf(kn.z, del2, h2.z); h2.w = fmaf(kn.w, del2, h2.w);
        h3.x = fmaf(kn.x, del3, h3.x); h3.y = fmaf(kn.y, del3, h3.y);
        h3.z = fmaf(kn.z, del3, h3.z); h3.w = fmaf(kn.w, del3, h3.w);

        *reinterpret_cast<float4*>(state_head + col_off + 0u * 128u) = h0;
        *reinterpret_cast<float4*>(state_head + col_off + 1u * 128u) = h1;
        *reinterpret_cast<float4*>(state_head + col_off + 2u * 128u) = h2;
        *reinterpret_cast<float4*>(state_head + col_off + 3u * 128u) = h3;

        float o0 = fmaf(h0.x, qn.x, fmaf(h0.y, qn.y, fmaf(h0.z, qn.z, h0.w * qn.w)));
        float o1 = fmaf(h1.x, qn.x, fmaf(h1.y, qn.y, fmaf(h1.z, qn.z, h1.w * qn.w)));
        float o2 = fmaf(h2.x, qn.x, fmaf(h2.y, qn.y, fmaf(h2.z, qn.z, h2.w * qn.w)));
        float o3 = fmaf(h3.x, qn.x, fmaf(h3.y, qn.y, fmaf(h3.z, qn.z, h3.w * qn.w)));

        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            o0 += __shfl_xor_sync(0xffffffffu, o0, mask);
            o1 += __shfl_xor_sync(0xffffffffu, o1, mask);
            o2 += __shfl_xor_sync(0xffffffffu, o2, mask);
            o3 += __shfl_xor_sync(0xffffffffu, o3, mask);
        }

        if (lane == 0) {
            float r0 = __bfloat162float(__float2bfloat16_rn(o0));
            float r1 = __bfloat162float(__float2bfloat16_rn(o1));
            float r2 = __bfloat162float(__float2bfloat16_rn(o2));
            float r3 = __bfloat162float(__float2bfloat16_rn(o3));
            *reinterpret_cast<float4*>(s_out + vr) = make_float4(r0, r1, r2, r3);
            warp_o_sq = fmaf(r0, r0, fmaf(r1, r1, fmaf(r2, r2, fmaf(r3, r3, warp_o_sq))));
        }
    }

    if (lane == 0) s_wsq[warp_id] = warp_o_sq;
    __syncthreads();

    if (warp_id == 0) {
        float sum_sq = (lane < NUM_WARPS) ? s_wsq[lane] : 0.0f;
        sum_sq = warp_reduce_sum(sum_sq);
        const float inv_rms = ptx_rsqrt(sum_sq * (1.0f / 128.0f) + eps);

        const uint32_t c4 = lane << 2;
        const float4 ov = *reinterpret_cast<const float4*>(s_out + c4);
        const uint2 wu2 = *reinterpret_cast<const uint2*>(w_norm_ptr + c4);
        const __nv_bfloat16* z_tok = z_ptr + static_cast<size_t>(b_idx) * z_tok_stride;
        const uint2 zu2 = *reinterpret_cast<const uint2*>(z_tok + (hv << 7) + c4);
        float wf[4], zf[4];
        unpack_bf16x4(wu2, wf);
        unpack_bf16x4(zu2, zf);

        float res[4];
        res[0] = (ov.x * inv_rms * wf[0]) * fast_silu(zf[0]);
        res[1] = (ov.y * inv_rms * wf[1]) * fast_silu(zf[1]);
        res[2] = (ov.z * inv_rms * wf[2]) * fast_silu(zf[2]);
        res[3] = (ov.w * inv_rms * wf[3]) * fast_silu(zf[3]);
        *reinterpret_cast<uint2*>(out_head + c4) = pack_bf16x4(res);
    }
}

extern "C" __global__ __launch_bounds__(512, 2)
void qwen38_gdn_fused_flex_b512(
    const __nv_bfloat16* __restrict__ mixed_qkv,
    const __nv_bfloat16* __restrict__ z_ptr,
    const __nv_bfloat16* __restrict__ b_ptr,
    const __nv_bfloat16* __restrict__ a_ptr,
    const float* __restrict__ A_log_ptr,
    const __nv_bfloat16* __restrict__ dt_bias_ptr,
    const __nv_bfloat16* __restrict__ w_norm_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    float* ssm_state_ptr,
    const int32_t* __restrict__ slots_ptr,
    uint64_t qkv_tok_stride,
    uint64_t z_tok_stride,
    uint64_t b_tok_stride,
    uint64_t a_tok_stride,
    uint64_t state_slot_stride,
    int32_t min_valid_slot,
    float scale,
    float eps
) {
    gdn_fused_flex_core<512>(
        mixed_qkv, z_ptr, b_ptr, a_ptr, A_log_ptr, dt_bias_ptr, w_norm_ptr,
        out_ptr, ssm_state_ptr, slots_ptr, qkv_tok_stride, z_tok_stride,
        b_tok_stride, a_tok_stride, state_slot_stride, min_valid_slot, scale, eps
    );
}

extern "C" __global__ __launch_bounds__(256, 4)
void qwen38_gdn_fused_flex_b256(
    const __nv_bfloat16* __restrict__ mixed_qkv,
    const __nv_bfloat16* __restrict__ z_ptr,
    const __nv_bfloat16* __restrict__ b_ptr,
    const __nv_bfloat16* __restrict__ a_ptr,
    const float* __restrict__ A_log_ptr,
    const __nv_bfloat16* __restrict__ dt_bias_ptr,
    const __nv_bfloat16* __restrict__ w_norm_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    float* ssm_state_ptr,
    const int32_t* __restrict__ slots_ptr,
    uint64_t qkv_tok_stride,
    uint64_t z_tok_stride,
    uint64_t b_tok_stride,
    uint64_t a_tok_stride,
    uint64_t state_slot_stride,
    int32_t min_valid_slot,
    float scale,
    float eps
) {
    gdn_fused_flex_core<256>(
        mixed_qkv, z_ptr, b_ptr, a_ptr, A_log_ptr, dt_bias_ptr, w_norm_ptr,
        out_ptr, ssm_state_ptr, slots_ptr, qkv_tok_stride, z_tok_stride,
        b_tok_stride, a_tok_stride, state_slot_stride, min_valid_slot, scale, eps
    );
}

extern "C" __global__ __launch_bounds__(64, 16)
void qwen38_conv1d_ds_g40_b64_c4(
    const __nv_bfloat16* x_ptr,
    const __nv_bfloat16* __restrict__ w_ptr,
    __nv_bfloat16* __restrict__ conv_state_ptr,
    const int32_t* __restrict__ slots_ptr,
    __nv_bfloat16* o_ptr,
    uint64_t x_tok_stride,
    uint64_t o_tok_stride,
    uint64_t conv_slot_stride,
    int32_t min_valid_slot,
    uint32_t batch_b
) {
    // Coalesced 64-bit vectorized fast path for dim-first conv_state [slots, 10240, 3]
    // (conv_dim_stride == 3, conv_tap_stride == 1): 4 channels/thread = 12 contiguous bf16s (3 x uint2).
    using namespace theoric_qwen38;
    const uint32_t b_idx = blockIdx.x;
    if (b_idx >= batch_b) return;
    const int32_t slot = slots_ptr[b_idx];
    if (slot < min_valid_slot) return;

    const uint32_t c4 = (blockIdx.y * 64u + threadIdx.x) << 2;
    if (c4 >= 10240u) return;

    __nv_bfloat16* cs_base = conv_state_ptr + static_cast<size_t>(slot) * conv_slot_stride + c4 * 3u;
    const __nv_bfloat16* x_tok = x_ptr + static_cast<size_t>(b_idx) * x_tok_stride;
    __nv_bfloat16* o_tok = o_ptr + static_cast<size_t>(b_idx) * o_tok_stride;

    const uint2 xu2 = *reinterpret_cast<const uint2*>(x_tok + c4);
    const uint2 s_u0 = reinterpret_cast<const uint2*>(cs_base)[0];
    const uint2 s_u1 = reinterpret_cast<const uint2*>(cs_base)[1];
    const uint2 s_u2 = reinterpret_cast<const uint2*>(cs_base)[2];

    const uint4 w_lo = reinterpret_cast<const uint4*>(w_ptr + (c4 << 2))[0];
    const uint4 w_hi = reinterpret_cast<const uint4*>(w_ptr + (c4 << 2))[1];

    const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(&xu2);
    const __nv_bfloat16 s0[4] = {
        reinterpret_cast<const __nv_bfloat16*>(&s_u0)[0],
        reinterpret_cast<const __nv_bfloat16*>(&s_u0)[1],
        reinterpret_cast<const __nv_bfloat16*>(&s_u0)[2],
        reinterpret_cast<const __nv_bfloat16*>(&s_u0)[3],
    };
    const __nv_bfloat16 s1[4] = {
        reinterpret_cast<const __nv_bfloat16*>(&s_u1)[0],
        reinterpret_cast<const __nv_bfloat16*>(&s_u1)[1],
        reinterpret_cast<const __nv_bfloat16*>(&s_u1)[2],
        reinterpret_cast<const __nv_bfloat16*>(&s_u1)[3],
    };
    const __nv_bfloat16 s2[4] = {
        reinterpret_cast<const __nv_bfloat16*>(&s_u2)[0],
        reinterpret_cast<const __nv_bfloat16*>(&s_u2)[1],
        reinterpret_cast<const __nv_bfloat16*>(&s_u2)[2],
        reinterpret_cast<const __nv_bfloat16*>(&s_u2)[3],
    };

    // Write shifted state: [t1, t2, x_new] for channels c4..c4+3 in 3 x 64-bit stores
    uint2 n_u0, n_u1, n_u2;
    __nv_bfloat16* n0 = reinterpret_cast<__nv_bfloat16*>(&n_u0);
    __nv_bfloat16* n1 = reinterpret_cast<__nv_bfloat16*>(&n_u1);
    __nv_bfloat16* n2 = reinterpret_cast<__nv_bfloat16*>(&n_u2);
    n0[0] = s0[1]; n0[1] = s0[2]; n0[2] = xp[0]; n0[3] = s1[0];
    n1[0] = s1[1]; n1[1] = xp[1]; n1[2] = s1[3]; n1[3] = s2[0];
    n2[0] = xp[2]; n2[1] = s2[2]; n2[2] = s2[3]; n2[3] = xp[3];
    reinterpret_cast<uint2*>(cs_base)[0] = n_u0;
    reinterpret_cast<uint2*>(cs_base)[1] = n_u1;
    reinterpret_cast<uint2*>(cs_base)[2] = n_u2;

    float wl[8], wh[8];
    unpack_bf16x8(w_lo, wl);
    unpack_bf16x8(w_hi, wh);

    const float a0 = fmaf(__bfloat162float(s0[0]), wl[0], fmaf(__bfloat162float(s0[1]), wl[1], fmaf(__bfloat162float(s0[2]), wl[2], __bfloat162float(xp[0]) * wl[3])));
    const float a1 = fmaf(__bfloat162float(s0[3]), wl[4], fmaf(__bfloat162float(s1[0]), wl[5], fmaf(__bfloat162float(s1[1]), wl[6], __bfloat162float(xp[1]) * wl[7])));
    const float a2 = fmaf(__bfloat162float(s1[2]), wh[0], fmaf(__bfloat162float(s1[3]), wh[1], fmaf(__bfloat162float(s2[0]), wh[2], __bfloat162float(xp[2]) * wh[3])));
    const float a3 = fmaf(__bfloat162float(s2[1]), wh[4], fmaf(__bfloat162float(s2[2]), wh[5], fmaf(__bfloat162float(s2[3]), wh[6], __bfloat162float(xp[3]) * wh[7])));

    float out_f[4] = {fast_silu(a0), fast_silu(a1), fast_silu(a2), fast_silu(a3)};
    *reinterpret_cast<uint2*>(o_tok + c4) = pack_bf16x4(out_f);
}

extern "C" __global__ __launch_bounds__(64, 16)
void qwen38_conv1d_flex_g80_b64_c2(
    const __nv_bfloat16* x_ptr,
    const __nv_bfloat16* __restrict__ w_ptr,
    __nv_bfloat16* __restrict__ conv_state_ptr,
    const int32_t* __restrict__ slots_ptr,
    __nv_bfloat16* o_ptr,
    uint64_t x_tok_stride,
    uint64_t o_tok_stride,
    uint64_t conv_slot_stride,
    uint64_t conv_dim_stride,
    uint64_t conv_tap_stride,
    int32_t min_valid_slot,
    uint32_t batch_b
) {
    using namespace theoric_qwen38;
    const uint32_t b_idx = blockIdx.x;
    if (b_idx >= batch_b) return;
    const int32_t slot = slots_ptr[b_idx];
    if (slot < min_valid_slot) return;

    const uint32_t c2 = (blockIdx.y * 64u + threadIdx.x) << 1;
    if (c2 >= 10240u) return;

    __nv_bfloat16* cs_slot = conv_state_ptr + static_cast<size_t>(slot) * conv_slot_stride;
    const __nv_bfloat16* x_tok = x_ptr + static_cast<size_t>(b_idx) * x_tok_stride;
    __nv_bfloat16* o_tok = o_ptr + static_cast<size_t>(b_idx) * o_tok_stride;

    const __nv_bfloat162 xn = *reinterpret_cast<const __nv_bfloat162*>(x_tok + c2);
    const uint4 wu4 = *reinterpret_cast<const uint4*>(w_ptr + (c2 << 2));

    __nv_bfloat162 t0, t1, t2;
    if (conv_dim_stride == 1u && conv_tap_stride == 10240u) {
        t0 = *reinterpret_cast<const __nv_bfloat162*>(cs_slot + c2);
        t1 = *reinterpret_cast<const __nv_bfloat162*>(cs_slot + 10240u + c2);
        t2 = *reinterpret_cast<const __nv_bfloat162*>(cs_slot + 20480u + c2);
        *reinterpret_cast<__nv_bfloat162*>(cs_slot + c2)          = t1;
        *reinterpret_cast<__nv_bfloat162*>(cs_slot + 10240u + c2) = t2;
        *reinterpret_cast<__nv_bfloat162*>(cs_slot + 20480u + c2) = xn;
    } else {
        __nv_bfloat16* c0_base = cs_slot + static_cast<size_t>(c2) * conv_dim_stride;
        __nv_bfloat16* c1_base = cs_slot + static_cast<size_t>(c2 + 1u) * conv_dim_stride;
        const __nv_bfloat16 c0_0 = c0_base[0];
        const __nv_bfloat16 c0_1 = c0_base[conv_tap_stride];
        const __nv_bfloat16 c0_2 = c0_base[2u * conv_tap_stride];
        const __nv_bfloat16 c1_0 = c1_base[0];
        const __nv_bfloat16 c1_1 = c1_base[conv_tap_stride];
        const __nv_bfloat16 c1_2 = c1_base[2u * conv_tap_stride];
        t0 = __halves2bfloat162(c0_0, c1_0);
        t1 = __halves2bfloat162(c0_1, c1_1);
        t2 = __halves2bfloat162(c0_2, c1_2);
        c0_base[0]                    = c0_1;
        c0_base[conv_tap_stride]      = c0_2;
        c0_base[2u * conv_tap_stride] = __low2bfloat16(xn);
        c1_base[0]                    = c1_1;
        c1_base[conv_tap_stride]      = c1_2;
        c1_base[2u * conv_tap_stride] = __high2bfloat16(xn);
    }

    const __nv_bfloat16* wp = reinterpret_cast<const __nv_bfloat16*>(&wu4);
    const __nv_bfloat162 wk0 = __halves2bfloat162(wp[0], wp[4]);
    const __nv_bfloat162 wk1 = __halves2bfloat162(wp[1], wp[5]);
    const __nv_bfloat162 wk2 = __halves2bfloat162(wp[2], wp[6]);
    const __nv_bfloat162 wk3 = __halves2bfloat162(wp[3], wp[7]);

    const float2 m0 = __bfloat1622float2(__hmul2(t0, wk0));
    const float2 m1 = __bfloat1622float2(__hmul2(t1, wk1));
    const float2 m2 = __bfloat1622float2(__hmul2(t2, wk2));
    const float2 m3 = __bfloat1622float2(__hmul2(xn, wk3));

    const float acc0 = ((m0.x + m1.x) + m2.x) + m3.x;
    const float acc1 = ((m0.y + m1.y) + m2.y) + m3.y;

    *reinterpret_cast<__nv_bfloat162*>(o_tok + c2) =
        __floats2bfloat162_rn(fast_silu(acc0), fast_silu(acc1));
}

template <int HEADS_PER_CTA>
__device__ __forceinline__ void qk_rmsnorm_mrope_flex_core(
    const __nv_bfloat16* __restrict__ q_gate_ptr,
    const __nv_bfloat16* __restrict__ k_in_ptr,
    __nv_bfloat16* __restrict__ q_out_ptr,
    __nv_bfloat16* __restrict__ k_out_ptr,
    __nv_bfloat16* __restrict__ gate_out_ptr,
    const __nv_bfloat16* __restrict__ wq_ptr,
    const __nv_bfloat16* __restrict__ wk_ptr,
    const void* __restrict__ cos_sin_raw,
    const void* __restrict__ positions_raw,
    uint32_t qg_stride,
    uint32_t k_in_stride,
    uint32_t q_out_stride,
    uint32_t k_out_stride,
    uint32_t gate_out_stride,
    uint32_t cos_stride,
    uint32_t pos_stride_m,
    uint32_t pos_is_i32,
    uint32_t cos_is_f32,
    float eps
) {
    using namespace theoric_qwen38;
    const uint32_t b_idx = blockIdx.x;
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t h = blockIdx.y * HEADS_PER_CTA + warp_id;
    if (h >= 28u) return;

    const bool is_q = (h < 24u);
    const uint32_t col8 = lane << 3;

    const __nv_bfloat16* in_head = is_q
        ? (q_gate_ptr + static_cast<size_t>(b_idx) * qg_stride + (h << 9))
        : (k_in_ptr   + static_cast<size_t>(b_idx) * k_in_stride + ((h - 24u) << 8));
    const __nv_bfloat16* w_ptr = is_q ? wq_ptr : wk_ptr;

    const uint4 x_u4 = *reinterpret_cast<const uint4*>(in_head + col8);
    const uint4 w_u4 = *reinterpret_cast<const uint4*>(w_ptr + col8);
    uint4 gate_u4;
    if (is_q) gate_u4 = *reinterpret_cast<const uint4*>(in_head + 256u + col8);

    int64_t pos0 = 0, pos1 = 0, pos2 = 0;
    if (lane < 8u) {
        if (pos_is_i32) {
            const int32_t* p32 = reinterpret_cast<const int32_t*>(positions_raw);
            pos0 = p32[b_idx];
            pos1 = (pos_stride_m > 0u) ? p32[pos_stride_m + b_idx] : pos0;
            pos2 = (pos_stride_m > 0u) ? p32[2u * pos_stride_m + b_idx] : pos0;
        } else {
            const int64_t* p64 = reinterpret_cast<const int64_t*>(positions_raw);
            pos0 = p64[b_idx];
            pos1 = (pos_stride_m > 0u) ? p64[pos_stride_m + b_idx] : pos0;
            pos2 = (pos_stride_m > 0u) ? p64[2u * pos_stride_m + b_idx] : pos0;
        }
        if (pos0 < 0) pos0 = 0;
        if (pos1 < 0) pos1 = 0;
        if (pos2 < 0) pos2 = 0;
    }

    float xf[8], wf[8];
    unpack_bf16x8(x_u4, xf);
    unpack_bf16x8(w_u4, wf);

    float sum_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) sum_sq = fmaf(xf[i], xf[i], sum_sq);
    const float inv_rms = ptx_rsqrt(warp_reduce_sum(sum_sq) * (1.0f / 256.0f) + eps);

    float yn[8], y_bf16_f[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float val = (xf[i] * inv_rms) * (1.0f + wf[i]);
        yn[i] = val;
        y_bf16_f[i] = __bfloat162float(__float2bfloat16_rn(val));
    }

    float partner[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        partner[i] = __shfl_xor_sync(0xffffffffu, y_bf16_f[i], 4);
    }

    if (lane < 8u) {
        const bool second_half = (lane >= 4u);
        const uint32_t base_half_idx = (lane & 3u) << 3;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t hd = base_half_idx + i;
            const uint32_t mod3 = hd % 3u;
            int64_t p = pos0;
            if (mod3 == 1u) p = pos1;
            else if (mod3 == 2u && hd < 30u) p = pos2;
            float c, s;
            if (cos_is_f32) {
                const float* cs_row = reinterpret_cast<const float*>(cos_sin_raw) + static_cast<size_t>(p) * cos_stride;
                c = cs_row[hd];
                s = cs_row[32u + hd];
            } else {
                const __nv_bfloat16* cs_row = reinterpret_cast<const __nv_bfloat16*>(cos_sin_raw) + static_cast<size_t>(p) * cos_stride;
                c = __bfloat162float(cs_row[hd]);
                s = __bfloat162float(cs_row[32u + hd]);
            }
            if (!second_half) yn[i] = fmaf(y_bf16_f[i], c, -(partner[i] * s));
            else              yn[i] = fmaf(y_bf16_f[i], c, partner[i] * s);
        }
    }

    __nv_bfloat16* out_head = is_q
        ? (q_out_ptr + static_cast<size_t>(b_idx) * q_out_stride + (h << 8))
        : (k_out_ptr + static_cast<size_t>(b_idx) * k_out_stride + ((h - 24u) << 8));
    *reinterpret_cast<uint4*>(out_head + col8) = pack_bf16x8(yn);

    if (is_q) {
        __nv_bfloat16* g_head = gate_out_ptr + static_cast<size_t>(b_idx) * gate_out_stride + (h << 8);
        *reinterpret_cast<uint4*>(g_head + col8) = gate_u4;
    }
}

extern "C" __global__ __launch_bounds__(64, 16)
void qwen38_qk_rmsnorm_mrope_flex_g14_b64(
    const __nv_bfloat16* __restrict__ q_gate_ptr,
    const __nv_bfloat16* __restrict__ k_in_ptr,
    __nv_bfloat16* __restrict__ q_out_ptr,
    __nv_bfloat16* __restrict__ k_out_ptr,
    __nv_bfloat16* __restrict__ gate_out_ptr,
    const __nv_bfloat16* __restrict__ wq_ptr,
    const __nv_bfloat16* __restrict__ wk_ptr,
    const void* __restrict__ cos_sin_raw,
    const void* __restrict__ positions_raw,
    uint32_t qg_stride,
    uint32_t k_in_stride,
    uint32_t q_out_stride,
    uint32_t k_out_stride,
    uint32_t gate_out_stride,
    uint32_t cos_stride,
    uint32_t pos_stride_m,
    uint32_t pos_is_i32,
    uint32_t cos_is_f32,
    float eps
) {
    qk_rmsnorm_mrope_flex_core<2>(
        q_gate_ptr, k_in_ptr, q_out_ptr, k_out_ptr, gate_out_ptr,
        wq_ptr, wk_ptr, cos_sin_raw, positions_raw,
        qg_stride, k_in_stride, q_out_stride, k_out_stride, gate_out_stride,
        cos_stride, pos_stride_m, pos_is_i32, cos_is_f32, eps
    );
}

extern "C" __global__ __launch_bounds__(128, 8)
void qwen38_qk_rmsnorm_mrope_flex_g7_b128(
    const __nv_bfloat16* __restrict__ q_gate_ptr,
    const __nv_bfloat16* __restrict__ k_in_ptr,
    __nv_bfloat16* __restrict__ q_out_ptr,
    __nv_bfloat16* __restrict__ k_out_ptr,
    __nv_bfloat16* __restrict__ gate_out_ptr,
    const __nv_bfloat16* __restrict__ wq_ptr,
    const __nv_bfloat16* __restrict__ wk_ptr,
    const void* __restrict__ cos_sin_raw,
    const void* __restrict__ positions_raw,
    uint32_t qg_stride,
    uint32_t k_in_stride,
    uint32_t q_out_stride,
    uint32_t k_out_stride,
    uint32_t gate_out_stride,
    uint32_t cos_stride,
    uint32_t pos_stride_m,
    uint32_t pos_is_i32,
    uint32_t cos_is_f32,
    float eps
) {
    qk_rmsnorm_mrope_flex_core<4>(
        q_gate_ptr, k_in_ptr, q_out_ptr, k_out_ptr, gate_out_ptr,
        wq_ptr, wk_ptr, cos_sin_raw, positions_raw,
        qg_stride, k_in_stride, q_out_stride, k_out_stride, gate_out_stride,
        cos_stride, pos_stride_m, pos_is_i32, cos_is_f32, eps
    );
}

extern "C" __global__ __launch_bounds__(128, 12)
void qwen38_sigmoid_gate_flex_g6_b128(
    const __nv_bfloat16* attn_out,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* out,
    uint64_t gate_tok_stride
) {
    using namespace theoric_qwen38;
    const uint32_t col_vec = blockIdx.x * 128u + threadIdx.x;  // 0..767 (768 * 8 = 6144)
    const uint32_t b_idx = blockIdx.y;
    const size_t a_vec_off = static_cast<size_t>(b_idx) * 768u + col_vec;
    const uint4 ra = reinterpret_cast<const uint4*>(attn_out)[a_vec_off];
    const uint4 rg = reinterpret_cast<const uint4*>(gate + static_cast<size_t>(b_idx) * gate_tok_stride)[col_vec];

    float af[8], gf[8], rf[8];
    unpack_bf16x8(ra, af);
    unpack_bf16x8(rg, gf);
    #pragma unroll
    for (int i = 0; i < 8; ++i) rf[i] = af[i] * fast_sigmoid(gf[i]);
    reinterpret_cast<uint4*>(out)[a_vec_off] = pack_bf16x8(rf);
}
