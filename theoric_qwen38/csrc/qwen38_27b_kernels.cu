/*
 * Theoric TSim-Optimized CUDA Kernels for Qwen/Qwen3.8-27B (Qwen3_5ForConditionalGeneration)
 * Target Architectures: NVIDIA Hopper H200/H100 (sm_90a) & Blackwell B200 (sm_100a)
 *
 * Covers both DECODE and PREFILL non-cuBLAS sub-workloads across the 64-layer Qwen3.8-27B
 * hybrid architecture (48 GatedDeltaNet linear-attention layers + 16 Full-Attention GQA layers):
 *   - Decode: 8 sub-workloads + 4-into-1 Gated DeltaNet super-kernel + Split-KV 6:1 GQA
 *   - Prefill: uncapped 64-bit RMSNorm / SwiGLU / SigmoidGate / RMSNormGated, QKV MRoPE +
 *     paged KV-cache scatter + k_out, varlen race-free Causal Conv1d + state update,
 *     2-into-1 fused GDN prefill Conv1d + L2Norm + Gating (vLLM), and 48-head GDN Gating (SGLang).
 *
 * All tensor row/slot strides are parameterized at runtime so these kernels work with
 * both sliced vLLM / SGLang views (e.g., mixed_qkvz [N, 16384/16480], paged state pools)
 * and standalone contiguous PyTorch tensors.
 */

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace theoric_qwen38 {

constexpr float kLog2e = 1.4426950408889634f;

__device__ __forceinline__ float ptx_exp2(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float4 ldg_cg_f4(const float* p) {
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ float ldg_cg_f1(const float* p) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ void stg_cg_f4(float* p, float4 v) {
    asm volatile("st.global.cg.v4.f32 [%0], {%1, %2, %3, %4};"
                 :
                 : "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                 : "memory");
}

__device__ __forceinline__ void stg_cg_f1(float* p, float v) {
    asm volatile("st.global.cg.f32 [%0], %1;" : : "l"(p), "f"(v) : "memory");
}

__device__ __forceinline__ float dot8_q2_kf(const __nv_bfloat162 (&q2)[4], const float (&kf)[8]) {
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 qf = __bfloat1622float2(q2[i]);
        acc = fmaf(qf.x, kf[2 * i + 0], acc);
        acc = fmaf(qf.y, kf[2 * i + 1], acc);
    }
    return acc;
}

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

extern "C" __global__ __launch_bounds__(128, 12)
void qwen38_swiglu_2d_prefill_b128(
    const __nv_bfloat16* __restrict__ gate_up,
    __nv_bfloat16* __restrict__ out
) {
    using namespace theoric_qwen38;
    const uint32_t b_idx = blockIdx.x;
    const uint32_t col = blockIdx.y * 128u + threadIdx.x;

    const uint4* __restrict__ gu_tok =
        reinterpret_cast<const uint4*>(gate_up) + static_cast<size_t>(b_idx) * 4352u;
    const uint4 rg = gu_tok[col];
    const uint4 ru = gu_tok[2176u + col];

    float gf[8], uf[8], rf[8];
    unpack_bf16x8(rg, gf);
    unpack_bf16x8(ru, uf);
    #pragma unroll
    for (int i = 0; i < 8; ++i) rf[i] = fast_silu(gf[i]) * uf[i];
    reinterpret_cast<uint4*>(out)[static_cast<size_t>(b_idx) * 2176u + col] = pack_bf16x8(rf);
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

extern "C" __global__ __launch_bounds__(128, 12)
void qwen38_sigmoid_gate_prefill_b128(
    const __nv_bfloat16* attn_out,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* out,
    uint64_t gate_tok_stride
) {
    using namespace theoric_qwen38;
    const uint32_t b_idx = blockIdx.x;
    const uint32_t col_vec = blockIdx.y * 128u + threadIdx.x;  // 0..767 (768 * 8 = 6144)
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

// ============================================================================
// 10. Full-Attention Target 1: Fused QK (1+w) RMSNorm + Partial MRoPE [11,11,10]
//     + Gate De-Interleave + Direct Paged KV-Cache Scatter (32 warps/token,
//     0 smem, 0 barriers; eliminates all 16 reshape_and_cache_flash launches/tok).
// ============================================================================

template <int WARPS_PER_CTA>
__device__ __forceinline__ void qkv_rmsnorm_mrope_kvcache_flex_core(
    const __nv_bfloat16* __restrict__ q_gate_ptr,
    const __nv_bfloat16* __restrict__ k_in_ptr,
    const __nv_bfloat16* __restrict__ v_in_ptr,
    __nv_bfloat16* __restrict__ q_out_ptr,
    __nv_bfloat16* __restrict__ k_out_ptr,  // nullptr on decode; [N, 1024] on prefill
    __nv_bfloat16* __restrict__ gate_out_ptr,
    __nv_bfloat16* __restrict__ k_cache_ptr,
    __nv_bfloat16* __restrict__ v_cache_ptr,
    const __nv_bfloat16* __restrict__ wq_ptr,
    const __nv_bfloat16* __restrict__ wk_ptr,
    const void* __restrict__ cos_sin_raw,
    const void* __restrict__ positions_raw,
    const void* __restrict__ slot_mapping_raw,
    uint32_t qg_stride,
    uint32_t k_in_stride,
    uint32_t v_in_stride,
    uint32_t q_out_stride,
    uint32_t k_out_stride,
    uint32_t gate_out_stride,
    uint64_t kv_block_stride,
    uint64_t kv_slot_stride,
    uint64_t kv_head_stride,
    uint32_t block_size,
    uint32_t cos_stride,
    uint32_t pos_stride_m,
    uint32_t num_slots,
    uint32_t pos_is_i32,
    uint32_t cos_is_f32,
    uint32_t slot_is_i32,
    float eps
) {
    using namespace theoric_qwen38;
    const uint32_t b_idx = blockIdx.x;
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t h = blockIdx.y * WARPS_PER_CTA + warp_id;
    if (h >= 32u) return;

    const uint32_t col8 = lane << 3;

    // Warps 28..31: Direct V-head copy from qkv_proj output into paged value_cache!
    if (h >= 28u) {
        if (b_idx >= num_slots) return;
        const int64_t slot = slot_is_i32
            ? static_cast<int64_t>(reinterpret_cast<const int32_t*>(slot_mapping_raw)[b_idx])
            : reinterpret_cast<const int64_t*>(slot_mapping_raw)[b_idx];
        if (slot < 0) return;
        const uint32_t vh = h - 28u;
        const uint64_t blk_idx = static_cast<uint64_t>(slot) / block_size;
        const uint64_t blk_off = static_cast<uint64_t>(slot) - blk_idx * block_size;
        const uint4 vu = *reinterpret_cast<const uint4*>(
            v_in_ptr + static_cast<size_t>(b_idx) * v_in_stride + (vh << 8) + col8
        );
        *reinterpret_cast<uint4*>(
            v_cache_ptr + blk_idx * kv_block_stride + blk_off * kv_slot_stride
            + static_cast<uint64_t>(vh) * kv_head_stride + col8
        ) = vu;
        return;
    }

    // Warps 0..23: Q + Gate; Warps 24..27: K -> paged key_cache (+ optional k_out on prefill)
    const bool is_q = (h < 24u);
    int64_t k_slot = -1;
    if (!is_q) {
        if (b_idx < num_slots) {
            k_slot = slot_is_i32
                ? static_cast<int64_t>(reinterpret_cast<const int32_t*>(slot_mapping_raw)[b_idx])
                : reinterpret_cast<const int64_t*>(slot_mapping_raw)[b_idx];
        }
        if (k_slot < 0 && k_out_ptr == nullptr) return;
    }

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

    const uint4 packed_out = pack_bf16x8(yn);
    if (is_q) {
        __nv_bfloat16* q_dst = q_out_ptr + static_cast<size_t>(b_idx) * q_out_stride + (h << 8);
        __nv_bfloat16* g_dst = gate_out_ptr + static_cast<size_t>(b_idx) * gate_out_stride + (h << 8);
        *reinterpret_cast<uint4*>(q_dst + col8) = packed_out;
        *reinterpret_cast<uint4*>(g_dst + col8) = gate_u4;
    } else {
        const uint32_t kh = h - 24u;
        if (k_out_ptr != nullptr) {
            __nv_bfloat16* k_dst = k_out_ptr + static_cast<size_t>(b_idx) * k_out_stride + (kh << 8);
            *reinterpret_cast<uint4*>(k_dst + col8) = packed_out;
        }
        if (k_slot >= 0) {
            const uint64_t blk_idx = static_cast<uint64_t>(k_slot) / block_size;
            const uint64_t blk_off = static_cast<uint64_t>(k_slot) - blk_idx * block_size;
            *reinterpret_cast<uint4*>(
                k_cache_ptr + blk_idx * kv_block_stride + blk_off * kv_slot_stride
                + static_cast<uint64_t>(kh) * kv_head_stride + col8
            ) = packed_out;
        }
    }
}

extern "C" __global__ __launch_bounds__(64, 16)
void qwen38_qkv_mrope_kvcache_flex_g16_b64(
    const __nv_bfloat16* __restrict__ q_gate_ptr,
    const __nv_bfloat16* __restrict__ k_in_ptr,
    const __nv_bfloat16* __restrict__ v_in_ptr,
    __nv_bfloat16* __restrict__ q_out_ptr,
    __nv_bfloat16* __restrict__ k_out_ptr,
    __nv_bfloat16* __restrict__ gate_out_ptr,
    __nv_bfloat16* __restrict__ k_cache_ptr,
    __nv_bfloat16* __restrict__ v_cache_ptr,
    const __nv_bfloat16* __restrict__ wq_ptr,
    const __nv_bfloat16* __restrict__ wk_ptr,
    const void* __restrict__ cos_sin_raw,
    const void* __restrict__ positions_raw,
    const void* __restrict__ slot_mapping_raw,
    uint32_t qg_stride, uint32_t k_in_stride, uint32_t v_in_stride,
    uint32_t q_out_stride, uint32_t k_out_stride, uint32_t gate_out_stride,
    uint64_t kv_block_stride, uint64_t kv_slot_stride, uint64_t kv_head_stride, uint32_t block_size,
    uint32_t cos_stride, uint32_t pos_stride_m, uint32_t num_slots,
    uint32_t pos_is_i32, uint32_t cos_is_f32, uint32_t slot_is_i32, float eps
) {
    qkv_rmsnorm_mrope_kvcache_flex_core<2>(
        q_gate_ptr, k_in_ptr, v_in_ptr, q_out_ptr, k_out_ptr, gate_out_ptr, k_cache_ptr, v_cache_ptr,
        wq_ptr, wk_ptr, cos_sin_raw, positions_raw, slot_mapping_raw,
        qg_stride, k_in_stride, v_in_stride, q_out_stride, k_out_stride, gate_out_stride,
        kv_block_stride, kv_slot_stride, kv_head_stride, block_size,
        cos_stride, pos_stride_m, num_slots, pos_is_i32, cos_is_f32, slot_is_i32, eps
    );
}

extern "C" __global__ __launch_bounds__(128, 8)
void qwen38_qkv_mrope_kvcache_flex_g8_b128(
    const __nv_bfloat16* __restrict__ q_gate_ptr,
    const __nv_bfloat16* __restrict__ k_in_ptr,
    const __nv_bfloat16* __restrict__ v_in_ptr,
    __nv_bfloat16* __restrict__ q_out_ptr,
    __nv_bfloat16* __restrict__ k_out_ptr,
    __nv_bfloat16* __restrict__ gate_out_ptr,
    __nv_bfloat16* __restrict__ k_cache_ptr,
    __nv_bfloat16* __restrict__ v_cache_ptr,
    const __nv_bfloat16* __restrict__ wq_ptr,
    const __nv_bfloat16* __restrict__ wk_ptr,
    const void* __restrict__ cos_sin_raw,
    const void* __restrict__ positions_raw,
    const void* __restrict__ slot_mapping_raw,
    uint32_t qg_stride, uint32_t k_in_stride, uint32_t v_in_stride,
    uint32_t q_out_stride, uint32_t k_out_stride, uint32_t gate_out_stride,
    uint64_t kv_block_stride, uint64_t kv_slot_stride, uint64_t kv_head_stride, uint32_t block_size,
    uint32_t cos_stride, uint32_t pos_stride_m, uint32_t num_slots,
    uint32_t pos_is_i32, uint32_t cos_is_f32, uint32_t slot_is_i32, float eps
) {
    qkv_rmsnorm_mrope_kvcache_flex_core<4>(
        q_gate_ptr, k_in_ptr, v_in_ptr, q_out_ptr, k_out_ptr, gate_out_ptr, k_cache_ptr, v_cache_ptr,
        wq_ptr, wk_ptr, cos_sin_raw, positions_raw, slot_mapping_raw,
        qg_stride, k_in_stride, v_in_stride, q_out_stride, k_out_stride, gate_out_stride,
        kv_block_stride, kv_slot_stride, kv_head_stride, block_size,
        cos_stride, pos_stride_m, num_slots, pos_is_i32, cos_is_f32, slot_is_i32, eps
    );
}

extern "C" __global__ __launch_bounds__(256, 4)
void qwen38_qkv_mrope_kvcache_flex_g4_b256(
    const __nv_bfloat16* __restrict__ q_gate_ptr,
    const __nv_bfloat16* __restrict__ k_in_ptr,
    const __nv_bfloat16* __restrict__ v_in_ptr,
    __nv_bfloat16* __restrict__ q_out_ptr,
    __nv_bfloat16* __restrict__ k_out_ptr,
    __nv_bfloat16* __restrict__ gate_out_ptr,
    __nv_bfloat16* __restrict__ k_cache_ptr,
    __nv_bfloat16* __restrict__ v_cache_ptr,
    const __nv_bfloat16* __restrict__ wq_ptr,
    const __nv_bfloat16* __restrict__ wk_ptr,
    const void* __restrict__ cos_sin_raw,
    const void* __restrict__ positions_raw,
    const void* __restrict__ slot_mapping_raw,
    uint32_t qg_stride, uint32_t k_in_stride, uint32_t v_in_stride,
    uint32_t q_out_stride, uint32_t k_out_stride, uint32_t gate_out_stride,
    uint64_t kv_block_stride, uint64_t kv_slot_stride, uint64_t kv_head_stride, uint32_t block_size,
    uint32_t cos_stride, uint32_t pos_stride_m, uint32_t num_slots,
    uint32_t pos_is_i32, uint32_t cos_is_f32, uint32_t slot_is_i32, float eps
) {
    qkv_rmsnorm_mrope_kvcache_flex_core<8>(
        q_gate_ptr, k_in_ptr, v_in_ptr, q_out_ptr, k_out_ptr, gate_out_ptr, k_cache_ptr, v_cache_ptr,
        wq_ptr, wk_ptr, cos_sin_raw, positions_raw, slot_mapping_raw,
        qg_stride, k_in_stride, v_in_stride, q_out_stride, k_out_stride, gate_out_stride,
        kv_block_stride, kv_slot_stride, kv_head_stride, block_size,
        cos_stride, pos_stride_m, num_slots, pos_is_i32, cos_is_f32, slot_is_i32, eps
    );
}

// ============================================================================
// 11. Full-Attention Target 2: Specialized 6:1 GQA (24Q / 4KV, D = 256) Paged
//     Decode Attention + Optional Fused Sigmoid Output Gate (1-split & self-
//     resetting atomic Split-KV with parallel 128-thread branchless combine).
// ============================================================================

template <int WARPS_PER_CTA>
__device__ __forceinline__ void gqa6_d256_flex_warp_accumulate(
    const __nv_bfloat162 (&q2)[6][4],
    const __nv_bfloat16* __restrict__ k_cache_ptr,
    const __nv_bfloat16* __restrict__ v_cache_ptr,
    const int32_t* __restrict__ bt_row,
    uint32_t kh,
    uint32_t col8,
    uint32_t warp_id,
    uint32_t t_start,
    uint32_t t_end,
    uint64_t kv_block_stride,
    uint64_t kv_slot_stride,
    uint64_t kv_head_stride,
    uint32_t block_size,
    float scale_log2e,
    float (&m)[6],
    float (&l)[6],
    float (&acc)[6][8]
) {
    using namespace theoric_qwen38;
    const uint64_t head_col_off = static_cast<uint64_t>(kh) * kv_head_stride + col8;

    for (uint32_t t0 = t_start + (warp_id << 1); t0 < t_end; t0 += (WARPS_PER_CTA << 1)) {
        const uint32_t t1 = t0 + 1u;
        const bool has_t1 = (t1 < t_end);

        const uint32_t page0 = t0 / block_size;
        const uint32_t off0  = t0 - page0 * block_size;
        const int32_t pblk0  = bt_row[page0];
        const size_t base0   = static_cast<size_t>(static_cast<uint64_t>(pblk0) * kv_block_stride
                             + static_cast<uint64_t>(off0) * kv_slot_stride
                             + head_col_off);

        uint4 k0_u4 = *reinterpret_cast<const uint4*>(k_cache_ptr + base0);
        uint4 v0_u4 = *reinterpret_cast<const uint4*>(v_cache_ptr + base0);

        uint4 k1_u4 = make_uint4(0, 0, 0, 0);
        uint4 v1_u4 = make_uint4(0, 0, 0, 0);
        if (has_t1) {
            size_t base1;
            if (off0 + 1u < block_size) {
                base1 = base0 + static_cast<size_t>(kv_slot_stride);
            } else {
                const int32_t pblk1 = bt_row[page0 + 1u];
                base1 = static_cast<size_t>(static_cast<uint64_t>(pblk1) * kv_block_stride + head_col_off);
            }
            k1_u4 = *reinterpret_cast<const uint4*>(k_cache_ptr + base1);
            v1_u4 = *reinterpret_cast<const uint4*>(v_cache_ptr + base1);
        }

        float kf0[8], vf0[8];
        unpack_bf16x8(k0_u4, kf0);
        unpack_bf16x8(v0_u4, vf0);

        float d0[6];
        #pragma unroll
        for (int g = 0; g < 6; ++g) d0[g] = dot8_q2_kf(q2[g], kf0);

        if (has_t1) {
            float kf1[8], vf1[8];
            unpack_bf16x8(k1_u4, kf1);
            unpack_bf16x8(v1_u4, vf1);

            float d1[6];
            #pragma unroll
            for (int g = 0; g < 6; ++g) d1[g] = dot8_q2_kf(q2[g], kf1);

            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                #pragma unroll
                for (int g = 0; g < 6; ++g) {
                    d0[g] += __shfl_xor_sync(0xffffffffu, d0[g], mask);
                    d1[g] += __shfl_xor_sync(0xffffffffu, d1[g], mask);
                }
            }

            #pragma unroll
            for (int g = 0; g < 6; ++g) {
                const float s0 = d0[g] * scale_log2e;
                const float s1 = d1[g] * scale_log2e;
                const float m_prev = m[g];
                const float m_new = fmaxf(m_prev, fmaxf(s0, s1));
                const float alpha = (m_prev == -INFINITY) ? 0.0f : ptx_exp2(m_prev - m_new);
                const float b0 = ptx_exp2(s0 - m_new);
                const float b1 = ptx_exp2(s1 - m_new);
                l[g] = fmaf(l[g], alpha, b0 + b1);
                m[g] = m_new;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[g][i] = fmaf(b1, vf1[i], fmaf(b0, vf0[i], acc[g][i] * alpha));
                }
            }
        } else {
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                #pragma unroll
                for (int g = 0; g < 6; ++g) {
                    d0[g] += __shfl_xor_sync(0xffffffffu, d0[g], mask);
                }
            }

            #pragma unroll
            for (int g = 0; g < 6; ++g) {
                const float s0 = d0[g] * scale_log2e;
                const float m_prev = m[g];
                const float m_new = fmaxf(m_prev, s0);
                const float alpha = (m_prev == -INFINITY) ? 0.0f : ptx_exp2(m_prev - m_new);
                const float b0 = ptx_exp2(s0 - m_new);
                l[g] = fmaf(l[g], alpha, b0);
                m[g] = m_new;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[g][i] = fmaf(b0, vf0[i], acc[g][i] * alpha);
                }
            }
        }
    }
}

template <int SMEM_WARPS>
struct Qwen38GqaCtaSmem {
    float m[SMEM_WARPS][6];
    float l[SMEM_WARPS][6];
    float acc[SMEM_WARPS][6][256];
};

template <int WARPS_PER_CTA>
__device__ __forceinline__ void gqa6_d256_flex_1split_impl(
    const __nv_bfloat16* __restrict__ q_ptr,
    const __nv_bfloat16* __restrict__ k_cache_ptr,
    const __nv_bfloat16* __restrict__ v_cache_ptr,
    const int32_t* __restrict__ block_table_ptr,
    const int32_t* __restrict__ seqused_k_ptr,
    const __nv_bfloat16* __restrict__ gate_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    uint32_t q_tok_stride,
    uint64_t kv_block_stride,
    uint64_t kv_slot_stride,
    uint64_t kv_head_stride,
    uint32_t bt_stride,
    uint32_t gate_tok_stride,
    uint32_t out_tok_stride,
    uint32_t block_size,
    float scale,
    uint32_t has_gate
) {
    using namespace theoric_qwen38;
    static_assert(WARPS_PER_CTA == 4 || WARPS_PER_CTA == 8, "WARPS_PER_CTA must be 4 or 8");
    __shared__ Qwen38GqaCtaSmem<4> smem;

    const uint32_t bh = blockIdx.y;
    const uint32_t b_idx = bh >> 2;
    const uint32_t kh = bh & 3u;
    const uint32_t qh_base = kh * 6u;

    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t col8 = lane << 3;

    const int32_t seq_len_i = seqused_k_ptr[b_idx];
    if (seq_len_i <= 0) {
        if (warp_id < 6u) {
            __nv_bfloat16* dst = out_ptr + static_cast<size_t>(b_idx) * out_tok_stride + ((qh_base + warp_id) << 8);
            *reinterpret_cast<uint4*>(dst + col8) = make_uint4(0, 0, 0, 0);
        }
        return;
    }
    const uint32_t seq_len = static_cast<uint32_t>(seq_len_i);

    __nv_bfloat162 q2[6][4];
    const __nv_bfloat16* q_tok = q_ptr + static_cast<size_t>(b_idx) * q_tok_stride;
    #pragma unroll
    for (int g = 0; g < 6; ++g) {
        uint4 qu = *reinterpret_cast<const uint4*>(q_tok + ((qh_base + g) << 8) + col8);
        const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&qu);
        q2[g][0] = qp[0]; q2[g][1] = qp[1]; q2[g][2] = qp[2]; q2[g][3] = qp[3];
    }

    float m[6], l[6], acc[6][8];
    #pragma unroll
    for (int g = 0; g < 6; ++g) {
        m[g] = -INFINITY;
        l[g] = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[g][i] = 0.0f;
    }

    gqa6_d256_flex_warp_accumulate<WARPS_PER_CTA>(
        q2, k_cache_ptr, v_cache_ptr, block_table_ptr + static_cast<size_t>(b_idx) * bt_stride,
        kh, col8, warp_id, 0u, seq_len, kv_block_stride, kv_slot_stride, kv_head_stride, block_size,
        scale * kLog2e, m, l, acc
    );

    if constexpr (WARPS_PER_CTA == 8) {
        if (warp_id >= 4u) {
            const uint32_t slot = warp_id - 4u;
            #pragma unroll
            for (int g = 0; g < 6; ++g) {
                if (lane == 0u) {
                    smem.m[slot][g] = m[g];
                    smem.l[slot][g] = l[g];
                }
                *reinterpret_cast<float4*>(&smem.acc[slot][g][col8])      = make_float4(acc[g][0], acc[g][1], acc[g][2], acc[g][3]);
                *reinterpret_cast<float4*>(&smem.acc[slot][g][col8 + 4u]) = make_float4(acc[g][4], acc[g][5], acc[g][6], acc[g][7]);
            }
        }
        __syncthreads();
        if (warp_id < 4u) {
            #pragma unroll
            for (int g = 0; g < 6; ++g) {
                const float mw = smem.m[warp_id][g];
                const float lw = smem.l[warp_id][g];
                if (mw > -INFINITY) {
                    const float4 alo = *reinterpret_cast<const float4*>(&smem.acc[warp_id][g][col8]);
                    const float4 ahi = *reinterpret_cast<const float4*>(&smem.acc[warp_id][g][col8 + 4u]);
                    if (m[g] > -INFINITY) {
                        const float m_new = fmaxf(m[g], mw);
                        const float s0 = ptx_exp2(m[g] - m_new);
                        const float s1 = ptx_exp2(mw - m_new);
                        l[g] = fmaf(l[g], s0, lw * s1);
                        m[g] = m_new;
                        acc[g][0] = fmaf(alo.x, s1, acc[g][0] * s0);
                        acc[g][1] = fmaf(alo.y, s1, acc[g][1] * s0);
                        acc[g][2] = fmaf(alo.z, s1, acc[g][2] * s0);
                        acc[g][3] = fmaf(alo.w, s1, acc[g][3] * s0);
                        acc[g][4] = fmaf(ahi.x, s1, acc[g][4] * s0);
                        acc[g][5] = fmaf(ahi.y, s1, acc[g][5] * s0);
                        acc[g][6] = fmaf(ahi.z, s1, acc[g][6] * s0);
                        acc[g][7] = fmaf(ahi.w, s1, acc[g][7] * s0);
                    } else {
                        m[g] = mw;
                        l[g] = lw;
                        acc[g][0] = alo.x; acc[g][1] = alo.y; acc[g][2] = alo.z; acc[g][3] = alo.w;
                        acc[g][4] = ahi.x; acc[g][5] = ahi.y; acc[g][6] = ahi.z; acc[g][7] = ahi.w;
                    }
                }
            }
        }
    }

    if (warp_id < 4u) {
        #pragma unroll
        for (int g = 0; g < 6; ++g) {
            if (lane == 0u) {
                smem.m[warp_id][g] = m[g];
                smem.l[warp_id][g] = l[g];
            }
            *reinterpret_cast<float4*>(&smem.acc[warp_id][g][col8])      = make_float4(acc[g][0], acc[g][1], acc[g][2], acc[g][3]);
            *reinterpret_cast<float4*>(&smem.acc[warp_id][g][col8 + 4u]) = make_float4(acc[g][4], acc[g][5], acc[g][6], acc[g][7]);
        }
    }
    __syncthreads();

    for (uint32_t g = warp_id; g < 6u; g += WARPS_PER_CTA) {
        float m_max = -INFINITY;
        #pragma unroll
        for (int w = 0; w < 4; ++w) m_max = fmaxf(m_max, smem.m[w][g]);
        float l_sum = 0.0f;
        float out_f[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float mw = smem.m[w][g];
            if (mw > -INFINITY) {
                const float scale_w = ptx_exp2(mw - m_max);
                l_sum = fmaf(smem.l[w][g], scale_w, l_sum);
                const float4 a_lo = *reinterpret_cast<const float4*>(&smem.acc[w][g][col8]);
                const float4 a_hi = *reinterpret_cast<const float4*>(&smem.acc[w][g][col8 + 4u]);
                out_f[0] = fmaf(a_lo.x, scale_w, out_f[0]);
                out_f[1] = fmaf(a_lo.y, scale_w, out_f[1]);
                out_f[2] = fmaf(a_lo.z, scale_w, out_f[2]);
                out_f[3] = fmaf(a_lo.w, scale_w, out_f[3]);
                out_f[4] = fmaf(a_hi.x, scale_w, out_f[4]);
                out_f[5] = fmaf(a_hi.y, scale_w, out_f[5]);
                out_f[6] = fmaf(a_hi.z, scale_w, out_f[6]);
                out_f[7] = fmaf(a_hi.w, scale_w, out_f[7]);
            }
        }
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        if (has_gate) {
            const uint4 gu = *reinterpret_cast<const uint4*>(
                gate_ptr + static_cast<size_t>(b_idx) * gate_tok_stride + ((qh_base + g) << 8) + col8
            );
            float gf[8];
            unpack_bf16x8(gu, gf);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float ao = __bfloat162float(__float2bfloat16_rn(out_f[i] * inv_l));
                out_f[i] = ao * fast_sigmoid(gf[i]);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) out_f[i] *= inv_l;
        }
        __nv_bfloat16* dst = out_ptr + static_cast<size_t>(b_idx) * out_tok_stride + ((qh_base + g) << 8);
        *reinterpret_cast<uint4*>(dst + col8) = pack_bf16x8(out_f);
    }
}

extern "C" __global__ __launch_bounds__(128, 2)
void qwen38_gqa6_d256_flex_1split_b128(
    const __nv_bfloat16* __restrict__ q_ptr,
    const __nv_bfloat16* __restrict__ k_cache_ptr,
    const __nv_bfloat16* __restrict__ v_cache_ptr,
    const int32_t* __restrict__ block_table_ptr,
    const int32_t* __restrict__ seqused_k_ptr,
    const __nv_bfloat16* __restrict__ gate_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    uint32_t q_tok_stride,
    uint64_t kv_block_stride, uint64_t kv_slot_stride, uint64_t kv_head_stride,
    uint32_t bt_stride, uint32_t gate_tok_stride, uint32_t out_tok_stride,
    uint32_t block_size, float scale, uint32_t has_gate
) {
    gqa6_d256_flex_1split_impl<4>(
        q_ptr, k_cache_ptr, v_cache_ptr, block_table_ptr, seqused_k_ptr, gate_ptr, out_ptr,
        q_tok_stride, kv_block_stride, kv_slot_stride, kv_head_stride,
        bt_stride, gate_tok_stride, out_tok_stride, block_size, scale, has_gate
    );
}

extern "C" __global__ __launch_bounds__(256, 1)
void qwen38_gqa6_d256_flex_1split_b256(
    const __nv_bfloat16* __restrict__ q_ptr,
    const __nv_bfloat16* __restrict__ k_cache_ptr,
    const __nv_bfloat16* __restrict__ v_cache_ptr,
    const int32_t* __restrict__ block_table_ptr,
    const int32_t* __restrict__ seqused_k_ptr,
    const __nv_bfloat16* __restrict__ gate_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    uint32_t q_tok_stride,
    uint64_t kv_block_stride, uint64_t kv_slot_stride, uint64_t kv_head_stride,
    uint32_t bt_stride, uint32_t gate_tok_stride, uint32_t out_tok_stride,
    uint32_t block_size, float scale, uint32_t has_gate
) {
    gqa6_d256_flex_1split_impl<8>(
        q_ptr, k_cache_ptr, v_cache_ptr, block_table_ptr, seqused_k_ptr, gate_ptr, out_ptr,
        q_tok_stride, kv_block_stride, kv_slot_stride, kv_head_stride,
        bt_stride, gate_tok_stride, out_tok_stride, block_size, scale, has_gate
    );
}

extern "C" __global__ __launch_bounds__(128, 2)
void qwen38_gqa6_d256_flex_atomic_splitk_b128(
    const __nv_bfloat16* __restrict__ q_ptr,
    const __nv_bfloat16* __restrict__ k_cache_ptr,
    const __nv_bfloat16* __restrict__ v_cache_ptr,
    const int32_t* __restrict__ block_table_ptr,
    const int32_t* __restrict__ seqused_k_ptr,
    const __nv_bfloat16* __restrict__ gate_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    float* __restrict__ part_ml_ptr,
    float* __restrict__ part_acc_ptr,
    uint32_t* __restrict__ semaphores_ptr,
    uint32_t q_tok_stride,
    uint64_t kv_block_stride,
    uint64_t kv_slot_stride,
    uint64_t kv_head_stride,
    uint32_t bt_stride,
    uint32_t gate_tok_stride,
    uint32_t out_tok_stride,
    uint32_t block_size,
    uint32_t num_splits,
    float scale,
    uint32_t has_gate
) {
    using namespace theoric_qwen38;
    __shared__ Qwen38GqaCtaSmem<4> smem;
    __shared__ uint32_t s_is_last;

    const uint32_t split_id = blockIdx.x;
    const uint32_t bh = blockIdx.y;
    const uint32_t b_idx = bh >> 2;
    const uint32_t kh = bh & 3u;
    const uint32_t qh_base = kh * 6u;

    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t col8 = lane << 3;

    const int32_t seq_len_i = seqused_k_ptr[b_idx];
    const uint32_t seq_len = (seq_len_i > 0) ? static_cast<uint32_t>(seq_len_i) : 0u;

    const uint32_t pairs_total = (seq_len + 1u) >> 1;
    const uint32_t pairs_per_split = (pairs_total + num_splits - 1u) / num_splits;
    const uint32_t t_start = (split_id * pairs_per_split) << 1;
    const uint32_t t_end_raw = ((split_id + 1u) * pairs_per_split) << 1;
    const uint32_t t_end = (t_end_raw < seq_len) ? t_end_raw : seq_len;

    const size_t part_idx = static_cast<size_t>(bh) * num_splits + split_id;
    float* dst_ml = part_ml_ptr + part_idx * 12ull;
    float* dst_acc = part_acc_ptr + part_idx * 1536ull;

    if (t_start < t_end) {
        __nv_bfloat162 q2[6][4];
        const __nv_bfloat16* q_tok = q_ptr + static_cast<size_t>(b_idx) * q_tok_stride;
        #pragma unroll
        for (int g = 0; g < 6; ++g) {
            uint4 qu = *reinterpret_cast<const uint4*>(q_tok + ((qh_base + g) << 8) + col8);
            const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&qu);
            q2[g][0] = qp[0]; q2[g][1] = qp[1]; q2[g][2] = qp[2]; q2[g][3] = qp[3];
        }

        float m[6], l[6], acc[6][8];
        #pragma unroll
        for (int g = 0; g < 6; ++g) {
            m[g] = -INFINITY;
            l[g] = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[g][i] = 0.0f;
        }

        gqa6_d256_flex_warp_accumulate<4>(
            q2, k_cache_ptr, v_cache_ptr, block_table_ptr + static_cast<size_t>(b_idx) * bt_stride,
            kh, col8, warp_id, t_start, t_end, kv_block_stride, kv_slot_stride, kv_head_stride, block_size,
            scale * kLog2e, m, l, acc
        );

        #pragma unroll
        for (int g = 0; g < 6; ++g) {
            if (lane == 0u) {
                smem.m[warp_id][g] = m[g];
                smem.l[warp_id][g] = l[g];
            }
            *reinterpret_cast<float4*>(&smem.acc[warp_id][g][col8])      = make_float4(acc[g][0], acc[g][1], acc[g][2], acc[g][3]);
            *reinterpret_cast<float4*>(&smem.acc[warp_id][g][col8 + 4u]) = make_float4(acc[g][4], acc[g][5], acc[g][6], acc[g][7]);
        }
        __syncthreads();

        for (uint32_t g = warp_id; g < 6u; g += 4u) {
            float m_max = -INFINITY;
            #pragma unroll
            for (int w = 0; w < 4; ++w) m_max = fmaxf(m_max, smem.m[w][g]);
            float l_sum = 0.0f;
            float out_f[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                const float mw = smem.m[w][g];
                if (mw > -INFINITY) {
                    const float sw = ptx_exp2(mw - m_max);
                    l_sum = fmaf(smem.l[w][g], sw, l_sum);
                    const float4 alo = *reinterpret_cast<const float4*>(&smem.acc[w][g][col8]);
                    const float4 ahi = *reinterpret_cast<const float4*>(&smem.acc[w][g][col8 + 4u]);
                    out_f[0] = fmaf(alo.x, sw, out_f[0]);
                    out_f[1] = fmaf(alo.y, sw, out_f[1]);
                    out_f[2] = fmaf(alo.z, sw, out_f[2]);
                    out_f[3] = fmaf(alo.w, sw, out_f[3]);
                    out_f[4] = fmaf(ahi.x, sw, out_f[4]);
                    out_f[5] = fmaf(ahi.y, sw, out_f[5]);
                    out_f[6] = fmaf(ahi.z, sw, out_f[6]);
                    out_f[7] = fmaf(ahi.w, sw, out_f[7]);
                }
            }
            if (lane == 0u) {
                stg_cg_f1(dst_ml + g, m_max);
                stg_cg_f1(dst_ml + 6u + g, l_sum);
            }
            stg_cg_f4(dst_acc + (g << 8) + col8,      make_float4(out_f[0], out_f[1], out_f[2], out_f[3]));
            stg_cg_f4(dst_acc + (g << 8) + col8 + 4u, make_float4(out_f[4], out_f[5], out_f[6], out_f[7]));
        }
    } else {
        if (warp_id == 0u && lane < 6u) {
            stg_cg_f1(dst_ml + lane, -INFINITY);
            stg_cg_f1(dst_ml + 6u + lane, 0.0f);
        }
    }

    __syncthreads();
    __threadfence();

    if (threadIdx.x == 0u) {
        const uint32_t prev = atomicAdd(semaphores_ptr + bh, 1u);
        if (prev + 1u == num_splits) {
            // Self-reset semaphore for CUDA-Graph replay safety!
            atomicExch(semaphores_ptr + bh, 0u);
            s_is_last = 1u;
        } else {
            s_is_last = 0u;
        }
    }
    __syncthreads();

    if (!s_is_last) return;

    if (seq_len == 0u || pairs_per_split == 0u) {
        const uint32_t c0 = (threadIdx.x & 63u) << 2;
        const uint32_t g0 = threadIdx.x >> 6;
        __nv_bfloat16* tok_dst = out_ptr + static_cast<size_t>(b_idx) * out_tok_stride;
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            const uint32_t qh = qh_base + g0 + static_cast<uint32_t>(k * 2);
            *reinterpret_cast<uint2*>(tok_dst + (qh << 8) + c0) = make_uint2(0u, 0u);
        }
        return;
    }

    const uint32_t active_splits = (pairs_total + pairs_per_split - 1u) / pairs_per_split;
    float* s_ml = &smem.acc[0][0][0];  // 6,144 floats available (supports up to 256 splits)
    const size_t base_part = static_cast<size_t>(bh) * num_splits;
    const uint32_t total_ml = active_splits * 12u;

    for (uint32_t idx = threadIdx.x; idx < total_ml; idx += 128u) {
        const uint32_t s = idx / 12u;
        const uint32_t rem = idx - s * 12u;
        s_ml[idx] = ldg_cg_f1(part_ml_ptr + (base_part + s) * 12ull + rem);
    }
    __syncthreads();

    float* s_scale = s_ml + total_ml;
    float* s_inv_l = s_scale + active_splits * 6u;
    if (threadIdx.x < 6u) {
        const uint32_t g = threadIdx.x;
        float m_max = -INFINITY;
        for (uint32_t s = 0; s < active_splits; ++s) {
            m_max = fmaxf(m_max, s_ml[s * 12u + g]);
        }
        float l_sum = 0.0f;
        for (uint32_t s = 0; s < active_splits; ++s) {
            const float sw = ptx_exp2(s_ml[s * 12u + g] - m_max);
            s_scale[s * 6u + g] = sw;
            l_sum = fmaf(s_ml[s * 12u + 6u + g], sw, l_sum);
        }
        s_inv_l[g] = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    }
    __syncthreads();

    const uint32_t g0 = threadIdx.x >> 6;
    const uint32_t c0 = (threadIdx.x & 63u) << 2;
    const uint32_t off0 = (g0 << 8) + c0;
    const uint32_t off1 = off0 + 512u;
    const uint32_t off2 = off0 + 1024u;

    float o0[4] = {0.f, 0.f, 0.f, 0.f};
    float o1[4] = {0.f, 0.f, 0.f, 0.f};
    float o2[4] = {0.f, 0.f, 0.f, 0.f};

    uint32_t s = 0u;
    for (; s + 3u < active_splits; s += 4u) {
        const float* p0 = part_acc_ptr + (base_part + s + 0u) * 1536ull;
        const float* p1 = part_acc_ptr + (base_part + s + 1u) * 1536ull;
        const float* p2 = part_acc_ptr + (base_part + s + 2u) * 1536ull;
        const float* p3 = part_acc_ptr + (base_part + s + 3u) * 1536ull;

        const float4 a0_0 = ldg_cg_f4(p0 + off0), a0_1 = ldg_cg_f4(p0 + off1), a0_2 = ldg_cg_f4(p0 + off2);
        const float4 a1_0 = ldg_cg_f4(p1 + off0), a1_1 = ldg_cg_f4(p1 + off1), a1_2 = ldg_cg_f4(p1 + off2);
        const float4 a2_0 = ldg_cg_f4(p2 + off0), a2_1 = ldg_cg_f4(p2 + off1), a2_2 = ldg_cg_f4(p2 + off2);
        const float4 a3_0 = ldg_cg_f4(p3 + off0), a3_1 = ldg_cg_f4(p3 + off1), a3_2 = ldg_cg_f4(p3 + off2);

        const float w0_0 = s_scale[(s + 0u) * 6u + g0], w0_1 = s_scale[(s + 0u) * 6u + g0 + 2u], w0_2 = s_scale[(s + 0u) * 6u + g0 + 4u];
        const float w1_0 = s_scale[(s + 1u) * 6u + g0], w1_1 = s_scale[(s + 1u) * 6u + g0 + 2u], w1_2 = s_scale[(s + 1u) * 6u + g0 + 4u];
        const float w2_0 = s_scale[(s + 2u) * 6u + g0], w2_1 = s_scale[(s + 2u) * 6u + g0 + 2u], w2_2 = s_scale[(s + 2u) * 6u + g0 + 4u];
        const float w3_0 = s_scale[(s + 3u) * 6u + g0], w3_1 = s_scale[(s + 3u) * 6u + g0 + 2u], w3_2 = s_scale[(s + 3u) * 6u + g0 + 4u];

        o0[0] = fmaf(a3_0.x, w3_0, fmaf(a2_0.x, w2_0, fmaf(a1_0.x, w1_0, fmaf(a0_0.x, w0_0, o0[0]))));
        o0[1] = fmaf(a3_0.y, w3_0, fmaf(a2_0.y, w2_0, fmaf(a1_0.y, w1_0, fmaf(a0_0.y, w0_0, o0[1]))));
        o0[2] = fmaf(a3_0.z, w3_0, fmaf(a2_0.z, w2_0, fmaf(a1_0.z, w1_0, fmaf(a0_0.z, w0_0, o0[2]))));
        o0[3] = fmaf(a3_0.w, w3_0, fmaf(a2_0.w, w2_0, fmaf(a1_0.w, w1_0, fmaf(a0_0.w, w0_0, o0[3]))));

        o1[0] = fmaf(a3_1.x, w3_1, fmaf(a2_1.x, w2_1, fmaf(a1_1.x, w1_1, fmaf(a0_1.x, w0_1, o1[0]))));
        o1[1] = fmaf(a3_1.y, w3_1, fmaf(a2_1.y, w2_1, fmaf(a1_1.y, w1_1, fmaf(a0_1.y, w0_1, o1[1]))));
        o1[2] = fmaf(a3_1.z, w3_1, fmaf(a2_1.z, w2_1, fmaf(a1_1.z, w1_1, fmaf(a0_1.z, w0_1, o1[2]))));
        o1[3] = fmaf(a3_1.w, w3_1, fmaf(a2_1.w, w2_1, fmaf(a1_1.w, w1_1, fmaf(a0_1.w, w0_1, o1[3]))));

        o2[0] = fmaf(a3_2.x, w3_2, fmaf(a2_2.x, w2_2, fmaf(a1_2.x, w1_2, fmaf(a0_2.x, w0_2, o2[0]))));
        o2[1] = fmaf(a3_2.y, w3_2, fmaf(a2_2.y, w2_2, fmaf(a1_2.y, w1_2, fmaf(a0_2.y, w0_2, o2[1]))));
        o2[2] = fmaf(a3_2.z, w3_2, fmaf(a2_2.z, w2_2, fmaf(a1_2.z, w1_2, fmaf(a0_2.z, w0_2, o2[2]))));
        o2[3] = fmaf(a3_2.w, w3_2, fmaf(a2_2.w, w2_2, fmaf(a1_2.w, w1_2, fmaf(a0_2.w, w0_2, o2[3]))));
    }
    for (; s < active_splits; ++s) {
        const float* p = part_acc_ptr + (base_part + s) * 1536ull;
        const float4 a0 = ldg_cg_f4(p + off0);
        const float4 a1 = ldg_cg_f4(p + off1);
        const float4 a2 = ldg_cg_f4(p + off2);
        const float w0 = s_scale[s * 6u + g0];
        const float w1 = s_scale[s * 6u + g0 + 2u];
        const float w2 = s_scale[s * 6u + g0 + 4u];
        o0[0] = fmaf(a0.x, w0, o0[0]); o0[1] = fmaf(a0.y, w0, o0[1]); o0[2] = fmaf(a0.z, w0, o0[2]); o0[3] = fmaf(a0.w, w0, o0[3]);
        o1[0] = fmaf(a1.x, w1, o1[0]); o1[1] = fmaf(a1.y, w1, o1[1]); o1[2] = fmaf(a1.z, w1, o1[2]); o1[3] = fmaf(a1.w, w1, o1[3]);
        o2[0] = fmaf(a2.x, w2, o2[0]); o2[1] = fmaf(a2.y, w2, o2[1]); o2[2] = fmaf(a2.z, w2, o2[2]); o2[3] = fmaf(a2.w, w2, o2[3]);
    }

    float* outs[3] = {o0, o1, o2};
    const float invs[3] = {s_inv_l[g0], s_inv_l[g0 + 2u], s_inv_l[g0 + 4u]};

    __nv_bfloat16* tok_dst = out_ptr + static_cast<size_t>(b_idx) * out_tok_stride;
    const __nv_bfloat16* tok_gate = gate_ptr ? (gate_ptr + static_cast<size_t>(b_idx) * gate_tok_stride) : nullptr;

    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const uint32_t qh = qh_base + g0 + static_cast<uint32_t>(k * 2);
        const float inv_l = invs[k];
        float tmp[4];
        if (has_gate && tok_gate != nullptr) {
            const uint2 gu = *reinterpret_cast<const uint2*>(tok_gate + (qh << 8) + c0);
            float gf[4];
            unpack_bf16x4(gu, gf);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float ao = __bfloat162float(__float2bfloat16_rn(outs[k][i] * inv_l));
                tmp[i] = ao * fast_sigmoid(gf[i]);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) tmp[i] = outs[k][i] * inv_l;
        }
        *reinterpret_cast<uint2*>(tok_dst + (qh << 8) + c0) = pack_bf16x4(tmp);
    }
}

// ============================================================================
// 12. GatedDeltaNet Prefill Kernels (48 layers × N tokens, sm_90a & sm_100a):
//     12a. qwen38_causal_conv1d_prefill_silu:
//          Zero-sync race-free varlen Causal Depthwise Conv1d (D=10240, K=4) +
//          rolling conv_state update (SD & DS) + SiLU, supporting strided views
//          (e.g. SGLang merged in_proj stride 16480 without .contiguous() copy!).
//     12b. qwen38_gdn_prefill_fused_conv_prep:
//          2-into-1 fused Causal Conv1d + SiLU + warp L2Norm(Q,K) + V split +
//          FP32 softplus/sigmoid (g, beta) + race-free conv_state update (vLLM).
//     12c. qwen38_gdn_prefill_post_conv_prep:
//          Warp-per-head fused post-conv L2Norm(Q,K) + V split + gating (vLLM).
//     12d. qwen38_gdn_prefill_gating:
//          100%-active-lane 48-head GDN prefill gating (96x fewer CTAs vs SGLang).
// ============================================================================

namespace theoric_qwen38_prefill {

constexpr uint32_t kPrefillChunkT = 8u;

// Register-free, zero-stack-frame softplus & sigmoid (<3e-6 rel error across (-inf, +inf)):
// eliminates CUDA libdevice log1pf/expf stack frames & spills on Blackwell sm_100a!
__device__ __forceinline__ float fast_exp_f32(float x) {
    float r;
    const float t = x * 1.4426950408889634f;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(t));
    return r;
}

__device__ __forceinline__ float fast_softplus_f32(float x) {
    if (x > 20.0f) return x;
    const float u = fast_exp_f32(x);
    if (u < 0.0625f) {
        return u * fmaf(u, fmaf(u, fmaf(u, -0.25f, 0.33333334f), -0.5f), 1.0f);
    }
    float lg;
    const float one_p_u = 1.0f + u;
    asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(lg) : "f"(one_p_u));
    return lg * 0.6931471805599453f;
}

__device__ __forceinline__ float fast_sigmoid_exact(float x) {
    return 1.0f / (1.0f + fast_exp_f32(-x));
}

__device__ __forceinline__ int32_t read_idx_i32(const void* ptr, uint32_t is_i32, uint32_t idx) {
    if (is_i32) return reinterpret_cast<const int32_t*>(ptr)[idx];
    return static_cast<int32_t>(reinterpret_cast<const int64_t*>(ptr)[idx]);
}

__device__ __forceinline__ bool read_has_init(const void* ptr, uint32_t elem_bytes, uint32_t seq_idx) {
    if (ptr == nullptr || elem_bytes == 0u) return false;
    if (elem_bytes == 1u) return reinterpret_cast<const uint8_t*>(ptr)[seq_idx] != 0u;
    if (elem_bytes == 4u) return reinterpret_cast<const int32_t*>(ptr)[seq_idx] != 0;
    return reinterpret_cast<const int64_t*>(ptr)[seq_idx] != 0;
}

__device__ __forceinline__ bool map_varlen_chunk(
    uint32_t chunk_gid,
    const void* query_start_loc_raw,
    uint32_t qsl_is_i32,
    uint32_t num_seqs,
    uint32_t lane,
    uint32_t& seq_idx,
    uint32_t& seq_start,
    uint32_t& seq_end,
    uint32_t& local_chunk
) {
    uint32_t s_found = 0xFFFFFFFFu;
    uint32_t s_start = 0u;
    uint32_t s_end = 0u;
    uint32_t l_chunk = 0u;
    if (lane == 0u) {
        uint32_t cum_chunks = 0u;
        int32_t prev_loc = read_idx_i32(query_start_loc_raw, qsl_is_i32, 0u);
        for (uint32_t s = 0u; s < num_seqs; ++s) {
            const int32_t next_loc = read_idx_i32(query_start_loc_raw, qsl_is_i32, s + 1u);
            const int32_t len_i = next_loc - prev_loc;
            if (len_i > 0) {
                const uint32_t len = static_cast<uint32_t>(len_i);
                const uint32_t n_chunks = (len + kPrefillChunkT - 1u) / kPrefillChunkT;
                if (chunk_gid < cum_chunks + n_chunks) {
                    s_found = s;
                    s_start = static_cast<uint32_t>(prev_loc);
                    s_end = static_cast<uint32_t>(next_loc);
                    l_chunk = chunk_gid - cum_chunks;
                    break;
                }
                cum_chunks += n_chunks;
            }
            prev_loc = next_loc;
        }
    }
    seq_idx = __shfl_sync(0xffffffffu, s_found, 0);
    if (seq_idx == 0xFFFFFFFFu) return false;
    seq_start   = __shfl_sync(0xffffffffu, s_start, 0);
    seq_end     = __shfl_sync(0xffffffffu, s_end, 0);
    local_chunk = __shfl_sync(0xffffffffu, l_chunk, 0);
    return true;
}

__device__ __forceinline__ void load_bf16_c4(const __nv_bfloat16* p, __nv_bfloat16 (&dst)[4]) {
    if ((reinterpret_cast<uintptr_t>(p) & 7ULL) == 0ULL) {
        const uint2 u = *reinterpret_cast<const uint2*>(p);
        const __nv_bfloat16* up = reinterpret_cast<const __nv_bfloat16*>(&u);
        dst[0] = up[0]; dst[1] = up[1]; dst[2] = up[2]; dst[3] = up[3];
    } else {
        dst[0] = p[0]; dst[1] = p[1]; dst[2] = p[2]; dst[3] = p[3];
    }
}

__device__ __forceinline__ void store_f32_as_bf16_c4(__nv_bfloat16* p, const float (&src)[4]) {
    if ((reinterpret_cast<uintptr_t>(p) & 7ULL) == 0ULL) {
        *reinterpret_cast<uint2*>(p) = theoric_qwen38::pack_bf16x4(src);
    } else {
        p[0] = __float2bfloat16_rn(src[0]);
        p[1] = __float2bfloat16_rn(src[1]);
        p[2] = __float2bfloat16_rn(src[2]);
        p[3] = __float2bfloat16_rn(src[3]);
    }
}

__device__ __forceinline__ void load_conv_state_c4(
    const __nv_bfloat16* cs_slot,
    uint32_t c4,
    uint64_t conv_dim_stride,
    uint64_t conv_tap_stride,
    __nv_bfloat16 (&t0)[4],
    __nv_bfloat16 (&t1)[4],
    __nv_bfloat16 (&t2)[4]
) {
    if (conv_dim_stride == 1ULL && conv_tap_stride == 10240ULL &&
        ((reinterpret_cast<uintptr_t>(cs_slot + c4) & 7ULL) == 0ULL)) {
        const uint2 u0 = *reinterpret_cast<const uint2*>(cs_slot + c4);
        const uint2 u1 = *reinterpret_cast<const uint2*>(cs_slot + 10240u + c4);
        const uint2 u2 = *reinterpret_cast<const uint2*>(cs_slot + 20480u + c4);
        const __nv_bfloat16* p0 = reinterpret_cast<const __nv_bfloat16*>(&u0);
        const __nv_bfloat16* p1 = reinterpret_cast<const __nv_bfloat16*>(&u1);
        const __nv_bfloat16* p2 = reinterpret_cast<const __nv_bfloat16*>(&u2);
        #pragma unroll
        for (int i = 0; i < 4; ++i) { t0[i] = p0[i]; t1[i] = p1[i]; t2[i] = p2[i]; }
    } else if (conv_dim_stride == 3ULL && conv_tap_stride == 1ULL &&
               ((reinterpret_cast<uintptr_t>(cs_slot + c4 * 3u) & 7ULL) == 0ULL)) {
        const __nv_bfloat16* cs_base = cs_slot + c4 * 3u;
        const uint2 u0 = reinterpret_cast<const uint2*>(cs_base)[0];
        const uint2 u1 = reinterpret_cast<const uint2*>(cs_base)[1];
        const uint2 u2 = reinterpret_cast<const uint2*>(cs_base)[2];
        const __nv_bfloat16* s0 = reinterpret_cast<const __nv_bfloat16*>(&u0);
        const __nv_bfloat16* s1 = reinterpret_cast<const __nv_bfloat16*>(&u1);
        const __nv_bfloat16* s2 = reinterpret_cast<const __nv_bfloat16*>(&u2);
        t0[0] = s0[0]; t1[0] = s0[1]; t2[0] = s0[2];
        t0[1] = s0[3]; t1[1] = s1[0]; t2[1] = s1[1];
        t0[2] = s1[2]; t1[2] = s1[3]; t2[2] = s2[0];
        t0[3] = s2[1]; t1[3] = s2[2]; t2[3] = s2[3];
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const __nv_bfloat16* cb = cs_slot + static_cast<size_t>(c4 + i) * conv_dim_stride;
            t0[i] = cb[0];
            t1[i] = cb[conv_tap_stride];
            t2[i] = cb[2ULL * conv_tap_stride];
        }
    }
}

__device__ __forceinline__ void store_conv_state_c4(
    __nv_bfloat16* cs_slot,
    uint32_t c4,
    uint64_t conv_dim_stride,
    uint64_t conv_tap_stride,
    const __nv_bfloat16 (&t0)[4],
    const __nv_bfloat16 (&t1)[4],
    const __nv_bfloat16 (&t2)[4]
) {
    if (conv_dim_stride == 1ULL && conv_tap_stride == 10240ULL &&
        ((reinterpret_cast<uintptr_t>(cs_slot + c4) & 7ULL) == 0ULL)) {
        uint2 u0, u1, u2;
        __nv_bfloat16* p0 = reinterpret_cast<__nv_bfloat16*>(&u0);
        __nv_bfloat16* p1 = reinterpret_cast<__nv_bfloat16*>(&u1);
        __nv_bfloat16* p2 = reinterpret_cast<__nv_bfloat16*>(&u2);
        #pragma unroll
        for (int i = 0; i < 4; ++i) { p0[i] = t0[i]; p1[i] = t1[i]; p2[i] = t2[i]; }
        *reinterpret_cast<uint2*>(cs_slot + c4)          = u0;
        *reinterpret_cast<uint2*>(cs_slot + 10240u + c4) = u1;
        *reinterpret_cast<uint2*>(cs_slot + 20480u + c4) = u2;
    } else if (conv_dim_stride == 3ULL && conv_tap_stride == 1ULL &&
               ((reinterpret_cast<uintptr_t>(cs_slot + c4 * 3u) & 7ULL) == 0ULL)) {
        __nv_bfloat16* cs_base = cs_slot + c4 * 3u;
        uint2 u0, u1, u2;
        __nv_bfloat16* s0 = reinterpret_cast<__nv_bfloat16*>(&u0);
        __nv_bfloat16* s1 = reinterpret_cast<__nv_bfloat16*>(&u1);
        __nv_bfloat16* s2 = reinterpret_cast<__nv_bfloat16*>(&u2);
        s0[0] = t0[0]; s0[1] = t1[0]; s0[2] = t2[0]; s0[3] = t0[1];
        s1[0] = t1[1]; s1[1] = t2[1]; s1[2] = t0[2]; s1[3] = t1[2];
        s2[0] = t2[2]; s2[1] = t0[3]; s2[2] = t1[3]; s2[3] = t2[3];
        reinterpret_cast<uint2*>(cs_base)[0] = u0;
        reinterpret_cast<uint2*>(cs_base)[1] = u1;
        reinterpret_cast<uint2*>(cs_base)[2] = u2;
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            __nv_bfloat16* cb = cs_slot + static_cast<size_t>(c4 + i) * conv_dim_stride;
            cb[0]                    = t0[i];
            cb[conv_tap_stride]      = t1[i];
            cb[2ULL * conv_tap_stride] = t2[i];
        }
    }
}

}  // namespace theoric_qwen38_prefill

extern "C" __global__ __launch_bounds__(128, 4)
void qwen38_causal_conv1d_prefill_silu(
    const __nv_bfloat16* __restrict__ x_ptr,
    const __nv_bfloat16* __restrict__ w_ptr,
    __nv_bfloat16* __restrict__ conv_state_ptr,
    const void* __restrict__ query_start_loc_raw,
    const void* __restrict__ cache_indices_raw,
    const void* __restrict__ has_init_raw,
    __nv_bfloat16* __restrict__ out_ptr,
    uint64_t x_tok_stride,
    uint64_t out_tok_stride,
    uint64_t conv_slot_stride,
    uint64_t conv_dim_stride,
    uint64_t conv_tap_stride,
    uint32_t num_seqs,
    uint32_t qsl_is_i32,
    uint32_t ci_is_i32,
    uint32_t init_elem_bytes,
    int32_t pad_slot_id,
    int32_t null_block_id,
    uint32_t apply_silu
) {
    using namespace theoric_qwen38;
    using namespace theoric_qwen38_prefill;

    const uint32_t c4 = (blockIdx.x * 128u + threadIdx.x) << 2;
    if (c4 >= 10240u) return;

    const uint32_t lane = threadIdx.x & 31u;
    uint32_t seq_idx, seq_start, seq_end, local_chunk;
    if (!map_varlen_chunk(
            blockIdx.y, query_start_loc_raw, qsl_is_i32, num_seqs, lane,
            seq_idx, seq_start, seq_end, local_chunk)) {
        return;
    }

    const uint32_t seq_len = seq_end - seq_start;
    const uint32_t t_start = seq_start + local_chunk * kPrefillChunkT;
    const uint32_t t_end = (t_start + kPrefillChunkT < seq_end) ? (t_start + kPrefillChunkT) : seq_end;

    const int32_t slot = (cache_indices_raw != nullptr)
        ? read_idx_i32(cache_indices_raw, ci_is_i32, seq_idx)
        : static_cast<int32_t>(seq_idx);
    const bool valid_state_slot =
        (conv_state_ptr != nullptr) && (slot >= 0) && (slot != pad_slot_id) && (slot != null_block_id);
    const bool use_init = valid_state_slot && read_has_init(has_init_raw, init_elem_bytes, seq_idx);

    const uint4 w_lo = reinterpret_cast<const uint4*>(w_ptr + (c4 << 2))[0];
    const uint4 w_hi = reinterpret_cast<const uint4*>(w_ptr + (c4 << 2))[1];
    float wl[8], wh[8];
    unpack_bf16x8(w_lo, wl);
    unpack_bf16x8(w_hi, wh);
    const float w0[4] = {wl[0], wl[4], wh[0], wh[4]};
    const float w1[4] = {wl[1], wl[5], wh[1], wh[5]};
    const float w2[4] = {wl[2], wl[6], wh[2], wh[6]};
    const float w3[4] = {wl[3], wl[7], wh[3], wh[7]};

    const __nv_bfloat16 zero_bf = __float2bfloat16_rn(0.0f);
    __nv_bfloat16 init_b0[4] = {zero_bf, zero_bf, zero_bf, zero_bf};
    __nv_bfloat16 init_b1[4] = {zero_bf, zero_bf, zero_bf, zero_bf};
    __nv_bfloat16 init_b2[4] = {zero_bf, zero_bf, zero_bf, zero_bf};

    if (local_chunk == 0u) {
        if (use_init) {
            load_conv_state_c4(
                conv_state_ptr + static_cast<size_t>(slot) * conv_slot_stride,
                c4, conv_dim_stride, conv_tap_stride,
                init_b0, init_b1, init_b2
            );
        }
    } else {
        load_bf16_c4(x_ptr + static_cast<size_t>(t_start - 3u) * x_tok_stride + c4, init_b0);
        load_bf16_c4(x_ptr + static_cast<size_t>(t_start - 2u) * x_tok_stride + c4, init_b1);
        load_bf16_c4(x_ptr + static_cast<size_t>(t_start - 1u) * x_tok_stride + c4, init_b2);
    }

    float r0[4], r1[4], r2[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        r0[i] = __bfloat162float(init_b0[i]);
        r1[i] = __bfloat162float(init_b1[i]);
        r2[i] = __bfloat162float(init_b2[i]);
    }

    const uint32_t chunk_len = t_end - t_start;
    const bool aligned_io =
        ((reinterpret_cast<uintptr_t>(x_ptr) | reinterpret_cast<uintptr_t>(out_ptr)) & 7ULL) == 0ULL
        && ((x_tok_stride | out_tok_stride) & 3ULL) == 0ULL;

    if (chunk_len == 8u && aligned_io) {
        #pragma unroll
        for (uint32_t base = 0u; base < 8u; base += 4u) {
            const uint32_t tb = t_start + base;
            // Issue 4 back-to-back 64-bit loads before consuming results (4x MLP)
            const uint2 xu0 = *reinterpret_cast<const uint2*>(x_ptr + static_cast<size_t>(tb + 0u) * x_tok_stride + c4);
            const uint2 xu1 = *reinterpret_cast<const uint2*>(x_ptr + static_cast<size_t>(tb + 1u) * x_tok_stride + c4);
            const uint2 xu2 = *reinterpret_cast<const uint2*>(x_ptr + static_cast<size_t>(tb + 2u) * x_tok_stride + c4);
            const uint2 xu3 = *reinterpret_cast<const uint2*>(x_ptr + static_cast<size_t>(tb + 3u) * x_tok_stride + c4);

            float xf[4][4];
            unpack_bf16x4(xu0, xf[0]);
            unpack_bf16x4(xu1, xf[1]);
            unpack_bf16x4(xu2, xf[2]);
            unpack_bf16x4(xu3, xf[3]);

            uint2 ou[4];
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                float out_f[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float xv = xf[s][i];
                    const float acc = fmaf(r0[i], w0[i], fmaf(r1[i], w1[i], fmaf(r2[i], w2[i], xv * w3[i])));
                    out_f[i] = apply_silu ? fast_silu(acc) : acc;
                    r0[i] = r1[i];
                    r1[i] = r2[i];
                    r2[i] = xv;
                }
                ou[s] = pack_bf16x4(out_f);
            }
            *reinterpret_cast<uint2*>(out_ptr + static_cast<size_t>(tb + 0u) * out_tok_stride + c4) = ou[0];
            *reinterpret_cast<uint2*>(out_ptr + static_cast<size_t>(tb + 1u) * out_tok_stride + c4) = ou[1];
            *reinterpret_cast<uint2*>(out_ptr + static_cast<size_t>(tb + 2u) * out_tok_stride + c4) = ou[2];
            *reinterpret_cast<uint2*>(out_ptr + static_cast<size_t>(tb + 3u) * out_tok_stride + c4) = ou[3];
        }
    } else {
        for (uint32_t t = t_start; t < t_end; ++t) {
            __nv_bfloat16 xb[4];
            load_bf16_c4(x_ptr + static_cast<size_t>(t) * x_tok_stride + c4, xb);
            float out_f[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float xf = __bfloat162float(xb[i]);
                const float acc = fmaf(r0[i], w0[i], fmaf(r1[i], w1[i], fmaf(r2[i], w2[i], xf * w3[i])));
                out_f[i] = apply_silu ? fast_silu(acc) : acc;
                r0[i] = r1[i];
                r1[i] = r2[i];
                r2[i] = xf;
            }
            store_f32_as_bf16_c4(out_ptr + static_cast<size_t>(t) * out_tok_stride + c4, out_f);
        }
    }

    // Hermetically race-free state update: ONLY local_chunk == 0 writes conv_state[slot]!
    if (local_chunk == 0u && valid_state_slot) {
        __nv_bfloat16 nb0[4], nb1[4], nb2[4];
        if (seq_len == 1u) {
            load_bf16_c4(x_ptr + static_cast<size_t>(seq_start) * x_tok_stride + c4, nb2);
            #pragma unroll
            for (int i = 0; i < 4; ++i) { nb0[i] = init_b1[i]; nb1[i] = init_b2[i]; }
        } else if (seq_len == 2u) {
            load_bf16_c4(x_ptr + static_cast<size_t>(seq_start) * x_tok_stride + c4, nb1);
            load_bf16_c4(x_ptr + static_cast<size_t>(seq_start + 1u) * x_tok_stride + c4, nb2);
            #pragma unroll
            for (int i = 0; i < 4; ++i) { nb0[i] = init_b2[i]; }
        } else {
            load_bf16_c4(x_ptr + static_cast<size_t>(seq_end - 3u) * x_tok_stride + c4, nb0);
            load_bf16_c4(x_ptr + static_cast<size_t>(seq_end - 2u) * x_tok_stride + c4, nb1);
            load_bf16_c4(x_ptr + static_cast<size_t>(seq_end - 1u) * x_tok_stride + c4, nb2);
        }
        store_conv_state_c4(
            conv_state_ptr + static_cast<size_t>(slot) * conv_slot_stride,
            c4, conv_dim_stride, conv_tap_stride,
            nb0, nb1, nb2
        );
    }
}

extern "C" __global__ __launch_bounds__(128, 4)
void qwen38_gdn_prefill_fused_conv_prep(
    const __nv_bfloat16* __restrict__ x_ptr,
    const __nv_bfloat16* __restrict__ w_ptr,
    __nv_bfloat16* __restrict__ conv_state_ptr,
    const void* __restrict__ query_start_loc_raw,
    const void* __restrict__ cache_indices_raw,
    const void* __restrict__ has_init_raw,
    const __nv_bfloat16* __restrict__ a_ptr,
    const __nv_bfloat16* __restrict__ b_ptr,
    const float* __restrict__ A_log_ptr,
    const void* __restrict__ dt_bias_raw,
    __nv_bfloat16* __restrict__ q_out_ptr,     // [N, 16, 128] contiguous
    __nv_bfloat16* __restrict__ k_out_ptr,     // [N, 16, 128] contiguous
    __nv_bfloat16* __restrict__ v_out_ptr,     // [N, 48, 128] contiguous
    float* __restrict__ g_out_ptr,             // [N, 48] fp32 contiguous
    float* __restrict__ beta_out_ptr,          // [N, 48] fp32 contiguous
    uint64_t x_tok_stride,
    uint64_t a_tok_stride,
    uint64_t b_tok_stride,
    uint64_t conv_slot_stride,
    uint64_t conv_dim_stride,
    uint64_t conv_tap_stride,
    uint32_t num_seqs,
    uint32_t qsl_is_i32,
    uint32_t ci_is_i32,
    uint32_t init_elem_bytes,
    uint32_t dt_is_f32,
    uint32_t output_g_exp,
    float beta_scale,
    int32_t pad_slot_id,
    int32_t null_block_id
) {
    using namespace theoric_qwen38;
    using namespace theoric_qwen38_prefill;

    // 1 warp = 1 128-dim head among 80 heads (0..15 Q, 16..31 K, 32..79 V); 4 warps/CTA -> grid.x = 20
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t h = blockIdx.x * 4u + warp_id;
    if (h >= 80u) return;

    uint32_t seq_idx, seq_start, seq_end, local_chunk;
    if (!map_varlen_chunk(
            blockIdx.y, query_start_loc_raw, qsl_is_i32, num_seqs, lane,
            seq_idx, seq_start, seq_end, local_chunk)) {
        return;
    }

    const uint32_t seq_len = seq_end - seq_start;
    const uint32_t t_start = seq_start + local_chunk * kPrefillChunkT;
    const uint32_t t_end = (t_start + kPrefillChunkT < seq_end) ? (t_start + kPrefillChunkT) : seq_end;

    const int32_t slot = (cache_indices_raw != nullptr)
        ? read_idx_i32(cache_indices_raw, ci_is_i32, seq_idx)
        : static_cast<int32_t>(seq_idx);
    const bool valid_state_slot =
        (conv_state_ptr != nullptr) && (slot >= 0) && (slot != pad_slot_id) && (slot != null_block_id);
    const bool use_init = valid_state_slot && read_has_init(has_init_raw, init_elem_bytes, seq_idx);

    const uint32_t col4 = lane << 2;
    const uint32_t c4 = (h << 7) + col4;

    const uint4 w_lo = reinterpret_cast<const uint4*>(w_ptr + (c4 << 2))[0];
    const uint4 w_hi = reinterpret_cast<const uint4*>(w_ptr + (c4 << 2))[1];
    float wl[8], wh[8];
    unpack_bf16x8(w_lo, wl);
    unpack_bf16x8(w_hi, wh);
    const float w0[4] = {wl[0], wl[4], wh[0], wh[4]};
    const float w1[4] = {wl[1], wl[5], wh[1], wh[5]};
    const float w2[4] = {wl[2], wl[6], wh[2], wh[6]};
    const float w3[4] = {wl[3], wl[7], wh[3], wh[7]};

    const __nv_bfloat16 zero_bf = __float2bfloat16_rn(0.0f);
    __nv_bfloat16 init_b0[4] = {zero_bf, zero_bf, zero_bf, zero_bf};
    __nv_bfloat16 init_b1[4] = {zero_bf, zero_bf, zero_bf, zero_bf};
    __nv_bfloat16 init_b2[4] = {zero_bf, zero_bf, zero_bf, zero_bf};

    if (local_chunk == 0u) {
        if (use_init) {
            load_conv_state_c4(
                conv_state_ptr + static_cast<size_t>(slot) * conv_slot_stride,
                c4, conv_dim_stride, conv_tap_stride,
                init_b0, init_b1, init_b2
            );
        }
    } else {
        load_bf16_c4(x_ptr + static_cast<size_t>(t_start - 3u) * x_tok_stride + c4, init_b0);
        load_bf16_c4(x_ptr + static_cast<size_t>(t_start - 2u) * x_tok_stride + c4, init_b1);
        load_bf16_c4(x_ptr + static_cast<size_t>(t_start - 1u) * x_tok_stride + c4, init_b2);
    }

    float r0[4], r1[4], r2[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        r0[i] = __bfloat162float(init_b0[i]);
        r1[i] = __bfloat162float(init_b1[i]);
        r2[i] = __bfloat162float(init_b2[i]);
    }

    const uint32_t chunk_len = t_end - t_start;

    // Parallel 1-shot SIMD gating across lanes 0..chunk_len-1 (zero intra-loop lane==0 divergence!)
    if (h >= 32u && lane < chunk_len) {
        const uint32_t hv = h - 32u;
        const uint32_t tg = t_start + lane;
        const float neg_A = -fast_exp_f32(A_log_ptr[hv]);
        const float dt_b = dt_is_f32
            ? reinterpret_cast<const float*>(dt_bias_raw)[hv]
            : __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(dt_bias_raw)[hv]);
        const float xg = __bfloat162float(a_ptr[static_cast<size_t>(tg) * a_tok_stride + hv]) + dt_b;
        float gv = neg_A * fast_softplus_f32(xg);
        if (output_g_exp) gv = fast_exp_f32(gv);
        const float bv = beta_scale * fast_sigmoid_exact(
            __bfloat162float(b_ptr[static_cast<size_t>(tg) * b_tok_stride + hv])
        );
        const size_t gb_off = static_cast<size_t>(tg) * 48ULL + hv;
        g_out_ptr[gb_off] = gv;
        beta_out_ptr[gb_off] = bv;
    }

    const bool aligned_x =
        ((reinterpret_cast<uintptr_t>(x_ptr) & 7ULL) == 0ULL) && ((x_tok_stride & 3ULL) == 0ULL);

    if (chunk_len == 8u && aligned_x) {
        #pragma unroll
        for (uint32_t base = 0u; base < 8u; base += 4u) {
            const uint32_t tb = t_start + base;
            const uint2 xu0 = *reinterpret_cast<const uint2*>(x_ptr + static_cast<size_t>(tb + 0u) * x_tok_stride + c4);
            const uint2 xu1 = *reinterpret_cast<const uint2*>(x_ptr + static_cast<size_t>(tb + 1u) * x_tok_stride + c4);
            const uint2 xu2 = *reinterpret_cast<const uint2*>(x_ptr + static_cast<size_t>(tb + 2u) * x_tok_stride + c4);
            const uint2 xu3 = *reinterpret_cast<const uint2*>(x_ptr + static_cast<size_t>(tb + 3u) * x_tok_stride + c4);

            float xf[4][4], cf[4][4];
            unpack_bf16x4(xu0, xf[0]);
            unpack_bf16x4(xu1, xf[1]);
            unpack_bf16x4(xu2, xf[2]);
            unpack_bf16x4(xu3, xf[3]);

            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float xv = xf[s][i];
                    const float acc = fmaf(r0[i], w0[i], fmaf(r1[i], w1[i], fmaf(r2[i], w2[i], xv * w3[i])));
                    cf[s][i] = __bfloat162float(__float2bfloat16_rn(fast_silu(acc)));
                    r0[i] = r1[i];
                    r1[i] = r2[i];
                    r2[i] = xv;
                }
            }

            if (h < 32u) {
                float sq0 = fmaf(cf[0][0], cf[0][0], fmaf(cf[0][1], cf[0][1], fmaf(cf[0][2], cf[0][2], cf[0][3] * cf[0][3])));
                float sq1 = fmaf(cf[1][0], cf[1][0], fmaf(cf[1][1], cf[1][1], fmaf(cf[1][2], cf[1][2], cf[1][3] * cf[1][3])));
                float sq2 = fmaf(cf[2][0], cf[2][0], fmaf(cf[2][1], cf[2][1], fmaf(cf[2][2], cf[2][2], cf[2][3] * cf[2][3])));
                float sq3 = fmaf(cf[3][0], cf[3][0], fmaf(cf[3][1], cf[3][1], fmaf(cf[3][2], cf[3][2], cf[3][3] * cf[3][3])));
                #pragma unroll
                for (int mask = 16; mask > 0; mask >>= 1) {
                    sq0 += __shfl_xor_sync(0xffffffffu, sq0, mask);
                    sq1 += __shfl_xor_sync(0xffffffffu, sq1, mask);
                    sq2 += __shfl_xor_sync(0xffffffffu, sq2, mask);
                    sq3 += __shfl_xor_sync(0xffffffffu, sq3, mask);
                }
                const float inv[4] = {
                    ptx_rsqrt(sq0 + 1e-6f),
                    ptx_rsqrt(sq1 + 1e-6f),
                    ptx_rsqrt(sq2 + 1e-6f),
                    ptx_rsqrt(sq3 + 1e-6f),
                };
                __nv_bfloat16* dst_base = (h < 16u)
                    ? (q_out_ptr + (h << 7) + col4)
                    : (k_out_ptr + ((h - 16u) << 7) + col4);
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    float qk_f[4] = {
                        cf[s][0] * inv[s], cf[s][1] * inv[s], cf[s][2] * inv[s], cf[s][3] * inv[s]
                    };
                    *reinterpret_cast<uint2*>(dst_base + static_cast<size_t>(tb + s) * 2048ULL) = pack_bf16x4(qk_f);
                }
            } else {
                const uint32_t hv = h - 32u;
                __nv_bfloat16* v_base = v_out_ptr + (hv << 7) + col4;
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    *reinterpret_cast<uint2*>(v_base + static_cast<size_t>(tb + s) * 6144ULL) = pack_bf16x4(cf[s]);
                }
            }
        }
    } else {
        for (uint32_t t = t_start; t < t_end; ++t) {
            __nv_bfloat16 xb[4];
            load_bf16_c4(x_ptr + static_cast<size_t>(t) * x_tok_stride + c4, xb);
            float cf[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float xf = __bfloat162float(xb[i]);
                const float acc = fmaf(r0[i], w0[i], fmaf(r1[i], w1[i], fmaf(r2[i], w2[i], xf * w3[i])));
                cf[i] = __bfloat162float(__float2bfloat16_rn(fast_silu(acc)));
                r0[i] = r1[i];
                r1[i] = r2[i];
                r2[i] = xf;
            }

            if (h < 32u) {
                float sq = fmaf(cf[0], cf[0], fmaf(cf[1], cf[1], fmaf(cf[2], cf[2], cf[3] * cf[3])));
                sq = warp_reduce_sum(sq);
                const float inv_l2 = ptx_rsqrt(sq + 1e-6f);
                float qk_f[4] = {cf[0] * inv_l2, cf[1] * inv_l2, cf[2] * inv_l2, cf[3] * inv_l2};
                if (h < 16u) {
                    *reinterpret_cast<uint2*>(
                        q_out_ptr + static_cast<size_t>(t) * 2048ULL + (h << 7) + col4
                    ) = pack_bf16x4(qk_f);
                } else {
                    const uint32_t kh = h - 16u;
                    *reinterpret_cast<uint2*>(
                        k_out_ptr + static_cast<size_t>(t) * 2048ULL + (kh << 7) + col4
                    ) = pack_bf16x4(qk_f);
                }
            } else {
                const uint32_t hv = h - 32u;
                *reinterpret_cast<uint2*>(
                    v_out_ptr + static_cast<size_t>(t) * 6144ULL + (hv << 7) + col4
                ) = pack_bf16x4(cf);
            }
        }
    }

    if (local_chunk == 0u && valid_state_slot) {
        __nv_bfloat16 nb0[4], nb1[4], nb2[4];
        if (seq_len == 1u) {
            load_bf16_c4(x_ptr + static_cast<size_t>(seq_start) * x_tok_stride + c4, nb2);
            #pragma unroll
            for (int i = 0; i < 4; ++i) { nb0[i] = init_b1[i]; nb1[i] = init_b2[i]; }
        } else if (seq_len == 2u) {
            load_bf16_c4(x_ptr + static_cast<size_t>(seq_start) * x_tok_stride + c4, nb1);
            load_bf16_c4(x_ptr + static_cast<size_t>(seq_start + 1u) * x_tok_stride + c4, nb2);
            #pragma unroll
            for (int i = 0; i < 4; ++i) { nb0[i] = init_b2[i]; }
        } else {
            load_bf16_c4(x_ptr + static_cast<size_t>(seq_end - 3u) * x_tok_stride + c4, nb0);
            load_bf16_c4(x_ptr + static_cast<size_t>(seq_end - 2u) * x_tok_stride + c4, nb1);
            load_bf16_c4(x_ptr + static_cast<size_t>(seq_end - 1u) * x_tok_stride + c4, nb2);
        }
        store_conv_state_c4(
            conv_state_ptr + static_cast<size_t>(slot) * conv_slot_stride,
            c4, conv_dim_stride, conv_tap_stride,
            nb0, nb1, nb2
        );
    }
}

extern "C" __global__ __launch_bounds__(128, 4)
void qwen38_gdn_prefill_post_conv_prep(
    const __nv_bfloat16* __restrict__ conv_out_ptr,
    const __nv_bfloat16* __restrict__ a_ptr,
    const __nv_bfloat16* __restrict__ b_ptr,
    const float* __restrict__ A_log_ptr,
    const void* __restrict__ dt_bias_raw,
    __nv_bfloat16* __restrict__ q_out_ptr,
    __nv_bfloat16* __restrict__ k_out_ptr,
    __nv_bfloat16* __restrict__ v_out_ptr,
    float* __restrict__ g_out_ptr,
    float* __restrict__ beta_out_ptr,
    uint64_t x_tok_stride,
    uint64_t a_tok_stride,
    uint64_t b_tok_stride,
    uint32_t total_tokens,
    uint32_t apply_l2norm,
    uint32_t dt_is_f32,
    uint32_t output_g_exp,
    float beta_scale
) {
    using namespace theoric_qwen38;
    using namespace theoric_qwen38_prefill;

    // 64 groups: 0..15 process paired Q[h] & K[h]; 16..63 process V[hv] + gating. 4 warps/CTA -> grid.x = 16
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t grp = blockIdx.x * 4u + warp_id;
    if (grp >= 64u) return;

    const uint32_t t_start = blockIdx.y * 8u;
    if (t_start >= total_tokens) return;
    const uint32_t t_end = (t_start + 8u < total_tokens) ? (t_start + 8u) : total_tokens;
    const uint32_t chunk_len = t_end - t_start;
    const uint32_t col4 = lane << 2;

    if (grp < 16u) {
        const uint32_t q_off = (grp << 7) + col4;
        const uint32_t k_off = 2048u + q_off;
        const bool aligned_conv =
            ((reinterpret_cast<uintptr_t>(conv_out_ptr) & 7ULL) == 0ULL) && ((x_tok_stride & 3ULL) == 0ULL);
        if (chunk_len == 8u && aligned_conv) {
            #pragma unroll
            for (uint32_t base = 0u; base < 8u; base += 4u) {
                const uint32_t tb = t_start + base;
                const uint2 qu0 = *reinterpret_cast<const uint2*>(conv_out_ptr + static_cast<size_t>(tb + 0u) * x_tok_stride + q_off);
                const uint2 ku0 = *reinterpret_cast<const uint2*>(conv_out_ptr + static_cast<size_t>(tb + 0u) * x_tok_stride + k_off);
                const uint2 qu1 = *reinterpret_cast<const uint2*>(conv_out_ptr + static_cast<size_t>(tb + 1u) * x_tok_stride + q_off);
                const uint2 ku1 = *reinterpret_cast<const uint2*>(conv_out_ptr + static_cast<size_t>(tb + 1u) * x_tok_stride + k_off);
                const uint2 qu2 = *reinterpret_cast<const uint2*>(conv_out_ptr + static_cast<size_t>(tb + 2u) * x_tok_stride + q_off);
                const uint2 ku2 = *reinterpret_cast<const uint2*>(conv_out_ptr + static_cast<size_t>(tb + 2u) * x_tok_stride + k_off);
                const uint2 qu3 = *reinterpret_cast<const uint2*>(conv_out_ptr + static_cast<size_t>(tb + 3u) * x_tok_stride + q_off);
                const uint2 ku3 = *reinterpret_cast<const uint2*>(conv_out_ptr + static_cast<size_t>(tb + 3u) * x_tok_stride + k_off);

                float qf[4][4], kf[4][4];
                unpack_bf16x4(qu0, qf[0]); unpack_bf16x4(ku0, kf[0]);
                unpack_bf16x4(qu1, qf[1]); unpack_bf16x4(ku1, kf[1]);
                unpack_bf16x4(qu2, qf[2]); unpack_bf16x4(ku2, kf[2]);
                unpack_bf16x4(qu3, qf[3]); unpack_bf16x4(ku3, kf[3]);

                if (apply_l2norm) {
                    float qsq[4], ksq[4];
                    #pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        qsq[s] = fmaf(qf[s][0], qf[s][0], fmaf(qf[s][1], qf[s][1], fmaf(qf[s][2], qf[s][2], qf[s][3] * qf[s][3])));
                        ksq[s] = fmaf(kf[s][0], kf[s][0], fmaf(kf[s][1], kf[s][1], fmaf(kf[s][2], kf[s][2], kf[s][3] * kf[s][3])));
                    }
                    #pragma unroll
                    for (int mask = 16; mask > 0; mask >>= 1) {
                        #pragma unroll
                        for (int s = 0; s < 4; ++s) {
                            qsq[s] += __shfl_xor_sync(0xffffffffu, qsq[s], mask);
                            ksq[s] += __shfl_xor_sync(0xffffffffu, ksq[s], mask);
                        }
                    }
                    #pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        const float inv_q = ptx_rsqrt(qsq[s] + 1e-6f);
                        const float inv_k = ptx_rsqrt(ksq[s] + 1e-6f);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) { qf[s][i] *= inv_q; kf[s][i] *= inv_k; }
                    }
                }
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    *reinterpret_cast<uint2*>(q_out_ptr + static_cast<size_t>(tb + s) * 2048ULL + q_off) = pack_bf16x4(qf[s]);
                    *reinterpret_cast<uint2*>(k_out_ptr + static_cast<size_t>(tb + s) * 2048ULL + q_off) = pack_bf16x4(kf[s]);
                }
            }
        } else {
            for (uint32_t t = t_start; t < t_end; ++t) {
                __nv_bfloat16 qb[4], kb[4];
                load_bf16_c4(conv_out_ptr + static_cast<size_t>(t) * x_tok_stride + q_off, qb);
                load_bf16_c4(conv_out_ptr + static_cast<size_t>(t) * x_tok_stride + k_off, kb);
                float qf[4] = {__bfloat162float(qb[0]), __bfloat162float(qb[1]), __bfloat162float(qb[2]), __bfloat162float(qb[3])};
                float kf[4] = {__bfloat162float(kb[0]), __bfloat162float(kb[1]), __bfloat162float(kb[2]), __bfloat162float(kb[3])};
                if (apply_l2norm) {
                    float q_sq = fmaf(qf[0], qf[0], fmaf(qf[1], qf[1], fmaf(qf[2], qf[2], qf[3] * qf[3])));
                    float k_sq = fmaf(kf[0], kf[0], fmaf(kf[1], kf[1], fmaf(kf[2], kf[2], kf[3] * kf[3])));
                    #pragma unroll
                    for (int mask = 16; mask > 0; mask >>= 1) {
                        q_sq += __shfl_xor_sync(0xffffffffu, q_sq, mask);
                        k_sq += __shfl_xor_sync(0xffffffffu, k_sq, mask);
                    }
                    const float inv_q = ptx_rsqrt(q_sq + 1e-6f);
                    const float inv_k = ptx_rsqrt(k_sq + 1e-6f);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) { qf[i] *= inv_q; kf[i] *= inv_k; }
                }
                *reinterpret_cast<uint2*>(q_out_ptr + static_cast<size_t>(t) * 2048ULL + q_off) = pack_bf16x4(qf);
                *reinterpret_cast<uint2*>(k_out_ptr + static_cast<size_t>(t) * 2048ULL + q_off) = pack_bf16x4(kf);
            }
        }
    } else {
        const uint32_t hv = grp - 16u;
        const uint32_t v_in_off = 4096u + (hv << 7) + col4;
        const uint32_t v_out_off = (hv << 7) + col4;
        if (lane < chunk_len) {
            const uint32_t tg = t_start + lane;
            const float neg_A = -fast_exp_f32(A_log_ptr[hv]);
            const float dt_b = dt_is_f32
                ? reinterpret_cast<const float*>(dt_bias_raw)[hv]
                : __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(dt_bias_raw)[hv]);
            const float xg = __bfloat162float(a_ptr[static_cast<size_t>(tg) * a_tok_stride + hv]) + dt_b;
            float gv = neg_A * fast_softplus_f32(xg);
            if (output_g_exp) gv = fast_exp_f32(gv);
            const float bv = beta_scale * fast_sigmoid_exact(
                __bfloat162float(b_ptr[static_cast<size_t>(tg) * b_tok_stride + hv])
            );
            const size_t gb_off = static_cast<size_t>(tg) * 48ULL + hv;
            g_out_ptr[gb_off] = gv;
            beta_out_ptr[gb_off] = bv;
        }
        const bool aligned_conv =
            ((reinterpret_cast<uintptr_t>(conv_out_ptr) & 7ULL) == 0ULL) && ((x_tok_stride & 3ULL) == 0ULL);
        if (chunk_len == 8u && aligned_conv) {
            #pragma unroll
            for (uint32_t base = 0u; base < 8u; base += 4u) {
                const uint32_t tb = t_start + base;
                const uint2 vu0 = *reinterpret_cast<const uint2*>(conv_out_ptr + static_cast<size_t>(tb + 0u) * x_tok_stride + v_in_off);
                const uint2 vu1 = *reinterpret_cast<const uint2*>(conv_out_ptr + static_cast<size_t>(tb + 1u) * x_tok_stride + v_in_off);
                const uint2 vu2 = *reinterpret_cast<const uint2*>(conv_out_ptr + static_cast<size_t>(tb + 2u) * x_tok_stride + v_in_off);
                const uint2 vu3 = *reinterpret_cast<const uint2*>(conv_out_ptr + static_cast<size_t>(tb + 3u) * x_tok_stride + v_in_off);
                *reinterpret_cast<uint2*>(v_out_ptr + static_cast<size_t>(tb + 0u) * 6144ULL + v_out_off) = vu0;
                *reinterpret_cast<uint2*>(v_out_ptr + static_cast<size_t>(tb + 1u) * 6144ULL + v_out_off) = vu1;
                *reinterpret_cast<uint2*>(v_out_ptr + static_cast<size_t>(tb + 2u) * 6144ULL + v_out_off) = vu2;
                *reinterpret_cast<uint2*>(v_out_ptr + static_cast<size_t>(tb + 3u) * 6144ULL + v_out_off) = vu3;
            }
        } else {
            for (uint32_t t = t_start; t < t_end; ++t) {
                __nv_bfloat16 vb[4];
                load_bf16_c4(conv_out_ptr + static_cast<size_t>(t) * x_tok_stride + v_in_off, vb);
                uint2 vu;
                __nv_bfloat16* vp = reinterpret_cast<__nv_bfloat16*>(&vu);
                vp[0] = vb[0]; vp[1] = vb[1]; vp[2] = vb[2]; vp[3] = vb[3];
                *reinterpret_cast<uint2*>(v_out_ptr + static_cast<size_t>(t) * 6144ULL + v_out_off) = vu;
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(192, 4)
void qwen38_gdn_prefill_gating(
    const float* __restrict__ A_log_ptr,
    const __nv_bfloat16* __restrict__ a_ptr,
    const __nv_bfloat16* __restrict__ b_ptr,
    const void* __restrict__ dt_bias_raw,
    float* __restrict__ g_out_ptr,
    float* __restrict__ beta_out_ptr,
    uint64_t a_tok_stride,
    uint64_t b_tok_stride,
    uint32_t total_tokens,
    uint32_t dt_is_f32,
    uint32_t round_beta_bf16,
    float softplus_beta,
    float softplus_threshold
) {
    using namespace theoric_qwen38_prefill;
    // 192 threads = 6 warps = 4 tokens × 48 heads (100% active lanes, 16 tokens/CTA = 96x fewer CTAs vs SGLang)
    const uint32_t tid = threadIdx.x;
    const uint32_t tok_sub = tid / 48u;
    const uint32_t hv = tid - tok_sub * 48u;

    const float neg_A = -fast_exp_f32(A_log_ptr[hv]);
    const float dt_b = dt_is_f32
        ? reinterpret_cast<const float*>(dt_bias_raw)[hv]
        : __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(dt_bias_raw)[hv]);
    const float inv_sp_beta = (softplus_beta == 1.0f) ? 1.0f : (1.0f / softplus_beta);

    const uint32_t cta_t0 = blockIdx.x * 16u;
    #pragma unroll
    for (uint32_t step = 0u; step < 4u; ++step) {
        const uint32_t t = cta_t0 + step * 4u + tok_sub;
        if (t < total_tokens) {
            const float av = __bfloat162float(a_ptr[static_cast<size_t>(t) * a_tok_stride + hv]);
            const float bv_in = __bfloat162float(b_ptr[static_cast<size_t>(t) * b_tok_stride + hv]);
            const float x = av + dt_b;
            const float bx = softplus_beta * x;
            float sp;
            if (bx > softplus_threshold) {
                sp = x;
            } else {
                sp = inv_sp_beta * fast_softplus_f32(bx);
            }
            const float gv = neg_A * sp;
            float bv = fast_sigmoid_exact(bv_in);
            if (round_beta_bf16) bv = __bfloat162float(__float2bfloat16_rn(bv));
            const size_t out_off = static_cast<size_t>(t) * 48ULL + hv;
            g_out_ptr[out_off] = gv;
            beta_out_ptr[out_off] = bv;
        }
    }
}
