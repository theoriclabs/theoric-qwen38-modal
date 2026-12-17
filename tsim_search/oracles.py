"""Pure-Python (stdlib-only, zero GPU / PyTorch required) IEEE-754 FP32 & RNE-BF16
reference oracles and deterministic input builders for all 21 Qwen/Qwen3.8-27B
matrix-streaming, decode, and prefill kernel families (`48` shipped CUDA entrypoints):

  Matrix & Weight-Streaming Decode (v0.5.0):
    - `linear_bf16`                  — General BF16 GEMV / Skinny GEMM + optional residual (`l1_m1`, `l1_m4`, `w4r1`, `cpasync_hmma`, `warpk4`)
    - `mlp_gate_up_swiglu_bf16`      — Fused paired `MLP Gate + Up + SwiGLU` (`l1_m1`, `l1_m4`, `cpasync`, Persistent Zero-Fence `Stream-K`)

  Non-GEMM Decode (v0.2.0 / v0.3.0):
    - `rms_norm_0`                   — 1-input zero-centered `(1+w)` RMSNorm (`D=5120`)
    - `rms_norm_1`                   — 2-input residual add + `(1+w)` RMSNorm (`D=5120`, out-of-place & in-place)
    - `rms_norm_3`                   — 3-input residual add + live residual out + `(1+w)` RMSNorm (`D=5120`)
    - `gated_delta_rule`             — `16K/48V` (`3:1` GVA) Gated DeltaNet FP32 state recurrence (`D=128`)
    - `causal_conv1d`                — `D=10240, K=4` decode causal depthwise conv1d state update (`SD` & `DS`) + SiLU
    - `rmsnorm_gated_silu`           — `48x128` RMSNormGated x strided `SiLU(Z)` (decode & prefill)
    - `gdn_fused_superkernel`        — 4-into-1 `packed_ba + GDN FP32 recurrence + RMSNormGated + SiLU(Z)`
    - `qk_rmsnorm_mrope_gate`        — `24Q+4K` `(1+w)` RMSNorm + partial MRoPE `[11,11,10]` + gate split
    - `qkv_rmsnorm_mrope_kvcache`    — 32 warps/tok fused QKV RMSNorm + MRoPE + gate + paged KV-cache write
    - `paged_gqa_decode`             — `6:1` GQA (`24Q/4KV, D=256`) paged decode + atomic Split-KV + sigmoid gate
    - `sliced_swiglu`                — `[N, 34816] -> [N, 17408]` slice + `SiLU(gate) * up` (decode & prefill)
    - `attn_sigmoid_gate`            — `D=6144` `attn_out * sigmoid(gate)` (decode & prefill)

  Prefill (v0.4.0):
    - `causal_conv1d_prefill`        — Varlen ragged prefill causal depthwise conv1d + race-free `DS`/`SD` state + SiLU
    - `gdn_prefill_fused_conv_prep`  — 2-into-1 prefill causal conv1d + SiLU + L2Norm(Q,K) + V split + FP32 gating
    - `gdn_prefill_post_conv_prep`   — Prefill post-conv L2Norm(Q,K) + V split + FP32 softplus/sigmoid gating
    - `gdn_prefill_gating`           — 100%-active-lane 48-head GDN prefill FP32 gating (96x fewer CTAs)
"""
from __future__ import annotations

import hashlib
import math
import struct
from typing import Any

try:
    import numpy as _np  # Optional accelerator for large matrix oracles; never required
except Exception:
    _np = None


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def f32_bits(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", val))[0]


def f32_round(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def f32_to_bf16_bits(x: float) -> int:
    (w,) = struct.unpack("<I", struct.pack("<f", x))
    if (w & 0x7FFFFFFF) > 0x7F800000:
        return 0x7FC0
    return ((w + 0x7FFF + ((w >> 16) & 1)) >> 16) & 0xFFFF


def bf16_bits_to_f32(w: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (w & 0xFFFF) << 16))[0]


def bf16_round(x: float) -> float:
    return bf16_bits_to_f32(f32_to_bf16_bits(x))


def pack_bf16(xs: list[float]) -> bytes:
    return struct.pack(f"<{len(xs)}H", *(f32_to_bf16_bits(x) for x in xs))


def unpack_bf16(raw: bytes) -> list[float]:
    return [bf16_bits_to_f32(w) for (w,) in struct.iter_unpack("<H", raw)]


def pack_f32(xs: list[float]) -> bytes:
    return struct.pack(f"<{len(xs)}f", *xs)


def unpack_f32(raw: bytes) -> list[float]:
    return [v for (v,) in struct.iter_unpack("<f", raw)]


def make_qnan_bf16_bytes(num_elems: int) -> bytes:
    """Poison output buffers with BF16 qNaN (`0x7FC0`) so untouched elements fail loudly."""
    return struct.pack("<H", 0x7FC0) * num_elems


def make_qnan_fp32_bytes(num_floats: int) -> bytes:
    """Poison Stream-K partial workspaces with FP32 qNaN (`0x7FC00000`) to prove zero stale reads."""
    return struct.pack("<I", 0x7FC00000) * num_floats


def count_nan_bf16(raw: bytes) -> int:
    """Return the count of NaN BF16 elements (`(bits & 0x7FFF) > 0x7F80`)."""
    return sum(1 for (w,) in struct.iter_unpack("<H", raw) if (w & 0x7FFF) > 0x7F80)


def det_uniform_bf16(seed: int, n: int, lo: float, hi: float) -> bytes:
    out = bytearray(2 * n)
    span = hi - lo
    state = (seed * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
    for i in range(n):
        state = (state * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        u = ((state >> 32) & 0xFFFFFFFF) / 4294967296.0
        w = f32_to_bf16_bits(lo + span * u)
        out[2 * i] = w & 0xFF
        out[2 * i + 1] = (w >> 8) & 0xFF
    return bytes(out)


def det_uniform_f32(seed: int, n: int, lo: float, hi: float) -> bytes:
    span = hi - lo
    state = (seed * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
    vals = [0.0] * n
    for i in range(n):
        state = (state * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        u = ((state >> 32) & 0xFFFFFFFF) / 4294967296.0
        vals[i] = lo + span * u
    return struct.pack(f"<{n}f", *vals)


def silu_f32(x: float) -> float:
    return x / (1.0 + math.exp(-x))


def sigmoid_f32(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


# ---------------------------------------------------------------------------
# Matrix & Weight-Streaming Reference Oracles (v0.5.0)
# ---------------------------------------------------------------------------

def oracle_linear_bf16(
    x_raw: bytes,
    w_raw: bytes,
    res_raw: bytes | None,
    M: int,
    N: int,
    K: int,
    has_residual: bool = False,
) -> dict[str, bytes]:
    """IEEE-754 FP32 reference for `Y[M, N] = X[M, K] @ W[N, K]^T (+ RES[M, N])` rounded to BF16."""
    if _np is not None:
        x_np = (_np.frombuffer(x_raw, dtype=_np.uint16).astype(_np.uint32) << 16).view(_np.float32).reshape(M, K)
        w_np = (_np.frombuffer(w_raw, dtype=_np.uint16).astype(_np.uint32) << 16).view(_np.float32).reshape(N, K)
        y_np = _np.matmul(x_np, w_np.T, dtype=_np.float32)
        if has_residual and res_raw is not None:
            r_np = (_np.frombuffer(res_raw, dtype=_np.uint16).astype(_np.uint32) << 16).view(_np.float32).reshape(M, N)
            y_np = y_np + r_np
        u32 = _np.ascontiguousarray(y_np, dtype=_np.float32).view(_np.uint32)
        r16 = ((u32 + 0x7FFF + ((u32 >> 16) & 1)) >> 16).astype(_np.uint16)
        return {"Y": r16.tobytes()}

    x = unpack_bf16(x_raw)
    w = unpack_bf16(w_raw)
    res = unpack_bf16(res_raw) if (has_residual and res_raw is not None) else None
    out = [0.0] * (M * N)
    for m in range(M):
        x_row = x[m * K : (m + 1) * K]
        for n in range(N):
            w_row = w[n * K : (n + 1) * K]
            acc = math.fsum(a * b for a, b in zip(x_row, w_row))
            if res is not None:
                acc += res[m * N + n]
            out[m * N + n] = acc
    return {"Y": pack_bf16(out)}


def oracle_mlp_gate_up_swiglu_bf16(
    x_raw: bytes,
    w_raw: bytes,
    M: int,
    N_half: int,
    K: int,
) -> dict[str, bytes]:
    """IEEE-754 FP32 reference for paired `MLP Gate + Up + SwiGLU`:
    `GU = X[M, K] @ W[2*N_half, K]^T`, `Y = SiLU(bf16(GU[:, :N_half])) * bf16(GU[:, N_half:])`.
    """
    if _np is not None:
        x_np = (_np.frombuffer(x_raw, dtype=_np.uint16).astype(_np.uint32) << 16).view(_np.float32).reshape(M, K)
        w_np = (_np.frombuffer(w_raw, dtype=_np.uint16).astype(_np.uint32) << 16).view(_np.float32).reshape(2 * N_half, K)
        gu_np = _np.matmul(x_np, w_np.T, dtype=_np.float32)

        def _bf16_round_np(arr: Any) -> Any:
            u32 = _np.ascontiguousarray(arr, dtype=_np.float32).view(_np.uint32)
            r16 = ((u32 + 0x7FFF + ((u32 >> 16) & 1)) >> 16).astype(_np.uint32)
            return (r16 << 16).view(_np.float32)

        gate = _bf16_round_np(gu_np[:, :N_half])
        up = _bf16_round_np(gu_np[:, N_half:])
        y_np = (gate / (1.0 + _np.exp(-gate, dtype=_np.float32))) * up
        u32 = _np.ascontiguousarray(y_np, dtype=_np.float32).view(_np.uint32)
        r16 = ((u32 + 0x7FFF + ((u32 >> 16) & 1)) >> 16).astype(_np.uint16)
        return {"Y": r16.tobytes()}

    x = unpack_bf16(x_raw)
    w = unpack_bf16(w_raw)
    out = [0.0] * (M * N_half)
    for m in range(M):
        x_row = x[m * K : (m + 1) * K]
        for n in range(N_half):
            wg = w[n * K : (n + 1) * K]
            wu = w[(N_half + n) * K : (N_half + n + 1) * K]
            g = bf16_round(math.fsum(a * b for a, b in zip(x_row, wg)))
            u = bf16_round(math.fsum(a * b for a, b in zip(x_row, wu)))
            out[m * N_half + n] = silu_f32(g) * u
    return {"Y": pack_bf16(out)}


# ---------------------------------------------------------------------------
# Non-GEMM Decode & Prefill Reference Oracles
# ---------------------------------------------------------------------------

def oracle_rms_norm_0(in_x_raw: bytes, w_raw: bytes, batch_b: int, eps: float = 1e-6) -> dict[str, bytes]:
    xs = unpack_bf16(in_x_raw)
    w = unpack_bf16(w_raw)
    d = 5120
    out = [0.0] * (batch_b * d)
    for b in range(batch_b):
        base = b * d
        row = xs[base : base + d]
        inv_rms = 1.0 / math.sqrt(sum(x * x for x in row) / float(d) + eps)
        for i in range(d):
            out[base + i] = row[i] * inv_rms * (1.0 + w[i])
    return {"out_y": pack_bf16(out)}


def oracle_rms_norm_1(in0_raw: bytes, in1_raw: bytes, w_raw: bytes, batch_b: int) -> dict[str, bytes]:
    in0 = unpack_bf16(in0_raw)
    in1 = unpack_bf16(in1_raw)
    w = unpack_bf16(w_raw)
    d = 5120
    out = [0.0] * (batch_b * d)
    for b in range(batch_b):
        base = b * d
        xs = [f32_round(in0[base + i] + in1[base + i]) for i in range(d)]
        inv_rms = 1.0 / math.sqrt(sum(x * x for x in xs) / float(d) + 1e-6)
        for i in range(d):
            out[base + i] = xs[i] * inv_rms * (1.0 + w[i])
    return {"out": pack_bf16(out)}


def oracle_rms_norm_1_inplace(
    x_raw: bytes, residual_raw: bytes, w_raw: bytes, batch_b: int, eps: float = 1e-6
) -> dict[str, bytes]:
    x_in = unpack_bf16(x_raw)
    r_in = unpack_bf16(residual_raw)
    w = unpack_bf16(w_raw)
    d = 5120
    res_out = [0.0] * (batch_b * d)
    x_out = [0.0] * (batch_b * d)
    for b in range(batch_b):
        base = b * d
        xs = [f32_round(x_in[base + i] + r_in[base + i]) for i in range(d)]
        inv_rms = 1.0 / math.sqrt(sum(v * v for v in xs) / float(d) + eps)
        for i in range(d):
            res_out[base + i] = xs[i]
            x_out[base + i] = xs[i] * inv_rms * (1.0 + w[i])
    return {"x_inout": pack_bf16(x_out), "residual_inout": pack_bf16(res_out)}


def oracle_rms_norm_3(
    in0_raw: bytes, in1_raw: bytes, in2_raw: bytes, w_raw: bytes, batch_b: int
) -> dict[str, bytes]:
    in0 = unpack_bf16(in0_raw)
    in1 = unpack_bf16(in1_raw)
    in2 = unpack_bf16(in2_raw)
    w = unpack_bf16(w_raw)
    d = 5120
    out_u = [0.0] * (batch_b * d)
    out_y = [0.0] * (batch_b * d)
    for b in range(batch_b):
        base = b * d
        us = [f32_round(f32_round(in1[base + i] + in2[base + i]) + in0[base + i]) for i in range(d)]
        inv_rms = 1.0 / math.sqrt(sum(u * u for u in us) / float(d) + 1e-6)
        for i in range(d):
            out_u[base + i] = us[i]
            out_y[base + i] = us[i] * inv_rms * (1.0 + w[i])
    return {"out_u": pack_bf16(out_u), "out_y": pack_bf16(out_y)}


def oracle_gated_delta_rule(
    mixed_qkv_raw: bytes,
    a_raw: bytes,
    b_raw: bytes,
    A_log_raw: bytes,
    dt_bias_raw: bytes,
    h0_raw: bytes,
    slots_raw: bytes,
    batch_b: int,
    scale: float,
    qkv_tok_stride: int = 16384,
    state_slot_stride: int = 786432,
) -> dict[str, bytes]:
    qkv = unpack_bf16(mixed_qkv_raw)
    a = unpack_bf16(a_raw)
    b = unpack_bf16(b_raw)
    A_log = unpack_f32(A_log_raw)
    dt_bias = unpack_bf16(dt_bias_raw)
    ht = list(unpack_f32(h0_raw))
    slots = [s for (s,) in struct.iter_unpack("<i", slots_raw)]
    o = [0.0] * (batch_b * 48 * 128)

    for b_idx in range(batch_b):
        slot = slots[b_idx]
        if slot < 1:
            continue
        qkv_base = b_idx * qkv_tok_stride
        qn_heads = []
        kn_heads = []
        for hk in range(16):
            q_vec = qkv[qkv_base + hk * 128 : qkv_base + (hk + 1) * 128]
            k_vec = qkv[qkv_base + 2048 + hk * 128 : qkv_base + 2048 + (hk + 1) * 128]
            inv_q = scale / math.sqrt(sum(v * v for v in q_vec) + 1e-6)
            inv_k = 1.0 / math.sqrt(sum(v * v for v in k_vec) + 1e-6)
            qn_heads.append([v * inv_q for v in q_vec])
            kn_heads.append([v * inv_k for v in k_vec])

        slot_base = slot * state_slot_stride
        for hv in range(48):
            hk = hv // 3
            qn = qn_heads[hk]
            kn = kn_heads[hk]
            v_vec = qkv[qkv_base + 4096 + hv * 128 : qkv_base + 4096 + (hv + 1) * 128]
            x = a[b_idx * 48 + hv] + dt_bias[hv]
            sp = math.log1p(math.exp(x)) if x <= 20.0 else x
            g = math.exp(-math.exp(A_log[hv]) * sp)
            beta = sigmoid_f32(b[b_idx * 48 + hv])
            head_base = slot_base + hv * 16384
            out_base = (b_idx * 48 + hv) * 128

            for vr in range(128):
                row_off = head_base + vr * 128
                dot_hk = 0.0
                for kc in range(128):
                    dot_hk += (g * ht[row_off + kc]) * kn[kc]
                delta = beta * (v_vec[vr] - dot_hk)
                acc_o = 0.0
                for kc in range(128):
                    h_new = g * ht[row_off + kc] + kn[kc] * delta
                    ht[row_off + kc] = h_new
                    acc_o += h_new * qn[kc]
                o[out_base + vr] = acc_o

    return {"o": pack_bf16(o), "ht": pack_f32(ht)}


def oracle_causal_conv1d(
    x_raw: bytes,
    w_raw: bytes,
    conv_state_raw: bytes,
    slots_raw: bytes,
    o_init_raw: bytes,
    batch_b: int,
    x_tok_stride: int = 16384,
    o_tok_stride: int = 16384,
    conv_slot_stride: int = 30720,
    conv_dim_stride: int = 1,
    conv_tap_stride: int = 10240,
    min_valid_slot: int = 1,
) -> dict[str, bytes]:
    """Decode causal depthwise conv1d + SiLU supporting both `SD` (`dim=1, tap=10240`) and `DS` (`dim=3, tap=1`)."""
    x = unpack_bf16(x_raw)
    w = unpack_bf16(w_raw)
    cs = list(unpack_bf16(conv_state_raw))
    slots = [s for (s,) in struct.iter_unpack("<i", slots_raw)]
    o = list(unpack_bf16(o_init_raw))
    d = 10240

    for b_idx in range(batch_b):
        slot = slots[b_idx]
        if slot < min_valid_slot:
            continue
        s_base = slot * conv_slot_stride
        x_base = b_idx * x_tok_stride
        o_base = b_idx * o_tok_stride
        for c in range(d):
            cb = s_base + c * conv_dim_stride
            t0 = cs[cb]
            t1 = cs[cb + conv_tap_stride]
            t2 = cs[cb + 2 * conv_tap_stride]
            xn = x[x_base + c]
            cs[cb] = t1
            cs[cb + conv_tap_stride] = t2
            cs[cb + 2 * conv_tap_stride] = xn
            wb = c * 4
            acc = (
                bf16_round(t0 * w[wb])
                + bf16_round(t1 * w[wb + 1])
                + bf16_round(t2 * w[wb + 2])
                + bf16_round(xn * w[wb + 3])
            )
            o[o_base + c] = silu_f32(acc)

    return {"o": pack_bf16(o), "conv_state": pack_bf16(cs)}


def oracle_rmsnorm_gated_silu(
    in_o_raw: bytes, w_raw: bytes, in_z_raw: bytes, batch_b: int, z_tok_stride: int = 16384
) -> dict[str, bytes]:
    in_o = unpack_bf16(in_o_raw)
    w = unpack_bf16(w_raw)
    in_z = unpack_bf16(in_z_raw)
    out = [0.0] * (batch_b * 48 * 128)
    for b_idx in range(batch_b):
        for hv in range(48):
            o_base = (b_idx * 48 + hv) * 128
            z_base = b_idx * z_tok_stride + hv * 128
            xs = in_o[o_base : o_base + 128]
            inv_rms = 1.0 / math.sqrt(sum(v * v for v in xs) / 128.0 + 1e-6)
            for i in range(128):
                out[o_base + i] = (xs[i] * inv_rms * w[i]) * silu_f32(in_z[z_base + i])
    return {"out": pack_bf16(out)}


def oracle_gdn_fused_superkernel(
    mixed_qkv_raw: bytes,
    z_raw: bytes,
    packed_ba_raw: bytes,
    A_log_raw: bytes,
    dt_bias_raw: bytes,
    w_norm_raw: bytes,
    h0_raw: bytes,
    slots_raw: bytes,
    batch_b: int,
    scale: float,
    qkv_tok_stride: int = 16384,
    z_tok_stride: int = 6144,
    state_slot_stride: int = 786432,
) -> dict[str, bytes]:
    ba = unpack_bf16(packed_ba_raw)
    b_list: list[float] = []
    a_list: list[float] = []
    for t in range(batch_b):
        b_list.extend(ba[t * 96 : t * 96 + 48])
        a_list.extend(ba[t * 96 + 48 : t * 96 + 96])
    gdn = oracle_gated_delta_rule(
        mixed_qkv_raw,
        pack_bf16(a_list),
        pack_bf16(b_list),
        A_log_raw,
        dt_bias_raw,
        h0_raw,
        slots_raw,
        batch_b,
        scale,
        qkv_tok_stride=qkv_tok_stride,
        state_slot_stride=state_slot_stride,
    )
    normed = oracle_rmsnorm_gated_silu(gdn["o"], w_norm_raw, z_raw, batch_b, z_tok_stride=z_tok_stride)
    return {"out": normed["out"], "ht": gdn["ht"]}


def oracle_qk_rmsnorm_mrope_gate(
    q_gate_raw: bytes,
    k_in_raw: bytes,
    wq_raw: bytes,
    wk_raw: bytes,
    cos_sin_raw: bytes,
    positions_raw: bytes,
    batch_b: int,
    pos_stride_m: int = 64,
    qg_stride: int = 12288,
    k_in_stride: int = 1024,
) -> dict[str, bytes]:
    qg = unpack_bf16(q_gate_raw)
    ki = unpack_bf16(k_in_raw)
    wq = unpack_bf16(wq_raw)
    wk = unpack_bf16(wk_raw)
    cs = unpack_bf16(cos_sin_raw)
    pos = [p for (p,) in struct.iter_unpack("<q", positions_raw)]

    q_out = [0.0] * (batch_b * 6144)
    k_out = [0.0] * (batch_b * 1024)
    gate_out = [0.0] * (batch_b * 6144)

    for b_idx in range(batch_b):
        pos0 = pos[0 * pos_stride_m + b_idx]
        pos1 = pos[1 * pos_stride_m + b_idx]
        pos2 = pos[2 * pos_stride_m + b_idx]
        for h in range(28):
            if h < 24:
                in_base = b_idx * qg_stride + h * 512
                vec = qg[in_base : in_base + 256]
                gate = qg[in_base + 256 : in_base + 512]
                gate_out[b_idx * 6144 + h * 256 : b_idx * 6144 + (h + 1) * 256] = gate
                w = wq
            else:
                kh = h - 24
                in_base = b_idx * k_in_stride + kh * 256
                vec = ki[in_base : in_base + 256]
                w = wk

            inv_rms = 1.0 / math.sqrt(sum(v * v for v in vec) / 256.0 + 1e-6)
            normed = [v * inv_rms * (1.0 + w[i]) for i, v in enumerate(vec)]
            out_head = list(normed)
            for i in range(32):
                if i % 3 == 1:
                    p = pos1
                elif (i % 3 == 2) and (i < 30):
                    p = pos2
                else:
                    p = pos0
                c = cs[p * 64 + i]
                s = cs[p * 64 + 32 + i]
                x0 = bf16_round(normed[i])
                x1 = bf16_round(normed[i + 32])
                out_head[i] = x0 * c - x1 * s
                out_head[i + 32] = x1 * c + x0 * s

            if h < 24:
                q_out[b_idx * 6144 + h * 256 : b_idx * 6144 + (h + 1) * 256] = out_head
            else:
                kh = h - 24
                k_out[b_idx * 1024 + kh * 256 : b_idx * 1024 + (kh + 1) * 256] = out_head

    return {"q_out": pack_bf16(q_out), "k_out": pack_bf16(k_out), "gate_out": pack_bf16(gate_out)}


def oracle_qkv_rmsnorm_mrope_kvcache(
    q_gate_raw: bytes,
    k_in_raw: bytes,
    v_in_raw: bytes,
    k_cache_init: bytes,
    v_cache_init: bytes,
    wq_raw: bytes,
    wk_raw: bytes,
    cos_sin_raw: bytes,
    positions_raw: bytes,
    slot_mapping_raw: bytes,
    batch_b: int,
    block_size: int = 16,
    pos_stride_m: int = 64,
    include_k_out: bool = False,
) -> dict[str, bytes]:
    qk = oracle_qk_rmsnorm_mrope_gate(
        q_gate_raw,
        k_in_raw,
        wq_raw,
        wk_raw,
        cos_sin_raw,
        positions_raw,
        batch_b,
        pos_stride_m=pos_stride_m,
        qg_stride=12288,
        k_in_stride=1024,
    )
    k_cache_exp = bytearray(k_cache_init)
    v_cache_exp = bytearray(v_cache_init)
    slots = [s for (s,) in struct.iter_unpack("<q", slot_mapping_raw)]
    kv_slot_stride = 4 * 256
    kv_block_stride = block_size * kv_slot_stride
    num_slots = len(k_cache_init) // (2 * kv_slot_stride)
    k_out_raw = qk["k_out"]

    for b_idx, slot in enumerate(slots):
        if slot < 0 or slot >= num_slots:
            continue
        blk_idx = slot // block_size
        blk_off = slot - blk_idx * block_size
        dst_byte = 2 * (blk_idx * kv_block_stride + blk_off * kv_slot_stride)
        k_cache_exp[dst_byte : dst_byte + 2048] = k_out_raw[2 * (b_idx * 1024) : 2 * ((b_idx + 1) * 1024)]
        v_cache_exp[dst_byte : dst_byte + 2048] = v_in_raw[2 * (b_idx * 1024) : 2 * ((b_idx + 1) * 1024)]

    res = {
        "q_out": qk["q_out"],
        "gate_out": qk["gate_out"],
        "k_cache": bytes(k_cache_exp),
        "v_cache": bytes(v_cache_exp),
    }
    if include_k_out:
        res["k_out"] = k_out_raw
    return res


def oracle_paged_gqa_decode(
    q_raw: bytes,
    k_cache_raw: bytes,
    v_cache_raw: bytes,
    block_table_raw: bytes,
    seqused_k_raw: bytes,
    gate_raw: bytes,
    batch_b: int,
    bt_stride: int,
    block_size: int = 16,
    has_gate: bool = True,
) -> dict[str, bytes]:
    q = unpack_bf16(q_raw)
    kc = unpack_bf16(k_cache_raw)
    vc = unpack_bf16(v_cache_raw)
    gate = unpack_bf16(gate_raw)
    bt = [x for (x,) in struct.iter_unpack("<i", block_table_raw)]
    seqused = [x for (x,) in struct.iter_unpack("<i", seqused_k_raw)]

    kv_head_stride = 256
    kv_slot_stride = 4 * 256
    kv_block_stride = block_size * kv_slot_stride
    scale = 1.0 / 16.0  # 1 / sqrt(256)
    out = [0.0] * (batch_b * 24 * 256)

    for b_idx in range(batch_b):
        seq_l = seqused[b_idx]
        for kv_h in range(4):
            k_tokens: list[list[float]] = []
            v_tokens: list[list[float]] = []
            for t in range(seq_l):
                phys_blk = bt[b_idx * bt_stride + (t // block_size)]
                blk_off = t % block_size
                base = phys_blk * kv_block_stride + blk_off * kv_slot_stride + kv_h * kv_head_stride
                k_tokens.append(kc[base : base + 256])
                v_tokens.append(vc[base : base + 256])

            for g in range(6):
                qh = kv_h * 6 + g
                q_off = (b_idx * 24 + qh) * 256
                q_vec = q[q_off : q_off + 256]
                scores = [sum(q_vec[d] * kt[d] for d in range(256)) * scale for kt in k_tokens]
                m = max(scores)
                exps = [math.exp(s - m) for s in scores]
                denom = sum(exps)
                inv_d = 1.0 / denom
                for d in range(256):
                    acc = sum(exps[t] * v_tokens[t][d] for t in range(seq_l)) * inv_d
                    if has_gate:
                        acc *= sigmoid_f32(gate[q_off + d])
                    out[q_off + d] = acc

    return {"out": pack_bf16(out)}


def oracle_sliced_swiglu(gate_up_raw: bytes, batch_b: int) -> dict[str, bytes]:
    gu = unpack_bf16(gate_up_raw)
    inter = 17408
    out = [0.0] * (batch_b * inter)
    for b_idx in range(batch_b):
        in_base = b_idx * (2 * inter)
        out_base = b_idx * inter
        for i in range(inter):
            out[out_base + i] = silu_f32(gu[in_base + i]) * gu[in_base + inter + i]
    return {"out": pack_bf16(out)}


def oracle_attn_sigmoid_gate(attn_out_raw: bytes, gate_raw: bytes) -> dict[str, bytes]:
    ao = unpack_bf16(attn_out_raw)
    gt = unpack_bf16(gate_raw)
    return {"out": pack_bf16([a * sigmoid_f32(g) for a, g in zip(ao, gt)])}


def oracle_causal_conv1d_prefill(
    x_raw: bytes,
    w_raw: bytes,
    conv_state_raw: bytes,
    query_start_loc_raw: bytes,
    cache_indices_raw: bytes,
    has_init_raw: bytes,
    total_tokens: int,
    x_tok_stride: int = 10240,
    out_tok_stride: int = 10240,
    conv_slot_stride: int = 30720,
    conv_dim_stride: int = 3,
    conv_tap_stride: int = 1,
    pad_slot_id: int = -1,
    null_block_id: int = -1,
    apply_silu: bool = True,
) -> dict[str, bytes]:
    x = unpack_bf16(x_raw)
    w = unpack_bf16(w_raw)
    cs = list(unpack_bf16(conv_state_raw))
    qsl = [v for (v,) in struct.iter_unpack("<i", query_start_loc_raw)]
    slots = [v for (v,) in struct.iter_unpack("<i", cache_indices_raw)]
    has_init = list(has_init_raw)
    num_seqs = len(slots)
    d = 10240
    out = [0.0] * (total_tokens * out_tok_stride)

    for s in range(num_seqs):
        seq_start = qsl[s]
        seq_end = qsl[s + 1]
        if seq_end <= seq_start:
            continue
        slot = slots[s]
        valid_slot = (slot >= 0) and (slot != pad_slot_id) and (slot != null_block_id)
        use_init = valid_slot and (has_init[s] != 0)
        s_base = slot * conv_slot_stride

        for c in range(d):
            if use_init:
                cb = s_base + c * conv_dim_stride
                r0 = cs[cb]
                r1 = cs[cb + conv_tap_stride]
                r2 = cs[cb + 2 * conv_tap_stride]
            else:
                r0 = 0.0
                r1 = 0.0
                r2 = 0.0

            wb = c * 4
            w0, w1, w2, w3 = w[wb], w[wb + 1], w[wb + 2], w[wb + 3]
            for t in range(seq_start, seq_end):
                xv = x[t * x_tok_stride + c]
                acc = r0 * w0 + r1 * w1 + r2 * w2 + xv * w3
                out[t * out_tok_stride + c] = silu_f32(acc) if apply_silu else acc
                r0, r1, r2 = r1, r2, xv

            if valid_slot:
                cb = s_base + c * conv_dim_stride
                cs[cb] = r0
                cs[cb + conv_tap_stride] = r1
                cs[cb + 2 * conv_tap_stride] = r2

    return {"out": pack_bf16(out), "conv_state": pack_bf16(cs)}


def oracle_gdn_prefill_post_conv_prep(
    conv_out_raw: bytes,
    a_raw: bytes,
    b_raw: bytes,
    A_log_raw: bytes,
    dt_bias_raw: bytes,
    total_tokens: int,
    x_tok_stride: int = 10240,
    a_tok_stride: int = 48,
    b_tok_stride: int = 48,
    apply_l2norm: bool = True,
    dt_is_f32: bool = False,
    output_g_exp: bool = False,
    beta_scale: float = 1.0,
) -> dict[str, bytes]:
    conv = unpack_bf16(conv_out_raw)
    a = unpack_bf16(a_raw)
    b = unpack_bf16(b_raw)
    A_log = unpack_f32(A_log_raw)
    dt_bias = unpack_f32(dt_bias_raw) if dt_is_f32 else unpack_bf16(dt_bias_raw)

    q_out = [0.0] * (total_tokens * 2048)
    k_out = [0.0] * (total_tokens * 2048)
    v_out = [0.0] * (total_tokens * 6144)
    g_out = [0.0] * (total_tokens * 48)
    beta_out = [0.0] * (total_tokens * 48)

    for t in range(total_tokens):
        row_base = t * x_tok_stride
        for hk in range(16):
            qv = conv[row_base + hk * 128 : row_base + (hk + 1) * 128]
            kv = conv[row_base + 2048 + hk * 128 : row_base + 2048 + (hk + 1) * 128]
            if apply_l2norm:
                inv_q = 1.0 / math.sqrt(sum(v * v for v in qv) + 1e-6)
                inv_k = 1.0 / math.sqrt(sum(v * v for v in kv) + 1e-6)
                qv = [v * inv_q for v in qv]
                kv = [v * inv_k for v in kv]
            q_out[t * 2048 + hk * 128 : t * 2048 + (hk + 1) * 128] = qv
            k_out[t * 2048 + hk * 128 : t * 2048 + (hk + 1) * 128] = kv

        v_out[t * 6144 : (t + 1) * 6144] = conv[row_base + 4096 : row_base + 10240]

        for hv in range(48):
            xg = a[t * a_tok_stride + hv] + dt_bias[hv]
            sp = math.log1p(math.exp(xg)) if xg <= 20.0 else xg
            gv = -math.exp(A_log[hv]) * sp
            if output_g_exp:
                gv = math.exp(gv)
            bv = beta_scale * sigmoid_f32(b[t * b_tok_stride + hv])
            g_out[t * 48 + hv] = gv
            beta_out[t * 48 + hv] = bv

    return {
        "q_out": pack_bf16(q_out),
        "k_out": pack_bf16(k_out),
        "v_out": pack_bf16(v_out),
        "g_out": pack_f32(g_out),
        "beta_out": pack_f32(beta_out),
    }


def oracle_gdn_prefill_fused_conv_prep(
    x_raw: bytes,
    w_raw: bytes,
    conv_state_raw: bytes,
    query_start_loc_raw: bytes,
    cache_indices_raw: bytes,
    has_init_raw: bytes,
    a_raw: bytes,
    b_raw: bytes,
    A_log_raw: bytes,
    dt_bias_raw: bytes,
    total_tokens: int,
    x_tok_stride: int = 10240,
    a_tok_stride: int = 48,
    b_tok_stride: int = 48,
    conv_slot_stride: int = 30720,
    conv_dim_stride: int = 3,
    conv_tap_stride: int = 1,
    dt_is_f32: bool = False,
    output_g_exp: bool = False,
    beta_scale: float = 1.0,
    pad_slot_id: int = -1,
    null_block_id: int = 0,
) -> dict[str, bytes]:
    conv = oracle_causal_conv1d_prefill(
        x_raw,
        w_raw,
        conv_state_raw,
        query_start_loc_raw,
        cache_indices_raw,
        has_init_raw,
        total_tokens=total_tokens,
        x_tok_stride=x_tok_stride,
        out_tok_stride=10240,
        conv_slot_stride=conv_slot_stride,
        conv_dim_stride=conv_dim_stride,
        conv_tap_stride=conv_tap_stride,
        pad_slot_id=pad_slot_id,
        null_block_id=null_block_id,
        apply_silu=True,
    )
    prep = oracle_gdn_prefill_post_conv_prep(
        conv["out"],
        a_raw,
        b_raw,
        A_log_raw,
        dt_bias_raw,
        total_tokens=total_tokens,
        x_tok_stride=10240,
        a_tok_stride=a_tok_stride,
        b_tok_stride=b_tok_stride,
        apply_l2norm=True,
        dt_is_f32=dt_is_f32,
        output_g_exp=output_g_exp,
        beta_scale=beta_scale,
    )
    return {
        "conv_state": conv["conv_state"],
        "q_out": prep["q_out"],
        "k_out": prep["k_out"],
        "v_out": prep["v_out"],
        "g_out": prep["g_out"],
        "beta_out": prep["beta_out"],
    }


def oracle_gdn_prefill_gating(
    A_log_raw: bytes,
    a_raw: bytes,
    b_raw: bytes,
    dt_bias_raw: bytes,
    total_tokens: int,
    a_tok_stride: int = 48,
    b_tok_stride: int = 48,
    dt_is_f32: bool = False,
    round_beta_bf16: bool = True,
    softplus_beta: float = 1.0,
    softplus_threshold: float = 20.0,
) -> dict[str, bytes]:
    A_log = unpack_f32(A_log_raw)
    a = unpack_bf16(a_raw)
    b = unpack_bf16(b_raw)
    dt_bias = unpack_f32(dt_bias_raw) if dt_is_f32 else unpack_bf16(dt_bias_raw)

    g_out = [0.0] * (total_tokens * 48)
    beta_out = [0.0] * (total_tokens * 48)
    for t in range(total_tokens):
        for hv in range(48):
            x = a[t * a_tok_stride + hv] + dt_bias[hv]
            bx = softplus_beta * x
            sp = x if bx > softplus_threshold else (math.log1p(math.exp(bx)) / softplus_beta)
            g_out[t * 48 + hv] = -math.exp(A_log[hv]) * sp
            bv = sigmoid_f32(b[t * b_tok_stride + hv])
            if round_beta_bf16:
                bv = bf16_round(bv)
            beta_out[t * 48 + hv] = bv

    return {"g_out": pack_f32(g_out), "beta_out": pack_f32(beta_out)}


def compare_tensor_bytes(actual_raw: bytes, ref_raw: bytes, dtype: str) -> dict[str, Any]:
    """Compute max_abs_err, mean_abs_err, max_bf16_ulp, cosine similarity, and SHA-256 exactness."""
    if len(actual_raw) != len(ref_raw):
        raise ValueError(f"Tensor byte length mismatch: {len(actual_raw)} vs {len(ref_raw)}")
    if dtype == "bf16":
        act_vals = unpack_bf16(actual_raw)
        ref_vals = unpack_bf16(ref_raw)
        act_bits = [w for (w,) in struct.iter_unpack("<H", actual_raw)]
        ref_bits = [w for (w,) in struct.iter_unpack("<H", ref_raw)]
        max_ulp = max((abs(a - b) for a, b in zip(act_bits, ref_bits)), default=0)
    elif dtype == "fp32":
        act_vals = unpack_f32(actual_raw)
        ref_vals = unpack_f32(ref_raw)
        max_ulp = 0
    else:
        raise ValueError(f"Unsupported dtype {dtype}")

    n = len(act_vals)
    max_abs = 0.0
    sum_abs = 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for a, b in zip(act_vals, ref_vals):
        diff = abs(a - b)
        if diff > max_abs:
            max_abs = diff
        sum_abs += diff
        dot += a * b
        na += a * a
        nb += b * b
    cos = dot / (math.sqrt(na * nb) + 1e-30) if (na > 0 and nb > 0) else 1.0
    return {
        "elements": n,
        "max_abs_err": round(max_abs, 7),
        "mean_abs_err": round(sum_abs / max(n, 1), 8),
        "cosine_sim": round(cos, 8),
        "max_bf16_ulp": max_ulp,
        "sha256_exact": actual_raw == ref_raw,
    }
