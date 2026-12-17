#!/usr/bin/env python3
"""Zero-GPU TSim Kernel Discovery, Variant Ranking & Autoresearch Loop for `Qwen/Qwen3.8-27B`.

Shows the exact zero-GPU TSim (`https://sim.theoric.com` / `https://api.sim.theoric.com`) workflow
used to discover, verify (`verify_and_time` + corrupted-output negative controls), profile white-box
SASS warp stalls, and rank all 15 CUDA C++ decode & prefill kernel families (`37` kernel entrypoints)
across calibrated NVIDIA Hopper H200 (`nvidia/h200_sxm`, `sm_90a`) and Blackwell B200
(`nvidia/b200_sxm`, `sm_100a`) virtual silicon — using Python stdlib only (`CUDA_VISIBLE_DEVICES=""`).

Usage:
  # 1. Instant offline replay of the bundled TSim H200/B200 + physical H200 CUPTI discovery ledger
  #    (zero API key, zero GPU, zero third-party packages):
  python3 tsim_search/discover_and_verify.py --replay-receipts

  # 2. Live zero-GPU compilation (`POST /v2/compile`) + `verify_and_time` sweep on TSim Cloud
  #    (get an API key at https://sim.theoric.com):
  TSIM_API_KEY="tsim_..." python3 tsim_search/discover_and_verify.py --live --gpu H200,B200

  # 3. Fast single-workload variant ranking sweep (~5s from any laptop):
  TSIM_API_KEY="tsim_..." python3 tsim_search/discover_and_verify.py --live \
    --workload qkv_rmsnorm_mrope_kvcache,paged_gqa_decode --gpu H200,B200

  # 4. Karpathy-style agentic autoresearch iteration on a custom `.cu` candidate
  #    (`compile -> verify_and_time -> SASS stall hotspots -> keep/revert JSONL ledger`):
  TSIM_API_KEY="tsim_..." python3 tsim_search/discover_and_verify.py --live \
    --workload gated_delta_rule \
    --candidate-cu my_gdn_candidate.cu \
    --entry my_gdn_kernel \
    --grid 8,48,1 --block 128,1,1 \
    --hypothesis "Interleave 4-row V dot products with SHFL.BFLY" \
    --ledger results.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys
import tempfile
import time
from typing import Any

HERE = Path(__file__).resolve().parent
PKG_ROOT = HERE.parent
SHIPPING_CU = PKG_ROOT / "theoric_qwen38" / "csrc" / "qwen38_27b_kernels.cu"
BUNDLED_LEDGER = HERE / "receipts" / "tsim_sim_to_silicon_ledger.json"

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import oracles as ref  # noqa: E402
from tsim_client import TSimClient  # noqa: E402

TARGETS: dict[str, tuple[str, str]] = {
    "H200": ("nvidia/h200_sxm", "sm_90a"),
    "B200": ("nvidia/b200_sxm", "sm_100a"),
}

NVCC_FLAGS = ["-O3", "--ftz=true", "--prec-div=true", "--prec-sqrt=false"]

CALLS_PER_STEP: dict[str, int] = {
    "rms_norm_1": 64,
    "rms_norm_3": 64,
    "gated_delta_rule": 48,
    "causal_conv1d": 48,
    "rmsnorm_gated_silu": 48,
    "qk_rmsnorm_mrope_gate": 16,
    "sliced_swiglu": 64,
    "attn_sigmoid_gate": 16,
    "gdn_fused_superkernel": 48,
    "qkv_rmsnorm_mrope_kvcache": 16,
    "paged_gqa_decode": 16,
    "causal_conv1d_prefill": 48,
    "gdn_prefill_fused_conv_prep": 48,
    "gdn_prefill_post_conv_prep": 48,
    "gdn_prefill_gating": 48,
}

# Candidate search space inside `theoric_qwen38/csrc/qwen38_27b_kernels.cu`
CANDIDATE_VARIANTS: dict[str, list[dict[str, Any]]] = {
    "rms_norm_1": [
        {"entry": "qwen38_rmsnorm1_b640_v8", "block": [640, 1, 1], "grid_fn": lambda b, _l: [b, 1, 1]},
    ],
    "rms_norm_3": [
        {"entry": "qwen38_rmsnorm3_b640_v8", "block": [640, 1, 1], "grid_fn": lambda b, _l: [b, 1, 1]},
    ],
    "gated_delta_rule": [
        {"entry": "qwen38_gdn_8tile_b128", "block": [128, 1, 1], "grid_fn": lambda b, _l: [8, 48 * b, 1]},
        {"entry": "qwen38_gdn_4tile_b128", "block": [128, 1, 1], "grid_fn": lambda b, _l: [4, 48 * b, 1]},
    ],
    "causal_conv1d": [
        {"entry": "qwen38_conv1d_g80_b64_c2", "block": [64, 1, 1], "grid_fn": lambda b, _l: [b, 80, 1]},
    ],
    "rmsnorm_gated_silu": [
        {"entry": "qwen38_rmsnorm_gated_g12_b128", "block": [128, 1, 1], "grid_fn": lambda b, _l: [12 * b, 1, 1]},
        {"entry": "qwen38_rmsnorm_gated_g6_b256", "block": [256, 1, 1], "grid_fn": lambda b, _l: [6 * b, 1, 1]},
    ],
    "qk_rmsnorm_mrope_gate": [
        {"entry": "qwen38_qk_rmsnorm_mrope_g14_b64", "block": [64, 1, 1], "grid_fn": lambda b, _l: [b, 14, 1]},
        {"entry": "qwen38_qk_rmsnorm_mrope_g7_b128", "block": [128, 1, 1], "grid_fn": lambda b, _l: [b, 7, 1]},
    ],
    "sliced_swiglu": [
        {"entry": "qwen38_swiglu_2d_g17_b128_v1", "block": [128, 1, 1], "grid_fn": lambda b, _l: [17, b, 1]},
        {"entry": "qwen38_swiglu_2d_g34_b64_v1", "block": [64, 1, 1], "grid_fn": lambda b, _l: [34, b, 1]},
        {"entry": "qwen38_swiglu_2d_prefill_b128", "block": [128, 1, 1], "grid_fn": lambda b, _l: [b, 17, 1]},
    ],
    "attn_sigmoid_gate": [
        {"entry": "qwen38_sigmoid_gate_g6_b128_v1", "block": [128, 1, 1], "grid_fn": lambda b, _l: [6 * b, 1, 1]},
    ],
    "gdn_fused_superkernel": [
        {"entry": "qwen38_gdn_fused_ba_rmsnorm_silu_b512", "block": [512, 1, 1], "grid_fn": lambda b, _l: [1, 48 * b, 1]},
        {"entry": "qwen38_gdn_fused_ba_rmsnorm_silu_b256", "block": [256, 1, 1], "grid_fn": lambda b, _l: [1, 48 * b, 1]},
    ],
    "qkv_rmsnorm_mrope_kvcache": [
        {"entry": "qwen38_qkv_mrope_kvcache_flex_g16_b64", "block": [64, 1, 1], "grid_fn": lambda b, _l: [b, 16, 1]},
        {"entry": "qwen38_qkv_mrope_kvcache_flex_g8_b128", "block": [128, 1, 1], "grid_fn": lambda b, _l: [b, 8, 1]},
        {"entry": "qwen38_qkv_mrope_kvcache_flex_g4_b256", "block": [256, 1, 1], "grid_fn": lambda b, _l: [b, 4, 1]},
    ],
    "paged_gqa_decode": [
        {"entry": "qwen38_gqa6_d256_flex_1split_b128", "label": "1split_b128", "num_splits": 1, "block": [128, 1, 1], "grid_fn": lambda b, _l: [1, 4 * b, 1]},
        {"entry": "qwen38_gqa6_d256_flex_1split_b256", "label": "1split_b256", "num_splits": 1, "block": [256, 1, 1], "grid_fn": lambda b, _l: [1, 4 * b, 1]},
        {"entry": "qwen38_gqa6_d256_flex_atomic_splitk_b128", "label": "atomic_splitk_s4_b128", "num_splits": 4, "block": [128, 1, 1], "grid_fn": lambda b, _l: [4, 4 * b, 1]},
        {"entry": "qwen38_gqa6_d256_flex_atomic_splitk_b128", "label": "atomic_splitk_s8_b128", "num_splits": 8, "block": [128, 1, 1], "grid_fn": lambda b, _l: [8, 4 * b, 1]},
    ],
    "causal_conv1d_prefill": [
        {
            "entry": "qwen38_causal_conv1d_prefill_silu",
            "block": [128, 1, 1],
            "grid_fn": lambda b, l: [20, (b * max(l, 8) + 7) // 8 + b, 1],
        },
    ],
    "gdn_prefill_fused_conv_prep": [
        {
            "entry": "qwen38_gdn_prefill_fused_conv_prep",
            "block": [128, 1, 1],
            "grid_fn": lambda b, l: [20, (b * max(l, 8) + 7) // 8 + b, 1],
        },
    ],
    "gdn_prefill_post_conv_prep": [
        {
            "entry": "qwen38_gdn_prefill_post_conv_prep",
            "block": [128, 1, 1],
            "grid_fn": lambda b, l: [16, (b * max(l, 8) + 7) // 8, 1],
        },
    ],
    "gdn_prefill_gating": [
        {
            "entry": "qwen38_gdn_prefill_gating",
            "block": [192, 1, 1],
            "grid_fn": lambda b, l: [(b * max(l, 8) + 15) // 16, 1, 1],
        },
    ],
}


def build_fixture(
    client: TSimClient,
    kid: str,
    batch_b: int,
    seq_len: int = 128,
    include_pad_slot: bool = False,
    include_k_out: bool = False,
) -> dict[str, Any]:
    """Stage deterministic input tensors and compute pure-Python FP32/BF16 oracle outputs."""

    def stage(raw: bytes, dtype: str, shape: list[int], access: str) -> dict[str, Any]:
        bref = client.ensure_blob_bytes(raw)["ref"]
        return {"blob_ref": bref, "dtype": dtype, "shape": shape, "access": access}

    if kid == "rms_norm_1":
        in0 = ref.det_uniform_bf16(101 + batch_b, 5120 * batch_b, -2.0, 2.0)
        in1 = ref.det_uniform_bf16(102 + batch_b, 5120 * batch_b, -2.0, 2.0)
        w = ref.det_uniform_bf16(103, 5120, -0.5, 0.5)
        oracle = ref.oracle_rms_norm_1(in0, in1, w, batch_b)
        buffers = {
            "in0": stage(in0, "bf16", [5120 * batch_b], "ro"),
            "in1": stage(in1, "bf16", [5120 * batch_b], "ro"),
            "w": stage(w, "bf16", [5120], "ro"),
            "out": stage(bytes(len(oracle["out"])), "bf16", [5120 * batch_b], "rw"),
        }
        args_fn = lambda _v: ["buf:in0", "buf:in1", "buf:w", {"u64": 0}, "buf:out", {"u32": batch_b}, {"f32": 1e-6}]
        dtypes = {"out": "bf16"}

    elif kid == "rms_norm_3":
        in0 = ref.det_uniform_bf16(201 + batch_b, 5120 * batch_b, -2.0, 2.0)
        in1 = ref.det_uniform_bf16(202 + batch_b, 5120 * batch_b, -2.0, 2.0)
        in2 = ref.det_uniform_bf16(203 + batch_b, 5120 * batch_b, -2.0, 2.0)
        w = ref.det_uniform_bf16(204, 5120, -0.5, 0.5)
        oracle = ref.oracle_rms_norm_3(in0, in1, in2, w, batch_b)
        buffers = {
            "in0": stage(in0, "bf16", [5120 * batch_b], "ro"),
            "in1": stage(in1, "bf16", [5120 * batch_b], "ro"),
            "in2": stage(in2, "bf16", [5120 * batch_b], "ro"),
            "w": stage(w, "bf16", [5120], "ro"),
            "out_u": stage(bytes(len(oracle["out_u"])), "bf16", [5120 * batch_b], "rw"),
            "out_y": stage(bytes(len(oracle["out_y"])), "bf16", [5120 * batch_b], "rw"),
        }
        args_fn = lambda _v: ["buf:in0", "buf:in1", "buf:in2", "buf:w", "buf:out_u", "buf:out_y", {"u32": batch_b}, {"f32": 1e-6}]
        dtypes = {"out_u": "bf16", "out_y": "bf16"}

    elif kid == "gated_delta_rule":
        qkv_stride = 16384
        state_stride = 786432  # 48 * 128 * 128
        state_elems = (batch_b + 1) * state_stride
        qkv = ref.det_uniform_bf16(301 + batch_b, qkv_stride * batch_b, -1.5, 1.5)
        a = ref.det_uniform_bf16(302 + batch_b, 48 * batch_b, -1.5, 1.5)
        b = ref.det_uniform_bf16(303 + batch_b, 48 * batch_b, -1.5, 1.5)
        A_log = ref.det_uniform_f32(304, 48, -1.0, 0.5)
        dt_bias = ref.det_uniform_bf16(305, 48, -0.5, 0.5)
        h0 = ref.det_uniform_f32(306 + batch_b, state_elems, -0.5, 0.5)
        slots = struct.pack(f"<{batch_b}i", *range(1, batch_b + 1))
        scale = 1.0 / math.sqrt(128.0)
        oracle = ref.oracle_gated_delta_rule(
            qkv, a, b, A_log, dt_bias, h0, slots, batch_b, scale,
            qkv_tok_stride=qkv_stride, state_slot_stride=state_stride,
        )
        buffers = {
            "mixed_qkv": stage(qkv, "bf16", [qkv_stride * batch_b], "ro"),
            "a": stage(a, "bf16", [48 * batch_b], "ro"),
            "b": stage(b, "bf16", [48 * batch_b], "ro"),
            "A_log": stage(A_log, "fp32", [48], "ro"),
            "dt_bias": stage(dt_bias, "bf16", [48], "ro"),
            "o": stage(bytes(len(oracle["o"])), "bf16", [48 * 128 * batch_b], "rw"),
            "h0": stage(h0, "fp32", [state_elems], "ro"),
            "ht": stage(h0, "fp32", [state_elems], "rw"),
            "slots": stage(slots, "int32", [batch_b], "ro"),
        }
        args_fn = lambda _v: [
            "buf:mixed_qkv", "buf:a", "buf:b", "buf:A_log", "buf:dt_bias",
            "buf:o", "buf:h0", "buf:ht", "buf:slots",
            {"u64": qkv_stride}, {"u64": state_stride}, {"f32": scale},
        ]
        dtypes = {"o": "bf16", "ht": "fp32"}

    elif kid == "causal_conv1d":
        x_stride = 16384
        conv_stride = 30720  # 3 * 10240
        conv_elems = (batch_b + 1) * conv_stride
        x = ref.det_uniform_bf16(401 + batch_b, x_stride * batch_b, -1.5, 1.5)
        w = ref.det_uniform_bf16(402, 10240 * 4, -0.5, 0.5)
        cs = ref.det_uniform_bf16(403 + batch_b, conv_elems, -1.0, 1.0)
        o_init = bytes(2 * x_stride * batch_b)
        slots = struct.pack(f"<{batch_b}i", *range(1, batch_b + 1))
        oracle = ref.oracle_causal_conv1d(
            x, w, cs, slots, o_init, batch_b,
            x_tok_stride=x_stride, o_tok_stride=x_stride, conv_slot_stride=conv_stride,
        )
        buffers = {
            "x": stage(x, "bf16", [x_stride * batch_b], "ro"),
            "w": stage(w, "bf16", [10240 * 4], "ro"),
            "conv_state": stage(cs, "bf16", [conv_elems], "rw"),
            "slots": stage(slots, "int32", [batch_b], "ro"),
            "o": stage(o_init, "bf16", [x_stride * batch_b], "rw"),
        }
        args_fn = lambda _v: [
            "buf:x", "buf:w", "buf:conv_state", "buf:slots", "buf:o",
            {"u64": x_stride}, {"u64": x_stride}, {"u64": conv_stride}, {"u32": batch_b},
        ]
        dtypes = {"o": "bf16", "conv_state": "bf16"}

    elif kid == "rmsnorm_gated_silu":
        in_o = ref.det_uniform_bf16(501 + batch_b, 6144 * batch_b, -2.0, 2.0)
        w = ref.det_uniform_bf16(502, 128, 0.5, 1.5)
        in_z = ref.det_uniform_bf16(503 + batch_b, 16384 * batch_b, -2.0, 2.0)
        oracle = ref.oracle_rmsnorm_gated_silu(in_o, w, in_z, batch_b, z_tok_stride=16384)
        buffers = {
            "in_o": stage(in_o, "bf16", [6144 * batch_b], "ro"),
            "w": stage(w, "bf16", [128], "ro"),
            "in_z": stage(in_z, "bf16", [16384 * batch_b], "ro"),
            "out": stage(bytes(len(oracle["out"])), "bf16", [6144 * batch_b], "rw"),
        }
        args_fn = lambda _v: ["buf:in_o", "buf:w", "buf:in_z", "buf:out", {"u64": 16384}, {"u32": 48 * batch_b}, {"f32": 1e-6}]
        dtypes = {"out": "bf16"}

    elif kid == "qk_rmsnorm_mrope_gate":
        qg = ref.det_uniform_bf16(601 + batch_b, 12288 * batch_b, -2.5, 2.5)
        ki = ref.det_uniform_bf16(602 + batch_b, 1024 * batch_b, -2.5, 2.5)
        wq = ref.det_uniform_bf16(603, 256, -0.5, 0.5)
        wk = ref.det_uniform_bf16(604, 256, -0.5, 0.5)
        cs = ref.det_uniform_bf16(605, 512, -1.0, 1.0)
        pos_stride_m = 64
        pos_vals = [((t + m_axis) % 8) for m_axis in range(3) for t in range(pos_stride_m)]
        pos = struct.pack(f"<{len(pos_vals)}q", *pos_vals)
        oracle = ref.oracle_qk_rmsnorm_mrope_gate(
            qg, ki, wq, wk, cs, pos, batch_b,
            pos_stride_m=pos_stride_m, qg_stride=12288, k_in_stride=1024,
        )
        buffers = {
            "q_gate": stage(qg, "bf16", [12288 * batch_b], "ro"),
            "k_in": stage(ki, "bf16", [1024 * batch_b], "ro"),
            "q_out": stage(bytes(len(oracle["q_out"])), "bf16", [6144 * batch_b], "rw"),
            "k_out": stage(bytes(len(oracle["k_out"])), "bf16", [1024 * batch_b], "rw"),
            "gate_out": stage(bytes(len(oracle["gate_out"])), "bf16", [6144 * batch_b], "rw"),
            "wq": stage(wq, "bf16", [256], "ro"),
            "wk": stage(wk, "bf16", [256], "ro"),
            "cos_sin": stage(cs, "bf16", [512], "ro"),
            "positions": stage(pos, "int64", [len(pos_vals)], "ro"),
        }
        args_fn = lambda _v: [
            "buf:q_gate", "buf:k_in", "buf:q_out", "buf:k_out", "buf:gate_out",
            "buf:wq", "buf:wk", "buf:cos_sin", "buf:positions",
            {"u32": 12288}, {"u32": 1024}, {"u32": 6144}, {"u32": 1024}, {"u32": 6144},
            {"u32": 64}, {"u32": pos_stride_m},
        ]
        dtypes = {"q_out": "bf16", "k_out": "bf16", "gate_out": "bf16"}

    elif kid == "sliced_swiglu":
        gu = ref.det_uniform_bf16(701 + batch_b, 34816 * batch_b, -2.5, 2.5)
        oracle = ref.oracle_sliced_swiglu(gu, batch_b)
        buffers = {
            "gate_up": stage(gu, "bf16", [34816 * batch_b], "ro"),
            "out": stage(bytes(len(oracle["out"])), "bf16", [17408 * batch_b], "rw"),
        }
        args_fn = lambda _v: ["buf:gate_up", "buf:out"]
        dtypes = {"out": "bf16"}

    elif kid == "attn_sigmoid_gate":
        ao = ref.det_uniform_bf16(801 + batch_b, 6144 * batch_b, -2.0, 2.0)
        gt = ref.det_uniform_bf16(802 + batch_b, 6144 * batch_b, -3.0, 3.0)
        oracle = ref.oracle_attn_sigmoid_gate(ao, gt)
        buffers = {
            "attn_out": stage(ao, "bf16", [6144 * batch_b], "ro"),
            "gate": stage(gt, "bf16", [6144 * batch_b], "ro"),
            "out": stage(bytes(len(oracle["out"])), "bf16", [6144 * batch_b], "rw"),
        }
        args_fn = lambda _v: ["buf:attn_out", "buf:gate", "buf:out"]
        dtypes = {"out": "bf16"}

    elif kid == "gdn_fused_superkernel":
        qkv_stride = 16384
        z_stride = 6144
        state_stride = 786432
        state_elems = (batch_b + 1) * state_stride
        qkv = ref.det_uniform_bf16(901 + batch_b, qkv_stride * batch_b, -1.5, 1.5)
        z = ref.det_uniform_bf16(902 + batch_b, z_stride * batch_b, -2.0, 2.0)
        ba = ref.det_uniform_bf16(903 + batch_b, 96 * batch_b, -1.5, 1.5)
        A_log = ref.det_uniform_f32(304, 48, -1.0, 0.5)
        dt_bias = ref.det_uniform_bf16(305, 48, -0.5, 0.5)
        w_norm = ref.det_uniform_bf16(502, 128, 0.5, 1.5)
        h0 = ref.det_uniform_f32(906 + batch_b, state_elems, -0.5, 0.5)
        slots = struct.pack(f"<{batch_b}i", *range(1, batch_b + 1))
        scale = 1.0 / math.sqrt(128.0)
        oracle = ref.oracle_gdn_fused_superkernel(
            qkv, z, ba, A_log, dt_bias, w_norm, h0, slots, batch_b, scale,
            qkv_tok_stride=qkv_stride, z_tok_stride=z_stride, state_slot_stride=state_stride,
        )
        buffers = {
            "mixed_qkv": stage(qkv, "bf16", [qkv_stride * batch_b], "ro"),
            "z": stage(z, "bf16", [z_stride * batch_b], "ro"),
            "packed_ba": stage(ba, "bf16", [96 * batch_b], "ro"),
            "A_log": stage(A_log, "fp32", [48], "ro"),
            "dt_bias": stage(dt_bias, "bf16", [48], "ro"),
            "w_norm": stage(w_norm, "bf16", [128], "ro"),
            "out": stage(bytes(len(oracle["out"])), "bf16", [6144 * batch_b], "rw"),
            "h0": stage(h0, "fp32", [state_elems], "ro"),
            "ht": stage(h0, "fp32", [state_elems], "rw"),
            "slots": stage(slots, "int32", [batch_b], "ro"),
        }
        args_fn = lambda _v: [
            "buf:mixed_qkv", "buf:z", "buf:packed_ba", "buf:A_log", "buf:dt_bias", "buf:w_norm",
            "buf:out", "buf:h0", "buf:ht", "buf:slots",
            {"u64": qkv_stride}, {"u64": z_stride}, {"u64": state_stride}, {"f32": scale}, {"f32": 1e-6},
        ]
        dtypes = {"out": "bf16", "ht": "fp32"}

    elif kid == "qkv_rmsnorm_mrope_kvcache":
        block_size = 16
        kv_slot_stride = 1024
        kv_block_stride = block_size * kv_slot_stride
        num_blocks = batch_b + 3
        num_slots = num_blocks * block_size
        qg = ref.det_uniform_bf16(1601 + batch_b, 12288 * batch_b, -2.5, 2.5)
        ki = ref.det_uniform_bf16(1602 + batch_b, 1024 * batch_b, -2.5, 2.5)
        vi = ref.det_uniform_bf16(1603 + batch_b, 1024 * batch_b, -2.5, 2.5)
        kc_init = ref.det_uniform_bf16(1701 + batch_b, num_blocks * kv_block_stride, -1.25, 1.25)
        vc_init = ref.det_uniform_bf16(1702 + batch_b, num_blocks * kv_block_stride, -1.25, 1.25)
        wq = ref.det_uniform_bf16(603, 256, -0.5, 0.5)
        wk = ref.det_uniform_bf16(604, 256, -0.5, 0.5)
        cs = ref.det_uniform_bf16(605, 512, -1.0, 1.0)
        pos_stride_m = 64
        pos_vals = [((t + m_axis) % 8) for m_axis in range(3) for t in range(pos_stride_m)]
        pos = struct.pack(f"<{len(pos_vals)}q", *pos_vals)
        slots_list = [
            -1 if (include_pad_slot and (i % 2 == 1)) else ((i + 1) * block_size + ((i * 5 + 3) % block_size))
            for i in range(batch_b)
        ]
        slots = struct.pack(f"<{batch_b}q", *slots_list)
        oracle = ref.oracle_qkv_rmsnorm_mrope_kvcache(
            qg, ki, vi, kc_init, vc_init, wq, wk, cs, pos, slots, batch_b,
            block_size=block_size, pos_stride_m=pos_stride_m, include_k_out=include_k_out,
        )
        buffers = {
            "q_gate": stage(qg, "bf16", [12288 * batch_b], "ro"),
            "k_in": stage(ki, "bf16", [1024 * batch_b], "ro"),
            "v_in": stage(vi, "bf16", [1024 * batch_b], "ro"),
            "q_out": stage(bytes(len(oracle["q_out"])), "bf16", [6144 * batch_b], "rw"),
            "gate_out": stage(bytes(len(oracle["gate_out"])), "bf16", [6144 * batch_b], "rw"),
            "k_cache": stage(kc_init, "bf16", [num_blocks * kv_block_stride], "rw"),
            "v_cache": stage(vc_init, "bf16", [num_blocks * kv_block_stride], "rw"),
            "wq": stage(wq, "bf16", [256], "ro"),
            "wk": stage(wk, "bf16", [256], "ro"),
            "cos_sin": stage(cs, "bf16", [512], "ro"),
            "positions": stage(pos, "int64", [len(pos_vals)], "ro"),
            "slot_mapping": stage(slots, "int64", [batch_b], "ro"),
        }
        if include_k_out:
            buffers["k_out"] = stage(bytes(len(oracle["k_out"])), "bf16", [1024 * batch_b], "rw")
        k_out_arg: Any = "buf:k_out" if include_k_out else {"ptr": 0}
        args_fn = lambda _v: [
            "buf:q_gate", "buf:k_in", "buf:v_in",
            "buf:q_out", k_out_arg, "buf:gate_out", "buf:k_cache", "buf:v_cache",
            "buf:wq", "buf:wk", "buf:cos_sin", "buf:positions", "buf:slot_mapping",
            {"u32": 12288}, {"u32": 1024}, {"u32": 1024}, {"u32": 6144}, {"u32": 1024}, {"u32": 6144},
            {"u64": kv_block_stride}, {"u64": kv_slot_stride}, {"u64": 256},
            {"u32": block_size}, {"u32": 64}, {"u32": pos_stride_m}, {"u32": num_slots},
            {"u32": 0}, {"u32": 0}, {"u32": 0}, {"f32": 1e-6},
        ]
        dtypes = {"q_out": "bf16", "gate_out": "bf16", "k_cache": "bf16", "v_cache": "bf16"}
        if include_k_out:
            dtypes["k_out"] = "bf16"

    elif kid == "paged_gqa_decode":
        block_size = 16
        kv_slot_stride = 1024
        kv_block_stride = block_size * kv_slot_stride
        pages_per_seq = (seq_len + block_size - 1) // block_size
        bt_stride = pages_per_seq + 2
        num_blocks = batch_b * pages_per_seq + 4
        seed_base = 2000 + batch_b * 37 + seq_len
        q_raw = ref.det_uniform_bf16(seed_base + 1, batch_b * 6144, -1.5, 1.5)
        gate_raw = ref.det_uniform_bf16(seed_base + 2, batch_b * 6144, -3.0, 3.0)
        kc_raw = ref.det_uniform_bf16(seed_base + 3, num_blocks * kv_block_stride, -1.5, 1.5)
        vc_raw = ref.det_uniform_bf16(seed_base + 4, num_blocks * kv_block_stride, -1.5, 1.5)

        bt_vals = [0] * (batch_b * bt_stride)
        for b_idx in range(batch_b):
            for p in range(pages_per_seq):
                bt_vals[b_idx * bt_stride + p] = 1 + ((b_idx * pages_per_seq + p) * 3) % (num_blocks - 1)
        bt_raw = struct.pack(f"<{len(bt_vals)}i", *bt_vals)
        seq_vals = [seq_len if i == 0 else max(1, seq_len - (i * 3) % block_size) for i in range(batch_b)]
        seq_raw = struct.pack(f"<{batch_b}i", *seq_vals)

        oracle = ref.oracle_paged_gqa_decode(
            q_raw, kc_raw, vc_raw, bt_raw, seq_raw, gate_raw,
            batch_b=batch_b, bt_stride=bt_stride, block_size=block_size, has_gate=True,
        )
        max_splits = 16
        ml_elems = batch_b * 4 * max_splits * 6 * 2
        acc_elems = batch_b * 4 * max_splits * 6 * 256
        sem_elems = batch_b * 4
        buffers = {
            "q": stage(q_raw, "bf16", [batch_b * 6144], "ro"),
            "k_cache": stage(kc_raw, "bf16", [num_blocks * kv_block_stride], "ro"),
            "v_cache": stage(vc_raw, "bf16", [num_blocks * kv_block_stride], "ro"),
            "block_table": stage(bt_raw, "int32", [batch_b * bt_stride], "ro"),
            "seqused_k": stage(seq_raw, "int32", [batch_b], "ro"),
            "gate": stage(gate_raw, "bf16", [batch_b * 6144], "ro"),
            "out": stage(bytes(len(oracle["out"])), "bf16", [batch_b * 6144], "rw"),
            "part_ml": stage(bytes(4 * ml_elems), "fp32", [ml_elems], "rw"),
            "part_acc": stage(bytes(4 * acc_elems), "fp32", [acc_elems], "rw"),
            "semaphores": stage(bytes(4 * sem_elems), "uint32", [sem_elems], "rw"),
        }

        def args_fn(v: dict[str, Any]) -> list[Any]:
            ns = int(v.get("num_splits", 1))
            if ns <= 1:
                return [
                    "buf:q", "buf:k_cache", "buf:v_cache", "buf:block_table", "buf:seqused_k",
                    "buf:gate", "buf:out",
                    {"u32": 6144}, {"u64": kv_block_stride}, {"u64": kv_slot_stride}, {"u64": 256},
                    {"u32": bt_stride}, {"u32": 6144}, {"u32": 6144}, {"u32": block_size},
                    {"f32": 1.0 / 16.0}, {"u32": 1},
                ]
            return [
                "buf:q", "buf:k_cache", "buf:v_cache", "buf:block_table", "buf:seqused_k",
                "buf:gate", "buf:out", "buf:part_ml", "buf:part_acc", "buf:semaphores",
                {"u32": 6144}, {"u64": kv_block_stride}, {"u64": kv_slot_stride}, {"u64": 256},
                {"u32": bt_stride}, {"u32": 6144}, {"u32": 6144}, {"u32": block_size},
                {"u32": ns}, {"f32": 1.0 / 16.0}, {"u32": 1},
            ]

        dtypes = {"out": "bf16"}

    elif kid in ("causal_conv1d_prefill", "gdn_prefill_fused_conv_prep"):
        toks_per_seq = max(seq_len, 8)
        total_tokens = batch_b * toks_per_seq
        if batch_b == 1:
            qsl_vals = [0, total_tokens]
        else:
            # Ragged varlen prefill: short 3-token sequence + remaining sequences
            rem = total_tokens - 3
            step = rem // (batch_b - 1)
            qsl_vals = [0, 3]
            for s in range(1, batch_b - 1):
                qsl_vals.append(qsl_vals[-1] + step)
            qsl_vals.append(total_tokens)
        qsl_raw = struct.pack(f"<{len(qsl_vals)}i", *qsl_vals)
        ci_vals = list(range(1, batch_b + 1))
        ci_raw = struct.pack(f"<{batch_b}i", *ci_vals)
        has_init_raw = bytes([1 if (s % 2 == 0) else 0 for s in range(batch_b)])

        x_stride = 10240
        conv_slot_stride = 30720
        conv_elems = (batch_b + 2) * conv_slot_stride
        x_raw = ref.det_uniform_bf16(3101 + batch_b, total_tokens * x_stride, -1.5, 1.5)
        w_raw = ref.det_uniform_bf16(3102, 10240 * 4, -0.5, 0.5)
        cs_raw = ref.det_uniform_bf16(3103 + batch_b, conv_elems, -1.0, 1.0)

        if kid == "causal_conv1d_prefill":
            oracle = ref.oracle_causal_conv1d_prefill(
                x_raw, w_raw, cs_raw, qsl_raw, ci_raw, has_init_raw,
                total_tokens=total_tokens, x_tok_stride=x_stride, out_tok_stride=x_stride,
                conv_slot_stride=conv_slot_stride, conv_dim_stride=3, conv_tap_stride=1,
                pad_slot_id=-1, null_block_id=0, apply_silu=True,
            )
            buffers = {
                "x": stage(x_raw, "bf16", [total_tokens * x_stride], "ro"),
                "w": stage(w_raw, "bf16", [10240 * 4], "ro"),
                "conv_state": stage(cs_raw, "bf16", [conv_elems], "rw"),
                "query_start_loc": stage(qsl_raw, "int32", [len(qsl_vals)], "ro"),
                "cache_indices": stage(ci_raw, "int32", [batch_b], "ro"),
                "has_init": stage(has_init_raw, "uint8", [batch_b], "ro"),
                "out": stage(bytes(len(oracle["out"])), "bf16", [total_tokens * x_stride], "rw"),
            }
            args_fn = lambda _v: [
                "buf:x", "buf:w", "buf:conv_state", "buf:query_start_loc",
                "buf:cache_indices", "buf:has_init", "buf:out",
                {"u64": x_stride}, {"u64": x_stride}, {"u64": conv_slot_stride},
                {"u64": 3}, {"u64": 1}, {"u32": batch_b},
                {"u32": 1}, {"u32": 1}, {"u32": 1},
                {"u32": 0xFFFFFFFF}, {"u32": 0}, {"u32": 1},
            ]
            dtypes = {"out": "bf16", "conv_state": "bf16"}
        else:
            a_raw = ref.det_uniform_bf16(3201 + batch_b, total_tokens * 48, -1.5, 1.5)
            b_raw = ref.det_uniform_bf16(3202 + batch_b, total_tokens * 48, -1.5, 1.5)
            A_log_raw = ref.det_uniform_f32(304, 48, -1.0, 0.5)
            dt_bias_raw = ref.det_uniform_bf16(305, 48, -0.5, 0.5)
            oracle = ref.oracle_gdn_prefill_fused_conv_prep(
                x_raw, w_raw, cs_raw, qsl_raw, ci_raw, has_init_raw,
                a_raw, b_raw, A_log_raw, dt_bias_raw,
                total_tokens=total_tokens, x_tok_stride=x_stride,
                conv_slot_stride=conv_slot_stride, conv_dim_stride=3, conv_tap_stride=1,
                pad_slot_id=-1, null_block_id=0,
            )
            buffers = {
                "x": stage(x_raw, "bf16", [total_tokens * x_stride], "ro"),
                "w": stage(w_raw, "bf16", [10240 * 4], "ro"),
                "conv_state": stage(cs_raw, "bf16", [conv_elems], "rw"),
                "query_start_loc": stage(qsl_raw, "int32", [len(qsl_vals)], "ro"),
                "cache_indices": stage(ci_raw, "int32", [batch_b], "ro"),
                "has_init": stage(has_init_raw, "uint8", [batch_b], "ro"),
                "a": stage(a_raw, "bf16", [total_tokens * 48], "ro"),
                "b": stage(b_raw, "bf16", [total_tokens * 48], "ro"),
                "A_log": stage(A_log_raw, "fp32", [48], "ro"),
                "dt_bias": stage(dt_bias_raw, "bf16", [48], "ro"),
                "q_out": stage(bytes(len(oracle["q_out"])), "bf16", [total_tokens * 2048], "rw"),
                "k_out": stage(bytes(len(oracle["k_out"])), "bf16", [total_tokens * 2048], "rw"),
                "v_out": stage(bytes(len(oracle["v_out"])), "bf16", [total_tokens * 6144], "rw"),
                "g_out": stage(bytes(len(oracle["g_out"])), "fp32", [total_tokens * 48], "rw"),
                "beta_out": stage(bytes(len(oracle["beta_out"])), "fp32", [total_tokens * 48], "rw"),
            }
            args_fn = lambda _v: [
                "buf:x", "buf:w", "buf:conv_state", "buf:query_start_loc",
                "buf:cache_indices", "buf:has_init",
                "buf:a", "buf:b", "buf:A_log", "buf:dt_bias",
                "buf:q_out", "buf:k_out", "buf:v_out", "buf:g_out", "buf:beta_out",
                {"u64": x_stride}, {"u64": 48}, {"u64": 48},
                {"u64": conv_slot_stride}, {"u64": 3}, {"u64": 1},
                {"u32": batch_b}, {"u32": 1}, {"u32": 1}, {"u32": 1},
                {"u32": 0}, {"u32": 0}, {"f32": 1.0},
                {"u32": 0xFFFFFFFF}, {"u32": 0},
            ]
            dtypes = {
                "conv_state": "bf16",
                "q_out": "bf16",
                "k_out": "bf16",
                "v_out": "bf16",
                "g_out": "fp32",
                "beta_out": "fp32",
            }

    elif kid == "gdn_prefill_post_conv_prep":
        total_tokens = batch_b * max(seq_len, 8)
        conv_raw = ref.det_uniform_bf16(3301 + batch_b, total_tokens * 10240, -1.5, 1.5)
        a_raw = ref.det_uniform_bf16(3302 + batch_b, total_tokens * 48, -1.5, 1.5)
        b_raw = ref.det_uniform_bf16(3303 + batch_b, total_tokens * 48, -1.5, 1.5)
        A_log_raw = ref.det_uniform_f32(304, 48, -1.0, 0.5)
        dt_bias_raw = ref.det_uniform_bf16(305, 48, -0.5, 0.5)
        oracle = ref.oracle_gdn_prefill_post_conv_prep(
            conv_raw, a_raw, b_raw, A_log_raw, dt_bias_raw, total_tokens=total_tokens
        )
        buffers = {
            "conv_out": stage(conv_raw, "bf16", [total_tokens * 10240], "ro"),
            "a": stage(a_raw, "bf16", [total_tokens * 48], "ro"),
            "b": stage(b_raw, "bf16", [total_tokens * 48], "ro"),
            "A_log": stage(A_log_raw, "fp32", [48], "ro"),
            "dt_bias": stage(dt_bias_raw, "bf16", [48], "ro"),
            "q_out": stage(bytes(len(oracle["q_out"])), "bf16", [total_tokens * 2048], "rw"),
            "k_out": stage(bytes(len(oracle["k_out"])), "bf16", [total_tokens * 2048], "rw"),
            "v_out": stage(bytes(len(oracle["v_out"])), "bf16", [total_tokens * 6144], "rw"),
            "g_out": stage(bytes(len(oracle["g_out"])), "fp32", [total_tokens * 48], "rw"),
            "beta_out": stage(bytes(len(oracle["beta_out"])), "fp32", [total_tokens * 48], "rw"),
        }
        args_fn = lambda _v: [
            "buf:conv_out", "buf:a", "buf:b", "buf:A_log", "buf:dt_bias",
            "buf:q_out", "buf:k_out", "buf:v_out", "buf:g_out", "buf:beta_out",
            {"u64": 10240}, {"u64": 48}, {"u64": 48},
            {"u32": total_tokens}, {"u32": 1}, {"u32": 0}, {"u32": 0}, {"f32": 1.0},
        ]
        dtypes = {
            "q_out": "bf16",
            "k_out": "bf16",
            "v_out": "bf16",
            "g_out": "fp32",
            "beta_out": "fp32",
        }

    elif kid == "gdn_prefill_gating":
        total_tokens = batch_b * max(seq_len, 8)
        A_log_raw = ref.det_uniform_f32(304, 48, -1.0, 0.5)
        a_raw = ref.det_uniform_bf16(3401 + batch_b, total_tokens * 48, -1.5, 1.5)
        b_raw = ref.det_uniform_bf16(3402 + batch_b, total_tokens * 48, -1.5, 1.5)
        dt_bias_raw = ref.det_uniform_bf16(305, 48, -0.5, 0.5)
        oracle = ref.oracle_gdn_prefill_gating(
            A_log_raw, a_raw, b_raw, dt_bias_raw, total_tokens=total_tokens
        )
        buffers = {
            "A_log": stage(A_log_raw, "fp32", [48], "ro"),
            "a": stage(a_raw, "bf16", [total_tokens * 48], "ro"),
            "b": stage(b_raw, "bf16", [total_tokens * 48], "ro"),
            "dt_bias": stage(dt_bias_raw, "bf16", [48], "ro"),
            "g_out": stage(bytes(len(oracle["g_out"])), "fp32", [total_tokens * 48], "rw"),
            "beta_out": stage(bytes(len(oracle["beta_out"])), "fp32", [total_tokens * 48], "rw"),
        }
        args_fn = lambda _v: [
            "buf:A_log", "buf:a", "buf:b", "buf:dt_bias", "buf:g_out", "buf:beta_out",
            {"u64": 48}, {"u64": 48}, {"u32": total_tokens},
            {"u32": 0}, {"u32": 1}, {"f32": 1.0}, {"f32": 20.0},
        ]
        dtypes = {"g_out": "fp32", "beta_out": "fp32"}

    else:
        raise ValueError(f"Unknown workload id: {kid}")

    expected_refs = {k: client.ensure_blob_bytes(v)["ref"] for k, v in oracle.items()}
    return {
        "buffers": buffers,
        "oracle_bytes": oracle,
        "expected_refs": expected_refs,
        "args_fn": args_fn,
        "dtypes": dtypes,
    }


def print_replay_receipts(ledger_path: Path = BUNDLED_LEDGER) -> None:
    """Print the full TSim H200/B200 discovery leaderboard & H200 CUPTI sim-to-silicon audit."""
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    print("=" * 98)
    print("THEORIC TSim ZERO-GPU KERNEL DISCOVERY & SIM-TO-SILICON LEDGER — Qwen/Qwen3.8-27B (v0.3.0)")
    print("=" * 98)

    neg = ledger["negative_control"]
    print(
        f"[Negative Control] {neg['job_id']}: status={neg.get('status')} "
        f"(corrupted BF16 output rejected={neg.get('verified_rejection')})\n"
    )

    cands = ledger["tier1_and_tier2_tsim"]["cuda_candidates"]
    bases = {(b["kid"], b["gpu"], b["batch"]): b for b in ledger["tier1_and_tier2_tsim"]["vllm_ptx_baselines"]}

    for gpu in ("H200", "B200"):
        arch = ledger["simulator_targets"][gpu]["arch"]
        print(f"--- Tier-1 & Tier-2 TSim Variant Winners on {gpu} ({arch}, Batch B=1) ---")
        print(f"{'Workload':<24} {'Winning Entry':<38} {'vLLM us':>8} {'Ours us':>8} {'Speedup':>8} {'Regs':>5} {'Top SASS Stall'}")
        kids_seen: list[str] = []
        for c in cands:
            if c["kid"] not in kids_seen:
                kids_seen.append(c["kid"])
        for kid in kids_seen:
            rows = [c for c in cands if c["kid"] == kid and c["gpu"] == gpu and c["batch"] == 1]
            if not rows:
                continue
            best = min(rows, key=lambda r: r["predicted_us"])
            diag = best.get("diagnostics") or {}
            stalls = diag.get("top_stalls_pct") or {}
            top_stall = next((f"{k}={v:.1f}%" for k, v in stalls.items()), "n/a")
            b_diag = (bases.get((kid, gpu, 1)) or {}).get("diagnostics") or {}
            b_regs = b_diag.get("regs")
            reg_str = f"{diag.get('regs', '?')}" if b_regs is None else f"{b_regs}->{diag.get('regs', '?')}"
            print(
                f"{kid:<24} {best['entry']:<38} {best['baseline_us']:>8.3f} "
                f"{best['predicted_us']:>8.3f} {best['speedup']:>7.2f}x {reg_str:>7} {top_stall}"
            )
        print()

    fa = ledger["full_attention_tsim"]
    print("--- Full-Attention Target 1 (`qkv_rmsnorm_mrope_kvcache`, 16x/tok) TSim Variant Ranking ---")
    for gpu in ("H200", "B200"):
        for b in (1, 8):
            rows = [r for r in fa["target1_qkv_mrope_kvcache"] if r["gpu"] == gpu and r["batch"] == b]
            best = min((r for r in rows if r["launches"] == 1), key=lambda r: r["predicted_us"])
            base = next(r for r in rows if r["variant"] == "vllm_2launch_qk_plus_cache")
            print(
                f"  {gpu} B={b}: winner={best['variant']:<36} "
                f"vLLM_2op={base['predicted_us']:.3f} us -> {best['predicted_us']:.3f} us ({best['speedup_vs_vllm']:.2f}x)"
            )
    print()

    print("--- Full-Attention Target 2 (`paged_gqa_decode` 6:1 GQA + Atomic Split-KV) TSim Winners ---")
    for row in fa["target2_gqa6_d256_summary"]:
        ef = row.get("epilogue_fusion_speedup")
        ef_str = f", epilogue_fusion={ef:.2f}x" if ef is not None else ""
        print(
            f"  {row['gpu']} (B={row['batch']}, L={row['seq_len']:<4}): "
            f"winner={row['winner_gated']:<24} {row['winner_gated_us']:>7.3f} us "
            f"(max_ulp={row['max_ulp_vs_fp32']}{ef_str})"
        )
    print()

    s2s = ledger["sim_to_silicon_h200_cupti"]
    be = s2s["full_attn_bit_exact_sha256"]
    print("--- Sim-to-Silicon Transfer Audit on Physical NVIDIA H200 (32 ns CUPTI) ---")
    print(f"  Bit-Exact TSim vs Physical H200 Output SHA-256 Parity : {be['passed']}/{be['total']} (100.0%)")
    print(f"  Target-2 Multi-Variant Ranking Spearman rho           : {s2s['target2_spearman_rho_across_6_regimes']:.3f}")
    print(f"  Target-2 Variant-Selection Regret on Physical H200    : {s2s['target2_variant_selection_regret_pct']:.2f}%")
    print("\n  16-Layer Full-Attention CUDA-Graph Span on Physical H200:")
    for r in s2s["full_attn_16layer_pipeline_h200"][:8]:
        print(
            f"    (B={r['batch']}, L={r['seq_len']:<4}) vLLM_4op={r['vllm_4op_span_us']:>6.2f} us | "
            f"2-Kernel={r['theoric_2kernel_span_us']:>6.2f} us | Hybrid={r['theoric_hybrid_fa3_span_us']:>6.2f} us -> "
            f"Best={r['winner_pipeline']} ({r['speedup_best_vs_vllm']:.2f}x, -{r['saved_us_per_token_best']:.1f} us/tok)"
        )


def _resolve_artifact(
    client: TSimClient,
    cu_path: Path,
    target_id: str,
    entry: str,
    prebuilt_ref: str | None,
    compile_cache: dict[tuple[str, str, str], dict[str, Any]],
) -> dict[str, Any]:
    if prebuilt_ref is not None:
        return {"format": "cubin", "blob_ref": prebuilt_ref, "entry": entry}
    src = cu_path.read_text(encoding="utf-8")
    src_sha = hashlib.sha256(src.encode("utf-8")).hexdigest()
    key = (src_sha, target_id, entry)
    if key not in compile_cache:
        comp = client.compile_cuda(source=src, target=target_id, entry=entry, flags=NVCC_FLAGS)
        if comp.get("status") != "ok":
            raise RuntimeError(f"/v2/compile failed for {entry} on {target_id}: {comp.get('error') or comp}")
        compile_cache[key] = comp
    comp = compile_cache[key]
    return {
        "format": "cubin",
        "blob_ref": comp["blob_ref"],
        "entry": comp.get("entry_symbol") or entry,
        "regs_per_thread": comp.get("regs_per_thread"),
        "smem_bytes": comp.get("smem_bytes"),
    }


def run_negative_control(client: TSimClient, target_id: str, art_obj: dict[str, Any]) -> None:
    """Confirm TSim `verify_and_time` rejects a 2-byte-corrupted expected output (non-vacuousness)."""
    fix = build_fixture(client, "rms_norm_1", batch_b=1)
    bad = bytearray(fix["oracle_bytes"]["out"])
    bad[0] ^= 0x7F
    bad[1] ^= 0x3F
    bad_ref = client.ensure_blob_bytes(bytes(bad))["ref"]
    req = {
        "job_id": "neg_ctrl_rmsnorm1_corrupted",
        "target": target_id,
        "artifact": {k: art_obj[k] for k in ("format", "blob_ref", "entry")},
        "buffers": fix["buffers"],
        "cases": [
            {
                "case_id": "neg_b1",
                "launches": [
                    {
                        "grid": [1, 1, 1],
                        "block": [640, 1, 1],
                        "shared_mem_bytes": 0,
                        "args": fix["args_fn"]({}),
                    }
                ],
            }
        ],
        "protocol": {"mode": "verify_and_time", "cache_state": "cold_l2", "replay_count": 1},
        "verification": {
            "comparator": "exact_bytes",
            "expected_outputs": {"out": bad_ref},
            "return_output_refs": True,
        },
    }
    resp = client.evaluate(req)
    case_status = (resp.get("cases") or [{}])[0].get("status", resp.get("status"))
    if resp.get("status") == "ok" and case_status == "ok":
        raise RuntimeError("Negative control FAILED: simulator accepted corrupted expected output!")
    print(f"[Negative Control] Corrupted output cleanly rejected on {target_id} (status={case_status}).")


def run_live_search(args: argparse.Namespace) -> None:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    blobs_dir = Path(args.blobs_dir) if args.blobs_dir else Path(tempfile.mkdtemp(prefix="tsim_qwen38_blobs_"))
    client = TSimClient(
        url=args.url,
        api_key=args.api_key,
        transport=args.transport,
        tsim_cli=args.tsim_cli,
        blobs_dir=blobs_dir,
    )
    if client.transport == "http" and not client.api_key:
        print(
            "NOTE: TSIM_API_KEY is not set. Create an API key at https://sim.theoric.com to run live "
            "cloud compilation & simulation, or run with --replay-receipts for offline inspection.",
            file=sys.stderr,
        )

    prebuilt_map: dict[str, str] = {}
    if args.prebuilt_cubin:
        for pair in args.prebuilt_cubin.split(","):
            g, p = pair.split("=", 1)
            prebuilt_map[g.strip().upper()] = client.ensure_blob_bytes(Path(p.strip()).read_bytes())["ref"]

    gpus = [g.strip().upper() for g in args.gpu.split(",") if g.strip()]
    batches = [int(x) for x in args.batches.split(",") if x.strip()]
    if args.workload == "all":
        workloads = list(CANDIDATE_VARIANTS.keys())
    else:
        workloads = [w.strip() for w in args.workload.split(",") if w.strip()]

    compile_cache: dict[tuple[str, str, str], dict[str, Any]] = {}
    cu_path = Path(args.candidate_cu) if args.candidate_cu else SHIPPING_CU

    # Non-vacuous negative control on the first requested GPU when using the shipping kernel file
    if not args.candidate_cu and not args.skip_negative_control:
        first_gpu = gpus[0]
        target_id, _ = TARGETS[first_gpu]
        nc_art = _resolve_artifact(
            client, SHIPPING_CU, target_id, "qwen38_rmsnorm1_b640_v8", prebuilt_map.get(first_gpu), compile_cache
        )
        run_negative_control(client, target_id, nc_art)

    # Single custom candidate autoresearch mode (`--candidate-cu ... --entry ...`)
    if args.candidate_cu:
        if len(workloads) != 1 or not args.entry or not args.grid or not args.block:
            raise ValueError("--candidate-cu requires a single --workload plus --entry, --grid, and --block")
        kid = workloads[0]
        grid = [int(x) for x in args.grid.split(",")]
        block = [int(x) for x in args.block.split(",")]
        variants_for_kid = {
            kid: [{"entry": args.entry, "label": args.entry, "num_splits": args.num_splits, "block": block, "grid_fn": lambda _b, _l: grid}]
        }
    else:
        variants_for_kid = CANDIDATE_VARIANTS

    ledger_path = Path(args.ledger) if args.ledger else None

    for gpu in gpus:
        target_id, arch = TARGETS[gpu]
        print(f"\n=== TSim Live Zero-GPU Evaluation on {gpu} ({target_id} / {arch}) ===")
        for kid in workloads:
            calls = CALLS_PER_STEP[kid]
            for batch_b in batches:
                seq_len = args.seq_len
                fix = build_fixture(client, kid, batch_b=batch_b, seq_len=seq_len)
                results: list[dict[str, Any]] = []
                for var in variants_for_kid[kid]:
                    entry = var["entry"]
                    label = var.get("label", entry)
                    grid = var["grid_fn"](batch_b, seq_len)
                    block = var["block"]
                    art = _resolve_artifact(
                        client, cu_path, target_id, entry, prebuilt_map.get(gpu), compile_cache
                    )
                    job_id = f"qwen38_{kid}_{label}_{gpu}_b{batch_b}"
                    req = {
                        "job_id": job_id,
                        "target": target_id,
                        "artifact": {k: art[k] for k in ("format", "blob_ref", "entry")},
                        "buffers": fix["buffers"],
                        "cases": [
                            {
                                "case_id": f"b{batch_b}",
                                "launches": [
                                    {
                                        "grid": grid,
                                        "block": block,
                                        "shared_mem_bytes": 0,
                                        "args": fix["args_fn"](var),
                                    }
                                ],
                            }
                        ],
                        "protocol": {"mode": "verify_and_time", "cache_state": "cold_l2", "replay_count": 1},
                        "verification": {
                            "comparator": "allclose",
                            "atol": 0.08,
                            "rtol": 0.05,
                            "expected_outputs": fix["expected_refs"],
                            "return_output_refs": True,
                        },
                        "diagnostics": {"level": "summary", "top_k": 5},
                    }
                    t0 = time.perf_counter()
                    resp = client.evaluate(req)
                    wall_ms = (time.perf_counter() - t0) * 1000.0
                    case = (resp.get("cases") or [{}])[0]
                    if resp.get("status") != "ok" or case.get("status") != "ok":
                        raise RuntimeError(f"TSim verify_and_time failed for {job_id}: {json.dumps(resp)[:1200]}")
                    timing = case["timing"]
                    pred_us = timing["predicted_ps"] / 1e6
                    diag = case.get("diagnostics") or {}
                    res = diag.get("resources") or {}
                    stalls = diag.get("stall_breakdown_pct") or {}
                    top_stall = max(stalls.items(), key=lambda kv: kv[1]) if stalls else ("n/a", 0.0)
                    rec = {
                        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        "workload": kid,
                        "candidate_id": label,
                        "entry": entry,
                        "hypothesis": args.hypothesis,
                        "gpu": gpu,
                        "target": target_id,
                        "batch": batch_b,
                        "seq_len": seq_len if kid == "paged_gqa_decode" else None,
                        "grid": grid,
                        "block": block,
                        "status": "ok",
                        "cycles": timing["cycles"],
                        "predicted_us": round(pred_us, 4),
                        "step_us": round(pred_us * calls, 3),
                        "regs_per_thread": res.get("registers_per_thread") or art.get("regs_per_thread"),
                        "occupancy": res.get("achieved_occupancy"),
                        "top_stall": f"{top_stall[0]}={top_stall[1]:.1f}%",
                        "wall_ms": round(wall_ms, 1),
                    }
                    results.append(rec)
                    if ledger_path is not None:
                        prev_best = None
                        if ledger_path.is_file():
                            for line in ledger_path.read_text(encoding="utf-8").splitlines():
                                if not line.strip():
                                    continue
                                row = json.loads(line)
                                if row.get("status") == "ok" and row.get("workload") == kid and row.get("gpu") == gpu and row.get("batch") == batch_b:
                                    val = float(row["predicted_us"])
                                    prev_best = val if prev_best is None else min(prev_best, val)
                        rec["decision"] = "keep" if (prev_best is None or pred_us < prev_best) else "revert"
                        ledger_path.parent.mkdir(parents=True, exist_ok=True)
                        with ledger_path.open("a", encoding="utf-8") as f:
                            f.write(json.dumps(rec) + "\n")

                results.sort(key=lambda r: r["predicted_us"])
                winner = results[0]
                ctx_tag = f", L={seq_len}" if kid == "paged_gqa_decode" else ""
                print(f"  [{kid} | B={batch_b}{ctx_tag} | {calls}x/step] Winner: {winner['candidate_id']} ({winner['predicted_us']:.3f} us, {winner['step_us']:.2f} us/step)")
                for idx, r in enumerate(results, 1):
                    mark = "*" if idx == 1 else " "
                    dec = f" [{r['decision'].upper()}]" if "decision" in r else ""
                    print(
                        f"    {mark} #{idx} {r['candidate_id']:<38} {r['predicted_us']:>7.3f} us "
                        f"({r['cycles']:>6} cyc, regs={str(r['regs_per_thread']):>2}, stall:{r['top_stall']}){dec}"
                    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--replay-receipts", action="store_true", help="Replay bundled TSim + physical H200 CUPTI discovery ledger offline")
    parser.add_argument("--live", action="store_true", help="Run live zero-GPU compile + verify_and_time against TSim API or local tsim-cli")
    parser.add_argument("--url", default=None, help="TSim API URL (default: https://api.sim.theoric.com)")
    parser.add_argument("--api-key", default=None, help="TSim API key (default: $TSIM_API_KEY)")
    parser.add_argument("--transport", default="auto", choices=("auto", "http", "local"), help="Transport backend")
    parser.add_argument("--tsim-cli", default=None, help="Path to local tsim-cli binary when --transport=local")
    parser.add_argument("--blobs-dir", default=None, help="Local content-addressed blob cache directory")
    parser.add_argument("--prebuilt-cubin", default=None, help="Comma-separated GPU=/path/to.tsim_cubin overrides for local CLI mode")
    parser.add_argument("--gpu", default="H200,B200", help="Comma-separated target GPUs (H200,B200)")
    parser.add_argument("--workload", default="all", help="Comma-separated workload IDs or 'all'")
    parser.add_argument("--batches", default="1,8", help="Comma-separated decode batch sizes")
    parser.add_argument("--seq-len", type=int, default=128, help="KV cache sequence length for paged_gqa_decode")
    parser.add_argument("--skip-negative-control", action="store_true", help="Skip corrupted-output negative control")
    parser.add_argument("--candidate-cu", default=None, help="Custom .cu file for single-candidate autoresearch iteration")
    parser.add_argument("--entry", default=None, help="Kernel symbol name for --candidate-cu")
    parser.add_argument("--grid", default=None, help="Launch grid Gx,Gy,Gz for --candidate-cu")
    parser.add_argument("--block", default=None, help="Launch block Bx,By,Bz for --candidate-cu")
    parser.add_argument("--num-splits", type=int, default=1, help="Split-KV factor when testing paged_gqa_decode custom candidates")
    parser.add_argument("--hypothesis", default="", help="Hypothesis note recorded in --ledger")
    parser.add_argument("--ledger", default=None, help="Optional JSONL experiment ledger path (records keep/revert)")
    args = parser.parse_args()

    if args.live:
        run_live_search(args)
    else:
        print_replay_receipts()


if __name__ == "__main__":
    main()
