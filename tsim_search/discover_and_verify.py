#!/usr/bin/env python3
"""Zero-GPU TSim Kernel Discovery, Variant Ranking & Autoresearch Loop for `Qwen/Qwen3.8-27B` (`v0.6.0`).

Reproduces the full zero-GPU TSim (`https://sim.theoric.com` / `https://api.sim.theoric.com`) workflow
across all 21 `Qwen/Qwen3.8-27B` CUDA kernel families (`50/50` shipped `extern "C" __global__` CUDA entrypoints:
v0.6.0 matrix-streaming GEMV / skinny HMMA / 1-launch SK1K & 2-launch Persistent Zero-Fence Stream-K, non-GEMM decode, full-attention
cross-operator fusions, and v0.4.0 prefill) on calibrated NVIDIA Hopper H200 (`nvidia/h200_sxm`, `sm_90a`)
and Blackwell B200 (`nvidia/b200_sxm`, `sm_100a`) virtual silicon — using Python stdlib only
(`CUDA_VISIBLE_DEVICES=""`).

Workflows:
  A. Offline receipt replay (no GPU, no API key, no model checkpoint):
     python3 tsim_search/discover_and_verify.py --replay-receipts
     python3 tsim_search/discover_and_verify.py --replay-receipts --family matrix

  B. Live zero-GPU compilation (`POST /v2/compile`) + `verify_and_time` on TSim Cloud:
     TSIM_API_KEY="tsim_..." python3 tsim_search/discover_and_verify.py --live --gpu H200,B200
     TSIM_API_KEY="tsim_..." python3 tsim_search/discover_and_verify.py --live --family matrix --gpu H200,B200
     TSIM_API_KEY="tsim_..." python3 tsim_search/discover_and_verify.py --live \\
       --workload streamk_mlp_gate_up_swiglu --gpu H200 --batches 4

  C. Single-candidate autoresearch iteration on a custom `.cu` file:
     TSIM_API_KEY="tsim_..." python3 tsim_search/discover_and_verify.py --live \\
       --workload gemv_l1_w4r1 --candidate-cu my_gemv.cu --entry my_gemv_kernel \\
       --grid 640,1,1 --block 128,1,1 --batches 1 --ledger results.jsonl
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
from tsim_client import SUPPORTED_TARGETS, TSimClient  # noqa: E402
from workloads import PRODUCTION_MATRIX_DISPATCH, WORKLOAD_CATALOG  # noqa: E402

TARGETS: dict[str, tuple[str, str]] = {
    "H200": SUPPORTED_TARGETS["H200"],
    "B200": SUPPORTED_TARGETS["B200"],
    "H100": SUPPORTED_TARGETS["H100"],
    "B300": SUPPORTED_TARGETS["B300"],
}

NVCC_FLAGS = ["-O3", "--ftz=true", "--prec-div=true", "--prec-sqrt=false"]

CALLS_PER_STEP: dict[str, int] = {k: int(v["calls_per_step"]) for k, v in WORKLOAD_CATALOG.items()}

# Complete 50-entrypoint candidate search space inside `theoric_qwen38/csrc/qwen38_27b_kernels.cu`
CANDIDATE_VARIANTS: dict[str, list[dict[str, Any]]] = {
    # --- A. Matrix & Weight-Streaming Decode (v0.6.0, 13 CUDA entrypoints) ---
    "gemv_l1_m1": [
        {
            "entry": "qwen38_gemv_l1_m1_b128",
            "label": "gemv_l1_m1_b128",
            "abi": "splitk11",
            "num_splits": 1,
            "max_m": 1,
            "block": [128, 1, 1],
            "grid_fn": lambda _b, _l, n, _k: [n // 4, 1, 1],
        },
        {
            "entry": "qwen38_gemv_l1_w4r1_m1_b128",
            "label": "gemv_l1_w4r1_m1_b128",
            "abi": "nosplit8",
            "max_m": 1,
            "block": [128, 1, 1],
            "grid_fn": lambda _b, _l, n, _k: [n, 1, 1],
        },
    ],
    "gemv_l1_w4r1": [
        {
            "entry": "qwen38_gemv_l1_w4r1_m1_b128",
            "label": "gemv_l1_w4r1_m1_b128",
            "abi": "nosplit8",
            "max_m": 1,
            "block": [128, 1, 1],
            "grid_fn": lambda _b, _l, n, _k: [n, 1, 1],
        },
        {
            "entry": "qwen38_gemv_l1_w4r1_m4_b128",
            "label": "gemv_l1_w4r1_m4_b128",
            "abi": "nosplit8",
            "max_m": 4,
            "block": [128, 1, 1],
            "grid_fn": lambda _b, _l, n, _k: [n, 1, 1],
        },
        {
            "entry": "qwen38_gemv_l1_m4_b128",
            "label": "gemv_l1_m4_b128",
            "abi": "splitk11",
            "num_splits": 1,
            "max_m": 4,
            "block": [128, 1, 1],
            "grid_fn": lambda _b, _l, n, _k: [n // 4, 1, 1],
        },
    ],
    "skinny_gemm_hmma": [
        {
            "entry": "qwen38_cpasync_hmma_m16_bn32_b128",
            "label": "cpasync_hmma_m16_bn32_s1",
            "abi": "splitk11",
            "num_splits": 1,
            "max_m": 16,
            "block": [128, 1, 1],
            "grid_fn": lambda _b, _l, n, _k: [n // 32, 1, 1],
        },
        {
            "entry": "qwen38_cpasync_hmma_m16_bn32_b128",
            "label": "cpasync_hmma_m16_bn32_s4",
            "abi": "splitk11",
            "num_splits": 4,
            "max_m": 16,
            "block": [128, 1, 1],
            "grid_fn": lambda _b, _l, n, _k: [n // 32, 4, 1],
        },
        {
            "entry": "qwen38_cpasync_v6_hmma_m16_bn32_b128",
            "label": "cpasync_v6_hmma_m16_bn32_s4",
            "abi": "splitk11",
            "num_splits": 4,
            "max_m": 16,
            "block": [128, 1, 1],
            "grid_fn": lambda _b, _l, n, _k: [n // 32, 4, 1],
        },
        {
            "entry": "qwen38_cpasync_warpk4_m16_bn8_b128",
            "label": "cpasync_warpk4_m16_bn8",
            "abi": "nosplit8",
            "max_m": 16,
            "block": [128, 1, 1],
            "grid_fn": lambda _b, _l, n, _k: [n // 8, 1, 1],
        },
    ],
    "mlp_gate_up_swiglu_decode": [
        {
            "entry": "qwen38_mlp_gate_up_swiglu_l1_m1_b128",
            "label": "mlp_swiglu_l1_m1_b128",
            "max_m": 1,
            "block": [128, 1, 1],
            "grid_fn": lambda _b, _l, n, _k: [n // 4, 1, 1],
        },
        {
            "entry": "qwen38_mlp_gate_up_swiglu_l1_m4_b128",
            "label": "mlp_swiglu_l1_m4_b128",
            "max_m": 4,
            "block": [128, 1, 1],
            "grid_fn": lambda _b, _l, n, _k: [n // 4, 1, 1],
        },
        {
            "entry": "qwen38_mlp_gate_up_swiglu_cpasync_m16_bn16_b64",
            "label": "mlp_swiglu_cpasync_m16_bn16_b64",
            "max_m": 16,
            "block": [64, 1, 1],
            "grid_fn": lambda _b, _l, n, _k: [n // 16, 1, 1],
        },
    ],
    "streamk_mlp_gate_up_swiglu": [
        {
            "entry": "qwen38_streamk_mlp_gate_up_swiglu_m16_bn32_b128",
            "fixup_entry": "qwen38_streamk_mlp_swiglu_fixup_bf16",
            "label": "streamk_mlp_m16_bn32_G7",
            "kind": "streamk_2launch",
            "num_ctas": 7,
            "max_m": 16,
            "block": [128, 1, 1],
            "grid_fn": lambda _b, _l, _n, _k: [7, 1, 1],
            "fixup_block": [128, 1, 1],
            "fixup_grid_fn": lambda _b, _l, n, _k: [n // 32, 1, 1],
        },
        {
            "entry": "qwen38_streamk_mlp_gate_up_swiglu_m16_bn32_b128",
            "fixup_entry": "qwen38_streamk_mlp_swiglu_fixup_bf16",
            "label": "streamk_mlp_m16_bn32_G10",
            "kind": "streamk_2launch",
            "num_ctas": 10,
            "max_m": 16,
            "block": [128, 1, 1],
            "grid_fn": lambda _b, _l, _n, _k: [10, 1, 1],
            "fixup_block": [128, 1, 1],
            "fixup_grid_fn": lambda _b, _l, n, _k: [n // 32, 1, 1],
        },
        {
            "entry": "qwen38_streamk_mlp_gate_up_swiglu_m16_bn32_b128",
            "fixup_entry": "qwen38_streamk_mlp_swiglu_fixup_bf16",
            "label": "streamk_mlp_m16_bn32_G53",
            "kind": "streamk_2launch",
            "num_ctas": 53,
            "max_m": 16,
            "block": [128, 1, 1],
            "grid_fn": lambda _b, _l, _n, _k: [53, 1, 1],
            "fixup_block": [128, 1, 1],
            "fixup_grid_fn": lambda _b, _l, n, _k: [n // 32, 1, 1],
        },
        {
            "entry": "qwen38_sk1k_mlp_gate_up_swiglu_m16_bn32_b128",
            "label": "sk1k_mlp_m16_bn32_1launch",
            "kind": "sk1k_1launch",
            "max_m": 16,
            "block": [128, 1, 1],
            "grid_fn": lambda _b, _l, n, _k: [max(1, n // 32), 1, 1],
        },
    ],
    # --- B. Non-GEMM Decode & Full-Attention Fusions (v0.2.0 / v0.3.0, 33 CUDA entrypoints) ---
    "rms_norm_0": [
        {"entry": "qwen38_rmsnorm0_b640_v8", "block": [640, 1, 1], "grid_fn": lambda b, _l: [b, 1, 1]},
    ],
    "rms_norm_1": [
        {"entry": "qwen38_rmsnorm1_b640_v8", "abi": "out_of_place", "block": [640, 1, 1], "grid_fn": lambda b, _l: [b, 1, 1]},
        {"entry": "qwen38_rmsnorm1_inplace_b640_v8", "abi": "inplace", "block": [640, 1, 1], "grid_fn": lambda b, _l: [b, 1, 1]},
    ],
    "rms_norm_3": [
        {"entry": "qwen38_rmsnorm3_b640_v8", "block": [640, 1, 1], "grid_fn": lambda b, _l: [b, 1, 1]},
    ],
    "gated_delta_rule": [
        {"entry": "qwen38_gdn_8tile_b128", "abi": "std", "block": [128, 1, 1], "grid_fn": lambda b, _l: [8, 48 * b, 1]},
        {"entry": "qwen38_gdn_4tile_b128", "abi": "std", "block": [128, 1, 1], "grid_fn": lambda b, _l: [4, 48 * b, 1]},
        {"entry": "qwen38_gdn_flex_8tile_b128", "abi": "flex", "block": [128, 1, 1], "grid_fn": lambda b, _l: [8, 48 * b, 1]},
        {"entry": "qwen38_gdn_flex_4tile_b128", "abi": "flex", "block": [128, 1, 1], "grid_fn": lambda b, _l: [4, 48 * b, 1]},
    ],
    "causal_conv1d": [
        {"entry": "qwen38_conv1d_g80_b64_c2", "abi": "sd_std", "block": [64, 1, 1], "grid_fn": lambda b, _l: [b, 80, 1]},
        {"entry": "qwen38_conv1d_flex_g80_b64_c2", "abi": "sd_flex", "block": [64, 1, 1], "grid_fn": lambda b, _l: [b, 80, 1]},
        {"entry": "qwen38_conv1d_ds_g40_b64_c4", "abi": "ds_fast", "block": [64, 1, 1], "grid_fn": lambda b, _l: [b, 40, 1]},
    ],
    "rmsnorm_gated_silu": [
        {"entry": "qwen38_rmsnorm_gated_g12_b128", "block": [128, 1, 1], "grid_fn": lambda b, _l: [12 * b, 1, 1]},
        {"entry": "qwen38_rmsnorm_gated_g6_b256", "block": [256, 1, 1], "grid_fn": lambda b, _l: [6 * b, 1, 1]},
    ],
    "qk_rmsnorm_mrope_gate": [
        {"entry": "qwen38_qk_rmsnorm_mrope_g14_b64", "abi": "std", "block": [64, 1, 1], "grid_fn": lambda b, _l: [b, 14, 1]},
        {"entry": "qwen38_qk_rmsnorm_mrope_g7_b128", "abi": "std", "block": [128, 1, 1], "grid_fn": lambda b, _l: [b, 7, 1]},
        {"entry": "qwen38_qk_rmsnorm_mrope_flex_g14_b64", "abi": "flex", "block": [64, 1, 1], "grid_fn": lambda b, _l: [b, 14, 1]},
        {"entry": "qwen38_qk_rmsnorm_mrope_flex_g7_b128", "abi": "flex", "block": [128, 1, 1], "grid_fn": lambda b, _l: [b, 7, 1]},
    ],
    "sliced_swiglu": [
        {"entry": "qwen38_swiglu_2d_g17_b128_v1", "block": [128, 1, 1], "grid_fn": lambda b, _l: [17, b, 1]},
        {"entry": "qwen38_swiglu_2d_g34_b64_v1", "block": [64, 1, 1], "grid_fn": lambda b, _l: [34, b, 1]},
        {"entry": "qwen38_swiglu_2d_prefill_b128", "block": [128, 1, 1], "grid_fn": lambda b, _l: [b, 17, 1]},
    ],
    "attn_sigmoid_gate": [
        {"entry": "qwen38_sigmoid_gate_g6_b128_v1", "abi": "std", "block": [128, 1, 1], "grid_fn": lambda b, _l: [6 * b, 1, 1]},
        {"entry": "qwen38_sigmoid_gate_flex_g6_b128", "abi": "flex", "block": [128, 1, 1], "grid_fn": lambda b, _l: [6, b, 1]},
        {"entry": "qwen38_sigmoid_gate_prefill_b128", "abi": "flex", "block": [128, 1, 1], "grid_fn": lambda b, _l: [b, 6, 1]},
    ],
    "gdn_fused_superkernel": [
        {"entry": "qwen38_gdn_fused_ba_rmsnorm_silu_b512", "abi": "std", "block": [512, 1, 1], "grid_fn": lambda b, _l: [1, 48 * b, 1]},
        {"entry": "qwen38_gdn_fused_ba_rmsnorm_silu_b256", "abi": "std", "block": [256, 1, 1], "grid_fn": lambda b, _l: [1, 48 * b, 1]},
        {"entry": "qwen38_gdn_fused_flex_b512", "abi": "flex", "block": [512, 1, 1], "grid_fn": lambda b, _l: [1, 48 * b, 1]},
        {"entry": "qwen38_gdn_fused_flex_b256", "abi": "flex", "block": [256, 1, 1], "grid_fn": lambda b, _l: [1, 48 * b, 1]},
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
    # --- C. Prefill Kernels (v0.4.0, 4 dedicated CUDA entrypoints) ---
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


def all_shipped_entrypoints() -> set[str]:
    """Return the set of all CUDA kernel symbols covered by `CANDIDATE_VARIANTS`."""
    syms: set[str] = set()
    for variants in CANDIDATE_VARIANTS.values():
        for v in variants:
            syms.add(v["entry"])
            if v.get("fixup_entry"):
                syms.add(v["fixup_entry"])
    return syms


def _eval_grid(var: dict[str, Any], batch_b: int, seq_len: int, matrix_n: int, matrix_k: int) -> list[int]:
    fn = var["grid_fn"]
    if fn.__code__.co_argcount == 4:
        return fn(batch_b, seq_len, matrix_n, matrix_k)
    return fn(batch_b, seq_len)


def build_fixture(
    client: TSimClient,
    kid: str,
    batch_b: int,
    seq_len: int = 128,
    include_pad_slot: bool = False,
    include_k_out: bool = False,
    matrix_n: int = 640,
    matrix_k: int = 1024,
    has_residual: bool = False,
    variant_abi: str | None = None,
) -> dict[str, Any]:
    """Stage deterministic input tensors and compute pure-Python FP32/BF16 oracle outputs."""

    def stage(raw: bytes, dtype: str, shape: list[int], access: str) -> dict[str, Any]:
        bref = client.ensure_blob_bytes(raw)["ref"]
        return {"blob_ref": bref, "dtype": dtype, "shape": shape, "access": access}

    if kid in ("gemv_l1_m1", "gemv_l1_w4r1", "skinny_gemm_hmma"):
        M = batch_b
        N = matrix_n
        K = matrix_k
        hr = 1 if has_residual else 0
        seed = 15000 + M * 101 + N * 17 + K + hr * 11
        x_raw = ref.det_uniform_bf16(seed + 1, M * K, -1.25, 1.25)
        w_raw = ref.det_uniform_bf16(seed + 2, N * K, -0.25, 0.25)
        res_raw = ref.det_uniform_bf16(seed + 3, M * N, -1.0, 1.0)
        oracle = ref.oracle_linear_bf16(x_raw, w_raw, res_raw, M, N, K, has_residual=bool(hr))
        y_nan = ref.make_qnan_bf16_bytes(M * N)
        max_splits = 4
        part_elems = max(1, max_splits * M * N)
        sem_elems = max(1, N // 4)
        buffers = {
            "X": stage(x_raw, "bf16", [M * K], "ro"),
            "W": stage(w_raw, "bf16", [N * K], "ro"),
            "RES": stage(res_raw, "bf16", [M * N], "ro"),
            "Y": stage(y_nan, "bf16", [M * N], "rw"),
            "PART": stage(bytes(4 * part_elems), "fp32", [part_elems], "rw"),
            "SEM": stage(bytes(4 * sem_elems), "int32", [sem_elems], "rw"),
        }

        def args_fn(v: dict[str, Any]) -> list[Any]:
            abi = v.get("abi", "nosplit8")
            if abi == "splitk11":
                ns = int(v.get("num_splits", 1))
                return [
                    "buf:X", "buf:W", "buf:RES", "buf:Y", "buf:PART", "buf:SEM",
                    {"u32": M}, {"u32": N}, {"u32": K}, {"u32": ns}, {"u32": hr},
                ]
            return [
                "buf:X", "buf:W", "buf:RES", "buf:Y",
                {"u32": M}, {"u32": N}, {"u32": K}, {"u32": hr},
            ]

        dtypes = {"Y": "bf16"}

    elif kid in ("mlp_gate_up_swiglu_decode", "streamk_mlp_gate_up_swiglu"):
        M = batch_b
        N_half = matrix_n
        K = matrix_k
        seed = 18000 + M * 89 + N_half * 13 + K
        x_raw = ref.det_uniform_bf16(seed + 1, M * K, -1.25, 1.25)
        w_raw = ref.det_uniform_bf16(seed + 2, (2 * N_half) * K, -0.25, 0.25)
        oracle = ref.oracle_mlp_gate_up_swiglu_bf16(x_raw, w_raw, M, N_half, K)
        y_nan = ref.make_qnan_bf16_bytes(M * N_half)
        buffers = {
            "X": stage(x_raw, "bf16", [M * K], "ro"),
            "W": stage(w_raw, "bf16", [(2 * N_half) * K], "ro"),
            "Y": stage(y_nan, "bf16", [M * N_half], "rw"),
        }
        if kid == "streamk_mlp_gate_up_swiglu":
            # Worst-case SK_PART capacity across G <= 64, poisoned with FP32 qNaN (0x7FC00000)
            max_g = 64
            sk_elems = 2 * max_g * M * 64
            sem_elems = max(1, N_half // 32)
            buffers["SK_PART"] = stage(ref.make_qnan_fp32_bytes(sk_elems), "fp32", [sk_elems], "rw")
            buffers["SEM"] = stage(bytes(4 * sem_elems), "int32", [sem_elems], "rw")

            def args_fn(v: dict[str, Any]) -> list[Any]:
                if v.get("kind") == "sk1k_1launch":
                    return [
                        "buf:X", "buf:W", "buf:Y", "buf:SK_PART", "buf:SEM",
                        {"u32": M}, {"u32": N_half}, {"u32": K},
                    ]
                return [
                    "buf:X", "buf:W", "buf:Y", "buf:SK_PART",
                    {"u32": M}, {"u32": N_half}, {"u32": K},
                ]

            def fixup_args_fn(v: dict[str, Any]) -> list[Any]:
                num_ctas = int(v.get("num_ctas", 53))
                num_k_tiles = K // 64
                return [
                    "buf:SK_PART", "buf:Y",
                    {"u32": M}, {"u32": N_half}, {"u32": num_k_tiles}, {"u32": num_ctas},
                ]
        else:
            def args_fn(_v: dict[str, Any]) -> list[Any]:
                return ["buf:X", "buf:W", "buf:Y", {"u32": M}, {"u32": N_half}, {"u32": K}]

            fixup_args_fn = None

        dtypes = {"Y": "bf16"}

    elif kid == "rms_norm_0":
        in_x = ref.det_uniform_bf16(91 + batch_b, 5120 * batch_b, -2.0, 2.0)
        w = ref.det_uniform_bf16(92, 5120, -0.5, 0.5)
        oracle = ref.oracle_rms_norm_0(in_x, w, batch_b)
        buffers = {
            "in_x": stage(in_x, "bf16", [5120 * batch_b], "ro"),
            "w": stage(w, "bf16", [5120], "ro"),
            "out_y": stage(bytes(len(oracle["out_y"])), "bf16", [5120 * batch_b], "rw"),
        }
        args_fn = lambda _v: ["buf:in_x", "buf:w", "buf:out_y", {"u32": batch_b}, {"f32": 1e-6}]
        dtypes = {"out_y": "bf16"}

    elif kid == "rms_norm_1":
        in0 = ref.det_uniform_bf16(101 + batch_b, 5120 * batch_b, -2.0, 2.0)
        in1 = ref.det_uniform_bf16(102 + batch_b, 5120 * batch_b, -2.0, 2.0)
        w = ref.det_uniform_bf16(103, 5120, -0.5, 0.5)
        if variant_abi == "inplace":
            oracle = ref.oracle_rms_norm_1_inplace(in0, in1, w, batch_b)
            buffers = {
                "x_inout": stage(in0, "bf16", [5120 * batch_b], "rw"),
                "residual_inout": stage(in1, "bf16", [5120 * batch_b], "rw"),
                "w": stage(w, "bf16", [5120], "ro"),
            }
            args_fn = lambda _v: ["buf:x_inout", "buf:residual_inout", "buf:w", {"u32": batch_b}, {"f32": 1e-6}]
            dtypes = {"x_inout": "bf16", "residual_inout": "bf16"}
        else:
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

        def args_fn(v: dict[str, Any]) -> list[Any]:
            if v.get("abi") == "flex":
                return [
                    "buf:mixed_qkv", "buf:a", "buf:b", "buf:A_log", "buf:dt_bias",
                    "buf:o", "buf:ht", "buf:slots",
                    {"u64": qkv_stride}, {"u64": 48}, {"u64": 48}, {"u64": state_stride},
                    {"i32": 1}, {"f32": scale},
                ]
            return [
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
        is_ds = variant_abi == "ds_fast"
        dim_s = 3 if is_ds else 1
        tap_s = 1 if is_ds else 10240
        oracle = ref.oracle_causal_conv1d(
            x, w, cs, slots, o_init, batch_b,
            x_tok_stride=x_stride, o_tok_stride=x_stride, conv_slot_stride=conv_stride,
            conv_dim_stride=dim_s, conv_tap_stride=tap_s, min_valid_slot=1,
        )
        buffers = {
            "x": stage(x, "bf16", [x_stride * batch_b], "ro"),
            "w": stage(w, "bf16", [10240 * 4], "ro"),
            "conv_state": stage(cs, "bf16", [conv_elems], "rw"),
            "slots": stage(slots, "int32", [batch_b], "ro"),
            "o": stage(o_init, "bf16", [x_stride * batch_b], "rw"),
        }

        def args_fn(v: dict[str, Any]) -> list[Any]:
            abi = v.get("abi", "sd_std")
            if abi == "ds_fast":
                return [
                    "buf:x", "buf:w", "buf:conv_state", "buf:slots", "buf:o",
                    {"u64": x_stride}, {"u64": x_stride}, {"u64": conv_stride}, {"i32": 1}, {"u32": batch_b},
                ]
            if abi == "sd_flex":
                return [
                    "buf:x", "buf:w", "buf:conv_state", "buf:slots", "buf:o",
                    {"u64": x_stride}, {"u64": x_stride}, {"u64": conv_stride},
                    {"u64": 1}, {"u64": 10240}, {"i32": 1}, {"u32": batch_b},
                ]
            return [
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

        def args_fn(v: dict[str, Any]) -> list[Any]:
            base = [
                "buf:q_gate", "buf:k_in", "buf:q_out", "buf:k_out", "buf:gate_out",
                "buf:wq", "buf:wk", "buf:cos_sin", "buf:positions",
                {"u32": 12288}, {"u32": 1024}, {"u32": 6144}, {"u32": 1024}, {"u32": 6144},
                {"u32": 64}, {"u32": pos_stride_m},
            ]
            if v.get("abi") == "flex":
                base += [{"u32": 0}, {"u32": 0}, {"f32": 1e-6}]
            return base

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

        def args_fn(v: dict[str, Any]) -> list[Any]:
            if v.get("abi") == "flex":
                return ["buf:attn_out", "buf:gate", "buf:out", {"u64": 6144}]
            return ["buf:attn_out", "buf:gate", "buf:out"]

        dtypes = {"out": "bf16"}

    elif kid == "gdn_fused_superkernel":
        qkv_stride = 16384
        z_stride = 6144
        state_stride = 786432
        state_elems = (batch_b + 1) * state_stride
        qkv = ref.det_uniform_bf16(901 + batch_b, qkv_stride * batch_b, -1.5, 1.5)
        z = ref.det_uniform_bf16(902 + batch_b, z_stride * batch_b, -2.0, 2.0)
        ba = ref.det_uniform_bf16(903 + batch_b, 96 * batch_b, -1.5, 1.5)
        # Split packed_ba into contiguous b_ten [B, 48] & a_ten [B, 48] for flex ABI
        ba_vals = ref.unpack_bf16(ba)
        b_list: list[float] = []
        a_list: list[float] = []
        for t in range(batch_b):
            b_list.extend(ba_vals[t * 96 : t * 96 + 48])
            a_list.extend(ba_vals[t * 96 + 48 : t * 96 + 96])
        b_raw = ref.pack_bf16(b_list)
        a_raw = ref.pack_bf16(a_list)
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
            "b_ten": stage(b_raw, "bf16", [48 * batch_b], "ro"),
            "a_ten": stage(a_raw, "bf16", [48 * batch_b], "ro"),
            "A_log": stage(A_log, "fp32", [48], "ro"),
            "dt_bias": stage(dt_bias, "bf16", [48], "ro"),
            "w_norm": stage(w_norm, "bf16", [128], "ro"),
            "out": stage(bytes(len(oracle["out"])), "bf16", [6144 * batch_b], "rw"),
            "h0": stage(h0, "fp32", [state_elems], "ro"),
            "ht": stage(h0, "fp32", [state_elems], "rw"),
            "slots": stage(slots, "int32", [batch_b], "ro"),
        }

        def args_fn(v: dict[str, Any]) -> list[Any]:
            if v.get("abi") == "flex":
                return [
                    "buf:mixed_qkv", "buf:z", "buf:b_ten", "buf:a_ten",
                    "buf:A_log", "buf:dt_bias", "buf:w_norm",
                    "buf:out", "buf:ht", "buf:slots",
                    {"u64": qkv_stride}, {"u64": z_stride}, {"u64": 48}, {"u64": 48},
                    {"u64": state_stride}, {"i32": 1}, {"f32": scale}, {"f32": 1e-6},
                ]
            return [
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
        # Public sim-protocol v1 LaunchArg requires `{"u64": 0}` for null pointers (not `{"ptr": 0}`)
        k_out_arg: Any = "buf:k_out" if include_k_out else {"u64": 0}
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
            # Public sim-protocol v1 DType uses `int32` (not `uint32`) for 32-bit integer buffers
            "semaphores": stage(bytes(4 * sem_elems), "int32", [sem_elems], "rw"),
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
            rem = total_tokens - 3
            step = rem // (batch_b - 1)
            qsl_vals = [0, 3]
            for _ in range(1, batch_b - 1):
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
                {"i32": -1}, {"i32": 0}, {"u32": 1},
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
                {"i32": -1}, {"i32": 0},
            ]
            dtypes = {
                "conv_state": "bf16", "q_out": "bf16", "k_out": "bf16",
                "v_out": "bf16", "g_out": "fp32", "beta_out": "fp32",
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
            "q_out": "bf16", "k_out": "bf16", "v_out": "bf16",
            "g_out": "fp32", "beta_out": "fp32",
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
    res_obj: dict[str, Any] = {
        "buffers": buffers,
        "oracle_bytes": oracle,
        "expected_refs": expected_refs,
        "args_fn": args_fn,
        "dtypes": dtypes,
        "atol": float(WORKLOAD_CATALOG[kid]["atol"]),
        "rtol": float(WORKLOAD_CATALOG[kid]["rtol"]),
    }
    if kid == "streamk_mlp_gate_up_swiglu":
        res_obj["fixup_args_fn"] = fixup_args_fn
    return res_obj


def print_workload_catalog(family: str = "all") -> None:
    print("=" * 102)
    print(f"THEORIC Qwen/Qwen3.8-27B WORKLOAD CATALOG ({len(WORKLOAD_CATALOG)} families, {len(all_shipped_entrypoints())} shipped CUDA entrypoints)")
    print("=" * 102)
    for kid, meta in WORKLOAD_CATALOG.items():
        if family != "all" and meta["group"] != family:
            continue
        entries = sorted({v["entry"] for v in CANDIDATE_VARIANTS[kid]} | {v["fixup_entry"] for v in CANDIDATE_VARIANTS[kid] if v.get("fixup_entry")})
        print(f"\n[{meta['group'].upper():8s}] {kid} ({meta['phase']}, {meta['calls_per_step']}x/step)")
        print(f"  Shapes     : {meta['production_shapes']}")
        print(f"  TSim proxy : {meta['tsim_proxy_shape']}")
        print(f"  Baseline   : {meta['baseline']}")
        print(f"  Oracle     : {meta['oracle']} (atol={meta['atol']}, rtol={meta['rtol']})")
        print(f"  Entries    : {', '.join(entries)}")
        print(f"  Dispatch   : {meta['dispatch_decision']}")
    if family in ("all", "matrix"):
        print("\n--- Shape-Dependent Production Matrix Dispatch & cuBLASLt Fallback (ext.py) ---")
        for row in PRODUCTION_MATRIX_DISPATCH:
            print(f"  {row['workload']:<36} | B=1: {row['B=1']} | B=2..4: {row['B=2..4']} | B=5..16: {row['B=5..16']}")


def print_replay_receipts(
    ledger_path: Path = BUNDLED_LEDGER,
    family: str = "all",
    as_json: bool = False,
) -> None:
    """Print archived TSim H200/B200 + physical H200 CUPTI & E2E evidence (zero GPU / zero API key)."""
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    if as_json:
        print(json.dumps(ledger["aggregate_metrics"], indent=2))
        return

    print("=" * 104)
    print(
        f"THEORIC TSim ZERO-GPU KERNEL DISCOVERY & SIM-TO-SILICON LEDGER — Qwen/Qwen3.8-27B "
        f"(v{ledger.get('package_version', '0.5.1')}, kernels v{ledger.get('kernels_version', '0.5.0')})"
    )
    print("MODE: [ARCHIVED RECEIPT REPLAY] — Replaying bundled TSim + physical H200/B200 receipts offline")
    print("=" * 104)

    neg = ledger["negative_control"]
    neg_all = ledger.get("negative_controls_all") or {}
    print(
        f"[Archived Negative Controls] {neg['job_id']}: status={neg.get('status')} "
        f"(corrupted BF16 output rejected={neg.get('verified_rejection')}) | "
        f"qNaN-poisoned Stream-K SK_PART verified={neg_all.get('gemm_v2_nan_poisoned_sk_part_verified')} | "
        f"PAD_SLOT_ID=-1 max_err={((neg_all.get('full_attn_pad_slot_safety_b4') or {}).get('k_cache_accuracy') or {}).get('max_abs_err')}\n"
    )

    if family in ("all", "matrix"):
        e2e_ver = "v0.6.0" if "e2e_h200_v060_ab" in ledger else "v0.5.0"
        e2e = ledger.get("e2e_h200_v060_ab") or ledger.get("e2e_h200_v050_ab") or {}
        if e2e:
            print(f"--- [ARCHIVED] Physical H200 64-Layer End-to-End Throughput ({e2e_ver}, BF16, TP=1, FULL CUDA Graphs) ---")
            print(f"{'Batch':<6} {'vLLM Stock':>11} {'vLLM Ours':>11} {'vLLM Gain':>10} {'SGL Stock':>11} {'SGL Ours':>11} {'SGL Gain':>10}")
            for b in ("1", "2", "4", "8", "16"):
                vd = e2e["vllm"]["decode"][b]
                sd = e2e["sglang"]["decode"][b]
                print(
                    f"B={b:<4} {vd['stock_e2e_tok_s']:>10.2f} {vd['e2e_tok_s']:>11.2f} {vd['e2e_gain_pct']:>+9.2f}% "
                    f"{sd['stock_e2e_tok_s']:>11.2f} {sd['e2e_tok_s']:>11.2f} {sd['e2e_gain_pct']:>+9.2f}%"
                )
            print(
                f"  Greedy parity ({e2e_ver}, GEMM=1): vLLM 128-tok={e2e['vllm']['exact_128_matches']} "
                f"(GEMM=0: {e2e['vllm']['non_gemm_only_baseline']['exact_128_matches']}), "
                f"SGLang 128-tok={e2e['sglang']['exact_128_matches']}; "
                f"2048-tok prefill->32-tok decode: vLLM={e2e['vllm']['long_2048_match']}, SGLang={e2e['sglang']['long_2048_match']}\n"
            )

        g2 = ledger.get("gemm_v2_v050_tsim_and_h200") or {}
        if g2:
            print("--- [ARCHIVED] Matrix-Streaming Decode (v0.5.0: Stream-K MLP, w4r1 GEMV, cp.async HMMA, cuBLASLt) ---")
            print("  64-Layer Estimated Matrix Step on Physical H200 (32 ns Cold-L2 CUPTI, 257 matrix ops/step):")
            print(f"  {'Batch':<6} {'Stock ms':>9} {'v0.5.0 ms':>10} {'Saved us':>10} {'Speedup':>8}  Primary MLP / Linear Dispatch")
            for row in g2["h200_64layer_matrix_step_summary"]:
                disp = row["dispatch"]
                print(
                    f"  B={row['B']:<4} {row['stock_matrix_step_ms']:>9.3f} {row['v050_matrix_step_ms']:>10.3f} "
                    f"{-row['v050_saved_us']:>+9.1f} {row['v050_matrix_speedup_x']:>7.3f}x  "
                    f"{disp['mlp_gate_up_swiglu']} / {disp['mlp_down']}"
                )
            print("\n  TSim H200/B200 v0.5.0 Matrix Verification Summary (48/48 passed, qNaN-poisoned SK_PART):")
            for gpu in ("H200", "B200"):
                g_rows = [r for r in g2["tsim_results"] if r["gpu"] == gpu]
                by_fam: dict[str, list[dict[str, Any]]] = {}
                for r in g_rows:
                    by_fam.setdefault(r["family"], []).append(r)
                for fam, frows in sorted(by_fam.items()):
                    best = min(frows, key=lambda x: x["predicted_us"])
                    print(
                        f"    {gpu} {fam:<28} ({len(frows):2d} jobs): best={best['entry']:<52} "
                        f"{best['cycles']:>6} cyc ({best['predicted_us']:>6.3f} us, max_err={best['max_abs_err']})"
                    )
            print()

    if family in ("all", "non_gemm"):
        cands = ledger["tier1_and_tier2_tsim"]["cuda_candidates"]
        bases = {(b["kid"], b["gpu"], b["batch"]): b for b in ledger["tier1_and_tier2_tsim"]["vllm_ptx_baselines"]}
        for gpu in ("H200", "B200"):
            arch = ledger["simulator_targets"][gpu]["arch"]
            print(f"--- [ARCHIVED] Non-GEMM Tier-1 & Tier-2 TSim Winners on {gpu} ({arch}, Batch B=1) ---")
            print(f"{'Workload':<24} {'Winning Entry':<38} {'vLLM us':>8} {'Ours us':>8} {'Speedup':>8} {'Regs':>7} {'Top SASS Stall'}")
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

    if family in ("all", "full_attn"):
        fa = ledger["full_attention_tsim"]
        print("--- [ARCHIVED] Full-Attention Target 1 (`qkv_rmsnorm_mrope_kvcache`, 16x/tok) TSim Ranking ---")
        for gpu in ("H200", "B200"):
            for b in (1, 8):
                rows = [r for r in fa["target1_qkv_mrope_kvcache"] if r["gpu"] == gpu and r["batch"] == b]
                best = min((r for r in rows if r["launches"] == 1), key=lambda r: r["predicted_us"])
                base = next(r for r in rows if r["variant"] == "vllm_2launch_qk_plus_cache")
                print(
                    f"  {gpu} B={b}: winner={best['variant']:<36} "
                    f"vLLM_2op={base['predicted_us']:.3f} us -> {best['predicted_us']:.3f} us ({best['speedup_vs_vllm']:.2f}x)"
                )
        print("\n--- [ARCHIVED] Full-Attention Target 2 (`paged_gqa_decode` 6:1 GQA + Atomic Split-KV) ---")
        for row in fa["target2_gqa6_d256_summary"]:
            ef = row.get("epilogue_fusion_speedup")
            ef_str = f", epilogue_fusion={ef:.2f}x" if ef is not None else ""
            print(
                f"  {row['gpu']} (B={row['batch']}, L={row['seq_len']:<4}): "
                f"winner={row['winner_gated']:<24} {row['winner_gated_us']:>7.3f} us "
                f"(max_ulp={row['max_ulp_vs_fp32']}{ef_str})"
            )
        print()

    if family in ("all", "prefill"):
        pq = ledger.get("prefill_h200_b200_quickstart") or {}
        if pq:
            print("--- [ARCHIVED] Prefill 64-Layer Non-GEMM Totals on Physical H200 & B200 (Cold-L2, Zero Spills) ---")
            for g in ("H200", "B200"):
                if g not in pq:
                    continue
                print(f"  {pq[g]['gpu']} (prebuilt .so load={pq[g]['ext_load_ms']} ms):")
                for n_k, t in pq[g]["prefill_64layer_non_gemm_totals_cold_ms"].items():
                    print(
                        f"    N={n_k:<4}: vLLM {t['vllm_stock_ms']:>5.2f}->{t['vllm_theoric_ms']:>5.2f} ms ({t['vllm_speedup']:.2f}x) | "
                        f"SGLang {t['sglang_stock_ms']:>5.2f}->{t['sglang_theoric_ms']:>5.2f} ms ({t['sglang_speedup']:.2f}x)"
                    )
            print()

    # Always show the separated Simulator-to-Silicon Audit summary
    agg = ledger.get("aggregate_metrics") or {}
    if agg:
        na = agg["numerical_agreement"]
        pa = agg["performance_prediction_accuracy_h200"]
        ra = agg["candidate_ranking_accuracy_h200"]
        print("--- [ARCHIVED] Simulator-to-Silicon Transfer Audit on Physical NVIDIA H200 (32 ns CUPTI) ---")
        print("  1. Numerical Agreement (Bit-Exact SHA-256 vs Tolerance-Based FP32 allclose):")
        print(f"     Tier-1/2 Non-GEMM : {na['tier1_tier2_non_gemm']['bit_exact_sha256']} bit-exact SHA-256 ({na['tier1_tier2_non_gemm']['tolerance_pass']} tolerance)")
        print(f"     Full-Attention    : {na['full_attention']['bit_exact_sha256']} bit-exact SHA-256 (100.0%)")
        print(f"     GEMM v1           : {na['gemm_v1']['bit_exact_sha256']} bit-exact ({na['gemm_v1']['linear_only_bit_exact']} linear; {na['gemm_v1']['swiglu_tolerance_only']} SwiGLU tol-only) | {na['gemm_v1']['tolerance_pass']} tol pass")
        print(f"     GEMM v2 (v0.5.0)  : {na['gemm_v2_v050']['bit_exact_sha256']} bit-exact ({na['gemm_v2_v050']['linear_and_w4r1_bit_exact']} linear/w4r1; {na['gemm_v2_v050']['streamk_swiglu_tolerance_only']} Stream-K SwiGLU tol-only) | {na['gemm_v2_v050']['tolerance_pass']} tol pass")
        print(f"     GEMM v3 (V5 exp.) : {na['gemm_v3_v5_experimental']['bit_exact_sha256']} bit-exact ({na['gemm_v3_v5_experimental']['non_swiglu_bit_exact']} non-SwiGLU; {na['gemm_v3_v5_experimental']['swiglu_tolerance_only']} SwiGLU tol-only) | {na['gemm_v3_v5_experimental']['tolerance_pass']} FP32 allclose")
        print(f"     Production Total  : {na['production_total']['bit_exact_sha256']} ({na['production_total']['bit_exact_pct']}%) bit-exact | {na['production_total']['tolerance_pass']} (100.0%) tolerance pass")
        print("  2. Performance Prediction Accuracy (TSim predicted us vs Physical H200 CUPTI median us):")
        print(f"     GEMM v2 (v0.5.0)       (n={pa['gemm_v2_v050_cold_l2']['paired_samples']:2d}): MAPE={pa['gemm_v2_v050_cold_l2']['mape_pct']:>5.2f}%, median APE={pa['gemm_v2_v050_cold_l2']['median_ape_pct']:>5.2f}%, ratio={pa['gemm_v2_v050_cold_l2']['mean_pred_to_hw_ratio']:.3f}")
        print(f"     Tier-1/2 Non-GEMM      (n={pa['tier1_tier2_non_gemm_cold_l2']['paired_samples']:2d}): MAPE={pa['tier1_tier2_non_gemm_cold_l2']['mape_pct']:>5.2f}%, median APE={pa['tier1_tier2_non_gemm_cold_l2']['median_ape_pct']:>5.2f}%, ratio={pa['tier1_tier2_non_gemm_cold_l2']['mean_pred_to_hw_ratio']:.3f}")
        print(f"     GEMM v1                (n={pa['gemm_v1_cold_l2']['paired_samples']:2d}): MAPE={pa['gemm_v1_cold_l2']['mape_pct']:>5.2f}%, median APE={pa['gemm_v1_cold_l2']['median_ape_pct']:>5.2f}%, ratio={pa['gemm_v1_cold_l2']['mean_pred_to_hw_ratio']:.3f}")
        print(f"     Full-Attn Target 1     (n={pa['full_attention_target1_graph_cold']['paired_samples']:2d}): MAPE={pa['full_attention_target1_graph_cold']['mape_pct']:>5.2f}%, median APE={pa['full_attention_target1_graph_cold']['median_ape_pct']:>5.2f}%, ratio={pa['full_attention_target1_graph_cold']['mean_pred_to_hw_ratio']:.3f}")
        print(f"     Full-Attn Target 2     (n={pa['full_attention_target2_graph_cold']['paired_samples']:2d}): MAPE={pa['full_attention_target2_graph_cold']['mape_pct']:>5.2f}%, median APE={pa['full_attention_target2_graph_cold']['median_ape_pct']:>5.2f}%, ratio={pa['full_attention_target2_graph_cold']['mean_pred_to_hw_ratio']:.3f}")
        print(f"     Prod. excl. Target 2   (n={pa['production_excluding_target2']['paired_samples']:2d}): MAPE={pa['production_excluding_target2']['mape_pct']:>5.2f}%, median APE={pa['production_excluding_target2']['median_ape_pct']:>5.2f}%, ratio={pa['production_excluding_target2']['mean_pred_to_hw_ratio']:.3f}")
        print("  3. Candidate Ranking Accuracy on Physical H200:")
        print(f"     Full-Attn Target 2 (6 regimes, graph_cold) : Spearman rho = {ra['full_attention_target2_graph_cold']['mean_spearman_rho']:.3f}, regret = {ra['full_attention_target2_graph_cold']['mean_selection_regret_pct']:.2f}%")
        print(f"     GEMM v1 (9 regimes)                        : {ra['gemm_v1']['top1_matches']}/{ra['gemm_v1']['regimes']} top-1, regret = {ra['gemm_v1']['mean_selection_regret_pct']:.2f}%")
        print(f"     GEMM v2 Stream-K (8 regimes)               : {ra['gemm_v2_v050_streamk']['top1_matches']}/{ra['gemm_v2_v050_streamk']['regimes']} top-1, Spearman rho = {ra['gemm_v2_v050_streamk']['mean_spearman_rho']:.3f}, regret = {ra['gemm_v2_v050_streamk']['mean_selection_regret_pct']:.2f}%")
        print(f"     Tier-1/2 Non-GEMM (12 regimes)             : {ra['tier1_tier2_non_gemm']['top1_matches']}/{ra['tier1_tier2_non_gemm']['regimes']} top-1, mean regret = {ra['tier1_tier2_non_gemm']['mean_selection_regret_pct']:.2f}%")
        print(f"     Production Total ({ra['production_total']['regimes']} regimes)              : {ra['production_total']['top1_matches']}/{ra['production_total']['regimes']} ({ra['production_total']['top1_match_pct']}%) top-1, mean regret = {ra['production_total']['mean_selection_regret_pct']:.2f}%\n")

    if family in ("all", "experimental"):
        v5 = ledger.get("experimental_v5_fused_rmsnorm_gemm") or {}
        pdl = ledger.get("experimental_pdl") or {}
        print("--- [ARCHIVED / EXPERIMENTAL — NOT ENABLED IN PRODUCTION] ---")
        if v5:
            print(f"  V5 Fused RMSNorm+GEMM / SK1K : H200 decisions = {v5['decision_counts']} (0.0 us/step gain over v0.5.0; kept disabled)")
        if pdl:
            print("  PDL Overlap (TSim modeled cycles only; physical GPU validation pending):")
            for r in pdl["results"]:
                print(f"    {r['projection']:<30} {r['gpu']:<14}: serial={r['serial_cycles']:>6} -> pdl={r['pdl_cycles']:>6} cyc ({-r['cycles_saved_pct']:+.2f}%, {r['timing_queue']})")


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
        comp = client.compile_cuda(source=src, target=target_id, entry=entry, flags=NVCC_FLAGS, timeout_s=60)
        if comp.get("status") != "ok":
            ptxas = comp.get("ptxas_log") or ""
            err = comp.get("error") or comp
            raise RuntimeError(f"/v2/compile failed for {entry} on {target_id}: {err}\n{ptxas[:1000]}")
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


def _evaluate_candidate(
    client: TSimClient,
    *,
    kid: str,
    var: dict[str, Any],
    fix: dict[str, Any],
    cu_path: Path,
    target_id: str,
    gpu: str,
    batch_b: int,
    seq_len: int,
    matrix_n: int,
    matrix_k: int,
    prebuilt_ref: str | None,
    compile_cache: dict[tuple[str, str, str], dict[str, Any]],
    dump_manifest: Path | None = None,
    diag_level: str = "summary",
) -> dict[str, Any]:
    entry = var["entry"]
    label = var.get("label", entry)
    grid = _eval_grid(var, batch_b, seq_len, matrix_n, matrix_k)
    block = var["block"]
    t0 = time.perf_counter()

    try:
        art = _resolve_artifact(client, cu_path, target_id, entry, prebuilt_ref, compile_cache)
    except Exception as exc:
        return {
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "workload": kid,
            "candidate_id": label,
            "entry": entry,
            "gpu": gpu,
            "target": target_id,
            "batch": batch_b,
            "grid": grid,
            "block": block,
            "status": "compile_error",
            "error": str(exc)[:600],
            "wall_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    if var.get("kind") == "streamk_2launch":
        fixup_entry = var["fixup_entry"]
        fixup_art = _resolve_artifact(client, cu_path, target_id, fixup_entry, prebuilt_ref, compile_cache)
        fixup_grid = var["fixup_grid_fn"](batch_b, seq_len, matrix_n, matrix_k)
        fixup_block = var["fixup_block"]

        req1 = {
            "job_id": f"qwen38_{kid}_{label}_{gpu}_b{batch_b}_main",
            "target": target_id,
            "artifact": {k: art[k] for k in ("format", "blob_ref", "entry")},
            "buffers": fix["buffers"],
            "cases": [{
                "case_id": "main",
                "launches": [{"grid": grid, "block": block, "shared_mem_bytes": 0, "args": fix["args_fn"](var)}],
            }],
            "protocol": {"mode": "verify_and_time", "cache_state": "cold_l2", "replay_count": 1},
            "verification": {"comparator": "allclose", "atol": 1.0, "rtol": 1.0, "expected_outputs": {}, "return_output_refs": True},
            "diagnostics": {"level": diag_level, "top_k": 5},
        }
        if dump_manifest is not None:
            dump_manifest.write_text(json.dumps(req1, indent=2) + "\n", encoding="utf-8")

        resp1 = client.evaluate(req1)
        case1 = (resp1.get("cases") or [{}])[0]
        if resp1.get("status") != "ok" or case1.get("status") != "ok":
            return {
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "workload": kid,
                "candidate_id": label,
                "entry": f"{entry}+{fixup_entry}",
                "gpu": gpu,
                "target": target_id,
                "batch": batch_b,
                "grid": grid,
                "block": block,
                "status": case1.get("status") or resp1.get("status") or "error",
                "error": case1.get("error_message") or json.dumps(case1.get("correctness") or resp1)[:400],
                "wall_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }

        out1 = (case1.get("correctness") or {}).get("output_refs") or {}
        bufs2 = {
            "SK_PART": {**fix["buffers"]["SK_PART"], "blob_ref": out1["SK_PART"], "access": "ro"},
            "Y": {**fix["buffers"]["Y"], "blob_ref": out1["Y"], "access": "rw"},
        }
        req2 = {
            "job_id": f"qwen38_{kid}_{label}_{gpu}_b{batch_b}_fixup",
            "target": target_id,
            "artifact": {k: fixup_art[k] for k in ("format", "blob_ref", "entry")},
            "buffers": bufs2,
            "cases": [{
                "case_id": "fixup",
                "launches": [{"grid": fixup_grid, "block": fixup_block, "shared_mem_bytes": 0, "args": fix["fixup_args_fn"](var)}],
            }],
            "protocol": {"mode": "verify_and_time", "cache_state": "cold_l2", "replay_count": 1},
            "verification": {
                "comparator": "allclose",
                "atol": fix["atol"],
                "rtol": fix["rtol"],
                "expected_outputs": fix["expected_refs"],
                "return_output_refs": True,
            },
            "diagnostics": {"level": diag_level, "top_k": 5},
        }
        resp2 = client.evaluate(req2)
        case2 = (resp2.get("cases") or [{}])[0]
        wall_ms = (time.perf_counter() - t0) * 1000.0
        if resp2.get("status") != "ok" or case2.get("status") != "ok":
            return {
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "workload": kid,
                "candidate_id": label,
                "entry": f"{entry}+{fixup_entry}",
                "gpu": gpu,
                "target": target_id,
                "batch": batch_b,
                "grid": grid,
                "block": block,
                "status": case2.get("status") or resp2.get("status") or "numerical_mismatch",
                "error": (case2.get("correctness") or {}).get("failure_reason") or case2.get("error_message") or "fixup failed",
                "wall_ms": round(wall_ms, 1),
            }
        t1_obj = case1["timing"]
        t2_obj = case2["timing"]
        cycles = int(t1_obj["cycles"]) + int(t2_obj["cycles"])
        fixup_us = t2_obj["predicted_ps"] / 1e6
        pred_us = (t1_obj["predicted_ps"] + t2_obj["predicted_ps"]) / 1e6
        diag = case1.get("diagnostics") or {}
        corr = case2.get("correctness") or {}
        full_entry = f"{entry}+{fixup_entry}"
    else:
        job_id = f"qwen38_{kid}_{label}_{gpu}_b{batch_b}"
        req = {
            "job_id": job_id,
            "target": target_id,
            "artifact": {k: art[k] for k in ("format", "blob_ref", "entry")},
            "buffers": fix["buffers"],
            "cases": [{
                "case_id": f"b{batch_b}",
                "launches": [{"grid": grid, "block": block, "shared_mem_bytes": 0, "args": fix["args_fn"](var)}],
            }],
            "protocol": {"mode": "verify_and_time", "cache_state": "cold_l2", "replay_count": 1},
            "verification": {
                "comparator": "allclose",
                "atol": fix["atol"],
                "rtol": fix["rtol"],
                "expected_outputs": fix["expected_refs"],
                "return_output_refs": True,
            },
            "diagnostics": {"level": diag_level, "top_k": 5},
        }
        if dump_manifest is not None:
            dump_manifest.write_text(json.dumps(req, indent=2) + "\n", encoding="utf-8")

        resp = client.evaluate(req)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        case = (resp.get("cases") or [{}])[0]
        if resp.get("status") != "ok" or case.get("status") != "ok":
            corr = case.get("correctness") or {}
            return {
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "workload": kid,
                "candidate_id": label,
                "entry": entry,
                "gpu": gpu,
                "target": target_id,
                "batch": batch_b,
                "grid": grid,
                "block": block,
                "status": case.get("status") or resp.get("status") or "error",
                "max_abs_err": corr.get("max_abs_err"),
                "error": corr.get("failure_reason") or case.get("error_message") or json.dumps(case.get("refusal") or resp)[:400],
                "wall_ms": round(wall_ms, 1),
            }
        timing = case["timing"]
        cycles = int(timing["cycles"])
        pred_us = timing["predicted_ps"] / 1e6
        fixup_us = 0.0
        diag = case.get("diagnostics") or {}
        corr = case.get("correctness") or {}
        full_entry = entry

    res = diag.get("resources") or {}
    stalls = diag.get("stall_breakdown_pct") or {}
    top_stall = max(stalls.items(), key=lambda kv: kv[1]) if stalls else ("n/a", 0.0)
    calls = CALLS_PER_STEP[kid]
    return {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "workload": kid,
        "candidate_id": label,
        "entry": full_entry,
        "gpu": gpu,
        "target": target_id,
        "batch": batch_b,
        "seq_len": seq_len if kid == "paged_gqa_decode" else None,
        "grid": grid,
        "block": block,
        "status": "ok",
        "cycles": cycles,
        "predicted_us": round(pred_us, 4),
        "fixup_us": round(fixup_us, 4) if fixup_us else 0.0,
        "step_us": round(pred_us * calls, 3),
        "max_abs_err": corr.get("max_abs_err"),
        "bottleneck": diag.get("bottleneck"),
        "regs_per_thread": res.get("registers_per_thread") or art.get("regs_per_thread"),
        "occupancy": res.get("achieved_occupancy"),
        "top_stall": f"{top_stall[0]}={top_stall[1]:.1f}%",
        "wall_ms": round(wall_ms, 1),
    }


def _select_workloads(workload_arg: str, family_arg: str) -> list[str]:
    if workload_arg != "all":
        wls = [w.strip() for w in workload_arg.split(",") if w.strip()]
        for w in wls:
            if w not in CANDIDATE_VARIANTS:
                raise ValueError(f"Unknown workload {w!r}. Use --list-workloads to see all {len(CANDIDATE_VARIANTS)} workloads.")
        return wls
    if family_arg == "all":
        return list(CANDIDATE_VARIANTS.keys())
    return [k for k, v in WORKLOAD_CATALOG.items() if v["group"] == family_arg]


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
        raise SystemExit(
            "ERROR: TSIM_API_KEY is not set for --live HTTP mode.\n"
            "  1. Obtain an API key at https://sim.theoric.com and export TSIM_API_KEY=\"tsim_...\"\n"
            "  2. Or run offline replay without an API key: python3 tsim_search/discover_and_verify.py --replay-receipts"
        )

    prebuilt_map: dict[str, str] = {}
    if args.prebuilt_cubin:
        for pair in args.prebuilt_cubin.split(","):
            g, p = pair.split("=", 1)
            prebuilt_map[g.strip().upper()] = client.ensure_blob_bytes(Path(p.strip()).read_bytes())["ref"]

    gpus = [g.strip().upper() for g in args.gpu.split(",") if g.strip()]
    for g in gpus:
        if g not in TARGETS:
            raise ValueError(f"Unsupported GPU {g!r}; expected subset of {sorted(TARGETS)}")
    batches = [int(x) for x in args.batches.split(",") if x.strip()]
    workloads = _select_workloads(args.workload, args.family)

    compile_cache: dict[tuple[str, str, str], dict[str, Any]] = {}
    cu_path = Path(args.candidate_cu) if args.candidate_cu else SHIPPING_CU

    if not args.candidate_cu and not args.skip_negative_control:
        first_gpu = gpus[0]
        target_id, _ = TARGETS[first_gpu]
        nc_art = _resolve_artifact(
            client, SHIPPING_CU, target_id, "qwen38_rmsnorm1_b640_v8", prebuilt_map.get(first_gpu), compile_cache
        )
        run_negative_control(client, target_id, nc_art)

    if args.candidate_cu:
        if len(workloads) != 1 or not args.entry or not args.grid or not args.block:
            raise ValueError("--candidate-cu requires a single --workload plus --entry, --grid, and --block")
        kid = workloads[0]
        grid = [int(x) for x in args.grid.split(",")]
        block = [int(x) for x in args.block.split(",")]
        custom_var: dict[str, Any] = {
            "entry": args.entry,
            "label": args.entry,
            "abi": args.abi,
            "num_splits": args.num_splits,
            "block": block,
            "grid_fn": lambda _b, _l: grid,
        }
        if args.fixup_entry:
            custom_var["kind"] = "streamk_2launch"
            custom_var["fixup_entry"] = args.fixup_entry
            custom_var["num_ctas"] = grid[0]
            custom_var["fixup_block"] = [128, 1, 1]
            custom_var["fixup_grid_fn"] = lambda _b, _l, n, _k: [n // 32, 1, 1]
        variants_for_kid = {kid: [custom_var]}
    else:
        variants_for_kid = {}
        cand_filter = {c.strip() for c in args.candidate.split(",") if c.strip()} if args.candidate else None
        for kid in workloads:
            vs = CANDIDATE_VARIANTS[kid]
            if cand_filter is not None:
                vs = [v for v in vs if v["entry"] in cand_filter or v.get("label") in cand_filter]
            variants_for_kid[kid] = vs

    ledger_path = Path(args.ledger) if args.ledger else None
    dump_path = Path(args.dump_manifest) if args.dump_manifest else None
    dumped_once = False

    for gpu in gpus:
        target_id, arch = TARGETS[gpu]
        print(f"\n=== TSim Live Zero-GPU Evaluation on {gpu} ({target_id} / {arch}) ===")
        for kid in workloads:
            calls = CALLS_PER_STEP[kid]
            for batch_b in batches:
                seq_len = args.seq_len
                applicable = [v for v in variants_for_kid[kid] if batch_b <= int(v.get("max_m", 10**9))]
                if not applicable:
                    continue

                results: list[dict[str, Any]] = []
                fixture_cache: dict[str | None, dict[str, Any]] = {}
                for var in applicable:
                    abi_key = var.get("abi") if kid in ("rms_norm_1", "causal_conv1d") else None
                    if abi_key not in fixture_cache:
                        fixture_cache[abi_key] = build_fixture(
                            client,
                            kid,
                            batch_b=batch_b,
                            seq_len=seq_len,
                            matrix_n=args.matrix_n,
                            matrix_k=args.matrix_k,
                            has_residual=args.has_residual,
                            variant_abi=abi_key,
                        )
                    fix = fixture_cache[abi_key]
                    rec = _evaluate_candidate(
                        client,
                        kid=kid,
                        var=var,
                        fix=fix,
                        cu_path=cu_path,
                        target_id=target_id,
                        gpu=gpu,
                        batch_b=batch_b,
                        seq_len=seq_len,
                        matrix_n=args.matrix_n,
                        matrix_k=args.matrix_k,
                        prebuilt_ref=prebuilt_map.get(gpu),
                        compile_cache=compile_cache,
                        dump_manifest=dump_path if (dump_path and not dumped_once) else None,
                        diag_level=args.diag_level,
                    )
                    if dump_path and not dumped_once:
                        dumped_once = True
                    rec["hypothesis"] = args.hypothesis
                    results.append(rec)

                    if ledger_path is not None:
                        if rec["status"] != "ok":
                            rec["decision"] = "reject"
                        else:
                            prev_best = None
                            if ledger_path.is_file():
                                for line in ledger_path.read_text(encoding="utf-8").splitlines():
                                    if not line.strip():
                                        continue
                                    row = json.loads(line)
                                    if row.get("status") == "ok" and row.get("workload") == kid and row.get("gpu") == gpu and row.get("batch") == batch_b:
                                        val = float(row["predicted_us"])
                                        prev_best = val if prev_best is None else min(prev_best, val)
                            rec["decision"] = "keep" if (prev_best is None or rec["predicted_us"] < prev_best) else "revert"
                        ledger_path.parent.mkdir(parents=True, exist_ok=True)
                        with ledger_path.open("a", encoding="utf-8") as f:
                            f.write(json.dumps(rec) + "\n")

                ok_rows = sorted((r for r in results if r["status"] == "ok"), key=lambda r: r["predicted_us"])
                bad_rows = [r for r in results if r["status"] != "ok"]
                ctx_tag = f", L={seq_len}" if kid == "paged_gqa_decode" else ""
                if ok_rows:
                    winner = ok_rows[0]
                    print(f"  [{kid} | B={batch_b}{ctx_tag} | {calls}x/step] Winner: {winner['candidate_id']} ({winner['predicted_us']:.3f} us, {winner['cycles']} cyc)")
                    for idx, r in enumerate(ok_rows, 1):
                        mark = "*" if idx == 1 else " "
                        dec = f" [{r['decision'].upper()}]" if "decision" in r else ""
                        print(
                            f"    {mark} #{idx} {r['candidate_id']:<38} {r['predicted_us']:>7.3f} us "
                            f"({r['cycles']:>6} cyc, regs={str(r['regs_per_thread']):>2}, stall:{r['top_stall']}){dec}"
                        )
                for r in bad_rows:
                    print(f"    ! REJECTED {r['candidate_id']:<34} status={r['status']} ({r.get('error', '')[:120]})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--replay-receipts", action="store_true", help="Replay bundled archived TSim + H200/B200 receipts offline (no GPU / API key)")
    parser.add_argument("--live", action="store_true", help="Run live zero-GPU compile + verify_and_time against TSim API or local tsim-cli")
    parser.add_argument("--list-workloads", action="store_true", help="Print the complete 21-family (48-entrypoint) workload catalog and exit")
    parser.add_argument("--family", default="all", choices=("all", "matrix", "non_gemm", "full_attn", "prefill", "experimental"), help="Filter by kernel family group")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable aggregate metrics JSON in --replay-receipts mode")
    parser.add_argument("--url", default=None, help="TSim API URL (default: https://api.sim.theoric.com)")
    parser.add_argument("--api-key", default=None, help="TSim API key (default: $TSIM_API_KEY)")
    parser.add_argument("--transport", default="auto", choices=("auto", "http", "local"), help="Transport backend")
    parser.add_argument("--tsim-cli", default=None, help="Path to local tsim-cli binary when --transport=local")
    parser.add_argument("--blobs-dir", default=None, help="Local content-addressed blob cache directory")
    parser.add_argument("--prebuilt-cubin", default=None, help="Comma-separated GPU=/path/to.tsim_cubin overrides for local CLI mode")
    parser.add_argument("--gpu", default="H200,B200", help="Comma-separated target GPUs (H200,B200,H100,B300)")
    parser.add_argument("--workload", default="all", help="Comma-separated workload IDs or 'all'")
    parser.add_argument("--candidate", default=None, help="Optional comma-separated candidate entry/label filter")
    parser.add_argument("--batches", default="1,4", help="Comma-separated batch sizes (e.g. 1,4,8)")
    parser.add_argument("--seq-len", type=int, default=128, help="KV cache sequence length (paged_gqa_decode) or tokens/seq (prefill)")
    parser.add_argument("--matrix-n", type=int, default=640, help="Proxy output dimension N (or N_half for MLP) for matrix workloads")
    parser.add_argument("--matrix-k", type=int, default=1024, help="Proxy reduction dimension K for matrix workloads (multiple of 256)")
    parser.add_argument("--has-residual", action="store_true", help="Enable fused residual addend for linear matrix workloads")
    parser.add_argument("--diag-level", default="summary", choices=("none", "summary", "instruction_hotspots"), help="TSim SASS diagnostics level")
    parser.add_argument("--dump-manifest", default=None, help="Write first live POST /v2/evaluate request manifest to a JSON file")
    parser.add_argument("--skip-negative-control", action="store_true", help="Skip corrupted-output negative control")
    parser.add_argument("--candidate-cu", default=None, help="Custom .cu file for single-candidate autoresearch iteration")
    parser.add_argument("--entry", default=None, help="Kernel symbol name for --candidate-cu")
    parser.add_argument("--fixup-entry", default=None, help="Optional second-launch fixup symbol for 2-launch Stream-K --candidate-cu")
    parser.add_argument("--abi", default="nosplit8", help="Kernel ABI hint for --candidate-cu (e.g., nosplit8, splitk11, std, flex)")
    parser.add_argument("--grid", default=None, help="Launch grid Gx,Gy,Gz for --candidate-cu")
    parser.add_argument("--block", default=None, help="Launch block Bx,By,Bz for --candidate-cu")
    parser.add_argument("--num-splits", type=int, default=1, help="Split-K/Split-KV factor for custom candidates")
    parser.add_argument("--hypothesis", default="", help="Hypothesis note recorded in --ledger")
    parser.add_argument("--ledger", default=None, help="Optional JSONL experiment ledger path (records keep/revert/reject)")
    args = parser.parse_args()

    if args.list_workloads:
        print_workload_catalog(family=args.family)
    elif args.live:
        run_live_search(args)
    else:
        print_replay_receipts(family=args.family, as_json=args.json)


if __name__ == "__main__":
    main()
