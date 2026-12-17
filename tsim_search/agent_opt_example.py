#!/usr/bin/env python3
"""Self-Contained Agent-Driven Kernel Optimization Loop on TSim (`Qwen/Qwen3.8-27B` `B=1` BF16 GEMV).

Demonstrates the exact optimization workflow a coding agent runs on TSim (`https://sim.theoric.com`)
without needing a physical GPU in the loop:

  1. Select a real Qwen3.8-27B decode workload: `out_proj_6144` / `attn_qkv_proj` `B=1` BF16 GEMV
     (`Y[1, N] = X[1, K] @ W[N, K]^T + RES[1, N]`, proxy `N=640, K=1024`, production `5120x6144` / `14336x5120`).
  2. Establish a naive baseline (`v0_naive_1thread_per_row`).
  3. Generate 3 candidate CUDA C++ variants:
       - `v1_buggy_missing_shfl`  : intentionally drops the `offset=16` warp shuffle (must be REJECTED!)
       - `v2_warp_per_row_vec128` : 1 warp/row, `uint4` 128-bit loads, full 5-stage warp shuffle (`l1_m1`)
       - `v3_w4r1_4warps_per_row` : 4 warps/row, `grid=[N,1,1]`, 16 B SMEM combine (`v0.5.0` `w4r1` winner)
  4. Compile (`POST /v2/compile`), verify against pure-Python IEEE-754 FP32 oracle (`qNaN`-poisoned `Y`),
     reject invalid candidates, compare cycles & SASS bottlenecks, select the best valid kernel,
     and compare against archived physical H200 `32 ns` CUPTI receipts.

Usage:
  # Instant offline replay of archived TSim H200/B200 + physical H200 CUPTI results (no API key):
  python3 tsim_search/agent_opt_example.py --replay

  # Live execution on TSim Cloud (get an API key at https://sim.theoric.com):
  TSIM_API_KEY="tsim_..." python3 tsim_search/agent_opt_example.py --live --gpu H200,B200
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import oracles as ref  # noqa: E402
from tsim_client import SUPPORTED_TARGETS, TSimClient  # noqa: E402

NVCC_FLAGS = ["-O3", "--ftz=true", "--prec-div=true", "--prec-sqrt=false"]

# Self-contained CUDA C++ source containing all 4 variants for the agent optimization demo.
AGENT_OPT_CUDA_SOURCE = r"""
#include <cuda_bf16.h>
#include <stdint.h>

// Variant 0 (Baseline): Naive 1-thread-per-row scalar BF16 GEMV (`grid=[N/128, 1, 1]`, `block=[128, 1, 1]`).
// Poor memory coalescing across K and only 5 CTAs on N=640 (starves 132 SMs).
extern "C" __global__ void v0_naive_1thread_per_row(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ RES,
    __nv_bfloat16* __restrict__ Y,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t has_residual
) {
    const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;
    const __nv_bfloat16* w_row = W + static_cast<size_t>(row) * K;
    float acc = 0.0f;
    for (uint32_t k = 0; k < K; ++k) {
        acc += __bfloat162float(X[k]) * __bfloat162float(w_row[k]);
    }
    if (has_residual) acc += __bfloat162float(RES[row]);
    Y[row] = __float2bfloat16_rn(acc);
}

// Variant 1 (Intentionally Buggy Candidate): Vectorized `uint4` 1-warp-per-row GEMV
// that FORGETS the `offset=16` warp shuffle stage, dropping half the lanes' partial sums.
// TSim `verify_and_time` must catch and REJECT this candidate (`numerical_mismatch`).
extern "C" __global__ void v1_buggy_missing_shfl(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ RES,
    __nv_bfloat16* __restrict__ Y,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t has_residual
) {
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane_id = threadIdx.x & 31u;
    const uint32_t row = (blockIdx.x << 2) + warp_id;
    if (row >= N) return;
    const uint4* x4 = reinterpret_cast<const uint4*>(X);
    const uint4* w4 = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * K);
    const uint32_t k_vec = K >> 3;  // 8 BF16 elements per uint4
    float acc = 0.0f;
    for (uint32_t kv = lane_id; kv < k_vec; kv += 32u) {
        const uint4 xv = x4[kv];
        const uint4 wv = w4[kv];
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 xf = __bfloat1622float2(xp[i]);
            const float2 wf = __bfloat1622float2(wp[i]);
            acc = fmaf(xf.x, wf.x, acc);
            acc = fmaf(xf.y, wf.y, acc);
        }
    }
    // BUG: intentionally omits `acc += __shfl_down_sync(0xffffffffu, acc, 16);`!
    acc += __shfl_down_sync(0xffffffffu, acc, 8);
    acc += __shfl_down_sync(0xffffffffu, acc, 4);
    acc += __shfl_down_sync(0xffffffffu, acc, 2);
    acc += __shfl_down_sync(0xffffffffu, acc, 1);
    if (lane_id == 0u) {
        if (has_residual) acc += __bfloat162float(RES[row]);
        Y[row] = __float2bfloat16_rn(acc);
    }
}

// Variant 2 (Valid Opt 1 — mirrors v0.4.0 `l1_m1`): 1 warp/row, `uint4` 128-bit loads,
// complete 5-stage `__shfl_down_sync` reduction (`grid=[N/4, 1, 1]`, `block=[128, 1, 1]`).
extern "C" __global__ __launch_bounds__(128, 12) void v2_warp_per_row_vec128(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ RES,
    __nv_bfloat16* __restrict__ Y,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t has_residual
) {
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane_id = threadIdx.x & 31u;
    const uint32_t row = (blockIdx.x << 2) + warp_id;
    if (row >= N) return;
    const uint4* x4 = reinterpret_cast<const uint4*>(X);
    const uint4* w4 = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * K);
    const uint32_t k_vec = K >> 3;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint32_t kv = lane_id; kv < k_vec; kv += 32u) {
        const uint4 xv = x4[kv];
        const uint4 wv = w4[kv];
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const float2 x0 = __bfloat1622float2(xp[0]);
        const float2 w0 = __bfloat1622float2(wp[0]);
        const float2 x1 = __bfloat1622float2(xp[1]);
        const float2 w1 = __bfloat1622float2(wp[1]);
        const float2 x2 = __bfloat1622float2(xp[2]);
        const float2 w2 = __bfloat1622float2(wp[2]);
        const float2 x3 = __bfloat1622float2(xp[3]);
        const float2 w3 = __bfloat1622float2(wp[3]);
        acc0 = fmaf(x0.x, w0.x, fmaf(x0.y, w0.y, fmaf(x1.x, w1.x, fmaf(x1.y, w1.y, acc0))));
        acc1 = fmaf(x2.x, w2.x, fmaf(x2.y, w2.y, fmaf(x3.x, w3.x, fmaf(x3.y, w3.y, acc1))));
    }
    float acc = acc0 + acc1;
    acc += __shfl_down_sync(0xffffffffu, acc, 16);
    acc += __shfl_down_sync(0xffffffffu, acc, 8);
    acc += __shfl_down_sync(0xffffffffu, acc, 4);
    acc += __shfl_down_sync(0xffffffffu, acc, 2);
    acc += __shfl_down_sync(0xffffffffu, acc, 1);
    if (lane_id == 0u) {
        if (has_residual) acc += __bfloat162float(RES[row]);
        Y[row] = __float2bfloat16_rn(acc);
    }
}

// Variant 3 (Valid Opt 2 — mirrors v0.5.0 `qwen38_gemv_l1_w4r1_m1_b128`):
// 4 warps cooperate on 1 output row (`grid=[N, 1, 1]`, `block=[128, 1, 1]`, 16 B SMEM combine).
// 4x more CTAs eliminate wave quantization across 132 H200 / B200 SMs on out_proj & attn_qkv.
extern "C" __global__ __launch_bounds__(128, 12) void v3_w4r1_4warps_per_row(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ RES,
    __nv_bfloat16* __restrict__ Y,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t has_residual
) {
    const uint32_t row = blockIdx.x;
    if (row >= N) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane_id = tid & 31u;
    const uint4* x4 = reinterpret_cast<const uint4*>(X);
    const uint4* w4 = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * K);
    const uint32_t k_vec = K >> 3;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint32_t kv = tid; kv < k_vec; kv += 128u) {
        const uint4 xv = x4[kv];
        const uint4 wv = w4[kv];
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const float2 x0 = __bfloat1622float2(xp[0]);
        const float2 w0 = __bfloat1622float2(wp[0]);
        const float2 x1 = __bfloat1622float2(xp[1]);
        const float2 w1 = __bfloat1622float2(wp[1]);
        const float2 x2 = __bfloat1622float2(xp[2]);
        const float2 w2 = __bfloat1622float2(wp[2]);
        const float2 x3 = __bfloat1622float2(xp[3]);
        const float2 w3 = __bfloat1622float2(wp[3]);
        acc0 = fmaf(x0.x, w0.x, fmaf(x0.y, w0.y, fmaf(x1.x, w1.x, fmaf(x1.y, w1.y, acc0))));
        acc1 = fmaf(x2.x, w2.x, fmaf(x2.y, w2.y, fmaf(x3.x, w3.x, fmaf(x3.y, w3.y, acc1))));
    }
    float acc = acc0 + acc1;
    acc += __shfl_down_sync(0xffffffffu, acc, 16);
    acc += __shfl_down_sync(0xffffffffu, acc, 8);
    acc += __shfl_down_sync(0xffffffffu, acc, 4);
    acc += __shfl_down_sync(0xffffffffu, acc, 2);
    acc += __shfl_down_sync(0xffffffffu, acc, 1);

    __shared__ float smem[4];
    if (lane_id == 0u) smem[warp_id] = acc;
    __syncthreads();
    if (tid == 0u) {
        float total = (smem[0] + smem[1]) + (smem[2] + smem[3]);
        if (has_residual) total += __bfloat162float(RES[row]);
        Y[row] = __float2bfloat16_rn(total);
    }
}
"""

VARIANTS: list[dict[str, Any]] = [
    {
        "entry": "v0_naive_1thread_per_row",
        "grid_fn": lambda n: [n // 128, 1, 1],
        "block": [128, 1, 1],
        "hypothesis": "Baseline: 1 thread per output row with scalar BF16 loads (uncoalesced across K, only N/128 CTAs).",
    },
    {
        "entry": "v1_buggy_missing_shfl",
        "grid_fn": lambda n: [n // 4, 1, 1],
        "block": [128, 1, 1],
        "hypothesis": "Vectorize with uint4 + 1 warp/row (intentionally omits offset=16 warp shuffle to verify rejection).",
    },
    {
        "entry": "v2_warp_per_row_vec128",
        "grid_fn": lambda n: [n // 4, 1, 1],
        "block": [128, 1, 1],
        "hypothesis": "Fix 5-stage __shfl_down_sync reduction + 2-way ILP FMA accumulators (1 warp/row, N/4 CTAs).",
    },
    {
        "entry": "v3_w4r1_4warps_per_row",
        "grid_fn": lambda n: [n, 1, 1],
        "block": [128, 1, 1],
        "hypothesis": "Assign 4 warps/row (grid=[N,1,1], 16B SMEM combine) to eliminate SM wave quantization (v0.5.0 w4r1).",
    },
]

# Archived TSim verification run (recorded from live TSim execution on N=640, K=1024, M=1, has_residual=1)
ARCHIVED_DEMO_RECEIPT: dict[str, Any] = {
    "workload": "gemv_l1_w4r1 (out_proj_6144 / attn_qkv_proj B=1 proxy)",
    "shape": {"M": 1, "N": 640, "K": 1024, "has_residual": 1},
    "physical_h200_reference": {
        "out_proj_6144_B1_stock_us": 23.10,
        "out_proj_6144_B1_w4r1_us": 18.72,
        "out_proj_6144_B1_speedup": 1.23,
        "attn_qkv_proj_B1_stock_us": 45.57,
        "attn_qkv_proj_B1_w4r1_us": 38.85,
        "attn_qkv_proj_B1_speedup": 1.17,
        "tsim_vs_h200_w4r1_sha256_exact": "5/5 (100.0%)",
    },
    "runs": {
        "H200": [
            {
                "step": 0,
                "entry": "v0_naive_1thread_per_row",
                "grid": [5, 1, 1],
                "block": [128, 1, 1],
                "status": "ok",
                "decision": "keep",
                "cycles": 134215,
                "predicted_us": 68.3314,
                "max_abs_err": 0.0,
                "regs_per_thread": 32,
                "bottleneck": "memory_bw",
                "top_stall": "long_scoreboard=91.3%",
                "hypothesis": "Baseline: 1 thread per output row with scalar BF16 loads (uncoalesced across K, only N/128 CTAs).",
            },
            {
                "step": 1,
                "entry": "v1_buggy_missing_shfl",
                "grid": [160, 1, 1],
                "block": [128, 1, 1],
                "status": "numerical_mismatch",
                "decision": "reject",
                "max_abs_err": 6.0625,
                "reason": "buffer 'Y': element 0 abs_err=1.621094 exceeds tol=0.069219 (atol=0.050000, rtol=0.040000)",
                "hypothesis": "Vectorize with uint4 + 1 warp/row (intentionally omits offset=16 warp shuffle to verify rejection).",
            },
            {
                "step": 2,
                "entry": "v2_warp_per_row_vec128",
                "grid": [160, 1, 1],
                "block": [128, 1, 1],
                "status": "ok",
                "decision": "keep",
                "cycles": 3897,
                "predicted_us": 2.5142,
                "max_abs_err": 0.0,
                "regs_per_thread": 37,
                "bottleneck": "memory_bw",
                "top_stall": "long_scoreboard=81.8%",
                "hypothesis": "Fix 5-stage __shfl_down_sync reduction + 2-way ILP FMA accumulators (1 warp/row, N/4 CTAs).",
            },
            {
                "step": 3,
                "entry": "v3_w4r1_4warps_per_row",
                "grid": [640, 1, 1],
                "block": [128, 1, 1],
                "status": "ok",
                "decision": "keep",
                "cycles": 3648,
                "predicted_us": 2.3884,
                "max_abs_err": 0.0,
                "regs_per_thread": 37,
                "bottleneck": "memory_bw",
                "top_stall": "long_scoreboard=72.5%",
                "hypothesis": "Assign 4 warps/row (grid=[N,1,1], 16B SMEM combine) to eliminate SM wave quantization (v0.5.0 w4r1).",
            },
        ],
        "B200": [
            {
                "step": 0,
                "entry": "v0_naive_1thread_per_row",
                "grid": [5, 1, 1],
                "block": [128, 1, 1],
                "status": "ok",
                "decision": "keep",
                "cycles": 129185,
                "predicted_us": 67.223,
                "max_abs_err": 0.0,
                "regs_per_thread": 29,
                "bottleneck": "memory_bw",
                "top_stall": "long_scoreboard=92.9%",
                "hypothesis": "Baseline: 1 thread per output row with scalar BF16 loads (uncoalesced across K, only N/128 CTAs).",
            },
            {
                "step": 1,
                "entry": "v1_buggy_missing_shfl",
                "grid": [160, 1, 1],
                "block": [128, 1, 1],
                "status": "numerical_mismatch",
                "decision": "reject",
                "max_abs_err": 6.0625,
                "reason": "buffer 'Y': element 0 abs_err=1.621094 exceeds tol=0.069219 (atol=0.050000, rtol=0.040000)",
                "hypothesis": "Vectorize with uint4 + 1 warp/row (intentionally omits offset=16 warp shuffle to verify rejection).",
            },
            {
                "step": 2,
                "entry": "v2_warp_per_row_vec128",
                "grid": [160, 1, 1],
                "block": [128, 1, 1],
                "status": "ok",
                "decision": "keep",
                "cycles": 3409,
                "predicted_us": 3.2149,
                "max_abs_err": 0.0,
                "regs_per_thread": 40,
                "bottleneck": "memory_bw",
                "top_stall": "long_scoreboard=82.5%",
                "hypothesis": "Fix 5-stage __shfl_down_sync reduction + 2-way ILP FMA accumulators (1 warp/row, N/4 CTAs).",
            },
            {
                "step": 3,
                "entry": "v3_w4r1_4warps_per_row",
                "grid": [640, 1, 1],
                "block": [128, 1, 1],
                "status": "ok",
                "decision": "keep",
                "cycles": 2943,
                "predicted_us": 2.9777,
                "max_abs_err": 0.0,
                "regs_per_thread": 40,
                "bottleneck": "memory_bw",
                "top_stall": "long_scoreboard=72.7%",
                "hypothesis": "Assign 4 warps/row (grid=[N,1,1], 16B SMEM combine) to eliminate SM wave quantization (v0.5.0 w4r1).",
            },
        ],
    },
}


def run_live(args: argparse.Namespace) -> dict[str, Any]:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    blobs_dir = Path(args.blobs_dir) if args.blobs_dir else Path(tempfile.mkdtemp(prefix="tsim_agent_opt_"))
    client = TSimClient(
        url=args.url,
        api_key=args.api_key,
        transport=args.transport,
        tsim_cli=args.tsim_cli,
        blobs_dir=blobs_dir,
    )
    if client.transport == "http" and not client.api_key:
        raise SystemExit("ERROR: Set TSIM_API_KEY (from https://sim.theoric.com) for --live mode, or run with --replay.")

    prebuilt_map: dict[str, str] = {}
    if args.prebuilt_cubin:
        for pair in args.prebuilt_cubin.split(","):
            g, p = pair.split("=", 1)
            prebuilt_map[g.strip().upper()] = client.ensure_blob_bytes(Path(p.strip()).read_bytes())["ref"]

    M, N, K, hr = 1, args.matrix_n, args.matrix_k, 1
    seed = 15000 + M * 101 + N * 17 + K + hr * 11
    x_raw = ref.det_uniform_bf16(seed + 1, M * K, -1.25, 1.25)
    w_raw = ref.det_uniform_bf16(seed + 2, N * K, -0.25, 0.25)
    res_raw = ref.det_uniform_bf16(seed + 3, M * N, -1.0, 1.0)
    oracle = ref.oracle_linear_bf16(x_raw, w_raw, res_raw, M, N, K, has_residual=True)
    y_nan = ref.make_qnan_bf16_bytes(M * N)

    buffers = {
        "X": {"blob_ref": client.ensure_blob_bytes(x_raw)["ref"], "dtype": "bf16", "shape": [M * K], "access": "ro"},
        "W": {"blob_ref": client.ensure_blob_bytes(w_raw)["ref"], "dtype": "bf16", "shape": [N * K], "access": "ro"},
        "RES": {"blob_ref": client.ensure_blob_bytes(res_raw)["ref"], "dtype": "bf16", "shape": [M * N], "access": "ro"},
        "Y": {"blob_ref": client.ensure_blob_bytes(y_nan)["ref"], "dtype": "bf16", "shape": [M * N], "access": "rw"},
    }
    expected_ref = client.ensure_blob_bytes(oracle["Y"])["ref"]

    gpus = [g.strip().upper() for g in args.gpu.split(",") if g.strip()]
    out_runs: dict[str, list[dict[str, Any]]] = {}

    for gpu in gpus:
        target_id, arch = SUPPORTED_TARGETS[gpu]
        print(f"\n================ Agent Optimization Loop on {gpu} ({target_id} / {arch}) ================")
        print(f"Workload: B=1 BF16 GEMV + Residual (M={M}, N={N}, K={K}; Y poisoned with BF16 qNaN 0x7FC0)\n")
        best_us: float | None = None
        best_entry: str | None = None
        gpu_rows: list[dict[str, Any]] = []

        for step, var in enumerate(VARIANTS):
            entry = var["entry"]
            grid = var["grid_fn"](N)
            block = var["block"]
            t0 = time.perf_counter()

            if gpu in prebuilt_map:
                art = {"format": "cubin", "blob_ref": prebuilt_map[gpu], "entry": entry}
                regs_compile = None
            else:
                comp = client.compile_cuda(
                    source=AGENT_OPT_CUDA_SOURCE,
                    target=target_id,
                    entry=entry,
                    flags=NVCC_FLAGS,
                    timeout_s=60,
                )
                if comp.get("status") != "ok":
                    rec = {"step": step, "entry": entry, "status": "compile_error", "decision": "reject", "error": str(comp.get("error"))}
                    gpu_rows.append(rec)
                    print(f"  [Step {step}] {entry:<26} COMPILE_ERROR -> REJECT")
                    continue
                art = {"format": "cubin", "blob_ref": comp["blob_ref"], "entry": comp.get("entry_symbol") or entry}
                regs_compile = comp.get("regs_per_thread")

            req = {
                "job_id": f"agent_demo_{entry}_{gpu}",
                "target": target_id,
                "artifact": art,
                "buffers": buffers,
                "cases": [{
                    "case_id": "m1",
                    "launches": [{
                        "grid": grid,
                        "block": block,
                        "shared_mem_bytes": 0,
                        "args": ["buf:X", "buf:W", "buf:RES", "buf:Y", {"u32": M}, {"u32": N}, {"u32": K}, {"u32": hr}],
                    }],
                }],
                "protocol": {"mode": "verify_and_time", "cache_state": "cold_l2", "replay_count": 1},
                "verification": {
                    "comparator": "allclose",
                    "atol": 0.05,
                    "rtol": 0.04,
                    "expected_outputs": {"Y": expected_ref},
                    "return_output_refs": True,
                },
                "diagnostics": {"level": "summary", "top_k": 5},
            }
            resp = client.evaluate(req)
            wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            case = (resp.get("cases") or [{}])[0]
            status = case.get("status") or resp.get("status") or "error"
            corr = case.get("correctness") or {}

            if resp.get("status") != "ok" or status != "ok":
                rec = {
                    "step": step,
                    "entry": entry,
                    "grid": grid,
                    "block": block,
                    "status": status,
                    "decision": "reject",
                    "max_abs_err": corr.get("max_abs_err"),
                    "reason": corr.get("failure_reason") or case.get("error_message") or "failed verification",
                    "hypothesis": var["hypothesis"],
                    "wall_ms": wall_ms,
                }
                gpu_rows.append(rec)
                print(
                    f"  [Step {step}] {entry:<26} status={status:<18} max_abs_err={corr.get('max_abs_err')} -> REJECT"
                )
                continue

            timing = case["timing"]
            cycles = int(timing["cycles"])
            pred_us = round(timing["predicted_ps"] / 1e6, 4)
            diag = case.get("diagnostics") or {}
            res = diag.get("resources") or {}
            stalls = diag.get("stall_breakdown_pct") or {}
            top_stall = max(stalls.items(), key=lambda kv: kv[1]) if stalls else ("n/a", 0.0)
            keep = best_us is None or pred_us < best_us
            if keep:
                best_us = pred_us
                best_entry = entry

            rec = {
                "step": step,
                "entry": entry,
                "grid": grid,
                "block": block,
                "status": "ok",
                "decision": "keep" if keep else "revert",
                "cycles": cycles,
                "predicted_us": pred_us,
                "max_abs_err": corr.get("max_abs_err"),
                "regs_per_thread": res.get("registers_per_thread") or regs_compile,
                "bottleneck": diag.get("bottleneck"),
                "top_stall": f"{top_stall[0]}={top_stall[1]:.1f}%",
                "hypothesis": var["hypothesis"],
                "wall_ms": wall_ms,
            }
            gpu_rows.append(rec)
            print(
                f"  [Step {step}] {entry:<26} status=ok  {cycles:>7} cyc ({pred_us:>7.3f} us) "
                f"regs={str(rec['regs_per_thread']):>2} stall={rec['top_stall']:<24} -> {rec['decision'].upper()}"
            )

        out_runs[gpu] = gpu_rows
        valid = [r for r in gpu_rows if r["status"] == "ok"]
        if len(valid) >= 2:
            base = valid[0]
            win = min(valid, key=lambda r: r["predicted_us"])
            print(
                f"\n  Selected Winner on {gpu}: {best_entry} — "
                f"{base['cycles']} -> {win['cycles']} cyc ({base['cycles']/win['cycles']:.2f}x fewer cycles, "
                f"{base['predicted_us']:.3f} -> {win['predicted_us']:.3f} us)"
            )

    _print_hardware_comparison()
    return out_runs


def _print_hardware_comparison() -> None:
    hw = ARCHIVED_DEMO_RECEIPT["physical_h200_reference"]
    print("\n--- Physical NVIDIA H200 Silicon Transfer Check (Archived 32 ns CUPTI Receipt) ---")
    print(f"  TSim vs Physical H200 SHA-256 parity (`w4r1` GEMV): {hw['tsim_vs_h200_w4r1_sha256_exact']}")
    print(f"  Full-scale `out_proj_6144` (5120x6144, B=1):  {hw['out_proj_6144_B1_stock_us']:.2f} -> {hw['out_proj_6144_B1_w4r1_us']:.2f} us ({hw['out_proj_6144_B1_speedup']:.2f}x vs stock)")
    print(f"  Full-scale `attn_qkv_proj` (14336x5120, B=1): {hw['attn_qkv_proj_B1_stock_us']:.2f} -> {hw['attn_qkv_proj_B1_w4r1_us']:.2f} us ({hw['attn_qkv_proj_B1_speedup']:.2f}x vs stock)")
    print(
        "  Why `v3_w4r1` wins at B=1: splitting each K=1024..6144 dot product across 4 warps/row increases CTA count 4x "
        "(e.g., 1,280 -> 5,120 CTAs on out_proj_6144), removing tail wave quantization across 132 H200 SMs while "
        "keeping 128-bit coalesced HBM3e loads and a 16-byte SMEM cross-warp reduction."
    )


def run_replay() -> None:
    print("=" * 98)
    print("AGENT-DRIVEN KERNEL OPTIMIZATION DEMO — [ARCHIVED TSim RECEIPT REPLAY]")
    print("Workload: Qwen/Qwen3.8-27B B=1 BF16 GEMV + Residual (proxy M=1, N=640, K=1024; qNaN-poisoned Y)")
    print("=" * 98)
    for gpu, rows in ARCHIVED_DEMO_RECEIPT["runs"].items():
        print(f"\n--- {gpu} ({SUPPORTED_TARGETS[gpu][0]} / {SUPPORTED_TARGETS[gpu][1]}) ---")
        for r in rows:
            if r["status"] != "ok":
                print(
                    f"  [Step {r['step']}] {r['entry']:<26} status={r['status']:<18} "
                    f"max_abs_err={r.get('max_abs_err')} -> REJECT ({r.get('reason', '')[:60]})"
                )
            else:
                print(
                    f"  [Step {r['step']}] {r['entry']:<26} status=ok  {r['cycles']:>7} cyc ({r['predicted_us']:>7.3f} us) "
                    f"regs={str(r.get('regs_per_thread')):>2} stall={r.get('top_stall', 'n/a'):<24} -> {r['decision'].upper()}"
                )
        valid = [r for r in rows if r["status"] == "ok"]
        if len(valid) >= 2:
            base, win = valid[0], min(valid, key=lambda x: x["predicted_us"])
            print(
                f"  => Winner: {win['entry']} ({base['cycles']} -> {win['cycles']} cyc, "
                f"{base['cycles']/win['cycles']:.2f}x fewer cycles, {base['predicted_us']:.3f} -> {win['predicted_us']:.3f} us)"
            )
    _print_hardware_comparison()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--replay", action="store_true", help="Replay archived TSim agent-loop results offline (no API key)")
    parser.add_argument("--live", action="store_true", help="Compile & run all 4 variants live on TSim API or local tsim-cli")
    parser.add_argument("--gpu", default="H200,B200", help="Comma-separated target GPUs (default: H200,B200)")
    parser.add_argument("--matrix-n", type=int, default=640, help="Proxy output rows N (multiple of 128)")
    parser.add_argument("--matrix-k", type=int, default=1024, help="Proxy reduction width K (multiple of 256)")
    parser.add_argument("--url", default=None, help="TSim API URL (default: https://api.sim.theoric.com)")
    parser.add_argument("--api-key", default=None, help="TSim API key (default: $TSIM_API_KEY)")
    parser.add_argument("--transport", default="auto", choices=("auto", "http", "local"), help="Transport backend")
    parser.add_argument("--tsim-cli", default=None, help="Local tsim-cli binary path when --transport=local")
    parser.add_argument("--blobs-dir", default=None, help="Local blob cache directory")
    parser.add_argument("--prebuilt-cubin", default=None, help="Comma-separated GPU=/path/to.tsim_cubin for local CLI mode")
    parser.add_argument("--dump-cu", default=None, help="Optional path to write the standalone 4-variant CUDA C++ source file")
    parser.add_argument("--out-json", default=None, help="Optional path to save live run results as JSON")
    args = parser.parse_args()

    if args.dump_cu:
        Path(args.dump_cu).write_text(AGENT_OPT_CUDA_SOURCE.lstrip(), encoding="utf-8")
        print(f"Wrote standalone CUDA source to {args.dump_cu}")
        if not args.live and not args.replay:
            return

    if args.live:
        res = run_live(args)
        if args.out_json:
            Path(args.out_json).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    else:
        run_replay()


if __name__ == "__main__":
    main()
