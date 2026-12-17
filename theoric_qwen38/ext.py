"""PyTorch / vLLM / SGLang CUDA-Graph-Safe Extension for Qwen/Qwen3.8-27B (H200 & B200).

Compiles `qwen38_27b_kernels.cu` via `torch.utils.cpp_extension.load_inline` with automatic
Hopper (`sm_90a`) or Blackwell (`sm_100a`) target flags, registers every kernel via
`torch.library.custom_op` + `.register_fake` (safe for `torch.compile`, TorchInductor
piecewise graphs, and FULL CUDA-Graph capture), and provides drop-in patchers for BOTH:
  - `install_vllm_qwen38_patch()`   (vLLM 0.33–0.35+ / nightly, incl. `vllm.models.qwen3_5.nvidia`)
  - `install_sglang_qwen38_patch()` (SGLang 0.5–1.0+ / main, incl. merged `in_proj` & CUDA graphs)
"""
from __future__ import annotations

import glob
import inspect
import json
import math
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Optional


def _ensure_cuda_wheel_symlinks(cuda_home: str) -> list[str]:
    """Ensure `{cuda_home}/lib64` and unversioned `lib*.so` symlinks exist (or fallback in `/tmp`).

    PyPI `cuda-toolkit` / `nvidia-cuda-runtime` wheels place `libcudart.so.13` under
    `site-packages/nvidia/cu13/lib/` without `lib64/` or unversioned `libcudart.so`,
    which otherwise breaks `torch.utils.cpp_extension`, FlashInfer JIT, and SGLang JIT
    when linking with `-L$CUDA_HOME/lib64 -lcudart`.
    """
    so_ver_re = re.compile(r"^(lib[A-Za-z0-9_+-]+\.so)\.\d+.*$")
    lib_dir = os.path.join(cuda_home, "lib")
    lib64_dir = os.path.join(cuda_home, "lib64")
    if os.path.isdir(lib_dir) and not os.path.exists(lib64_dir) and os.access(cuda_home, os.W_OK):
        try:
            os.symlink("lib", lib64_dir)
        except OSError:
            pass

    candidate_dirs: list[str] = []
    for d in (
        [lib64_dir, lib_dir]
        + sorted(glob.glob(f"{sys.prefix}/lib/python*/site-packages/nvidia/*/lib"), reverse=True)
        + sorted(glob.glob(f"{sys.prefix}/lib/python*/dist-packages/nvidia/*/lib"), reverse=True)
        + sorted(glob.glob("/usr/local/lib/python*/site-packages/nvidia/*/lib"), reverse=True)
        + sorted(glob.glob("/usr/local/lib/python*/dist-packages/nvidia/*/lib"), reverse=True)
    ):
        if os.path.isdir(d) and d not in candidate_dirs:
            candidate_dirs.append(d)

    fallback_dir = f"/tmp/theoric_cuda_lib_links_{os.getuid()}"
    os.makedirs(fallback_dir, exist_ok=True)
    used_fallback = False

    for d in candidate_dirs:
        writable = os.access(d, os.W_OK)
        try:
            entries = sorted(os.listdir(d))
        except OSError:
            continue
        for fname in entries:
            m = so_ver_re.match(fname)
            if not m:
                continue
            unversioned = m.group(1)
            in_place = os.path.join(d, unversioned)
            if os.path.exists(in_place):
                continue
            if writable:
                try:
                    os.symlink(fname, in_place)
                    continue
                except OSError:
                    pass
            fb_link = os.path.join(fallback_dir, unversioned)
            if not os.path.exists(fb_link):
                try:
                    os.symlink(os.path.join(d, fname), fb_link)
                    used_fallback = True
                except OSError:
                    pass
            else:
                used_fallback = True

    export_dirs = ([fallback_dir] if used_fallback else []) + candidate_dirs
    for env_key in ("LIBRARY_PATH", "LD_LIBRARY_PATH"):
        cur = [p for p in os.environ.get(env_key, "").split(":") if p]
        merged = list(dict.fromkeys(export_dirs + cur))
        if merged:
            os.environ[env_key] = ":".join(merged)
    return export_dirs


def _bootstrap_cuda_home() -> Optional[str]:
    existing = shutil.which("nvcc")
    if existing is not None:
        cuda_home = os.path.dirname(os.path.dirname(os.path.realpath(existing)))
        os.environ.setdefault("CUDA_HOME", cuda_home)
        _ensure_cuda_wheel_symlinks(os.environ["CUDA_HOME"])
        return os.environ["CUDA_HOME"]
    candidates = (
        sorted(glob.glob(f"{sys.prefix}/lib/python*/site-packages/nvidia/*/bin/nvcc"), reverse=True)
        + sorted(glob.glob(f"{sys.prefix}/lib/python*/dist-packages/nvidia/*/bin/nvcc"), reverse=True)
        + sorted(glob.glob("/usr/local/cuda*/bin/nvcc"), reverse=True)
        + sorted(glob.glob("/usr/local/lib/python*/dist-packages/nvidia/*/bin/nvcc"), reverse=True)
        + sorted(glob.glob("/usr/local/lib/python*/site-packages/nvidia/*/bin/nvcc"), reverse=True)
    )
    for nvcc_bin in candidates:
        if os.path.isfile(nvcc_bin) and os.access(nvcc_bin, os.X_OK):
            bin_dir = os.path.dirname(nvcc_bin)
            cuda_home = os.path.dirname(bin_dir)
            os.environ["PATH"] = f"{bin_dir}:{os.environ.get('PATH', '')}"
            os.environ["CUDA_HOME"] = cuda_home
            _ensure_cuda_wheel_symlinks(cuda_home)
            return cuda_home
    if os.environ.get("CUDA_HOME"):
        _ensure_cuda_wheel_symlinks(os.environ["CUDA_HOME"])
    return os.environ.get("CUDA_HOME")


_BOOTSTRAPPED_CUDA_HOME = _bootstrap_cuda_home()

import torch
import torch.utils.cpp_extension as _cpp_ext
from torch.utils.cpp_extension import load_inline

if _BOOTSTRAPPED_CUDA_HOME and getattr(_cpp_ext, "CUDA_HOME", None) is None:
    _cpp_ext.CUDA_HOME = _BOOTSTRAPPED_CUDA_HOME

_HERE = Path(__file__).resolve().parent
_CU_PATH = (_HERE / "csrc" / "qwen38_27b_kernels.cu") if (_HERE / "csrc" / "qwen38_27b_kernels.cu").is_file() else (_HERE / "qwen38_27b_kernels.cu")
_EXT = None

_PATCH_STATS: dict[str, int] = {
    "rmsnorm0": 0,
    "rmsnorm1_inplace": 0,
    "rmsnorm1": 0,
    "rmsnorm3": 0,
    "causal_conv1d": 0,
    "causal_conv1d_prefill": 0,
    "gated_delta_rule": 0,
    "rmsnorm_gated_silu": 0,
    "gdn_fused_superkernel": 0,
    "gdn_prefill_fused_conv_prep": 0,
    "gdn_prefill_post_conv_prep": 0,
    "gdn_prefill_gating": 0,
    "qk_rmsnorm_mrope_gate": 0,
    "qkv_rmsnorm_mrope_kvcache": 0,
    "paged_gqa_decode_gated": 0,
    "attn_sigmoid_gate": 0,
    "sliced_swiglu": 0,
    "fused_mlp": 0,
    "theoric_linear": 0,
    "gdn_merged_in_proj": 0,
}
_PATCH_TOTAL_CALLS = 0
_LAST_PATCHED_MAP: dict[str, bool] = {}
_SKIP_VLLM_KV_CACHE_UPDATE = False

# Exact Qwen/Qwen3.8-27B language-model linear projection shapes (excludes vision encoder)
_QWEN38_LINEAR_SHAPES: frozenset[tuple[int, int]] = frozenset({
    (34816, 5120),
    (5120, 17408),
    (16480, 5120),
    (16384, 5120),
    (5120, 6144),
    (14336, 5120),
    (248320, 5120),
})

# Pointer-stable per-device workspace for Split-K skinny GEMM + cuBLASLt (CUDA-Graph safe)
_GEMM_WORKSPACES: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_MLP_INTER_WORKSPACES: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}


def _get_gemm_workspace(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    cur = _GEMM_WORKSPACES.get(dev_idx)
    if cur is not None:
        return cur
    # Supports 4-split [4, 32, 16480] and Stream-K [2 * 660, 32, 64] partial accumulators (10.31 MiB)
    ws_part = torch.empty((2 * 660 * 32 * 64,), dtype=torch.float32, device=device)
    ws_sem = torch.zeros((248320 // 4,), dtype=torch.int32, device=device)
    ws_lt = torch.empty((32 * 1024 * 1024,), dtype=torch.uint8, device=device)
    _GEMM_WORKSPACES[dev_idx] = (ws_part, ws_sem, ws_lt)
    return ws_part, ws_sem, ws_lt


def _get_mlp_workspace(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """L2-pinned persistent [32, 17408] & [32, 34816] BF16 buffers shared across all 64 MLP layers."""
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    cur = _MLP_INTER_WORKSPACES.get(dev_idx)
    if cur is not None:
        return cur
    ws_inter = torch.empty((32, 17408), dtype=torch.bfloat16, device=device)
    ws_gu = torch.empty((32, 34816), dtype=torch.bfloat16, device=device)
    _MLP_INTER_WORKSPACES[dev_idx] = (ws_inter, ws_gu)
    return ws_inter, ws_gu


_PREWARMED_LT_SHAPES_PY: set[tuple[int, int, int]] = set()


def _maybe_prewarm_shape_py(w: torch.Tensor) -> None:
    """Eagerly Cold-L2 auto-tune `w` on first encounter (even during M > 32 startup dummy prefill)."""
    dev_idx = w.device.index if w.device.index is not None else 0
    skey = (dev_idx, int(w.shape[0]), int(w.shape[1]))
    if skey in _PREWARMED_LT_SHAPES_PY:
        return
    if torch.compiler.is_compiling() or not w.is_cuda or torch.cuda.is_current_stream_capturing():
        return
    _PREWARMED_LT_SHAPES_PY.add(skey)
    _, _, ws_lt = _get_gemm_workspace(w.device)
    get_ext().prewarm_cublaslt_shape(w, ws_lt)

# Pointer-stable per-device workspace for self-resetting atomic Split-KV GQA decode
_GQA_SPLITK_WORKSPACES: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]] = {}
_GQA_SPLITK_RETAINED: list[torch.Tensor] = []


def _get_gqa_splitk_workspace(
    device: torch.device, batch_b: int, num_splits: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    req_parts = max(4096, 4 * batch_b * num_splits)
    req_bh = max(256, 4 * batch_b)
    cur = _GQA_SPLITK_WORKSPACES.get(dev_idx)
    if cur is not None and cur[3] >= req_parts and cur[4] >= req_bh:
        return cur[0], cur[1], cur[2]
    if cur is not None:
        # Retain prior buffers so any earlier captured CUDA graph never dangles
        _GQA_SPLITK_RETAINED.extend((cur[0], cur[1], cur[2]))
    ws_ml = torch.empty((req_parts * 12,), dtype=torch.float32, device=device)
    ws_acc = torch.empty((req_parts * 1536,), dtype=torch.float32, device=device)
    ws_sem = torch.zeros((req_bh,), dtype=torch.int32, device=device)
    _GQA_SPLITK_WORKSPACES[dev_idx] = (ws_ml, ws_acc, ws_sem, req_parts, req_bh)
    return ws_ml, ws_acc, ws_sem


def select_gqa_num_splits(batch_b: int, max_seqlen_k: int) -> int:
    """Silicon-calibrated Split-KV schedule from physical H200 CUPTI (`h200_full_attn_cupti.json`)."""
    if max_seqlen_k <= 32:
        return 1
    if batch_b <= 1:
        if max_seqlen_k <= 256:
            return 8
        if max_seqlen_k <= 512:
            return 16
        if max_seqlen_k <= 2048:
            return 32
        return 64
    if batch_b <= 4:
        return 8 if max_seqlen_k <= 128 else 16
    return 8


def should_use_custom_gqa_decode(batch_b: int, max_seqlen_k: int, mode: str = "auto") -> bool:
    """Adaptive Best regime selector between All-Fused 2-Kernel and Hybrid (qkv_kvcache + FA3 + gate).

    Physical H200 16-layer CUDA-Graph crossover (`h200_full_attn_cupti.json`):
      - B = 1, L <= 1024: All-Fused 2-Kernel wins (1.19x-1.65x, -47 to -102 us/tok)
      - B <= 4, L <= 512: All-Fused 2-Kernel wins (1.27x, -64 us/tok)
      - B <= 8, L <= 256: All-Fused 2-Kernel wins (1.47x-1.53x, -96 to -105 us/tok)
      - Larger (B, L):    Hybrid (qkv_kvcache + FA3 + gate) wins (1.07x-1.19x, -43 to -54 us/tok)
    """
    m = mode.strip().lower()
    if m in ("off", "false", "0", "hybrid", "fa3"):
        return False
    if m in ("all_fused", "2kernel", "custom_gqa", "force_gqa"):
        return 0 < batch_b <= 16
    # Default "auto": exact silicon crossover
    if batch_b == 1:
        return max_seqlen_k <= 1024
    if batch_b <= 4:
        return max_seqlen_k <= 512
    if batch_b <= 8:
        return max_seqlen_k <= 256
    return False


def _flush_stats_if_configured() -> None:
    stats_dir = os.environ.get("THEORIC_STATS_DIR")
    if not stats_dir or _PATCH_TOTAL_CALLS == 0:
        return
    try:
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return
    except Exception:
        pass
    try:
        os.makedirs(stats_dir, exist_ok=True)
        tmp_p = os.path.join(stats_dir, f".worker_{os.getpid()}.json.tmp")
        dst_p = os.path.join(stats_dir, f"worker_{os.getpid()}.json")
        with open(tmp_p, "w", encoding="utf-8") as f:
            json.dump(
                {"pid": os.getpid(), "patched": _LAST_PATCHED_MAP, "stats": dict(_PATCH_STATS)},
                f,
            )
        os.replace(tmp_p, dst_p)
    except Exception:
        pass


def _record_stat(key: str) -> None:
    global _PATCH_TOTAL_CALLS
    _PATCH_STATS[key] += 1
    _PATCH_TOTAL_CALLS += 1
    if _PATCH_TOTAL_CALLS in (1, 16, 128, 512) or (_PATCH_TOTAL_CALLS % 1024 == 0):
        _flush_stats_if_configured()


def get_patch_stats() -> dict[str, int]:
    """Return dispatch call counts recorded across patched vLLM / SGLang operators."""
    return dict(_PATCH_STATS)


def reset_patch_stats() -> None:
    global _PATCH_TOTAL_CALLS
    for k in _PATCH_STATS:
        _PATCH_STATS[k] = 0
    _PATCH_TOTAL_CALLS = 0


_CPP_BINDINGS = r"""
#include <torch/extension.h>
#include <ATen/ATen.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cublasLt.h>
#include <algorithm>
#include <atomic>
#include <mutex>
#include <stdint.h>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

extern "C" {
void qwen38_rmsnorm1_b640_v8(const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, __nv_bfloat16*, uint32_t, float);
void qwen38_rmsnorm3_b640_v8(const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, __nv_bfloat16*, uint32_t, float);
void qwen38_gdn_8tile_b128(const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, const float*, const __nv_bfloat16*, __nv_bfloat16*, const float*, float*, const int32_t*, uint64_t, uint64_t, float);
void qwen38_gdn_4tile_b128(const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, const float*, const __nv_bfloat16*, __nv_bfloat16*, const float*, float*, const int32_t*, uint64_t, uint64_t, float);
void qwen38_gdn_fused_ba_rmsnorm_silu_b512(const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, const float*, const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, const float*, float*, const int32_t*, uint64_t, uint64_t, uint64_t, float, float);
void qwen38_gdn_fused_ba_rmsnorm_silu_b256(const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, const float*, const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, const float*, float*, const int32_t*, uint64_t, uint64_t, uint64_t, float, float);
void qwen38_conv1d_g80_b64_c2(const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, const int32_t*, __nv_bfloat16*, uint64_t, uint64_t, uint64_t, uint32_t);
void qwen38_rmsnorm_gated_g12_b128(const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, uint64_t, uint32_t, float);
void qwen38_rmsnorm_gated_g6_b256(const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, uint64_t, uint32_t, float);
void qwen38_qk_rmsnorm_mrope_g14_b64(const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, __nv_bfloat16*, __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, const int64_t*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);
void qwen38_qk_rmsnorm_mrope_g7_b128(const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, __nv_bfloat16*, __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, const int64_t*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);
void qwen38_swiglu_2d_g34_b64_v1(const __nv_bfloat16*, __nv_bfloat16*);
void qwen38_swiglu_2d_g17_b128_v1(const __nv_bfloat16*, __nv_bfloat16*);
void qwen38_swiglu_2d_prefill_b128(const __nv_bfloat16*, __nv_bfloat16*);
void qwen38_sigmoid_gate_g6_b128_v1(const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*);

// Flexible live-framework entry points
void qwen38_rmsnorm0_b640_v8(const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, uint32_t, float);
void qwen38_rmsnorm1_inplace_b640_v8(__nv_bfloat16*, __nv_bfloat16*, const __nv_bfloat16*, uint32_t, float);
void qwen38_gdn_flex_8tile_b128(const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, const float*, const __nv_bfloat16*, __nv_bfloat16*, float*, const int32_t*, uint64_t, uint64_t, uint64_t, uint64_t, int32_t, float);
void qwen38_gdn_flex_4tile_b128(const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, const float*, const __nv_bfloat16*, __nv_bfloat16*, float*, const int32_t*, uint64_t, uint64_t, uint64_t, uint64_t, int32_t, float);
void qwen38_gdn_fused_flex_b512(const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, const float*, const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, float*, const int32_t*, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, int32_t, float, float);
void qwen38_gdn_fused_flex_b256(const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, const float*, const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, float*, const int32_t*, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, int32_t, float, float);
void qwen38_conv1d_ds_g40_b64_c4(const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, const int32_t*, __nv_bfloat16*, uint64_t, uint64_t, uint64_t, int32_t, uint32_t);
void qwen38_conv1d_flex_g80_b64_c2(const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, const int32_t*, __nv_bfloat16*, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, int32_t, uint32_t);
void qwen38_qk_rmsnorm_mrope_flex_g14_b64(const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, __nv_bfloat16*, __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, const void*, const void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float);
void qwen38_qk_rmsnorm_mrope_flex_g7_b128(const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, __nv_bfloat16*, __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, const void*, const void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float);
void qwen38_sigmoid_gate_flex_g6_b128(const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, uint64_t);
void qwen38_sigmoid_gate_prefill_b128(const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, uint64_t);
void qwen38_qkv_mrope_kvcache_flex_g16_b64(const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, __nv_bfloat16*, __nv_bfloat16*, __nv_bfloat16*, __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, const void*, const void*, const void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint64_t, uint64_t, uint64_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float);
void qwen38_qkv_mrope_kvcache_flex_g8_b128(const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, __nv_bfloat16*, __nv_bfloat16*, __nv_bfloat16*, __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, const void*, const void*, const void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint64_t, uint64_t, uint64_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float);
void qwen38_qkv_mrope_kvcache_flex_g4_b256(const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, __nv_bfloat16*, __nv_bfloat16*, __nv_bfloat16*, __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, const void*, const void*, const void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint64_t, uint64_t, uint64_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float);
void qwen38_gqa6_d256_flex_1split_b128(const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, const int32_t*, const int32_t*, const __nv_bfloat16*, __nv_bfloat16*, uint32_t, uint64_t, uint64_t, uint64_t, uint32_t, uint32_t, uint32_t, uint32_t, float, uint32_t);
void qwen38_gqa6_d256_flex_1split_b256(const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, const int32_t*, const int32_t*, const __nv_bfloat16*, __nv_bfloat16*, uint32_t, uint64_t, uint64_t, uint64_t, uint32_t, uint32_t, uint32_t, uint32_t, float, uint32_t);
void qwen38_gqa6_d256_flex_atomic_splitk_b128(const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, const int32_t*, const int32_t*, const __nv_bfloat16*, __nv_bfloat16*, float*, float*, uint32_t*, uint32_t, uint64_t, uint64_t, uint64_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float, uint32_t);

// Prefill entry points
void qwen38_causal_conv1d_prefill_silu(const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, const void*, const void*, const void*, __nv_bfloat16*, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint32_t, uint32_t, uint32_t, uint32_t, int32_t, int32_t, uint32_t);
void qwen38_gdn_prefill_fused_conv_prep(const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, const void*, const void*, const void*, const __nv_bfloat16*, const __nv_bfloat16*, const float*, const void*, __nv_bfloat16*, __nv_bfloat16*, __nv_bfloat16*, float*, float*, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float, int32_t, int32_t);
void qwen38_gdn_prefill_post_conv_prep(const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, const float*, const void*, __nv_bfloat16*, __nv_bfloat16*, __nv_bfloat16*, float*, float*, uint64_t, uint64_t, uint64_t, uint32_t, uint32_t, uint32_t, uint32_t, float);
void qwen38_gdn_prefill_gating(const float*, const __nv_bfloat16*, const __nv_bfloat16*, const void*, float*, float*, uint64_t, uint64_t, uint32_t, uint32_t, uint32_t, float, float);

// Decode Matrix-Streaming GEMV, cp.async+ldmatrix+HMMA Skinny-GEMM, and Fused MLP Gate+Up+SwiGLU
void qwen38_gemv_l1_m1_b128(const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, float*, uint32_t*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);
void qwen38_gemv_l1_m4_b128(const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, float*, uint32_t*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);
void qwen38_mlp_gate_up_swiglu_l1_m1_b128(const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, uint32_t, uint32_t, uint32_t);
void qwen38_mlp_gate_up_swiglu_l1_m4_b128(const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, uint32_t, uint32_t, uint32_t);
void qwen38_mlp_gate_up_swiglu_cpasync_m16_bn16_b64(const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, uint32_t, uint32_t, uint32_t);
void qwen38_cpasync_hmma_m16_bn32_b128(const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, float*, uint32_t*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);
void qwen38_cpasync_warpk4_m16_bn8_b128(const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, uint32_t, uint32_t, uint32_t, uint32_t);
void qwen38_gemv_l1_w4r1_m1_b128(const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, uint32_t, uint32_t, uint32_t, uint32_t);
void qwen38_gemv_l1_w4r1_m4_b128(const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, uint32_t, uint32_t, uint32_t, uint32_t);
void qwen38_streamk_mlp_gate_up_swiglu_m16_bn32_b128(const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, float*, uint32_t, uint32_t, uint32_t);
void qwen38_streamk_mlp_swiglu_fixup_bf16(const float*, __nv_bfloat16*, uint32_t, uint32_t, uint32_t, uint32_t);
void qwen38_sk1k_mlp_gate_up_swiglu_m16_bn32_b128(const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, float*, uint32_t*, uint32_t, uint32_t, uint32_t);
void qwen38_cpasync_v6_hmma_m16_bn32_b128(const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, float*, uint32_t*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);
}

static inline const __nv_bfloat16* bf16_ptr(const torch::Tensor& t) {
    return reinterpret_cast<const __nv_bfloat16*>(t.data_ptr<at::BFloat16>());
}
static inline __nv_bfloat16* bf16_mut_ptr(torch::Tensor& t) {
    return reinterpret_cast<__nv_bfloat16*>(t.data_ptr<at::BFloat16>());
}

void launch_rmsnorm0(torch::Tensor in_x, torch::Tensor w, torch::Tensor out_y, double eps) {
    const uint32_t b = static_cast<uint32_t>(in_x.numel() / 5120);
    if (b == 0) return;
    auto stream = c10::cuda::getCurrentCUDAStream();
    const __nv_bfloat16* px = bf16_ptr(in_x);
    const __nv_bfloat16* pw = bf16_ptr(w);
    __nv_bfloat16* py = bf16_mut_ptr(out_y);
    uint32_t b_arg = b; float eps_arg = static_cast<float>(eps);
    void* kargs[] = {&px, &pw, &py, &b_arg, &eps_arg};
    cudaLaunchKernel((const void*)qwen38_rmsnorm0_b640_v8, dim3(b, 1, 1), dim3(640, 1, 1), kargs, 0, stream);
}

void launch_rmsnorm1_inplace(torch::Tensor x_inout, torch::Tensor residual_inout, torch::Tensor w, double eps) {
    const uint32_t b = static_cast<uint32_t>(x_inout.numel() / 5120);
    if (b == 0) return;
    auto stream = c10::cuda::getCurrentCUDAStream();
    __nv_bfloat16* px = bf16_mut_ptr(x_inout);
    __nv_bfloat16* pr = bf16_mut_ptr(residual_inout);
    const __nv_bfloat16* pw = bf16_ptr(w);
    uint32_t b_arg = b; float eps_arg = static_cast<float>(eps);
    void* kargs[] = {&px, &pr, &pw, &b_arg, &eps_arg};
    cudaLaunchKernel((const void*)qwen38_rmsnorm1_inplace_b640_v8, dim3(b, 1, 1), dim3(640, 1, 1), kargs, 0, stream);
}

void launch_rmsnorm1(torch::Tensor in0, torch::Tensor in1, torch::Tensor w,
                     c10::optional<torch::Tensor> out_u, torch::Tensor out, double eps) {
    const uint32_t b = static_cast<uint32_t>(in0.numel() / 5120);
    if (b == 0) return;
    auto stream = c10::cuda::getCurrentCUDAStream();
    uint32_t b_arg = b; float eps_arg = static_cast<float>(eps);
    const __nv_bfloat16* p0 = bf16_ptr(in0);
    const __nv_bfloat16* p1 = bf16_ptr(in1);
    const __nv_bfloat16* pw = bf16_ptr(w);
    __nv_bfloat16* pu = out_u.has_value() ? bf16_mut_ptr(out_u.value()) : nullptr;
    __nv_bfloat16* po = bf16_mut_ptr(out);
    void* kargs[] = {&p0, &p1, &pw, &pu, &po, &b_arg, &eps_arg};
    cudaLaunchKernel((const void*)qwen38_rmsnorm1_b640_v8, dim3(b, 1, 1), dim3(640, 1, 1), kargs, 0, stream);
}

void launch_rmsnorm3(torch::Tensor in0, torch::Tensor in1, torch::Tensor in2, torch::Tensor w,
                     torch::Tensor out_u, torch::Tensor out_y, double eps) {
    const uint32_t b = static_cast<uint32_t>(in0.numel() / 5120);
    if (b == 0) return;
    auto stream = c10::cuda::getCurrentCUDAStream();
    const __nv_bfloat16* p0 = bf16_ptr(in0);
    const __nv_bfloat16* p1 = bf16_ptr(in1);
    const __nv_bfloat16* p2 = bf16_ptr(in2);
    const __nv_bfloat16* pw = bf16_ptr(w);
    __nv_bfloat16* pu = bf16_mut_ptr(out_u);
    __nv_bfloat16* py = bf16_mut_ptr(out_y);
    uint32_t b_arg = b; float eps_arg = static_cast<float>(eps);
    void* kargs[] = {&p0, &p1, &p2, &pw, &pu, &py, &b_arg, &eps_arg};
    cudaLaunchKernel((const void*)qwen38_rmsnorm3_b640_v8, dim3(b, 1, 1), dim3(640, 1, 1), kargs, 0, stream);
}

void launch_gdn_decode(torch::Tensor mixed_qkv, torch::Tensor a, torch::Tensor b_ten,
                       torch::Tensor A_log, torch::Tensor dt_bias, torch::Tensor o,
                       torch::Tensor h0, torch::Tensor ht, torch::Tensor slots, double scale) {
    const uint32_t batch_b = static_cast<uint32_t>(slots.numel());
    if (batch_b == 0) return;
    auto stream = c10::cuda::getCurrentCUDAStream();
    const __nv_bfloat16* pqkv = bf16_ptr(mixed_qkv);
    const __nv_bfloat16* pa = bf16_ptr(a);
    const __nv_bfloat16* pb = bf16_ptr(b_ten);
    const float* palog = A_log.data_ptr<float>();
    const __nv_bfloat16* pdt = bf16_ptr(dt_bias);
    __nv_bfloat16* po = bf16_mut_ptr(o);
    const float* ph0 = h0.data_ptr<float>();
    float* pht = ht.data_ptr<float>();
    const int32_t* pslots = slots.data_ptr<int32_t>();
    uint64_t qkv_stride = static_cast<uint64_t>(mixed_qkv.stride(0));
    uint64_t state_stride = static_cast<uint64_t>(h0.stride(0));
    float sc = static_cast<float>(scale);
    void* kargs[] = {&pqkv, &pa, &pb, &palog, &pdt, &po, &ph0, &pht, &pslots, &qkv_stride, &state_stride, &sc};
    if (batch_b <= 16) {
        cudaLaunchKernel((const void*)qwen38_gdn_8tile_b128, dim3(8, 48 * batch_b, 1), dim3(128, 1, 1), kargs, 0, stream);
    } else {
        cudaLaunchKernel((const void*)qwen38_gdn_4tile_b128, dim3(4, 48 * batch_b, 1), dim3(128, 1, 1), kargs, 0, stream);
    }
}

void launch_gdn_flex(torch::Tensor mixed_qkv, torch::Tensor a, torch::Tensor b_ten,
                     torch::Tensor A_log, torch::Tensor dt_bias, torch::Tensor o,
                     torch::Tensor ssm_state, torch::Tensor slots,
                     int64_t min_valid_slot, double scale) {
    const uint32_t batch_b = static_cast<uint32_t>(slots.numel());
    if (batch_b == 0) return;
    auto stream = c10::cuda::getCurrentCUDAStream();
    const __nv_bfloat16* pqkv = bf16_ptr(mixed_qkv);
    const __nv_bfloat16* pa = bf16_ptr(a);
    const __nv_bfloat16* pb = bf16_ptr(b_ten);
    const float* palog = A_log.data_ptr<float>();
    const __nv_bfloat16* pdt = bf16_ptr(dt_bias);
    __nv_bfloat16* po = bf16_mut_ptr(o);
    float* pst = ssm_state.data_ptr<float>();
    const int32_t* pslots = slots.data_ptr<int32_t>();
    uint64_t qkv_s = static_cast<uint64_t>(mixed_qkv.stride(0));
    uint64_t a_s = static_cast<uint64_t>(a.stride(0));
    uint64_t b_s = static_cast<uint64_t>(b_ten.stride(0));
    uint64_t st_s = static_cast<uint64_t>(ssm_state.stride(0));
    int32_t mvs = static_cast<int32_t>(min_valid_slot);
    float sc = static_cast<float>(scale);
    void* kargs[] = {&pqkv, &pa, &pb, &palog, &pdt, &po, &pst, &pslots, &qkv_s, &a_s, &b_s, &st_s, &mvs, &sc};
    if (batch_b <= 16) {
        cudaLaunchKernel((const void*)qwen38_gdn_flex_8tile_b128, dim3(8, 48 * batch_b, 1), dim3(128, 1, 1), kargs, 0, stream);
    } else {
        cudaLaunchKernel((const void*)qwen38_gdn_flex_4tile_b128, dim3(4, 48 * batch_b, 1), dim3(128, 1, 1), kargs, 0, stream);
    }
}

void launch_gdn_fused_superkernel(torch::Tensor mixed_qkv, torch::Tensor z_ten, torch::Tensor packed_ba,
                                  torch::Tensor A_log, torch::Tensor dt_bias, torch::Tensor w_norm,
                                  torch::Tensor out, torch::Tensor h0, torch::Tensor ht,
                                  torch::Tensor slots, double scale, double eps) {
    const uint32_t batch_b = static_cast<uint32_t>(slots.numel());
    if (batch_b == 0) return;
    auto stream = c10::cuda::getCurrentCUDAStream();
    const __nv_bfloat16* pqkv = bf16_ptr(mixed_qkv);
    const __nv_bfloat16* pz = bf16_ptr(z_ten);
    const __nv_bfloat16* pba = bf16_ptr(packed_ba);
    const float* palog = A_log.data_ptr<float>();
    const __nv_bfloat16* pdt = bf16_ptr(dt_bias);
    const __nv_bfloat16* pwn = bf16_ptr(w_norm);
    __nv_bfloat16* pout = bf16_mut_ptr(out);
    const float* ph0 = h0.data_ptr<float>();
    float* pht = ht.data_ptr<float>();
    const int32_t* pslots = slots.data_ptr<int32_t>();
    uint64_t qkv_stride = static_cast<uint64_t>(mixed_qkv.stride(0));
    uint64_t z_stride = static_cast<uint64_t>(z_ten.stride(0));
    uint64_t state_stride = static_cast<uint64_t>(h0.stride(0));
    float sc = static_cast<float>(scale);
    float eps_f = static_cast<float>(eps);
    void* kargs[] = {&pqkv, &pz, &pba, &palog, &pdt, &pwn, &pout, &ph0, &pht, &pslots,
                     &qkv_stride, &z_stride, &state_stride, &sc, &eps_f};
    if (batch_b <= 4 || batch_b >= 16) {
        cudaLaunchKernel((const void*)qwen38_gdn_fused_ba_rmsnorm_silu_b512,
                         dim3(1, 48 * batch_b, 1), dim3(512, 1, 1), kargs, 0, stream);
    } else {
        cudaLaunchKernel((const void*)qwen38_gdn_fused_ba_rmsnorm_silu_b256,
                         dim3(1, 48 * batch_b, 1), dim3(256, 1, 1), kargs, 0, stream);
    }
}

void launch_gdn_fused_flex(torch::Tensor mixed_qkv, torch::Tensor z_ten,
                           torch::Tensor b_ten, torch::Tensor a_ten,
                           torch::Tensor A_log, torch::Tensor dt_bias, torch::Tensor w_norm,
                           torch::Tensor out, torch::Tensor ssm_state, torch::Tensor slots,
                           int64_t min_valid_slot, double scale, double eps) {
    const uint32_t batch_b = static_cast<uint32_t>(slots.numel());
    if (batch_b == 0) return;
    auto stream = c10::cuda::getCurrentCUDAStream();
    const __nv_bfloat16* pqkv = bf16_ptr(mixed_qkv);
    const __nv_bfloat16* pz = bf16_ptr(z_ten);
    const __nv_bfloat16* pb = bf16_ptr(b_ten);
    const __nv_bfloat16* pa = bf16_ptr(a_ten);
    const float* palog = A_log.data_ptr<float>();
    const __nv_bfloat16* pdt = bf16_ptr(dt_bias);
    const __nv_bfloat16* pwn = bf16_ptr(w_norm);
    __nv_bfloat16* pout = bf16_mut_ptr(out);
    float* pst = ssm_state.data_ptr<float>();
    const int32_t* pslots = slots.data_ptr<int32_t>();
    uint64_t qkv_s = static_cast<uint64_t>(mixed_qkv.stride(0));
    uint64_t z_s = static_cast<uint64_t>(z_ten.stride(0));
    uint64_t b_s = static_cast<uint64_t>(b_ten.stride(0));
    uint64_t a_s = static_cast<uint64_t>(a_ten.stride(0));
    uint64_t st_s = static_cast<uint64_t>(ssm_state.stride(0));
    int32_t mvs = static_cast<int32_t>(min_valid_slot);
    float sc = static_cast<float>(scale);
    float eps_f = static_cast<float>(eps);
    void* kargs[] = {&pqkv, &pz, &pb, &pa, &palog, &pdt, &pwn, &pout, &pst, &pslots,
                     &qkv_s, &z_s, &b_s, &a_s, &st_s, &mvs, &sc, &eps_f};
    if (batch_b <= 4 || batch_b >= 16) {
        cudaLaunchKernel((const void*)qwen38_gdn_fused_flex_b512,
                         dim3(1, 48 * batch_b, 1), dim3(512, 1, 1), kargs, 0, stream);
    } else {
        cudaLaunchKernel((const void*)qwen38_gdn_fused_flex_b256,
                         dim3(1, 48 * batch_b, 1), dim3(256, 1, 1), kargs, 0, stream);
    }
}

void launch_causal_conv1d(torch::Tensor x, torch::Tensor w, torch::Tensor conv_state,
                          torch::Tensor slots, torch::Tensor o) {
    const uint32_t batch_b = static_cast<uint32_t>(slots.numel());
    if (batch_b == 0) return;
    auto stream = c10::cuda::getCurrentCUDAStream();
    const __nv_bfloat16* px = bf16_ptr(x);
    const __nv_bfloat16* pw = bf16_ptr(w);
    __nv_bfloat16* pcs = bf16_mut_ptr(conv_state);
    const int32_t* pslots = slots.data_ptr<int32_t>();
    __nv_bfloat16* po = bf16_mut_ptr(o);
    uint64_t xs = static_cast<uint64_t>(x.stride(0));
    uint64_t os = static_cast<uint64_t>(o.stride(0));
    uint64_t css = static_cast<uint64_t>(conv_state.stride(0));
    uint32_t b_arg = batch_b;
    void* kargs[] = {&px, &pw, &pcs, &pslots, &po, &xs, &os, &css, &b_arg};
    cudaLaunchKernel((const void*)qwen38_conv1d_g80_b64_c2, dim3(batch_b, 80, 1), dim3(64, 1, 1), kargs, 0, stream);
}

void launch_conv1d_flex(torch::Tensor x, torch::Tensor w, torch::Tensor conv_state,
                        torch::Tensor slots, torch::Tensor o,
                        int64_t conv_dim_stride, int64_t conv_tap_stride,
                        int64_t min_valid_slot) {
    const uint32_t batch_b = static_cast<uint32_t>(slots.numel());
    if (batch_b == 0) return;
    auto stream = c10::cuda::getCurrentCUDAStream();
    const __nv_bfloat16* px = bf16_ptr(x);
    const __nv_bfloat16* pw = bf16_ptr(w);
    __nv_bfloat16* pcs = bf16_mut_ptr(conv_state);
    const int32_t* pslots = slots.data_ptr<int32_t>();
    __nv_bfloat16* po = bf16_mut_ptr(o);
    uint64_t xs = static_cast<uint64_t>(x.stride(0));
    uint64_t os = static_cast<uint64_t>(o.stride(0));
    uint64_t css = static_cast<uint64_t>(conv_state.stride(0));
    uint64_t cds = static_cast<uint64_t>(conv_dim_stride);
    uint64_t cts = static_cast<uint64_t>(conv_tap_stride);
    int32_t mvs = static_cast<int32_t>(min_valid_slot);
    uint32_t b_arg = batch_b;
    if (cds == 3ULL && cts == 1ULL &&
        ((xs | os | css) & 3ULL) == 0ULL &&
        ((reinterpret_cast<uintptr_t>(px) | reinterpret_cast<uintptr_t>(po) | reinterpret_cast<uintptr_t>(pcs)) & 7ULL) == 0ULL) {
        void* ds_args[] = {&px, &pw, &pcs, &pslots, &po, &xs, &os, &css, &mvs, &b_arg};
        cudaLaunchKernel((const void*)qwen38_conv1d_ds_g40_b64_c4, dim3(batch_b, 40, 1), dim3(64, 1, 1), ds_args, 0, stream);
    } else {
        void* kargs[] = {&px, &pw, &pcs, &pslots, &po, &xs, &os, &css, &cds, &cts, &mvs, &b_arg};
        cudaLaunchKernel((const void*)qwen38_conv1d_flex_g80_b64_c2, dim3(batch_b, 80, 1), dim3(64, 1, 1), kargs, 0, stream);
    }
}

void launch_rmsnorm_gated_silu(torch::Tensor in_o, torch::Tensor w, torch::Tensor in_z,
                               torch::Tensor out, double eps) {
    const uint32_t total_rows = static_cast<uint32_t>(in_o.numel() / 128);
    if (total_rows == 0) return;
    const uint32_t batch_b = total_rows / 48u;
    auto stream = c10::cuda::getCurrentCUDAStream();
    const __nv_bfloat16* po = bf16_ptr(in_o);
    const __nv_bfloat16* pw = bf16_ptr(w);
    const __nv_bfloat16* pz = bf16_ptr(in_z);
    __nv_bfloat16* pout = bf16_mut_ptr(out);
    uint64_t zs = static_cast<uint64_t>(in_z.stride(0));
    uint32_t rows_arg = total_rows;
    float eps_f = static_cast<float>(eps);
    void* kargs[] = {&po, &pw, &pz, &pout, &zs, &rows_arg, &eps_f};
    if (batch_b <= 8 || batch_b > 64) {
        cudaLaunchKernel((const void*)qwen38_rmsnorm_gated_g6_b256, dim3((total_rows + 7) / 8, 1, 1), dim3(256, 1, 1), kargs, 0, stream);
    } else {
        cudaLaunchKernel((const void*)qwen38_rmsnorm_gated_g12_b128, dim3((total_rows + 3) / 4, 1, 1), dim3(128, 1, 1), kargs, 0, stream);
    }
}

void launch_qk_rmsnorm_mrope_gate(torch::Tensor q_gate, torch::Tensor k_in,
                                  torch::Tensor q_out, torch::Tensor k_out, torch::Tensor gate_out,
                                  torch::Tensor wq, torch::Tensor wk,
                                  torch::Tensor cos_sin, torch::Tensor positions) {
    const uint32_t batch_b = static_cast<uint32_t>(q_gate.size(0));
    if (batch_b == 0) return;
    auto stream = c10::cuda::getCurrentCUDAStream();
    const __nv_bfloat16* pqg = bf16_ptr(q_gate);
    const __nv_bfloat16* pki = bf16_ptr(k_in);
    __nv_bfloat16* pqo = bf16_mut_ptr(q_out);
    __nv_bfloat16* pko = bf16_mut_ptr(k_out);
    __nv_bfloat16* pgo = bf16_mut_ptr(gate_out);
    const __nv_bfloat16* pwq = bf16_ptr(wq);
    const __nv_bfloat16* pwk = bf16_ptr(wk);
    const __nv_bfloat16* pcs = bf16_ptr(cos_sin);
    const int64_t* ppos = positions.data_ptr<int64_t>();
    uint32_t qgs = static_cast<uint32_t>(q_gate.stride(0));
    uint32_t kis = static_cast<uint32_t>(k_in.stride(0));
    uint32_t qos = static_cast<uint32_t>(q_out.stride(0));
    uint32_t kos = static_cast<uint32_t>(k_out.stride(0));
    uint32_t gos = static_cast<uint32_t>(gate_out.stride(0));
    uint32_t css = static_cast<uint32_t>(cos_sin.stride(0));
    uint32_t psm = static_cast<uint32_t>(positions.dim() == 2 ? positions.stride(0) : 0);
    void* kargs[] = {&pqg, &pki, &pqo, &pko, &pgo, &pwq, &pwk, &pcs, &ppos,
                     &qgs, &kis, &qos, &kos, &gos, &css, &psm};
    if (batch_b <= 2) {
        cudaLaunchKernel((const void*)qwen38_qk_rmsnorm_mrope_g14_b64, dim3(batch_b, 14, 1), dim3(64, 1, 1), kargs, 0, stream);
    } else {
        cudaLaunchKernel((const void*)qwen38_qk_rmsnorm_mrope_g7_b128, dim3(batch_b, 7, 1), dim3(128, 1, 1), kargs, 0, stream);
    }
}

void launch_qk_rmsnorm_mrope_flex(torch::Tensor q_gate, torch::Tensor k_in,
                                  torch::Tensor q_out, torch::Tensor k_out, torch::Tensor gate_out,
                                  torch::Tensor wq, torch::Tensor wk,
                                  torch::Tensor cos_sin, torch::Tensor positions,
                                  double eps) {
    const uint32_t batch_b = static_cast<uint32_t>(q_gate.size(0));
    if (batch_b == 0) return;
    auto stream = c10::cuda::getCurrentCUDAStream();
    const __nv_bfloat16* pqg = bf16_ptr(q_gate);
    const __nv_bfloat16* pki = bf16_ptr(k_in);
    __nv_bfloat16* pqo = bf16_mut_ptr(q_out);
    __nv_bfloat16* pko = bf16_mut_ptr(k_out);
    __nv_bfloat16* pgo = bf16_mut_ptr(gate_out);
    const __nv_bfloat16* pwq = bf16_ptr(wq);
    const __nv_bfloat16* pwk = bf16_ptr(wk);
    const void* pcs = cos_sin.data_ptr();
    const void* ppos = positions.data_ptr();
    uint32_t qgs = static_cast<uint32_t>(q_gate.stride(0));
    uint32_t kis = static_cast<uint32_t>(k_in.stride(0));
    uint32_t qos = static_cast<uint32_t>(q_out.stride(0));
    uint32_t kos = static_cast<uint32_t>(k_out.stride(0));
    uint32_t gos = static_cast<uint32_t>(gate_out.stride(0));
    uint32_t css = static_cast<uint32_t>(cos_sin.stride(0));
    uint32_t psm = static_cast<uint32_t>(positions.dim() == 2 ? positions.stride(0) : 0);
    uint32_t pi32 = static_cast<uint32_t>(positions.scalar_type() == at::kInt ? 1u : 0u);
    uint32_t cf32 = static_cast<uint32_t>(cos_sin.scalar_type() == at::kFloat ? 1u : 0u);
    float eps_f = static_cast<float>(eps);
    void* kargs[] = {&pqg, &pki, &pqo, &pko, &pgo, &pwq, &pwk, &pcs, &ppos,
                     &qgs, &kis, &qos, &kos, &gos, &css, &psm, &pi32, &cf32, &eps_f};
    if (batch_b <= 2) {
        cudaLaunchKernel((const void*)qwen38_qk_rmsnorm_mrope_flex_g14_b64, dim3(batch_b, 14, 1), dim3(64, 1, 1), kargs, 0, stream);
    } else {
        cudaLaunchKernel((const void*)qwen38_qk_rmsnorm_mrope_flex_g7_b128, dim3(batch_b, 7, 1), dim3(128, 1, 1), kargs, 0, stream);
    }
}

void launch_qkv_mrope_kvcache_flex(torch::Tensor q_gate, torch::Tensor k_in, torch::Tensor v_in,
                                   torch::Tensor q_out, c10::optional<torch::Tensor> k_out_opt,
                                   torch::Tensor gate_out,
                                   torch::Tensor k_cache, torch::Tensor v_cache,
                                   torch::Tensor wq, torch::Tensor wk,
                                   torch::Tensor cos_sin, torch::Tensor positions,
                                   torch::Tensor slot_mapping, double eps) {
    const uint32_t batch_b = static_cast<uint32_t>(q_gate.size(0));
    if (batch_b == 0) return;
    auto stream = c10::cuda::getCurrentCUDAStream();
    const __nv_bfloat16* pqg = bf16_ptr(q_gate);
    const __nv_bfloat16* pki = bf16_ptr(k_in);
    const __nv_bfloat16* pvi = bf16_ptr(v_in);
    __nv_bfloat16* pqo = bf16_mut_ptr(q_out);
    const bool has_ko = k_out_opt.has_value();
    __nv_bfloat16* pko = has_ko ? bf16_mut_ptr(k_out_opt.value()) : nullptr;
    __nv_bfloat16* pgo = bf16_mut_ptr(gate_out);
    __nv_bfloat16* pkc = bf16_mut_ptr(k_cache);
    __nv_bfloat16* pvc = bf16_mut_ptr(v_cache);
    const __nv_bfloat16* pwq = bf16_ptr(wq);
    const __nv_bfloat16* pwk = bf16_ptr(wk);
    const void* pcs = cos_sin.data_ptr();
    const void* ppos = positions.data_ptr();
    const void* pslots = slot_mapping.data_ptr();
    uint32_t qgs = static_cast<uint32_t>(q_gate.stride(0));
    uint32_t kis = static_cast<uint32_t>(k_in.stride(0));
    uint32_t vis = static_cast<uint32_t>(v_in.stride(0));
    uint32_t qos = static_cast<uint32_t>(q_out.stride(0));
    uint32_t kos = has_ko ? static_cast<uint32_t>(k_out_opt.value().stride(0)) : 1024u;
    uint32_t gos = static_cast<uint32_t>(gate_out.stride(0));
    uint64_t kv_bs = static_cast<uint64_t>(k_cache.stride(0));
    uint64_t kv_ss = static_cast<uint64_t>(k_cache.stride(1));
    uint64_t kv_hs = static_cast<uint64_t>(k_cache.stride(2));
    uint32_t blk_sz = static_cast<uint32_t>(k_cache.size(1));
    uint32_t css = static_cast<uint32_t>(cos_sin.stride(0));
    uint32_t psm = static_cast<uint32_t>(positions.dim() == 2 ? positions.stride(0) : 0);
    uint32_t n_slots = static_cast<uint32_t>(slot_mapping.numel());
    uint32_t pi32 = static_cast<uint32_t>(positions.scalar_type() == at::kInt ? 1u : 0u);
    uint32_t cf32 = static_cast<uint32_t>(cos_sin.scalar_type() == at::kFloat ? 1u : 0u);
    uint32_t si32 = static_cast<uint32_t>(slot_mapping.scalar_type() == at::kInt ? 1u : 0u);
    float eps_f = static_cast<float>(eps);
    void* kargs[] = {
        &pqg, &pki, &pvi, &pqo, &pko, &pgo, &pkc, &pvc, &pwq, &pwk, &pcs, &ppos, &pslots,
        &qgs, &kis, &vis, &qos, &kos, &gos, &kv_bs, &kv_ss, &kv_hs, &blk_sz,
        &css, &psm, &n_slots, &pi32, &cf32, &si32, &eps_f
    };
    if (batch_b <= 4) {
        cudaLaunchKernel((const void*)qwen38_qkv_mrope_kvcache_flex_g16_b64, dim3(batch_b, 16, 1), dim3(64, 1, 1), kargs, 0, stream);
    } else if (batch_b <= 8) {
        cudaLaunchKernel((const void*)qwen38_qkv_mrope_kvcache_flex_g8_b128, dim3(batch_b, 8, 1), dim3(128, 1, 1), kargs, 0, stream);
    } else {
        cudaLaunchKernel((const void*)qwen38_qkv_mrope_kvcache_flex_g4_b256, dim3(batch_b, 4, 1), dim3(256, 1, 1), kargs, 0, stream);
    }
}

void launch_paged_gqa_decode(torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache,
                             torch::Tensor block_table, torch::Tensor seqused_k,
                             c10::optional<torch::Tensor> gate_opt, torch::Tensor out,
                             torch::Tensor ws_ml, torch::Tensor ws_acc, torch::Tensor ws_sem,
                             int64_t num_splits, double scale) {
    const uint32_t batch_b = static_cast<uint32_t>(q.size(0));
    if (batch_b == 0) return;
    auto stream = c10::cuda::getCurrentCUDAStream();
    const __nv_bfloat16* pq = bf16_ptr(q);
    const __nv_bfloat16* pkc = bf16_ptr(k_cache);
    const __nv_bfloat16* pvc = bf16_ptr(v_cache);
    const int32_t* pbt = block_table.data_ptr<int32_t>();
    const int32_t* pseq = seqused_k.data_ptr<int32_t>();
    const bool has_g = gate_opt.has_value();
    const __nv_bfloat16* pgate = has_g ? bf16_ptr(gate_opt.value()) : nullptr;
    __nv_bfloat16* pout = bf16_mut_ptr(out);
    uint32_t q_ts = static_cast<uint32_t>(q.stride(0));
    uint64_t kv_bs = static_cast<uint64_t>(k_cache.stride(0));
    uint64_t kv_ss = static_cast<uint64_t>(k_cache.stride(1));
    uint64_t kv_hs = static_cast<uint64_t>(k_cache.stride(2));
    uint32_t bt_s = static_cast<uint32_t>(block_table.stride(0));
    uint32_t g_ts = has_g ? static_cast<uint32_t>(gate_opt.value().stride(0)) : 6144u;
    uint32_t o_ts = static_cast<uint32_t>(out.stride(0));
    uint32_t blk_sz = static_cast<uint32_t>(k_cache.size(1));
    float sc = static_cast<float>(scale);
    uint32_t hg = has_g ? 1u : 0u;
    uint32_t ns = static_cast<uint32_t>(num_splits <= 1 ? 1 : num_splits);

    if (ns <= 1u) {
        void* kargs[] = {
            &pq, &pkc, &pvc, &pbt, &pseq, &pgate, &pout,
            &q_ts, &kv_bs, &kv_ss, &kv_hs, &bt_s, &g_ts, &o_ts, &blk_sz, &sc, &hg
        };
        if (batch_b <= 2) {
            cudaLaunchKernel((const void*)qwen38_gqa6_d256_flex_1split_b256, dim3(1, 4 * batch_b, 1), dim3(256, 1, 1), kargs, 0, stream);
        } else {
            cudaLaunchKernel((const void*)qwen38_gqa6_d256_flex_1split_b128, dim3(1, 4 * batch_b, 1), dim3(128, 1, 1), kargs, 0, stream);
        }
    } else {
        float* pml = ws_ml.data_ptr<float>();
        float* pacc = ws_acc.data_ptr<float>();
        uint32_t* psem = reinterpret_cast<uint32_t*>(ws_sem.data_ptr<int32_t>());
        void* kargs[] = {
            &pq, &pkc, &pvc, &pbt, &pseq, &pgate, &pout, &pml, &pacc, &psem,
            &q_ts, &kv_bs, &kv_ss, &kv_hs, &bt_s, &g_ts, &o_ts, &blk_sz, &ns, &sc, &hg
        };
        cudaLaunchKernel((const void*)qwen38_gqa6_d256_flex_atomic_splitk_b128, dim3(ns, 4 * batch_b, 1), dim3(128, 1, 1), kargs, 0, stream);
    }
}

void launch_sliced_swiglu(torch::Tensor gate_up, torch::Tensor out) {
    const uint32_t batch_b = static_cast<uint32_t>(out.numel() / 17408);
    if (batch_b == 0) return;
    auto stream = c10::cuda::getCurrentCUDAStream();
    const __nv_bfloat16* pgu = bf16_ptr(gate_up);
    __nv_bfloat16* po = bf16_mut_ptr(out);
    void* kargs[] = {&pgu, &po};
    if (batch_b <= 2) {
        cudaLaunchKernel((const void*)qwen38_swiglu_2d_g34_b64_v1, dim3(34, batch_b, 1), dim3(64, 1, 1), kargs, 0, stream);
    } else if (batch_b <= 65535) {
        cudaLaunchKernel((const void*)qwen38_swiglu_2d_g17_b128_v1, dim3(17, batch_b, 1), dim3(128, 1, 1), kargs, 0, stream);
    } else {
        cudaLaunchKernel((const void*)qwen38_swiglu_2d_prefill_b128, dim3(batch_b, 17, 1), dim3(128, 1, 1), kargs, 0, stream);
    }
}

void launch_attn_sigmoid_gate(torch::Tensor attn_out, torch::Tensor gate, torch::Tensor out) {
    const uint32_t batch_b = static_cast<uint32_t>(out.numel() / 6144);
    if (batch_b == 0) return;
    auto stream = c10::cuda::getCurrentCUDAStream();
    const __nv_bfloat16* pa = bf16_ptr(attn_out);
    const __nv_bfloat16* pg = bf16_ptr(gate);
    __nv_bfloat16* po = bf16_mut_ptr(out);
    void* kargs[] = {&pa, &pg, &po};
    cudaLaunchKernel((const void*)qwen38_sigmoid_gate_g6_b128_v1, dim3(6 * batch_b, 1, 1), dim3(128, 1, 1), kargs, 0, stream);
}

void launch_sigmoid_gate_flex(torch::Tensor attn_out, torch::Tensor gate, torch::Tensor out, int64_t gate_tok_stride) {
    const uint32_t batch_b = static_cast<uint32_t>(out.numel() / 6144);
    if (batch_b == 0) return;
    auto stream = c10::cuda::getCurrentCUDAStream();
    const __nv_bfloat16* pa = bf16_ptr(attn_out);
    const __nv_bfloat16* pg = bf16_ptr(gate);
    __nv_bfloat16* po = bf16_mut_ptr(out);
    uint64_t gs = static_cast<uint64_t>(gate_tok_stride);
    void* kargs[] = {&pa, &pg, &po, &gs};
    if (batch_b <= 65535) {
        cudaLaunchKernel((const void*)qwen38_sigmoid_gate_flex_g6_b128, dim3(6, batch_b, 1), dim3(128, 1, 1), kargs, 0, stream);
    } else {
        cudaLaunchKernel((const void*)qwen38_sigmoid_gate_prefill_b128, dim3(batch_b, 6, 1), dim3(128, 1, 1), kargs, 0, stream);
    }
}

void launch_causal_conv1d_prefill(
    torch::Tensor x,
    torch::Tensor w,
    c10::optional<torch::Tensor> conv_state_opt,
    torch::Tensor query_start_loc,
    c10::optional<torch::Tensor> cache_indices_opt,
    c10::optional<torch::Tensor> has_init_opt,
    torch::Tensor out,
    int64_t conv_dim_stride,
    int64_t conv_tap_stride,
    int64_t pad_slot_id,
    int64_t null_block_id,
    bool apply_silu
) {
    const uint32_t total_tokens = static_cast<uint32_t>(x.size(0));
    const uint32_t num_seqs = query_start_loc.numel() > 0 ? static_cast<uint32_t>(query_start_loc.numel() - 1) : 0u;
    if (total_tokens == 0u || num_seqs == 0u) return;
    const uint32_t max_chunks = (total_tokens + 7u) / 8u + num_seqs;
    auto stream = c10::cuda::getCurrentCUDAStream();
    const __nv_bfloat16* px = bf16_ptr(x);
    const __nv_bfloat16* pw = bf16_ptr(w);
    const bool has_cs = conv_state_opt.has_value();
    __nv_bfloat16* pcs = has_cs ? bf16_mut_ptr(conv_state_opt.value()) : nullptr;
    const void* pqsl = query_start_loc.data_ptr();
    const void* pci = cache_indices_opt.has_value() ? cache_indices_opt.value().data_ptr() : nullptr;
    const void* phinit = has_init_opt.has_value() ? has_init_opt.value().data_ptr() : nullptr;
    __nv_bfloat16* pout = bf16_mut_ptr(out);
    uint64_t xs = static_cast<uint64_t>(x.stride(0));
    uint64_t os = static_cast<uint64_t>(out.stride(0));
    uint64_t css = has_cs ? static_cast<uint64_t>(conv_state_opt.value().stride(0)) : 0ULL;
    uint64_t cds = static_cast<uint64_t>(conv_dim_stride);
    uint64_t cts = static_cast<uint64_t>(conv_tap_stride);
    uint32_t nseq = num_seqs;
    uint32_t qsl_i32 = static_cast<uint32_t>(query_start_loc.scalar_type() == at::kInt ? 1u : 0u);
    uint32_t ci_i32 = static_cast<uint32_t>(
        (!cache_indices_opt.has_value() || cache_indices_opt.value().scalar_type() == at::kInt) ? 1u : 0u
    );
    uint32_t init_bytes = has_init_opt.has_value() ? static_cast<uint32_t>(has_init_opt.value().element_size()) : 0u;
    int32_t pad_id = static_cast<int32_t>(pad_slot_id);
    int32_t null_id = static_cast<int32_t>(null_block_id);
    uint32_t silu_u32 = apply_silu ? 1u : 0u;
    void* kargs[] = {
        &px, &pw, &pcs, &pqsl, &pci, &phinit, &pout,
        &xs, &os, &css, &cds, &cts, &nseq, &qsl_i32, &ci_i32, &init_bytes,
        &pad_id, &null_id, &silu_u32
    };
    cudaLaunchKernel(
        (const void*)qwen38_causal_conv1d_prefill_silu,
        dim3(20, max_chunks, 1),
        dim3(128, 1, 1),
        kargs, 0, stream
    );
}

void launch_gdn_prefill_fused_conv_prep(
    torch::Tensor x,
    torch::Tensor w,
    torch::Tensor conv_state,
    torch::Tensor query_start_loc,
    c10::optional<torch::Tensor> cache_indices_opt,
    c10::optional<torch::Tensor> has_init_opt,
    torch::Tensor a,
    torch::Tensor b_ten,
    torch::Tensor A_log,
    torch::Tensor dt_bias,
    torch::Tensor q_out,
    torch::Tensor k_out,
    torch::Tensor v_out,
    torch::Tensor g_out,
    torch::Tensor beta_out,
    int64_t conv_dim_stride,
    int64_t conv_tap_stride,
    bool output_g_exp,
    double beta_scale,
    int64_t pad_slot_id,
    int64_t null_block_id
) {
    const uint32_t total_tokens = static_cast<uint32_t>(x.size(0));
    const uint32_t num_seqs = query_start_loc.numel() > 0 ? static_cast<uint32_t>(query_start_loc.numel() - 1) : 0u;
    if (total_tokens == 0u || num_seqs == 0u) return;
    const uint32_t max_chunks = (total_tokens + 7u) / 8u + num_seqs;
    auto stream = c10::cuda::getCurrentCUDAStream();
    const __nv_bfloat16* px = bf16_ptr(x);
    const __nv_bfloat16* pw = bf16_ptr(w);
    __nv_bfloat16* pcs = bf16_mut_ptr(conv_state);
    const void* pqsl = query_start_loc.data_ptr();
    const void* pci = cache_indices_opt.has_value() ? cache_indices_opt.value().data_ptr() : nullptr;
    const void* phinit = has_init_opt.has_value() ? has_init_opt.value().data_ptr() : nullptr;
    const __nv_bfloat16* pa = bf16_ptr(a);
    const __nv_bfloat16* pb = bf16_ptr(b_ten);
    const float* palog = A_log.data_ptr<float>();
    const void* pdt = dt_bias.data_ptr();
    __nv_bfloat16* pq = bf16_mut_ptr(q_out);
    __nv_bfloat16* pk = bf16_mut_ptr(k_out);
    __nv_bfloat16* pv = bf16_mut_ptr(v_out);
    float* pg = g_out.data_ptr<float>();
    float* pbeta = beta_out.data_ptr<float>();
    uint64_t xs = static_cast<uint64_t>(x.stride(0));
    uint64_t as = static_cast<uint64_t>(a.stride(0));
    uint64_t bs = static_cast<uint64_t>(b_ten.stride(0));
    uint64_t css = static_cast<uint64_t>(conv_state.stride(0));
    uint64_t cds = static_cast<uint64_t>(conv_dim_stride);
    uint64_t cts = static_cast<uint64_t>(conv_tap_stride);
    uint32_t nseq = num_seqs;
    uint32_t qsl_i32 = static_cast<uint32_t>(query_start_loc.scalar_type() == at::kInt ? 1u : 0u);
    uint32_t ci_i32 = static_cast<uint32_t>(
        (!cache_indices_opt.has_value() || cache_indices_opt.value().scalar_type() == at::kInt) ? 1u : 0u
    );
    uint32_t init_bytes = has_init_opt.has_value() ? static_cast<uint32_t>(has_init_opt.value().element_size()) : 0u;
    uint32_t dt_f32 = static_cast<uint32_t>(dt_bias.scalar_type() == at::kFloat ? 1u : 0u);
    uint32_t gexp_u32 = output_g_exp ? 1u : 0u;
    float bscale_f = static_cast<float>(beta_scale);
    int32_t pad_id = static_cast<int32_t>(pad_slot_id);
    int32_t null_id = static_cast<int32_t>(null_block_id);
    void* kargs[] = {
        &px, &pw, &pcs, &pqsl, &pci, &phinit, &pa, &pb, &palog, &pdt,
        &pq, &pk, &pv, &pg, &pbeta,
        &xs, &as, &bs, &css, &cds, &cts, &nseq, &qsl_i32, &ci_i32, &init_bytes,
        &dt_f32, &gexp_u32, &bscale_f, &pad_id, &null_id
    };
    cudaLaunchKernel(
        (const void*)qwen38_gdn_prefill_fused_conv_prep,
        dim3(20, max_chunks, 1),
        dim3(128, 1, 1),
        kargs, 0, stream
    );
}

void launch_gdn_prefill_post_conv_prep(
    torch::Tensor conv_out,
    torch::Tensor a,
    torch::Tensor b_ten,
    torch::Tensor A_log,
    torch::Tensor dt_bias,
    torch::Tensor q_out,
    torch::Tensor k_out,
    torch::Tensor v_out,
    torch::Tensor g_out,
    torch::Tensor beta_out,
    bool apply_l2norm,
    bool output_g_exp,
    double beta_scale
) {
    const uint32_t total_tokens = static_cast<uint32_t>(conv_out.size(0));
    if (total_tokens == 0u) return;
    auto stream = c10::cuda::getCurrentCUDAStream();
    const __nv_bfloat16* pconv = bf16_ptr(conv_out);
    const __nv_bfloat16* pa = bf16_ptr(a);
    const __nv_bfloat16* pb = bf16_ptr(b_ten);
    const float* palog = A_log.data_ptr<float>();
    const void* pdt = dt_bias.data_ptr();
    __nv_bfloat16* pq = bf16_mut_ptr(q_out);
    __nv_bfloat16* pk = bf16_mut_ptr(k_out);
    __nv_bfloat16* pv = bf16_mut_ptr(v_out);
    float* pg = g_out.data_ptr<float>();
    float* pbeta = beta_out.data_ptr<float>();
    uint64_t xs = static_cast<uint64_t>(conv_out.stride(0));
    uint64_t as = static_cast<uint64_t>(a.stride(0));
    uint64_t bs = static_cast<uint64_t>(b_ten.stride(0));
    uint32_t ntok = total_tokens;
    uint32_t l2_u32 = apply_l2norm ? 1u : 0u;
    uint32_t dt_f32 = static_cast<uint32_t>(dt_bias.scalar_type() == at::kFloat ? 1u : 0u);
    uint32_t gexp_u32 = output_g_exp ? 1u : 0u;
    float bscale_f = static_cast<float>(beta_scale);
    void* kargs[] = {
        &pconv, &pa, &pb, &palog, &pdt, &pq, &pk, &pv, &pg, &pbeta,
        &xs, &as, &bs, &ntok, &l2_u32, &dt_f32, &gexp_u32, &bscale_f
    };
    cudaLaunchKernel(
        (const void*)qwen38_gdn_prefill_post_conv_prep,
        dim3(16, (total_tokens + 7u) / 8u, 1),
        dim3(128, 1, 1),
        kargs, 0, stream
    );
}

void launch_gdn_prefill_gating(
    torch::Tensor A_log,
    torch::Tensor a,
    torch::Tensor b_ten,
    torch::Tensor dt_bias,
    torch::Tensor g_out,
    torch::Tensor beta_out,
    bool round_beta_bf16,
    double softplus_beta,
    double softplus_threshold
) {
    const uint32_t total_tokens = static_cast<uint32_t>(a.size(0));
    if (total_tokens == 0u) return;
    auto stream = c10::cuda::getCurrentCUDAStream();
    const float* palog = A_log.data_ptr<float>();
    const __nv_bfloat16* pa = bf16_ptr(a);
    const __nv_bfloat16* pb = bf16_ptr(b_ten);
    const void* pdt = dt_bias.data_ptr();
    float* pg = g_out.data_ptr<float>();
    float* pbeta = beta_out.data_ptr<float>();
    uint64_t as = static_cast<uint64_t>(a.stride(0));
    uint64_t bs = static_cast<uint64_t>(b_ten.stride(0));
    uint32_t ntok = total_tokens;
    uint32_t dt_f32 = static_cast<uint32_t>(dt_bias.scalar_type() == at::kFloat ? 1u : 0u);
    uint32_t rb_u32 = round_beta_bf16 ? 1u : 0u;
    float sp_b = static_cast<float>(softplus_beta);
    float sp_th = static_cast<float>(softplus_threshold);
    void* kargs[] = {
        &palog, &pa, &pb, &pdt, &pg, &pbeta,
        &as, &bs, &ntok, &dt_f32, &rb_u32, &sp_b, &sp_th
    };
    cudaLaunchKernel(
        (const void*)qwen38_gdn_prefill_gating,
        dim3((total_tokens + 15u) / 16u, 1, 1),
        dim3(192, 1, 1),
        kargs, 0, stream
    );
}

// ----------------------------------------------------------------------------
// Silicon-Calibrated Decode Matrix Dispatcher + Cold-L2 cuBLASLt/ATen Auto-Tuner
// ----------------------------------------------------------------------------

namespace {

struct TunedLtEntry {
    bool has_lt_algo = false;
    bool prefer_aten_no_res = false;
    cublasLtMatmulAlgo_t algo_no_res{};
    bool has_lt_res_algo = false;
    cublasLtMatmulAlgo_t algo_with_res{};
};

static std::mutex g_lt_mu;
static cublasLtHandle_t g_lt_handles[16] = {nullptr};
static std::unordered_map<uint64_t, TunedLtEntry> g_lt_algo_cache;
static std::unordered_set<uint64_t> g_lt_prewarmed_shapes;
static std::atomic<uint64_t> g_fast_prewarmed_keys[32] = {};

static inline bool is_shape_prewarmed_fast(uint64_t skey) {
    for (int i = 0; i < 32; ++i) {
        const uint64_t k = g_fast_prewarmed_keys[i].load(std::memory_order_acquire);
        if (k == skey) return true;
        if (k == 0ULL) return false;
    }
    return false;
}

static inline void publish_shape_prewarmed_fast(uint64_t skey) {
    for (int i = 0; i < 32; ++i) {
        uint64_t cur = g_fast_prewarmed_keys[i].load(std::memory_order_relaxed);
        if (cur == skey) return;
        if (cur == 0ULL) {
            g_fast_prewarmed_keys[i].store(skey, std::memory_order_release);
            return;
        }
    }
}

static inline cublasLtHandle_t get_lt_handle(int dev_idx) {
    const int d = (dev_idx >= 0 && dev_idx < 16) ? dev_idx : 0;
    if (!g_lt_handles[d]) {
        cublasLtCreate(&g_lt_handles[d]);
    }
    return g_lt_handles[d];
}

static inline uint32_t bucket_m32(uint32_t M) {
    if (M <= 1u) return 1u;
    if (M <= 2u) return 2u;
    if (M <= 4u) return 4u;
    if (M <= 8u) return 8u;
    if (M <= 16u) return 16u;
    if (M <= 24u) return 24u;
    return 32u;
}

static inline uint64_t make_lt_key(int dev_idx, uint32_t mb, uint32_t N, uint32_t K) {
    return (static_cast<uint64_t>(dev_idx & 0xF) << 60)
         | (static_cast<uint64_t>(mb & 0xFFu) << 52)
         | (static_cast<uint64_t>(N & 0xFFFFFFu) << 28)
         | static_cast<uint64_t>(K & 0xFFFFFFFu);
}

static inline uint64_t make_shape_key(int dev_idx, uint32_t N, uint32_t K) {
    return (static_cast<uint64_t>(dev_idx & 0xF) << 56)
         | (static_cast<uint64_t>(N) << 28)
         | static_cast<uint64_t>(K);
}

static inline int default_heuristic_pick(uint32_t M, uint32_t N, int valid_cnt) {
    int want = 0;
    if (N >= 100000u) {
        want = (M == 8u || M >= 24u) ? 5 : ((M == 16u) ? 3 : 4);
    } else if (N == 34816u && M >= 16u) {
        want = (M <= 16u) ? 2 : 1;
    } else if (N == 16480u) {
        want = (M <= 4u) ? 1 : 2;
    } else if (N == 14336u && M >= 16u) {
        want = (M == 16u) ? 1 : 2;
    }
    return (want < valid_cnt) ? want : 0;
}

static void tune_one_lt_bucket_eager(
    int dev_idx,
    uint32_t mb,
    uint32_t N,
    uint32_t K,
    const torch::Tensor& w,
    const torch::Tensor& w_t,
    const torch::Tensor& x_full,
    torch::Tensor& y_full,
    const torch::Tensor& res_full,
    void* l2_flush_ptr,
    size_t l2_flush_bytes,
    void* lt_ws,
    size_t lt_ws_bytes,
    cudaStream_t stream
) {
    const uint64_t key = make_lt_key(dev_idx, mb, N, K);
    {
        std::lock_guard<std::mutex> lk(g_lt_mu);
        if (g_lt_algo_cache.find(key) != g_lt_algo_cache.end()) return;
    }

    auto x_sub = x_full.narrow(0, 0, static_cast<int64_t>(mb));
    auto y_sub = y_full.narrow(0, 0, static_cast<int64_t>(mb));
    const __nv_bfloat16* pw = bf16_ptr(w);
    const __nv_bfloat16* px = bf16_ptr(x_sub);
    __nv_bfloat16* py = bf16_mut_ptr(y_sub);
    const __nv_bfloat16* pres = bf16_ptr(res_full);

    cublasLtHandle_t lt = get_lt_handle(dev_idx);
    cublasLtMatmulDesc_t opDesc = nullptr;
    cublasLtMatrixLayout_t aDesc = nullptr, bDesc = nullptr, cDesc = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;

    cublasLtMatmulDescCreate(&opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    cublasLtMatrixLayoutCreate(&aDesc, CUDA_R_16BF, K, N, K);
    cublasLtMatrixLayoutCreate(&bDesc, CUDA_R_16BF, K, mb, K);
    cublasLtMatrixLayoutCreate(&cDesc, CUDA_R_16BF, N, mb, N);

    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &lt_ws_bytes, sizeof(lt_ws_bytes)
    );
    uint32_t red_mask = CUBLASLT_REDUCTION_SCHEME_MASK;
    cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &red_mask, sizeof(red_mask)
    );

    constexpr int MAX_HEUR = 32;
    cublasLtMatmulHeuristicResult_t heur[MAX_HEUR];
    int ret_cnt = 0;
    cublasLtMatmulAlgoGetHeuristic(lt, opDesc, aDesc, bDesc, cDesc, cDesc, pref, MAX_HEUR, heur, &ret_cnt);

    const float alpha = 1.0f, beta_zero = 0.0f, beta_one = 1.0f;

    // Warm up ATen cuBLAS handle once untimed so handle creation never distorts Cold-L2 comparison
    at::matmul_out(y_sub, x_sub, w_t);

    cudaEvent_t sc_ev0[MAX_HEUR], sc_ev1[MAX_HEUR];
    bool valid[MAX_HEUR] = {false};
    for (int i = 0; i < ret_cnt; ++i) {
        cudaEventCreate(&sc_ev0[i]);
        cudaEventCreate(&sc_ev1[i]);
        if (heur[i].state != CUBLAS_STATUS_SUCCESS) continue;
        cudaMemsetAsync(l2_flush_ptr, (i + 1) & 0xFF, l2_flush_bytes, stream);
        cudaEventRecord(sc_ev0[i], stream);
        cublasStatus_t st = cublasLtMatmul(
            lt, opDesc, &alpha, pw, aDesc, px, bDesc, &beta_zero, py, cDesc, py, cDesc,
            &heur[i].algo, lt_ws, lt_ws_bytes, stream
        );
        cudaEventRecord(sc_ev1[i], stream);
        valid[i] = (st == CUBLAS_STATUS_SUCCESS);
    }
    cudaStreamSynchronize(stream);

    std::vector<std::pair<float, int>> ranked;
    ranked.reserve(ret_cnt);
    for (int i = 0; i < ret_cnt; ++i) {
        if (valid[i]) {
            float ms = 1e30f;
            cudaEventElapsedTime(&ms, sc_ev0[i], sc_ev1[i]);
            ranked.emplace_back(ms, i);
        }
        cudaEventDestroy(sc_ev0[i]);
        cudaEventDestroy(sc_ev1[i]);
    }
    std::sort(ranked.begin(), ranked.end());

    cudaEvent_t r_ev0[3], r_ev1[3];
    for (int r = 0; r < 3; ++r) {
        cudaEventCreate(&r_ev0[r]);
        cudaEventCreate(&r_ev1[r]);
    }

    const int n_finalists = std::min<int>(4, static_cast<int>(ranked.size()));
    float best_lt_ms = 1e30f;
    int best_i = -1;
    std::vector<std::pair<float, int>> finalist_order;
    finalist_order.reserve(ranked.size());

    for (int f = 0; f < n_finalists; ++f) {
        const int idx = ranked[f].second;
        for (int r = 0; r < 3; ++r) {
            cudaMemsetAsync(l2_flush_ptr, (f * 3 + r + 17) & 0xFF, l2_flush_bytes, stream);
            cudaEventRecord(r_ev0[r], stream);
            cublasLtMatmul(
                lt, opDesc, &alpha, pw, aDesc, px, bDesc, &beta_zero, py, cDesc, py, cDesc,
                &heur[idx].algo, lt_ws, lt_ws_bytes, stream
            );
            cudaEventRecord(r_ev1[r], stream);
        }
        cudaEventSynchronize(r_ev1[2]);
        float sum_ms = 0.0f;
        for (int r = 0; r < 3; ++r) {
            float mr = 0.0f;
            cudaEventElapsedTime(&mr, r_ev0[r], r_ev1[r]);
            sum_ms += mr;
        }
        finalist_order.emplace_back(sum_ms, idx);
        if (best_i < 0 || sum_ms < best_lt_ms) {
            best_lt_ms = sum_ms;
            best_i = idx;
        }
    }
    std::sort(finalist_order.begin(), finalist_order.end());
    for (int f = n_finalists; f < static_cast<int>(ranked.size()); ++f) {
        finalist_order.emplace_back(ranked[f].first * 3.0f, ranked[f].second);
    }

    // Head-to-head Cold-L2 measurement of PyTorch default `at::matmul_out` (`cuBLAS`)
    for (int r = 0; r < 3; ++r) {
        cudaMemsetAsync(l2_flush_ptr, (r + 91) & 0xFF, l2_flush_bytes, stream);
        cudaEventRecord(r_ev0[r], stream);
        at::matmul_out(y_sub, x_sub, w_t);
        cudaEventRecord(r_ev1[r], stream);
    }
    cudaEventSynchronize(r_ev1[2]);
    float aten_ms = 0.0f;
    for (int r = 0; r < 3; ++r) {
        float mr = 0.0f;
        cudaEventElapsedTime(&mr, r_ev0[r], r_ev1[r]);
        aten_ms += mr;
    }

    TunedLtEntry entry;
    if (best_i >= 0) {
        entry.has_lt_algo = true;
        entry.algo_no_res = heur[best_i].algo;
        entry.prefer_aten_no_res = (aten_ms < best_lt_ms * 0.995f);
    } else {
        entry.prefer_aten_no_res = true;
    }

    // For `N == 5120` (`out_proj_6144` & `mlp_down`), lock a 1-launch fused `D = A*B + C` (`C != D`) algo
    if (N == 5120u) {
        for (const auto& pr : finalist_order) {
            const int idx = pr.second;
            cublasStatus_t st_res = cublasLtMatmul(
                lt, opDesc, &alpha, pw, aDesc, px, bDesc, &beta_one, pres, cDesc, py, cDesc,
                &heur[idx].algo, lt_ws, lt_ws_bytes, stream
            );
            if (st_res == CUBLAS_STATUS_SUCCESS) {
                entry.has_lt_res_algo = true;
                entry.algo_with_res = heur[idx].algo;
                break;
            }
        }
        cudaStreamSynchronize(stream);
    }

    for (int r = 0; r < 3; ++r) {
        cudaEventDestroy(r_ev0[r]);
        cudaEventDestroy(r_ev1[r]);
    }
    cublasLtMatmulPreferenceDestroy(pref);
    cublasLtMatrixLayoutDestroy(aDesc);
    cublasLtMatrixLayoutDestroy(bDesc);
    cublasLtMatrixLayoutDestroy(cDesc);
    cublasLtMatmulDescDestroy(opDesc);

    {
        std::lock_guard<std::mutex> lk(g_lt_mu);
        g_lt_algo_cache[key] = entry;
    }
}

static void maybe_prewarm_lt_shape_eager(
    const torch::Tensor& w,
    torch::Tensor& lt_ws,
    cudaStream_t stream
) {
    const int dev_idx = w.get_device();
    const uint32_t N = static_cast<uint32_t>(w.size(0));
    const uint32_t K = static_cast<uint32_t>(w.size(1));
    const uint64_t skey = make_shape_key(dev_idx, N, K);
    if (is_shape_prewarmed_fast(skey)) return;

    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
        return;
    }
    {
        std::lock_guard<std::mutex> lk(g_lt_mu);
        if (g_lt_prewarmed_shapes.find(skey) != g_lt_prewarmed_shapes.end()) {
            publish_shape_prewarmed_fast(skey);
            return;
        }
        g_lt_prewarmed_shapes.insert(skey);
    }

    // Temporary 64 MiB L2 flush buffer (> 50 MiB H200 L2) + scratch I/O (`0` permanent VRAM!)
    constexpr size_t L2_FLUSH_BYTES = 64ULL * 1024ULL * 1024ULL;
    auto l2_flush = at::empty({static_cast<int64_t>(L2_FLUSH_BYTES)}, w.options().dtype(at::kByte));
    auto x_buf = at::zeros({32, static_cast<int64_t>(K)}, w.options());
    auto y_buf = at::empty({32, static_cast<int64_t>(N)}, w.options());
    auto res_buf = at::zeros({32, static_cast<int64_t>(N)}, w.options());
    auto w_t = w.t();

    uint32_t buckets[7];
    int n_buckets = 0;
    if ((N == 34816u && K == 5120u) || (N == 5120u && K == 17408u)) {
        // Custom kernels handle M = 1..16; only tune M in [17..32]
        buckets[n_buckets++] = 24u;
        buckets[n_buckets++] = 32u;
    } else if ((N == 5120u && K == 6144u) || (N == 16480u && K == 5120u) ||
               (N == 16384u && K == 5120u) || (N == 14336u && K == 5120u)) {
        // Custom kernels handle M = 1..2; tune M in [3..32]
        buckets[n_buckets++] = 4u;
        buckets[n_buckets++] = 8u;
        buckets[n_buckets++] = 16u;
        buckets[n_buckets++] = 24u;
        buckets[n_buckets++] = 32u;
    } else {
        // `lm_head` [248320, 5120] uses cuBLASLt across M = 1..32
        const uint32_t all_b[7] = {1u, 2u, 4u, 8u, 16u, 24u, 32u};
        for (int i = 0; i < 7; ++i) buckets[n_buckets++] = all_b[i];
    }

    for (int i = 0; i < n_buckets; ++i) {
        tune_one_lt_bucket_eager(
            dev_idx, buckets[i], N, K, w, w_t, x_buf, y_buf, res_buf,
            l2_flush.data_ptr(), L2_FLUSH_BYTES,
            lt_ws.data_ptr(), static_cast<size_t>(lt_ws.numel()), stream
        );
    }
    cudaStreamSynchronize(stream);
    publish_shape_prewarmed_fast(skey);
}

static bool run_tuned_cublaslt_bf16(
    const __nv_bfloat16* px,
    const __nv_bfloat16* pw,
    const __nv_bfloat16* pres_opt,
    __nv_bfloat16* py,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    void* lt_ws,
    size_t lt_ws_bytes,
    cudaStream_t stream,
    int dev_idx,
    bool* out_prefer_aten_no_res = nullptr
) {
    const uint32_t mb = bucket_m32(M);
    const uint64_t key = make_lt_key(dev_idx, mb, N, K);
    TunedLtEntry entry;
    bool have_entry = false;
    {
        std::lock_guard<std::mutex> lk(g_lt_mu);
        auto it = g_lt_algo_cache.find(key);
        if (it != g_lt_algo_cache.end()) {
            entry = it->second;
            have_entry = true;
        }
    }

    if (pres_opt == nullptr && have_entry && entry.prefer_aten_no_res) {
        if (out_prefer_aten_no_res) *out_prefer_aten_no_res = true;
        return false;
    }

    cublasLtHandle_t lt = get_lt_handle(dev_idx);
    cublasLtMatmulDesc_t opDesc = nullptr;
    cublasLtMatrixLayout_t aDesc = nullptr, bDesc = nullptr, cDesc = nullptr;
    cublasLtMatmulDescCreate(&opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    cublasLtMatrixLayoutCreate(&aDesc, CUDA_R_16BF, K, N, K);
    cublasLtMatrixLayoutCreate(&bDesc, CUDA_R_16BF, K, M, K);
    cublasLtMatrixLayoutCreate(&cDesc, CUDA_R_16BF, N, M, N);

    const float alpha = 1.0f;
    const float beta = (pres_opt != nullptr) ? 1.0f : 0.0f;
    const __nv_bfloat16* pc = (pres_opt != nullptr) ? pres_opt : py;
    cublasStatus_t st = CUBLAS_STATUS_NOT_SUPPORTED;

    if (pres_opt != nullptr) {
        if (have_entry && entry.has_lt_res_algo) {
            st = cublasLtMatmul(
                lt, opDesc, &alpha, pw, aDesc, px, bDesc, &beta, pc, cDesc, py, cDesc,
                &entry.algo_with_res, lt_ws, lt_ws_bytes, stream
            );
        } else if (have_entry && entry.has_lt_algo) {
            st = cublasLtMatmul(
                lt, opDesc, &alpha, pw, aDesc, px, bDesc, &beta, pc, cDesc, py, cDesc,
                &entry.algo_no_res, lt_ws, lt_ws_bytes, stream
            );
        }
    } else if (have_entry && entry.has_lt_algo) {
        st = cublasLtMatmul(
            lt, opDesc, &alpha, pw, aDesc, px, bDesc, &beta, py, cDesc, py, cDesc,
            &entry.algo_no_res, lt_ws, lt_ws_bytes, stream
        );
    }

    if (st != CUBLAS_STATUS_SUCCESS) {
        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &lt_ws_bytes, sizeof(lt_ws_bytes)
        );
        uint32_t red_mask = CUBLASLT_REDUCTION_SCHEME_MASK;
        cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &red_mask, sizeof(red_mask)
        );
        cublasLtMatmulHeuristicResult_t heur[12];
        int ret_cnt = 0;
        cublasLtMatmulAlgoGetHeuristic(lt, opDesc, aDesc, bDesc, cDesc, cDesc, pref, 10, heur, &ret_cnt);
        cublasLtMatmulPreferenceDestroy(pref);

        cublasLtMatmulAlgo_t valid_algos[12];
        int valid_cnt = 0;
        for (int i = 0; i < ret_cnt; ++i) {
            if (heur[i].state == CUBLAS_STATUS_SUCCESS) {
                valid_algos[valid_cnt++] = heur[i].algo;
            }
        }
        if (valid_cnt > 0) {
            int pick = default_heuristic_pick(M, N, valid_cnt);
            st = cublasLtMatmul(
                lt, opDesc, &alpha, pw, aDesc, px, bDesc, &beta, pc, cDesc, py, cDesc,
                &valid_algos[pick], lt_ws, lt_ws_bytes, stream
            );
            for (int i = 0; st != CUBLAS_STATUS_SUCCESS && i < valid_cnt; ++i) {
                if (i == pick) continue;
                st = cublasLtMatmul(
                    lt, opDesc, &alpha, pw, aDesc, px, bDesc, &beta, pc, cDesc, py, cDesc,
                    &valid_algos[i], lt_ws, lt_ws_bytes, stream
                );
            }
        }
    }

    cublasLtMatrixLayoutDestroy(aDesc);
    cublasLtMatrixLayoutDestroy(bDesc);
    cublasLtMatrixLayoutDestroy(cDesc);
    cublasLtMatmulDescDestroy(opDesc);
    return (st == CUBLAS_STATUS_SUCCESS);
}

static inline void dispatch_linear_decode_raw(
    const torch::Tensor& x,
    const torch::Tensor& w,
    const torch::Tensor* res_opt,
    torch::Tensor& y,
    torch::Tensor& ws_part,
    torch::Tensor& ws_sem,
    torch::Tensor& ws_lt,
    cudaStream_t stream
) {
    const uint32_t M = static_cast<uint32_t>(x.size(0));
    const uint32_t N = static_cast<uint32_t>(w.size(0));
    const uint32_t K = static_cast<uint32_t>(w.size(1));
    const __nv_bfloat16* px = bf16_ptr(x);
    const __nv_bfloat16* pw = bf16_ptr(w);
    const __nv_bfloat16* pres = (res_opt != nullptr) ? bf16_ptr(*res_opt) : nullptr;
    __nv_bfloat16* py = bf16_mut_ptr(y);
    float* ppart = ws_part.data_ptr<float>();
    uint32_t* psem = reinterpret_cast<uint32_t*>(ws_sem.data_ptr<int32_t>());
    uint32_t hr = (res_opt != nullptr) ? 1u : 0u;

    if (M == 1u && N <= 34816u && (N & 3u) == 0u && (K & 1023u) == 0u) {
        if ((N == 5120u && K == 6144u) || (N == 14336u && K == 5120u) || (N == 16480u && K == 5120u)) {
            void* kargs[] = {&px, &pw, &pres, &py, (void*)&M, (void*)&N, (void*)&K, &hr};
            cudaLaunchKernel((const void*)qwen38_gemv_l1_w4r1_m1_b128, dim3(N, 1, 1), dim3(128, 1, 1), kargs, 0, stream);
            return;
        }
        uint32_t ns = 1u;
        void* kargs[] = {&px, &pw, &pres, &py, &ppart, &psem, (void*)&M, (void*)&N, (void*)&K, &ns, &hr};
        cudaLaunchKernel((const void*)qwen38_gemv_l1_m1_b128, dim3(N >> 2, 1, 1), dim3(128, 1, 1), kargs, 0, stream);
        return;
    }

    if (M == 2u) {
        if (N == 5120u && K == 17408u) {
            uint32_t ns = 4u;
            void* kargs[] = {&px, &pw, &pres, &py, &ppart, &psem, (void*)&M, (void*)&N, (void*)&K, &ns, &hr};
            if (hr == 0u) {
                cudaLaunchKernel((const void*)qwen38_cpasync_v6_hmma_m16_bn32_b128, dim3(N >> 5, 4, 1), dim3(128, 1, 1), kargs, 0, stream);
            } else {
                cudaLaunchKernel((const void*)qwen38_cpasync_hmma_m16_bn32_b128, dim3(N >> 5, 4, 1), dim3(128, 1, 1), kargs, 0, stream);
            }
            return;
        }
        if (N == 5120u && K == 6144u) {
            void* kargs[] = {&px, &pw, &pres, &py, (void*)&M, (void*)&N, (void*)&K, &hr};
            cudaLaunchKernel((const void*)qwen38_cpasync_warpk4_m16_bn8_b128, dim3(N >> 3, 1, 1), dim3(128, 1, 1), kargs, 0, stream);
            return;
        }
        if (N <= 16480u && (N & 3u) == 0u && K == 5120u) {
            uint32_t ns = 1u;
            void* kargs[] = {&px, &pw, &pres, &py, &ppart, &psem, (void*)&M, (void*)&N, (void*)&K, &ns, &hr};
            cudaLaunchKernel((const void*)qwen38_gemv_l1_m4_b128, dim3(N >> 2, 1, 1), dim3(128, 1, 1), kargs, 0, stream);
            return;
        }
    }

    if (M >= 3u && M <= 16u && N == 5120u && K == 17408u) {
        uint32_t ns = 4u;
        void* kargs[] = {&px, &pw, &pres, &py, &ppart, &psem, (void*)&M, (void*)&N, (void*)&K, &ns, &hr};
        cudaLaunchKernel((const void*)qwen38_cpasync_hmma_m16_bn32_b128, dim3(N >> 5, 4, 1), dim3(128, 1, 1), kargs, 0, stream);
        return;
    }

    // All remaining decode regimes (`out_proj_6144` M>=3, `attn_qkv_proj` M>=3, `gdn_in_proj` M>=3,
    // `mlp_down` M>=17, `lm_head` M>=1) route through Cold-L2 auto-tuned cuBLASLt / ATen (including
    // 1-launch fused `D = A*B + C` residual epilogue when `pres != nullptr`!).
    if (!run_tuned_cublaslt_bf16(
            px, pw, pres, py, M, N, K,
            ws_lt.data_ptr(), static_cast<size_t>(ws_lt.numel()),
            stream, x.get_device())) {
        if (res_opt != nullptr) {
            at::addmm_out(y, *res_opt, x, w.t());
        } else {
            at::matmul_out(y, x, w.t());
        }
    }
}

}  // namespace

void prewarm_cublaslt_shape(torch::Tensor w, torch::Tensor ws_lt) {
    if (!w.is_cuda() || w.dim() != 2) return;
    auto stream = c10::cuda::getCurrentCUDAStream();
    maybe_prewarm_lt_shape_eager(w, ws_lt, stream);
}

void launch_theoric_linear(
    torch::Tensor x,
    torch::Tensor w,
    torch::Tensor y,
    torch::Tensor ws_part,
    torch::Tensor ws_sem,
    torch::Tensor ws_lt
) {
    const int64_t M = x.size(0);
    if (M <= 0) return;
    auto stream = c10::cuda::getCurrentCUDAStream();
    maybe_prewarm_lt_shape_eager(w, ws_lt, stream);
    if (M > 32) {
        at::matmul_out(y, x, w.t());
        return;
    }
    dispatch_linear_decode_raw(x, w, nullptr, y, ws_part, ws_sem, ws_lt, stream);
}

void launch_theoric_linear_residual(
    torch::Tensor x,
    torch::Tensor w,
    torch::Tensor residual,
    torch::Tensor y,
    torch::Tensor ws_part,
    torch::Tensor ws_sem,
    torch::Tensor ws_lt
) {
    const int64_t M = x.size(0);
    if (M <= 0) return;
    auto stream = c10::cuda::getCurrentCUDAStream();
    maybe_prewarm_lt_shape_eager(w, ws_lt, stream);
    if (M > 32) {
        at::addmm_out(y, residual, x, w.t());
        return;
    }
    dispatch_linear_decode_raw(x, w, &residual, y, ws_part, ws_sem, ws_lt, stream);
}

void launch_theoric_mlp(
    torch::Tensor x,
    torch::Tensor w_gu,
    torch::Tensor w_down,
    torch::Tensor out,
    torch::Tensor ws_inter,
    torch::Tensor ws_gu,
    torch::Tensor ws_part,
    torch::Tensor ws_sem,
    torch::Tensor ws_lt
) {
    const int64_t M64 = x.size(0);
    if (M64 <= 0) return;
    auto stream = c10::cuda::getCurrentCUDAStream();
    maybe_prewarm_lt_shape_eager(w_gu, ws_lt, stream);
    maybe_prewarm_lt_shape_eager(w_down, ws_lt, stream);
    if (M64 > 32) {
        auto gu = at::empty({M64, 34816}, x.options());
        at::matmul_out(gu, x, w_gu.t());
        auto inter = at::empty({M64, 17408}, x.options());
        launch_sliced_swiglu(gu, inter);
        at::matmul_out(out, inter, w_down.t());
        return;
    }

    const uint32_t M = static_cast<uint32_t>(M64);
    const uint32_t N_half = 17408u;
    const uint32_t K_gu = 5120u;
    auto inter = ws_inter.narrow(0, 0, M64);
    const __nv_bfloat16* px = bf16_ptr(x);
    const __nv_bfloat16* pw_gu = bf16_ptr(w_gu);
    __nv_bfloat16* pinter = bf16_mut_ptr(inter);
    float* psk = ws_part.data_ptr<float>();
    uint32_t* psem = reinterpret_cast<uint32_t*>(ws_sem.data_ptr<int32_t>());

    if (M == 1u) {
        void* kargs[] = {&px, &pw_gu, &pinter, (void*)&M, (void*)&N_half, (void*)&K_gu};
        cudaLaunchKernel((const void*)qwen38_mlp_gate_up_swiglu_l1_m1_b128, dim3(17408u >> 2, 1, 1), dim3(128, 1, 1), kargs, 0, stream);
    } else if (M <= 12u) {
        const uint32_t num_ctas = (M <= 4u) ? 396u : 264u;
        const uint32_t num_k_tiles = K_gu >> 6;
        void* kargs_main[] = {&px, &pw_gu, &pinter, &psk, (void*)&M, (void*)&N_half, (void*)&K_gu};
        cudaLaunchKernel(
            (const void*)qwen38_streamk_mlp_gate_up_swiglu_m16_bn32_b128,
            dim3(num_ctas, 1, 1), dim3(128, 1, 1), kargs_main, 0, stream
        );
        void* kargs_fix[] = {&psk, &pinter, (void*)&M, (void*)&N_half, (void*)&num_k_tiles, (void*)&num_ctas};
        cudaLaunchKernel(
            (const void*)qwen38_streamk_mlp_swiglu_fixup_bf16,
            dim3(N_half >> 5, 1, 1), dim3(128, 1, 1), kargs_fix, 0, stream
        );
    } else if (M <= 16u) {
        // 1-launch Warp-Decoupled `K_CHUNK = 256` L1-X / Warp-Private 4-stage `cp.async` W (`0` fixup launch!)
        void* kargs_sk1k[] = {&px, &pw_gu, &pinter, &psk, &psem, (void*)&M, (void*)&N_half, (void*)&K_gu};
        cudaLaunchKernel(
            (const void*)qwen38_sk1k_mlp_gate_up_swiglu_m16_bn32_b128,
            dim3(N_half >> 5, 1, 1), dim3(128, 1, 1), kargs_sk1k, 0, stream
        );
    } else {
        auto gu = ws_gu.narrow(0, 0, M64);
        if (!run_tuned_cublaslt_bf16(
                px, pw_gu, nullptr, bf16_mut_ptr(gu), M, 34816u, 5120u,
                ws_lt.data_ptr(), static_cast<size_t>(ws_lt.numel()), stream, x.get_device())) {
            at::matmul_out(gu, x, w_gu.t());
        }
        launch_sliced_swiglu(gu, inter);
    }

    dispatch_linear_decode_raw(inter, w_down, nullptr, out, ws_part, ws_sem, ws_lt, stream);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("launch_rmsnorm0", &launch_rmsnorm0);
    m.def("launch_rmsnorm1_inplace", &launch_rmsnorm1_inplace);
    m.def("launch_rmsnorm1", &launch_rmsnorm1);
    m.def("launch_rmsnorm3", &launch_rmsnorm3);
    m.def("launch_gdn_decode", &launch_gdn_decode);
    m.def("launch_gdn_flex", &launch_gdn_flex);
    m.def("launch_gdn_fused_superkernel", &launch_gdn_fused_superkernel);
    m.def("launch_gdn_fused_flex", &launch_gdn_fused_flex);
    m.def("launch_causal_conv1d", &launch_causal_conv1d);
    m.def("launch_conv1d_flex", &launch_conv1d_flex);
    m.def("launch_rmsnorm_gated_silu", &launch_rmsnorm_gated_silu);
    m.def("launch_qk_rmsnorm_mrope_gate", &launch_qk_rmsnorm_mrope_gate);
    m.def("launch_qk_rmsnorm_mrope_flex", &launch_qk_rmsnorm_mrope_flex);
    m.def("launch_qkv_mrope_kvcache_flex", &launch_qkv_mrope_kvcache_flex);
    m.def("launch_paged_gqa_decode", &launch_paged_gqa_decode);
    m.def("launch_sliced_swiglu", &launch_sliced_swiglu);
    m.def("launch_attn_sigmoid_gate", &launch_attn_sigmoid_gate);
    m.def("launch_sigmoid_gate_flex", &launch_sigmoid_gate_flex);
    m.def("launch_causal_conv1d_prefill", &launch_causal_conv1d_prefill);
    m.def("launch_gdn_prefill_fused_conv_prep", &launch_gdn_prefill_fused_conv_prep);
    m.def("launch_gdn_prefill_post_conv_prep", &launch_gdn_prefill_post_conv_prep);
    m.def("launch_gdn_prefill_gating", &launch_gdn_prefill_gating);
    m.def("prewarm_cublaslt_shape", &prewarm_cublaslt_shape);
    m.def("launch_theoric_linear", &launch_theoric_linear);
    m.def("launch_theoric_linear_residual", &launch_theoric_linear_residual);
    m.def("launch_theoric_mlp", &launch_theoric_mlp);
}
"""


def _prepare_cuda_build_paths(cuda_home: Optional[str]) -> tuple[list[str], list[str]]:
    """Resolve CUDA include and linker flags, synthesizing unversioned `.so` symlinks for PyPI wheels."""
    inc_paths: list[str] = []
    ldflags: list[str] = []
    candidate_lib_dirs: list[str] = []

    if cuda_home:
        inc_dir = os.path.join(cuda_home, "include")
        if os.path.isdir(inc_dir):
            inc_paths.append(inc_dir)
            cccl_inc = os.path.join(inc_dir, "cccl")
            if os.path.isdir(cccl_inc):
                inc_paths.append(cccl_inc)
        for lib_sub in ("lib64", "lib"):
            d = os.path.join(cuda_home, lib_sub)
            if os.path.isdir(d) and d not in candidate_lib_dirs:
                candidate_lib_dirs.append(d)

    for extra_inc in (
        sorted(glob.glob(f"{sys.prefix}/lib/python*/site-packages/nvidia/*/include"), reverse=True)
        + sorted(glob.glob(f"{sys.prefix}/lib/python*/dist-packages/nvidia/*/include"), reverse=True)
        + sorted(glob.glob("/usr/local/lib/python*/site-packages/nvidia/*/include"), reverse=True)
        + sorted(glob.glob("/usr/local/lib/python*/dist-packages/nvidia/*/include"), reverse=True)
    ):
        if os.path.isdir(extra_inc) and extra_inc not in inc_paths:
            inc_paths.append(extra_inc)

    for extra_d in (
        sorted(glob.glob(f"{sys.prefix}/lib/python*/site-packages/nvidia/*/lib"), reverse=True)
        + sorted(glob.glob(f"{sys.prefix}/lib/python*/dist-packages/nvidia/*/lib"), reverse=True)
        + sorted(glob.glob("/usr/local/lib/python*/site-packages/nvidia/*/lib"), reverse=True)
        + sorted(glob.glob("/usr/local/lib/python*/dist-packages/nvidia/*/lib"), reverse=True)
    ):
        if os.path.isdir(extra_d) and extra_d not in candidate_lib_dirs:
            candidate_lib_dirs.append(extra_d)

    link_dir = f"/tmp/theoric_cuda_lib_links_{os.getuid()}"
    os.makedirs(link_dir, exist_ok=True)
    so_ver_re = re.compile(r"^(lib[A-Za-z0-9_+-]+\.so)\.\d+.*$")
    created_link = False

    for lib_dir in candidate_lib_dirs:
        ldflags.append(f"-L{lib_dir}")
        ldflags.append(f"-Wl,-rpath,{lib_dir}")
        try:
            entries = sorted(os.listdir(lib_dir))
        except OSError:
            continue
        for fname in entries:
            m = so_ver_re.match(fname)
            if not m:
                continue
            unversioned = m.group(1)
            if os.path.exists(os.path.join(lib_dir, unversioned)):
                continue
            dst_link = os.path.join(link_dir, unversioned)
            if not os.path.exists(dst_link):
                try:
                    os.symlink(os.path.join(lib_dir, fname), dst_link)
                    created_link = True
                except FileExistsError:
                    created_link = True
                except OSError:
                    pass
            else:
                created_link = True

    if created_link:
        ldflags.insert(0, f"-L{link_dir}")
    return inc_paths, ldflags


def _normalize_arch(arch: str) -> tuple[str, str]:
    a = arch.strip().lower().replace("-", "_")
    if a in ("sm_90a", "sm90a", "sm_90", "sm90", "9.0a", "9.0", "h200", "h100"):
        return "-arch=sm_90a", "theoric_qwen38_27b_v8_sm90"
    if a in ("sm_100a", "sm100a", "sm_100", "sm100", "10.0a", "10.0", "b200", "gb200"):
        return "-arch=sm_100a", "theoric_qwen38_27b_v8_sm100"
    clean = a.replace("sm_", "").replace("sm", "")
    return f"-arch=sm_{clean}", f"theoric_qwen38_27b_v8_sm{clean}"


def _load_prebuilt_so(mod_name: str, so_path: Path):
    import importlib.machinery
    import importlib.util

    loader = importlib.machinery.ExtensionFileLoader(mod_name, str(so_path))
    spec = importlib.util.spec_from_loader(mod_name, loader)
    if spec is None:
        raise ImportError(f"Could not create ModuleSpec for {so_path}")
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


def compile_for_arch(arch: str = "sm_90a", out_dir: Optional[str | Path] = None) -> Path:
    """Compile `qwen38_27b_kernels.cu` ahead of time (works on CPU-only Modal image builders)."""
    import subprocess
    import sysconfig
    import tempfile

    cuda_home = _bootstrap_cuda_home()
    if cuda_home:
        _cpp_ext.CUDA_HOME = cuda_home
    arch_flag, mod_name = _normalize_arch(arch)
    inc_paths, cuda_ldflags = _prepare_cuda_build_paths(cuda_home)

    if out_dir is not None:
        target_dir = Path(out_dir)
    elif os.environ.get("THEORIC_QWEN38_PREBUILT_DIR"):
        target_dir = Path(os.environ["THEORIC_QWEN38_PREBUILT_DIR"])
    elif os.access(_HERE, os.W_OK):
        target_dir = _HERE / "_prebuilt"
    else:
        target_dir = Path(f"/tmp/theoric_qwen38_prebuilt_{os.getuid()}")
    target_dir.mkdir(parents=True, exist_ok=True)
    final_so = target_dir / f"{mod_name}.so"

    nvcc_bin = shutil.which("nvcc") or (os.path.join(cuda_home, "bin", "nvcc") if cuda_home else "nvcc")
    cxx_bin = os.environ.get("CXX", shutil.which("c++") or shutil.which("g++") or "c++")
    abi_flag = f"-D_GLIBCXX_USE_CXX11_ABI={int(getattr(torch._C, '_GLIBCXX_USE_CXX11_ABI', 1))}"

    py_inc = sysconfig.get_paths().get("include")
    try:
        torch_incs = _cpp_ext.include_paths("cuda")
    except TypeError:
        torch_incs = _cpp_ext.include_paths(cuda=True)
    except Exception:
        torch_incs = _cpp_ext.include_paths()
    try:
        torch_libs = _cpp_ext.library_paths("cuda")
    except TypeError:
        torch_libs = _cpp_ext.library_paths(cuda=True)
    except Exception:
        torch_libs = _cpp_ext.library_paths()
    all_incs = list(dict.fromkeys(list(torch_incs) + ([py_inc] if py_inc else []) + inc_paths))

    inc_flags = [f"-I{p}" for p in all_incs if p and os.path.isdir(p)]
    torch_ldflags = []
    for lp in torch_libs:
        if os.path.isdir(lp):
            torch_ldflags.extend([f"-L{lp}", f"-Wl,-rpath,{lp}"])

    with tempfile.TemporaryDirectory(prefix=f"theoric_build_{mod_name}_") as build_tmp:
        cpp_file = os.path.join(build_tmp, "bindings.cpp")
        cpp_obj = os.path.join(build_tmp, "bindings.o")
        cu_obj = os.path.join(build_tmp, "kernels.cuda.o")
        tmp_so = os.path.join(build_tmp, f"{mod_name}.so")
        with open(cpp_file, "w", encoding="utf-8") as f:
            f.write(_CPP_BINDINGS)

        cpp_cmd = [
            cxx_bin, "-O3", "-std=c++20", "-fPIC", abi_flag,
            f"-DTORCH_EXTENSION_NAME={mod_name}",
            "-DTORCH_API_INCLUDE_EXTENSION_H",
            *inc_flags, "-c", cpp_file, "-o", cpp_obj,
        ]
        nvcc_cmd = [
            nvcc_bin, "-O3", "--ftz=true", "--prec-div=true", "--prec-sqrt=false",
            arch_flag, "-std=c++20", "-Xcompiler", f"-fPIC,{abi_flag}",
            *[f"-I{p}" for p in inc_paths if os.path.isdir(p)],
            "-c", str(_CU_PATH), "-o", cu_obj,
        ]
        # Run C++ pybind11 wrapper compile and nvcc CUDA compile in parallel (~2x faster!)
        p_cpp = subprocess.Popen(cpp_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        p_cu = subprocess.Popen(nvcc_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        _, cpp_err = p_cpp.communicate()
        _, cu_err = p_cu.communicate()
        if p_cpp.returncode != 0:
            raise RuntimeError(f"C++ wrapper compile failed:\n{' '.join(cpp_cmd)}\n{cpp_err}")
        if p_cu.returncode != 0:
            raise RuntimeError(f"NVCC kernel compile failed:\n{' '.join(nvcc_cmd)}\n{cu_err}")

        link_cmd = [
            cxx_bin, cpp_obj, cu_obj, "-shared",
            *torch_ldflags,
            "-lc10", "-lc10_cuda", "-ltorch_cpu", "-ltorch_cuda", "-ltorch", "-ltorch_python",
            *cuda_ldflags, "-lcublasLt", "-lcublas", "-lcudart",
            "-o", tmp_so,
        ]
        res_link = subprocess.run(link_cmd, capture_output=True, text=True)
        if res_link.returncode != 0:
            raise RuntimeError(f"Shared library link failed:\n{' '.join(link_cmd)}\n{res_link.stderr}")

        atomic_dst = target_dir / f".{mod_name}.{os.getpid()}.so.tmp"
        shutil.copy2(tmp_so, atomic_dst)
        os.replace(atomic_dst, final_so)
    return final_so


def get_ext():
    """Load precompiled extension (~15 ms) or JIT-compile for the active Hopper (sm_90a) / Blackwell (sm_100a) GPU."""
    global _EXT
    if _EXT is not None:
        return _EXT
    cuda_home = _bootstrap_cuda_home()
    if cuda_home:
        _cpp_ext.CUDA_HOME = cuda_home
    major, minor = torch.cuda.get_device_capability()
    if major == 9:
        arch_key = "sm_90a"
    elif major >= 10:
        arch_key = "sm_100a"
    else:
        arch_key = f"sm_{major}{minor}"
    arch_flag, mod_name = _normalize_arch(arch_key)

    search_dirs = []
    if os.environ.get("THEORIC_QWEN38_PREBUILT_DIR"):
        search_dirs.append(Path(os.environ["THEORIC_QWEN38_PREBUILT_DIR"]))
    search_dirs.append(_HERE / "_prebuilt")
    search_dirs.append(Path(f"/tmp/theoric_qwen38_prebuilt_{os.getuid()}"))
    for d in search_dirs:
        cand = d / f"{mod_name}.so"
        if cand.is_file():
            _EXT = _load_prebuilt_so(mod_name, cand)
            return _EXT

    try:
        built_so = compile_for_arch(arch=arch_key)
        _EXT = _load_prebuilt_so(mod_name, built_so)
        return _EXT
    except Exception:
        inc_paths, ldflags = _prepare_cuda_build_paths(cuda_home)
        _EXT = load_inline(
            name=mod_name,
            cpp_sources=[_CPP_BINDINGS],
            cuda_sources=[_CU_PATH.read_text(encoding="utf-8")],
            extra_include_paths=inc_paths,
            extra_ldflags=[*ldflags, "-lcublasLt", "-lcublas"],
            extra_cuda_cflags=["-O3", "--ftz=true", "--prec-div=true", "--prec-sqrt=false", arch_flag],
            with_cuda=True,
            verbose=False,
        )
        return _EXT


# ---------------------------------------------------------------------------
# torch.library.custom_op Registrations (torch.compile + CUDAGraph Safe)
# ---------------------------------------------------------------------------

@torch.library.custom_op("theoric_qwen38::rmsnorm0", mutates_args=())
def _op_rmsnorm0(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    out = torch.empty_like(x)
    get_ext().launch_rmsnorm0(x, weight, out, eps)
    return out


@_op_rmsnorm0.register_fake
def _(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return torch.empty_like(x)


@torch.library.custom_op("theoric_qwen38::rmsnorm1_inplace", mutates_args=("x", "residual"))
def _op_rmsnorm1_inplace(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float) -> None:
    get_ext().launch_rmsnorm1_inplace(x, residual, weight, eps)


@_op_rmsnorm1_inplace.register_fake
def _(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float) -> None:
    return None


@torch.library.custom_op("theoric_qwen38::rmsnorm3", mutates_args=())
def _op_rmsnorm3(
    in0: torch.Tensor, in1: torch.Tensor, in2: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    out_u = torch.empty_like(in0)
    out_y = torch.empty_like(in0)
    get_ext().launch_rmsnorm3(in0, in1, in2, weight, out_u, out_y, eps)
    return out_u, out_y


@_op_rmsnorm3.register_fake
def _(
    in0: torch.Tensor, in1: torch.Tensor, in2: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(in0), torch.empty_like(in0)


@torch.library.custom_op("theoric_qwen38::sliced_swiglu", mutates_args=())
def _op_sliced_swiglu(gate_up: torch.Tensor) -> torch.Tensor:
    batch_b = gate_up.numel() // 34816
    out = torch.empty((*gate_up.shape[:-1], 17408), dtype=torch.bfloat16, device=gate_up.device)
    if batch_b > 0:
        get_ext().launch_sliced_swiglu(gate_up, out)
    return out


@_op_sliced_swiglu.register_fake
def _(gate_up: torch.Tensor) -> torch.Tensor:
    return torch.empty((*gate_up.shape[:-1], 17408), dtype=torch.bfloat16, device=gate_up.device)


@torch.library.custom_op("theoric_qwen38::theoric_linear", mutates_args=())
def _op_theoric_linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    _record_stat("theoric_linear")
    out = torch.empty((x.size(0), weight.size(0)), dtype=torch.bfloat16, device=x.device)
    if x.size(0) > 0:
        ws_part, ws_sem, ws_lt = _get_gemm_workspace(x.device)
        get_ext().launch_theoric_linear(x, weight, out, ws_part, ws_sem, ws_lt)
    return out


@_op_theoric_linear.register_fake
def _(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return torch.empty((x.size(0), weight.size(0)), dtype=torch.bfloat16, device=x.device)


@torch.library.custom_op("theoric_qwen38::theoric_linear_addend", mutates_args=())
def _op_theoric_linear_addend(x: torch.Tensor, weight: torch.Tensor, addend: torch.Tensor) -> torch.Tensor:
    _record_stat("theoric_linear")
    out = torch.empty((x.size(0), weight.size(0)), dtype=torch.bfloat16, device=x.device)
    if x.size(0) > 0:
        ws_part, ws_sem, ws_lt = _get_gemm_workspace(x.device)
        get_ext().launch_theoric_linear_residual(x, weight, addend, out, ws_part, ws_sem, ws_lt)
    return out


@_op_theoric_linear_addend.register_fake
def _(x: torch.Tensor, weight: torch.Tensor, addend: torch.Tensor) -> torch.Tensor:
    return torch.empty((x.size(0), weight.size(0)), dtype=torch.bfloat16, device=x.device)


@torch.library.custom_op("theoric_qwen38::theoric_linear_into", mutates_args=("out",))
def _op_theoric_linear_into(x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor) -> None:
    _record_stat("theoric_linear")
    if x.size(0) > 0:
        ws_part, ws_sem, ws_lt = _get_gemm_workspace(x.device)
        get_ext().launch_theoric_linear(x, weight, out, ws_part, ws_sem, ws_lt)


@_op_theoric_linear_into.register_fake
def _(x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor) -> None:
    return None


@torch.library.custom_op("theoric_qwen38::theoric_mlp", mutates_args=())
def _op_theoric_mlp(x: torch.Tensor, w_gate_up: torch.Tensor, w_down: torch.Tensor) -> torch.Tensor:
    _record_stat("fused_mlp")
    out = torch.empty((x.size(0), 5120), dtype=torch.bfloat16, device=x.device)
    if x.size(0) > 0:
        ws_part, ws_sem, ws_lt = _get_gemm_workspace(x.device)
        ws_inter, ws_gu = _get_mlp_workspace(x.device)
        get_ext().launch_theoric_mlp(x, w_gate_up, w_down, out, ws_inter, ws_gu, ws_part, ws_sem, ws_lt)
    return out


@_op_theoric_mlp.register_fake
def _(x: torch.Tensor, w_gate_up: torch.Tensor, w_down: torch.Tensor) -> torch.Tensor:
    return torch.empty((x.size(0), 5120), dtype=torch.bfloat16, device=x.device)


@torch.library.custom_op("theoric_qwen38::qk_rmsnorm_mrope_flex", mutates_args=())
def _op_qk_rmsnorm_mrope_flex(
    q_gate: torch.Tensor,
    k_in: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    cos_sin: torch.Tensor,
    positions: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch_b = q_gate.size(0)
    q_out = torch.empty((batch_b, 6144), dtype=torch.bfloat16, device=q_gate.device)
    k_out = torch.empty((batch_b, 1024), dtype=torch.bfloat16, device=q_gate.device)
    gate_out = torch.empty((batch_b, 6144), dtype=torch.bfloat16, device=q_gate.device)
    if batch_b > 0:
        get_ext().launch_qk_rmsnorm_mrope_flex(
            q_gate, k_in, q_out, k_out, gate_out, wq, wk, cos_sin, positions, eps
        )
    return q_out, k_out, gate_out


@_op_qk_rmsnorm_mrope_flex.register_fake
def _(
    q_gate: torch.Tensor,
    k_in: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    cos_sin: torch.Tensor,
    positions: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch_b = q_gate.size(0)
    q_out = torch.empty((batch_b, 6144), dtype=torch.bfloat16, device=q_gate.device)
    k_out = torch.empty((batch_b, 1024), dtype=torch.bfloat16, device=q_gate.device)
    gate_out = torch.empty((batch_b, 6144), dtype=torch.bfloat16, device=q_gate.device)
    return q_out, k_out, gate_out


@torch.library.custom_op("theoric_qwen38::sigmoid_gate", mutates_args=())
def _op_sigmoid_gate(attn_out: torch.Tensor, gate: torch.Tensor, gate_tok_stride: int) -> torch.Tensor:
    out = torch.empty_like(attn_out)
    get_ext().launch_sigmoid_gate_flex(attn_out, gate, out, gate_tok_stride)
    return out


@_op_sigmoid_gate.register_fake
def _(attn_out: torch.Tensor, gate: torch.Tensor, gate_tok_stride: int) -> torch.Tensor:
    return torch.empty_like(attn_out)


@torch.library.custom_op("theoric_qwen38::sigmoid_gate_inplace", mutates_args=("attn_out",))
def _op_sigmoid_gate_inplace(attn_out: torch.Tensor, gate: torch.Tensor, gate_tok_stride: int) -> None:
    get_ext().launch_sigmoid_gate_flex(attn_out, gate, attn_out, gate_tok_stride)


@_op_sigmoid_gate_inplace.register_fake
def _(attn_out: torch.Tensor, gate: torch.Tensor, gate_tok_stride: int) -> None:
    return None


@torch.library.custom_op("theoric_qwen38::rmsnorm_gated_inplace", mutates_args=("out",))
def _op_rmsnorm_gated_inplace(
    in_o: torch.Tensor, weight: torch.Tensor, in_z: torch.Tensor, out: torch.Tensor, eps: float
) -> None:
    get_ext().launch_rmsnorm_gated_silu(in_o, weight, in_z, out, eps)


@_op_rmsnorm_gated_inplace.register_fake
def _(
    in_o: torch.Tensor, weight: torch.Tensor, in_z: torch.Tensor, out: torch.Tensor, eps: float
) -> None:
    return None


@torch.library.custom_op("theoric_qwen38::conv1d_flex", mutates_args=("conv_state", "out"))
def _op_conv1d_flex(
    x: torch.Tensor,
    weight: torch.Tensor,
    conv_state: torch.Tensor,
    slots: torch.Tensor,
    out: torch.Tensor,
    conv_dim_stride: int,
    conv_tap_stride: int,
    min_valid_slot: int,
) -> None:
    get_ext().launch_conv1d_flex(
        x, weight, conv_state, slots, out, conv_dim_stride, conv_tap_stride, min_valid_slot
    )


@_op_conv1d_flex.register_fake
def _(
    x: torch.Tensor,
    weight: torch.Tensor,
    conv_state: torch.Tensor,
    slots: torch.Tensor,
    out: torch.Tensor,
    conv_dim_stride: int,
    conv_tap_stride: int,
    min_valid_slot: int,
) -> None:
    return None


@torch.library.custom_op("theoric_qwen38::gdn_flex", mutates_args=("ssm_state", "out"))
def _op_gdn_flex(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    out: torch.Tensor,
    ssm_state: torch.Tensor,
    slots: torch.Tensor,
    min_valid_slot: int,
    scale: float,
) -> None:
    get_ext().launch_gdn_flex(
        mixed_qkv, a, b, A_log, dt_bias, out, ssm_state, slots, min_valid_slot, scale
    )


@_op_gdn_flex.register_fake
def _(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    out: torch.Tensor,
    ssm_state: torch.Tensor,
    slots: torch.Tensor,
    min_valid_slot: int,
    scale: float,
) -> None:
    return None


@torch.library.custom_op("theoric_qwen38::gdn_fused_flex", mutates_args=("ssm_state", "out"))
def _op_gdn_fused_flex(
    mixed_qkv: torch.Tensor,
    z: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    w_norm: torch.Tensor,
    out: torch.Tensor,
    ssm_state: torch.Tensor,
    slots: torch.Tensor,
    min_valid_slot: int,
    scale: float,
    eps: float,
) -> None:
    get_ext().launch_gdn_fused_flex(
        mixed_qkv, z, b, a, A_log, dt_bias, w_norm, out, ssm_state, slots, min_valid_slot, scale, eps
    )


@_op_gdn_fused_flex.register_fake
def _(
    mixed_qkv: torch.Tensor,
    z: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    w_norm: torch.Tensor,
    out: torch.Tensor,
    ssm_state: torch.Tensor,
    slots: torch.Tensor,
    min_valid_slot: int,
    scale: float,
    eps: float,
) -> None:
    return None


@torch.library.custom_op("theoric_qwen38::qkv_mrope_kvcache_flex", mutates_args=("k_cache", "v_cache"))
def _op_qkv_mrope_kvcache_flex(
    q_gate: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    cos_sin: torch.Tensor,
    positions: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch_b = q_gate.size(0)
    q_out = torch.empty((batch_b, 6144), dtype=torch.bfloat16, device=q_gate.device)
    gate_out = torch.empty((batch_b, 6144), dtype=torch.bfloat16, device=q_gate.device)
    if batch_b > 0:
        get_ext().launch_qkv_mrope_kvcache_flex(
            q_gate, k_in, v_in, q_out, None, gate_out, k_cache, v_cache, wq, wk, cos_sin, positions, slot_mapping, eps
        )
    return q_out, gate_out


@_op_qkv_mrope_kvcache_flex.register_fake
def _(
    q_gate: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    cos_sin: torch.Tensor,
    positions: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch_b = q_gate.size(0)
    q_out = torch.empty((batch_b, 6144), dtype=torch.bfloat16, device=q_gate.device)
    gate_out = torch.empty((batch_b, 6144), dtype=torch.bfloat16, device=q_gate.device)
    return q_out, gate_out


@torch.library.custom_op("theoric_qwen38::qkv_mrope_kvcache_prefill_flex", mutates_args=("k_cache", "v_cache"))
def _op_qkv_mrope_kvcache_prefill_flex(
    q_gate: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    cos_sin: torch.Tensor,
    positions: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch_b = q_gate.size(0)
    q_out = torch.empty((batch_b, 6144), dtype=torch.bfloat16, device=q_gate.device)
    k_out = torch.empty((batch_b, 1024), dtype=torch.bfloat16, device=q_gate.device)
    gate_out = torch.empty((batch_b, 6144), dtype=torch.bfloat16, device=q_gate.device)
    if batch_b > 0:
        get_ext().launch_qkv_mrope_kvcache_flex(
            q_gate, k_in, v_in, q_out, k_out, gate_out, k_cache, v_cache, wq, wk, cos_sin, positions, slot_mapping, eps
        )
    return q_out, k_out, gate_out


@_op_qkv_mrope_kvcache_prefill_flex.register_fake
def _(
    q_gate: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    cos_sin: torch.Tensor,
    positions: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch_b = q_gate.size(0)
    q_out = torch.empty((batch_b, 6144), dtype=torch.bfloat16, device=q_gate.device)
    k_out = torch.empty((batch_b, 1024), dtype=torch.bfloat16, device=q_gate.device)
    gate_out = torch.empty((batch_b, 6144), dtype=torch.bfloat16, device=q_gate.device)
    return q_out, k_out, gate_out


@torch.library.custom_op("theoric_qwen38::conv1d_prefill_flex", mutates_args=("conv_state",))
def _op_conv1d_prefill_flex(
    x: torch.Tensor,
    weight: torch.Tensor,
    conv_state: Optional[torch.Tensor],
    query_start_loc: torch.Tensor,
    cache_indices: Optional[torch.Tensor],
    has_initial_state: Optional[torch.Tensor],
    conv_dim_stride: int,
    conv_tap_stride: int,
    pad_slot_id: int,
    null_block_id: int,
    apply_silu: bool,
) -> torch.Tensor:
    out = torch.empty((x.size(0), 10240), dtype=torch.bfloat16, device=x.device)
    get_ext().launch_causal_conv1d_prefill(
        x, weight, conv_state, query_start_loc, cache_indices, has_initial_state,
        out, conv_dim_stride, conv_tap_stride, pad_slot_id, null_block_id, apply_silu
    )
    return out


@_op_conv1d_prefill_flex.register_fake
def _(
    x: torch.Tensor,
    weight: torch.Tensor,
    conv_state: Optional[torch.Tensor],
    query_start_loc: torch.Tensor,
    cache_indices: Optional[torch.Tensor],
    has_initial_state: Optional[torch.Tensor],
    conv_dim_stride: int,
    conv_tap_stride: int,
    pad_slot_id: int,
    null_block_id: int,
    apply_silu: bool,
) -> torch.Tensor:
    return torch.empty((x.size(0), 10240), dtype=torch.bfloat16, device=x.device)


@torch.library.custom_op("theoric_qwen38::gdn_prefill_fused_conv_prep", mutates_args=("conv_state",))
def _op_gdn_prefill_fused_conv_prep(
    x: torch.Tensor,
    weight: torch.Tensor,
    conv_state: torch.Tensor,
    query_start_loc: torch.Tensor,
    cache_indices: Optional[torch.Tensor],
    has_initial_state: Optional[torch.Tensor],
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    conv_dim_stride: int,
    conv_tap_stride: int,
    output_g_exp: bool,
    beta_scale: float,
    pad_slot_id: int,
    null_block_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n = x.size(0)
    q = torch.empty((n, 16, 128), dtype=torch.bfloat16, device=x.device)
    k = torch.empty((n, 16, 128), dtype=torch.bfloat16, device=x.device)
    v = torch.empty((n, 48, 128), dtype=torch.bfloat16, device=x.device)
    g = torch.empty((n, 48), dtype=torch.float32, device=x.device)
    beta = torch.empty((n, 48), dtype=torch.float32, device=x.device)
    if n > 0 and query_start_loc.numel() > 1:
        get_ext().launch_gdn_prefill_fused_conv_prep(
            x, weight, conv_state, query_start_loc, cache_indices, has_initial_state,
            a, b, A_log, dt_bias, q, k, v, g, beta,
            conv_dim_stride, conv_tap_stride, output_g_exp, beta_scale, pad_slot_id, null_block_id
        )
    return q, k, v, g, beta


@_op_gdn_prefill_fused_conv_prep.register_fake
def _(
    x: torch.Tensor,
    weight: torch.Tensor,
    conv_state: torch.Tensor,
    query_start_loc: torch.Tensor,
    cache_indices: Optional[torch.Tensor],
    has_initial_state: Optional[torch.Tensor],
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    conv_dim_stride: int,
    conv_tap_stride: int,
    output_g_exp: bool,
    beta_scale: float,
    pad_slot_id: int,
    null_block_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n = x.size(0)
    return (
        torch.empty((n, 16, 128), dtype=torch.bfloat16, device=x.device),
        torch.empty((n, 16, 128), dtype=torch.bfloat16, device=x.device),
        torch.empty((n, 48, 128), dtype=torch.bfloat16, device=x.device),
        torch.empty((n, 48), dtype=torch.float32, device=x.device),
        torch.empty((n, 48), dtype=torch.float32, device=x.device),
    )


@torch.library.custom_op("theoric_qwen38::gdn_prefill_post_conv_prep", mutates_args=())
def _op_gdn_prefill_post_conv_prep(
    conv_out: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    apply_l2norm: bool,
    output_g_exp: bool,
    beta_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n = conv_out.size(0)
    q = torch.empty((n, 16, 128), dtype=torch.bfloat16, device=conv_out.device)
    k = torch.empty((n, 16, 128), dtype=torch.bfloat16, device=conv_out.device)
    v = torch.empty((n, 48, 128), dtype=torch.bfloat16, device=conv_out.device)
    g = torch.empty((n, 48), dtype=torch.float32, device=conv_out.device)
    beta = torch.empty((n, 48), dtype=torch.float32, device=conv_out.device)
    if n > 0:
        get_ext().launch_gdn_prefill_post_conv_prep(
            conv_out, a, b, A_log, dt_bias, q, k, v, g, beta,
            apply_l2norm, output_g_exp, beta_scale
        )
    return q, k, v, g, beta


@_op_gdn_prefill_post_conv_prep.register_fake
def _(
    conv_out: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    apply_l2norm: bool,
    output_g_exp: bool,
    beta_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n = conv_out.size(0)
    return (
        torch.empty((n, 16, 128), dtype=torch.bfloat16, device=conv_out.device),
        torch.empty((n, 16, 128), dtype=torch.bfloat16, device=conv_out.device),
        torch.empty((n, 48, 128), dtype=torch.bfloat16, device=conv_out.device),
        torch.empty((n, 48), dtype=torch.float32, device=conv_out.device),
        torch.empty((n, 48), dtype=torch.float32, device=conv_out.device),
    )


@torch.library.custom_op("theoric_qwen38::gdn_prefill_gating", mutates_args=())
def _op_gdn_prefill_gating(
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    round_beta_bf16: bool,
    softplus_beta: float,
    softplus_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    n = a.size(0)
    g = torch.empty((1, n, 48), dtype=torch.float32, device=a.device)
    beta_out = torch.empty((1, n, 48), dtype=torch.float32, device=b.device)
    if n > 0:
        get_ext().launch_gdn_prefill_gating(
            A_log, a, b, dt_bias, g, beta_out, round_beta_bf16, softplus_beta, softplus_threshold
        )
    return g, beta_out


@_op_gdn_prefill_gating.register_fake
def _(
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    round_beta_bf16: bool,
    softplus_beta: float,
    softplus_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    n = a.size(0)
    return (
        torch.empty((1, n, 48), dtype=torch.float32, device=a.device),
        torch.empty((1, n, 48), dtype=torch.float32, device=b.device),
    )


@torch.library.custom_op("theoric_qwen38::paged_gqa_decode", mutates_args=("out",))
def _op_paged_gqa_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    seqused_k: torch.Tensor,
    gate: Optional[torch.Tensor],
    out: torch.Tensor,
    num_splits: int,
    scale: float,
) -> None:
    batch_b = q.size(0)
    if batch_b == 0:
        return
    ns = max(1, int(num_splits))
    ws_ml, ws_acc, ws_sem = _get_gqa_splitk_workspace(q.device, batch_b, ns)
    get_ext().launch_paged_gqa_decode(
        q, k_cache, v_cache, block_table, seqused_k, gate, out, ws_ml, ws_acc, ws_sem, ns, scale
    )


@_op_paged_gqa_decode.register_fake
def _(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    seqused_k: torch.Tensor,
    gate: Optional[torch.Tensor],
    out: torch.Tensor,
    num_splits: int,
    scale: float,
) -> None:
    return None


# ---------------------------------------------------------------------------
# Public Standalone Python API
# ---------------------------------------------------------------------------

def rmsnorm_1in(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    return _op_rmsnorm0(x, weight, eps)


def fused_add_rmsnorm_2in(
    in0: torch.Tensor, in1: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6, return_residual: bool = False
):
    """2-input residual add + zero-centered (1 + w) RMSNorm for Qwen3.8-27B (D = 5120)."""
    assert in0.shape[-1] == 5120 and in0.dtype == torch.bfloat16
    out = torch.empty_like(in0)
    if return_residual:
        out_u = torch.empty_like(in0)
        get_ext().launch_rmsnorm1(in0, in1, weight, out_u, out, eps)
        return out, out_u
    get_ext().launch_rmsnorm1(in0, in1, weight, None, out, eps)
    return out


def fused_add_rmsnorm_2in_inplace(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor]:
    """In-place 2-input residual add + (1 + w) RMSNorm (updates both `x` and `residual` in-place)."""
    _op_rmsnorm1_inplace(x, residual, weight, eps)
    return x, residual


def fused_add_rmsnorm_3in(
    in0: torch.Tensor, in1: torch.Tensor, in2: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor]:
    """3-input residual add + live residual output + zero-centered (1 + w) RMSNorm (D = 5120)."""
    assert in0.shape[-1] == 5120 and in0.dtype == torch.bfloat16
    return _op_rmsnorm3(in0, in1, in2, weight, eps)


def gated_delta_rule_decode(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    h0: torch.Tensor,
    ht: torch.Tensor,
    slots: torch.Tensor,
    scale: Optional[float] = None,
) -> torch.Tensor:
    """Gated DeltaNet recurrent state decode for Qwen3.8-27B (16 QK heads, 48 V heads, D = 128)."""
    if scale is None:
        scale = 1.0 / math.sqrt(128.0)
    batch_b = slots.numel()
    o = torch.empty((batch_b, 48, 128), dtype=torch.bfloat16, device=mixed_qkv.device)
    get_ext().launch_gdn_decode(mixed_qkv, a, b, A_log, dt_bias, o, h0, ht, slots, scale)
    return o


def gdn_fused_decode_rmsnorm_silu(
    mixed_qkv: torch.Tensor,
    packed_ba: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_weight: torch.Tensor,
    h0: torch.Tensor,
    ht: torch.Tensor,
    slots: torch.Tensor,
    z: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """4-into-1 Fused Super-Kernel: packed_ba [B,96] + GDN state decode + RMSNormGated + SiLU(Z)."""
    if scale is None:
        scale = 1.0 / math.sqrt(128.0)
    if z is None:
        z = mixed_qkv[:, 10240:16384]
    batch_b = slots.numel()
    out = torch.empty((batch_b, 48, 128), dtype=torch.bfloat16, device=mixed_qkv.device)
    get_ext().launch_gdn_fused_superkernel(
        mixed_qkv, z, packed_ba, A_log, dt_bias, norm_weight, out, h0, ht, slots, scale, eps
    )
    return out


def causal_conv1d_update_silu(
    x: torch.Tensor,
    weight: torch.Tensor,
    conv_state: torch.Tensor,
    slots: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Causal depthwise Conv1d state update + SiLU (D = 10240, K = 4)."""
    if out is None:
        out = torch.empty_like(x)
    get_ext().launch_causal_conv1d(x, weight, conv_state, slots, out)
    return out


def rmsnorm_gated_silu(
    in_o: torch.Tensor, weight: torch.Tensor, in_z: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """Qwen3_5RMSNormGated + SiLU(Z) across 48 heads × D = 128 (supports strided Z views)."""
    out = torch.empty_like(in_o)
    z_2d = in_z.view(-1, 6144) if in_z.is_contiguous() else in_z
    get_ext().launch_rmsnorm_gated_silu(in_o, weight, z_2d, out, eps)
    return out


def qk_rmsnorm_mrope_gate(
    q_gate: torch.Tensor,
    k_in: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused QK (1+w) RMSNorm + partial MRoPE [11,11,10] (rotary_dim=64) + gate de-interleave."""
    return _op_qk_rmsnorm_mrope_flex(q_gate, k_in, wq, wk, cos_sin_cache, positions, eps)


def qkv_rmsnorm_mrope_kvcache(
    q_gate: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    eps: float = 1e-6,
    return_k: bool = False,
):
    """Fused QK (1+w) RMSNorm + partial MRoPE [11,11,10] + gate split + direct paged KV-cache scatter.

    Eliminates `reshape_and_cache_flash` (16 launches/step). When `return_k=True` (prefill),
    returns `(q_out, k_out, gate_out)` while simultaneously populating `(k_cache, v_cache)`.
    Supports arbitrary `block_size` (e.g. 1, 16, 64, 832) and 4D KV-cache strides `(num_blocks, block_size, 4, 256)`.
    """
    pos_arg = positions if positions.stride(-1) == 1 else positions.contiguous()
    slots_arg = slot_mapping if slot_mapping.is_contiguous() else slot_mapping.contiguous()
    if return_k:
        return _op_qkv_mrope_kvcache_prefill_flex(
            q_gate, k_in, v_in, wq, wk, cos_sin_cache, pos_arg, k_cache, v_cache, slots_arg, float(eps)
        )
    return _op_qkv_mrope_kvcache_flex(
        q_gate, k_in, v_in, wq, wk, cos_sin_cache, pos_arg, k_cache, v_cache, slots_arg, float(eps)
    )


def causal_conv1d_prefill_silu(
    x: torch.Tensor,
    weight: torch.Tensor,
    conv_state: Optional[torch.Tensor],
    query_start_loc: torch.Tensor,
    cache_indices: Optional[torch.Tensor] = None,
    has_initial_state: Optional[torch.Tensor] = None,
    pad_slot_id: int = -1,
    null_block_id: int = -1,
    apply_silu: bool = True,
) -> torch.Tensor:
    """Zero-sync race-free varlen Causal Conv1d + rolling state update + SiLU (`x`: `[N, 10240]`, strided or contiguous)."""
    if conv_state is not None:
        resolved = _resolve_conv_state_strides(conv_state)
        if resolved is None:
            raise ValueError(f"Unsupported conv_state shape/strides: {conv_state.shape}, {conv_state.stride()}")
        cs_base, dim_s, tap_s = resolved
    else:
        cs_base, dim_s, tap_s = None, 3, 1
    qsl = query_start_loc if query_start_loc.is_contiguous() else query_start_loc.contiguous()
    ci = None if cache_indices is None else (cache_indices if cache_indices.is_contiguous() else cache_indices.contiguous())
    hi = None if has_initial_state is None else (
        has_initial_state if has_initial_state.is_contiguous() else has_initial_state.contiguous()
    )
    return _op_conv1d_prefill_flex(
        x, weight, cs_base, qsl, ci, hi, dim_s, tap_s, int(pad_slot_id), int(null_block_id), bool(apply_silu)
    )


def gdn_prefill_fused_conv_prep(
    x: torch.Tensor,
    weight: torch.Tensor,
    conv_state: torch.Tensor,
    query_start_loc: torch.Tensor,
    cache_indices: Optional[torch.Tensor],
    has_initial_state: Optional[torch.Tensor],
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    output_g_exp: bool = False,
    beta_scale: float = 1.0,
    pad_slot_id: int = -1,
    null_block_id: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """2-into-1 fused GDN prefill Causal Conv1d + SiLU + L2Norm(Q,K) + V split + FP32 gating + state update."""
    resolved = _resolve_conv_state_strides(conv_state)
    if resolved is None:
        raise ValueError(f"Unsupported conv_state shape/strides: {conv_state.shape}, {conv_state.stride()}")
    cs_base, dim_s, tap_s = resolved
    qsl = query_start_loc if query_start_loc.is_contiguous() else query_start_loc.contiguous()
    ci = None if cache_indices is None else (cache_indices if cache_indices.is_contiguous() else cache_indices.contiguous())
    hi = None if has_initial_state is None else (
        has_initial_state if has_initial_state.is_contiguous() else has_initial_state.contiguous()
    )
    return _op_gdn_prefill_fused_conv_prep(
        x, weight, cs_base, qsl, ci, hi, a, b, A_log, dt_bias,
        dim_s, tap_s, bool(output_g_exp), float(beta_scale), int(pad_slot_id), int(null_block_id)
    )


def gdn_prefill_post_conv_prep(
    conv_output: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    apply_l2norm: bool = True,
    output_g_exp: bool = False,
    beta_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Warp-per-head fused post-conv1d L2Norm(Q,K) + V split + FP32 (g, beta) gating (`[N, 10240]`)."""
    return _op_gdn_prefill_post_conv_prep(
        conv_output, a, b, A_log, dt_bias, bool(apply_l2norm), bool(output_g_exp), float(beta_scale)
    )


def gdn_prefill_gating(
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    beta: float = 1.0,
    threshold: float = 20.0,
    round_beta_bf16: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """48-head GDN prefill gating (`g`, `beta_output` of shape `(1, N, 48)` FP32; 96x fewer CTAs vs SGLang Triton)."""
    return _op_gdn_prefill_gating(
        A_log, a, b, dt_bias, bool(round_beta_bf16), float(beta), float(threshold)
    )


def paged_gqa_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    seqused_k: torch.Tensor,
    gate: Optional[torch.Tensor] = None,
    scale: float = 1.0 / 16.0,
    num_splits: Optional[int] = None,
    max_seqlen_k: Optional[int] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Specialized 6:1 GQA (24Q / 4KV, D = 256) paged decode attention + optional fused sigmoid(gate).

    Uses self-resetting atomic Split-KV (`qwen38_gqa6_d256_flex_atomic_splitk_b128`) — safe for
    repeated CUDA-Graph replays with zero `cudaMemsetAsync`.
    """
    batch_b = q.size(0)
    q_2d = q.view(batch_b, 6144) if q.dim() == 3 and q.is_contiguous() else q
    if num_splits is None:
        l_est = int(max_seqlen_k) if max_seqlen_k is not None else 512
        num_splits = select_gqa_num_splits(batch_b, l_est)
    if out is None:
        out = torch.empty((batch_b, 6144), dtype=torch.bfloat16, device=q.device)
    gate_2d = None
    if gate is not None:
        gate_2d = gate.view(batch_b, 6144) if gate.dim() == 3 and gate.is_contiguous() else gate
    _op_paged_gqa_decode(
        q_2d,
        k_cache,
        v_cache,
        block_table,
        seqused_k,
        gate_2d,
        out.view(batch_b, 6144),
        int(num_splits),
        float(scale),
    )
    return out


def sliced_swiglu(gate_up: torch.Tensor) -> torch.Tensor:
    """Fused gate/up slice + SwiGLU ([B, 34816] -> [B, 17408])."""
    return _op_sliced_swiglu(gate_up)


def attn_sigmoid_gate(attn_out: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Full-attention output sigmoid gate (attn_out * sigmoid(gate), D = 6144)."""
    g_stride = gate.stride(0) if gate.dim() >= 2 else 6144
    return _op_sigmoid_gate(attn_out, gate, g_stride)


# ---------------------------------------------------------------------------
# Internal Helpers for Conv1d State Layout Detection (SD vs DS)
# ---------------------------------------------------------------------------

def _resolve_conv_state_strides(conv_state: torch.Tensor) -> Optional[tuple[torch.Tensor, int, int]]:
    """Resolve `conv_state` to `(base_tensor, dim_stride, tap_stride)` for D=10240, state_len=3.

    Supports both:
      - `(slots, 3, 10240)` contiguous (`dim_stride=1, tap_stride=10240`)
      - `(slots, 10240, 3)` transposed SD view (`stride=(S, 1, 10240)`)
      - `(slots, 10240, 3)` dim-first DS tensor (`stride=(S, 3, 1)`)
    """
    if conv_state.dim() != 3 or conv_state.dtype != torch.bfloat16:
        return None
    _, d1, d2 = conv_state.shape
    _, s1, s2 = conv_state.stride()
    if d1 == 3 and d2 == 10240 and s2 == 1 and s1 == 10240:
        return conv_state, 1, 10240
    if d1 == 10240 and d2 == 3:
        if s1 == 1 and s2 == 10240:
            # Transposed view of (slots, 3, 10240) -> flip back to base view
            return conv_state.transpose(-1, -2), 1, 10240
        return conv_state, s1, s2
    return None


def _resolve_vllm_kv_cache_4d(kv_cache) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """Resolve vLLM's per-layer `kv_cache` tensor into 4D `(key_cache, value_cache)` of shape `(num_blocks, block_size, 4, 256)`."""
    if isinstance(kv_cache, (list, tuple)) and len(kv_cache) == 1:
        kv_cache = kv_cache[0]
    if not isinstance(kv_cache, torch.Tensor) or kv_cache.dtype != torch.bfloat16 or kv_cache.numel() == 0:
        return None
    nd = kv_cache.dim()
    sh = kv_cache.shape
    if nd == 5 and kv_cache.stride(4) == 1 and sh[4] == 256:
        if sh[0] == 2 and sh[3] == 4:
            return kv_cache[0], kv_cache[1]
        if sh[0] == 2 and sh[2] == 4:
            return kv_cache[0].transpose(1, 2), kv_cache[1].transpose(1, 2)
        if sh[1] == 2 and sh[3] == 4:
            return kv_cache[:, 0], kv_cache[:, 1]
        if sh[2] == 2 and sh[3] == 4:
            return kv_cache[:, :, 0], kv_cache[:, :, 1]
    if nd == 4 and kv_cache.stride(3) == 1 and sh[3] == 512:
        if sh[1] == 4:
            return kv_cache.transpose(1, 2).split(256, dim=-1)
        if sh[2] == 4:
            return kv_cache.split(256, dim=-1)
    return None


def _resolve_sglang_kv_cache_4d(
    k_buf: torch.Tensor, v_buf: torch.Tensor, page_size: int = 1
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """Resolve SGLang's `MHATokenToKVPool` `(k_buf, v_buf)` into 4D `(num_blocks, block_size, 4, 256)` for slot-scatter."""
    if (
        not isinstance(k_buf, torch.Tensor)
        or not isinstance(v_buf, torch.Tensor)
        or k_buf.dtype != torch.bfloat16
        or v_buf.dtype != torch.bfloat16
        or k_buf.shape != v_buf.shape
        or k_buf.numel() == 0
    ):
        return None
    if k_buf.dim() == 3 and k_buf.shape[1:] == (4, 256) and k_buf.stride(2) == 1 and v_buf.stride(2) == 1:
        # NHD token-indexed layout: `out_cache_loc` is a direct row index (`block_size = 1`)
        return k_buf.unsqueeze(1), v_buf.unsqueeze(1)
    if k_buf.dim() == 4 and k_buf.stride(3) == 1 and v_buf.stride(3) == 1 and k_buf.shape[3] == 256:
        if k_buf.shape[2] == 4:
            return k_buf, v_buf
        if k_buf.shape[1] == 4:
            return k_buf.transpose(1, 2), v_buf.transpose(1, 2)
    return None


# ---------------------------------------------------------------------------
# Drop-In vLLM Patch Installer (vLLM 0.33–0.35+ / nightly)
# ---------------------------------------------------------------------------

def install_vllm_qwen38_patch(
    max_decode_tokens: int = 64,
    use_fused_gdn_superkernel: bool = True,
    use_fused_qkv_kvcache: bool = True,
    full_attn_mode: Optional[str] = None,
    enable_prefill: Optional[bool] = None,
    enable_gemm: Optional[bool] = None,
    preload_ext: bool = True,
) -> dict[str, bool]:
    """Patch vLLM's Qwen3.5 / Qwen3.8-27B decode AND prefill operators in-process.

    Covers all decode sub-workloads, the 4-into-1 Gated DeltaNet decode super-kernel,
    the 16-layer Full-Attention (`Qwen3NextAttention`) fusions, AND (when `enable_prefill=True`,
    default `THEORIC_QWEN38_PREFILL=1`) all non-cuBLAS prefill sub-workloads:
      - Uncapped 64-bit `RMSNorm` (`129x/prefill`), `SiluAndMul` (`64x/prefill`),
        `fused_sigmoid_gate_mul` (`16x/prefill`), and `fused_gdn_gated_rms_norm` (`48x/prefill`)
      - Prefill `qkv_rmsnorm_mrope_kvcache` (`16x/prefill`, fuses QK RMSNorm + MRoPE + gate split +
        paged KV-cache scatter + `k_out` for FA3 varlen WGMMA, eliminating `reshape_and_cache_flash`)
      - 2-into-1 fused GDN prefill `gdn_prefill_conv` (`48x/prefill`, supports both `DS` & `SD`
        `conv_states`), plus varlen race-free `causal_conv1d_fn` & `fused_post_conv_prep`.
    """
    global _LAST_PATCHED_MAP
    if full_attn_mode is None:
        full_attn_mode = os.environ.get("THEORIC_QWEN38_FULL_ATTN", "auto")
    if enable_prefill is None:
        enable_prefill = os.environ.get("THEORIC_QWEN38_PREFILL", "1").strip().lower() not in (
            "0", "false", "off", "no"
        )
    if enable_gemm is None:
        enable_gemm = os.environ.get("THEORIC_QWEN38_GEMM", "1").strip().lower() not in (
            "0", "false", "off", "no"
        )
    os.environ.setdefault("THEORIC_QWEN38_PATCH", "vllm")
    patched: dict[str, bool] = {}
    if preload_ext and torch.cuda.is_available():
        get_ext()  # Load prebuilt .so (~15ms) or JIT build before engine/graph capture

    def _tok_ok(n_tok: int) -> bool:
        return (n_tok > 0) if enable_prefill else (0 < n_tok <= max_decode_tokens)

    # 1. RMSNorm: patch BOTH vllm.models.qwen3_5.nvidia.model.Qwen3_5RMSNorm AND GemmaRMSNorm
    def _patch_rmsnorm_cls(cls, label: str) -> None:
        if getattr(cls, "_theoric_qwen38_patched", False):
            patched[label] = True
            return
        _orig_fwd = cls.forward

        def _fast_rmsnorm_fwd(self, x: torch.Tensor, residual: Optional[torch.Tensor] = None):
            if (
                x.is_cuda
                and x.dtype == torch.bfloat16
                and x.shape[-1] == 5120
                and _tok_ok(x.numel() // 5120)
                and x.is_contiguous()
                and self.weight.dtype == torch.bfloat16
            ):
                eps = getattr(self, "variance_epsilon", 1e-6)
                if residual is None:
                    _record_stat("rmsnorm0")
                    return _op_rmsnorm0(x, self.weight, eps)
                if residual.is_contiguous() and residual.dtype == torch.bfloat16 and residual.shape == x.shape:
                    _record_stat("rmsnorm1_inplace")
                    _op_rmsnorm1_inplace(x, residual, self.weight, eps)
                    return x, residual
            return _orig_fwd(self, x, residual)

        cls.forward = _fast_rmsnorm_fwd
        cls._theoric_qwen38_patched = True
        patched[label] = True

    try:
        from vllm.models.qwen3_5.nvidia import model as vllm_nv_q35
        if hasattr(vllm_nv_q35, "Qwen3_5RMSNorm"):
            _patch_rmsnorm_cls(vllm_nv_q35.Qwen3_5RMSNorm, "nvidia.Qwen3_5RMSNorm")
    except Exception:
        patched["nvidia.Qwen3_5RMSNorm"] = False

    try:
        from vllm.model_executor.layers import layernorm as vllm_ln
        if hasattr(vllm_ln, "GemmaRMSNorm"):
            _patch_rmsnorm_cls(vllm_ln.GemmaRMSNorm, "GemmaRMSNorm")
    except Exception:
        patched["GemmaRMSNorm"] = False

    # 2. SiluAndMul (MLP sliced SwiGLU [B, 34816] -> [B, 17408])
    try:
        from vllm.model_executor.layers import activation as vllm_act
        if not getattr(vllm_act.SiluAndMul, "_theoric_qwen38_patched", False):
            _orig_silu_fwd = vllm_act.SiluAndMul.forward_cuda if hasattr(vllm_act.SiluAndMul, "forward_cuda") else vllm_act.SiluAndMul.forward

            def _fast_silu_mul(self, x: torch.Tensor):
                if (
                    x.is_cuda
                    and x.dtype == torch.bfloat16
                    and x.shape[-1] == 34816
                    and _tok_ok(x.numel() // 34816)
                    and x.is_contiguous()
                ):
                    _record_stat("sliced_swiglu")
                    return _op_sliced_swiglu(x)
                return _orig_silu_fwd(self, x)

            if hasattr(vllm_act.SiluAndMul, "forward_cuda"):
                vllm_act.SiluAndMul.forward_cuda = _fast_silu_mul
            vllm_act.SiluAndMul.forward = _fast_silu_mul
            vllm_act.SiluAndMul._theoric_qwen38_patched = True
        patched["SiluAndMul"] = True
    except Exception:
        patched["SiluAndMul"] = False

    # 3. Full-Attention Fused QK-RMSNorm + Partial MRoPE + Gate Split
    try:
        from vllm.model_executor.layers import fused_qk_norm_rope as vllm_qkr
        from vllm.model_executor.models import qwen3_next as vllm_qnext

        _orig_qkr = vllm_qkr.fused_qk_rmsnorm_rope_gate

        def _fast_qk_rope_gate(
            q_gate: torch.Tensor,
            k: torch.Tensor,
            q_weight: torch.Tensor,
            k_weight: torch.Tensor,
            cos_sin_cache: torch.Tensor,
            positions: torch.Tensor,
            eps: float,
            num_q_heads: int,
            num_kv_heads: int,
            head_dim: int,
            rotary_dim: int,
            mrope_section=None,
            norm_beta: float = 0.0,
        ):
            if (
                q_gate.is_cuda
                and q_gate.dtype == torch.bfloat16
                and k.dtype == torch.bfloat16
                and q_weight.dtype == torch.bfloat16
                and k_weight.dtype == torch.bfloat16
                and cos_sin_cache.dtype in (torch.bfloat16, torch.float32)
                and positions.dtype in (torch.int32, torch.int64)
                and num_q_heads == 24
                and num_kv_heads == 4
                and head_dim == 256
                and rotary_dim == 64
                and norm_beta == 1.0
                and _tok_ok(q_gate.size(0))
                and q_gate.stride(-1) == 1
                and k.stride(-1) == 1
                and cos_sin_cache.stride(-1) == 1
                and (
                    positions.ndim == 1
                    or (
                        positions.ndim == 2
                        and positions.shape[0] == 3
                        and positions.stride(-1) == 1
                        and (mrope_section is None or tuple(mrope_section) == (11, 11, 10))
                    )
                )
            ):
                _record_stat("qk_rmsnorm_mrope_gate")
                pos_arg = positions if positions.stride(-1) == 1 else positions.contiguous()
                return _op_qk_rmsnorm_mrope_flex(
                    q_gate, k, q_weight, k_weight, cos_sin_cache, pos_arg, float(eps)
                )
            return _orig_qkr(
                q_gate, k, q_weight, k_weight, cos_sin_cache, positions,
                eps, num_q_heads, num_kv_heads, head_dim, rotary_dim,
                mrope_section=mrope_section, norm_beta=norm_beta,
            )

        vllm_qkr.fused_qk_rmsnorm_rope_gate = _fast_qk_rope_gate
        if hasattr(vllm_qnext, "fused_qk_rmsnorm_rope_gate"):
            vllm_qnext.fused_qk_rmsnorm_rope_gate = _fast_qk_rope_gate
        patched["fused_qk_rmsnorm_rope_gate"] = True
    except Exception:
        patched["fused_qk_rmsnorm_rope_gate"] = False

    # 4. Full-Attention Sigmoid Output Gate
    try:
        from vllm.kernels.triton import fused_sigmoid_gate_mul as vllm_sgm
        from vllm.model_executor.models import qwen3_next as vllm_qnext

        _orig_sgm = vllm_sgm.fused_sigmoid_gate_mul
        _sgm_returns_tuple = "key" in inspect.signature(_orig_sgm).parameters

        def _fast_sgm(x: torch.Tensor, gate: torch.Tensor, scale: Optional[torch.Tensor] = None, key=None):
            if (
                scale is None
                and key is None
                and x.is_cuda
                and x.dtype == torch.bfloat16
                and gate.dtype == torch.bfloat16
                and x.ndim == 2
                and x.shape == gate.shape
                and x.shape[1] == 6144
                and _tok_ok(x.shape[0])
                and x.is_contiguous()
                and gate.stride(-1) == 1
            ):
                _record_stat("attn_sigmoid_gate")
                out = _op_sigmoid_gate(x, gate, gate.stride(0))
                return (out, None) if _sgm_returns_tuple else out
            if _sgm_returns_tuple:
                return _orig_sgm(x, gate, scale=scale, key=key)
            return _orig_sgm(x, gate, scale=scale)

        vllm_sgm.fused_sigmoid_gate_mul = _fast_sgm
        if hasattr(vllm_qnext, "fused_sigmoid_gate_mul"):
            vllm_qnext.fused_sigmoid_gate_mul = _fast_sgm
        patched["fused_sigmoid_gate_mul"] = True
    except Exception:
        patched["fused_sigmoid_gate_mul"] = False

    # 4b. Full-Attention Target 1 (`qkv_mrope_kvcache`) & Target 2 (`Adaptive Best` GQA decode)
    if use_fused_qkv_kvcache and full_attn_mode.strip().lower() not in ("off", "0", "false"):
        try:
            from vllm.model_executor.models import qwen3_next as vllm_qnext
            from vllm.v1.attention.backends import flash_attn as vllm_fa_mod
            try:
                from vllm.model_executor.layers.attention.attention import get_attention_context as _get_attn_ctx
            except Exception:
                from vllm.attention.layer import get_attention_context as _get_attn_ctx
            try:
                from vllm.config import get_current_vllm_config_or_none as _get_vcfg
            except Exception:
                def _get_vcfg():
                    return None
            try:
                from vllm.model_executor.layers.fusion.quant_activation import get_input_quant_key as _get_oqkey
            except Exception:
                def _get_oqkey(layer):
                    return getattr(layer, "quant_config", None)

            if hasattr(vllm_fa_mod, "FlashAttentionImpl") and hasattr(
                vllm_fa_mod.FlashAttentionImpl, "do_kv_cache_update"
            ) and not getattr(vllm_fa_mod.FlashAttentionImpl, "_theoric_kv_bypass_patched", False):
                _orig_do_kv = vllm_fa_mod.FlashAttentionImpl.do_kv_cache_update

                def _bypassable_do_kv(self, layer, key, value, kv_cache, slot_mapping):
                    if _SKIP_VLLM_KV_CACHE_UPDATE:
                        return None
                    return _orig_do_kv(self, layer, key, value, kv_cache, slot_mapping)

                vllm_fa_mod.FlashAttentionImpl.do_kv_cache_update = _bypassable_do_kv
                vllm_fa_mod.FlashAttentionImpl._theoric_kv_bypass_patched = True

            if hasattr(vllm_fa_mod, "reshape_and_cache_flash") and not getattr(
                vllm_fa_mod, "_theoric_rcf_bypass_patched", False
            ):
                _orig_fa_rcf = vllm_fa_mod.reshape_and_cache_flash

                def _bypassable_rcf(*args, **kwargs):
                    if _SKIP_VLLM_KV_CACHE_UPDATE:
                        return None
                    return _orig_fa_rcf(*args, **kwargs)

                vllm_fa_mod.reshape_and_cache_flash = _bypassable_rcf
                vllm_fa_mod._theoric_rcf_bypass_patched = True

            try:
                from vllm.v1.attention.backends import flashinfer as vllm_fi_mod
                if hasattr(vllm_fi_mod, "FlashInferImpl") and hasattr(
                    vllm_fi_mod.FlashInferImpl, "do_kv_cache_update"
                ) and not getattr(vllm_fi_mod.FlashInferImpl, "_theoric_kv_bypass_patched", False):
                    _orig_fi_do_kv = vllm_fi_mod.FlashInferImpl.do_kv_cache_update

                    def _bypassable_fi_do_kv(self, layer, key, value, kv_cache, slot_mapping):
                        if _SKIP_VLLM_KV_CACHE_UPDATE:
                            return None
                        return _orig_fi_do_kv(self, layer, key, value, kv_cache, slot_mapping)

                    vllm_fi_mod.FlashInferImpl.do_kv_cache_update = _bypassable_fi_do_kv
                    vllm_fi_mod.FlashInferImpl._theoric_kv_bypass_patched = True
            except Exception:
                pass

            if hasattr(vllm_qnext, "Qwen3NextAttention") and not getattr(
                vllm_qnext.Qwen3NextAttention, "_theoric_full_attn_patched", False
            ):
                _orig_qnext_attn_fwd = vllm_qnext.Qwen3NextAttention.forward

                def _fast_qnext_attn_fwd(self, positions: torch.Tensor, hidden_states):
                    global _SKIP_VLLM_KV_CACHE_UPDATE
                    if (
                        isinstance(hidden_states, torch.Tensor)
                        and hidden_states.is_cuda
                        and hidden_states.dtype == torch.bfloat16
                        and hidden_states.dim() == 2
                        and _tok_ok(hidden_states.size(0))
                        and not torch.compiler.is_compiling()
                        and getattr(self, "use_fused_qk_norm_rope_gate", False)
                        and getattr(getattr(self.attn, "impl", None), "_theoric_kv_bypass_patched", False)
                        and self.num_heads == 24
                        and self.num_kv_heads == 4
                        and self.head_dim == 256
                        and getattr(self.rotary_emb, "rotary_dim", 0) == 64
                        and self.q_norm.weight.dtype == torch.bfloat16
                        and self.k_norm.weight.dtype == torch.bfloat16
                        and getattr(self.attn, "kv_cache_dtype", "auto") in ("auto", "bfloat16")
                        and getattr(self.attn, "kv_sharing_target_layer_name", None) is None
                        and getattr(self.attn, "query_quant", None) is None
                        and _get_oqkey(self.o_proj) is None
                        and positions.dtype in (torch.int32, torch.int64)
                        and (
                            positions.ndim == 1
                            or (
                                positions.ndim == 2
                                and positions.shape[0] == 3
                                and tuple(getattr(self.rotary_emb, "mrope_section", (11, 11, 10)) or (11, 11, 10))
                                == (11, 11, 10)
                            )
                        )
                    ):
                        try:
                            ctx_res = _get_attn_ctx(self.attn.layer_name)
                            if len(ctx_res) == 4:
                                attn_meta, _alayer, kv_cache, slot_mapping = ctx_res
                            else:
                                attn_meta, _alayer, kv_cache = ctx_res[:3]
                                slot_mapping = None
                            if slot_mapping is None and attn_meta is not None:
                                slot_mapping = getattr(attn_meta, "slot_mapping", None)
                        except Exception:
                            attn_meta, kv_cache, slot_mapping = None, None, None
                        kv_pair = (
                            _resolve_vllm_kv_cache_4d(kv_cache)
                            if (attn_meta is not None and slot_mapping is not None and kv_cache is not None)
                            else None
                        )
                        num_toks = hidden_states.size(0)
                        n_act = int(getattr(attn_meta, "num_actual_tokens", num_toks)) if attn_meta is not None else 0
                        is_pure_decode = (
                            attn_meta is not None and getattr(attn_meta, "max_query_len", 2) == 1
                        )
                        if (
                            kv_pair is not None
                            and 0 < n_act <= num_toks
                            and slot_mapping.dtype in (torch.int32, torch.int64)
                            and slot_mapping.is_contiguous()
                            and slot_mapping.numel() >= n_act
                            and (is_pure_decode or enable_prefill)
                        ):
                            key_cache, value_cache = kv_pair
                            qkv, _ = self.qkv_proj(hidden_states)
                            if isinstance(qkv, torch.Tensor) and qkv.dtype == torch.bfloat16 and qkv.stride(-1) == 1:
                                q_gate = qkv[:, :12288]
                                k_in = qkv[:, 12288:13312]
                                v_in = qkv[:, 13312:14336]
                                pos_use = (
                                    positions[0]
                                    if (positions.ndim == 2 and not getattr(self.rotary_emb, "mrope_section", None))
                                    else positions
                                )
                                pos_arg = pos_use if pos_use.stride(-1) == 1 else pos_use.contiguous()
                                _record_stat("qkv_rmsnorm_mrope_kvcache")
                                if is_pure_decode:
                                    q_out, gate_out = _op_qkv_mrope_kvcache_flex(
                                        q_gate,
                                        k_in,
                                        v_in,
                                        self.q_norm.weight,
                                        self.k_norm.weight,
                                        self.rotary_emb.cos_sin_cache,
                                        pos_arg,
                                        key_cache,
                                        value_cache,
                                        slot_mapping,
                                        float(self.q_norm.variance_epsilon),
                                    )
                                    k_for_attn = v_in
                                else:
                                    q_out, k_out, gate_out = _op_qkv_mrope_kvcache_prefill_flex(
                                        q_gate,
                                        k_in,
                                        v_in,
                                        self.q_norm.weight,
                                        self.k_norm.weight,
                                        self.rotary_emb.cos_sin_cache,
                                        pos_arg,
                                        key_cache,
                                        value_cache,
                                        slot_mapping,
                                        float(self.q_norm.variance_epsilon),
                                    )
                                    k_for_attn = k_out

                                seq_lens = getattr(attn_meta, "seq_lens", None)
                                block_table = getattr(attn_meta, "block_table", None)
                                can_custom_gqa = (
                                    is_pure_decode
                                    and getattr(attn_meta, "causal", True) is True
                                    and getattr(self.attn, "sliding_window", None) is None
                                    and getattr(self.attn.impl, "dcp_world_size", 1) == 1
                                    and getattr(self.attn.impl, "alibi_slopes", None) is None
                                    and getattr(self.attn.impl, "sinks", None) is None
                                    and not getattr(self.attn.impl, "logits_soft_cap", 0)
                                    and isinstance(seq_lens, torch.Tensor)
                                    and seq_lens.dtype == torch.int32
                                    and seq_lens.is_contiguous()
                                    and seq_lens.shape[0] >= n_act
                                    and isinstance(block_table, torch.Tensor)
                                    and block_table.dtype == torch.int32
                                    and block_table.stride(-1) == 1
                                    and block_table.shape[0] >= n_act
                                )
                                use_custom_gqa = False
                                l_bound = int(getattr(attn_meta, "max_seq_len", 4096))
                                if can_custom_gqa:
                                    if torch.cuda.is_current_stream_capturing():
                                        vcfg = _get_vcfg()
                                        l_bound = int(
                                            getattr(getattr(vcfg, "model_config", None), "max_model_len", 32768)
                                        )
                                    use_custom_gqa = should_use_custom_gqa_decode(n_act, l_bound, full_attn_mode)

                                if use_custom_gqa:
                                    _record_stat("paged_gqa_decode_gated")
                                    attn_output = torch.empty(
                                        (num_toks, 6144), dtype=torch.bfloat16, device=q_out.device
                                    )
                                    ns = select_gqa_num_splits(n_act, l_bound)
                                    _op_paged_gqa_decode(
                                        q_out[:n_act],
                                        key_cache,
                                        value_cache,
                                        block_table[:n_act],
                                        seq_lens[:n_act],
                                        gate_out[:n_act],
                                        attn_output[:n_act],
                                        ns,
                                        float(self.scaling),
                                    )
                                else:
                                    _SKIP_VLLM_KV_CACHE_UPDATE = True
                                    try:
                                        attn_output = self.attn(q_out, k_for_attn, v_in)
                                    finally:
                                        _SKIP_VLLM_KV_CACHE_UPDATE = False
                                    _record_stat("attn_sigmoid_gate")
                                    _op_sigmoid_gate_inplace(attn_output, gate_out, gate_out.stride(0))

                                output, _ = self.o_proj(attn_output)
                                return output

                    return _orig_qnext_attn_fwd(self, positions, hidden_states)

                vllm_qnext.Qwen3NextAttention.forward = _fast_qnext_attn_fwd
                vllm_qnext.Qwen3NextAttention._theoric_full_attn_patched = True
                patched["qkv_mrope_kvcache_full_attn"] = True
        except Exception:
            patched["qkv_mrope_kvcache_full_attn"] = False

    # 5. Causal Conv1d Decode Update (D = 10240, K = 4, SiLU; supports SD & DS conv_state!)
    try:
        from vllm.model_executor.layers.mamba.ops import causal_conv1d as vllm_cc1d
        from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as vllm_gdn

        _orig_cc1d_update = vllm_cc1d.causal_conv1d_update

        def _fast_cc1d_update(
            x: torch.Tensor,
            conv_state: torch.Tensor,
            weight: torch.Tensor,
            bias: Optional[torch.Tensor] = None,
            activation: Optional[str] = None,
            cache_seqlens: Optional[torch.Tensor] = None,
            conv_state_indices: Optional[torch.Tensor] = None,
            num_accepted_tokens: Optional[torch.Tensor] = None,
            query_start_loc: Optional[torch.Tensor] = None,
            max_query_len: int = -1,
            pad_slot_id: int = -1,
            block_idx_first_scheduled_token: Optional[torch.Tensor] = None,
            block_idx_last_scheduled_token: Optional[torch.Tensor] = None,
            initial_state_idx: Optional[torch.Tensor] = None,
            validate_data: bool = False,
            out: Optional[torch.Tensor] = None,
            **kwargs,
        ):
            null_block_id = kwargs.get("null_block_id", 0)
            min_slot = 1 if (null_block_id == 0) else 0
            resolved = _resolve_conv_state_strides(conv_state) if (
                bias is None
                and activation in ("silu", "swish", True)
                and cache_seqlens is None
                and num_accepted_tokens is None
                and query_start_loc is None
                and block_idx_first_scheduled_token is None
                and conv_state_indices is not None
                and x.is_cuda
                and x.dtype == torch.bfloat16
                and x.dim() == 2
                and x.size(1) == 10240
                and 0 < x.size(0) <= max_decode_tokens
                and x.stride(-1) == 1
                and weight.shape == (10240, 4)
                and weight.dtype == torch.bfloat16
                and weight.is_contiguous()
            ) else None

            if resolved is not None:
                cs_base, dim_s, tap_s = resolved
                out_t = x if out is None else out
                if out_t.stride(-1) == 1:
                    _record_stat("causal_conv1d")
                    slots_i32 = (
                        conv_state_indices
                        if conv_state_indices.dtype == torch.int32 and conv_state_indices.is_contiguous()
                        else conv_state_indices.to(torch.int32).contiguous()
                    )
                    _op_conv1d_flex(x, weight, cs_base, slots_i32, out_t, dim_s, tap_s, min_slot)
                    return out_t

            return _orig_cc1d_update(
                x, conv_state, weight, bias, activation,
                cache_seqlens=cache_seqlens,
                conv_state_indices=conv_state_indices,
                num_accepted_tokens=num_accepted_tokens,
                query_start_loc=query_start_loc,
                max_query_len=max_query_len,
                pad_slot_id=pad_slot_id,
                block_idx_first_scheduled_token=block_idx_first_scheduled_token,
                block_idx_last_scheduled_token=block_idx_last_scheduled_token,
                initial_state_idx=initial_state_idx,
                validate_data=validate_data,
                out=out,
                **kwargs,
            )

        vllm_cc1d.causal_conv1d_update = _fast_cc1d_update
        vllm_gdn.causal_conv1d_update = _fast_cc1d_update
        patched["causal_conv1d_update"] = True

        # 5b. Prefill Causal Conv1d (`causal_conv1d_fn`), `gdn_prefill_conv`, and `fused_post_conv_prep`
        if enable_prefill:
            if hasattr(vllm_cc1d, "causal_conv1d_fn"):
                _orig_vllm_cc1d_fn = vllm_cc1d.causal_conv1d_fn

                def _fast_vllm_cc1d_fn(
                    x: torch.Tensor,
                    weight: torch.Tensor,
                    bias: Optional[torch.Tensor],
                    conv_states: torch.Tensor,
                    query_start_loc: torch.Tensor,
                    cache_indices: Optional[torch.Tensor] = None,
                    has_initial_state: Optional[torch.Tensor] = None,
                    activation: Optional[str | bool] = "silu",
                    pad_slot_id: int = -1,
                    null_block_id: int = 0,
                    metadata=None,
                    validate_data: bool = False,
                ):
                    act_ok = activation in (None, "silu", "swish", True, False)
                    resolved = (
                        _resolve_conv_state_strides(conv_states)
                        if (
                            conv_states is not None
                            and bias is None
                            and act_ok
                            and query_start_loc is not None
                            and x.is_cuda
                            and x.dtype == torch.bfloat16
                            and x.dim() == 2
                            and x.size(0) == 10240
                            and x.size(1) > 0
                            and x.stride(0) == 1
                            and weight.shape == (10240, 4)
                            and weight.dtype == torch.bfloat16
                            and weight.is_contiguous()
                            and query_start_loc.dtype in (torch.int32, torch.int64)
                            and ((x.size(1) + 7) // 8 + max(1, query_start_loc.numel() - 1)) <= 65535
                            and (cache_indices is None or cache_indices.dtype in (torch.int32, torch.int64))
                            and (
                                has_initial_state is None
                                or has_initial_state.dtype in (torch.bool, torch.uint8, torch.int32, torch.int64)
                            )
                        )
                        else None
                    )
                    if resolved is not None:
                        cs_base, dim_s, tap_s = resolved
                        x_row = x.transpose(0, 1)
                        qsl = query_start_loc if query_start_loc.is_contiguous() else query_start_loc.contiguous()
                        ci = (
                            None
                            if cache_indices is None
                            else (cache_indices if cache_indices.is_contiguous() else cache_indices.contiguous())
                        )
                        hi = (
                            None
                            if has_initial_state is None
                            else (
                                has_initial_state
                                if has_initial_state.is_contiguous()
                                else has_initial_state.contiguous()
                            )
                        )
                        do_silu = activation in ("silu", "swish", True)
                        _record_stat("causal_conv1d_prefill")
                        out_row = _op_conv1d_prefill_flex(
                            x_row, weight, cs_base, qsl, ci, hi,
                            dim_s, tap_s, int(pad_slot_id), int(null_block_id), bool(do_silu)
                        )
                        return out_row.transpose(0, 1)
                    return _orig_vllm_cc1d_fn(
                        x, weight, bias, conv_states, query_start_loc,
                        cache_indices=cache_indices,
                        has_initial_state=has_initial_state,
                        activation=activation,
                        pad_slot_id=pad_slot_id,
                        null_block_id=null_block_id,
                        metadata=metadata,
                        validate_data=validate_data,
                    )

                vllm_cc1d.causal_conv1d_fn = _fast_vllm_cc1d_fn
                if hasattr(vllm_gdn, "causal_conv1d_fn"):
                    vllm_gdn.causal_conv1d_fn = _fast_vllm_cc1d_fn
                patched["causal_conv1d_fn"] = True

            try:
                from vllm.model_executor.layers.mamba.ops import gdn_prefill_conv as vllm_gpc

                _orig_gpc_sup = vllm_gpc.gdn_prefill_conv_supported
                _orig_gpc_fn = vllm_gpc.gdn_prefill_conv

                def _fast_gpc_supported(
                    x: torch.Tensor,
                    weight: torch.Tensor,
                    conv_states: torch.Tensor,
                    head_k_dim: int,
                    head_v_dim: int,
                ) -> bool:
                    if (
                        x.is_cuda
                        and x.dim() == 2
                        and x.size(1) == 10240
                        and x.stride(1) == 1
                        and x.dtype == torch.bfloat16
                        and weight.dtype == torch.bfloat16
                        and weight.shape == (10240, 4)
                        and weight.is_contiguous()
                        and head_k_dim == 128
                        and head_v_dim == 128
                        and _resolve_conv_state_strides(conv_states) is not None
                    ):
                        return True
                    return _orig_gpc_sup(x, weight, conv_states, head_k_dim, head_v_dim)

                def _fast_gpc_fn(
                    x: torch.Tensor,
                    weight: torch.Tensor,
                    conv_states: torch.Tensor,
                    query_start_loc: torch.Tensor,
                    cache_indices: torch.Tensor,
                    has_initial_state: torch.Tensor,
                    a: torch.Tensor,
                    b: torch.Tensor,
                    A_log: torch.Tensor,
                    dt_bias: torch.Tensor,
                    num_k_heads: int,
                    head_dim: int,
                    output_g_exp: bool = False,
                    beta_scale: float = 1.0,
                    null_block_id: Optional[int] = 0,
                ):
                    resolved = _resolve_conv_state_strides(conv_states) if (
                        num_k_heads == 16
                        and head_dim == 128
                        and x.is_cuda
                        and x.dim() == 2
                        and x.size(1) == 10240
                        and x.stride(1) == 1
                        and x.dtype == torch.bfloat16
                        and weight.dtype == torch.bfloat16
                        and weight.shape == (10240, 4)
                        and weight.is_contiguous()
                        and a.dtype == torch.bfloat16
                        and b.dtype == torch.bfloat16
                        and a.shape == (x.size(0), 48)
                        and b.shape == (x.size(0), 48)
                        and a.stride(1) == 1
                        and b.stride(1) == 1
                        and A_log.dtype == torch.float32
                        and A_log.numel() == 48
                        and dt_bias.dtype in (torch.bfloat16, torch.float32)
                        and dt_bias.numel() == 48
                        and query_start_loc.dtype in (torch.int32, torch.int64)
                        and ((x.size(0) + 7) // 8 + max(1, query_start_loc.numel() - 1)) <= 65535
                    ) else None
                    if resolved is not None:
                        # Zero-regret silicon crossover (`prefill_h200_b200_quickstart.json`):
                        # - When stock `_orig_gpc_sup` is False (e.g. SD-transposed conv_states or unaligned view,
                        #   where stock vLLM falls back to 2 Triton kernels), our 2->1 fused kernel wins 1.6x-7.2x across ALL N.
                        # - When stock `_orig_gpc_sup` is True (DS contiguous), our kernel wins 1.32x inside CUDA graphs
                        #   at N <= 256, while stock `torch.ops._C.gdn_prefill_conv` avoids Python custom_op dispatch overhead at N > 256.
                        stock_ok = _orig_gpc_sup(x, weight, conv_states, 128, 128)
                        if (not stock_ok) or (x.size(0) <= 256 and torch.cuda.is_current_stream_capturing()):
                            cs_base, dim_s, tap_s = resolved
                            qsl = query_start_loc if query_start_loc.is_contiguous() else query_start_loc.contiguous()
                            ci = (
                                None
                                if cache_indices is None
                                else (cache_indices if cache_indices.is_contiguous() else cache_indices.contiguous())
                            )
                            hi = (
                                None
                                if has_initial_state is None
                                else (
                                    has_initial_state
                                    if has_initial_state.is_contiguous()
                                    else has_initial_state.contiguous()
                                )
                            )
                            nb_id = -1 if null_block_id is None else int(null_block_id)
                            _record_stat("gdn_prefill_fused_conv_prep")
                            return _op_gdn_prefill_fused_conv_prep(
                                x, weight, cs_base, qsl, ci, hi, a, b, A_log, dt_bias,
                                dim_s, tap_s, bool(output_g_exp), float(beta_scale), -1, nb_id
                            )
                    return _orig_gpc_fn(
                        x, weight, conv_states, query_start_loc, cache_indices, has_initial_state,
                        a, b, A_log, dt_bias, num_k_heads, head_dim,
                        output_g_exp=output_g_exp, beta_scale=beta_scale, null_block_id=null_block_id,
                    )

                vllm_gpc.gdn_prefill_conv_supported = _fast_gpc_supported
                vllm_gpc.gdn_prefill_conv = _fast_gpc_fn
                if hasattr(vllm_gdn, "gdn_prefill_conv_supported"):
                    vllm_gdn.gdn_prefill_conv_supported = _fast_gpc_supported
                if hasattr(vllm_gdn, "gdn_prefill_conv"):
                    vllm_gdn.gdn_prefill_conv = _fast_gpc_fn
                patched["gdn_prefill_conv"] = True
            except Exception:
                patched["gdn_prefill_conv"] = False

            try:
                _orig_fpcp = getattr(vllm_gdn, "fused_post_conv_prep", None)
                if _orig_fpcp is not None and not getattr(_orig_fpcp, "_theoric_patched", False):
                    def _fast_fpcp(
                        conv_output: torch.Tensor,
                        a: torch.Tensor,
                        b: torch.Tensor,
                        A_log: torch.Tensor,
                        dt_bias: torch.Tensor,
                        num_k_heads: int,
                        head_k_dim: int,
                        head_v_dim: int,
                        apply_l2norm: bool = True,
                        output_g_exp: bool = False,
                        beta_scale: float = 1.0,
                    ):
                        if (
                            num_k_heads == 16
                            and head_k_dim == 128
                            and head_v_dim == 128
                            and conv_output.is_cuda
                            and conv_output.dtype == torch.bfloat16
                            and conv_output.dim() == 2
                            and conv_output.size(1) == 10240
                            and conv_output.stride(1) == 1
                            and ((conv_output.size(0) + 7) // 8) <= 65535
                            and a.dtype == torch.bfloat16
                            and b.dtype == torch.bfloat16
                            and a.shape == (conv_output.size(0), 48)
                            and b.shape == (conv_output.size(0), 48)
                            and a.stride(1) == 1
                            and b.stride(1) == 1
                            and A_log.dtype == torch.float32
                            and A_log.numel() == 48
                            and dt_bias.dtype in (torch.bfloat16, torch.float32)
                            and dt_bias.numel() == 48
                        ):
                            _record_stat("gdn_prefill_post_conv_prep")
                            return _op_gdn_prefill_post_conv_prep(
                                conv_output, a, b, A_log, dt_bias,
                                bool(apply_l2norm), bool(output_g_exp), float(beta_scale)
                            )
                        return _orig_fpcp(
                            conv_output=conv_output, a=a, b=b, A_log=A_log, dt_bias=dt_bias,
                            num_k_heads=num_k_heads, head_k_dim=head_k_dim, head_v_dim=head_v_dim,
                            apply_l2norm=apply_l2norm, output_g_exp=output_g_exp, beta_scale=beta_scale,
                        )

                    _fast_fpcp._theoric_patched = True
                    vllm_gdn.fused_post_conv_prep = _fast_fpcp
                    fpcp_mod = sys.modules.get(_orig_fpcp.__module__)
                    if fpcp_mod is not None and hasattr(fpcp_mod, "fused_post_conv_prep"):
                        fpcp_mod.fused_post_conv_prep = _fast_fpcp
                    patched["fused_post_conv_prep"] = True
            except Exception:
                patched["fused_post_conv_prep"] = False
    except Exception:
        patched["causal_conv1d_update"] = False

    # 6. GDN Output RMSNormGated + SiLU (standalone fallback when unfused)
    try:
        from vllm.models.qwen3_5.common import fused_gdn_gated_norm as vllm_fggn
        from vllm.models.qwen3_5.nvidia import model as vllm_nv_q35

        _orig_fggn = vllm_fggn.fused_gdn_gated_rms_norm

        def _fast_fggn(
            x: torch.Tensor,
            z: torch.Tensor,
            weight: torch.Tensor,
            out: torch.Tensor,
            eps: float,
            num_v_heads: int,
            head_v_dim: int,
            norm_before_gate: bool,
            activation: str,
            scale: Optional[torch.Tensor] = None,
        ) -> None:
            if (
                scale is None
                and norm_before_gate
                and activation in ("swish", "silu")
                and num_v_heads == 48
                and head_v_dim == 128
                and x.is_cuda
                and x.dtype == torch.bfloat16
                and z.dtype == torch.bfloat16
                and weight.dtype == torch.bfloat16
                and out.dtype == torch.bfloat16
                and _tok_ok(x.shape[0])
                and x.numel() == x.shape[0] * 6144
                and out.numel() == x.numel()
                and z.numel() == x.numel()
                and x.is_contiguous()
                and out.is_contiguous()
                and z.stride(-1) == 1
            ):
                _record_stat("rmsnorm_gated_silu")
                z_arg = z.view(-1, 6144) if z.is_contiguous() else z
                _op_rmsnorm_gated_inplace(x, weight, z_arg, out, float(eps))
                return
            return _orig_fggn(
                x, z, weight, out, eps, num_v_heads, head_v_dim, norm_before_gate, activation, scale=scale
            )

        vllm_fggn.fused_gdn_gated_rms_norm = _fast_fggn
        if hasattr(vllm_nv_q35, "fused_gdn_gated_rms_norm"):
            vllm_nv_q35.fused_gdn_gated_rms_norm = _fast_fggn
        patched["fused_gdn_gated_rms_norm"] = True
    except Exception:
        patched["fused_gdn_gated_rms_norm"] = False

    try:
        from vllm.model_executor.models import qwen3_5 as vllm_me_q35
        if hasattr(vllm_me_q35, "Qwen3_5RMSNorm"):
            _patch_rmsnorm_cls(vllm_me_q35.Qwen3_5RMSNorm, "model_executor.Qwen3_5RMSNorm")
        if hasattr(vllm_me_q35, "Qwen3_5RMSNormGated") and not getattr(
            vllm_me_q35.Qwen3_5RMSNormGated, "_theoric_qwen38_patched", False
        ):
            _orig_me_rng = vllm_me_q35.Qwen3_5RMSNormGated.forward

            def _fast_me_rng(self, x: torch.Tensor, z: torch.Tensor):
                if (
                    x.is_cuda
                    and x.dtype == torch.bfloat16
                    and z.dtype == torch.bfloat16
                    and x.shape[-1] == 128
                    and x.numel() % (48 * 128) == 0
                    and _tok_ok(x.numel() // (48 * 128))
                    and x.is_contiguous()
                    and z.stride(-1) == 1
                ):
                    _record_stat("rmsnorm_gated_silu")
                    eps = float(getattr(self, "variance_epsilon", getattr(self, "eps", 1e-6)))
                    out = torch.empty_like(x)
                    z_2d = z.view(-1, 6144) if z.is_contiguous() else z
                    _op_rmsnorm_gated_inplace(x, self.weight, z_2d, out, eps)
                    return out
                return _orig_me_rng(self, x, z)

            vllm_me_q35.Qwen3_5RMSNormGated.forward = _fast_me_rng
            vllm_me_q35.Qwen3_5RMSNormGated._theoric_qwen38_patched = True
            patched["Qwen3_5RMSNormGated"] = True
    except Exception:
        pass

    # 7. Gated DeltaNet Packed Decode & Optional 4-into-1 Fused Super-Kernel
    try:
        from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as vllm_gdn

        _orig_packed_decode = vllm_gdn.fused_recurrent_gated_delta_rule_packed_decode

        def _fast_packed_decode(
            mixed_qkv: torch.Tensor,
            a: torch.Tensor,
            b: torch.Tensor,
            A_log: torch.Tensor,
            dt_bias: torch.Tensor,
            scale: float,
            initial_state: torch.Tensor,
            out: torch.Tensor,
            ssm_state_indices: torch.Tensor,
            use_qk_l2norm_in_kernel: bool = True,
            **kwargs,
        ):
            if (
                use_qk_l2norm_in_kernel
                and not kwargs
                and mixed_qkv.is_cuda
                and mixed_qkv.dtype == torch.bfloat16
                and a.dtype == torch.bfloat16
                and b.dtype == torch.bfloat16
                and A_log.dtype == torch.float32
                and dt_bias.dtype == torch.bfloat16
                and initial_state.dtype == torch.float32
                and out.dtype == torch.bfloat16
                and 0 < mixed_qkv.shape[0] <= max_decode_tokens
                and mixed_qkv.stride(-1) == 1
                and a.shape[-1] == 48
                and b.shape[-1] == 48
                and a.stride(-1) == 1
                and b.stride(-1) == 1
                and initial_state.shape[1:] == (48, 128, 128)
                and initial_state[0].is_contiguous()
                and out.is_contiguous()
                and out.numel() == mixed_qkv.shape[0] * 48 * 128
            ):
                _record_stat("gated_delta_rule")
                slots_i32 = (
                    ssm_state_indices
                    if ssm_state_indices.dtype == torch.int32 and ssm_state_indices.is_contiguous()
                    else ssm_state_indices.to(torch.int32).contiguous()
                )
                _op_gdn_flex(
                    mixed_qkv, a, b, A_log, dt_bias, out.view(-1, 48, 128),
                    initial_state, slots_i32, 1, float(scale)
                )
                return out
            return _orig_packed_decode(
                mixed_qkv=mixed_qkv, a=a, b=b, A_log=A_log, dt_bias=dt_bias,
                scale=scale, initial_state=initial_state, out=out,
                ssm_state_indices=ssm_state_indices,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, **kwargs,
            )

        vllm_gdn.fused_recurrent_gated_delta_rule_packed_decode = _fast_packed_decode
        patched["gated_delta_rule_packed_decode"] = True

        # Optional 4-into-1 Super-Kernel fusion in QwenGatedDeltaNetAttention.forward_cuda
        if use_fused_gdn_superkernel and not getattr(
            vllm_gdn.QwenGatedDeltaNetAttention, "_theoric_superkernel_patched", False
        ):
            from vllm.forward_context import get_forward_context
            try:
                from vllm.model_executor.layers.fusion.quant_activation import get_input_quant_key as _get_qkey
            except Exception:
                def _get_qkey(layer):
                    return getattr(layer, "quant_config", None)

            _orig_gdn_fwd_cuda = vllm_gdn.QwenGatedDeltaNetAttention.forward_cuda

            def _fast_gdn_fwd_cuda(self, hidden_states: torch.Tensor, qkvz_input=None) -> torch.Tensor:
                if (
                    enable_gemm
                    and not getattr(self, "_theoric_merged_in_proj_done", False)
                    and hidden_states.is_cuda
                    and not torch.compiler.is_compiling()
                    and not torch.cuda.is_current_stream_capturing()
                ):
                    self._theoric_merged_in_proj_done = True
                    self._theoric_merged_in_proj_w = None
                    try:
                        if (
                            self.tp_size == 1
                            and not self.gqa_interleaved_layout
                            and _get_qkey(self.in_proj_qkvz) is None
                            and _get_qkey(self.in_proj_ba) is None
                            and getattr(self.in_proj_qkvz, "bias", None) is None
                            and getattr(self.in_proj_ba, "bias", None) is None
                        ):
                            w_qkvz = getattr(self.in_proj_qkvz, "weight", None)
                            w_ba = getattr(self.in_proj_ba, "weight", None)
                            if (
                                isinstance(w_qkvz, torch.Tensor)
                                and isinstance(w_ba, torch.Tensor)
                                and w_qkvz.shape == (16384, 5120)
                                and w_ba.shape == (96, 5120)
                                and w_qkvz.dtype == torch.bfloat16
                                and w_ba.dtype == torch.bfloat16
                            ):
                                w_merged = torch.empty((16480, 5120), dtype=torch.bfloat16, device=w_qkvz.device)
                                w_merged[:16384].copy_(w_qkvz.data)
                                w_merged[16384:].copy_(w_ba.data)
                                w_qkvz.data = w_merged[:16384]
                                w_ba.data = w_merged[16384:]
                                self._theoric_merged_in_proj_w = w_merged
                                _, _, ws_lt = _get_gemm_workspace(w_merged.device)
                                get_ext().prewarm_cublaslt_shape(w_merged, ws_lt)
                    except Exception:
                        self._theoric_merged_in_proj_w = None

                num_tokens = hidden_states.size(0)
                if (
                    0 < num_tokens <= max_decode_tokens
                    and hidden_states.is_cuda
                    and hidden_states.dtype == torch.bfloat16
                    and qkvz_input is None
                    and not self.gqa_interleaved_layout
                    and not getattr(self, "use_replayssm", False)
                    and self.tp_size == 1
                    and self.key_dim == 2048
                    and self.value_dim == 6144
                    and self.num_v_heads == 48
                    and self.head_v_dim == 128
                    and self.conv1d.bias is None
                    and self.norm.weight.dtype == torch.bfloat16
                    and _get_qkey(self.out_proj) is None
                ):
                    fwd_ctx = get_forward_context()
                    meta_dict = fwd_ctx.attn_metadata
                    attn_meta = meta_dict.get(self.prefix) if isinstance(meta_dict, dict) else None
                    if (
                        attn_meta is not None
                        and getattr(attn_meta, "num_prefills", 1) == 0
                        and getattr(attn_meta, "num_decodes", 0) > 0
                        and getattr(attn_meta, "num_spec_decodes", 0) == 0
                        and getattr(attn_meta, "non_spec_state_indices_tensor", None) is not None
                        and self.kv_cache is not None
                        and len(self.kv_cache) >= 2
                        and self.kv_cache[1].dtype == torch.float32
                    ):
                        n_act = attn_meta.num_actual_tokens
                        if 0 < n_act <= num_tokens:
                            resolved = _resolve_conv_state_strides(self.kv_cache[0])
                            if resolved is not None:
                                w_merged = getattr(self, "_theoric_merged_in_proj_w", None) if enable_gemm else None
                                if w_merged is not None and hidden_states.is_contiguous():
                                    _record_stat("gdn_merged_in_proj")
                                    qkvz_ba = _op_theoric_linear(hidden_states, w_merged)
                                    mixed_qkvz = qkvz_ba[:, :16384]
                                    ba = qkvz_ba[:, 16384:]
                                else:
                                    qkvz_in = hidden_states if qkvz_input is None else qkvz_input
                                    ba_stream = getattr(self, "_ba_stream", None)
                                    if ba_stream is None:
                                        mixed_qkvz, _ = self.in_proj_qkvz(qkvz_in)
                                        ba, _ = self.in_proj_ba(hidden_states)
                                    else:
                                        start, done = self._ba_events
                                        max_ov = getattr(vllm_gdn, "_BA_PROJ_OVERLAP_MAX_TOKENS", 64)
                                        mixed_qkvz, (ba,) = vllm_gdn.execute_in_parallel(
                                            lambda: self.in_proj_qkvz(qkvz_in)[0],
                                            [lambda: self.in_proj_ba(hidden_states)[0]],
                                            start,
                                            [done],
                                            [ba_stream],
                                            enable=num_tokens <= max_ov
                                            and torch.cuda.is_current_stream_capturing(),
                                        )
                                cs_base, dim_s, tap_s = resolved
                                slots = attn_meta.non_spec_state_indices_tensor[:n_act]
                                slots_i32 = (
                                    slots
                                    if slots.dtype == torch.int32 and slots.is_contiguous()
                                    else slots.to(torch.int32).contiguous()
                                )
                                conv_w = self.conv1d.weight.view(10240, 4)
                                qkv_slice = mixed_qkvz[:n_act, :10240]
                                z_slice = mixed_qkvz[:n_act, 10240:16384]
                                try:
                                    b_slice, a_slice = self.split_ba(ba[:n_act])
                                except RuntimeError:
                                    b_slice, a_slice = self.split_ba(ba[:n_act].contiguous())

                                _record_stat("causal_conv1d")
                                _op_conv1d_flex(
                                    qkv_slice, conv_w, cs_base, slots_i32, qkv_slice, dim_s, tap_s, 1
                                )

                                out2d = torch.empty(
                                    (num_tokens, 6144), dtype=torch.bfloat16, device=hidden_states.device
                                )
                                if n_act == 1:
                                    # Silicon-verified B=1 crossover (`h200_tier1_cupti.json`):
                                    # 8-tile GDN (384 CTAs across 132 SMs) + g6_b256 RMSNormGated (5.616 us)
                                    # beats 1-CTA/head 4->1 fusion (5.984 us, 48 CTAs = 36% SM util) while still
                                    # eliminating split_ba & zeros_5 via zero-copy strided views!
                                    gdn_tmp = torch.empty(
                                        (1, 48, 128), dtype=torch.bfloat16, device=hidden_states.device
                                    )
                                    _record_stat("gated_delta_rule")
                                    _op_gdn_flex(
                                        qkv_slice,
                                        a_slice,
                                        b_slice,
                                        self.A_log,
                                        self.dt_bias,
                                        gdn_tmp,
                                        self.kv_cache[1],
                                        slots_i32,
                                        1,
                                        float(self.head_k_dim**-0.5),
                                    )
                                    _record_stat("rmsnorm_gated_silu")
                                    _op_rmsnorm_gated_inplace(
                                        gdn_tmp,
                                        self.norm.weight,
                                        z_slice,
                                        out2d[:1].view(1, 48, 128),
                                        float(self.norm.eps),
                                    )
                                else:
                                    _record_stat("gdn_fused_superkernel")
                                    _op_gdn_fused_flex(
                                        qkv_slice,
                                        z_slice,
                                        b_slice,
                                        a_slice,
                                        self.A_log,
                                        self.dt_bias,
                                        self.norm.weight,
                                        out2d[:n_act].view(n_act, 48, 128),
                                        self.kv_cache[1],
                                        slots_i32,
                                        1,
                                        float(self.head_k_dim**-0.5),
                                        float(self.norm.eps),
                                    )
                                output, _ = self.out_proj(out2d)
                                return output
                return _orig_gdn_fwd_cuda(self, hidden_states, qkvz_input=qkvz_input)

            vllm_gdn.QwenGatedDeltaNetAttention.forward_cuda = _fast_gdn_fwd_cuda
            vllm_gdn.QwenGatedDeltaNetAttention._theoric_superkernel_patched = True
            patched["gdn_fused_superkernel"] = True
    except Exception:
        patched["gated_delta_rule_packed_decode"] = False

    # 8. Matrix-Streaming Decode Dispatch: Fused Qwen3NextMLP + UnquantizedLinearMethod + ParallelLMHead
    if enable_gemm:
        try:
            mlp_classes = []
            for mod_name, cls_name in (
                ("vllm.model_executor.models.qwen3_next", "Qwen3NextMLP"),
                ("vllm.models.qwen3_5.nvidia.model", "Qwen3NextMLP"),
                ("vllm.model_executor.models.qwen3_5", "Qwen3_5MLP"),
            ):
                try:
                    mod = __import__(mod_name, fromlist=[cls_name])
                    cls = getattr(mod, cls_name, None)
                    if cls is not None and cls not in mlp_classes:
                        mlp_classes.append(cls)
                except Exception:
                    pass

            for mlp_cls in mlp_classes:
                if getattr(mlp_cls, "_theoric_gemm_mlp_patched", False):
                    continue
                _orig_mlp_fwd = mlp_cls.forward

                def _make_fast_mlp(_orig):
                    def _fast_mlp_fwd(self, x: torch.Tensor, *args, **kwargs):
                        if (
                            not args
                            and (not kwargs or all(v is None for v in kwargs.values()))
                            and isinstance(x, torch.Tensor)
                            and x.is_cuda
                            and x.dtype == torch.bfloat16
                            and x.shape[-1] == 5120
                            and x.is_contiguous()
                        ):
                            gu_layer = getattr(self, "gate_up_proj", None)
                            dn_layer = getattr(self, "down_proj", None)
                            w_gu = getattr(gu_layer, "weight", None)
                            w_dn = getattr(dn_layer, "weight", None)
                            if (
                                isinstance(w_gu, torch.Tensor)
                                and isinstance(w_dn, torch.Tensor)
                                and w_gu.shape == (34816, 5120)
                                and w_dn.shape == (5120, 17408)
                                and w_gu.dtype == torch.bfloat16
                                and w_dn.dtype == torch.bfloat16
                                and w_gu.is_contiguous()
                                and w_dn.is_contiguous()
                                and getattr(gu_layer, "bias", None) is None
                                and getattr(dn_layer, "bias", None) is None
                                and getattr(dn_layer, "tp_size", 1) == 1
                                and type(getattr(gu_layer, "quant_method", None)).__name__ == "UnquantizedLinearMethod"
                                and type(getattr(dn_layer, "quant_method", None)).__name__ == "UnquantizedLinearMethod"
                            ):
                                _maybe_prewarm_shape_py(w_gu)
                                _maybe_prewarm_shape_py(w_dn)
                                if (x.numel() <= 32 * 5120) or torch.compiler.is_compiling():
                                    out_2d = _op_theoric_mlp(x.view(-1, 5120), w_gu, w_dn)
                                    return out_2d.view_as(x)
                        return _orig(self, x, *args, **kwargs)

                    return _fast_mlp_fwd

                mlp_cls.forward = _make_fast_mlp(_orig_mlp_fwd)
                mlp_cls._theoric_gemm_mlp_patched = True
            patched["Qwen3NextMLP_gemm"] = bool(mlp_classes)
        except Exception:
            patched["Qwen3NextMLP_gemm"] = False

        try:
            from vllm.model_executor.layers import linear as vllm_lin_mod

            lin_method_classes = []
            if hasattr(vllm_lin_mod, "UnquantizedLinearMethod"):
                lin_method_classes.append(vllm_lin_mod.UnquantizedLinearMethod)
            try:
                from vllm.model_executor.layers import vocab_parallel_embedding as vllm_vpe_mod
                emb_cls = getattr(vllm_vpe_mod, "UnquantizedEmbeddingMethod", None)
                if emb_cls is not None and "apply" in emb_cls.__dict__:
                    lin_method_classes.append(emb_cls)
            except Exception:
                pass

            for lm_cls in lin_method_classes:
                if getattr(lm_cls, "_theoric_gemm_lin_patched", False):
                    continue
                _orig_apply = lm_cls.apply

                def _make_fast_apply(_orig):
                    def _fast_lin_apply(self, layer: torch.nn.Module, x: torch.Tensor, bias: Optional[torch.Tensor] = None):
                        if (
                            bias is None
                            and isinstance(x, torch.Tensor)
                            and x.is_cuda
                            and x.dtype == torch.bfloat16
                            and x.is_contiguous()
                        ):
                            w = getattr(layer, "weight", None)
                            if (
                                isinstance(w, torch.Tensor)
                                and w.dtype == torch.bfloat16
                                and w.dim() == 2
                                and w.shape in _QWEN38_LINEAR_SHAPES
                                and x.shape[-1] == w.shape[1]
                                and w.is_contiguous()
                            ):
                                _maybe_prewarm_shape_py(w)
                                if (x.numel() <= 32 * w.shape[1]) or torch.compiler.is_compiling():
                                    out_2d = _op_theoric_linear(x.view(-1, w.shape[1]), w)
                                    return out_2d.view(*x.shape[:-1], w.shape[0])
                        return _orig(self, layer, x, bias)

                    return _fast_lin_apply

                lm_cls.apply = _make_fast_apply(_orig_apply)
                lm_cls._theoric_gemm_lin_patched = True
            patched["UnquantizedLinearMethod_gemm"] = bool(lin_method_classes)
        except Exception:
            patched["UnquantizedLinearMethod_gemm"] = False

    _LAST_PATCHED_MAP = dict(patched)
    return patched


# ---------------------------------------------------------------------------
# Drop-In SGLang Patch Installer (SGLang 0.5–1.0+ / main)
# ---------------------------------------------------------------------------

def install_sglang_qwen38_patch(
    max_decode_tokens: int = 64,
    use_fused_gdn_superkernel: bool = True,
    use_fused_qkv_kvcache: bool = True,
    full_attn_mode: Optional[str] = None,
    enable_prefill: Optional[bool] = None,
    enable_gemm: Optional[bool] = None,
    preload_ext: bool = True,
) -> dict[str, bool]:
    """Patch SGLang's Qwen3.5 / Qwen3.8-27B decode AND prefill operators in-process.

    Call inside SGLang's worker process (or via `THEORIC_QWEN38_PATCH=1` `.pth` hook).
    Safe for SGLang Decode CUDA Graphs (`PAD_SLOT_ID = -1`, valid slot `0`), merged `[N, 16480]`
    `in_proj`, `B=1` vs `B>=2` GDN decode crossover, Full-Attention `qkv_rmsnorm_mrope_kvcache`
    (`save_kv_cache=False`) + adaptive `paged_gqa_decode`, AND (when `enable_prefill=True`,
    default `THEORIC_QWEN38_PREFILL=1`) all non-cuBLAS prefill sub-workloads:
      - Uncapped `GemmaRMSNorm` (`129x/prefill`), `SiluAndMul` (`64x/prefill`),
        `fused_sigmoid_mul` (`16x/prefill`), and strided-3D-`z` `Qwen3_5RMSNormGated` (`48x/prefill`)
      - Prefill `qkv_rmsnorm_mrope_kvcache` (`16x/prefill`, `save_kv_cache=False`)
      - Zero-transpose strided `GDNAttnBackend._convolve_prefill` + `causal_conv1d_fn` (`48x/prefill`)
      - 48-head `fused_gdn_gating` (`48x/prefill`, 96x fewer CTAs vs stock Triton).
    """
    global _LAST_PATCHED_MAP
    if full_attn_mode is None:
        full_attn_mode = os.environ.get("THEORIC_QWEN38_FULL_ATTN", "auto")
    if enable_prefill is None:
        enable_prefill = os.environ.get("THEORIC_QWEN38_PREFILL", "1").strip().lower() not in (
            "0", "false", "off", "no"
        )
    if enable_gemm is None:
        enable_gemm = os.environ.get("THEORIC_QWEN38_GEMM", "1").strip().lower() not in (
            "0", "false", "off", "no"
        )
    os.environ.setdefault("THEORIC_QWEN38_PATCH", "sglang")
    patched: dict[str, bool] = {}
    if preload_ext and torch.cuda.is_available():
        get_ext()

    def _tok_ok(n_tok: int) -> bool:
        return (n_tok > 0) if enable_prefill else (0 < n_tok <= max_decode_tokens)

    # 1. GemmaRMSNorm (2-input in-place, 3-input fused `post_residual_addition`, and 1-input)
    try:
        from sglang.srt.layers import layernorm as sgl_ln

        if hasattr(sgl_ln, "GemmaRMSNorm") and not getattr(
            sgl_ln.GemmaRMSNorm, "_theoric_qwen38_patched", False
        ):
            _orig_ln_impl = sgl_ln.GemmaRMSNorm._forward_impl

            def _fast_sgl_gemma_rmsnorm(
                self,
                x: torch.Tensor,
                residual: Optional[torch.Tensor] = None,
                post_residual_addition: Optional[torch.Tensor] = None,
            ):
                if (
                    x.is_cuda
                    and x.dtype == torch.bfloat16
                    and x.shape[-1] == 5120
                    and _tok_ok(x.numel() // 5120)
                    and x.is_contiguous()
                    and self.weight.dtype == torch.bfloat16
                ):
                    eps = float(self.variance_epsilon)
                    if residual is None:
                        _record_stat("rmsnorm0")
                        return _op_rmsnorm0(x, self.weight.data, eps)
                    if (
                        residual.is_contiguous()
                        and residual.dtype == torch.bfloat16
                        and residual.shape == x.shape
                    ):
                        if (
                            post_residual_addition is not None
                            and post_residual_addition.is_contiguous()
                            and post_residual_addition.dtype == torch.bfloat16
                            and post_residual_addition.shape == x.shape
                        ):
                            _record_stat("rmsnorm3")
                            out_u, out_y = _op_rmsnorm3(
                                x, residual, post_residual_addition, self.weight.data, eps
                            )
                            return out_y, out_u
                        if post_residual_addition is None:
                            _record_stat("rmsnorm1_inplace")
                            _op_rmsnorm1_inplace(x, residual, self.weight.data, eps)
                            return x, residual
                return _orig_ln_impl(self, x, residual, post_residual_addition)

            sgl_ln.GemmaRMSNorm._forward_impl = _fast_sgl_gemma_rmsnorm
            sgl_ln.GemmaRMSNorm._theoric_qwen38_patched = True
        patched["GemmaRMSNorm"] = True
    except Exception:
        patched["GemmaRMSNorm"] = False

    # 2. SiluAndMul ([B, 34816] -> [B, 17408])
    try:
        from sglang.srt.layers import activation as sgl_act

        if hasattr(sgl_act, "SiluAndMul") and not getattr(
            sgl_act.SiluAndMul, "_theoric_qwen38_patched", False
        ):
            _orig_sgl_silu = (
                sgl_act.SiluAndMul.forward_cuda
                if hasattr(sgl_act.SiluAndMul, "forward_cuda")
                else sgl_act.SiluAndMul.forward
            )

            def _fast_sgl_silu(self, x: torch.Tensor):
                if (
                    x.is_cuda
                    and x.dtype == torch.bfloat16
                    and x.shape[-1] == 34816
                    and _tok_ok(x.numel() // 34816)
                    and x.is_contiguous()
                ):
                    _record_stat("sliced_swiglu")
                    return _op_sliced_swiglu(x)
                return _orig_sgl_silu(self, x)

            if hasattr(sgl_act.SiluAndMul, "forward_cuda"):
                sgl_act.SiluAndMul.forward_cuda = _fast_sgl_silu
            sgl_act.SiluAndMul.forward = _fast_sgl_silu
            sgl_act.SiluAndMul._theoric_qwen38_patched = True
        patched["SiluAndMul"] = True
    except Exception:
        patched["SiluAndMul"] = False

    # 3. Full-Attention Fused QK GemmaRMSNorm + NeoX RoPE + Gate Deinterleave
    try:
        from sglang.kernels.ops.attention import fused_qk_rmsnorm_rope_gate as sgl_qkr
        from sglang.srt.models import qwen3_5 as sgl_q35

        _orig_sgl_qkr = sgl_qkr.fused_qk_gemma_rmsnorm_rope_gate

        def _fast_sgl_qkr(
            q_gate: torch.Tensor,
            k: torch.Tensor,
            q_weight: torch.Tensor,
            k_weight: torch.Tensor,
            cos_sin_cache: torch.Tensor,
            positions: torch.Tensor,
            eps: float,
            num_q_heads: int,
            num_kv_heads: int,
            head_dim: int,
            rotary_dim: int,
            has_gate: bool = True,
            mrope_axis_map: Optional[torch.Tensor] = None,
        ):
            if (
                has_gate
                and q_gate.is_cuda
                and q_gate.dtype == torch.bfloat16
                and k.dtype == torch.bfloat16
                and q_weight.dtype == torch.bfloat16
                and k_weight.dtype == torch.bfloat16
                and cos_sin_cache.dtype in (torch.bfloat16, torch.float32)
                and positions.dtype in (torch.int32, torch.int64)
                and num_q_heads == 24
                and num_kv_heads == 4
                and head_dim == 256
                and rotary_dim == 64
                and _tok_ok(q_gate.size(0))
                and q_gate.stride(-1) == 1
                and k.stride(-1) == 1
                and cos_sin_cache.stride(-1) == 1
                and (positions.dim() == 1 or (positions.dim() == 2 and positions.shape[0] == 3 and positions.stride(-1) == 1))
            ):
                _record_stat("qk_rmsnorm_mrope_gate")
                pos_arg = positions if positions.stride(-1) == 1 else positions.contiguous()
                q_out, k_out, gate_out = _op_qk_rmsnorm_mrope_flex(
                    q_gate, k, q_weight, k_weight, cos_sin_cache, pos_arg, float(eps)
                )
                return q_out, k_out, gate_out.view(q_gate.size(0), 24, 256)
            return _orig_sgl_qkr(
                q_gate, k, q_weight, k_weight, cos_sin_cache, positions,
                eps, num_q_heads, num_kv_heads, head_dim, rotary_dim,
                has_gate=has_gate, mrope_axis_map=mrope_axis_map,
            )

        sgl_qkr.fused_qk_gemma_rmsnorm_rope_gate = _fast_sgl_qkr
        if hasattr(sgl_q35, "fused_qk_gemma_rmsnorm_rope_gate"):
            sgl_q35.fused_qk_gemma_rmsnorm_rope_gate = _fast_sgl_qkr
        patched["fused_qk_gemma_rmsnorm_rope_gate"] = True
    except Exception:
        patched["fused_qk_gemma_rmsnorm_rope_gate"] = False

    # 4. Full-Attention Sigmoid Output Gate (`fused_sigmoid_mul`)
    try:
        from sglang.kernels.ops.elementwise import elementwise as sgl_ew
        from sglang.srt.models import qwen3_5 as sgl_q35
        from sglang.srt.models import qwen3_next as sgl_qnext

        _orig_sgl_fsm = sgl_ew.fused_sigmoid_mul

        def _fast_sgl_fsm(
            attn_output: torch.Tensor,
            gate: torch.Tensor,
            inplace: bool = False,
            quant: bool = False,
            round_sigmoid: bool = False,
        ):
            if (
                not quant
                and attn_output.is_cuda
                and attn_output.dtype == torch.bfloat16
                and gate.dtype == torch.bfloat16
                and attn_output.ndim == 2
                and attn_output.shape[1] == 6144
                and _tok_ok(attn_output.shape[0])
                and attn_output.is_contiguous()
            ):
                b_tok = attn_output.shape[0]
                gate_2d = None
                if gate.ndim == 2 and gate.shape == (b_tok, 6144) and gate.stride(1) == 1:
                    gate_2d = gate
                    g_stride = gate.stride(0)
                elif (
                    gate.ndim == 3
                    and gate.shape == (b_tok, 24, 256)
                    and gate.stride(2) == 1
                    and gate.stride(1) == 256
                ):
                    gate_2d = gate.view(b_tok, 6144) if gate.is_contiguous() else gate[:, 0, :]
                    g_stride = gate.stride(0)
                if gate_2d is not None:
                    _record_stat("attn_sigmoid_gate")
                    if inplace:
                        _op_sigmoid_gate_inplace(attn_output, gate_2d, g_stride)
                        return attn_output
                    return _op_sigmoid_gate(attn_output, gate_2d, g_stride)
            return _orig_sgl_fsm(
                attn_output, gate, inplace=inplace, quant=quant, round_sigmoid=round_sigmoid
            )

        sgl_ew.fused_sigmoid_mul = _fast_sgl_fsm
        if hasattr(sgl_q35, "fused_sigmoid_mul"):
            sgl_q35.fused_sigmoid_mul = _fast_sgl_fsm
        if hasattr(sgl_qnext, "fused_sigmoid_mul"):
            sgl_qnext.fused_sigmoid_mul = _fast_sgl_fsm
        patched["fused_sigmoid_mul"] = True
    except Exception:
        patched["fused_sigmoid_mul"] = False

    # 4b. Full-Attention Target 1 (`qkv_mrope_kvcache` + `save_kv_cache=False`) & Target 2 (`Adaptive Best` GQA)
    if use_fused_qkv_kvcache and full_attn_mode.strip().lower() not in ("off", "0", "false"):
        try:
            from sglang.srt.models import qwen3_5 as sgl_q35
            from sglang.srt.model_executor.forward_context import get_attn_backend as _sgl_get_backend

            if hasattr(sgl_q35, "Qwen3_5AttentionDecoderLayer") and not getattr(
                sgl_q35.Qwen3_5AttentionDecoderLayer, "_theoric_full_attn_patched", False
            ):
                _orig_sgl_self_attn = sgl_q35.Qwen3_5AttentionDecoderLayer.self_attention

                def _fast_sgl_self_attn(self, positions: torch.Tensor, hidden_states: torch.Tensor, forward_batch):
                    is_dec = forward_batch.forward_mode.is_decode()
                    is_ext_prefill = (
                        enable_prefill
                        and not is_dec
                        and hasattr(forward_batch.forward_mode, "is_extend")
                        and forward_batch.forward_mode.is_extend()
                        and not forward_batch.forward_mode.is_target_verify()
                        and not getattr(forward_batch.forward_mode, "is_draft_extend", lambda: False)()
                        and getattr(forward_batch, "spec_info", None) is None
                    )
                    if (
                        (
                            (is_dec and isinstance(hidden_states, torch.Tensor) and 0 < hidden_states.shape[0] <= max_decode_tokens)
                            or (is_ext_prefill and isinstance(hidden_states, torch.Tensor) and hidden_states.shape[0] > 0)
                        )
                        and hidden_states.is_cuda
                        and hidden_states.dtype == torch.bfloat16
                        and hidden_states.dim() == 2
                        and getattr(self, "attn_output_gate", False)
                        and self.num_heads == 24
                        and self.num_kv_heads == 4
                        and self.head_dim == 256
                        and getattr(self.rotary_emb, "rotary_dim", 0) == 64
                        and self.q_norm.weight.dtype == torch.bfloat16
                        and self.k_norm.weight.dtype == torch.bfloat16
                        and getattr(self.attn, "k_scale", None) is None
                        and getattr(self.attn, "v_scale", None) is None
                        and getattr(self.attn, "sliding_window_size", -1) in (-1, None)
                        and not sgl_q35._fp8_tuple_input(self.o_proj, hidden_states.shape[0])
                        and positions.dtype in (torch.int32, torch.int64)
                        and (positions.dim() == 1 or (positions.dim() == 2 and positions.shape[0] == 3))
                    ):
                        pool = getattr(forward_batch, "token_to_kv_pool", None)
                        out_loc = getattr(forward_batch, "out_cache_loc", None)
                        raw_be = None
                        fa_be = None
                        try:
                            raw_be = _sgl_get_backend()
                            fa_be = getattr(raw_be, "full_attn_backend", raw_be)
                        except Exception:
                            fa_be = None
                        if out_loc is None and fa_be is not None:
                            out_loc = getattr(getattr(fa_be, "forward_metadata", None), "out_cache_loc", None)
                        kv_pair = None
                        if (
                            out_loc is not None
                            and out_loc.dtype in (torch.int32, torch.int64)
                            and out_loc.is_contiguous()
                            and (is_dec or out_loc.numel() == hidden_states.shape[0])
                        ):
                            if fa_be is not None and hasattr(fa_be, "get_paged_mha_kv_cache"):
                                try:
                                    kc_pg, vc_pg = fa_be.get_paged_mha_kv_cache(self.attn)
                                    if (
                                        kc_pg.dtype == torch.bfloat16
                                        and kc_pg.dim() == 4
                                        and kc_pg.shape[2:] == (4, 256)
                                        and kc_pg.stride(3) == 1
                                    ):
                                        kv_pair = (kc_pg, vc_pg)
                                except Exception:
                                    kv_pair = None
                            if kv_pair is None and fa_be is not None and hasattr(fa_be, "kv_layers"):
                                try:
                                    kb, vb = fa_be.kv_layers.read(self.attn.layer_id).kv()
                                    kv_pair = _resolve_sglang_kv_cache_4d(
                                        kb, vb, int(getattr(fa_be, "page_size", 1))
                                    )
                                except Exception:
                                    kv_pair = None
                            if kv_pair is None and pool is not None and hasattr(pool, "get_kv_buffer"):
                                try:
                                    kb, vb = pool.get_kv_buffer(self.attn.layer_id)
                                    kv_pair = _resolve_sglang_kv_cache_4d(
                                        kb, vb, int(getattr(pool, "page_size", 1))
                                    )
                                except Exception:
                                    kv_pair = None

                        if kv_pair is not None:
                            qkv, _ = self.qkv_proj(hidden_states)
                            if isinstance(qkv, torch.Tensor) and qkv.dtype == torch.bfloat16 and qkv.stride(-1) == 1:
                                bsz = hidden_states.shape[0]
                                q_gate = qkv[:, :12288]
                                k_in = qkv[:, 12288:13312]
                                v_in = qkv[:, 13312:14336]
                                pos_arg = positions if positions.stride(-1) == 1 else positions.contiguous()
                                kc_scatter, vc_scatter = kv_pair
                                _record_stat("qkv_rmsnorm_mrope_kvcache")
                                if is_dec:
                                    q_out, gate_out = _op_qkv_mrope_kvcache_flex(
                                        q_gate,
                                        k_in,
                                        v_in,
                                        self.q_norm.weight.data,
                                        self.k_norm.weight.data,
                                        self.rotary_emb.cos_sin_cache,
                                        pos_arg,
                                        kc_scatter,
                                        vc_scatter,
                                        out_loc,
                                        float(self.q_norm.variance_epsilon),
                                    )
                                    k_for_attn = v_in
                                else:
                                    q_out, k_out, gate_out = _op_qkv_mrope_kvcache_prefill_flex(
                                        q_gate,
                                        k_in,
                                        v_in,
                                        self.q_norm.weight.data,
                                        self.k_norm.weight.data,
                                        self.rotary_emb.cos_sin_cache,
                                        pos_arg,
                                        kc_scatter,
                                        vc_scatter,
                                        out_loc,
                                        float(self.q_norm.variance_epsilon),
                                    )
                                    k_for_attn = k_out

                                # Check Adaptive Best custom GQA decode eligibility (decode only!)
                                use_custom_gqa = False
                                gqa_args = None
                                if is_dec and full_attn_mode.strip().lower() not in ("hybrid", "fa3"):
                                    try:
                                        raw_be = _sgl_get_backend()
                                        fa_be = getattr(raw_be, "full_attn_backend", raw_be)
                                        fmeta = getattr(fa_be, "forward_metadata", None)
                                        pt = getattr(fmeta, "page_table", None)
                                        cseq = getattr(fmeta, "cache_seqlens_int32", None)
                                        if (
                                            fmeta is not None
                                            and getattr(forward_batch, "spec_info", None) is None
                                            and isinstance(pt, torch.Tensor)
                                            and pt.dtype == torch.int32
                                            and pt.stride(-1) == 1
                                            and pt.shape[0] >= bsz
                                            and isinstance(cseq, torch.Tensor)
                                            and cseq.dtype == torch.int32
                                            and cseq.is_contiguous()
                                            and cseq.shape[0] >= bsz
                                            and hasattr(fa_be, "get_paged_mha_kv_cache")
                                        ):
                                            if torch.cuda.is_current_stream_capturing():
                                                l_bound = int(getattr(fa_be, "max_kv_len", 32768) or 32768)
                                            else:
                                                l_bound = int(getattr(fmeta, "max_seq_len_k", 0) or pt.shape[1] * int(getattr(fa_be, "page_size", 1)))
                                            if should_use_custom_gqa_decode(bsz, l_bound, full_attn_mode):
                                                kc_pg, vc_pg = fa_be.get_paged_mha_kv_cache(self.attn)
                                                if (
                                                    kc_pg.dim() == 4
                                                    and kc_pg.shape[2:] == (4, 256)
                                                    and kc_pg.stride(3) == 1
                                                ):
                                                    use_custom_gqa = True
                                                    gqa_args = (kc_pg, vc_pg, pt[:bsz], cseq[:bsz], l_bound)
                                    except Exception:
                                        use_custom_gqa = False

                                if use_custom_gqa and gqa_args is not None:
                                    kc_pg, vc_pg, pt_b, cseq_b, l_bound = gqa_args
                                    _record_stat("paged_gqa_decode_gated")
                                    attn_output = torch.empty(
                                        (bsz, 6144), dtype=torch.bfloat16, device=q_out.device
                                    )
                                    ns = select_gqa_num_splits(bsz, l_bound)
                                    _op_paged_gqa_decode(
                                        q_out,
                                        kc_pg,
                                        vc_pg,
                                        pt_b,
                                        cseq_b,
                                        gate_out,
                                        attn_output,
                                        ns,
                                        float(self.scaling),
                                    )
                                else:
                                    attn_output = self.attn(q_out, k_for_attn, v_in, forward_batch, save_kv_cache=False)
                                    _record_stat("attn_sigmoid_gate")
                                    _op_sigmoid_gate_inplace(attn_output, gate_out, gate_out.stride(0))

                                output, _ = self.o_proj(attn_output)
                                return output

                    return _orig_sgl_self_attn(self, positions, hidden_states, forward_batch)

                sgl_q35.Qwen3_5AttentionDecoderLayer.self_attention = _fast_sgl_self_attn
                sgl_q35.Qwen3_5AttentionDecoderLayer._theoric_full_attn_patched = True
                patched["qkv_mrope_kvcache_full_attn"] = True
        except Exception:
            patched["qkv_mrope_kvcache_full_attn"] = False

    # 5. Causal Conv1d Decode Update (`min_valid_slot = 0` because slot 0 is valid in SGLang!)
    try:
        from sglang.srt.layers.attention.mamba import causal_conv1d as sgl_cc1d
        from sglang.srt.layers.attention.linear import gdn_backend as sgl_gdnb

        _orig_sgl_cc1d = sgl_cc1d.causal_conv1d_update

        def _fast_sgl_cc1d(
            x: torch.Tensor,
            conv_state: torch.Tensor,
            weight: torch.Tensor,
            bias: Optional[torch.Tensor] = None,
            activation: Optional[str] = None,
            cache_seqlens: Optional[torch.Tensor] = None,
            conv_state_indices: Optional[torch.Tensor] = None,
            pad_slot_id: int = -1,
        ):
            resolved = _resolve_conv_state_strides(conv_state) if (
                bias is None
                and activation in ("silu", "swish")
                and cache_seqlens is None
                and conv_state_indices is not None
                and x.is_cuda
                and x.dtype == torch.bfloat16
                and x.dim() == 2
                and x.size(1) == 10240
                and 0 < x.size(0) <= max_decode_tokens
                and x.stride(-1) == 1
                and weight.shape == (10240, 4)
                and weight.dtype == torch.bfloat16
                and weight.is_contiguous()
            ) else None
            if resolved is not None:
                cs_base, dim_s, tap_s = resolved
                _record_stat("causal_conv1d")
                slots_i32 = (
                    conv_state_indices
                    if conv_state_indices.dtype == torch.int32 and conv_state_indices.is_contiguous()
                    else conv_state_indices.to(torch.int32).contiguous()
                )
                _op_conv1d_flex(x, weight, cs_base, slots_i32, x, dim_s, tap_s, 0)
                return x
            return _orig_sgl_cc1d(
                x, conv_state, weight, bias=bias, activation=activation,
                cache_seqlens=cache_seqlens, conv_state_indices=conv_state_indices,
                pad_slot_id=pad_slot_id,
            )

        sgl_cc1d.causal_conv1d_update = _fast_sgl_cc1d
        sgl_gdnb.causal_conv1d_update = _fast_sgl_cc1d
        patched["causal_conv1d_update"] = True

        # 5b. SGLang Prefill GDN: `GDNAttnBackend._convolve_prefill`, `causal_conv1d_fn`, `fused_gdn_gating`, & `RMSNormGated`
        if enable_prefill:
            try:
                if hasattr(sgl_gdnb, "GDNAttnBackend") and hasattr(
                    sgl_gdnb.GDNAttnBackend, "_convolve_prefill"
                ) and not getattr(sgl_gdnb.GDNAttnBackend, "_theoric_convolve_prefill_patched", False):
                    _orig_sgl_conv_pf = sgl_gdnb.GDNAttnBackend._convolve_prefill

                    def _fast_sgl_conv_pf(
                        self,
                        layer,
                        forward_batch,
                        mixed_qkv: torch.Tensor,
                        conv_states: torch.Tensor,
                        cache_indices: torch.Tensor,
                    ) -> torch.Tensor:
                        fmeta = getattr(self, "forward_metadata", None)
                        qsl = getattr(fmeta, "query_start_loc", None) if fmeta is not None else None
                        c_bt = getattr(fmeta, "conv_block_table", None) if fmeta is not None else None
                        cw = getattr(layer, "conv_weights", None)
                        act = getattr(layer, "activation", "silu")
                        resolved = (
                            _resolve_conv_state_strides(conv_states)
                            if (
                                c_bt is None
                                and qsl is not None
                                and getattr(layer, "bias", None) is None
                                and act in (None, "silu", "swish", True, False)
                                and isinstance(mixed_qkv, torch.Tensor)
                                and mixed_qkv.is_cuda
                                and mixed_qkv.dtype == torch.bfloat16
                                and mixed_qkv.dim() == 2
                                and mixed_qkv.size(0) > 0
                                and mixed_qkv.size(1) == 10240
                                and mixed_qkv.stride(1) == 1
                                and isinstance(cw, torch.Tensor)
                                and cw.shape == (10240, 4)
                                and cw.dtype == torch.bfloat16
                                and cw.is_contiguous()
                                and qsl.dtype in (torch.int32, torch.int64)
                                and ((mixed_qkv.size(0) + 7) // 8 + max(1, qsl.numel() - 1)) <= 65535
                                and (cache_indices is None or cache_indices.dtype in (torch.int32, torch.int64))
                            )
                            else None
                        )
                        if resolved is not None:
                            cs_base, dim_s, tap_s = resolved
                            qsl_arg = qsl if qsl.is_contiguous() else qsl.contiguous()
                            ci_arg = (
                                None
                                if cache_indices is None
                                else (cache_indices if cache_indices.is_contiguous() else cache_indices.contiguous())
                            )
                            ext_pre = getattr(forward_batch, "extend_prefix_lens", None)
                            hi_arg = (ext_pre > 0).contiguous() if isinstance(ext_pre, torch.Tensor) else None
                            do_silu = act in ("silu", "swish", True)
                            _record_stat("causal_conv1d_prefill")
                            return _op_conv1d_prefill_flex(
                                mixed_qkv, cw, cs_base, qsl_arg, ci_arg, hi_arg,
                                dim_s, tap_s, -1, -1, bool(do_silu)
                            )
                        return _orig_sgl_conv_pf(self, layer, forward_batch, mixed_qkv, conv_states, cache_indices)

                    sgl_gdnb.GDNAttnBackend._convolve_prefill = _fast_sgl_conv_pf
                    sgl_gdnb.GDNAttnBackend._theoric_convolve_prefill_patched = True
                    patched["GDNAttnBackend._convolve_prefill"] = True
            except Exception:
                patched["GDNAttnBackend._convolve_prefill"] = False

            try:
                from sglang.kernels.ops.mamba import causal_conv1d_triton as sgl_cc1d_triton

                _orig_sgl_cc1d_fn = sgl_cc1d_triton.causal_conv1d_fn

                def _fast_sgl_cc1d_fn(
                    x: torch.Tensor,
                    weight: torch.Tensor,
                    bias: Optional[torch.Tensor] = None,
                    query_start_loc: Optional[torch.Tensor] = None,
                    cache_indices: Optional[torch.Tensor] = None,
                    has_initial_state: Optional[torch.Tensor] = None,
                    conv_states: Optional[torch.Tensor] = None,
                    activation: Optional[str] = "silu",
                    pad_slot_id: int = -1,
                    **kwargs,
                ):
                    resolved = (
                        _resolve_conv_state_strides(conv_states)
                        if (
                            "block_table" not in kwargs
                            and conv_states is not None
                            and bias is None
                            and activation in (None, "silu", "swish", True, False)
                            and query_start_loc is not None
                            and x.is_cuda
                            and x.dtype == torch.bfloat16
                            and x.dim() == 2
                            and x.size(0) == 10240
                            and x.size(1) > 0
                            and x.stride(0) == 1
                            and weight.shape == (10240, 4)
                            and weight.dtype == torch.bfloat16
                            and weight.is_contiguous()
                            and query_start_loc.dtype in (torch.int32, torch.int64)
                            and ((x.size(1) + 7) // 8 + max(1, query_start_loc.numel() - 1)) <= 65535
                            and (cache_indices is None or cache_indices.dtype in (torch.int32, torch.int64))
                            and (
                                has_initial_state is None
                                or has_initial_state.dtype in (torch.bool, torch.uint8, torch.int32, torch.int64)
                            )
                        )
                        else None
                    )
                    if resolved is not None:
                        cs_base, dim_s, tap_s = resolved
                        x_row = x.transpose(0, 1)
                        qsl_arg = query_start_loc if query_start_loc.is_contiguous() else query_start_loc.contiguous()
                        ci_arg = (
                            None
                            if cache_indices is None
                            else (cache_indices if cache_indices.is_contiguous() else cache_indices.contiguous())
                        )
                        hi_arg = (
                            None
                            if has_initial_state is None
                            else (
                                has_initial_state
                                if has_initial_state.is_contiguous()
                                else has_initial_state.contiguous()
                            )
                        )
                        do_silu = activation in ("silu", "swish", True)
                        _record_stat("causal_conv1d_prefill")
                        out_row = _op_conv1d_prefill_flex(
                            x_row, weight, cs_base, qsl_arg, ci_arg, hi_arg,
                            dim_s, tap_s, int(pad_slot_id), -1, bool(do_silu)
                        )
                        return out_row.transpose(0, 1)
                    return _orig_sgl_cc1d_fn(
                        x, weight, bias=bias, query_start_loc=query_start_loc,
                        cache_indices=cache_indices, has_initial_state=has_initial_state,
                        conv_states=conv_states, activation=activation, pad_slot_id=pad_slot_id, **kwargs,
                    )

                sgl_cc1d_triton.causal_conv1d_fn = _fast_sgl_cc1d_fn
                if hasattr(sgl_cc1d, "causal_conv1d_fn"):
                    sgl_cc1d.causal_conv1d_fn = _fast_sgl_cc1d_fn
                if hasattr(sgl_gdnb, "causal_conv1d_fn"):
                    sgl_gdnb.causal_conv1d_fn = _fast_sgl_cc1d_fn
                if hasattr(sgl_gdnb, "causal_conv1d_fn_triton"):
                    sgl_gdnb.causal_conv1d_fn_triton = _fast_sgl_cc1d_fn
                patched["causal_conv1d_fn"] = True
            except Exception:
                patched["causal_conv1d_fn"] = False

            try:
                from sglang.kernels.ops.attention.linear import fused_gdn_gating as sgl_fgg
                from sglang.srt.layers.attention.linear.kernels import gdn_triton as sgl_gdnt_mod

                _orig_sgl_fgg = sgl_fgg.fused_gdn_gating

                def _fast_sgl_fgg(
                    A_log: torch.Tensor,
                    a: torch.Tensor,
                    b: torch.Tensor,
                    dt_bias: torch.Tensor,
                    beta: float = 1.0,
                    threshold: float = 20.0,
                ):
                    if (
                        a.is_cuda
                        and a.dtype == torch.bfloat16
                        and b.dtype == torch.bfloat16
                        and a.dim() == 2
                        and a.shape == b.shape
                        and a.size(0) > 0
                        and a.size(1) == 48
                        and a.stride(1) == 1
                        and b.stride(1) == 1
                        and A_log.dtype == torch.float32
                        and A_log.numel() == 48
                        and dt_bias.dtype in (torch.bfloat16, torch.float32)
                        and dt_bias.numel() == 48
                    ):
                        _record_stat("gdn_prefill_gating")
                        return _op_gdn_prefill_gating(
                            A_log, a, b, dt_bias, True, float(beta), float(threshold)
                        )
                    return _orig_sgl_fgg(A_log, a, b, dt_bias, beta=beta, threshold=threshold)

                sgl_fgg.fused_gdn_gating = _fast_sgl_fgg
                if hasattr(sgl_gdnb, "fused_gdn_gating"):
                    sgl_gdnb.fused_gdn_gating = _fast_sgl_fgg
                if hasattr(sgl_gdnt_mod, "fused_gdn_gating"):
                    sgl_gdnt_mod.fused_gdn_gating = _fast_sgl_fgg
                patched["fused_gdn_gating"] = True
            except Exception:
                patched["fused_gdn_gating"] = False

            try:
                rng_classes = []
                for mod_name, attr_names in (
                    ("sglang.srt.layers.layernorm", ("RMSNormGated", "FusedRMSNormGated")),
                    ("sglang.srt.models.qwen3_5", ("Qwen3_5RMSNormGated", "RMSNormGated")),
                    ("sglang.srt.models.qwen3_next", ("Qwen3NextRMSNormGated", "RMSNormGated")),
                ):
                    try:
                        rmod = __import__(mod_name, fromlist=list(attr_names))
                        for aname in attr_names:
                            c = getattr(rmod, aname, None)
                            if isinstance(c, type) and issubclass(c, torch.nn.Module) and c not in rng_classes:
                                rng_classes.append(c)
                    except Exception:
                        pass
                try:
                    from sglang.srt.models import qwen3_5 as sgl_q35_rng
                    gdn_cls = getattr(sgl_q35_rng, "Qwen3_5GatedDeltaNet", None)
                    gdn_mod = sys.modules.get(getattr(gdn_cls, "__module__", ""), sgl_q35_rng)
                    for obj in list(getattr(gdn_mod, "__dict__", {}).values()):
                        if (
                            isinstance(obj, type)
                            and issubclass(obj, torch.nn.Module)
                            and "RMSNormGated" in obj.__name__
                            and obj not in rng_classes
                        ):
                            rng_classes.append(obj)
                except Exception:
                    pass
                try:
                    from sglang.srt.layers import layernorm as sgl_ln_rng
                    if hasattr(sgl_ln_rng, "RMSNorm") and sgl_ln_rng.RMSNorm not in rng_classes:
                        if "z" in inspect.signature(sgl_ln_rng.RMSNorm.forward_cuda).parameters:
                            rng_classes.append(sgl_ln_rng.RMSNorm)
                except Exception:
                    pass

                for rng_cls in rng_classes:
                    if getattr(rng_cls, "_theoric_gated_rng_patched", False):
                        continue
                    _orig_rng_cuda = rng_cls.forward_cuda if hasattr(rng_cls, "forward_cuda") else rng_cls.forward

                    def _make_fast_sgl_rng(_orig_fn):
                        def _fast_sgl_rng(self, x: torch.Tensor, z: Optional[torch.Tensor] = None, *args, **kwargs):
                            if (
                                not args
                                and not kwargs
                                and z is not None
                                and getattr(self, "bias", None) is None
                                and getattr(self, "group_size", None) in (None, 128, -1)
                                and getattr(self, "norm_before_gate", True) is True
                                and getattr(self, "activation", "swish") in ("swish", "silu")
                                and x.is_cuda
                                and x.dtype == torch.bfloat16
                                and z.dtype == torch.bfloat16
                                and self.weight.dtype == torch.bfloat16
                                and self.weight.numel() == 128
                                and x.numel() > 0
                                and x.numel() % 6144 == 0
                                and (x.shape[-1] == 128 or x.shape[-1] == 6144)
                                and _tok_ok(x.numel() // 6144)
                                and x.is_contiguous()
                                and z.numel() == x.numel()
                            ):
                                n_tok = x.numel() // 6144
                                z_view = None
                                if z.is_contiguous():
                                    z_view = z.view(n_tok, 6144)
                                elif (
                                    z.dim() == 3
                                    and z.shape == (n_tok, 48, 128)
                                    and z.stride(1) == 128
                                    and z.stride(2) == 1
                                    and (z.stride(0) % 4 == 0)
                                ):
                                    z_view = z
                                elif (
                                    z.dim() == 4
                                    and z.shape == (1, n_tok, 48, 128)
                                    and z.stride(2) == 128
                                    and z.stride(3) == 1
                                    and (z.stride(1) % 4 == 0)
                                ):
                                    z_view = z.squeeze(0)
                                elif (
                                    z.dim() == 2
                                    and z.shape == (n_tok, 6144)
                                    and z.stride(1) == 1
                                    and (z.stride(0) % 4 == 0)
                                ):
                                    z_view = z
                                if z_view is not None:
                                    _record_stat("rmsnorm_gated_silu")
                                    eps = float(getattr(self, "eps", getattr(self, "variance_epsilon", 1e-6)))
                                    out = torch.empty_like(x)
                                    _op_rmsnorm_gated_inplace(x, self.weight.data, z_view, out, eps)
                                    return out
                            if z is None and not args and not kwargs:
                                return _orig_fn(self, x)
                            return _orig_fn(self, x, z, *args, **kwargs)

                        return _fast_sgl_rng

                    fast_rng = _make_fast_sgl_rng(_orig_rng_cuda)
                    if hasattr(rng_cls, "forward_cuda"):
                        rng_cls.forward_cuda = fast_rng
                    rng_cls.forward = fast_rng
                    rng_cls._theoric_gated_rng_patched = True
                patched["Qwen3_5RMSNormGated"] = bool(rng_classes)
            except Exception:
                patched["Qwen3_5RMSNormGated"] = False
    except Exception:
        patched["causal_conv1d_update"] = False

    # 6. TritonGDNKernel.packed_decode & 4-into-1 Fused GDN Decode in Qwen3_5GatedDeltaNet
    try:
        from sglang.srt.layers.attention.linear.kernels import gdn_triton as sgl_gdnt
        from sglang.srt.models import qwen3_5 as sgl_q35

        _orig_sgl_packed = sgl_gdnt.TritonGDNKernel.packed_decode

        def _fast_sgl_packed_decode(
            self,
            mixed_qkv: torch.Tensor,
            a: torch.Tensor,
            b: torch.Tensor,
            *,
            A_log: torch.Tensor,
            dt_bias: torch.Tensor,
            scale: float,
            ssm_states: torch.Tensor,
            cache_indices: torch.Tensor,
            num_v_heads: int,
            head_v_dim: int,
            **kwargs,
        ) -> torch.Tensor:
            if (
                kwargs.get("replayssm_d") is None
                and num_v_heads == 48
                and head_v_dim == 128
                and mixed_qkv.is_cuda
                and mixed_qkv.dtype == torch.bfloat16
                and a.dtype == torch.bfloat16
                and b.dtype == torch.bfloat16
                and A_log.dtype == torch.float32
                and dt_bias.dtype == torch.bfloat16
                and ssm_states.dtype == torch.float32
                and 0 < mixed_qkv.shape[0] <= max_decode_tokens
                and mixed_qkv.stride(-1) == 1
                and a.stride(-1) == 1
                and b.stride(-1) == 1
                and ssm_states.shape[1:] == (48, 128, 128)
                and ssm_states[0].is_contiguous()
            ):
                _record_stat("gated_delta_rule")
                bsz = mixed_qkv.shape[0]
                out = mixed_qkv.new_empty(bsz, 1, 48, 128)
                slots_i32 = (
                    cache_indices
                    if cache_indices.dtype == torch.int32 and cache_indices.is_contiguous()
                    else cache_indices.to(torch.int32).contiguous()
                )
                _op_gdn_flex(
                    mixed_qkv, a, b, A_log, dt_bias, out.view(bsz, 48, 128),
                    ssm_states, slots_i32, 0, float(scale)
                )
                return out.transpose(0, 1)
            return _orig_sgl_packed(
                self, mixed_qkv, a, b, A_log=A_log, dt_bias=dt_bias, scale=scale,
                ssm_states=ssm_states, cache_indices=cache_indices,
                num_v_heads=num_v_heads, head_v_dim=head_v_dim, **kwargs,
            )

        sgl_gdnt.TritonGDNKernel.packed_decode = _fast_sgl_packed_decode
        patched["TritonGDNKernel.packed_decode"] = True

        # 4-into-1 Fused Super-Kernel inside Qwen3_5GatedDeltaNet.forward (skips split_reshape_cat + _layer_norm_fwd!)
        if use_fused_gdn_superkernel and hasattr(sgl_q35, "Qwen3_5GatedDeltaNet") and not getattr(
            sgl_q35.Qwen3_5GatedDeltaNet, "_theoric_superkernel_patched", False
        ):
            from sglang.srt.model_executor.forward_context import get_attn_backend

            _orig_sgl_gdn_fwd = sgl_q35.Qwen3_5GatedDeltaNet.forward

            def _fast_sgl_gdn_fwd(self, hidden_states: torch.Tensor, forward_batch):
                if (
                    enable_gemm
                    and not getattr(self, "_theoric_sgl_merged_in_proj_done", False)
                    and isinstance(hidden_states, torch.Tensor)
                    and hidden_states.is_cuda
                    and not torch.compiler.is_compiling()
                    and not torch.cuda.is_current_stream_capturing()
                ):
                    self._theoric_sgl_merged_in_proj_done = True
                    self._theoric_sgl_merged_in_proj_w = None
                    try:
                        existing_fused = getattr(self, "_fused_in_proj_weight", None)
                        if (
                            isinstance(existing_fused, torch.Tensor)
                            and existing_fused.shape == (16480, 5120)
                            and existing_fused.dtype == torch.bfloat16
                            and existing_fused.is_contiguous()
                        ):
                            self._theoric_sgl_merged_in_proj_w = existing_fused
                            _, _, ws_lt = _get_gemm_workspace(existing_fused.device)
                            get_ext().prewarm_cublaslt_shape(existing_fused, ws_lt)
                        elif (
                            self.attn_tp_size == 1
                            and getattr(self.in_proj_qkvz, "quant_config", None) is None
                            and getattr(self.in_proj_ba, "quant_config", None) is None
                            and getattr(self.in_proj_qkvz, "bias", None) is None
                            and getattr(self.in_proj_ba, "bias", None) is None
                        ):
                            w_qkvz = getattr(self.in_proj_qkvz, "weight", None)
                            w_ba = getattr(self.in_proj_ba, "weight", None)
                            if (
                                isinstance(w_qkvz, torch.Tensor)
                                and isinstance(w_ba, torch.Tensor)
                                and w_qkvz.shape == (16384, 5120)
                                and w_ba.shape == (96, 5120)
                                and w_qkvz.dtype == torch.bfloat16
                                and w_ba.dtype == torch.bfloat16
                            ):
                                w_merged = torch.empty((16480, 5120), dtype=torch.bfloat16, device=w_qkvz.device)
                                w_merged[:16384].copy_(w_qkvz.data)
                                w_merged[16384:].copy_(w_ba.data)
                                w_qkvz.data = w_merged[:16384]
                                w_ba.data = w_merged[16384:]
                                self._theoric_sgl_merged_in_proj_w = w_merged
                                _, _, ws_lt = _get_gemm_workspace(w_merged.device)
                                get_ext().prewarm_cublaslt_shape(w_merged, ws_lt)
                    except Exception:
                        self._theoric_sgl_merged_in_proj_w = None

                if (
                    forward_batch.forward_mode.is_decode()
                    and not isinstance(hidden_states, tuple)
                    and hidden_states.is_cuda
                    and hidden_states.dtype == torch.bfloat16
                    and 0 < hidden_states.shape[0] <= max_decode_tokens
                    and self.attn_tp_size == 1
                    and self.key_dim == 2048
                    and self.value_dim == 6144
                    and self.num_v_heads == 48
                    and self.head_v_dim == 128
                    and self.conv1d.bias is None
                    and self.norm.weight.dtype == torch.bfloat16
                    and not sgl_q35._fp8_tuple_input(self.out_proj, hidden_states.shape[0])
                ):
                    raw_backend = get_attn_backend()
                    gdn_backend = getattr(raw_backend, "linear_attn_backend", raw_backend)
                    if (
                        hasattr(gdn_backend, "state_layer_cache")
                        and hasattr(gdn_backend, "forward_metadata")
                        and getattr(gdn_backend.forward_metadata, "replayssm_write_pos", None) is None
                    ):
                        layer_cache = gdn_backend.state_layer_cache(self.layer_id)
                        conv_states = layer_cache.conv[0]
                        ssm_states = layer_cache.temporal
                        cache_indices = gdn_backend.forward_metadata.mamba_cache_indices
                        resolved = _resolve_conv_state_strides(conv_states) if (
                            ssm_states.dtype == torch.float32
                            and ssm_states.shape[1:] == (48, 128, 128)
                            and ssm_states[0].is_contiguous()
                        ) else None
                        if resolved is not None:
                            w_merged = getattr(self, "_theoric_sgl_merged_in_proj_w", None) if enable_gemm else None
                            if w_merged is not None and hidden_states.is_contiguous():
                                _record_stat("gdn_merged_in_proj")
                                qkvz_ba = _op_theoric_linear(hidden_states, w_merged)
                                proj_qkvz = qkvz_ba[:, :16384]
                                proj_ba = qkvz_ba[:, 16384:]
                            else:
                                proj_qkvz, proj_ba = self._forward_input_proj(hidden_states)
                            if (
                                isinstance(proj_qkvz, torch.Tensor)
                                and isinstance(proj_ba, torch.Tensor)
                                and proj_qkvz.dtype == torch.bfloat16
                                and proj_ba.dtype == torch.bfloat16
                            ):
                                bsz = proj_qkvz.shape[0]
                                cs_base, dim_s, tap_s = resolved
                                slots_i32 = (
                                    cache_indices
                                    if cache_indices.dtype == torch.int32 and cache_indices.is_contiguous()
                                    else cache_indices.to(torch.int32).contiguous()
                                )
                                conv_w = self.conv1d.weight.view(10240, 4)
                                qkv_conv = torch.empty((bsz, 10240), dtype=torch.bfloat16, device=proj_qkvz.device)
                                _record_stat("causal_conv1d")
                                _op_conv1d_flex(
                                    proj_qkvz[:, :10240], conv_w, cs_base, slots_i32, qkv_conv, dim_s, tap_s, 0
                                )

                                core_out = torch.empty((bsz, 6144), dtype=torch.bfloat16, device=proj_qkvz.device)
                                if bsz == 1:
                                    gdn_tmp = torch.empty((1, 48, 128), dtype=torch.bfloat16, device=proj_qkvz.device)
                                    _record_stat("gated_delta_rule")
                                    _op_gdn_flex(
                                        qkv_conv,
                                        proj_ba[:, 48:96],
                                        proj_ba[:, :48],
                                        self.A_log,
                                        self.dt_bias,
                                        gdn_tmp,
                                        ssm_states,
                                        slots_i32,
                                        0,
                                        float(self.head_k_dim**-0.5),
                                    )
                                    _record_stat("rmsnorm_gated_silu")
                                    _op_rmsnorm_gated_inplace(
                                        gdn_tmp,
                                        self.norm.weight,
                                        proj_qkvz[:, 10240:16384],
                                        core_out.view(1, 48, 128),
                                        float(self.norm.eps),
                                    )
                                else:
                                    _record_stat("gdn_fused_superkernel")
                                    _op_gdn_fused_flex(
                                        qkv_conv,
                                        proj_qkvz[:, 10240:16384],
                                        proj_ba[:, :48],
                                        proj_ba[:, 48:96],
                                        self.A_log,
                                        self.dt_bias,
                                        self.norm.weight,
                                        core_out.view(bsz, 48, 128),
                                        ssm_states,
                                        slots_i32,
                                        0,
                                        float(self.head_k_dim**-0.5),
                                        float(self.norm.eps),
                                    )
                                if hasattr(gdn_backend, "track_mamba_state_decode"):
                                    gdn_backend.track_mamba_state_decode(
                                        forward_batch, conv_states, ssm_states, cache_indices, self.layer_id
                                    )
                                output, _ = self.out_proj(core_out)
                                return output
                return _orig_sgl_gdn_fwd(self, hidden_states, forward_batch)

            sgl_q35.Qwen3_5GatedDeltaNet.forward = _fast_sgl_gdn_fwd
            sgl_q35.Qwen3_5GatedDeltaNet._theoric_superkernel_patched = True
            patched["gdn_fused_superkernel"] = True
    except Exception:
        patched["TritonGDNKernel.packed_decode"] = False

    # 7. SGLang Matrix-Streaming Decode Dispatch: Qwen2MoeMLP + UnquantizedLinearMethod + bf16_gemm_dispatch + LogitsProcessor
    if enable_gemm:
        try:
            sgl_mlp_classes = []
            for mod_name, cname in (
                ("sglang.srt.models.qwen2_moe", "Qwen2MoeMLP"),
                ("sglang.srt.models.qwen3_5", "Qwen3_5MLP"),
                ("sglang.srt.models.qwen3_next", "Qwen3NextMLP"),
                ("sglang.srt.models.qwen3", "Qwen3MLP"),
                ("sglang.srt.models.qwen2", "Qwen2MLP"),
            ):
                try:
                    mod = __import__(mod_name, fromlist=[cname])
                    c = getattr(mod, cname, None)
                    if c is not None and c not in sgl_mlp_classes:
                        sgl_mlp_classes.append(c)
                except Exception:
                    pass
            for mlp_cls in sgl_mlp_classes:
                if getattr(mlp_cls, "_theoric_sgl_gemm_mlp_patched", False):
                    continue
                _orig_sgl_mlp = mlp_cls.forward

                def _make_sgl_mlp(_orig):
                    def _fast_sgl_mlp(self, x: torch.Tensor, *args, **kwargs):
                        if (
                            not args
                            and (not kwargs or all(v is None for v in kwargs.values()))
                            and not getattr(self, "_enable_silu_fp4_quant_fusion", False)
                            and isinstance(x, torch.Tensor)
                            and x.is_cuda
                            and x.dtype == torch.bfloat16
                            and x.shape[-1] == 5120
                            and x.is_contiguous()
                        ):
                            gu_layer = getattr(self, "gate_up_proj", None)
                            dn_layer = getattr(self, "down_proj", None)
                            w_gu = getattr(gu_layer, "weight", None)
                            w_dn = getattr(dn_layer, "weight", None)
                            if (
                                isinstance(w_gu, torch.Tensor)
                                and isinstance(w_dn, torch.Tensor)
                                and w_gu.shape == (34816, 5120)
                                and w_dn.shape == (5120, 17408)
                                and w_gu.dtype == torch.bfloat16
                                and w_dn.dtype == torch.bfloat16
                                and w_gu.is_contiguous()
                                and w_dn.is_contiguous()
                                and getattr(gu_layer, "bias", None) is None
                                and getattr(dn_layer, "bias", None) is None
                                and getattr(dn_layer, "tp_size", 1) == 1
                                and getattr(dn_layer, "input_size_per_partition", 17408) == 17408
                                and type(getattr(gu_layer, "quant_method", None)).__name__ == "UnquantizedLinearMethod"
                                and type(getattr(dn_layer, "quant_method", None)).__name__ == "UnquantizedLinearMethod"
                            ):
                                _maybe_prewarm_shape_py(w_gu)
                                _maybe_prewarm_shape_py(w_dn)
                                if (x.numel() <= 32 * 5120) or torch.compiler.is_compiling():
                                    out_2d = _op_theoric_mlp(x.view(-1, 5120), w_gu, w_dn)
                                    return out_2d.view_as(x)
                        return _orig(self, x, *args, **kwargs)

                    return _fast_sgl_mlp

                mlp_cls.forward = _make_sgl_mlp(_orig_sgl_mlp)
                mlp_cls._theoric_sgl_gemm_mlp_patched = True
            patched["Qwen3_5MLP_gemm"] = bool(sgl_mlp_classes)
        except Exception:
            patched["Qwen3_5MLP_gemm"] = False

        try:
            # Prevent SGLang 1.0.0's `LinearBase.__init__` `wrap_method_with_debug_kernel_once(self.quant_method, "apply", ...)`
            # from stamping a pre-patch instance-dict `self.quant_method.__dict__["apply"]` that shadows class-level `apply`!
            try:
                from sglang.srt.layers import linear as sgl_lin_mod
                if hasattr(sgl_lin_mod, "wrap_method_with_debug_kernel_once"):
                    sgl_lin_mod.wrap_method_with_debug_kernel_once = lambda *a, **kw: None
            except Exception:
                pass

            sgl_lm_classes = []
            for mod_name, cname in (
                ("sglang.srt.layers.quantization.unquant", "UnquantizedLinearMethod"),
                ("sglang.srt.layers.linear", "UnquantizedLinearMethod"),
                ("sglang.srt.layers.vocab_parallel_embedding", "UnquantizedEmbeddingMethod"),
            ):
                try:
                    mod = __import__(mod_name, fromlist=[cname])
                    c = getattr(mod, cname, None)
                    if c is not None and c not in sgl_lm_classes and hasattr(c, "apply"):
                        sgl_lm_classes.append(c)
                except Exception:
                    pass
            for lm_cls in sgl_lm_classes:
                if getattr(lm_cls, "_theoric_sgl_gemm_lin_patched", False):
                    continue
                _orig_sgl_apply = lm_cls.apply

                def _make_sgl_apply(_orig):
                    def _fast_sgl_apply(self, layer: torch.nn.Module, x: torch.Tensor, bias: Optional[torch.Tensor] = None):
                        if (
                            bias is None
                            and isinstance(x, torch.Tensor)
                            and x.is_cuda
                            and x.dtype == torch.bfloat16
                            and x.is_contiguous()
                        ):
                            w = getattr(layer, "weight", None)
                            if (
                                isinstance(w, torch.Tensor)
                                and w.dtype == torch.bfloat16
                                and w.dim() == 2
                                and tuple(w.shape) in _QWEN38_LINEAR_SHAPES
                                and x.shape[-1] == w.shape[1]
                                and w.is_contiguous()
                            ):
                                _maybe_prewarm_shape_py(w)
                                if (x.numel() <= 32 * w.shape[1]) or torch.compiler.is_compiling():
                                    out_2d = _op_theoric_linear(x.view(-1, w.shape[1]), w)
                                    return out_2d.view(*x.shape[:-1], w.shape[0])
                        return _orig(self, layer, x, bias)

                    return _fast_sgl_apply

                lm_cls.apply = _make_sgl_apply(_orig_sgl_apply)

                if hasattr(lm_cls, "apply_with_addend"):
                    _orig_sgl_apply_add = lm_cls.apply_with_addend

                    def _make_sgl_apply_add(_orig_add):
                        def _fast_sgl_apply_add(
                            self,
                            layer: torch.nn.Module,
                            x: torch.Tensor,
                            addend: torch.Tensor,
                            bias: Optional[torch.Tensor] = None,
                        ):
                            if (
                                bias is None
                                and isinstance(x, torch.Tensor)
                                and isinstance(addend, torch.Tensor)
                                and x.is_cuda
                                and x.dtype == torch.bfloat16
                                and addend.dtype == torch.bfloat16
                                and x.is_contiguous()
                                and addend.is_contiguous()
                            ):
                                w = getattr(layer, "weight", None)
                                if (
                                    isinstance(w, torch.Tensor)
                                    and w.dtype == torch.bfloat16
                                    and w.dim() == 2
                                    and tuple(w.shape) in _QWEN38_LINEAR_SHAPES
                                    and x.shape[-1] == w.shape[1]
                                    and addend.numel() == (x.numel() // w.shape[1]) * w.shape[0]
                                    and w.is_contiguous()
                                ):
                                    _maybe_prewarm_shape_py(w)
                                    if (x.numel() <= 32 * w.shape[1]) or torch.compiler.is_compiling():
                                        m_rows = x.numel() // w.shape[1]
                                        out_2d = _op_theoric_linear_addend(
                                            x.view(m_rows, w.shape[1]), w, addend.view(m_rows, w.shape[0])
                                        )
                                        return out_2d.view_as(addend)
                            return _orig_add(self, layer, x, addend, bias)

                        return _fast_sgl_apply_add

                    lm_cls.apply_with_addend = _make_sgl_apply_add(_orig_sgl_apply_add)

                if hasattr(lm_cls, "apply_into"):
                    _orig_sgl_apply_into = lm_cls.apply_into

                    def _make_sgl_apply_into(_orig_into):
                        def _fast_sgl_apply_into(
                            self,
                            layer: torch.nn.Module,
                            x: torch.Tensor,
                            output: torch.Tensor,
                            bias: Optional[torch.Tensor] = None,
                        ):
                            if (
                                bias is None
                                and isinstance(x, torch.Tensor)
                                and isinstance(output, torch.Tensor)
                                and x.is_cuda
                                and x.ndim == 2
                                and ((x.shape[0] <= 32) or torch.compiler.is_compiling())
                                and x.dtype == torch.bfloat16
                                and output.dtype == torch.bfloat16
                                and x.is_contiguous()
                                and output.is_contiguous()
                            ):
                                w = getattr(layer, "weight", None)
                                if (
                                    isinstance(w, torch.Tensor)
                                    and w.dtype == torch.bfloat16
                                    and w.dim() == 2
                                    and tuple(w.shape) in _QWEN38_LINEAR_SHAPES
                                    and x.shape[1] == w.shape[1]
                                    and output.shape == (x.shape[0], w.shape[0])
                                    and w.is_contiguous()
                                ):
                                    _op_theoric_linear_into(x, w, output)
                                    return output
                            return _orig_into(self, layer, x, output, bias)

                        return _fast_sgl_apply_into

                    lm_cls.apply_into = _make_sgl_apply_into(_orig_sgl_apply_into)

                lm_cls._theoric_sgl_gemm_lin_patched = True

            # Also intercept SGLang 1.0.0 `_bf16_gemm_dispatch_impl` (used directly by merged GDN `in_proj` & `apply_with_addend`)
            try:
                from sglang.srt.layers.quantization import unquant as sgl_unq
                if hasattr(sgl_unq, "_bf16_gemm_dispatch_impl") and not getattr(
                    sgl_unq, "_theoric_bf16_dispatch_patched", False
                ):
                    _orig_bf16_disp = sgl_unq._bf16_gemm_dispatch_impl

                    def _fast_bf16_disp(
                        x: torch.Tensor,
                        weight: torch.Tensor,
                        bias: Optional[torch.Tensor],
                        addend: Optional[torch.Tensor] = None,
                    ) -> torch.Tensor:
                        if (
                            bias is None
                            and isinstance(x, torch.Tensor)
                            and isinstance(weight, torch.Tensor)
                            and x.is_cuda
                            and x.dtype == torch.bfloat16
                            and weight.dtype == torch.bfloat16
                            and weight.dim() == 2
                            and tuple(weight.shape) in _QWEN38_LINEAR_SHAPES
                            and x.shape[-1] == weight.shape[1]
                            and x.is_contiguous()
                            and weight.is_contiguous()
                        ):
                            _maybe_prewarm_shape_py(weight)
                            if (x.numel() <= 32 * weight.shape[1]) or torch.compiler.is_compiling():
                                m_rows = x.numel() // weight.shape[1]
                                if (
                                    addend is not None
                                    and isinstance(addend, torch.Tensor)
                                    and addend.dtype == torch.bfloat16
                                    and addend.is_contiguous()
                                    and addend.numel() == m_rows * weight.shape[0]
                                ):
                                    out_2d = _op_theoric_linear_addend(
                                        x.view(m_rows, weight.shape[1]), weight, addend.view(m_rows, weight.shape[0])
                                    )
                                    return out_2d.view_as(addend)
                                if addend is None:
                                    out_2d = _op_theoric_linear(x.view(m_rows, weight.shape[1]), weight)
                                    return out_2d.view(*x.shape[:-1], weight.shape[0])
                        return _orig_bf16_disp(x, weight, bias, addend=addend)

                    sgl_unq._bf16_gemm_dispatch_impl = _fast_bf16_disp
                    sgl_unq._theoric_bf16_dispatch_patched = True
            except Exception:
                pass

            # Intercept SGLang 1.0.0 `LogitsProcessor._compute_lm_head` for BF16 `[248320, 5120]` `lm_head`
            try:
                from sglang.srt.layers import logits_processor as sgl_lp
                if hasattr(sgl_lp, "LogitsProcessor") and hasattr(sgl_lp.LogitsProcessor, "_compute_lm_head") and not getattr(
                    sgl_lp.LogitsProcessor, "_theoric_lm_head_patched", False
                ):
                    _orig_comp_lm = sgl_lp.LogitsProcessor._compute_lm_head

                    def _fast_comp_lm(
                        self,
                        hidden_states: torch.Tensor,
                        lm_head,
                        embedding_bias: Optional[torch.Tensor] = None,
                        *,
                        out: Optional[torch.Tensor] = None,
                    ) -> torch.Tensor:
                        if (
                            embedding_bias is None
                            and not getattr(self, "use_fp32_lm_head", False)
                            and not getattr(self, "use_fp32_lm_head_output", False)
                            and getattr(self, "rl_on_policy_target", None) is None
                            and not (hasattr(lm_head, "set_lora") and hasattr(lm_head, "apply_lora"))
                            and isinstance(hidden_states, torch.Tensor)
                            and hidden_states.is_cuda
                            and hidden_states.ndim == 2
                            and hidden_states.dtype == torch.bfloat16
                            and hidden_states.is_contiguous()
                        ):
                            w_lm = getattr(lm_head, "weight", None)
                            if (
                                isinstance(w_lm, torch.Tensor)
                                and w_lm.dtype == torch.bfloat16
                                and w_lm.shape == (248320, 5120)
                                and hidden_states.shape[1] == 5120
                                and w_lm.is_contiguous()
                            ):
                                _maybe_prewarm_shape_py(w_lm)
                                if (hidden_states.shape[0] <= 32) or torch.compiler.is_compiling():
                                    if (
                                        out is not None
                                        and out.dtype == torch.bfloat16
                                        and out.is_contiguous()
                                        and out.shape == (hidden_states.shape[0], 248320)
                                    ):
                                        _op_theoric_linear_into(hidden_states, w_lm, out)
                                        return out
                                    return _op_theoric_linear(hidden_states, w_lm)
                        return _orig_comp_lm(self, hidden_states, lm_head, embedding_bias, out=out)

                    sgl_lp.LogitsProcessor._compute_lm_head = _fast_comp_lm
                    sgl_lp.LogitsProcessor._theoric_lm_head_patched = True
            except Exception:
                pass

            patched["UnquantizedLinearMethod_gemm"] = bool(sgl_lm_classes)
        except Exception:
            patched["UnquantizedLinearMethod_gemm"] = False

    _LAST_PATCHED_MAP = dict(patched)
    return patched
