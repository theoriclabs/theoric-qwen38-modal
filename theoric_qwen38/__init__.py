"""Theoric TSim-Optimized CUDA Kernels for Qwen/Qwen3.8-27B (Hopper sm_90a & Blackwell sm_100a).

Quickstart (Python API):
    import theoric_qwen38
    theoric_qwen38.patch_vllm()    # before vllm.LLM(...) / AsyncLLMEngine(...)
    theoric_qwen38.patch_sglang()  # before sglang.Engine(...)

Zero-code CLI / Modal Image integration (`vllm serve` or `python -m sglang.launch_server`):
    Set `THEORIC_QWEN38_PATCH=1` in your container environment; the `.pth` lazy post-import
    hook automatically patches the GPU worker process when Qwen3.5 / Qwen3.8 loads.
"""
from __future__ import annotations

from .ext import (
    attn_sigmoid_gate,
    causal_conv1d_update_silu,
    compile_for_arch,
    fused_add_rmsnorm_2in,
    fused_add_rmsnorm_2in_inplace,
    fused_add_rmsnorm_3in,
    gated_delta_rule_decode,
    gdn_fused_decode_rmsnorm_silu,
    get_ext,
    get_patch_stats,
    install_sglang_qwen38_patch,
    install_vllm_qwen38_patch,
    qk_rmsnorm_mrope_gate,
    reset_patch_stats,
    rmsnorm_1in,
    rmsnorm_gated_silu,
    sliced_swiglu,
)
from .precompile import precompile

__version__ = "0.2.0"

patch_vllm = install_vllm_qwen38_patch
patch_sglang = install_sglang_qwen38_patch

__all__ = [
    "__version__",
    "patch_vllm",
    "patch_sglang",
    "install_vllm_qwen38_patch",
    "install_sglang_qwen38_patch",
    "precompile",
    "compile_for_arch",
    "get_ext",
    "get_patch_stats",
    "reset_patch_stats",
    "rmsnorm_1in",
    "fused_add_rmsnorm_2in",
    "fused_add_rmsnorm_2in_inplace",
    "fused_add_rmsnorm_3in",
    "gated_delta_rule_decode",
    "gdn_fused_decode_rmsnorm_silu",
    "causal_conv1d_update_silu",
    "rmsnorm_gated_silu",
    "qk_rmsnorm_mrope_gate",
    "sliced_swiglu",
    "attn_sigmoid_gate",
]
