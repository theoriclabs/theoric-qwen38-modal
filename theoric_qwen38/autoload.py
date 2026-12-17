"""Zero-overhead lazy post-import hook for multi-process vLLM (`vllm serve`) and SGLang (`launch_server`).

Activated ONLY when `THEORIC_QWEN38_PATCH` is set to `1`, `auto`, `vllm`, or `sglang`.
Does NOT import `torch`, `vllm`, or `sglang` at interpreter startup, so non-GPU helper
processes (`APIServer`, `TokenizerManager`, `DetokenizerManager`) never touch CUDA.
"""
from __future__ import annotations

import importlib.abc
import os
import sys

_HOOK_INSTALLED = False
_VLLM_DONE = False
_SGLANG_DONE = False

_VLLM_TRIGGERS = frozenset({
    "vllm.models.qwen3_5.nvidia.model",
    "vllm.model_executor.models.qwen3_5",
    "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn",
})

_SGLANG_TRIGGERS = frozenset({
    "sglang.srt.models.qwen3_5",
})


class _PostImportLoader(importlib.abc.Loader):
    def __init__(self, orig_loader: importlib.abc.Loader, fullname: str) -> None:
        self._orig = orig_loader
        self._fullname = fullname

    def create_module(self, spec):
        if hasattr(self._orig, "create_module"):
            return self._orig.create_module(spec)
        return None

    def exec_module(self, module) -> None:
        global _VLLM_DONE, _SGLANG_DONE
        self._orig.exec_module(module)
        mode = os.environ.get("THEORIC_QWEN38_PATCH", "").strip().lower()
        if mode in ("", "0", "false", "off"):
            return
        max_tok = int(os.environ.get("THEORIC_QWEN38_MAX_DECODE_TOKENS", "64"))
        use_super = os.environ.get("THEORIC_QWEN38_SUPERKERNEL", "1") not in ("0", "false", "False")
        use_qkv_cache = os.environ.get("THEORIC_QWEN38_QKV_KVCACHE", "1") not in ("0", "false", "False")
        full_attn_mode = os.environ.get("THEORIC_QWEN38_FULL_ATTN", "auto")
        enable_prefill = os.environ.get("THEORIC_QWEN38_PREFILL", "1") not in ("0", "false", "False", "off")
        enable_gemm = os.environ.get("THEORIC_QWEN38_GEMM", "1") not in ("0", "false", "False", "off")
        try:
            if (
                not _VLLM_DONE
                and self._fullname in _VLLM_TRIGGERS
                and mode in ("1", "true", "auto", "vllm", "both")
            ):
                _VLLM_DONE = True
                from .ext import install_vllm_qwen38_patch
                patched = install_vllm_qwen38_patch(
                    max_decode_tokens=max_tok,
                    use_fused_gdn_superkernel=use_super,
                    use_fused_qkv_kvcache=use_qkv_cache,
                    full_attn_mode=full_attn_mode,
                    enable_prefill=enable_prefill,
                    enable_gemm=enable_gemm,
                    preload_ext=False,
                )
                if os.environ.get("THEORIC_QWEN38_VERBOSE", "1") != "0":
                    sys.stderr.write(
                        f"[theoric_qwen38] Auto-patched vLLM worker (pid={os.getpid()}): "
                        f"{sum(patched.values())}/{len(patched)} hooks active "
                        f"(full_attn={full_attn_mode}, prefill={int(enable_prefill)}, gemm={int(enable_gemm)})\n"
                    )
            elif (
                not _SGLANG_DONE
                and self._fullname in _SGLANG_TRIGGERS
                and mode in ("1", "true", "auto", "sglang", "both")
            ):
                _SGLANG_DONE = True
                from .ext import install_sglang_qwen38_patch
                patched = install_sglang_qwen38_patch(
                    max_decode_tokens=max_tok,
                    use_fused_gdn_superkernel=use_super,
                    use_fused_qkv_kvcache=use_qkv_cache,
                    full_attn_mode=full_attn_mode,
                    enable_prefill=enable_prefill,
                    enable_gemm=enable_gemm,
                    preload_ext=False,
                )
                if os.environ.get("THEORIC_QWEN38_VERBOSE", "1") != "0":
                    sys.stderr.write(
                        f"[theoric_qwen38] Auto-patched SGLang worker (pid={os.getpid()}): "
                        f"{sum(patched.values())}/{len(patched)} hooks active "
                        f"(full_attn={full_attn_mode}, prefill={int(enable_prefill)}, gemm={int(enable_gemm)})\n"
                    )
        except Exception as exc:
            sys.stderr.write(f"[theoric_qwen38] Autoload warning in {self._fullname}: {exc}\n")

    def __getattr__(self, name: str):
        return getattr(self._orig, name)


class _Qwen38MetaPathFinder(importlib.abc.MetaPathFinder):
    def __init__(self) -> None:
        self._active: set[str] = set()

    def find_spec(self, fullname: str, path=None, target=None):
        if fullname not in _VLLM_TRIGGERS and fullname not in _SGLANG_TRIGGERS:
            return None
        if fullname in self._active:
            return None
        if (_VLLM_DONE and fullname in _VLLM_TRIGGERS) or (_SGLANG_DONE and fullname in _SGLANG_TRIGGERS):
            return None
        self._active.add(fullname)
        try:
            for finder in sys.meta_path:
                if finder is self or not hasattr(finder, "find_spec"):
                    continue
                spec = finder.find_spec(fullname, path, target)
                if spec is not None and spec.loader is not None:
                    spec.loader = _PostImportLoader(spec.loader, fullname)
                    return spec
            return None
        finally:
            self._active.discard(fullname)


def install_hook() -> None:
    global _HOOK_INSTALLED
    if _HOOK_INSTALLED:
        return
    _HOOK_INSTALLED = True
    sys.meta_path.insert(0, _Qwen38MetaPathFinder())
    # Also register atexit stats flush if THEORIC_STATS_DIR is configured
    if os.environ.get("THEORIC_STATS_DIR"):
        import atexit

        def _on_exit() -> None:
            if "theoric_qwen38.ext" in sys.modules:
                sys.modules["theoric_qwen38.ext"]._flush_stats_if_configured()

        atexit.register(_on_exit)
