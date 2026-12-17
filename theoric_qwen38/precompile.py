"""CPU-safe ahead-of-time CUDA extension precompiler for Modal container image builds.

Run during `modal.Image.run_commands(...)` on a CPU builder (zero GPU required!):
    python -m theoric_qwen38.precompile --arch sm_90a,sm_100a
    # or:
    theoric-qwen38-precompile --arch sm_90a

Bakes `theoric_qwen38_27b_v2_sm90.so` / `sm100.so` directly into `theoric_qwen38/_prebuilt/`
so GPU container cold-starts load the compiled extension in ~15 ms with zero `nvcc` delay.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Iterable

from .ext import compile_for_arch


def precompile(archs: Iterable[str] = ("sm_90a", "sm_100a"), out_dir: str | Path | None = None) -> dict[str, str]:
    built: dict[str, str] = {}
    for raw_arch in archs:
        arch = raw_arch.strip()
        if not arch:
            continue
        t0 = time.perf_counter()
        so_path = compile_for_arch(arch=arch, out_dir=out_dir)
        dt = time.perf_counter() - t0
        print(f"[theoric_qwen38] Precompiled {arch} -> {so_path} ({dt:.1f}s)")
        built[arch] = str(so_path)
    return built


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompile Theoric Qwen3.8-27B CUDA kernels (sm_90a / sm_100a).")
    parser.add_argument(
        "--arch",
        default="sm_90a,sm_100a",
        help="Comma-separated target CUDA architectures (default: sm_90a,sm_100a)",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Optional output directory (defaults to package theoric_qwen38/_prebuilt/)",
    )
    args = parser.parse_args()
    archs = [a.strip() for a in args.arch.split(",") if a.strip()]
    precompile(archs=archs, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
