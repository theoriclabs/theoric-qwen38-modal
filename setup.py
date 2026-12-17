"""Setuptools build hook installing `theoric_qwen38_autoload.pth` into site-packages.

The `.pth` line is a 1-microsecond no-op unless `THEORIC_QWEN38_PATCH` is set in the
environment (`1`, `auto`, `vllm`, or `sglang`), in which case it registers a lazy
post-import hook so multi-process `vllm serve` and `sglang.launch_server` GPU workers
automatically receive the CUDA kernel patches on startup with zero code changes.
"""
from __future__ import annotations

import os
from setuptools import setup
from setuptools.command.build_py import build_py as _build_py
from setuptools.command.editable_wheel import editable_wheel as _editable_wheel

PTH_FILENAME = "theoric_qwen38_autoload.pth"
PTH_CONTENT = (
    'import os; os.environ.get("THEORIC_QWEN38_PATCH", "") not in ("", "0", "false", "False") '
    'and __import__("theoric_qwen38.autoload").autoload.install_hook()\n'
)


class build_py(_build_py):
    def run(self) -> None:
        super().run()
        dst = os.path.join(self.build_lib, PTH_FILENAME)
        os.makedirs(self.build_lib, exist_ok=True)
        with open(dst, "w", encoding="utf-8") as f:
            f.write(PTH_CONTENT)


setup(cmdclass={"build_py": build_py})
