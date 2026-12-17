#!/usr/bin/env python3
"""Turnkey OpenAI-Compatible Modal Endpoint for `Qwen/Qwen3.8-27B` with Theoric CUDA Kernels (`v0.6.0`).

Shows the zero-code 3-line Modal Image integration (`pip install` + `theoric-qwen38-precompile`
+ `THEORIC_QWEN38_PATCH=1`): `vllm serve` automatically loads the prebuilt `sm_90a`/`sm_100a`
extension in ~5 ms inside its GPU worker process and captures all 50 optimized CUDA kernels
(including 1-launch `fence_acq_rel_gpu` SK1K & 2-launch Persistent Zero-Fence Stream-K fused
`MLP Gate+Up+SwiGLU`, `w4r1` L1 GEMV / `cp.async` HMMA linear projections, Cold-L2 auto-tuned
`cuBLASLt` `D = A*B + C` residual epilogues, the 4-into-1 Gated DeltaNet super-kernel,
`qkv_rmsnorm_mrope_kvcache`, adaptive `paged_gqa_decode`, and zero-spill prefill kernels)
into FULL CUDA graphs.

Usage:
    modal serve modal_serve.py
    modal deploy modal_serve.py
"""
from __future__ import annotations

from pathlib import Path
import subprocess
import modal

HERE = Path(__file__).resolve().parent
MODEL_ID = "Qwen/Qwen3.8-27B"
VLLM_PORT = 8000

hf_cache_vol = modal.Volume.from_name("theoric-qwen38-27b-hf-cache", create_if_missing=True)

vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("g++", "build-essential", "ninja-build", "git", "libnuma1", "libibverbs1")
    .pip_install(
        "vllm==0.35.0",
        "cuda-toolkit[nvcc,cccl,cudart]==13.0.3",
        "huggingface_hub>=0.30.0",
        "ninja",
    )
    .add_local_dir(
        str(HERE),
        remote_path="/opt/theoric-qwen38-modal",
        copy=True,
        ignore=[".git", "__pycache__", "*.pyc", "build", "dist", "*.egg-info", "modal_*.py", "tsim_search"],
    )
    # --- 3-line Theoric Qwen3.8-27B kernel integration ---
    .run_commands(
        "pip install --no-deps --no-build-isolation /opt/theoric-qwen38-modal",
        "theoric-qwen38-precompile --arch sm_90a,sm_100a",
    )
    .env({
        "HF_HOME": "/hf-cache",
        "THEORIC_QWEN38_PATCH": "1",
        "THEORIC_QWEN38_PREFILL": "1",
        "THEORIC_QWEN38_GEMM": "1",
        "THEORIC_QWEN38_FULL_ATTN": "auto",
    })
)

app = modal.App("theoric-qwen38-27b-openai", image=vllm_image)


@app.function(
    gpu="H200",
    volumes={"/hf-cache": hf_cache_vol},
    scaledown_window=300,
    timeout=1800,
)
@modal.concurrent(max_inputs=32)
@modal.web_server(port=VLLM_PORT, startup_timeout=900)
def serve():
    cmd = [
        "vllm",
        "serve",
        MODEL_ID,
        "--host",
        "0.0.0.0",
        "--port",
        str(VLLM_PORT),
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "8192",
        "--gpu-memory-utilization",
        "0.90",
    ]
    subprocess.Popen(cmd)
