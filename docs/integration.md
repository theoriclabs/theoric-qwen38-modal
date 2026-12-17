# Add the kernels to an endpoint

[README](../README.md) · [Kernel inventory](kernel-inventory.md) · [Correctness checks](correctness.md)

Use the same Python environment for the extension and the engine that loads it. The reference images in [modal_e2e_ab.py](../modal_e2e_ab.py) use Python 3.12, vLLM 0.35.0 or SGLang 1.0.0, a compatible PyTorch installation, CUDA Toolkit 13.0.3, a C++ compiler and Ninja. Install the two engines in separate environments to match the benchmark.

## Build once in your worker image

From the repository root, after installing the serving engine, run the following commands. Skip the first line if the image already provides the CUDA compiler, headers, runtime and Ninja.

```bash
python -m pip install "cuda-toolkit[nvcc,cccl,cudart]==13.0.3" ninja
python -m pip install .
theoric-qwen38-precompile --arch sm_90a,sm_100a
```

For H200 alone use `--arch sm_90a`. For B200 alone use `--arch sm_100a`. The [precompiler](../theoric_qwen38/precompile.py) builds the extension without a GPU. Keep the resulting shared libraries in the installed package when copying between build and runtime images. If the prebuilt library is missing, the worker may compile at startup.

## Run a server

The package installs a Python startup hook. Set the environment variable **before** starting Python so that spawned workers inherit it. Choose one framework per process.

```bash
THEORIC_QWEN38_PATCH=vllm vllm serve Qwen/Qwen3.8-27B --dtype bfloat16
```

```bash
THEORIC_QWEN38_PATCH=sglang python -m sglang.launch_server --model-path Qwen/Qwen3.8-27B --dtype bfloat16
```

If you manage the GPU worker directly, you can call the patch function in that process before creating its engine. The returned map identifies the hooks installed in the worker.

```python
import theoric_qwen38 as tq

patched = tq.patch_vllm()  # Use tq.patch_sglang() in an SGLang worker.
print(patched)
```

For a multiprocess server, use the environment variable so each worker installs its own hooks.

## Add to a Modal image

Start from an existing engine image with Git, the CUDA toolkit, a C++ compiler and Ninja. This example pins the code used for the v0.5.0 measurements.

```python
image = (
    image.pip_install(
        "git+https://github.com/theoriclabs/theoric-qwen38-modal.git@v0.5.0"
    )
    .run_commands("theoric-qwen38-precompile --arch sm_90a,sm_100a")
    .env({"THEORIC_QWEN38_PATCH": "vllm"})
)
```

Set the value to `sglang` for an SGLang image. To try the included H200 example, run `modal serve modal_serve.py` from the repository root. The [server script](../modal_serve.py) launches a BF16 vLLM endpoint with an 8,192-token model length. It uses a Modal GPU and a persistent volume for the model cache.

## Verify dispatch and roll back

After a representative request, inspect `tq.get_patch_stats()` in the GPU worker. Look for counters such as `fused_mlp`, `theoric_linear` and `causal_conv1d_prefill`. An installed hook alone does not show which path served a request. If a counter stays at zero, check worker logs for an autoload warning, then check the shape, dtype and layout.

| Variable | Default | How to use it |
|---|---|---|
| `THEORIC_QWEN38_PATCH` | Unset | Choose `vllm`, `sglang` or `1` for automatic detection. |
| `THEORIC_QWEN38_GEMM` | `1` | Set to `0` to isolate gains from the other kernels. |
| `THEORIC_QWEN38_PREFILL` | `1` | Set to `0` to disable the prefill extension paths. |
| `THEORIC_QWEN38_FULL_ATTN` | `auto` | Use `hybrid` to retain framework attention or `all_fused` to request custom attention on eligible batches. |

To restore the stock engine, remove any explicit patch call, unset `THEORIC_QWEN38_PATCH` and restart the workers. Re-run the same requests to compare throughput, latency and outputs.
