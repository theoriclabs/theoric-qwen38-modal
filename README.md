# Qwen3.8-27B CUDA kernels for vLLM and SGLang

Drop-in BF16 kernels for prefill and decode on NVIDIA H200 and B200. We used [Theoric's GPU simulator](https://sim.theoric.com) to tune the kernels and measured performance on physical GPUs.

**8.1% higher end-to-end throughput** with vLLM on one H200 at batch size 1, from **68.91 to 74.47 tokens/s**.

**Up to 44× faster causal convolution** in a separate 128-token prefill benchmark. On B200, the warm-cache operation took 4.77 µs versus 212.15 µs for vLLM's Triton implementation. [See how this compares with full-model prefill](docs/benchmarks.md#time-to-first-token).

[Quickstart](#quickstart) · [Integration](#integration) · [All benchmarks](docs/benchmarks.md) · [Tune with TSim](#tune-with-tsim)

## End-to-end throughput

We measured generated tokens per second with v0.5.0 on one H200 using the full BF16 checkpoint, tensor parallelism 1 and CUDA Graphs for decode. Each row compares the same engine with and without the patch.

| Engine | Batch | Stock | Theoric | Gain |
|---|---:|---:|---:|---:|
| vLLM 0.35.0 | 1 | 68.91 | **74.47** | **+8.07%** |
| SGLang 1.0.0 | 1 | 69.54 | **74.08** | **+6.53%** |
| vLLM 0.35.0 | 8 | 513.22 | **539.97** | **+5.21%** |
| SGLang 1.0.0 | 8 | 503.06 | **533.28** | **+6.01%** |

[All five batch sizes and decode latency](docs/benchmarks.md#end-to-end-throughput) · [Measurement method](docs/methodology.md) · [Output comparisons](docs/correctness.md)

## Quickstart

With an authenticated Modal CLI, run the kernel checks on synthetic inputs. This uses a GPU on your Modal account and skips the model download.

```bash
git clone https://github.com/theoriclabs/theoric-qwen38-modal.git
cd theoric-qwen38-modal
modal run modal_quickstart.py --gpu H200
```

Use `--gpu B200` or `--gpu BOTH` to change targets. The [quickstart](modal_quickstart.py) checks numerical tolerances and times selected prefill and decode operations.

**To benchmark end-to-end throughput**, run the [full-model comparison](modal_e2e_ab.py). It downloads the 55.56 GB BF16 checkpoint into a Modal volume on first use, then benchmarks stock and patched vLLM on H200.

```bash
modal run modal_e2e_ab.py --framework vllm --out-json vllm-results.json
```

Use `--framework sglang` for SGLang. For a first look without GPU time, [replay the recorded simulator results](#tune-with-tsim).

## Integration

Install the package in the image or Python environment that runs your GPU workers. The [setup guide](docs/integration.md) covers build dependencies, precompilation and how to turn the patch off.

```bash
python -m pip install .
theoric-qwen38-precompile --arch sm_90a,sm_100a
```

Start **vLLM** with the patch enabled.

```bash
THEORIC_QWEN38_PATCH=vllm vllm serve Qwen/Qwen3.8-27B --dtype bfloat16
```

For **SGLang**, set the variable before the workers start.

```bash
THEORIC_QWEN38_PATCH=sglang python -m sglang.launch_server --model-path Qwen/Qwen3.8-27B --dtype bfloat16
```

On **Modal**, the included [vLLM server](modal_serve.py) builds both GPU targets and enables the patch in the image.

```bash
modal serve modal_serve.py
```

## What's optimized

The decode path combines MLP projections with SwiGLU, selects matrix kernels by shape, and fuses work in Gated DeltaNet and full attention. During prefill, the convolution kernel reads strided inputs directly and updates each sequence's rolling state.

These examples come from the v0.4.0 kernel benchmark. Each speedup divides the baseline time by the optimized time for that operation or group of operations.

| Operation | Baseline | Test | Speedup |
|---|---|---|---:|
| Causal Conv1D + SiLU | vLLM Triton | B200 · 128 tokens · warm | **44.48×** |
| Post-convolution Gated DeltaNet | vLLM recurrence + gated RMSNorm | H200 · batch 1 · cold | **5.48×** |
| Sliced SwiGLU | vLLM CUDA | H200 · batch 1 · CUDA Graph | **3.67×** |
| Q/K normalization, RoPE and KV write | Two vLLM operations | H200 · 128 tokens · cold | **2.57×** |
| Full attention across 16 layers | vLLM with FlashAttention | B200 · batch 8 · context 128 · cold CUDA Graph | **1.88×** |

[Kernel inventory](docs/kernel-inventory.md) · [Cold and warm timings](docs/benchmarks.md#kernel-benchmarks)

## Tune with TSim

[TSim](https://sim.theoric.com) runs compiled GPU instructions on a CPU. We used it to check candidate outputs and compare execution time, register use and warp stalls before benchmarking on hardware.

For example, the Gated DeltaNet search found a variant that used **48 registers per thread instead of 210**. You can inspect its simulated batch-one timings for both GPUs and the recorded hardware checks with Python 3.10 or later.

```bash
python3 tsim_search/discover_and_verify.py --replay-receipts
```

Replay reads saved results and needs no API key. To evaluate a new kernel, follow the [live tuning walkthrough](docs/methodology.md#run-a-live-search) or the [agent workflow](tsim_search/README.md).

## Compatibility and correctness

The measured configuration uses BF16 activations and weights with FP32 recurrent state. Test your own prompts before enabling the patch in production. In the v0.5.0 run, both engines matched stock on the long-prompt check. Some short greedy generations differed. [Review the exact comparisons and supported layouts](docs/correctness.md).

## License

[Apache 2.0](LICENSE)
