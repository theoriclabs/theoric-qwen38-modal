# Qwen3.8-27B benchmarks

[README](../README.md) · [Methodology](methodology.md) · [Correctness](correctness.md)

[Throughput](#end-to-end-throughput) · [First token](#time-to-first-token) · [Matrix operations](#matrix-operations) · [Kernel timings](#kernel-benchmarks) · [Attention](#full-attention)

## End-to-end throughput

These v0.6.0 measurements use the full 64-layer BF16 checkpoint on a single H200. We measured vLLM 0.35.0 and SGLang 1.0.0 separately with decode CUDA Graphs. Each engine uses its own stock run as the baseline. Throughput includes prompt processing. Decode latency estimates the incremental cost of one additional generation step.

Run [modal_e2e_ab.py](../modal_e2e_ab.py) with the desired framework to repeat the test. The [measurement notes](methodology.md#full-model) describe prompt caching, warmups and trial counts.

| Engine | Batch | Stock tok/s | Theoric tok/s | Gain | Step time (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| vLLM | 1 | 68.98 | 74.22 | **+7.60%** | 14.439 → 13.408 |
| vLLM | 2 | 135.39 | 139.85 | **+3.29%** | 14.600 → 14.137 |
| vLLM | 4 | 265.69 | 279.67 | **+5.26%** | 14.895 → 14.122 |
| vLLM | 8 | 512.99 | 537.88 | **+4.85%** | 15.413 → 14.692 |
| vLLM | 16 | 969.98 | 1001.03 | **+3.20%** | 16.053 → 15.542 |
| SGLang | 1 | 67.96 | 72.95 | **+7.34%** | 14.376 → 13.378 |
| SGLang | 2 | 130.84 | 136.07 | **+4.00%** | 14.556 → 14.004 |
| SGLang | 4 | 257.50 | 272.63 | **+5.88%** | 14.836 → 13.998 |
| SGLang | 8 | 491.57 | 523.55 | **+6.51%** | 15.569 → 14.592 |
| SGLang | 16 | 904.30 | 955.76 | **+5.69%** | 16.276 → 15.377 |

## Time to first token

The full-model test generates one token from each uncached prompt. Lower latency is better. The final column is the change in prompt tokens processed per second. Each row measures the entire batch.

**v0.6.0 on H200.** With 2D/3D/4D `RMSNormGated` prefill/decode patching enabled in SGLang (`6,784` calls), every SGLang prompt length improved (`+3.94%` at 512 tokens). At 2,048+ tokens in vLLM (`N=4096` and `B=4, N=2048`), both engines improved.

| Engine | Batch | Tokens per prompt | Stock ms | Theoric ms | Throughput change |
| --- | ---: | ---: | ---: | ---: | ---: |
| vLLM | 1 | 512 | 60.85 | 63.08 | -3.54% |
| vLLM | 1 | 2,048 | 169.94 | 171.44 | -0.87% |
| vLLM | 1 | 4,096 | 335.87 | 333.63 | +0.67% |
| vLLM | 4 | 2,048 | 657.42 | 651.25 | +0.95% |
| SGLang | 1 | 512 | 103.56 | 99.63 | +3.94% |
| SGLang | 1 | 2,048 | 170.04 | 169.80 | +0.14% |
| SGLang | 1 | 4,096 | 339.78 | 337.46 | +0.69% |
| SGLang | 4 | 2,048 | 659.13 | 655.29 | +0.58% |

<details>
<summary>Earlier v0.4.0 prefill run on H200</summary>

| Engine | Batch | Tokens per prompt | Stock ms | Theoric ms | Throughput change |
| --- | ---: | ---: | ---: | ---: | ---: |
| vLLM | 1 | 512 | 69.14 | 67.36 | +2.64% |
| vLLM | 1 | 2,048 | 170.35 | 170.20 | +0.08% |
| vLLM | 1 | 4,096 | 337.96 | 337.10 | +0.25% |
| vLLM | 4 | 2,048 | 663.78 | 651.51 | +1.88% |
| SGLang | 1 | 512 | 93.66 | 89.81 | +4.29% |
| SGLang | 1 | 2,048 | 171.85 | 170.30 | +0.91% |
| SGLang | 1 | 4,096 | 343.32 | 340.21 | +0.91% |
| SGLang | 4 | 2,048 | 670.18 | 665.57 | +0.69% |

</details>

## Matrix operations

The H200 matrix benchmark timed isolated operations with cold L2 using CUPTI. The figures below **estimate** the matrix portion of a decode step by multiplying each median latency by its call count and summing. Weighting covers 64 MLP blocks, 64 output projections, 48 Gated DeltaNet projections, 16 attention projections and one output head.

These operations run in a different cache and scheduling environment from a complete model. Compare columns within a row. Adding these savings to the end-to-end gain would count the same work twice.

| Batch | Stock ms | v0.4.0 ms | v0.5.0 ms | Saved vs stock (µs) | Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 15.444 | 13.466 | 13.424 | 2,020.3 | 1.151× |
| 2 | 15.430 | 14.646 | 14.462 | 968.2 | 1.067× |
| 4 | 15.465 | 14.834 | 14.666 | 798.8 | 1.054× |
| 8 | 15.483 | 14.929 | 14.702 | 781.2 | 1.053× |
| 16 | 15.686 | 14.938 | 14.878 | 808.0 | 1.054× |
| 32 | 15.612 | 15.133 | 15.133 | 479.9 | 1.032× |

For example, at batch 1 the fused MLP gate, up projection and SwiGLU took 91.712 µs versus 101.024 µs for the baseline. Across 64 layers that corresponds to about 596 µs of the estimated savings.

## Kernel benchmarks

These synthetic measurements come from the v0.4.0 [quickstart](../modal_quickstart.py) on physical H200 and B200 GPUs. They cover selected operations outside the matrix benchmarks. Each pair of latencies reads **stock → Theoric** in microseconds. A ratio below 1× means stock was faster.

### Causal convolution during prefill

The baseline is vLLM's Triton `causal_conv1d_fn` with SiLU. Both paths receive a strided view of a single sequence. The warm timing helper attempts CUDA Graph capture and can fall back to eager execution. The saved results do not record the capture outcome per operation.

| GPU | Tokens | Cold µs | Cold speedup | Warm µs | Warm speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| H200 | 128 | 162.50 → 13.55 | 11.99× | 187.45 → 4.24 | 44.21× |
| H200 | 512 | 167.69 → 14.97 | 11.20× | 169.65 → 7.62 | 22.26× |
| H200 | 2,048 | 209.31 → 38.28 | 5.47× | 201.57 → 33.69 | 5.98× |
| H200 | 4,096 | 259.41 → 67.83 | 3.82× | 257.53 → 62.79 | 4.10× |
| B200 | 128 | 200.21 → 22.53 | 8.89× | 212.15 → 4.77 | 44.48× |
| B200 | 512 | 205.25 → 23.84 | 8.61× | 215.57 → 8.04 | 26.81× |
| B200 | 2,048 | 224.76 → 35.85 | 6.27× | 231.39 → 25.66 | 9.02× |
| B200 | 4,096 | 275.48 → 62.51 | 4.41× | 276.09 → 57.19 | 4.83× |

### Other prefill operations

The two output layouts for convolution state use different code paths. The combined convolution and preparation row uses the vLLM C++ baseline. The standalone convolution table above uses Triton. The [kernel inventory](kernel-inventory.md) explains which operations each path includes.

<details>
<summary>H200 prefill by operation and prompt length</summary>

| Operation | Tokens | Cold µs | Speedup | Warm µs | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| Residual RMSNorm | 128 | 8.55 → 8.14 | 1.05× | 3.37 → 2.93 | 1.15× |
| Convolution + GDN preparation | 128 | 14.62 → 28.43 | 0.51× | 6.74 → 5.10 | 1.32× |
| GDN preparation | 128 | 40.79 → 25.54 | 1.60× | 3.27 → 3.18 | 1.03× |
| GDN gating | 128 | 15.17 → 14.82 | 1.02× | 2.63 → 3.17 | 0.83× |
| Gated RMSNorm + SiLU | 128 | 19.00 → 9.03 | 2.10× | 5.58 → 2.74 | 2.04× |
| Q/K norm + RoPE + KV write | 128 | 53.59 → 20.88 | 2.57× | 7.24 → 4.54 | 1.59× |
| Attention gate | 128 | 11.54 → 6.92 | 1.67× | 2.84 → 2.68 | 1.06× |
| Sliced SwiGLU | 128 | 10.93 → 9.33 | 1.17× | 5.50 → 3.25 | 1.69× |
| Residual RMSNorm | 512 | 10.86 → 10.97 | 0.99× | 4.93 → 5.40 | 0.91× |
| Convolution + GDN preparation | 512 | 16.17 → 29.65 | 0.55× | 9.63 → 9.64 | 1.00× |
| GDN preparation | 512 | 36.16 → 21.26 | 1.70× | 5.80 → 6.21 | 0.93× |
| GDN gating | 512 | 15.22 → 14.09 | 1.08× | 3.62 → 3.20 | 1.13× |
| Gated RMSNorm + SiLU | 512 | 19.90 → 11.16 | 1.78× | 9.37 → 4.86 | 1.93× |
| Q/K norm + RoPE + KV write | 512 | 50.74 → 21.47 | 2.36× | 18.70 → 11.55 | 1.62× |
| Attention gate | 512 | 13.22 → 10.56 | 1.25× | 4.17 → 4.12 | 1.01× |
| Sliced SwiGLU | 512 | 22.02 → 19.45 | 1.13× | 17.38 → 13.64 | 1.27× |
| Residual RMSNorm | 2048 | 27.09 → 25.97 | 1.04× | 17.78 → 17.73 | 1.00× |
| Convolution + GDN preparation | 2048 | 38.59 → 44.32 | 0.87× | 33.66 → 39.94 | 0.84× |
| GDN preparation | 2048 | 35.58 → 28.42 | 1.25× | 24.55 → 24.39 | 1.01× |
| GDN gating | 2048 | 13.23 → 11.34 | 1.17× | 9.21 → 3.38 | 2.72× |
| Gated RMSNorm + SiLU | 2048 | 25.56 → 26.05 | 0.98× | 20.34 → 21.00 | 0.97× |
| Q/K norm + RoPE + KV write | 2048 | 83.41 → 51.51 | 1.62× | 77.50 → 45.69 | 1.70× |
| Attention gate | 2048 | 24.87 → 23.89 | 1.04× | 19.24 → 17.41 | 1.11× |
| Sliced SwiGLU | 2048 | 64.27 → 56.26 | 1.14× | 58.72 → 51.24 | 1.15× |
| Residual RMSNorm | 4096 | 47.49 → 46.58 | 1.02× | 44.00 → 43.20 | 1.02× |
| Convolution + GDN preparation | 4096 | 66.54 → 79.77 | 0.83× | 60.50 → 74.95 | 0.81× |
| GDN preparation | 4096 | 52.72 → 49.54 | 1.06× | 47.63 → 45.27 | 1.05× |
| GDN gating | 4096 | 20.30 → 11.69 | 1.74× | 16.61 → 3.49 | 4.76× |
| Gated RMSNorm + SiLU | 4096 | 44.14 → 45.21 | 0.98× | 38.57 → 39.33 | 0.98× |
| Q/K norm + RoPE + KV write | 4096 | 156.63 → 99.84 | 1.57× | 150.80 → 95.60 | 1.58× |
| Attention gate | 4096 | 42.79 → 41.09 | 1.04× | 37.70 → 36.97 | 1.02× |
| Sliced SwiGLU | 4096 | 117.85 → 104.74 | 1.13× | 112.71 → 99.50 | 1.13× |

</details>

<details>
<summary>B200 prefill by operation and prompt length</summary>

| Operation | Tokens | Cold µs | Speedup | Warm µs | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| Residual RMSNorm | 128 | 14.79 → 15.22 | 0.97× | 3.53 → 3.11 | 1.14× |
| Convolution + GDN preparation | 128 | 24.26 → 41.03 | 0.59× | 7.23 → 5.59 | 1.29× |
| GDN preparation | 128 | 48.38 → 32.61 | 1.48× | 3.13 → 3.54 | 0.88× |
| GDN gating | 128 | 23.19 → 22.78 | 1.02× | 2.49 → 3.54 | 0.70× |
| Gated RMSNorm + SiLU | 128 | 26.92 → 15.55 | 1.73× | 5.18 → 2.73 | 1.90× |
| Q/K norm + RoPE + KV write | 128 | 63.17 → 29.97 | 2.11× | 7.23 → 5.18 | 1.40× |
| Attention gate | 128 | 20.89 → 13.21 | 1.58× | 2.71 → 2.66 | 1.02× |
| Sliced SwiGLU | 128 | 12.06 → 14.24 | 0.85× | 5.58 → 3.13 | 1.78× |
| Residual RMSNorm | 512 | 15.13 → 14.31 | 1.06× | 4.76 → 4.76 | 1.00× |
| Convolution + GDN preparation | 512 | 25.63 → 41.41 | 0.62× | 9.37 → 9.42 | 0.99× |
| GDN preparation | 512 | 47.96 → 33.16 | 1.45× | 4.76 → 4.76 | 1.00× |
| GDN gating | 512 | 23.57 → 23.43 | 1.01× | 3.53 → 3.54 | 1.00× |
| Gated RMSNorm + SiLU | 512 | 29.16 → 16.85 | 1.73× | 8.45 → 4.76 | 1.78× |
| Q/K norm + RoPE + KV write | 512 | 63.77 → 30.55 | 2.09× | 16.24 → 11.73 | 1.38× |
| Attention gate | 512 | 22.10 → 14.21 | 1.56× | 3.95 → 3.53 | 1.12× |
| Sliced SwiGLU | 512 | 27.07 → 16.50 | 1.64× | 18.29 → 6.81 | 2.69× |
| Residual RMSNorm | 2048 | 21.53 → 19.47 | 1.11× | 11.32 → 10.55 | 1.07× |
| Convolution + GDN preparation | 2048 | 31.30 → 44.48 | 0.70× | 21.57 → 30.20 | 0.71× |
| GDN preparation | 2048 | 51.23 → 36.21 | 1.41× | 11.73 → 12.44 | 0.94× |
| GDN gating | 2048 | 23.15 → 22.06 | 1.05× | 8.05 → 3.95 | 2.04× |
| Gated RMSNorm + SiLU | 2048 | 28.61 → 22.22 | 1.29× | 15.41 → 13.37 | 1.15× |
| Q/K norm + RoPE + KV write | 2048 | 70.94 → 48.13 | 1.47× | 64.57 → 40.82 | 1.58× |
| Attention gate | 2048 | 23.44 → 18.83 | 1.24× | 10.11 → 8.46 | 1.20× |
| Sliced SwiGLU | 2048 | 78.86 → 37.94 | 2.08× | 73.58 → 32.20 | 2.29× |
| Residual RMSNorm | 4096 | 33.80 → 31.73 | 1.07× | 21.56 → 21.96 | 0.98× |
| Convolution + GDN preparation | 4096 | 50.19 → 70.67 | 0.71× | 42.45 → 65.39 | 0.65× |
| GDN preparation | 4096 | 51.04 → 37.89 | 1.35× | 29.75 → 31.22 | 0.95× |
| GDN gating | 4096 | 26.92 → 22.91 | 1.18× | 14.60 → 3.95 | 3.70× |
| Gated RMSNorm + SiLU | 4096 | 35.84 → 37.89 | 0.95× | 30.16 → 30.60 | 0.99× |
| Q/K norm + RoPE + KV write | 4096 | 130.20 → 89.04 | 1.46× | 124.02 → 80.53 | 1.54× |
| Attention gate | 4096 | 31.77 → 29.72 | 1.07× | 24.42 → 18.28 | 1.34× |
| Sliced SwiGLU | 4096 | 146.50 → 68.62 | 2.13× | 141.92 → 62.40 | 2.27× |

</details>

### Estimated prefill time outside matrix operations

These estimates sum cold timings for individual operations, weighted by the number of calls across 64 layers. The framework paths use different convolution baselines. The [quickstart](../modal_quickstart.py) defines both sums. Matrix projections and the rest of the engine are outside these totals.

| GPU | Prompt tokens | vLLM stock → Theoric (ms) | Speedup | SGLang stock → Theoric (ms) | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| H200 | 128 | 4.458 → 3.890 | 1.15× | 12.285 → 3.887 | 3.16× |
| H200 | 512 | 5.565 → 5.131 | 1.08× | 13.568 → 5.103 | 2.66× |
| H200 | 2,048 | 12.420 → 11.535 | 1.08× | 21.249 → 11.789 | 1.80× |
| H200 | 4,096 | 22.172 → 20.966 | 1.06× | 32.404 → 20.954 | 1.55× |
| B200 | 128 | 6.481 → 6.281 | 1.03× | 16.040 → 6.487 | 2.47× |
| B200 | 512 | 7.688 → 6.415 | 1.20× | 17.441 → 6.696 | 2.60× |
| B200 | 2,048 | 12.210 → 9.213 | 1.33× | 22.607 → 9.857 | 2.29× |
| B200 | 4,096 | 20.457 → 15.596 | 1.31× | 32.563 → 16.304 | 2.00× |

### Decode operations

The baseline uses vLLM's CUDA, Triton and FlashInfer paths. The post-convolution row compares a fused recurrence and gated normalization against the separate calls. Its large cold-cache gain at batch 1 on H200 disappears in a CUDA Graph, where the baseline takes 4.044 µs and the fused operation takes 4.114 µs.

<details>
<summary>H200 decode by operation and batch size</summary>

| Operation | Batch | Cold µs | Speedup | Graph µs | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| Residual RMSNorm | 1 | 8.694 → 7.262 | 1.20× | 1.954 → 1.698 | 1.15× |
| Causal convolution | 1 | 27.672 → 8.810 | 3.14× | 1.759 → 1.476 | 1.19× |
| Gated DeltaNet recurrence | 1 | 29.370 → 8.810 | 3.33× | 2.860 → 2.844 | 1.01× |
| Gated RMSNorm + SiLU | 1 | 16.245 → 8.763 | 1.85× | 1.310 → 1.232 | 1.06× |
| Post-convolution GDN | 1 | 59.957 → 10.939 | 5.48× | 4.044 → 4.114 | 0.98× |
| Q/K norm + RoPE + gate | 1 | 38.470 → 18.142 | 2.12× | 1.979 → 1.995 | 0.99× |
| Q/K norm + RoPE + KV write | 1 | 50.778 → 15.861 | 3.20× | 3.768 → 2.268 | 1.66× |
| Attention gate | 1 | 12.565 → 6.989 | 1.80× | 1.258 → 1.156 | 1.09× |
| Sliced SwiGLU | 1 | 8.797 → 5.744 | 1.53× | 4.374 → 1.191 | 3.67× |
| Residual RMSNorm | 8 | 7.422 → 6.086 | 1.22× | 2.277 → 1.770 | 1.29× |
| Causal convolution | 8 | 24.886 → 6.438 | 3.87× | 1.977 → 1.756 | 1.13× |
| Gated DeltaNet recurrence | 8 | 31.422 → 18.773 | 1.67× | 9.974 → 9.682 | 1.03× |
| Gated RMSNorm + SiLU | 8 | 15.754 → 6.485 | 2.43× | 1.493 → 1.300 | 1.15× |
| Post-convolution GDN | 8 | 62.576 → 20.445 | 3.06× | 11.314 → 9.190 | 1.23× |
| Q/K norm + RoPE + gate | 8 | 31.469 → 12.506 | 2.52× | 2.119 → 2.192 | 0.97× |
| Q/K norm + RoPE + KV write | 8 | 48.723 → 14.197 | 3.43× | 3.970 → 2.409 | 1.65× |
| Attention gate | 8 | 13.806 → 7.075 | 1.95× | 1.316 → 1.230 | 1.07× |
| Sliced SwiGLU | 8 | 9.234 → 5.821 | 1.59× | 4.466 → 1.246 | 3.58× |
| Residual RMSNorm | 16 | 6.894 → 6.008 | 1.15× | 2.389 → 1.796 | 1.33× |
| Causal convolution | 16 | 23.027 → 6.678 | 3.45× | 2.288 → 1.947 | 1.18× |
| Gated DeltaNet recurrence | 16 | 31.530 → 31.189 | 1.01× | 26.749 → 26.028 | 1.03× |
| Gated RMSNorm + SiLU | 16 | 16.536 → 6.067 | 2.73× | 1.606 → 1.368 | 1.17× |
| Post-convolution GDN | 16 | 58.979 → 33.038 | 1.79× | 28.518 → 27.987 | 1.02× |
| Q/K norm + RoPE + gate | 16 | 32.773 → 12.882 | 2.54× | 2.248 → 2.291 | 0.98× |
| Q/K norm + RoPE + KV write | 16 | 50.669 → 16.968 | 2.99× | 4.078 → 2.514 | 1.62× |
| Attention gate | 16 | 11.453 → 5.917 | 1.94× | 1.354 → 1.274 | 1.06× |
| Sliced SwiGLU | 16 | 9.779 → 6.010 | 1.63× | 4.477 → 1.348 | 3.32× |

</details>

<details>
<summary>B200 decode by operation and batch size</summary>

| Operation | Batch | Cold µs | Speedup | Graph µs | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| Residual RMSNorm | 1 | 13.462 → 13.362 | 1.01× | 2.316 → 2.010 | 1.15× |
| Causal convolution | 1 | 34.539 → 14.040 | 2.46× | 2.111 → 1.796 | 1.18× |
| Gated DeltaNet recurrence | 1 | 38.128 → 14.387 | 2.65× | 2.726 → 2.624 | 1.04× |
| Gated RMSNorm + SiLU | 1 | 27.130 → 14.650 | 1.85× | 1.515 → 1.497 | 1.01× |
| Post-convolution GDN | 1 | 72.037 → 16.682 | 4.32× | 4.168 → 4.262 | 0.98× |
| Q/K norm + RoPE + gate | 1 | 43.520 → 23.382 | 1.86× | 2.215 → 2.420 | 0.92× |
| Q/K norm + RoPE + KV write | 1 | 60.669 → 24.925 | 2.43× | 4.192 → 2.613 | 1.60× |
| Attention gate | 1 | 19.749 → 13.715 | 1.44× | 1.589 → 1.401 | 1.13× |
| Sliced SwiGLU | 1 | 11.168 → 12.144 | 0.92× | 4.577 → 1.488 | 3.08× |
| Residual RMSNorm | 8 | 14.334 → 13.246 | 1.08× | 2.624 → 2.009 | 1.31× |
| Causal convolution | 8 | 35.165 → 14.691 | 2.39× | 2.419 → 2.009 | 1.20× |
| Gated DeltaNet recurrence | 8 | 41.237 → 16.416 | 2.51× | 7.845 → 6.820 | 1.15× |
| Gated RMSNorm + SiLU | 8 | 24.978 → 13.906 | 1.80× | 1.696 → 1.497 | 1.13× |
| Post-convolution GDN | 8 | 73.454 → 20.390 | 3.60× | 9.483 → 7.844 | 1.21× |
| Q/K norm + RoPE + gate | 8 | 44.722 → 23.541 | 1.90× | 2.316 → 2.622 | 0.88× |
| Q/K norm + RoPE + KV write | 8 | 61.027 → 25.130 | 2.43× | 4.366 → 2.933 | 1.49× |
| Attention gate | 8 | 21.486 → 14.845 | 1.45× | 1.602 → 1.396 | 1.15× |
| Sliced SwiGLU | 8 | 10.661 → 13.942 | 0.76× | 4.673 → 1.500 | 3.12× |
| Residual RMSNorm | 16 | 13.437 → 12.912 | 1.04× | 2.624 → 2.009 | 1.31× |
| Causal convolution | 16 | 34.602 → 14.000 | 2.47× | 2.725 → 2.110 | 1.29× |
| Gated DeltaNet recurrence | 16 | 41.120 → 23.526 | 1.75× | 13.068 → 11.633 | 1.12× |
| Gated RMSNorm + SiLU | 16 | 25.227 → 14.472 | 1.74× | 1.801 → 1.497 | 1.20× |
| Post-convolution GDN | 16 | 73.176 → 25.637 | 2.85× | 14.804 → 14.808 | 1.00× |
| Q/K norm + RoPE + gate | 16 | 45.010 → 23.843 | 1.89× | 2.418 → 2.724 | 0.89× |
| Q/K norm + RoPE + KV write | 16 | 61.845 → 25.221 | 2.45× | 4.467 → 2.930 | 1.52× |
| Attention gate | 16 | 19.451 → 12.654 | 1.54× | 1.598 → 1.492 | 1.07× |
| Sliced SwiGLU | 16 | 11.278 → 12.138 | 0.93× | 4.672 → 1.598 | 2.92× |

</details>

## Full attention

Each row measures 16 attention layers in a cold-cache CUDA Graph, in microseconds. Stock uses four operations per layer including FlashAttention. The hybrid path retains FlashAttention and fuses the cache write with normalization and rotation. The two-kernel path also combines paged attention with the output gate. The automatic selector uses the batch and context length, so it can pick a slower path on an individual GPU.

| GPU | Batch | Context | Stock | Hybrid | Two kernels | Auto choice | Auto speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| H200 | 1 | 128 | 251.96 | 210.07 | 158.99 | Two kernels | 1.58× |
| H200 | 1 | 512 | 279.77 | 238.64 | 213.64 | Two kernels | 1.31× |
| H200 | 1 | 1,024 | 286.59 | 245.11 | 250.05 | Two kernels | 1.15× |
| H200 | 1 | 4,096 | 336.74 | 296.55 | 418.80 | Hybrid | 1.14× |
| H200 | 8 | 128 | 268.15 | 225.49 | 188.20 | Two kernels | 1.42× |
| H200 | 8 | 256 | 315.62 | 272.59 | 229.74 | Two kernels | 1.37× |
| H200 | 8 | 512 | 324.43 | 281.27 | 312.55 | Hybrid | 1.15× |
| H200 | 8 | 4,096 | 773.23 | 725.40 | 1449.54 | Hybrid | 1.07× |
| B200 | 1 | 128 | 296.95 | 253.96 | 174.10 | Two kernels | 1.71× |
| B200 | 1 | 512 | 329.90 | 286.76 | 231.43 | Two kernels | 1.43× |
| B200 | 1 | 1,024 | 376.85 | 334.62 | 274.44 | Two kernels | 1.37× |
| B200 | 1 | 4,096 | 596.55 | 553.89 | 446.43 | Hybrid | 1.08× |
| B200 | 8 | 128 | 385.00 | 347.87 | 204.52 | Two kernels | 1.88× |
| B200 | 8 | 256 | 407.59 | 370.70 | 245.76 | Two kernels | 1.66× |
| B200 | 8 | 512 | 466.96 | 430.06 | 327.79 | Hybrid | 1.09× |
| B200 | 8 | 4,096 | 885.01 | 838.86 | 1480.09 | Hybrid | 1.06× |
