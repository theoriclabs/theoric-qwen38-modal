# `theoric-qwen38` (`v0.5.0`) — Drop-In Hopper (`sm_90a`) & Blackwell (`sm_100a`) CUDA Kernels for `Qwen/Qwen3.8-27B` on Modal

Drop-in CUDA C++ **matrix-streaming GEMV / Persistent Zero-Fence Stream-K + prefill & decode** kernels (`48` `extern "C" __global__` entrypoints for `H200`/`H100` `sm_90a` and `B200` `sm_100a`, **`0` bytes stack frame / `0` register spills**) for **`Qwen/Qwen3.8-27B`** (`Qwen3_5ForConditionalGeneration`), discovered on **[TSim](https://sim.theoric.com)** without physical GPUs in the optimization loop and verified end-to-end on physical **NVIDIA H200** & **NVIDIA B200** in both **`vLLM 0.35.0`** and **`SGLang 1.0.0`** with FULL CUDA graphs.

---

## 1. One-Click Test on Modal (~60s, No 55 GB Checkpoint Download)

```bash
git clone https://github.com/theoriclabs/theoric-qwen38-modal.git
cd theoric-qwen38-modal

# Verify zero-spill ptxas + numerical parity (torch.testing.assert_close) + Cold-L2 & In-Graph speedups
# across Decode (B in {1, 8, 16}) AND Prefill (N in {128, 512, 2048, 4096}):
modal run modal_quickstart.py              # NVIDIA H200 (sm_90a)
modal run modal_quickstart.py --gpu B200   # NVIDIA B200 (sm_100a)
modal run modal_quickstart.py --gpu BOTH   # Both H200 & B200 in one run
```

Want to run the full 64-layer **`Qwen/Qwen3.8-27B` (`55.56 GB` BF16)** end-to-end Prefill (TTFT) + Decode A/B benchmark or spin up an OpenAI-compatible server?

```bash
# Full 64-layer Qwen/Qwen3.8-27B A/B prefill TTFT + decode throughput + greedy parity on H200:
modal run modal_e2e_ab.py --framework vllm     # or --framework sglang | both

# Live OpenAI-compatible Qwen/Qwen3.8-27B endpoint (vllm serve + prebuilt kernels):
modal serve modal_serve.py
```

---

## 2. Drop Into Your Existing Modal `Qwen/Qwen3.8-27B` Endpoint (Zero Code Changes)

### Option A — 3 Lines on `modal.Image` (Works with `vllm serve` & `sglang.launch_server` CLIs)

Precompiles `sm_90a` & `sm_100a` `.so` binaries **on the CPU image builder** (`~15 ms` runtime `.so` load, **zero cold-start `nvcc` latency**) and auto-patches the spawned `vLLM` / `SGLang` GPU worker subprocess via a zero-overhead `.pth` post-import hook when `THEORIC_QWEN38_PATCH=1`:

```python
image = (
    your_existing_vllm_or_sglang_image
    .pip_install(
        "cuda-toolkit[nvcc,cccl,cudart]==13.0.3",  # omit if nvcc is already in your image
        "git+https://github.com/theoriclabs/theoric-qwen38-modal.git",
    )
    .run_commands("theoric-qwen38-precompile --arch sm_90a,sm_100a")
    .env({
        "THEORIC_QWEN38_PATCH": "1",
        "THEORIC_QWEN38_PREFILL": "1",     # accelerates prefill (N up to 2^31-1) + decode
        "THEORIC_QWEN38_GEMM": "1",        # default in v0.5.0: Stream-K fused MLP + w4r1/HMMA linear decode
        # Optional: "auto" (default: Hybrid + short-L 2-kernel) | "hybrid" | "all_fused"
        "THEORIC_QWEN38_FULL_ATTN": "auto",
    })
)
```

### Option B — 2 Lines in Python (`vllm.LLM`, `AsyncLLMEngine`, or `sglang.Engine`)

```python
import theoric_qwen38

theoric_qwen38.patch_vllm()    # call once before vllm.LLM(...) / AsyncLLMEngine(...)
# or:
theoric_qwen38.patch_sglang()  # call once before sglang.Engine(...)
```

---

## 3. Physical NVIDIA H200 Results (`Qwen/Qwen3.8-27B`, 64 Layers, `55.56 GB` BF16)

### End-to-End Throughput & Pure Decode Step Latency (`v0.5.0`, FULL CUDA Graphs, TP=1)

With **`v0.5.0`** (`THEORIC_QWEN38_GEMM=1` default), we attack the **`~90%` BF16 weight-streaming matrix budget** directly via **Persistent Zero-Fence Stream-K** fused `MLP Gate+Up+SwiGLU` (`HMMA.16816` + O(1) L2 boundary fixup, zero HBM intermediate write), **`4`-Warp-Per-Row (`w4r1`) L1 GEMV** (`B ∈ {1, 2}`), and **`cp.async` HMMA** skinny GEMM (`B ∈ {4, 8, 16}`), alongside full `SGLang 1.0.0` matrix-hook coverage (`Qwen2MoeMLP`, `UnquantizedLinearMethod`, merged `[16480, 5120]` GDN `in_proj`, and `LogitsProcessor._compute_lm_head`):

| Framework & Batch | Stock E2E (`tok/s`) | Theoric `v0.5.0` E2E (`tok/s`) | **E2E Gain** | Stock Decode Step | Theoric `v0.5.0` Step | **Saved / Step** | Pure Decode (`tok/s`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`vLLM 0.35.0` (`B=1`)** | `68.91` | **`74.47`** | **`+8.07%`** | `14.458 ms` | **`13.357 ms`** | **`-1,101 µs`** | **`74.87`** |
| **`vLLM 0.35.0` (`B=2`)** | `135.22` | **`140.66`** | **`+4.02%`** | `14.619 ms` | **`14.031 ms`** | **`-588 µs`** | **`142.54`** |
| **`vLLM 0.35.0` (`B=4`)** | `265.65` | **`280.53`** | **`+5.60%`** | `14.884 ms` | **`14.072 ms`** | **`-812 µs`** | **`284.25`** |
| **`vLLM 0.35.0` (`B=8`)** | `513.22` | **`539.97`** | **`+5.21%`** | `15.416 ms` | **`14.630 ms`** | **`-786 µs`** | **`546.83`** |
| **`vLLM 0.35.0` (`B=16`)** | `965.88` | **`999.20`** | **`+3.45%`** | `16.141 ms` | **`15.582 ms`** | **`-559 µs`** | **`1,026.82`** |
| **`SGLang 1.0.0` (`B=1`)** | `69.54` | **`74.08`** | **`+6.53%`** | `14.052 ms` | **`13.171 ms`** | **`-881 µs`** | **`75.92`** |
| **`SGLang 1.0.0` (`B=2`)** | `134.05` | **`139.56`** | **`+4.11%`** | `14.212 ms` | **`13.639 ms`** | **`-573 µs`** | **`146.64`** |
| **`SGLang 1.0.0` (`B=4`)** | `263.24` | **`276.64`** | **`+5.09%`** | `14.493 ms` | **`13.819 ms`** | **`-674 µs`** | **`289.46`** |
| **`SGLang 1.0.0` (`B=8`)** | `503.06` | **`533.28`** | **`+6.01%`** | `15.236 ms` | **`14.351 ms`** | **`-885 µs`** | **`557.45`** |
| **`SGLang 1.0.0` (`B=16`)** | `925.85` | **`966.93`** | **`+4.44%`** | `15.938 ms` | **`15.209 ms`** | **`-729 µs`** | **`1,051.98`** |

> **Breaking the Amdahl Wall (`-559` to `-1,101 µs/step`):** Prior `v0.4.0` non-GEMM fusions saved `-207` to `-533 µs/step` (`+1.44%–3.32%`) because BF16 weight streaming through `cuBLASLt` accounted for `~90%` of the step. In **`v0.5.0`**, isolated Cold-L2 `32 ns` CUPTI sweeps across all `257` matrix ops/step save **`-2,020.3 µs/step` (`+15.05%`) at `B=1`** and **`-781.2` to `-968.2 µs/step` (`+5.31%–6.69%`) across `B=2..16`** (17/17 bit-exact TSim-to-H200 `SHA-256` parity; `32/32` exact greedy token ID parity after `2,048`-token prefill in both `vLLM 0.35.0` and `SGLang 1.0.0`).

### Isolated Cold-L2 Matrix-Streaming CUPTI Speedups on Physical H200 (`v0.5.0`, `32 ns` CUPTI)

| Decode Batch `B` | Stock Matrix Step (`ms`) | Theoric `v0.5.0` Matrix Step (`ms`) | **Matrix Saved / Step** | **Matrix Speedup** | Primary Winning Kernels (`MLP Gate+Up+SwiGLU` / `MLP Down` / `Linear`) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`B = 1`** | `15.444` | **`13.424`** | **`-2,020.3 µs`** | **`1.151×` (`+15.05%`)** | `mlp_gate_up_swiglu_l1_m1` (`3.89 TB/s`) / `gemv_l1_m1` / `gemv_l1_w4r1_m1` |
| **`B = 2`** | `15.430` | **`14.462`** | **`-968.2 µs`** | **`1.067×` (`+6.69%`)** | `streamk_mlp_gate_up_swiglu_m16_bn32` (`G=396`) / `gemv_l1_w4r1_m4` / `gemv_l1_m4` |
| **`B = 4`** | `15.465` | **`14.666`** | **`-798.8 µs`** | **`1.055×` (`+5.45%`)** | `streamk_mlp_gate_up_swiglu_m16_bn32` (`G=396`) / `cpasync_hmma_m16_bn32` / tuned `cuBLASLt` |
| **`B = 8`** | `15.483` | **`14.702`** | **`-781.2 µs`** | **`1.053×` (`+5.31%`)** | `streamk_mlp_gate_up_swiglu_m16_bn32` (`G=264`) / `cpasync_hmma_m16_bn32` / tuned `cuBLASLt` |
| **`B = 16`** | `15.686` | **`14.878`** | **`-808.0 µs`** | **`1.054×` (`+5.43%`)** | `streamk_mlp_gate_up_swiglu_m16_bn32` (`G=264`) / `cpasync_hmma_m16_bn32` / tuned `cuBLASLt` |

### End-to-End 64-Layer Prefill / TTFT Latency & Throughput on Physical H200 (`v0.4.0`, Uncached `TP=1`)

Measured with prefix/radix caching disabled (`enable_prefix_caching=False` / `disable_radix_cache=True`) and unique token IDs per trial so every measurement executes the full 64-layer prefill + first-token step:

| Framework & Prompt `(B, N)` | Total Tokens | Stock TTFT (`ms`) | Theoric TTFT (`ms`) | **TTFT Saved** | Stock Prefill (`tok/s`) | Theoric Prefill (`tok/s`) | **Prefill Gain** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`SGLang 1.0.0` (`B=1, N=512`)** | `512` | `93.66` | **`89.81`** | **`-3.85 ms`** | `5,466.3` | **`5,701.0`** | **`+4.29%`** |
| **`SGLang 1.0.0` (`B=1, N=2048`)** | `2,048` | `171.85` | **`170.30`** | **`-1.55 ms`** | `11,917.1` | **`12,026.1`** | **`+0.91%`** |
| **`SGLang 1.0.0` (`B=1, N=4096`)** | `4,096` | `343.32` | **`340.21`** | **`-3.11 ms`** | `11,930.6` | **`12,039.6`** | **`+0.91%`** |
| **`SGLang 1.0.0` (`B=4, N=2048`)** | `8,192` | `670.18` | **`665.57`** | **`-4.61 ms`** | `12,223.5` | **`12,308.3`** | **`+0.69%`** |
| **`vLLM 0.35.0` (`B=1, N=512`)** | `512` | `69.14` | **`67.36`** | **`-1.78 ms`** | `7,405.6` | **`7,600.8`** | **`+2.64%`** |
| **`vLLM 0.35.0` (`B=1, N=2048`)** | `2,048` | `170.35` | **`170.20`** | **`-0.15 ms`** | `12,022.6` | **`12,032.7`** | **`+0.08%`** |
| **`vLLM 0.35.0` (`B=1, N=4096`)** | `4,096` | `337.96` | **`337.10`** | **`-0.86 ms`** | `12,119.9` | **`12,150.6`** | **`+0.25%`** |
| **`vLLM 0.35.0` (`B=4, N=2048`)** | `8,192` | `663.78` | **`651.51`** | **`-12.27 ms`** | `12,341.4` | **`12,574.0`** | **`+1.88%`** |

> **Long-Context Prefill → Decode Parity & Non-GEMM Share:** A `2,048`-token prefill followed by `32`-token greedy decode matches stock **`32/32` (`100%`) exact token IDs** in **both `vLLM 0.35.0` and `SGLang 1.0.0`**. At `N ≥ 2048`, Tensor Core `cuBLASLt` BF16 GEMMs (`2 × 27B × N` FLOPs at `~850 TFLOP/s`), `FlashAttn-3` varlen WGMMA, and `fla` `chunk_gated_delta_rule` WY chunks account for `~91–95%` of TTFT; across the remaining non-GEMM prefill budget, `v0.4.0` cuts 64-layer non-GEMM prefill latency by **`1.55×–3.16×` (`-8.40` to `-11.45 ms`) on H200** and **`2.00×–2.60×` (`-9.55` to `-16.26 ms`) on B200**.

### Head-to-Head Prefill Kernel Latencies on Physical H200 (`sm_90a`) & B200 (`sm_100a`) (`v0.4.0`, Zero Spills)

All prefill kernels compile with **`0` bytes stack frame, `0` bytes spill stores, `0` bytes spill loads** on both `sm_90a` and `sm_100a` and pass `torch.testing.assert_close` (including bit-exact `DS` and `SD` rolling `conv_state` updates on ragged `query_start_loc` batches):

| Prefill Sub-Workload (`Calls/Prefill`) | Baseline Replaced | H200 Cold-L2 (`N=512` / `2048` / `4096`) | H200 In-Graph (`N=512` / `2048` / `4096`) | B200 Cold-L2 (`N=512` / `2048` / `4096`) | B200 In-Graph (`N=512` / `2048` / `4096`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`causal_conv1d_prefill_silu`** (`48×`) | `SGLang` / `vLLM` Triton `causal_conv1d_fn` (`strided [N, 16480]`, zero `.contiguous()`) | **`11.20×`** (`15.0 µs`) / **`5.47×`** (`38.3 µs`) / **`3.82×`** (`67.8 µs`) *(`11.99×` @ `128`)* | **`22.26×`** (`7.6 µs`) / **`5.98×`** (`33.7 µs`) / **`4.10×`** (`62.8 µs`) *(**`44.21×`** @ `128`)* | **`8.61×`** (`23.8 µs`) / **`6.27×`** (`35.9 µs`) / **`4.41×`** (`62.5 µs`) *(`8.89×` @ `128`)* | **`26.81×`** (`8.0 µs`) / **`9.02×`** (`25.7 µs`) / **`4.83×`** (`57.2 µs`) *(**`44.48×`** @ `128`)* |
| **`qkv_rmsnorm_mrope_kvcache` Prefill** (`16×`) | `2→1` vs `fused_qk_rmsnorm_rope_gate` + `reshape_and_cache_flash` (writes `k_out` + paged `KV`) | **`2.36×`** (`21.5 µs`) / **`1.62×`** (`51.5 µs`) / **`1.57×`** (`99.8 µs`) *(`2.57×` @ `128`)* | **`1.62×`** (`11.6 µs`) / **`1.70×`** (`45.7 µs`) / **`1.58×`** (`95.6 µs`) | **`2.09×`** (`30.6 µs`) / **`1.47×`** (`48.1 µs`) / **`1.46×`** (`89.0 µs`) *(`2.11×` @ `128`)* | **`1.38×`** (`11.7 µs`) / **`1.58×`** (`40.8 µs`) / **`1.54×`** (`80.5 µs`) |
| **`sliced_swiglu` Prefill** (`64×`) | `[N, 34816] → [N, 17408]` `blockIdx.x=tok` 2D grid vs `vLLM` C++ `silu_and_mul` | **`1.13×`** (`19.5 µs`) / **`1.14×`** (`56.3 µs`) / **`1.13×`** (`104.7 µs`) | **`1.27×`** (`13.6 µs`) / **`1.15×`** (`51.2 µs`) / **`1.13×`** (`99.5 µs`) *(`1.69×` @ `128`)* | **`1.64×`** (`16.5 µs`) / **`2.08×`** (`37.9 µs`) / **`2.13×`** (`68.6 µs`) | **`2.69×`** (`6.8 µs`) / **`2.29×`** (`32.2 µs`) / **`2.27×`** (`62.4 µs`) |
| **`gdn_prefill_gating`** (`48×`) | `192`-thread (`96×` fewer CTAs, PTX `ex2`/`lg2`) vs `SGLang` Triton `fused_gdn_gating` | **`1.08×`** (`14.1 µs`) / **`1.17×`** (`11.3 µs`) / **`1.74×`** (`11.7 µs`) | **`1.13×`** (`3.2 µs`) / **`2.72×`** (`3.38 µs`) / **`4.76×`** (`3.49 µs`) | `1.01×` / **`1.05×`** (`22.1 µs`) / **`1.18×`** (`22.9 µs`) | `1.00×` / **`2.04×`** (`3.95 µs`) / **`3.70×`** (`3.95 µs`) |
| **`gdn_prefill_post_conv_prep`** (`48×`) | 4-tok pipelined `Q/K` L2Norm + `V` split + gating vs `vLLM` Triton `fused_post_conv_prep` | **`1.70×`** (`21.3 µs`) / **`1.25×`** (`28.4 µs`) / **`1.06×`** (`49.5 µs`) *(`1.60×` @ `128`)* | `0.93×` / **`1.01×`** (`24.4 µs`) / **`1.05×`** (`45.3 µs`) | **`1.45×`** (`33.2 µs`) / **`1.41×`** (`36.2 µs`) / **`1.35×`** (`37.9 µs`) *(`1.48×` @ `128`)* | `1.00×` / `0.94×` / `0.95×` |
| **`gdn_prefill_fused_conv_prep`** (`48×`) | `2→1` fused `conv1d + SiLU + L2Norm + gating` (adaptive vs `vLLM` C++ `DS` & Triton `SD`) | **`3.91×–7.16×`** vs `SD` fallback (`312.1 → 79.8 µs` @ `4096`); delegates to C++ on eager `DS` | **`1.32×`** @ `N=128` (`6.7 → 5.1 µs`); `1.00×` @ `N=512` | **`4.62×–6.06×`** vs `SD` fallback (`326.5 → 70.7 µs` @ `4096`); delegates to C++ on eager `DS` | **`1.29×`** @ `N=128` (`7.2 → 5.6 µs`); `0.99×` @ `N=512` |
| **`rmsnorm_gated_silu` Prefill** (`48×`) | Strided 3D `Z` (`stride 16480`) vs `vLLM` Triton `fused_gdn_gated_rms_norm` | **`1.78×`** (`11.2 µs`) / `0.98×` (`26.1 µs`) / `0.98×` (`45.2 µs`) *(**`2.10×`** @ `128`)* | **`1.93×`** (`4.86 µs`) / `0.97×` / `0.98×` *(**`2.04×`** @ `128`)* | **`1.73×`** (`16.9 µs`) / **`1.29×`** (`22.2 µs`) / `0.95×` *(**`1.73×`** @ `128`)* | **`1.78×`** (`4.76 µs`) / **`1.15×`** (`13.4 µs`) / `0.99×` *(**`1.90×`** @ `128`)* |
| **`rmsnorm1_inplace` + `attn_sigmoid_gate`** (`129×` + `16×`) | FlashInfer `gemma_fused_add_rmsnorm` (`D=5120`) + Triton `fused_sigmoid_gate_mul` (`D=6144`) | `rmsnorm1`: **`1.02×–1.05×`**; `gate`: **`1.25×`** (`512`) / **`1.04×`** (`4096`, **`1.67×`** @ `128`) | `rmsnorm1`: **`1.15×`** (`128`), **`1.02×`** (`4096`); `gate`: **`1.02×–1.11×`** | `rmsnorm1`: **`1.06×–1.11×`**; `gate`: **`1.56×`** (`512`) / **`1.24×`** (`2048`) / **`1.07×`** (`4096`) | `rmsnorm1`: **`1.14×`** (`128`), **`1.07×`** (`2048`); `gate`: **`1.12×–1.34×`** |
| **64-Layer Non-GEMM Total (`SGLang` Path)** | All `369` non-GEMM prefill launches (`Cold-L2`) | **`2.66×`** (`13.57 → 5.10 ms`) / **`1.80×`** (`21.25 → 11.79 ms`) / **`1.55×`** (`32.40 → 20.95 ms`, **`-11.45 ms`**) | *(`3.16×`, `12.29 → 3.89 ms`, **`-8.40 ms`** @ `N=128`)* | **`2.60×`** (`17.44 → 6.70 ms`) / **`2.29×`** (`22.61 → 9.86 ms`) / **`2.00×`** (`32.56 → 16.30 ms`, **`-16.26 ms`**) | *(`2.47×`, `16.04 → 6.49 ms`, **`-9.55 ms`** @ `N=128`)* |
| **64-Layer Non-GEMM Total (`vLLM` Path)** | All `321` non-GEMM prefill launches (`Cold-L2`, adaptive `DS`/`SD`) | **`1.08×`** (`5.57 → 5.13 ms`) / **`1.08×`** (`12.42 → 11.54 ms`) / **`1.06×`** (`22.17 → 20.97 ms`; **`1.62×` / `-12.99 ms` on `SD`**) | *(`1.15×`, `4.46 → 3.89 ms` @ `N=128`)* | **`1.20×`** (`7.69 → 6.42 ms`) / **`1.33×`** (`12.21 → 9.21 ms`) / **`1.31×`** (`20.46 → 15.60 ms`, **`-4.86 ms`**; **`2.16×` / `-18.11 ms` on `SD`**) | *(`1.03×` @ `N=128`)* |

### 16-Layer Full-Attention (`Qwen3NextAttention`, `24Q / 4KV` `6:1` GQA, `D = 256`) Pipeline

`v0.3.0` fuses across the KV-cache write and GQA decode attention boundary (`80` stock launches/tok → `64` in **Hybrid** `qkv_rmsnorm_mrope_kvcache + FA3 + gate` or `32` in **All-Fused 2-Kernel** `qkv_rmsnorm_mrope_kvcache + paged_gqa_decode_gated` with self-resetting atomic Split-KV semaphores):

| `(B, L)` Regime | H200 Stock `4`-Op (`FA3`, `80k`) | H200 All-Fused `2`-K (`32k`) | H200 Hybrid `KV+FA3` (`64k`) | **H200 Adaptive Best** | **B200 (`sm_100a`) Adaptive Best** |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`B=1, L=128`** | `250.97 µs` | **`158.33 µs` (`1.59×`)** | `209.24 µs` (`1.20×`) | **`-92.6 µs/tok` (`1.59×`)** | **`-110.6 µs/tok` (`1.63×`)** |
| **`B=1, L=512`** | `279.26 µs` | **`212.67 µs` (`1.31×`)** | `237.98 µs` (`1.17×`) | **`-66.6 µs/tok` (`1.31×`)** | **`-92.2 µs/tok` (`1.40×`)** |
| **`B=1, L=1024`** | `286.68 µs` | `248.86 µs` (`1.15×`) | **`244.79 µs` (`1.17×`)** | **`-41.9 µs/tok` (`1.17×`)** | **`-84.1 µs/tok` (`1.31×`)** |
| **`B=1, L=4096`** | `337.13 µs` | `417.77 µs` (`0.81×`) | **`296.21 µs` (`1.14×`)** | **`-40.9 µs/tok` (`1.14×`)** | **`-38.5 µs/tok` (`1.07×`)** *(2-K: `1.38×`)* |
| **`B=8, L=128`** | `269.50 µs` | **`186.68 µs` (`1.44×`)** | `224.81 µs` (`1.20×`) | **`-82.8 µs/tok` (`1.44×`)** | **`-182.4 µs/tok` (`1.90×`)** |
| **`B=8, L=256`** | `317.01 µs` | **`228.20 µs` (`1.39×`)** | `272.50 µs` (`1.16×`) | **`-88.8 µs/tok` (`1.39×`)** | **`-162.0 µs/tok` (`1.66×`)** |
| **`B=8, L=512`** | `324.38 µs` | `311.19 µs` (`1.04×`) | **`280.35 µs` (`1.16×`)** | **`-44.0 µs/tok` (`1.16×`)** | **`-38.7 µs/tok` (`1.09×`)** *(2-K: `1.42×`)* |
| **`B=8, L=4096`** | `771.82 µs` | `1447.54 µs` (`0.53×`) | **`725.73 µs` (`1.06×`)** | **`-46.1 µs/tok` (`1.06×`)** | **`-45.6 µs/tok` (`1.05×`)** |

- **FULL CUDA-Graph Behavior (`THEORIC_QWEN38_FULL_ATTN`):**
  - `"auto"` *(default)*: Always activates **Target 1 (`qkv_rmsnorm_mrope_kvcache`)** (`1.64×–1.66×` in-graph on H200, `1.42×–1.49×` on B200; supports arbitrary `block_size` including `vLLM 0.35.0`'s `block_size=832` `LBNHC` and `SGLang`'s `page_size=1`, saving `-41` to `-54 µs/tok` and `-16` launches/tok at all context lengths), and automatically dispatches **All-Fused 2-Kernel (`paged_gqa_decode`)** in eager/piecewise steps within the silicon crossover (`B=1, L≤1024`; `B≤4, L≤512`; `B≤8, L≤256`) or inside FULL CUDA graphs when `max_model_len` is bounded within that regime.
  - `"all_fused"`: Forces the `32`-launch/tok `All-Fused 2-Kernel` pipeline inside FULL CUDA graphs for short-context deployments (`L ≤ 1024`).
  - `"hybrid"`: Uses `qkv_rmsnorm_mrope_kvcache + FA3 + gate` (`64` launches/tok) everywhere.

### Head-to-Head Kernel Latencies on Physical H200 (`vLLM 0.35.0` & `SGLang 1.0.0`)

| Sub-Workload (`Calls/Step`) | Baseline Kernel Replaced | H200 Cold-L2 (`B=1` / `B=8`) | H200 In-CUDAGraph (`B=1` / `B=8` / `B=16`) |
| :--- | :--- | :--- | :--- |
| **Fused Post-Conv GDN Super-Kernel** (`48×`) | `vLLM`: `split_ba` + `fla` Triton (`210` regs, `3.1%` occ.) + Triton `fused_gdn_gated_rms_norm` | **`4.78×`** (`64.7 → 13.5 µs`) / **`3.19×`** (`66.4 → 20.8 µs`) | **`1.16×` at `B=8`** (`11.31 → 9.74 µs`) + `-48` to `-144` launches/step |
| **SGLang 4-Op → 2-Op Zero-Copy GDN Chain** (`48×`) | `SGLang`: Triton `split_reshape_cat` + `sgl_kernel` CUDA `conv1d` + `fla` Triton + `RMSNormGated` | **`3.12×`** (`179.1 → 57.4 µs`) / **`3.14×`** (`183.6 → 58.5 µs`) | **`1.88×`** (`10.23 → 5.44 µs`) / **`1.81×`** (`20.33 → 11.25 µs`) / **`1.26×`** + `-96` launches/step |
| **Causal Conv1d + SiLU (`D=10240, K=4`)** (`48×`) | `vLLM` Triton `_causal_conv1d_update_kernel` & `sgl_kernel` TVM-FFI CUDA | **`2.63×–2.81×` vs vLLM** (`25.9 → 9.8 µs`) | **`1.16×–1.19×` vs vLLM** (`1.72 → 1.45 µs`); **`1.49×–1.74×` vs `sgl_kernel` CUDA** (`3.42 → 1.97 µs`) |
| **Fused Add + `(1+w)` RMSNorm (`D=5120`)** (`128×`) | FlashInfer / `sgl_kernel` CUDA `gemma_fused_add_rmsnorm` | `~0.9–1.0×` eager (`torch.library` dispatch) | **`1.15×` (`B=1`), `1.28×` (`B=8`), `1.33×` (`B=16`)** (`1.95 → 1.70 µs`) |
| **MLP Sliced SwiGLU (`34816 → 17408`)** (`64×`) | `vLLM` C++ `torch.ops._C.silu_and_mul` & `sgl_kernel` CUDA `silu_and_mul` | **`1.25×` vs vLLM** (`8.75 → 6.98 µs`) | **`3.31×–3.69×` vs vLLM C++** (`4.39 → 1.19 µs`); **`2.33×–2.53×` vs `sgl_kernel` CUDA** (`2.99 → 1.18 µs`) |
| **QK `(1+w)` RMSNorm + Partial MRoPE + Gate** (`16×`) | `vLLM` & `SGLang` Triton `fused_qk_rmsnorm_rope_gate` | **`1.74×` vs vLLM** (`35.1 → 20.1 µs`) | `1.99 → 1.97 µs` (`1.01×`) |
| **Full-Attention Sigmoid Gate (`D=6144`)** (`16×`) | `vLLM` Triton `fused_sigmoid_gate_mul` | **`1.44×` vs vLLM** (`11.2 → 7.8 µs`) | **`1.05×–1.09×` vs vLLM** (`1.26 → 1.16 µs`) |

### Head-to-Head Kernel Latencies on Physical NVIDIA B200 (`sm_100a`, `vLLM 0.35.0`, `3.5 ms` `.so` Load)

| Sub-Workload (`Calls/Step`) | B200 Cold-L2 (`B=1` / `B=8`) | B200 In-CUDAGraph (`B=1` / `B=8` / `B=16`) |
| :--- | :--- | :--- |
| **Fused Post-Conv GDN Super-Kernel** (`48×`) | **`2.37×`** (`24.36 → 10.27 µs`) / **`1.71×`** (`28.05 → 16.42 µs`) | `0.98×` (`B=1`) / **`1.21×` (`B=8`, `9.52 → 7.86 µs`)** / **`1.11×` (`B=16`, `14.82 → 13.30 µs`)** |
| **GDN Recurrence (`gated_delta_rule`)** (`48×`) | **`1.38×`** (`11.28 → 8.20 µs`) / **`1.21×`** (`18.23 → 15.11 µs`) | **`1.08×`** (`2.84 → 2.63 µs`) / **`1.17×`** (`7.96 → 6.83 µs`) / **`1.13×`** (`13.17 → 11.65 µs`) |
| **Causal Conv1d + SiLU (`DS`)** (`48×`) | **`1.33×`** (`8.22 → 6.18 µs`) / **`1.26×`** (`10.24 → 8.14 µs`) | **`1.24×`** (`2.12 → 1.71 µs`) / **`1.21×`** (`2.33 → 1.92 µs`) / **`1.27×`** (`2.69 → 2.12 µs`) |
| **Fused Add + `(1+w)` RMSNorm** (`128×`) | `1.00×` (`B=1`) / **`1.33×`** (`8.17 → 6.17 µs`) | **`1.15×`** (`2.02 → 1.75 µs`) / **`1.34×`** (`2.43 → 1.82 µs`) / **`1.20×`** (`2.43 → 2.02 µs`) |
| **GDN Output `RMSNormGated` + SiLU** (`48×`) | `1.00×` / `1.02×` | **`1.16×`** (`1.50 → 1.30 µs`) / **`1.07×`** (`1.61 → 1.51 µs`) / **`1.14×`** (`1.71 → 1.51 µs`) |
| **MLP Sliced SwiGLU** (`64×`) | **`1.67×`** (`10.26 → 6.16 µs`) / **`1.66×`** (`10.26 → 6.17 µs`) | **`3.11×`** (`4.38 → 1.41 µs`) / **`2.97×`** (`4.48 → 1.51 µs`) / **`2.85×`** (`4.58 → 1.61 µs`) |
| **QK `(1+w)` RMSNorm + Partial MRoPE + Gate** (`16×`) | **`1.94×`** (`12.02 → 6.19 µs`) / **`1.74×`** (`14.27 → 8.21 µs`) | `1.00×` (`2.22 → 2.22 µs`) |

---

## 4. Tensor Datatypes Supported (`Qwen/Qwen3.8-27B`)

- **Activations, weights, `dt_bias [48]`, conv1d rolling state `[slots, 10240, 3]` / `[slots, 3, 10240]`:** `torch.bfloat16` I/O with IEEE-754 `float32` internal accumulation.
- **Gated DeltaNet recurrent state `[slots, 48, 128, 128]` (`3.0 MiB/slot/layer`) & `A_log [48]`:** `torch.float32` (`mamba_ssm_dtype: "float32"`).
- **MRoPE `cos_sin_cache` & `positions`:** Supports both `bfloat16` (`vLLM`) and `float32` (`SGLang`) `cos_sin_cache`, `int32`/`int64` 1D & 2D `[3, B]` `positions`, `1`-indexed (`vLLM` `NULL_BLOCK_ID=0`) and `0`-indexed (`SGLang` `PAD_SLOT_ID=-1`) state slots.
- **Automatic Fallback Safety:** `v0.5.0` accelerates **Matrix-Streaming Decode (`THEORIC_QWEN38_GEMM=1` default for `B ≤ 16`), Prefill (`THEORIC_QWEN38_PREFILL=1` default, scaling up to `2^31 - 1` tokens), and Non-GEMM Decode (`THEORIC_QWEN38_FULL_ATTN=auto`)**. Every patched op checks exact shapes, strides, and `BF16`/`FP32` dtypes and transparently falls back to stock `vLLM`/`SGLang` for `TP > 1`, speculative tree verification, or FP8-quantized epilogues (`THEORIC_QWEN38_GEMM=0` or `THEORIC_QWEN38_PREFILL=0` disables either tier if desired).

---

## 5. How These Kernels Were Discovered Without GPUs (`tsim_search/`)

All 18 CUDA matrix-streaming, decode, and prefill kernel families (`48` `extern "C" __global__` entrypoints in [`theoric_qwen38/csrc/qwen38_27b_kernels.cu`](./theoric_qwen38/csrc/qwen38_27b_kernels.cu)) were discovered, numerically verified (`verify_and_time` + corrupted-output & `qNaN`-poisoned Stream-K buffer negative controls), and variant-ranked on CPU using **[TSim](https://sim.theoric.com)** (`https://api.sim.theoric.com`) — achieving **`44/44` (`100.0%`) bit-exact non-GEMM output `SHA-256` parity**, **`17/17` bit-exact Stream-K / `w4r1` GEMV parity**, and **`Spearman ρ = 1.000` (`0.00%` variant-selection regret)** when transferred to physical NVIDIA H200 `32 ns` CUPTI timers.

See [`tsim_search/README.md`](./tsim_search/README.md) for the full 4-stage methodology, white-box SASS stall attribution, and zero-GPU scripts (`Python stdlib only`, `CUDA_VISIBLE_DEVICES=""`):

```bash
# 1. Instant offline replay of the bundled TSim H200/B200 + physical H200 CUPTI discovery ledger (no API key):
python3 tsim_search/discover_and_verify.py --replay-receipts

# 2. Live zero-GPU remote CUDA compile (POST /v2/compile) + verify_and_time sweep on TSim Cloud
#    (get an API key at https://sim.theoric.com):
TSIM_API_KEY="tsim_..." python3 tsim_search/discover_and_verify.py --live --gpu H200,B200

# 3. Karpathy-style agentic autoresearch iteration on a custom .cu candidate (keep/revert JSONL ledger):
TSIM_API_KEY="tsim_..." python3 tsim_search/discover_and_verify.py --live \
  --workload gated_delta_rule --candidate-cu my_gdn.cu --entry my_gdn_kernel \
  --grid 8,48,1 --block 128,1,1 --ledger results.jsonl
```

---

## License

Apache-2.0 — Copyright 2026 [Theoric Labs](https://theoric.com) (`sim.theoric.com`).
