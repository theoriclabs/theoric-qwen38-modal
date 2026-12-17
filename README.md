# `theoric-qwen38` — Drop-In Hopper (`sm_90a`) & Blackwell (`sm_100a`) CUDA Kernels for `Qwen/Qwen3.8-27B` on Modal

Drop-in CUDA C++ kernels (`H200` / `H100` `sm_90a` and `B200` `sm_100a`) for **`Qwen/Qwen3.8-27B`** (`Qwen3_5ForConditionalGeneration`), discovered on **[TSim](https://sim.theoric.com)** without physical GPUs in the optimization loop and verified end-to-end on physical **NVIDIA H200** in both **`vLLM 0.35.0`** and **`SGLang 1.0.0`** with FULL CUDA graphs.

---

## 1. One-Click Test on Modal (~60s, No 55 GB Checkpoint Download)

```bash
git clone https://github.com/theoriclabs/theoric-qwen38-modal.git
cd theoric-qwen38-modal

# Verify numerical parity (torch.testing.assert_close) + Cold-L2 & In-CUDAGraph speedups
# against live vLLM 0.35.0 / FlashInfer / Triton kernels across B in {1, 8, 16}:
modal run modal_quickstart.py              # NVIDIA H200 (sm_90a)
modal run modal_quickstart.py --gpu B200   # NVIDIA B200 (sm_100a)
```

Want to run the full 64-layer **`Qwen/Qwen3.8-27B` (`55.56 GB` BF16)** end-to-end A/B benchmark or spin up an OpenAI-compatible server?

```bash
# Full 64-layer Qwen/Qwen3.8-27B A/B throughput + greedy token parity on H200:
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

### End-to-End Throughput & Pure Decode Step Latency (FULL CUDA Graphs, TP=1)

| Framework & Batch | Stock E2E (`tok/s`) | Theoric E2E (`tok/s`) | **E2E Gain** | Stock Decode Step | Theoric Decode Step | **Saved / Step** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`vLLM 0.35.0` (`B=1`)** | `68.87` | **`69.86`** | **`+1.44%`** *(up to `+2.29%`)* | `14.452 ms` | **`14.245 ms`** | **`-207` to `-325 µs`** |
| **`vLLM 0.35.0` (`B=8`)** | `512.36` | **`520.18`** | **`+1.53%`** *(up to `+2.79%`)* | `15.404 ms` | **`15.179 ms`** | **`-225` to `-414 µs`** |
| **`vLLM 0.35.0` (`B=16`)** | `955.50` | **`974.74`** | **`+2.01%`** *(up to `+2.47%`)* | `16.281 ms` | **`15.949 ms`** | **`-332` to `-396 µs`** |
| **`SGLang 1.0.0` (`B=1`)** | `69.95` | **`71.47`** | **`+2.17%`** | `13.964 ms` | **`13.676 ms`** | **`-288 µs`** |
| **`SGLang 1.0.0` (`B=8`)** | `505.81` | **`522.12`** | **`+3.22%`** | `15.142 ms` | **`14.673 ms`** | **`-469 µs`** |
| **`SGLang 1.0.0` (`B=16`)** | `928.97` | **`959.85`** | **`+3.32%`** | `15.878 ms` | **`15.345 ms`** | **`-533 µs`** |

> **Why `-288` to `-533 µs/step` is `~27–49%` of the non-GEMM budget:** In BF16, `cuBLASLt` streaming `55.56 GB` of weights takes `~12.35 ms` (`90.4%` of the decode step) and `FlashAttn-3` takes `~0.21 ms` (`1.5%`), leaving `~1.08 ms` (`7.9%`) across all 462 non-GEMM kernel launches. Saving up to **`0.533 ms/step`** removes nearly half of all non-GEMM decode time while maintaining **`100%` (`4/4` prompts, `128/128` tokens)** exact greedy token parity in `vLLM 0.35.0`.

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
- **Automatic Fallback Safety:** Every patched op checks exact shapes, strides, and `BF16`/`FP32` dtypes and transparently falls back to stock `vLLM`/`SGLang` for prefill (`num_tokens > 64`), TP `> 1`, or FP8-quantized epilogues.

---

## 5. How These Kernels Were Discovered Without GPUs (`tsim_search/`)

All 11 CUDA kernel families (`31` `extern "C" __global__` entrypoints in [`theoric_qwen38/csrc/qwen38_27b_kernels.cu`](./theoric_qwen38/csrc/qwen38_27b_kernels.cu)) were discovered, numerically verified (`verify_and_time` + corrupted-output negative controls), and variant-ranked on CPU using **[TSim](https://sim.theoric.com)** (`https://api.sim.theoric.com`) — achieving **`44/44` (`100.0%`) bit-exact output `SHA-256` parity** and **`Spearman ρ = 1.000` (`0.00%` variant-selection regret)** when transferred to physical NVIDIA H200 `32 ns` CUPTI timers.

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
