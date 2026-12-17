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
    .env({"THEORIC_QWEN38_PATCH": "1"})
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

| Framework & Batch | Stock E2E (`tok/s`) | Theoric E2E (`tok/s`) | **E2E Gain** | Stock Decode Step | Theoric Decode Step | **Saved / Step** | **Pure Decode Gain** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`vLLM 0.35.0` (`B=1`)** | `67.71` | **`69.26`** | **`+2.29%`** | `14.696 ms` | **`14.371 ms`** | **`-325 µs`** | **`+2.28%`** |
| **`vLLM 0.35.0` (`B=8`)** | `499.65` | **`513.57`** | **`+2.79%`** | `15.795 ms` | **`15.381 ms`** | **`-414 µs`** | **`+2.70%`** |
| **`vLLM 0.35.0` (`B=16`)** | `941.81` | **`965.04`** | **`+2.47%`** | `16.470 ms` | **`16.074 ms`** | **`-396 µs`** | **`+2.46%`** |
| **`SGLang 1.0.0` (`B=1`)** | `68.33` | **`69.22`** | **`+1.30%`** | `14.320 ms` | **`14.127 ms`** | **`-193 µs`** | **`+1.37%`** |
| **`SGLang 1.0.0` (`B=8`)** | `493.98` | **`507.77`** | **`+2.79%`** | `15.556 ms` | **`15.104 ms`** | **`-452 µs`** | **`+2.99%`** |
| **`SGLang 1.0.0` (`B=16`)** | `907.50` | **`927.85`** | **`+2.24%`** | `16.318 ms` | **`15.888 ms`** | **`-430 µs`** | **`+2.71%`** (`1,007 tok/s`) |

> **Why `-325` to `-452 µs/step` is `~30–42%` of the non-GEMM budget:** In BF16, `cuBLASLt` streaming `55.56 GB` of weights takes `~12.35 ms` (`90.4%` of the decode step) and `FlashAttn-3` takes `~0.21 ms` (`1.5%`), leaving `~1.08 ms` (`7.9%`) across all 462 non-GEMM kernel launches. Saving `0.33–0.45 ms/step` removes over a third of all non-GEMM decode time (matching TSim's `-308 µs` `B=1` and `-358 µs` `B=8` predictions) while maintaining **`639/640` (`99.84%`)** exact greedy token parity across prompts up to `1,871` tokens.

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

## License

Apache-2.0 — Copyright 2026 [Theoric Labs](https://theoric.com) (`sim.theoric.com`).
