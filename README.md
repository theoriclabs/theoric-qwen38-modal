# Theoric CUDA Kernels for `Qwen/Qwen3.8-27B` (`v0.6.0`)

Drop-in Hopper (`sm_90a`) and Blackwell (`sm_100a`) CUDA C++ kernels and a zero-GPU simulator optimization suite for **`Qwen/Qwen3.8-27B`** (`55.56 GB` BF16, 64-layer hybrid Gated DeltaNet + Full-Attention), supporting **`vLLM 0.35.0`** and **`SGLang 1.0.0`** on Modal or bare metal.

**Headline end-to-end result on physical NVIDIA H200 (`TP=1`, BF16, CUDA Graphs):** **`+7.60%` throughput (`68.98 -> 74.22 tok/s`, `-1,031 us/step`) and `1,001.03 tok/s` E2E (`1,029.50 tok/s` pure decode) at `B=16` in `vLLM 0.35.0`**, and **`+7.34%` (`67.96 -> 72.95 tok/s`, `-998 us/step`) at `B=1` with `+4.00%` to `+6.51%` across `B=2..16` (plus `100%` positive TTFT gains) in `SGLang 1.0.0`**.

All 50 shipped CUDA kernels were designed, verified against IEEE-754 FP32 reference oracles, and ranked zero-GPU on **Theoric TSim** ([sim.theoric.com](https://sim.theoric.com)) before silicon validation. You can replay every archived simulator-to-silicon receipt offline or iterate on your own kernels against the public TSim API without reserving a GPU.

[Quickstart](#quickstart) · [Benchmarks](docs/benchmarks.md) · [Integration](docs/integration.md) · [Kernel Inventory](docs/kernel-inventory.md) · [Correctness](docs/correctness.md) · [Methodology](docs/methodology.md) · [TSim Recipe](tsim_search/README.md) · [AGENTS.md](AGENTS.md)

---

## End-to-End Performance (Physical NVIDIA H200)

Verified from [tsim_search/receipts/e2e_h200_v060_ab.json](tsim_search/receipts/e2e_h200_v060_ab.json) (generated tokens/s on a single physical NVIDIA H200 SXM, `141 GB` HBM3e, `TP=1`, BF16):

| Batch | Stock vLLM | Theoric vLLM | Gain | Stock SGLang | Theoric SGLang | Gain |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 68.98 | 74.22 | 7.60% | 67.96 | 72.95 | 7.34% |
| 2 | 135.39 | 139.85 | 3.29% | 130.84 | 136.07 | 4.00% |
| 4 | 265.69 | 279.67 | 5.26% | 257.50 | 272.63 | 5.88% |
| 8 | 512.99 | 537.88 | 4.85% | 491.57 | 523.55 | 6.51% |
| 16 | 969.98 | 1001.03 | 3.20% | 904.30 | 955.76 | 5.69% |

### Benchmark Configuration & Methodology

- **Model & hardware:** `Qwen/Qwen3.8-27B` (`55.56 GB` BF16 weights, 64 layers: 48 Gated DeltaNet + 16 Full-Attention, `hidden_size=5120`, `intermediate_size=17408`, `vocab_size=248320`), `TP=1`, single physical NVIDIA H200 SXM, CUDA 13.0.3 (`nvcc`), `theoric-qwen38` `v0.6.0` kernels (`50` zero-spill entrypoints + Cold-L2 auto-tuned `cuBLASLt` `D = A*B + C` residual epilogues).
- **vLLM configuration:** `vllm==0.35.0`, `VLLM_ENABLE_V1_MULTIPROCESSING=0`, `dtype="bfloat16"`, `max_model_len=8192`, `max_num_batched_tokens=8192`, `enable_prefix_caching=False`, `gpu_memory_utilization=0.88`, `max_num_seqs=32`, full CUDA Graphs enabled.
- **SGLang configuration:** `sglang==1.0.0`, `dtype="bfloat16"`, `tp_size=1`, `context_length=8192`, `chunked_prefill_size=8192`, `disable_radix_cache=True`, `mem_fraction_static=0.84`, `cuda_graph_max_bs_decode=16`, `disable_prefill_cuda_graph=True`.
- **Decode protocol & aggregation:** `temperature=0.0`, `ignore_eos=True`, generation lengths `gl=256` (`B=1..8`) and `gl=128` (`B=16`), subtraction baseline `gs=16`, 2 warmup generations (`gs` then `gl`), `5` timed trials per setting, **median** aggregation. End-to-end throughput is `(B * gl) / median(t_long)`; decode step latency is `(median(t_long) - median(t_short)) / (gl - gs)`.

### Distinguishing Performance Metrics

| Metric Class | Measured Result (Physical H200 unless marked TSim) | Scope & Interpretation |
|---|---|---|
| **End-to-end throughput** | `vLLM`: `+7.60%` (`B=1`) to `+3.20%` (`B=16`, **`1,001.03 tok/s`**); `SGLang`: `+7.34%` (`B=1`) to `+5.69%` (`B=16`, up to `+6.51%` at `B=8`) | Full serving loop (`modal_e2e_ab.py`): prompt prefill + decode + scheduling + sampling. |
| **Decode step latency** | `vLLM`: `14.439 -> 13.408 ms` (`-1,031 us`, `B=1`) down to `16.053 -> 15.542 ms` (`-511 us`, `B=16`, `1,029.50 tok/s` pure decode); `SGLang`: `14.376 -> 13.378 ms` (`-998 us`, `B=1`) down to `16.276 -> 15.377 ms` (`-899 us`, `B=16`, `1,040.48 tok/s` pure decode) | Pure per-token step delta via `gl - gs` subtraction. With `THEORIC_QWEN38_GEMM=0` (non-GEMM + prefill only), vLLM `B=1` saves `-227 us/step` (`+1.57%`), so matrix-streaming kernels provide `-804 us/step` of the `-1,031 us` gain. |
| **End-to-end Prefill / TTFT (`v0.6.0`)** | `SGLang` (`100%` positive across all regimes via patched 2D/3D/4D `RMSNormGated`): `B=1,N=512` `103.56 -> 99.63 ms` (`+3.94%`), `B=1,N=2048` `170.04 -> 169.80 ms` (`+0.14%`), `B=1,N=4096` `339.78 -> 337.46 ms` (`+0.69%`), `B=4,N=2048` `659.13 -> 655.29 ms` (`+0.58%`); `vLLM`: `B=1,N=4096` `335.87 -> 333.63 ms` (`+0.67%`), `B=4,N=2048` `657.42 -> 651.25 ms` (`+0.95%`), `B=1,N=512` `60.85 -> 63.08 ms` (`-3.54%`), `B=1,N=2048` `169.94 -> 171.44 ms` (`-0.87%`) | Uncached `max_tokens=1`, 2 warmups, median of 5–7 trials. GEMM-dominated prefill leaves smaller E2E TTFT headroom than isolated non-GEMM prefill microbenchmarks (`1.06x..1.15x` vLLM / `1.55x..3.16x` SGLang Cold-L2 on H200; `1.03x..1.33x` vLLM / `2.00x..2.60x` SGLang on B200). |
| **Individual kernel speedups** | `1.10x..1.24x` on `B=1` matrix projections, `1.04x..1.08x` on `B=2..16` MLP/down, `1.20x..5.48x` Cold-L2 on non-GEMM decode, `1.58x` on 16-layer Full-Attention (`B=1, L=128`) | Isolated per-op CUPTI (`32 ns`) / CUDA-Event microbenchmarks (see Kernel Inventory below). |
| **Estimated 64-layer matrix-weighted latency** | `15.444 -> 13.424 ms` (`-2,020 us`, `1.15x`) at `B=1`; `-781` to `-968 us` (`1.05x..1.07x`) at `B=2..16` | Sum of isolated Cold-L2 CUPTI matrix timings across all 257 projections/step; larger than realized E2E delta because isolated Cold-L2 flushes exceed steady-state L2 reuse and exclude attention + framework overhead. |
| **Simulator predictions (TSim)** | `6.07%` MAPE (`4.47%` median APE) on `v0.5.0` GEMM v2; `11.09%` MAPE (`n=95`) across production suites excl. Target 2; `31/35` (`88.6%`) top-1 ranking accuracy (`0.56%` mean regret) | Modeled virtual silicon cycles (`nvidia/h200_sxm`, `nvidia/b200_sxm`), never mixed with physical GPU timings. |

> **NVIDIA B200 (`sm_100a`) scope note:** Do **not** extrapolate H200 end-to-end throughput numbers to B200. Physical B200 validation currently covers zero-spill `sm_100a` compilation plus isolated non-GEMM decode, 16-layer Full-Attention, and prefill quickstart benchmarks (`modal_v040_h200_b200_quickstart`). Physical B200 matrix-streaming and full 64-layer end-to-end benchmarks have not yet been executed.

---

## Quickstart

### 1. Clone the repository

```bash
git clone https://github.com/theoriclabs/theoric-qwen38-modal.git
cd theoric-qwen38-modal
```

### 2. Run the lightweight Modal kernel benchmark (no checkpoint download)

Exercises representative synthetic `Qwen/Qwen3.8-27B` `v0.5.0` matrix-streaming (`B in {1,2,4,8,16}`), non-GEMM decode, 16-layer Full-Attention, and prefill kernels, checking `torch.testing.assert_close` before reporting Cold-L2 and In-CUDA-Graph latency:

```bash
modal run modal_quickstart.py --gpu H200 --out-json h200_quickstart.json
modal run modal_quickstart.py --gpu B200 --out-json b200_quickstart.json
```

*(Synthetic microbenchmark only — does not download the 55.56 GB checkpoint and does not reproduce the 8.07% full-model E2E throughput result.)*

### 3. Run the complete 64-layer end-to-end benchmark (downloads 55.56 GB checkpoint)

```bash
modal run modal_e2e_ab.py --framework both --out-json e2e_h200_ab.json
```

### 4. Integrate into an existing `vLLM` endpoint

In a Modal image (or any container with `vllm==0.35.0` + CUDA 13.0) — see [modal_serve.py](modal_serve.py):

```python
image = (
    base_vllm_image
    .run_commands(
        "pip install --no-deps --no-build-isolation git+https://github.com/theoriclabs/theoric-qwen38-modal.git",
        "theoric-qwen38-precompile --arch sm_90a,sm_100a",
    )
    .env({"THEORIC_QWEN38_PATCH": "1"})  # lazy .pth hook patches vLLM GPU workers automatically
)
```

Or in Python before `vllm.LLM(...)` / `AsyncLLMEngine(...)`:

```python
import theoric_qwen38
theoric_qwen38.patch_vllm()
```

### 5. Integrate into an existing `SGLang` endpoint

```bash
pip install --no-deps --no-build-isolation git+https://github.com/theoriclabs/theoric-qwen38-modal.git
theoric-qwen38-precompile --arch sm_90a,sm_100a
THEORIC_QWEN38_PATCH=sglang python3 -m sglang.launch_server --model-path Qwen/Qwen3.8-27B --dtype bfloat16
```

Or in Python inside the worker before `sglang.Engine(...)`: `import theoric_qwen38; theoric_qwen38.patch_sglang()`.

### 6. Evaluate and optimize kernels using TSim without a GPU

```bash
# Offline receipt replay — zero GPU, zero API key, zero checkpoint
python3 tsim_search/discover_and_verify.py --replay-receipts
python3 tsim_search/agent_opt_example.py --replay

# Live zero-GPU compilation & verification on TSim Cloud (get a key at https://sim.theoric.com)
TSIM_API_KEY="tsim_..." python3 tsim_search/discover_and_verify.py --live --family matrix --gpu H200,B200
TSIM_API_KEY="tsim_..." python3 tsim_search/agent_opt_example.py --live --gpu H200,B200
```

### Requirements Matrix

| Command | Requires GPU? | Requires 55.56 GB Checkpoint? | Requires `TSIM_API_KEY`? |
|---|:---:|:---:|:---:|
| `python3 tsim_search/discover_and_verify.py --replay-receipts` | No | No | No |
| `python3 tsim_search/agent_opt_example.py --replay` | No | No | No |
| `python3 -m unittest discover -s tests` | No | No | No |
| `TSIM_API_KEY=... python3 tsim_search/discover_and_verify.py --live` | No | No | Yes |
| `modal run modal_quickstart.py` | Modal H200/B200 | No (synthetic BF16) | No |
| `modal run modal_e2e_ab.py` | Modal H200 | **Yes** (`Qwen/Qwen3.8-27B`) | No |

---

## Kernel Inventory (`50` Shipped CUDA Entrypoints across `21` Families + `cuBLASLt` Fallback)

All 50 entrypoints in [theoric_qwen38/csrc/qwen38_27b_kernels.cu](theoric_qwen38/csrc/qwen38_27b_kernels.cu) compile with `0` bytes stack frame and `0` register spills on both `sm_90a` and `sm_100a`.

| Qwen Sub-Workload (`Calls/Step`) | Optimized Kernel(s) | Stock Baseline Replaced | Hardware Support | Measured Speedup (Physical Silicon) |
|---|---|---|---|---|
| **MLP Gate+Up+SwiGLU** (`64×`, `34816×5120`) | `mlp_gate_up_swiglu_l1_m1` (`B=1`), 2-launch `streamk_mlp_gate_up_swiglu_m16_bn32` + `fixup` (`B=2..12`), 1-launch `sk1k_mlp_gate_up_swiglu_m16_bn32` (`G=544`, `B=13..16`) | cuBLASLt GEMM + `silu_and_mul` | H200 verified; B200 compiled + TSim | H200 CUPTI: **`1.10x`** (`B=1`, `3,888 GB/s`), **`1.04x..1.05x`** (`B=2..16`, `-64` fixup launches at `B=13..16`) |
| **MLP Down Projection** (`64×`, `5120×17408`) | `gemv_l1_m1` (`B=1`), `cpasync_v6_hmma_m16_bn32` (`B=2` no-res) & `cpasync_hmma_m16_bn32` (`ns=4`, `B=2..16`) | cuBLASLt / `at::matmul` | H200 verified; B200 compiled + TSim | H200 CUPTI: **`1.16x`** (`1.19x` +res `B=1`), **`1.04x..1.08x`** (`B=2..16`) |
| **GDN Input Projection** (`48×`, `16480×5120`) | `gemv_l1_w4r1_m1` (`B=1`), `gemv_l1_m4` (`B=2`), Cold-L2 auto-tuned `cuBLASLt` (`B=3..32`) | Stock `at::matmul` | H200 verified; B200 compiled + TSim | H200 CUPTI: **`1.24x`** (`B=1`), **`1.15x`** (`B=2`), **`1.13x..1.15x`** (`B=4..32`) |
| **Output Projections** (`64×`, `5120×6144`) | `gemv_l1_w4r1_m1` (`B=1`), `cpasync_warpk4_m16_bn8` (`B=2`), stock fallback (`B>=3`) | Stock `at::matmul` | H200 verified; B200 compiled + TSim | H200 CUPTI: **`1.23x`** (`B=1`, `23.10 -> 18.72 us`) |
| **Full-Attn QKV Proj** (`16×`, `14336×5120`) | `gemv_l1_w4r1_m1` (`B=1`), `gemv_l1_m4` (`B=2`), cached `cuBLASLt` (`B=9..16`) | Stock `at::matmul` | H200 verified; B200 compiled + TSim | H200 CUPTI: **`1.17x`** (`B=1`, `45.57 -> 38.85 us`), `1.02x` (`B=16`) |
| **LM Head** (`1×`, `248320×5120`) | Shape-cached `cuBLASLt` (`B<=32` in SGLang `LogitsProcessor`) | Default PyTorch `matmul` | H200 verified | H200 CUPTI: **`1.07x..1.09x`** (`623.5 -> 580.0 us` at `B=1`) |
| **RMSNorm (1/2/3-in)** (`129×`, `D=5120`) | `rmsnorm{0,1,1_inplace,3}_b640_v8` (single-pass 640 threads, zero reloads) | FlashInfer `gemma_fused_add_rmsnorm` | H200 + B200 verified | H200 Cold/Graph (`B=1`): `1.20x` / `1.15x`; B200: `1.01x` / `1.15x` |
| **Causal Conv1d + SiLU** (`48×`, `D=10240, K=4`) | `conv1d_ds_g40_b64_c4` (DS), `conv1d_flex_g80_b64_c2` (SD/strided) | vLLM Triton `causal_conv1d_update` | H200 + B200 verified | H200 Cold/Graph (`B=1`): **`3.14x`** / `1.19x`; B200: **`2.46x`** / `1.18x` |
| **GDN 4-into-1 Super-Kernel** (`48×`, `16K/48V, D=128`) | `gdn_fused_flex_b{512,256}` (fused BA unpack + state update + RMSNormGated + SiLU) | 4 separate Triton/PyTorch ops | H200 + B200 verified | H200 Cold (`B=1`): **`5.48x`** (`59.96 -> 10.94 us`, `-190` launches); B200: **`4.32x`** |
| **Full-Attn 2-Kernel / Hybrid** (`16×`, `24Q/4KV, D=256`) | `qkv_mrope_kvcache_flex_*` + adaptive `gqa6_d256_flex_{1split,atomic_splitk}` / FA3+in-place sigmoid | Triton QK-RoPE + KV-cache + FA3/FA2 + Triton sigmoid | H200 + B200 verified | 16-layer pipeline (`B=1, L=128`): **`1.58x`** H200, **`1.71x`** B200; `1.14x..1.15x` long-ctx |
| **Sliced SwiGLU & Sigmoid Gate** (`64×` / `16×`) | `swiglu_2d_*` (2D grid + `MUFU.TANH`), `sigmoid_gate_*` | vLLM C++ `silu_and_mul` / Triton sigmoid | H200 + B200 verified | H200 Graph (`B=1`): **`3.67x`** SwiGLU, `1.09x` Sigmoid; B200: **`3.08x`** / `1.13x` |
| **Prefill Kernels** (`4` dedicated + `5` shared) | `causal_conv1d_prefill_silu`, `gdn_prefill_{fused_conv_prep,post_conv_prep,gating}` | Triton `causal_conv1d_fn`, vLLM C++ `gdn_prefill_conv`, SGLang Triton gating | H200 + B200 verified | Isolated Cold-L2 (`N=4096`): **`3.82x`** H200 / **`4.41x`** B200 on conv1d; 64L SGLang non-GEMM **`1.55x..3.16x`** H200, **`2.00x..2.60x`** B200 |

---

## How We Optimized These Kernels

Every kernel followed the same zero-GPU **TSim Autoresearch Loop** (reproducible via `tsim_search/`):

1. **Compile & Inspect SASS:** Submit CUDA C++ to TSim (`POST /v2/compile`) targeting `nvidia/h200_sxm` (`sm_90a`) and `nvidia/b200_sxm` (`sm_100a`); reject any candidate with register spills (`spill_bytes > 0`).
2. **Verify Numerics with `qNaN`-Poisoned Outputs:** Run `verify_and_time` against pure-Python IEEE-754 FP32 reference oracles (`tsim_search/oracles.py`), pre-filling `Y` and Stream-K `SK_PART` workspaces with quiet NaNs (`0x7FC0` / `0x7FC00000`) to catch uninitialized writes, boundary bugs, and stale-workspace reads without `cudaMemsetAsync`.
3. **Diagnose SASS Bottlenecks & Rank Variants:** Read `stall_breakdown_pct` (`long_scoreboard`, `fixed_stall`, `barrier`, `cp_async_wait`) and compare modeled cycles across tile/grid variants before touching physical hardware.

### Worked Example — `B=1` `w4r1` BF16 GEMV (`tsim_search/agent_opt_example.py`)

On the `out_proj_6144` / `attn_qkv_proj` `B=1` BF16 GEMV proxy (`M=1, N=640, K=1024`, `qNaN`-poisoned `Y`):

- **Step 0 (`v0_naive_1thread_per_row`, `grid=[5,1,1]`):** `134,215` H200 cycles (`68.331 us`), `long_scoreboard=91.3%` — uncoalesced `K` loads and only 5 CTAs across 132 SMs.
- **Step 1 (`v1_buggy_missing_shfl`):** Intentionally drops the `offset=16` warp shuffle; TSim immediately rejects it (`status=numerical_mismatch`, `max_abs_err=6.0625`).
- **Step 2 (`v2_warp_per_row_vec128`, `grid=[160,1,1]`):** `uint4` 128-bit loads + 5-stage `__shfl_down_sync` cuts H200 cycles `34.4x` to `3,897` cycles (`2.514 us`), `long_scoreboard=81.8%`.
- **Step 3 (`v3_w4r1_4warps_per_row`, `grid=[640,1,1]`):** Assigning 4 warps/row with a 16-byte SMEM cross-warp reduction eliminates SM tail-wave quantization, dropping H200 cycles to **`3,648` (`2.388 us`, `36.79x` vs naive)** and `long_scoreboard` to `72.5%` (and **`129,185 -> 2,943` cycles, `43.90x`** on B200). On physical H200 (`32 ns` CUPTI), `w4r1` achieved **`5/5` bit-exact SHA-256 parity** and delivered **`1.23x`** on full-scale `out_proj_6144` (`5120×6144`) and **`1.17x`** on `attn_qkv_proj` (`14336×5120`).

### Simulator-to-Silicon Summary (Physical H200 `32 ns` CUPTI vs TSim)

Computed directly from [tsim_sim_to_silicon_ledger.json](tsim_search/receipts/tsim_sim_to_silicon_ledger.json) (see [tsim_search/README.md](tsim_search/README.md) for the full 42-row breakdown):

- **Numerical Agreement:** `114/133` (`85.7%`) production checks are **bit-exact SHA-256** (`41/41` Tier1/2, `44/44` Full-Attn, `12/12` GEMM v1 linear, `17/17` GEMM v2 `w4r1` + Stream-K linear) and **`133/133` (`100.0%`) pass tolerance** (`allclose(atol=0.05, rtol=0.04)`). All 19 non-bit-exact cases are fused SwiGLU kernels where hardware `MUFU.TANH` (`tanh.approx.f32`) differs by `<= 1` BF16 ULP (`~1e-4`, `cosine_sim=1.0`) from IEEE-754 `tanhf`.
- **Performance Prediction Accuracy:** **`6.07%` MAPE (`4.47%` median APE)** on `v0.5.0` GEMM v2 (`n=24`), **`10.68%` MAPE** on Tier 1/2 (`n=41`), **`11.09%` MAPE (`n=95`)** across all production Cold-L2 suites excluding Target 2 GQA (`64.41%` MAPE under `graph_cold` conservative L2 modeling; `23.56%` MAPE across all `n=124` production samples).
- **Candidate Ranking Accuracy:** **`31/35` (`88.6%`)** top-1 matches across all production regimes (`0.56%` mean selection regret), including **`8/8` (`Spearman rho = 1.000`, `0.00%` regret)** on `v0.5.0` Stream-K and **`6/6` (`Spearman rho = 1.000`, `0.00%` regret)** on `paged_gqa_decode`.

---

## Correctness and Limitations

- **Supported shapes & precision:** Hardcoded for `Qwen/Qwen3.8-27B` BF16 (`hidden_size=5120`, `intermediate_size=17408`, `24Q/4KV D=256`, `16K/48V D=128`, `conv_dim=10240 K=4`, `vocab_size=248320`) at `TP=1` on Hopper (`sm_90a`) and Blackwell (`sm_100a`) GPUs.
- **Automatic fallback:** Any non-matching tensor shape, `M > 32` linear prefill, `B > 16` custom MLP/HMMA batch, long-context full-attention (`B * L > 2048` in `auto` mode), or `THEORIC_QWEN38_GEMM=0` automatically falls back to stock PyTorch / `cuBLASLt` / `FlashAttention` kernels.
- **End-to-end greedy generation parity (transparent accounting):**
  - On `e2e_h200_v060_ab.json` with `THEORIC_QWEN38_GEMM=1`, the 2,048-token prefill -> 32-token greedy check matches **`32/32` (`True`)** in both `vLLM 0.35.0` and `SGLang 1.0.0`.
  - On the 4 × 128-token greedy short prompts, **`THEORIC_QWEN38_GEMM=0`** (non-GEMM + prefill only) matches **`4/4`** in vLLM, while **`THEORIC_QWEN38_GEMM=1`** records **`3/4` exact matches in vLLM** and **`3/4` exact matches in SGLang** (up from `2/4` in `v0.5.0`). This is expected BF16 non-associativity: custom K-reduction order in `w4r1` / Stream-K / `cuBLASLt` differs by `<= 1` BF16 ULP per projection, which can occasionally flip an argmax tie over 64 layers × 128 autoregressive steps. Set `THEORIC_QWEN38_GEMM=0` if strict stock-GEMM greedy token reproducibility is required over maximum decode throughput.
- **Unsupported configurations:** Tensor parallelism `TP > 1` (sharded `N`/`K` dimensions fall back to stock ops), FP8 / INT4 / AWQ / GPTQ quantized weights, pre-Hopper GPUs (`sm_80`/`sm_89`), and unbenchmarked physical B200 end-to-end serving.
- **Experimental work NOT enabled in production:**
  - *Per-CTA Fused RMSNorm+GEMM*: While `v0.6.0` promoted 1-launch `fence_acq_rel_gpu()` `sk1k_mlp_gate_up_swiglu_m16_bn32_b128` (`G=544` at `B=13..16`) and `cpasync_v6_hmma_m16_bn32_b128` (`B=2` `mlp_down`, `46/46` bit-exact SHA-256 parity on H200 CUPTI), fusing `RMSNorm` into every GEMV/Stream-K CTA duplicated norm work across output-tile CTAs and remained disabled (`0.0 us/step` gain over standalone `rmsnorm1_b640_v8` + projection).
  - *Programmatic Dependent Launch (PDL)*: Modeled-only in TSim (`-21.03%` H200 / `-25.89%` B200 isolated 96-row; `-1.42%` H200 merged 16,480-row with an experimental 96-bit queue; missing-wait hazards caught). Physical GPU validation is pending; **disabled in production** (see `python3 tsim_search/experimental_pdl_demo.py`).
