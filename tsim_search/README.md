# TSim Zero-GPU Kernel Discovery, Verification & Autoresearch Recipe (`v0.6.0`)

This directory is a self-contained, zero-GPU kernel optimization and verification suite for **`Qwen/Qwen3.8-27B`** built on **Theoric TSim** ([sim.theoric.com](https://sim.theoric.com) / `https://api.sim.theoric.com`).

It covers **all 21 CUDA kernel families (`50/50` shipped `extern "C" __global__` CUDA entrypoints)** in [qwen38_27b_kernels.cu](../theoric_qwen38/csrc/qwen38_27b_kernels.cu) plus the shape-dependent Cold-L2 auto-tuned `cuBLASLt` fallback in [ext.py](../theoric_qwen38/ext.py), using **Python 3.10+ standard library only** (zero PyTorch, zero local CUDA toolkit, zero GPU, zero model checkpoint required).

## Directory Layout

| File | Role |
|---|---|
| [discover_and_verify.py](discover_and_verify.py) | Main CLI: offline receipt replay (`--replay-receipts`), full 21-family workload listing (`--list-workloads`), live TSim compilation + `verify_and_time` across families/workloads/candidates (`--live`), and single-candidate `.cu` autoresearch (`--candidate-cu`) with JSONL experiment logging (`--ledger`). |
| [workloads.py](workloads.py) | Authoritative 21-family `WORKLOAD_CATALOG` (tensor shapes, baselines, oracle/generator metadata, launch configs, production dispatch decisions, and `cuBLASLt` fallback matrix). |
| [oracles.py](oracles.py) | Deterministic IEEE-754 FP32 / BF16 reference oracles and reproducible input generators (including `qNaN`-poisoned `Y` and `SK_PART` workspace builders to prove zero stale-memory reads). |
| [tsim_client.py](tsim_client.py) | Zero-dependency `sim-protocol.v1.json` (`v1.2.0`) client supporting TSim Cloud HTTP (`POST /v2/compile`, `HEAD`/`PUT /v2/blobs/{ref}`, `POST /v2/evaluate`, `GET /v2/hardware`, `GET /healthz`, `GET /v2/whoami`) with backoff retries and RFC 9457 diagnostics. |
| [agent_opt_example.py](agent_opt_example.py) | Self-contained 4-variant B=1 BF16 GEMV optimization loop demonstrating baseline timing, buggy-kernel rejection, `long_scoreboard` stall reduction, winner selection (`w4r1`), and H200 silicon transfer comparison. |
| [experimental_pdl_demo.py](experimental_pdl_demo.py) | Clearly labeled experimental research note & illustrative demo for Programmatic Dependent Launch (PDL) modeled cycles and missing-`griddepcontrol.wait` detection (**disabled in production**). |
| [receipts/tsim_sim_to_silicon_ledger.json](receipts/tsim_sim_to_silicon_ledger.json) | Sanitized, receipt-derived simulator-to-silicon ledger covering Tier 1/2 non-GEMM, Full-Attention, GEMM v1, GEMM v2 (`v0.5.0`), Prefill H200/B200 quickstart, E2E H200 A/B, and experimental V5/PDL notes. |
| [receipts/e2e_h200_v060_ab.json](receipts/e2e_h200_v060_ab.json) | Complete sanitized physical H200 `v0.6.0` end-to-end A/B benchmark receipt (`vLLM 0.35.0` & `SGLang 1.0.0`, `B in {1, 2, 4, 8, 16}`). |
| [receipts/e2e_h200_v050_ab.json](receipts/e2e_h200_v050_ab.json) | Archived physical H200 `v0.5.0` end-to-end A/B benchmark receipt. |

---

## Three Reproducible Workflows

### Workflow A — Offline Receipt Replay (No GPU, No API Key, No Checkpoint)

Works immediately from a fresh clone on any CPU machine:

```bash
# Replay all archived TSim + physical H200/B200 receipts (clearly labeled as archived)
python3 tsim_search/discover_and_verify.py --replay-receipts

# Filter to a specific family group: matrix | non_gemm | full_attn | prefill | experimental
python3 tsim_search/discover_and_verify.py --replay-receipts --family matrix

# Machine-readable aggregate statistics (numerical vs timing vs ranking accuracy)
python3 tsim_search/discover_and_verify.py --replay-receipts --json

# Inspect all 21 CUDA kernel families & 50 shipped CUDA entrypoints
python3 tsim_search/discover_and_verify.py --list-workloads
```

### Workflow B — Live Zero-GPU Simulator Evaluation (`https://api.sim.theoric.com`)

Obtain an API key at [sim.theoric.com](https://sim.theoric.com) and export `TSIM_API_KEY` (never commit keys to git):

```bash
export TSIM_API_KEY="tsim_..."

# 1. Evaluate a single workload (e.g., 2-launch Persistent Zero-Fence Stream-K MLP at B=4)
python3 tsim_search/discover_and_verify.py --live \
  --workload streamk_mlp_gate_up_swiglu --gpu H200,B200 --batches 4

# 2. Evaluate a single candidate kernel within a workload and dump the sim-protocol.v1 manifest
python3 tsim_search/discover_and_verify.py --live \
  --workload gemv_l1_w4r1 --candidate gemv_l1_w4r1_m1_b128 \
  --gpu H200 --batches 1 --dump-manifest /tmp/gemv_manifest.json

# 3. Evaluate a complete family group (matrix | non_gemm | full_attn | prefill)
python3 tsim_search/discover_and_verify.py --live --family matrix --gpu H200,B200 --batches 1,4

# 4. Evaluate all 21 CUDA families across H200 and B200
python3 tsim_search/discover_and_verify.py --live --gpu H200,B200 --batches 1,4

# 5. Evaluate your own custom CUDA kernel file against a Qwen workload oracle and log keep/revert/reject
python3 tsim_search/discover_and_verify.py --live \
  --workload gemv_l1_w4r1 \
  --candidate-cu ./my_gemv.cu --entry my_gemv_kernel \
  --abi nosplit8 --grid 640,1,1 --block 128,1,1 --batches 1 \
  --hypothesis "Test 8-warp-per-row GEMV with float4 loads" \
  --ledger ./experiments.jsonl
```

#### Public TSim API v2 Contract (`sim-protocol.v1.json` v1.2.0)

| Endpoint | Purpose | Notes |
|---|---|---|
| `GET /healthz` | Service liveness check (no auth) | Returns `{"service":"tsim-api","status":"ok",...}` |
| `GET /v2/whoami` | Verify `Authorization: Bearer $TSIM_API_KEY` | Checks credentials before compiling |
| `GET /v2/hardware` | List available virtual GPU targets | `nvidia/h100_sxm` (`sm_90a`), `nvidia/h200_sxm` (`sm_90a`), `nvidia/b200_sxm` (`sm_100a`), `nvidia/b300_sxm` (`sm_100a`) |
| `POST /v2/compile` | Compile `.cu` or `.ptx` to a content-addressed `.tsim_cubin` blob | Returns `blob_ref`, `registers_per_thread`, `shared_mem_bytes`, `spill_bytes`; limits: `timeout_s <= 60`, `<= 32` flags |
| `HEAD` / `PUT /v2/blobs/{ref}` | Upload binary input & expected-output tensors (`sha256:...`) | Content-addressed; `HEAD` skips duplicate uploads |
| `POST /v2/evaluate` | Execute single- or multi-launch (`launches[]`) verification + cycle-accurate timing | `protocol.mode="verify_and_time"`, `cache_state="cold_l2"` |

**Protocol schema rules enforced by `discover_and_verify.py`:**
- Buffer `dtype` must be one of `fp16`, `bf16`, `fp32`, `fp64`, `int8`, `uint8`, `int32`, `int64`, `bool`, `bytes` (use `"int32"` for semaphore buffers, not `"uint32"`).
- Null device pointer launch arguments must use `{"u64": 0}` (not `{"ptr": 0}`).
- Output buffers (`Y`, `SK_PART`) are initialized with IEEE-754 quiet NaNs (`0x7FC0` BF16 / `0x7FC00000` FP32) before launch so uninitialized writes or stale-workspace reads immediately fail `allclose`.
- Transient `429` / `502` / `503` responses are retried with exponential backoff + `Retry-After` handling; `4xx` responses surface RFC 9457 `title` / `detail` / `error_code` diagnostics.

> **Live SASS decoder note (`qkv_rmsnorm_mrope_kvcache`):** 47/50 shipped entrypoints pass live `verify_and_time` directly against `qwen38_27b_kernels.cu` on CUDA 13 (`sm_90a` & `sm_100a`). The 3 `qwen38_qkv_mrope_kvcache_flex_*` entrypoints compile under CUDA 13 `nvcc` to a double-predicated early exit (`@!P1 EXIT P0` from `if (k_slot < 0 && k_out_ptr == nullptr) return;`), which is not yet matched in the current SASS `EXIT` decoder table. `discover_and_verify.py` reports that status cleanly rather than crashing; the fixed-ABI `qwen38_qkv_mrope_kvcache_*` variants are archived 44/44 bit-exact in `tsim_sim_to_silicon_ledger.json`, and the `flex` variants are verified on physical H200 and B200 hardware.

---

### Workflow C — Agent-Driven Kernel Optimization Loop (`agent_opt_example.py`)

[agent_opt_example.py](agent_opt_example.py) runs a self-contained 4-step optimization loop on a real `Qwen/Qwen3.8-27B` B=1 BF16 GEMV + Residual workload (`M=1, N=640, K=1024`, proxy for `out_proj_6144` / `attn_qkv_proj`):

```bash
# Instant offline replay of archived TSim H200/B200 + physical H200 CUPTI results (no API key)
python3 tsim_search/agent_opt_example.py --replay

# Run all 4 CUDA variants live against TSim Cloud (compiles & verifies remotely)
TSIM_API_KEY="tsim_..." python3 tsim_search/agent_opt_example.py --live --gpu H200,B200
```

**Archived TSim Execution Trace (`M=1, N=640, K=1024`, `qNaN`-poisoned `Y`):**

| Step | Candidate | Grid | Status | H200 Cycles (`us`) | B200 Cycles (`us`) | H200 Regs | Top H200 Stall | Decision |
|---:|---|---|---|---:|---:|---:|---|---|
| 0 | `v0_naive_1thread_per_row` | `[5,1,1]` | `ok` (`err=0`) | `134,215` (`68.331`) | `129,185` (`67.223`) | `32` | `long_scoreboard=91.3%` | **KEEP** (baseline) |
| 1 | `v1_buggy_missing_shfl` | `[160,1,1]` | `numerical_mismatch` (`err=6.0625`) | — | — | — | — | **REJECT** (caught!) |
| 2 | `v2_warp_per_row_vec128` | `[160,1,1]` | `ok` (`err=0`) | `3,897` (`2.514`) | `3,409` (`3.215`) | `37` | `long_scoreboard=81.8%` | **KEEP** (`34.4x` cyc) |
| 3 | `v3_w4r1_4warps_per_row` | `[640,1,1]` | `ok` (`err=0`) | **`3,648` (`2.388`)** | **`2,943` (`2.978`)** | `37` | **`long_scoreboard=72.5%`** | **KEEP (Winner: `36.79x` H200 / `43.90x` B200)** |

**Why `v3_w4r1` transfers to physical H200 silicon:**
Splitting each `K`-reduction across 4 warps/row increases CTA count 4× (`1,280 -> 5,120` on `out_proj_6144`), eliminating SM tail-wave quantization across 132 H200 SMs while keeping 128-bit coalesced HBM3e reads (`uint4`) and a 16-byte SMEM cross-warp reduction. On physical H200 (`32 ns` CUPTI), `w4r1` matched TSim SHA-256 bit-for-bit on `5/5` parity fixtures and delivered **`23.10 -> 18.72 us` (`1.23x`)** on `out_proj_6144` (`5120x6144`) and **`45.57 -> 38.85 us` (`1.17x`)** on `attn_qkv_proj` (`14336x5120`).

#### Copy-Pasteable Prompt for External Coding Agents

You can give the following prompt directly to a coding agent (Claude Code, Codex, Cursor, Antigravity, etc.) with `TSIM_API_KEY` set in its environment:

> Read `AGENTS.md` and `tsim_search/README.md` in this repository. Your task is to optimize the `Qwen/Qwen3.8-27B` BF16 `mlp_down` (`N=5120, K=17408`) decode kernel at batch size `B=4` using Theoric's zero-GPU TSim API (`https://api.sim.theoric.com` with `TSIM_API_KEY` from the environment) without using a physical GPU.
>
> 1. Run `python3 tsim_search/discover_and_verify.py --live --workload skinny_gemm_hmma --gpu H200 --batches 4 --ledger /tmp/mlp_down_b4.jsonl` to establish the shipped v0.5.0 baseline (`qwen38_cpasync_hmma_m16_bn32_b128`, `num_splits=4`) and inspect its cycles, predicted microseconds, registers/thread, and top SASS stall.
> 2. Copy the baseline kernel into `/tmp/candidate_mlp_down.cu` and iterate through at least 3 distinct hypotheses (e.g., tile geometry `BN`, `cp.async` pipeline depth, warp K-partitioning, or zero-fence Stream-K) targeting the dominant stall reported by TSim.
> 3. After each edit, evaluate your candidate via `python3 tsim_search/discover_and_verify.py --live --workload skinny_gemm_hmma --candidate-cu /tmp/candidate_mlp_down.cu --entry <symbol> --abi splitk11 --grid <Gx,Gy,1> --block <Bx,1,1> --num-splits <S> --batches 4 --gpu H200 --hypothesis "<why>" --ledger /tmp/mlp_down_b4.jsonl`.
> 4. Immediately discard any candidate with `status != "ok"` (numerical mismatch, `qNaN` contamination, or runtime error) or register spills (`spill_bytes > 0`).
> 5. Report the JSONL experiment log, the winning kernel diff, the cycle/microsecond and stall reduction on H200 and B200, and the exact `ext.py` dispatch change + physical GPU verification command needed before promoting it to production.

---

## Complete 21-Family (48 Shipped Entrypoints) + `cuBLASLt` Fallback Matrix

Every family below is defined programmatically in [workloads.py](workloads.py) (with all 12 reproducibility metadata fields) and verified against pure-Python FP32/BF16 reference oracles in [oracles.py](oracles.py).

### A. Matrix & Weight-Streaming Decode (`v0.5.0`, 5 Families, 11 CUDA Entrypoints + `cuBLASLt` Fallback)

| Family ID | Qwen Production Shapes (`Calls/Step`) | Baseline | Shipped CUDA Entrypoints (`qwen38_27b_kernels.cu`) | Production Dispatch (`ext.py`) | Physical H200 Speedup |
|---|---|---|---|---|---|
| `gemv_l1_m1` | `mlp_down` `(5120,17408)` `64x`, `gdn_in_proj` `(16480,5120)` `48x` | PyTorch / cuBLASLt BF16 GEMM | `qwen38_gemv_l1_m1_b128` | `M=1` on `mlp_down`, `gdn_in_proj` | `1.16x` (`mlp_down`), `1.24x` (`gdn_in_proj`) |
| `gemv_l1_w4r1` | `out_proj_6144` `(5120,6144)` `64x`, `attn_qkv_proj` `(14336,5120)` `16x` | PyTorch / cuBLASLt BF16 GEMM | `qwen38_gemv_l1_w4r1_m1_b128`, `qwen38_gemv_l1_w4r1_m4_b128`, `qwen38_gemv_l1_m4_b128` | `M=1`: `w4r1_m1` (`out_proj_6144`, `attn_qkv_proj`); `M=2`: `l1_m4` (`gdn_in_proj`, `attn_qkv_proj`) | `1.23x` (`out_proj`), `1.17x` (`attn_qkv`), `1.15x` (`gdn B=2`) |
| `skinny_gemm_hmma` | `mlp_down` `(5120,17408)` `64x`, `out_proj_6144` `(5120,6144)` `64x` | PyTorch / cuBLASLt BF16 GEMM | `qwen38_cpasync_hmma_m16_bn32_b128` (`ns=4`), `qwen38_cpasync_warpk4_m16_bn8_b128` | `M=2..16`: `hmma_m16_bn32` (`mlp_down`); `M=2`: `warpk4_m16_bn8` (`out_proj_6144`) | `1.04x..1.06x` (`mlp_down B=4..16`), `1.08x` (`+res B=16`) |
| `mlp_gate_up_swiglu_decode` | `mlp_gate_up_swiglu` `(34816,5120)` -> `[B,17408]` `64x` | cuBLASLt GEMM + `silu_and_mul` | `qwen38_mlp_gate_up_swiglu_l1_m1_b128`, `qwen38_mlp_gate_up_swiglu_l1_m4_b128`, `qwen38_mlp_gate_up_swiglu_cpasync_m16_bn16_b64` | `M=1`: `mlp_gate_up_swiglu_l1_m1_b128` | `1.10x` (`101.0 -> 91.7 us`, `3,888 GB/s`) |
| `streamk_mlp_gate_up_swiglu` | `mlp_gate_up_swiglu` `(34816,5120)` -> `[B,17408]` `64x` | cuBLASLt GEMM + `silu_and_mul` | `qwen38_streamk_mlp_gate_up_swiglu_m16_bn32_b128` + `qwen38_streamk_mlp_swiglu_fixup_bf16` | `M=2..4`: `G=396`; `M=5..16`: `G=264` (zero-fence, zero `cudaMemsetAsync`) | `1.04x..1.05x` (`95.4..97.9 us`, `3,651..3,738 GB/s`) |
| *Fallback (`ext.py`)* | `lm_head` `(248320,5120)` `1x`; `gdn_in_proj` `M>=3`; `attn_qkv` `M>=3`; `out_proj` `M>=3`; all `M>16` | Stock PyTorch `at::matmul` | Auto-tuned `cuBLASLt` (`M<=32` cached algos) or `at::matmul_out` / `at::addmm_out` | Shape/batch-guarded in `dispatch_linear_decode_raw` | `1.07x..1.09x` (`lm_head`), `1.13x..1.15x` (`gdn_in_proj B=4..32`) |

### B. Non-GEMM Decode & Full-Attention Fusions (12 Families, 33 CUDA Entrypoints)

| Family ID | Workload & Shapes (`Calls/Step`) | Baseline | Shipped CUDA Entrypoints | Production Dispatch (`ext.py`) |
|---|---|---|---|---|
| `rms_norm_0` | 1-input zero-centered RMSNorm `[B,5120]` (`1x`) | FlashInfer / vLLM RMSNorm | `qwen38_rmsnorm0_b640_v8` | All `B` (final norm & no-residual calls) |
| `rms_norm_1` | 2-input residual add + RMSNorm `[B,5120]` (`128x`) | FlashInfer `gemma_fused_add_rmsnorm` | `qwen38_rmsnorm1_b640_v8`, `qwen38_rmsnorm1_inplace_b640_v8` | All `B` (in-place default in vLLM/SGLang) |
| `rms_norm_3` | 3-input residual add + RMSNorm `[B,5120]` (`64x`) | vLLM Inductor Triton `rms_norm_3` | `qwen38_rmsnorm3_b640_v8` | Public API (`fused_add_rmsnorm_3in`) |
| `causal_conv1d` | Depthwise causal conv1d + SiLU `D=10240, K=4` (`48x`) | vLLM Triton `_causal_conv1d_update_kernel` | `qwen38_conv1d_g80_b64_c2`, `qwen38_conv1d_flex_g80_b64_c2`, `qwen38_conv1d_ds_g40_b64_c4` | DS layout `[N,D,3]` -> `ds_g40_b64_c4`; SD/strided -> `flex_g80_b64_c2` |
| `gated_delta_rule` | GDN recurrent state update `16K/48V, D=128` (`48x`) | `fla` Triton `fused_recurrent_gated_delta_rule` | `qwen38_gdn_8tile_b128`, `qwen38_gdn_4tile_b128`, `qwen38_gdn_flex_8tile_b128`, `qwen38_gdn_flex_4tile_b128` | Unfused fallback (`B<=16`: `8tile`, `B>16`: `4tile`) |
| `rmsnorm_gated_silu` | GDN output RMSNormGated + SiLU `48x128` (`48x`) | vLLM Triton `fused_gdn_gated_rms_norm` | `qwen38_rmsnorm_gated_g6_b256`, `qwen38_rmsnorm_gated_g12_b128` | `B<=8` or `B>64`: `g6_b256`; `9..64`: `g12_b128` |
| `gdn_fused_superkernel` | 4-into-1 GDN decode + BA + RMSNormGated + SiLU (`48x`) | 4 separate Triton/PyTorch ops | `qwen38_gdn_fused_ba_rmsnorm_silu_b{512,256}`, `qwen38_gdn_fused_flex_b{512,256}` | Default decode GDN path (`B<=4` or `>=16`: `b512`; `5..15`: `b256`) |
| `qk_rmsnorm_mrope_gate` | QK RMSNorm + partial MRoPE `[11,11,10]` + gate split (`16x`) | vLLM Triton `fused_qk_rmsnorm_rope_gate` | `qwen38_qk_rmsnorm_mrope_{g14_b64,g7_b128}`, `qwen38_qk_rmsnorm_mrope_flex_{g14_b64,g7_b128}` | Unfused fallback (`B<=2`: `g14_b64`, `B>2`: `g7_b128`) |
| `attn_sigmoid_gate` | Full-attention sigmoid output gate `D=6144` (`16x`) | vLLM Triton `fused_sigmoid_gate_mul` | `qwen38_sigmoid_gate_g6_b128_v1`, `qwen38_sigmoid_gate_flex_g6_b128`, `qwen38_sigmoid_gate_prefill_b128` | Decode (`<=64`): `flex_g6_b128`; prefill (`>64`): `prefill_b128` |
| `sliced_swiglu` | Gate/Up slice + SwiGLU `[B,34816]->[B,17408]` (`64x`) | vLLM C++ `torch.ops._C.silu_and_mul` | `qwen38_swiglu_2d_g34_b64_v1`, `qwen38_swiglu_2d_g17_b128_v1`, `qwen38_swiglu_2d_prefill_b128` | `B<=2`: `g34_b64`; `3..64`: `g17_b128`; `>64`: `prefill_b128` |
| `qkv_rmsnorm_mrope_kvcache` | 2-into-1 QK RMSNorm + MRoPE + Gate + Paged KV Write (`16x`) | Triton QK-RoPE + `reshape_and_cache_flash` | `qwen38_qkv_mrope_kvcache_flex_{g16_b64,g8_b128,g4_b256}` | Default (`B<=4`: `g16_b64`, `5..8`: `g8_b128`, `>8`: `g4_b256`) |
| `paged_gqa_decode` | 6:1 GQA (`24Q/4KV, D=256`) paged decode + fused sigmoid gate (`16x`) | FA3/FA2 + Triton `fused_sigmoid_gate_mul` | `qwen38_gqa6_d256_flex_1split_b{128,256}`, `qwen38_gqa6_d256_flex_atomic_splitk_b128` | Auto (`B*L <= 2048` on H200/B200): 2-kernel custom GQA; else FA3/FA2 + in-place sigmoid |
| *(Total decode non-GEMM + full-attn)* | **12 families** | | **33 shipped CUDA entrypoints** | |

### C. Prefill Kernels (`v0.4.0`, 4 Dedicated Prefill Families + Shared Prefill Paths, 4 Dedicated Entrypoints)

| Family ID | Workload & Shapes (`Calls/Step`) | Baseline | Shipped CUDA Entrypoint | Notes |
|---|---|---|---|---|
| `causal_conv1d_prefill` | Varlen ragged causal conv1d + SiLU + state update (`48x`) | vLLM/SGLang Triton `causal_conv1d_fn` | `qwen38_causal_conv1d_prefill_silu` | Supports both DS `[N,D,3]` & SD `[N,3,D]` layouts, strided `[N,16480]`, `L_s >= 1`, `slot 0` valid |
| `gdn_prefill_fused_conv_prep` | 2-into-1 varlen conv1d + Q/K L2-norm + GDN gating (`48x`) | vLLM C++ `gdn_prefill_conv` | `qwen38_gdn_prefill_fused_conv_prep` | Zero host syncs, zero spills on `sm_90a`/`sm_100a` |
| `gdn_prefill_post_conv_prep` | Post-conv Q/K L2-norm + V reshape + GDN gating (`48x`) | vLLM Triton `fused_post_conv_prep` | `qwen38_gdn_prefill_post_conv_prep` | Eliminates Triton launch overhead |
| `gdn_prefill_gating` | Strided `[N,16480]` GDN `g`/`beta` gating (`48x`) | SGLang Triton `fused_gdn_gating` | `qwen38_gdn_prefill_gating` | Zero-copy strided `a`/`b` reads |

*(Shared prefill entrypoints `qwen38_rmsnorm1_inplace_b640_v8`, `qwen38_rmsnorm_gated_g6_b256`, `qwen38_qkv_mrope_kvcache_flex_g4_b256`, `qwen38_sigmoid_gate_prefill_b128`, and `qwen38_swiglu_2d_prefill_b128` are listed under Section B above — total = **21 CUDA kernel families, 48/48 shipped entrypoints** + shape-dependent `cuBLASLt` fallback.)*

---

## Simulator-to-Silicon Evidence (TSim vs Physical NVIDIA H200 `32 ns` CUPTI)

All aggregate statistics below are calculated directly from [tsim_sim_to_silicon_ledger.json](receipts/tsim_sim_to_silicon_ledger.json) (compiled from `tsim_h200_b200_verified.json`, `tsim_full_attn_verified.json`, `tsim_gemm_verified.json`, `tsim_gemm_v2_verified.json`, `tsim_gemm_v3_verified.json`, and the corresponding physical H200 CUPTI receipts).

**Numerical agreement, timing prediction accuracy, and candidate ranking accuracy are distinct metrics and are reported separately:**

### 1. Numerical Agreement (TSim Output vs Physical H200 Output)

| Suite | Bit-Exact SHA-256 | Tolerance-Based (`allclose`) | Notes |
|---|---:|---:|---|
| Tier 1 & Tier 2 Non-GEMM | `41/41` (`100.0%`) | `41/41` (`100.0%`) | Every non-GEMM kernel matches physical H200 bit-for-bit |
| Full-Attention (T1 + T2) | `44/44` (`100.0%`) | `44/44` (`100.0%`) | Includes `PAD_SLOT_ID=-1` & atomic split-KV semaphore reset |
| GEMM v1 (`v0.4.0` GEMV / HMMA / MLP) | `12/24` (`50.0%`) | `24/24` (`100.0%`) | `12/12` linear bit-exact; `0/12` SwiGLU (`<=1` BF16 ULP) |
| GEMM v2 (`v0.5.0` `w4r1` + Stream-K) | `17/24` (`70.8%`) | `24/24` (`100.0%`) | `17/17` `w4r1` + Stream-K linear bit-exact; `0/7` Stream-K SwiGLU (`<=1` BF16 ULP) |
| **Production Total** | **`114/133` (`85.7%`)** | **`133/133` (`100.0%`)** | **100% tolerance pass; do NOT claim universal bit-exact** |
| Experimental V5 (`sk1k` + Fused RMSNorm+GEMM) | `21/35` (`60.0%`) | `35/35` (`100.0%`) | `21/21` non-SwiGLU bit-exact; `35/35` 10× CUDA-Graph deterministic |

> **Why fused SwiGLU kernels are tolerance-matched rather than bit-exact:** Every non-bit-exact pair across all GEMM suites is a fused SwiGLU kernel whose `fast_silu` executes hardware `MUFU.TANH` (`tanh.approx.f32`), differing by `<= 1` BF16 ULP (`~1e-4` max abs error, `cosine_sim = 1.0`) from IEEE-754 `tanhf` in TSim's SFU model. Every non-SwiGLU kernel across all five suites is **100% SHA-256 bit-exact** (`135/135`).

### 2. Performance Prediction Accuracy (TSim Predicted `us` vs Physical H200 `32 ns` CUPTI)

| Suite (Latency Protocol) | Paired Samples (`n`) | MAPE | Median APE | Mean Pred/HW Ratio |
|---|---:|---:|---:|---:|
| GEMM v2 `v0.5.0` (`Cold-L2`) | `24` | **`6.07%`** | **`4.47%`** | `0.958` |
| Tier 1 & 2 Non-GEMM (`Cold-L2`) | `41` | `10.68%` | `8.15%` | `1.080` |
| GEMM v1 `v0.4.0` (`Cold-L2`) | `24` | `14.60%` | `13.62%` | `0.881` |
| Full-Attn Target 1 (`In-Graph Cold-L2`) | `6` | `19.91%` | `19.01%` | `1.199` |
| **Production excl. Target 2** | **`95`** | **`11.09%`** | **`10.12%`** | **`1.006`** |
| Full-Attn Target 2 GQA (`In-Graph Cold-L2`) | `29` | `64.41%` | `66.87%` | `1.644` |
| **All Production Suites** | **`124`** | **`23.56%`** | **`13.47%`** | **`1.155`** |
| Experimental V5 (`Cold-L2`) | `35` | `17.69%` | `16.97%` | `0.823` |

*(Target 2 `paged_gqa_decode` shows a systematic `1.64x` conservative offset under `graph_cold` because TSim models conservative cold-L2 KV fetches while ranking every candidate split count monotonically with Spearman `rho = 1.000`.)*

### 3. Candidate Ranking Accuracy (TSim Top-1 Selection vs Physical H200 Top-1)

| Suite | Regimes | Top-1 Exact Match | Mean Spearman `rho` | Mean Selection Regret |
|---|---:|---:|---:|---:|
| Tier 1 & 2 Non-GEMM | `12` | `8/12` | — | `1.63%` (max `7.94%`) |
| Full-Attn Target 2 (`paged_gqa_decode`) | `6` | **`6/6`** | **`1.000`** | **`0.00%`** |
| GEMM v1 (`v0.4.0`) | `9` | **`9/9`** | — | **`0.00%`** |
| GEMM v2 (`v0.5.0` Stream-K) | `8` | **`8/8`** | **`1.000`** | **`0.00%`** |
| **Production Total** | **`35`** | **`31/35` (`88.6%`)** | — | **`0.56%`** |
| Experimental V5 (`sk1k`) | `12` | `12/12` | `1.000` | `0.00%` |

### 4. Representative Simulator-to-Silicon Comparison Table (Physical NVIDIA H200 `sm_90a`)

*(Full 42-row comparison table is stored in `tsim_sim_to_silicon_ledger.json["sim_to_silicon_comparison_rows"]` and printed by `--replay-receipts`.)*

| Kernel Family | GPU Arch | Workload Dimensions | TSim Cycles | Physical H200 (`us`) | Numerical | Bit-Exact | Tolerance | Predicted Winner | Hardware Winner | Speedup vs Baseline |
|---|---|---|---:|---:|---|---|---|---|---|---:|
| `rms_norm_1` | H200 (`sm_90a`) | `B=1, D=5120` | `2,306` | `1.504` | Pass | `2/2` (`100%`) | `2/2` (`100%`) | `rmsnorm1_b640_v8` | `rmsnorm1_b640_v8` | `1.32x` |
| `causal_conv1d` | H200 (`sm_90a`) | `B=1, D=10240, K=4` | `2,652` | `1.791` | Pass | `3/3` (`100%`) | `3/3` (`100%`) | `conv1d_g80_b64_c2` | `conv1d_g80_b64_c2` | `1.34x` |
| `gated_delta_rule` | H200 (`sm_90a`) | `B=1, 16K/48V, D=128` | `6,188` | `3.456` | Pass | `3/3` (`100%`) | `3/3` (`100%`) | `gdn_8tile_b128` | `gdn_8tile_b128` | `1.62x` |
| `rmsnorm_gated_silu` | H200 (`sm_90a`) | `B=1, 48x128` | `1,177` | `1.248` | Pass | `3/3` (`100%`) | `3/3` (`100%`) | `rmsnorm_gated_g6_b256` | `rmsnorm_gated_g6_b256` | `1.72x` |
| `qk_rmsnorm_mrope_gate` | H200 (`sm_90a`) | `B=1, 24Q/4K, D=256` | `2,955` | `2.016` | Pass | `2/2` (`100%`) | `2/2` (`100%`) | `qk_mrope_g7_b128` | `qk_mrope_g14_b64` | `1.32x` |
| `qkv_rmsnorm_mrope_kvcache` | H200 (`sm_90a`) | `B=1, 24Q/4KV, D=256` | `3,736` | `2.144` | Pass | `3/3` (`100%`) | `3/3` (`100%`) | `qkv_kvcache_g8_b128` | `qkv_kvcache_g16_b64` | `2.45x` |
| `paged_gqa_decode_gated` | H200 (`sm_90a`) | `B=1, L=128, 24Q/4KV` | `18,240` | `8.032` | Pass | `6/6` (`100%`) | `6/6` (`100%`) | `atomic_splitk_s8_b128` | `atomic_splitk_s8_b128` | `1.50x` |
| `paged_gqa_decode_gated` | H200 (`sm_90a`) | `B=1, L=512, 24Q/4KV` | `28,352` | `11.168` | Pass | `7/7` (`100%`) | `7/7` (`100%`) | `atomic_splitk_s16_b128` | `atomic_splitk_s16_b128` | `1.21x` |
| `gemv_l1_w4r1` (proxy) | H200 (`sm_90a`) | `M=1, N=640, K=1024` | `3,527` | `2.432` | Pass | `2/2` (`100%`) | `2/2` (`100%`) | `gemv_l1_w4r1_m1_b128` | `gemv_l1_w4r1_m1_b128` | `1.23x`* |
| `gemv_l1_w4r1` (proxy) | H200 (`sm_90a`) | `M=4, N=640, K=3072` | `11,546` | `6.336` | Pass | `1/1` (`100%`) | `1/1` (`100%`) | `gemv_l1_w4r1_m4_b128` | `gemv_l1_w4r1_m4_b128` | — |
| `streamk_linear_residual` | H200 (`sm_90a`) | `M=4, N=640, K=1024` | `10,419` | `6.304` | Pass | `3/3` (`100%`) | `3/3` (`100%`) | `streamk_m16_bn32 (G=53)` | `streamk_m16_bn32 (G=53)` | — |
| `streamk_mlp_gate_up_swiglu` | H200 (`sm_90a`) | `M=4, N=640, K=1024` | `11,344` | `6.784` | Pass | `0/3` (`<=1` ULP) | `3/3` (`100%`) | `streamk_mlp_m16 (G=53)` | `streamk_mlp_m16 (G=53)` | `1.05x`* |
| `streamk_mlp_gate_up_swiglu` | H200 (`sm_90a`) | `M=15, N=640, K=1024` | `11,759` | `6.944` | Pass | `0/2` (`<=1` ULP) | `2/2` (`100%`) | `streamk_mlp_m16 (G=53)` | `streamk_mlp_m16 (G=53)` | `1.04x`* |

*\*Full-scale H200 CUPTI speedups vs stock vLLM on Qwen3.8-27B production shapes (`5120x6144` for `w4r1`, `34816x5120` for Stream-K MLP).*

---

## Experimental Research Notes (Disabled in Production)

### 1. V5 Fused RMSNorm + GEMM / Single-Launch Stream-K (`sk1k`) — Retained `v0.5.0` (`60/60 keep_current_v050`)

- **What was attempted:** Fusing `RMSNorm` directly into the prologue of BF16 GEMV/HMMA/Stream-K projections and collapsing the 2-launch Stream-K (`main -> fixup`) into a single semaphore-synchronized kernel (`sk1k`).
- **What TSim caught:** TSim's PTX memory-ordering verifier detected a genuine cross-CTA acquire/release race in an initial `sk1k` prototype where Warp 1 could observe stale partial-sum tiles before GPU-scope synchronization; inserting `fence_acq_rel_gpu()` and resetting the semaphore before `__syncthreads()` fixed the bug (`35/35` FP32 `allclose` and `35/35` 10× CUDA-Graph deterministic on physical H200).
- **Physical H200 verdict:** Across all **60** `(workload, batch)` dispatch decisions on physical H200 (`32 ns` CUPTI), **60/60 returned `keep_current_v050`** (`0.0 us/step` net gain). Fusing RMSNorm duplicated norm reduction across every output tile CTA and increased register/SMEM pressure, erasing the saved standalone RMSNorm launch (~1.7 us). **Production `v0.5.0` dispatch was retained unchanged.**

### 2. Programmatic Dependent Launch (PDL) — Modeled Only, Pending Silicon Validation

- **What was explored:** Overlapping trailing epilogue waves of `RMSNorm` (`griddepcontrol.launch_dependents`) with early weight loads of the consumer projection (`griddepcontrol.wait`) on Hopper/Blackwell.
- **TSim modeled cycle results (NOT physical GPU measurements):**
  - Isolated `BA` (`96` rows, `B=1, K=5120`): `-21.03%` modeled cycles on H200 (`7,246 -> 5,722 cyc`), `-25.89%` on B200 (`6,610 -> 4,899 cyc`).
  - Merged `QKVZ+BA` (`16,480` rows, `B=1, K=5120`): `-1.42%` modeled cycles on H200 (`98,186 -> 96,794 cyc`, evaluated with an experimental 96-bit fixed-precision HBM queue).
- **Synchronization safety:** Deliberately invalid consumer kernels omitting `griddepcontrol.wait` were caught and rejected on both H200 and B200.
- **Production status:** **Disabled in production**; physical H200/B200 CUDA-Graph validation remains pending. Run `python3 tsim_search/experimental_pdl_demo.py` to inspect the archived summary and illustrative CUDA snippet.
