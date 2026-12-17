# Zero-GPU Kernel Discovery & Variant Search on TSim (`sim.theoric.com`)

Every CUDA C++ kernel in [`theoric_qwen38/csrc/qwen38_27b_kernels.cu`](../theoric_qwen38/csrc/qwen38_27b_kernels.cu) (`sm_90a` Hopper H200 and `sm_100a` Blackwell B200) was **discovered, numerically verified, and variant-ranked on CPU without a physical GPU in the loop** using **[TSim](https://sim.theoric.com)** (`https://api.sim.theoric.com`), then validated on physical Modal H200 & B200 silicon (`CUpti_ActivityKernel10` `32 ns` hardware timers + full 64-layer `vLLM 0.35.0` & `SGLang 1.0.0` CUDA graphs).

All scripts in this folder use **Python stdlib only** (`CUDA_VISIBLE_DEVICES=""` — zero local GPU, zero PyTorch, zero Docker, and zero local `nvcc` required).

---

## 1. Quick Start (From Any Laptop, No GPU Needed)

### A. Instant Offline Replay of the Discovery & Sim-to-Silicon Ledger (No API Key)

Inspect the full TSim H200 (`sm_90a`) & B200 (`sm_100a`) variant rankings, SASS register/stall telemetry, corrupted-output negative control, and physical H200 CUPTI transfer audit (`44/44` bit-exact SHA-256 tensor matches, `Spearman ρ = 1.000`, `0.00%` variant-selection regret):

```bash
python3 tsim_search/discover_and_verify.py --replay-receipts
```

### B. Live Zero-GPU Compilation (`POST /v2/compile`) + `verify_and_time` on TSim Cloud

Grab a `TSIM_API_KEY` at **[https://sim.theoric.com](https://sim.theoric.com)** (`Browse / Playground -> API Keys`):

```bash
export TSIM_API_KEY="tsim_..."

# 1. Fast sweep (~5s): compile & rank the Full-Attention fusions across virtual H200 + B200
python3 tsim_search/discover_and_verify.py --live \
  --workload qkv_rmsnorm_mrope_kvcache,paged_gqa_decode \
  --gpu H200,B200 --batches 1,8 --seq-len 128

# 2. Full 15-workload decode + prefill candidate search + corrupted-output negative control on H200 + B200
python3 tsim_search/discover_and_verify.py --live --gpu H200,B200 --ledger search_results.jsonl
```

### C. Karpathy-Style Agentic Autoresearch Loop (`edit -> compile -> verify_and_time -> keep/revert`)

Point Claude Code, Codex, Cursor, or Antigravity at any custom `.cu` file — each iteration compiles remotely for `sm_90a` / `sm_100a` on CPU, checks exact numerical parity against [`oracles.py`](./oracles.py), returns white-box SASS register/occupancy/stall diagnostics, and appends `keep` or `revert` to `--ledger`:

```bash
TSIM_API_KEY="tsim_..." python3 tsim_search/discover_and_verify.py --live \
  --workload gated_delta_rule \
  --candidate-cu my_gdn_candidate.cu \
  --entry my_gdn_kernel \
  --grid 8,48,1 --block 128,1,1 \
  --hypothesis "Stream 4 V-rows/warp with SHFL.BFLY to cut regs from 210 to 48" \
  --ledger gdn_autoresearch.jsonl
```

---

## 2. How the 4-Stage TSim Discovery Pipeline Found These Kernels

### Stage 1 — Decode Graph Decomposition (`Qwen/Qwen3.8-27B`)

Tracing the 64-layer hybrid `Qwen/Qwen3.8-27B` decode graph (`48` Gated DeltaNet layers + `16` `24Q/4KV` `6:1` GQA Full-Attention layers, `hidden_size = 5120`, `intermediate_size = 17408`) isolated **462 non-cuBLAS launches/token** across 8 standalone TorchInductor / Triton / FlashInfer ops plus 3 cross-operator fusion boundaries:
- **Tier 1 & Tier 2 (`48×` / `64×` / `16×`):** `rms_norm_1`, `rms_norm_3`, `gated_delta_rule`, `causal_conv1d`, `rmsnorm_gated_silu`, `qk_rmsnorm_mrope_gate`, `sliced_swiglu`, `attn_sigmoid_gate`, and the **4-into-1 GDN super-kernel** (`gdn_fused_superkernel`: `packed_ba + GDN FP32 recurrence + RMSNormGated + SiLU(Z)`).
- **Full-Attention Cross-Boundary Fusions (`16×`, `v0.3.0` / `v0.4.0`):**
  - **Target 1 (`qkv_rmsnorm_mrope_kvcache`):** Fuses QK `(1+w)` RMSNorm + partial MRoPE `[11, 11, 10]` + gate de-interleave + paged `k_cache`/`v_cache` scatter (plus optional post-RoPE `k_out` on prefill) into 1 barrier-free launch (`32` warps/token = `24` Q+Gate + `4` K→cache + `4` V→cache).
  - **Target 2 (`paged_gqa_decode`):** Fuses `6:1` GQA (`24Q/4KV`, `D=256`) paged decode + self-resetting `atomicAdd`/`atomicExch` last-CTA Split-KV combine + `fast_sigmoid(gate)` into 1 launch.
- **Prefill Kernels (`v0.4.0`, `N ∈ {128..4096+}`):**
  - `causal_conv1d_prefill` (`qwen38_causal_conv1d_prefill_silu`, `48×/prefill`): Zero-sync varlen depthwise `conv1d + SiLU` over strided `[N, 16480]` views + race-free `local_chunk == 0` `DS`/`SD` `conv_state` update (`4` tokens × `uint2` register bursts).
  - `gdn_prefill_fused_conv_prep` (`48×/prefill`) & `gdn_prefill_post_conv_prep` (`48×/prefill`): Fused `conv1d + SiLU + warp L2Norm(Q,K) + V split + 1-shot SIMD FP32 (g, beta)`.
  - `gdn_prefill_gating` (`48×/prefill`): `100%`-active-lane `192`-thread (`4` tokens × `48` heads, `16` tokens/CTA = `96×` fewer CTAs than Triton `fused_gdn_gating`) zero-stack-frame PTX `ex2`/`lg2` softplus/sigmoid gating.
  - `qwen38_swiglu_2d_prefill_b128` (`64×/prefill`) & `qwen38_sigmoid_gate_prefill_b128` (`16×/prefill`): `blockIdx.x = token` 2D grid scaling past `65,535` tokens.

### Stage 2 — White-Box SASS Bottleneck Attribution on TSim

Running the captured production vLLM PTX baselines through TSim (`diagnostics.level = "instruction_hotspots"`) exposed the exact microarchitectural bottlenecks without guessing from wall-clock black-box timers:

| Workload | Upstream Bottleneck Exposed by TSim SASS Profiler | TSim-Guided CUDA C++ Redesign |
| :--- | :--- | :--- |
| **`gated_delta_rule`** (`48×`) | `210` regs/thread (`3.1%` occupancy = `2` warps/SM), `stmatrix`/`ldmatrix` smem bounce, scalar `b16` stores. | `4`-row streaming register pipeline (`48` regs/thread, `0` smem, `0` barriers, `LDG.E.128` + `SHFL.BFLY` + `uint2` store) → **`1.66×` H200 / `1.73×` B200**. |
| **`rms_norm_1` / `rms_norm_3`** (`128×`) | `block=512` loops in `2048`-chunks (`384/512` threads idle on tail) and reloads `in0..in2` (`30 KB`) after `bar.sync` (`17.2%` barrier + `15.6%` `not_selected` stalls). | `block=640` (`20` warps × `1 × uint4` = `5120`), 100% active lanes, register-resident single pass (`30–31` regs) → **`1.37×–1.61×`**. |
| **`rmsnorm_gated_silu`** (`48×`) | `3 × bar.sync` + `2 × stmatrix` per CTA just to broadcast `w[128]`. | Warp-per-head (`23` regs, `0` smem, `0` barriers) + 3-instruction `MUFU.TANH` SiLU → **`1.73×` H200 / `1.46×` B200**. |
| **`qkv_rmsnorm_mrope_kvcache`** (`16×`) | Separate Triton QK-norm/MRoPE (`75%` idle warps) + separate `reshape_and_cache_flash` HBM round-trip. | Asymmetric `32`-warp heterogeneous CTA (`0` smem, `0` barriers, `__shfl_xor_sync(..., 4)` MRoPE) → **`1.64×–1.66×` H200 / `1.42×–1.49×` B200**. |
| **`paged_gqa_decode`** (`16×`) | `FlashAttnFwdSm90` TMA/WGMMA setup + separate split-combine + separate gate kernel (`3` launches/layer at short/medium `L`). | `6:1` GQA 2-token-unrolled `4 × LDG.E.128` + self-resetting `atomicAdd`/`atomicExch` last-CTA Split-KV + fused sigmoid gate → **`1.59×` H200 / `1.90×` B200**. |

### Stage 3 — Non-Vacuous `verify_and_time` + Architecture-Specific Variant Ranking

Every candidate evaluation in [`discover_and_verify.py`](./discover_and_verify.py):
1. **Validates the verifier first** via a corrupted-output negative control (`run_negative_control` flips 2 bytes of `expected_outputs["out"]` and asserts TSim rejects it).
2. **Checks full tensor numerical equivalence** against independent pure-Python IEEE-754 FP32 / RNE-BF16 reference implementations in [`oracles.py`](./oracles.py) (including edge cases such as `PAD_SLOT_ID = -1` negative KV slots and non-contiguous paged `block_table` permutations).
3. **Ranks `2–7` grid/CTA/tile variants per `(GPU, B, L)` regime** (`g16_b64` vs `g8_b128` vs `g4_b256`; `8tile_b128` vs `4tile_b128`; `b512` vs `b256` 4→1 GDN super-kernel; `1split_b256` vs `1split_b128` vs `atomic_splitk` `s ∈ {4, 8, 16}`), discovering batch- and context-dependent crossovers that static heuristics miss.

### Stage 4 — Sim-to-Silicon Transfer Verification on Physical H200 & B200

- **Bit-Exact Functional Parity:** **`44 / 44` (`100.0%`)** of TSim `sm_90a` output tensors on the Full-Attention suite matched physical NVIDIA H200 silicon **bit-for-bit (`SHA-256`)** — including `atomicAdd` / `atomicExch` self-resetting semaphores, `__threadfence()` (`MEMBAR.GL`), and `ld.global.cg` / `st.global.cg` cache-bypassing Split-KV accumulators.
- **Zero-Regret Variant Selection:** Across all `6` multi-variant Target-2 `(B, L)` regimes (`5–7` variants each), TSim achieved **Spearman `ρ = 1.000`** and **`0.00%` variant-selection regret** on physical H200 `32 ns` CUPTI timers.

---

## 3. Files in `tsim_search/`

- [`discover_and_verify.py`](./discover_and_verify.py) — Zero-GPU TSim candidate sweep, negative-control verifier, offline ledger replay, and single-candidate JSONL autoresearch harness.
- [`oracles.py`](./oracles.py) — Pure-Python IEEE-754 FP32 & RNE-BF16 deterministic input builders and reference oracles for all 15 `Qwen/Qwen3.8-27B` decode & prefill workloads.
- [`tsim_client.py`](./tsim_client.py) — Zero-dependency Seam 2 client for `https://api.sim.theoric.com` (`/v2/compile`, `/v2/blobs`, `/v2/evaluate`) and local `tsim-cli`.
- [`receipts/tsim_sim_to_silicon_ledger.json`](./receipts/tsim_sim_to_silicon_ledger.json) — Distilled TSim (`H200` & `B200`) + physical `H200` CUPTI discovery and sim-to-silicon audit ledger.
