# AGENTS.md — Guide for External Coding Agents

This repository (`theoric-qwen38-modal`) packages the production `Qwen/Qwen3.8-27B` Hopper (`sm_90a`) and Blackwell (`sm_100a`) CUDA kernels together with a **zero-GPU Theoric TSim (`https://api.sim.theoric.com`) autoresearch harness** so coding agents can inspect, modify, verify, and optimize CUDA kernels without reserving a physical GPU.

---

## 1. Repository Structure

```text
theoric-qwen38-modal/
├── README.md                              # External engineer evaluation summary & verified H200 E2E results
├── AGENTS.md                              # This agent operating guide
├── docs/                                  # Detailed benchmarks, integration, inventory, correctness, methodology
├── pyproject.toml                         # Package metadata (theoric-qwen38 v0.6.0)
├── modal_quickstart.py                    # Synthetic Modal H200/B200 microbenchmark (no 55.56 GB checkpoint)
├── modal_e2e_ab.py                        # Full 64-layer Qwen/Qwen3.8-27B vLLM + SGLang A/B benchmark
├── modal_serve.py                         # Turnkey OpenAI-compatible Modal vLLM server
├── theoric_qwen38/
│   ├── __init__.py                        # Public Python API (patch_vllm, patch_sglang, ops)
│   ├── ext.py                             # PyTorch C++/CUDA bindings, shape dispatch, cuBLASLt cache, patchers
│   ├── precompile.py                      # AOT sm_90a/sm_100a wheel/container precompiler
│   ├── autoload.py                        # Lazy site-packages .pth hook for THEORIC_QWEN38_PATCH=1
│   └── csrc/qwen38_27b_kernels.cu         # Authoritative 50 extern "C" __global__ CUDA kernels
├── tsim_search/
│   ├── README.md                          # Full 21-family matrix, API contract, sim-to-silicon tables
│   ├── discover_and_verify.py             # Main CLI: --replay-receipts, --list-workloads, --live, --candidate-cu
│   ├── workloads.py                       # Authoritative 21-family WORKLOAD_CATALOG + PRODUCTION_MATRIX_DISPATCH
│   ├── oracles.py                         # Pure-Python IEEE-754 FP32/BF16 reference oracles & qNaN builders
│   ├── tsim_client.py                     # Stdlib-only sim-protocol.v1.json (v1.2.0) HTTP/local client
│   ├── agent_opt_example.py               # Self-contained 4-variant B=1 GEMV optimization loop demo
│   ├── experimental_pdl_demo.py           # Experimental PDL modeled-cycles & sync-check demo (disabled in prod)
│   └── receipts/
│       ├── tsim_sim_to_silicon_ledger.json # Sanitized TSim + H200/B200 receipts & aggregate stats
│       ├── e2e_h200_v060_ab.json           # Sanitized H200 v0.6.0 vLLM + SGLang E2E A/B receipt
│       └── e2e_h200_v050_ab.json           # Archived H200 v0.5.0 E2E A/B receipt
└── tests/
    └── test_tsim_search.py                # CPU-only regression test suite (zero GPU / zero API key)
```

---

## 2. Kernel Naming Conventions

All shipped GPU entrypoints live in `theoric_qwen38/csrc/qwen38_27b_kernels.cu` and follow:

```text
qwen38_<op>[_<strategy>][_<tile_or_grid>]_b<threads>[_<variant>]
```

- **Prefix:** `extern "C" __global__` with `qwen38_` prefix (required so `nvcc` exports unmangled C symbol names for `POST /v2/evaluate` `artifact.entry`).
- **Launch bounds:** Always annotate `__launch_bounds__(THREADS, MIN_BLOCKS_PER_SM)` so `ptxas` targets zero spills (`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`).
- **Strategy tags:**
  - `l1_m1`, `l1_m4`, `l1_w4r1_m1`, `l1_w4r1_m4`: L1-cached weight-streaming GEMV (1-warp/row or 4-warps/row).
  - `cpasync_hmma_m16_bn32`, `cpasync_warpk4_m16_bn8`: `cp.async.cg` + XOR-swizzled `ldmatrix` + `HMMA.16816`.
  - `streamk_*` + `streamk_*_fixup_bf16`: 2-launch Persistent Zero-Fence Stream-K (main tile sweep -> O(1) L2 boundary fixup).
  - `flex`: Runtime-strided / dtype-polymorphic production ABI (supports both vLLM and SGLang tensor layouts).

---

## 3. Adding a New Workload

To register a new Qwen workload in the zero-GPU harness:

1. **Catalog metadata (`tsim_search/workloads.py`):** Add a new entry to `WORKLOAD_CATALOG` with all required fields: `group`, `phase`, `calls_per_step`, `production_shapes`, `tsim_proxy_shape`, `supported_batches`, `baseline`, `oracle`, `input_gen`, `search_params`, `atol`, `rtol`, `diagnostics_watch`, `ranking_rule`, `hw_measurements`, and `dispatch_decision`.
2. **Numerical oracle (`tsim_search/oracles.py`):** Implement a deterministic IEEE-754 FP32 reference function (`oracle_<name>`) using `det_uniform_bf16` / `det_uniform_f32` inputs. Use Python stdlib by default (with optional NumPy fast-path) so the repo works with zero third-party dependencies.
3. **Fixture & launch builder (`tsim_search/discover_and_verify.py`):**
   - Add candidate specs to `CANDIDATE_VARIANTS["<workload_id>"]`.
   - Add buffer uploads + expected output hashes in `build_fixture(...)` — **always initialize output buffers and temporary partial workspaces (`Y`, `SK_PART`) with `qNaN`** (`make_qnan_bf16_bytes` / `make_qnan_fp32_bytes`).
   - Add launch argument construction in `build_launches(...)`.
4. **Regression test (`tests/test_tsim_search.py`):** Verify fixture construction, valid `sim-protocol.v1` dtypes/args, and oracle determinism.

---

## 4. Adding a CUDA Candidate

1. Create a standalone `.cu` file (e.g., `/tmp/my_candidate.cu`) — do **not** edit `theoric_qwen38/csrc/qwen38_27b_kernels.cu` until the candidate beats the baseline on TSim AND passes physical GPU verification.
2. Export the kernel with `extern "C" __global__` and match the exact parameter ABI of the target workload (`nosplit8`, `splitk11`, `streamk`, `std`, or `flex` — inspect `build_launches` in `tsim_search/discover_and_verify.py` or `qwen38_27b_kernels.cu`).
3. Include only standard CUDA headers (`<cuda_bf16.h>`, `<cuda_fp16.h>`, `<stdint.h>`). Never include PyTorch or host-side headers inside `.cu` files sent to `POST /v2/compile`.

---

## 5. Running the Numerical Oracle

- Every `--live` evaluation runs `oracles.py` locally to compute expected output tensors, uploads them via `PUT /v2/blobs/{ref}`, and sets `protocol.mode = "verify_and_time"` on `POST /v2/evaluate`.
- **Tolerances:**
  - BF16 linear / GEMV / HMMA / Stream-K / SwiGLU: `comparator="allclose"`, `atol=0.05`, `rtol=0.04` (accounts for BF16 K-reduction rounding and `MUFU.TANH` `<= 1` BF16 ULP).
  - Non-GEMM BF16 ops (RMSNorm, Conv1d, GDN, QK-MRoPE, GQA): `atol=0.04..0.08`, `rtol=0.02..0.05` (with exact byte SHA-256 verification against hardware receipts for non-SwiGLU kernels).
- **Negative control:** By default `discover_and_verify.py --live` first flips bit 0 of an expected output buffer and asserts TSim returns `status="numerical_mismatch"` before trusting any passing run.

---

## 6. Calling the Public TSim API (`tsim_client.py`)

Never hardcode API keys; always read `TSIM_API_KEY` from the environment (`export TSIM_API_KEY="tsim_..."`).

```bash
# Check health & auth
curl -s https://api.sim.theoric.com/healthz
curl -s -H "Authorization: Bearer $TSIM_API_KEY" https://api.sim.theoric.com/v2/whoami
curl -s -H "Authorization: Bearer $TSIM_API_KEY" https://api.sim.theoric.com/v2/hardware
```

**Mandatory `sim-protocol.v1.json` (`v1.2.0`) rules:**
- Supported targets: `nvidia/h100_sxm` (`sm_90a`), `nvidia/h200_sxm` (`sm_90a`), `nvidia/b200_sxm` (`sm_100a`), `nvidia/b300_sxm` (`sm_100a`).
- Compile flags (`POST /v2/compile`): max `32` flags, `timeout_s <= 60`. Recommended flags: `["-O3", "--ftz=true", "--prec-div=true", "--prec-sqrt=false"]`.
- Valid buffer `dtype` values: `fp16`, `bf16`, `fp32`, `fp64`, `int8`, `uint8`, `int32`, `int64`, `bool`, `bytes`. **Never use `"uint32"`** (use `"int32"` for semaphore/counter arrays).
- Valid scalar `LaunchArg` forms: `"buf:<name>"`, `{"u32": ...}`, `{"i32": ...}`, `{"u64": ...}`, `{"i64": ...}`, `{"f32": ...}`, `{"f64": ...}`. **Use `{"u64": 0}` for null pointers**, never `{"ptr": 0}`.
- Inspect any generated request with `--dump-manifest /tmp/manifest.json`.

---

## 7. Understanding Simulator Diagnostics

Every passing `POST /v2/evaluate` response includes `timing` and `diagnostics`:

- `timing.cycles` & `timing.predicted_ps`: Modeled GPU execution cycles and wall-clock time (`predicted_us = predicted_ps / 1e6`) under `cache_state="cold_l2"`.
- `diagnostics.resources.registers_per_thread` & `compile_resp.spill_bytes`: Check occupancy cliffs (`<= 64` regs/thread = 8 warps/SM; `> 64` halves occupancy; **`spill_bytes > 0` is an automatic reject**).
- `diagnostics.bottleneck`: Dominant limiter (`memory_bw`, `compute`, `latency`, `occupancy`).
- `diagnostics.stall_breakdown_pct`: Top SASS stall reasons and what to try next:
  - `long_scoreboard` (>60%): Global memory latency/bandwidth bound -> widen loads to `uint4` (128-bit), increase CTA count (e.g., 4 warps/row `w4r1`), add `cp.async.cg` double/triple buffering, or increase K-splitting.
  - `fixed_stall` / `math_pipe_throttle`: Instruction dependency chains -> unroll inner loops, add 2-way/4-way independent FMA accumulators (ILP), replace `expf`/`div` with `MUFU.TANH` where tolerance permits.
  - `barrier` / `short_scoreboard`: Excess `__syncthreads()` or SMEM bank conflicts -> use `__shfl_down_sync` / `__shfl_xor_sync` warp reductions or XOR-swizzled SMEM layouts.
  - `cp_async_wait`: Pipeline depth too shallow -> prefetch an extra `K`-stage before `cp.async.wait_group`.
- Pass `--diag-level instruction_hotspots` when you need PC-level SASS hotspot breakdowns.

---

## 8. Interpreting Performance Measurements

Never conflate these four tiers of evidence:
1. **TSim Modeled Cycles (`--live`):** Best for fast zero-GPU iteration, stall diagnosis, and variant ranking (`6.07%` MAPE on `v0.5.0` GEMM v2, `8/8` Stream-K top-1 ranking). Use proxy shapes (`N=640, K=1024`) for fast simulation, then check full-shape CTA wave quantization (`N_prod / BN` vs `132` H200 SMs or `148` B200 SMs).
2. **Physical Isolated Cold-L2 Microbenchmark (`modal_quickstart.py` / CUPTI):** Measures true HBM3e weight streaming when weights do not reside in L2 (closest proxy for a 55.56 GB 64-layer step).
3. **Physical In-CUDA-Graph Microbenchmark (`modal_quickstart.py`):** Captures launch-overhead savings, but note repeated replays of a single synthetic weight matrix stay warm in L2!
4. **Physical 64-Layer End-to-End Serving (`modal_e2e_ab.py`):** Ground truth for promotion (`vLLM` / `SGLang` throughput & decode step latency). Remember our real `B=2` L2-eviction finding: an isolated CUPTI winner can occasionally lose in full 64-layer E2E if its grid evicts shared activations!

---

## 9. Rejecting Invalid Optimizations

Automatically **REJECT** (`decision: "reject"`) any candidate that triggers:
- `status == "numerical_mismatch"` (exceeds `atol`/`rtol` or leaves `qNaN` in `Y`).
- `status == "compile_error"` or `status == "runtime_error"` (illegal memory access, deadlock, race).
- `spill_bytes > 0` on `sm_90a` or `sm_100a`.
- Non-deterministic outputs across repeated CUDA-Graph replays (always check Stream-K / atomic split-K under `qNaN`-poisoned workspaces with zero `cudaMemsetAsync`).

Automatically **REVERT** (`decision: "revert"`) any valid candidate that does not beat the current best `predicted_us` / `cycles` on the target GPU (or regresses physical H200/B200 CUPTI, as happened in our V5 Fused RMSNorm+GEMM study where `60/60` decisions returned `keep_current_v050`).

---

## 10. Recording Experiment Receipts

Pass `--ledger experiments.jsonl` and `--hypothesis "..."` on every `--live` call. `discover_and_verify.py` appends a structured JSON line containing `timestamp`, `gpu`, `target`, `workload`, `batch`, `candidate_id`, `status`, `cycles`, `predicted_us`, `regs_per_thread`, `spill_bytes`, `top_stall`, `hypothesis`, and `decision` (`keep` | `revert` | `reject`). Never edit ledger entries retroactively; keep failed hypotheses in the log to prevent repeating dead ends.

---

## 11. Verifying a Winner on Physical Hardware

Before promoting a TSim winner to production:
1. Run `modal run modal_quickstart.py --gpu H200 --out-json h200_check.json` (and `--gpu B200` if targeting Blackwell) — verifies `ptxas` zero spills, `torch.testing.assert_close`, and Cold-L2 / In-CUDA-Graph speedup on full production dimensions (`N=5120..34816`).
2. For matrix or dispatch-table changes, run full-model E2E verification via `modal run modal_e2e_ab.py --framework both --out-json e2e_ab.json` and check both throughput (`B=1..16`) and greedy generation parity (`long_2048_match == True` and `exact_128_matches`).
3. Do **not** spend paid GPU credits speculatively; exhaust zero-GPU TSim exploration first.

---

## 12. Integrating a Candidate into Framework Dispatch

1. Add the verified `extern "C" __global__` kernel to `theoric_qwen38/csrc/qwen38_27b_kernels.cu`.
2. Add the forward declaration and shape/batch guard inside `theoric_qwen38/ext.py` (`dispatch_linear_decode_raw` for linear ops, `launch_theoric_mlp` for MLP, or the relevant `launch_*` wrapper). Keep stock fallbacks intact for all unsupported shapes/batches.
3. Update `tsim_search/workloads.py` and `tsim_search/discover_and_verify.py` so `50/50` (or `N/N`) entrypoint coverage stays at 100%.
4. Run `python3 -m unittest discover -s tests` (verifies entrypoint coverage, oracles, manifests, and zero local paths/secrets).
5. Precompile on target GPUs (`theoric-qwen38-precompile --arch sm_90a,sm_100a`) and confirm 0 spills.

---

## Autonomous Example Optimization Task

An agent can execute the following self-contained optimization task end-to-end with only `TSIM_API_KEY` set:

**Goal:** Improve `Qwen/Qwen3.8-27B` `B=4` BF16 `mlp_down` (`N=5120, K=17408`, proxy `N=640, K=1024`) over the shipped `v0.5.0` kernel `qwen38_cpasync_hmma_m16_bn32_b128` (`num_splits=4`) on Hopper H200 (`sm_90a`) and Blackwell B200 (`sm_100a`).

1. **Baseline measurement (zero-GPU):**
   ```bash
   python3 tsim_search/discover_and_verify.py --live \
     --workload skinny_gemm_hmma --gpu H200,B200 --batches 4 \
     --diag-level instruction_hotspots --ledger /tmp/task_mlp_down.jsonl
   ```
2. **Extract baseline kernel:** Copy `qwen38_cpasync_hmma_m16_bn32_b128` (and its helper inlines) from `theoric_qwen38/csrc/qwen38_27b_kernels.cu` into `/tmp/opt_mlp_down.cu` under a new `extern "C" __global__` symbol (e.g., `cand_mlp_down_v1`).
3. **Iterate on 3 hypotheses driven by TSim diagnostics:**
   - *Hypothesis 1:* Tune `num_splits` (`2`, `4`, `8`) or increase `cp.async` pipeline staging to hide `long_scoreboard` / `cp_async_wait` stalls.
   - *Hypothesis 2:* Adjust `BN` tile width (`16` vs `32` vs `64`) and warp K-partitioning to reduce `fixed_stall` and semaphore contention.
   - *Hypothesis 3:* Test zero-fence 2-launch Stream-K (`main -> fixup`) with `qNaN`-poisoned `SK_PART` to eliminate split-K semaphore atomics.
4. **Evaluate each candidate:**
   ```bash
   python3 tsim_search/discover_and_verify.py --live \
     --workload skinny_gemm_hmma \
     --candidate-cu /tmp/opt_mlp_down.cu --entry cand_mlp_down_v1 \
     --abi splitk11 --grid 20,4,1 --block 128,1,1 --num-splits 4 \
     --batches 4 --gpu H200,B200 \
     --hypothesis "3-stage cp.async pipeline with BN=32, ns=4" \
     --ledger /tmp/task_mlp_down.jsonl
   ```
5. **Acceptance criteria:**
   - `status == "ok"` on both `H200` and `B200` (including `qNaN`-poisoned `Y` and `has_residual=True` via `--has-residual`).
   - `spill_bytes == 0` on both `sm_90a` and `sm_100a`.
   - Strictly lower `cycles` and `predicted_us` than the shipped baseline in `/tmp/task_mlp_down.jsonl`.
6. **Deliverable:** Summarize the JSONL table, explain the winning SASS stall reduction, and provide the exact `ext.py` dispatch diff plus `modal run modal_quickstart.py` verification command.
