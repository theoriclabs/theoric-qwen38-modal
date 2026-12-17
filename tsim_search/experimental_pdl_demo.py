#!/usr/bin/env python3
"""[EXPERIMENTAL — NOT ENABLED IN PRODUCTION] Programmatic Dependent Launch (PDL) Overlap Example.

Demonstrates how TSim evaluates cross-kernel Hopper/Blackwell Programmatic Dependent Launch
(`cudaTriggerProgrammaticLaunchCompletion` / `cudaGridDependencySynchronize`) on the
`Residual Add + (1+w) RMSNorm -> Gated DeltaNet Projection` pair in `Qwen/Qwen3.8-27B` (`B=1, K=5120`),
and how TSim catches missing synchronization when the consumer reads activations before waiting.

IMPORTANT CAVEATS:
  - PDL is DISABLED in production (`theoric-qwen38 v0.5.0 / v0.5.1`).
  - All numbers below are **modeled TSim cycles** on synthetic BF16 inputs; **physical GPU validation is pending**.
  - The merged 16,480-row H200 result used an experimental memory-queue timing precision mode.
  - Because the absolute overlap savings (~1,392-1,524 cycles) stay roughly constant while the merged
    16,480-row projection takes ~98,186 cycles, the relative gain shrinks from ~21% (isolated 96-row)
    to ~1.42% (merged 16,480-row).

Usage:
  python3 tsim_search/experimental_pdl_demo.py
  python3 tsim_search/experimental_pdl_demo.py --dump-cu pdl_overlap_demo.cu
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUNDLED_LEDGER = HERE / "receipts" / "tsim_sim_to_silicon_ledger.json"

# Minimal illustrative CUDA C++ pair showing valid PDL overlap vs missing-wait hazard.
# Requires CUDA 12.0+ / sm_90a+ (`cudaLaunchAttributeProgrammaticStreamSerialization`).
PDL_ILLUSTRATIVE_CUDA = r"""
#include <cuda_bf16.h>
#include <stdint.h>

// Producer: Residual add + (1+w) GemmaRMSNorm (`D = 5120`, `block = [640, 1, 1]`).
// Triggers secondary launch early once inputs are loaded so the consumer can issue
// independent weight loads (`W`) before normalized activations (`norm_out`) are ready.
extern "C" __global__ void pdl_demo_rmsnorm_producer(
    const __nv_bfloat16* __restrict__ x_in,
    const __nv_bfloat16* __restrict__ res_in,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ res_out,
    __nv_bfloat16* __restrict__ norm_out,
    float eps
) {
    const uint32_t tid = threadIdx.x;
    const uint4 xv = reinterpret_cast<const uint4*>(x_in)[tid];
    const uint4 rv = reinterpret_cast<const uint4*>(res_in)[tid];

    // Signal secondary kernel to start weight-prefetch phase while RMSNorm reduces.
    #if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    #endif

    // ... standard 20-warp reduction + (1+w) normalization writing `res_out` and `norm_out` ...
    (void)xv; (void)rv; (void)weight; (void)res_out; (void)norm_out; (void)eps;
}

// Consumer (VALID): Prefetches weight matrix rows `W` BEFORE `griddepcontrol.wait`,
// then waits for producer completion before reading `norm_out`.
extern "C" __global__ void pdl_demo_proj_consumer_valid(
    const __nv_bfloat16* __restrict__ norm_out,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ Y,
    uint32_t N,
    uint32_t K
) {
    const uint32_t row = blockIdx.x;
    const uint32_t lane = threadIdx.x & 31u;
    if (row >= N) return;
    const uint4* w4 = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * K);

    // Phase 1 (overlapped with producer RMSNorm): issue independent weight loads.
    uint4 w_prefetch[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        w_prefetch[i] = w4[lane + i * 32u];
    }

    // Synchronization boundary: guarantees `norm_out` writes from producer are visible.
    #if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
    #endif

    // Phase 2: safe to read `norm_out` and accumulate dot product.
    const uint4* x4 = reinterpret_cast<const uint4*>(norm_out);
    (void)w_prefetch; (void)x4; (void)Y;
}

// Consumer (INVALID — missing `griddepcontrol.wait`): reads `norm_out` while producer
// is still executing. TSim catches this cross-launch read-before-wait hazard on both H200 and B200.
extern "C" __global__ void pdl_demo_proj_consumer_missing_wait(
    const __nv_bfloat16* __restrict__ norm_out,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ Y,
    uint32_t N,
    uint32_t K
) {
    const uint32_t row = blockIdx.x;
    const uint32_t lane = threadIdx.x & 31u;
    if (row >= N) return;
    const uint4* x4 = reinterpret_cast<const uint4*>(norm_out);
    const uint4* w4 = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * K);
    // BUG: reading `x4[lane]` BEFORE `griddepcontrol.wait;` -> TSim flags synchronization violation!
    const uint4 xv = x4[lane];
    const uint4 wv = w4[lane];
    (void)xv; (void)wv; (void)Y;
}
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dump-cu", default=None, help="Write illustrative valid-vs-missing-wait PDL CUDA source to file")
    args = parser.parse_args()

    if args.dump_cu:
        Path(args.dump_cu).write_text(PDL_ILLUSTRATIVE_CUDA.lstrip(), encoding="utf-8")
        print(f"Wrote illustrative PDL CUDA snippet to {args.dump_cu}")
        return

    ledger = json.loads(BUNDLED_LEDGER.read_text(encoding="utf-8"))
    pdl = ledger["experimental_pdl"]
    print("=" * 98)
    print("EXPERIMENTAL RESEARCH NOTE: Programmatic Dependent Launch (PDL) — NOT ENABLED IN PRODUCTION")
    print("=" * 98)
    print(f"Status                : {pdl['status']}")
    print(f"Physical GPU validated: {pdl['physical_gpu_validated']} (TSim modeled cycles only)")
    print(f"Scope                 : {pdl['scope_note']}\n")
    print(f"{'Projection (B=1, K=5120)':<32} {'GPU':<15} {'Serial cyc':>11} {'PDL cyc':>10} {'Saved':>9}  Queue Mode")
    print("-" * 98)
    for r in pdl["results"]:
        print(
            f"{r['projection']:<32} {r['gpu']:<15} {r['serial_cycles']:>11} {r['pdl_cycles']:>10} "
            f"{-r['cycles_saved_pct']:>+8.2f}%  {r['timing_queue']}"
        )
    print("\nSynchronization Safety Control:")
    print(
        "  Deliberately invalid consumer kernels that read normalized activations before "
        "`griddepcontrol.wait` (`cudaGridDependencySynchronize`) were caught and rejected on both H200 and B200."
    )
    print("  Production decision: Keep PDL OFF in production until physical H200/B200 CUDA-Graph timing is verified.")


if __name__ == "__main__":
    main()
