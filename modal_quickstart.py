#!/usr/bin/env python3
"""Lightweight Modal H200 / B200 Synthetic Kernel Verification & Microbenchmark (`v0.5.1`).

No 55.56 GB checkpoint download required. Compiles the CUDA extension ahead-of-time in the
Modal image layer, verifies numerical parity (`torch.testing.assert_close`) BEFORE reporting
performance, and benchmarks representative synthetic `Qwen/Qwen3.8-27B` workloads:

  1. `v0.5.0` Matrix-Streaming Decode (`B in {1, 2, 4, 8, 16}`):
     - Fused `mlp_gate_up_swiglu + mlp_down` (`34816x5120` + `5120x17408`): `l1_m1` (B=1) and
       Persistent Zero-Fence Stream-K (`B=2..16`) + `cp.async` HMMA vs PyTorch `F.linear` + `silu_and_mul`
     - `mlp_down` & `mlp_down + residual` (`5120x17408`): `gemv_l1_m1` / `cpasync_hmma_m16_bn32`
     - `gdn_in_proj` (`16480x5120`): `gemv_l1_m1` / `gemv_l1_m4` / tuned `cuBLASLt`
     - `out_proj_6144` (`5120x6144`): `gemv_l1_w4r1_m1` / `cpasync_warpk4_m16_bn8`
     - `attn_qkv_proj` (`14336x5120`): `gemv_l1_w4r1_m1` / `gemv_l1_m4`
  2. Non-GEMM Decode (`B in {1, 8, 16}`): RMSNorm, Causal Conv1d, GDN 4-into-1 super-kernel,
     QK-RMSNorm + MRoPE + KV-cache, Sigmoid Gate, Sliced SwiGLU vs live `vLLM 0.35.0` ops.
  3. 16-Layer Full-Attention Pipeline (`FA3`/`FA2` vs 2-Kernel All-Fused vs Hybrid Adaptive).
  4. Prefill Sub-Workloads (`N in {128, 512, 2048, 4096}`) + `ptxas` zero-spill audit.

Scope disclaimer:
  This synthetic microbenchmark validates kernel correctness and per-operator speedups without
  downloading the 55.56 GB model checkpoint. It does NOT reproduce the full 64-layer end-to-end
  serving throughput gain (+8.07% vLLM / +6.53% SGLang at B=1 on H200); run `modal run modal_e2e_ab.py`
  for full end-to-end serving A/B measurements.

Usage:
    modal run modal_quickstart.py                                  # NVIDIA H200 (sm_90a)
    modal run modal_quickstart.py --gpu B200                       # NVIDIA B200 (sm_100a)
    modal run modal_quickstart.py --gpu H200 --out-json h200.json  # Save structured JSON receipt
"""
from __future__ import annotations

from pathlib import Path
import modal

HERE = Path(__file__).resolve().parent

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("g++", "build-essential", "ninja-build", "git", "libnuma1", "libibverbs1")
    .pip_install(
        "vllm==0.35.0",
        "cuda-toolkit[nvcc,cccl,cudart]==13.0.3",
        "ninja",
    )
    .add_local_dir(
        str(HERE),
        remote_path="/opt/theoric-qwen38-modal",
        copy=True,
        ignore=[".git", "__pycache__", "*.pyc", "build", "dist", "*.egg-info", "modal_*.py"],
    )
    .run_commands(
        "pip install --no-deps --no-build-isolation /opt/theoric-qwen38-modal",
        "theoric-qwen38-precompile --arch sm_90a,sm_100a",
    )
)

app = modal.App("theoric-qwen38-quickstart", image=image)


def _benchmark_on_active_gpu() -> dict:
    import math
    import time
    import torch
    import torch.nn.functional as F
    import theoric_qwen38 as tq
    from theoric_qwen38 import ext as q38
    import vllm
    import vllm._custom_ops  # noqa: F401 - registers torch.ops._C

    t0 = time.perf_counter()
    q38.get_ext()
    ext_load_ms = (time.perf_counter() - t0) * 1000.0

    device = torch.device("cuda")
    props = torch.cuda.get_device_properties(device)
    gpu_name = torch.cuda.get_device_name(device)
    cap = torch.cuda.get_device_capability(device)
    sm_arch = f"sm_{cap[0]}{cap[1]}"
    hbm_gb = round(props.total_memory / (1024.0**3), 1)
    print(
        f"\nGPU: {gpu_name} ({sm_arch}, {props.multi_processor_count} SMs, {hbm_gb} GB HBM) | "
        f"theoric-qwen38 {tq.__version__} | vLLM {vllm.__version__} | "
        f"PyTorch {torch.__version__} (CUDA {torch.version.cuda}) | Prebuilt .so load: {ext_load_ms:.1f} ms"
    )
    print(
        "Scope: Synthetic BF16 microbenchmarks (no 55.56 GB checkpoint download). Validates correctness "
        "before timing across v0.5.0 matrix-streaming decode, non-GEMM decode, 16-layer full-attention, "
        "and prefill sub-workloads. Does NOT measure full 64-layer serving throughput (use modal_e2e_ab.py)."
    )

    from flashinfer.norm import gemma_fused_add_rmsnorm as fi_gemma_add_rmsnorm
    from vllm.model_executor.layers.fused_qk_norm_rope import (
        fused_qk_rmsnorm_rope_gate as vllm_qk_rope_gate,
    )
    from vllm.kernels.triton.fused_sigmoid_gate_mul import (
        fused_sigmoid_gate_mul as vllm_sig_gate_mul,
    )
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
        causal_conv1d_fn as vllm_cc1d_fn,
        causal_conv1d_update as vllm_cc1d_update,
    )
    from vllm.model_executor.layers.mamba.ops.gdn_prefill_conv import (
        gdn_prefill_conv as vllm_gdn_prefill_conv,
    )
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        fused_post_conv_prep as vllm_fused_post_conv_prep,
        fused_recurrent_gated_delta_rule_packed_decode as vllm_gdn_packed_decode,
    )
    from vllm.models.qwen3_5.common.fused_gdn_gated_norm import (
        fused_gdn_gated_rms_norm as vllm_fggn,
    )
    from vllm._custom_ops import reshape_and_cache_flash as vllm_reshape_and_cache
    from vllm.vllm_flash_attn import flash_attn_varlen_func
    try:
        from vllm.vllm_flash_attn import get_scheduler_metadata as fa_get_sched_meta
    except Exception:
        fa_get_sched_meta = None

    def vllm_silu_call(gu: torch.Tensor) -> torch.Tensor:
        out_s = torch.empty((gu.shape[0], gu.shape[1] // 2), dtype=gu.dtype, device=gu.device)
        torch.ops._C.silu_and_mul(out_s, gu)
        return out_s

    def vllm_sig_call(ao: torch.Tensor, go: torch.Tensor) -> torch.Tensor:
        r = vllm_sig_gate_mul(ao, go)
        return r[0] if isinstance(r, tuple) else r

    # 160 MB flush tensor cleanly exceeds both H200 (50 MB) and B200 (126 MB) L2 caches
    l2_flush = torch.empty((40 * 1024 * 1024,), dtype=torch.float32, device=device)
    kv_unit_scale = torch.ones((1,), dtype=torch.float32, device=device)

    def bench_us(fn, *, cold_l2: bool, warmup: int = 15, iters: int = 100) -> float:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        if not cold_l2:
            reps = 20
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for _ in range(reps):
                    fn()
            for _ in range(10):
                g.replay()
            torch.cuda.synchronize()
            starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
            ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
            for i in range(iters):
                starts[i].record()
                g.replay()
                ends[i].record()
            torch.cuda.synchronize()
            ts = sorted((s.elapsed_time(e) * 1000.0) / reps for s, e in zip(starts, ends))
            mid = len(ts) // 2
            return round(sum(ts[mid - 10 : mid + 10]) / 20.0, 3)

        starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        for i in range(iters):
            l2_flush.zero_()
            starts[i].record()
            fn()
            ends[i].record()
        torch.cuda.synchronize()
        ts = sorted(s.elapsed_time(e) * 1000.0 for s, e in zip(starts, ends))
        mid = len(ts) // 2
        return round(sum(ts[mid - 10 : mid + 10]) / 20.0, 3)

    report = {
        "schema": "theoric.qwen38.modal_quickstart.v2",
        "environment": {
            "gpu_name": gpu_name,
            "sm_arch": sm_arch,
            "sm_count": int(props.multi_processor_count),
            "hbm_gb": hbm_gb,
            "theoric_qwen38_version": tq.__version__,
            "vllm_version": vllm.__version__,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "ext_load_ms": round(ext_load_ms, 2),
        },
        "scope": {
            "mode": "synthetic_kernel_microbenchmark",
            "checkpoint_required": False,
            "measured_components": [
                "v0.5.0 matrix-streaming decode (mlp_gate_up_swiglu+mlp_down, mlp_down, mlp_down+residual, gdn_in_proj, out_proj_6144, attn_qkv_proj) across B in {1, 2, 4, 8, 16}",
                "non-GEMM decode ops (RMSNorm, causal_conv1d, GDN 4-into-1 super-kernel, qk_rmsnorm_mrope_gate, qkv_mrope_kvcache, sigmoid_gate, sliced_swiglu) across B in {1, 8, 16}",
                "16-layer full-attention pipeline (FA3/FA2 vs 2-kernel all-fused vs hybrid adaptive)",
                "prefill non-GEMM ops across N in {128, 512, 2048, 4096} + ptxas zero-spill audit",
            ],
            "excluded_components": [
                "full 64-layer model weights (55.56 GB BF16 checkpoint)",
                "lm_head [248320, 5120] projection (omitted from quickstart to keep memory/runtime lightweight)",
                "serving engine scheduler, tokenizer, sampling, and KV-cache manager overhead",
            ],
            "disclaimer": (
                "Synthetic microbenchmarks validate numerical parity and per-operator speedups; "
                "they do NOT reproduce the full 64-layer end-to-end serving throughput result "
                "(+8.07% vLLM / +6.53% SGLang at B=1 on H200). Run `modal run modal_e2e_ab.py` for E2E."
            ),
        },
        "gpu": gpu_name,
        "ext_load_ms": round(ext_load_ms, 2),
        "matrix_streaming_v050": {},
        "batches": {},
    }
    torch.manual_seed(2026)

    # ---- Section 1: v0.5.0 Matrix-Streaming Decode (GEMV, w4r1, Skinny HMMA, Stream-K MLP) ----
    w_gu = torch.randn((34816, 5120), dtype=torch.bfloat16, device=device) * 0.02
    w_dn = torch.randn((5120, 17408), dtype=torch.bfloat16, device=device) * 0.02
    w_gdn = torch.randn((16480, 5120), dtype=torch.bfloat16, device=device) * 0.02
    w_out = torch.randn((5120, 6144), dtype=torch.bfloat16, device=device) * 0.02
    w_qkv = torch.randn((14336, 5120), dtype=torch.bfloat16, device=device) * 0.02

    # Mirror production vLLM/SGLang startup: prewarm cuBLASLt heuristic cache for non-5120-row shapes
    _, _, ws_lt = q38._get_gemm_workspace(device)
    for w_pw in (w_gu, w_gdn, w_qkv):
        q38.get_ext().prewarm_cublaslt_shape(w_pw, ws_lt)
    torch.cuda.synchronize()

    def stock_mlp_call(x_in: torch.Tensor) -> torch.Tensor:
        gu = F.linear(x_in, w_gu)
        return F.linear(vllm_silu_call(gu), w_dn)

    print("\n================ v0.5.0 Matrix-Streaming Decode (Synthetic BF16, B in {1,2,4,8,16}) ================")
    for B in (1, 2, 4, 8, 16):
        x_5k = torch.randn((B, 5120), dtype=torch.bfloat16, device=device) * 0.5
        x_17k = torch.randn((B, 17408), dtype=torch.bfloat16, device=device) * 0.5
        x_6k = torch.randn((B, 6144), dtype=torch.bfloat16, device=device) * 0.5
        res_5k = torch.randn((B, 5120), dtype=torch.bfloat16, device=device) * 0.5

        matrix_specs = [
            (
                "mlp_fused_block (34816x5120+5120x17408)",
                64,
                2 * (34816 * 5120 + 5120 * 17408 + B * (5120 + 5120)),
                "l1_m1+gemv_l1_m1" if B == 1 else (f"streamk_G{396 if B <= 4 else 264}+hmma_s4"),
                lambda: stock_mlp_call(x_5k),
                lambda: q38._op_theoric_mlp(x_5k, w_gu, w_dn),
            ),
            (
                "mlp_down (5120x17408)",
                64,
                2 * (5120 * 17408 + B * (17408 + 5120)),
                "gemv_l1_m1" if B == 1 else "cpasync_hmma_m16_bn32_s4",
                lambda: F.linear(x_17k, w_dn),
                lambda: q38._op_theoric_linear(x_17k, w_dn),
            ),
            (
                "mlp_down_plus_res (5120x17408)",
                64,
                2 * (5120 * 17408 + B * (17408 + 10240)),
                "gemv_l1_m1" if B == 1 else "cpasync_hmma_m16_bn32_s4",
                lambda: torch.addmm(res_5k, x_17k, w_dn.t()),
                lambda: q38._op_theoric_linear_addend(x_17k, w_dn, res_5k),
            ),
            (
                "gdn_in_proj (16480x5120)",
                48,
                2 * (16480 * 5120 + B * (5120 + 16480)),
                "gemv_l1_m1" if B == 1 else ("gemv_l1_m4" if B == 2 else "tuned_cublaslt"),
                lambda: F.linear(x_5k, w_gdn),
                lambda: q38._op_theoric_linear(x_5k, w_gdn),
            ),
            (
                "out_proj_6144 (5120x6144)",
                64,
                2 * (5120 * 6144 + B * (6144 + 5120)),
                "gemv_l1_w4r1_m1" if B == 1 else ("cpasync_warpk4_m16_bn8" if B == 2 else "stock_fallback"),
                lambda: F.linear(x_6k, w_out),
                lambda: q38._op_theoric_linear(x_6k, w_out),
            ),
            (
                "attn_qkv_proj (14336x5120)",
                16,
                2 * (14336 * 5120 + B * (5120 + 14336)),
                "gemv_l1_w4r1_m1" if B == 1 else ("gemv_l1_m4" if B == 2 else ("stock_fallback" if B <= 8 else "tuned_cublaslt")),
                lambda: F.linear(x_5k, w_qkv),
                lambda: q38._op_theoric_linear(x_5k, w_qkv),
            ),
        ]

        # 1. Verify numerical parity BEFORE reporting any latency numbers
        parity_errs: dict[str, float] = {}
        for name, _calls, _nbytes, _disp, fn_base, fn_opt in matrix_specs:
            ref_y = fn_base()
            opt_y = fn_opt()
            torch.testing.assert_close(ref_y.float(), opt_y.float(), rtol=4e-2, atol=5e-2)
            parity_errs[name] = round(float((ref_y.float() - opt_y.float()).abs().max().item()), 5)

        print(f"\n--- Matrix Decode B={B:2d} (All 6/6 BF16 assert_close parity checks PASSED) ---")
        print(
            f"{'Matrix Workload':40s} | {'Dispatch':24s} | {'Cold-L2 (Stock -> Ours)':>28s} | "
            f"{'BW':>8s} | {'Graph (Stock -> Ours)':>26s}"
        )
        print("-" * 138)
        m_res = {}
        for name, calls, nbytes, disp, fn_base, fn_opt in matrix_specs:
            cb = bench_us(fn_base, cold_l2=True, warmup=10, iters=50)
            co = bench_us(fn_opt, cold_l2=True, warmup=10, iters=50)
            wb = bench_us(fn_base, cold_l2=False, warmup=10, iters=50)
            wo = bench_us(fn_opt, cold_l2=False, warmup=10, iters=50)
            gbs = round((nbytes / (co * 1e-6)) / 1e9, 1)
            m_res[name] = {
                "calls_per_step": calls,
                "dispatch": disp,
                "max_abs_err": parity_errs[name],
                "parity_passed": True,
                "stock_cold_us": cb,
                "theoric_cold_us": co,
                "cold_speedup": round(cb / co, 3),
                "theoric_cold_gbs": gbs,
                "stock_graph_us": wb,
                "theoric_graph_us": wo,
                "graph_speedup": round(wb / wo, 3),
            }
            print(
                f"{name:40s} | {disp:24s} | {cb:6.2f} -> {co:6.2f} us ({cb/co:4.2f}x) | "
                f"{gbs:6.0f}GB | {wb:6.2f} -> {wo:6.2f} us ({wb/wo:4.2f}x)"
            )
        report["matrix_streaming_v050"][str(B)] = m_res

    del w_gu, w_dn, w_gdn, w_out, w_qkv
    torch.cuda.empty_cache()

    for B in (1, 8, 16):
        x0 = torch.randn((B, 5120), dtype=torch.bfloat16, device=device)
        r0 = torch.randn((B, 5120), dtype=torch.bfloat16, device=device)
        w5120 = torch.randn((5120,), dtype=torch.bfloat16, device=device) * 0.2

        mixed_qkvz = torch.randn((B, 16384), dtype=torch.bfloat16, device=device)
        ba = torch.randn((B, 96), dtype=torch.bfloat16, device=device)
        b_view, a_view = ba[:, :48], ba[:, 48:]
        A_log = torch.randn((48,), dtype=torch.float32, device=device) * 0.3 - 0.5
        dt_bias = torch.randn((48,), dtype=torch.bfloat16, device=device) * 0.2
        w128 = torch.rand((128,), dtype=torch.bfloat16, device=device) + 0.5
        ssm_init = torch.randn((B + 4, 48, 128, 128), dtype=torch.float32, device=device) * 0.2
        slots = torch.arange(1, B + 1, dtype=torch.int32, device=device)
        scale = 1.0 / math.sqrt(128.0)

        conv_w = torch.randn((10240, 4), dtype=torch.bfloat16, device=device) * 0.2
        cs_ds_ref = torch.randn((B + 4, 10240, 3), dtype=torch.bfloat16, device=device)
        cs_ds_opt = cs_ds_ref.clone()

        qkv_attn = torch.randn((B, 14336), dtype=torch.bfloat16, device=device)
        qg_v, ki_v = qkv_attn[:, :12288], qkv_attn[:, 12288:13312]
        wq = torch.randn((256,), dtype=torch.bfloat16, device=device) * 0.2
        wk = torch.randn((256,), dtype=torch.bfloat16, device=device) * 0.2
        cos_sin = torch.randn((256, 64), dtype=torch.bfloat16, device=device)
        pos_2d = torch.randint(1, 128, (3, B), dtype=torch.int64, device=device)
        gate_up = torch.randn((B, 34816), dtype=torch.bfloat16, device=device)
        attn_o = torch.randn((B, 6144), dtype=torch.bfloat16, device=device)
        attn_g = torch.randn((B, 6144), dtype=torch.bfloat16, device=device)

        # Numerical parity assertions vs live vLLM 0.35.0 ops
        xr, rr = x0.clone(), r0.clone()
        xo, ro = x0.clone(), r0.clone()
        fi_gemma_add_rmsnorm(xr, rr, w5120, 1e-6)
        tq.fused_add_rmsnorm_2in_inplace(xo, ro, w5120, 1e-6)
        torch.testing.assert_close(xr.float(), xo.float(), rtol=1.6e-2, atol=3.5e-2)

        xc_ref = mixed_qkvz[:, :10240].clone()
        xc_opt = xc_ref.clone()
        vllm_cc1d_update(xc_ref, cs_ds_ref, conv_w, None, "silu", conv_state_indices=slots, validate_data=False)
        q38._op_conv1d_flex(xc_opt, conv_w, cs_ds_opt, slots, xc_opt, 3, 1, 1)
        torch.testing.assert_close(xc_ref.float(), xc_opt.float(), rtol=1.6e-2, atol=3.5e-2)
        torch.testing.assert_close(cs_ds_ref, cs_ds_opt, rtol=0.0, atol=0.0)

        ssm_r, ssm_f = ssm_init.clone(), ssm_init.clone()
        o_r = torch.empty((B, 1, 48, 128), dtype=torch.bfloat16, device=device)
        vllm_gdn_packed_decode(
            mixed_qkv=xc_ref, a=a_view, b=b_view, A_log=A_log, dt_bias=dt_bias,
            scale=scale, initial_state=ssm_r, out=o_r, ssm_state_indices=slots, use_qk_l2norm_in_kernel=True,
        )
        n_r = torch.empty((B, 6144), dtype=torch.bfloat16, device=device)
        vllm_fggn(
            x=o_r.view(B, 6144), z=mixed_qkvz[:, 10240:16384], weight=w128, out=n_r,
            eps=1e-6, num_v_heads=48, head_v_dim=128, norm_before_gate=True, activation="swish",
        )
        n_f = torch.empty((B, 48, 128), dtype=torch.bfloat16, device=device)
        q38._op_gdn_fused_flex(
            xc_ref, mixed_qkvz[:, 10240:16384], b_view, a_view, A_log, dt_bias, w128,
            n_f, ssm_f, slots, 1, scale, 1e-6,
        )
        torch.testing.assert_close(n_r.float(), n_f.view(B, 6144).float(), rtol=2e-2, atol=4.5e-2)
        torch.testing.assert_close(ssm_r, ssm_f, rtol=5e-3, atol=3e-3)

        rq, rk, rg = vllm_qk_rope_gate(
            qg_v, ki_v, wq, wk, cos_sin, pos_2d, 1e-6, 24, 4, 256, 64, mrope_section=[11, 11, 10], norm_beta=1.0
        )
        oq, ok, og = tq.qk_rmsnorm_mrope_gate(qg_v, ki_v, wq, wk, cos_sin, pos_2d, 1e-6)
        torch.testing.assert_close(rq.float(), oq.float(), rtol=1.6e-2, atol=3.5e-2)
        torch.testing.assert_close(rk.float(), ok.float(), rtol=1.6e-2, atol=3.5e-2)
        torch.testing.assert_close(rg.float(), og.float(), rtol=1.6e-2, atol=3.5e-2)

        # Verify Target 1 (`qkv_rmsnorm_mrope_kvcache`) across BOTH block_size=16 AND vLLM's block_size=832 + PAD_SLOT_ID=-1!
        vi_v = qkv_attn[:, 13312:14336]
        for blk_sz in (16, 832):
            kc_ref = torch.zeros((4, blk_sz, 4, 256), dtype=torch.bfloat16, device=device)
            vc_ref = torch.zeros((4, blk_sz, 4, 256), dtype=torch.bfloat16, device=device)
            kc_opt = kc_ref.clone()
            vc_opt = vc_ref.clone()
            kv_slots = torch.arange(3, 3 + B, dtype=torch.int64, device=device)
            if B > 1:
                kv_slots[-1] = -1  # verify PAD_SLOT_ID = -1 safety!
            rq2, rk2, rg2 = vllm_qk_rope_gate(
                qg_v, ki_v, wq, wk, cos_sin, pos_2d, 1e-6, 24, 4, 256, 64, mrope_section=[11, 11, 10], norm_beta=1.0
            )
            vllm_reshape_and_cache(rk2.view(B, 4, 256), vi_v.view(B, 4, 256), kc_ref, vc_ref, kv_slots, "auto", kv_unit_scale, kv_unit_scale)
            oq2, og2 = tq.qkv_rmsnorm_mrope_kvcache(
                qg_v, ki_v, vi_v, wq, wk, cos_sin, pos_2d, kc_opt, vc_opt, kv_slots, 1e-6
            )
            torch.testing.assert_close(rq2.float(), oq2.float(), rtol=1.6e-2, atol=3.5e-2)
            torch.testing.assert_close(rg2.float(), og2.float(), rtol=1.6e-2, atol=3.5e-2)
            torch.testing.assert_close(kc_ref.float(), kc_opt.float(), rtol=1.6e-2, atol=3.5e-2)
            torch.testing.assert_close(vc_ref, vc_opt, rtol=0.0, atol=0.0)

        kc_b = torch.zeros((4, 16, 4, 256), dtype=torch.bfloat16, device=device)
        vc_b = torch.zeros((4, 16, 4, 256), dtype=torch.bfloat16, device=device)
        kv_slots_b = torch.arange(1, 1 + B, dtype=torch.int64, device=device)

        raw_sg = vllm_sig_gate_mul(attn_o, attn_g)
        rsg = raw_sg[0] if isinstance(raw_sg, tuple) else raw_sg
        torch.testing.assert_close(rsg.float(), tq.attn_sigmoid_gate(attn_o, attn_g).float(), rtol=1.6e-2, atol=3.5e-2)
        torch.testing.assert_close(vllm_silu_call(gate_up).float(), tq.sliced_swiglu(gate_up).float(), rtol=1.6e-2, atol=4e-2)

        xc_bench = mixed_qkvz[:, :10240].contiguous()
        z_view = mixed_qkvz[:, 10240:16384]
        out_gdn_opt = torch.empty((B, 48, 128), dtype=torch.bfloat16, device=device)

        pairs = [
            ("rms_norm_1 (vs FlashInfer CUDA)", 128,
             lambda: fi_gemma_add_rmsnorm(xr, rr, w5120, 1e-6),
             lambda: q38._op_rmsnorm1_inplace(xo, ro, w5120, 1e-6)),
            ("causal_conv1d_ds (vs vLLM Triton)", 48,
             lambda: vllm_cc1d_update(xc_bench, cs_ds_ref, conv_w, None, "silu", conv_state_indices=slots, validate_data=False),
             lambda: q38._op_conv1d_flex(xc_bench, conv_w, cs_ds_opt, slots, xc_bench, 3, 1, 1)),
            ("gated_delta_rule (vs fla Triton)", 48,
             lambda: vllm_gdn_packed_decode(mixed_qkv=xc_bench, a=a_view, b=b_view, A_log=A_log, dt_bias=dt_bias, scale=scale, initial_state=ssm_r, out=o_r, ssm_state_indices=slots, use_qk_l2norm_in_kernel=True),
             lambda: q38._op_gdn_flex(xc_bench, a_view, b_view, A_log, dt_bias, out_gdn_opt, ssm_f, slots, 1, scale)),
            ("rmsnorm_gated_silu (vs Triton)", 48,
             lambda: vllm_fggn(x=out_gdn_opt.view(B, 6144), z=z_view, weight=w128, out=n_r, eps=1e-6, num_v_heads=48, head_v_dim=128, norm_before_gate=True, activation="swish"),
             lambda: q38._op_rmsnorm_gated_inplace(out_gdn_opt, w128, z_view, n_r.view(B, 48, 128), 1e-6)),
            ("gdn_post_conv_fused (4->1 super)", 48,
             lambda: (
                 vllm_gdn_packed_decode(mixed_qkv=xc_bench, a=a_view, b=b_view, A_log=A_log, dt_bias=dt_bias, scale=scale, initial_state=ssm_r, out=o_r, ssm_state_indices=slots, use_qk_l2norm_in_kernel=True),
                 vllm_fggn(x=o_r.view(B, 6144), z=z_view, weight=w128, out=n_r, eps=1e-6, num_v_heads=48, head_v_dim=128, norm_before_gate=True, activation="swish"),
             ),
             lambda: q38._op_gdn_fused_flex(xc_bench, z_view, b_view, a_view, A_log, dt_bias, w128, n_f, ssm_f, slots, 1, scale, 1e-6)),
            ("qk_rmsnorm_mrope_gate (vs Triton)", 16,
             lambda: vllm_qk_rope_gate(qg_v, ki_v, wq, wk, cos_sin, pos_2d, 1e-6, 24, 4, 256, 64, mrope_section=[11, 11, 10], norm_beta=1.0),
             lambda: q38._op_qk_rmsnorm_mrope_flex(qg_v, ki_v, wq, wk, cos_sin, pos_2d, 1e-6)),
            ("qkv_mrope_kvcache (2->1 vs vLLM)", 16,
             lambda: (
                 vllm_qk_rope_gate(qg_v, ki_v, wq, wk, cos_sin, pos_2d, 1e-6, 24, 4, 256, 64, mrope_section=[11, 11, 10], norm_beta=1.0),
                 vllm_reshape_and_cache(rk.view(B, 4, 256), vi_v.view(B, 4, 256), kc_b, vc_b, kv_slots_b, "auto", kv_unit_scale, kv_unit_scale),
             ),
             lambda: q38._op_qkv_mrope_kvcache_flex(qg_v, ki_v, vi_v, wq, wk, cos_sin, pos_2d, kc_b, vc_b, kv_slots_b, 1e-6)),
            ("attn_sigmoid_gate (vs Triton)", 16,
             lambda: vllm_sig_gate_mul(attn_o, attn_g),
             lambda: q38._op_sigmoid_gate(attn_o, attn_g, 6144)),
            ("sliced_swiglu (vs vLLM C++ CUDA)", 64,
             lambda: vllm_silu_call(gate_up),
             lambda: q38._op_sliced_swiglu(gate_up)),
        ]

        print(f"\n================ Batch B={B:2d} (All assert_close parity checks PASSED) ================")
        print(f"{'Sub-Workload':35s} | {'Calls':>5s} | {'Cold-L2 (vLLM -> Ours)':>28s} | {'In-CUDAGraph (vLLM -> Ours)':>30s}")
        print("-" * 108)
        b_res = {}
        for name, calls, fn_base, fn_opt in pairs:
            cb = bench_us(fn_base, cold_l2=True)
            co = bench_us(fn_opt, cold_l2=True)
            wb = bench_us(fn_base, cold_l2=False)
            wo = bench_us(fn_opt, cold_l2=False)
            b_res[name] = {
                "calls": calls,
                "vllm_cold_us": cb, "theoric_cold_us": co, "cold_speedup": round(cb / co, 2),
                "vllm_graph_us": wb, "theoric_graph_us": wo, "graph_speedup": round(wb / wo, 2),
            }
            print(
                f"{name:35s} | {calls:4d}x | {cb:6.2f} -> {co:6.2f} us ({cb/co:4.2f}x) | "
                f"{wb:6.2f} -> {wo:6.2f} us ({wb/wo:4.2f}x)"
            )
        report["batches"][str(B)] = b_res

    # ---- Full-Attention 16-Layer Pipeline: Stock 4-Op vs All-Fused 2-Kernel vs Hybrid vs Adaptive Best ----
    fa_ver = 3 if cap[0] == 9 else 2
    print(f"\n================ 16-Layer Full-Attention Pipeline (FA{fa_ver} vs All-Fused 2-Kernel vs Hybrid) ================")
    print(
        f"{'(B, L)':13s} | {'Stock 4-Op (80k)':>18s} | {'All-Fused 2-K (32k)':>22s} | "
        f"{'Hybrid FA+KV (64k)':>22s} | {'Adaptive Best':>24s}"
    )
    print("-" * 110)
    full_attn_rows = {}
    wq = torch.randn((256,), dtype=torch.bfloat16, device=device) * 0.2
    wk = torch.randn((256,), dtype=torch.bfloat16, device=device) * 0.2
    cos_sin = torch.randn((16384, 64), dtype=torch.bfloat16, device=device)

    for B, L in [(1, 128), (1, 512), (1, 1024), (1, 4096), (8, 128), (8, 256), (8, 512), (8, 4096)]:
        blk_sz = 16
        pages = (L + blk_sz - 1) // blk_sz
        n_blks = B * pages + 4
        qkv_16 = [torch.randn((B, 14336), dtype=torch.bfloat16, device=device) * 0.5 for _ in range(16)]
        kc_16 = [torch.randn((n_blks, blk_sz, 4, 256), dtype=torch.bfloat16, device=device) * 0.5 for _ in range(16)]
        vc_16 = [torch.randn((n_blks, blk_sz, 4, 256), dtype=torch.bfloat16, device=device) * 0.5 for _ in range(16)]
        bt = torch.arange(1, 1 + B * pages, dtype=torch.int32, device=device).view(B, pages)
        seq_t = torch.full((B,), L, dtype=torch.int32, device=device)
        last_pg = (L - 1) // blk_sz
        last_off = (L - 1) % blk_sz
        slots_t = (bt[:, last_pg].to(torch.int64) * blk_sz + last_off).contiguous()
        pos_b = torch.full((3, B), L - 1, dtype=torch.int64, device=device)
        cu_q = torch.arange(0, B + 1, dtype=torch.int32, device=device)
        sched_meta = None
        if fa_ver == 3 and fa_get_sched_meta is not None:
            try:
                sched_meta = fa_get_sched_meta(
                    batch_size=B, max_seqlen_q=1, max_seqlen_k=L,
                    num_heads_q=24, num_heads_kv=4, headdim=256,
                    cache_seqlens=seq_t, qkv_dtype=torch.bfloat16,
                    headdim_v=256, cu_seqlens_q=cu_q, page_size=blk_sz, causal=True,
                )
            except Exception:
                sched_meta = None
        fa_ao = [torch.empty((B, 24, 256), dtype=torch.bfloat16, device=device) for _ in range(16)]
        out_2k = [torch.empty((B, 6144), dtype=torch.bfloat16, device=device) for _ in range(16)]
        ns = tq.select_gqa_num_splits(B, L)

        def run_stock_16():
            last = None
            for i in range(16):
                qkv = qkv_16[i]
                qo, ko, go = vllm_qk_rope_gate(
                    qkv[:, :12288], qkv[:, 12288:13312], wq, wk, cos_sin, pos_b,
                    1e-6, 24, 4, 256, 64, mrope_section=[11, 11, 10], norm_beta=1.0,
                )
                vllm_reshape_and_cache(ko.view(B, 4, 256), qkv[:, 13312:14336].view(B, 4, 256), kc_16[i], vc_16[i], slots_t, "auto", kv_unit_scale, kv_unit_scale)
                kw = {"scheduler_metadata": sched_meta} if fa_ver == 3 else {}
                ao = flash_attn_varlen_func(
                    q=qo.view(B, 24, 256), k=kc_16[i], v=vc_16[i],
                    max_seqlen_q=1, cu_seqlens_q=cu_q, max_seqlen_k=L, seqused_k=seq_t,
                    softmax_scale=1.0 / 16.0, causal=True, block_table=bt, out=fa_ao[i], fa_version=fa_ver, **kw,
                ).view(B, 6144)
                last = vllm_sig_call(ao, go)
            return last

        def run_2kernel_16():
            for i in range(16):
                qkv = qkv_16[i]
                qo, go = q38._op_qkv_mrope_kvcache_flex(
                    qkv[:, :12288], qkv[:, 12288:13312], qkv[:, 13312:14336],
                    wq, wk, cos_sin, pos_b, kc_16[i], vc_16[i], slots_t, 1e-6,
                )
                q38._op_paged_gqa_decode(qo, kc_16[i], vc_16[i], bt, seq_t, go, out_2k[i], ns, 1.0 / 16.0)
            return out_2k[15]

        def run_hybrid_16():
            last = None
            for i in range(16):
                qkv = qkv_16[i]
                qo, go = q38._op_qkv_mrope_kvcache_flex(
                    qkv[:, :12288], qkv[:, 12288:13312], qkv[:, 13312:14336],
                    wq, wk, cos_sin, pos_b, kc_16[i], vc_16[i], slots_t, 1e-6,
                )
                kw = {"scheduler_metadata": sched_meta} if fa_ver == 3 else {}
                ao = flash_attn_varlen_func(
                    q=qo.view(B, 24, 256), k=kc_16[i], v=vc_16[i],
                    max_seqlen_q=1, cu_seqlens_q=cu_q, max_seqlen_k=L, seqused_k=seq_t,
                    softmax_scale=1.0 / 16.0, causal=True, block_table=bt, out=fa_ao[i], fa_version=fa_ver, **kw,
                ).view(B, 6144)
                q38._op_sigmoid_gate_inplace(ao, go, 6144)
                last = ao
            return last

        ref_15 = run_stock_16()
        opt_2k_15 = run_2kernel_16()
        opt_hyb_15 = run_hybrid_16()
        torch.testing.assert_close(ref_15.float(), opt_2k_15.float(), rtol=2e-2, atol=4e-2)
        torch.testing.assert_close(ref_15.float(), opt_hyb_15.float(), rtol=2e-2, atol=4e-2)

        def bench_graph1_cold_us(fn, warmup: int = 8, iters: int = 40) -> float:
            for _ in range(warmup):
                fn()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                fn()
            for _ in range(warmup):
                g.replay()
            torch.cuda.synchronize()
            starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
            ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
            for i in range(iters):
                l2_flush.zero_()
                starts[i].record()
                g.replay()
                ends[i].record()
            torch.cuda.synchronize()
            ts = sorted(s.elapsed_time(e) * 1000.0 for s, e in zip(starts, ends))
            mid = len(ts) // 2
            return round(sum(ts[mid - 6 : mid + 6]) / 12.0, 2)

        t_stock = bench_graph1_cold_us(run_stock_16)
        t_2k = bench_graph1_cold_us(run_2kernel_16)
        t_hyb = bench_graph1_cold_us(run_hybrid_16)
        pick_2k = tq.should_use_custom_gqa_decode(B, L, "auto")
        t_adapt = t_2k if pick_2k else t_hyb
        saved = t_stock - t_adapt
        full_attn_rows[f"B={B},L={L}"] = {
            "stock_us": t_stock, "all_fused_2k_us": t_2k, "hybrid_us": t_hyb,
            "adaptive_mode": "2kernel" if pick_2k else "hybrid",
            "adaptive_us": t_adapt, "saved_us_per_tok": round(saved, 2),
            "adaptive_speedup": round(t_stock / t_adapt, 2),
        }
        print(
            f"B={B:2d}, L={L:4d}  | {t_stock:15.2f} us | {t_2k:11.2f} us ({t_stock/t_2k:4.2f}x) | "
            f"{t_hyb:11.2f} us ({t_stock/t_hyb:4.2f}x) | {-saved:+7.1f} us/tok ({t_stock/t_adapt:4.2f}x)"
        )
        del qkv_16, kc_16, vc_16, fa_ao, out_2k
        torch.cuda.empty_cache()

    report["full_attn_16layer"] = full_attn_rows

    # ---- Prefill Sub-Workload Parity & Latency Suite (N in {128, 512, 2048, 4096}) ----
    import subprocess
    import triton
    import triton.language as tl

    # Audit ptxas register/spill stats on the active GPU architecture
    arch_flag = "-arch=sm_90a" if cap[0] == 9 else "-arch=sm_100a"
    inc_paths, _ = q38._prepare_cuda_build_paths(q38._bootstrap_cuda_home())
    ptx_res = subprocess.run(
        [
            "nvcc", "-O3", "--ftz=true", "--prec-div=true", "--prec-sqrt=false",
            arch_flag, "-std=c++20", "--ptxas-options=-v",
            *[f"-I{p}" for p in inc_paths],
            "-c", str(q38._CU_PATH), "-o", "/tmp/ptx_audit.o",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    spill_lines = [
        ln for ln in (ptx_res.stderr + "\n" + ptx_res.stdout).splitlines()
        if "spill stores" in ln and not ln.strip().startswith("0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads")
    ]
    assert not spill_lines, f"Unexpected register spills on {arch_flag}: {spill_lines}"
    print(f"\n[PTXAS Audit {arch_flag}] All decode + prefill kernels compiled with 0 bytes stack frame, 0 bytes spills!")

    # Exact SGLang 1.0.0 `fused_gdn_gating` Triton kernel for direct apples-to-apples prefill comparison
    @triton.jit
    def _sgl_fused_gdn_gating_kernel(
        g_ptr, beta_ptr, A_log_ptr, a_ptr, b_ptr, dt_bias_ptr,
        stride_a, stride_b, NUM_HEADS: tl.constexpr, BLK_HEADS: tl.constexpr,
    ):
        i_b, i_d = tl.program_id(0), tl.program_id(2)
        head_off = i_d * BLK_HEADS + tl.arange(0, BLK_HEADS)
        off = i_b * NUM_HEADS + head_off
        mask = head_off < NUM_HEADS
        blk_A_log = tl.load(A_log_ptr + head_off, mask=mask).to(tl.float32)
        blk_a = tl.load(a_ptr + i_b * stride_a + head_off, mask=mask).to(tl.float32)
        blk_b = tl.load(b_ptr + i_b * stride_b + head_off, mask=mask).to(tl.float32)
        blk_bias = tl.load(dt_bias_ptr + head_off, mask=mask).to(tl.float32)
        x = blk_a + blk_bias
        sp = tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)
        blk_g = -tl.exp(blk_A_log) * sp
        blk_beta = tl.sigmoid(blk_b)
        tl.store(g_ptr + off, blk_g.to(g_ptr.dtype.element_ty), mask=mask)
        tl.store(beta_ptr + off, blk_beta.to(b_ptr.dtype.element_ty), mask=mask)

    def sgl_gdn_gating_ref(A_log_t: torch.Tensor, a_t: torch.Tensor, b_t: torch.Tensor, dt_b_t: torch.Tensor):
        n_tok = a_t.shape[0]
        g_o = torch.empty((1, n_tok, 48), dtype=torch.float32, device=a_t.device)
        b_o = torch.empty((1, n_tok, 48), dtype=torch.float32, device=b_t.device)
        _sgl_fused_gdn_gating_kernel[(n_tok, 1, 6)](
            g_o, b_o, A_log_t, a_t, b_t, dt_b_t, a_t.stride(0), b_t.stride(0), 48, 8, num_warps=1
        )
        return g_o, b_o

    def bench_prefill_us(fn, *, cold_l2: bool, warmup: int = 10, iters: int = 40) -> float:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        if not cold_l2:
            reps = 5
            try:
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    for _ in range(reps):
                        fn()
                for _ in range(5):
                    g.replay()
                torch.cuda.synchronize()
                starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
                ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
                for i in range(iters):
                    starts[i].record()
                    g.replay()
                    ends[i].record()
                torch.cuda.synchronize()
                ts = sorted((s.elapsed_time(e) * 1000.0) / reps for s, e in zip(starts, ends))
                mid = len(ts) // 2
                return round(sum(ts[mid - 6 : mid + 6]) / 12.0, 2)
            except Exception:
                # Baseline op contains a host sync (e.g., query_start_loc.diff().to("cpu")); time warm-L2 eager
                starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
                ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
                for i in range(iters):
                    starts[i].record()
                    fn()
                    ends[i].record()
                torch.cuda.synchronize()
                ts = sorted(s.elapsed_time(e) * 1000.0 for s, e in zip(starts, ends))
                mid = len(ts) // 2
                return round(sum(ts[mid - 6 : mid + 6]) / 12.0, 2)

        starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        for i in range(iters):
            l2_flush.zero_()
            starts[i].record()
            fn()
            ends[i].record()
        torch.cuda.synchronize()
        ts = sorted(s.elapsed_time(e) * 1000.0 for s, e in zip(starts, ends))
        mid = len(ts) // 2
        return round(sum(ts[mid - 6 : mid + 6]) / 12.0, 2)

    prefill_report = {}
    w5120_pf = torch.randn((5120,), dtype=torch.bfloat16, device=device) * 0.2
    w128_pf = torch.rand((128,), dtype=torch.bfloat16, device=device) + 0.5
    conv_w_pf = torch.randn((10240, 4), dtype=torch.bfloat16, device=device) * 0.2
    A_log_pf = torch.randn((48,), dtype=torch.float32, device=device) * 0.3 - 0.5
    dt_bias_pf = torch.randn((48,), dtype=torch.bfloat16, device=device) * 0.2

    for N in (128, 512, 2048, 4096):
        x_pf = torch.randn((N, 5120), dtype=torch.bfloat16, device=device)
        r_pf = torch.randn((N, 5120), dtype=torch.bfloat16, device=device)

        # Merged SGLang-style [N, 16480] & vLLM-style [N, 16384] strided views
        merged_16480 = torch.randn((N, 16480), dtype=torch.bfloat16, device=device) * 0.5
        qkv_strided = merged_16480[:, :10240]             # stride = (16480, 1)
        z_strided_3d = merged_16480[:, 10240:16384].view(N, 48, 128)  # stride = (16480, 128, 1)
        b_strided = merged_16480[:, 16384:16432]          # stride = (16480, 1)
        a_strided = merged_16480[:, 16432:16480]          # stride = (16480, 1)

        qkvz_16384 = torch.randn((N, 16384), dtype=torch.bfloat16, device=device) * 0.5
        qkv_vllm = qkvz_16384[:, :10240]                  # stride = (16384, 1)
        z_vllm = qkvz_16384[:, 10240:16384]               # stride = (16384, 1)
        ba_contig = torch.randn((N, 96), dtype=torch.bfloat16, device=device) * 0.5
        b_vllm, a_vllm = ba_contig[:, :48], ba_contig[:, 48:]

        # Ragged multi-sequence varlen test covering L_s=1, L_s=2, L_s=17, and multi-chunk L_s=N-20!
        qsl_pf = torch.tensor([0, 1, 3, 20, N], dtype=torch.int32, device=device)
        ci_vllm = torch.tensor([1, 2, 3, 4], dtype=torch.int32, device=device)
        ci_sgl = torch.tensor([0, 2, 3, 4], dtype=torch.int32, device=device)  # slot 0 valid in SGLang!
        has_init_pf = torch.tensor([True, False, True, True], dtype=torch.bool, device=device)

        cs_ds_base = torch.randn((8, 10240, 3), dtype=torch.bfloat16, device=device) * 0.3
        cs_sd_base = torch.randn((8, 3, 10240), dtype=torch.bfloat16, device=device) * 0.3

        # 1. Parity check: Varlen Causal Conv1d Prefill (DS & SD conv_states, strided [N, 16480], L_s=1,2,17,N-20)
        cs_r1, cs_o1 = cs_ds_base.clone(), cs_ds_base.clone()
        ref_conv_ds = vllm_cc1d_fn(
            qkv_strided.transpose(0, 1), conv_w_pf, None, cs_r1, qsl_pf,
            cache_indices=ci_vllm, has_initial_state=has_init_pf, activation="silu",
        ).transpose(0, 1)
        opt_conv_ds = tq.causal_conv1d_prefill_silu(
            qkv_strided, conv_w_pf, cs_o1, qsl_pf,
            cache_indices=ci_vllm, has_initial_state=has_init_pf, pad_slot_id=-1, null_block_id=0,
        )
        torch.testing.assert_close(ref_conv_ds.float(), opt_conv_ds.float(), rtol=1.6e-2, atol=3.5e-2)
        torch.testing.assert_close(cs_r1, cs_o1, rtol=0.0, atol=0.0)

        # SD layout parity check (slot 0 valid!)
        cs_r2 = cs_sd_base.clone()
        cs_o2 = cs_sd_base.clone()
        ref_conv_sd = vllm_cc1d_fn(
            qkv_strided.transpose(0, 1), conv_w_pf, None, cs_r2.transpose(-1, -2), qsl_pf,
            cache_indices=ci_sgl, has_initial_state=has_init_pf, activation="silu", null_block_id=-1,
        ).transpose(0, 1)
        opt_conv_sd = tq.causal_conv1d_prefill_silu(
            qkv_strided, conv_w_pf, cs_o2, qsl_pf,
            cache_indices=ci_sgl, has_initial_state=has_init_pf, pad_slot_id=-1, null_block_id=-1,
        )
        torch.testing.assert_close(ref_conv_sd.float(), opt_conv_sd.float(), rtol=1.6e-2, atol=3.5e-2)
        torch.testing.assert_close(cs_r2, cs_o2, rtol=0.0, atol=0.0)

        # 2. Parity check: 2-into-1 `gdn_prefill_fused_conv_prep` vs live vLLM `gdn_prefill_conv`
        for g_exp_flag in (False, True):
            cs_r3, cs_o3 = cs_ds_base.clone(), cs_ds_base.clone()
            rq_g, rk_g, rv_g, rg_g, rb_g = vllm_gdn_prefill_conv(
                qkv_vllm, conv_w_pf, cs_r3, qsl_pf, ci_vllm, has_init_pf,
                a_vllm, b_vllm, A_log_pf, dt_bias_pf, 16, 128, output_g_exp=g_exp_flag, beta_scale=1.0,
            )
            oq_g, ok_g, ov_g, og_g, ob_g = tq.gdn_prefill_fused_conv_prep(
                qkv_vllm, conv_w_pf, cs_o3, qsl_pf, ci_vllm, has_init_pf,
                a_vllm, b_vllm, A_log_pf, dt_bias_pf, output_g_exp=g_exp_flag, beta_scale=1.0,
            )
            torch.testing.assert_close(rq_g.float(), oq_g.float(), rtol=1.6e-2, atol=3.5e-2)
            torch.testing.assert_close(rk_g.float(), ok_g.float(), rtol=1.6e-2, atol=3.5e-2)
            torch.testing.assert_close(rv_g.float(), ov_g.float(), rtol=1.6e-2, atol=3.5e-2)
            torch.testing.assert_close(rg_g, og_g, rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(rb_g, ob_g, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(cs_r3, cs_o3, rtol=0.0, atol=0.0)

        # 3. Parity check: `gdn_prefill_post_conv_prep` vs vLLM Triton `fused_post_conv_prep`
        rq_p, rk_p, rv_p, rg_p, rb_p = vllm_fused_post_conv_prep(
            opt_conv_ds, a_vllm, b_vllm, A_log_pf, dt_bias_pf, 16, 128, 128,
            apply_l2norm=True, output_g_exp=False, beta_scale=1.0,
        )
        oq_p, ok_p, ov_p, og_p, ob_p = tq.gdn_prefill_post_conv_prep(
            opt_conv_ds, a_vllm, b_vllm, A_log_pf, dt_bias_pf,
            apply_l2norm=True, output_g_exp=False, beta_scale=1.0,
        )
        torch.testing.assert_close(rq_p.float(), oq_p.float(), rtol=1.6e-2, atol=3.5e-2)
        torch.testing.assert_close(rk_p.float(), ok_p.float(), rtol=1.6e-2, atol=3.5e-2)
        torch.testing.assert_close(rv_p, ov_p, rtol=0.0, atol=0.0)
        torch.testing.assert_close(rg_p, og_p, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(rb_p, ob_p, rtol=1e-5, atol=1e-5)

        # 4. Parity check: `gdn_prefill_gating` vs SGLang Triton `fused_gdn_gating`
        rg_sgl, rb_sgl = sgl_gdn_gating_ref(A_log_pf, a_strided, b_strided, dt_bias_pf)
        og_sgl, ob_sgl = tq.gdn_prefill_gating(A_log_pf, a_strided, b_strided, dt_bias_pf)
        torch.testing.assert_close(rg_sgl, og_sgl, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(rb_sgl, ob_sgl, rtol=0.0, atol=0.0)

        # 5. Parity check: Prefill `qkv_rmsnorm_mrope_kvcache(..., return_k=True)`
        qkv_pf = torch.randn((N, 14336), dtype=torch.bfloat16, device=device) * 0.5
        qg_pf, ki_pf, vi_pf = qkv_pf[:, :12288], qkv_pf[:, 12288:13312], qkv_pf[:, 13312:14336]
        pos_pf = torch.arange(0, N, dtype=torch.int64, device=device).unsqueeze(0).expand(3, N).contiguous()
        n_kv_blks = (N // 16) + 4
        kc_pf_r = torch.zeros((n_kv_blks, 16, 4, 256), dtype=torch.bfloat16, device=device)
        vc_pf_r = torch.zeros((n_kv_blks, 16, 4, 256), dtype=torch.bfloat16, device=device)
        kc_pf_o, vc_pf_o = kc_pf_r.clone(), vc_pf_r.clone()
        kv_slots_pf = torch.arange(16, 16 + N, dtype=torch.int64, device=device)

        rq_pf, rk_pf, rg_pf = vllm_qk_rope_gate(
            qg_pf, ki_pf, wq, wk, cos_sin, pos_pf, 1e-6, 24, 4, 256, 64, mrope_section=[11, 11, 10], norm_beta=1.0
        )
        vllm_reshape_and_cache(
            rk_pf.view(N, 4, 256), vi_pf.view(N, 4, 256), kc_pf_r, vc_pf_r,
            kv_slots_pf, "auto", kv_unit_scale, kv_unit_scale,
        )
        oq_pf, ok_pf, og_pf = tq.qkv_rmsnorm_mrope_kvcache(
            qg_pf, ki_pf, vi_pf, wq, wk, cos_sin, pos_pf, kc_pf_o, vc_pf_o, kv_slots_pf, 1e-6, return_k=True
        )
        torch.testing.assert_close(rq_pf.float(), oq_pf.float(), rtol=1.6e-2, atol=3.5e-2)
        torch.testing.assert_close(rk_pf.float(), ok_pf.float(), rtol=1.6e-2, atol=3.5e-2)
        torch.testing.assert_close(rg_pf.float(), og_pf.float(), rtol=1.6e-2, atol=3.5e-2)
        torch.testing.assert_close(kc_pf_r.float(), kc_pf_o.float(), rtol=1.6e-2, atol=3.5e-2)
        torch.testing.assert_close(vc_pf_r, vc_pf_o, rtol=0.0, atol=0.0)

        # 6. Parity check: Prefill RMSNorm (5120), Gated RMSNorm (strided 3D Z), Sigmoid Gate, Sliced SwiGLU
        xr_pf, rr_pf = x_pf.clone(), r_pf.clone()
        xo_pf, ro_pf = x_pf.clone(), r_pf.clone()
        fi_gemma_add_rmsnorm(xr_pf, rr_pf, w5120_pf, 1e-6)
        tq.fused_add_rmsnorm_2in_inplace(xo_pf, ro_pf, w5120_pf, 1e-6)
        torch.testing.assert_close(xr_pf.float(), xo_pf.float(), rtol=1.6e-2, atol=3.5e-2)

        gdn_o_pf = torch.randn((N, 48, 128), dtype=torch.bfloat16, device=device) * 0.5
        gn_r = torch.empty((N, 6144), dtype=torch.bfloat16, device=device)
        gn_o = torch.empty((N * 48, 128), dtype=torch.bfloat16, device=device)
        vllm_fggn(
            x=gdn_o_pf.view(N, 6144), z=merged_16480[:, 10240:16384], weight=w128_pf, out=gn_r,
            eps=1e-6, num_v_heads=48, head_v_dim=128, norm_before_gate=True, activation="swish",
        )
        q38._op_rmsnorm_gated_inplace(gdn_o_pf.view(N * 48, 128), w128_pf, z_strided_3d, gn_o, 1e-6)
        torch.testing.assert_close(gn_r.float(), gn_o.view(N, 6144).float(), rtol=1.6e-2, atol=3.5e-2)

        ao_pf = torch.randn((N, 6144), dtype=torch.bfloat16, device=device)
        ag_pf = torch.randn((N, 6144), dtype=torch.bfloat16, device=device)
        gu_pf = torch.randn((N, 34816), dtype=torch.bfloat16, device=device)
        torch.testing.assert_close(
            vllm_sig_call(ao_pf, ag_pf).float(), tq.attn_sigmoid_gate(ao_pf, ag_pf).float(), rtol=1.6e-2, atol=3.5e-2
        )
        torch.testing.assert_close(
            vllm_silu_call(gu_pf).float(), tq.sliced_swiglu(gu_pf).float(), rtol=1.6e-2, atol=4e-2
        )

        # Single-sequence query_start_loc=[0, N] for realistic prefill latency benchmarking
        qsl_1 = torch.tensor([0, N], dtype=torch.int32, device=device)
        ci_1 = torch.tensor([1], dtype=torch.int32, device=device)
        hi_1 = torch.tensor([False], dtype=torch.bool, device=device)
        # Pre-populate metadata fallback avoidance: benchmark both gdn_prefill_conv (C++) & Triton conv+prep
        cs_b1 = cs_ds_base.clone()
        cs_b2 = cs_ds_base.clone()

        pf_pairs = [
            ("rmsnorm1_inplace (vs FlashInfer)", 129,
             lambda: fi_gemma_add_rmsnorm(xr_pf, rr_pf, w5120_pf, 1e-6),
             lambda: q38._op_rmsnorm1_inplace(xo_pf, ro_pf, w5120_pf, 1e-6)),
            ("gdn_prefill_conv 2->1 (vs vLLM C++)", 48,
             lambda: vllm_gdn_prefill_conv(
                 qkv_vllm, conv_w_pf, cs_b1, qsl_1, ci_1, hi_1, a_vllm, b_vllm, A_log_pf, dt_bias_pf, 16, 128
             ),
             lambda: q38._op_gdn_prefill_fused_conv_prep(
                 qkv_vllm, conv_w_pf, cs_b2, qsl_1, ci_1, hi_1, a_vllm, b_vllm, A_log_pf, dt_bias_pf,
                 3, 1, False, 1.0, -1, 0
             )),
            ("causal_conv1d_prefill (vs Triton)", 48,
             lambda: vllm_cc1d_fn(
                 qkv_strided.transpose(0, 1), conv_w_pf, None, cs_b1, qsl_1,
                 cache_indices=ci_1, has_initial_state=hi_1, activation="silu",
             ),
             lambda: q38._op_conv1d_prefill_flex(
                 qkv_strided, conv_w_pf, cs_b2, qsl_1, ci_1, hi_1, 3, 1, -1, 0, True
             )),
            ("gdn_post_conv_prep (vs vLLM Triton)", 48,
             lambda: vllm_fused_post_conv_prep(
                 opt_conv_ds, a_vllm, b_vllm, A_log_pf, dt_bias_pf, 16, 128, 128
             ),
             lambda: q38._op_gdn_prefill_post_conv_prep(
                 opt_conv_ds, a_vllm, b_vllm, A_log_pf, dt_bias_pf, True, False, 1.0
             )),
            ("gdn_prefill_gating (vs SGLang Triton)", 48,
             lambda: sgl_gdn_gating_ref(A_log_pf, a_strided, b_strided, dt_bias_pf),
             lambda: q38._op_gdn_prefill_gating(A_log_pf, a_strided, b_strided, dt_bias_pf, True, 1.0, 20.0)),
            ("rmsnorm_gated_silu (strided Z)", 48,
             lambda: vllm_fggn(
                 x=gdn_o_pf.view(N, 6144), z=z_vllm, weight=w128_pf, out=gn_r,
                 eps=1e-6, num_v_heads=48, head_v_dim=128, norm_before_gate=True, activation="swish",
             ),
             lambda: q38._op_rmsnorm_gated_inplace(gdn_o_pf.view(N * 48, 128), w128_pf, z_strided_3d, gn_o, 1e-6)),
            ("qkv_mrope_kvcache_prefill (2->1)", 16,
             lambda: (
                 vllm_qk_rope_gate(
                     qg_pf, ki_pf, wq, wk, cos_sin, pos_pf, 1e-6, 24, 4, 256, 64,
                     mrope_section=[11, 11, 10], norm_beta=1.0,
                 ),
                 vllm_reshape_and_cache(
                     rk_pf.view(N, 4, 256), vi_pf.view(N, 4, 256), kc_pf_r, vc_pf_r,
                     kv_slots_pf, "auto", kv_unit_scale, kv_unit_scale,
                 ),
             ),
             lambda: q38._op_qkv_mrope_kvcache_prefill_flex(
                 qg_pf, ki_pf, vi_pf, wq, wk, cos_sin, pos_pf, kc_pf_o, vc_pf_o, kv_slots_pf, 1e-6
             )),
            ("attn_sigmoid_gate (vs Triton)", 16,
             lambda: vllm_sig_gate_mul(ao_pf, ag_pf),
             lambda: q38._op_sigmoid_gate_inplace(ao_pf, ag_pf, 6144)),
            ("sliced_swiglu (vs vLLM C++ CUDA)", 64,
             lambda: vllm_silu_call(gu_pf),
             lambda: q38._op_sliced_swiglu(gu_pf)),
        ]

        print(f"\n================ Prefill N={N:4d} Tokens (All assert_close parity checks PASSED) ================")
        print(f"{'Prefill Sub-Workload':37s} | {'Calls':>5s} | {'Cold-L2 (Stock -> Ours)':>30s} | {'Warm/Graph (Stock -> Ours)':>30s}")
        print("-" * 112)
        n_res = {}
        for name, calls, fn_base, fn_opt in pf_pairs:
            cb = bench_prefill_us(fn_base, cold_l2=True)
            co = bench_prefill_us(fn_opt, cold_l2=True)
            wb = bench_prefill_us(fn_base, cold_l2=False)
            wo = bench_prefill_us(fn_opt, cold_l2=False)
            n_res[name] = {
                "calls": calls,
                "stock_cold_us": cb, "theoric_cold_us": co, "cold_speedup": round(cb / co, 2),
                "stock_warm_us": wb, "theoric_warm_us": wo, "warm_speedup": round(wb / wo, 2),
            }
            print(
                f"{name:37s} | {calls:4d}x | {cb:7.2f} -> {co:7.2f} us ({cb/co:4.2f}x) | "
                f"{wb:7.2f} -> {wo:7.2f} us ({wb/wo:4.2f}x)"
            )

        # Compute 64-layer non-GEMM prefill totals (Cold-L2 is realistic for large-activation prefill!)
        vllm_64_base_ms = (
            129 * n_res["rmsnorm1_inplace (vs FlashInfer)"]["stock_cold_us"]
            + 48 * n_res["gdn_prefill_conv 2->1 (vs vLLM C++)"]["stock_cold_us"]
            + 48 * n_res["rmsnorm_gated_silu (strided Z)"]["stock_cold_us"]
            + 16 * n_res["qkv_mrope_kvcache_prefill (2->1)"]["stock_cold_us"]
            + 16 * n_res["attn_sigmoid_gate (vs Triton)"]["stock_cold_us"]
            + 64 * n_res["sliced_swiglu (vs vLLM C++ CUDA)"]["stock_cold_us"]
        ) / 1000.0
        vllm_64_opt_ms = (
            129 * n_res["rmsnorm1_inplace (vs FlashInfer)"]["theoric_cold_us"]
            + 48 * n_res["gdn_prefill_conv 2->1 (vs vLLM C++)"]["theoric_cold_us"]
            + 48 * n_res["rmsnorm_gated_silu (strided Z)"]["theoric_cold_us"]
            + 16 * n_res["qkv_mrope_kvcache_prefill (2->1)"]["theoric_cold_us"]
            + 16 * n_res["attn_sigmoid_gate (vs Triton)"]["theoric_cold_us"]
            + 64 * n_res["sliced_swiglu (vs vLLM C++ CUDA)"]["theoric_cold_us"]
        ) / 1000.0
        sgl_64_base_ms = (
            129 * n_res["rmsnorm1_inplace (vs FlashInfer)"]["stock_cold_us"]
            + 48 * n_res["causal_conv1d_prefill (vs Triton)"]["stock_cold_us"]
            + 48 * n_res["gdn_prefill_gating (vs SGLang Triton)"]["stock_cold_us"]
            + 48 * n_res["rmsnorm_gated_silu (strided Z)"]["stock_cold_us"]
            + 16 * n_res["qkv_mrope_kvcache_prefill (2->1)"]["stock_cold_us"]
            + 16 * n_res["attn_sigmoid_gate (vs Triton)"]["stock_cold_us"]
            + 64 * n_res["sliced_swiglu (vs vLLM C++ CUDA)"]["stock_cold_us"]
        ) / 1000.0
        sgl_64_opt_ms = (
            129 * n_res["rmsnorm1_inplace (vs FlashInfer)"]["theoric_cold_us"]
            + 48 * n_res["causal_conv1d_prefill (vs Triton)"]["theoric_cold_us"]
            + 48 * n_res["gdn_prefill_gating (vs SGLang Triton)"]["theoric_cold_us"]
            + 48 * n_res["rmsnorm_gated_silu (strided Z)"]["theoric_cold_us"]
            + 16 * n_res["qkv_mrope_kvcache_prefill (2->1)"]["theoric_cold_us"]
            + 16 * n_res["attn_sigmoid_gate (vs Triton)"]["theoric_cold_us"]
            + 64 * n_res["sliced_swiglu (vs vLLM C++ CUDA)"]["theoric_cold_us"]
        ) / 1000.0
        n_res["_totals_64layer_cold_ms"] = {
            "vllm_stock_ms": round(vllm_64_base_ms, 3),
            "vllm_theoric_ms": round(vllm_64_opt_ms, 3),
            "vllm_saved_ms": round(vllm_64_base_ms - vllm_64_opt_ms, 3),
            "vllm_speedup": round(vllm_64_base_ms / vllm_64_opt_ms, 2),
            "sglang_stock_ms": round(sgl_64_base_ms, 3),
            "sglang_theoric_ms": round(sgl_64_opt_ms, 3),
            "sglang_saved_ms": round(sgl_64_base_ms - sgl_64_opt_ms, 3),
            "sglang_speedup": round(sgl_64_base_ms / sgl_64_opt_ms, 2),
        }
        print(
            f"  -> 64-Layer Non-GEMM Prefill Total (vLLM path):   {vllm_64_base_ms:6.2f} -> {vllm_64_opt_ms:6.2f} ms "
            f"({vllm_64_base_ms/vllm_64_opt_ms:4.2f}x, -{vllm_64_base_ms - vllm_64_opt_ms:.2f} ms)"
        )
        print(
            f"  -> 64-Layer Non-GEMM Prefill Total (SGLang path): {sgl_64_base_ms:6.2f} -> {sgl_64_opt_ms:6.2f} ms "
            f"({sgl_64_base_ms/sgl_64_opt_ms:4.2f}x, -{sgl_64_base_ms - sgl_64_opt_ms:.2f} ms)"
        )
        prefill_report[str(N)] = n_res
        del x_pf, r_pf, merged_16480, qkvz_16384, qkv_pf, kc_pf_r, vc_pf_r, kc_pf_o, vc_pf_o, gu_pf, ao_pf, ag_pf
        torch.cuda.empty_cache()

    report["prefill"] = prefill_report
    return report


@app.function(gpu="H200", timeout=900)
def run_h200() -> dict:
    return _benchmark_on_active_gpu()


@app.function(gpu="B200", timeout=900)
def run_b200() -> dict:
    return _benchmark_on_active_gpu()


@app.local_entrypoint()
def main(gpu: str = "H200", out_json: str = ""):
    import json
    g = gpu.strip().upper()
    if g == "H200":
        res = {"H200": run_h200.remote()}
    elif g == "B200":
        res = {"B200": run_b200.remote()}
    elif g == "BOTH":
        c_h, c_b = run_h200.spawn(), run_b200.spawn()
        res = {"H200": c_h.get(), "B200": c_b.get()}
    else:
        raise ValueError(f"Unsupported --gpu {gpu}; choose H200, B200, or BOTH")
    if out_json:
        Path(out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"\nSaved structured benchmark receipt to {out_json}")
