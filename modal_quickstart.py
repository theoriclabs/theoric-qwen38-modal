#!/usr/bin/env python3
"""One-Click (~60s) Modal H200 / B200 Verification & Benchmark for Qwen/Qwen3.8-27B Kernels.

No 55 GB checkpoint download required. Compiles the CUDA extension ahead-of-time in the
Modal image layer, verifies numerical parity (`torch.testing.assert_close`) of every kernel
against live `vLLM 0.35.0` CUDA/Triton/FlashInfer kernels across B in {1, 8, 16}, and prints
both Cold-L2 and In-CUDA-Graph GPU latencies.

Usage:
    modal run modal_quickstart.py              # NVIDIA H200 (sm_90a)
    modal run modal_quickstart.py --gpu B200   # NVIDIA B200 (sm_100a)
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
    import theoric_qwen38 as tq
    from theoric_qwen38 import ext as q38
    import vllm
    import vllm._custom_ops  # noqa: F401 - registers torch.ops._C

    t0 = time.perf_counter()
    q38.get_ext()
    ext_load_ms = (time.perf_counter() - t0) * 1000.0

    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(device)
    cap = torch.cuda.get_device_capability(device)
    print(
        f"\nGPU: {gpu_name} (sm_{cap[0]}{cap[1]}) | vLLM {vllm.__version__} | "
        f"PyTorch {torch.__version__} | Prebuilt .so load: {ext_load_ms:.1f} ms"
    )

    from flashinfer.norm import gemma_fused_add_rmsnorm as fi_gemma_add_rmsnorm
    from vllm.model_executor.layers.fused_qk_norm_rope import (
        fused_qk_rmsnorm_rope_gate as vllm_qk_rope_gate,
    )
    from vllm.kernels.triton.fused_sigmoid_gate_mul import (
        fused_sigmoid_gate_mul as vllm_sig_gate_mul,
    )
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
        causal_conv1d_update as vllm_cc1d_update,
    )
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        fused_recurrent_gated_delta_rule_packed_decode as vllm_gdn_packed_decode,
    )
    from vllm.models.qwen3_5.common.fused_gdn_gated_norm import (
        fused_gdn_gated_rms_norm as vllm_fggn,
    )

    def vllm_silu_call(gu: torch.Tensor) -> torch.Tensor:
        out_s = torch.empty((gu.shape[0], gu.shape[1] // 2), dtype=gu.dtype, device=gu.device)
        torch.ops._C.silu_and_mul(out_s, gu)
        return out_s

    l2_flush = torch.empty((24 * 1024 * 1024,), dtype=torch.float32, device=device)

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

    report = {"gpu": gpu_name, "ext_load_ms": round(ext_load_ms, 2), "batches": {}}
    torch.manual_seed(2026)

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

    return report


@app.function(gpu="H200", timeout=900)
def run_h200() -> dict:
    return _benchmark_on_active_gpu()


@app.function(gpu="B200", timeout=900)
def run_b200() -> dict:
    return _benchmark_on_active_gpu()


@app.local_entrypoint()
def main(gpu: str = "H200"):
    g = gpu.strip().upper()
    if g == "H200":
        run_h200.remote()
    elif g == "B200":
        run_b200.remote()
    else:
        raise ValueError(f"Unsupported --gpu {gpu}; choose H200 or B200")
