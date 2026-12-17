#!/usr/bin/env python3
"""One-Click Full 64-Layer `Qwen/Qwen3.8-27B` (55.56 GB BF16) A/B Benchmark on Modal H200.

Runs stock vs. `THEORIC_QWEN38_PATCH=1` back-to-back on the real 64-layer `Qwen/Qwen3.8-27B`
checkpoint in `vLLM 0.35.0` and/or `SGLang 1.0.0`, verifying greedy token parity
and steady-state CUDA-graph throughput / decode step latency across B in {1, 2, 4, 8, 16}
plus end-to-end prefill TTFT across (B, N) in {(1, 512), (1, 2048), (1, 4096), (4, 2048)}.

Usage:
    modal run modal_e2e_ab.py                      # vLLM 0.35.0 + SGLang 1.0.0 in parallel
    modal run modal_e2e_ab.py --framework vllm     # vLLM 0.35.0 only
    modal run modal_e2e_ab.py --framework sglang   # SGLang 1.0.0 only
"""
from __future__ import annotations

import json
from pathlib import Path
import modal

HERE = Path(__file__).resolve().parent
MODEL_ID = "Qwen/Qwen3.8-27B"

hf_vol = modal.Volume.from_name("theoric-qwen38-27b-hf-cache", create_if_missing=True)

_PKG_IGNORE = [".git", "__pycache__", "*.pyc", "build", "dist", "*.egg-info", "modal_*.py"]

prefetch_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("huggingface_hub>=0.30.0")
    .env({"HF_HOME": "/hf-cache"})
)

vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("g++", "build-essential", "ninja-build", "git", "libnuma1", "libibverbs1")
    .pip_install("vllm==0.35.0", "cuda-toolkit[nvcc,cccl,cudart]==13.0.3", "ninja")
    .add_local_dir(str(HERE), remote_path="/opt/theoric-qwen38-modal", copy=True, ignore=_PKG_IGNORE)
    .run_commands(
        "pip install --no-deps --no-build-isolation /opt/theoric-qwen38-modal",
        "theoric-qwen38-precompile --arch sm_90a,sm_100a",
    )
    .env({"HF_HOME": "/hf-cache"})
)

sglang_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("g++", "build-essential", "ninja-build", "git", "libnuma1", "libibverbs1", "ffmpeg")
    .pip_install("sglang==1.0.0", "cuda-toolkit[nvcc,cccl,cudart]==13.0.3", "ninja")
    .add_local_dir(str(HERE), remote_path="/opt/theoric-qwen38-modal", copy=True, ignore=_PKG_IGNORE)
    .run_commands(
        "pip install --no-deps --no-build-isolation /opt/theoric-qwen38-modal",
        "theoric-qwen38-precompile --arch sm_90a,sm_100a",
    )
    .env({"HF_HOME": "/hf-cache"})
)

app = modal.App("theoric-qwen38-27b-e2e-ab")

TEST_PROMPTS = [
    "Prove step by step that the square root of 2 is irrational, then state the final QED line.",
    "Write a production-grade Python implementation of an LRU cache using a doubly linked list and hash map, including type annotations and edge-case handling.",
    "Explain the exact mathematical difference between standard softmax self-attention, Mamba-2 selective state spaces, and the Gated Delta Rule used in hybrid linear-attention transformers.",
    "Solve the system of equations: 3x + 2y - z = 11, 2x - 3y + 2z = -4, x + y + z = 6. Show every algebraic step and verify your solution.",
]

BENCH_PROMPTS = [
    f"System benchmark stream #{i}: Derive the Euler-Lagrange equations for a double pendulum with masses m1, m2 and lengths L1, L2, expanding the kinetic and potential energy terms explicitly step by step."
    for i in range(16)
]


@app.function(image=prefetch_image, volumes={"/hf-cache": hf_vol}, cpu=8.0, memory=32768, timeout=1800)
def prefetch_weights() -> str:
    from huggingface_hub import snapshot_download

    p = snapshot_download(MODEL_ID, ignore_patterns=["*.msgpack", "*.h5", "*.ot"])
    hf_vol.commit()
    return p


VLLM_WORKER = r"""
import json, os, statistics, sys, time
import torch
from vllm import LLM, SamplingParams

def main():
    mode, out_path, in_path = sys.argv[1], sys.argv[2], sys.argv[3]
    inp = json.load(open(in_path, encoding="utf-8"))
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    if mode in ("theoric", "theoric_nongemm"):
        if mode == "theoric_nongemm":
            os.environ["THEORIC_QWEN38_GEMM"] = "0"
        else:
            os.environ["THEORIC_QWEN38_GEMM"] = "1"
        import theoric_qwen38
        patched_map = theoric_qwen38.patch_vllm(
            max_decode_tokens=64,
            use_fused_gdn_superkernel=True,
            enable_gemm=(mode == "theoric"),
        )
        print(f"[{mode}] Patched map: {patched_map}", flush=True)
        theoric_qwen38.reset_patch_stats()

    llm = LLM(
        model="Qwen/Qwen3.8-27B",
        dtype="bfloat16",
        max_model_len=8192,
        max_num_batched_tokens=8192,
        enable_prefix_caching=False,
        gpu_memory_utilization=0.88,
        max_num_seqs=32,
    )
    outs = llm.generate(inp["prompts"], SamplingParams(temperature=0.0, max_tokens=128), use_tqdm=False)
    gens = [{"token_ids": list(o.outputs[0].token_ids), "text": o.outputs[0].text} for o in outs]

    # Long-prompt (2048-token) prefill + 32-token greedy parity check
    long_tok_ids = [1000 + ((k * 37) % 12000) for k in range(2048)]
    long_out = llm.generate(
        [{"prompt_token_ids": long_tok_ids}],
        SamplingParams(temperature=0.0, max_tokens=32, ignore_eos=True),
        use_tqdm=False,
    )
    long_gen_ids = list(long_out[0].outputs[0].token_ids)

    # End-to-End Prefill / TTFT Benchmark (max_tokens=1, distinct uncached token IDs per trial!)
    prefill = {}
    sp_ttft = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)
    for N, B_pf, trials in [(512, 1, 7), (2048, 1, 7), (4096, 1, 7), (2048, 4, 5)]:
        # 2 warmup runs
        for w_idx in range(2):
            w_prompts = [
                {"prompt_token_ids": [500 + w_idx * 31 + b_i, 900 + w_idx] + [1200 + ((k * 17 + b_i) % 10000) for k in range(N - 2)]}
                for b_i in range(B_pf)
            ]
            llm.generate(w_prompts, sp_ttft, use_tqdm=False)
        ttft_s = []
        for tr in range(trials):
            tr_prompts = [
                {"prompt_token_ids": [2000 + tr * 53 + b_i, 3000 + tr] + [1200 + ((k * 23 + tr + b_i) % 10000) for k in range(N - 2)]}
                for b_i in range(B_pf)
            ]
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            llm.generate(tr_prompts, sp_ttft, use_tqdm=False)
            torch.cuda.synchronize()
            ttft_s.append(time.perf_counter() - t0)
        med_s = statistics.median(ttft_s)
        key = f"B={B_pf},N={N}"
        prefill[key] = {
            "ttft_ms": round(med_s * 1000.0, 2),
            "prefill_tok_s": round((B_pf * N) / med_s, 1),
        }

    tp = {}
    for B, gl, gs, trials in [(1, 256, 16, 5), (2, 256, 16, 5), (4, 256, 16, 5), (8, 256, 16, 5), (16, 128, 16, 5)]:
        bp = inp["bench"][:B]
        spl = SamplingParams(temperature=0.0, max_tokens=gl, ignore_eos=True)
        sps = SamplingParams(temperature=0.0, max_tokens=gs, ignore_eos=True)
        llm.generate(bp, sps, use_tqdm=False)
        llm.generate(bp, spl, use_tqdm=False)
        lt, st = [], []
        for _ in range(trials):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            llm.generate(bp, spl, use_tqdm=False); torch.cuda.synchronize()
            lt.append(time.perf_counter() - t0)
        for _ in range(trials):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            llm.generate(bp, sps, use_tqdm=False); torch.cuda.synchronize()
            st.append(time.perf_counter() - t0)
        ml, ms = statistics.median(lt), statistics.median(st)
        ds = max(1e-6, ml - ms)
        tp[str(B)] = {
            "e2e_tok_s": round((B * gl) / ml, 2),
            "decode_step_ms": round((ds / (gl - gs)) * 1000.0, 3),
            "pure_decode_tok_s": round((B * (gl - gs)) / ds, 2),
        }
    stats = {}
    if mode in ("theoric", "theoric_nongemm"):
        import theoric_qwen38
        stats = theoric_qwen38.get_patch_stats()
    json.dump({"gens": gens, "long_gen_ids": long_gen_ids, "prefill": prefill, "tp": tp, "stats": stats}, open(out_path, "w"))

if __name__ == "__main__":
    main()
"""

SGLANG_WORKER = r"""
import json, os, statistics, sys, time
import theoric_qwen38  # ensures PyPI CUDA lib64/libcudart.so symlinks for SGLang JIT
import sglang as sgl

def main():
    mode, out_path, in_path = sys.argv[1], sys.argv[2], sys.argv[3]
    inp = json.load(open(in_path, encoding="utf-8"))
    if mode == "theoric":
        # `.pth` hook automatically patches SGLang's spawned Scheduler GPU worker!
        import shutil
        shutil.rmtree("/tmp/theoric_sgl_stats", ignore_errors=True)
        os.environ["THEORIC_QWEN38_PATCH"] = "sglang"
        os.environ["THEORIC_QWEN38_GEMM"] = "1"
        os.environ["THEORIC_STATS_DIR"] = "/tmp/theoric_sgl_stats"
    else:
        os.environ.pop("THEORIC_QWEN38_PATCH", None)
        os.environ.pop("THEORIC_STATS_DIR", None)

    raw_kw = {
        "model_path": "Qwen/Qwen3.8-27B",
        "dtype": "bfloat16",
        "tp_size": 1,
        "context_length": 8192,
        "chunked_prefill_size": 8192,
        "disable_radix_cache": True,
        "mem_fraction_static": 0.84,
        "cuda_graph_max_bs_decode": 16,
        "disable_prefill_cuda_graph": True,
        "return_output_ids": True,
        "log_level": "warning",
    }
    sa = getattr(sgl.Engine, "server_args_class", None)
    valid = set(getattr(sa, "__struct_fields__", ())) if sa else set()
    kw = {k: v for k, v in raw_kw.items() if (not valid or k in valid)}
    eng = sgl.Engine(**kw)

    outs = eng.generate(inp["prompts"], {"temperature": 0.0, "max_new_tokens": 128})
    gens = [{"token_ids": o.get("output_ids") or [], "text": o.get("text", "")} for o in outs]

    # Long-prompt (2048-token) prefill + 32-token greedy parity check
    long_tok_ids = [1000 + ((k * 37) % 12000) for k in range(2048)]
    long_out = eng.generate(input_ids=[long_tok_ids], sampling_params={"temperature": 0.0, "max_new_tokens": 32, "ignore_eos": True})
    long_gen_ids = list((long_out[0] if isinstance(long_out, list) else long_out).get("output_ids") or [])

    # End-to-End Prefill / TTFT Benchmark (max_new_tokens=1, distinct uncached token IDs per trial!)
    prefill = {}
    sp_ttft = {"temperature": 0.0, "max_new_tokens": 1, "ignore_eos": True}
    for N, B_pf, trials in [(512, 1, 7), (2048, 1, 7), (4096, 1, 7), (2048, 4, 5)]:
        for w_idx in range(2):
            w_ids = [
                [500 + w_idx * 31 + b_i, 900 + w_idx] + [1200 + ((k * 17 + b_i) % 10000) for k in range(N - 2)]
                for b_i in range(B_pf)
            ]
            eng.generate(input_ids=w_ids, sampling_params=sp_ttft)
        ttft_s = []
        for tr in range(trials):
            tr_ids = [
                [2000 + tr * 53 + b_i, 3000 + tr] + [1200 + ((k * 23 + tr + b_i) % 10000) for k in range(N - 2)]
                for b_i in range(B_pf)
            ]
            t0 = time.perf_counter()
            eng.generate(input_ids=tr_ids, sampling_params=sp_ttft)
            ttft_s.append(time.perf_counter() - t0)
        med_s = statistics.median(ttft_s)
        key = f"B={B_pf},N={N}"
        prefill[key] = {
            "ttft_ms": round(med_s * 1000.0, 2),
            "prefill_tok_s": round((B_pf * N) / med_s, 1),
        }

    tp = {}
    for B, gl, gs, trials in [(1, 256, 16, 5), (2, 256, 16, 5), (4, 256, 16, 5), (8, 256, 16, 5), (16, 128, 16, 5)]:
        bp = inp["bench"][:B]
        spl = {"temperature": 0.0, "max_new_tokens": gl, "ignore_eos": True}
        sps = {"temperature": 0.0, "max_new_tokens": gs, "ignore_eos": True}
        eng.generate(bp, sps)
        eng.generate(bp, spl)
        lt, st = [], []
        for _ in range(trials):
            t0 = time.perf_counter(); eng.generate(bp, spl); lt.append(time.perf_counter() - t0)
        for _ in range(trials):
            t0 = time.perf_counter(); eng.generate(bp, sps); st.append(time.perf_counter() - t0)
        ml, ms = statistics.median(lt), statistics.median(st)
        ds = max(1e-6, ml - ms)
        tp[str(B)] = {
            "e2e_tok_s": round((B * gl) / ml, 2),
            "decode_step_ms": round((ds / (gl - gs)) * 1000.0, 3),
            "pure_decode_tok_s": round((B * (gl - gs)) / ds, 2),
        }
    eng.shutdown()
    sgl_stats = []
    if mode == "theoric" and os.path.isdir("/tmp/theoric_sgl_stats"):
        import glob
        for sp in sorted(glob.glob("/tmp/theoric_sgl_stats/worker_*.json")):
            sgl_stats.append(json.load(open(sp)))
    json.dump({"gens": gens, "long_gen_ids": long_gen_ids, "prefill": prefill, "tp": tp, "stats": sgl_stats}, open(out_path, "w"))

if __name__ == "__main__":
    main()
"""


def _print_summary(label: str, stock: dict, theoric: dict) -> dict:
    exact = sum(1 for a, b in zip(stock["gens"], theoric["gens"]) if a["text"] == b["text"])
    long_match = (stock.get("long_gen_ids") == theoric.get("long_gen_ids"))
    print(f"\n==================== {label} Qwen/Qwen3.8-27B H200 Summary ====================")
    print(f"Greedy 128-token exact prompt matches: {exact}/{len(stock['gens'])}")
    print(f"2048-token prefill -> 32-token greedy ID match: {long_match} ({len(theoric.get('long_gen_ids', []))} toks)")
    if theoric.get("stats"):
        print(f"Patched worker dispatch stats: {json.dumps(theoric['stats'])}")

    prefill_rows = {}
    if "prefill" in stock and "prefill" in theoric:
        print(f"\n{'Prefill (B, N)':16s} | {'Stock TTFT':>12s} | {'Theoric TTFT':>12s} | {'TTFT Saved':>18s} | {'Prefill Throughput':>26s}")
        print("-" * 96)
        for p_key in stock["prefill"]:
            sp, tp_d = stock["prefill"][p_key], theoric["prefill"][p_key]
            saved_ms = sp["ttft_ms"] - tp_d["ttft_ms"]
            gain_pct = (tp_d["prefill_tok_s"] / sp["prefill_tok_s"] - 1.0) * 100.0
            prefill_rows[p_key] = {
                "stock_ttft_ms": sp["ttft_ms"],
                "theoric_ttft_ms": tp_d["ttft_ms"],
                "saved_ttft_ms": round(saved_ms, 2),
                "stock_prefill_tok_s": sp["prefill_tok_s"],
                "theoric_prefill_tok_s": tp_d["prefill_tok_s"],
                "prefill_gain_pct": round(gain_pct, 2),
            }
            print(
                f"{p_key:16s} | {sp['ttft_ms']:9.2f} ms | {tp_d['ttft_ms']:9.2f} ms | "
                f"{-saved_ms:+8.2f} ms ({gain_pct:+5.2f}%) | {sp['prefill_tok_s']:7.1f} -> {tp_d['prefill_tok_s']:7.1f} tok/s"
            )

    print(f"\n{'Batch':>5s} | {'Stock E2E':>12s} | {'Theoric E2E':>12s} | {'E2E Gain':>9s} | {'Decode Step (Stock -> Ours)':>32s}")
    print("-" * 82)
    rows = {}
    for b_key in stock["tp"]:
        s, t = stock["tp"][b_key], theoric["tp"][b_key]
        gain = (t["e2e_tok_s"] / s["e2e_tok_s"] - 1.0) * 100.0
        saved_us = (s["decode_step_ms"] - t["decode_step_ms"]) * 1000.0
        rows[b_key] = {
            **t,
            "stock_e2e_tok_s": s["e2e_tok_s"],
            "stock_decode_step_ms": s["decode_step_ms"],
            "e2e_gain_pct": round(gain, 2),
            "saved_us": round(saved_us, 1),
        }
        print(
            f"B={b_key:>3s} | {s['e2e_tok_s']:8.2f} t/s | {t['e2e_tok_s']:8.2f} t/s | "
            f"{gain:+8.2f}% | {s['decode_step_ms']:6.3f} -> {t['decode_step_ms']:6.3f} ms ({-saved_us:+.0f} us)"
        )
    return {
        "exact_128_matches": f"{exact}/{len(stock['gens'])}",
        "long_2048_match": long_match,
        "prefill": prefill_rows,
        "decode": rows,
        "stats": theoric.get("stats"),
    }


@app.function(image=vllm_image, gpu="H200", volumes={"/hf-cache": hf_vol}, timeout=3600)
def ab_vllm() -> dict:
    import subprocess, sys
    hf_vol.reload()
    Path("/tmp/worker.py").write_text(VLLM_WORKER, encoding="utf-8")
    Path("/tmp/in.json").write_text(json.dumps({"prompts": TEST_PROMPTS, "bench": BENCH_PROMPTS}), encoding="utf-8")
    for m in ("stock", "theoric_nongemm", "theoric"):
        print(f"\n>>> Running vLLM 0.35.0 E2E mode: {m} <<<", flush=True)
        subprocess.run([sys.executable, "/tmp/worker.py", m, f"/tmp/{m}.json", "/tmp/in.json"], check=True)
    stock_d = json.load(open("/tmp/stock.json"))
    ng_d = json.load(open("/tmp/theoric_nongemm.json"))
    full_d = json.load(open("/tmp/theoric.json"))
    ng_sum = _print_summary("vLLM 0.35.0 (Non-GEMM + Prefill Only, THEORIC_QWEN38_GEMM=0)", stock_d, ng_d)
    full_sum = _print_summary("vLLM 0.35.0 (Full Matrix + Non-GEMM + Prefill v0.6.0)", stock_d, full_d)
    full_sum["non_gemm_only_baseline"] = ng_sum
    return full_sum


@app.function(image=sglang_image, gpu="H200", volumes={"/hf-cache": hf_vol}, timeout=3600)
def ab_sglang() -> dict:
    import subprocess, sys
    hf_vol.reload()
    Path("/tmp/worker.py").write_text(SGLANG_WORKER, encoding="utf-8")
    Path("/tmp/in.json").write_text(json.dumps({"prompts": TEST_PROMPTS, "bench": BENCH_PROMPTS}), encoding="utf-8")
    for m in ("stock", "theoric"):
        subprocess.run([sys.executable, "/tmp/worker.py", m, f"/tmp/{m}.json", "/tmp/in.json"], check=True)
    return _print_summary("SGLang 1.0.0", json.load(open("/tmp/stock.json")), json.load(open("/tmp/theoric.json")))


@app.local_entrypoint()
def main(framework: str = "both", out_json: str = "", skip_prefetch: bool = False):
    if not skip_prefetch:
        print("Ensuring Qwen/Qwen3.8-27B (55.56 GB BF16) is cached in Modal Volume...")
        prefetch_weights.remote()
    fw = framework.strip().lower()
    if fw == "both":
        c1, c2 = ab_vllm.spawn(), ab_sglang.spawn()
        res = {"vllm": c1.get(), "sglang": c2.get()}
    elif fw == "vllm":
        res = {"vllm": ab_vllm.remote()}
    elif fw == "sglang":
        res = {"sglang": ab_sglang.remote()}
    else:
        raise ValueError(f"Unknown --framework {framework}; expected vllm|sglang|both")
    if out_json:
        Path(out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"\nSaved E2E A/B receipt to {out_json}")
