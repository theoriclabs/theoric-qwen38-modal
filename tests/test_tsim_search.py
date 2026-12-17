"""CPU-only regression tests for the `theoric-qwen38-modal` zero-GPU TSim recipe,
oracles, manifests, receipts, and documentation integrity.

Runs on any CPU machine with Python 3.10+ stdlib only (no GPU, no PyTorch, no API key).
"""
from __future__ import annotations

import json
from pathlib import Path
import py_compile
import re
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
TSIM_SEARCH_DIR = REPO_ROOT / "tsim_search"
CU_PATH = REPO_ROOT / "theoric_qwen38" / "csrc" / "qwen38_27b_kernels.cu"
LEDGER_PATH = TSIM_SEARCH_DIR / "receipts" / "tsim_sim_to_silicon_ledger.json"
E2E_PATH = TSIM_SEARCH_DIR / "receipts" / "e2e_h200_v060_ab.json"

VALID_PROTOCOL_DTYPES = frozenset({
    "fp16", "bf16", "fp32", "fp64", "int8", "uint8", "int32", "int64", "bool", "bytes"
})
VALID_SCALAR_ARG_KEYS = frozenset({"u32", "i32", "u64", "i64", "f32", "f64"})

FORBIDDEN_SUBSTRINGS = (
    "/Users/",
    "/home/harsh",
    "linear.app/",
    "tsim-sol-cute",
    "yellow/Domain",
    "ghp_",
    "Bearer tsim_",
)


def _extract_shipped_entrypoints(cu_text: str) -> set[str]:
    pat = re.compile(r'extern\s+"C"\s+__global__[\s\S]{0,160}?void\s+(\w+)\s*\(')
    return set(pat.findall(cu_text))


class TSimSearchRegressionTests(unittest.TestCase):
    def test_package_versions_consistent(self):
        pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        init_py = (REPO_ROOT / "theoric_qwen38" / "__init__.py").read_text(encoding="utf-8")
        m_proj = re.search(r'version\s*=\s*"([^"]+)"', pyproject)
        m_init = re.search(r'__version__\s*=\s*"([^"]+)"', init_py)
        self.assertIsNotNone(m_proj)
        self.assertIsNotNone(m_init)
        self.assertEqual(m_proj.group(1), m_init.group(1))
        self.assertEqual(m_proj.group(1), "0.6.0")

    def test_all_python_files_compile(self):
        py_files = sorted(REPO_ROOT.rglob("*.py"))
        self.assertGreaterEqual(len(py_files), 10)
        for p in py_files:
            with self.subTest(path=str(p.relative_to(REPO_ROOT))):
                py_compile.compile(str(p), doraise=True)

    def test_complete_50_entrypoint_and_21_family_coverage(self):
        shipped = _extract_shipped_entrypoints(CU_PATH.read_text(encoding="utf-8"))
        self.assertEqual(len(shipped), 50)

        sys.path.insert(0, str(TSIM_SEARCH_DIR))
        try:
            import discover_and_verify as dv
            import workloads as wl

            self.assertEqual(len(wl.WORKLOAD_CATALOG), 21)
            self.assertEqual(set(wl.WORKLOAD_CATALOG.keys()), set(dv.CANDIDATE_VARIANTS.keys()))

            required_meta = {
                "group", "phase", "calls_per_step", "production_shapes", "tsim_proxy_shape",
                "supported_batches", "baseline", "oracle", "input_gen", "search_params",
                "atol", "rtol", "diagnostics_watch", "ranking_rule", "hw_measurements", "dispatch_decision",
            }
            for kid, spec in wl.WORKLOAD_CATALOG.items():
                self.assertTrue(required_meta.issubset(spec.keys()), f"Missing metadata keys in {kid}")

            dv_syms = set()
            for variants in dv.CANDIDATE_VARIANTS.values():
                for var in variants:
                    dv_syms.add(var["entry"])
                    if var.get("fixup_entry"):
                        dv_syms.add(var["fixup_entry"])
            self.assertEqual(dv_syms, shipped)
        finally:
            if str(TSIM_SEARCH_DIR) in sys.path:
                sys.path.remove(str(TSIM_SEARCH_DIR))

    def test_all_21_fixtures_oracles_and_sim_protocol_v1_schema(self):
        sys.path.insert(0, str(TSIM_SEARCH_DIR))
        try:
            import discover_and_verify as dv
            import oracles as ref
            from tsim_client import TSimClient

            with tempfile.TemporaryDirectory() as tmp:
                client = TSimClient(transport="local", blobs_dir=tmp)
                for kid, variants in dv.CANDIDATE_VARIANTS.items():
                    with self.subTest(workload=kid):
                        batch_b = 1 if kid == "gemv_l1_m1" else 2
                        seq_len = 16 if "prefill" in kid else 64
                        for var in variants:
                            if batch_b > int(var.get("max_m", 10**9)):
                                continue
                            abi_key = var.get("abi") if kid in ("rms_norm_1", "causal_conv1d") else None
                            fix = dv.build_fixture(
                                client,
                                kid,
                                batch_b=batch_b,
                                seq_len=seq_len,
                                matrix_n=128,
                                matrix_k=256,
                                has_residual=(kid in ("gemv_l1_w4r1", "skinny_gemm_hmma")),
                                variant_abi=abi_key,
                            )
                            self.assertTrue(fix["expected_refs"])
                            for out_name, raw in fix["oracle_bytes"].items():
                                self.assertGreater(len(raw), 0, f"Empty oracle {out_name} for {kid}")

                            # Check every buffer dtype conforms to sim-protocol.v1.json
                            for bname, bspec in fix["buffers"].items():
                                self.assertIn(
                                    bspec["dtype"],
                                    VALID_PROTOCOL_DTYPES,
                                    f"Invalid dtype {bspec['dtype']} on {kid}.{bname}",
                                )

                            # Verify qNaN-poisoned initial outputs on matrix workloads
                            if kid in (
                                "gemv_l1_m1",
                                "gemv_l1_w4r1",
                                "skinny_gemm_hmma",
                                "mlp_gate_up_swiglu_decode",
                                "streamk_mlp_gate_up_swiglu",
                            ):
                                y_blob = client.get_blob(fix["buffers"]["Y"]["blob_ref"])
                                self.assertGreater(ref.count_nan_bf16(y_blob), 0)

                            launch_arg_lists = [fix["args_fn"](var)]
                            if var.get("kind") == "streamk_2launch":
                                self.assertEqual(var["fixup_entry"], "qwen38_streamk_mlp_swiglu_fixup_bf16")
                                launch_arg_lists.append(fix["fixup_args_fn"](var))
                                sk_blob = client.get_blob(fix["buffers"]["SK_PART"]["blob_ref"])
                                self.assertGreater(len(sk_blob), 0)

                            for arg_list in launch_arg_lists:
                                for arg in arg_list:
                                    if isinstance(arg, str):
                                        self.assertTrue(arg.startswith("buf:"))
                                        self.assertIn(arg[4:], fix["buffers"])
                                    elif isinstance(arg, dict):
                                        self.assertEqual(len(arg), 1)
                                        key = next(iter(arg.keys()))
                                        self.assertIn(key, VALID_SCALAR_ARG_KEYS, f"Bad arg {arg} in {kid}")
                                    else:
                                        self.fail(f"Unexpected launch arg type {type(arg)} in {kid}")

                # PAD_SLOT_ID=-1 and prefill include_k_out=True checks
                fix_pad = dv.build_fixture(client, "qkv_rmsnorm_mrope_kvcache", batch_b=4, include_pad_slot=True)
                self.assertEqual(len(fix_pad["expected_refs"]), 4)
                fix_pf = dv.build_fixture(client, "qkv_rmsnorm_mrope_kvcache", batch_b=4, include_k_out=True)
                self.assertEqual(len(fix_pf["expected_refs"]), 5)
        finally:
            if str(TSIM_SEARCH_DIR) in sys.path:
                sys.path.remove(str(TSIM_SEARCH_DIR))

    def test_offline_cli_workflows_work_without_gpu_or_api_key(self):
        env = {k: v for k, v in dict(__import__("os").environ).items() if k != "TSIM_API_KEY"}

        replay_out = subprocess.check_output(
            [sys.executable, str(TSIM_SEARCH_DIR / "discover_and_verify.py"), "--replay-receipts"],
            text=True,
            env=env,
        )
        self.assertIn("ARCHIVED RECEIPT REPLAY", replay_out)
        self.assertIn("44/44", replay_out)
        self.assertIn("17/24", replay_out)
        self.assertIn("114/133", replay_out)
        self.assertIn("Spearman rho = 1.000", replay_out)
        self.assertIn("rejected=True", replay_out)

        replay_json = subprocess.check_output(
            [sys.executable, str(TSIM_SEARCH_DIR / "discover_and_verify.py"), "--replay-receipts", "--json"],
            text=True,
            env=env,
        )
        parsed = json.loads(replay_json)
        self.assertIn("numerical_agreement", parsed)
        self.assertEqual(parsed["numerical_agreement"]["production_total"]["bit_exact_sha256"], "114/133")

        catalog_out = subprocess.check_output(
            [sys.executable, str(TSIM_SEARCH_DIR / "discover_and_verify.py"), "--list-workloads"],
            text=True,
            env=env,
        )
        self.assertIn("21 families, 50 shipped CUDA entrypoints", catalog_out)
        self.assertIn("streamk_mlp_gate_up_swiglu", catalog_out)

        opt_out = subprocess.check_output(
            [sys.executable, str(TSIM_SEARCH_DIR / "agent_opt_example.py"), "--replay"],
            text=True,
            env=env,
        )
        self.assertIn("v1_buggy_missing_shfl", opt_out)
        self.assertIn("REJECT", opt_out)
        self.assertIn("Winner: v3_w4r1_4warps_per_row", opt_out)
        self.assertIn("H200", opt_out)
        self.assertIn("B200", opt_out)

        pdl_out = subprocess.check_output(
            [sys.executable, str(TSIM_SEARCH_DIR / "experimental_pdl_demo.py")],
            text=True,
            env=env,
        )
        self.assertIn("NOT ENABLED IN PRODUCTION", pdl_out)
        self.assertIn("Physical GPU validated: False", pdl_out)

    def test_readme_tables_match_underlying_receipts(self):
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        tsim_readme = (TSIM_SEARCH_DIR / "README.md").read_text(encoding="utf-8")
        e2e = json.loads(E2E_PATH.read_text(encoding="utf-8"))
        ledger = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))

        # Check every row of the 5-batch E2E table against e2e_h200_v050_ab.json
        for b in ("1", "2", "4", "8", "16"):
            v = e2e["vllm"]["decode"][b]
            s = e2e["sglang"]["decode"][b]
            expected_row = (
                f"| {b} | {v['stock_e2e_tok_s']:.2f} | {v['e2e_tok_s']:.2f} | {v['e2e_gain_pct']:.2f}% | "
                f"{s['stock_e2e_tok_s']:.2f} | {s['e2e_tok_s']:.2f} | {s['e2e_gain_pct']:.2f}% |"
            )
            self.assertIn(expected_row, readme, f"README E2E row mismatch for B={b}")

        # Transparent parity claims must match receipt
        self.assertIn(e2e["vllm"]["exact_128_matches"], readme)
        self.assertIn(e2e["sglang"]["exact_128_matches"], readme)
        self.assertTrue(e2e["vllm"]["long_2048_match"])
        self.assertTrue(e2e["sglang"]["long_2048_match"])

        # Simulator-to-silicon aggregate stats match ledger
        agg = ledger["aggregate_metrics"]
        self.assertIn(agg["numerical_agreement"]["production_total"]["bit_exact_sha256"], readme)
        self.assertIn(agg["numerical_agreement"]["production_total"]["tolerance_pass"], readme)
        self.assertIn(f"{agg['performance_prediction_accuracy_h200']['gemm_v2_v050_cold_l2']['mape_pct']:.2f}%", readme)
        self.assertIn(f"{agg['performance_prediction_accuracy_h200']['gemm_v2_v050_cold_l2']['mape_pct']:.2f}%", tsim_readme)
        self.assertNotIn("17/17 bit-exact", readme)
        self.assertNotIn("17/17 bit-exact", tsim_readme)

    def test_relative_markdown_links_and_sanitization(self):
        link_re = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
        md_paths = [REPO_ROOT / "README.md", REPO_ROOT / "AGENTS.md", TSIM_SEARCH_DIR / "README.md"]
        if (REPO_ROOT / "docs").is_dir():
            md_paths.extend(sorted((REPO_ROOT / "docs").glob("*.md")))
        for md_path in md_paths:
            text = md_path.read_text(encoding="utf-8")
            for target in link_re.findall(text):
                if target.startswith(("http://", "https://", "mailto:", "#")):
                    continue
                rel = target.split("#", 1)[0]
                if not rel:
                    continue
                resolved = (md_path.parent / rel).resolve()
                self.assertTrue(
                    resolved.exists(),
                    f"Broken relative link '{target}' in {md_path.relative_to(REPO_ROOT)}",
                )

        # Scan all tracked text files for leaked local paths or private strings
        for p in REPO_ROOT.rglob("*"):
            if not p.is_file() or any(part in (".git", "__pycache__", ".egg-info") for part in p.parts):
                continue
            if p.suffix not in (".py", ".md", ".json", ".toml", ".cu", ".txt", ".sh"):
                continue
            if p.name == "test_tsim_search.py":
                continue
            content = p.read_text(encoding="utf-8", errors="ignore")
            for bad in FORBIDDEN_SUBSTRINGS:
                self.assertNotIn(
                    bad,
                    content,
                    f"Forbidden substring '{bad}' found in {p.relative_to(REPO_ROOT)}",
                )


if __name__ == "__main__":
    unittest.main()
