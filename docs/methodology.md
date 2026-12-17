# Measuring and tuning Qwen3.8-27B

[README](../README.md) · [Results](benchmarks.md) · [Output checks](correctness.md)

## Full model

Run the following commands from the repository root with an authenticated Modal CLI. Each command uses an H200. The [benchmark](../modal_e2e_ab.py) caches the BF16 checkpoint in a Modal volume and runs each configuration in a separate process.

```bash
modal run modal_e2e_ab.py --framework vllm --out-json vllm-results.json
modal run modal_e2e_ab.py --framework sglang --out-json sglang-results.json
```

The test compares stock and patched engines with the same prompts, an 8,192-token context limit and one GPU per engine. Prefix caching in vLLM and radix caching in SGLang are disabled. The vLLM run also measures the patch with matrix optimizations disabled. In the JSON output, use the top-level engine's `decode` rows for the full patch.

- **Throughput.** Each batch runs a short and long warmup. The script takes the median of five generations at each length. The long generation produces 256 tokens per request for batches 1, 2, 4 and 8, or 128 for batch 16. Throughput equals the total generated tokens divided by the median long generation time, including prefill.
- **Decode step.** Subtract the median time for 16 new tokens from the long run and divide by the additional tokens per sequence. This estimates the incremental time to generate one token per active sequence.
- **Time to first token.** Request one output token with unique prompt IDs. After two warmups, take the median of seven trials at batch 1 or five at batch 4. Prompt throughput equals total input tokens divided by that time.

These timings cover calls to the generation engine. HTTP transport, queueing and cold starts can change the result for an endpoint.

## Individual kernels

```bash
modal run modal_quickstart.py --gpu BOTH --out-json kernel-results.json
```

The [quickstart](../modal_quickstart.py) generates BF16 tensors from a fixed seed, checks their outputs and uses CUDA events to time each operation. It runs the H200 and B200 tests concurrently with `BOTH`. Select one GPU to run a single test.

| Measurement | Samples | Statistic |
|---|---:|---|
| Decode operation | 100 | Mean of the central 20 sorted times |
| Prefill operation | 40 | Mean of the central 12 sorted times |
| 16 attention layers | 40 | Mean of the central 12 sorted times |

The cold test writes a 160 MiB buffer (exceeding both H200's 50 MiB and B200's 126 MiB L2 caches) before recording each start event. Warm decode replays 20 calls per CUDA Graph and divides by 20 (including `v0.5.0` synthetic matrix-streaming decode across `B in {1, 2, 4, 8, 16}`). Warm prefill attempts five calls per graph. If capture fails, it times the warm eager call instead. The output records warm timings without a per-call capture flag, so host overhead may contribute to the warm comparison.

For the 128-token convolution test on B200, the warm time ratio is 212.15 / 4.77 = 44.48×. The cold ratio is 200.21 / 22.53 = 8.89×. The full model also runs matrix projections, attention and other work. Use the [full-model timings](benchmarks.md#time-to-first-token) to evaluate prompt latency.

## Run a live search

The [search driver](../tsim_search/discover_and_verify.py) compiles candidates, checks them against reference outputs and compares simulated timings. To inspect historical results locally, run the following command with Python 3.10 or later.

```bash
python3 tsim_search/discover_and_verify.py --replay-receipts
```

Replay prints saved results for selected workloads. It does not run new simulations or reproduce the full-model throughput benchmark.

For a live comparison, set `TSIM_API_KEY` in your environment using a key from [TSim](https://sim.theoric.com). The following command runs the included Gated DeltaNet candidates for two batches on both simulated targets.

```bash
python3 tsim_search/discover_and_verify.py --live --transport http \
  --workload gated_delta_rule --gpu H200,B200 --batches 1,8 \
  --ledger gdn-results.jsonl
```

1. Start with the default negative control. The verifier should reject a deliberately corrupted expected output.
2. Compare candidates for the same GPU, batch, shape and output contract. Check the recurrent state as well as the activation.
3. Inspect register use and stalls. The recorded H200 batch-one result for `qwen38_gdn_8tile_b128` uses 48 registers per thread versus 210 for the baseline.
4. Change one launch or tiling choice at a time. The [custom candidate example](../tsim_search/README.md) shows how to supply a CUDA file, entry point, grid and block.
5. Validate a winning candidate on hardware and repeat the full-engine test before changing dispatch. Simulator estimates and measured hardware times are reported separately.
