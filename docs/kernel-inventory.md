# Kernel inventory

[README](../README.md) · [Benchmarks](benchmarks.md) · [Tensor layouts](correctness.md#tested-configuration)

Qwen3.8-27B has 48 Gated DeltaNet layers and 16 full-attention layers. All 64 layers use a feed-forward network. The extension selects kernels by operation, shape and layout. See the [CUDA source](../theoric_qwen38/csrc/qwen38_27b_kernels.cu) for implementations and the [framework hooks](../theoric_qwen38/ext.py) for dispatch.

## Matrix operations

Matrix dimensions below are **output features × input features**. At batch 1, a matrix-vector kernel can process each token without padding it into a larger matrix tile. At larger batches, the extension also uses tensor-core kernels and cuBLASLt.

| Projection | Weight shape | How it runs |
|---|---:|---|
| MLP gate and up | 34,816 × 5,120 | Fuse both projections with SwiGLU to produce 17,408 values per token. |
| MLP down | 5,120 × 17,408 | Select GEMV or a small-batch GEMM. Some paths also add the residual. |
| Gated DeltaNet input | 16,480 × 5,120 | Combine QKVZ and 96 B/A rows when the weights are eligible. |
| Gated DeltaNet QKVZ | 16,384 × 5,120 | Keep the B/A branch separate when using the split layout. |
| Full-attention input | 14,336 × 5,120 | Project queries, gates, keys and values. |
| Attention or DeltaNet output | 5,120 × 6,144 | Project back to the residual width. |
| Language model head | 248,320 × 5,120 | Retain library paths when they win the shape comparison. |

For the fused MLP path, batch 1 uses `qwen38_mlp_gate_up_swiglu_l1_m1_b128`. For 2–12 rows, two-launch Stream-K divides the reduction work across 396 blocks (2–4 rows) or 264 blocks (5–12 rows) and combines partial tiles at block boundaries in a lightweight second launch. For 13–16 rows, `qwen38_sk1k_mlp_gate_up_swiglu_m16_bn32_b128` (`544` blocks) fuses the boundary combine into a single launch using GPU-scope release/acquire fences (`fence_acq_rel_gpu`), saving 64 launches per decode step.

## Prefill and decode

| Stage | Prefill | Decode |
|---|---|---|
| Residual stream | Combine residual addition with RMSNorm across prompt tokens. | Keep both the residual and normalized activation available for the next layer. |
| Causal convolution | Read the 10,240-channel slice of a strided projection, apply four taps and SiLU, then update each sequence's history. | Update three cached history values for the selected slot. |
| Gated DeltaNet | Prepare normalized Q/K, V and gating inputs for chunked recurrence. | Update the FP32 recurrent state and optionally fuse gated RMSNorm and SiLU. |
| Full attention | Combine Q/K normalization, partial MRoPE and paged KV writes. | Choose between the hybrid and two-kernel attention paths below. |
| Activation and gating | Use token-parallel SwiGLU and sigmoid kernels. | Apply sliced SwiGLU when the projection runs separately, and gate the attention output. |

## Full-attention selection

The model uses 24 query heads, four KV heads and a head dimension of 256. The hybrid path combines normalization, position rotation and KV writes, then uses framework attention and a separate gate. The two-kernel path also combines paged grouped-query attention with the gate.

With `THEORIC_QWEN38_FULL_ATTN=auto`, the selector uses the following maximum context lengths for the two-kernel path.

| Batch | Maximum context |
|---|---:|
| 1 | 1,024 |
| 2–4 | 512 |
| 5–8 | 256 |
| Above 8 | Hybrid only |

The selector uses the same thresholds on both GPUs. For example, B200 at batch 1 and context 4,096 ran faster with two kernels than with the default hybrid path. [Compare both paths](benchmarks.md#full-attention) before overriding the default.
