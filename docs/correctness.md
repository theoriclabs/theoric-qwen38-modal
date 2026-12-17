# Correctness and compatibility

[README](../README.md) · [Integration](integration.md) · [Measurements](benchmarks.md)

## Generated outputs

The v0.5.0 [full-model benchmark](../modal_e2e_ab.py) compares each patched engine with its own stock run on one H200. Both use greedy decoding at temperature zero.

| Test | vLLM 0.35.0 | SGLang 1.0.0 |
|---|---:|---:|
| Identical generated text on four prompts, up to 128 new tokens each | 3 of 4 | 2 of 4 |
| Identical sequence of 32 generated token IDs after a 2,048-token prompt | Yes | Yes |

The short test compares decoded text, while the long test compares token IDs. These checks cover a small set of inputs. They do not establish exact generation parity or measure the effect on task quality.

Before rollout, compare stock and patched runs on representative prompts, including long contexts, mixed request lengths and any outputs that require exact formatting. If a difference matters, use the [feature controls](integration.md#verify-dispatch-and-roll-back) to isolate the affected path.

## Kernel checks

The [quickstart](../modal_quickstart.py) evaluates synthetic tensors against framework routines before timing them. Tolerances depend on the operation. For example, the causal convolution prefill test uses relative tolerance 0.016 and absolute tolerance 0.035 for the activation output. It requires an exact match for the updated rolling state in both supported layouts.

The ragged convolution test includes lengths 1, 2, 17 and the remaining tokens. It exercises both fresh and existing state. The timed convolution case uses a single sequence. The [simulator workflow](methodology.md#run-a-live-search) also checks a deliberately corrupted reference to detect failures in the verification process.

## Tested configuration

| Component | Configuration |
|---|---|
| Model | `Qwen/Qwen3.8-27B`, BF16, tensor parallelism 1 |
| End-to-end throughput | H200, batches 1, 2, 4, 8 and 16 |
| Selected kernel benchmarks | H200 (`sm_90a`) and B200 (`sm_100a`) |
| Activations and weights | BF16 |
| Gated DeltaNet recurrent state | FP32, `[slots, 48, 128, 128]` |
| Convolution history | BF16, `[slots, 10240, 3]` or `[slots, 3, 10240]` |
| Position and rotary data | INT32 or INT64 positions, BF16 or FP32 cosine/sine cache |

Slot conventions differ between engines. The vLLM path treats block 0 as null. The SGLang path permits slot 0 and uses −1 for padding. Keep the framework's original mapping when testing cache updates.

The [dispatch code](../theoric_qwen38/ext.py) checks eligibility per operation and retains framework paths for unsupported cases. Multi-GPU tensor parallelism, quantized weights and speculative execution are outside the reported end-to-end test matrix. Verify the actual dispatch and outputs for those configurations separately.
