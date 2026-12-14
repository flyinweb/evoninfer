# Qwen4-35B-A3B across Mac hardware

All configurations in this design retain the same Qwen4-35B-A3B architecture, its 40 decoder layers and its eight-of-256 routing policy. Numerical precision can change which experts the router selects. The Q4 target with the BF16 DFlash2 draft is the serving baseline. The choices below vary weight representation, residency and execution backend. [Current Mac qualification](compatibility.md) · [Qwen model card](https://huggingface.co/Qwen/Qwen4-35B-A3B)

## Size an installation

Run the planner from the source checkout. It works offline and reads pinned file sizes. A simulated host uses the same default 75% budget as a clean engine installation. Pass an explicit budget to model an operator override.

```sh
uv run --locked evoninfer models precisions
uv run --locked evoninfer models precisions --ram-gib 16
uv run --locked evoninfer models precisions --ram-gib 32
uv run --locked evoninfer models precisions --ram-gib 64 --total-mib 40960 --json
```

| Representation | Weight files only | Product status |
| --- | ---: | --- |
| GGUF UD-IQ1_S | 19.81 GiB | The disk-backed CPU reader in EvonWork 0.5.0 starts with a 12 GiB engine limit on a 16 GB Mac. |
| GGUF UD-IQ2_XXS / Q2_K | 21.79 / 25.95 GiB | Downloadable packages with separate per-tensor policies. |
| MLX affine Q3, text only / with vision | 22.65 / 23.49 GiB | Candidate for memory-constrained Macs |
| MLX affine Q4, text only / with vision | 29.11 / 29.95 GiB | The 29.95 GiB target is the qualified release representation |
| GGUF UD-Q5_K_M | 39.47 GiB | Intermediate mixed-precision candidate |
| MLX affine Q6 text / Q6 with vision / Q8 with vision | 42.04 / 42.87 / 55.77 GiB | Candidates for higher fidelity |
| Original BF16 snapshot | 105.84 GiB | Numerical reference |

Each entry totals the indicated weight shards at a specific revision. The original snapshot includes additional heads. The GGUF totals exclude optional vision and MTP files. The 8-bit MLX publisher uses the mlx-vlm layout and quantizes the router, while the 3-bit mlx-lm conversion keeps it in BF16. Formats with similar names can have different memory costs and outputs. The released DFlash2 weights add 0.736 GiB before any draft state or scratch allocations. [Exact bytes, filenames and revisions](../src/evoninfer/data/qwen4-precisions.json) · [Q3 conversion](https://huggingface.co/mlx-community/Qwen4-35B-A3B-3bit) · [Q8 conversion](https://huggingface.co/mlx-community/Qwen4-35B-A3B-8bit) · [GGUF model card](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF)

## Hardware qualification order

| Target hardware | First configuration to qualify | Limiting measurement |
| --- | --- | --- |
| Below 16 GB total unified memory | Connect Work to an inference server. | The local disk-backed reader needs 12 GiB for the engine and at least 4 GiB for the rest of the Mac. |
| 16–24 GiB Apple silicon | Select the disk-backed IQ1_S profile with one conversation, up to 16,384 tokens and target-only decoding. | Setup runs a streamed answer and a graded tool call. The release record includes measured memory and the host used. Long-running agent quality and latency need separate measurements on each Mac. |
| 32–36 GiB Apple silicon | Q3 text, one slot, short context, target-only decoding first. Compare against Q4 with exact lookup-table paging. | At 32 GiB, Q3 text leaves 1.35 GiB under the default budget. Reserving the draft's weight bytes leaves 0.61 GiB for every other allocation. |
| 48–64 GiB Apple silicon | Q4 text with one slot. Increase context and then slots independently. Trial DFlash2 once the target-only workload fits. | Record cold-load peak, verified tool completions per minute and system swap growth. The 96 GiB machine reached 61.08 GiB in its serving profile. |
| 96 GiB Max and larger Max or Ultra systems | Keep Q4 + DFlash2 as the control. Compare Q6 and Q8 at matched context, concurrency and reasoning effort. | Q8 plus the same draft files would occupy 56.51 GiB. Workspace needs and draft acceptance require new measurements for each precision. |
| Intel Mac with integrated graphics or discrete AMD graphics | Test a native x86_64 build linked to libllama with the Qwen4 GGUF architecture. Start with CPU inference and measure GPU offload separately on each device. | The shipping Metal worker requires arm64 and unified memory. On a discrete GPU, system RAM, VRAM and transfers need separate budgets. |

An Apple GPU family, OS build and available working set determine which kernels to select. On each supported family, compile and dispatch a representative prefill, single-token decode and MoE gather before enabling specialized kernels. Measure sustained performance on a fanless Mac separately from the same memory size on a cooled desktop. Keep the existing M2 Max archive keyed to its precise device, shader and weight layout. [Apple GPU feature tables](https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf) · [Current native device selection](../native/nanoattention/src/metal.m) · [Verified specialization](qwen4-m2max.md)

## Software and memory layout

1. **Preserve Q4 quality while reducing residency.** The installed Q4 shard headers account for 10.73 GiB of n-gram lookup tables and 16.88 GiB of routed gate, up and down projections. Qwen lists 20B n-gram embedding parameters in addition to its 35B language model. The engine wraps whole mapped shards in Metal buffers. Prototype a separate read-only lookup-table mapping with a bounded GPU row cache. Deduplicate requested rows during prefill, gather identical packed codes and scales, and key cache entries by snapshot, tensor and row. Require identical token IDs and numerical parity on prefill, continuation and eviction before measuring memory savings. [Checkpoint loader](../native/nanoattention/src/weights.zig) · [Qwen4 lookup and routing graph](../native/nanoattention/src/mega/qwen4_moe.zig)
2. **Add exact-format execution.** The native affine weight binder accepts 4- and 8-bit rows. Its fast paths and existing model qualification are Q4-specific. For Q3 and Q6, use the publisher's Qwen4-compatible MLX implementation as an oracle, then add packed row readers, embedding gathers and routed expert kernels to native Metal. Include group boundaries, odd tile tails, quantized scales and both prefill and decode. The portable backend for GGUF should call libllama directly inside an evoninfer-owned worker so the API can retain cancellation, admission, request tracing and model ownership. [Native binder](../native/nanoattention/src/weights.zig) · [Qwen4 MLX implementation](https://github.com/ml-explore/mlx-lm/pull/2141) · [Qwen4 llama.cpp implementation](https://github.com/ggml-org/llama.cpp/pull/33626)
3. **Tune precision independently of context.** Evaluate mixed precision from the original BF16 source. Start with BF16 routing and normalization, then vary routed projections and lookup-table precision independently. Keep activation and cache precision fixed in the weight comparison. Bring up a single slot, chunk prefill to cap scratch allocations, and grow context and resident slots using measured headroom. Track Neural Engine work as an optional experiment only if transfer-inclusive latency or energy improves on a particular Mac.
4. **Expose the operator's chosen variant.** Keep the public model ID stable and add the base revision, weight format, quantization policy, backend, tokenizer/template fingerprint and draft identity to diagnostics. A change of model weights must use a different cache namespace and discard live model state. Variants of the same base model share one ownership lease. Offer variants explicitly in Settings once each has passed its own serving tests.

On Apple silicon, CPU and GPU share physical RAM. Reducing Metal buffer allocations saves host memory only if the cold lookup pages can leave the working set. Log resident bytes, page faults, bytes read from storage and first-token delay on a cold cache. A public split-GGUF example for this model separates the expert trunk and the n-gram table. Its discrete-GPU memory figures describe a different memory topology. [Split-weight layout](https://huggingface.co/Jfish123/Qwen4-35B-A3B-Smart-16GB-GGUF)

The opt-in source build uses a baseline arm64 CPU target and a macOS 15 deployment target for Zig and Rust. Both resulting Mach-O binaries declared 15.0, and the worker launched on the 26.6.2 reference host. Qualification on macOS 15 and a second GPU family is pending. The shipping archive still declares 26.6.2. Use the pinned toolchain in the development guide. [Build script](../scripts/build_native.py) · [Toolchain](development.md)

```sh
python3 scripts/build_native.py --portable
.build/portable/native/bin/nano --version
```

## Numerical and agent evidence

The Metal precision probe reads 6 MiB of real BF16 weights from the first layer of the original checkpoint. It selects the first 512 rows from experts 0, 127 and 255 of the fused gate/up projection. It re-quantizes those values with group size 64 and compares outputs on 32 seeded input vectors against FP32 multiplication of the original BF16 values. The relative output L2 errors on the 38-core M2 Max were **42.01% at 2 bits, 20.17% at 3, 9.64% at 4, 2.35% at 6 and 0.77% at 8**. These are projection errors. The timed repetitions use hot weights and include dispatch and synchronization. Agent accuracy and end-to-end throughput require separate full-model runs. [Machine-readable measurements](evidence/qwen4-precision-projection.json) · [Reproduction script](../scripts/probe_qwen4_precision.py)

```sh
uv run --script scripts/probe_qwen4_precision.py
```

For release decisions, run each candidate against the same Q4 control with identical prompts, seeds, context, output budget and tools. For a precision-only experiment, derive the variants from one BF16 revision and hold the tokenizer, template, backend and tensor selection fixed. Score tool names and exact arguments, fresh receipts, executable code tests and ten-turn state audits. Report paired regressions, p95 first-token latency, committed output tokens per second, correct work orders per minute, peak footprint and swap delta. Repeat with and without the draft to measure acceptance. Publish separate evidence per chip, memory size and OS before promoting a variant. [Evaluation suites](evaluation.md) · [Q4 serving evidence](qualification.md)
