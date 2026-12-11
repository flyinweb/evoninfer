# Mac compatibility

The December 9, 2026 snapshot of EvonInfer 0.1.0 includes the native local engine in the desktop app and also provides a standalone engine archive. The only Mac with recorded end-to-end model, tool-call and performance tests is an Apple M2 Max with 12 CPU cores, 38 GPU cores and 96 GiB of unified memory running macOS 26.6.2, build `25G83`. [Qualification results](qualification.md)

The Preview 1 disk image targets Apple silicon on macOS 15 and later. EvonBot, the Metal worker, the Python interpreter, tokenizer and code grader are included. Only model weights are downloaded during setup. You can also select complete local snapshots. Model capacity depends on the weights, context and available unified memory.

## Choose how to run EvonInfer

| Component | Hardware and OS | Qualification |
| --- | --- | --- |
| Desktop EvonWork | Apple silicon (arm64). The app declares macOS 13.0 as its minimum. | Tested on the reference Mac. The client bundles its own runtime and can connect to a separate inference server. A minimum RAM configuration and an installation on macOS 13 have yet to be verified. |
| Web EvonWork from source | Python 3.11 or later, `uv` and a modern browser. Run the EvonWork host on loopback and point its connection at the local engine or a compatible HTTPS endpoint. | Client-only use requires no model weights or Metal inference worker. The release has no native Intel download or Intel Mac qualification. |
| Local inference in Preview 1 | Apple silicon, Metal and macOS 15 or later. The older host-built standalone archive targets macOS 26.6.2. | The reference Mac ran the pinned Qwen4-35B-A3B 4-bit target and BF16 DFlash2 draft. Other M-series chips, RAM sizes and macOS versions need independent model runs. |
| Optional precompiled Metal profile | Source build for the 38-core M2 Max with exactly 96 GiB. Runtime checks bind each archive to a macOS build, shader sources and checkpoint layout. | The recorded archive ran on build `25G83`. The engine tarball ships the ordinary worker. Build the profile-aware worker and its archive from source to use this feature. |

The app bundle and the main executable inside the disk image both report macOS 13.0. Its bundled client host and embedded Python library each report 11.0. In the earlier, host-built engine tarball, the `nano` worker reports 26.6.2 and the scheduler library reports 11.0. All five binaries are arm64. These deployment targets come from the packaged binaries. Cross-version runtime qualification requires launching the artifact on the OS in question. [Apple bundle minimum version](https://developer.apple.com/documentation/bundleresources/information-property-list/lsminimumsystemversion) · [Model-specific build instructions](qwen4-m2max.md)

The DeepSeek Harness runtime wheel bundled with EvonBot targets macOS 14 or later on Apple silicon. Its main standalone binary declares a 13.5 deployment target. Use the wheel's supported target when planning an installation. The full EvonBot and EvonInfer integration has been exercised on the reference Mac. Web source installs without the optional runtime can use the EvonInfer workspace.

## Size a local inference host

The table below covers the shipped Q4 target and DFlash2. The source checkout also includes an offline planner for other precisions of the same 35B model, a baseline arm64 build option and measured expert-projection errors. [Precision variants and hardware qualification order](qwen4-precision.md)

The target has seven weight shards totaling 32,154,957,785 bytes. The draft adds 790,326,352 bytes, bringing the combined weights to **30.68 GiB**. Allow additional disk space for tokenizer files, dependencies and the prefix cache, whose default disk limit is 12 GiB. A **50 GiB free-disk allowance** is a planning estimate for one installation. The serving process also needs memory for context, conversation slots, GPU work buffers and caches. [Pinned checkpoints](../src/evoninfer/config.py) · [Cache settings](../src/evoninfer/preferences.py)

| Unified memory | Default engine budget | Guidance for the pinned model |
| --- | ---: | --- |
| 8–36 GiB | 6–27 GiB | The default budget is smaller than the weight files alone. Use EvonWork with a separate inference server. |
| 48 GiB | 36 GiB | Fits the weight-file size check on paper. A local generation workload on this configuration has yet to pass qualification. |
| 64 GiB | 48 GiB | Below the 61.08 GiB reference peak. A short-context, single-slot run would be a useful next hardware test. |
| 96 GiB | 72 GiB | Qualified on the 38-core M2 Max. The recorded serving configuration used a 16,384-token context and up to eight conversation slots, subject to memory headroom. |
| 128 GiB or more | 96 GiB or more | More capacity is available under the default budget. Each chip and OS combination still needs a real-model run. |

The automatic budget is 75% of physical memory. The recorded peak is the engine's accounted footprint in one evaluation. Context length, active slots and cache settings change that figure. [Memory accounting](../src/evoninfer/memory.py) · [Measured footprint](evidence/engine-loaded.json) · [Serving configuration](technical-report.md#reproducible-system)
