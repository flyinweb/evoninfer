# Mac compatibility

## Current local configurations

| Configuration | What setup uses | How to check it |
| --- | --- | --- |
| 16 GB total unified memory on Apple silicon | The disk-backed IQ1_S reader gives the engine 12 GiB and leaves 4 GiB for macOS, Work and other apps. The two Qwen4-35B-A3B files occupy 19.81 GiB on SSD. Use one conversation and up to 16,384 tokens. | Choose **Server → Model setup → Prepare and start**. In a six-vCPU macOS 15.7.7 guest with 16 GiB total, an earlier notarized candidate (build 11) answered a greeting in 138 s and read a workspace file in 271 s. Peak API and worker resident memory was 10.18 GiB. Physical 16 GB hardware qualification is pending. [Signed installer and whole-system samples](../website/public/assets/releases/v0.5.0/macos-16gb.json) |
| Q4 Metal and DFlash2 on the reference Mac | Published agent performance runs use a 38-core GPU M2 Max with 96 GiB and the pinned Q4 weights. | The [case ledgers](performance/README.md) give the build, workload and denominator for each result. |

The signed client requires Apple silicon and macOS 15 or later. The private browser requires macOS 15.8.3 or later. For a signed-in Safari tab, use Computer use and grant access to Safari. [Work permissions and setup](operator-guide.md#use-websites-and-mac-apps)

## Earlier hardware qualification

The December 9, 2026 snapshot of EvonInfer 0.1.0 includes the native local engine in the desktop app and also provides a standalone engine archive. The only Mac with recorded end-to-end model, tool-call and performance tests is an Apple M2 Max with 12 CPU cores, 38 GPU cores and 96 GiB of unified memory running macOS 26.6.2, build `25G83`. [Qualification results](qualification.md)

The Preview 1 disk image targets Apple silicon on macOS 15 and later. EvonBot, the Metal worker, the Python interpreter, tokenizer and code grader are included. Only model weights are downloaded during setup. You can also select complete local snapshots. Model capacity depends on the weights, context and available unified memory.

### Components in the 0.1.0 preview

| Component | Hardware and OS | Qualification |
| --- | --- | --- |
| Desktop EvonWork | Apple silicon (arm64). The app declares macOS 13.0 as its minimum. | Tested on the reference Mac. The client bundles its own runtime and can connect to a separate inference server. A minimum RAM configuration and an installation on macOS 13 have yet to be verified. |
| Web EvonWork from source | Python 3.11 or later, `uv` and a modern browser. Run the EvonWork host on loopback and point its connection at the local engine or a compatible HTTPS endpoint. | Client-only use requires no model weights or Metal inference worker. The release has no native Intel download or Intel Mac qualification. |
| Local inference in Preview 1 | Apple silicon, Metal and macOS 15 or later. The older host-built standalone archive targets macOS 26.6.2. | The reference Mac ran the pinned Qwen4-35B-A3B 4-bit target and BF16 DFlash2 draft. Other M-series chips, RAM sizes and macOS versions need independent model runs. |
| Optional precompiled Metal profile | Source build for the 38-core M2 Max with exactly 96 GiB. Runtime checks bind each archive to a macOS build, shader sources and checkpoint layout. | The recorded archive ran on build `25G83`. The engine tarball ships the ordinary worker. Build the profile-aware worker and its archive from source to use this feature. |

The app bundle and the main executable inside the disk image both report macOS 13.0. Its bundled client host and embedded Python library each report 11.0. In the earlier, host-built engine tarball, the `nano` worker reports 26.6.2 and the scheduler library reports 11.0. All five binaries are arm64. These deployment targets come from the packaged binaries. Cross-version runtime qualification requires launching the artifact on the OS in question. [Apple bundle minimum version](https://developer.apple.com/documentation/bundleresources/information-property-list/lsminimumsystemversion) · [Model-specific build instructions](qwen4-m2max.md)

The DeepSeek Harness runtime wheel bundled with EvonBot targets macOS 14 or later on Apple silicon. Its main standalone binary declares a 13.5 deployment target. Use the wheel's supported target when planning an installation. The full EvonBot and EvonInfer integration has been exercised on the reference Mac. Web source installs without the optional runtime can use the EvonInfer workspace.

## Size a Q4 Metal host

The table below covers the shipped Q4 target and DFlash2. The source checkout also includes an offline planner for other precisions of the same 35B model, a baseline arm64 build option and measured expert-projection errors. [Precision variants and hardware qualification order](qwen4-precision.md)

The target has seven weight shards totaling 32,154,957,785 bytes. The draft adds 790,326,352 bytes, bringing the combined weights to **30.68 GiB**. Allow additional disk space for tokenizer files, dependencies and the prefix cache, whose default disk limit is 12 GiB. A **50 GiB free-disk allowance** is a planning estimate for one installation. The serving process also needs memory for context, conversation slots, GPU work buffers and caches. [Pinned checkpoints](../src/evoninfer/config.py) · [Cache settings](../src/evoninfer/preferences.py)

| Unified memory | Default engine budget | Guidance for the pinned model |
| --- | ---: | --- |
| 8–36 GiB | 6–27 GiB | The Q4 files exceed the default budget. From 16 GB, choose the disk-backed IQ1_S profile for local inference, or connect Work to a Q4 server. |
| 48 GiB | 36 GiB | Fits the weight-file size check on paper. A local generation workload on this configuration has yet to pass qualification. |
| 64 GiB | 48 GiB | Below the 61.08 GiB reference peak. A short-context, single-slot run would be a useful next hardware test. |
| 96 GiB | 72 GiB | Qualified on the 38-core M2 Max. The recorded serving configuration used a 16,384-token context and up to eight conversation slots, subject to memory headroom. |
| 128 GiB or more | 96 GiB or more | More capacity is available under the default budget. Each chip and OS combination still needs a real-model run. |

The automatic budget is 75% of physical memory. The recorded peak is the engine's accounted footprint in one evaluation. Context length, active slots and cache settings change that figure. [Memory accounting](../src/evoninfer/memory.py) · [Measured footprint](evidence/engine-loaded.json) · [Serving configuration](technical-report.md#reproducible-system)
