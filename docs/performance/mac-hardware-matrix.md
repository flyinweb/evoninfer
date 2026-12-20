# Qwen4-35B-A3B on Apple silicon

**Source profiles · 17 December 2026.** The table describes one local Work conversation with an automatic engine limit. The [quality](experiments/mac-matrix-quality/review.json) and [tool](experiments/mac-matrix-tools/review.json) studies reflect the earlier 16 December profiles. EvonWork 0.8.0 includes the profile selector and [use cases](../model-setup.md#pick-a-use-case). The signed installer has its own [qualification](../../website/public/releases/v0.8.0.json).

## Decide on this Mac

1. Read the chip, architecture, OS, GPU core count and physical unified memory. A 16 GB machine has **16 GB total**, shared by CPU and GPU. A 12 GiB engine cap leaves 4 GiB for the OS and other apps. File size on SSD, mapped address space, active pages and engine accounting differ.
2. Apply the operator's limit or 75% of physical RAM. Keep at least 4 GiB outside the engine. Use the lower of the engine and Metal ceilings to choose a profile. The GGUF worker has a single limit. Resolve a lower separate GPU cap in Settings before launching it. A low budget on a large Mac does not imply consent to lower precision.
3. Prefer the highest eligible target precision in the table. On 16–24 GB start at IQ1_S. On 32–36 GB prefer IQ2_XXS when at least 24 GiB is budgeted and the sparse reader and Metal are present. IQ1_S is available for comparison. At 48 GB start with Q4 and 16,384 context. At 64 GB and a 48 GiB budget enable the matched draft with 32,768 tokens. At 96 GB and a 72 GiB budget extend to 65,536. A lower Metal ceiling also limits eligibility. Larger capacities preserve the same context by default. They do not trigger more agents or a larger model without a request.
4. Verify OS and installed readers before launch. Use the CPU IQ1_S path on a supported Mac without a GPU, including a headless guest. Never select an unsupported instruction from a chip name. If a 64 GB or larger Mac cannot use Q4 automatically, explain the missing resource and keep manual choices available. Check the reviewed budget, disk, pressure and file hashes before starting. Preserve manual settings and verify a streamed response and a tool round trip.
5. A higher bit width does not guarantee better answers on one task. For short, accuracy-sensitive tool calls test target-only first. For long, ordered output compare draft on and off. A locally faster draft that breaks a tool argument or leaks a prefix across users fails qualification.

The [selector](../../src/evoninfer/mac_profiles.py) and [catalog](../../src/evoninfer/data/mac-hardware.json) drive Model setup and this table. Listed combinations are documented configurations including older options. Some capacities require a particular GPU bin. A chip and memory match identifies a policy, not a measured machine. The fallback for an unlisted Mac uses detected capabilities and actual limits.

## Weight and execution design

| Path | Resident work and storage | Agent tuning and fallback |
|---|---|---|
| GGUF UD-IQ1_S | Two verified [Unsloth shards](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c/UD-IQ1_S). Use lazy mapping and sparse per-layer embedding (PLE) gathers. This is a mixed quantization package, not every tensor is one bit. | Metal batch 512, microbatch 512, one slot, two prefix checkpoints at least 512 tokens apart. No draft or extra RAM prompt cache. CPU fallback uses 128/64 and mapped rows. |
| GGUF UD-IQ2_XXS | Same revision, separate two-shard manifest and digests. Retain extra weight precision and the same bounded PLE cache. | Metal 512/256. Prefer target-only for short calls. Optional matched GGUF DFlash2 uses Q8 K/V and at most seven proposals. A 12 GiB limit left too little margin in the [IQ2 trial](experiments/mac16-iq2-ssd/review.json). |
| MLX Q4 | Native NanoAttention Metal worker with pinned affine [Q4 weights](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit), standard checkpoints and per-user prefix reuse. No GGUF CPU module or sparse GGUF overlay. | Keep the target only for lower startup cost and short calls. Allow room for recurrent state, KV buffers and scratch. A 36 GiB floor is a planning rule. Validate 48 GB hardware separately. |
| MLX Q4 + DFlash2 | Same target and a matched 790,326,352-byte draft. Speculation changes the execution path and memory demand. | Keep standard checkpoint placement. [Earlier checkpoints](experiments/mac64-96-standard-prefix/review.json) regressed individual jobs. Longer report decode improved on the reference host while short CI jobs took longer. |

The [reader overlay](../../native/evon-ple/evon_ple.cpp) uses the pinned [Splash row store](https://github.com/incoai/splash/blob/dc47951c3e2b778f3acae00dfd598eaa1be59c1b/runtime/model/SparseRowStore.hpp) for selected Qwen4 n-gram rows. A 64 MiB application cache bounds the hot row data. Files and the operating system page cache remain separate. Changing weights requires a new worker. This cache contains immutable model data. Conversation state is private. Only a completed stream can authorize an exact token-prefix comparison on the next turn for the same scope. An interrupted turn or a changed key invalidates reuse.

### What changes with the chip

[Apple GPU families](https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf) describe capabilities. Family numbers are not speed multipliers. The bundled GGML backend selects among CPU modules using runtime feature checks. A missing feature must never lead to an illegal instruction. The native Q4 worker stays on its standard Metal path unless a separately qualified kernel is selected.

* **M1, family 7.** Use the baseline dot-product module for CPU work. The sparse row reader does not require Splash's full GPU engine. Keep Metal attention on the detected GPU.
* **M2 and M3, families 8 and 9.** Use the Apple M2/M3 CPU module where INT8 matrix multiplication is available. [M3 Dynamic Caching](https://www.apple.com/newsroom/2023/10/apple-unveils-m3-m3-pro-and-m3-max-the-most-advanced-chips-for-a-personal-computer/) affects GPU resource allocation. It does not replace the model's KV or row cache. A base M2 and a base M3 each have 100 GB/s of specified memory bandwidth. There is no fixed M3 speedup.
* **M4, M5 and M6, families 9, 10 and 11.** Permit the SME-capable CPU module only when the loader detects support. No speculative uplift is assigned to newer GPUs. Pro, Max and Ultra variants may differ in core counts and bandwidth at the same RAM capacity. Measure the physical bin before quoting a rate.

## IQ1 Metal compatibility study

**Source candidate · 20 December 2026.** The
[device-calibrated reader](frozen-mma.md#device-calibrated-metal-candidate)
keeps the frozen M2 Max baseline intact. Its 32K IQ1 route checks the
local device, numerical error and paired timings before enabling either
matrix size. A failed probe keeps the vector path. Existing IQ2 and Q4
routes retain their own kernels. This study makes no changes to the signed
installer described above.

Run `uv run --locked python scripts/metal_coverage.py` to inspect the
recorded probes, service attempts and fault checks by physical configuration.
The planning table below also includes untested combinations. Simulated RAM,
a different number of GPU cores or a different OS build cannot qualify a
new physical configuration.

## Supported planning combinations

Limit means the configured engine ceiling. SSD means target and default draft weights only, excluding tokenizer, download staging, disk prefix cache, runtime and OS free space. The CPU column applies only to the GGUF path. Follow a chip link to check its Apple specification.

<!-- mac-matrix:begin -->

| Apple chip | Unified GB | Limit GiB | Weights | SSD GiB | Context | GPU family | Execution path | CPU path for GGUF |
|---|---:|---:|---|---:|---:|---:|---|---|
| [M1](https://support.apple.com/en-us/111883) | 16 | 12 | GGUF UD-IQ1_S | 19.81 | 16,384 | 7 | Metal + Splash PLE | Dot product |
| [M1 Pro](https://support.apple.com/en-us/111902) | 16 | 12 | GGUF UD-IQ1_S | 19.81 | 16,384 | 7 | Metal + Splash PLE | Dot product |
| [M1 Pro](https://support.apple.com/en-us/111902) | 32 | 24 | GGUF UD-IQ2_XXS | 21.79 | 16,384 | 7 | Metal + Splash PLE | Dot product |
| [M1 Max](https://support.apple.com/en-us/111900) | 32 | 24 | GGUF UD-IQ2_XXS | 21.79 | 16,384 | 7 | Metal + Splash PLE | Dot product |
| [M1 Max](https://support.apple.com/en-us/111900) | 64 | 48 | MLX Q4 | 30.68 | 32,768 | 7 | Metal + DFlash2 | — |
| [M1 Ultra](https://support.apple.com/en-us/111900) | 64 | 48 | MLX Q4 | 30.68 | 32,768 | 7 | Metal + DFlash2 | — |
| [M1 Ultra](https://support.apple.com/en-us/111900) | 128 | 96 | MLX Q4 | 30.68 | 65,536 | 7 | Metal + DFlash2 | — |
| [M2](https://support.apple.com/en-us/111867) | 16 | 12 | GGUF UD-IQ1_S | 19.81 | 16,384 | 8 | Metal + Splash PLE | INT8 matrix |
| [M2](https://support.apple.com/en-us/111867) | 24 | 18 | GGUF UD-IQ1_S | 19.81 | 16,384 | 8 | Metal + Splash PLE | INT8 matrix |
| [M2 Pro](https://support.apple.com/en-us/111838) | 16 | 12 | GGUF UD-IQ1_S | 19.81 | 16,384 | 8 | Metal + Splash PLE | INT8 matrix |
| [M2 Pro](https://support.apple.com/en-us/111838) | 32 | 24 | GGUF UD-IQ2_XXS | 21.79 | 16,384 | 8 | Metal + Splash PLE | INT8 matrix |
| [M2 Max](https://support.apple.com/en-us/111838) | 32 | 24 | GGUF UD-IQ2_XXS | 21.79 | 16,384 | 8 | Metal + Splash PLE | INT8 matrix |
| [M2 Max](https://support.apple.com/en-us/111838) | 64 | 48 | MLX Q4 | 30.68 | 32,768 | 8 | Metal + DFlash2 | — |
| [M2 Max](https://support.apple.com/en-us/111838) | 96 | 72 | MLX Q4 | 30.68 | 65,536 | 8 | Metal + DFlash2 | — |
| [M2 Ultra](https://support.apple.com/en-us/111835) | 64 | 48 | MLX Q4 | 30.68 | 32,768 | 8 | Metal + DFlash2 | — |
| [M2 Ultra](https://support.apple.com/en-us/111835) | 128 | 96 | MLX Q4 | 30.68 | 65,536 | 8 | Metal + DFlash2 | — |
| [M2 Ultra](https://support.apple.com/en-us/111835) | 192 | 144 | MLX Q4 | 30.68 | 65,536 | 8 | Metal + DFlash2 | — |
| [M3](https://support.apple.com/en-us/117735) | 16 | 12 | GGUF UD-IQ1_S | 19.81 | 16,384 | 9 | Metal + Splash PLE | INT8 matrix |
| [M3](https://support.apple.com/en-us/117735) | 24 | 18 | GGUF UD-IQ1_S | 19.81 | 16,384 | 9 | Metal + Splash PLE | INT8 matrix |
| [M3 Pro](https://support.apple.com/en-us/117736) | 18 | 13.5 | GGUF UD-IQ1_S | 19.81 | 16,384 | 9 | Metal + Splash PLE | INT8 matrix |
| [M3 Pro](https://support.apple.com/en-us/117736) | 36 | 27 | GGUF UD-IQ2_XXS | 21.79 | 16,384 | 9 | Metal + Splash PLE | INT8 matrix |
| [M3 Max](https://support.apple.com/en-us/117736) | 36 | 27 | GGUF UD-IQ2_XXS | 21.79 | 16,384 | 9 | Metal + Splash PLE | INT8 matrix |
| [M3 Max](https://support.apple.com/en-us/117736) | 48 | 36 | MLX Q4 | 29.95 | 16,384 | 9 | Metal | — |
| [M3 Max](https://support.apple.com/en-us/117736) | 64 | 48 | MLX Q4 | 30.68 | 32,768 | 9 | Metal + DFlash2 | — |
| [M3 Max](https://support.apple.com/en-us/117736) | 96 | 72 | MLX Q4 | 30.68 | 65,536 | 9 | Metal + DFlash2 | — |
| [M3 Max](https://support.apple.com/en-us/117736) | 128 | 96 | MLX Q4 | 30.68 | 65,536 | 9 | Metal + DFlash2 | — |
| [M3 Ultra](https://support.apple.com/en-us/122211) | 96 | 72 | MLX Q4 | 30.68 | 65,536 | 9 | Metal + DFlash2 | — |
| [M3 Ultra](https://support.apple.com/en-us/122211) | 256 | 192 | MLX Q4 | 30.68 | 65,536 | 9 | Metal + DFlash2 | — |
| [M3 Ultra](https://www.apple.com/newsroom/2025/03/apple-unveils-new-mac-studio-the-most-powerful-mac-ever/) | 512 | 384 | MLX Q4 | 30.68 | 65,536 | 9 | Metal + DFlash2 | — |
| [M4](https://support.apple.com/en-us/121555) | 16 | 12 | GGUF UD-IQ1_S | 19.81 | 16,384 | 9 | Metal + Splash PLE | SME if available |
| [M4](https://support.apple.com/en-us/121555) | 24 | 18 | GGUF UD-IQ1_S | 19.81 | 16,384 | 9 | Metal + Splash PLE | SME if available |
| [M4](https://support.apple.com/en-us/121555) | 32 | 24 | GGUF UD-IQ2_XXS | 21.79 | 16,384 | 9 | Metal + Splash PLE | SME if available |
| [M4 Pro](https://support.apple.com/en-us/121555) | 24 | 18 | GGUF UD-IQ1_S | 19.81 | 16,384 | 9 | Metal + Splash PLE | SME if available |
| [M4 Pro](https://support.apple.com/en-us/121555) | 48 | 36 | MLX Q4 | 29.95 | 16,384 | 9 | Metal | — |
| [M4 Pro](https://support.apple.com/en-us/121555) | 64 | 48 | MLX Q4 | 30.68 | 32,768 | 9 | Metal + DFlash2 | — |
| [M4 Max](https://support.apple.com/en-us/122211) | 36 | 27 | GGUF UD-IQ2_XXS | 21.79 | 16,384 | 9 | Metal + Splash PLE | SME if available |
| [M4 Max](https://support.apple.com/en-us/122211) | 48 | 36 | MLX Q4 | 29.95 | 16,384 | 9 | Metal | — |
| [M4 Max](https://support.apple.com/en-us/122211) | 64 | 48 | MLX Q4 | 30.68 | 32,768 | 9 | Metal + DFlash2 | — |
| [M4 Max](https://support.apple.com/en-us/122211) | 128 | 96 | MLX Q4 | 30.68 | 65,536 | 9 | Metal + DFlash2 | — |
| [M5](https://support.apple.com/en-us/125405) | 16 | 12 | GGUF UD-IQ1_S | 19.81 | 16,384 | 10 | Metal + Splash PLE | SME if available |
| [M5](https://support.apple.com/en-us/125405) | 24 | 18 | GGUF UD-IQ1_S | 19.81 | 16,384 | 10 | Metal + Splash PLE | SME if available |
| [M5](https://support.apple.com/en-us/125405) | 32 | 24 | GGUF UD-IQ2_XXS | 21.79 | 16,384 | 10 | Metal + Splash PLE | SME if available |
| [M5 Pro](https://support.apple.com/en-us/126319) | 24 | 18 | GGUF UD-IQ1_S | 19.81 | 16,384 | 10 | Metal + Splash PLE | SME if available |
| [M5 Pro](https://support.apple.com/en-us/126319) | 48 | 36 | MLX Q4 | 29.95 | 16,384 | 10 | Metal | — |
| [M5 Pro](https://support.apple.com/en-us/126319) | 64 | 48 | MLX Q4 | 30.68 | 32,768 | 10 | Metal + DFlash2 | — |
| [M5 Max](https://support.apple.com/en-us/126319) | 36 | 27 | GGUF UD-IQ2_XXS | 21.79 | 16,384 | 10 | Metal + Splash PLE | SME if available |
| [M5 Max](https://support.apple.com/en-us/126319) | 48 | 36 | MLX Q4 | 29.95 | 16,384 | 10 | Metal | — |
| [M5 Max](https://support.apple.com/en-us/126319) | 64 | 48 | MLX Q4 | 30.68 | 32,768 | 10 | Metal + DFlash2 | — |
| [M5 Max](https://support.apple.com/en-us/126319) | 128 | 96 | MLX Q4 | 30.68 | 65,536 | 10 | Metal + DFlash2 | — |
| [M5 Ultra](https://support.apple.com/en-us/128107) | 96 | 72 | MLX Q4 | 30.68 | 65,536 | 10 | Metal + DFlash2 | — |
| [M5 Ultra](https://support.apple.com/en-us/128107) | 256 | 192 | MLX Q4 | 30.68 | 65,536 | 10 | Metal + DFlash2 | — |
| [M5 Ultra](https://support.apple.com/en-us/128107) | 512 | 384 | MLX Q4 | 30.68 | 65,536 | 10 | Metal + DFlash2 | — |
| [M6](https://support.apple.com/en-us/148300) | 16 | 12 | GGUF UD-IQ1_S | 19.81 | 16,384 | 11 | Metal + Splash PLE | SME if available |
| [M6](https://support.apple.com/en-us/148300) | 24 | 18 | GGUF UD-IQ1_S | 19.81 | 16,384 | 11 | Metal + Splash PLE | SME if available |
| [M6](https://support.apple.com/en-us/148300) | 32 | 24 | GGUF UD-IQ2_XXS | 21.79 | 16,384 | 11 | Metal + Splash PLE | SME if available |

<!-- mac-matrix:end -->

## Performance and functional accuracy

The 64 GB recommendation now includes DFlash2 with a 32,768-token window. The historical 48 GiB measurement below used target-only Q4. The draft measurement used 72 GiB and 65,536 tokens. Neither measures the new 64 GB default.

All runs used one **38-core GPU M2 Max, 96 GiB physical memory, macOS 26.6.2**, one client, one conversation, greedy decoding and reasoning off. Each source profile was run once per study. The smaller numbers are software limits on that host. They cannot reproduce the bandwidth, SSD, swap pressure or GPU of a physical 16 GB Mac.

| Source profile | Limit GiB | Sampled peak GiB¹ | 4 CI jobs, wall s | Correct jobs/min | Report decode tok/s | Tool choices | Change vs Q4 | Newly wrong IDs | Recovered IDs |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| IQ1_S | 12 | 10.01 | 10.75988 | 22.31 | 49.83 | 22/25 | +4 pp | 24 | 0, 40 |
| IQ2_XXS | 24 | 11.91 | 12.05067 | 19.92 | 48.80 | 19/25 | −8 pp | 24, 120, 152, 160 | 0, 40 |
| Q4 target | 48 | 32.75 | 9.98042 | 24.05 | 77.65 | 21/25 | baseline | — | — |
| Q4 + draft | 72 | 50.53 | 10.53418 | 22.78 | 101.27 | 22/25 | +4 pp | — | 40 |

¹ Sampled engine high water in the first study only. It excludes other apps and is not a hard OS memory ceiling. The second study records its own peaks.

* [Quality cases](experiments/mac-matrix-quality/attempts/20261216T103935Z-41a8164c/cases.json) and [plan](experiments/mac-matrix-quality/plan.json). Each profile passed 4/4 synthetic three-turn CI workflows, 4/4 separate ordered JSON reports and 8/8 arithmetic checks from the bundled GSM8K slice. Each of these three pass rates changed by 0 percentage points versus Q4. CI time sums lookup, receipt and follow-up wall time only. Warm-up, replay and reports are separate. Cross-key replay on GGUF and cross-user replay on MLX restored zero tokens. Report speed divides output tokens by summed decode time, excluding prefill.
* [Tool cases](experiments/mac-matrix-tools/attempts/20261216T104512Z-653edc35/cases.json) and [plan](experiments/mac-matrix-tools/plan.json). Sample every eighth [BFCL V4 multiple](https://github.com/ShishirPatil/gorilla/tree/6ea57973c7a6097fd7c5915698c54c17c5b1b6c8/berkeley-function-call-leaderboard/bfcl_eval/data) item from 0 through 192. IDs above omit the multiple_ prefix. Require one completed call, matching name, exact typed arguments and only explicitly allowed omissions. No external functions ran. This is a local rubric, not an official BFCL score.
* Accuracy change equals candidate pass rate minus Q4 target pass rate. One item moves this estimate by four percentage points. IQ2 lost eight points, so Model setup warns about tool choices. IQ1 lost one previously correct item despite its higher aggregate. No BF16 reference was run. Context, engine, draft and quantization vary together, so this does not isolate numerical quantization error.
* [Long-prefix check](experiments/mac16-work-prefix/review.json). A 12,552-token initial lookup reused 12,582 tokens on the receipt. Two complete three-turn jobs took 46.84 s with a 12 GiB limit. The initial prefill dominates. The **30 tok/s** goal on a physical 16 GB Mac is still open.

## Reproduce and update

Build the [pinned reader](../../scripts/build_paged_reader.py) and native worker, verify the manifests and fetch the two BFCL data files at the pinned revision. The [quality driver](../../scripts/measure_mac_matrix.py) and [tool driver](../../scripts/measure_mac_tools.py) record hashes, errors and individual outcomes. Follow the [experiment journal](README.md) before another run. Record chip bin, physical memory, OS, build identity, model digests, cold and warm time to first token, complete job times, sampled peaks and swap deltas on each physical Mac. Preserve failures and keep source, virtual machine and signed-image evidence separate.

Run `uv run python scripts/export_mac_matrix.py --write` after a reviewed policy change. Check the generated documentation and the website snapshot together. Pin the reviewed digest in the website renderer, run `make perf-journal-lint site-render site-lint` and review the public table against the case records. A website-only change can take the export with `--site PATH_TO_SHIPPED_TREE/website` without moving the signed client source.

### Collect the missing on-device results

Use `uv run python scripts/measure_mac_matrix.py --describe` to print the selected profile without opening model files. Check the real GPU bin and RAM. Pre-stage only that profile's pinned weights, the worker and its dependencies. The BFCL files are a separate connected staging step. Verify both file digests against `scripts/measure_mac_tools.py` before taking the machine offline.

For a physical-machine experiment, commit a new journal plan for each study before timing. Use the following driver arguments in those plans, with a separate output path per attempt and the actual libexec directory of the prepared build.

```sh
uv run python scripts/measure_mac_matrix.py --this-mac --build "$LIBEXEC" "$QUALITY_LEDGER"
uv run python scripts/measure_mac_tools.py --this-mac --build "$LIBEXEC" "$TOOL_LEDGER"
```

Each command selects one real hardware configuration, records worker digests and takes memory-pressure and swap readings before and after the run. The full four-profile sweep is restricted to the reference host. A different chip with no local Q4 control can report its own raw grades, but it cannot claim a device-specific loss against Q4. Keep the reference comparison separately labelled until paired data exists.
