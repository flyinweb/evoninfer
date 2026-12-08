# Nanoattention Studio technical report

**Release candidate 0.1.0 · December 8, 2026 · Apple M2 Max, 96 GiB unified memory**

Across 32 matched two-call CI tickets on this Mac, the integrated server delivered 11.71 correct jobs per minute and completed 32/32. Stock v0.3.75 delivered 3.50 and completed 25/32. All previous passes were retained. The 234.8% improvement applies to this four-client workload. Single-client performance, other tasks and native numerical parity have independent measurements. [Results and evidence](qualification.md)

## Reproducible system

| Layer | Tested configuration |
| --- | --- |
| Host | M2 Max with 12 CPU cores, 38 GPU cores and 96 GiB of unified memory, macOS 26.6.2 |
| Native runtime | nanoattention v0.3.75, revision `3177694056381261e505c0d22058c545f5eae271`, with the local integration |
| API | Contract-preserving fork of the v0.3.71 Python adapter, with local request validation, scheduling, output handling, tracing and stateless Responses |
| Target | `mlx-community/Qwen4-35B-A3B-4bit` at `8f55c0174eea7d6ee46ccaefdc1b59b219800209` |
| Draft | `RadixArk/Qwen4-35B-A3B-Dflash2` at `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`, BF16 draft weights |
| Serving envelope | 16,384 tokens of context, 4,096 default maximum output, eight resident conversation slots subject to memory headroom, sixteen admitted callers including the active request |
| Build | Zig 0.17.0, Lean 4.35.0, Rust fusion library, native Metal. Python, Cargo and desktop npm dependencies have version locks. |

The comparison builds the stock engine separately and uses the adapter and default profile from that exact stock checkout. The active local binary, stock binary, source digest and model revisions can be recorded by the comparison script. [Pinned sources and notices](../THIRD_PARTY_NOTICES.md) · [Build guide](development.md)

## Runtime design

**Admission and concurrency.** The server compiles the inferd resource queue into a Rust library and links it into the native process. The API uses the same implementation through its C ABI. Requests wait for bounded permits. Returning tool observations receive limited priority, and ordinary calls make progress after a bounded burst. Independently evolving conversation slots share model weights and eligible workspace allocations. A single owner submits a generation to this GPU at a time. The speedup under concurrent callers comes from retaining state, reducing repeated prefill and choosing useful work at admission. [Fusion source](../native/fusion/src/lib.rs) · [Conversation controller](../src/nanoagent/engine/sessions.py)

**Unified memory.** The 96 GiB of physical memory must accommodate macOS, Metal allocations, mapped target and draft weights, recurrent state, transient scratch, hot snapshots and other applications. A repeated-turn slot stores its own live recurrent state. Eligible convolution workspace is shared and per-slot tails are parked. Compressed key states use their physical row capacities. The hot prefix budget defaults to approximately one sixth of the reported Metal working set, subject to a 12 GiB ceiling and a small-machine floor. Operators can set the hot and disk limits independently up to 64 GiB each. Admission also considers actual Metal headroom. Warning pressure limits new hot admissions to 6 GiB, critical pressure to 512 MiB. These are thresholds for admitting new snapshots. The actual resident footprint depends on eviction, OS compression and demand. [Cache budgeting](../native/nanoattention/src/mega/prompt_prefix.zig) · [Slot layout](../native/nanoattention/src/mega/conversation_slots.zig)

**Long prefixes.** The worker indexes complete blocks of 2,048 model token IDs by scope and parent. For a hit, it restores reusable sequence pages plus the required recurrent and draft state, then evaluates the unmatched suffix. The final input token remains live for logits. The APFS backend compiles the MFlashKV batch interface, coalesces 4 KiB pages into bounded transfers and checks integrity before using a branch. Failure or eviction lets the worker recompute the suffix. The disk tier uses a private worker-lifetime file. Stock v0.3.75 already includes history-copy drafting and cartridge support. The local contributions include automatic scoped block lookup, the page transport, memory admission and multi-conversation lifecycle. [Page transport](../native/nanoattention/src/prefix_pages.cpp) · [Prefix oracle](../scripts/verify_live.py)

**Speculative decoding.** DFlash2 proposes candidate tokens. The target verifies them and commits the accepted prefix. Eligible repeated tool returns can also propose text derived from earlier verified turns of the same conversation. The first tool return has its own conservative policy. The native merge retains stock history-copy widths and reserves a wider rollback window for explicitly configured local hints. Target checks constrain speculative acceptance. Numerical equivalence across batched GPU kernels, recurrent restoration and delivered task quality still require testing. [Native verifier](../native/nanoattention/src/mega/dflash2.zig) · [History proposals](../src/nanoagent/engine/proposals.py)

**Delivery and diagnostics.** The API serves local authorized clients, validates a completed generation, and converts it into Chat or Responses wire objects and streaming events. Optional measurements associate one request ID with admission, preparation, native prefill and decode, delivery, token counts, slot and available memory/cache counters. The wait before the first content event includes completed-turn validation. The desktop and web client read the same server diagnostics. Unified memory, Metal allocated bytes and macOS wired memory can overlap. Summing them would double count. [API reference](api.md) · [Architecture and data boundaries](architecture.md)

## Experiment design

| Experiment | Controls and success rule |
| --- | --- |
| Four-client tool transactions | Seeded unseen ticket, status and receipt per case. Both arms get identical input hashes, weights, reasoning, context, clients and output cap. A correct job requires the exact tool name and arguments and a parseable final JSON object equal to the observed tool result. The wall clock includes failures. Each process gets one warm-up and isolated state. Stock/fused order alternates. |
| Recurrent single-client agent | One conversation repeatedly asks for new CI status. Check every tool request and final status/receipt for correctness and uniqueness. Divide output by decode seconds and separately by whole-conversation wall time. Every failure and requested job remains visible. |
| Long shared prefix | Derive the exact common-block length from the pinned tokenizer. Compare fresh question A, warm question B and an identical B in an independent cold scope. Check both token reuse and the answer. |
| SDK and Pi | The real SDK lists models, uses normal and streamed Chat and Responses. Pi must issue a file-read tool, complete it successfully and report the newly generated file receipt. |
| Independent tools | Use the official BFCL multi-turn checker with local vehicle, trading, ticket and travel state simulators. Six preselected row and schema fingerprints must match between stock and the packaged engine. The scorer checks intermediate tool execution and simulator state. |
| Generalization | Run all bundled agent, GSM8K, Aider and ten-turn ledger cases. Source hashes, tested cases and grades are recorded. Aider scores complete exercises, permits one repair and runs the bundled unit tests in the local grader. |

On the measured long-prefix check, all three calls returned `CEDAR`. The warm request reused the expected 6,144 tokens and spent 0.204 s in native prefill. Its identical cold counterpart spent 12.280 s, about 60.3 times longer. These calls went through the extracted prebuilt engine. End-to-end response time also includes decoding, queueing and transfer. [Live recorded calls](evidence/live-sdk-prefix.json)

## Diagnosed failures and corrections

1. The first v0.3.75 integration returned `UnsupportedRewind` on the matched concurrent workload. Upstream could propose sixteen historical tokens while the integration recorded eight rollback rows by default. The worker now sizes the default verifier for the complete stock history proposal. A real partial-acceptance fixture submits sixteen rows, rewinds and compares the next logits against an unrewound reference. [Failed trial and smoke check](evidence/rewind-regression.json)
2. Metal partial records combining 256 values and two statistics had an unsuitable stride for aligned vector access. Padding the producer, reducer and host allocation together preserves a four-float boundary. Integrated tests retain the reference checks.
3. Applying a Unix memory limit to the generated-code grader failed on this macOS host before the test suite ran. The parent now monitors RSS, retains wall, CPU and output bounds, and verifies a known-correct and an incorrect transpose implementation. A result reporting nine of twelve tests now reflects tests that actually executed. [Grader](../src/nanoagent/code_eval.py) · [Regression checks](../tests/test_studio.py)
4. Some otherwise correct JSON answers consisted of a single Markdown fence around a valid document. When the caller explicitly requests bare JSON, the adapter can remove that presentation wrapper. It preserves the model's values and exposes a numerical trace counter. For a malformed final document or a repeated tool call after a tool observation, the server can ask the model once to deliver the result in the requested format. The retry uses the observed tool result, shares the original completion budget and counts both generations. The grader compares all returned values against its independent oracle. The final matched trial retained all earlier stock passes. [Output formatting tests](../tests/test_json_output.py)
5. Longer code generations exposed non-finite target logits. The server can replay an interrupted request once in a new worker using the exact original prompt IDs, the same budget and single-row target verification. A second failure propagates. A recovery is recorded with its failed-attempt time. This mitigates service interruption while the native numerical issue remains open. [Retry tests](../tests/test_recovery.py) · [Numerical parity issue](../project/issues/native-parity.md)

## Hardware and cost interpretation

The production path uses Metal and CPU scheduling. A prior same-machine experiment timed a representative block including transfer and synchronization at 1.84 ms through ANE and 1.50 ms through GPU. That block supplied no measured latency benefit from offload. A full-model heterogeneous scheduler is an experiment requiring a new partition, accuracy reference and end-to-end benchmark.

Apple rates the 32-core M5 Max at 460 GB/s and its 40-core configuration at 614 GB/s. Against the rated 400 GB/s of this M2 Max these are bandwidth ratios of 1.15 and 1.535. Actual improvement also depends on compute, model residency, prefill, synchronization and cache reuse. This project has no direct M5 measurement. The 128 GB M5 configuration offers capacity for more resident state at a given memory pressure. [M2 Max specifications](https://support.apple.com/en-hk/111340) · [M5 Max specifications](https://support.apple.com/en-us/126319)

A separate fresh four-client control used six cases at seed 2031. Stock finished four in 78.86 seconds, using 442.22 J of CPU and 1,520.52 J of GPU energy. The integration finished six in 35.65 seconds, using 217.89 J of CPU and 686.29 J of GPU energy. CPU plus GPU energy per correct ticket fell 69.3%, from 490.68 J to 150.70 J. The measurement uses system-wide macOS IOReport counters. Background activity contributes to them. This excludes initialization and model warm-up and covers one seed. [Energy measurements](evidence/energy-agents.json)

An earlier eight-slot research build improved 80 matched jobs from 2.857 to 4.817 correct jobs/min over its previous four-slot build. All 80 passed in both arms. A separate repeated-agent test passed 48/48 and measured 119.12 native decode tok/s and 78.68 end-to-end tok/s. Those numbers describe that revision, workload and baseline. The release table uses the newer stock control. [Historical evidence](evidence/research-0.3.71.json)

## Release interpretation

Report throughput and every lost baseline pass together. A gain qualifies on a specific comparison only when throughput rises at least 40% and all previously passing cases pass again. The single-stream result needs its own denominator and success rate. The built-in small suites can expose failures without establishing broad model accuracy. Platform-specific native failures, hosted CI and distribution signing remain explicit gates. The [qualification record](qualification.md), [security policy](../SECURITY.md) and [issue board](../project/STATUS.md) define the supported claims.
