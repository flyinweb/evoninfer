# Product requirements

## Current engineering direction

The [agent execution roadmap](agent-execution.md) sets the current system goals, hardware priorities and acceptance criteria. The original release scope below remains the foundation.

## Scope and priorities

Release 0.1 targets a trusted single operator using a local Apple silicon server, an independently installed Pi or SDK client, and a desktop or browser EvonWork. A connected server must identify the served model and its hardware. A disconnected client must retain access to its built-in and custom library.

| Priority | Requirement | Verification and owner |
| --- | --- | --- |
| P0 | English, independently launchable macOS client and web console sharing the same workflows | Client · NANO-003/004. Launch the app, use a small viewport and round-trip a custom dataset. |
| P0 | Local API compatibility for listed OpenAI operations, including errors, tool output and streaming | Runtime · NANO-002/009. Run SDK contracts and a read-only Pi tool against a real model. |
| P0 | Safe storage and transport, limited execution, admission and cancellation | Runtime and Client · NANO-006. Exercise auth, origin, output caps, saturation, failed calls, opt-in execution and recovery. |
| P1 | Switchable per-call timings and server-owned hardware, GPU memory and cache telemetry | Client · NANO-005. Trace a successful and a failed request, disable tracing and correlate a run by request ID. |
| P1 | Reproducible evaluation across agent, math, code and multiple successive turns | Quality · NANO-007. Verify data hashes, test the grader with correct and incorrect implementations, run the real model and publish all grades. |
| P1 | Cache long shared prefixes within a scope, preserve correctness and reduce prefill time | Runtime · NANO-008/021. Match token-block counts and compare warm generation with identical cold input. |
| P1 | Increase concurrent correct job throughput by at least 40% and reach 100 output tokens/s end to end in one live stream | Performance · NANO-022. Matched seeds, a clean stock baseline, independent rows for correctness, decode speed, end-to-end speed and wall time. |
| P1 | Prepare a global open-source distribution | Release · NANO-010/023. Inspect the source archive, notices, build locks, local installer, issue templates, hosted CI and public signing gates. |

## Release review

Each change links a requirement to its observable test and records exceptions in the [issue board](STATUS.md). The [product report](../docs/product-report.md) describes user workflows. The [technical report](../docs/technical-report.md) contains the measurement criteria and results. A model answer can fail a workload even when the client and API function correctly.

The distributed client exposes two top-level modes. EvonBot opens the embedded Harness for daily work. EvonInfer provides the complete inference console. Both use Refract, retain keyboard access and share the local engine connection. Mode changes preserve active agent conversations and drafts.
