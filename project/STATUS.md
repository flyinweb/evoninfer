# Requirements, issues and delivery board

EvonWork 0.7.0 · [Signed Mac qualification](../website/public/releases/v0.7.0.json) and [release checks](release.md). The evidence index in the [technical report](../docs/technical-report.md) is the source for measured results. These issue IDs are local to the repository and can be carried into a public tracker.

| ID | Requirement and milestone | Acceptance evidence | State |
| --- | --- | --- | --- |
| NANO-001 | Foundation · Native integration | Build the pinned Zig/Metal engine with the static inferd library; exercise the Rust queue, slot and prefix fixtures. [Architecture](../docs/architecture.md) | Implemented; full hardware parity tracked by NANO-021 |
| NANO-002 | Foundation · OpenAI compatibility | Official client can list models, complete and stream Chat and stateless Responses, and replay function outputs. [API tests](../tests/test_api.py) | Verified locally |
| NANO-003 | EvonWork · Desktop and web | Launch the Tauri bundle, confirm its independent sidecar, complete the web workflow at two viewports, and verify the DMG. [Browser tests](../tests/test_ui.py) | Verified locally |
| NANO-004 | EvonWork · Dataset management | Create, import, export, search, grade and remove custom sets. Reject duplicates, invalid schemas and built-in deletion. [EvonWork tests](../tests/test_studio.py) | Verified locally |
| NANO-005 | EvonWork · Observability | Read real server hardware and Metal/cache counters, switch per-call tracing, correlate cases to final request records, check recording off and failed calls. [API tests](../tests/test_api.py) | Verified locally |
| NANO-006 | Foundation · Security | Validate origin, credentials, private state, one-use tickets, API limits and opt-in isolated code execution. [Security policy](../SECURITY.md) | Verified locally for documented controls |
| NANO-007 | Validation · Agent, math, code and long horizon | Bundle pinned inputs, verify hashes, grade whole tasks, record durations and retain failures. [Evaluation guide](../docs/evaluation.md) | Implemented; model scores reported separately |
| NANO-008 | Validation · Long prefixes | Compare expected complete common blocks, cold and restored answers and prefill duration on real hardware. [Live check](../scripts/verify_live.py) | See release evidence |
| NANO-009 | Validation · Pi | Launch Pi in an isolated provider profile, observe a real tool execution, and recover an unpredictable file receipt. [Live check](../scripts/verify_live.py) | Verified locally |
| NANO-010 | Distribution · Source quality | English guides, Google-style owned Python, reproducible dependency locks, license notices, a source archive and clean-checkout checks. [Contributing](../CONTRIBUTING.md) | See release evidence |
| NANO-021 | Validation · Native numerical parity | All production-selected kernels match reference tolerances. [Issue and reproduction](issues/native-parity.md) | Open · P1 |
| NANO-022 | Validation · Performance with preserved quality | Enforce a 40% correct-work gain against cached upstream on development and held-out inputs, plus single-client 100 tok/s and case-level quality floors. [Acceptance](../docs/performance-acceptance.md) | Four-client candidate passes at 64/64, +57.1%. Single-client and independent quality checks block general promotion · P1 |
| NANO-024 | Validation · Independent agent and code quality | Measure multi-tool, code and ten-turn outcomes and preserve per-case grades. [Issue](issues/generalization.md) | Open · P1 |
| NANO-023 | Distribution · Public release | Green hosted CI, Developer ID, notarization, second-Mac install and an approved release. [Issue](issues/distribution.md) | External · P1 |
| EVO-025 | EvonWork · Settings and trace swimlanes | Autosizing desktop and web layouts, guarded credential operations, persisted profile conflicts, list and per-request timing views. [Operator guide](../docs/operator-guide.md) | Locally tested |
| EVO-026 | Runtime · Single model owner and memory | Cross-process lock, recognition of older workers, total and Metal budgets, idle unload, orderly shutdown and forced-parent-exit cleanup. [Acceptance tests](../tests/test_native_memory.py) | Locally tested |
| EVO-027 | Runtime · Qwen4 / 38-core M2 Max specialization | The API worker loads measured prefill and verification pipelines. Compare model-shaped projections and real DFlash2 coefficient tables with output parity and matched agent work. [Local compiler](../docs/qwen4-m2max.md) · [Isolated expert experiment](../docs/evidence/checkpoint-literals.json) | Opt-in on the reference Mac · P1 |
| EVO-028 | EvonWork · Interactive Playground | The EvonInfer Playground sends Chat and Responses calls, replays a tool observation, exports cURL and correlates raw events with the exact trace. [Operator guide](../docs/operator-guide.md#use-the-playground) | Covered by socket and browser workflows |
| EVO-029 | Hardware coverage · Qwen4 precision variants | Qualify the same 35B checkpoint across Mac GPU families, weight formats and memory budgets. Compare tool receipts, code and long-session regressions against Q4. [Design and acceptance measurements](../docs/qwen4-precision.md) | Offline planner, portable build and sampled Metal arithmetic verified on M2 Max. Full-model variant and second-Mac runs pending. |
| EVO-030 | EvonWork · Guided local setup | Review a manual precision, storage and kernel choice, resume pinned downloads, share a job across clients, and verify a streamed answer and agent receipt. [Setup guide](../docs/model-setup.md) · [Regression tests](../tests/test_setup.py) | Verified on the reference Mac and in browser workflows. Additional serving precisions follow EVO-029. |
| EVO-031 | EvonWork · Playground design and materials | Verify selectable inspector, real AppKit commands, durable appearance, a recorded agent exchange and fresh screenshots. [Design review](../docs/design/README.md) | Verified on the reference Mac and in browser workflows. |
| EVO-032 | Client · EvonBot and EvonInfer workspaces | Reuse the complete Harness client, route to local inference, execute an actual file read, restore the conversation and keep WebKit top-level navigation pinned. [EvonBot tests](../tests/test_bot.py) · [File-task evidence](../docs/evidence/bot-workspace.json) | Verified on the reference Mac. The packaged client restores two visible replies and shows a readable model menu in WebKit. [Chat evidence](../docs/evidence/bot-chat.json) |
| EVO-033 | Work · Browser use and Computer use | Verify the form receipt, site revocation and an identified refusal in a regular Work session. [Signed Work results](../website/public/assets/releases/v0.5.0/capture.json) | 8K Workspace essentials and 64K Standard passed the same grant and revocation checks. Both stopped after one refusal on the locked Mac. Authorized input and capture remain untested. |
| EVO-034 | Runtime · First file edit | Require exact streamed answers and draft sources for two edits, plus a target-only lookup. [Signed routing record](../website/public/assets/releases/v0.5.0/edit-routing.json) | Optional Agent throughput profile. Installer speed comparisons remain separate. |
| EVO-035 | Setup · Disk-backed IQ1_S | Qualify the engine under a 12 GiB cap and keep the actual host visible. [Small Mac evidence](../docs/model-setup.md) | Tested on a capped M2 Max. Physical 16 GB qualification is open. |
| EVO-036 | Work · Website access | Open two local origins and follow a redirect without prompts. In Ask first, reject access with zero site requests. Exercise [browser tools](../scripts/check_work_browser.mjs) and [WebKit controls](../tests/test_setup_browser.py). | Both browser policies verified in the signed Work checks. |
| EVO-037 | Work · Mac permissions | The same helper probes, requests and uses permissions. Querying status never requests access. Verify refusal, retry guidance and focus refresh. [Host tests](../tests/test_low_memory_work.py) | Status and simulated refusal checked. End-user approval remains untested. |
| EVO-038 | Client · Artwork and build identity | [Generate](../scripts/build_mac_icons.sh) the icons together. Show the bundle build in Settings. Match the signed gallery and edit checks to the same build. | Build 19 identified by the signed Settings and first-edit checks. |
| EVO-039 | Website · Installer evidence | Bind each file edit and lookup to the signed image. Keep developer timings separate from public throughput and show the actual verification date. [Site tests](../tests/test_site_evidence.py) | The release links the three signed cases to the build and image digest. |
| EVO-040 | Setup · Preserve the selected agent profile | Exercise the [wizard](../tests/test_setup_browser.py) and verify the [managed worker arguments](../tests/test_setup.py) for target-only, standard DFlash2 and Agent throughput. | Local launch tests passed. These checks do not measure inference speed. |
| EVO-041 | Local profile selection and self-check | [Guide](../docs/adaptive-inference.md) · [Signed live check and export](../website/public/assets/releases/v0.7.0/capture.json) | Verify streaming, fresh tool receipt, report history and export on the shipped client |
| EVO-042 | GGUF · Reuse a long agent prefix | [Crossover](../docs/performance/agent-prefix.md) · [Work gateway smoke](../scripts/check_work_anchor.py) · [Isolation and time gate](../tests/test_agent_anchor.py) | Source crossover for IQ1_S and gateway checks for IQ1_S and IQ2_XXS. Physical 16 GB, IQ2 timing and signed client validation remain open. |
| EVO-043 | Setup · Task selection | [Wizard](../docs/model-setup.md#pick-a-use-case) · [Regression cases](../tests/test_paged_profiles.py) | Check reviewed settings, launch arguments, memory limits, custom overrides and source timings. |
| EVO-044 | Metal · Interrupted Work turn | Build 19 on the 96 GiB M2 Max, 2026-12-18 09:42:14 UTC. After the Standard browser checks, macOS aborted a command buffer with `kIOGPUCommandBufferCallbackErrorImpactingInteractivity`. The worker exited and the permission query timed out. | Open. Reproduce under interactive load, verify worker recovery and make interrupted turns actionable. Automatic recovery of the background service is a separate check. |
| EVO-045 | Setup · Metal discovery | One setup visit during signed gallery capture saw no GPU core count despite a running Metal engine. Two new, isolated client launches reported all 38 cores. | Open. Distinguish a missing profiler sample from a Mac without Metal. Retry in a fresh client before changing readers. |

## What shipped in 0.7.0

[Signed installer](../website/public/releases/v0.7.0.json) · [Signed gallery](../website/public/assets/releases/v0.7.0/capture.json) · [Release guide](../website/posts/releases/v0.7.0.html)

Setup connects task examples to the actual reader. Disk-backed 32K remains opt-in. The release also includes private prefix reuse and compact prefill on eligible 16 GB Macs, the 64 GB DFlash2 default and explicit IQ2 edit instructions. The [source studies](../docs/performance/thin-metal.md) do not qualify physical 16 GB performance.

## What shipped in 0.6.0

The [installer ledger](../website/public/releases/v0.6.0.json) covers a normal launch, stream, fresh tool result, service recovery and a second run with IQ1_S on Metal. The [signed gallery](../website/public/assets/releases/v0.6.0/capture.json) records the live self-check and export, two Work profiles, both browser policies and Mac permission refusal. The [first-edit checks](../website/public/assets/releases/v0.6.0/edit-routing.json) compare exact answers and token sources. The [hardware table](../docs/performance/mac-hardware-matrix.md) retains the separate source studies and gaps in physical-device coverage.

## What shipped in 0.5.0

The [installer ledger](../website/public/releases/v0.5.0.json) identifies build 16 through its [routing receipt](../website/public/assets/releases/v0.5.0/edit-routing.json) and DMG digest. Earlier builds with the same version number are not interchangeable.

| Change | When it runs | Evidence and next decision |
| --- | --- | --- |
| Parallel DFlash2 verification | Native speculative decoding with draft weights | The [native change](https://github.com/flyinweb/evoninfer/commit/04a4b49979c035be946499a363148d5a7b75b0c3) is part of the shipped worker. There is no isolated installer speed comparison. |
| First file edit proposals | MLX Q4, DFlash2, Agent throughput and an eligible edit | Both signed edits matched exactly. The short lookup stayed target-only. Standard remains the setup default. |
| Indexed span lookup | Explicit experiment only | The [paired review](../docs/performance/experiments/m2max-first-file-ablation/review.json) found that adding the index cost extra time on both edits. Keep automatic indexing off. |
| Fixed dimensions and embedded draft weights | Research only | The [recurrent Metal study](../docs/performance/README.md) measured 20.34 and 42.68 correct jobs/min respectively. The control produced the 48.37 record. |
| Same-block verification of tool arguments | Research only | A [paired run](../docs/performance/experiments/m2max-verified-argument-block/review.json) raised goodput by 9.9% but increased holdout P95. Three [independent checks](../docs/performance/experiments/m2max-argument-workloads/review.json) missed their release floors. |
| Whole-task throughput | Independent performance study | Report a new rate only after the matching graded workload passes its own gate. Routine interface releases retain the existing records. |

To use first-edit proposals, select **Server → Model setup → Prepare and start**,
choose **MLX Q4**, check **Include DFlash2 draft weights**, then select
**Agent profile → Agent throughput**. Review the profile before starting.
With recording on, inspect recent token sources in **Request traces → Live**.
Verifying an existing engine does not change how it was launched.

## Apple silicon agent execution

The [execution backlog](agent-execution.md#delivery-order) tracks AX-01 through AX-17. Start with cold-path attribution, first-call correctness and resumable execution on the 16 GB profile. The [decision sequence](agent-execution.md#evidence-and-next-decisions) separates source experiments from hardware and release qualification.

## Next work

1. Runtime owner reproduces the remaining native reference differences on a second Apple GPU and validates production dispatch selections.
2. Quality owner extends the independent agent/code/ledger holdout and publishes per-case parity with throughput.
3. Client owner measures token-immediate stream delivery against the existing validated-turn transport.
4. Client owner verifies authorized input and screenshot capture in a disposable Mac window on a separately consented host.

Use the [release checklist](release.md) for sign-off and the [issue templates](../.github/ISSUE_TEMPLATE) for new work.
