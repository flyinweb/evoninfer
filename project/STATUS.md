# Requirements, issues and delivery board

EvonWork 0.5.0 · [Signed Mac qualification](../website/public/releases/v0.5.0.json) and [release checks](release.md). The evidence index in the [technical report](../docs/technical-report.md) is the source for measured results. These issue IDs are local to the repository and can be carried into a public tracker.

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
| EVO-033 | Work · Browser use and Computer use | Verify the form receipt, site revocation and an identified refusal in a regular Work session. [Signed Work results](../website/public/assets/releases/v0.5.0/capture.json) | Form and denial verified. The locked Mac did not exercise authorized input or capture. |
| EVO-034 | Runtime · First file edit | Require exact streamed answers and draft sources for two edits, plus a target-only lookup. [Signed routing record](../website/public/assets/releases/v0.5.0/edit-routing.json) | Optional Agent throughput profile. Installer speed comparisons remain separate. |
| EVO-035 | Setup · Disk-backed IQ1_S | Qualify the engine under a 12 GiB cap and keep the actual host visible. [Small Mac evidence](../docs/model-setup.md) | Tested on a capped M2 Max. Physical 16 GB qualification is open. |

## Next work

1. Runtime owner reproduces the remaining native reference differences on a second Apple GPU and validates production dispatch selections.
2. Quality owner extends the independent agent/code/ledger holdout and publishes per-case parity with throughput.
3. Client owner measures token-immediate stream delivery against the existing validated-turn transport.
4. Client owner verifies authorized input and screenshot capture in a disposable Mac window on a separately consented host.

Use the [release checklist](release.md) for sign-off and the [issue templates](../.github/ISSUE_TEMPLATE) for new work.
