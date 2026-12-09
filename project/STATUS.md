# Requirements, issues and delivery board

Release candidate 0.1.0 · Owner review follows local qualification. The evidence index in the [technical report](../docs/technical-report.md) is the source for measured results. These issue IDs are local to the repository and can be carried into a public tracker.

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
| NANO-022 | Validation · Performance with preserved quality | Match every baseline pass, improve correct jobs/min by at least 40% and verify single-stream end-to-end 100 tok/s separately. [Issue and reproduction](issues/performance.md) | Installed four-client gains over stock reached +193.2% and +204.2%. Two fresh single-client seeds reached 101.29 tok/s at 32/32. The earlier six-seed run reached 86.08. The alternative verifier improved four-client throughput over the installed default by 13.0%. Broader single-client qualification remains open · P1 |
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

## Next work

1. Runtime owner reproduces the remaining native reference differences on a second Apple GPU and validates production dispatch selections.
2. Quality owner extends the independent agent/code/ledger holdout and publishes per-case parity with throughput.
3. Client owner measures token-immediate stream delivery against the existing validated-turn transport.
4. Release owner selects hosting, configures reporting, reviews the public release gates and signs the final distribution.

Use the [release checklist](release.md) for sign-off and the [issue templates](../.github/ISSUE_TEMPLATE) for new work.
