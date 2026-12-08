# Nanoattention Studio product report

**Release candidate 0.1.0 · Apple silicon · Qualification on December 8, 2026**

Nanoattention Studio gives a developer a local workspace for testing an agent against a real model, inspecting a failed tool round trip and measuring what a change costs. On the local four-client CI workload, this Mac completed 32/32 tickets at 11.71 correct jobs per minute. Stock v0.3.75 completed 25/32 at 3.50. The distributable product is a macOS client. The same screens work in a browser. The model server can be on the operator's Mac or at a separately configured HTTPS endpoint.

![The desktop-width Studio overview connected to an Apple M2 Max](assets/studio-overview.png)

## Audience and acceptance

| User | Job to complete | Observable success |
| --- | --- | --- |
| Developer trying the model | Open the client and run a small task | The built-in library opens offline. After connecting an engine, the developer can run one agent case, see the grade and inspect its tool receipt. |
| Agent integrator | Point existing code or a harness at local inference | The official OpenAI client handles documented Chat and Responses operations. An isolated Pi session calls its real read tool and returns an unpredictable receipt. |
| Performance engineer | Explain a slowdown across turns or concurrent users | The run links cases to individual request IDs. Recorded calls expose queue, prompt preparation, decode, delivery and available cache counters. Hardware and memory belong to the selected server. |
| Evaluation owner | Share repeatable task definitions | Declarative custom datasets round-trip through JSON. Built-ins have source provenance and hashes. The ledger records tested case identities, outcomes, timing and configuration. |
| Maintainer | Review a change and make a release decision | Requirements have stable issue IDs and acceptance criteria. The release board records open quality and distribution gates. Each published measurement identifies the build, inputs and score. |

## Client experience

**First launch.** Open the app or start the browser console. Browse the included library immediately. Connection settings accept a local endpoint or an HTTPS server and its key. The client tests the endpoint before saving the in-process connection. The companion prebuilt arm64 engine can serve existing weights or fetch the pinned checkpoints. It requires uv and avoids the native build toolchain. [Quick start](../README.md)

**First diagnostic.** Select **Datasets → Agent work orders → Run evaluation**. Set the case limit to one. The run view shows the outcome, case duration and individual API calls. Enable **Request traces** before the run for detailed timings. A final JSON mismatch and a backend HTTP failure have distinct outcomes. A local inference operator can correlate the failure with native memory and prefix data in **Hardware**. [API contract](api.md) · [Hardware screen](assets/studio-hardware.png)

**Managing evaluations.** Operators can search by name, filter by category, open the grading description, create a multi-case dataset, import or export JSON and remove a custom set. Built-in exercises are protected from modification. Runs can be cancelled between calls. Restart recovery marks abandoned evaluations interrupted. The sidebar adapts to narrow screens. [Evaluation guide](evaluation.md)

**Integrating agents.** The server accepts tool definitions, linked tool observations, greedy decoding and the documented streaming protocols. The Pi command creates an isolated provider configuration. Tool execution remains under the harness's permissions. SSE content follows validation of a completed native turn, which matters for interactive token display. [API and Pi guide](api.md)

## Included evaluation content

| Collection | Unit of success | Intended interpretation |
| --- | --- | --- |
| Agent work orders | Call the right function with the right ticket, then return precisely the supplied status and runtime receipt | Checks tool protocol and result fidelity. The receipt is generated for the run. |
| GSM8K | Reach the published numeric answer | Eight fixed questions provide a portable arithmetic smoke test. |
| Aider Python | Pass all tests for a complete exercise within the repair budget | Three Exercism exercises carry 68 individual tests in total. Grading requires explicit execution consent and a supported Mac grader. |
| Long-horizon ledger | Maintain ten successive states and pass the final handoff | Measures state tracking over two seeded businesses. Per-turn results localize errors. |

These collections establish reproducible integration and quality signals. Population-wide benchmark rankings require larger independent samples. The packaged inference server passed 4/4 tool tickets and 8/8 GSM8K questions with reasoning off. It completed 1/2 ten-turn ledgers and 0/3 full Aider exercises at this setting. The second ledger missed an intermediate state despite answering the final handoff correctly. Six separately sourced BFCL cases scored 1/6 on stock and 2/6 on the package. The package lost the one case that stock had passed. [Case grades](evidence/shipped-quality.json) · [Technical report](technical-report.md)

## Local ownership, safety and cost

The app includes its interface and fixtures. It leaves weights and inference ownership with the server. Each user owns a private local catalog. Remote credentials stay inside the client host. Recording starts disabled and can be enabled globally or for one API call. Metrics exclude prompt and answer text. Evaluation records may retain short answer excerpts. Code evaluation runs with restricted filesystem access, time, output and memory controls. [Security policy](../SECURITY.md)

On a new six-ticket four-client trial, the clean stock server completed four and the integration completed all six. CPU and GPU energy per correct ticket fell from 490.68 J to 150.70 J, 69.3% lower. The counters include host background activity. They exclude display, storage and other whole-system consumption. [Measured energy and outcomes](evidence/energy-agents.json) A dollar-per-task figure requires measured energy, local electricity pricing, hardware acquisition assumptions and duty cycle. This release makes no price or payback claim.

## Delivery and qualification

The local engineering package includes the arm64 application, disk image and prebuilt engine archive, browser client, Python CLI, bundled fixtures and source build. The local app uses an ad-hoc signature. Independently trusted public installation needs Developer ID signing, notarization and testing on another Mac. Qualification covers a real M2 Max, browser automation at desktop and phone widths, live SDK calls and an actual Pi tool execution. Real-user onboarding time, broader accessibility testing and independently replicated hardware results remain open.

The [requirements board](../project/STATUS.md) records owners by role, milestones, acceptance tests and outstanding work. [Release sign-off](../project/release.md) identifies the checks still required for public distribution.
